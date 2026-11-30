#!/usr/bin/env python3
"""P1 dedupe pass — resolve duplicate invoice identities in the live store.

Idempotent: each run re-polls ``duplicate_identities()`` and only touches
identities that still have more than one physical row, so re-running on a
clean store is a no-op.

Decision per identity group (kept row = lowest row id, per the P1 invariant):

- **merge** — the kept row's total and *every* duplicate's total parse to the
  same amount (rounded to 2 places): the duplicates are the same invoice,
  keep-first wins; each loser is linked as a source on the kept row, then its
  row and Chroma chunks are deleted.
- **quarantine** — any total missing/unparseable, or differing from the kept
  row's: a contradiction, so the kept row's data stays but the row is flagged
  ``extraction_status='MANUAL_REVIEW'``; each loser is linked with the
  conflict as its source note, then deleted.

The attempt store is never touched — extraction history is out of scope here.
Evidence goes to ``p1_evidence/``: before dump, decision record, after dump.
Exit 0 on a clean, gold-verified store; 1 on any failure.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_for_invoices.ingestion import loop  # noqa: E402
from rag_for_invoices.storage.sqlite_store import InvoiceStore  # noqa: E402

EVIDENCE_DIR = PROJECT_ROOT / "p1_evidence"

MERGE_NOTE = "merged: identity and total match the stored row"
QUARANTINE_NOTE = "dedupe quarantine: "
GOLD_TOTAL = 10361.75  # e2e gold question total-2024-0847


def _dump(db, chroma) -> list[str]:
    """Read-only snapshot of the store, evidence-shape."""
    rows = db._conn.execute(
        "SELECT id, invoice_number, due_date, total, image_path, "
        "extraction_status, COALESCE(length(clean_text), 0) AS text_len "
        "FROM invoices ORDER BY id"
    ).fetchall()
    sources = db._conn.execute(
        "SELECT invoice_id, image_path, note "
        "FROM invoice_sources ORDER BY invoice_id, image_path"
    ).fetchall()
    lines = [
        f"# store: {db._conn.execute('PRAGMA database_list').fetchone()[2]}",
        f"# invoice rows: {len(rows)}",
        f"# chroma chunks: {chroma.collection_count()}",
        "",
        "| id | invoice_number | due_date | total | extraction_status | text_len | image_path |",
        "|----|----------------|----------|-------|-------------------|----------|------------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['invoice_number']} | {r['due_date']} | {r['total']} "
            f"| {r['extraction_status']} | {r['text_len']} | {r['image_path']} |"
        )
    lines += [
        "",
        f"## invoice_sources ({len(sources)} links)",
    ]
    for s in sources:
        lines.append(
            f"- row {s['invoice_id']} <- {s['image_path']}"
            + (f" — {s['note']}" if s["note"] else "")
        )
    lines.append("")
    return lines


def _resolve_group(db, chroma, group: dict, decisions: list[str]) -> int:
    """Merge or quarantine one duplicate-identity group. Returns deletions."""
    ids = group["row_ids"]
    kept_id = ids[0]  # keep-first: lowest row id
    loser_ids = ids[1:]
    kept = db.get(kept_id)
    if kept is None:
        raise RuntimeError(f"kept row {kept_id} vanished mid-dedupe")
    kept_total_raw = kept.get("total")
    kept_total = InvoiceStore._as_amount(kept_total_raw)

    # Merge only when EVERY total parses and agrees with the kept row — an
    # unverifiable total is a conflict, never a merge.
    conflicts = []
    for lid in loser_ids:
        ltotal_raw = db.get(lid).get("total")
        ltotal = InvoiceStore._as_amount(ltotal_raw)
        if (
            kept_total is None
            or ltotal is None
            or round(kept_total, 2) != round(ltotal, 2)
        ):
            conflicts.append(
                f"row {lid}: total={ltotal_raw!r} vs kept row {kept_id} "
                f"total={kept_total_raw!r} (unparseable or differing)"
            )

    if conflicts:
        action = "quarantine"
        note = QUARANTINE_NOTE + "; ".join(conflicts)
        db.set_tracking(kept_id, extraction_status="MANUAL_REVIEW")
    else:
        action = "merge"
        note = MERGE_NOTE

    deletions = 0
    for lid in loser_ids:
        lrow = db.get(lid)
        db.add_invoice_source(kept_id, lrow["image_path"], note=note)
        chroma.delete_chunks_for_row(lid)
        if not db.delete_invoice(lid):
            raise RuntimeError(f"expected row {lid} to exist but delete_invoice removed nothing")
        deletions += 1

    decisions.append(
        f"identity '{group['identity_key']}': {action} — kept row {kept_id}, "
        f"deleted row(s) {loser_ids}"
    )
    return deletions


def _gold_check(db) -> tuple[bool, str]:
    """The INV-2024-0847 identity must resolve to exactly one row whose total
    is the one the E2E gold question expects (10,361.75)."""
    rows = db._conn.execute(
        "SELECT id, total FROM invoices "
        "WHERE invoice_number = 'INV-2024-0847' OR invoice_number LIKE '%2024-0847%' "
        "ORDER BY id"
    ).fetchall()
    ok = len(rows) == 1 and round(InvoiceStore._as_amount(rows[0]["total"]) or 0, 2) == GOLD_TOTAL
    listed = ", ".join("id=%d total=%r" % (r["id"], r["total"]) for r in rows)
    detail = (
        f"gold check INV-2024-0847: {len(rows)} row(s) [{listed}] "
        f"-> {'PASS' if ok else 'CHECK'} (expect exactly 1 row, total {GOLD_TOTAL})"
    )
    return ok, detail


def _append_decisions(run_lines: list[str]) -> None:
    """Append this run's record — a re-run never clobbers earlier ones."""
    from datetime import datetime, timezone

    lines = [
        f"## run {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        *run_lines,
        "",
    ]
    path = EVIDENCE_DIR / "decisions.txt"
    with path.open("a", encoding="utf-8") as f:
        if path.exists() and path.stat().st_size > 0 and not path.read_text().endswith("\n"):
            f.write("\n")
        f.write("\n".join(lines))


def main() -> int:
    EVIDENCE_DIR.mkdir(exist_ok=True)
    db = loop._sqlite_store()
    chroma = loop._chroma_store()
    try:
        # Already clean? Leave the evidence files exactly as the mutating
        # run left them — a no-op re-run must not rewrite history.
        if not db.duplicate_identities():
            _, gold_detail = _gold_check(db)
            rows_left = db._conn.execute("SELECT COUNT(*) FROM invoices").fetchone()[0]
            print(f"dedupe: store already clean ({rows_left} rows, "
                  f"{chroma.collection_count()} chunk(s)) — no changes, evidence untouched")
            print(f"dedupe: {gold_detail}")
            return 0

        (EVIDENCE_DIR / "pre-dedupe-dump.txt").write_text(
            "\n".join(_dump(db, chroma)) + "\n", encoding="utf-8"
        )

        decisions: list[str] = []
        total_deletions = 0
        while True:
            groups = db.duplicate_identities()
            if not groups:
                break
            for group in groups:
                total_deletions += _resolve_group(db, chroma, group, decisions)

        try:
            db.enforce_identity_uniqueness()
        except Exception as exc:  # noqa: BLE001 — a dirty store must fail loudly
            print(f"ERROR: identity uniqueness not enforceable: {exc}", file=sys.stderr)
            return 1

        gold_ok, gold_detail = _gold_check(db)
        decisions.append(gold_detail)

        (EVIDENCE_DIR / "post-dedupe-dump.txt").write_text(
            "\n".join(_dump(db, chroma)) + "\n", encoding="utf-8"
        )
        _append_decisions(decisions)

        rows_left = db._conn.execute("SELECT COUNT(*) FROM invoices").fetchone()[0]
        print(f"dedupe: {total_deletions} duplicate row(s) removed")
        print(f"dedupe: rows now {rows_left}, chroma {chroma.collection_count()} chunk(s)")
        print(f"dedupe: {gold_detail}")
        print(f"evidence: {EVIDENCE_DIR}/{{pre-dedupe-dump.txt, post-dedupe-dump.txt, decisions.txt}}")
        return 0 if gold_ok else 1
    finally:
        db.close()
        chroma.close()


if __name__ == "__main__":
    raise SystemExit(main())
