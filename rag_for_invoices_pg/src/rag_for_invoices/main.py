"""rag-for-invoices command line: chat with the invoice store, run the extraction batch.

    rag-for-invoices chat "What did Nordwind charge in March?" [--session ID]
    rag-for-invoices process-inbox [--json]
    rag-for-invoices reprocess <image> [--json]
    rag-for-invoices quarantine-list [--json]
    rag-for-invoices erase <invoice_number | image_hash> [--json]
    rag-for-invoices prune [--json]
    rag-for-invoices gate-audit [--json]

All commands resolve the rest (models, directories, cutoffs) from the
environment and the project ``.env`` (see ``config.py``).

Exit codes: 0 = done — including a batch with image-level crashes (the
report is still printed, so nothing is hidden) and an empty review queue;
1 = chat failure, a missing inbox, a missing reprocess target, a
reprocess cycle that errored, an erase target that matched nothing, or a
failed prune run; 2 = command-line usage error (argparse, or a blank
erase target).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import sys
import time
from pathlib import Path


def _report_text(report: dict) -> str:
    """Human-readable rendering of the ``process_inbox`` batch report."""
    if "error" in report:
        return f"inbox batch error: {report['error']}"

    results = report.get("results", [])
    errors = report.get("errors", [])
    lines = [f"processed {report.get('processed', 0)} image(s) from {report.get('inbox', '?')}"]

    if results:
        name_w = max(len(Path(r["image"]).name) for r in results)
        for r in results:
            name = Path(r["image"]).name
            best = r.get("best") or {}
            score = best.get("score")
            score_txt = f"{score:.3f}" if isinstance(score, (int, float)) else "-"
            lines.append(
                f"  {name.ljust(name_w)}  {str(best.get('outcome', '?')):<15} "
                f"score={score_txt}  row={r.get('row_id')}  "
                f"{r.get('chunks', 0)} chunk(s)  status={r.get('extraction_status', '-')}"
            )

    if errors:
        lines.append("")
        lines.append(f"{len(errors)} image(s) failed and remain in the inbox:")
        for e in errors:
            lines.append(f"  {Path(e['image']).name}: {e['error']}")

    return "\n".join(lines)


def _chat(question: str, session_id: str | None) -> int:
    from rag_for_invoices import agent  # lazy: --help stays light, errors stay sharp

    try:
        answer = agent.chat(question, session_id=session_id)
    except Exception as exc:  # noqa: BLE001 - CLI boundary: report, don't re-raise
        print(f"chat failed: {exc}", file=sys.stderr)
        return 1
    print(answer)
    return 0


@contextlib.contextmanager
def _inbox_lock(inbox_dir, timeout_s: float = 300.0, poll_s: float = 0.1):
    """Single-writer contract (Phase 3 §4): two concurrent ingest runs over
    the same inbox must serialize, never interleave.

    The inbox DIRECTORY is the mutex: `flock(2)` on its open fd, non-
    blocking, polled to a timeout. No lockfile to garbage-collect, no
    stale-fd guessing — the kernel drops the lock when the last fd for
    this open file closes, even if the holder died hard. If the inbox
    does not exist we yield unlocked: `process_inbox` reports the missing
    inbox itself (exit 1), and there is nothing to serialize over yet.
    """
    inbox = Path(inbox_dir)
    fd = None
    if inbox.is_dir():
        deadline = time.monotonic() + timeout_s
        fd = os.open(str(inbox), os.O_RDONLY)
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"another ingestion is holding the inbox "
                            f"({inbox}) and the writer lock was not free "
                            f"within {timeout_s:.0f}s; refusing to start a "
                            "second writer"
                        )
                    time.sleep(poll_s)
        except BaseException:
            os.close(fd)
            raise
    try:
        yield
    finally:
        if fd is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def _process_inbox(as_json: bool) -> int:
    from rag_for_invoices import config
    from rag_for_invoices import server  # lazy, as above

    try:
        with _inbox_lock(config.load_config().inbox_dir):
            report = server.process_inbox()
    except TimeoutError as exc:
        # Lock held: another run is still ingesting. We do NOT start a
        # second writer — fail loud, store stays exactly as it was.
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary: report, don't re-raise
        print(f"inbox batch failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2) if as_json else _report_text(report))

    # A row with extraction_status=ERROR is *data* (printed in the report);
    # a missing inbox or a per-image crash is something the caller must notice.
    if "error" in report or report.get("errors"):
        return 1
    return 0


def _reprocess(image: str, as_json: bool) -> int:
    from rag_for_invoices import config
    from rag_for_invoices.ingestion import loop
    from rag_for_invoices.ingestion.preprocessing.attempt_store import AttemptStore

    cfg = config.load_config()
    target = Path(image).expanduser()
    if not target.exists():
        print(f"image not found: {target}", file=sys.stderr)
        return 1
    # Lock only when we are about to write next to the inbox batch's input:
    # a quarantined or day-dir original does not touch the inbox.
    inside_inbox = target.resolve().is_relative_to(
        Path(cfg.inbox_dir).expanduser().resolve()
    )
    store = AttemptStore()
    try:
        if inside_inbox:
            with _inbox_lock(cfg.inbox_dir):
                report = loop.reprocess(target, store)
        else:
            report = loop.reprocess(target, store)
    except TimeoutError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary: report, don't re-raise
        print(f"reprocess failed: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()

    print(json.dumps(report, indent=2) if as_json else _reprocess_text(report))
    # A spent budget is data (quarantined, in the report); a crash or a
    # failed cycle is something the caller must notice.
    if report.get("extraction_status") == "ERROR":
        return 1
    return 0


def _reprocess_text(report: dict) -> str:
    best = report.get("best") or {}
    lines = [
        f"reprocessed {report.get('original_path', report.get('image', '?'))}",
        f"  cycle:    {report.get('cycle')}",
        f"  best:     attempt {best.get('attempt')}  score {best.get('score')}  "
        f"outcome {best.get('outcome')}",
        f"  status:   {report.get('extraction_status')}",
        f"  row_id:   {report.get('row_id')}",
        f"  chunks:   {report.get('chunks')}",
        f"  disposition: {report.get('disposition', '-')}",
    ]
    if report.get("quarantine"):
        lines.append(f"  quarantined: {report['quarantine']}")
    if report.get("quarantine_resolved"):
        lines.append(f"  resolved:   {report['quarantine_resolved']}  (archived; out of the review queue)")
    return "\n".join(lines)


def _erase(target: str, as_json: bool) -> int:
    from rag_for_invoices import config
    from rag_for_invoices import retention
    from rag_for_invoices.ingestion import loop

    target = target.strip()
    if not target:
        print(
            "erase target is blank — pass an invoice number or a 64-char sha256",
            file=sys.stderr,
        )
        return 2

    cfg = config.load_config()
    # Factory stores, never hand-constructed: the loop's factories are the
    # seam the suite swaps for offline instances, and they hand back
    # per-call temporaries — closing them here would close a store the
    # harness still owns.
    db = loop._sqlite_store()
    chroma = loop._chroma_store()
    try:
        result = retention.erase_target(target, db, chroma, cfg.outbox_dir)
    except Exception as exc:  # noqa: BLE001 - CLI boundary: report, don't re-raise
        print(f"erase failed: {exc}", file=sys.stderr)
        return 1
    retention.log_erasure(result)  # the erasure itself is the audit line

    payload = {
        "target": result.target,
        "target_kind": result.target_kind,
        "row_id": result.row_id,
        "invoice_number": result.invoice_number,
        "row_deleted": result.row_deleted,
        "chunks_deleted": result.chunks_deleted,
        "files_removed": [str(p) for p in result.files_removed],
        "found": result.found,
    }
    if as_json:
        print(json.dumps(payload, indent=2))
    elif result.found:
        print(f"erased {result.target} ({result.target_kind})")
        print(
            f"  row:    {result.row_id}  invoice={result.invoice_number or '-'}  "
            f"deleted={result.row_deleted}"
        )
        print(f"  chunks: {result.chunks_deleted}")
        for p in result.files_removed:
            print(f"  file:   {p}")
    else:
        print(f"no invoice or file matched {target!r} — nothing erased", file=sys.stderr)
    return 0 if result.found else 1


def _prune(as_json: bool) -> int:
    from rag_for_invoices import config
    from rag_for_invoices import retention
    from rag_for_invoices.ingestion.preprocessing.attempt_store import AttemptStore

    cfg = config.load_config()
    days = cfg.retention_days
    if days <= 0:
        # Explicit opt-out (RETENTION_DAYS=0): a no-op that still reports
        # itself, so an operator can tell "disabled" from "ran and found
        # nothing".
        payload = {
            "disabled": True,
            "retention_days": days,
            "attempts_pruned": 0,
            "archived_files": 0,
        }
        print(json.dumps(payload, indent=2) if as_json else "retention disabled (RETENTION_DAYS=0) — nothing pruned")
        return 0

    cutoff = retention.retention_cutoff(days)
    # This one is genuinely ours: built here, closed here.
    store = AttemptStore()
    try:
        attempts_pruned = store.prune_before(cutoff)
    except Exception as exc:  # noqa: BLE001 - CLI boundary: report, don't re-raise
        print(f"prune failed: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()

    try:
        archived = retention.archive_old_outbox(cfg.outbox_dir, cutoff)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        # The attempts were already pruned — the audit line must reflect
        # what actually happened, not pretend the run never ran.
        retention.log_prune(cutoff, days, attempts_pruned, 0)
        print(f"prune failed during archive: {exc}", file=sys.stderr)
        return 1
    retention.log_prune(cutoff, days, attempts_pruned, len(archived))

    payload = {
        "cutoff": cutoff.isoformat(),
        "retention_days": days,
        "attempts_pruned": attempts_pruned,
        "archived_files": len(archived),
    }
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"retention run: cutoff {cutoff} (keeping the cutoff day and newer)")
        print(f"  attempts pruned: {attempts_pruned}")
        print(f"  outbox archived: {len(archived)} file(s) -> outbox/archive/")
        for p in archived:
            print(f"    - {p}")
    return 0


def _quarantine_list(as_json: bool) -> int:
    from rag_for_invoices import config
    from rag_for_invoices.ingestion import loop
    from rag_for_invoices.ingestion.preprocessing.attempt_store import AttemptStore

    cfg = config.load_config()
    store = AttemptStore()
    try:
        queue = loop.quarantine_list(store, cfg.outbox_dir)
    finally:
        store.close()

    if as_json:
        print(json.dumps(queue, indent=2))
        return 0
    jobs = queue.get("jobs", [])
    files = queue.get("files", [])
    resolved = queue.get("resolved", [])
    if not jobs and not files:
        print("review queue is empty — nothing needs a human.")
        if resolved:
            print(f"  (resolved archive: {', '.join(resolved)})")
        return 0
    print(f"review queue ({len(jobs)} job row(s), {len(files)} quarantined file(s)):")
    for job in jobs:
        print(f"  {job['state']:<14} {job['image']}  (updated {job['updated_at']})")
        if job.get("detail"):
            print(f"      note: {job['detail']}")
    for name in files:
        print(f"  quarantined  {name}")
    if resolved:
        print(f"  (resolved archive: {', '.join(resolved)})")
    print(f"  quarantine dir: {queue['quarantine_dir']}")
    return 0


def _gate_audit(as_json: bool) -> int:
    from rag_for_invoices.ingestion import loop

    # Factory store, never closed by us: the conftest harness may still
    # own the shared instance behind that factory.
    db = loop._sqlite_store()
    try:
        events = db.query_gate_events()
    except Exception as exc:  # noqa: BLE001 - CLI boundary: report, don't re-raise
        print(f"gate-audit failed: {exc}", file=sys.stderr)
        return 1

    if as_json:
        print(json.dumps(events, indent=2))
        return 0
    if not events:
        print("no gate events recorded yet.")
        return 0
    for e in events:
        rail = f" rail={e['rail']}" if e.get("rail") else ""
        reason = f" — {e['reason']}" if e.get("reason") else ""
        text = (e.get("text_excerpt") or "").strip().replace("\n", " ")
        text = text if len(text) <= 60 else text[:57] + "..."
        print(f"  {e['created_at']}  [{e['gate']:<12}] {e['verdict']:<7}")
        print(f"      who={e['who']}{rail}{reason}  model={e.get('model') or '-'}")
        if text:
            print(f"      text={text!r}")
    print(f"{len(events)} event(s), newest first.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-for-invoices",
        description="Local RAG invoice assistant: chat about ingested invoices, or run the extraction batch.",
    )
    sub = parser.add_subparsers(dest="command", required=True, title="commands")

    chat = sub.add_parser("chat", help="ask one question about the ingested invoices")
    chat.add_argument(
        "question",
        help="the question to ask, e.g. 'What did Nordwind charge in March?'",
    )
    chat.add_argument(
        "--session",
        metavar="ID",
        default=None,
        help="stable Langfuse session ID (default: a fresh one per call)",
    )

    batch = sub.add_parser(
        "process-inbox",
        help="run the unattended inbox -> outbox extraction batch over every image",
    )
    batch.add_argument(
        "--json",
        action="store_true",
        help="print the raw JSON batch report (for scripts and the E2E transcript)",
    )

    reprocess = sub.add_parser(
        "reprocess",
        help="re-run one image through a full extraction cycle "
        "(inbox error, quarantined original, or day-dir original)",
    )
    reprocess.add_argument(
        "image",
        help="path to the image to reprocess",
    )
    reprocess.add_argument(
        "--json",
        action="store_true",
        help="print the raw JSON report (for scripts and the E2E transcript)",
    )

    erase = sub.add_parser(
        "erase",
        help="erase one invoice everywhere: the row, its chunks, and every "
        "file we produced for it (the erasure is logged)",
    )
    erase.add_argument(
        "target",
        help="the invoice number (e.g. INV-2026-0576) or the 64-char sha256 "
        "of the source image",
    )
    erase.add_argument(
        "--json",
        action="store_true",
        help="print the raw JSON result (for scripts and the E2E transcript)",
    )

    prune = sub.add_parser(
        "prune",
        help="retention job: prune attempts older than RETENTION_DAYS and "
        "move old outbox day-dirs to outbox/archive/",
    )
    prune.add_argument(
        "--json",
        action="store_true",
        help="print the raw JSON report (for scripts and the E2E transcript)",
    )

    queue = sub.add_parser(
        "quarantine-list",
        help="list the review queue: terminal job rows + quarantined originals",
    )
    queue.add_argument(
        "--json",
        action="store_true",
        help="print the raw JSON queue (for scripts and the E2E transcript)",
    )

    gate_audit = sub.add_parser(
        "gate-audit",
        help="show the guardrail decision audit trail (P4.3), newest first",
    )
    gate_audit.add_argument(
        "--json",
        action="store_true",
        help="print the raw JSON events (for scripts and the E2E transcript)",
    )

    args = parser.parse_args(argv)
    if args.command == "chat":
        return _chat(args.question, args.session)
    if args.command == "process-inbox":
        return _process_inbox(args.json)
    if args.command == "reprocess":
        return _reprocess(args.image, args.json)
    if args.command == "erase":
        return _erase(args.target, args.json)
    if args.command == "prune":
        return _prune(args.json)
    if args.command == "gate-audit":
        return _gate_audit(args.json)
    return _quarantine_list(args.json)
