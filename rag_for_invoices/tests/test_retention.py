"""Retention and erasure (P4.2) — offline.

Real ``InvoiceStore``/``ChromaStore`` under the ``storage`` harness
(tmp_path, fake embeddings), a real outbox layout under ``tmp_path``, and
``main.main()`` driven with a pinned argv — ``DATA_DIR`` redirects the
runtime dirs at call time, so the CLI tests never touch the install.
No Ollama, no Langfuse, no network.

Covered:
    * erase by invoice number: row + chunks + every produced file gone,
      the source image itself left alone (it is the operator's input,
      not our output), evidence complete in the result
    * erase by image hash: the tracking book resolves the row, the sweep
      takes sibling artifacts that do not hash-match, and a row-less
      file match still erases (found = files went)
    * nothing matched -> ``found`` is False; the CLI exits 1 on that
      (erasing a typo'd identifier and reporting success is the
      dangerous outcome)
    * the erasure is itself audited: one ``erase`` line with the exact
      fields, including the ``found: false`` line for a missed target
    * ``prune_before`` drops strictly-older attempt rows and keeps the
      cutoff day
    * ``archive_old_outbox`` moves only day-dirs strictly older than the
      cutoff, leaves quarantine / unnamed dirs / the cutoff day alone,
      merges into an existing archive, and is a no-op on re-run
    * ``RETENTION_DAYS=0`` is an explicit opt-out, reported as such
    * CLI exit codes: 0 found, 1 nothing matched / archive failure
      (still audited), 2 blank erase target
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

import rag_for_invoices.main as cli
from rag_for_invoices import retention
from rag_for_invoices.ingestion.invoice_json import Invoice
from rag_for_invoices.ingestion.preprocessing.attempt_store import AttemptStore
from rag_for_invoices.observability import iter_events


# -- seeding helpers ----------------------------------------------------


def _invoice(number: str = "INV-2026-0001") -> dict:
    return Invoice(
        invoice_number=number,
        invoice_date="2026-01-15",
        currency="EUR",
        total=1234.56,
        line_items=[],
    ).model_dump()


def _seed_row(storage, *, number: str = "INV-2026-0001", source=None) -> tuple[int, int]:
    """One row + its chunks, the way the finalize path leaves them.

    ``source`` defaults to a nonexistent path (the row-only erasure case);
    pass a real file to exercise the artifact sweep. Returns (row_id, n_chunks)."""
    row_id = storage.sqlite().upsert_invoice(_invoice(number), source or "/seed/acme.png")
    n = storage.chroma().add_chunks(
        row_id, f"Invoice {number}: wiring, two rolls, total 1234.56 EUR"
    )
    return row_id, n


def _seed_attempts(db_path: Path, stamps: list[date]) -> None:
    """Attempt rows with caller-controlled dates (schema via the store)."""
    store = AttemptStore(db_path)
    for i, stamp in enumerate(stamps, start=1):
        key = f"img{i}"
        store.record_attempt(key, 1, 1, {}, 0.9, {}, "kept", None)
        # AttemptStore stores keys as resolved absolute paths — the UPDATE
        # must target the stored form, or it silently matches nothing.
        store._conn.execute(
            "UPDATE preprocessing_attempts SET created_at = ? WHERE image_key = ?",
            (stamp.isoformat(), str(Path(key).resolve())),
        )
    store._conn.commit()
    store.close()


def _prune_lines() -> list[dict]:
    return [e for e in iter_events() if e["kind"] == "prune"]


def _erase_lines() -> list[dict]:
    return [e for e in iter_events() if e["kind"] == "erase"]


# -- pure helpers -------------------------------------------------------


def test_is_image_hash_accepts_64_hex_case_insensitive_with_whitespace():
    digest = "a" * 64
    assert retention.is_image_hash(digest)
    assert retention.is_image_hash(digest.upper())
    assert retention.is_image_hash(f"  {digest}\n")


def test_is_image_hash_rejects_wrong_length_and_non_hex():
    assert not retention.is_image_hash("a" * 63)
    assert not retention.is_image_hash("a" * 65)
    assert not retention.is_image_hash("g" * 64)
    assert not retention.is_image_hash("INV-2026-0001")
    assert not retention.is_image_hash("")


def test_sha256_of_matches_the_reference_digest(tmp_path):
    import hashlib

    f = tmp_path / "img.png"
    f.write_bytes(b"invoice-pixels")
    assert retention.sha256_of(f) == hashlib.sha256(b"invoice-pixels").hexdigest()


def test_retention_cutoff_horizon_and_explicit_today():
    assert retention.retention_cutoff(0) == date.today()
    assert retention.retention_cutoff(90) == date.today() - timedelta(days=90)
    assert retention.retention_cutoff(30, date(2026, 1, 31)) == date(2026, 1, 1)


def test_retention_cutoff_rejects_a_negative_horizon():
    with pytest.raises(ValueError):
        retention.retention_cutoff(-1)


def test_in_place_artifacts_name_the_json_md_html_siblings(tmp_path):
    src = tmp_path / "acme.png"
    assert retention.in_place_artifacts(src) == [
        tmp_path / "acme.json",
        tmp_path / "acme.md",
        tmp_path / "acme.html",
    ]


# -- outbox artifact discovery ------------------------------------------


def test_outbox_artifacts_find_live_archived_and_quarantine_copies(tmp_path):
    outbox = tmp_path / "outbox"
    day = outbox / "2026-01-10"
    day.mkdir(parents=True)
    orig = day / "acme_original.png"
    proc = day / "acme_processed.png"
    md = day / "acme_2026-01-10-091500_invoice.md"
    orig.write_bytes(b"o")
    proc.write_bytes(b"p")
    md.write_text("md")
    (outbox / "quarantine").mkdir()
    q = outbox / "quarantine" / "acme.png"
    q.write_bytes(b"q")
    (outbox / "quarantine" / "resolved").mkdir()
    qres = outbox / "quarantine" / "resolved" / "acme.png"
    qres.write_bytes(b"q")
    (outbox / "archive" / "2025-12-01").mkdir(parents=True)
    arch = outbox / "archive" / "2025-12-01" / "acme_2025-12-01-000000_invoice.md"
    arch.write_text("old md")

    found = retention.outbox_artifacts("acme", ".png", outbox)
    assert found == sorted({orig, proc, md, q, qres, arch})


def test_outbox_artifacts_return_only_files_that_exist(tmp_path):
    outbox = tmp_path / "outbox"
    day = outbox / "2026-01-10"
    day.mkdir(parents=True)
    orig = day / "acme_original.png"
    orig.write_bytes(b"o")

    found = retention.outbox_artifacts("acme", ".png", outbox)
    # The day-dir rules would also predict _processed and the quarantine
    # copy — neither exists, so neither is reported as "removed".
    assert found == [orig]


# -- erase by invoice number ---------------------------------------------


def test_erase_by_number_removes_row_chunks_and_every_produced_file(storage, tmp_path):
    outbox = tmp_path / "outbox"
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    source = src_dir / "acme.png"
    source.write_bytes(b"pixels")
    (src_dir / "acme.json").write_text("{}")
    (src_dir / "acme.md").write_text("md")

    day = outbox / "2026-01-10"
    day.mkdir(parents=True)
    (day / "acme_original.png").write_bytes(b"pixels")
    (day / "acme_processed.png").write_bytes(b"processed")
    (day / "acme_2026-01-10-091500_invoice.md").write_text("md")

    (outbox / "quarantine").mkdir()
    (outbox / "quarantine" / "acme.png").write_bytes(b"pixels")
    (outbox / "quarantine" / "resolved").mkdir()
    (outbox / "quarantine" / "resolved" / "acme.png").write_bytes(b"pixels")

    row_id, chunks = _seed_row(storage, source=source)

    result = retention.erase_target("INV-2026-0001", storage.sqlite(), storage.chroma(), outbox)

    assert result.target_kind == "invoice_number"
    assert result.target == "INV-2026-0001"
    assert result.invoice_number == "INV-2026-0001"
    assert result.row_id == row_id
    assert result.row_deleted is True
    assert result.chunks_deleted == chunks
    assert result.found is True
    assert set(result.files_removed) == {
        src_dir / "acme.json",
        src_dir / "acme.md",
        day / "acme_original.png",
        day / "acme_processed.png",
        day / "acme_2026-01-10-091500_invoice.md",
        outbox / "quarantine" / "acme.png",
        outbox / "quarantine" / "resolved" / "acme.png",
    }

    # Every deletion actually landed.
    assert storage.sqlite().find_by_invoice_number("INV-2026-0001") is None
    assert storage.chroma().collection_count() == 0
    assert not (src_dir / "acme.json").exists()
    assert not (src_dir / "acme.md").exists()
    assert not any(day.iterdir())
    assert not (outbox / "quarantine" / "acme.png").exists()
    assert not (outbox / "quarantine" / "resolved" / "acme.png").exists()
    # The source image is the operator's input, not our output — it stays.
    assert source.exists()


def test_erase_by_number_with_only_a_row_deletes_row_and_chunks(storage, tmp_path):
    row_id, chunks = _seed_row(storage)  # source path does not exist

    result = retention.erase_target("INV-2026-0001", storage.sqlite(), storage.chroma(), tmp_path / "outbox")

    assert result.found is True
    assert result.row_id == row_id
    assert result.row_deleted is True
    assert result.chunks_deleted == chunks
    assert result.files_removed == []
    assert storage.sqlite().find_by_invoice_number("INV-2026-0001") is None
    assert storage.chroma().collection_count() == 0


def test_erase_by_number_matches_exactly_never_by_prefix(storage, tmp_path):
    _seed_row(storage)

    # INV-2026-0001 is seeded; the longer number must not resolve to it.
    result = retention.erase_target("INV-2026-00010", storage.sqlite(), storage.chroma(), tmp_path / "outbox")
    assert result.found is False
    assert storage.sqlite().find_by_invoice_number("INV-2026-0001") is not None


def test_erase_unknown_invoice_number_matches_nothing(storage, tmp_path):
    result = retention.erase_target("INV-NOSUCH", storage.sqlite(), storage.chroma(), tmp_path / "outbox")
    assert result.found is False
    assert result.row_id is None
    assert result.row_deleted is False
    assert result.chunks_deleted == 0
    assert result.files_removed == []


# -- erase by image hash ---------------------------------------------------


def test_erase_by_hash_resolves_row_and_sweeps_all_siblings(storage, tmp_path):
    outbox = tmp_path / "outbox"
    day = outbox / "2026-01-10"
    day.mkdir(parents=True)
    original = day / "acme_original.png"
    original.write_bytes(b"unique-pixels")
    processed = day / "acme_processed.png"
    processed.write_bytes(b"processed-copy")  # different bytes: not a hash match
    md = day / "acme_2026-01-10-091500_invoice.md"
    md.write_text("md")
    (outbox / "quarantine").mkdir()
    q = outbox / "quarantine" / "acme.png"
    q.write_bytes(b"quarantine-copy")  # different bytes: not a hash match

    row_id, chunks = _seed_row(storage)
    # The tracking book is the only record of where produced files live —
    # the row's image_path is the pre-move source location.
    storage.sqlite().set_tracking(row_id, original_path=str(original))

    digest = retention.sha256_of(original)
    result = retention.erase_target(digest, storage.sqlite(), storage.chroma(), outbox)

    assert result.target_kind == "image_hash"
    assert result.found is True
    assert result.row_id == row_id
    assert result.invoice_number == "INV-2026-0001"
    assert result.row_deleted is True
    assert result.chunks_deleted == chunks
    assert set(result.files_removed) == {original, processed, md, q}

    assert storage.sqlite().find_by_invoice_number("INV-2026-0001") is None
    assert storage.chroma().collection_count() == 0
    assert not any(day.iterdir())
    assert not q.exists()


def test_erase_by_hash_is_case_insensitive_in_the_token(storage, tmp_path):
    outbox = tmp_path / "outbox"
    day = outbox / "2026-01-10"
    day.mkdir(parents=True)
    original = day / "acme_original.png"
    original.write_bytes(b"unique-pixels")

    row_id, _ = _seed_row(storage)
    storage.sqlite().set_tracking(row_id, original_path=str(original))

    digest = retention.sha256_of(original).upper()
    result = retention.erase_target(digest, storage.sqlite(), storage.chroma(), outbox)

    assert result.found is True
    assert result.row_deleted is True
    assert original in result.files_removed


def test_erase_by_hash_with_no_row_still_removes_files_and_reports_found(storage, tmp_path):
    outbox = tmp_path / "outbox"
    day = outbox / "2026-01-10"
    day.mkdir(parents=True)
    original = day / "acme_original.png"
    original.write_bytes(b"unique-pixels")

    digest = retention.sha256_of(original)
    result = retention.erase_target(digest, storage.sqlite(), storage.chroma(), outbox)

    # Files went -> this was a real erasure, not a miss.
    assert result.found is True
    assert result.row_id is None
    assert result.row_deleted is False
    assert result.chunks_deleted == 0
    assert result.files_removed == [original]
    assert not original.exists()


def test_erase_unknown_hash_matches_nothing(storage, tmp_path):
    digest = "b" * 64
    result = retention.erase_target(digest, storage.sqlite(), storage.chroma(), tmp_path / "outbox")
    assert result.found is False
    assert result.files_removed == []


# -- the audit trail itself ------------------------------------------------


def test_log_erasure_writes_one_line_with_the_full_evidence(event_log):
    result = retention.ErasureResult(
        "INV-2026-0001", "invoice_number", 7, "INV-2026-0001",
        True, 3, [Path("/outbox/2026-01-10/acme_original.png")],
    )
    retention.log_erasure(result)

    lines = _erase_lines()
    assert len(lines) == 1
    line = lines[0]
    assert line["target"] == "INV-2026-0001"
    assert line["target_kind"] == "invoice_number"
    assert line["row_id"] == 7
    assert line["invoice_number"] == "INV-2026-0001"
    assert line["row_deleted"] is True
    assert line["chunks_deleted"] == 3
    assert line["files_removed"] == ["/outbox/2026-01-10/acme_original.png"]
    assert line["found"] is True


def test_log_prune_writes_one_line_with_the_counts(event_log):
    retention.log_prune(date(2025, 11, 7), 90, 4, 2)

    lines = _prune_lines()
    assert len(lines) == 1
    line = lines[0]
    assert line["cutoff"] == "2025-11-07"
    assert line["retention_days"] == 90
    assert line["attempts_pruned"] == 4
    assert line["archived_files"] == 2


# -- attempts pruning -------------------------------------------------------


def test_prune_before_drops_strictly_older_rows_and_keeps_the_cutoff_day(tmp_path):
    store = AttemptStore(tmp_path / "attempts.sqlite")
    today = date.today()
    old = today - timedelta(days=100)
    on_cutoff = today - timedelta(days=90)
    for i, stamp in enumerate((old, on_cutoff, today), start=1):
        key = f"img{i}"
        store.record_attempt(key, 1, 1, {}, 0.9, {}, "kept", None)
        store._conn.execute(
            "UPDATE preprocessing_attempts SET created_at = ? WHERE image_key = ?",
            (stamp.isoformat(), str(Path(key).resolve())),
        )
    store._conn.commit()

    assert store.prune_before(on_cutoff) == 1

    remaining = sorted(
        r["created_at"] for r in store._conn.execute("SELECT created_at FROM preprocessing_attempts")
    )
    assert remaining == [on_cutoff.isoformat(), today.isoformat()]
    store.close()


# -- outbox archiving --------------------------------------------------------


def test_archive_moves_only_day_dirs_strictly_older_than_cutoff(tmp_path):
    outbox = tmp_path / "outbox"
    old_day = (date.today() - timedelta(days=100)).isoformat()
    new_day = (date.today() - timedelta(days=5)).isoformat()
    old_dir = outbox / old_day
    old_dir.mkdir(parents=True)
    (old_dir / "acme_original.png").write_bytes(b"old")
    (old_dir / "acme_2026-01-01-000000_invoice.md").write_text("old md")
    new_dir = outbox / new_day
    new_dir.mkdir(parents=True)
    (new_dir / "fresh_original.png").write_bytes(b"new")

    cutoff = date.today() - timedelta(days=30)
    moved = retention.archive_old_outbox(outbox, cutoff)

    archive = outbox / "archive" / old_day
    assert sorted(moved) == sorted([
        archive / "acme_original.png",
        archive / "acme_2026-01-01-000000_invoice.md",
    ])
    assert all(p.exists() for p in moved)
    assert not old_dir.exists()  # emptied and removed
    assert (new_dir / "fresh_original.png").exists()  # within the horizon


def test_archive_keeps_the_cutoff_day_itself(tmp_path):
    outbox = tmp_path / "outbox"
    day = (date.today() - timedelta(days=30)).isoformat()
    old_dir = outbox / day
    old_dir.mkdir(parents=True)
    (old_dir / "acme_original.png").write_bytes(b"boundary")

    moved = retention.archive_old_outbox(outbox, date.today() - timedelta(days=30))

    assert moved == []
    assert (old_dir / "acme_original.png").exists()


def test_archive_never_touches_quarantine_or_unnamed_dirs(tmp_path):
    outbox = tmp_path / "outbox"
    old_day = (date.today() - timedelta(days=100)).isoformat()
    old_dir = outbox / old_day
    old_dir.mkdir(parents=True)
    (old_dir / "acme_original.png").write_bytes(b"old")

    (outbox / "quarantine").mkdir()
    held = outbox / "quarantine" / "held.png"
    held.write_bytes(b"unresolved")
    scratch = outbox / "scratch" / "notes.txt"
    scratch.parent.mkdir()
    scratch.write_text("operator notes")

    moved = retention.archive_old_outbox(outbox, date.today() - timedelta(days=30))

    assert len(moved) == 1
    assert held.exists()  # the review queue is never emptied by retention
    assert scratch.exists()  # non-ISO entries are skipped, not guessed at


def test_archive_merges_into_an_existing_archive_dir(tmp_path):
    outbox = tmp_path / "outbox"
    old_day = (date.today() - timedelta(days=100)).isoformat()
    old_dir = outbox / old_day
    old_dir.mkdir(parents=True)
    (old_dir / "acme_original.png").write_bytes(b"old")
    archive = outbox / "archive" / old_day
    archive.mkdir(parents=True)
    (archive / "earlier_invoice.md").write_text("pre-existing")

    moved = retention.archive_old_outbox(outbox, date.today() - timedelta(days=30))

    assert moved == [archive / "acme_original.png"]
    assert (archive / "earlier_invoice.md").exists()


def test_archive_second_run_is_a_noop(tmp_path):
    outbox = tmp_path / "outbox"
    old_day = (date.today() - timedelta(days=100)).isoformat()
    old_dir = outbox / old_day
    old_dir.mkdir(parents=True)
    (old_dir / "acme_original.png").write_bytes(b"old")
    cutoff = date.today() - timedelta(days=30)

    first = retention.archive_old_outbox(outbox, cutoff)
    second = retention.archive_old_outbox(outbox, cutoff)

    assert len(first) == 1
    assert second == []


# -- CLI -------------------------------------------------------------------


def test_cli_erase_json_reports_evidence_and_exits_zero(
    storage, tmp_path, monkeypatch, capsys, event_log
):
    data = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data))
    inbox = data / "inbox"
    inbox.mkdir(parents=True)
    source = inbox / "acme.png"
    source.write_bytes(b"pixels")
    (inbox / "acme.json").write_text("{}")  # in-place sibling

    outbox = data / "outbox"
    day = outbox / "2026-01-10"
    day.mkdir(parents=True)
    (day / "acme_original.png").write_bytes(b"pixels")
    (day / "acme_2026-01-10-091500_invoice.md").write_text("md")

    row_id, chunks = _seed_row(storage, source=source)

    rc = cli.main(["erase", "INV-2026-0001", "--json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["found"] is True
    assert payload["target_kind"] == "invoice_number"
    assert payload["row_id"] == row_id
    assert payload["invoice_number"] == "INV-2026-0001"
    assert payload["row_deleted"] is True
    assert payload["chunks_deleted"] == chunks
    assert sorted(payload["files_removed"]) == sorted([
        str(inbox / "acme.json"),
        str(day / "acme_original.png"),
        str(day / "acme_2026-01-10-091500_invoice.md"),
    ])

    # The erasure itself is the audit line.
    lines = _erase_lines()
    assert len(lines) == 1
    assert lines[0]["found"] is True
    assert lines[0]["invoice_number"] == "INV-2026-0001"


def test_cli_erase_unknown_target_exits_one_and_still_logs_the_miss(
    storage, tmp_path, monkeypatch, capsys, event_log
):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))

    rc = cli.main(["erase", "INV-NOSUCH", "--json"])

    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["found"] is False
    assert payload["row_id"] is None
    assert payload["files_removed"] == []
    # Even a miss is audited — "operator typed a wrong number" is evidence.
    lines = _erase_lines()
    assert len(lines) == 1
    assert lines[0]["found"] is False


def test_cli_erase_blank_target_is_a_usage_error():
    assert cli.main(["erase", "   "]) == 2


def test_cli_prune_prunes_attempts_archives_old_day_dirs_and_logs_the_run(
    tmp_path, monkeypatch, capsys, event_log
):
    data = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setenv("RETENTION_DAYS", "30")

    outbox = data / "outbox"
    old_day = (date.today() - timedelta(days=100)).isoformat()
    new_day = (date.today() - timedelta(days=5)).isoformat()
    old_dir = outbox / old_day
    old_dir.mkdir(parents=True)
    (old_dir / "acme_original.png").write_bytes(b"old")
    (old_dir / "acme_2026-01-01-000000_invoice.md").write_text("old md")
    new_dir = outbox / new_day
    new_dir.mkdir(parents=True)
    (new_dir / "fresh_original.png").write_bytes(b"new")
    (outbox / "quarantine").mkdir()
    (outbox / "quarantine" / "held.png").write_bytes(b"unresolved")

    _seed_attempts(
        data / "db" / "attempts.sqlite",
        [date.today() - timedelta(days=120), date.today()],
    )

    rc = cli.main(["prune", "--json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["retention_days"] == 30
    assert payload["cutoff"] == (date.today() - timedelta(days=30)).isoformat()
    assert payload["attempts_pruned"] == 1
    assert payload["archived_files"] == 2

    # Files landed in the archive; the recent and the queue stayed put.
    archive = outbox / "archive" / old_day
    assert (archive / "acme_original.png").exists()
    assert (archive / "acme_2026-01-01-000000_invoice.md").exists()
    assert not old_dir.exists()
    assert (new_dir / "fresh_original.png").exists()
    assert (outbox / "quarantine" / "held.png").exists()

    # The run is audited with what actually happened.
    lines = _prune_lines()
    assert len(lines) == 1
    assert lines[0]["attempts_pruned"] == 1
    assert lines[0]["archived_files"] == 2
    assert lines[0]["retention_days"] == 30


def test_cli_prune_second_run_is_a_noop(tmp_path, monkeypatch, capsys, event_log):
    data = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setenv("RETENTION_DAYS", "30")
    outbox = data / "outbox"
    old_day = (date.today() - timedelta(days=100)).isoformat()
    old_dir = outbox / old_day
    old_dir.mkdir(parents=True)
    (old_dir / "acme_original.png").write_bytes(b"old")

    rc_first = cli.main(["prune", "--json"])
    assert rc_first == 0
    first = json.loads(capsys.readouterr().out)
    assert first["archived_files"] == 1

    rc_second = cli.main(["prune", "--json"])
    assert rc_second == 0
    second = json.loads(capsys.readouterr().out)
    assert second["archived_files"] == 0
    assert second["attempts_pruned"] == 0


def test_cli_prune_archive_failure_still_logs_the_run_and_exits_one(
    tmp_path, monkeypatch, capsys, event_log
):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RETENTION_DAYS", "30")

    def boom(*_args, **_kwargs):
        raise OSError("disk is on fire")

    monkeypatch.setattr(retention, "archive_old_outbox", boom)

    rc = cli.main(["prune", "--json"])

    assert rc == 1
    assert "prune failed during archive" in capsys.readouterr().err
    # The attempts were pruned before the failure — the audit line says so.
    lines = _prune_lines()
    assert len(lines) == 1
    assert lines[0]["attempts_pruned"] == 0
    assert lines[0]["archived_files"] == 0


def test_cli_prune_disabled_is_a_reported_noop(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RETENTION_DAYS", "0")

    rc = cli.main(["prune", "--json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "disabled": True,
        "retention_days": 0,
        "attempts_pruned": 0,
        "archived_files": 0,
    }
    # Explicit opt-out is not a failed run.
    assert _prune_lines() == []
