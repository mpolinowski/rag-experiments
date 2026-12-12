"""P3.7 — the durable job queue: JobStore, settle/quarantine, reprocess, CLI.

``JobStore`` tracks each image's run state (QUEUED → EXTRACTING → SCORING →
FINALIZING → MANUAL_REVIEW/ERRORED) in SQLite next to the attempt store, so a
crashed batch or reprocess never leaves a dangling open job; ``_settle_job``
decides which finished runs a human must look at, quarantines the source
bytes for review, and cleans the row for the ones that didn't.

Fully offline: the ``conftest.py`` autouse fixtures swap the embedding seam
for ``FakeEmbeddings``, point the loop's store factories at per-test
tmp_path DBs, strip the Langfuse keys, and short-circuit the guardrails gate
so the ``nemoguardrails`` import never fires. The OCR engine is mocked at the
``generate`` seam; the engine itself is only monkeypatched where a crash is
the behavior under test.

Covers:
- ``JobStore``: upsert / set_state / finish / remove / get / list /
  counts / snapshot, the hook closure, and the terminal-only ``finish``.
- ``loop._settle_job``: the needs-review matrix and the kept-previous
  override.
- ``loop._quarantine_original``: byte-identical copies, collision suffixes.
- ``loop.reprocess``: settle an open cycle then start fresh, missing-image
  error, and job rows that close on success, ERROR, and blocked.
- ``loop.quarantine_list``: shape, ordering, non-terminal filtering.
- ``process_inbox``: ERRORED job row for a crashed image; batch continues.
- The CLI ``reprocess`` / ``quarantine-list`` commands: exit codes and
  exact output.

Helpers are copied from ``test_inbox_outbox.py`` (tests stay
self-contained); the fixture images under the package inbox are the same
synthetic Acme Corp batch.
"""

import base64
import json
import sqlite3
from pathlib import Path

import pytest
import requests

import rag_for_invoices
from rag_for_invoices import config
from rag_for_invoices import main as cli
from rag_for_invoices.guardrails import GateDecision
from rag_for_invoices.ingestion import invoice_html, invoice_json, loop
from rag_for_invoices.ingestion.preprocessing import attempt_store as attempt_store_mod
from rag_for_invoices.ingestion.job_store import (
    STATE_ERRORED,
    STATE_EXTRACTING,
    STATE_FINALIZING,
    STATE_MANUAL_REVIEW,
    STATE_QUEUED,
    STATE_SCORING,
    TERMINAL_STATES,
    JobStore,
)
from rag_for_invoices.ingestion.preprocessing.config import PreprocessConfig
from rag_for_invoices.ingestion.preprocessing.engine import (
    encode_image,
    load_image,
    process as real_process,
)
from rag_for_invoices.ingestion.preprocessing.quality import (
    OUTCOME_ERROR,
    OUTCOME_SUCCESS,
)

INBOX = Path(rag_for_invoices.__file__).resolve().parent / "inbox"

GOOD_IMAGES = [f"invoice{i}.jpg" for i in range(1, 8)]
PARTIAL_IMAGES = [f"invoice{i}.jpg" for i in range(8, 13)]
DOWN_IMAGES = [f"invoice{i}.jpg" for i in range(13, 16)]
KINDS = {
    **{name: "good" for name in GOOD_IMAGES},
    **{name: "partial" for name in PARTIAL_IMAGES},
    **{name: "down" for name in DOWN_IMAGES},
}

# Deterministic knob schedule (attempt 2-4; attempt 1 is the P1 defaults).
KNOB_SCHEDULE = {
    2: {"clahe_clip": 3.0},
    3: {"clahe_tile": 12, "sharpen_strength": 0.3},
    4: {"clahe_clip": 4.0, "sharpen_strength": 0.5},
}

# Same payloads as test_retry_loop (deterministic scores: 1.0 / 0.4667).
GOOD_PAYLOAD = {
    "invoice_number": "INV-2026-0042",
    "invoice_date": "2026-04-14",
    "currency": "EUR",
    "bill_from": {"name": "ACME GmbH", "address": "Industriestraße 1",
                  "email": "billing@acme.example"},
    "bill_to": {"name": "Nordwind Logistik", "address": "Hafenweg 7"},
    "line_items": [
        {"description": f"Line {i + 1}", "quantity": 1, "unit": "hour",
         "unit_price": 900.0, "amount": 900.0}
        for i in range(8)
    ],
    "subtotal": 7200.0,
    "total": 7200.0,
}

PARTIAL_PAYLOAD = {
    "invoice_number": "INV-9001",
    "invoice_date": "2026-05-02",
    "bill_from": {"name": "Inkwell Press"},
    "bill_to": "ERROR",
    "line_items": [
        {"description": f"Line {i + 1}", "quantity": 1, "unit": "hour",
         "unit_price": 100.0, "amount": 100.0}
        for i in range(8)
    ],
    "total": "ERROR",
}


# -- fakes (copied from test_inbox_outbox.py) ---------------------------------


def _attempt_configs(count: int) -> list[PreprocessConfig]:
    cfgs = [PreprocessConfig.from_dict(None)]
    cfg = cfgs[0]
    for attempt in range(2, count + 1):
        cfg = cfg.with_overrides(KNOB_SCHEDULE[attempt])
        cfgs.append(cfg)
    return cfgs


def _b64_to_kind(inbox: Path, kinds: dict[str, str]) -> dict[str, str]:
    """Map the enhanced image's base64 (what the model sees) to this image's
    role in the batch.

    Good images finalize on attempt 1, so only that preprocessed variant is
    ever sent; partial/down run the full 4-attempt budget, so all four
    preprocessed variants must be recognized."""
    mapping: dict[str, str] = {}
    for name, kind in kinds.items():
        attempts = 1 if kind == "good" else 4
        image = inbox / name
        for cfg in _attempt_configs(attempts):
            data = encode_image(real_process(load_image(image), cfg), image)
            mapping[base64.b64encode(data).decode()] = kind
    return mapping


def _mock_generate_dispatch(monkeypatch, b64_to_kind: dict[str, str]):
    def fake(prompt: str, b64: str) -> str:
        kind = b64_to_kind.get(b64)
        if kind is None:
            raise AssertionError(
                f"fake OCR saw an unexpected enhanced image (b64 prefix {b64[:24]}…)"
            )
        if kind == "down":
            raise requests.exceptions.ConnectionError("Ollama down")
        payload = GOOD_PAYLOAD if kind == "good" else PARTIAL_PAYLOAD
        return json.dumps(payload, ensure_ascii=False)

    monkeypatch.setattr(invoice_html, "generate", fake)
    monkeypatch.setattr(invoice_json, "generate", fake)


def _copy_images(inbox: Path, names: list[str]) -> None:
    inbox.mkdir(exist_ok=True)
    for name in names:
        (inbox / name).write_bytes((INBOX / name).read_bytes())


# -- JobStore: the state machine ----------------------------------------------


class TestJobStore:
    def _store(self, tmp_path) -> JobStore:
        return JobStore(db_path=tmp_path / "jobs.sqlite")

    def test_upsert_then_get_roundtrip(self, tmp_path):
        image = str(tmp_path / "a.jpg")
        js = self._store(tmp_path)
        js.upsert(image, STATE_EXTRACTING)

        row = js.get(image)
        assert row["image"] == str(Path(image).resolve())
        assert row["state"] == STATE_EXTRACTING
        assert row["attempt"] is None
        assert row["detail"] is None
        assert isinstance(row["updated_at"], str)

    def test_get_unknown_image_returns_none(self, tmp_path):
        js = self._store(tmp_path)
        assert js.get("/never/seen.jpg") is None

    def test_set_state_updates_only_state_and_attempt(self, tmp_path):
        image = str(tmp_path / "a.jpg")
        js = self._store(tmp_path)
        js.upsert(image, STATE_QUEUED, detail="queued")
        js.set_state(image, STATE_EXTRACTING, attempt=2)

        row = js.get(image)
        assert row["state"] == STATE_EXTRACTING
        assert row["attempt"] == 2
        assert row["detail"] == "queued"

    def test_set_state_without_attempt_keeps_the_running_one(self, tmp_path):
        image = str(tmp_path / "a.jpg")
        js = self._store(tmp_path)
        js.upsert(image, STATE_QUEUED)
        js.set_state(image, STATE_EXTRACTING, attempt=3)
        js.set_state(image, STATE_SCORING)

        assert js.get(image)["attempt"] == 3

    def test_set_state_on_unknown_image_changes_nothing(self, tmp_path):
        js = self._store(tmp_path)
        js.set_state("/never/seen.jpg", STATE_EXTRACTING, attempt=1)

        assert js.get("/never/seen.jpg") is None

    def test_upsert_resets_attempt_and_detail(self, tmp_path):
        image = str(tmp_path / "a.jpg")
        js = self._store(tmp_path)
        js.upsert(image, STATE_FINALIZING, detail="old note")
        js.set_state(image, STATE_FINALIZING, attempt=2)
        js.upsert(image, STATE_QUEUED)

        row = js.get(image)
        assert row["state"] == STATE_QUEUED
        assert row["attempt"] is None
        assert row["detail"] is None

    def test_finish_rejects_non_terminal_states(self, tmp_path):
        image = str(tmp_path / "a.jpg")
        js = self._store(tmp_path)
        for state in (STATE_QUEUED, STATE_EXTRACTING, STATE_SCORING, STATE_FINALIZING):
            with pytest.raises(ValueError) as excinfo:
                js.finish(image, state)
            assert str(excinfo.value) == (
                f"job state {state!r} is not terminal "
                f"(expected one of {', '.join(TERMINAL_STATES)})"
            )

    def test_finish_writes_terminal_state_and_detail(self, tmp_path):
        image = str(tmp_path / "a.jpg")
        js = self._store(tmp_path)
        js.upsert(image, STATE_FINALIZING)
        js.finish(image, STATE_MANUAL_REVIEW,
                  detail="GUARDRAIL_BLOCKED — quarantined: /q/a.jpg")

        row = js.get(image)
        assert row["state"] == STATE_MANUAL_REVIEW
        assert row["detail"] == "GUARDRAIL_BLOCKED — quarantined: /q/a.jpg"

        # Committed: a second connection to the same file sees the row.
        with JobStore(db_path=tmp_path / "jobs.sqlite") as other:
            assert other.get(image)["state"] == STATE_MANUAL_REVIEW

    def test_remove_drops_the_row(self, tmp_path):
        image = str(tmp_path / "a.jpg")
        js = self._store(tmp_path)
        js.upsert(image, STATE_QUEUED)
        js.remove(image)

        assert js.get(image) is None

    def test_list_orders_most_recently_updated_first(self, tmp_path):
        img_a, img_b, img_c = (str(tmp_path / n) for n in ("a.jpg", "b.jpg", "c.jpg"))
        js = self._store(tmp_path)
        js.upsert(img_a, STATE_ERRORED, detail="a")
        js.upsert(img_b, STATE_MANUAL_REVIEW, detail="b")
        js.upsert(img_c, STATE_QUEUED, detail="c")

        # CURRENT_TIMESTAMP has one-second resolution, so pin the stamps to
        # keep the ordering assertion unambiguous.
        raw = sqlite3.connect(js.db_path)
        for image, stamp in ((img_a, "2026-12-01 10:00:00"),
                             (img_b, "2026-12-03 10:00:00"),
                             (img_c, "2026-12-02 10:00:00")):
            raw.execute("UPDATE jobs SET updated_at = ? WHERE image = ?",
                        (stamp, image))
        raw.commit()
        raw.close()

        assert [r["image"] for r in js.list()] == [img_b, img_c, img_a]

    def test_counts_groups_by_state(self, tmp_path):
        js = self._store(tmp_path)
        js.upsert(str(tmp_path / "a.jpg"), STATE_QUEUED)
        js.upsert(str(tmp_path / "b.jpg"), STATE_QUEUED)
        js.upsert(str(tmp_path / "c.jpg"), STATE_ERRORED)

        assert js.counts() == {STATE_QUEUED: 2, STATE_ERRORED: 1}

    def test_snapshot_is_list_plus_counts(self, tmp_path):
        js = self._store(tmp_path)
        js.upsert(str(tmp_path / "a.jpg"), STATE_MANUAL_REVIEW, detail="note")

        snap = js.snapshot()
        assert set(snap) == {"jobs", "counts"}
        assert snap["counts"] == js.counts()
        assert [r["image"] for r in snap["jobs"]] == [r["image"] for r in js.list()]
        assert set(snap["jobs"][0]) == {"image", "state", "attempt", "detail",
                                        "updated_at"}

    def test_hook_tracks_state_and_running_attempt(self, tmp_path):
        image = str(tmp_path / "a.jpg")
        js = self._store(tmp_path)
        hook = js.hook(image)

        hook(STATE_QUEUED)
        assert js.get(image)["state"] == STATE_QUEUED
        hook(STATE_EXTRACTING, attempt=1)
        row = js.get(image)
        assert row["state"] == STATE_EXTRACTING
        assert row["attempt"] == 1

    def test_image_key_is_the_resolved_absolute_path(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        js = self._store(tmp_path)
        js.upsert("rel/a.jpg", STATE_QUEUED)

        row = js.get(str(tmp_path / "rel" / "a.jpg"))
        assert row is not None
        assert row["image"] == str((tmp_path / "rel" / "a.jpg").resolve())

    def test_close_releases_the_connection(self, tmp_path):
        image = str(tmp_path / "a.jpg")
        js = self._store(tmp_path)
        js.upsert(image, STATE_QUEUED)
        js.close()

        with pytest.raises(sqlite3.ProgrammingError):
            js.get(image)

    def test_context_manager_closes_on_exit(self, tmp_path):
        image = str(tmp_path / "a.jpg")
        with JobStore(db_path=tmp_path / "jobs.sqlite") as js:
            js.upsert(image, STATE_QUEUED)

        with pytest.raises(sqlite3.ProgrammingError):
            js.get(image)

    def test_default_db_path_comes_from_config(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "PACKAGE_DIR", tmp_path / "pkg")

        js = JobStore()
        assert js.db_path == config.load_config().db_dir / "attempts.sqlite"
        assert js.db_path.parent.is_dir()


# -- _quarantine_original: the copy the review works from ----------------------


class TestQuarantineOriginal:
    def _report(self, src: Path) -> dict:
        return {"original_path": str(src)}

    def test_copy_is_byte_identical_and_source_survives(self, tmp_path):
        day_dir = tmp_path / "2026-12-05"
        day_dir.mkdir()
        src = day_dir / "invoice1_original.jpg"
        src.write_bytes(b"\xff\xd8fake-jpeg-bytes")
        outbox = tmp_path / "outbox"

        dest = loop._quarantine_original(self._report(src), outbox)

        assert dest == outbox / "quarantine" / "invoice1_original.jpg"
        assert dest.read_bytes() == b"\xff\xd8fake-jpeg-bytes"
        assert src.exists()  # copy, not move — the day-dir original stays put

    def test_collisions_get_numbered_suffixes(self, tmp_path):
        src = tmp_path / "src" / "invoice1_original.jpg"
        src.parent.mkdir()
        src.write_bytes(b"img")
        outbox = tmp_path / "outbox"
        q = outbox / "quarantine"
        q.mkdir(parents=True)
        (q / "invoice1_original.jpg").write_bytes(b"first review")
        (q / "invoice1_original_1.jpg").write_bytes(b"second review")

        dest = loop._quarantine_original(self._report(src), outbox)

        assert dest.name == "invoice1_original_2.jpg"
        assert (q / "invoice1_original.jpg").read_bytes() == b"first review"

    def test_missing_original_path_is_a_keyerror(self, tmp_path):
        with pytest.raises(KeyError):
            loop._quarantine_original({}, tmp_path / "outbox")


# -- _settle_job: the needs-review matrix --------------------------------------


class TestSettleJob:
    def _setup(self, tmp_path) -> tuple[Path, Path, JobStore, Path]:
        outbox = tmp_path / "outbox"
        day_dir = tmp_path / "2026-12-05"
        day_dir.mkdir()
        original = day_dir / "invoice1_original.jpg"
        original.write_bytes(b"img-bytes")
        job = JobStore(db_path=tmp_path / "jobs.sqlite")
        image = tmp_path / "inbox" / "invoice1.jpg"
        return image, outbox, job, original

    def _job_row(self, job: JobStore, image: Path) -> dict | None:
        return job.get(image)

    def test_guardrail_blocked_quarantines_and_flags_review(self, tmp_path):
        image, outbox, job, original = self._setup(tmp_path)
        report = {
            "extraction_status": "GUARDRAIL_BLOCKED",
            "original_path": str(original),
            "row_id": None,
            "chunks": 0,
        }

        out = loop._settle_job(image, report, outbox, job)

        assert out is report
        quarantine = outbox / "quarantine" / "invoice1_original.jpg"
        assert quarantine.exists()
        assert report["quarantine"] == str(quarantine)
        row = self._job_row(job, image)
        assert row["state"] == STATE_MANUAL_REVIEW
        assert row["detail"] == f"GUARDRAIL_BLOCKED — quarantined: {quarantine}"

    def test_no_winner_outcome_error_flags_review(self, tmp_path):
        image, outbox, job, original = self._setup(tmp_path)
        report = {
            "extraction_status": "ERROR",
            "best": {"attempt": 4, "score": 0.0, "outcome": "ERROR", "config": {}},
            "original_path": str(original),
        }

        loop._settle_job(image, report, outbox, job)

        row = self._job_row(job, image)
        assert row["state"] == STATE_MANUAL_REVIEW
        assert row["detail"].startswith("ERROR — quarantined: ")
        assert (outbox / "quarantine" / "invoice1_original.jpg").exists()

    def test_identity_conflict_outcome_manual_review_flags_review(self, tmp_path):
        image, outbox, job, original = self._setup(tmp_path)
        report = {
            "extraction_status": "MANUAL_REVIEW",
            "best": {"attempt": 1, "score": 0.9, "outcome": "MANUAL_REVIEW",
                     "config": {}},
            "original_path": str(original),
        }

        loop._settle_job(image, report, outbox, job)

        assert self._job_row(job, image)["state"] == STATE_MANUAL_REVIEW
        assert (outbox / "quarantine" / "invoice1_original.jpg").exists()

    def test_plain_winner_removes_the_row(self, tmp_path):
        image, outbox, job, original = self._setup(tmp_path)
        job.upsert(image, STATE_FINALIZING)
        report = {
            "extraction_status": "SUCCESS",
            "best": {"attempt": 1, "score": 1.0, "outcome": "SUCCESS", "config": {}},
            "original_path": str(original),
        }

        loop._settle_job(image, report, outbox, job)

        assert self._job_row(job, image) is None
        assert not (outbox / "quarantine").exists()  # no human, no bytes copied

    def test_kept_previous_suppresses_review(self, tmp_path):
        image, outbox, job, original = self._setup(tmp_path)
        job.upsert(image, STATE_FINALIZING)
        # Even a rerun of a failed cycle: the original was already flagged
        # when the kept row was created.
        report = {
            "disposition": "kept-previous",
            "extraction_status": "ERROR",
            "best": {"attempt": 4, "score": 0.0, "outcome": "ERROR", "config": {}},
            "original_path": str(original),
        }

        loop._settle_job(image, report, outbox, job)

        assert self._job_row(job, image) is None
        assert not (outbox / "quarantine").exists()


# -- reprocess: one image, full budget, from wherever the batch left it -------


class TestReprocess:
    def _job_row(self, store: object, image: Path) -> dict | None:
        with JobStore(db_path=store.db_path) as job:
            return job.get(image)

    def test_missing_image_raises_before_any_store_work(self, tmp_path, store):
        missing = tmp_path / "never.jpg"

        with pytest.raises(FileNotFoundError) as excinfo:
            loop.reprocess(missing, store, outbox=tmp_path / "outbox")

        assert str(excinfo.value) == f"image not found: {missing}"
        assert self._job_row(store, missing) is None

    def test_good_image_wins_first_attempt_and_row_is_removed(self, tmp_path, store,
                                                              monkeypatch):
        inbox = tmp_path / "inbox"
        _copy_images(inbox, ["invoice1.jpg"])
        outbox = tmp_path / "outbox"
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(INBOX, {"invoice1.jpg": "good"}))

        report = loop.reprocess(inbox / "invoice1.jpg", store, outbox=outbox)

        assert report["cycle"] == 1
        assert report["extraction_status"] == OUTCOME_SUCCESS
        assert report["best"]["outcome"] == OUTCOME_SUCCESS
        assert report["row_id"] is not None
        assert report["chunks"] > 0
        assert Path(report["original_path"]).name == "invoice1_original.jpg"
        assert self._job_row(store, inbox / "invoice1.jpg") is None
        assert not (outbox / "quarantine").exists()

    def test_open_cycle_is_settled_then_a_fresh_one_starts(self, tmp_path, store,
                                                           monkeypatch):
        inbox = tmp_path / "inbox"
        _copy_images(inbox, ["invoice1.jpg"])
        image = inbox / "invoice1.jpg"
        key = str(image.resolve())

        # A crashed run left cycle 1 open: one recorded attempt, no finalize.
        store.record_attempt(
            key, 1, 1, {}, 0.9, {}, OUTCOME_SUCCESS, b"crashed-run-bytes",
            payload=GOOD_PAYLOAD,
        )
        assert store.latest_cycle(image) == 1
        assert not store.cycle_is_closed(image)

        _mock_generate_dispatch(monkeypatch, _b64_to_kind(INBOX, {"invoice1.jpg": "good"}))
        report = loop.reprocess(image, store, outbox=tmp_path / "outbox")

        assert report["cycle"] == 2  # settled 1, started fresh at 2
        assert store.cycle_is_closed(image)
        assert report["extraction_status"] == OUTCOME_SUCCESS

    def test_down_image_fails_the_budget_and_is_quarantined(self, tmp_path, store,
                                                             monkeypatch):
        inbox = tmp_path / "inbox"
        _copy_images(inbox, ["invoice13.jpg"])
        outbox = tmp_path / "outbox"
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(INBOX, {"invoice13.jpg": "down"}))

        report = loop.reprocess(inbox / "invoice13.jpg", store, outbox=outbox)

        assert report["extraction_status"] == OUTCOME_ERROR
        assert report["best"]["attempt"] == 1  # all attempts tied at 0: first wins
        quarantine = outbox / "quarantine" / "invoice13_original.jpg"
        assert report["quarantine"] == str(quarantine)
        assert quarantine.read_bytes() == (INBOX / "invoice13.jpg").read_bytes()
        row = self._job_row(store, inbox / "invoice13.jpg")
        assert row["state"] == STATE_MANUAL_REVIEW
        assert row["detail"] == f"ERROR — quarantined: {quarantine}"

    def test_gate_blocked_quarantines_and_writes_nothing(self, tmp_path, store,
                                                         monkeypatch):
        inbox = tmp_path / "inbox"
        _copy_images(inbox, ["invoice1.jpg"])
        outbox = tmp_path / "outbox"
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(INBOX, {"invoice1.jpg": "good"}))
        monkeypatch.setattr(
            loop, "check_ingestion", lambda text: GateDecision("blocked",
                                                                reason="rail says no")
        )

        report = loop.reprocess(inbox / "invoice1.jpg", store, outbox=outbox)

        assert report["extraction_status"] == "GUARDRAIL_BLOCKED"
        assert report["row_id"] is None  # no ground-truth row at all
        assert report["chunks"] == 0
        quarantine = outbox / "quarantine" / "invoice1_original.jpg"
        assert report["quarantine"] == str(quarantine)
        assert quarantine.exists()
        row = self._job_row(store, inbox / "invoice1.jpg")
        assert row["state"] == STATE_MANUAL_REVIEW
        assert row["detail"] == f"GUARDRAIL_BLOCKED — quarantined: {quarantine}"

    def test_a_quarantined_source_can_be_reprocessed(self, tmp_path, store,
                                                     monkeypatch):
        """The quarantined original is a valid reprocess source. Finalize
        moves the reprocessed source into the day dir as
        ``<stem>_original`` and the quarantine copy is named after it —
        so the bytes survive in both places, though the original file's
        location is consumed."""
        inbox = tmp_path / "inbox"
        _copy_images(inbox, ["invoice13.jpg"])
        outbox = tmp_path / "outbox"
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(INBOX, {"invoice13.jpg": "down"}))

        loop.reprocess(inbox / "invoice13.jpg", store, outbox=outbox)
        first = outbox / "quarantine" / "invoice13_original.jpg"
        assert first.exists()

        report = loop.reprocess(first, store, outbox=outbox)

        assert report["extraction_status"] == OUTCOME_ERROR
        # The source was moved to the day dir with the stacked suffix…
        moved = Path(report["original_path"])
        assert moved.name == "invoice13_original_original.jpg"
        assert moved.exists()
        # …and the quarantine copy of the failed run is named after it.
        second = outbox / "quarantine" / "invoice13_original_original.jpg"
        assert report["quarantine"] == str(second)
        assert second.exists()
        assert not first.exists()  # consumed as the reprocess source
        # Same bytes all the way through.
        assert second.read_bytes() == moved.read_bytes() == (INBOX / "invoice13.jpg").read_bytes()

    def test_successful_reprocess_of_quarantined_copy_archives_resolved(
        self, tmp_path, store, monkeypatch,
    ):
        """A review-queue copy that wins on reprocess must not vanish.
        ``_move_original`` already consumes it into the day dir and the
        success path deletes the job row — without the archive the case
        would leave the review queue with only the event log remembering
        it. It lands under ``quarantine/resolved/`` instead: gone from the
        open work, visible as a resolved trace."""
        outbox = tmp_path / "outbox"
        quarantine = outbox / "quarantine"
        quarantine.mkdir(parents=True)
        copy = quarantine / "invoice1_original.jpg"
        copy.write_bytes((INBOX / "invoice1.jpg").read_bytes())
        with JobStore(db_path=store.db_path) as job:
            job.upsert(copy, STATE_MANUAL_REVIEW, detail=f"ERROR — quarantined: {copy}")

        _mock_generate_dispatch(monkeypatch, _b64_to_kind(INBOX, {"invoice1.jpg": "good"}))

        report = loop.reprocess(copy, store, outbox=outbox)

        assert report["extraction_status"] == OUTCOME_SUCCESS
        # The queue copy is consumed by _move_original into the day dir…
        assert not copy.exists()
        assert Path(report["original_path"]).name == "invoice1_original_original.jpg"
        # …and the job row is deleted with it…
        assert self._job_row(store, copy) is None
        # …but the bytes survive as the resolved archive…
        resolved = quarantine / "resolved" / "invoice1_original.jpg"
        assert report["quarantine_resolved"] == str(resolved)
        assert resolved.read_bytes() == (INBOX / "invoice1.jpg").read_bytes()
        # …and the queue reads clean: no open files, the case under resolved.
        queue = loop.quarantine_list(store, outbox)
        assert queue["files"] == []
        assert queue["resolved"] == ["invoice1_original.jpg"]
        assert queue["jobs"] == []


# -- _archive_resolved_copy: the unit around the archive -------------------------


class TestArchiveResolvedCopy:
    def _setup(self, tmp_path) -> tuple[Path, Path, Path, dict]:
        outbox = tmp_path / "outbox"
        quarantine = outbox / "quarantine"
        quarantine.mkdir(parents=True)
        image = quarantine / "invoice1_original.jpg"
        image.write_bytes(b"img-bytes")
        day = tmp_path / "2026-12-06"
        day.mkdir()
        src = day / "invoice1_original_original.jpg"
        src.write_bytes(b"img-bytes")
        report = {"original_path": str(src)}
        return image, outbox, src, report

    def test_non_quarantine_source_is_a_noop(self, tmp_path):
        outbox = tmp_path / "outbox"
        day = tmp_path / "2026-12-06"
        day.mkdir()
        src = day / "invoice1_original.jpg"
        src.write_bytes(b"img-bytes")
        inbox_image = tmp_path / "inbox" / "invoice1.jpg"
        report = {"original_path": str(src)}

        assert loop._archive_resolved_copy(inbox_image, report, outbox) is None
        assert not (outbox / "quarantine").exists()

    def test_missing_original_is_a_noop(self, tmp_path):
        image, outbox, src, _ = self._setup(tmp_path)
        src.unlink()

        assert loop._archive_resolved_copy(image, {}, outbox) is None
        assert not (outbox / "quarantine" / "resolved").exists()

    def test_collision_gets_a_suffix_like_quarantine(self, tmp_path):
        image, outbox, src, report = self._setup(tmp_path)

        first = loop._archive_resolved_copy(image, report, outbox)
        second = loop._archive_resolved_copy(image, report, outbox)

        assert first == outbox / "quarantine" / "resolved" / "invoice1_original.jpg"
        assert second == outbox / "quarantine" / "resolved" / "invoice1_original_1.jpg"
        assert second.read_bytes() == b"img-bytes"


# -- quarantine_list: the operator's review queue -------------------------------


class TestQuarantineList:
    def test_empty_queue_has_no_rows_and_no_files(self, tmp_path, store):
        outbox = tmp_path / "outbox"

        queue = loop.quarantine_list(store, outbox)

        assert queue == {
            "quarantine_dir": str(outbox / "quarantine"),
            "jobs": [],
            "files": [],
            "resolved": [],
        }

    def test_terminal_rows_newest_first_plus_sorted_files(self, tmp_path, store):
        outbox = tmp_path / "outbox"
        q = outbox / "quarantine"
        q.mkdir(parents=True)
        (q / "z_original.jpg").write_bytes(b"z")
        (q / "a_original.jpg").write_bytes(b"a")
        (q / "not-a-file").mkdir()  # dirs in the quarantine dir are not files

        img_a = str(tmp_path / "a.jpg")
        img_b = str(tmp_path / "b.jpg")
        img_c = str(tmp_path / "c.jpg")
        with JobStore(db_path=store.db_path) as job:
            job.upsert(img_a, STATE_MANUAL_REVIEW, detail="note a")
            job.upsert(img_b, STATE_ERRORED, detail="MemoryError: oom")
            job.upsert(img_c, STATE_QUEUED, detail="still running")

        # Timestamps land in the same second; pin them for a stable order.
        raw = sqlite3.connect(store.db_path)
        for image, stamp in ((img_a, "2026-12-05 10:00:00"),
                             (img_b, "2026-12-03 10:00:00"),
                             (img_c, "2026-12-04 10:00:00")):
            raw.execute("UPDATE jobs SET updated_at = ? WHERE image = ?", (stamp, image))
        raw.commit()
        raw.close()

        queue = loop.quarantine_list(store, outbox)

        assert queue["quarantine_dir"] == str(q)
        assert [r["image"] for r in queue["jobs"]] == [img_a, img_b]  # QUEUED excluded
        assert queue["jobs"][0]["state"] == STATE_MANUAL_REVIEW
        assert queue["jobs"][0]["detail"] == "note a"
        assert queue["jobs"][1]["state"] == STATE_ERRORED
        assert queue["files"] == ["a_original.jpg", "z_original.jpg"]


# -- process_inbox: a crash is contained, the batch keeps going ---------------


class TestProcessInboxErrored:
    def test_crash_lands_in_errors_and_job_row_batch_continues(
        self, tmp_path, store, monkeypatch,
    ):
        inbox = tmp_path / "inbox"
        _copy_images(inbox, ["invoice1.jpg", "invoice2.jpg"])
        outbox = tmp_path / "outbox"

        def fake_process(image, cfg):
            if "invoice2" in Path(image).name:
                raise ValueError("engine exploded")
            return real_process(image, cfg)

        monkeypatch.setattr(loop, "process", fake_process)
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(INBOX, {"invoice1.jpg": "good"}))

        report = loop.process_inbox(inbox, outbox, store)

        assert report["processed"] == 1
        assert report["errors"] == [
            {
                "image": str(inbox / "invoice2.jpg"),
                "error": "ValueError: engine exploded",
            }
        ]
        assert len(report["results"]) == 1
        assert report["results"][0]["image"] == str(inbox / "invoice1.jpg")
        assert report["results"][0]["extraction_status"] == OUTCOME_SUCCESS

        # The crashed image stays in the inbox for a later reprocess…
        assert (inbox / "invoice2.jpg").exists()
        # …and its job row lands terminal with the exception text.
        with JobStore(db_path=store.db_path) as job:
            row = job.get(inbox / "invoice2.jpg")
        assert row["state"] == STATE_ERRORED
        assert row["detail"] == "ValueError: engine exploded"


# -- CLI: the operator's two new verbs -----------------------------------------


class _FakeStore:
    """Stands in for ``AttemptStore`` at the CLI seam: the handler imports it
    at call time, so patching the module attribute is enough."""

    def __init__(self, db_path=None):
        self.db_path = db_path
        self.closed = False

    def close(self):
        self.closed = True


class TestCliReprocess:
    @pytest.fixture(autouse=True)
    def _package_dirs(self, tmp_path, monkeypatch):
        # The handler builds a no-arg ``AttemptStore()`` and resolves
        # ``load_config()`` dirs at call time; redirect the package dir so
        # neither touches the real db/, inbox/ or outbox/.
        monkeypatch.setattr(config, "PACKAGE_DIR", tmp_path / "package")
        return tmp_path

    def _patch(self, monkeypatch, report=None, exc=None):
        calls: dict = {}
        stores: list[_FakeStore] = []

        def fake_attempt_store(db_path=None):
            store = _FakeStore(db_path)
            stores.append(store)
            return store

        def fake_reprocess(image, store, outbox=None):
            calls.update(image=image, store=store, outbox=outbox)
            if exc is not None:
                raise exc
            return report

        monkeypatch.setattr(attempt_store_mod, "AttemptStore", fake_attempt_store)
        monkeypatch.setattr(loop, "reprocess", fake_reprocess)
        return calls, stores

    def test_missing_image_fails_before_any_store_work(
        self, tmp_path, monkeypatch, capsys,
    ):
        calls, stores = self._patch(monkeypatch, report={})
        missing = tmp_path / "nope.jpg"

        code = cli.main(["reprocess", str(missing)])

        assert code == 1
        assert capsys.readouterr().err.strip() == f"image not found: {missing}"
        assert calls == {}
        assert stores == []  # no store for a file that does not exist

    def test_success_report_prints_text_and_exit_0(
        self, tmp_path, monkeypatch, capsys,
    ):
        image = tmp_path / "invoice1.jpg"  # outside the inbox: no lock taken
        image.write_bytes(b"img")
        report = {
            "cycle": 1,
            "extraction_status": "SUCCESS",
            "best": {"attempt": 1, "score": 0.95, "outcome": "SUCCESS", "config": {}},
            "row_id": 7,
            "chunks": 4,
            "disposition": "outbox",
            "original_path": str(tmp_path / "day" / "invoice1_original.jpg"),
        }
        calls, stores = self._patch(monkeypatch, report=report)

        code = cli.main(["reprocess", str(image)])

        out = capsys.readouterr()
        assert code == 0
        assert out.out == (
            f"reprocessed {report['original_path']}\n"
            "  cycle:    1\n"
            "  best:     attempt 1  score 0.95  outcome SUCCESS\n"
            "  status:   SUCCESS\n"
            "  row_id:   7\n"
            "  chunks:   4\n"
            "  disposition: outbox\n"
        )
        assert out.err == ""
        assert Path(calls["image"]) == image
        assert calls["outbox"] is None  # default outbox, from config
        assert stores and stores[0].closed
        assert stores[0].db_path is None  # no-arg store: config-bound default

    def test_json_flag_prints_the_raw_report(self, tmp_path, monkeypatch, capsys):
        image = tmp_path / "invoice1.jpg"
        image.write_bytes(b"img")
        report = {
            "cycle": 2,
            "extraction_status": "SUCCESS",
            "best": {"attempt": 2, "score": 0.8, "outcome": "SUCCESS", "config": {}},
            "row_id": 9,
            "chunks": 3,
            "original_path": str(tmp_path / "day" / "invoice1_original.jpg"),
        }
        self._patch(monkeypatch, report=report)

        code = cli.main(["reprocess", str(image), "--json"])

        assert code == 0
        assert json.loads(capsys.readouterr().out) == report

    def test_error_report_is_data_exit_1_and_quarantine_is_shown(
        self, tmp_path, monkeypatch, capsys,
    ):
        image = tmp_path / "invoice13.jpg"
        image.write_bytes(b"img")
        quarantine = tmp_path / "outbox" / "quarantine" / "invoice13_original.jpg"
        report = {
            "cycle": 1,
            "extraction_status": "ERROR",
            "best": {"attempt": 4, "score": 0.0, "outcome": "ERROR", "config": {}},
            "row_id": None,
            "chunks": 0,
            "original_path": str(tmp_path / "day" / "invoice13_original.jpg"),
            "quarantine": str(quarantine),
        }
        self._patch(monkeypatch, report=report)

        code = cli.main(["reprocess", str(image)])

        out = capsys.readouterr().out
        assert code == 1
        assert f"reprocessed {report['original_path']}\n" in out
        assert "  status:   ERROR\n" in out
        assert f"  quarantined: {quarantine}\n" in out

    def test_resolved_archive_is_shown_when_a_queue_copy_was_consumed(
        self, tmp_path, monkeypatch, capsys,
    ):
        image = tmp_path / "quarantine" / "invoice1_original.jpg"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"img")
        resolved = tmp_path / "outbox" / "quarantine" / "resolved" / "invoice1_original.jpg"
        report = {
            "cycle": 2,
            "extraction_status": "SUCCESS",
            "best": {"attempt": 1, "score": 0.9, "outcome": "SUCCESS", "config": {}},
            "row_id": 7,
            "chunks": 4,
            "original_path": str(tmp_path / "day" / "invoice1_original_original.jpg"),
            "quarantine_resolved": str(resolved),
        }
        self._patch(monkeypatch, report=report)

        code = cli.main(["reprocess", str(image)])

        out = capsys.readouterr().out
        assert code == 0
        assert (
            f"  resolved:   {resolved}  (archived; out of the review queue)\n" in out
        )

    def test_reprocess_exception_is_reported_store_still_closed(
        self, tmp_path, monkeypatch, capsys,
    ):
        image = tmp_path / "invoice1.jpg"
        image.write_bytes(b"img")
        _, stores = self._patch(monkeypatch, report=None, exc=RuntimeError("boom"))

        code = cli.main(["reprocess", str(image)])

        err = capsys.readouterr().err
        assert code == 1
        assert err.strip() == "reprocess failed: boom"
        assert stores and stores[0].closed

    def test_lock_timeout_fails_loud(self, tmp_path, monkeypatch, capsys):
        image = tmp_path / "invoice1.jpg"
        image.write_bytes(b"img")
        self._patch(
            monkeypatch,
            report=None,
            exc=TimeoutError("inbox lock is held by another run"),
        )

        code = cli.main(["reprocess", str(image)])

        assert code == 1
        assert capsys.readouterr().err.strip() == "inbox lock is held by another run"


class TestCliQuarantineList:
    @pytest.fixture(autouse=True)
    def _package_dirs(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "PACKAGE_DIR", tmp_path / "package")
        return tmp_path

    def _patch(self, monkeypatch, queue, exc=None):
        calls: dict = {}
        stores: list[_FakeStore] = []

        def fake_attempt_store(db_path=None):
            store = _FakeStore(db_path)
            stores.append(store)
            return store

        def fake_queue(store, outbox=None):
            calls.update(store=store, outbox=outbox)
            if exc is not None:
                raise exc
            return queue

        monkeypatch.setattr(attempt_store_mod, "AttemptStore", fake_attempt_store)
        monkeypatch.setattr(loop, "quarantine_list", fake_queue)
        return calls, stores

    def test_empty_queue_exits_0_with_plain_message(
        self, tmp_path, monkeypatch, capsys,
    ):
        queue = {
            "quarantine_dir": str(tmp_path / "outbox" / "quarantine"),
            "jobs": [],
            "files": [],
        }
        calls, stores = self._patch(monkeypatch, queue)

        code = cli.main(["quarantine-list"])

        out = capsys.readouterr()
        assert code == 0
        assert out.out == "review queue is empty — nothing needs a human.\n"
        assert out.err == ""
        assert calls["outbox"] == config.load_config().outbox_dir
        assert stores and stores[0].closed

    def test_empty_queue_json_prints_the_raw_queue(
        self, tmp_path, monkeypatch, capsys,
    ):
        queue = {
            "quarantine_dir": str(tmp_path / "outbox" / "quarantine"),
            "jobs": [],
            "files": [],
        }
        self._patch(monkeypatch, queue)

        code = cli.main(["quarantine-list", "--json"])

        assert code == 0
        assert json.loads(capsys.readouterr().out) == queue

    def test_populated_queue_lists_jobs_then_files(
        self, tmp_path, monkeypatch, capsys,
    ):
        q = tmp_path / "outbox" / "quarantine"
        queue = {
            "quarantine_dir": str(q),
            "jobs": [
                {
                    "image": str(tmp_path / "a.jpg"),
                    "state": "MANUAL_REVIEW",
                    "attempt": None,
                    "detail": "GUARDRAIL_BLOCKED — quarantined: /x",
                    "updated_at": "2026-12-05T10:00:00",
                },
                {
                    "image": str(tmp_path / "b.jpg"),
                    "state": "ERRORED",
                    "attempt": None,
                    "detail": None,
                    "updated_at": "2026-12-03T09:00:00",
                },
            ],
            "files": ["invoice13_original.jpg"],
        }
        self._patch(monkeypatch, queue)

        code = cli.main(["quarantine-list"])

        out = capsys.readouterr().out
        assert code == 0
        assert out == (
            f"review queue (2 job row(s), 1 quarantined file(s)):\n"
            f"  MANUAL_REVIEW  {tmp_path / 'a.jpg'}  (updated 2026-12-05T10:00:00)\n"
            f"      note: GUARDRAIL_BLOCKED — quarantined: /x\n"
            f"  ERRORED        {tmp_path / 'b.jpg'}  (updated 2026-12-03T09:00:00)\n"
            f"  quarantined  invoice13_original.jpg\n"
            f"  quarantine dir: {q}\n"
        )
