"""P3 — inbox → outbox lifecycle.

``process_inbox`` scans ``inbox/``, runs the best-of-4 attempt loop per image
(deterministic knob schedule between attempts, P1 quality scoring), and
finalizes — success *or* retry limit — into::

    outbox/<YYYY-MM-DD>/<stem>_original.jpg
    outbox/<YYYY-MM-DD>/<stem>_processed.jpg        (when a payload existed)
    outbox/<YYYY-MM-DD>/<stem>_<YYYY-MM-DD>-HHMMSS_invoice.md

The source image is MOVED out of the inbox only after the stores are written;
failures finalize too (``extraction_status=ERROR`` + retry record) — nothing
is ever lost, the inbox ends up with exactly the files that crashed.

Style is the P2 offline mock: real inbox fixtures copied to ``tmp_path``,
``generate`` mocked at the Ollama seam, real ``AttemptStore`` + real (tmp)
storage harness. The fake dispatches on the enhanced image's base64 — the
exact bytes the model would have seen per (image, attempt) — so each of the
15 fixtures can play a different role (good / partial / down) in one batch.
"""

import base64
import json
import logging
import re
from datetime import datetime
from pathlib import Path

import pytest
import requests

import rag_for_invoices
from rag_for_invoices.guardrails import GateDecision
from rag_for_invoices.ingestion import invoice_html, invoice_json, loop
from rag_for_invoices.ingestion.preprocessing.config import PreprocessConfig
from rag_for_invoices.ingestion.preprocessing.engine import (
    encode_image,
    load_image,
    process as real_process,
)
from rag_for_invoices.ingestion.preprocessing.quality import (
    OUTCOME_ERROR,
    OUTCOME_RETRYABLE,
    OUTCOME_SUCCESS,
)

INBOX = Path(rag_for_invoices.__file__).resolve().parent / "inbox"

# Mixed batch: 7 good, 5 partial, 3 down (= the Ollama-down case).
GOOD_IMAGES = [f"invoice{i}.jpg" for i in range(1, 8)]
PARTIAL_IMAGES = [f"invoice{i}.jpg" for i in range(8, 13)]
DOWN_IMAGES = [f"invoice{i}.jpg" for i in range(13, 16)]
KINDS = {
    **{name: "good" for name in GOOD_IMAGES},
    **{name: "partial" for name in PARTIAL_IMAGES},
    **{name: "down" for name in DOWN_IMAGES},
}

# Deterministic knob schedule (attempt 2-4; attempt 1 is the P1 defaults).
# Cumulative: an unlisted knob keeps the previous attempt's value.
KNOB_SCHEDULE = {
    2: {"clahe_clip": 3.0},
    3: {"clahe_tile": 12, "sharpen_strength": 0.3},
    4: {"clahe_clip": 4.0, "sharpen_strength": 0.5},
}
EXPECTED_CONFIGS = [
    {"clahe_clip": 2.0, "clahe_tile": 8, "sharpen_strength": 0.0},
    {"clahe_clip": 3.0, "clahe_tile": 8, "sharpen_strength": 0.0},
    {"clahe_clip": 3.0, "clahe_tile": 12, "sharpen_strength": 0.3},
    {"clahe_clip": 4.0, "clahe_tile": 12, "sharpen_strength": 0.5},
]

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


# -- fakes -------------------------------------------------------------------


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


def _by_name(results: list[dict], name: str) -> dict:
    return next(r for r in results if Path(r["image"]).name == name)


# -- the batch ----------------------------------------------------------------


class TestProcessInbox:
    def test_mixed_15_image_batch_finalizes_all_into_outbox_and_empties_inbox(
        self, store, storage, tmp_path, monkeypatch
    ):
        inbox = tmp_path / "inbox"
        outbox = tmp_path / "outbox"
        outbox.mkdir()
        _copy_images(inbox, sorted(KINDS))
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, KINDS))

        report = loop.process_inbox(inbox, outbox, store)

        # Batch shape: 15 processed, zero unhandled errors; results in
        # deterministic (sorted) inbox order.
        assert report["inbox"] == str(inbox)
        assert report["outbox"] == str(outbox)
        assert report["processed"] == 15
        assert report["errors"] == []
        assert [Path(r["image"]).name for r in report["results"]] == sorted(KINDS)

        # The day folder is the report's date, for every file.
        day = datetime.now().strftime("%Y-%m-%d")
        day_dir = outbox / day

        # Source out of the inbox — every one of the 15.
        assert list(inbox.iterdir()) == []

        # --- good: SUCCESS on attempt 1, all three outputs in the day dir. ---
        first = _by_name(report["results"], "invoice1.jpg")
        assert first["disposition"] == "outbox"
        assert first["cycle"] == 1
        assert first["extraction_status"] == OUTCOME_SUCCESS
        assert first["ocr_retries"] == 1
        assert first["best_score"] == 1.0
        assert first["best"]["attempt"] == 1
        assert first["best"]["outcome"] == OUTCOME_SUCCESS

        assert Path(first["original_path"]) == day_dir / "invoice1_original.jpg"
        assert Path(first["processed_path"]) == day_dir / "invoice1_processed.jpg"
        assert re.fullmatch(
            r"invoice1_\d{4}-\d{2}-\d{2}-\d{6}_invoice\.md",
            Path(first["markdown_path"]).name,
        )
        for key in ("original_path", "processed_path", "markdown_path"):
            assert Path(first[key]).parent == day_dir
            assert Path(first[key]).exists()

        # Moved, not copied — and it is exactly the enhanced bytes the model
        # saw for attempt 1 (BLOB contract).
        assert not (inbox / "invoice1.jpg").exists()
        assert store.enhanced_bytes(inbox / "invoice1.jpg", 1, 1) is not None
        assert Path(first["processed_path"]).read_bytes() == (
            store.enhanced_bytes(inbox / "invoice1.jpg", 1, 1)
        )

        # Markdown really has the invoice in it.
        md_text = Path(first["markdown_path"]).read_text(encoding="utf-8")
        assert "INV-2026-0042" in md_text

        # Row is keyed by the ORIGINAL inbox path (first good image processed
        # in sorted inbox order), tracking columns point at the outbox, and
        # the cross-store id agrees.
        row = storage.sqlite().get_by_image_path(inbox / "invoice1.jpg")
        assert row is not None
        assert row["id"] == first["row_id"]
        assert row["extraction_status"] == OUTCOME_SUCCESS
        assert row["ocr_retries"] == 1
        assert row["best_score"] == 1.0
        assert row["original_path"] == first["original_path"]
        assert row["processed_path"] == first["processed_path"]
        assert row["markdown_path"] == first["markdown_path"]
        assert row["clean_text"]
        assert first["chunks"] >= 1
        assert storage.chroma().collection_count() >= first["chunks"]

        # --- identity: the other six "good" images carry the SAME payload
        # (same invoice number, due date, total) as invoice1, so the P1
        # invariant collapses them into the first row — one invoice, one row,
        # stable id — instead of six copies. Sorted inbox order is what made
        # invoice1's row win. ---
        for name in (f"invoice{i}.jpg" for i in range(2, 8)):
            twin = _by_name(report["results"], name)
            assert twin["identity_action"] == "merged"
            assert twin["row_id"] == first["row_id"]  # stable id across re-ingest
            assert twin["chunks"] == 0  # stored row's text/chunks stay untouched
            assert twin["extraction_status"] == OUTCOME_SUCCESS
            # The duplicate's outputs still land in the day dir and its file
            # still moves out — the merge is about the store, not the batch.
            assert (day_dir / f"{name[:-4]}_original.jpg").exists()
            assert (day_dir / f"{name[:-4]}_processed.jpg").exists()
        # Every duplicate image is linked as a source on the kept row.
        db = storage.sqlite()
        sources = [
            r["image_path"] for r in db._conn.execute(
                "SELECT image_path FROM invoice_sources WHERE invoice_id=?",
                (first["row_id"],),
            )
        ]
        assert len(sources) == 6
        assert all(Path(p).name == f"invoice{i}.jpg" for i, p in zip(range(2, 8), sorted(sources)))

        # --- partial: 4 attempts, best = attempt 1, kept as RETRYABLE. ---
        part = _by_name(report["results"], "invoice10.jpg")
        assert part["identity_action"] == "created"
        assert part["extraction_status"] == OUTCOME_RETRYABLE
        assert part["ocr_retries"] == 4
        assert part["best_score"] == 0.4667
        assert part["best"]["attempt"] == 1
        assert part["best"]["outcome"] == OUTCOME_RETRYABLE
        # invoice10 is the first partial in sorted inbox order — its row owns
        # the partials' identity (created with this run's retry stats; the
        # later quarantines only flip the flag, asserted below).
        row10 = storage.sqlite().get_by_image_path(inbox / "invoice10.jpg")
        assert row10["id"] == part["row_id"]
        assert row10["ocr_retries"] == 4
        assert row10["best_score"] == 0.4667
        assert row10["clean_text"]
        assert (outbox / day / "invoice10_processed.jpg").exists()
        assert (outbox / day / "invoice10_original.jpg").exists()

        # The other four partials share the identity with an *unverifiable*
        # (ERROR) total — a conflict, not a merge: the stored row wins and is
        # flagged for human review; the duplicate leaves no row of its own.
        for name in ("invoice8.jpg", "invoice9.jpg", "invoice11.jpg", "invoice12.jpg"):
            dup = _by_name(report["results"], name)
            assert dup["identity_action"] == "quarantined"
            assert dup["extraction_status"] == "MANUAL_REVIEW"
            assert dup["row_id"] == part["row_id"]
            assert dup["chunks"] == 0
            assert "conflicting total" in dup["conflict"]
            # The duplicate never gets its own row — the kept row wins.
            assert storage.sqlite().get_by_image_path(inbox / name) is None
        row10b = storage.sqlite().get(part["row_id"])
        assert row10b["extraction_status"] == "MANUAL_REVIEW"
        dup_sources = db._conn.execute(
            "SELECT image_path, note FROM invoice_sources WHERE invoice_id=?",
            (part["row_id"],),
        ).fetchall()
        assert len(dup_sources) == 4
        assert all("conflicting total" in r["note"] for r in dup_sources)

        # The whole store agrees with the invariant: 1 good identity row +
        # 1 partial identity row + 3 path-keyed (unidentified) down rows
        # = 5 rows, not 15.
        count = db._conn.execute("SELECT COUNT(*) FROM invoices").fetchone()[0]
        assert count == 5

        # The knob schedule actually ran, cumulative as promised.
        hist = store.cycle_history(inbox / "invoice8.jpg")
        assert [a["config"] for a in hist["attempts"]] == EXPECTED_CONFIGS
        assert hist["best_attempt_id"] is not None  # the cycle was closed

        # --- down: 4 failed attempts, ERROR row, nothing lost. ---
        down = _by_name(report["results"], "invoice15.jpg")
        assert down["extraction_status"] == OUTCOME_ERROR
        assert down["ocr_retries"] == 4
        assert down["best_score"] == 0.0
        assert down["processed_path"] is None
        assert down["markdown_path"] is None
        assert not (outbox / day / "invoice15_processed.jpg").exists()
        assert (outbox / day / "invoice15_original.jpg").exists()

        row15 = storage.sqlite().get_by_image_path(inbox / "invoice15.jpg")
        assert row15 is not None
        assert row15["extraction_status"] == OUTCOME_ERROR
        assert row15["ocr_retries"] == 4
        assert row15["best_score"] == 0.0
        assert row15["processed_path"] is None
        assert row15["original_path"] == down["original_path"]

        hist15 = store.cycle_history(inbox / "invoice15.jpg")
        assert [a["attempt"] for a in hist15["attempts"]] == [1, 2, 3, 4]
        assert all(a["outcome"] == OUTCOME_ERROR for a in hist15["attempts"])
        assert store.cycle_is_closed(inbox / "invoice15.jpg") is True

        # Same-stem protection: the md timestamp suffix distinguishes entries
        # even though this batch used unique stems.
        mds = [p.name for p in (outbox / day).iterdir() if p.name.endswith("_invoice.md")]
        assert len(mds) == len({p.name for p in (outbox / day).iterdir()
                                if p.name.endswith("_invoice.md")}) == 12

    def test_conflicting_total_is_quarantined_and_kept_row_flagged(
        self, store, storage, tmp_path, monkeypatch
    ):
        """Two images, same invoice identity, *different* totals.

        The P1 contract: the first row wins verbatim, the second is a
        conflict — quarantine, not over-write. The report must carry the
        conflict, the stored row must be flagged MANUAL_REVIEW, and the
        duplicate must leave no row of its own behind."""
        inbox = tmp_path / "inbox"
        outbox = tmp_path / "outbox"
        outbox.mkdir()
        names = ["invoice1.jpg", "invoice2.jpg"]
        _copy_images(inbox, names)

        base = {
            "invoice_number": "INV-QUAR",
            "invoice_date": "2026-05-15",
            "due_date": "2026-06-01",
            "bill_from": {"name": "Alpha Supplies"},
            "bill_to": {"name": "Beta Works"},
            "line_items": [
                {"description": "Line", "quantity": 2, "unit": "hour",
                 "unit_price": 50.0, "amount": 100.0},
            ],
            "subtotal": 100.0,
        }
        payload_a = {**base, "total": 100.0}   # clean: line sum == total
        payload_b = {**base, "total": 999.0}   # same identity, conflicting total

        b64_to_kind: dict[str, str] = {}
        for name, kind in zip(names, ("a", "b")):
            attempts = 1 if kind == "a" else 4  # B hard-fails, runs the budget
            for cfg in _attempt_configs(attempts):
                image = inbox / name
                data = encode_image(real_process(load_image(image), cfg), image)
                b64_to_kind[base64.b64encode(data).decode()] = kind

        def fake(prompt: str, b64: str) -> str:
            payload = payload_a if b64_to_kind.get(b64) == "a" else payload_b
            return json.dumps(payload, ensure_ascii=False)

        monkeypatch.setattr(invoice_html, "generate", fake)
        monkeypatch.setattr(invoice_json, "generate", fake)

        report = loop.process_inbox(inbox, outbox, store)
        assert report["processed"] == 2
        assert report["errors"] == []

        res_a = _by_name(report["results"], "invoice1.jpg")
        res_b = _by_name(report["results"], "invoice2.jpg")
        assert res_a["identity_action"] == "created"
        assert res_a["extraction_status"] == OUTCOME_SUCCESS
        assert res_b["identity_action"] == "quarantined"
        assert res_b["extraction_status"] == "MANUAL_REVIEW"
        assert "conflicting total" in res_b["conflict"]
        # The duplicate resolves to the kept row — never its own line.
        assert res_b["row_id"] == res_a["row_id"]
        assert res_b["chunks"] == 0

        db = storage.sqlite()
        kept = db.get(res_a["row_id"])
        assert kept["extraction_status"] == "MANUAL_REVIEW"  # flagged, auditable
        assert kept["total"] == payload_a["total"]            # data untouched
        assert kept["clean_text"]                              # text untouched
        assert db.get_by_image_path(inbox / "invoice2.jpg") is None

        sources = db._conn.execute(
            "SELECT image_path, note FROM invoice_sources WHERE invoice_id=?",
            (res_a["row_id"],),
        ).fetchall()
        assert len(sources) == 1
        assert Path(sources[0][0]).name == "invoice2.jpg"
        assert "conflicting total" in (sources[0][1] or "")

    def test_missing_inbox_dir_raises_file_not_found(self, store, tmp_path):
        with pytest.raises(FileNotFoundError):
            loop.process_inbox(tmp_path / "nope", tmp_path / "outbox", store)

    def test_non_image_files_in_inbox_are_left_alone(
        self, store, storage, tmp_path, monkeypatch
    ):
        inbox = tmp_path / "inbox"
        outbox = tmp_path / "outbox"
        outbox.mkdir()
        _copy_images(inbox, ["invoice1.jpg"])
        (inbox / "notes.txt").write_text("not an invoice")
        (inbox / "report.json").write_text("{}")
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, {"invoice1.jpg": "good"}))

        report = loop.process_inbox(inbox, outbox, store)

        assert report["processed"] == 1
        assert report["errors"] == []
        assert sorted(p.name for p in inbox.iterdir()) == ["notes.txt", "report.json"]

    def test_crashing_image_is_reported_and_left_in_inbox(
        self, store, storage, tmp_path, monkeypatch
    ):
        inbox = tmp_path / "inbox"
        outbox = tmp_path / "outbox"
        outbox.mkdir()
        names = ["invoice1.jpg", "invoice2.jpg", "invoice3.jpg"]
        _copy_images(inbox, names)
        kinds = {"invoice1.jpg": "good", "invoice2.jpg": "good", "invoice3.jpg": "good"}
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, kinds))

        # A crash outside the per-pass guards (the engine itself blows up)
        # must contain to that one image — the batch keeps going.
        def boom(img, cfg):
            if Path(img).stem == "invoice3":
                raise MemoryError("simulated OOM in the engine")
            return real_process(img, cfg)

        monkeypatch.setattr(loop, "process", boom)

        report = loop.process_inbox(inbox, outbox, store)

        assert report["processed"] == 2
        assert len(report["errors"]) == 1
        err = report["errors"][0]
        assert Path(err["image"]).name == "invoice3.jpg"
        assert "MemoryError" in err["error"] and "simulated OOM" in err["error"]

        # The crashed file stayed in the inbox for later; the others left.
        assert list(inbox.iterdir()) == [inbox / "invoice3.jpg"]
        assert [Path(r["image"]).name for r in report["results"]] == [
            "invoice1.jpg", "invoice2.jpg",
        ]

    def test_second_run_never_clobbers_a_kept_winner(
        self, store, storage, tmp_path, monkeypatch
    ):
        inbox = tmp_path / "inbox"
        outbox = tmp_path / "outbox"
        outbox.mkdir()
        _copy_images(inbox, ["invoice1.jpg"])
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, {"invoice1.jpg": "good"}))

        first = loop.process_inbox(inbox, outbox, store)
        row_id = first["results"][0]["row_id"]
        day_dir = (outbox / datetime.now().strftime("%Y-%m-%d"))

        # Same file lands back in the inbox (re-scan), and this time OCR is
        # bad all four attempts. The kept winner must be preserved.
        _copy_images(inbox, ["invoice1.jpg"])
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, {"invoice1.jpg": "partial"}))

        second = loop.process_inbox(inbox, outbox, store)
        assert second["processed"] == 1 and second["errors"] == []

        row = storage.sqlite().get(row_id)
        assert row["invoice_number"] == "INV-2026-0042"  # still the good payload
        assert row["extraction_status"] == OUTCOME_SUCCESS
        assert row["ocr_retries"] == 1
        assert row["best_score"] == 1.0
        assert Path(row["markdown_path"]).parent == day_dir

        # The kept-previous result carries the EXISTING row id, and the source
        # was still moved out (nothing duplicated in the inbox).
        result = second["results"][0]
        assert result["row_id"] == row_id
        assert list(inbox.iterdir()) == []

        # And cycle 2 (the worse one) was closed as kept-previous, not re-won.
        hist = store.cycle_history(inbox / "invoice1.jpg")
        assert hist["cycle"] == 2
        assert hist["best_processed_path"] is None

    def test_reingest_after_erase_stores_the_row_instead_of_skipping(
        self, store, storage, tmp_path, monkeypatch
    ):
        # The kept-previous guard must only hold while the kept row exists.
        # Erase + re-ingest of the same image is the operator's restore path;
        # a skipped write there would report SUCCESS and restore nothing —
        # the 2026-12-06 bad-row drill's silent no-op (INV-2026-0465).
        inbox = tmp_path / "inbox"
        outbox = tmp_path / "outbox"
        outbox.mkdir()
        _copy_images(inbox, ["invoice1.jpg"])
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, {"invoice1.jpg": "good"}))

        first = loop.process_inbox(inbox, outbox, store)
        row_id = first["results"][0]["row_id"]

        # The operator erases the row (disposable fixture data in the drill).
        assert storage.sqlite().delete_invoice(row_id) is True
        assert storage.sqlite().get(row_id) is None

        # Same file lands back in the inbox; OCR is good again.
        _copy_images(inbox, ["invoice1.jpg"])
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, {"invoice1.jpg": "good"}))

        second = loop.process_inbox(inbox, outbox, store)
        assert second["processed"] == 1 and second["errors"] == []

        result = second["results"][0]
        # Not kept-previous: the preserved row is gone, so this cycle wins
        # and the row is re-created — data, clean_text, and chunks included.
        assert result["disposition"] == "outbox"
        assert result["row_id"] is not None and result["row_id"] != row_id
        assert result["chunks"] > 0

        row = storage.sqlite().get(result["row_id"])
        assert row["invoice_number"] == "INV-2026-0042"
        assert row["extraction_status"] == OUTCOME_SUCCESS


class TestGuardrailGate:
    """P3's finalize seam, where the OCR text lands in the stores.

    Same policies as P2: ``blocked`` is data, not an error — zero store
    writes, files already written and the cycle stay, no ``errors[]`` entry.
    ``error`` fails OPEN — the row and chunks land, the rail failure is noted
    in the result and logged for the operator."""

    def _gate(self, monkeypatch, **kw):
        monkeypatch.setattr(loop, "check_ingestion", lambda text: GateDecision(**kw))

    def test_blocked_verdict_finalizes_the_files_but_writes_no_stores(
        self, store, storage, tmp_path, monkeypatch
    ):
        inbox = tmp_path / "inbox"
        outbox = tmp_path / "outbox"
        outbox.mkdir()
        _copy_images(inbox, ["invoice1.jpg"])
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, {"invoice1.jpg": "good"}))
        self._gate(
            monkeypatch, verdict="blocked", rail="self-check",
            reason="instruction injection in the invoice text",
        )

        report = loop.process_inbox(inbox, outbox, store)

        # Data, not an error: counted as processed, absent from errors, and
        # the batch stays auditable via the result, not an exception.
        assert report["processed"] == 1
        assert report["errors"] == []
        result = report["results"][0]
        assert result["disposition"] == "outbox"
        assert result["extraction_status"] == "GUARDRAIL_BLOCKED"
        assert result["guardrails"] == {
            "verdict": "blocked",
            "rail": "self-check",
            "reason": "instruction injection in the invoice text",
        }
        assert result["row_id"] is None
        assert result["chunks"] == 0

        # The gate doesn't touch the scored attempt — the loop still saw a
        # winning extraction; only the landing was vetoed.
        assert result["best"]["outcome"] == OUTCOME_SUCCESS

        # Files written before the gate stay in the day dir, and the original
        # still moved in — nothing lost, nothing reprocessable.
        day_dir = outbox / datetime.now().strftime("%Y-%m-%d")
        assert Path(result["original_path"]) == day_dir / "invoice1_original.jpg"
        assert Path(result["original_path"]).exists()
        assert Path(result["processed_path"]).exists()
        assert re.fullmatch(
            r"invoice1_\d{4}-\d{2}-\d{2}-\d{6}_invoice\.md",
            Path(result["markdown_path"]).name,
        )

        # Inbox emptied (moved, not deleted); the cycle closed like a normal win.
        assert list(inbox.iterdir()) == []
        assert store.cycle_is_closed(inbox / "invoice1.jpg") is True

        # Zero store writes: no tracking row, no clean_text, no chunks.
        assert storage.sqlite().get_by_image_path(inbox / "invoice1.jpg") is None
        assert list(storage.sqlite().all_rows()) == []
        assert storage.chroma().collection_count() == 0

    def test_rail_error_fails_open_lands_the_row_and_notes_it(
        self, store, storage, tmp_path, monkeypatch, caplog
    ):
        inbox = tmp_path / "inbox"
        outbox = tmp_path / "outbox"
        outbox.mkdir()
        _copy_images(inbox, ["invoice1.jpg"])
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, {"invoice1.jpg": "good"}))
        self._gate(monkeypatch, verdict="error", rail=None, reason="OllamaDown: no route")

        with caplog.at_level(logging.ERROR, logger="rag_for_invoices.ingestion.loop"):
            report = loop.process_inbox(inbox, outbox, store)

        assert report["processed"] == 1
        assert report["errors"] == []
        result = report["results"][0]

        # Fail OPEN (the chat seam fails closed — deliberately): the winning
        # extraction still lands, exactly like the allowed path.
        assert result["extraction_status"] == OUTCOME_SUCCESS
        assert result["row_id"] is not None
        assert result["chunks"] >= 1
        assert storage.sqlite().get_by_image_path(inbox / "invoice1.jpg")["clean_text"]
        assert storage.chroma().collection_count() >= result["chunks"]

        # The rail failure is kept in the result for an auditable batch, and
        # the operator hears about it through the error log.
        assert result["guardrails"] == {
            "verdict": "error",
            "rail": None,
            "reason": "OllamaDown: no route",
        }
        errors = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert any("guardrails ingestion gate error" in r.getMessage() for r in errors)
        assert any("OllamaDown: no route" in r.getMessage() for r in errors)


# -- set_tracking (the writer P3 adds to InvoiceStore) ------------------------


class TestSetTracking:
    def test_set_tracking_updates_allowing_only_known_tracking_columns(
        self, storage, tmp_path
    ):
        db = storage.sqlite()
        image_path = tmp_path / "src" / "invoice1.jpg"
        image_path.parent.mkdir()
        image_path.write_bytes((INBOX / "invoice1.jpg").read_bytes())
        row_id = db.upsert_invoice(GOOD_PAYLOAD, str(image_path))
        before = db.get(row_id)

        db.set_tracking(
            row_id,
            extraction_status=OUTCOME_SUCCESS,
            ocr_retries=1,
            best_score=1.0,
            markdown_path="/outbox/2026-11-26/invoice1_2026-11-26-120000_invoice.md",
            original_path="/outbox/2026-11-26/invoice1_original.jpg",
            processed_path="/outbox/2026-11-26/invoice1_processed.jpg",
        )

        row = db.get(row_id)
        assert row["extraction_status"] == OUTCOME_SUCCESS
        assert row["ocr_retries"] == 1
        assert row["best_score"] == 1.0
        assert row["markdown_path"].endswith("_invoice.md")
        assert row["original_path"].endswith("invoice1_original.jpg")
        assert row["processed_path"].endswith("invoice1_processed.jpg")
        # Payload columns untouched by the tracking update.
        assert row["invoice_number"] == before["invoice_number"] == "INV-2026-0042"

    def test_set_tracking_rejects_unknown_and_empty_calls(self, storage, tmp_path):
        db = storage.sqlite()
        image_path = tmp_path / "src" / "invoice1.jpg"
        image_path.parent.mkdir()
        image_path.write_bytes((INBOX / "invoice1.jpg").read_bytes())
        row_id = db.upsert_invoice(GOOD_PAYLOAD, str(image_path))

        with pytest.raises(ValueError):
            db.set_tracking(row_id, bogus_column="nope")
        with pytest.raises(ValueError):
            db.set_tracking(row_id)  # an empty update is a bug in the caller


class TestDeleteChunksForRow:
    """P1 dedupe seam: remove one row's chunks by id, leave the rest alone.

    The dedupe script (``scripts/dedupe_existing.py``) is the consumer — these
    tests pin the contract: targeted deletion, empty-set no-op, and failures
    that propagate rather than reading as "nothing to delete"."""

    _MD_A = "# Invoice A\n\nAcme Corp, one line for a hundred."
    _MD_B = "# Invoice B\n\nGlobex Ltd, two lines for a couple."

    def test_delete_chunks_for_row_with_no_chunks_returns_zero(self, storage):
        c = storage.chroma()
        assert c.collection_count() == 0
        # Empty collection: the delete call must not run or raise.
        assert c.delete_chunks_for_row(99) == 0

    def test_delete_chunks_for_row_removes_only_that_row(self, storage):
        db = storage.sqlite()
        c = storage.chroma()
        path_a = Path("/seed/invoice_a.png")
        path_b = Path("/seed/invoice_b.png")
        row_a = db.upsert_invoice(GOOD_PAYLOAD, str(path_a))
        row_b = db.upsert_invoice(GOOD_PAYLOAD, str(path_b))
        assert c.add_chunks(row_a, self._MD_A) >= 1
        assert c.add_chunks(row_b, self._MD_B) >= 1
        both = c.collection_count()
        assert both >= 2

        n_a = len(c._existing_ids(row_a))  # noqa: SLF001 -- test-only
        assert n_a >= 1
        removed = c.delete_chunks_for_row(row_a)
        assert removed == n_a
        # Row A's chunks are gone; row B's remain, untouched.
        assert c.delete_chunks_for_row(row_a) == 0  # nothing left to remove
        assert c.collection_count() == both - removed
        assert c.delete_chunks_for_row(row_b) >= 1

    def test_delete_chunks_for_row_propagates_store_failures(self, storage, monkeypatch):
        c = storage.chroma()
        monkeypatch.setattr(
            c._store,
            "get",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("chroma down")),
        )
        # A lookup failure must NOT be read as "no chunks" and silently no-op.
        with pytest.raises(RuntimeError, match="chroma down"):
            c.delete_chunks_for_row(1)
