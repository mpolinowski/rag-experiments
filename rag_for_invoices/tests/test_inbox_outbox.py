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

        # Row is keyed by the ORIGINAL inbox path, tracking columns point at
        # the outbox, and the cross-store id agrees.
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

        # --- partial: 4 attempts, best = attempt 1, kept as RETRYABLE. ---
        part = _by_name(report["results"], "invoice8.jpg")
        assert part["extraction_status"] == OUTCOME_RETRYABLE
        assert part["ocr_retries"] == 4
        assert part["best_score"] == 0.4667
        assert part["best"]["attempt"] == 1
        assert part["best"]["outcome"] == OUTCOME_RETRYABLE
        row8 = storage.sqlite().get_by_image_path(inbox / "invoice8.jpg")
        assert row8["extraction_status"] == OUTCOME_RETRYABLE
        assert row8["ocr_retries"] == 4
        assert row8["best_score"] == 0.4667
        assert row8["clean_text"]
        assert (outbox / day / "invoice8_processed.jpg").exists()
        assert (outbox / day / "invoice8_original.jpg").exists()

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
