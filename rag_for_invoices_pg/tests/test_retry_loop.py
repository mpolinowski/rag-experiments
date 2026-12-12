"""Retry-loop tests: cycle policy, refusal order, finalize, and the report
shapes P2's storage wiring will build on.

Style is the POC's offline mock: real inbox images copied to ``tmp_path``
(finalize writes output beside the source, so the package dir stays clean),
mocked ``generate`` (the Ollama seam), a real ``AttemptStore``. Covers:

  * SUCCESS on attempt 1 finalizes immediately (winner image + JSON output
    land beside the source, cycle closes);
  * RETRYABLE / ERROR return the mid-cycle attempt report with the POC's
    verbatim hints;
  * refusal messages and order (open cycle, empty changes, no cycle,
    exhausted budget, missing file after an open cycle);
  * cumulative retry tuning (unlisted knobs keep the previous attempt's values);
  * budget exhaustion finalizes on the 4th attempt with the cycle's best;
  * the best-preservation guard (a later cycle never clobbers a kept winner);
  * no-payload finalize (model down the whole time).
"""

import json
import logging
from pathlib import Path

import pytest
import requests

import rag_for_invoices
from rag_for_invoices.guardrails import GateDecision
from rag_for_invoices.ingestion import invoice_html
from rag_for_invoices.ingestion import invoice_json
from rag_for_invoices.ingestion import loop
from rag_for_invoices.storage import bm25_search
from rag_for_invoices.ingestion.preprocessing.config import MAX_ATTEMPTS, PreprocessConfig
from rag_for_invoices.ingestion.preprocessing.quality import (
    OUTCOME_ERROR,
    OUTCOME_RETRYABLE,
    OUTCOME_SUCCESS,
    SUCCESS_THRESHOLD,
)

INBOX = Path(rag_for_invoices.__file__).resolve().parent / "inbox"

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

# 4 of 6 meaningful fields → deterministic score 0.4667 (below threshold).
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


def _copy_image(tmp_path, name: str) -> Path:
    dst = tmp_path / name
    dst.write_bytes((INBOX / name).read_bytes())
    return dst


def _mock_generate(monkeypatch, payload: dict):
    """Both model passes return the payload as plain text.

    Patched on the module global in *each* pass's namespace — the loop
    doesn't care which prompt came back, only that a round-trip happened.
    The HTML pass sees no ``<table>`` in its text, so it passes it through
    as-is and ``render_markdown`` yields non-empty markdown."""
    fake = lambda prompt, b64: json.dumps(payload, ensure_ascii=False)
    monkeypatch.setattr(invoice_html, "generate", fake)
    monkeypatch.setattr(invoice_json, "generate", fake)


def _mock_generate_down(monkeypatch):
    def raise_transport(prompt: str, b64: str) -> str:  # pragma: no cover - raises
        raise requests.exceptions.ConnectionError("Ollama down")

    monkeypatch.setattr(invoice_html, "generate", raise_transport)
    monkeypatch.setattr(invoice_json, "generate", raise_transport)


def _scratch_leftovers(image: Path) -> list[Path]:
    return list(image.parent.glob(f"{image.stem}__preproc_*{image.suffix}"))


class TestExtract:
    def test_full_payload_finalizes_cycle_and_promotes_winner(
        self, store, storage, tmp_path, monkeypatch
    ):
        image = _copy_image(tmp_path, "invoice1.jpg")
        _mock_generate(monkeypatch, GOOD_PAYLOAD)

        report = loop.extract_invoice_from_image(image, store)

        # Finalize report, POC shape: image/cycle/best/json/winner_image.
        assert report["cycle"] == 1
        assert report["best"] == {
            "attempt": 1,
            "score": 1.0,
            "outcome": OUTCOME_SUCCESS,
            "config": {
                "clahe_clip": 2.0,
                "clahe_tile": 8,
                "sharpen_strength": 0.0,
            },
        }
        assert report["json"]["success"] is True
        assert report["json"]["status"] == "ok"
        assert report["json"]["failed_fields"] == []
        assert report["markdown"] == {
            "success": True,
            "status": "ok",
            "output_md": str(tmp_path / "invoice1.md"),
            "output_html": str(tmp_path / "invoice1.html"),
        }

        # Output written beside the source (all three of them); the source
        # itself is untouched.
        output = Path(report["json"]["output"])
        assert output.parent == tmp_path
        assert json.loads(output.read_text(encoding="utf-8"))["invoice_number"] == "INV-2026-0042"
        assert (tmp_path / "invoice1.html").read_text(encoding="utf-8").strip()
        assert (tmp_path / "invoice1.md").read_text(encoding="utf-8").strip()
        assert image.exists()

        # Storage: one row, disposition in-place, chunks appended.
        assert report["storage"]["row_id"] >= 1
        assert report["storage"]["image"] == str(image)
        assert report["storage"]["disposition"] == "in-place"
        assert report["storage"]["chunks"] >= 1

        # Cross-store: the same row id links SQLite ground truth to the
        # Chroma chunks, and the BM25 corpus is the row's clean text.
        row_id = report["storage"]["row_id"]
        rows = list(storage.sqlite().all_rows())  # materialize: generator
        assert dict(rows)[row_id].strip()  # clean_text populated
        assert storage.chroma().collection_count() == report["storage"]["chunks"]
        assert storage.chroma().search("invoice ACME Nordwind", k=1)[0]["invoice_id"] == row_id
        assert bm25_search(rows, "ACME Nordwind")[0]["row_id"] == row_id

        # Winner image promoted, and it is exactly the enhanced bytes the
        # model saw for attempt 1 (BLOB contract).
        winner = Path(report["winner_image"])
        stored = store.enhanced_bytes(image, 1, 1)
        assert winner.read_bytes() == stored
        assert stored != image.read_bytes()  # the engine actually did something

        # Cycle is closed; nothing left to retry.
        assert store.cycle_is_closed(image) is True
        hist = store.cycle_history(image)
        assert hist["best_attempt_id"] is not None
        assert hist["best_processed_path"] == str(winner)
        assert _scratch_leftovers(image) == []

    def test_retryable_attempt_returns_attempt_report_with_hint(
        self, store, tmp_path, monkeypatch
    ):
        image = _copy_image(tmp_path, "invoice2.jpg")
        _mock_generate(monkeypatch, PARTIAL_PAYLOAD)

        report = loop.extract_invoice_from_image(image, store)

        assert set(report) == {
            "image", "cycle", "attempt", "outcome", "score", "config", "metrics",
            "json", "markdown", "hint",
        }
        assert report["outcome"] == OUTCOME_RETRYABLE
        assert report["score"] == 0.4667
        assert report["cycle"] == 1
        assert report["attempt"] == 1
        assert report["json"] == {
            "success": False,
            "status": "errors_marked",
            "failed_fields": ["bill_to", "total"],
        }
        # Pass 2 ran on the same scratch image (independent of pass-1's
        # outcome): the mock's text renders to non-empty markdown.
        assert report["markdown"] == {"success": True, "status": "ok"}
        assert report["hint"] == (
            f"score 0.4667 is below the {SUCCESS_THRESHOLD} pass "
            f"threshold; attempt 1 of {MAX_ATTEMPTS} is recorded. Inspect "
            "'json.failed_fields' and 'metrics.missing_fields', then call "
            "retry_preprocessing with a *different* knob set (changes are "
            "cumulative on this attempt's config) — remaining budget: "
            f"{MAX_ATTEMPTS - 1} attempt(s)."
        )

        # Cycle stays open for retry; the enhanced BLOB is recorded.
        assert store.cycle_is_closed(image) is False
        assert store.next_attempt(image) == (1, 2)
        assert store.enhanced_bytes(image, 1, 1) is not None
        assert _scratch_leftovers(image) == []

    def test_transport_failure_is_error_with_null_payload_and_hint(
        self, store, tmp_path, monkeypatch
    ):
        image = _copy_image(tmp_path, "invoice3.jpg")
        _mock_generate_down(monkeypatch)

        report = loop.extract_invoice_from_image(image, store)

        assert report["outcome"] == OUTCOME_ERROR
        assert report["score"] == 0.0
        assert report["json"] == {
            "success": False,
            "status": "api_error",
            "error": "ConnectionError: Ollama down",
            "output": None,
        }
        # Pass 2 hit the same transport wall — both blocks report the failure.
        assert report["markdown"] == {
            "success": False,
            "status": "api_error",
            "error": "ConnectionError: Ollama down",
            "output_md": None,
            "output_html": None,
        }
        assert report["hint"] == (
            "the model pass failed entirely (see 'json.error') — score 0.0. "
            f"Attempt 1 of {MAX_ATTEMPTS} is recorded; check that the "
            "OCR service is reachable, then retry_preprocessing, or let the "
            "budget run out for manual review."
        )
        # BLOB contract: no payload → no enhanced image BLOB.
        assert store.enhanced_bytes(image, 1, 1) is None
        (row,) = store.attempts_in_cycle(image, 1)
        assert row["payload"] is None
        assert store.cycle_is_closed(image) is False

    def test_missing_image_refused_before_any_store_access(
        self, store, tmp_path, monkeypatch
    ):
        _mock_generate(monkeypatch, GOOD_PAYLOAD)
        missing = tmp_path / "nope.jpg"
        with pytest.raises(FileNotFoundError, match=f"image not found: {missing}"):
            loop.extract_invoice_from_image(missing, store)
        with pytest.raises(FileNotFoundError):
            loop.extract_invoice_from_image(str(missing), store)

    def test_unknown_knob_refused_at_the_boundary(self, store, tmp_path, monkeypatch):
        image = _copy_image(tmp_path, "invoice1.jpg")
        _mock_generate(monkeypatch, GOOD_PAYLOAD)
        with pytest.raises(ValueError, match=r"unknown preprocessing knob\(s\)"):
            loop.extract_invoice_from_image(image, store, changes={"gamma": 2.0})

    def test_reextract_refuses_while_cycle_is_open(self, store, tmp_path, monkeypatch):
        image = _copy_image(tmp_path, "invoice2.jpg")
        _mock_generate(monkeypatch, PARTIAL_PAYLOAD)
        loop.extract_invoice_from_image(image, store)

        with pytest.raises(RuntimeError) as exc:
            loop.extract_invoice_from_image(image, store)
        assert str(exc.value) == (
            "cycle 1 for "
            f"{image} is still open — call "
            f"retry_preprocessing for attempts 2-{MAX_ATTEMPTS}; only once the "
            "cycle is finalized can extract_invoice_from_image start a fresh one"
        )


class TestHardGate:
    """P1: the named consistency checks gate the outcome, not the score.
    A full-score payload that contradicts itself must not succeed — and at
    finalize it must not displace a consistent attempt either."""

    def test_full_score_hard_failure_is_never_success(self, store, tmp_path, monkeypatch):
        """Attempt 1, score 1.0, line sum 7200 misses the subtotal of 40:
        MANUAL_REVIEW — and the cycle stays OPEN for a retry with different
        knobs. The hint names the failing check."""
        image = _copy_image(tmp_path, "invoice1.jpg")
        _mock_generate(monkeypatch, {**GOOD_PAYLOAD, "subtotal": 40.0})

        report = loop.extract_invoice_from_image(image, store)

        assert report["score"] == 1.0
        assert report["outcome"] == "MANUAL_REVIEW"
        assert report["metrics"]["hard_failures"] == ["line_sum_mismatch"]
        assert "line_sum_mismatch" in report["hint"]
        assert "failed the named consistency checks" in report["hint"]
        assert store.cycle_is_closed(image) is False
        assert store.next_attempt(image) == (1, 2)

    def test_verdict_beats_score_at_finalize(self, store, tmp_path, monkeypatch):
        """Whole cycle contradictory: finalize still persists the
        best-scoring contradiction for review (a payload is reviewable even
        when wrong) — and the report doesn't pretend it passed."""
        image = _copy_image(tmp_path, "invoice3.jpg")
        _mock_generate(monkeypatch, {**GOOD_PAYLOAD, "subtotal": 40.0})

        first = loop.extract_invoice_from_image(image, store)
        r2 = loop.retry_preprocessing(image, store, {"clahe_clip": 3.0})
        r3 = loop.retry_preprocessing(image, store, {"clahe_tile": 12})
        final = loop.retry_preprocessing(image, store, {"sharpen_strength": 0.4})

        assert (first["outcome"], r2["outcome"], r3["outcome"]) == (
            "MANUAL_REVIEW", "MANUAL_REVIEW", "MANUAL_REVIEW",
        )
        # Attempt 4 finalizes: the highest contradiction (1.0, attempt 1)
        # is the best available for review, and it is persisted.
        assert final["best"]["attempt"] == 1
        assert final["best"]["score"] == 1.0
        assert final["best"]["outcome"] == "MANUAL_REVIEW"
        assert final["storage"]["row_id"] >= 1
        assert store.cycle_is_closed(image) is True

    def test_consistent_attempt_beats_highbutcontradictory_at_finalize(
        self, store, tmp_path, monkeypatch
    ):
        """Attempt 1 scores 1.0 but fails a named check; attempts 2..4 are
        consistent at 0.4667 (RETRYABLE, budget ends on attempt 4). Finalize
        must keep the *consistent* attempt 2 — a 0.9 with a straight
        conscience outranks a 1.0 that lies."""
        image = _copy_image(tmp_path, "invoice1.jpg")
        _mock_generate(monkeypatch, {**GOOD_PAYLOAD, "subtotal": 40.0})
        first = loop.extract_invoice_from_image(image, store)
        assert first["outcome"] == "MANUAL_REVIEW"

        _mock_generate(monkeypatch, PARTIAL_PAYLOAD)
        r2 = loop.retry_preprocessing(image, store, {"clahe_clip": 3.0})
        r3 = loop.retry_preprocessing(image, store, {"clahe_tile": 12})
        final = loop.retry_preprocessing(image, store, {"sharpen_strength": 0.4})

        assert (r2["outcome"], r3["outcome"]) == (OUTCOME_RETRYABLE, OUTCOME_RETRYABLE)
        assert final["cycle"] == 1
        assert final["best"]["attempt"] == 2
        assert final["best"]["score"] == 0.4667
        # The consistent attempt's payload is what lands in the store.
        assert final["json"]["failed_fields"] == ["bill_to", "total"]
        assert final["storage"]["row_id"] >= 1
        assert store.cycle_is_closed(image) is True


class TestRetry:
    def test_empty_changes_refused(self, store, tmp_path, monkeypatch):
        image = _copy_image(tmp_path, "invoice2.jpg")
        _mock_generate(monkeypatch, PARTIAL_PAYLOAD)
        loop.extract_invoice_from_image(image, store)

        with pytest.raises(ValueError) as exc:
            loop.retry_preprocessing(image, store, {})
        assert str(exc.value) == "changes must set at least one knob — allowed: " \
            "['clahe_clip', 'clahe_tile', 'sharpen_strength']"

    def test_refused_when_no_cycle_exists(self, store, tmp_path, monkeypatch):
        _mock_generate(monkeypatch, PARTIAL_PAYLOAD)
        image = _copy_image(tmp_path, "invoice2.jpg")
        with pytest.raises(RuntimeError) as exc:
            loop.retry_preprocessing(image, store, {"clahe_clip": 3.0})
        assert "no extraction cycle for" in str(exc.value)
        assert "call extract_invoice_from_image first" in str(exc.value)

    def test_out_of_range_retry_knob_refused(self, store, tmp_path, monkeypatch):
        image = _copy_image(tmp_path, "invoice2.jpg")
        _mock_generate(monkeypatch, PARTIAL_PAYLOAD)
        loop.extract_invoice_from_image(image, store)
        with pytest.raises(ValueError, match=r"outside allowed range"):
            loop.retry_preprocessing(image, store, {"clahe_clip": 9.0})

    def test_cumulative_tuning_keeps_unlisted_knobs(self, store, tmp_path, monkeypatch):
        image = _copy_image(tmp_path, "invoice2.jpg")
        _mock_generate(monkeypatch, PARTIAL_PAYLOAD)
        loop.extract_invoice_from_image(image, store)
        # attempt 2: one knob moves, the rest keep attempt 1's values
        loop.retry_preprocessing(image, store, {"clahe_clip": 3.0})
        # attempt 3: a *different* knob moves, clahe_clip stays at 3.0
        loop.retry_preprocessing(image, store, {"clahe_tile": 12})

        attempts = store.cycle_history(image)["attempts"]
        assert [a["attempt"] for a in attempts] == [1, 2, 3]
        assert attempts[0]["config"] == PreprocessConfig().__dict__
        assert attempts[1]["config"] == {
            "clahe_clip": 3.0, "clahe_tile": 8, "sharpen_strength": 0.0,
        }
        assert attempts[2]["config"] == {
            "clahe_clip": 3.0, "clahe_tile": 12, "sharpen_strength": 0.0,
        }

    def test_missing_file_on_open_cycle_refused_as_missing(
        self, store, tmp_path, monkeypatch
    ):
        image = _copy_image(tmp_path, "invoice2.jpg")
        _mock_generate(monkeypatch, PARTIAL_PAYLOAD)
        loop.extract_invoice_from_image(image, store)
        image.unlink()  # gone while the cycle is open

        with pytest.raises(FileNotFoundError, match=f"image not found: {image}"):
            loop.retry_preprocessing(image, store, {"clahe_clip": 3.0})


class TestBudget:
    def _run_all_attempts(self, store, image, monkeypatch):
        loop.extract_invoice_from_image(image, store)
        mid1 = loop.retry_preprocessing(image, store, {"clahe_clip": 3.0})
        mid2 = loop.retry_preprocessing(image, store, {"clahe_tile": 12})
        final = loop.retry_preprocessing(image, store, {"sharpen_strength": 0.4})
        return mid1, mid2, final

    def test_budget_exhaustion_finalizes_with_cycle_best(
        self, store, tmp_path, monkeypatch
    ):
        image = _copy_image(tmp_path, "invoice2.jpg")
        _mock_generate(monkeypatch, PARTIAL_PAYLOAD)

        mid1, mid2, final = self._run_all_attempts(store, image, monkeypatch)

        assert (mid1["outcome"], mid1["attempt"]) == (OUTCOME_RETRYABLE, 2)
        assert (mid2["outcome"], mid2["attempt"]) == (OUTCOME_RETRYABLE, 3)

        # Attempt 4 always finalizes: best = max score, earliest attempt wins
        # ties — here attempt 1 (all attempts scored 0.4667).
        assert final["cycle"] == 1
        assert final["best"]["attempt"] == 1
        assert final["best"]["score"] == 0.4667
        assert final["best"]["outcome"] == OUTCOME_RETRYABLE  # the *recorded* outcome of attempt 1

        # Budget exhausted but a payload exists: the best attempt is still
        # kept for review (POC finalize promotes whenever payload is not None).
        assert final["json"]["success"] is False
        assert final["json"]["status"] == "errors_marked"
        assert final["json"]["failed_fields"] == ["bill_to", "total"]
        assert json.loads(Path(final["json"]["output"]).read_text(encoding="utf-8"))["bill_to"] == "ERROR"
        assert final["markdown"] == {
            "success": True,
            "status": "ok",
            "output_md": str(tmp_path / "invoice2.md"),
            "output_html": str(tmp_path / "invoice2.html"),
        }
        # A RETRYABLE best is still persisted: row upserted, chunks appended.
        assert final["storage"]["row_id"] >= 1
        assert final["storage"]["image"] == str(image)
        assert final["storage"]["disposition"] == "in-place"
        assert final["storage"]["chunks"] >= 1
        winner = Path(final["winner_image"])
        assert winner.parent == tmp_path
        assert winner.read_bytes() == store.enhanced_bytes(image, 1, 1)
        assert store.cycle_is_closed(image) is True

        # Cycle is closed now — retry is refused as finalized (the POC raises
        # this from the store before the budget check is even reached); the
        # message says "start a fresh cycle", not "file missing".
        with pytest.raises(RuntimeError) as exc:
            loop.retry_preprocessing(image, store, {"clahe_clip": 2.0})
        assert str(exc.value) == (
            f"cycle 1 for {image} is already finalized — call "
            "extract_invoice_from_image to start a fresh cycle"
        )

        # ...and a fresh extract is legal again: the cycle is finalized.
        _mock_generate(monkeypatch, GOOD_PAYLOAD)
        fresh = loop.extract_invoice_from_image(image, store)
        assert fresh["cycle"] == 2
        assert fresh["best"]["score"] == 1.0

    def test_history_reports_full_cycle_after_finalization(self, store, tmp_path, monkeypatch):
        image = _copy_image(tmp_path, "invoice2.jpg")
        _mock_generate(monkeypatch, PARTIAL_PAYLOAD)
        self._run_all_attempts(store, image, monkeypatch)

        hist = loop.get_attempt_history(image, store)
        assert hist["image"] == str(image)
        assert hist["cycle"] == 1
        assert [a["attempt"] for a in hist["attempts"]] == [1, 2, 3, 4]
        assert len(hist["attempts"]) == MAX_ATTEMPTS
        assert hist["attempts"][0]["score"] == 0.4667
        assert hist["best_attempt_id"] == hist["attempts"][0]["id"]
        # The best attempt was kept for review despite RETRYABLE outcomes.
        assert hist["best_processed_path"] == str(image.parent / f"{image.stem}_processed{image.suffix}")
        assert hist["original_image_path"] == str(image)

    def test_no_payload_cycle_finalizes_as_no_payload(self, store, tmp_path, monkeypatch):
        image = _copy_image(tmp_path, "invoice3.jpg")
        _mock_generate_down(monkeypatch)

        mid1, mid2, final = self._run_all_attempts(store, image, monkeypatch)
        assert mid1["outcome"] == OUTCOME_ERROR
        assert mid2["outcome"] == OUTCOME_ERROR
        assert final["best"]["outcome"] == OUTCOME_ERROR
        assert final["best"]["score"] == 0.0
        assert final["json"] == {
            "success": False,
            "status": "no_payload",
            # assess(None, ...) marks all six headline fields missing.
            "failed_fields": [
                "invoice_number", "invoice_date", "bill_from",
                "bill_to", "line_items", "total",
            ],
            "output": None,
        }
        assert final["markdown"] == {
            "success": False,
            "status": "no_html",
            "output_md": None,
            "output_html": None,
        }
        assert final["storage"] == {
            "row_id": None,
            "disposition": "none",
            "chunks": 0,
            "reason": "no ground-truth row (the JSON pass produced no payload)",
        }
        assert "winner_image" not in final
        assert store.cycle_is_closed(image) is True
        assert not (tmp_path / f"{image.stem}.json").exists()
        assert not (tmp_path / f"{image.stem}.html").exists()
        assert not (tmp_path / f"{image.stem}.md").exists()
        assert not (tmp_path / f"{image.stem}_processed{image.suffix}").exists()

    def test_re_finalizing_a_closed_cycle_is_idempotent(self, store, tmp_path, monkeypatch):
        image = _copy_image(tmp_path, "invoice2.jpg")
        _mock_generate(monkeypatch, PARTIAL_PAYLOAD)
        first = self._run_all_attempts(store, image, monkeypatch)[2]

        best_id = store.cycle_history(image)["best_attempt_id"]
        again = loop._finalize(image, store, 1)

        assert again["best"]["attempt"] == first["best"]["attempt"]
        assert again["best"]["score"] == first["best"]["score"]
        assert store.cycle_history(image)["best_attempt_id"] == best_id
        assert store.cycle_is_closed(image) is True


class TestBestPreservation:
    def test_later_cycle_with_worse_best_keeps_previous(
        self, store, tmp_path, monkeypatch
    ):
        image = _copy_image(tmp_path, "invoice1.jpg")

        # Cycle 1: a strong extraction gets kept.
        _mock_generate(monkeypatch, GOOD_PAYLOAD)
        first = loop.extract_invoice_from_image(image, store)
        winner = Path(first["winner_image"])
        assert winner.read_bytes() == store.enhanced_bytes(image, 1, 1)

        # Cycle 2: the model is worse the whole time and burns the budget.
        _mock_generate(monkeypatch, PARTIAL_PAYLOAD)
        loop.extract_invoice_from_image(image, store)
        loop.retry_preprocessing(image, store, {"clahe_clip": 3.0})
        loop.retry_preprocessing(image, store, {"clahe_tile": 12})
        final = loop.retry_preprocessing(image, store, {"sharpen_strength": 0.4})

        assert final["cycle"] == 2
        assert final["json"] == {"success": False, "status": "kept-previous", "output": None}
        assert final["markdown"] == {
            "success": False,
            "status": "kept-previous",
            "output_md": None,
            "output_html": None,
        }
        assert final["storage"]["disposition"] == "kept-previous"
        assert final["storage"]["row_id"] is None
        assert final["storage"]["reason"] == (
            "an earlier cycle already kept an extraction scored 1.0; this "
            "cycle's best was 0.4667 — the existing row and outputs are untouched"
        )
        assert "winner_image" not in final

        # The kept winner is untouched, and cycle 2 recorded no winner path.
        assert winner.read_bytes() == store.enhanced_bytes(image, 1, 1)
        hist = loop.get_attempt_history(image, store)
        assert hist["cycle"] == 2
        assert hist["best_processed_path"] is None
        # But cycle 1's row still points at the promoted image.
        first_hist = store.cycle_history(image)  # latest = cycle 2
        assert first_hist["cycle"] == 2
        row_1 = next(a for a in store.attempts_in_cycle(image, 1) if a["best"] == 1)
        assert row_1["best_processed_path"] == str(winner)


class TestHistory:
    def test_unknown_image_is_an_empty_cycle(self, store, tmp_path):
        image = _copy_image(tmp_path, "invoice4.jpg")
        assert loop.get_attempt_history(image, store) == {
            "image": str(image),
            "cycle": None,
            "attempts": [],
        }

    @pytest.mark.parametrize("bad", [0, -3, True, "5", 1.5])
    def test_max_attempts_validation(self, store, tmp_path, bad):
        image = tmp_path / "invoice4.jpg"
        with pytest.raises(ValueError, match="max_attempts must be a positive integer"):
            loop.get_attempt_history(image, store, max_attempts=bad)

    def test_max_attempts_truncates_newest(self, store, tmp_path, monkeypatch):
        image = _copy_image(tmp_path, "invoice2.jpg")
        _mock_generate(monkeypatch, PARTIAL_PAYLOAD)
        loop.extract_invoice_from_image(image, store)
        loop.retry_preprocessing(image, store, {"clahe_clip": 3.0})
        loop.retry_preprocessing(image, store, {"clahe_tile": 12})

        hist = loop.get_attempt_history(image, store, max_attempts=2)
        assert [a["attempt"] for a in hist["attempts"]] == [2, 3]  # newest two


class TestGuardrailGate:
    """P2 finalize seam, where the OCR markdown hits the stores.

    ``blocked`` is data, not an error: zero store writes, cycle still
    closes, no errors[] entry. ``error`` is fail-OPEN (deliberate asymmetry
    with the chat seam): the extraction still lands, the rail failure is
    kept in the report and logged for the operator."""

    def _gate(self, monkeypatch, **kw):
        monkeypatch.setattr(loop, "check_ingestion", lambda text: GateDecision(**kw))

    def test_blocked_verdict_writes_nothing_but_still_closes_the_cycle(
        self, store, storage, tmp_path, monkeypatch
    ):
        image = _copy_image(tmp_path, "invoice1.jpg")
        _mock_generate(monkeypatch, GOOD_PAYLOAD)
        self._gate(
            monkeypatch, verdict="blocked", rail="self-check",
            reason="instruction injection in the invoice text",
        )

        report = loop.extract_invoice_from_image(image, store)

        # Data, not an error: the report carries the verdict and the storage
        # block, and there is no error entry — main.py exits 0 for this batch.
        assert report["extraction_status"] == "GUARDRAIL_BLOCKED"
        assert report["guardrails"] == {
            "verdict": "blocked",
            "rail": "self-check",
            "reason": "instruction injection in the invoice text",
        }
        assert report["storage"] == {
            "row_id": None,
            "image": str(image),
            "disposition": "in-place",
            "chunks": 0,
            "reason": "blocked by the guardrail gate — no ground-truth row and no chunks",
        }

        # The gate doesn't touch the scored attempt — the loop still saw a
        # winning extraction; only the landing was vetoed.
        assert report["best"]["outcome"] == OUTCOME_SUCCESS
        assert report["json"]["success"] is True

        # Artifacts beside the source are files, not store writes — they stay
        # where the normal path would put them, and the source is untouched.
        assert (tmp_path / "invoice1.json").exists()
        assert (tmp_path / "invoice1.md").exists()
        assert (tmp_path / "invoice1.html").exists()
        assert image.exists()

        # The cycle still closes the normal way: winner promoted from the
        # attempt BLOB, finalization recorded.
        winner = Path(report["winner_image"])
        assert winner.exists()
        assert winner.read_bytes() == store.enhanced_bytes(image, 1, 1)
        assert store.cycle_is_closed(image) is True

        # Zero store writes: no ground-truth row, no clean_text, no chunks.
        assert list(storage.sqlite().all_rows()) == []
        assert storage.chroma().collection_count() == 0

    def test_rail_error_fails_open_writes_and_keeps_the_failure_in_the_report(
        self, store, storage, tmp_path, monkeypatch, caplog
    ):
        image = _copy_image(tmp_path, "invoice1.jpg")
        _mock_generate(monkeypatch, GOOD_PAYLOAD)
        self._gate(monkeypatch, verdict="error", rail=None, reason="OllamaDown: no route")

        with caplog.at_level(logging.ERROR, logger="rag_for_invoices.ingestion.loop"):
            report = loop.extract_invoice_from_image(image, store)

        # Fail OPEN (the chat seam fails closed — deliberately): the winning
        # extraction still lands in both stores, exactly like the allowed path.
        assert "extraction_status" not in report
        row_id = report["storage"]["row_id"]
        assert row_id >= 1
        assert report["storage"]["chunks"] >= 1
        assert dict(list(storage.sqlite().all_rows()))[row_id].strip()
        assert storage.chroma().collection_count() == report["storage"]["chunks"]

        # The rail failure is kept in the report for an auditable batch, and
        # the operator hears about it through the error log.
        assert report["guardrails"] == {
            "verdict": "error",
            "rail": None,
            "reason": "OllamaDown: no route",
        }
        errors = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert any("guardrails ingestion gate error" in r.getMessage() for r in errors)
        assert any("OllamaDown: no route" in r.getMessage() for r in errors)
