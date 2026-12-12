"""End-to-end attempt flow on real inbox images — the contract P2 must honor.

Real image bytes from ``inbox/`` → mocked ``generate`` (the POC's offline
mock style) → ``extract_invoice_lenient`` → ``assess`` → outcome policy →
``record_attempt``. Three cases pin the three outcome branches and the exact
scores the POC computes:

  invoice1  full valid payload        → SUCCESS      1.0
  invoice2  4/6 fields, 2 failed      → RETRYABLE    0.4667
  invoice3  model round-trip fails    → ERROR        0.0 (payload None)

The outcome policy and the BLOB contract (no payload → no enhanced BLOB)
are the POC's ``tools/main.py`` semantics; P2 ports that loop into the
package, and these are the assertions it has to keep passing.
"""

import dataclasses
import json
from pathlib import Path

import pytest
import requests

import rag_for_invoices
from rag_for_invoices.ingestion import invoice_json
from rag_for_invoices.ingestion.invoice_json import extract_invoice_lenient
from rag_for_invoices.ingestion.preprocessing.config import MAX_ATTEMPTS, PreprocessConfig
from rag_for_invoices.ingestion.preprocessing.quality import (
    OUTCOME_ERROR,
    OUTCOME_MANUAL_REVIEW,
    OUTCOME_RETRYABLE,
    OUTCOME_SUCCESS,
    SUCCESS_THRESHOLD,
    assess,
)

INBOX = Path(rag_for_invoices.__file__).resolve().parent / "inbox"


def _lines(n: int, amount: float = 100.0) -> list[dict]:
    return [
        {"description": f"Line {i + 1}", "quantity": 1, "unit": "hour",
         "unit_price": amount, "amount": amount}
        for i in range(n)
    ]


# --- the three model answers ----------------------------------------------------

GOOD_PAYLOAD = {
    "invoice_number": "INV-2026-0042",
    "invoice_date": "2026-04-14",
    "currency": "EUR",
    "bill_from": {"name": "ACME GmbH", "address": "Industriestraße 1",
                  "email": "billing@acme.example"},
    "bill_to": {"name": "Nordwind Logistik", "address": "Hafenweg 7"},
    "line_items": _lines(8, 900.0),
    "subtotal": 7200.0,
    "total": 7200.0,
}

# bill_to mangled to a string and total to a non-number: exactly two
# validation errors, so 4 of the 6 meaningful fields remain.
PARTIAL_PAYLOAD = {
    "invoice_number": "INV-9001",
    "invoice_date": "2026-05-02",
    "bill_from": {"name": "Inkwell Press"},
    "bill_to": "should be an object; the model mangled it",
    "line_items": _lines(8),
    "total": "unparseable",
}


# --- attempt bookkeeping (POC _run_attempt contract, engine arrives in P2) -------

def _outcome_for(payload: dict | None, score: float, attempt: int) -> str:
    """The tool-layer outcome policy — verbatim from the POC's tools/main.py.
    P2 ports this into the package; the flow test pins the contract now."""
    if payload is None:
        return OUTCOME_ERROR
    if score >= SUCCESS_THRESHOLD:
        return OUTCOME_SUCCESS
    if attempt < MAX_ATTEMPTS:
        return OUTCOME_RETRYABLE
    return OUTCOME_MANUAL_REVIEW


def _run_flow_attempt(store, image, cycle: int, attempt: int, config: dict) -> dict:
    """One attempt, bookkeeping only. Mirrors POC ``_run_attempt``: a failed
    model round-trip leaves ``payload`` None (transport error), the record
    stores the enhanced BLOB only when a payload exists."""
    enhanced = b"enhanced-image-bytes"
    payload, failed = None, []
    try:
        payload, failed = extract_invoice_lenient(image)
    except FileNotFoundError:
        raise
    except Exception:  # Ollama down / transport error — no round-trip at all
        payload, failed = None, []
    quality = assess(payload, failed)
    outcome = _outcome_for(payload, quality.score, attempt)
    store.record_attempt(
        image, cycle, attempt, config,
        quality.score, quality.to_metrics_dict(), outcome,
        enhanced if payload is not None else None,  # BLOB contract, POC verbatim
        payload,
    )
    return {"outcome": outcome, "score": quality.score, "failed": failed}


def _defaults() -> dict:
    return dataclasses.asdict(PreprocessConfig())


# --- the three branches --------------------------------------------------------

def test_flow_full_payload_scores_one_and_succeeds(store, monkeypatch):
    image = (Path(rag_for_invoices.__file__).resolve().parent / "inbox" / "invoice1.jpg")
    monkeypatch.setattr(invoice_json, "generate",
                        lambda prompt, b64: json.dumps(GOOD_PAYLOAD, ensure_ascii=False))

    run = _run_flow_attempt(store, image, 1, 1, _defaults())

    assert run["outcome"] == OUTCOME_SUCCESS
    assert run["score"] == 1.0
    assert run["failed"] == []

    (row,) = store.attempts_in_cycle(image, 1)
    saved = json.loads(row["payload"])
    assert saved["invoice_number"] == "INV-2026-0042"
    assert saved["total"] == 7200.0
    assert len(saved["line_items"]) == 8
    assert "ERROR" not in json.dumps(saved)
    # BLOB contract: payload stood, so the enhanced image is recorded.
    assert store.enhanced_bytes(image, 1, 1) == b"enhanced-image-bytes"
    metrics = json.loads(row["metrics"])
    assert metrics["payload_ok"] is True
    assert metrics["line_count"] == 8
    assert metrics["missing_fields"] == []
    assert metrics["error_count"] == 0


def test_flow_two_failed_fields_scores_0_4667_and_is_retryable(store, monkeypatch):
    image = Path(rag_for_invoices.__file__).resolve().parent / "inbox" / "invoice2.jpg"
    monkeypatch.setattr(invoice_json, "generate",
                        lambda prompt, b64: json.dumps(PARTIAL_PAYLOAD, ensure_ascii=False))

    run = _run_flow_attempt(store, image, 1, 1, _defaults())

    assert run["outcome"] == OUTCOME_RETRYABLE
    # 0.30·(4/6) + 0.20·min(1, 8/8) + 0.20·(1 − 2/3) = 0.4667
    assert run["score"] == 0.4667
    assert run["failed"] == ["bill_to", "total"]

    (row,) = store.attempts_in_cycle(image, 1)
    saved = json.loads(row["payload"])
    assert saved["bill_to"] == "ERROR"
    assert saved["total"] == "ERROR"
    assert len(saved["line_items"]) == 8
    assert store.enhanced_bytes(image, 1, 1) == b"enhanced-image-bytes"
    metrics = json.loads(row["metrics"])
    assert metrics["error_count"] == 2
    assert metrics["missing_fields"] == ["bill_to", "total"]
    # Cycle stays open for retries — a failed attempt #1 is not the end.
    assert store.cycle_is_closed(image) is False
    assert store.next_attempt(image) == (1, 2)


def test_flow_transport_failure_is_error_with_null_payload(store, monkeypatch):
    image = Path(rag_for_invoices.__file__).resolve().parent / "inbox" / "invoice3.jpg"

    def raise_transport(prompt: str, b64: str) -> str:
        raise requests.exceptions.ConnectionError("Ollama down")

    monkeypatch.setattr(invoice_json, "generate", raise_transport)

    run = _run_flow_attempt(store, image, 1, 1, _defaults())

    assert run["outcome"] == OUTCOME_ERROR
    assert run["score"] == 0.0

    (row,) = store.attempts_in_cycle(image, 1)
    assert row["payload"] is None
    # BLOB contract: no payload → no enhanced image BLOB.
    assert store.enhanced_bytes(image, 1, 1) is None
    assert json.loads(row["metrics"])["error_count"] == 0
    # Budget not exhausted, so the cycle is still retryable — P2's
    # retry_preprocessing can pick it up at attempt 2.
    assert store.cycle_is_closed(image) is False


def test_flow_missing_image_still_raises_filenotfound(store):
    image = Path(rag_for_invoices.__file__).resolve().parent / "inbox" / "does-not-exist.jpg"

    with pytest.raises(FileNotFoundError):
        _run_flow_attempt(store, image, 1, 1, _defaults())
