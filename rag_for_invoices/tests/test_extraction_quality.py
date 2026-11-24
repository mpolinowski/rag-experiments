"""Deterministic quality scoring for extraction attempts (P1).

``assess`` is pure and must never raise on any payload shape: the retry loop
survives on its output, so the score and every metric behind it are contract.
"""

from rag_for_invoices.ingestion.preprocessing.quality import (
    OUTCOME_SUCCESS,
    SUCCESS_THRESHOLD,
    QualityReport,
    assess,
)

MEANINGFUL_FIELDS = (
    "invoice_number",
    "invoice_date",
    "bill_from",
    "bill_to",
    "line_items",
    "total",
)


def _line(i: int, amount: float = 10.0) -> dict:
    return {"description": f"Line {i}", "quantity": 1, "unit_price": amount, "amount": amount}


GOOD_PAYLOAD = {
    "invoice_number": "INV-2026-001",
    "invoice_date": "2026-11-01",
    "bill_from": {"name": "Acme"},
    "bill_to": {"name": "Globex"},
    "line_items": [_line(i) for i in range(8)],
    "total": 80.0,
}


def test_extraction_threshold_constant_is_half():
    assert SUCCESS_THRESHOLD == 0.5
    assert OUTCOME_SUCCESS == "SUCCESS"


def test_extraction_perfect_payload_scores_one():
    report = assess(GOOD_PAYLOAD, failed=[])

    assert report.score == 1.0
    assert report.payload_ok is True
    assert report.missing_fields == ()
    assert report.line_count == 8
    assert report.sum_mismatches_total is False


def test_extraction_payload_none_is_zero_floor():
    """No model round-trip at all: everything missing, score floored at 0."""
    report = assess(None, failed=["invoice_number", "line_items"])

    assert report.score == 0.0
    assert report.payload_ok is False
    assert report.missing_fields == MEANINGFUL_FIELDS
    assert report.line_count == 0
    assert report.error_count == 2


def test_extraction_error_markers_penalize_payload():
    payload = {**GOOD_PAYLOAD, "total": "ERROR"}
    report = assess(payload, failed=["total"])

    # payload_ok = False, 5/6 fields, 8 lines, 1 error:
    #   0 + 0.30*(5/6) + 0.20*1 + 0.20*(1 - 1/3) = 0.6167
    assert report.payload_ok is False
    assert report.error_count == 1
    assert report.score == round(0.30 * 5 / 6 + 0.20 + 0.20 * 2 / 3, 4)


def test_extraction_empty_line_items_counts_as_missing():
    payload = {**GOOD_PAYLOAD, "line_items": []}

    assert "line_items" in assess(payload, []).missing_fields


def test_extraction_error_marker_value_counts_as_missing():
    payload = {**GOOD_PAYLOAD, "invoice_number": "ERROR"}

    assert "invoice_number" in assess(payload, failed=["invoice_number"]).missing_fields


def test_extraction_sum_vs_total_within_one_percent_is_not_flagged():
    """Legit invoices differ by tax/rounding — the tolerance absorbs it."""
    payload = {**GOOD_PAYLOAD, "total": 80.79}  # off by 0.79 < 1% of 80

    assert assess(payload, []).sum_mismatches_total is False
    assert assess(payload, []).score == assess(GOOD_PAYLOAD, []).score


def test_extraction_sum_vs_total_beyond_tolerance_is_flagged():
    payload = {**GOOD_PAYLOAD, "total": 84.0}  # off by 4.0 > max(0.02, 0.8)

    assert assess(payload, []).sum_mismatches_total is True


def test_extraction_small_total_uses_two_cent_floor():
    """For small totals the 1% rule gets minuscule; the 2 cent floor dominates."""
    base = {
        "invoice_number": "INV-1",
        "line_items": [_line(i, 0.1) for i in range(8)],  # sum = 0.80
    }
    near = assess({**base, "total": 0.81}, [])  # diff 0.01 <= 0.02
    far = assess({**base, "total": 0.83}, [])  # diff 0.03 > 0.02

    assert near.sum_mismatches_total is False
    assert far.sum_mismatches_total is True


def test_extraction_sum_vs_total_flag_is_informational_not_in_score():
    """The flag never changes the score — it is surfaced, not penalized."""
    exact = assess(GOOD_PAYLOAD, []).score
    mismatched = assess({**GOOD_PAYLOAD, "total": 999.0}, []).score

    assert assess({**GOOD_PAYLOAD, "total": 999.0}, []).sum_mismatches_total is True
    # Only the informational float differs; the score formula ignores it.
    assert abs(exact - mismatched) < 1e-9


def test_extraction_metrics_dict_carries_explainable_part_only():
    report = assess(GOOD_PAYLOAD, [])
    d = report.to_metrics_dict()

    assert isinstance(report, QualityReport)
    assert "score" not in d
    assert d["payload_ok"] is True
    assert d["line_count"] == 8
    assert set(d["present_fields"]) == set(MEANINGFUL_FIELDS)


def test_extraction_assess_never_raises_on_garbage():
    """Whatever GLM-OCR spits back, assess produces a report — it must not crash the loop."""
    garbage = {"line_items": "not a list", "total": "ERROR", "bill_from": 42, "extra": {"a": {}}}
    report = assess(garbage, failed=["a", "b", "c", "d"])

    assert 0.0 <= report.score <= 1.0
    assert report.error_count == 4
