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


# --- P1 named hard checks -------------------------------------------------------

def test_perfect_payload_passes_all_named_checks():
    report = assess(GOOD_PAYLOAD, failed=[])

    assert report.hard_failures == ()


def test_role_swapped_bill_from_and_bill_to_is_flagged():
    """The failure mode P1 exists for: both sides read as the same party."""
    payload = {**GOOD_PAYLOAD, "bill_from": {"name": "Tech Solutions", "address": "1 Way"},
               "bill_to": {"name": "Tech Solutions", "address": "1 Way"}}

    assert assess(payload, []).hard_failures == ("bill_from_equals_bill_to",)


def test_same_party_shared_object_is_flagged():
    party = {"name": "Tech Solutions"}
    payload = {**GOOD_PAYLOAD, "bill_from": party, "bill_to": party}

    assert "bill_from_equals_bill_to" in assess(payload, []).hard_failures


def test_distinct_parties_are_not_flagged():
    assert "bill_from_equals_bill_to" not in assess(GOOD_PAYLOAD, []).hard_failures


def test_error_marked_party_is_not_judged():
    """Absent parties already pay the fields penalty — the check doesn't re-punish."""
    payload = {**GOOD_PAYLOAD, "bill_to": "ERROR"}

    assert "bill_from_equals_bill_to" not in assess(payload, failed=["bill_to"]).hard_failures


def test_line_sum_mismatching_subtotal_is_flagged():
    payload = {**GOOD_PAYLOAD, "subtotal": 40.0}  # lines sum to 80.0

    assert assess(payload, []).hard_failures == ("line_sum_mismatch",)


def test_line_sum_within_tolerance_is_not_flagged():
    """Same rounding rule as the informational flag: 1% of the subtotal."""
    payload = {**GOOD_PAYLOAD, "subtotal": 80.75}  # off by 0.75 <= 1% of 80.75

    assert "line_sum_mismatch" not in assess(payload, []).hard_failures


def test_line_sum_falls_back_to_total_when_subtotal_absent():
    """No subtotal on the payload: check against the total instead."""
    good = assess(GOOD_PAYLOAD, [])  # 8 lines x 10.0 = 80.0 = total
    bad = assess({**GOOD_PAYLOAD, "total": 70.0}, [])  # off by 10 > 0.70

    assert "line_sum_mismatch" not in good.hard_failures
    assert "line_sum_mismatch" in bad.hard_failures


def test_tax_math_mismatch_is_flagged():
    payload = {**GOOD_PAYLOAD, "subtotal": 80.0, "tax_rate": 8.5, "total": 95.0}
    # 80 * 1.085 = 86.8 — off by 8.2 > 0.895.

    assert "tax_math_mismatch" in assess(payload, []).hard_failures


def test_correct_tax_math_is_not_flagged():
    payload = {**GOOD_PAYLOAD, "subtotal": 80.0, "tax_rate": 8.5, "total": 86.80}

    assert assess(payload, []).hard_failures == ()


def test_hard_checks_not_judged_without_their_fields():
    """GOOD_PAYLOAD has no subtotal/tax fields at all: nothing to judge."""
    no_parties = {k: v for k, v in GOOD_PAYLOAD.items() if k not in ("bill_from", "bill_to")}

    assert assess(GOOD_PAYLOAD, []).hard_failures == ()
    assert assess(no_parties, []).hard_failures == ()
    assert assess(None, failed=["total"]).hard_failures == ()


def test_hard_failures_do_not_change_the_score():
    """Score is the leniency dial; the checks carry the verdict. Mirrors the
    pinned informational-flag independence (score formula untouched)."""
    clean = assess(GOOD_PAYLOAD, []).score
    swapped = assess({**GOOD_PAYLOAD, "bill_to": {"name": "Acme"}}, []).score
    bad_sum = assess({**GOOD_PAYLOAD, "subtotal": 40.0}, []).score

    assert swapped == clean
    assert bad_sum == clean
