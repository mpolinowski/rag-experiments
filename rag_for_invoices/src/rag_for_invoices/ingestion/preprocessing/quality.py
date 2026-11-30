"""Deterministic quality scoring for a preprocessing attempt.

GLM-OCR exposes no confidence score — it either fills the JSON skeleton or
it returns garbage. "Good enough" therefore has to come from what came back,
not from how the model felt while doing it.

The score is in [0, 1]:

    0.30 * payload_ok                          # zero "ERROR" markers
    0.30 * meaningful_fields_present / 6       # required headline fields
    0.20 * min(1, line_count / 8)              # line items extracted
    0.20 * (1 - min(1, error_count / 3))       # marker penalty

The score is a leniency dial, not a verdict. Hard correctness is judged
separately by named checks (``hard_failures``): line-items sum vs.
subtotal (falling back to total when the subtotal isn't there),
``subtotal * (1 + tax_rate/100)`` vs. total, and bill_from not being
bill_to. A check whose fields are absent is "not judged" and fails
nothing — the missing-field penalty in the fields component already
priced the absence, so the checks don't re-punish it. The loop layer
downgrades a SUCCESS whose payload fails a named check: a high score
must not bless a self-contradictory invoice. ``sum_mismatches_total``
(sum vs. total) stays an informational flag — raw line sums legitimately
differ from the total (tax, rounding, discounts), so it informs, not
verdicts.

This module returns score + metrics; the *status* (SUCCESS / RETRYABLE /
MANUAL_REVIEW) is decided by the tool layer that owns the attempt policy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

#: Attempt outcomes. Threshold: score >= SUCCESS_THRESHOLD is a pass.
#: OUTCOME_ERROR is the tool layer's mark for a hard failure (no model
#: round-trip at all) — payload is None, score is the 0.0 floor.
#: Named hard checks on a payload's internal consistency. A failing check
#: lands in ``QualityReport.hard_failures`` and is the outcome gate — the
#: score stays the leniency dial, the checks are the verdict.
HARD_CHECK_LINE_SUM = "line_sum_mismatch"
HARD_CHECK_TAX_MATH = "tax_math_mismatch"
HARD_CHECK_SAME_PARTY = "bill_from_equals_bill_to"

OUTCOME_SUCCESS = "SUCCESS"
OUTCOME_RETRYABLE = "RETRYABLE"
OUTCOME_MANUAL_REVIEW = "MANUAL_REVIEW"
OUTCOME_ERROR = "ERROR"
SUCCESS_THRESHOLD = 0.5

#: The six headline fields a usable invoice needs.
_MEANINGFUL_FIELDS = (
    "invoice_number",
    "invoice_date",
    "bill_from",
    "bill_to",
    "line_items",
    "total",
)


@dataclass(frozen=True)
class QualityReport:
    """Score + the metrics behind it, for one attempt.

    ``to_metrics_dict()`` is what gets persisted — the score rides along in
    its own column, so the JSON blob stays the explainable part."""

    score: float
    payload_ok: bool
    present_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    line_count: int
    error_count: int
    sum_of_lines: float | None
    invoice_total: float | None
    sum_mismatches_total: bool
    #: Named checks that FAILED on this payload (empty tuple = all passed or
    #: not judged). The gate: a SUCCESS with a non-empty list must be
    #: downgraded, no matter how high ``score`` is.
    hard_failures: tuple[str, ...] = ()

    def to_metrics_dict(self) -> dict:
        d = asdict(self)
        d.pop("score")
        d["hard_failures"] = list(d["hard_failures"])
        return d


def _payload_present(payload: dict | None, name: str) -> bool:
    """A field counts when it exists, is not an error marker, and (for lists)
    is non-empty. ``line_items: []`` is as bad as no line items."""
    if payload is None:
        return False
    value = payload.get(name)
    if value is None or value == "ERROR":
        return False
    if name == "line_items":
        return isinstance(value, list) and len(value) > 0
    return True


def _num(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _within_tolerance(value: float, reference: float) -> bool:
    """2 cents or 1% of the reference, whichever is larger — the same rule
    as the informational flag, so the two never disagree on rounding."""
    return abs(value - reference) <= max(0.02, 0.01 * abs(reference))


def _line_sum_check(payload: dict) -> bool:
    """Line-item amounts sum to the subtotal when one exists, else the
    total. Not judged (passes) with no line amounts, or with neither a
    numeric subtotal nor total to check against."""
    line_items = payload.get("line_items")
    if not isinstance(line_items, list):
        return True
    amounts = [
        _num(item.get("amount"))
        for item in line_items
        if isinstance(item, dict)
    ]
    amounts = [a for a in amounts if a is not None]
    if not amounts:
        return True
    subtotal = _num(payload.get("subtotal"))
    reference = subtotal if subtotal is not None else _num(payload.get("total"))
    if reference is None:
        return True
    return _within_tolerance(sum(amounts), reference)


def _tax_math_check(payload: dict) -> bool:
    """``subtotal * (1 + tax_rate/100)`` matches the total. Not judged
    without a numeric subtotal, tax rate, *and* total."""
    subtotal = _num(payload.get("subtotal"))
    tax_rate = _num(payload.get("tax_rate"))
    total = _num(payload.get("total"))
    if subtotal is None or tax_rate is None or total is None:
        return True
    # tax_rate is a percentage (8.5 = 8.5%), per the Invoice model.
    return _within_tolerance(subtotal * (1.0 + tax_rate / 100.0), total)


def _same_party_check(payload: dict) -> bool:
    """bill_from and bill_to must be parties on opposite sides of the
    invoice — the model has been observed filling both with the same
    entity (role swap). ``is`` catches the shared-object case, ``==`` the
    same-value case; absent or ERROR-marked parties are not judged."""
    bill_from = payload.get("bill_from")
    bill_to = payload.get("bill_to")
    if bill_from is None or bill_to is None:
        return True
    if bill_from == "ERROR" or bill_to == "ERROR":
        return True
    return not (bill_from is bill_to or bill_from == bill_to)


def _hard_check_failures(payload: dict) -> tuple[str, ...]:
    """The named checks that FAIL, in fixed order. Pure, never raises."""
    failures: list[str] = []
    if not _line_sum_check(payload):
        failures.append(HARD_CHECK_LINE_SUM)
    if not _tax_math_check(payload):
        failures.append(HARD_CHECK_TAX_MATH)
    if not _same_party_check(payload):
        failures.append(HARD_CHECK_SAME_PARTY)
    return tuple(failures)


def assess(payload: dict | None, failed: list[str]) -> QualityReport:
    """Score one extraction result. Pure — never raises on any payload shape.

    ``payload is None`` (model unreachable / hard failure) is the zero-score
    floor: nothing was extracted at all."""
    if payload is None:
        return QualityReport(
            score=0.0,
            payload_ok=False,
            present_fields=(),
            missing_fields=_MEANINGFUL_FIELDS,
            line_count=0,
            error_count=len(failed),
            sum_of_lines=None,
            invoice_total=None,
            sum_mismatches_total=False,
            # No payload — nothing to judge.
            hard_failures=(),
        )

    present = tuple(name for name in _MEANINGFUL_FIELDS if _payload_present(payload, name))
    missing = tuple(name for name in _MEANINGFUL_FIELDS if name not in present)

    line_items = payload.get("line_items")
    line_count = len(line_items) if isinstance(line_items, list) else 0
    error_count = len(failed)

    line_amounts = [
        _num(item.get("amount"))
        for item in (line_items if isinstance(line_items, list) else [])
        if isinstance(item, dict)
    ]
    sum_of_lines = round(sum(a for a in line_amounts if a is not None), 2) if any(a is not None for a in line_amounts) else None
    invoice_total = _num(payload.get("total"))
    # Rounding tolerance: 1% of the total or 2 cents — whichever is larger.
    sum_mismatch = (
        sum_of_lines is not None
        and invoice_total is not None
        and abs(sum_of_lines - invoice_total) > max(0.02, 0.01 * abs(invoice_total))
    )

    payload_ok = error_count == 0
    fields_part = len(present) / len(_MEANINGFUL_FIELDS)
    lines_part = min(1.0, line_count / 8.0)
    error_part = 1.0 - min(1.0, error_count / 3.0)
    score = round(0.30 * (1.0 if payload_ok else 0.0) + 0.30 * fields_part + 0.20 * lines_part + 0.20 * error_part, 4)

    return QualityReport(
        score=score,
        payload_ok=payload_ok,
        present_fields=present,
        missing_fields=missing,
        line_count=line_count,
        error_count=error_count,
        sum_of_lines=sum_of_lines,
        invoice_total=invoice_total,
        sum_mismatches_total=sum_mismatch,
        hard_failures=_hard_check_failures(payload),
    )
