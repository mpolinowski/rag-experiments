"""P5 — answer grounding: the deterministic verifier, pinned offline.

verify_answer() is the component that must be right when the model is
wrong, so its contract is pinned as pure compute against a store double —
no SQLite, no Ollama, no rails:

* named invoice numbers must EXIST — a number that isn't stored is a
  hallucinated invoice, and the reason names it — UNLESS the user's own
  question named it (a refusal that echoes a fabricated number is a
  legitimate answer; that number still grounds no amount);
* every amount must match a stored money field of a NAMED invoice within
  the shared rounding rule — or be a subset sum of the named invoices'
  stored totals (aggregate answers state no single stored field);
* an answer with no claims is grounded and never touches the store;
* a store error PROPAGATES — fail-closed: the caller abstains on an
  unverifiable answer, it is never scored as a pass.

The INV-2026-0576 regression fixture is the batch's real invoice:
line $40,375.00, subtotal $140,375.00, total $142,016.88.
"""

from __future__ import annotations

import dataclasses
import json
from decimal import Decimal

import pytest

from rag_for_invoices import grounding


# --- store doubles -----------------------------------------------------------------


class _FakeStore:
    """The minimum contract verify_answer uses: find_by_invoice_number."""

    def __init__(self, rows: list[dict]) -> None:
        self._rows = {row["invoice_number"]: row for row in rows}

    def find_by_invoice_number(self, number: str) -> dict | None:
        return self._rows.get(number)


class _ExplodingStore:
    """A store outage: any lookup raises (the fail-closed seam)."""

    def find_by_invoice_number(self, number: str) -> dict:
        raise RuntimeError("db down")


def _row(
    number: str,
    *,
    total: float | str | None = None,
    subtotal: float | str | None = None,
    tax: float | str | None = None,
    line_items: list[dict] | str | None = None,
) -> dict:
    """A stored-invoice row in the shape SQLite returns it: money as float
    (None when never extracted), ``line_items`` as JSON text."""
    return {
        "invoice_number": number,
        "total": total,
        "subtotal": subtotal,
        "tax_amount": tax,
        "line_items": json.dumps(line_items) if isinstance(line_items, list) else line_items,
    }


# The regression fixture (MISSION P5 §7): line 40,375.00 / subtotal
# 140,375.00 / total 142,016.88 — a misquote of ANY of these must flag.
ROW_576 = _row(
    "INV-2026-0576",
    total=142016.88,
    subtotal=140375.00,
    tax=1641.88,
    line_items=[
        {"description": "equipment", "quantity": 1.0, "unit_price": 40375.00, "amount": 40375.00}
    ],
)
ROW_577 = _row("INV-2026-0577", total=1200.00, subtotal=1100.00, tax=100.00)


# --- extract_claims ----------------------------------------------------------------


def test_extract_claims_parses_numbers_and_amounts_in_order_with_dedup():
    claims = grounding.extract_claims(
        "INV-2026-0576 was $142,016.88. INV-2026-0576 again: $142,016.88 and $99.99."
    )
    assert claims.invoices == ("INV-2026-0576",)
    assert claims.amounts == (Decimal("142016.88"), Decimal("99.99"))


def test_extract_claims_is_empty_for_a_claim_free_answer():
    assert grounding.extract_claims("I don't have that data.") == grounding.Claims()


def test_extract_claims_treats_a_near_miss_invoice_number_as_absent():
    """The number format never gets looser: a near miss is NOT a claim —
    a number that doesn't parse as a valid store number can't be verified,
    so it must not masquerade as one."""
    assert grounding.extract_claims("IN-2026-0576 and INV-2026-057").invoices == ()


# --- verify_answer: grounded answers ------------------------------------------------


def test_verify_grounds_the_total_of_a_named_invoice():
    v = grounding.verify_answer(
        "The total for INV-2026-0576 was $142,016.88.", _FakeStore([ROW_576])
    )
    assert v.grounded is True
    assert v.reasons == ()
    assert v.checked_invoices == ("INV-2026-0576",)
    assert v.checked_amounts == (Decimal("142016.88"),)


def test_verify_grounds_a_line_item_amount_of_a_named_invoice():
    v = grounding.verify_answer(
        "INV-2026-0576 carried a line for $40,375.00.", _FakeStore([ROW_576])
    )
    assert v.grounded is True


def test_verify_regression_fixture_576_exact_quote_passes():
    v = grounding.verify_answer(
        "INV-2026-0576: line $40,375.00, subtotal $140,375.00, total $142,016.88.",
        _FakeStore([ROW_576]),
    )
    assert v.grounded is True


def test_verify_grounds_an_aggregate_that_is_a_subset_sum_of_named_totals():
    """'Both invoices together totalled X' states no single stored field —
    it grounds as the subset sum of the NAMED invoices' stored totals."""
    v = grounding.verify_answer(
        "INV-2026-0576 and INV-2026-0577 together total $143,216.88.",
        _FakeStore([ROW_576, ROW_577]),
    )
    assert v.grounded is True


def test_verify_claim_free_answer_is_grounded_and_never_touches_the_store():
    """A refusal / 'I don't have that data' answer is the intended outcome
    here, and checking it must not require the store at all."""
    v = grounding.verify_answer("I don't have that data.", _ExplodingStore())
    assert v.grounded is True


# --- verify_answer: the failure contract --------------------------------------------


def test_verify_flags_a_hallucinated_invoice_number_by_name():
    v = grounding.verify_answer(
        "INV-2024-9999 totalled $99,999.99.", _FakeStore([ROW_576])
    )
    assert v.grounded is False
    assert any(
        "INV-2024-9999" in r and "not in the stored invoices" in r for r in v.reasons
    )


def test_verify_flags_an_ungrounded_amount_on_a_real_invoice_naming_the_claim():
    """The Gate P5 drill: the hallucinated $99,999.99 on the REAL
    INV-2026-0576 must fail, and the reason names the exact claim — that
    string is what lands in the operator's gate_events row."""
    v = grounding.verify_answer(
        "INV-2026-0576 totalled $99,999.99.", _FakeStore([ROW_576])
    )
    assert v.grounded is False
    assert len(v.reasons) == 1
    assert v.reasons[0].startswith("amount $99,999.99")


def test_verify_regression_fixture_576_misquote_is_flagged():
    """A quote off by MORE than the shared band is a misquote. The shared
    rule is 1% of the reference on amounts this size (±$1,420.17 on
    $142,016.88), so the misquote has to sit outside it — $150,000.00
    is off by ~$7,983."""
    v = grounding.verify_answer(
        "INV-2026-0576 totalled $150,000.00.", _FakeStore([ROW_576])
    )
    assert v.grounded is False
    assert v.reasons[0].startswith("amount $150,000.00")


def test_verify_flags_an_aggregate_that_is_not_a_subset_sum():
    # $143,500.00 is neither a subset sum of {142016.88, 1200.00} nor
    # within the shared band of any stored field (the true sum 143216.88
    # IS grounded — that is the passing test above).
    v = grounding.verify_answer(
        "INV-2026-0576 and INV-2026-0577 together total $143,500.00.",
        _FakeStore([ROW_576, ROW_577]),
    )
    assert v.grounded is False


def test_verify_question_echo_of_a_missing_number_is_a_clean_refusal():
    """'What is the total on INV-2024-9999?' → 'I don't have a record for
    INV-2024-9999.' — the number is the question's own fabrication, not a
    claim the answer is making about the store, so it is not a
    hallucinated-invoice failure. (Regression: the gold refusal for
    number-9999-refuse was flagged by its own echo.)"""
    v = grounding.verify_answer(
        "I don't have a record for INV-2024-9999.",
        _FakeStore([ROW_576]),
        question="What is the total on invoice INV-2024-9999?",
    )
    assert v.grounded is True
    assert v.reasons == ()
    # the store was still consulted for the number — checked, not claimed:
    assert v.checked_invoices == ("INV-2024-9999",)


def test_verify_question_echo_requires_the_number_to_be_in_the_question():
    # same answer, question that did NOT name the number → still a
    # hallucination: the echo excuse is only for the question's own number.
    v = grounding.verify_answer(
        "I don't have a record for INV-2024-9999.",
        _FakeStore([ROW_576]),
        question="Which invoice did Murphy King receive?",
    )
    assert v.grounded is False
    assert any(
        "INV-2024-9999" in r and "not in the stored invoices" in r for r in v.reasons
    )


def test_verify_question_echoed_number_still_grounds_no_amount():
    # The echo excuses the EXISTENCE reason only. The number is not
    # stored, so it contributes no stored field: an amount leaned on it
    # fails exactly as before, and the reason stays the amount claim.
    v = grounding.verify_answer(
        "INV-2024-9999 totalled $99,999.99.",
        _FakeStore([ROW_576]),
        question="What is the total on invoice INV-2024-9999?",
    )
    assert v.grounded is False
    assert v.reasons == (
        "amount $99,999.99 is not grounded — the answer names no stored invoice",
    )


def test_verify_question_named_stored_invoice_still_grounds_amounts():
    # the question named INV-2026-0576 and the answer repeats it with a
    # true stored total: the number exists, so amounts ground as before.
    v = grounding.verify_answer(
        "INV-2026-0576 totalled $142,016.88.",
        _FakeStore([ROW_576]),
        question="What is the total on invoice INV-2026-0576?",
    )
    assert v.grounded is True


def test_verify_flags_an_amount_when_the_answer_names_no_stored_invoice():
    v = grounding.verify_answer("The invoice totalled $9,876.54.", _FakeStore([ROW_576]))
    assert v.grounded is False
    assert any("names no stored invoice" in r for r in v.reasons)


def test_verify_reports_each_failing_claim_once():
    """Deduped claims → one reason per claim, not one per occurrence."""
    v = grounding.verify_answer(
        "INV-2024-9999 $1.00 INV-2024-9999 $1.00.", _FakeStore([ROW_576])
    )
    assert v.grounded is False
    assert len(v.reasons) == 2


def test_verify_store_error_propagates_fail_closed():
    """An unverifiable answer is not an answer that IS verified: the store
    exception propagates so the caller (the gate) abstains — it never
    degrades to a pass or a fake 'no rows'."""
    with pytest.raises(RuntimeError, match="db down"):
        grounding.verify_answer("INV-2026-0576 was $1.00.", _ExplodingStore())


def test_verify_skips_missing_and_malformed_money_fields_without_crashing():
    row = _row("INV-2026-0600", total=None, subtotal="abc")
    row["line_items"] = "not json"
    v = grounding.verify_answer("INV-2026-0600 totalled $1.00.", _FakeStore([row]))
    assert v.grounded is False  # named row exists but carries no groundable value
    assert len(v.reasons) == 1


# --- the tolerance knob --------------------------------------------------------------


def test_verify_honors_the_absolute_tolerance_override():
    """$142,016.90 is 2¢ off the stored total:
      shared rule  → 2¢ <= max(2¢, 1.42) → grounded
      override .005 → 2¢ > 0.5¢          → not grounded
    The override is an ABSOLUTE bound on both sides, not a loosening only."""
    store = _FakeStore([ROW_576])
    assert (
        grounding.verify_answer("INV-2026-0576 totalled $142,016.90.", store).grounded
        is True
    )
    assert (
        grounding.verify_answer(
            "INV-2026-0576 totalled $142,016.90.", store, tolerance=0.005
        ).grounded
        is False
    )


# --- internal helpers, pinned in isolation -------------------------------------------


def test_matches_shared_rule_and_override():
    # shared rule: max(2¢, 1% of the reference) — the quality.py regime
    assert grounding._matches(Decimal("1.00"), Decimal("1.02"), None)
    assert not grounding._matches(Decimal("1.00"), Decimal("1.03"), None)
    assert grounding._matches(Decimal("10.00"), Decimal("10.10"), None)
    assert not grounding._matches(Decimal("10.00"), Decimal("10.11"), None)
    # absolute override
    assert grounding._matches(Decimal("10.00"), Decimal("10.01"), 0.01)
    assert not grounding._matches(Decimal("10.00"), Decimal("10.02"), 0.01)


def test_subset_sum_positive_and_negative_cases():
    assert grounding._is_subset_sum(Decimal("10.00"), [Decimal("4.00"), Decimal("6.00")])
    assert grounding._is_subset_sum(Decimal("4.00"), [Decimal("4.00"), Decimal("6.00")])
    assert not grounding._is_subset_sum(Decimal("5.00"), [Decimal("4.00"), Decimal("6.00")])
    assert not grounding._is_subset_sum(Decimal("0.00"), [Decimal("4.00")])  # <= 0: no
    assert not grounding._is_subset_sum(Decimal("10.00"), [])  # nothing to sum
    # a negative total is skipped, never a subtraction path
    assert not grounding._is_subset_sum(
        Decimal("10.00"), [Decimal("-4.00"), Decimal("14.00")]
    )


def test_money_check_excludes_bools():
    assert grounding._is_money(10) is True
    assert grounding._is_money(10.5) is True
    assert grounding._is_money("10") is False
    assert grounding._is_money(True) is False  # bool is an int in Python; not money
    assert grounding._is_money(None) is False


def test_verdict_is_frozen_and_tuple_typed():
    v = grounding.verify_answer("INV-2026-0576 was $1.00.", _FakeStore([ROW_576]))
    assert isinstance(v.reasons, tuple)
    assert isinstance(v.checked_invoices, tuple)
    assert isinstance(v.checked_amounts, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.grounded = False  # type: ignore[misc]
