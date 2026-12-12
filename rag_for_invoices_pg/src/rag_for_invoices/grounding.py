"""P5 — answer grounding: the deterministic verifier over the stored truth.

"The verifier is the component that must be right when the model is wrong.
If it were an LLM call, it would share the failure modes it is meant to
catch." So this module is pure compute — no LLM, no network, no side
effects, fully offline-testable:

* ``extract_claims`` parses the checkable claims out of an answer:
  invoice numbers (the store's real format ``INV-YYYY-NNNN[NN]``) and
  money amounts (two decimals, optional thousands separators);
* ``verify_answer`` checks them against the ``invoices`` ground truth:
  every invoice number the answer names must EXIST (a number that isn't
  stored is a hallucinated invoice — UNLESS the user's own question named
  it: a refusal that echoes a fabricated number is a legitimate answer),
  and every amount must match a stored
  money field (``total`` / ``subtotal`` / ``tax_amount`` / per-line
  ``amount`` / ``unit_price``) of one of the NAMED invoices within the
  shared rounding tolerance — or be the sum of a subset of the named
  invoices' stored totals (an aggregate answer: "3 invoices totalling
  $2,140.00" states no single stored field).

Grounding is by VALUE against typed fields, not by substring over lossy
free text (the corpus's ``text_clean`` destroys ``10,361.75``); that is
strictly stronger and is the whole point of Phase 5.

Fail-closed: a store error PROPAGATES to the caller — an unverifiable
answer must be treated as ungrounded (the gate abstains), never as a
pass. A broken lookup that silently returns "no rows" is the dangerous
failure mode; this module would rather raise.

Tuple-typed (not list-typed) verdict fields on purpose: the verdict is a
frozen dataclass and tuples keep it hashable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

__all__ = ["Claims", "GroundingVerdict", "extract_claims", "verify_answer"]

# The store's real invoice-number format (never looser: a near miss must
# read as a hallucinated number, not a valid one).
_INVOICE_RE = re.compile(r"INV-\d{4}-\d{4,5}")
# Money: digits with optional thousands separators and exactly two
# decimals. Version strings ("v1.2.34") can false-positive — accepted,
# the answers this checks are about invoices.
_AMOUNT_RE = re.compile(r"\d[\d,]*\.\d{2}")


@dataclass(frozen=True)
class Claims:
    """The checkable claims parsed out of one answer (deduped, order kept).

    An answer with no invoice numbers and no amounts has an empty
    ``Claims`` — nothing to ground, not a failure (refusals and
    "I don't have that data" answers are the intended outcome here).
    """

    invoices: tuple[str, ...] = ()
    amounts: tuple[Decimal, ...] = ()


@dataclass(frozen=True)
class GroundingVerdict:
    """The verdict of one ``verify_answer`` run.

    ``reasons`` names the specific failing claim(s) — the operator-facing
    half of the gate (the log line and the ``gate_events`` row carry them;
    the user gets a fixed refusal). ``checked_invoices`` /
    ``checked_amounts`` are the claims that were checked (empty when the
    answer carried none).
    """

    grounded: bool
    reasons: tuple[str, ...] = ()
    checked_invoices: tuple[str, ...] = ()
    checked_amounts: tuple[Decimal, ...] = ()


def extract_claims(answer: str) -> Claims:
    """Parse invoice numbers and money amounts out of ``answer``.

    Deduplicated, order preserved. Deterministic — the same answer always
    yields the same claims, which is what makes this a gate and not a
    judgment.
    """
    text = answer or ""
    invoices = tuple(dict.fromkeys(_INVOICE_RE.findall(text)))
    amounts = tuple(dict.fromkeys(_parse_amount(tok) for tok in _AMOUNT_RE.findall(text)))
    return Claims(invoices=invoices, amounts=amounts)


def verify_answer(
    answer: str,
    store: Any,
    tolerance: float | None = None,
    question: str | None = None,
) -> GroundingVerdict:
    """Check the answer's claims against the stored ground truth.

    ``store`` is anything with
    ``find_by_invoice_number(str) -> dict | None`` — the SQLite store in
    production, a double in tests. A missing number returns ``None``; a
    STORE ERROR RAISES and is deliberately not caught here (fail-closed:
    the caller abstains on an unverifiable answer).

    ``tolerance`` is an optional absolute-difference override (the
    ``GROUNDING_AMOUNT_TOLERANCE`` knob); ``None`` uses the shared
    rounding rule below.

    ``question`` is the user's question this answer replies to (optional;
    callers without one leave it ``None``). A number the QUESTION itself
    named is not a claim the answer is making about the store, so a
    missing one is not an "invoice not in the stored invoices" failure —
    "I have no record of INV-9999-9999" is a legitimate refusal, not a
    hallucination. Amounts are unaffected: a number that is NOT stored
    still contributes no stored field, so any amount the answer leans on
    it for fails exactly as before. A number the question named that IS
    stored still grounds amounts (the answer may repeat it).

    The asymmetry is deliberate (fail-safe veto): a refusal that quotes
    the QUESTION's own number — "I found no total of 142,016.88" — still
    fails the amount check, because the verifier cannot read negation.
    Flagging a clean refusal costs a human review; letting a fabricated
    total through does not.
    """
    claims = extract_claims(answer)
    reasons: list[str] = []
    question_numbers = set(_INVOICE_RE.findall(question or ""))

    # Existence first: a named number that isn't stored is a
    # hallucinated invoice, and it is a reason on its own.
    rows: dict[str, dict[str, Any]] = {}
    for number in claims.invoices:
        row = store.find_by_invoice_number(number)  # errors propagate — fail-closed
        if row is None:
            if number not in question_numbers:
                reasons.append(f"invoice {number} is not in the stored invoices")
        else:
            rows[number] = row

    # Amounts: a claim grounds if it matches any stored money field of a
    # NAMED invoice (no names → nothing to ground an amount in), or is
    # the sum of a subset of the named invoices' stored totals.
    stored = [value for row in rows.values() for value in _stored_amounts(row)]
    totals = [
        Decimal(str(row["total"]))
        for row in rows.values()
        if _is_money(row.get("total"))
    ]
    for amount in claims.amounts:
        if any(_matches(amount, ref, tolerance) for ref in stored):
            continue
        if _is_subset_sum(amount, totals):
            continue
        if rows:
            reasons.append(
                f"amount ${format(amount, ',.2f')} does not match any stored value "
                f"of the named invoice(s)"
            )
        else:
            reasons.append(
                f"amount ${format(amount, ',.2f')} is not grounded — "
                "the answer names no stored invoice"
            )

    return GroundingVerdict(
        grounded=not reasons,
        reasons=tuple(reasons),
        checked_invoices=claims.invoices,
        checked_amounts=claims.amounts,
    )


# ---------------------------------------------------------------------------
# internal helpers — pure, testable in isolation
# ---------------------------------------------------------------------------


def _parse_amount(token: str) -> Decimal:
    """``"99,999.99"`` → ``Decimal("99999.99")`` — exact, no float."""
    return Decimal(token.replace(",", ""))


def _is_money(value: Any) -> bool:
    """A stored field is a money value when it is a real number (bool is a
    number in Python and is not money)."""
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _stored_amounts(row: dict[str, Any]) -> list[Decimal]:
    """Every money field of one stored row: header totals + per-line
    ``amount`` / ``unit_price`` (``line_items`` is JSON text in SQLite)."""
    out: list[Decimal] = []
    for key in ("total", "subtotal", "tax_amount"):
        value = row.get(key)
        if _is_money(value):
            out.append(Decimal(str(value)))
    items = row.get("line_items")
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except (TypeError, ValueError):
            items = None  # corrupt JSON is not a claim we can ground on — skip it
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            for key in ("amount", "unit_price"):
                value = item.get(key)
                if _is_money(value):
                    out.append(Decimal(str(value)))
    return out


def _matches(value: Decimal, reference: Decimal, tolerance: float | None) -> bool:
    if tolerance is not None:
        return abs(value - reference) <= Decimal(str(tolerance))
    # Must stay in lockstep with
    # ingestion/preprocessing/quality._within_tolerance — the one shared
    # rounding regime (MISSION P5 §6: don't invent a second one).
    return abs(value - reference) <= max(Decimal("0.02"), Decimal("0.01") * abs(reference))


def _is_subset_sum(amount: Decimal, totals: list[Decimal]) -> bool:
    """Is ``amount`` the sum of SOME subset of the stored totals?

    Bounded integer-cents DP (the answers that reach here name a handful
    of invoices, and a sum over an unbounded set of floats would be a
    tolerance swamp): a derived aggregate grounds when it is exactly a
    subset sum of the NAMED invoices' stored totals.
    """
    if not totals:
        return False
    target = int((amount * Decimal(100)).to_integral_value())
    if target <= 0:
        return False
    cents = [int((t * Decimal(100)).to_integral_value()) for t in totals]
    reachable = {0}
    for c in cents:
        if c <= 0:
            continue
        reachable = reachable | {s + c for s in reachable if s + c <= target}
    return target in reachable
