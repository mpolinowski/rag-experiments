"""Reconciliation tolerances — declared business rules, never model judgement.

A tolerance is a config value the buyer sets; the matcher compares against it
deterministically. The LLM never decides whether a line is within tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ReconcileConfig:
    """Thresholds for the deterministic three-way match.

    qty_tolerance
        Allowed deviation in BASE UNITS between ordered/received/billed.
        0 = exact match (the default for v1).
    price_tolerance
        Allowed RELATIVE deviation of the billed unit price from the PO unit
        price, as a fraction. ``Decimal("0.005")`` = 0.5%.
    """

    qty_tolerance: int = 0
    price_tolerance: Decimal = Decimal("0.005")
