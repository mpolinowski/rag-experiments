"""Recommendation engine — drafted corrections presented for approval.

Held lines carry evidence of what went wrong; recommendations draft what a
buyer might do about it. The recommendation is a PROPOSAL, never an action:
it is recorded, signed off, and never posted. The trust model is unchanged —
the model proposes, code disposes, humans approve.

Recommendation types by mismatch code:

* ``qty_mismatch`` (short_ship) — suggest GR adjustment to match PO
* ``qty_mismatch`` (over_ship) — suggest PO amendment or rejection
* ``qty_mismatch`` (under_bill) — suggest invoice correction
* ``qty_mismatch`` (over_bill) — suggest invoice correction
* ``price_drift`` — suggest PO price amendment or invoice correction
* ``missing_gr`` — suggest manual GR entry or supplier follow-up
* ``unit_mismatch`` — suggest item master or invoice pack-size correction
* ``orphan_gr`` — suggest PO amendment or GR rejection
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from .models import LineVerdict, OrphanFinding


@dataclass(frozen=True)
class Recommendation:
    """One drafted correction for a held line or orphan finding.

    The recommendation is a PROPOSAL for human review, never an executed
    action. It carries the suggested correction type and a grounded rationale.
    """

    kind: str               # "qty_correction" | "price_correction" | "gr_entry" | "po_amendment" | "investigation"
    target: str             # what would be corrected: "gr" | "po" | "invoice" | "item_master" | "manual_review"
    rationale: str          # deterministic, grounded in the mismatch evidence
    suggested_values: dict  # the proposed correction (e.g., {"qty": 24})


def build_recommendations(
    verdicts: list[LineVerdict],
    orphans: list[OrphanFinding],
) -> dict[str, Recommendation]:
    """Build a recommendation for every held line and orphan finding.

    Returns a dict keyed by entry_id (PO/SKU for lines, GR id for orphans).
    """
    recommendations: dict[str, Recommendation] = {}

    for verdict in verdicts:
        if verdict.status == "held":
            rec = _recommend_for_verdict(verdict)
            if rec:
                recommendations[f"{verdict.po_id}/{verdict.sku}"] = rec

    for orphan in orphans:
        rec = _recommend_for_orphan(orphan)
        recommendations[orphan.gr_id] = rec

    return recommendations


def _recommend_for_verdict(verdict: LineVerdict) -> Recommendation | None:
    """Generate a recommendation for a held line based on the primary code."""
    if not verdict.primary_code:
        return None

    # Parse the detail to extract the actual numbers
    evidence = verdict.evidence

    if verdict.primary_code == "qty_mismatch":
        return _recommend_qty_mismatch(verdict)
    elif verdict.primary_code == "price_drift":
        return _recommend_price_drift(verdict)
    elif verdict.primary_code == "missing_gr":
        return _recommend_missing_gr(verdict)
    elif verdict.primary_code == "unit_mismatch":
        return _recommend_unit_mismatch(verdict)

    return None


def _recommend_qty_mismatch(verdict: LineVerdict) -> Recommendation:
    """Recommend a correction for a quantity mismatch."""
    subtype = verdict.subtype
    ordered = verdict.ordered_units
    received = verdict.received_units
    billed = verdict.billed_units

    if subtype == "short_ship":
        # Received less than ordered — suggest GR adjustment to match PO,
        # or investigate if the supplier short-shipped.
        return Recommendation(
            kind="qty_correction",
            target="gr",
            rationale=f"Received {received} units vs PO {ordered} units (short shipment). "
                      f"Verify with supplier whether this is a partial shipment or "
                      f"a data entry error, then adjust GR or issue a back-order.",
            suggested_values={
                "current_received": received,
                "expected_ordered": ordered,
                "variance": ordered - received,
            },
        )
    elif subtype == "over_ship":
        # Received more than ordered — suggest PO amendment or rejection of excess.
        return Recommendation(
            kind="po_amendment",
            target="po",
            rationale=f"Received {received} units vs PO {ordered} units (over shipment). "
                      f"Either amend the PO to match receipt or arrange return "
                      f"of the excess {received - ordered} units.",
            suggested_values={
                "current_ordered": ordered,
                "actual_received": received,
                "excess": received - ordered,
            },
        )
    elif subtype == "under_bill":
        # Billed less than received — suggest invoice correction.
        return Recommendation(
            kind="qty_correction",
            target="invoice",
            rationale=f"Billed {billed} units vs received {received} units (under-billing). "
                      f"Request corrected invoice for the {received - billed} unit variance.",
            suggested_values={
                "billed": billed,
                "received": received,
                "variance": received - billed,
            },
        )
    elif subtype == "over_bill":
        # Billed more than received — suggest invoice correction.
        return Recommendation(
            kind="qty_correction",
            target="invoice",
            rationale=f"Billed {billed} units vs received {received} units (over-billing). "
                      f"Request credit memo or corrected invoice for the {billed - received} "
                      f"unit overage.",
            suggested_values={
                "billed": billed,
                "received": received,
                "variance": billed - received,
            },
        )

    # Fallback — shouldn't happen, but fail safely
    return Recommendation(
        kind="investigation",
        target="manual_review",
        rationale=f"Quantity mismatch requires manual review: ordered {ordered}, "
                  f"received {received}, billed {billed}.",
        suggested_values={},
    )


def _recommend_price_drift(verdict: LineVerdict) -> Recommendation:
    """Recommend a correction for a price drift."""
    # Extract prices from evidence
    evidence = verdict.evidence
    po_price = Decimal(str(evidence["po_line"]["unit_price"]))
    invoice_lines = evidence["invoice_lines"]

    # Assume single invoice line for simplicity (v1)
    if not invoice_lines:
        return Recommendation(
            kind="investigation",
            target="manual_review",
            rationale="Price drift detected but no invoice line found in evidence.",
            suggested_values={},
        )

    invoice_price = Decimal(str(invoice_lines[0]["unit_price"]))
    drift_pct = abs(invoice_price - po_price) / po_price * 100

    return Recommendation(
        kind="price_correction",
        target="invoice",
        rationale=f"Billed price {invoice_price} vs PO price {po_price} "
                  f"({drift_pct:.1f}% drift). Either amend the PO to reflect "
                  f"the new price or request a corrected invoice.",
        suggested_values={
            "po_price": str(po_price),
            "invoice_price": str(invoice_price),
            "drift_percent": f"{drift_pct:.2f}",
        },
    )


def _recommend_missing_gr(verdict: LineVerdict) -> Recommendation:
    """Recommend a correction for a missing goods receipt."""
    return Recommendation(
        kind="gr_entry",
        target="gr",
        rationale=f"Invoice received but no goods receipt on file for "
                  f"{verdict.sku}. Either the GR was never recorded (data "
                  f"entry gap) or the goods were never received. Verify "
                  f"physical receipt, then record GR or issue supplier dispute.",
        suggested_values={
            "sku": verdict.sku,
            "ordered_units": verdict.ordered_units,
            "billed_units": verdict.billed_units,
        },
    )


def _recommend_unit_mismatch(verdict: LineVerdict) -> Recommendation:
    """Recommend a correction for a unit mismatch."""
    evidence = verdict.evidence
    item = evidence["item"]
    invoice_lines = evidence["invoice_lines"]

    if not invoice_lines:
        return Recommendation(
            kind="investigation",
            target="manual_review",
            rationale="Unit mismatch detected but no invoice line found in evidence.",
            suggested_values={},
        )

    # The invoice claims a pack size that contradicts the item master
    claimed_pack = invoice_lines[0].get("units_per_case")
    master_pack = item["pack_size"]

    return Recommendation(
        kind="investigation",
        target="item_master",
        rationale=f"Invoice claims {claimed_pack} units/case but item master "
                  f"specifies {master_pack} units/case for {verdict.sku}. "
                  f"Either the item master needs updating (pack size changed) "
                  f"or the invoice pack-size claim is wrong. Verify with "
                  f"procurement and supplier.",
        suggested_values={
            "sku": verdict.sku,
            "claimed_pack_size": claimed_pack,
            "master_pack_size": master_pack,
        },
    )


def _recommend_for_orphan(orphan: OrphanFinding) -> Recommendation:
    """Recommend a correction for an orphan goods receipt."""
    if orphan.reason == "PO not found":
        return Recommendation(
            kind="po_amendment",
            target="po",
            rationale=f"Goods receipt {orphan.gr_id} references PO {orphan.po_id} "
                      f"which does not exist in the system. Either the PO was "
                      f"never created (data entry gap) or the GR references the "
                      f"wrong PO. Create the missing PO or correct the GR reference.",
            suggested_values={
                "gr_id": orphan.gr_id,
                "po_id": orphan.po_id,
                "sku": orphan.sku,
            },
        )
    elif orphan.reason == "SKU not on PO":
        return Recommendation(
            kind="po_amendment",
            target="po",
            rationale=f"Goods receipt {orphan.gr_id} references SKU {orphan.sku} "
                      f"which is not on PO {orphan.po_id}. Either the PO needs "
                      f"this SKU added (scope change) or the GR references the "
                      f"wrong SKU. Amend the PO or correct the GR.",
            suggested_values={
                "gr_id": orphan.gr_id,
                "po_id": orphan.po_id,
                "sku": orphan.sku,
            },
        )

    # Fallback
    return Recommendation(
        kind="investigation",
        target="manual_review",
        rationale=f"Orphan goods receipt {orphan.gr_id} requires manual review: "
                  f"{orphan.reason}.",
        suggested_values={},
    )