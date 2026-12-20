"""Unit normalisation — the anchor is the item master, never the document.

Two deliberately different conversions (MISSION.md "three representations"):

``base_units``
    For PO lines (and GR lines, which are always units). A case-denominated
    PO line converts with the ITEM MASTER's pack size — a PO declares a UoM,
    it carries no competing pack claim, so the master resolves it.

``invoice_billed_units``
    For invoice lines. A case-denominated invoice line bills using the
    document's OWN pack arithmetic (qty x its units_per_case claim) — that is
    what the supplier actually charged for. The claim is then checked against
    the master by the reconciler; a wrong claim is a ``unit_mismatch``
    finding, not a silently re-computed quantity. (sdlc/15: check what the
    fields MEAN — the invoice's meaning is its own arithmetic; the master's
    word on the pack size is a separate question.)
"""

from __future__ import annotations

from .models import Item


def base_units(qty: int, uom: str, item: Item) -> int:
    """Convert a PO/GR quantity to base units using the item master's pack size."""
    if uom == "case":
        return qty * item.pack_size
    return qty


def invoice_billed_units(qty: int, uom: str, units_per_case: int | None) -> int:
    """Convert an invoice line to base units using the document's own pack claim.

    The loader guarantees ``units_per_case`` is present whenever ``uom`` is
    ``"case"``, so the ``or 1`` is defensive only.
    """
    if uom == "case":
        return qty * (units_per_case or 1)
    return qty
