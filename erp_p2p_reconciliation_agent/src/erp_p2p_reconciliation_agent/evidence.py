"""Source-record attachment for every verdict.

Every verdict — pass, held, or open — carries the source records behind it, so
the exception queue (and a human reviewer) can see the item master, the PO line,
the goods receipt and the invoice side by side without recomputing anything.

The bundle is a plain JSON-safe dict: it round-trips through the queue store and
hands straight to a reviewer. Nothing here decides; it only attaches.
"""

from __future__ import annotations

from .models import InvoiceLine, Item, POLine, PurchaseOrder


def build_evidence(
    po: PurchaseOrder,
    po_line: POLine,
    item: Item,
    grs: list[tuple[str, int]],
    invs: list[tuple[str, InvoiceLine]],
) -> dict:
    """Plain-dict snapshot of every source record behind a verdict (JSON-safe).

    ``grs`` is ``(gr_id, qty)`` pairs; ``invs`` is ``(invoice_id, InvoiceLine)``
    pairs. An empty list means that record is genuinely absent — the finding
    (e.g. ``missing_gr``) says so; the evidence just doesn't invent one.
    """
    return {
        "item": {
            "sku": item.sku,
            "description": item.description,
            "base_uom": item.base_uom,
            "pack_size": item.pack_size,
            "unit_price": str(item.unit_price),
        },
        "po_line": {
            "po_id": po.po_id,
            "supplier": po.supplier,
            "sku": po_line.sku,
            "qty": po_line.qty,
            "uom": po_line.uom,
            "unit_price": str(po_line.unit_price),
        },
        "gr_lines": [
            {"gr_id": gr_id, "sku": po_line.sku, "qty": qty, "uom": "unit"}
            for gr_id, qty in grs
        ],
        "invoice_lines": [
            {
                "invoice_id": invoice_id,
                "sku": po_line.sku,
                "qty": line.qty,
                "uom": line.uom,
                "units_per_case": line.units_per_case,
                "unit_price": str(line.unit_price),
            }
            for invoice_id, line in invs
        ],
    }
