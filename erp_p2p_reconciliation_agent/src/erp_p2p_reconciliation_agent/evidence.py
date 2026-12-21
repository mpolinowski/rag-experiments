"""Source-record attachment for every verdict.

Every verdict — pass, held, or open — carries the source records behind it, so
the exception queue (and a human reviewer) can see the item master, the PO line,
the goods receipt and the invoice side by side without recomputing anything.

The bundle is a plain JSON-safe dict: it round-trips through the queue store and
hands straight to a reviewer. Nothing here decides; it only attaches.
"""

from __future__ import annotations

from .models import (
    CycleCount,
    InvoiceLine,
    Item,
    POLine,
    PurchaseOrder,
    StockBookEntry,
    StockMovement,
)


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


def build_inventory_evidence(
    item: Item,
    book: StockBookEntry,
    movements: list[StockMovement],
    count: CycleCount | None,
    derived_qty: int,
    counted_units: int | None,
    findings: list[tuple[str, str | None, str]],
) -> dict:
    """Attach the source records behind an inventory verdict — the analogue of
    build_evidence: item master, stock book, movement log and cycle count side
    by side, JSON-safe, nothing decided here. A missing count attaches as
    None, which is itself the finding."""
    return {
        "item": {
            "sku": item.sku,
            "description": item.description,
            "base_uom": item.base_uom,
            "pack_size": item.pack_size,
            "unit_price": str(item.unit_price),
        },
        "stock_book": {
            "sku": book.sku,
            "opening_balance": book.opening_balance,
            "book_qty": book.book_qty,
        },
        "movements": [
            {
                "movement_id": mv.movement_id,
                "kind": mv.kind,
                "qty": mv.qty,
                "ref": mv.ref,
            }
            for mv in movements
        ],
        "derived_qty": derived_qty,
        "cycle_count": None if count is None else {
            "count_id": count.count_id,
            "sku": count.sku,
            "counted_qty": count.counted_qty,
            "uom": count.uom,
            "units_per_case": count.units_per_case,
            "counted_at": count.counted_at,
            "counted_by": count.counted_by,
        },
        "counted_units": counted_units,
        "findings": [
            {"code": code, "subtype": subtype, "detail": detail}
            for code, subtype, detail in findings
        ],
    }
