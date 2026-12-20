"""Deterministic reconciliation core — the rules are code, not prompts.

Pure functions over the loaded :class:`Dataset`. No model, no I/O, no clock.
Every verdict carries the normalised quantities and the source records behind
it, so the exception queue (P2) can attach evidence without recomputing.

Match logic (three representations, MISSION.md):

* ``ordered``  — PO qty normalised via the ITEM MASTER's pack size.
* ``received`` — summed GR qty (GRs are always units).
* ``billed``   — invoice lines normalised via the document's OWN pack arithmetic.

Findings use the v1 taxonomy; the first code present in ``CODE_PRIORITY`` order
becomes the line's ``primary_code``. A line with no invoice is ``open`` (nothing
to match yet), not a finding.
"""

from __future__ import annotations

from collections import defaultdict

from .config import ReconcileConfig
from .models import (
    CODE_PRIORITY,
    Dataset,
    GoodsReceipt,
    Invoice,
    InvoiceLine,
    Item,
    LineVerdict,
    OrphanFinding,
    POLine,
    PurchaseOrder,
    ReconcileResult,
)
from .normalise import base_units, invoice_billed_units


def reconcile(dataset: Dataset, config: ReconcileConfig | None = None) -> ReconcileResult:
    """Run the three-way match over every PO line. Deterministic and total."""
    config = config or ReconcileConfig()

    # Index receipts and invoices by (po_id, sku) for O(1) lookup per PO line.
    gr_index: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for gr in dataset.goods_receipts:
        for line in gr.lines:
            gr_index[(gr.po_id, line.sku)].append((gr.gr_id, line.qty))

    inv_index: dict[tuple[str, str], list[tuple[str, InvoiceLine]]] = defaultdict(list)
    for inv in dataset.invoices:
        for line in inv.lines:
            inv_index[(inv.po_id, line.sku)].append((inv.invoice_id, line))

    known_po_ids = {po.po_id for po in dataset.purchase_orders}
    po_line_keys = {(po.po_id, line.sku) for po in dataset.purchase_orders for line in po.lines}

    orphans = _find_orphan_grs(dataset, known_po_ids, po_line_keys)

    verdicts: list[LineVerdict] = []
    for po in dataset.purchase_orders:
        for po_line in po.lines:
            item = dataset.items[po_line.sku]
            grs = gr_index.get((po.po_id, po_line.sku), [])
            invs = inv_index.get((po.po_id, po_line.sku), [])
            verdicts.append(_reconcile_line(po, po_line, item, grs, invs, config))

    return ReconcileResult(verdicts=verdicts, orphans=orphans)


# --- orphan goods receipts -------------------------------------------------


def _find_orphan_grs(dataset: Dataset, known_po_ids: set[str],
                     po_line_keys: set[tuple[str, str]]) -> list[OrphanFinding]:
    orphans: list[OrphanFinding] = []
    for gr in dataset.goods_receipts:
        for line in gr.lines:
            if gr.po_id not in known_po_ids:
                orphans.append(OrphanFinding(gr.gr_id, gr.po_id, line.sku, "PO not found"))
            elif (gr.po_id, line.sku) not in po_line_keys:
                orphans.append(OrphanFinding(gr.gr_id, gr.po_id, line.sku, "SKU not on PO"))
    return orphans


# --- per-line reconciliation ----------------------------------------------


def _reconcile_line(po: PurchaseOrder, po_line: POLine, item: Item,
                    grs: list[tuple[str, int]], invs: list[tuple[str, InvoiceLine]],
                    config: ReconcileConfig) -> LineVerdict:
    ordered = base_units(po_line.qty, po_line.uom, item)
    received = sum(qty for _, qty in grs)
    billed = sum(invoice_billed_units(line.qty, line.uom, line.units_per_case)
                 for _, line in invs)
    evidence = _build_evidence(po, po_line, item, grs, invs)

    if not invs:
        return LineVerdict(
            po_id=po.po_id, supplier=po.supplier, sku=po_line.sku,
            status="open", primary_code=None, codes=(), subtype=None,
            ordered_units=ordered, received_units=received, billed_units=billed,
            detail=f"no invoice on file; {ordered} units ordered, {received} received",
            evidence=evidence,
        )

    findings = _find_findings(po_line, item, ordered, received, billed, grs, invs, config)
    codes = _ordered_codes(findings)
    status = "held" if codes else "pass"
    subtype = _primary_subtype(findings, codes[0] if codes else None)
    detail = _build_detail(status, ordered, received, billed, findings)

    return LineVerdict(
        po_id=po.po_id, supplier=po.supplier, sku=po_line.sku,
        status=status, primary_code=codes[0] if codes else None,
        codes=tuple(codes), subtype=subtype,
        ordered_units=ordered, received_units=received, billed_units=billed,
        detail=detail, evidence=evidence,
    )


def _find_findings(po_line: POLine, item: Item, ordered: int, received: int,
                   billed: int, grs: list[tuple[str, int]],
                   invs: list[tuple[str, InvoiceLine]],
                   config: ReconcileConfig) -> list[tuple[str, str | None, str]]:
    """Return (code, subtype, detail) findings in discovery order."""
    findings: list[tuple[str, str | None, str]] = []

    # 1. unit_mismatch — an invoice pack claim that contradicts the item master.
    for invoice_id, line in invs:
        if line.uom == "case" and line.units_per_case != item.pack_size:
            findings.append((
                "unit_mismatch", None,
                f"{invoice_id} claims {line.units_per_case} units/case; "
                f"master pack size is {item.pack_size}",
            ))

    # 2. missing_gr — invoiced, but nothing was ever received.
    if not grs:
        findings.append(("missing_gr", None, "invoiced but no goods receipt on file"))

    # 3. qty_mismatch — only meaningful once something was received. The shipment
    #    deviation (ordered vs received) is the more fundamental one; billing
    #    deviation (received vs billed) is checked only when shipment is clean.
    if grs:
        if abs(received - ordered) > config.qty_tolerance:
            subtype = "short_ship" if received < ordered else "over_ship"
            findings.append((
                "qty_mismatch", subtype,
                f"received {received} vs ordered {ordered}",
            ))
        elif abs(billed - received) > config.qty_tolerance:
            subtype = "under_bill" if billed < received else "over_bill"
            findings.append((
                "qty_mismatch", subtype,
                f"billed {billed} vs received {received}",
            ))

    # 4. price_drift — billed unit price vs PO unit price beyond tolerance.
    for invoice_id, line in invs:
        if _price_drifted(line.unit_price, po_line.unit_price, config.price_tolerance):
            findings.append((
                "price_drift", None,
                f"{invoice_id} unit price {line.unit_price} vs PO {po_line.unit_price}",
            ))

    return findings


def _price_drifted(invoice_price, po_price, tolerance) -> bool:
    if po_price == 0:
        return invoice_price != 0
    return abs(invoice_price - po_price) / po_price > tolerance


def _ordered_codes(findings: list[tuple[str, str | None, str]]) -> list[str]:
    """Unique codes present, in CODE_PRIORITY order (first = primary verdict)."""
    present = {code for code, _, _ in findings}
    return [code for code in CODE_PRIORITY if code in present]


def _primary_subtype(findings: list[tuple[str, str | None, str]],
                     primary_code: str | None) -> str | None:
    if primary_code is None:
        return None
    for code, subtype, _ in findings:
        if code == primary_code:
            return subtype
    return None


def _build_detail(status: str, ordered: int, received: int, billed: int,
                  findings: list[tuple[str, str | None, str]]) -> str:
    if status == "pass":
        return f"matched: ordered {ordered} = received {received} = billed {billed}"
    ranked = sorted(findings, key=lambda f: CODE_PRIORITY.index(f[0]))
    return "; ".join(f"{code}: {detail}" for code, _, detail in ranked)


# --- evidence --------------------------------------------------------------


def _build_evidence(po: PurchaseOrder, po_line: POLine, item: Item,
                    grs: list[tuple[str, int]], invs: list[tuple[str, InvoiceLine]]) -> dict:
    """Plain-dict snapshot of every source record behind a verdict (JSON-safe)."""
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
