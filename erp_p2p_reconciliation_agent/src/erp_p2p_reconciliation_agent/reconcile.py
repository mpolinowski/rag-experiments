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
from .evidence import build_evidence, build_inventory_evidence
from .models import (
    CODE_PRIORITY,
    CycleCount,
    Dataset,
    INVENTORY_CODE_PRIORITY,
    InventoryDataset,
    InventoryOrphanFinding,
    InventoryResult,
    StockBookEntry,
    StockMovement,
    StockVerdict,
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
from .normalise import base_units, document_units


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
    billed = sum(document_units(line.qty, line.uom, line.units_per_case)
                 for _, line in invs)
    evidence = build_evidence(po, po_line, item, grs, invs)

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


# ---------------------------------------------------------------------------
# Inventory domain (MISSION.md extension #4)
#
# The same machine over stock records: derived ledger vs. book claim vs.
# physical count. Arithmetic is code — the LLM never touches it.
# ---------------------------------------------------------------------------


def _inventory_ordered_codes(
    findings: list[tuple[str, str | None, str]]
) -> list[str]:
    present = {code for code, _, _ in findings}
    return [code for code in INVENTORY_CODE_PRIORITY if code in present]


def _build_stock_detail(
    status: str,
    book_qty: int,
    derived_qty: int,
    counted_units: int | None,
    findings: list[tuple[str, str | None, str]],
) -> str:
    if status == "pass":
        counted = counted_units if counted_units is not None else "—"
        return f"matched: book {book_qty} = derived {derived_qty} = counted {counted}"
    ranked = sorted(findings, key=lambda f: INVENTORY_CODE_PRIORITY.index(f[0]))
    return "; ".join(f"{code}: {detail}" for code, _, detail in ranked)


def reconcile_inventory(
    dataset: InventoryDataset, config: ReconcileConfig
) -> InventoryResult:
    """Reconcile stock book vs. derived ledger vs. cycle counts.

    Three representations, one SKU at a time:
      derived = opening_balance + Σ receipts − Σ issues   (the movement log)
      book    = the stock book's claim
      counted = the cycle count, normalised to base units

    Findings per SKU, in taxonomy priority (INVENTORY_CODE_PRIORITY):
      unit_mismatch  — count pack claim contradicts the item master
      ledger_drift   — book ≠ derived (the book contradicts its own history)
      missing_count  — no cycle count on file
      stock_mismatch — counted ≠ book beyond tolerance (shortage | overage)

    Counts for SKUs the stock book does not track become orphan findings
    (the orphan_gr analogue), never verdicts. The loader enforces at most
    one count per SKU (v1 reconciles a single count), so ``counts[0]`` is
    the whole story.
    """
    movements_by_sku: dict[str, list[StockMovement]] = defaultdict(list)
    for mv in dataset.movements:
        movements_by_sku[mv.sku].append(mv)

    counts_by_sku: dict[str, list[CycleCount]] = defaultdict(list)
    for cc in dataset.counts:
        counts_by_sku[cc.sku].append(cc)

    verdicts: list[StockVerdict] = []
    orphans: list[InventoryOrphanFinding] = []

    for sku in sorted(dataset.stock_book):
        entry = dataset.stock_book[sku]
        item = dataset.items[sku]
        movements = movements_by_sku.get(sku, [])
        derived = entry.opening_balance + sum(
            mv.qty if mv.kind == "receipt" else -mv.qty for mv in movements
        )
        counts = counts_by_sku.get(sku, [])
        findings: list[tuple[str, str | None, str]] = []

        # unit_mismatch: a case-denominated count whose pack claim contradicts
        # the master. The pack claim is data; data that disagrees with the
        # master is held, not trusted.
        pack_problem: CycleCount | None = None
        for cc in counts:
            if cc.uom == "case" and cc.units_per_case != item.pack_size:
                pack_problem = cc
                break
        if pack_problem is not None:
            findings.append((
                "unit_mismatch", None,
                f"{pack_problem.count_id} claims {pack_problem.units_per_case}/case, "
                f"master says {item.pack_size}",
            ))

        # ledger_drift: pure integer arithmetic, no tolerance — a book that
        # contradicts its own movement log is wrong by definition.
        if derived != entry.book_qty:
            findings.append((
                "ledger_drift", None,
                f"book {entry.book_qty} ≠ derived {derived} "
                f"(opening {entry.opening_balance}, "
                f"net movements {derived - entry.opening_balance:+d})",
            ))

        # Normalise the count through the same rule the PO path uses: case
        # quantities convert with the count's own pack claim. When the pack
        # claim is wrong the figure is not trustworthy — the SKU is already
        # held on unit_mismatch — so it is computed for the evidence record
        # but not compared.
        counted_units: int | None = None
        if counts:
            cc = counts[0]
            # Same rule as invoice lines: the count sheet's OWN pack claim,
            # checked against the master by the unit_mismatch finding above.
            counted_units = document_units(cc.counted_qty, cc.uom,
                                           cc.units_per_case)

        if not counts:
            findings.append(("missing_count", None, "no cycle count on file"))
        elif pack_problem is None:
            delta = counted_units - entry.book_qty
            if abs(delta) > config.qty_tolerance:
                subtype = "shortage" if delta < 0 else "overage"
                findings.append((
                    "stock_mismatch", subtype,
                    f"counted {counted_units} vs book {entry.book_qty} "
                    f"({delta:+d}, tolerance {config.qty_tolerance})",
                ))

        ordered = _inventory_ordered_codes(findings)
        primary = ordered[0] if ordered else None
        subtype = _primary_subtype(findings, primary) if primary is not None else None
        status = "pass" if primary is None else "held"
        detail = _build_stock_detail(
            status, entry.book_qty, derived, counted_units, findings
        )
        verdicts.append(StockVerdict(
            sku=sku,
            status=status,
            primary_code=primary,
            codes=tuple(ordered),
            subtype=subtype,
            book_qty=entry.book_qty,
            derived_qty=derived,
            counted_units=counted_units,
            detail=detail,
            evidence=build_inventory_evidence(
                item=item,
                book=entry,
                movements=movements,
                count=counts[0] if counts else None,
                derived_qty=derived,
                counted_units=counted_units,
                findings=findings,
            ),
        ))

    # Orphan counts: known to the master, absent from the stock book — the
    # orphan_gr analogue. Findings, not verdicts: they queue, they never pass.
    for sku in sorted(counts_by_sku):
        if sku in dataset.stock_book:
            continue
        for cc in sorted(counts_by_sku[sku], key=lambda c: c.count_id):
            orphans.append(InventoryOrphanFinding(
                count_id=cc.count_id,
                sku=sku,
                reason="SKU not tracked in stock book",
            ))

    return InventoryResult(verdicts=verdicts, orphans=orphans)
