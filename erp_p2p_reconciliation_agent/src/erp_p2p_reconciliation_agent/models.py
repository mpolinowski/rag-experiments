"""Data model for the P2P reconciliation dataset.

Plain dataclasses on purpose: the deterministic core (P0/P1) stays
stdlib-only, so the whole reconciliation is testable offline with zero
dependencies. The LLM drafting layer (P3) and LangGraph wiring (P4) add
their own dependencies on top — they never change these shapes.

Money is ``Decimal`` (never float), quantities are whole units.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

# v1 mismatch taxonomy (MISSION.md "Domain contract"). Order = priority:
# the first code present on a line becomes its primary verdict.
CODE_PRIORITY: tuple[str, ...] = (
    "unit_mismatch",   # document pack claim contradicts the item master
    "missing_gr",      # invoiced, but no goods receipt on file
    "qty_mismatch",    # ordered != received != billed beyond tolerance
    "price_drift",     # billed unit price vs PO price beyond tolerance
)


@dataclass(frozen=True)
class Item:
    """Item master entry — the anchor every document is checked against."""

    sku: str
    description: str
    base_uom: str          # v1: "unit" only
    pack_size: int         # units per case (1 = sold individually)
    unit_price: Decimal    # reference price (informational; PO price governs matching)


@dataclass(frozen=True)
class POLine:
    sku: str
    qty: int               # in the declared uom
    uom: str               # "unit" | "case"
    unit_price: Decimal


@dataclass(frozen=True)
class PurchaseOrder:
    po_id: str
    supplier: str
    lines: tuple[POLine, ...]


@dataclass(frozen=True)
class GRLine:
    sku: str
    qty: int               # units — goods receipts are always recorded in units
    uom: str               # must be "unit" (loader enforces)


@dataclass(frozen=True)
class GoodsReceipt:
    gr_id: str
    po_id: str             # may reference an unknown PO -> orphan finding, not a parse error
    lines: tuple[GRLine, ...]


@dataclass(frozen=True)
class InvoiceLine:
    sku: str
    qty: int               # in the declared uom
    uom: str               # "unit" | "case"
    units_per_case: int | None  # pack-size evidence; required iff uom == "case"
    unit_price: Decimal


@dataclass(frozen=True)
class Invoice:
    invoice_id: str
    po_id: str             # must reference a known PO (loader enforces)
    supplier: str
    lines: tuple[InvoiceLine, ...]


@dataclass(frozen=True)
class ParseError:
    """A record rejected at load time — excluded from the dataset, never silent."""

    file: str
    record: str
    reason: str


@dataclass
class Dataset:
    items: dict[str, Item]
    purchase_orders: list[PurchaseOrder]
    goods_receipts: list[GoodsReceipt]
    invoices: list[Invoice]
    parse_errors: list[ParseError] = field(default_factory=list)


@dataclass(frozen=True)
class LineVerdict:
    """Outcome for one PO line: pass, held with findings, or open (not yet invoiced)."""

    po_id: str
    supplier: str
    sku: str
    status: str                    # "pass" | "held" | "open" (no invoice to match yet)
    primary_code: str | None       # first finding in CODE_PRIORITY order
    codes: tuple[str, ...]         # all findings, priority order (a line can carry more than one)
    subtype: str | None            # qty_mismatch subtype: short_ship|over_ship|under_bill|over_bill
    ordered_units: int             # PO qty normalised to base units via the item master
    received_units: int            # summed GR qty (0 when no goods receipt on file)
    billed_units: int              # invoice lines normalised via the document's own pack arithmetic
    detail: str                    # deterministic one-liner carrying the actual numbers
    evidence: dict                 # master + PO + GR + invoice records behind the verdict


@dataclass(frozen=True)
class OrphanFinding:
    gr_id: str
    po_id: str
    sku: str
    reason: str


@dataclass
class ReconcileResult:
    verdicts: list[LineVerdict]
    orphans: list[OrphanFinding]

    @property
    def passed(self) -> list[LineVerdict]:
        return [v for v in self.verdicts if v.status == "pass"]

    @property
    def held(self) -> list[LineVerdict]:
        return [v for v in self.verdicts if v.status == "held"]

    @property
    def open_lines(self) -> list[LineVerdict]:
        return [v for v in self.verdicts if v.status == "open"]
