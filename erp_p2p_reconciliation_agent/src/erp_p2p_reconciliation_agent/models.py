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


# --- Inventory domain (MISSION.md extension #4) ------------------------------
#
# The same three-representation pattern as P2P, over stock records:
#
#   1. stock book   — the system of record's claim (opening + book qty)
#   2. movements    — receipts and issues, the transaction evidence
#   3. cycle count  — the independent physical observation
#
# Derived book qty = opening_balance + Σ receipts − Σ issues must equal
# book_qty (else ``ledger_drift``), and the counted qty must equal book_qty
# beyond tolerance (else ``stock_mismatch``). Money stays Decimal; quantities
# stay whole units in base units.

# Priority for the inventory taxonomy — first code present on a SKU becomes
# its primary verdict, mirroring CODE_PRIORITY's semantics: a pack claim
# contradicts the master before anything else can be trusted; a
# self-contradicting book poisons the count comparison; absence outranks
# deviation.
INVENTORY_CODE_PRIORITY: tuple[str, ...] = (
    "unit_mismatch",   # count pack claim contradicts the item master
    "ledger_drift",    # book_qty ≠ opening_balance + receipts − issues
    "missing_count",   # stock book entry with no cycle count on file
    "stock_mismatch",  # counted ≠ book beyond tolerance
)


@dataclass(frozen=True)
class StockBookEntry:
    """One SKU's claim in the stock book: what the system says is there."""

    sku: str
    opening_balance: int  # carried-in balance, base units
    book_qty: int         # the system's current claim, base units


@dataclass(frozen=True)
class StockMovement:
    """A posted stock movement. Movements are always recorded in base units."""

    movement_id: str
    sku: str
    kind: str   # "receipt" | "issue"
    qty: int    # positive, base units
    ref: str    # source document reference (PO, work order, ...)


@dataclass(frozen=True)
class CycleCount:
    """An independent physical observation of one SKU."""

    count_id: str
    sku: str
    counted_qty: int            # in the declared uom; >= 0 (zero is a real count)
    uom: str                    # "unit" | "case"
    units_per_case: int | None  # pack claim; required iff uom == "case"
    counted_at: str
    counted_by: str


@dataclass(frozen=True)
class InventoryOrphanFinding:
    """A cycle count for a SKU the stock book does not track."""

    count_id: str
    sku: str
    reason: str


@dataclass
class InventoryDataset:
    """The loaded inventory dataset. Same fail-closed contract as Dataset."""

    items: dict[str, Item]
    stock_book: dict[str, StockBookEntry]  # one entry per tracked SKU
    movements: list[StockMovement]
    counts: list[CycleCount]
    parse_errors: list[ParseError] = field(default_factory=list)


@dataclass(frozen=True)
class StockVerdict:
    """Reconciliation outcome for one stock book entry."""

    sku: str
    status: str              # "pass" | "held"
    primary_code: str | None
    codes: tuple[str, ...]
    subtype: str | None      # stock_mismatch: "shortage" | "overage"
    book_qty: int
    derived_qty: int         # opening + receipts − issues
    counted_units: int | None  # None when no cycle count is on file
    detail: str
    evidence: dict


@dataclass
class InventoryResult:
    """The inventory reconcile run: verdicts + orphan findings."""

    verdicts: list[StockVerdict]
    orphans: list[InventoryOrphanFinding]

    @property
    def passed(self) -> list[StockVerdict]:
        return [v for v in self.verdicts if v.status == "pass"]

    @property
    def held(self) -> list[StockVerdict]:
        return [v for v in self.verdicts if v.status == "held"]

    @property
    def open_lines(self) -> list[StockVerdict]:
        """Always empty: inventory verdicts are pass or held — there is no
        awaiting-invoice state. Present so the CLI and report can treat both
        domains with the same duck-typed loop."""
        return []
