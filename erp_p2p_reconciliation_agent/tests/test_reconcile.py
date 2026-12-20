"""P1 gate: every designed mismatch classifies exactly as specified.

The gold set below is derived by hand from fixtures/demo. The independent
arithmetic re-check at the bottom deliberately does NOT import the normaliser or
the matcher, so a bug in either cannot cancel itself out.
"""

from decimal import Decimal
from pathlib import Path

from erp_p2p_reconciliation_agent.config import ReconcileConfig
from erp_p2p_reconciliation_agent.loader import load_dataset
from erp_p2p_reconciliation_agent.models import (
    Dataset,
    GRLine,
    GoodsReceipt,
    Invoice,
    InvoiceLine,
    Item,
    POLine,
    PurchaseOrder,
)
from erp_p2p_reconciliation_agent.reconcile import reconcile

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "demo"


def _run():
    ds = load_dataset(FIXTURES)
    assert ds.parse_errors == []
    return reconcile(ds, ReconcileConfig())


def _verdict(result, po_id, sku):
    for verdict in result.verdicts:
        if verdict.po_id == po_id and verdict.sku == sku:
            return verdict
    raise AssertionError(f"no verdict for {po_id}/{sku}")


# --- designed outcomes (the gold set) --------------------------------------


def test_clean_case_line_passes_sdlc15_worked_example():
    verdict = _verdict(_run(), "PO-2026-0001", "WIDGET-12")
    assert verdict.status == "pass"
    assert (verdict.ordered_units, verdict.received_units, verdict.billed_units) == (24, 24, 24)


def test_case_denominated_po_passes():
    verdict = _verdict(_run(), "PO-2026-0003", "BOLT-M8")
    assert verdict.status == "pass"
    assert verdict.ordered_units == 100  # 1 case x master pack 100


def test_price_drift_caught():
    verdict = _verdict(_run(), "PO-2026-0001", "BOLT-M8")
    assert verdict.status == "held"
    assert verdict.primary_code == "price_drift"
    # quantities are perfect; only the price is wrong
    assert (verdict.ordered_units, verdict.received_units, verdict.billed_units) == (500, 500, 500)


def test_qty_mismatch_short_ship():
    verdict = _verdict(_run(), "PO-2026-0001", "GASKET-BAG")
    assert verdict.status == "held"
    assert verdict.primary_code == "qty_mismatch"
    assert verdict.subtype == "short_ship"
    assert (verdict.ordered_units, verdict.received_units, verdict.billed_units) == (200, 180, 180)


def test_unit_mismatch_caught():
    verdict = _verdict(_run(), "PO-2026-0001", "CABLE-3M")
    assert verdict.status == "held"
    assert verdict.primary_code == "unit_mismatch"
    # billed 5 cases x 2/case = 10 = ordered, so quantity is fine; only the pack
    # claim (2 vs master 1) is wrong
    assert (verdict.ordered_units, verdict.received_units, verdict.billed_units) == (10, 10, 10)


def test_missing_gr_caught():
    verdict = _verdict(_run(), "PO-2026-0002", "WIDGET-12")
    assert verdict.status == "held"
    assert verdict.primary_code == "missing_gr"


def test_open_po_line_has_no_invoice():
    verdict = _verdict(_run(), "PO-2026-0004", "WIDGET-12")
    assert verdict.status == "open"
    assert verdict.primary_code is None
    assert verdict.codes == ()


def test_orphan_gr_caught():
    result = _run()
    assert len(result.orphans) == 1
    orphan = result.orphans[0]
    assert orphan.gr_id == "GR-2026-0003"
    assert orphan.po_id == "PO-2026-0099"
    assert orphan.reason == "PO not found"


def test_every_taxonomy_code_fires():
    """The demo fixtures must exercise all five v1 codes — no dead taxonomy."""
    result = _run()
    fired = {v.primary_code for v in result.held}
    if result.orphans:
        fired.add("orphan_gr")
    assert fired == {"unit_mismatch", "missing_gr", "qty_mismatch", "price_drift", "orphan_gr"}


# --- independent arithmetic re-check (shares no code path with the matcher) ---

# Expected normalised quantities, computed by hand from the fixtures. Deliberately
# NOT reusing base_units/invoice_billed_units.
HAND_EXPECTED = {
    # (po_id, sku): (ordered, received, billed)
    ("PO-2026-0001", "WIDGET-12"):  (24, 24, 24),    # 24u / 24u / 2c x 12
    ("PO-2026-0001", "BOLT-M8"):    (500, 500, 500),  # 500u / 500u / 5c x 100
    ("PO-2026-0001", "GASKET-BAG"): (200, 180, 180),  # 200u / 180u / 180u
    ("PO-2026-0001", "CABLE-3M"):   (10, 10, 10),     # 10u / 10u / 5c x 2
    ("PO-2026-0002", "WIDGET-12"):  (12, 0, 12),      # 12u / none / 1c x 12
    ("PO-2026-0003", "BOLT-M8"):    (100, 100, 100),  # 1c x 100 / 100u / 1c x 100
    ("PO-2026-0004", "WIDGET-12"):  (24, 0, 0),       # 24u / none / none
}


def test_arithmetic_recheck_matches_engine():
    result = _run()
    for verdict in result.verdicts:
        key = (verdict.po_id, verdict.sku)
        expected = HAND_EXPECTED[key]
        assert (verdict.ordered_units, verdict.received_units, verdict.billed_units) == expected, key


def test_pass_lines_have_all_three_representations_equal():
    result = _run()
    assert result.passed, "demo must contain at least one clean pass"
    for verdict in result.passed:
        assert verdict.ordered_units == verdict.received_units == verdict.billed_units


def test_held_lines_carry_full_evidence():
    result = _run()
    for verdict in result.held:
        evidence = verdict.evidence
        assert evidence["item"]["sku"] == verdict.sku
        assert evidence["po_line"]["po_id"] == verdict.po_id
        assert evidence["invoice_lines"], "a held line must have invoice evidence"


# --- multi-code precedence (the P2 exception queue leans on this) ------------


def test_multi_code_line_collects_all_codes_and_picks_primary():
    """A line tripping several findings reports them all; primary = highest priority.

    Built in-memory so the gold-set fixtures stay untouched. The invoice claims
    4 units/case against a master pack of 10 (unit_mismatch), bills 2x4=8 against
    20 received (qty_mismatch/under_bill), and charges 2.00 vs PO 1.00
    (price_drift) — three findings on one line.
    """
    item = Item(sku="MULTI", description="multi-defect item", base_uom="unit",
                pack_size=10, unit_price=Decimal("1.00"))
    po = PurchaseOrder(po_id="PO-X", supplier="X", lines=(
        POLine(sku="MULTI", qty=20, uom="unit", unit_price=Decimal("1.00")),
    ))
    gr = GoodsReceipt(gr_id="GR-X", po_id="PO-X", lines=(
        GRLine(sku="MULTI", qty=20, uom="unit"),
    ))
    inv = Invoice(invoice_id="INV-X", po_id="PO-X", supplier="X", lines=(
        InvoiceLine(sku="MULTI", qty=2, uom="case", units_per_case=4,
                    unit_price=Decimal("2.00")),
    ))
    ds = Dataset(items={"MULTI": item}, purchase_orders=[po],
                 goods_receipts=[gr], invoices=[inv])

    verdict = reconcile(ds).verdicts[0]
    assert verdict.status == "held"
    assert verdict.codes == ("unit_mismatch", "qty_mismatch", "price_drift")
    assert verdict.primary_code == "unit_mismatch"
    # subtype describes the PRIMARY finding; unit_mismatch carries no subtype.
    assert verdict.subtype is None
