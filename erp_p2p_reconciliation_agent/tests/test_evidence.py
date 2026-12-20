"""P2 gate: evidence attachment — every verdict carries the records behind it.

The evidence bundle is what lets a reviewer (and the persisted queue) see the
PO line, goods receipt, invoice, and item master side by side without
recomputing. These tests pin that it is complete and JSON-serialisable.
"""

import json
from decimal import Decimal
from pathlib import Path

from erp_p2p_reconciliation_agent.config import ReconcileConfig
from erp_p2p_reconciliation_agent.evidence import build_evidence
from erp_p2p_reconciliation_agent.loader import load_dataset
from erp_p2p_reconciliation_agent.models import Item, POLine, PurchaseOrder
from erp_p2p_reconciliation_agent.reconcile import reconcile

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "demo"


def test_every_verdict_evidence_is_json_serialisable():
    # The queue persists evidence verbatim; anything unserialisable breaks it.
    dataset = load_dataset(FIXTURES)
    result = reconcile(dataset, ReconcileConfig())
    assert result.verdicts
    for verdict in result.verdicts:
        json.dumps(verdict.evidence)  # must not raise


def test_build_evidence_captures_all_four_sources():
    item = Item(sku="S", description="widget", base_uom="unit",
                pack_size=6, unit_price=Decimal("1.00"))
    po = PurchaseOrder(po_id="P", supplier="Sup",
                       lines=(POLine(sku="S", qty=6, uom="unit",
                                     unit_price=Decimal("1.00")),))
    evidence = build_evidence(po, po.lines[0], item, grs=[("G", 6)], invs=[])

    assert evidence["item"]["sku"] == "S"
    assert evidence["po_line"]["po_id"] == "P"
    assert evidence["gr_lines"] == [
        {"gr_id": "G", "sku": "S", "qty": 6, "uom": "unit"}
    ]
    assert evidence["invoice_lines"] == []


def test_absent_records_are_absent_not_invented():
    # No GR and no invoice: the evidence says so, it does not fabricate rows.
    item = Item(sku="S", description="widget", base_uom="unit",
                pack_size=1, unit_price=Decimal("1.00"))
    po = PurchaseOrder(po_id="P", supplier="Sup",
                       lines=(POLine(sku="S", qty=1, uom="unit",
                                     unit_price=Decimal("1.00")),))
    evidence = build_evidence(po, po.lines[0], item, grs=[], invs=[])

    assert evidence["gr_lines"] == []
    assert evidence["invoice_lines"] == []
