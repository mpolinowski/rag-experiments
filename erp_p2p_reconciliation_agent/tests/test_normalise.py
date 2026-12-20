"""P1 gate: normalisation properties — the arithmetic never drifts.

These are property tests (loops over every item and quantity, not one example),
plus the exact worked example from MISSION.md.
"""

from decimal import Decimal

import pytest

from erp_p2p_reconciliation_agent.models import Item
from erp_p2p_reconciliation_agent.normalise import base_units, invoice_billed_units


def _item(sku: str = "X", pack_size: int = 12) -> Item:
    return Item(sku=sku, description="d", base_uom="unit",
                pack_size=pack_size, unit_price=Decimal("1.00"))


def test_case_denominated_line_uses_master_pack_size():
    assert base_units(2, "case", _item(pack_size=12)) == 24


def test_unit_denominated_line_passes_through():
    assert base_units(24, "unit", _item(pack_size=12)) == 24


@pytest.mark.parametrize("pack_size", [1, 2, 12, 100, 1000])
@pytest.mark.parametrize("qty", [0, 1, 5, 24, 500])
def test_base_units_case_is_always_qty_times_pack_size(pack_size, qty):
    """For every item and quantity, a case line equals qty * pack_size."""
    assert base_units(qty, "case", _item(pack_size=pack_size)) == qty * pack_size


@pytest.mark.parametrize("units_per_case", [1, 2, 12, 100])
@pytest.mark.parametrize("qty", [0, 1, 5, 10])
def test_invoice_billed_units_uses_document_arithmetic(units_per_case, qty):
    """An invoice line bills with its OWN pack claim, never the master's."""
    assert invoice_billed_units(qty, "case", units_per_case) == qty * units_per_case


def test_invoice_unit_line_ignores_pack_claim():
    assert invoice_billed_units(180, "unit", None) == 180


def test_sdlc15_worked_example():
    """MISSION.md: 2 cases x 12 = 24 = PO (24) = receiving (24)."""
    item = _item(pack_size=12)
    ordered = base_units(24, "unit", item)        # PO: 24 units
    received = base_units(24, "unit", item)        # GR: 24 units
    billed = invoice_billed_units(2, "case", 12)   # invoice: 2 cases x 12
    assert ordered == received == billed == 24
