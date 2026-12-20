"""P0 gate: the loader round-trips the demo fixtures and fails closed on bad input."""

import json
import shutil
from decimal import Decimal
from pathlib import Path

import pytest

from erp_p2p_reconciliation_agent.loader import load_dataset

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "demo"


def _copy_demo(tmp_path: Path) -> Path:
    dest = tmp_path / "fixtures"
    shutil.copytree(FIXTURES, dest)
    return dest


def test_demo_fixtures_load_without_parse_errors():
    ds = load_dataset(FIXTURES)
    assert ds.parse_errors == []
    assert len(ds.items) == 4
    assert len(ds.purchase_orders) == 4
    assert len(ds.goods_receipts) == 3
    assert len(ds.invoices) == 3


def test_item_master_values_survive_round_trip():
    ds = load_dataset(FIXTURES)
    widget = ds.items["WIDGET-12"]
    assert widget.pack_size == 12
    assert widget.base_uom == "unit"
    # JSON 2.50 parses to a float then to Decimal; compare numerically, not by string.
    assert widget.unit_price == Decimal("2.50")


def test_missing_fixtures_directory_raises():
    with pytest.raises(FileNotFoundError):
        load_dataset(FIXTURES / "does-not-exist")


def test_missing_file_is_a_parse_error_not_a_crash(tmp_path):
    dest = _copy_demo(tmp_path)
    (dest / "invoices.json").unlink()
    ds = load_dataset(dest)
    assert any(e.file == "invoices.json" and e.record == "(file)" for e in ds.parse_errors)
    # everything else still loads
    assert len(ds.purchase_orders) == 4


def test_malformed_item_rejected_without_crash(tmp_path):
    dest = _copy_demo(tmp_path)
    items = json.loads((dest / "items.json").read_text())
    items.append({"sku": "BAD", "description": "x", "base_uom": "box",
                  "pack_size": 5, "unit_price": 1.0})
    (dest / "items.json").write_text(json.dumps(items))
    ds = load_dataset(dest)
    assert any("base_uom" in e.reason for e in ds.parse_errors)
    assert "BAD" not in ds.items
    assert "WIDGET-12" in ds.items  # good records survive


def test_po_with_unknown_sku_rejects_whole_document(tmp_path):
    dest = _copy_demo(tmp_path)
    pos = json.loads((dest / "purchase_orders.json").read_text())
    pos[1]["lines"].append({"sku": "GHOST-SKU", "qty": 1, "uom": "unit", "unit_price": 1.0})
    (dest / "purchase_orders.json").write_text(json.dumps(pos))
    ds = load_dataset(dest)
    assert any("not in item master" in e.reason for e in ds.parse_errors)
    # the contaminated PO is gone; the others survive
    assert len(ds.purchase_orders) == 3


def test_invoice_must_reference_known_po(tmp_path):
    dest = _copy_demo(tmp_path)
    invs = json.loads((dest / "invoices.json").read_text())
    invs[0]["po_id"] = "PO-9999"
    (dest / "invoices.json").write_text(json.dumps(invs))
    ds = load_dataset(dest)
    assert any("does not reference a known PO" in e.reason for e in ds.parse_errors)
    assert len(ds.invoices) == 2


def test_case_invoice_line_requires_units_per_case(tmp_path):
    dest = _copy_demo(tmp_path)
    invs = json.loads((dest / "invoices.json").read_text())
    del invs[1]["lines"][0]["units_per_case"]
    (dest / "invoices.json").write_text(json.dumps(invs))
    ds = load_dataset(dest)
    assert any("units_per_case" in e.reason for e in ds.parse_errors)


def test_duplicate_ids_rejected(tmp_path):
    dest = _copy_demo(tmp_path)
    items = json.loads((dest / "items.json").read_text())
    items.append(dict(items[0]))  # duplicate WIDGET-12
    (dest / "items.json").write_text(json.dumps(items))
    ds = load_dataset(dest)
    assert any("duplicate sku" in e.reason for e in ds.parse_errors)


def test_non_finite_price_rejected(tmp_path):
    # json.loads accepts NaN/Infinity literals, and 1e999 overflows to inf.
    # None of them is a price: the loader fails them into parse_errors — it
    # must never crash (NaN comparisons raise InvalidOperation downstream) and
    # never pass an infinite price through the fail-closed gate.
    dest = _copy_demo(tmp_path)
    items = json.loads((dest / "items.json").read_text())
    items.append({"sku": "NAN-PRICE", "description": "x", "base_uom": "unit",
                  "pack_size": 1, "unit_price": float("nan")})
    items.append({"sku": "INF-PRICE", "description": "x", "base_uom": "unit",
                  "pack_size": 1, "unit_price": 1e999})
    (dest / "items.json").write_text(json.dumps(items))
    ds = load_dataset(dest)
    assert any("finite" in e.reason for e in ds.parse_errors)
    assert "NAN-PRICE" not in ds.items and "INF-PRICE" not in ds.items
    assert "WIDGET-12" in ds.items  # good records survive; no crash


def test_non_finite_price_on_po_line_rejects_whole_po(tmp_path):
    # A NaN price on a PO line dooms the document (one untrusted line, one
    # rejection) — and referential integrity does the rest: the invoice that
    # referenced the rejected PO is rejected with it.
    dest = _copy_demo(tmp_path)
    pos = json.loads((dest / "purchase_orders.json").read_text())
    pos[1]["lines"].append({"sku": "WIDGET-12", "qty": 5, "uom": "unit",
                            "unit_price": float("nan")})
    (dest / "purchase_orders.json").write_text(json.dumps(pos))
    ds = load_dataset(dest)
    assert any("finite" in e.reason for e in ds.parse_errors)
    assert len(ds.purchase_orders) == 3          # PO-2026-0002 is gone
    assert len(ds.invoices) == 2                 # INV-2026-0003 cascades


def test_duplicate_sku_on_po_rejects_whole_document(tmp_path):
    # v1 matches per (po_id, sku): two lines of the same SKU on one PO would
    # both be matched against the full received/billed sums, and the queue
    # entry ids (PO/SKU) would collide — the second entry could never be signed
    # off. The document is rejected instead of mis-verdicted silently.
    dest = _copy_demo(tmp_path)
    pos = json.loads((dest / "purchase_orders.json").read_text())
    # PO-2026-0004 (unreferenced by any invoice): duplicate WIDGET-12.
    pos[3]["lines"].append({"sku": pos[3]["lines"][0]["sku"], "qty": 1,
                            "uom": "unit",
                            "unit_price": pos[3]["lines"][0]["unit_price"]})
    (dest / "purchase_orders.json").write_text(json.dumps(pos))
    ds = load_dataset(dest)
    assert any("duplicate sku" in e.reason for e in ds.parse_errors)
    assert len(ds.purchase_orders) == 3          # the duplicated PO is gone
    assert len(ds.invoices) == 3                 # nothing cascades: unreferenced
