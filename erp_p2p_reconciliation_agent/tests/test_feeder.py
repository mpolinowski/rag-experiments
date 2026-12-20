"""Lane B feeder tests (MISSION.md extension #1).

The feeder is a format converter: Lane B extraction payload in, validated
invoice records out. Everything it cannot convert is rejected with a
ParseError that names the gap — fail closed, offline, and with zero coupling
to rag_for_invoices_pg (this repo never imports it). Referential failures
(unknown PO, SKU not on PO, duplicates) ride the loader's SAME validation
pass the fixture invoices get.
"""

import json
from pathlib import Path

import pytest

from erp_p2p_reconciliation_agent.feeder import load_lane_b_records
from erp_p2p_reconciliation_agent.loader import load_dataset

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "demo"
LANE_B_DEMO = Path(__file__).resolve().parents[1] / "fixtures" / "lane_b_demo"


def _context():
    """The fixture dataset's item master + PO→SKU index, and a fresh error list."""
    dataset = load_dataset(FIXTURES, skip_invoices=True)
    po_skus = {po.po_id: {line.sku for line in po.lines}
               for po in dataset.purchase_orders}
    return dataset, po_skus, []


def _write(tmp_path: Path, payload, name: str = "inv.json") -> Path:
    (tmp_path / name).write_text(json.dumps(payload), encoding="utf-8")
    return tmp_path


def _minimal_payload(**overrides) -> dict:
    """A clean, linkable Lane B record: bills PO-2026-0001's WIDGET-12 line."""
    payload = {
        "invoice_number": "INV-TEST-0001",
        "invoice_date": "2026-07-15",
        "currency": "USD",
        "bill_from": {"name": "Acme Components"},
        "bill_to": {"name": "FitFarms Manufacturing"},
        "line_items": [
            {"description": "WIDGET-12 Widget, packed 12 per case",
             "quantity": 2.0, "unit": "case", "unit_price": 2.5, "amount": 60.0,
             "sku": "WIDGET-12", "uom": "case", "units_per_case": 12},
        ],
        "subtotal": 60.0, "tax_rate": 0.0, "tax_amount": 0.0, "total": 60.0,
        "payment_terms": "Net 30",
        "po_id": "PO-2026-0001",
    }
    payload.update(overrides)
    return payload


# --- happy path ---------------------------------------------------------------

def test_demo_records_map_to_validated_invoices():
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(LANE_B_DEMO, dataset.items, po_skus, errors)
    assert errors == []
    assert [inv.invoice_id for inv in invoices] == [
        "INV-2026-0001", "INV-2026-0002", "INV-2026-0003"]
    first = invoices[0]
    assert first.supplier == "Acme Components"
    assert first.po_id == "PO-2026-0001"
    widget = first.lines[0]
    assert widget.sku == "WIDGET-12"
    assert widget.qty == 2                    # Lane B float 2.0 -> whole units
    assert widget.uom == "case"
    assert widget.units_per_case == 12
    assert str(widget.unit_price) == "2.5"    # Decimal, never float


def test_clean_payload_maps_fields_one_to_one(tmp_path):
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, _minimal_payload()),
                                   dataset.items, po_skus, errors)
    assert errors == []
    assert len(invoices) == 1
    inv = invoices[0]
    assert (inv.invoice_id, inv.po_id, inv.supplier) == (
        "INV-TEST-0001", "PO-2026-0001", "Acme Components")
    line = inv.lines[0]
    assert (line.sku, line.qty, line.uom, line.units_per_case) == (
        "WIDGET-12", 2, "case", 12)


def test_unit_line_needs_no_pack_size(tmp_path):
    payload = _minimal_payload()
    payload["line_items"] = [
        {"description": "GASKET-BAG Gasket", "quantity": 10.0, "unit": "unit",
         "unit_price": 1.2, "amount": 12.0,
         "sku": "GASKET-BAG", "uom": "unit"},
    ]
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert errors == []
    assert invoices[0].lines[0].units_per_case is None


# --- fail-closed rejections: every reason names the gap ------------------------

def test_missing_po_id_is_rejected_naming_the_linkage_gap(tmp_path):
    payload = _minimal_payload()
    del payload["po_id"]
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert invoices == []
    assert len(errors) == 1
    assert errors[0].file == "lane-b/inv.json"
    assert "po_id" in errors[0].reason


def test_missing_line_sku_is_rejected_naming_the_linkage_gap(tmp_path):
    payload = _minimal_payload()
    del payload["line_items"][0]["sku"]
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert invoices == []
    assert len(errors) == 1
    assert "sku" in errors[0].reason


def test_missing_uom_is_rejected(tmp_path):
    payload = _minimal_payload()
    del payload["line_items"][0]["uom"]
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert invoices == []
    assert "uom" in errors[0].reason


def test_ocr_prose_uom_is_rejected(tmp_path):
    # Lane B's free-text 'unit' field is OCR prose ("pcs"), not the contract.
    payload = _minimal_payload()
    payload["line_items"][0]["uom"] = "pcs"
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert invoices == []
    assert "uom" in errors[0].reason


def test_error_marker_is_a_failed_extraction_not_a_document(tmp_path):
    payload = _minimal_payload()
    payload["line_items"][0]["unit_price"] = "ERROR"
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert invoices == []
    assert len(errors) == 1
    assert "lenient-gate" in errors[0].reason
    assert "$.line_items[0].unit_price" in errors[0].reason


def test_fractional_quantity_is_rejected(tmp_path):
    payload = _minimal_payload()
    payload["line_items"][0]["quantity"] = 2.5
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert invoices == []
    assert "whole number" in errors[0].reason


def test_non_numeric_quantity_is_rejected(tmp_path):
    payload = _minimal_payload()
    payload["line_items"][0]["quantity"] = "two"
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert invoices == []
    assert "quantity" in errors[0].reason


def test_missing_invoice_number_is_rejected(tmp_path):
    payload = _minimal_payload()
    del payload["invoice_number"]
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert invoices == []
    assert "invoice_number" in errors[0].reason


def test_empty_line_items_is_rejected(tmp_path):
    payload = _minimal_payload()
    payload["line_items"] = []
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert invoices == []
    assert "line_items" in errors[0].reason


def test_missing_supplier_name_is_rejected(tmp_path):
    payload = _minimal_payload()
    payload["bill_from"] = {"name": ""}
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert invoices == []
    assert "bill_from.name" in errors[0].reason


def test_malformed_json_is_a_parse_error(tmp_path):
    (tmp_path / "inv.json").write_text("{ not json", encoding="utf-8")
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(tmp_path, dataset.items, po_skus, errors)
    assert invoices == []
    assert len(errors) == 1
    assert "unreadable JSON" in errors[0].reason


def test_non_object_payload_is_rejected(tmp_path):
    (tmp_path / "inv.json").write_text("[1, 2]", encoding="utf-8")
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(tmp_path, dataset.items, po_skus, errors)
    assert invoices == []
    assert "JSON object" in errors[0].reason


# --- referential failures ride the loader's SAME validation --------------------

def test_unknown_po_id_is_rejected_by_loader_validation(tmp_path):
    payload = _minimal_payload(po_id="PO-2026-0099")
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert invoices == []
    assert len(errors) == 1
    assert errors[0].file == "lane-b"
    assert "does not reference a known PO" in errors[0].reason


def test_sku_not_on_po_is_rejected_by_loader_validation(tmp_path):
    # GASKET-BAG is a real item, but PO-2026-0002 only carries WIDGET-12.
    payload = _minimal_payload(po_id="PO-2026-0002")
    payload["line_items"][0]["sku"] = "GASKET-BAG"
    payload["line_items"][0]["uom"] = "unit"
    del payload["line_items"][0]["units_per_case"]
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert invoices == []
    assert "not on referenced PO" in errors[0].reason


def test_case_line_without_pack_size_is_rejected_by_loader_validation(tmp_path):
    payload = _minimal_payload()
    del payload["line_items"][0]["units_per_case"]
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(_write(tmp_path, payload),
                                   dataset.items, po_skus, errors)
    assert invoices == []
    assert "units_per_case" in errors[0].reason


def test_duplicate_invoice_number_across_files_is_rejected(tmp_path):
    _write(tmp_path, _minimal_payload(), name="a.json")
    _write(tmp_path, _minimal_payload(), name="b.json")
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(tmp_path, dataset.items, po_skus, errors)
    assert len(invoices) == 1                 # the first one counts
    assert len(errors) == 1
    assert errors[0].record == "INV-TEST-0001"
    assert "duplicate" in errors[0].reason


# --- directory-level behavior ---------------------------------------------------

def test_empty_directory_yields_no_records_and_no_errors(tmp_path):
    dataset, po_skus, errors = _context()
    invoices = load_lane_b_records(tmp_path, dataset.items, po_skus, errors)
    assert invoices == []
    assert errors == []


def test_missing_directory_raises_file_not_found():
    dataset, po_skus, errors = _context()
    with pytest.raises(FileNotFoundError, match="Lane B directory not found"):
        load_lane_b_records("/no/such/lane_b", dataset.items, po_skus, errors)