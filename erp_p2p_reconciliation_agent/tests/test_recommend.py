"""Tests for the recommendation engine — drafted corrections for human approval.

Recommendations are proposals, never actions: they are recorded in the queue
for human review, but nothing is posted. The trust model is unchanged —
the model proposes, code disposes, humans approve.
"""

from __future__ import annotations

import json

import pytest

from erp_p2p_reconciliation_agent.loader import load_dataset
from erp_p2p_reconciliation_agent.reconcile import reconcile
from erp_p2p_reconciliation_agent.recommend import (
    attach_recommendations,
    build_recommendations,
)


@pytest.fixture
def demo_dataset():
    """Load the demo fixtures for testing."""
    return load_dataset("fixtures/demo")


@pytest.fixture
def demo_result(demo_dataset):
    """Reconcile the demo dataset."""
    return reconcile(demo_dataset)


def _write_fixture(tmp_path, *, items, pos, grs, invoices=None):
    """Write a minimal four-file dataset and load it (parse errors included)."""
    (tmp_path / "items.json").write_text(json.dumps(items))
    (tmp_path / "purchase_orders.json").write_text(json.dumps(pos))
    (tmp_path / "goods_receipts.json").write_text(json.dumps(grs))
    (tmp_path / "invoices.json").write_text(json.dumps(invoices or []))
    return load_dataset(tmp_path)


def _item(sku, price=1.0):
    return {"sku": sku, "description": f"{sku} item", "base_uom": "unit",
            "pack_size": 1, "unit_price": price}


def _po(po_id, sku, qty, price):
    return {"po_id": po_id, "supplier": "ACME", "currency": "EUR",
            "lines": [{"sku": sku, "qty": qty, "uom": "unit", "unit_price": price}]}


def _gr(gr_id, po_id, sku, qty):
    return {"gr_id": gr_id, "po_id": po_id,
            "lines": [{"sku": sku, "qty": qty, "uom": "unit"}]}


def _inv(invoice_id, po_id, lines):
    return {"invoice_id": invoice_id, "po_id": po_id, "supplier": "ACME",
            "lines": lines}


def _line(sku, qty, price, units_per_case=None):
    line = {"sku": sku, "qty": qty, "uom": "unit", "unit_price": price}
    if units_per_case is not None:
        line["uom"] = "case"
        line["units_per_case"] = units_per_case
    return line


class TestRecommendationBuilding:
    """Test the recommendation building logic."""

    def test_build_recommendations_covers_all_held_lines(self, demo_result):
        """Every held line gets a recommendation."""
        recs = build_recommendations(demo_result.verdicts, demo_result.orphans)

        held_ids = {f"{v.po_id}/{v.sku}" for v in demo_result.held}
        orphan_ids = {o.gr_id for o in demo_result.orphans}

        # Every held line and orphan should have a recommendation
        for entry_id in held_ids | orphan_ids:
            assert entry_id in recs, f"Missing recommendation for {entry_id}"

    def test_recommendations_are_json_serialisable(self, demo_result):
        """Recommendations must be JSON-safe for queue persistence."""
        from dataclasses import asdict

        recs = build_recommendations(demo_result.verdicts, demo_result.orphans)

        for entry_id, rec in recs.items():
            rec_dict = asdict(rec)
            # Should not raise
            json.dumps(rec_dict)

    def test_recommendation_has_required_fields(self, demo_result):
        """Every recommendation has the required fields."""
        recs = build_recommendations(demo_result.verdicts, demo_result.orphans)

        for entry_id, rec in recs.items():
            assert rec.kind in {
                "qty_correction",
                "price_correction",
                "gr_entry",
                "po_amendment",
                "investigation",
            }, f"Invalid kind {rec.kind} for {entry_id}"
            assert rec.target in {
                "gr",
                "po",
                "invoice",
                "item_master",
                "manual_review",
            }, f"Invalid target {rec.target} for {entry_id}"
            assert rec.rationale, f"Empty rationale for {entry_id}"
            assert isinstance(rec.suggested_values, dict), (
                "suggested_values must be a dict for {entry_id}"
            )


class TestQuantityMismatchRecommendations:
    """Test recommendations for quantity mismatches."""

    def test_short_ship_recommends_gr_adjustment(self, demo_result):
        """Short shipment recommends GR adjustment or back-order."""
        recs = build_recommendations(demo_result.verdicts, demo_result.orphans)

        # GASKET-BAG has short_ship (180 received vs 200 ordered)
        rec = recs.get("PO-2026-0001/GASKET-BAG")
        assert rec is not None
        assert rec.kind == "qty_correction"
        assert rec.target == "gr"
        assert "180" in rec.rationale or "200" in rec.rationale
        assert rec.suggested_values["variance"] == 20

    def test_over_bill_recommends_invoice_correction(self, tmp_path):
        """Over-billing recommends credit memo or corrected invoice."""
        ds = _write_fixture(
            tmp_path,
            items=[_item("WIDGET-12")],
            pos=[_po("PO-OB-1", "WIDGET-12", 10, 1.0)],
            grs=[_gr("GR-OB-1", "PO-OB-1", "WIDGET-12", 10)],
            invoices=[_inv("INV-OB-1", "PO-OB-1",
                           [_line("WIDGET-12", 15, 1.0)])],
        )
        assert not ds.parse_errors
        result = reconcile(ds)
        verdict = result.verdicts[0]
        assert (verdict.primary_code, verdict.subtype) == ("qty_mismatch", "over_bill")

        rec = build_recommendations(result.verdicts, result.orphans)["PO-OB-1/WIDGET-12"]
        assert rec.kind == "qty_correction"
        assert rec.target == "invoice"
        assert rec.suggested_values["variance"] == 5  # billed 15 - received 10
        assert "over-billing" in rec.rationale


class TestPriceDriftRecommendations:
    """Test recommendations for price drift."""

    def test_price_drift_recommends_correction(self, demo_result):
        """Price drift recommends PO amendment or invoice correction."""
        recs = build_recommendations(demo_result.verdicts, demo_result.orphans)

        # BOLT-M8 has price_drift (0.16 vs 0.15)
        rec = recs.get("PO-2026-0001/BOLT-M8")
        assert rec is not None
        assert rec.kind == "price_correction"
        assert rec.target == "invoice"
        assert "0.16" in rec.rationale or "0.15" in rec.rationale
        assert rec.suggested_values["po_price"] == "0.15"
        assert rec.suggested_values["invoice_price"] == "0.16"

    def test_zero_po_price_does_not_divide_by_zero(self, tmp_path):
        """A zero PO price yields an n/a drift rec, never a DivisionByZero.

        The loader permits a zero PO price and the matcher treats any
        non-zero invoice price as drift; the percentage is meaningless
        there and must not be computed.
        """
        ds = _write_fixture(
            tmp_path,
            items=[_item("WIDGET-12", price=0)],
            pos=[_po("PO-ZP-1", "WIDGET-12", 10, 0)],
            grs=[_gr("GR-ZP-1", "PO-ZP-1", "WIDGET-12", 10)],
            invoices=[_inv("INV-ZP-1", "PO-ZP-1",
                           [_line("WIDGET-12", 10, 5)])],
        )
        assert not ds.parse_errors
        result = reconcile(ds)
        assert result.verdicts[0].primary_code == "price_drift"

        rec = build_recommendations(result.verdicts, result.orphans)["PO-ZP-1/WIDGET-12"]
        assert rec.kind == "price_correction"
        assert rec.target == "invoice"
        assert rec.suggested_values["po_price"] == "0"
        assert rec.suggested_values["invoice_price"] == "5"
        assert rec.suggested_values["drift_percent"] == "n/a"

    def test_multi_line_invoice_quotes_the_drifted_line(self, tmp_path):
        """With several lines for one SKU, quote the drifted line, not the first.

        One invoice may legitimately carry the same SKU on more than one
        line; recommending the wrong line's price misinforms the approver.
        """
        ds = _write_fixture(
            tmp_path,
            items=[_item("BOLT-M8", price=0.15)],
            pos=[_po("PO-ML-1", "BOLT-M8", 100, 0.15)],
            grs=[_gr("GR-ML-1", "PO-ML-1", "BOLT-M8", 100)],
            invoices=[_inv("INV-ML-1", "PO-ML-1", [
                _line("BOLT-M8", 50, 0.15),   # clean line, listed first
                _line("BOLT-M8", 50, 0.30),   # the drifted line
            ])],
        )
        assert not ds.parse_errors
        result = reconcile(ds)
        assert result.verdicts[0].primary_code == "price_drift"

        rec = build_recommendations(result.verdicts, result.orphans)["PO-ML-1/BOLT-M8"]
        assert rec.suggested_values["invoice_price"] == "0.3"
        assert rec.suggested_values["drift_percent"] == "100.00"
        assert "INV-ML-1" in rec.rationale


class TestMissingGRRecommendations:
    """Test recommendations for missing goods receipts."""

    def test_missing_gr_recommends_gr_entry(self, demo_result):
        """Missing GR recommends recording GR or supplier dispute."""
        recs = build_recommendations(demo_result.verdicts, demo_result.orphans)

        # WIDGET-12 has missing_gr
        rec = recs.get("PO-2026-0002/WIDGET-12")
        assert rec is not None
        assert rec.kind == "gr_entry"
        assert rec.target == "gr"
        assert "WIDGET-12" in rec.rationale


class TestUnitMismatchRecommendations:
    """Test recommendations for unit mismatches."""

    def test_unit_mismatch_recommends_investigation(self, demo_result):
        """Unit mismatch recommends investigation of item master or invoice."""
        recs = build_recommendations(demo_result.verdicts, demo_result.orphans)

        # CABLE-3M has unit_mismatch (invoice claims 2/case, master says 1)
        rec = recs.get("PO-2026-0001/CABLE-3M")
        assert rec is not None
        assert rec.kind == "investigation"
        assert rec.target == "item_master"
        assert "CABLE-3M" in rec.rationale
        assert rec.suggested_values["claimed_pack_size"] == 2
        assert rec.suggested_values["master_pack_size"] == 1


class TestOrphanRecommendations:
    """Test recommendations for orphan goods receipts."""

    def test_orphan_po_not_found_recommends_po_amendment(self, demo_result):
        """Orphan GR with missing PO recommends PO creation or GR correction."""
        recs = build_recommendations(demo_result.verdicts, demo_result.orphans)

        # GR-2026-0003 references PO-2026-0099 which doesn't exist
        rec = recs.get("GR-2026-0003")
        assert rec is not None
        assert rec.kind == "po_amendment"
        assert rec.target == "po"
        assert "PO-2026-0099" in rec.rationale
        assert rec.suggested_values["gr_id"] == "GR-2026-0003"
        assert rec.suggested_values["po_id"] == "PO-2026-0099"

    def test_orphan_sku_not_on_po_recommends_po_amendment(self, tmp_path):
        """Orphan GR with wrong SKU recommends PO amendment or GR correction."""
        ds = _write_fixture(
            tmp_path,
            items=[_item("WIDGET-12"), _item("GASKET-BAG", price=2.0)],
            pos=[_po("PO-SK-1", "WIDGET-12", 5, 1.0)],
            grs=[_gr("GR-SK-1", "PO-SK-1", "GASKET-BAG", 2)],
            invoices=[],
        )
        assert not ds.parse_errors
        result = reconcile(ds)
        assert len(result.orphans) == 1
        assert result.orphans[0].reason == "SKU not on PO"

        rec = build_recommendations(result.verdicts, result.orphans)["GR-SK-1"]
        assert rec.kind == "po_amendment"
        assert rec.target == "po"
        assert "GASKET-BAG" in rec.rationale
        assert rec.suggested_values["po_id"] == "PO-SK-1"


class TestRecommendationIntegration:
    """Test that recommendations integrate with the queue."""

    def test_recommendations_attach_to_queue_entries(self, demo_dataset):
        """Recommendations are attached to queue entries."""
        from erp_p2p_reconciliation_agent.queue import build_queue

        result = reconcile(demo_dataset)
        queue = build_queue(result)
        attach_recommendations(
            queue, build_recommendations(result.verdicts, result.orphans)
        )

        # Every entry should now have a recommendation
        for entry in queue.entries:
            assert entry.recommendation is not None, (
                f"Entry {entry.entry_id} missing recommendation"
            )
            assert "kind" in entry.recommendation
            assert "target" in entry.recommendation
            assert "rationale" in entry.recommendation
