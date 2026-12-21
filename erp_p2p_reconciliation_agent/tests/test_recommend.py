"""Tests for the recommendation engine — drafted corrections for human approval.

Recommendations are proposals, never actions: they are recorded in the queue
for human review, but nothing is posted. The trust model is unchanged — the
model proposes, code disposes, humans approve.
"""

from __future__ import annotations

import pytest

from erp_p2p_reconciliation_agent.loader import load_dataset
from erp_p2p_reconciliation_agent.reconcile import reconcile
from erp_p2p_reconciliation_agent.recommend import (
    Recommendation,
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
        import json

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
                f"suggested_values must be a dict for {entry_id}"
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

    def test_over_bill_recommends_invoice_correction(self, demo_result):
        """Over-billing recommends credit memo or corrected invoice."""
        # This would need a fixture with over_bill — the demo doesn't have one,
        # but the logic should be tested
        pass  # Placeholder — the demo fixtures don't exercise this path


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

    def test_orphan_sku_not_on_po_recommends_po_amendment(self):
        """Orphan GR with wrong SKU recommends PO amendment or GR correction."""
        # This would need a fixture with SKU not on PO — the demo doesn't have one
        pass  # Placeholder


class TestRecommendationIntegration:
    """Test that recommendations integrate with the queue."""

    def test_recommendations_attach_to_queue_entries(self, demo_dataset):
        """Recommendations are attached to queue entries."""
        from erp_p2p_reconciliation_agent.queue import build_queue

        result = reconcile(demo_dataset)
        queue = build_queue(result)
        recs = build_recommendations(result.verdicts, result.orphans)

        # Manually attach (this is what graph.py does)
        from dataclasses import asdict

        for entry in queue.entries:
            rec = recs.get(entry.entry_id)
            if rec:
                entry.recommendation = asdict(rec)

        # Every entry should now have a recommendation
        for entry in queue.entries:
            assert entry.recommendation is not None, (
                f"Entry {entry.entry_id} missing recommendation"
            )
            assert "kind" in entry.recommendation
            assert "target" in entry.recommendation
            assert "rationale" in entry.recommendation