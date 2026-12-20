"""P4 gate: batch metrics over one demo run.

Every figure is hand-reconcilable against fixtures/demo: 7 PO lines (2 pass,
4 held, 1 open), 1 orphan GR, one finding per taxonomy code. The only estimate
is the handling-time assumption — declared in code, labeled in the output.
"""

from pathlib import Path

import pytest

from erp_p2p_reconciliation_agent.config import ReconcileConfig
from erp_p2p_reconciliation_agent.loader import load_dataset
from erp_p2p_reconciliation_agent.queue import build_queue
from erp_p2p_reconciliation_agent.reconcile import reconcile
from erp_p2p_reconciliation_agent.report import (
    MANUAL_MATCH_MINUTES_PER_LINE,
    build_report,
    render_report,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "demo"


def _run():
    dataset = load_dataset(FIXTURES)
    result = reconcile(dataset, ReconcileConfig())
    return dataset, result, build_queue(result)


# --- counts over the fixtures -------------------------------------------------

def test_dataset_counts_match_the_fixtures():
    # items.json: 4 SKUs · purchase_orders.json: 4 POs · goods_receipts.json:
    # 3 receipts · invoices.json: 3 invoices — counted by hand.
    report = build_report(*_run())
    assert report["dataset"] == {
        "items": 4, "purchase_orders": 4, "goods_receipts": 3,
        "invoices": 3, "parse_errors": 0,
    }


def test_line_counts_match_the_fixtures():
    report = build_report(*_run())
    lines = report["lines"]
    assert lines["total"] == 7          # 4 + 1 + 1 + 1 PO lines
    assert lines["passed"] == 2         # PO-0001/WIDGET-12, PO-0003/BOLT-M8
    assert lines["held"] == 4
    assert lines["open"] == 1           # PO-0004/WIDGET-12, unbilled
    assert lines["orphans"] == 1        # GR-2026-0003 -> unknown PO
    assert lines["fully_matched"] == 6


def test_every_taxonomy_code_fires_exactly_once_in_the_demo_set():
    report = build_report(*_run())
    assert report["held_by_code"] == {
        "missing_gr": 1, "price_drift": 1, "qty_mismatch": 1,
        "unit_mismatch": 1,
    }


def test_rates_exclude_open_lines_from_the_denominator():
    # The unbilled line never got an invoice to match against — it is
    # incomplete, not an exception. 4 held of 6 fully-matched lines.
    report = build_report(*_run())
    assert report["rates"]["exception_rate"] == pytest.approx(4 / 6)
    assert report["rates"]["auto_match_rate"] == pytest.approx(2 / 6)


def test_effort_scales_with_auto_matched_lines_only():
    report = build_report(*_run())
    effort = report["effort"]
    assert effort["auto_matched_lines"] == 2
    assert effort["minutes_per_line"] == MANUAL_MATCH_MINUTES_PER_LINE
    assert effort["hours_avoided"] == round(2 * MANUAL_MATCH_MINUTES_PER_LINE / 60, 2)


# --- drafts and sign-off ------------------------------------------------------

def test_plain_run_has_no_drafts_and_no_decisions():
    report = build_report(*_run())
    assert report["drafts"] == {"total": 0, "model": 0, "fallback": 0}
    assert report["signoff"] == {
        "decided": 0, "undecided": 5, "approve": 0, "reject": 0,
    }


def test_draft_counts_split_model_from_fallback():
    dataset, result, queue = _run()
    queue.entries[0].draft = {"source": "model"}
    queue.entries[1].draft = {"source": "fallback"}
    report = build_report(dataset, result, queue)
    assert report["drafts"] == {"total": 2, "model": 1, "fallback": 1}


def test_signoff_counts_the_latest_decision_per_entry():
    dataset, result, queue = _run()
    queue.record_decision("PO-2026-0001/BOLT-M8", "approve", "Ken")
    queue.record_decision("PO-2026-0001/BOLT-M8", "reject", "Ken")  # supersedes
    queue.record_decision("PO-2026-0002/WIDGET-12", "reject", "Mike")
    report = build_report(dataset, result, queue)
    assert report["signoff"] == {
        "decided": 2, "undecided": 3, "approve": 0, "reject": 2,
    }


# --- rendering ----------------------------------------------------------------

def test_render_report_labels_the_assumption():
    # An estimate presented as a measurement is how reports get discredited.
    text = render_report(build_report(*_run()))
    assert "batch metrics" in text
    assert "exception rate" in text
    assert "(assumed)" in text