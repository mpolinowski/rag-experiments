"""P4 gate: one LangGraph state machine, run offline.

The CLI and this suite exercise the SAME graph (``graph.run_pipeline``) — the
draft client is injected at the seam, so there is no network, no credentials,
no LangFuse. Fail-closed exits are part of the contract: a bad dataset or a
rejected sign-off sheet ends the run with an error state and no partial report.
"""

from decimal import Decimal
from pathlib import Path

from erp_p2p_reconciliation_agent.config import ReconcileConfig
from erp_p2p_reconciliation_agent.graph import langfuse_client, run_pipeline

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "demo"
LANE_B = Path(__file__).resolve().parents[1] / "fixtures" / "lane_b_demo"


def _broken_client(messages):
    """The injectable seam fails: every note falls back to its template."""
    raise RuntimeError("endpoint down")


def _verdict_map(state) -> dict:
    """(PO, SKU) -> verdict identity: the equivalence key between runs."""
    return {(v.po_id, v.sku): (v.status, v.primary_code, v.subtype)
            for v in state["result"].verdicts}


# --- the happy path ---------------------------------------------------------

def test_clean_run_reconciles_and_reports():
    state = run_pipeline(FIXTURES)
    assert state.get("error") is None
    report = state["report"]
    assert report["lines"]["passed"] == 2
    assert report["lines"]["held"] == 4
    assert report["lines"]["open"] == 1
    assert report["lines"]["orphans"] == 1
    assert len(state["queue"]) == 5          # 4 held lines + 1 orphan GR
    assert state.get("notes") is None        # no draft client -> no drafting
    assert report["drafts"]["total"] == 0
    assert report["signoff"]["undecided"] == 5


def test_injected_draft_client_annotates_every_entry():
    state = run_pipeline(FIXTURES, draft_client=_broken_client)
    assert state.get("error") is None
    report = state["report"]
    assert report["drafts"]["total"] == 5
    assert report["drafts"]["fallback"] == 5  # broken endpoint -> template
    assert all(entry.draft for entry in state["queue"].entries)
    assert len(state["notes"]) == 5


# --- fail-closed exits ------------------------------------------------------

def test_bad_dataset_ends_the_run_with_an_error_and_no_report():
    state = run_pipeline("/no/such/fixtures")
    assert state.get("error") is not None
    assert state["error"].startswith("intake failed")
    assert "report" not in state              # never a partial report


def test_valid_signoff_sheet_is_recorded_and_reaches_the_report():
    decisions = [{
        "entry_id": "PO-2026-0001/BOLT-M8",
        "action": "approve",
        "decided_by": "Ken",
        "decided_at": "2026-12-20T12:00:00+00:00",
    }]
    state = run_pipeline(FIXTURES, decisions=decisions)
    assert state.get("error") is None
    assert len(state["applied"]) == 1
    entry = state["queue"].find("PO-2026-0001/BOLT-M8")
    assert entry.decisions[0].decided_by == "Ken"
    assert state["report"]["signoff"] == {
        "decided": 1, "undecided": 4, "approve": 1, "reject": 0,
    }


def test_rejected_signoff_sheet_records_nothing_and_emits_no_report():
    # One valid record and one unknown entry: all-or-nothing, fail closed.
    decisions = [
        {"entry_id": "PO-2026-0001/BOLT-M8", "action": "approve",
         "decided_by": "Ken"},
        {"entry_id": "PO-9999/NOPE", "action": "approve", "decided_by": "Ken"},
    ]
    state = run_pipeline(FIXTURES, decisions=decisions)
    assert state.get("error") is not None
    assert "sign-off rejected" in state["error"]
    assert all(entry.decisions == [] for entry in state["queue"].entries)
    assert "report" not in state


def test_match_failure_ends_the_run_with_an_error_and_no_report():
    # The guard covers every node, not just intake and sign-off: a NaN price
    # tolerance (bypassing the CLI's validation, programmatic use) crashes the
    # matcher's Decimal comparisons. The run must end in an error state — never
    # a traceback, never a partial report.
    state = run_pipeline(FIXTURES,
                         config=ReconcileConfig(price_tolerance=Decimal("NaN")))
    assert state.get("error") is not None
    assert state["error"].startswith("_match failed")
    assert "report" not in state


# --- Lane B feeder: the two-lane run (MISSION.md extension #1) -----------------

def test_two_lane_run_reproduces_the_fixture_verdicts():
    # Same fixtures, same POs/GRs, extracted invoices instead of fixture ones:
    # the verdicts must be identical — the feeder changes the invoice SOURCE,
    # not the matching. Every number stays hand-reconcilable.
    plain = run_pipeline(FIXTURES)
    two_lane = run_pipeline(FIXTURES, lane_b=LANE_B)
    assert two_lane.get("error") is None
    assert two_lane["dataset"].parse_errors == plain["dataset"].parse_errors
    assert [inv.invoice_id for inv in two_lane["dataset"].invoices] == [
        "INV-2026-0001", "INV-2026-0002", "INV-2026-0003"]
    assert _verdict_map(two_lane) == _verdict_map(plain)
    assert two_lane["report"]["lines"] == plain["report"]["lines"]


def test_missing_lane_b_directory_ends_the_run_with_no_report():
    state = run_pipeline(FIXTURES, lane_b="/no/such/lane_b")
    assert state.get("error") is not None
    assert "Lane B directory not found" in state["error"]
    assert "report" not in state              # never a partial report


# --- LangFuse: opt-in, fail-soft ---------------------------------------------

def test_langfuse_client_is_none_when_unconfigured(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert langfuse_client() is None


def test_langfuse_client_fails_soft_when_unreachable(monkeypatch, capsys):
    # Configured but unreachable: warn once, run untraced. Telemetry must
    # never break a reconciliation.
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:9")
    assert langfuse_client() is None
    assert "LangFuse tracing disabled" in capsys.readouterr().err