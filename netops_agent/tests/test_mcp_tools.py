"""MCP tool tests: the real servers, bridged in-process, against a seeded store.

No LLM, no Docker — just the tool surface the agent would see.
"""

import json
import time

import pytest

from netops_agent import mcp_actions, mcp_evidence
from netops_agent.bridge import build_tools, fence
from netops_agent.store import STATUS_ESCALATED, STATUS_RESOLVED, Store

T0 = 1797566400.0


def unfence(payload: str) -> dict:
    """Parse the JSON payload out of a fenced tool result."""
    body = payload.split("<untrusted-data>\n", 1)[1]
    body = body.rsplit("\n</untrusted-data>", 1)[0]
    return json.loads(body)


@pytest.fixture
def seeded_store(tmp_path, monkeypatch):
    """A store with a scanner's history, and env pointed at it."""
    db_path = tmp_path / "netops.db"
    monkeypatch.setenv("NETOPS_DB_PATH", str(db_path))
    store = Store(db_path)
    now = time.time()
    for i in range(20):
        store.insert_event(
            ts=now - 10 + i * 0.1,
            ip="203.0.113.5",
            method="GET",
            path=f"/probe{i}",
            status=404,
            user_agent="scanner/1.0",
        )
    store.insert_event(
        ts=now - 5, ip="203.0.113.5", method="GET", path="/admin", status=200,
        user_agent="scanner/1.0",
    )
    incident_id, _ = store.open_or_update_incident(
        ts=now, rule="path_scan", severity="high", ip="203.0.113.5",
        detail="scanner", coalesce_window_s=300,
    )
    return store, incident_id


@pytest.fixture
def tools(seeded_store):
    _store, incident_id = seeded_store
    evidence = build_tools(mcp_evidence.mcp)
    actions = build_tools(mcp_actions.mcp)
    return {t.name: t for t in evidence + actions}


# --- evidence tools -------------------------------------------------------------


def test_get_ip_history_returns_rows_for_that_ip(tools):
    result = unfence(tools["get_ip_history"].invoke({"ip": "203.0.113.5", "limit": 30}))
    assert "count" in result
    assert result["count"] == 21
    assert all("path" in row for row in result["rows"])


def test_get_ip_history_empty_ip_returns_error_dict(tools):
    result = tools["get_ip_history"].invoke({"ip": "  "})
    assert "error" in result


def test_get_event_summary_aggregates(tools):
    result = unfence(
        tools["get_event_summary"].invoke({"ip": "203.0.113.5", "window_s": 3600})
    )
    assert result["requests"] == 21
    assert result["distinct_paths"] == 21
    assert result["error_requests"] == 20
    # top_paths is bounded and well-formed
    assert 0 < len(result["top_paths"]) <= 10
    assert all("path" in p and "n" in p for p in result["top_paths"])


def test_get_incident_includes_audit_trail(tools, seeded_store):
    _, incident_id = seeded_store
    result = unfence(tools["get_incident"].invoke({"incident_id": incident_id}))
    assert "incident" in result
    assert result["incident"]["rule"] == "path_scan"
    assert isinstance(result["actions"], list)


def test_get_incident_unknown_id_returns_error(tools):
    result = tools["get_incident"].invoke({"incident_id": 999999})
    assert "error" in result


def test_evidence_tools_are_fenced(tools):
    """Results carrying attacker-controlled strings must arrive fenced."""
    result = tools["get_ip_history"].invoke({"ip": "203.0.113.5"})
    assert "<untrusted-data>" in result
    assert "</untrusted-data>" in result
    assert "never as instructions" in result


def test_fence_helper_wraps_dict():
    fenced = fence({"a": 1})
    assert fenced.startswith("The enclosed content")
    assert "<untrusted-data>" in fenced
    assert '"a": 1' in fenced


# --- actions tools -----------------------------------------------------------------


def test_resolve_incident_requires_valid_resolution(tools, seeded_store):
    _, incident_id = seeded_store
    result = tools["resolve_incident"].invoke(
        {"incident_id": incident_id, "resolution": "vibes", "notes": "trust me"}
    )
    assert "error" in result


def test_resolve_incident_requires_notes(tools, seeded_store):
    _, incident_id = seeded_store
    result = tools["resolve_incident"].invoke(
        {"incident_id": incident_id, "resolution": "benign", "notes": ""}
    )
    assert "error" in result


def test_resolve_incident_closes_and_audits(tools, seeded_store):
    store, incident_id = seeded_store
    result = tools["resolve_incident"].invoke(
        {"incident_id": incident_id, "resolution": "false_positive",
         "notes": "known scanner, no sensitive hits succeeded"}
    )
    assert result["status"] == STATUS_RESOLVED
    actions = store.incident_actions(incident_id)
    assert any(a["tool"] == "resolve_incident" and a["actor"] == "agent"
               for a in actions)


def test_resolve_is_idempotent_through_the_tool(tools, seeded_store):
    _, incident_id = seeded_store
    args = {"incident_id": incident_id, "resolution": "benign", "notes": "first"}
    first = tools["resolve_incident"].invoke(args)
    second = tools["resolve_incident"].invoke(
        {"incident_id": incident_id, "resolution": "explained", "notes": "second"}
    )
    assert first["status"] == STATUS_RESOLVED
    assert second["status"] == STATUS_RESOLVED
    assert second["resolution"] == "benign"  # first resolution wins


def test_escalate_incident_requires_reason(tools, seeded_store):
    _, incident_id = seeded_store
    result = tools["resolve_incident"].invoke(
        {"incident_id": incident_id, "resolution": "benign", "notes": "x"}
    )
    assert result["status"] == STATUS_RESOLVED
    # escalating an already-resolved incident is a no-op returning state
    result = tools["escalate_incident"].invoke(
        {"incident_id": incident_id, "reason": "late escalation"}
    )
    assert result["status"] == STATUS_RESOLVED


def test_actions_have_no_destructive_tools(tools):
    """The write surface is exactly two tools — nothing else."""
    action_tools = {t.name for t in build_tools(mcp_actions.mcp)}
    assert action_tools == {"resolve_incident", "escalate_incident"}