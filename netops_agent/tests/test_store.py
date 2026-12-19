"""Store tests: events, coalescing incidents, the state machine, audit."""

import pytest

from netops_agent.store import (
    STATUS_DISPATCHED,
    STATUS_ESCALATED,
    STATUS_NEEDS_HUMAN,
    STATUS_NEW,
    STATUS_RESOLVED,
    Store,
)

T0 = 1797566400.0


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "test.db")


def _event(store, ip="1.2.3.4", ts=T0, path="/", status=200):
    store.insert_event(ts=ts, ip=ip, method="GET", path=path, status=status,
                       user_agent="curl/8.0")


# --- events -----------------------------------------------------------------


def test_inserted_event_is_queryable(store):
    _event(store)
    rows = store.ip_history("1.2.3.4")
    assert len(rows) == 1
    assert rows[0]["path"] == "/"


def test_ip_summary_aggregates_window(store):
    for i in range(5):
        _event(store, ts=T0 + i, path=f"/p{i}", status=200 if i < 3 else 404)
    summary = store.ip_summary("1.2.3.4", since_ts=T0 - 10)
    assert summary["requests"] == 5
    assert summary["distinct_paths"] == 5
    assert summary["error_requests"] == 2
    assert summary["status_breakdown"]["200"] == 3


def test_ip_summary_window_excludes_old_rows(store):
    _event(store, ts=T0 - 10_000)
    _event(store, ts=T0)
    summary = store.ip_summary("1.2.3.4", since_ts=T0 - 60)
    assert summary["requests"] == 1


def test_parse_errors_stored_separately(store):
    store.insert_parse_error(ts=T0, line="garbage")
    # parse errors never pollute the events table
    assert store.count_events() == 0


# --- incidents: coalescing ------------------------------------------------------


def test_first_alert_creates_new_incident(store):
    incident_id, is_new = store.open_or_update_incident(
        ts=T0, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    assert is_new
    incident = store.get_incident(incident_id)
    assert incident["status"] == STATUS_NEW
    assert incident["match_count"] == 1


def test_repeat_alert_within_window_absorbs(store):
    first, _ = store.open_or_update_incident(
        ts=T0, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    second, is_new = store.open_or_update_incident(
        ts=T0 + 10, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d2", coalesce_window_s=300,
    )
    assert not is_new
    assert first == second
    assert store.get_incident(first)["match_count"] == 2


def test_repeat_alert_outside_window_creates_new(store):
    store.open_or_update_incident(
        ts=T0, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    _, is_new = store.open_or_update_incident(
        ts=T0 + 1000, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    assert is_new


def test_different_rule_does_not_coalesce(store):
    store.open_or_update_incident(
        ts=T0, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    _, is_new = store.open_or_update_incident(
        ts=T0 + 10, rule="rate_burst", severity="warning", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    assert is_new


# --- incidents: state machine ----------------------------------------------------


def test_mark_dispatched(store):
    incident_id, _ = store.open_or_update_incident(
        ts=T0, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    store.mark_dispatched(incident_id, ts=T0 + 1, report_json="{}")
    incident = store.get_incident(incident_id)
    assert incident["status"] == STATUS_DISPATCHED
    assert incident["dispatches"] == 1
    assert incident["agent_report"] == "{}"


def test_requeue_goes_back_to_new(store):
    incident_id, _ = store.open_or_update_incident(
        ts=T0, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    store.mark_dispatched(incident_id, ts=T0 + 1, report_json="{}")
    status = store.requeue_incident(incident_id, ts=T0 + 2, reason="timeout")
    assert status == STATUS_NEW
    # the requeue itself is audited
    actions = store.incident_actions(incident_id)
    assert any(a["tool"] == "requeue_incident" for a in actions)


def test_requeue_exhausts_into_needs_human(store):
    incident_id, _ = store.open_or_update_incident(
        ts=T0, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    for i in range(3):
        store.mark_dispatched(incident_id, ts=T0 + i, report_json="{}")
    status = store.requeue_incident(incident_id, ts=T0 + 9, reason="timeout")
    assert status == STATUS_NEEDS_HUMAN


def test_resolve_is_idempotent(store):
    incident_id, _ = store.open_or_update_incident(
        ts=T0, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    first = store.resolve_incident(
        incident_id, ts=T0 + 1, resolution="benign", actor="agent"
    )
    assert first["status"] == STATUS_RESOLVED
    second = store.resolve_incident(
        incident_id, ts=T0 + 2, resolution="false_positive", actor="agent"
    )
    # second call is a no-op returning current state
    assert second["status"] == STATUS_RESOLVED
    assert second["resolution"] == "benign"


def test_resolve_unknown_incident_returns_error(store):
    result = store.resolve_incident(
        9999, ts=T0, resolution="benign", actor="agent"
    )
    assert "error" in result


def test_escalate_transitions_and_audits(store):
    incident_id, _ = store.open_or_update_incident(
        ts=T0, rule="auth_probe", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    result = store.escalate_incident(
        incident_id, ts=T0 + 1, reason="needs human", actor="agent"
    )
    assert result["status"] == STATUS_ESCALATED
    actions = store.incident_actions(incident_id)
    assert any(a["tool"] == "escalate_incident" for a in actions)


def test_dispatched_incident_absorbs_without_rewake(store):
    """The watcher's double-wake guard relies on this state."""
    incident_id, _ = store.open_or_update_incident(
        ts=T0, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    store.mark_dispatched(incident_id, ts=T0 + 1, report_json="{}")
    # a re-match still coalesces onto the SAME incident (status stays dispatched)
    second, is_new = store.open_or_update_incident(
        ts=T0 + 5, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    assert second == incident_id
    assert not is_new
    assert store.get_incident(incident_id)["status"] == STATUS_DISPATCHED


def test_resolved_incident_suppresses_rematch(store):
    """Post-resolution suppression: one burst must not spawn repeated runs."""
    incident_id, _ = store.open_or_update_incident(
        ts=T0, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    store.resolve_incident(
        incident_id, ts=T0 + 10, resolution="benign", actor="agent"
    )
    second, is_new = store.open_or_update_incident(
        ts=T0 + 15, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d again", coalesce_window_s=300,
    )
    assert not is_new
    assert second == incident_id
    incident = store.get_incident(incident_id)
    # absorbed, still terminal, match recorded
    assert incident["status"] == STATUS_RESOLVED
    assert incident["match_count"] == 2


def test_suppression_expires_after_window(store):
    """A genuinely new burst after the window is a new incident."""
    incident_id, _ = store.open_or_update_incident(
        ts=T0, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    store.resolve_incident(
        incident_id, ts=T0 + 10, resolution="benign", actor="agent"
    )
    _, is_new = store.open_or_update_incident(
        ts=T0 + 1000, rule="path_scan", severity="high", ip="1.2.3.4",
        detail="d", coalesce_window_s=300,
    )
    assert is_new