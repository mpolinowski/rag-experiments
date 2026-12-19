"""Dispatcher tests: fail-closed behavior with fake agents, no LLM."""

import time

import pytest

from netops_agent.dispatcher import Dispatcher
from netops_agent.report import IncidentReport
from netops_agent.store import (
    STATUS_ESCALATED,
    STATUS_NEW,
    STATUS_RESOLVED,
    Store,
)

T0 = 1797566400.0


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "netops.db")


def _incident(store):
    incident_id, _ = store.open_or_update_incident(
        ts=T0, rule="path_scan", severity="high", ip="203.0.113.5",
        detail="d", coalesce_window_s=300,
    )
    return incident_id


def _report(store, incident_id):
    return IncidentReport(
        incident_id=incident_id,
        rule="path_scan",
        severity="high",
        ip="203.0.113.5",
        detail="scanner",
        fired_at=T0,
    )


class ResolvingAgent:
    """Records an outcome, like a well-behaved investigator."""

    def __init__(self, store, outcome="resolve"):
        self.store = store
        self.outcome = outcome
        self.messages = []

    def investigate(self, message_text):
        self.messages.append(message_text)
        raw_id = message_text.split('"incident_id": ')[1].split("\n")[0]
        incident_id = int(raw_id.strip().rstrip(","))
        if self.outcome == "resolve":
            self.store.resolve_incident(
                incident_id, ts=time.time(), resolution="benign", actor="agent"
            )
        elif self.outcome == "escalate":
            self.store.escalate_incident(
                incident_id, ts=time.time(), reason="needs human", actor="agent"
            )
        return "Finding: done"


class SilentAgent:
    """Runs but records no outcome — the ambiguous case."""

    def investigate(self, message_text):
        return "I looked at it."


class ExplodingAgent:
    def investigate(self, message_text):
        raise RuntimeError("model endpoint on fire")


class HangingAgent:
    def investigate(self, message_text):
        time.sleep(5)
        return "too late"


def test_message_carries_the_full_report(store):
    incident_id = _incident(store)
    agent = ResolvingAgent(store)
    Dispatcher(store=store, agent=agent, timeout_s=5).dispatch(_report(store, incident_id))

    assert len(agent.messages) == 1
    message = agent.messages[0]
    assert "INCOMING INCIDENT REPORT" in message
    assert "203.0.113.5" in message
    assert "resolve_incident" in message  # instructions to record outcome


def test_resolved_outcome_ends_clean(store):
    incident_id = _incident(store)
    agent = ResolvingAgent(store, outcome="resolve")
    result = Dispatcher(store=store, agent=agent, timeout_s=5).dispatch(
        _report(store, incident_id)
    )
    assert result["status"] == "resolved"
    assert store.get_incident(incident_id)["status"] == STATUS_RESOLVED


def test_escalated_outcome_ends_clean(store):
    incident_id = _incident(store)
    agent = ResolvingAgent(store, outcome="escalate")
    result = Dispatcher(store=store, agent=agent, timeout_s=5).dispatch(
        _report(store, incident_id)
    )
    assert result["status"] == "escalated"
    assert store.get_incident(incident_id)["status"] == STATUS_ESCALATED


def test_silent_agent_requeues_incident(store):
    """An agent that records nothing must not close the incident."""
    incident_id = _incident(store)
    agent = SilentAgent()
    result = Dispatcher(store=store, agent=agent, timeout_s=5).dispatch(
        _report(store, incident_id)
    )
    assert result["status"] == "requeued"
    assert store.get_incident(incident_id)["status"] == STATUS_NEW


def test_exploding_agent_requeues_and_audits(store):
    incident_id = _incident(store)
    agent = ExplodingAgent()
    result = Dispatcher(store=store, agent=agent, timeout_s=5).dispatch(
        _report(store, incident_id)
    )
    assert result["status"] == "error"
    assert store.get_incident(incident_id)["status"] == STATUS_NEW
    tools = [a["tool"] for a in store.incident_actions(incident_id)]
    assert "requeue_incident" in tools


def test_hanging_agent_times_out_and_requeues(store):
    incident_id = _incident(store)
    agent = HangingAgent()
    result = Dispatcher(store=store, agent=agent, timeout_s=0.5).dispatch(
        _report(store, incident_id)
    )
    assert result["status"] == "timeout"
    assert store.get_incident(incident_id)["status"] == STATUS_NEW


def test_repeated_failures_end_in_needs_human(store):
    """Fail closed, but never spin: the retry budget must exhaust."""
    incident_id = _incident(store)
    agent = ExplodingAgent()
    dispatcher = Dispatcher(store=store, agent=agent, timeout_s=5)
    for _ in range(3):
        dispatcher.dispatch(_report(store, incident_id))
    assert store.get_incident(incident_id)["status"] == "needs_human"