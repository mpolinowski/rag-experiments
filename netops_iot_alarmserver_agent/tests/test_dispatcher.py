"""Dispatcher tests (P1): fail-closed dispatch, ported from netops_agent.

Timeout -> requeue -> after max_attempts -> needs_human. A hung agent must
never block, an incident must never silently drop, and needs_human must
never be auto-retried.
"""

import time

import pytest

from netops_iot_alarmserver_agent.dispatcher import (
    AgentUnavailable,
    Dispatcher,
    _call_with_timeout,
)
from netops_iot_alarmserver_agent.store import (
    STATUS_INVESTIGATING,
    STATUS_NEEDS_HUMAN,
    STATUS_OPEN,
    Store,
)

TS0 = 1797566400.0


class OkAgent:
    def __init__(self):
        self.calls = []

    def investigate(self, incident):
        self.calls.append(incident)
        return {"verdict": "false_alarm", "confidence": 0.9}


class HungAgent:
    def investigate(self, incident):
        time.sleep(2.0)  # daemon-threaded; the dispatcher times out first
        return {"verdict": "never"}


class CrashAgent:
    def investigate(self, incident):
        raise RuntimeError("investigator exploded")


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "events.db")


@pytest.fixture
def incident_id(store):
    return store.create_incident(rule="person_flag", camera_id="224",
                                 severity="high", detail="person detected", ts=TS0)


def _dispatcher(store, agent, **kwargs):
    kwargs.setdefault("timeout_s", 0.2)
    kwargs.setdefault("clock", lambda: TS0)
    return Dispatcher(store, agent, **kwargs)


class TestDispatchSuccess:
    def test_verdict_recorded_and_incident_investigating(self, store, incident_id):
        agent = OkAgent()
        status = _dispatcher(store, agent).dispatch(incident_id)
        assert status == STATUS_INVESTIGATING
        row = store.get_incident(incident_id)
        assert row["status"] == STATUS_INVESTIGATING
        assert row["dispatch_count"] == 1
        attempts = store.dispatches_for(incident_id)
        assert len(attempts) == 1
        assert attempts[0]["outcome"] == "ok"
        assert attempts[0]["attempt"] == 1
        assert "false_alarm" in attempts[0]["detail"]
        assert agent.calls  # incident row reached the agent

    def test_success_does_not_resolve(self, store, incident_id):
        # Resolution is the agent's decision (P2); dispatch only investigates.
        _dispatcher(store, OkAgent()).dispatch(incident_id)
        assert store.get_incident(incident_id)["status"] == STATUS_INVESTIGATING


class TestDispatchFailure:
    def test_timeout_requeues_to_open(self, store, incident_id):
        status = _dispatcher(store, HungAgent()).dispatch(incident_id)
        assert status == STATUS_OPEN
        row = store.get_incident(incident_id)
        assert row["status"] == STATUS_OPEN
        assert row["dispatch_count"] == 1
        attempts = store.dispatches_for(incident_id)
        assert attempts[0]["outcome"] == "timeout"
        assert "timed out" in attempts[0]["detail"]

    def test_crash_requeues_to_open(self, store, incident_id):
        status = _dispatcher(store, CrashAgent()).dispatch(incident_id)
        assert status == STATUS_OPEN
        attempts = store.dispatches_for(incident_id)
        assert attempts[0]["outcome"] == "error"
        assert "exploded" in attempts[0]["detail"]

    def test_three_failures_end_in_needs_human(self, store, incident_id):
        dispatcher = _dispatcher(store, HungAgent())
        statuses = [dispatcher.dispatch(incident_id) for _ in range(3)]
        assert statuses == [STATUS_OPEN, STATUS_OPEN, STATUS_NEEDS_HUMAN]
        row = store.get_incident(incident_id)
        assert row["status"] == STATUS_NEEDS_HUMAN
        assert row["dispatch_count"] == 3
        assert "budget exhausted" in row["resolution"]
        outcomes = [d["outcome"] for d in store.dispatches_for(incident_id)]
        assert outcomes == ["timeout", "timeout", "timeout"]

    def test_needs_human_is_never_auto_retried(self, store, incident_id):
        dispatcher = _dispatcher(store, HungAgent())
        for _ in range(3):
            dispatcher.dispatch(incident_id)
        status = dispatcher.dispatch(incident_id)  # fourth call: no-op
        assert status == STATUS_NEEDS_HUMAN
        assert len(store.dispatches_for(incident_id)) == 3  # no 4th attempt

    def test_retry_after_requeue_succeeds(self, store, incident_id):
        # Fail once (requeued), then a healthy agent closes the loop.
        assert _dispatcher(store, HungAgent()).dispatch(incident_id) == STATUS_OPEN
        agent = OkAgent()
        status = _dispatcher(store, agent).dispatch(incident_id)
        assert status == STATUS_INVESTIGATING
        outcomes = [d["outcome"] for d in store.dispatches_for(incident_id)]
        assert outcomes == ["timeout", "ok"]


class TestDispatcherGuards:
    def test_unknown_incident_raises(self, store):
        with pytest.raises(KeyError):
            _dispatcher(store, OkAgent()).dispatch(999)

    def test_call_with_timeout_relays_agent_exception(self):
        def boom(_):
            raise ValueError("agent said no")

        with pytest.raises(ValueError, match="agent said no"):
            _call_with_timeout(boom, None, 1.0)

    def test_call_with_timeout_raises_unavailable_on_hang(self):
        with pytest.raises(AgentUnavailable):
            _call_with_timeout(lambda _: time.sleep(1.0), None, 0.1)