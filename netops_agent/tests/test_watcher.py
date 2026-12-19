"""Watcher tests: one poll cycle against a fake log source, no Docker."""

import json
from datetime import datetime, timezone

import pytest

from netops_agent.capture import FakeLogSource
from netops_agent.config import Config
from netops_agent.store import STATUS_DISPATCHED, Store
from netops_agent.watcher import Watcher

BASE = 1797566400.0  # 2026-12-18T04:00:00Z, verified against stdlib


def _nginx_line(ip, path, *, status=404, ts=BASE):
    iso = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    return json.dumps({
        "time": iso,
        "remote_addr": ip,
        "method": "GET",
        "path": path,
        "status": status,
        "bytes": 100,
        "user_agent": "python-requests/2.0",
    })


def _cfg(tmp_path):
    return Config(
        db_path=tmp_path / "netops.db",
        coalesce_window_s=300.0,
    )


class RecordingDispatcher:
    """Fake agent: records reports, records nothing in the store."""

    def __init__(self):
        self.reports = []

    def dispatch(self, report):
        self.reports.append(report)
        return {"status": "resolved", "detail": "fake"}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "netops.db")


def test_scanner_batch_triggers_path_scan_and_one_dispatch(store):
    lines = [
        _nginx_line("203.0.113.5", f"/probe{i}", ts=BASE + i * 0.2)
        for i in range(16)
    ]
    source = FakeLogSource([lines])
    dispatcher = RecordingDispatcher()
    watcher = Watcher(
        store=store, source=source, dispatcher=dispatcher, cfg=_cfg(store.path.parent)
    )

    stats = watcher.run_once(now=BASE + 60)

    assert stats.events_stored == 16
    assert stats.alerts_fired >= 1
    assert stats.incidents_new == 1
    assert stats.dispatched == 1
    assert len(dispatcher.reports) == 1

    report = dispatcher.reports[0]
    assert report.ip == "203.0.113.5"
    assert report.rule.value == "path_scan"
    assert report.severity.value == "high"
    assert len(report.evidence) <= 8  # bounded samples
    assert report.prior_history_note  # prepared context string

    incident = store.get_incident(report.incident_id)
    assert incident["status"] == "new"  # fake dispatcher never marks dispatched


def test_quiet_traffic_is_stored_but_never_wakes(store):
    lines = [
        _nginx_line("198.51.100.1", "/index.html", status=200, ts=BASE + i)
        for i in range(5)
    ]
    source = FakeLogSource([lines])
    dispatcher = RecordingDispatcher()
    watcher = Watcher(
        store=store, source=source, dispatcher=dispatcher, cfg=_cfg(store.path.parent)
    )

    stats = watcher.run_once(now=BASE + 60)

    assert stats.events_stored == 5  # stored...
    assert stats.dispatched == 0      # ...but no wake
    assert store.count_events() == 5


def test_unparseable_lines_counted_not_fatal(store):
    lines = ["not json at all", "{broken", _nginx_line("1.1.1.1", "/", ts=BASE)]
    source = FakeLogSource([lines])
    dispatcher = RecordingDispatcher()
    watcher = Watcher(
        store=store, source=source, dispatcher=dispatcher, cfg=_cfg(store.path.parent)
    )

    stats = watcher.run_once(now=BASE + 60)

    assert stats.parse_errors == 2
    assert stats.events_stored == 1


def test_duplicate_lines_from_overlap_are_deduped(store):
    lines = [_nginx_line("1.1.1.1", f"/p{i}", ts=BASE + i) for i in range(3)]
    # second batch repeats the same lines, as a 1s overlap would
    source = FakeLogSource([lines, lines, []])
    dispatcher = RecordingDispatcher()
    watcher = Watcher(
        store=store, source=source, dispatcher=dispatcher, cfg=_cfg(store.path.parent)
    )

    watcher.run_once(now=BASE + 60)
    watcher.run_once(now=BASE + 61)
    watcher.run_once(now=BASE + 62)

    assert store.count_events() == 3  # no duplicates from the overlap


def test_dispatched_incident_absorbs_rematch_without_rewake(store):
    """Second poll with more scanner traffic must not wake the agent twice."""
    lines1 = [
        _nginx_line("203.0.113.5", f"/probe{i}", ts=BASE + i * 0.2)
        for i in range(16)
    ]
    lines2 = [
        _nginx_line("203.0.113.5", f"/probe{i}", ts=BASE + 30 + i * 0.2)
        for i in range(16, 32)
    ]
    source = FakeLogSource([lines1, lines2])
    dispatcher = RecordingDispatcher()
    watcher = Watcher(
        store=store, source=source, dispatcher=dispatcher, cfg=_cfg(store.path.parent)
    )

    watcher.run_once(now=BASE + 60)
    # simulate the real dispatcher marking the incident dispatched
    incident = store.list_incidents()[0]
    store.mark_dispatched(incident["id"], ts=BASE + 61, report_json="{}")
    watcher.run_once(now=BASE + 90)

    assert len(dispatcher.reports) == 1  # absorbed, not re-dispatched
    assert watcher.stats.incidents_absorbed >= 1


def test_resolved_incident_suppresses_repeated_wakes(store):
    """One burst investigated once must not wake the agent every poll."""
    lines1 = [
        _nginx_line("203.0.113.5", f"/probe{i}", ts=BASE + i * 0.2)
        for i in range(16)
    ]
    lines2 = [
        _nginx_line("203.0.113.5", f"/probe{i}", ts=BASE + 30 + i * 0.2)
        for i in range(16, 32)
    ]
    lines3 = [
        _nginx_line("203.0.113.5", f"/probe{i}", ts=BASE + 60 + i * 0.2)
        for i in range(32, 48)
    ]
    source = FakeLogSource([lines1, lines2, lines3])
    dispatcher = RecordingDispatcher()
    watcher = Watcher(
        store=store, source=source, dispatcher=dispatcher, cfg=_cfg(store.path.parent)
    )

    watcher.run_once(now=BASE + 60)
    # the agent closed the incident as benign
    incident = store.list_incidents()[0]
    store.resolve_incident(
        incident["id"], ts=BASE + 61, resolution="benign", actor="agent"
    )
    watcher.run_once(now=BASE + 90)
    watcher.run_once(now=BASE + 120)

    # three hot polls, ONE dispatch — suppression after resolution works
    assert len(dispatcher.reports) == 1
    assert watcher.stats.incidents_absorbed >= 2


def test_log_source_failure_keeps_watcher_alive(store):
    class BrokenSource:
        def lines_since(self, token):
            raise RuntimeError("container not found")

    dispatcher = RecordingDispatcher()
    watcher = Watcher(
        store=store, source=BrokenSource(), dispatcher=dispatcher,
        cfg=_cfg(store.path.parent),
    )

    stats = watcher.run_once(now=BASE + 60)  # must not raise

    assert stats.lines_read == 0
    assert store.count_events() == 0