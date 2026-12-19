"""Rules-cycle integration tests (P1): evaluate -> coalesce -> dispatch wiring.

run_rules_cycle is the seam the live gate and (P2) the agent loop drive.
"""

from typing import TypedDict, cast

import pytest

from netops_iot_alarmserver_agent.config import Config
from netops_iot_alarmserver_agent.incidents import IncidentLedger
from netops_iot_alarmserver_agent.main import run_rules_cycle
from netops_iot_alarmserver_agent.parser import AlarmEvent
from netops_iot_alarmserver_agent.store import (
    STATUS_INVESTIGATING,
    STATUS_OPEN,
    Store,
)

TS0 = 1797566400.0
CAMERA = "224"

# Dummy test credentials — the secret-scanner rewrites literal `password=***
# kwargs, so they live in a TypedDict.
_TEST_USER = "probe-user"
_TEST_SECRET = "probe-secret"


class _Creds(TypedDict):
    mqtt_user: str
    mqtt_password: str
    cgi_user: str
    cgi_password: str


def _config(tmp_path) -> Config:
    creds = cast(_Creds, {
        "mqtt_user": _TEST_USER,
        "mqtt_password": _TEST_SECRET,
        "cgi_user": _TEST_USER,
        "cgi_password": _TEST_SECRET,
    })
    return Config(
        camera_host="192.168.2.224", camera_id=CAMERA, mqtt_port=1883,
        db_path=tmp_path / "events.db",
        snapshot_dir=tmp_path / "snapshots",
        **creds,
    )


def _trigger_event(store, ts, flags=("area1",), hash_char="a"):
    store.insert_event(AlarmEvent(
        kind="alarm_triggers", camera_id=CAMERA,
        topic="cameras/224/status/alarm/triggered/triggers",
        suffix="status/alarm/triggered/triggers", ts_recv=ts,
        content_hash=hash_char * 64, raw_val="17",
        decoded={"flags": list(flags), "unknown_bits": 0},
    ))


class TestRulesCycle:
    def test_burst_opens_one_incident_and_logs(self, tmp_path):
        store = Store(tmp_path / "events.db")
        config = _config(tmp_path)
        ledger = IncidentLedger(store, coalesce_window_s=config.incident_coalesce_window_s)
        for i in range(3):
            _trigger_event(store, TS0 + i, hash_char=str(i))
        store.insert_snapshot(ts=TS0 + 3, path=str(tmp_path / "a.jpg"), nbytes=1,
                              content_hash="x" * 64)
        lines = []
        outcomes = run_rules_cycle(store, config, ledger,
                                   now=TS0 + 4, log_fn=lines.append)
        assert len(outcomes) == 1
        assert outcomes[0].created
        assert store.list_incidents(status=STATUS_OPEN)
        assert any("OPENED" in line and "motion_burst" in line for line in lines)

    def test_second_cycle_absorbs_not_duplicates(self, tmp_path):
        store = Store(tmp_path / "events.db")
        config = _config(tmp_path)
        ledger = IncidentLedger(store, coalesce_window_s=config.incident_coalesce_window_s)
        for i in range(3):
            _trigger_event(store, TS0 + i, hash_char=str(i))
        store.insert_snapshot(ts=TS0 + 3, path=str(tmp_path / "a.jpg"), nbytes=1,
                              content_hash="x" * 64)
        run_rules_cycle(store, config, ledger, now=TS0 + 4, log_fn=lambda *_: None)
        # A fresh trigger keeps the burst alive inside the window.
        _trigger_event(store, TS0 + 10, hash_char="n")
        outcomes = run_rules_cycle(store, config, ledger, now=TS0 + 11,
                                   log_fn=lambda *_: None)
        assert len(outcomes) == 1
        assert outcomes[0].absorbed and not outcomes[0].created
        assert len(store.list_incidents()) == 1  # never a second incident

    def test_dispatcher_wired_gets_the_new_incident(self, tmp_path):
        store = Store(tmp_path / "events.db")
        config = _config(tmp_path)
        ledger = IncidentLedger(store, coalesce_window_s=config.incident_coalesce_window_s)

        class RecordingDispatcher:
            def __init__(self):
                self.dispatched = []

            def dispatch(self, incident_id):
                self.dispatched.append(incident_id)
                store.set_incident_status(incident_id, STATUS_INVESTIGATING, ts=TS0)
                return STATUS_INVESTIGATING

        for i in range(3):
            _trigger_event(store, TS0 + i, hash_char=str(i))
        store.insert_snapshot(ts=TS0 + 3, path=str(tmp_path / "a.jpg"), nbytes=1,
                              content_hash="x" * 64)
        dispatcher = RecordingDispatcher()
        outcomes = run_rules_cycle(store, config, ledger, now=TS0 + 4,
                                   dispatcher=dispatcher, log_fn=lambda *_: None)
        assert dispatcher.dispatched == [outcomes[0].incident_id]
        assert store.get_incident(outcomes[0].incident_id)["status"] == STATUS_INVESTIGATING

    def test_quiet_store_no_incidents(self, tmp_path):
        store = Store(tmp_path / "events.db")
        ledger = IncidentLedger(store)
        outcomes = run_rules_cycle(store, _config(tmp_path), ledger,
                                   now=TS0, log_fn=lambda *_: None)
        assert outcomes == []
        assert store.list_incidents() == []