"""Store tests: idempotent inserts, keep-all-events, snapshots, parse errors.

The store contract (MISSION.md): keep every event, only identical
redeliveries collapse, parse errors are recorded, nothing vanishes.
"""

import pytest

from netops_iot_alarmserver_agent.parser import AlarmEvent
from netops_iot_alarmserver_agent.store import (
    ALARM_ACTIVITY_KINDS,
    STATUS_INVESTIGATING,
    STATUS_NEEDS_HUMAN,
    STATUS_OPEN,
    STATUS_RESOLVED,
    Store,
)

# Probe epoch anchor (2026-12-18T12:00:00+08:00-ish), same as test_parser.
TS0 = 1797566400.0


def _event(ts: float = TS0, topic: str = "cameras/224/status/alarm/triggered/triggers",
           content_hash: str = "a" * 64, **overrides) -> AlarmEvent:
    base = dict(
        kind="alarm_triggers",
        camera_id="224",
        topic=topic,
        suffix=topic.split("/", 2)[2],  # cameras/{id}/<suffix>
        ts_recv=ts,
        content_hash=content_hash,
        raw_val="17",
        decoded={"flags": ["area1", "pir"], "unknown_bits": 0},
    )
    base.update(overrides)
    return AlarmEvent(**base)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "events.db")


class TestEventIdempotency:
    def test_same_topic_hash_bucket_inserts_once(self, store):
        first = store.insert_event(_event())
        second = store.insert_event(_event())
        assert first is not None
        assert second is None
        assert store.count_events() == 1

    def test_same_payload_different_bucket_inserts_again(self, store):
        store.insert_event(_event(ts=TS0))
        store.insert_event(_event(ts=TS0 + 5.0))  # different 2s bucket
        assert store.count_events() == 2

    def test_different_hash_same_topic_inserts(self, store):
        store.insert_event(_event(content_hash="a" * 64))
        store.insert_event(_event(content_hash="b" * 64))
        assert store.count_events() == 2

    def test_keep_all_distinct_events(self, store):
        for i in range(50):
            store.insert_event(_event(ts=TS0 + i * 3.0, content_hash=f"{i:064d}"))
        assert store.count_events() == 50


class TestQueries:
    def test_count_by_kind(self, store):
        store.insert_event(
            _event(kind="heartbeat", topic="cameras/224/mute/state/active",
                   content_hash="h" * 64)
        )
        store.insert_event(
            _event(kind="state", topic="cameras/224/status/smarthome/mqtt/snapinterval",
                   content_hash="s" * 64, ts=TS0 + 10.0)
        )
        store.insert_event(_event())
        assert store.count_by_kind() == {
            "alarm_triggers": 1,
            "heartbeat": 1,
            "state": 1,
        }

    def test_events_kind_filter(self, store):
        store.insert_event(_event(kind="heartbeat", topic="cameras/224/mute/state/active",
                                  content_hash="h" * 64))
        store.insert_event(_event())
        rows = store.events(kind="heartbeat")
        assert len(rows) == 1
        assert rows[0]["kind"] == "heartbeat"

    def test_events_since_filter(self, store):
        store.insert_event(_event(ts=TS0))
        store.insert_event(_event(ts=TS0 + 10.0, content_hash="b" * 64))
        rows = store.events(since=TS0 + 5.0)
        assert len(rows) == 1
        assert rows[0]["ts_recv"] == TS0 + 10.0

    def test_events_limit(self, store):
        for i in range(10):
            store.insert_event(_event(ts=TS0 + i * 3.0, content_hash=f"{i:064d}"))
        assert len(store.events(limit=4)) == 4


class TestSnapshots:
    def test_snapshot_row_roundtrip(self, store):
        row_id = store.insert_snapshot(
            ts=TS0, path="/data/snapshots/a.jpg", nbytes=1024, content_hash="c" * 64
        )
        assert row_id
        rows = store.snapshots()
        assert len(rows) == 1
        assert rows[0]["path"] == "/data/snapshots/a.jpg"
        assert rows[0]["bytes"] == 1024

    def test_snapshot_path_unique(self, store):
        store.insert_snapshot(ts=TS0, path="/data/snapshots/a.jpg", nbytes=1,
                              content_hash="c1")
        # Same path re-inserted (e.g. replay) is a no-op, not an error.
        assert store.insert_snapshot(ts=TS0 + 9.0, path="/data/snapshots/a.jpg",
                                     nbytes=1, content_hash="c2") == 0


class TestParseErrors:
    def test_parse_error_recorded(self, store):
        store.insert_parse_error(ts_recv=TS0, topic="cameras/224/status/x",
                                 payload="{bad json")
        assert store.parse_error_count() == 1
        rows = store.parse_errors()
        assert rows[0]["topic"] == "cameras/224/status/x"
        assert rows[0]["payload"] == "{bad json"

    def test_payload_truncated_at_max_chars(self, store):
        store.insert_parse_error(ts_recv=TS0, topic="t", payload="x" * 10_000,
                                 max_chars=100)
        rows = store.parse_errors()
        assert len(rows[0]["payload"]) == 100


class TestIncidentLifecycle:
    def _create(self, store, **overrides):
        base = dict(rule="motion_burst", camera_id="224", severity="medium",
                    detail="3 triggers in 120s", ts=TS0)
        base.update(overrides)
        return store.create_incident(**base)

    def test_create_opens_with_match_count_one(self, store):
        incident_id = self._create(store)
        row = store.get_incident(incident_id)
        assert row["status"] == STATUS_OPEN
        assert row["match_count"] == 1
        assert row["dispatch_count"] == 0
        assert row["created_ts"] == TS0

    def test_find_respects_statuses_and_window(self, store):
        incident_id = self._create(store)
        found = store.find_incident("motion_burst", "224",
                                    statuses=(STATUS_OPEN,), since_ts=TS0 - 10)
        assert found is not None and found["id"] == incident_id
        # Wrong window: too old to match.
        assert store.find_incident("motion_burst", "224",
                                   statuses=(STATUS_OPEN,), since_ts=TS0 + 10) is None
        # Wrong status: resolved incidents are found only when requested.
        store.set_incident_status(incident_id, STATUS_RESOLVED, ts=TS0 + 1)
        assert store.find_incident("motion_burst", "224",
                                   statuses=(STATUS_OPEN,), since_ts=TS0 - 10) is None
        assert store.find_incident("motion_burst", "224",
                                   statuses=(STATUS_RESOLVED,), since_ts=TS0 - 10) is not None

    def test_absorb_increments_and_refreshes_window(self, store):
        incident_id = self._create(store)
        store.absorb_incident(incident_id, ts=TS0 + 20, detail="still firing")
        row = store.get_incident(incident_id)
        assert row["match_count"] == 2
        assert row["updated_ts"] == TS0 + 20
        assert row["detail"] == "still firing"
        assert row["status"] == STATUS_OPEN  # absorption never changes status

    def test_set_resolved_records_resolved_ts(self, store):
        incident_id = self._create(store)
        store.set_incident_status(incident_id, STATUS_RESOLVED, ts=TS0 + 30,
                                  resolution="false alarm")
        row = store.get_incident(incident_id)
        assert row["status"] == STATUS_RESOLVED
        assert row["resolved_ts"] == TS0 + 30
        assert row["resolution"] == "false alarm"

    def test_set_needs_human_keeps_history(self, store):
        incident_id = self._create(store)
        store.set_incident_status(incident_id, STATUS_INVESTIGATING, ts=TS0 + 1)
        store.set_incident_status(incident_id, STATUS_NEEDS_HUMAN, ts=TS0 + 2,
                                  resolution="budget exhausted")
        row = store.get_incident(incident_id)
        assert row["status"] == STATUS_NEEDS_HUMAN
        assert row["resolved_ts"] is None  # only resolution stamps it

    def test_record_dispatch_counts_attempts(self, store):
        incident_id = self._create(store)
        assert store.record_dispatch(incident_id=incident_id, ts=TS0 + 1,
                                     attempt=1, outcome="timeout") == 1
        assert store.record_dispatch(incident_id=incident_id, ts=TS0 + 2,
                                     attempt=2, outcome="ok", detail="{}") == 2
        rows = store.dispatches_for(incident_id)
        assert [r["outcome"] for r in rows] == ["timeout", "ok"]
        assert store.get_incident(incident_id)["dispatch_count"] == 2

    def test_list_incidents_filters_by_status(self, store):
        a = self._create(store)
        b = self._create(store, rule="person_flag", severity="high")
        store.set_incident_status(b, STATUS_RESOLVED, ts=TS0 + 1)
        assert {r["id"] for r in store.list_incidents()} == {a, b}
        assert [r["id"] for r in store.list_incidents(status=STATUS_OPEN)] == [a]


class TestRuleReads:
    def test_last_activity_ts_filters_kinds_and_camera(self, store):
        store.insert_event(_event(ts=TS0))  # alarm_triggers, camera 224
        store.insert_event(_event(ts=TS0 + 5, kind="heartbeat",
                                  topic="cameras/224/mute/state/active",
                                  content_hash="h" * 64))
        store.insert_event(_event(ts=TS0 + 9, camera_id="999",
                                  topic="cameras/999/status/x",
                                  content_hash="z" * 64))
        # Unfiltered: newest alarm activity across all cameras.
        assert store.last_activity_ts(ALARM_ACTIVITY_KINDS) == TS0 + 9
        # Per camera: heartbeat is not alarm activity; 999 is its own camera.
        assert store.last_activity_ts(ALARM_ACTIVITY_KINDS, camera_id="224") == TS0
        assert store.last_activity_ts(ALARM_ACTIVITY_KINDS, camera_id="999") == TS0 + 9
        assert store.last_activity_ts(("heartbeat",)) == TS0 + 5

    def test_last_activity_ts_empty_store_is_none(self, store):
        assert store.last_activity_ts(ALARM_ACTIVITY_KINDS) is None

    def test_last_snapshot_ts(self, store):
        assert store.last_snapshot_ts() is None
        store.insert_snapshot(ts=TS0, path="/s/a.jpg", nbytes=1, content_hash="c")
        store.insert_snapshot(ts=TS0 + 10, path="/s/b.jpg", nbytes=1, content_hash="d")
        assert store.last_snapshot_ts() == TS0 + 10

    def test_snapshots_since_camera_scoping(self, store):
        """Camera-scoped collection is exact: target camera's rows only,
        legacy NULL-camera rows excluded — a neighbour burst must never
        collect the alarming camera's frames."""
        store.insert_snapshot(
            ts=TS0, path="/s/a.jpg", nbytes=1, content_hash="a", camera_id="224")
        store.insert_snapshot(
            ts=TS0 + 1, path="/s/b.jpg", nbytes=1, content_hash="b", camera_id="155")
        store.insert_snapshot(
            ts=TS0 + 2, path="/s/c.jpg", nbytes=1, content_hash="c")  # legacy NULL
        unscoped = [r["path"] for r in store.snapshots_since(TS0)]
        assert unscoped == ["/s/a.jpg", "/s/b.jpg", "/s/c.jpg"]
        scoped = [r["path"] for r in store.snapshots_since(TS0, camera_id="155")]
        assert scoped == ["/s/b.jpg"]
        assert store.snapshots_since(TS0 + 100, camera_id="224") == []

    def test_migration_adds_camera_id_to_pre_existing_snapshots(self, tmp_path):
        """Old evidence DBs (snapshots without camera_id) survive the
        upgrade: the ALTER runs, existing rows stay queryable, and their
        camera_id is NULL rather than fabricated."""
        import sqlite3

        db = tmp_path / "legacy.db"
        conn = sqlite3.connect(db)
        conn.execute(
            "CREATE TABLE snapshots ("
            " id INTEGER PRIMARY KEY, ts REAL NOT NULL,"
            " path TEXT NOT NULL UNIQUE, bytes INTEGER NOT NULL,"
            " content_hash TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO snapshots (ts, path, bytes, content_hash)"
            " VALUES (?, ?, ?, ?)",
            (TS0, "/s/old.jpg", 1, "old"),
        )
        conn.commit()
        conn.close()

        store = Store(db)
        rows = store.snapshots_since(0)
        assert [r["path"] for r in rows] == ["/s/old.jpg"]
        assert rows[0]["camera_id"] is None
        # New writes carry attribution alongside the legacy rows.
        store.insert_snapshot(
            ts=TS0 + 1, path="/s/new.jpg", nbytes=1, content_hash="new",
            camera_id="224")
        assert [r["path"] for r in store.snapshots_since(0, camera_id="224")] == [
            "/s/new.jpg"
        ]

    def test_latest_state_payload_parses_json(self, store):
        store.insert_event(_event(
            kind="state", ts=TS0,
            topic="cameras/224/status/smarthome/mqtt/snapinterval",
            content_hash="s" * 64, payload={"val": "10"},
        ))
        store.insert_event(_event(
            kind="state", ts=TS0 + 1,
            topic="cameras/224/status/smarthome/mqtt/snapinterval",
            content_hash="s2" * 64, payload={"val": "7"},
        ))
        assert store.latest_state_payload(
            "status/smarthome/mqtt/snapinterval") == {"val": "7"}

    def test_latest_state_payload_missing_or_bad(self, store):
        assert store.latest_state_payload("nope") is None
        store.insert_event(_event(kind="state", topic="cameras/224/status/x",
                                  content_hash="b" * 64))  # payload=None
        assert store.latest_state_payload("status/x") is None

    def test_events_kinds_and_camera_filters(self, store):
        store.insert_event(_event(ts=TS0))
        store.insert_event(_event(ts=TS0 + 1, kind="snapshot",
                                  topic="cameras/224/status/connection",
                                  content_hash="h" * 64))
        store.insert_event(_event(ts=TS0 + 2, camera_id="999",
                                  topic="cameras/999/status/x",
                                  content_hash="z" * 64))
        rows = store.events(kinds=("alarm_triggers", "snapshot"))
        assert len(rows) == 3  # two cameras' triggers + one snapshot
        rows = store.events(kinds=("alarm_triggers",), camera_id="224")
        assert len(rows) == 1
        assert rows[0]["ts_recv"] == TS0
        rows = store.events(kinds=("alarm_triggers",), camera_id="999")
        assert len(rows) == 1  # the camera-999 trigger event
        assert rows[0]["topic"] == "cameras/999/status/x"