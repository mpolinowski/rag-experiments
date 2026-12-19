"""Rule tests (P1): pure functions over store windows + evaluate_rules.

The rules are code, not model output: deterministic thresholds, explicit
boundaries. Audio-only triggers count toward motion_burst but never open
person_flag; camera_dark treats silence as evidence but never-_seen as
unknown.
"""

import pytest

from netops_iot_alarmserver_agent.config import Config
from netops_iot_alarmserver_agent.parser import AlarmEvent
from netops_iot_alarmserver_agent.rules import (
    RuleEvent,
    camera_dark,
    evaluate_rules,
    motion_burst,
    person_flag,
    resolve_snap_interval,
)
from netops_iot_alarmserver_agent.store import Store

TS0 = 1797566400.0
CAMERA = "224"


def _trigger(ts: float, flags: tuple[str, ...]) -> RuleEvent:
    return RuleEvent(ts=ts, kind="alarm_triggers", suffix="status/alarm/triggered/triggers",
                     raw="", flags=flags)


def _object(ts: float, flags: tuple[str, ...]) -> RuleEvent:
    return RuleEvent(ts=ts, kind="alarm_object_state", suffix="status/alarm/triggered/object",
                     raw="", flags=flags)


def _config(tmp_path, **overrides) -> Config:
    base = dict(
        camera_host="192.168.2.224",
        camera_id=CAMERA,
        mqtt_port=1883,
        mqtt_user="u",
        mqtt_password="***",
        cgi_user="u",
        cgi_password="***",
        db_path=tmp_path / "events.db",
        snapshot_dir=tmp_path / "snapshots",
    )
    base.update(overrides)
    return Config(**base)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "events.db")


def _stored_event(store, ts, kind, flags, raw="17", hash_char="a"):
    topic = f"cameras/{CAMERA}/status/x/{kind}"
    event = AlarmEvent(
        kind=kind,
        camera_id=CAMERA,
        topic=topic,
        suffix=topic.split(f"cameras/{CAMERA}/", 1)[1],
        ts_recv=ts,
        content_hash=hash_char * 64,
        raw_val=raw,
        decoded={"flags": list(flags), "unknown_bits": 0},
    )
    store.insert_event(event)


class TestMotionBurst:
    def test_fires_at_threshold_within_window(self):
        events = [_trigger(TS0 + i, ("area1",)) for i in range(3)]
        alert = motion_burst(CAMERA, events, now=TS0 + 2, threshold=3, window_s=120)
        assert alert is not None
        assert alert.rule == "motion_burst"
        assert alert.severity == "medium"
        assert "3 trigger events" in alert.detail

    def test_below_threshold_does_not_fire(self):
        events = [_trigger(TS0 + i, ("area1",)) for i in range(2)]
        assert motion_burst(CAMERA, events, now=TS0 + 2, threshold=3, window_s=120) is None

    def test_events_outside_window_do_not_count(self):
        events = [_trigger(TS0 - 200, ("area1",)), _trigger(TS0, ("area1",))]
        assert motion_burst(CAMERA, events, now=TS0 + 1, threshold=2, window_s=120) is None

    def test_audio_only_triggers_count(self):
        # triggers=64 (audio), object=0: motion-adjacent, counts here.
        events = [_trigger(TS0 + i, ("audio",)) for i in range(3)]
        assert motion_burst(CAMERA, events, now=TS0 + 2, threshold=3, window_s=120) is not None

    def test_idle_triggers_zero_do_not_count(self):
        # Retained resync replays val "0" -> decoded flags empty.
        events = [_trigger(TS0 + i, ()) for i in range(5)]
        assert motion_burst(CAMERA, events, now=TS0 + 2, threshold=3, window_s=120) is None

    def test_event_exactly_at_window_cutoff_is_excluded(self):
        events = [_trigger(TS0 - 120, ("area1",)), _trigger(TS0, ("area1",)),
                  _trigger(TS0 + 1, ("area1",))]
        # now=TS0+1, window=120 -> cutoff=TS0-119; first event is outside.
        assert motion_burst(CAMERA, events, now=TS0 + 1, threshold=2, window_s=120) is not None
        assert motion_burst(CAMERA, events, now=TS0 + 1, threshold=3, window_s=120) is None


class TestPersonFlag:
    def test_area_plus_person_fires(self):
        events = [_trigger(TS0, ("area1",)), _object(TS0 + 0.4, ("person",))]
        alert = person_flag(CAMERA, events, now=TS0 + 1, correlation_window_s=10)
        assert alert is not None
        assert alert.rule == "person_flag"
        assert alert.severity == "high"

    def test_pir_plus_person_fires(self):
        events = [_trigger(TS0, ("pir",)), _object(TS0, ("person",))]
        assert person_flag(CAMERA, events, now=TS0, correlation_window_s=10) is not None

    def test_area_plus_vehicle_does_not_fire(self):
        events = [_trigger(TS0, ("area1",)), _object(TS0, ("vehicle",))]
        assert person_flag(CAMERA, events, now=TS0, correlation_window_s=10) is None

    def test_audio_plus_person_does_not_fire(self):
        # Audio is not an area/PIR trigger: no person_flag, by design.
        events = [_trigger(TS0, ("audio",)), _object(TS0, ("person",))]
        assert person_flag(CAMERA, events, now=TS0, correlation_window_s=10) is None

    def test_manual_plus_person_does_not_fire(self):
        events = [_trigger(TS0, ("manual",)), _object(TS0, ("person",))]
        assert person_flag(CAMERA, events, now=TS0, correlation_window_s=10) is None

    def test_person_outside_correlation_window_does_not_fire(self):
        events = [_trigger(TS0, ("area1",)), _object(TS0 + 11, ("person",))]
        assert person_flag(CAMERA, events, now=TS0 + 12, correlation_window_s=10) is None

    def test_person_at_window_boundary_fires(self):
        events = [_trigger(TS0, ("area1",)), _object(TS0 + 10, ("person",))]
        assert person_flag(CAMERA, events, now=TS0 + 10, correlation_window_s=10) is not None

    def test_object_before_trigger_within_window_fires(self):
        # Topics can arrive in either order within an alarm cycle.
        events = [_trigger(TS0 + 1, ("area1",)), _object(TS0, ("person",))]
        assert person_flag(CAMERA, events, now=TS0 + 1, correlation_window_s=10) is not None


class TestCameraDark:
    def test_no_life_signal_fires(self):
        alert = camera_dark(CAMERA, now=TS0, last_snapshot_ts=TS0 - 100,
                            last_alarm_ts=TS0 - 200, snap_interval_s=10)
        assert alert is not None
        assert alert.rule == "camera_dark"
        assert alert.severity == "high"

    def test_fresh_snapshots_keep_camera_alive(self):
        assert camera_dark(CAMERA, now=TS0, last_snapshot_ts=TS0 - 5,
                           last_alarm_ts=None, snap_interval_s=10) is None

    def test_fresh_alarm_keeps_camera_alive(self):
        assert camera_dark(CAMERA, now=TS0, last_snapshot_ts=TS0 - 100,
                           last_alarm_ts=TS0 - 3, snap_interval_s=10) is None

    def test_exactly_three_intervals_is_not_dark(self):
        # Fires only when strictly older than 3x snapinterval.
        assert camera_dark(CAMERA, now=TS0, last_snapshot_ts=TS0 - 30,
                           last_alarm_ts=None, snap_interval_s=10) is None

    def test_just_over_three_intervals_is_dark(self):
        assert camera_dark(CAMERA, now=TS0, last_snapshot_ts=TS0 - 31,
                           last_alarm_ts=None, snap_interval_s=10) is not None

    def test_never_seen_is_unknown_not_dark(self):
        assert camera_dark(CAMERA, now=TS0, last_snapshot_ts=None,
                           last_alarm_ts=None, snap_interval_s=10) is None

    def test_recent_lwt_fires_immediately(self):
        alert = camera_dark(CAMERA, now=TS0, last_snapshot_ts=TS0 - 1,
                            last_alarm_ts=None, snap_interval_s=10,
                            last_lwt_ts=TS0 - 5)
        assert alert is not None
        assert "LWT" in alert.detail

    def test_stale_lwt_with_fresh_snapshots_does_not_fire(self):
        assert camera_dark(CAMERA, now=TS0, last_snapshot_ts=TS0 - 2,
                           last_alarm_ts=None, snap_interval_s=10,
                           last_lwt_ts=TS0 - 200) is None


class TestResolveSnapInterval:
    def test_retained_topic_wins(self, store):
        _stored_event(store, TS0, "state", (), raw="10", hash_char="s")
        # latest_state_payload reads the payload column, not raw_val:
        store.insert_event(AlarmEvent(
            kind="state", camera_id=CAMERA,
            topic="cameras/224/status/smarthome/mqtt/snapinterval",
            suffix="status/smarthome/mqtt/snapinterval", ts_recv=TS0,
            content_hash="s" * 64, raw_val="10", payload={"val": "7"},
        ))
        assert resolve_snap_interval(store, _config(store.db_path.parent)) == 7.0

    def test_config_fallback_when_topic_missing(self, store):
        assert resolve_snap_interval(store, _config(store.db_path.parent)) == 10.0

    def test_config_fallback_when_payload_is_garbage(self, store):
        store.insert_event(AlarmEvent(
            kind="state", camera_id=CAMERA,
            topic="cameras/224/status/smarthome/mqtt/snapinterval",
            suffix="status/smarthome/mqtt/snapinterval", ts_recv=TS0,
            content_hash="s" * 64, payload={"val": "not-a-number"},
        ))
        assert resolve_snap_interval(store, _config(store.db_path.parent)) == 10.0


class TestEvaluateRules:
    def test_burst_only(self, tmp_path, store):
        config = _config(tmp_path)
        for i in range(3):
            _stored_event(store, TS0 + i, "alarm_triggers", ("area1",), hash_char=f"{i}")
        store.insert_snapshot(ts=TS0, path=str(tmp_path / "a.jpg"), nbytes=1,
                              content_hash="x" * 64)
        # now must be at/after the newest event, or it is "in the future".
        alerts = evaluate_rules(store, config, now=TS0 + 3)
        assert [a.rule for a in alerts] == ["motion_burst"]

    def test_person_pair_fires_person_flag(self, tmp_path, store):
        config = _config(tmp_path)
        _stored_event(store, TS0, "alarm_triggers", ("area1",), hash_char="t")
        _stored_event(store, TS0 + 0.3, "alarm_object_state", ("person",), hash_char="o")
        store.insert_snapshot(ts=TS0, path=str(tmp_path / "a.jpg"), nbytes=1,
                              content_hash="x" * 64)
        alerts = evaluate_rules(store, config, now=TS0 + 1)
        assert [a.rule for a in alerts] == ["person_flag"]

    def test_stale_store_opens_camera_dark(self, tmp_path, store):
        config = _config(tmp_path)
        store.insert_snapshot(ts=TS0 - 3600, path=str(tmp_path / "old.jpg"),
                              nbytes=1, content_hash="y" * 64)
        alerts = evaluate_rules(store, config, now=TS0)
        assert [a.rule for a in alerts] == ["camera_dark"]

    def test_empty_store_is_quiet(self, tmp_path, store):
        # Never seen: unknown, not dark. No flapping on a fresh database.
        alerts = evaluate_rules(store, _config(tmp_path), now=TS0)
        assert alerts == []

    def test_person_flag_listed_first(self, tmp_path, store):
        config = _config(tmp_path, motion_burst_threshold=2)
        _stored_event(store, TS0, "alarm_triggers", ("area1",), hash_char="t")
        _stored_event(store, TS0 + 1, "alarm_triggers", ("pir",), hash_char="t2")
        _stored_event(store, TS0 + 0.5, "alarm_object_state", ("person",), hash_char="o")
        alerts = evaluate_rules(store, config, now=TS0 + 2)
        rules = [a.rule for a in alerts]
        assert "person_flag" in rules and "motion_burst" in rules
        assert rules.index("person_flag") < rules.index("motion_burst")

    def test_other_camera_events_are_ignored(self, tmp_path, store):
        config = _config(tmp_path)
        other = AlarmEvent(
            kind="alarm_triggers", camera_id="999",
            topic="cameras/999/status/alarm/triggered/triggers",
            suffix="status/alarm/triggered/triggers", ts_recv=TS0,
            content_hash="z" * 64, raw_val="1",
            decoded={"flags": ["area1"], "unknown_bits": 0},
        )
        store.insert_event(other)
        store.insert_snapshot(ts=TS0, path=str(tmp_path / "a.jpg"), nbytes=1,
                              content_hash="x" * 64)
        assert evaluate_rules(store, config, now=TS0 + 1) == []