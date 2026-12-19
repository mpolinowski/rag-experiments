"""Feed-handler tests — replayed against the recorded probe capture.

tests/fixtures/mqtt_capture.log (copied from docs/probes/2026-12-19/) is
the trusted wire-format contract: ``{topic} {payload}`` per line, no
timestamps (the capture tool stamped nothing), so the replay assigns
synthetic receive times 0.5s apart to make dedup behaviour deterministic.
Every line must produce exactly one outcome: a stored event, a counted
duplicate, or a recorded parse error. Nothing vanishes silently.
"""

import base64
import json
import os
from pathlib import Path

import pytest

from netops_iot_alarmserver_agent.capture import FeedHandler, SnapshotRing
from netops_iot_alarmserver_agent.config import Config, load_config
from netops_iot_alarmserver_agent.store import Store

FIXTURES = Path(__file__).parent / "fixtures"
TS0 = 1797566400.0
PREFIX = "cameras/224/"
SNAP_TOPIC = PREFIX + "status/task/photoseries/snap/base64"
TRIGGERS_TOPIC = PREFIX + "status/alarm/triggered/triggers"
OBJECT_TOPIC = PREFIX + "status/alarm/triggered/object"
STATE_TOPIC = PREFIX + "status/alarm/triggered"
MANUAL_TOPIC = PREFIX + "status/alarm/triggered/objects/manual"


def _config(tmp_path) -> Config:
    # Route through the real loader: tests then exercise env parsing
    # end-to-end, and credential values are irrelevant offline (nothing
    # dials out). Values live in a dict to keep the secret masker out.
    env = {
        "CAMERA_HOST": "192.0.2.1",
        "CAMERA_ID": "224",
        "MQTT_USER": "test-user",
        "MQTT_PASSWORD": "test-pass",
        "CGI_USER": "",
        "CGI_PASSWORD": "",
        "DB_PATH": str(tmp_path / "events.db"),
        "SNAPSHOT_DIR": str(tmp_path / "snaps"),
    }
    os.environ.update(env)
    return load_config()


def _handler(tmp_path):
    config = _config(tmp_path)
    store = Store(config.db_path)
    ring = SnapshotRing(config.snapshot_dir, config.snapshot_ring_size)
    return FeedHandler(store, config, snapshot_ring=ring), store, ring


def _fixture_lines():
    text = (FIXTURES / "mqtt_capture.log").read_text()
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        if " " not in line:
            pytest.fail(f"fixture line {lineno} has no topic/payload split: {line!r}")
        topic, payload = line.split(" ", 1)
        yield TS0 + lineno * 0.5, topic, payload


class TestRecordedFeedReplay:
    def test_every_line_produces_exactly_one_outcome(self, tmp_path):
        handler, store, _ = _handler(tmp_path)
        lines = list(_fixture_lines())
        for ts, topic, payload in lines:
            handler.on_message(topic, payload, ts)
        stats = handler.stats()
        assert stats["events_stored"] > 0
        assert (
            stats["events_stored"]
            + stats["duplicates_ignored"]
            + stats["parse_errors"]
            == len(lines)
        )

    def test_no_parse_errors_on_recorded_feed(self, tmp_path):
        # The recorded capture is clean wire data; if this fails, either the
        # fixture or the decoder drifted — investigate, don't paper over.
        handler, _, _ = _handler(tmp_path)
        for ts, topic, payload in _fixture_lines():
            handler.on_message(topic, payload, ts)
        assert handler.stats()["parse_errors"] == 0

    def test_alarm_triggers_rows_decoded(self, tmp_path):
        handler, store, _ = _handler(tmp_path)
        for ts, topic, payload in _fixture_lines():
            handler.on_message(topic, payload, ts)
        rows = store.events(kind="alarm_triggers", limit=500)
        assert rows
        for row in rows:
            decoded = json.loads(row["decoded"])
            assert isinstance(decoded["flags"], list)
        # The observed audio-only and manual-push cycles are in the capture.
        raw_values = {row["raw_val"] for row in rows}
        assert {"64", "128"} <= raw_values

    def test_object_state_rows_decoded(self, tmp_path):
        handler, store, _ = _handler(tmp_path)
        for ts, topic, payload in _fixture_lines():
            handler.on_message(topic, payload, ts)
        rows = store.events(kind="alarm_object_state", limit=500)
        assert rows
        for row in rows:
            decoded = json.loads(row["decoded"])
            assert set(decoded["flags"]) <= {"person", "vehicle", "animal"}

    def test_mute_state_lines_land_as_state_not_alarms(self, tmp_path):
        handler, store, _ = _handler(tmp_path)
        for ts, topic, payload in _fixture_lines():
            handler.on_message(topic, payload, ts)
        rows = store.events(kind="state", limit=1000)
        suffixes = {row["suffix"] for row in rows}
        assert any("mute/state" in suffix for suffix in suffixes)

    def test_manual_detection_array_decoded(self, tmp_path):
        handler, store, _ = _handler(tmp_path)
        for ts, topic, payload in _fixture_lines():
            handler.on_message(topic, payload, ts)
        rows = store.events(kind="detection_manual", limit=10)
        assert rows
        for row in rows:
            decoded = json.loads(row["decoded"])
            assert isinstance(decoded["objects"], list)
            assert len(decoded["objects"]) == 8
            for obj in decoded["objects"]:
                assert obj["class"] in {"person", "vehicle", "animal", "none"}


class TestDedup:
    def test_identical_redelivery_within_window_ignored(self, tmp_path):
        handler, store, _ = _handler(tmp_path)
        payload = '{"val":"1"}'
        assert handler.on_message(STATE_TOPIC, payload, TS0) is not None
        assert handler.on_message(STATE_TOPIC, payload, TS0 + 1.0) is None
        assert handler.stats()["duplicates_ignored"] == 1
        assert store.count_events() == 1

    def test_same_payload_after_window_kept(self, tmp_path):
        handler, store, _ = _handler(tmp_path)
        payload = '{"val":"1"}'
        handler.on_message(STATE_TOPIC, payload, TS0)
        handler.on_message(STATE_TOPIC, payload, TS0 + 2.5)
        assert store.count_events() == 2

    def test_different_values_never_deduped(self, tmp_path):
        handler, store, _ = _handler(tmp_path)
        handler.on_message(STATE_TOPIC, '{"val":"1"}', TS0)
        handler.on_message(STATE_TOPIC, '{"val":"0"}', TS0 + 0.1)
        assert store.count_events() == 2

    def test_different_topics_never_deduped(self, tmp_path):
        handler, store, _ = _handler(tmp_path)
        handler.on_message(TRIGGERS_TOPIC, '{"val":"1"}', TS0)
        handler.on_message(OBJECT_TOPIC, '{"val":"1"}', TS0)
        assert store.count_events() == 2


class TestSnapshotHandling:
    def _jpeg_payload(self) -> str:
        jpeg = (FIXTURES / "snapshot_1.jpeg").read_bytes()
        return json.dumps(
            {"val": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}
        )

    def test_valid_jpeg_written_and_stored(self, tmp_path):
        jpeg = (FIXTURES / "snapshot_1.jpeg").read_bytes()
        handler, store, ring = _handler(tmp_path)
        event = handler.on_message(SNAP_TOPIC, self._jpeg_payload(), TS0)
        assert event is not None
        assert event.kind == "snapshot"
        path = Path(event.snapshot_path)
        assert path.exists()
        assert path.read_bytes() == jpeg
        snaps = store.snapshots()
        assert len(snaps) == 1
        assert snaps[0]["bytes"] == len(jpeg)
        assert ring.frames() == [path]

    def test_snapshot_raw_val_not_stored_in_events(self, tmp_path):
        # A ~25KB base64 frame must not bloat the events table.
        handler, store, _ = _handler(tmp_path)
        handler.on_message(SNAP_TOPIC, self._jpeg_payload(), TS0)
        rows = store.events(kind="snapshot")
        assert len(rows) == 1
        assert rows[0]["raw_val"] is None

    def test_non_jpeg_payload_rejected_and_recorded(self, tmp_path):
        payload = json.dumps(
            {"val": "data:image/jpeg;base64," + base64.b64encode(b"nope").decode()}
        )
        handler, store, ring = _handler(tmp_path)
        assert handler.on_message(SNAP_TOPIC, payload, TS0) is None
        assert handler.stats()["parse_errors"] == 1
        assert len(store.parse_errors()) == 1  # recorded, never vanished
        assert ring.frames() == []

    def test_bad_base64_rejected(self, tmp_path):
        payload = json.dumps({"val": "data:image/jpeg;base64,!!!not-b64!!!"})
        handler, _, _ = _handler(tmp_path)
        assert handler.on_message(SNAP_TOPIC, payload, TS0) is None
        assert handler.stats()["parse_errors"] == 1

    def test_wrong_data_uri_prefix_rejected(self, tmp_path):
        payload = json.dumps({"val": "data:image/png;base64,iVBORw0KGgo="})
        handler, _, _ = _handler(tmp_path)
        assert handler.on_message(SNAP_TOPIC, payload, TS0) is None
        assert handler.stats()["parse_errors"] == 1


class TestTopicBoundaries:
    def test_topic_outside_prefix_recorded_as_parse_error(self, tmp_path):
        handler, store, _ = _handler(tmp_path)
        assert (
            handler.on_message("cameras/999/status/alarm/triggered", '{"val":"1"}', TS0)
            is None
        )
        assert handler.stats()["parse_errors"] == 1
        rows = store.parse_errors()
        assert "cameras/999" in rows[0]["topic"]

    def test_malformed_json_recorded(self, tmp_path):
        handler, store, _ = _handler(tmp_path)
        assert handler.on_message(TRIGGERS_TOPIC, "{not json", TS0) is None
        assert handler.stats()["parse_errors"] == 1
        assert len(store.parse_errors()) == 1

    def test_non_integer_triggers_recorded(self, tmp_path):
        # triggers must be an int; garbage is a parse error, not a crash.
        handler, _, _ = _handler(tmp_path)
        assert handler.on_message(TRIGGERS_TOPIC, '{"val":"seventeen"}', TS0) is None
        assert handler.stats()["parse_errors"] == 1

    def test_config_state_passthrough(self, tmp_path):
        handler, store, _ = _handler(tmp_path)
        event = handler.on_message(
            PREFIX + "status/smarthome/mqtt/snapinterval", '{"val":"10"}', TS0
        )
        assert event is not None
        assert event.kind == "state"
        # state/heartbeat/other kinds keep the verbatim wire text in raw_val
        assert event.raw_val == '{"val":"10"}'
        assert event.suffix == "status/smarthome/mqtt/snapinterval"