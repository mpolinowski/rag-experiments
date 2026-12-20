"""Capture layer: MQTT subscription -> decoded events -> store.

Three pieces:
- FeedHandler: pure logic — classify topic, unwrap/decode payload, dedup
  identical redeliveries, build AlarmEvent, persist. No network, no paho:
  fully testable offline against recorded probe fixtures.
- SnapshotRing: bounded on-disk mirror of the newest N JPEG frames.
  Retention = eviction (the PoC has no policy beyond the ring).
- AlarmWatcher: thin paho-mqtt wiring — connects, subscribes in on_connect
  (so retained state resyncs on every reconnect), stamps receive time.
  The only I/O-bound piece; verified by the live smoke gate.

raw_val policy: alarm kinds hold the decoded scalar wire value ("17");
state/heartbeat/other kinds hold the verbatim payload text (truncated at
4000 chars); None when the payload is large or fully captured elsewhere
(snapshot frames live on disk + hash, detections live in decoded).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import paho.mqtt.client as mqtt

from .config import Config
from .parser import (
    AlarmEvent,
    ParseError,
    decode_objects,
    decode_triggers,
    parse_int_val,
    parse_objects_value,
    unwrap_val,
)
from .store import Store

log = logging.getLogger(__name__)

JPEG_MAGIC = b"\xff\xd8\xff"
SNAPSHOT_PREFIX = "data:image/jpeg;base64,"
MAX_RAW_CHARS = 4000

KIND_ALARM_STATE = "alarm_state"  # status/alarm/triggered (0 / 1 / 99 / echo)
KIND_ALARM_TRIGGERS = "alarm_triggers"  # .../triggers bitmask
KIND_ALARM_OBJECT_STATE = "alarm_object_state"  # .../object bitmask
KIND_DETECTION = "detection"  # .../objects raw YOLO array
KIND_DETECTION_MANUAL = "detection_manual"  # .../objects/manual array
KIND_SNAPSHOT = "snapshot"
KIND_HEARTBEAT = "heartbeat"  # mute/state/* — keepalive noise, kept as rows
KIND_STATE = "state"  # other status/* (retained config, schedules)
KIND_OTHER = "other"

_EXACT_SUFFIX_KINDS: dict[str, str] = {
    "status/alarm/triggered": KIND_ALARM_STATE,
    "status/alarm/triggered/triggers": KIND_ALARM_TRIGGERS,
    "status/alarm/triggered/object": KIND_ALARM_OBJECT_STATE,
    "status/alarm/triggered/objects": KIND_DETECTION,
    "status/alarm/triggered/objects/manual": KIND_DETECTION_MANUAL,
    "status/task/photoseries/snap/base64": KIND_SNAPSHOT,
}


class FeedHandler:
    """Turns raw MQTT messages into stored AlarmEvents. Pure logic."""

    def __init__(
        self,
        store: Store,
        config: Config,
        snapshot_ring: SnapshotRing | None = None,
    ):
        self.store = store
        self.config = config
        self.ring = snapshot_ring
        self.prefix = config.topic_prefix
        self._dedup: dict[str, float] = {}
        self.events_stored = 0
        self.duplicates_ignored = 0
        self.parse_errors = 0
        self.snapshots_written = 0

    def stats(self) -> dict[str, int]:
        return {
            "events_stored": self.events_stored,
            "duplicates_ignored": self.duplicates_ignored,
            "parse_errors": self.parse_errors,
            "snapshots_written": self.snapshots_written,
        }

    def on_message(
        self,
        topic: str,
        payload: str,
        ts_recv: float,
        ts_published: float | None = None,
    ) -> AlarmEvent | None:
        """Returns the stored event, or None for duplicates/parse errors
        (both are counted and recorded, never silently dropped)."""
        try:
            suffix, kind = self._classify(topic)
        except ParseError as exc:
            self._record_parse_error(ts_recv, topic, payload, str(exc))
            return None

        content_hash = hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()
        if self._is_duplicate(topic, content_hash, ts_recv):
            self.duplicates_ignored += 1
            log.debug("dedup: %s (%d bytes)", topic, len(payload))
            return None

        try:
            event = self._build_event(
                suffix, kind, topic, payload, ts_recv, ts_published, content_hash
            )
        except ParseError as exc:
            self._record_parse_error(ts_recv, topic, payload, str(exc))
            return None

        row_id = self.store.insert_event(event, bucket_s=self.config.dedup_window_s)
        if row_id is None:
            # Store-level idempotency caught a same-bucket re-insert.
            self.duplicates_ignored += 1
            return None
        self.events_stored += 1
        return event

    # --- classification ---------------------------------------------------

    def _classify(self, topic: str) -> tuple[str, str]:
        if not topic.startswith(self.prefix):
            raise ParseError(f"topic outside camera prefix {self.prefix!r}: {topic}")
        suffix = topic[len(self.prefix) :]
        if suffix in _EXACT_SUFFIX_KINDS:
            return suffix, _EXACT_SUFFIX_KINDS[suffix]
        if suffix.startswith("mute/state/"):
            return suffix, KIND_HEARTBEAT
        if suffix.startswith("status/"):
            return suffix, KIND_STATE
        return suffix, KIND_OTHER

    # --- event building ---------------------------------------------------

    def _build_event(
        self,
        suffix: str,
        kind: str,
        topic: str,
        payload: str,
        ts_recv: float,
        ts_published: float | None,
        content_hash: str,
    ) -> AlarmEvent:
        if kind == KIND_SNAPSHOT:
            return self._build_snapshot_event(
                topic, suffix, payload, ts_recv, ts_published
            )

        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ParseError(f"payload is not valid JSON: {exc}") from None

        if kind in (KIND_ALARM_STATE, KIND_ALARM_TRIGGERS, KIND_ALARM_OBJECT_STATE):
            val = unwrap_val(parsed)
            raw_val = val if isinstance(val, str) else json.dumps(val, sort_keys=True)
            decoded: dict[str, Any] | None = None
            if kind == KIND_ALARM_TRIGGERS:
                flags = decode_triggers(parse_int_val(val))
                decoded = {"flags": flags.flags, "unknown_bits": flags.unknown_bits}
            elif kind == KIND_ALARM_OBJECT_STATE:
                flags = decode_objects(parse_int_val(val))
                decoded = {"flags": flags.flags, "unknown_bits": flags.unknown_bits}
            return AlarmEvent(
                kind=kind,
                camera_id=self.config.camera_id,
                topic=topic,
                suffix=suffix,
                ts_recv=ts_recv,
                ts_published=ts_published,
                raw_val=raw_val,
                decoded=decoded,
                content_hash=content_hash,
            )

        if kind in (KIND_DETECTION, KIND_DETECTION_MANUAL):
            # Wire shape is {"val": [8 slots]} — unwrap before parsing.
            objects = parse_objects_value(unwrap_val(parsed))
            return AlarmEvent(
                kind=kind,
                camera_id=self.config.camera_id,
                topic=topic,
                suffix=suffix,
                ts_recv=ts_recv,
                ts_published=ts_published,
                raw_val=None,
                decoded={
                    "objects": [o.model_dump(by_alias=True) for o in objects]
                },
                content_hash=content_hash,
            )

        # state / heartbeat / other: keep the raw payload and any dict shape.
        payload_dict = parsed if isinstance(parsed, dict) else None
        return AlarmEvent(
            kind=kind,
            camera_id=self.config.camera_id,
            topic=topic,
            suffix=suffix,
            ts_recv=ts_recv,
            ts_published=ts_published,
            raw_val=payload[:MAX_RAW_CHARS],
            payload=payload_dict,
            content_hash=content_hash,
        )

    def _build_snapshot_event(
        self,
        topic: str,
        suffix: str,
        payload: str,
        ts_recv: float,
        ts_published: float | None,
    ) -> AlarmEvent:
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ParseError(f"snapshot payload is not valid JSON: {exc}") from None
        val = unwrap_val(parsed)
        if not isinstance(val, str) or not val.startswith(SNAPSHOT_PREFIX):
            raise ParseError("snapshot payload is not a base64 JPEG data URI")
        try:
            jpeg = base64.b64decode(val[len(SNAPSHOT_PREFIX) :], validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ParseError(f"snapshot base64 invalid: {exc}") from None
        if not jpeg.startswith(JPEG_MAGIC):
            raise ParseError("snapshot payload is not JPEG")
        if self.ring is None:
            raise ParseError("snapshot received but no snapshot ring configured")

        path = self.ring.push(jpeg, ts_recv)
        self.snapshots_written += 1
        # Hash the image bytes, not the wire text: identity is the frame.
        content_hash = hashlib.sha256(jpeg).hexdigest()
        self.store.insert_snapshot(
            ts=ts_recv, path=str(path), nbytes=len(jpeg), content_hash=content_hash,
            camera_id=self.config.camera_id,
        )
        return AlarmEvent(
            kind=KIND_SNAPSHOT,
            camera_id=self.config.camera_id,
            topic=topic,
            suffix=suffix,
            ts_recv=ts_recv,
            ts_published=ts_published,
            raw_val=None,
            snapshot_path=str(path),
            content_hash=content_hash,
        )

    # --- dedup --------------------------------------------------------------

    def _is_duplicate(self, topic: str, content_hash: str, ts_recv: float) -> bool:
        key = f"{topic}|{content_hash}"
        last = self._dedup.get(key)
        if last is not None and 0 <= ts_recv - last <= self.config.dedup_window_s:
            return True
        self._dedup[key] = ts_recv
        self._prune_dedup(ts_recv)
        return False

    def _prune_dedup(self, ts_recv: float) -> None:
        cutoff = ts_recv - 4 * self.config.dedup_window_s
        stale = [key for key, ts in self._dedup.items() if ts < cutoff]
        for key in stale:
            del self._dedup[key]

    # --- failures -----------------------------------------------------------

    def _record_parse_error(
        self, ts_recv: float, topic: str, payload: str, reason: str
    ) -> None:
        self.parse_errors += 1
        log.warning("parse error on %s: %s", topic, reason)
        try:
            self.store.insert_parse_error(ts_recv=ts_recv, topic=topic, payload=payload)
        except sqlite3.Error:
            # Recording must never kill the receive loop, but never hide it.
            log.exception("could not record parse error for %s", topic)


class SnapshotRing:
    """Bounded on-disk mirror: keeps the newest ``max_frames`` JPEGs."""

    def __init__(self, directory: Path | str, max_frames: int = 6):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        if max_frames < 1:
            raise ValueError("max_frames must be >= 1")
        self.max_frames = max_frames

    def push(self, jpeg_bytes: bytes, ts: float) -> Path:
        if not jpeg_bytes.startswith(JPEG_MAGIC):
            raise ValueError("not a JPEG payload")
        digest = hashlib.sha256(jpeg_bytes).hexdigest()[:8]
        path = self.dir / f"snap_{ts:.3f}_{digest}.jpg"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(jpeg_bytes)
        tmp.replace(path)  # atomic: readers never see a partial frame
        self._evict()
        return path

    def _evict(self) -> None:
        files = sorted(self.dir.glob("snap_*.jpg"))
        excess = len(files) - self.max_frames
        for stale in files[:excess] if excess > 0 else []:
            stale.unlink(missing_ok=True)

    def frames(self) -> list[Path]:
        return sorted(self.dir.glob("snap_*.jpg"))


class AlarmWatcher:
    """Thin paho-mqtt wiring — the only I/O-bound piece of the capture layer."""

    def __init__(self, config: Config, handler: FeedHandler):
        self.config = config
        self.handler = handler
        self.messages_received = 0
        self._client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"netops-alarm-watch-{os.getpid()}",
            protocol=mqtt.MQTTv311,
            clean_session=True,
        )
        self._client.username_pw_set(config.mqtt_user, config.mqtt_password)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message
        self._client.reconnect_delay_set(min_delay=1, max_delay=30)

    def _on_connect(
        self, client: mqtt.Client, userdata: Any, flags: Any, reason_code: Any, properties: Any
    ) -> None:
        if reason_code.is_failure:
            log.error("broker refused connection: %s", reason_code)
            return
        topic = self.config.topic_prefix + "status/#"
        client.subscribe(topic, qos=1)
        log.info("subscribed to %s (QoS 1)", topic)

    def _on_disconnect(
        self, client: mqtt.Client, userdata: Any, flags: Any, reason_code: Any, properties: Any
    ) -> None:
        log.warning("disconnected from broker (%s) — paho will reconnect", reason_code)

    def _on_message(
        self, client: mqtt.Client, userdata: Any, message: mqtt.Message
    ) -> None:
        self.messages_received += 1
        ts_recv = time.time()
        payload = message.payload.decode("utf-8", errors="replace")
        try:
            self.handler.on_message(message.topic, payload, ts_recv)
        except Exception:
            # One bad message must never kill the receive loop.
            log.exception("handler failed on %s", message.topic)

    def run(self, stop_after_s: float | None = None) -> None:
        self._client.connect(
            self.config.broker_host, self.config.mqtt_port, keepalive=30
        )
        self._client.loop_start()
        deadline = None if stop_after_s is None else time.monotonic() + stop_after_s
        try:
            while True:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                time.sleep(0.25)
        finally:
            self._client.loop_stop()
            self._client.disconnect()