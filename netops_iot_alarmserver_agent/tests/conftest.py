"""Shared fixtures for the P2 agent tests.

A seeded Store mirrors the real capture conventions (topics
``cameras/{id}/status/alarm/...``, suffixes are the full path after the
camera prefix) so the evidence tools are exercised against data shaped
exactly like production writes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from netops_iot_alarmserver_agent.config import Config
from netops_iot_alarmserver_agent.parser import AlarmEvent
from netops_iot_alarmserver_agent.store import Store

# Fixed base timestamp: deterministic tests, no wall-clock flakiness.
TS0 = 1797566400.0

PERSON_OBJECTS = [
    {"class": "person", "confidence": 0.81, "x": 100, "y": 50, "w": 80, "h": 200}
]


def make_event(
    kind: str,
    suffix: str,
    ts: float,
    *,
    camera_id: str = "224",
    raw: str | None = None,
    decoded: dict | None = None,
    payload: dict | None = None,
    content_hash: str | None = None,
) -> AlarmEvent:
    return AlarmEvent(
        kind=kind,
        camera_id=camera_id,
        topic=f"cameras/{camera_id}/{suffix}",
        suffix=suffix,
        ts_recv=ts,
        raw_val=raw,
        decoded=decoded,
        payload=payload,
        content_hash=content_hash or f"h-{kind}-{ts}",
    )


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "evidence.db")


@pytest.fixture
def snapshot_file(tmp_path: Path) -> Path:
    """A real JPEG fixture on disk, registered nowhere yet."""
    src = Path(__file__).parent / "fixtures" / "snapshot_1.jpeg"
    dest = tmp_path / "snapshots" / "snap_1.jpeg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(src.read_bytes())
    return dest


@pytest.fixture
def seeded_store(store: Store, snapshot_file: Path) -> dict:
    """One person_flag incident with its alarm events and a snapshot.

    Timeline (all relative to TS0):
      T-5  triggers bitmask      (area1 + PIR)
      T-4  object bitmask        (person)
      T-3  YOLO detection array  (person 0.81)
      T-2  snapshot taken        (file on disk via snapshot_file)
      T-1  incident opened
    """
    now = TS0
    store.insert_event(
        make_event(
            "alarm_triggers",
            "status/alarm/triggered/triggers",
            now - 5,
            raw="7",
            decoded={"flags": ["area1", "pir"], "unknown_bits": 0},
        )
    )
    store.insert_event(
        make_event(
            "alarm_object_state",
            "status/alarm/triggered/object",
            now - 4,
            raw="16",
            decoded={"flags": ["person"], "unknown_bits": 0},
        )
    )
    store.insert_event(
        make_event(
            "detection",
            "status/alarm/triggered/objects",
            now - 3,
            payload={"objects": PERSON_OBJECTS},
            decoded={"objects": PERSON_OBJECTS},
        )
    )
    store.insert_event(
        make_event(
            "alarm_triggers",
            "status/alarm/triggered/triggers",
            now - 2.5,
            camera_id="999",  # a different camera: scoping tests use it
            raw="1",
            decoded={"flags": ["pir"], "unknown_bits": 0},
            content_hash="h-other-cam",
        )
    )
    store.insert_snapshot(
        ts=now - 2,
        path=str(snapshot_file),
        nbytes=snapshot_file.stat().st_size,
        content_hash="h-snap-1",
        camera_id="224",
    )
    incident_id = store.create_incident(
        rule="person_flag",
        camera_id="224",
        severity="warning",
        detail="person objects + triggers on Area1",
        ts=now - 1,
    )
    return {"store": store, "incident_id": incident_id, "ts0": now}


def make_config(tmp_path: Path, **overrides) -> Config:
    """A complete Config for offline tests (no env required)."""
    defaults = dict(
        camera_host="192.0.2.1",
        camera_id="224",
        mqtt_port=1883,
        mqtt_user="test-user",
        mqtt_password="***",
        cgi_user="test-cgi",
        cgi_password="***",
        db_path=tmp_path / "evidence.db",
        snapshot_dir=tmp_path / "snapshots",
        cameras_json=tmp_path / "cameras.json",
    )
    defaults.update(overrides)
    return Config(**defaults)