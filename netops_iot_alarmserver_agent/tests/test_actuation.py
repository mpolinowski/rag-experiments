"""P3 actuation enforcement tests.

The contract under test (MISSION.md): every actuation request — granted
or rejected — lands in the actuations table with a reason; bursts are
bounded by config ceilings, a per-camera lease, and an hourly rate
limit; the device's normal snapinterval is always restored; and the
agent's final decision is recorded on the incident.

Everything runs offline against a temp evidence store with a fake
clock, a fake publisher, and (where noted) the real frame poller.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from fastmcp import FastMCP
from fastmcp.client import Client, FastMCPTransport

from netops_iot_alarmserver_agent import mcp_actuation
from netops_iot_alarmserver_agent.config import CameraEndpoint, Config, ConfigError
from netops_iot_alarmserver_agent.parser import AlarmEvent
from netops_iot_alarmserver_agent.store import (
    STATUS_NEEDS_HUMAN,
    STATUS_OPEN,
    STATUS_RESOLVED,
    Store,
)

# Shared constants are re-declared rather than imported (tests/ is not a
# package) — kept identical to tests/conftest.py.
TS0 = 1797566400.0

CAMERA_ID = "224"
PREFIX = f"cameras/{CAMERA_ID}/"

PERSON_OBJECTS = [
    {"class": "person", "confidence": 0.93, "bbox": [10, 20, 100, 200]},
]


def make_config(tmp_path, **overrides) -> Config:
    values: dict[str, Any] = {
        "camera_host": "192.0.2.10",
        "camera_id": CAMERA_ID,
        "mqtt_port": 1883,
        "mqtt_user": "u",
        "mqtt_password": "p",
        "cgi_user": "cu",
        "cgi_password": "cp",
        "db_path": tmp_path / "evidence.db",
        "snapshot_dir": tmp_path / "snapshots",
    }
    values.update(overrides)
    return Config(**values)


def make_event(
    kind: str, suffix: str, ts: float, *, payload=None, decoded=None, hash_suffix=""
) -> AlarmEvent:
    return AlarmEvent(
        kind=kind,
        camera_id=CAMERA_ID,
        topic=f"{PREFIX}{suffix}",
        suffix=suffix,
        ts_recv=ts,
        payload=payload,
        decoded=decoded,
        content_hash=f"h-{kind}-{ts}{hash_suffix}",
    )


class FakeClock:
    """Callable clock; ``sleep`` advances it so waits terminate offline."""

    def __init__(self, t: float = TS0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class FakePublisher:
    """Records every publish; can simulate broker failures and the
    camera's manual-detection echo."""

    def __init__(
        self,
        store: Store | None = None,
        clock: FakeClock | None = None,
        echo_objects: list | None = None,
        fail_on_call: int | None = None,
    ) -> None:
        self.published: list[tuple[str, str]] = []
        self._store = store
        self._clock = clock
        self._echo_objects = echo_objects
        self._fail_on_call = fail_on_call
        self._calls = 0

    def publish(self, topic: str, payload: str) -> None:
        self._calls += 1
        if self._fail_on_call == self._calls:
            raise OSError("simulated broker failure")
        self.published.append((topic, payload))
        if (
            self._store is not None
            and self._echo_objects is not None
            and topic.endswith(mcp_actuation.MANUAL_DETECTION_SET_SUFFIX)
        ):
            assert self._clock is not None
            self._store.insert_event(
                make_event(
                    "detection_manual",
                    mcp_actuation.MANUAL_DETECTION_STATUS_SUFFIX,
                    self._clock(),
                    decoded={"objects": self._echo_objects},
                )
            )


def make_actuator(
    store: Store, config: Config, clock: FakeClock, publisher: FakePublisher | None = None
) -> tuple[mcp_actuation.Actuator, FakePublisher]:
    publisher = publisher or FakePublisher()
    actuator = mcp_actuation.Actuator(
        store, config, publisher, clock=clock, sleep=clock.advance
    )
    return actuator, publisher


def seed_snapinterval_state(store: Store, val: str = "10", ts: float = TS0 - 100) -> None:
    store.insert_event(
        make_event(
            "state",
            mcp_actuation.SNAPINTERVAL_STATUS_SUFFIX,
            ts,
            payload={"val": val},
        )
    )


def seed_frames(
    store: Store, count: int, start_ts: float, *, camera_id: str = CAMERA_ID
) -> list[str]:
    paths = []
    for i in range(count):
        ts = start_ts + 1 + i
        path = f"/snapshots/{camera_id}/burst_{i}.jpg"
        store.insert_snapshot(
            ts=ts, path=path, nbytes=100, content_hash=f"h-burst-{i}",
            camera_id=camera_id,
        )
        paths.append(path)
    return paths


def actuation_rows(store: Store, tool: str | None = None) -> list[dict]:
    sql = "SELECT * FROM actuations"
    params: list[Any] = []
    if tool is not None:
        sql += " WHERE tool = ?"
        params.append(tool)
    with store._connect() as conn:  # noqa: SLF001 — test inspection of audit rows
        rows = conn.execute(sql + " ORDER BY id", params).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Burst bounds — config ceilings checked before anything else.
# ---------------------------------------------------------------------------


class TestBurstBounds:
    def test_count_above_max_frames_rejected_and_logged(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        actuator, publisher = make_actuator(store, make_config(tmp_path), clock)

        result = actuator.request_snapshot_burst(incident_id, count=6, interval_s=5)

        assert result["status"] == "rejected"
        assert result["limit"] == "burst_count_bound"
        assert publisher.published == []  # a rejected request never touches the device
        rows = actuation_rows(store, mcp_actuation.TOOL_SNAPSHOT_BURST)
        assert len(rows) == 1
        assert rows[0]["granted"] == 0
        assert rows[0]["limit_name"] == "burst_count_bound"
        assert "reason" in json.loads(rows[0]["result"])

    def test_count_zero_rejected_and_logged(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        actuator, _ = make_actuator(store, make_config(tmp_path), FakeClock())

        result = actuator.request_snapshot_burst(incident_id, count=0, interval_s=5)

        assert result["status"] == "rejected"
        assert result["limit"] == "burst_count_bound"

    def test_interval_below_min_rejected_and_logged(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        actuator, publisher = make_actuator(store, make_config(tmp_path), FakeClock())

        result = actuator.request_snapshot_burst(incident_id, count=2, interval_s=0)

        assert result["status"] == "rejected"
        assert result["limit"] == "burst_interval_bound"
        assert publisher.published == []

    def test_interval_above_max_rejected_and_logged(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        actuator, publisher = make_actuator(store, make_config(tmp_path), FakeClock())

        result = actuator.request_snapshot_burst(incident_id, count=2, interval_s=61)

        assert result["status"] == "rejected"
        assert result["limit"] == "burst_interval_bound"
        assert publisher.published == []

    def test_unknown_incident_rejected_and_logged(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        actuator, publisher = make_actuator(store, make_config(tmp_path), FakeClock())

        result = actuator.request_snapshot_burst(99999, count=2, interval_s=5)

        assert result["status"] == "rejected"
        assert result["limit"] == "incident_not_found"
        assert publisher.published == []
        rows = actuation_rows(store, mcp_actuation.TOOL_SNAPSHOT_BURST)
        assert len(rows) == 1
        assert rows[0]["incident_id"] is None  # nothing to attach it to


# ---------------------------------------------------------------------------
# Burst limits — lease and rate limit, both per camera.
# ---------------------------------------------------------------------------


class TestBurstLimits:
    def test_second_concurrent_burst_rejected_and_logged(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        actuator, publisher = make_actuator(store, make_config(tmp_path), clock)

        # Burst #1 is in flight: granted, result still NULL (the lease).
        store.record_actuation(
            incident_id=incident_id,
            tool=mcp_actuation.TOOL_SNAPSHOT_BURST,
            arguments={"incident_id": incident_id, "count": 3, "interval_s": 2},
            granted=True,
            ts=clock(),
        )

        result = actuator.request_snapshot_burst(incident_id, count=2, interval_s=2)

        assert result["status"] == "rejected"
        assert result["limit"] == "burst_lease"
        assert publisher.published == []
        rows = actuation_rows(store, mcp_actuation.TOOL_SNAPSHOT_BURST)
        assert len(rows) == 2
        rejected = [r for r in rows if r["granted"] == 0]
        assert len(rejected) == 1
        assert rejected[0]["limit_name"] == "burst_lease"

    def test_lease_expires_after_ttl(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        actuator, _ = make_actuator(store, make_config(tmp_path), clock)

        # An old in-flight row: beyond the lease TTL it no longer blocks.
        stale_ts = clock() - make_config(tmp_path).burst_lease_ttl_s - 1
        store.record_actuation(
            incident_id=incident_id,
            tool=mcp_actuation.TOOL_SNAPSHOT_BURST,
            arguments={"incident_id": incident_id, "count": 3, "interval_s": 2},
            granted=True,
            ts=stale_ts,
        )

        before = clock()
        result = actuator.request_snapshot_burst(incident_id, count=1, interval_s=2)

        # Granted (no frames seeded, so it times out — the clock advances
        # while waiting — but the request itself was granted).
        assert result["status"] != "rejected"
        rows = actuation_rows(store, mcp_actuation.TOOL_SNAPSHOT_BURST)
        fresh_granted = [r for r in rows if r["granted"] == 1 and r["ts"] >= before]
        assert len(fresh_granted) == 1  # the stale lease did not block it

    def test_rate_limit_rejects_when_hour_budget_spent(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        actuator, publisher = make_actuator(store, make_config(tmp_path), clock)

        # Two granted bursts already inside the rolling hour (config cap is 2).
        for i in range(2):
            act_id = store.record_actuation(
                incident_id=incident_id,
                tool=mcp_actuation.TOOL_SNAPSHOT_BURST,
                arguments={"incident_id": incident_id, "count": 1, "interval_s": 2},
                granted=True,
                ts=clock() - 60 * (i + 1),
            )
            store.complete_actuation(act_id, result={"status": "completed"})

        result = actuator.request_snapshot_burst(incident_id, count=1, interval_s=2)

        assert result["status"] == "rejected"
        assert result["limit"] == "burst_rate_limit"
        assert publisher.published == []

    def test_rate_window_resets_after_an_hour(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        actuator, _ = make_actuator(store, make_config(tmp_path), clock)

        for i in range(2):
            act_id = store.record_actuation(
                incident_id=incident_id,
                tool=mcp_actuation.TOOL_SNAPSHOT_BURST,
                arguments={"incident_id": incident_id, "count": 1, "interval_s": 2},
                granted=True,
                ts=clock() - 3601 - 60 * i,  # just outside the window
            )
            store.complete_actuation(act_id, result={"status": "completed"})

        result = actuator.request_snapshot_burst(incident_id, count=1, interval_s=2)

        assert result["status"] != "rejected"


# ---------------------------------------------------------------------------
# Burst execution — set interval, collect frames, ALWAYS restore.
# ---------------------------------------------------------------------------


class TestBurstExecution:
    def test_burst_sets_interval_collects_frames_restores_and_logs(
        self, seeded_store, tmp_path
    ):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        seed_snapinterval_state(store, "10")
        seed_frames(store, count=3, start_ts=clock())
        actuator, publisher = make_actuator(store, make_config(tmp_path), clock)

        result = actuator.request_snapshot_burst(incident_id, count=3, interval_s=2)

        assert result["status"] == "completed"
        assert result["collected"] == 3
        assert result["interval_before"] == 10
        assert result["interval_restored"] is True
        # Device sequence: lower for the burst, then restore.
        assert publisher.published == [
            (f"{PREFIX}{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}", '{"val": "2"}'),
            (f"{PREFIX}{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}", '{"val": "10"}'),
        ]
        rows = actuation_rows(store, mcp_actuation.TOOL_SNAPSHOT_BURST)
        assert len(rows) == 1
        assert rows[0]["granted"] == 1
        stored = json.loads(rows[0]["result"])
        assert stored["status"] == "completed"
        assert stored["interval_restored"] is True

    def test_burst_falls_back_to_config_interval_without_state_event(
        self, seeded_store, tmp_path
    ):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        seed_frames(store, count=1, start_ts=clock())
        actuator, publisher = make_actuator(store, make_config(tmp_path), clock)

        result = actuator.request_snapshot_burst(incident_id, count=1, interval_s=2)

        assert result["status"] == "completed"
        assert result["interval_before"] == int(make_config(tmp_path).snap_interval_s)
        # Restored to the same fallback value.
        assert publisher.published[-1][1] == json.dumps(
            {"val": str(int(make_config(tmp_path).snap_interval_s))}
        )

    def test_burst_partial_frames_still_restores(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        seed_snapinterval_state(store, "10")
        seed_frames(store, count=1, start_ts=clock())  # only 1 of 3 arrives
        actuator, publisher = make_actuator(store, make_config(tmp_path), clock)

        result = actuator.request_snapshot_burst(incident_id, count=3, interval_s=2)

        assert result["status"] == "partial"
        assert result["collected"] == 1
        assert result["interval_restored"] is True
        assert publisher.published[-1][1] == '{"val": "10"}'

    def test_burst_zero_frames_times_out_and_restores(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        seed_snapinterval_state(store, "10")
        actuator, publisher = make_actuator(store, make_config(tmp_path), clock)

        result = actuator.request_snapshot_burst(incident_id, count=2, interval_s=2)

        assert result["status"] == "timeout"
        assert result["collected"] == 0
        assert result["interval_restored"] is True
        assert len(publisher.published) == 2  # set + restore, nothing else

    def test_burst_set_publish_failure_marks_failed(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        seed_snapinterval_state(store, "10")
        publisher = FakePublisher(fail_on_call=1)
        actuator, _ = make_actuator(store, make_config(tmp_path), clock, publisher)

        result = actuator.request_snapshot_burst(incident_id, count=2, interval_s=2)

        assert result["status"] == "failed"
        assert result["interval_restored"] is False
        assert "could not set snapinterval" in result["error"]
        rows = actuation_rows(store, mcp_actuation.TOOL_SNAPSHOT_BURST)
        assert rows[0]["granted"] == 1
        assert json.loads(rows[0]["result"])["status"] == "failed"

    def test_burst_restore_failure_is_reported(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        seed_snapinterval_state(store, "10")
        seed_frames(store, count=2, start_ts=clock())
        # Second publish (the restore) fails.
        publisher = FakePublisher(fail_on_call=2)
        actuator, _ = make_actuator(store, make_config(tmp_path), clock, publisher)

        result = actuator.request_snapshot_burst(incident_id, count=2, interval_s=2)

        assert result["status"] == "failed"
        assert result["interval_restored"] is False
        assert "restore failed" in result["error"]
        assert result["collected"] == 2  # frames were still collected


# ---------------------------------------------------------------------------
# Manual detection — bounded trigger + bounded echo wait, one lease per
# incident.
# ---------------------------------------------------------------------------


class TestManualDetection:
    def test_publishes_movingobjects_and_returns_echo_objects(
        self, seeded_store, tmp_path
    ):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        publisher = FakePublisher(store=store, clock=clock, echo_objects=PERSON_OBJECTS)
        actuator, _ = make_actuator(store, make_config(tmp_path), clock, publisher)

        result = actuator.run_manual_detection(incident_id)

        assert result["status"] == "completed"
        assert result["objects"] == PERSON_OBJECTS
        assert publisher.published == [
            (f"{PREFIX}{mcp_actuation.MANUAL_DETECTION_SET_SUFFIX}", '{"val": "movingobjects"}')
        ]
        rows = actuation_rows(store, mcp_actuation.TOOL_MANUAL_DETECTION)
        assert len(rows) == 1
        assert rows[0]["granted"] == 1
        assert json.loads(rows[0]["result"])["status"] == "completed"

    def test_timeout_when_no_echo(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        actuator, publisher = make_actuator(store, make_config(tmp_path), clock)

        result = actuator.run_manual_detection(incident_id)

        assert result["status"] == "timeout"
        assert result["objects"] == []
        assert publisher.published  # the command still went out
        rows = actuation_rows(store, mcp_actuation.TOOL_MANUAL_DETECTION)
        assert json.loads(rows[0]["result"])["status"] == "timeout"

    def test_second_lease_rejected_and_logged(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        actuator, publisher = make_actuator(store, make_config(tmp_path), clock)

        # One manual detection already in flight for this incident.
        store.record_actuation(
            incident_id=incident_id,
            tool=mcp_actuation.TOOL_MANUAL_DETECTION,
            arguments={"incident_id": incident_id},
            granted=True,
            ts=clock(),
        )

        result = actuator.run_manual_detection(incident_id)

        assert result["status"] == "rejected"
        assert result["limit"] == "manual_lease"
        assert publisher.published == []
        rows = actuation_rows(store, mcp_actuation.TOOL_MANUAL_DETECTION)
        assert len(rows) == 2
        assert sum(1 for r in rows if r["granted"] == 0) == 1

    def test_lease_is_per_incident(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        other_id = store.create_incident(
            rule="motion_burst",
            camera_id=CAMERA_ID,
            severity="medium",
            detail="lease-scope test incident",
            ts=TS0,
        )
        clock = FakeClock()
        actuator, _ = make_actuator(store, make_config(tmp_path), clock)

        # In-flight lease on the OTHER incident must not block this one.
        store.record_actuation(
            incident_id=other_id,
            tool=mcp_actuation.TOOL_MANUAL_DETECTION,
            arguments={"incident_id": other_id},
            granted=True,
            ts=clock(),
        )

        result = actuator.run_manual_detection(incident_id)

        assert result["status"] != "rejected"  # times out offline, but granted

    def test_unknown_incident_rejected_and_logged(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        actuator, _ = make_actuator(store, make_config(tmp_path), FakeClock())

        result = actuator.run_manual_detection(99999)

        assert result["status"] == "rejected"
        assert result["limit"] == "incident_not_found"


# ---------------------------------------------------------------------------
# resolve_incident — the bounded final decision, recorded twice.
# ---------------------------------------------------------------------------


class TestResolveIncident:
    @pytest.mark.parametrize(
        "decision,expected_status",
        [
            ("resolved", STATUS_RESOLVED),
            ("false_alarm", STATUS_RESOLVED),
            ("needs_human", STATUS_NEEDS_HUMAN),
            ("notify_supervisor", STATUS_NEEDS_HUMAN),
        ],
    )
    def test_decision_updates_incident_and_records_audit(
        self, seeded_store, tmp_path, decision, expected_status
    ):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        actuator, _ = make_actuator(store, make_config(tmp_path), clock)

        result = actuator.resolve_incident(incident_id, decision, notes="evidence cited")

        assert result["status"] == "recorded"
        incident = store.get_incident(incident_id)
        assert incident["status"] == expected_status
        assert incident["resolution"].startswith(decision)
        assert "evidence cited" in incident["resolution"]
        rows = actuation_rows(store, mcp_actuation.TOOL_RESOLVE_INCIDENT)
        assert len(rows) == 1
        assert rows[0]["granted"] == 1
        assert json.loads(rows[0]["result"])["decision"] == decision

    def test_invalid_decision_rejected_and_incident_unchanged(
        self, seeded_store, tmp_path
    ):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        actuator, _ = make_actuator(store, make_config(tmp_path), FakeClock())

        result = actuator.resolve_incident(incident_id, "destroy_camera")

        assert result["status"] == "rejected"
        assert result["limit"] == "invalid_decision"
        incident = store.get_incident(incident_id)
        assert incident["status"] == STATUS_OPEN
        assert incident["resolution"] is None
        rows = actuation_rows(store, mcp_actuation.TOOL_RESOLVE_INCIDENT)
        assert len(rows) == 1
        assert rows[0]["granted"] == 0

    def test_unknown_incident_rejected_and_logged(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        actuator, _ = make_actuator(store, make_config(tmp_path), FakeClock())

        result = actuator.resolve_incident(99999, "resolved")

        assert result["status"] == "rejected"
        assert result["limit"] == "incident_not_found"

    def test_notes_are_truncated(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        actuator, _ = make_actuator(store, make_config(tmp_path), FakeClock())

        actuator.resolve_incident(incident_id, "resolved", notes="x" * 5000)

        incident = store.get_incident(incident_id)
        assert len(incident["resolution"]) <= mcp_actuation.MAX_NOTES_CHARS + len("resolved: ")


# ---------------------------------------------------------------------------
# Config hard caps — the ceilings live in config, validated at load.
# ---------------------------------------------------------------------------


class TestConfigHardCaps:
    def test_burst_max_frames_above_mission_cap_rejected(self, tmp_path):
        with pytest.raises(ConfigError):
            make_config(tmp_path, burst_max_frames=10)

    def test_burst_interval_max_above_mission_cap_rejected(self, tmp_path):
        with pytest.raises(ConfigError):
            make_config(tmp_path, burst_interval_max_s=120)

    def test_burst_interval_min_below_one_rejected(self, tmp_path):
        with pytest.raises(ConfigError):
            make_config(tmp_path, burst_interval_min_s=0)

    def test_burst_per_hour_above_mission_cap_rejected(self, tmp_path):
        with pytest.raises(ConfigError):
            make_config(tmp_path, burst_max_per_hour=5)

    def test_burst_wait_must_fit_inside_dispatch_timeout(self, tmp_path):
        with pytest.raises(ConfigError):
            make_config(tmp_path, burst_wait_max_s=200.0)  # >= dispatch 180s

    def test_tighter_config_is_accepted(self, tmp_path):
        config = make_config(
            tmp_path, burst_max_frames=3, burst_max_per_hour=1, burst_interval_max_s=10
        )
        assert config.burst_max_frames == 3


# ---------------------------------------------------------------------------
# The MCP surface — three tools, enforcement intact through the client.
# ---------------------------------------------------------------------------


class TestActuationServer:
    def test_server_exposes_exactly_three_tools(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        actuator, _ = make_actuator(store, make_config(tmp_path), FakeClock())
        server = mcp_actuation.create_actuation_server(actuator)

        async def _go():
            async with Client(FastMCPTransport(server)) as client:
                tools = await client.list_tools()
                return sorted(t.name for t in tools)

        assert asyncio.run(_go()) == sorted(
            [
                mcp_actuation.TOOL_SNAPSHOT_BURST,
                mcp_actuation.TOOL_MANUAL_DETECTION,
                mcp_actuation.TOOL_RESOLVE_INCIDENT,
            ]
        )

    def test_rejection_flows_back_through_the_mcp_call(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        actuator, _ = make_actuator(store, make_config(tmp_path), FakeClock())
        server = mcp_actuation.create_actuation_server(actuator)

        async def _go():
            async with Client(FastMCPTransport(server)) as client:
                return await client.call_tool(
                    mcp_actuation.TOOL_SNAPSHOT_BURST,
                    {"incident_id": incident_id, "count": 99, "interval_s": 5},
                )

        result = asyncio.run(_go())
        assert result.is_error is False  # a rejection is a result, not a crash
        payload = result.data[0] if isinstance(result.data, list) else result.data
        assert payload["status"] == "rejected"
        assert payload["limit"] == "burst_count_bound"

    def test_resolve_tool_call_records_decision(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        actuator, _ = make_actuator(store, make_config(tmp_path), FakeClock())
        server = mcp_actuation.create_actuation_server(actuator)

        async def _go():
            async with Client(FastMCPTransport(server)) as client:
                return await client.call_tool(
                    mcp_actuation.TOOL_RESOLVE_INCIDENT,
                    {"incident_id": incident_id, "decision": "needs_human", "notes": "ambiguous"},
                )

        result = asyncio.run(_go())
        payload = result.data[0] if isinstance(result.data, list) else result.data
        assert payload["status"] == "recorded"
        assert store.get_incident(incident_id)["status"] == STATUS_NEEDS_HUMAN


# ---------------------------------------------------------------------------
# P4 neighbour-burst scoping: a burst aimed at another camera must collect
# ONLY that camera's frames. Before snapshots carried a camera_id, a
# neighbour burst happily collected the alarming camera's 10 s heartbeat
# frames from the shared store and reported them as the neighbour's.
# ---------------------------------------------------------------------------


class TestNeighbourBurstScoping:
    NEIGHBOUR = "155"

    def test_neighbour_burst_collects_only_target_frames(
        self, seeded_store, tmp_path
    ):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        config = make_config(tmp_path)
        seed_snapinterval_state(store, "10")
        # The alarming camera's heartbeats land in the same store window.
        for i in range(3):
            store.insert_snapshot(
                ts=clock() + 1 + i, path=f"/snapshots/{CAMERA_ID}/hb_{i}.jpg",
                nbytes=100, content_hash=f"h-hb-{i}", camera_id=CAMERA_ID,
            )
        # The neighbour's own burst frames.
        for i in range(2):
            store.insert_snapshot(
                ts=clock() + 1 + i, path=f"/snapshots/{self.NEIGHBOUR}/b_{i}.jpg",
                nbytes=100, content_hash=f"h-nb-{i}", camera_id=self.NEIGHBOUR,
            )
        actuator, publisher = make_actuator(store, config, clock)

        result = actuator.request_snapshot_burst(
            incident_id, count=2, interval_s=2, camera_id=self.NEIGHBOUR
        )

        assert result["status"] == "completed"
        assert result["collected"] == 2
        assert [f["path"] for f in result["frames"]] == [
            f"/snapshots/{self.NEIGHBOUR}/b_0.jpg",
            f"/snapshots/{self.NEIGHBOUR}/b_1.jpg",
        ]
        # The command went to the neighbour, not the alarming camera.
        assert publisher.published[0] == (
            f"cameras/{self.NEIGHBOUR}/{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}",
            '{"val": "2"}',
        )

    def test_legacy_unattributed_frames_do_not_satisfy_a_burst(
        self, seeded_store, tmp_path
    ):
        """NULL-camera rows (pre-migration) are not evidence for a scoped
        burst: the poller must wait them out, not borrow them."""
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        config = make_config(tmp_path, burst_wait_max_s=3.0)
        seed_snapinterval_state(store, "10")
        store.insert_snapshot(
            ts=clock() + 1, path="/snapshots/legacy.jpg",
            nbytes=100, content_hash="h-legacy",
        )  # no camera_id: pre-migration row
        actuator, _ = make_actuator(store, config, clock)

        result = actuator.request_snapshot_burst(incident_id, count=1, interval_s=1)

        assert result["status"] == "timeout"
        assert result["collected"] == 0


# ---------------------------------------------------------------------------
# The MISSION gate, end to end:
#   agent requests burst -> second burst rejected + logged ->
#   device interval restored -> decision recorded.
#
# Burst #1 runs through the real actuator; WHILE it is in flight (its
# frame source is collecting), the second request goes through the real
# lease check and gets rejected + logged. Then the interval restore is
# verified and the decision recorded.
# ---------------------------------------------------------------------------


class TestMissionGate:
    def test_gate_burst_rejection_restore_and_decision(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident_id = seeded_store["incident_id"]
        clock = FakeClock()
        config = make_config(tmp_path)
        seed_snapinterval_state(store, "10")
        seed_frames(store, count=3, start_ts=clock())
        publisher = FakePublisher()

        actuator, _ = make_actuator(store, config, clock, publisher)
        rejection: dict[str, Any] = {}

        def gate_frame_source(**kwargs):
            # The agent asks for a second burst WHILE #1 is in flight.
            if not rejection:
                rejection["result"] = actuator.request_snapshot_burst(
                    incident_id, count=2, interval_s=2
                )
            return store.snapshots_since(
                kwargs["start_ts"], camera_id=kwargs.get("camera_id")
            )

        actuator._frame_source = gate_frame_source  # noqa: SLF001 — gate wiring

        # 1. Agent requests a burst.
        first = actuator.request_snapshot_burst(incident_id, count=3, interval_s=2)
        assert first["status"] == "completed"

        # 2. The second (concurrent) burst was rejected AND logged.
        assert rejection["result"]["status"] == "rejected"
        assert rejection["result"]["limit"] == "burst_lease"
        rows = actuation_rows(store, mcp_actuation.TOOL_SNAPSHOT_BURST)
        granted = [r for r in rows if r["granted"] == 1]
        rejected = [r for r in rows if r["granted"] == 0]
        assert len(granted) == 1 and len(rejected) == 1
        assert rejected[0]["limit_name"] == "burst_lease"

        # 3. The device's normal interval was restored (set 2 -> restore 10).
        assert publisher.published == [
            (f"{PREFIX}{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}", '{"val": "2"}'),
            (f"{PREFIX}{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}", '{"val": "10"}'),
        ]
        assert first["interval_restored"] is True

        # 4. The decision is recorded on the incident and in the audit trail.
        resolved = actuator.resolve_incident(
            incident_id, "resolved", notes="person confirmed by burst frames"
        )
        assert resolved["status"] == "recorded"
        incident = store.get_incident(incident_id)
        assert incident["status"] == STATUS_RESOLVED
        assert "person confirmed" in incident["resolution"]
        resolve_rows = actuation_rows(store, mcp_actuation.TOOL_RESOLVE_INCIDENT)
        assert len(resolve_rows) == 1
        assert resolve_rows[0]["granted"] == 1


# ---------------------------------------------------------------------------
# P4 — camera-targeted bursts. The burst tool may aim at another camera of
# the fleet (logical id like CAM_2 or MQTT id like 155); the lease follows
# the target device, the rate ceiling is per (incident, camera), and the
# snapinterval read/restore is scoped to the target camera.
# ---------------------------------------------------------------------------


FLEET = {
    "CAM_1": CameraEndpoint("CAM_1", "192.0.2.10", "224", "cu", "pw"),
    "CAM_2": CameraEndpoint("CAM_2", "192.0.2.11", "155", "cu", "pw"),
}


def seed_state_event(
    store: Store, camera_id: str, suffix: str, val: str, ts: float
) -> None:
    """State event on a specific camera's topic (make_event is own-camera)."""
    store.insert_event(
        AlarmEvent(
            kind="state",
            camera_id=camera_id,
            topic=f"cameras/{camera_id}/{suffix}",
            suffix=suffix,
            ts_recv=ts,
            payload={"val": val},
            decoded=None,
            content_hash=f"h-state-{camera_id}-{ts}",
        )
    )


def make_incident(store: Store, camera_id: str, ts: float, detail: str = "d") -> int:
    return store.create_incident(
        rule="person_flag",
        camera_id=camera_id,
        severity="warning",
        detail=detail,
        ts=ts,
    )


class TestCameraTargetedBursts:
    def test_default_burst_targets_incident_camera_without_fleet(self, tmp_path):
        # GIVEN a single-camera store with no fleet configured — P4 must
        # degrade gracefully:
        store = Store(tmp_path / "evidence.db")
        incident_id = make_incident(store, CAMERA_ID, TS0 - 1)
        clock = FakeClock()
        seed_snapinterval_state(store, val="10")
        seed_frames(store, count=2, start_ts=clock())
        actuator, publisher = make_actuator(store, make_config(tmp_path), clock)

        # WHEN a burst runs without a camera argument:
        result = actuator.request_snapshot_burst(incident_id, count=2, interval_s=2)

        # THEN everything stays on the incident's own camera, and the audit
        # row records the resolved target:
        assert result["status"] == "completed"
        assert result["interval_before"] == 10
        assert publisher.published == [
            (f"{PREFIX}{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}", '{"val": "2"}'),
            (f"{PREFIX}{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}", '{"val": "10"}'),
        ]
        rows = actuation_rows(store, mcp_actuation.TOOL_SNAPSHOT_BURST)
        granted = [r for r in rows if r["granted"] == 1]
        assert len(granted) == 1
        assert granted[0]["camera_id"] == CAMERA_ID

    def test_neighbour_burst_publishes_to_target_camera(self, tmp_path):
        # GIVEN a two-camera fleet, an incident on CAM_1 (224), CAM_2 (155)
        # reporting interval 7 and CAM_1 reporting 10 — seeded neighbour
        # FIRST so an unscoped read would pick CAM_1's value instead:
        store = Store(tmp_path / "evidence.db")
        incident_id = make_incident(store, CAMERA_ID, TS0 - 1)
        clock = FakeClock()
        seed_state_event(
            store, "155", mcp_actuation.SNAPINTERVAL_STATUS_SUFFIX, "7", TS0 - 50
        )
        seed_snapinterval_state(store, val="10")
        seed_frames(store, count=2, start_ts=clock(), camera_id="155")
        actuator, publisher = make_actuator(
            store, make_config(tmp_path, cameras=FLEET), clock
        )

        # WHEN the burst is aimed at CAM_2 by logical id:
        result = actuator.request_snapshot_burst(
            incident_id, count=2, interval_s=2, camera_id="CAM_2"
        )

        # THEN both snapinterval writes go to CAM_2's topics, the burst
        # read CAM_2's own interval (7, not CAM_1's 10), and the audit row
        # records the target camera:
        assert result["status"] == "completed"
        assert result["interval_before"] == 7
        assert publisher.published == [
            (f"cameras/155/{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}", '{"val": "2"}'),
            (f"cameras/155/{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}", '{"val": "7"}'),
        ]
        rows = actuation_rows(store, mcp_actuation.TOOL_SNAPSHOT_BURST)
        granted = [r for r in rows if r["granted"] == 1]
        assert len(granted) == 1
        assert granted[0]["camera_id"] == "155"

    def test_neighbour_burst_accepts_mqtt_id(self, tmp_path):
        # GIVEN the same fleet:
        store = Store(tmp_path / "evidence.db")
        incident_id = make_incident(store, CAMERA_ID, TS0 - 1)
        clock = FakeClock()
        seed_frames(store, count=2, start_ts=clock(), camera_id="155")
        actuator, publisher = make_actuator(
            store, make_config(tmp_path, cameras=FLEET), clock
        )

        # WHEN the burst names the target by MQTT id instead:
        result = actuator.request_snapshot_burst(
            incident_id, count=2, interval_s=2, camera_id="155"
        )

        # THEN it routes identically:
        assert result["status"] == "completed"
        assert publisher.published[0][0] == (
            f"cameras/155/{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}"
        )

    def test_unknown_camera_is_rejected(self, tmp_path):
        # GIVEN a fleet that does not contain CAM_9:
        store = Store(tmp_path / "evidence.db")
        incident_id = make_incident(store, CAMERA_ID, TS0 - 1)
        clock = FakeClock()
        actuator, publisher = make_actuator(
            store, make_config(tmp_path, cameras=FLEET), clock
        )

        # WHEN the burst aims at an unknown camera:
        result = actuator.request_snapshot_burst(
            incident_id, count=2, interval_s=2, camera_id="CAM_9"
        )

        # THEN it is rejected before anything is published, and the
        # rejection lands in the audit trail:
        assert result["status"] == "rejected"
        assert result["limit"] == "unknown_camera"
        assert publisher.published == []
        rows = actuation_rows(store, mcp_actuation.TOOL_SNAPSHOT_BURST)
        assert len(rows) == 1
        assert rows[0]["granted"] == 0
        assert rows[0]["limit_name"] == "unknown_camera"

    def test_no_fleet_falls_back_to_mqtt_id(self, tmp_path):
        # GIVEN no fleet configured and CAM_1's state saying 10 while the
        # config default is 5 — a scoped read for 155 must find nothing:
        store = Store(tmp_path / "evidence.db")
        incident_id = make_incident(store, CAMERA_ID, TS0 - 1)
        clock = FakeClock()
        seed_snapinterval_state(store, val="10")
        seed_frames(store, count=2, start_ts=clock(), camera_id="155")
        actuator, publisher = make_actuator(
            store, make_config(tmp_path, snap_interval_s=5), clock
        )

        # WHEN the burst names an MQTT id with no fleet to resolve it:
        result = actuator.request_snapshot_burst(
            incident_id, count=2, interval_s=2, camera_id="155"
        )

        # THEN the id is taken as-is for routing, and the interval falls
        # back to the config default (not CAM_1's retained 10):
        assert result["status"] == "completed"
        assert result["interval_before"] == 5
        assert publisher.published == [
            (f"cameras/155/{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}", '{"val": "2"}'),
            (f"cameras/155/{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}", '{"val": "5"}'),
        ]

    def test_rate_ceiling_is_per_incident_camera(self, tmp_path):
        # GIVEN the default budget (2/hour) already spent on incident A —
        # completed rows, so no lease is held:
        store = Store(tmp_path / "evidence.db")
        ia = make_incident(store, CAMERA_ID, TS0 - 3, detail="a")
        ib = make_incident(store, CAMERA_ID, TS0 - 2, detail="b")
        clock = FakeClock()
        for _ in range(2):
            store.record_actuation(
                incident_id=ia,
                tool=mcp_actuation.TOOL_SNAPSHOT_BURST,
                arguments={},
                granted=True,
                camera_id=CAMERA_ID,
                ts=clock() - 60,
                result={"status": "completed"},
            )
        seed_frames(store, count=2, start_ts=clock())
        actuator, publisher = make_actuator(store, make_config(tmp_path), clock)

        # WHEN incident A bursts again:
        first = actuator.request_snapshot_burst(ia, count=2, interval_s=2)

        # THEN it is rate-limited ...
        assert first["status"] == "rejected"
        assert first["limit"] == "burst_rate_limit"
        assert publisher.published == []

        # ... but incident B on the same camera still has its own budget:
        second = actuator.request_snapshot_burst(ib, count=2, interval_s=2)
        assert second["status"] == "completed"
        rows = actuation_rows(store, mcp_actuation.TOOL_SNAPSHOT_BURST)
        granted = [r for r in rows if r["granted"] == 1]
        assert len(granted) == 3  # 2 seeded + incident B's burst
        assert all(r["camera_id"] == CAMERA_ID for r in granted)

    def test_lease_follows_the_target_camera(self, tmp_path):
        # GIVEN an in-flight burst already holding the neighbour CAM_2:
        store = Store(tmp_path / "evidence.db")
        incident_id = make_incident(store, CAMERA_ID, TS0 - 1)
        clock = FakeClock()
        store.record_actuation(
            incident_id=incident_id,
            tool=mcp_actuation.TOOL_SNAPSHOT_BURST,
            arguments={},
            granted=True,
            ts=clock() - 10,
            camera_id="155",
        )
        seed_frames(store, count=2, start_ts=clock())
        actuator, publisher = make_actuator(
            store, make_config(tmp_path, cameras=FLEET), clock
        )

        # WHEN another burst aims at CAM_2:
        held = actuator.request_snapshot_burst(
            incident_id, count=2, interval_s=2, camera_id="CAM_2"
        )

        # THEN it is lease-rejected — the lease follows the device ...
        assert held["status"] == "rejected"
        assert held["limit"] == "burst_lease"

        # ... while the incident's own camera is still free:
        own = actuator.request_snapshot_burst(incident_id, count=2, interval_s=2)
        assert own["status"] == "completed"
        assert publisher.published == [
            (f"{PREFIX}{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}", '{"val": "2"}'),
        ] + [
            (f"{PREFIX}{mcp_actuation.SNAPINTERVAL_SET_SUFFIX}", '{"val": "10"}'),
        ]
