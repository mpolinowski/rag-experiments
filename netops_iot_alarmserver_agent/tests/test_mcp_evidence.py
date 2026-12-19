"""Evidence MCP tool tests (P2).

The tools are the agent's only sensory organ, so the tests cover what
the agent will actually lean on: decoded event context, detection
arrays, snapshot windows, camera scoping, and the hard bounds. All
calls go through a real in-process FastMCP client — the same transport
the bridge uses — so schema wiring is covered too.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from fastmcp import FastMCP
from fastmcp.client import Client, FastMCPTransport

from netops_iot_alarmserver_agent import mcp_evidence

# Fixed base timestamp matching conftest.py (tests/ is not a package, so
# shared constants are re-declared rather than imported).
TS0 = 1797566400.0


def call(server: FastMCP, name: str, args: dict[str, Any]) -> Any:
    """One synchronous tool call over a fresh in-process client."""

    async def _go() -> Any:
        async with Client(FastMCPTransport(server)) as client:
            result = await client.call_tool(name, args)
            assert not result.is_error, f"{name} failed: {result.content}"
            return result.data

    return asyncio.run(_go())


@pytest.fixture
def server(seeded_store) -> FastMCP:
    return mcp_evidence.create_server(seeded_store["store"])


class TestGetIncident:
    def test_returns_incident_decoded_events_and_snapshots(self, server, seeded_store):
        data = call(server, "get_incident", {"incident_id": seeded_store["incident_id"]})
        incident = data["incident"]
        assert incident["rule"] == "person_flag"
        assert incident["camera_id"] == "224"

        # The three camera-224 events around the alarm, decoded by the watcher.
        kinds = [e["kind"] for e in data["events"]]
        assert kinds == ["alarm_triggers", "alarm_object_state", "detection"]
        triggers = data["events"][0]
        assert triggers["decoded"] == {"flags": ["area1", "pir"], "unknown_bits": 0}
        assert triggers["raw_val"] == "7"

        # The other camera's event must not leak in.
        assert all(e["suffix"] for e in data["events"])
        assert len(data["events"]) == 3

        # Snapshot paths, not bytes.
        assert data["snapshots"][0]["path"].endswith("snap_1.jpeg")
        assert "bytes" in data["snapshots"][0]

    def test_unknown_incident_returns_error_dict(self, server):
        data = call(server, "get_incident", {"incident_id": 99999})
        assert "not found" in data["error"]


class TestListRecentEvents:
    def test_scopes_to_one_camera_and_orders_newest_first(
        self, server, seeded_store, monkeypatch
    ):
        # list_recent_events windows from the wall clock; pin it to TS0 so the
        # fixed fixture timestamps land inside the window deterministically.
        class _FrozenClock:
            @staticmethod
            def time() -> float:
                return TS0

        monkeypatch.setattr(mcp_evidence, "time", _FrozenClock())
        data = call(
            server, "list_recent_events", {"camera_id": "224", "minutes": 10}
        )
        assert data["count"] == 3
        # newest first: the detection (T-3) leads, triggers (T-5) last
        assert data["events"][0]["kind"] == "detection"
        assert data["events"][-1]["kind"] == "alarm_triggers"
        # camera 999's event stays out
        assert all("999" not in str(e) for e in data["events"])

    def test_minutes_window_is_clamped_to_sixty(self, server, seeded_store):
        before = time.time()
        data = call(server, "list_recent_events", {"camera_id": "224", "minutes": 999})
        after = time.time()
        # window_start is capped at 60 minutes back from "now", not TS0
        assert data["window_start"] >= before - 3600.0
        assert data["window_start"] <= after - 3600.0
        # seeded events are in the past relative to wall clock -> none visible
        assert data["count"] == 0

    def test_empty_camera_id_returns_error(self, server):
        data = call(server, "list_recent_events", {"camera_id": "  "})
        assert "error" in data


class TestGetDetectionResult:
    def test_returns_parsed_yolo_array(self, server, seeded_store):
        data = call(server, "get_detection_result", {"incident_id": seeded_store["incident_id"]})
        assert data["kind"] == "detection"
        assert data["objects"] == [
            {"class": "person", "confidence": 0.81, "x": 100, "y": 50, "w": 80, "h": 200}
        ]

    def test_without_detection_records_a_note_not_a_crash(self, seeded_store, store):
        # An incident whose camera never published a detection array.
        incident_id = store.create_incident(
            rule="motion_burst", camera_id="777", severity="warning",
            detail="burst", ts=TS0 - 1,
        )
        server = mcp_evidence.create_server(store)
        data = call(server, "get_detection_result", {"incident_id": incident_id})
        assert data["objects"] == []
        assert "no detection" in data["note"]

    def test_unknown_incident_returns_error_dict(self, server):
        data = call(server, "get_detection_result", {"incident_id": 99999})
        assert "not found" in data["error"]


class TestGetSnapshots:
    def test_returns_paths_in_window_only(self, seeded_store, snapshot_file):
        store = seeded_store["store"]
        # A frame far outside the visual window must not appear.
        stale = snapshot_file.parent / "stale.jpeg"
        stale.write_bytes(snapshot_file.read_bytes())
        store.insert_snapshot(ts=TS0 - 5000, path=str(stale), nbytes=10, content_hash="h-stale")

        server = mcp_evidence.create_server(store)
        data = call(server, "get_snapshots", {"incident_id": seeded_store["incident_id"]})
        assert data["count"] == 1
        assert data["snapshots"][0]["path"].endswith("snap_1.jpeg")

    def test_caps_at_eight_paths(self, seeded_store, snapshot_file, store):
        for i in range(10):
            path = snapshot_file.parent / f"burst_{i}.jpeg"
            path.write_bytes(snapshot_file.read_bytes())
            store.insert_snapshot(
                ts=TS0 - 1 + i * 10, path=str(path), nbytes=10, content_hash=f"h-burst-{i}"
            )
        server = mcp_evidence.create_server(store)
        data = call(server, "get_snapshots", {"incident_id": seeded_store["incident_id"]})
        assert data["count"] == 8