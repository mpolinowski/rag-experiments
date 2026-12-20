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
        # P4: every evidence return carries the camera it belongs to, so the
        # agent can attribute findings in a multi-camera fleet.
        assert data["camera_id"] == "224"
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
        store.insert_snapshot(
            ts=TS0 - 5000, path=str(stale), nbytes=10, content_hash="h-stale",
            camera_id="224",
        )

        server = mcp_evidence.create_server(store)
        data = call(server, "get_snapshots", {"incident_id": seeded_store["incident_id"]})
        assert data["count"] == 1
        assert data["camera_id"] == "224"
        assert data["snapshots"][0]["path"].endswith("snap_1.jpeg")

    def test_neighbour_camera_frames_are_excluded(self, seeded_store, snapshot_file):
        """A frame from another camera inside the same time window must
        not be served as this incident's evidence."""
        store = seeded_store["store"]
        nb = snapshot_file.parent / "neighbour.jpeg"
        nb.write_bytes(snapshot_file.read_bytes())
        store.insert_snapshot(
            ts=TS0 - 1, path=str(nb), nbytes=10, content_hash="h-nb",
            camera_id="155",
        )
        server = mcp_evidence.create_server(store)
        data = call(server, "get_snapshots", {"incident_id": seeded_store["incident_id"]})
        assert data["count"] == 1
        # Compare file NAMES, not substrings of the whole path: pytest's
        # tmp_path dir is named after this test, which contains "neighbour".
        assert all(
            not snap["path"].endswith("neighbour.jpeg") for snap in data["snapshots"]
        )

    def test_caps_at_eight_paths(self, seeded_store, snapshot_file, store):
        for i in range(10):
            path = snapshot_file.parent / f"burst_{i}.jpeg"
            path.write_bytes(snapshot_file.read_bytes())
            store.insert_snapshot(
                ts=TS0 - 1 + i * 10, path=str(path), nbytes=10, content_hash=f"h-burst-{i}",
                camera_id="224",
            )
        server = mcp_evidence.create_server(store)
        data = call(server, "get_snapshots", {"incident_id": seeded_store["incident_id"]})
        assert data["count"] == 8


def _fleet_file(tmp_path, content: str):
    path = tmp_path / "cameras.json"
    path.write_text(content, encoding="utf-8")
    return path


# Two cameras close enough to be each other's neighbours; geometry is
# irrelevant to the tool (it only forwards the calibrated summary).
_TWIN_FLEET = """
{
  "schema_version": 1,
  "image_px": [1920, 1080],
  "cameras": [
    {"id": "CAM_1", "mqtt_id": "224", "position_norm": [0.9, 0.5],
     "heading_deg": 270.0, "neighbors": ["CAM_2"]},
    {"id": "CAM_2", "mqtt_id": "155", "position_norm": [0.8, 0.4],
     "heading_deg": 0.0, "neighbors": ["CAM_1"]}
  ]
}
"""


class TestListCameras:
    def test_fleet_returns_id_mqtt_id_neighbors_and_heading(self, seeded_store, tmp_path):
        server = mcp_evidence.create_server(
            seeded_store["store"], cameras_json=_fleet_file(tmp_path, _TWIN_FLEET)
        )
        data = call(server, "list_cameras", {})
        assert data["count"] == 2
        assert [c["id"] for c in data["cameras"]] == ["CAM_1", "CAM_2"]
        cam1 = data["cameras"][0]
        assert cam1["mqtt_id"] == "224"
        assert cam1["neighbors"] == ["CAM_2"]
        assert cam1["heading_deg"] == 270.0
        # Summary only — raw geometry (position_norm) must not leak into the prompt path.
        assert "position_norm" not in cam1

    def test_missing_fleet_file_returns_note_not_error(self, seeded_store, tmp_path):
        server = mcp_evidence.create_server(
            seeded_store["store"], cameras_json=tmp_path / "no_such_cameras.json"
        )
        data = call(server, "list_cameras", {})
        assert data["cameras"] == []
        assert data["count"] == 0
        assert "netops-alarm-calibrate" in data["note"]

    def test_invalid_fleet_file_returns_error_dict(self, seeded_store, tmp_path):
        server = mcp_evidence.create_server(
            seeded_store["store"], cameras_json=_fleet_file(tmp_path, "{ not json")
        )
        data = call(server, "list_cameras", {})
        assert data["cameras"] == []
        assert "error" in data

    def test_falls_back_to_configured_path_when_not_passed(self, seeded_store, tmp_path, monkeypatch):
        # Callers that build the server without a fleet path still work:
        # the tool resolves cameras.json from config on demand.
        from types import SimpleNamespace

        fleet = _fleet_file(tmp_path, _TWIN_FLEET)
        monkeypatch.setattr(
            mcp_evidence, "load_config", lambda: SimpleNamespace(cameras_json=fleet)
        )
        server = mcp_evidence.create_server(seeded_store["store"])
        data = call(server, "list_cameras", {})
        assert data["count"] == 2