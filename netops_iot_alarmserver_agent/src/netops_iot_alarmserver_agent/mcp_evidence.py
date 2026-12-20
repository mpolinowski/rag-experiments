"""Evidence MCP server (P2): narrow, read-only, parameterized queries.

The agent's sensory organ over the SQLite evidence store. Deliberately
NOT a generic SQL tool: every query is a named, bounded, read-only
function. No ``run_query``, no ``execute`` — the tool surface IS the
security boundary for what the agent can learn about the camera.

Design note: unlike the nginx PoC (which resolved the store from config
per call), the server is built by ``create_server(store)`` so the rules
process and its tests share one explicit Store instance. The stdio
entry point (``netops-alarm-evidence-mcp``) builds the default server
from config.

fastmcp 4.x docstring rule: the agent-visible description is the body
prose BEFORE any ``Args:`` section — everything after is dropped by the
Google-style parser. Keep descriptions in the body.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from .cameras import load_fleet, summary_for_context
from .config import load_config
from .store import Store

# Bounds (hard ceilings live in code, never in prompt text — MISSION.md).
_MAX_EVENT_LIMIT = 200          # rows per event query
_MAX_WINDOW_MIN = 60.0          # list_recent_events cap (minutes)
_RAW_VAL_CHARS = 512            # per-row raw value bound in tool results

# Incident-scoped windows: the investigation runs right after the alarm,
# but a delayed dispatch must still see its own context, not the future.
_INCIDENT_LOOKBACK_S = 300.0    # events before the incident opened
_INCIDENT_LOOKAHEAD_S = 900.0   # events after (cap: stale context is noise)
_SNAPSHOT_PRE_S = 120.0         # ring context before the alarm
_SNAPSHOT_POST_S = 600.0        # frames after the alarm
_SNAPSHOT_MAX = 8               # paths per tool result


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(float(value), high))


def _row_brief(row: dict[str, Any]) -> dict[str, Any]:
    """One event row, bounded and with decoded JSON parsed for the agent."""
    decoded = row.get("decoded")
    if isinstance(decoded, str):
        try:
            decoded = json.loads(decoded)
        except json.JSONDecodeError:
            decoded = None
    raw = row.get("raw_val")
    return {
        "ts_recv": row["ts_recv"],
        "suffix": row["suffix"],
        "kind": row["kind"],
        "raw_val": raw[:_RAW_VAL_CHARS] if isinstance(raw, str) else raw,
        "decoded": decoded,
    }


def create_server(store: Store, cameras_json: Path | None = None) -> FastMCP:
    """Build the evidence server over one explicit Store instance.

    ``cameras_json`` is the calibrated fleet-model path. When omitted the
    server resolves it from config at call time, so tests can inject a tmp
    path explicitly while production keeps the configured default.
    """

    server = FastMCP("netops-alarm-evidence")

    def _load_incident(incident_id: Any) -> dict[str, Any] | None:
        try:
            return store.get_incident(int(incident_id))
        except (TypeError, ValueError):
            return None

    def _bad_id_response(incident_id: Any, incident: dict[str, Any] | None) -> dict:
        try:
            int(incident_id)
        except (TypeError, ValueError):
            return {"error": "incident_id must be an integer"}
        return {"error": f"incident {incident_id} not found"}

    def _snapshot_paths(incident: dict[str, Any]) -> list[dict[str, Any]]:
        """Snapshot rows in the incident's visual window, oldest first.

        The snapshots table carries no incident link (frames are recorded
        by the watcher, incidents by the rules engine) — the window around
        ``created_ts`` is the join, scoped to the incident's camera so a
        multi-camera store never serves a neighbour's frames as evidence.
        """
        lo = float(incident["created_ts"]) - _SNAPSHOT_PRE_S
        hi = float(incident["created_ts"]) + _SNAPSHOT_POST_S
        windowed = store.snapshots_in_window(
            lo, hi, camera_id=str(incident["camera_id"])
        )
        return [
            {"ts": r["ts"], "path": r["path"], "bytes": r["bytes"]}
            for r in windowed[-_SNAPSHOT_MAX:]
        ]

    @server.tool
    def get_incident(incident_id: int) -> dict[str, Any]:
        """The incident plus its decoded evidence context.

        Returns the incident row, the camera's events around the alarm
        (trigger bitmask flags, object bitmask flags, YOLO detection
        arrays — all decoded by the watcher in code), and the snapshot
        paths recorded in the visual window. limit is implicit: events
        are bounded to 200 rows and 900s after the incident opened.

        Args:
            incident_id: numeric incident id from the report.
        """
        incident = _load_incident(incident_id)
        if incident is None:
            return _bad_id_response(incident_id, incident)
        opened = float(incident["created_ts"])
        rows = store.events(
            camera_id=str(incident["camera_id"]),
            since=opened - _INCIDENT_LOOKBACK_S,
            limit=_MAX_EVENT_LIMIT,
        )
        rows = [r for r in rows if float(r["ts_recv"]) <= opened + _INCIDENT_LOOKAHEAD_S]
        return {
            "incident": incident,
            "events": [_row_brief(r) for r in rows],
            "snapshots": _snapshot_paths(incident),
        }

    @server.tool
    def list_recent_events(camera_id: str, minutes: float = 15.0) -> dict[str, Any]:
        """Recent events for one camera — situational awareness.

        Use this to see whether the alarm is isolated or part of a burst,
        and what the camera was doing around it. minutes is capped at 60,
        rows at 200, newest first.

        Args:
            camera_id: camera identifier (the topic-prefix id, e.g. "224").
            minutes: look-back window in minutes (capped at 60).
        """
        camera_id = (camera_id or "").strip()
        if not camera_id:
            return {"error": "camera_id must be a non-empty string"}
        minutes = _clamp(minutes, 1.0, _MAX_WINDOW_MIN)
        now = time.time()
        rows = store.events(
            camera_id=camera_id, since=now - minutes * 60.0, limit=_MAX_EVENT_LIMIT
        )
        rows.reverse()  # newest first for the agent
        return {
            "camera_id": camera_id,
            "window_start": now - minutes * 60.0,
            "count": len(rows),
            "events": [_row_brief(r) for r in rows],
        }

    @server.tool
    def get_detection_result(incident_id: int) -> dict[str, Any]:
        """The newest object-detection array for the incident's camera.

        Returns the camera's own detector output — automatic (Yolo on
        alarm) or manual — parsed into {class, confidence, x, y, w, h}
        slots. An all-``none`` array on the current scene is evidence
        too: it means the detector saw nothing moving right now.

        Args:
            incident_id: numeric incident id from the report.
        """
        incident = _load_incident(incident_id)
        if incident is None:
            return _bad_id_response(incident_id, incident)
        opened = float(incident["created_ts"])
        rows = store.events(
            camera_id=str(incident["camera_id"]),
            kinds=("detection", "detection_manual"),
            since=opened - 60.0,
            limit=20,
        )
        if not rows:
            return {
                "incident_id": int(incident["id"]),
                "camera_id": str(incident["camera_id"]),
                "objects": [],
                "note": "no detection array recorded for this camera yet",
            }
        newest = rows[-1]
        decoded = newest.get("decoded")
        if isinstance(decoded, str):
            try:
                decoded = json.loads(decoded)
            except json.JSONDecodeError:
                decoded = None
        objects = (decoded or {}).get("objects", []) if isinstance(decoded, dict) else []
        return {
            "incident_id": int(incident["id"]),
            "camera_id": str(incident["camera_id"]),
            "ts_recv": newest["ts_recv"],
            "kind": newest["kind"],
            "objects": objects,
        }

    @server.tool
    def get_snapshots(incident_id: int) -> dict[str, Any]:
        """Snapshot file paths recorded around the incident.

        Paths only — the images themselves are attached to the agent's
        message by the model layer, never pasted as base64 into tool
        results. Bounded to 8 frames in the window [opened-120s,
        opened+600s].

        Args:
            incident_id: numeric incident id from the report.
        """
        incident = _load_incident(incident_id)
        if incident is None:
            return _bad_id_response(incident_id, incident)
        snaps = _snapshot_paths(incident)
        return {
            "incident_id": int(incident["id"]),
            "camera_id": str(incident["camera_id"]),
            "count": len(snaps),
            "snapshots": snaps,
        }

    @server.tool
    def list_cameras() -> dict[str, Any]:
        """The calibrated camera fleet: id, mqtt_id, neighbours, heading.

        Use this to find which cameras sit near an alarming one BEFORE
        bursting them to re-discover the subject. Vicinity is the signal
        that matters; heading only orders the burst. Geometry lives in the
        calibrated fleet model (cameras.json), never in prompt text.

        Neighbours are precomputed at calibration time (normalised pixel
        distance within the cutoff). An empty list means the floor plan has
        not been calibrated yet; run netops-alarm-calibrate first.
        """
        path = cameras_json
        if path is None:
            # Fall back to the configured path so callers that did not pass
            # one still work; a misconfigured env degrades to "not found".
            try:
                path = load_config().cameras_json
            except Exception:
                path = None
        if path is None or not Path(path).exists():
            return {
                "cameras": [],
                "count": 0,
                "note": "cameras.json not found; run netops-alarm-calibrate first",
            }
        try:
            fleet = load_fleet(path)
        except Exception as exc:
            return {
                "cameras": [],
                "count": 0,
                "error": f"could not read cameras.json: {exc}",
            }
        return {"cameras": summary_for_context(fleet), "count": len(fleet.cameras)}

    return server


def default_server() -> FastMCP:
    """Server over the configured evidence store (stdio entry point)."""
    config = load_config()
    return create_server(Store(config.db_path), cameras_json=config.cameras_json)


def main() -> None:
    """Run the evidence server over stdio (``netops-alarm-evidence-mcp``)."""
    from dotenv import load_dotenv

    from .config import PROJECT_ROOT

    load_dotenv(PROJECT_ROOT / ".env", override=True)
    default_server().run()


if __name__ == "__main__":
    main()