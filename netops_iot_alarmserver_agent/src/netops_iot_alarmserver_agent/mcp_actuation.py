"""Actuation enforcement layer (P3).

The agent's write path to the camera, and the only one that exists.
Every actuation request lands here FIRST; this layer decides allow or
reject in code — config ceilings, per-camera burst leases, per-hour
burst rate limits, incident existence, decision enums — records BOTH
outcomes in the ``actuations`` table, and only then touches the device.
The model never decides what is allowed; it only asks, and every ask
is on the record.

Fail-closed rules (MISSION.md P3):

- Burst frames: 1..config.burst_max_frames (hard cap 5), spaced
  config.burst_interval_min_s..burst_interval_max_s (1..60 s). The
  device's normal snapinterval is read from the retained state topic
  before the burst and restored in a ``finally`` — even when frame
  collection times out or the publisher fails mid-burst.
- One burst lease per camera: a second concurrent burst is rejected,
  not queued. (MISSION.md words the lease as "one burst per incident";
  per-camera is deliberately stronger — two incidents on one camera
  could otherwise both drive snapinterval and their restores would
  fight, leaving the device borrowed-never-owned invariant broken.
  Per-camera subsumes per-incident.) A burst may be aimed at another
  camera (P4 neighbour bursts: the ``camera_id`` argument names the
  target by logical id like ``CAM_2`` or MQTT id like ``155``; the
  default is the incident's own camera). Rate limit:
  config.burst_max_per_hour granted bursts per (incident, camera) per
  rolling hour — a neighbour burst spends the target camera's budget,
  and a second incident gets its own budget.
- Manual detection: publishes ``{"val": "movingobjects"}`` to the
  camera's manual-trigger topic and waits (bounded) for the
  ``detection_manual`` echo. One lease per incident.
- resolve_incident: the agent's bounded final decision
  (notify_supervisor | resolved | false_alarm | needs_human), recorded
  on the incident row and in the actuations table.

Rejections are structured results, not exceptions — the agent gets a
reason back and the store keeps the row either way.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Callable, Protocol

from fastmcp import FastMCP

from .capture import KIND_DETECTION_MANUAL
from .config import Config
from .store import (
    STATUS_NEEDS_HUMAN,
    STATUS_RESOLVED,
    Store,
)

log = logging.getLogger(__name__)

# Tool names — the bridge fences run_manual_detection (camera-derived
# object arrays); burst/resolve results are pipeline-generated.
TOOL_SNAPSHOT_BURST = "request_snapshot_burst"
TOOL_MANUAL_DETECTION = "run_manual_detection"
TOOL_RESOLVE_INCIDENT = "resolve_incident"

# Wire topics (suffixes relative to the camera topic prefix), verified
# against the 2026-12-19 probe logs: the retained snapinterval state
# republishes {"val": "10"}; the manual trigger echoes on its status twin.
SNAPINTERVAL_SET_SUFFIX = "smarthome/mqtt/snapinterval"
SNAPINTERVAL_STATUS_SUFFIX = "status/smarthome/mqtt/snapinterval"
MANUAL_DETECTION_SET_SUFFIX = "alarm/triggered/objects/manual"
MANUAL_DETECTION_STATUS_SUFFIX = "status/alarm/triggered/objects/manual"

# Slack per burst beyond count*interval before giving up on frames.
BURST_FRAME_GRACE_S = 5.0
RATE_WINDOW_S = 3600.0
# Boundaries on what we echo back / persist from camera-derived arrays.
MAX_RESULT_OBJECTS = 20
MAX_NOTES_CHARS = 1000

# The agent's bounded final decisions and how they map onto incident
# status. notify_supervisor is a human hand-off: the incident goes to
# needs_human and the resolution string keeps the distinction.
RESOLUTION_DECISIONS = ("notify_supervisor", "resolved", "false_alarm", "needs_human")
_DECISION_TO_INCIDENT_STATUS = {
    "notify_supervisor": STATUS_NEEDS_HUMAN,
    "resolved": STATUS_RESOLVED,
    "false_alarm": STATUS_RESOLVED,
    "needs_human": STATUS_NEEDS_HUMAN,
}


class Publisher(Protocol):
    """One-way command path to the device (paho in production, fakes in tests)."""

    def publish(self, topic: str, payload: str) -> None: ...


class MqttPublisher:
    """Lazy-connecting paho publisher for actuation commands (QoS 1)."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is None:
            import paho.mqtt.client as mqtt

            client = mqtt.Client(
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                client_id=f"netops-alarm-actuation-{os.getpid()}",
            )
            client.username_pw_set(self._config.mqtt_user, self._config.mqtt_password)
            client.connect(self._config.broker_host, self._config.mqtt_port, keepalive=60)
            client.loop_start()
            self._client = client
        return self._client

    def publish(self, topic: str, payload: str) -> None:
        info = self._ensure_client().publish(topic, payload, qos=1)
        info.wait_for_publish(timeout=10.0)
        if info.rc != 0:  # pragma: no cover — needs a live broker to fail
            raise OSError(f"publish to {topic} failed with rc={info.rc}")


# Frame source: collect frames taken at/after start_ts until `want`
# arrive or the deadline passes. Injectable so tests never sleep.
FrameSource = Callable[..., list[dict[str, Any]]]


class Actuator:
    """Enforcement core: bounded, logged, fail-closed camera actuation.

    ``clock``/``sleep``/``frame_source`` are injectable for deterministic
    offline tests; production wiring uses wall clock and store polling.
    """

    def __init__(
        self,
        store: Store,
        config: Config,
        publisher: Publisher,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        frame_source: FrameSource | None = None,
    ) -> None:
        self._store = store
        self._config = config
        self._publisher = publisher
        self._clock = clock
        self._sleep = sleep
        self._frame_source = frame_source or self._poll_frames

    # -- shared enforcement helpers -----------------------------------------

    def _topic(self, suffix: str) -> str:
        return f"{self._config.topic_prefix}{suffix}"

    def _reject(
        self,
        *,
        incident_id: int | None,
        tool: str,
        arguments: dict[str, Any],
        reason: str,
        limit_name: str | None,
    ) -> dict[str, Any]:
        """Record a rejected request (MISSION.md: rejected attempts are
        logged with a reason, never silently dropped) and return it."""
        actuation_id = self._store.record_actuation(
            incident_id=incident_id,
            tool=tool,
            arguments=arguments,
            granted=False,
            ts=self._clock(),
            result={"reason": reason},
            limit_name=limit_name,
        )
        log.info("actuation rejected: %s (%s) — %s", tool, limit_name, reason)
        return {
            "status": "rejected",
            "reason": reason,
            "limit": limit_name,
            "actuation_id": actuation_id,
        }

    def _current_snap_interval(self, camera_id: str) -> int:
        """The target camera's normal interval: the retained state topic
        wins, config default is the fallback when no state event exists
        yet. Scoped to the target camera (P4) — a neighbour burst must
        restore the neighbour's interval, not the alarming camera's."""
        payload = self._store.latest_state_payload(
            SNAPINTERVAL_STATUS_SUFFIX, camera_id=camera_id
        )
        if payload is not None:
            val = payload.get("val")
            if val is not None:
                try:
                    return int(float(val))
                except (TypeError, ValueError):
                    pass
        return int(self._config.snap_interval_s)

    def _resolve_target_camera(
        self, requested: str | None, incident_camera: str
    ) -> str | None:
        """Resolve a burst's target camera to an MQTT id (P4).

        ``requested`` may be a logical fleet id (``CAM_2``) or an MQTT id
        (``155``); ``None`` (or empty) means the incident's own camera.
        Returns None when the configured fleet exists but does not contain
        the requested camera. With no fleet configured at all, any
        requested id is taken as an MQTT id — topics are built from the id
        alone, and the PoC must keep working without cameras.json.
        """
        if requested is None or not str(requested).strip():
            return incident_camera
        req = str(requested).strip()
        fleet = getattr(self._config, "cameras", None) or {}
        for cam_id, endpoint in fleet.items():
            if cam_id == req or str(getattr(endpoint, "mqtt_id", "")) == req:
                return str(endpoint.mqtt_id)
        if not fleet:
            return req
        return None

    def _poll_frames(
        self, *, start_ts: float, want: int, deadline: float,
        camera_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Default frame source: poll the store's snapshot rows (written by
        the capture layer, possibly in another process) until enough frames
        exist or the deadline passes. Camera-scoped (P4): a neighbour burst
        collects only the target camera's frames, never the alarming
        camera's heartbeats passing through the same store."""
        collected: list[dict[str, Any]] = []
        while True:
            collected = self._store.snapshots_since(start_ts, camera_id=camera_id)
            if len(collected) >= want or self._clock() >= deadline:
                return collected
            self._sleep(1.0)

    # -- tool 1: snapshot burst ----------------------------------------------

    def request_snapshot_burst(
        self,
        incident_id: int,
        count: int,
        interval_s: float,
        *,
        camera_id: str | None = None,
    ) -> dict[str, Any]:
        """Burst `count` frames `interval_s` apart, then restore the
        camera's normal snapinterval. Every rejection path logs a row.

        ``camera_id`` optionally aims the burst at another camera (P4
        neighbour bursts): a logical fleet id like ``CAM_2`` or an MQTT id
        like ``155``. Defaults to the incident's own camera.
        """
        cfg = self._config
        arguments = {
            "incident_id": incident_id,
            "count": count,
            "interval_s": interval_s,
            "camera_id": camera_id,
        }

        # 1. Bounds — config ceilings, checked before anything else.
        if not isinstance(count, int) or not 1 <= count <= cfg.burst_max_frames:
            return self._reject(
                incident_id=incident_id,
                tool=TOOL_SNAPSHOT_BURST,
                arguments=arguments,
                reason=f"count must be an integer in 1..{cfg.burst_max_frames}",
                limit_name="burst_count_bound",
            )
        if (
            not isinstance(interval_s, (int, float))
            or isinstance(interval_s, bool)
            or not cfg.burst_interval_min_s <= interval_s <= cfg.burst_interval_max_s
        ):
            return self._reject(
                incident_id=incident_id,
                tool=TOOL_SNAPSHOT_BURST,
                arguments=arguments,
                reason=(
                    f"interval_s must be in "
                    f"{cfg.burst_interval_min_s}..{cfg.burst_interval_max_s} seconds"
                ),
                limit_name="burst_interval_bound",
            )

        # 2. The incident must exist — bursts hang off real evidence.
        incident = self._store.get_incident(incident_id)
        if incident is None:
            return self._reject(
                incident_id=None,
                tool=TOOL_SNAPSHOT_BURST,
                arguments=arguments,
                reason=f"incident {incident_id} not found",
                limit_name="incident_not_found",
            )
        camera_id = self._resolve_target_camera(
            camera_id, str(incident["camera_id"])
        )
        if camera_id is None:
            return self._reject(
                incident_id=incident_id,
                tool=TOOL_SNAPSHOT_BURST,
                arguments=arguments,
                reason=(
                    f"camera {arguments['camera_id']!r} is not in the "
                    "configured fleet"
                ),
                limit_name="unknown_camera",
            )

        # 3. Lease: one burst in flight per camera, bounded by TTL.
        now = self._clock()
        held = self._store.latest_open_actuation(
            TOOL_SNAPSHOT_BURST,
            camera_id=camera_id,
            since_ts=now - cfg.burst_lease_ttl_s,
        )
        if held is not None:
            return self._reject(
                incident_id=incident_id,
                tool=TOOL_SNAPSHOT_BURST,
                arguments=arguments,
                reason=f"burst lease held by actuation #{held['id']}",
                limit_name="burst_lease",
            )

        # 4. Rate limit: granted bursts per (incident, camera) per rolling
        # hour — each incident gets its own budget on the same camera, and
        # a neighbour burst spends the target camera's budget (P4).
        recent = self._store.count_granted_actuations(
            TOOL_SNAPSHOT_BURST,
            camera_id=camera_id,
            since_ts=now - RATE_WINDOW_S,
            incident_id=incident_id,
        )
        if recent >= cfg.burst_max_per_hour:
            return self._reject(
                incident_id=incident_id,
                tool=TOOL_SNAPSHOT_BURST,
                arguments=arguments,
                reason=(
                    f"rate limit: at most {cfg.burst_max_per_hour} bursts per "
                    f"camera per hour ({recent} already granted)"
                ),
                limit_name="burst_rate_limit",
            )

        # 5. Granted — recorded BEFORE the device is touched, so even a
        #    crash mid-burst leaves an in-flight row (and its lease).
        actuation_id = self._store.record_actuation(
            incident_id=incident_id,
            camera_id=camera_id,
            tool=TOOL_SNAPSHOT_BURST,
            arguments=arguments,
            granted=True,
            ts=now,
        )

        previous_interval = self._current_snap_interval(camera_id)
        start_ts = now
        # For the incident's own camera this is byte-identical to
        # self._topic(...); for a neighbour burst it routes to the target.
        target_prefix = f"cameras/{camera_id}/"
        try:
            self._publisher.publish(
                f"{target_prefix}{SNAPINTERVAL_SET_SUFFIX}",
                json.dumps({"val": str(int(interval_s))}),
            )
        except Exception as exc:
            result = {
                "status": "failed",
                "error": f"could not set snapinterval: {exc}",
                "interval_restored": False,
            }
            self._store.complete_actuation(actuation_id, result=result)
            return {"status": "failed", "actuation_id": actuation_id, **result}

        frames: list[dict[str, Any]] = []
        error: str | None = None
        try:
            deadline = start_ts + min(
                count * float(interval_s) + BURST_FRAME_GRACE_S,
                cfg.burst_wait_max_s,
            )
            frames = self._frame_source(
                start_ts=start_ts, want=count, deadline=deadline,
                camera_id=camera_id,
            )
        except Exception as exc:  # collection failed — still restore below
            error = f"frame collection failed: {exc}"
        finally:
            # MISSION.md: restore the device's normal interval in finally.
            restored = True
            try:
                self._publisher.publish(
                    f"{target_prefix}{SNAPINTERVAL_SET_SUFFIX}",
                    json.dumps({"val": str(previous_interval)}),
                )
            except Exception as exc:
                restored = False
                error = (error or "") + f"; interval restore failed: {exc}"
                log.error("actuation %d: snapinterval restore FAILED: %s", actuation_id, exc)

        collected = len(frames)
        if error is not None:
            status = "failed"
        elif collected >= count:
            status = "completed"
        elif collected > 0:
            status = "partial"
        else:
            status = "timeout"
        result = {
            "status": status,
            "requested": count,
            "collected": collected,
            "frames": [
                {"path": str(f.get("path")), "ts": f.get("ts")} for f in frames
            ],
            "interval_before": previous_interval,
            "interval_restored": restored,
        }
        if error is not None:
            result["error"] = error
        self._store.complete_actuation(actuation_id, result=result)
        return {"status": status, "actuation_id": actuation_id, **result}

    # -- tool 2: manual detection ---------------------------------------------

    def run_manual_detection(self, incident_id: int) -> dict[str, Any]:
        """Trigger one manual object-detection pass and return its echo.

        One lease per incident: while a manual detection is in flight for
        the same incident, a second request is rejected and logged.
        """
        arguments = {"incident_id": incident_id}
        incident = self._store.get_incident(incident_id)
        if incident is None:
            return self._reject(
                incident_id=None,
                tool=TOOL_MANUAL_DETECTION,
                arguments=arguments,
                reason=f"incident {incident_id} not found",
                limit_name="incident_not_found",
            )
        camera_id = str(incident["camera_id"])
        now = self._clock()

        held = self._store.latest_open_actuation(
            TOOL_MANUAL_DETECTION,
            incident_id=incident_id,
            since_ts=now - self._config.manual_lease_ttl_s,
        )
        if held is not None:
            return self._reject(
                incident_id=incident_id,
                tool=TOOL_MANUAL_DETECTION,
                arguments=arguments,
                reason=f"manual detection lease held by actuation #{held['id']}",
                limit_name="manual_lease",
            )

        actuation_id = self._store.record_actuation(
            incident_id=incident_id,
            tool=TOOL_MANUAL_DETECTION,
            arguments=arguments,
            granted=True,
            ts=now,
        )
        try:
            self._publisher.publish(
                self._topic(MANUAL_DETECTION_SET_SUFFIX),
                json.dumps({"val": "movingobjects"}),
            )
        except Exception as exc:
            result = {"status": "failed", "error": f"could not trigger detection: {exc}"}
            self._store.complete_actuation(actuation_id, result=result)
            return {"status": "failed", "actuation_id": actuation_id, **result}

        echo = self._wait_for_detection_echo(
            camera_id=camera_id,
            start_ts=now,
            deadline=now + self._config.manual_detection_timeout_s,
        )
        if echo is None:
            result = {
                "status": "timeout",
                "objects": [],
                "note": (
                    "no detection_manual echo within "
                    f"{self._config.manual_detection_timeout_s}s"
                ),
            }
        else:
            decoded = echo.get("decoded")
            if isinstance(decoded, str):
                try:
                    decoded = json.loads(decoded)
                except json.JSONDecodeError:
                    decoded = None
            objects = []
            if isinstance(decoded, dict):
                raw_objects = decoded.get("objects")
                if isinstance(raw_objects, list):
                    objects = raw_objects[:MAX_RESULT_OBJECTS]
            result = {
                "status": "completed",
                "objects": objects,
                "echo_ts": echo.get("ts_recv"),
            }
        self._store.complete_actuation(actuation_id, result=result)
        return {"status": result["status"], "actuation_id": actuation_id, **result}

    def _wait_for_detection_echo(
        self, *, camera_id: str, start_ts: float, deadline: float
    ) -> dict[str, Any] | None:
        while True:
            events = self._store.events(
                kind=KIND_DETECTION_MANUAL, camera_id=camera_id, since=start_ts, limit=1
            )
            if events:
                return events[0]
            if self._clock() >= deadline:
                return None
            self._sleep(0.5)

    # -- tool 3: resolve incident ---------------------------------------------

    def resolve_incident(
        self, incident_id: int, decision: str, notes: str = ""
    ) -> dict[str, Any]:
        """Record the agent's bounded final decision on an incident."""
        notes = (notes or "")[:MAX_NOTES_CHARS]
        arguments = {"incident_id": incident_id, "decision": decision, "notes": notes}

        incident = self._store.get_incident(incident_id)
        if incident is None:
            return self._reject(
                incident_id=None,
                tool=TOOL_RESOLVE_INCIDENT,
                arguments=arguments,
                reason=f"incident {incident_id} not found",
                limit_name="incident_not_found",
            )
        if decision not in RESOLUTION_DECISIONS:
            return self._reject(
                incident_id=incident_id,
                tool=TOOL_RESOLVE_INCIDENT,
                arguments=arguments,
                reason=f"decision must be one of {list(RESOLUTION_DECISIONS)}",
                limit_name="invalid_decision",
            )

        now = self._clock()
        actuation_id = self._store.record_actuation(
            incident_id=incident_id,
            tool=TOOL_RESOLVE_INCIDENT,
            arguments=arguments,
            granted=True,
            ts=now,
        )
        incident_status = _DECISION_TO_INCIDENT_STATUS[decision]
        resolution = f"{decision}: {notes}" if notes else decision
        self._store.set_incident_status(
            incident_id, incident_status, ts=now, resolution=resolution
        )
        result = {
            "status": "recorded",
            "decision": decision,
            "incident_status": incident_status,
            "resolution": resolution,
        }
        self._store.complete_actuation(actuation_id, result=result)
        return {"status": "recorded", "actuation_id": actuation_id, **result}


def create_actuation_server(actuator: Actuator) -> FastMCP:
    """The actuation MCP server: three bounded tools over one Actuator."""
    mcp = FastMCP("netops-alarm-actuation")

    @mcp.tool
    def request_snapshot_burst(
        incident_id: int,
        count: int,
        interval_s: float,
        camera_id: str | None = None,
    ) -> dict[str, Any]:
        """Request a bounded snapshot burst for an incident: 1..burst_max_frames
        frames, interval_s seconds apart (1..60). The camera's normal snap
        interval is restored automatically afterwards. Rejected requests
        (lease held, rate limit, out-of-bounds arguments) return a reason
        and are logged; nothing here can exceed the configured ceilings.
        camera_id optionally aims the burst at another camera of the same
        floor plan — a logical id like CAM_2 or an MQTT id like 155; omit
        it to burst the incident's own camera."""
        return actuator.request_snapshot_burst(
            incident_id, count, interval_s, camera_id=camera_id
        )

    @mcp.tool
    def run_manual_detection(incident_id: int) -> dict[str, Any]:
        """Trigger one manual object-detection pass on the incident's camera
        and return the parsed detection array. One run per incident at a
        time; bounded wait for the camera's echo."""
        return actuator.run_manual_detection(incident_id)

    @mcp.tool
    def resolve_incident(incident_id: int, decision: str, notes: str = "") -> dict[str, Any]:
        """Record your final bounded decision on the incident: one of
        notify_supervisor | resolved | false_alarm | needs_human, with short
        notes. The decision is persisted on the incident and in the
        actuations audit trail. Call this before writing your conclusion."""
        return actuator.resolve_incident(incident_id, decision, notes)

    return mcp


__all__ = [
    "Actuator",
    "MqttPublisher",
    "Publisher",
    "create_actuation_server",
    "TOOL_SNAPSHOT_BURST",
    "TOOL_MANUAL_DETECTION",
    "TOOL_RESOLVE_INCIDENT",
    "RESOLUTION_DECISIONS",
    "SNAPINTERVAL_SET_SUFFIX",
    "SNAPINTERVAL_STATUS_SUFFIX",
    "MANUAL_DETECTION_SET_SUFFIX",
    "MANUAL_DETECTION_STATUS_SUFFIX",
]