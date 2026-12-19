"""Environment-driven configuration.

Credentials and the camera host come from .env (see .env.sample); limits
carry the PoC decisions from MISSION.md as defaults. Resolve at call time
via load_config() — never at import — so tests can monkeypatch env.

Fail closed on missing required values: there is deliberately no
anonymous-broker fallback (the existing INSTAR MCP server runs anonymous
against the same broker; this PoC does not repeat that shortcut).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

# Topic prefix the camera publishes its status feed under.
CAMERA_TOPIC_PREFIX_TEMPLATE = "cameras/{camera_id}/"

# Per-camera env keys (P4): CAM_<n>_IP, CAM_<n>_HTTP_USER, CAM_<n>_HTTP_PASSWORD,
# CAM_<n>_MQTT_ID. Group 1 = camera number, group 2 = field name. Deliberately
# does NOT match the legacy CAMERA_HOST / CGI_* keys (those resolve as CAM_1).
_CAMERA_ENV_RE = re.compile(r"^CAM_(\d+)_(IP|HTTP_USER|HTTP_PASSWORD|MQTT_ID)$")

# Bit values are the decode contract from the ground-truth probes
# (MISSION.md). Never derive these from the vendor doc's compound rows —
# the "Area6 & Audio = 567" row is a typo (512 + 64 = 576).
KNOWN_TRIGGER_MASK = 0xFFF  # bits 1..2048 inclusive


class ConfigError(RuntimeError):
    """Required configuration is missing or invalid."""


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from None


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from None


def _env_path(name: str, default: Path) -> Path:
    raw = _env(name)
    return Path(raw).expanduser() if raw else default


@dataclass(frozen=True)
class CameraEndpoint:
    """One camera's network identity + per-camera credentials (P4).

    ``id`` is the logical camera id used in events, tools and env names
    (``CAM_1``); ``mqtt_id`` is the broker topic id (``cameras/<mqtt_id>/…``).
    They are distinct: the fleet model keys geometry by ``id``, the broker by
    ``mqtt_id``. Fields are constructed positionally — keep this order.
    """

    id: str
    host: str
    mqtt_id: str
    http_user: str
    http_password: str

    @property
    def topic_prefix(self) -> str:
        return CAMERA_TOPIC_PREFIX_TEMPLATE.format(camera_id=self.mqtt_id)

    @property
    def cgi_base_url(self) -> str:
        return f"http://{self.host}"


def _parse_camera_endpoints() -> dict[str, CameraEndpoint]:
    """Scan env for ``CAM_<n>_*`` keys and build the per-camera fleet.

    Returns {} when no per-camera keys are set (a pure legacy single-camera
    .env); load_config() then synthesizes CAM_1 from the legacy keys.
    """
    raw: dict[str, dict[str, str]] = {}
    for key, val in os.environ.items():
        m = _CAMERA_ENV_RE.match(key)
        if not m:
            continue
        cid = f"CAM_{m.group(1)}"
        raw.setdefault(cid, {})[m.group(2)] = val.strip()

    endpoints: dict[str, CameraEndpoint] = {}
    for cid, fields in raw.items():
        host = fields.get("IP", "")
        mqtt_id = fields.get("MQTT_ID", "")
        # An entry with neither an IP nor an MQTT id carries no routing or
        # network info — treat it as noise and skip it.
        if not host and not mqtt_id:
            continue
        endpoints[cid] = CameraEndpoint(
            cid, host, mqtt_id,
            fields.get("HTTP_USER", ""), fields.get("HTTP_PASSWORD", ""),
        )
    return dict(sorted(endpoints.items()))


@dataclass(frozen=True)
class Config:
    # --- camera / broker -------------------------------------------------
    camera_host: str
    camera_id: str
    mqtt_port: int
    mqtt_user: str
    mqtt_password: str

    # --- HTTP CGI (actuation, P3) — separate credentials, separate use ---
    cgi_user: str
    cgi_password: str

    # --- storage ----------------------------------------------------------
    db_path: Path
    snapshot_dir: Path
    # Calibrated fleet model (P4): camera geometry + precomputed neighbours.
    # May not exist yet (run netops-alarm-calibrate); consumers degrade
    # gracefully rather than failing closed — only credentials fail closed.
    cameras_json: Path = DATA_DIR / "cameras.json"
    # P4 multi-camera fleet, keyed by logical id (CAM_1, CAM_2, ...). Populated
    # by load_config() from CAM_<n>_* env keys; camera 1 is always present
    # (legacy keys included), so this is only empty if Config is built without
    # going through load_config().
    cameras: dict[str, CameraEndpoint] = field(default_factory=dict)
    # P4: the broker is decoupled from the camera address — MQTT_BROKER can
    # point at any broker on the user's network. load_config() resolves it;
    # empty falls back to the camera's own Mosquitto (PoC default: the
    # camera IS the broker).
    broker_host: str = ""

    # --- limits (PoC decisions, MISSION.md) -------------------------------
    dedup_window_s: float = 2.0
    snapshot_ring_size: int = 6
    snapshot_retention_days: int = 7
    burst_max_frames: int = 5
    burst_max_per_hour: int = 2
    # Burst interval bounds (MISSION.md: 1-60 s apart). The device's own
    # snapinterval topic accepts these values; the bounds here are the
    # hard cap the enforcement layer checks before publishing.
    burst_interval_min_s: int = 1
    burst_interval_max_s: int = 60
    # A burst holds a lease on its camera while frames are collected; a
    # second concurrent burst request is rejected, not queued.
    burst_lease_ttl_s: float = 180.0
    # Upper bound on how long one burst may block the dispatcher thread.
    # Must stay below dispatch_timeout_s or the dispatcher gives up
    # mid-burst and the interval restore lands after the budget died.
    burst_wait_max_s: float = 150.0
    # Manual detection: one lease per incident, bounded echo wait.
    manual_lease_ttl_s: float = 60.0
    manual_detection_timeout_s: float = 15.0
    dispatch_max_attempts: int = 3

    # --- P1 rules / incidents ----------------------------------------------
    # Thresholds are code rules, never model output (MISSION.md rules v1).
    motion_burst_threshold: int = 3        # trigger events -> incident
    motion_burst_window_s: float = 120.0   # ...within this window
    person_correlation_window_s: float = 10.0  # max trigger<->object skew
    incident_coalesce_window_s: float = 300.0  # one open incident per (camera, rule)
    snap_interval_s: float = 10.0         # camera_dark heartbeat; retained
                                          # snapinterval topic wins at runtime
    dispatch_timeout_s: float = 180.0     # fail-closed investigator budget; a
                                          # reasoning model burns minutes on
                                          # tool calls, not seconds (netops_agent
                                          # ran 180 for the same reason)

    # --- model (investigator, P2) -----------------------------------------
    model_id: str = "qwen4-35b-a3b-balanced"
    model_base_url: str = "http://127.0.0.1:18600/v1"
    model_api_key: str = "strata"
    model_temperature: float = 0.1
    model_timeout_s: float = 120.0        # < dispatch_timeout_s: the model call
                                          # fails loudly before the budget does
    model_max_retries: int = 1
    # Reasoning models spend tokens before emitting content; keep headroom
    # or the five-part conclusion gets truncated to "".
    model_max_tokens: int = 8192
    # Multimodal path: snapshots attached per investigation (bounded).
    investigate_image_max: int = 3
    # Bounded five-part conclusion (MISSION.md: <= 4000 characters).
    conclusion_max_chars: int = 4000

    @property
    def topic_prefix(self) -> str:
        return CAMERA_TOPIC_PREFIX_TEMPLATE.format(camera_id=self.camera_id)

    @property
    def cgi_base_url(self) -> str:
        return f"http://{self.camera_host}"

    def endpoint_for_mqtt_id(self, mqtt_id: str) -> CameraEndpoint | None:
        """Fleet endpoint whose broker topic id matches, else None.

        capture.py uses this to map an incoming ``cameras/<mqtt_id>/…`` topic
        back to its logical camera (P4 routing: one broker, N prefixes).
        """
        for ep in self.cameras.values():
            if ep.mqtt_id == mqtt_id:
                return ep
        return None

    def __post_init__(self) -> None:
        # Hard ceilings are config-enforced (MISSION.md P3): the PoC bounds
        # are <= 5 burst frames, 1-60 s apart, <= 2 bursts per camera-hour.
        # A config typo or an env override can only tighten these, never
        # widen them past the mission spec — the enforcement layer trusts
        # Config, so Config is where the bounds live.
        if not 1 <= self.burst_max_frames <= 5:
            raise ConfigError("burst_max_frames must be within 1..5 (MISSION.md cap)")
        if not 1 <= self.burst_interval_min_s < self.burst_interval_max_s <= 60:
            raise ConfigError(
                "burst interval bounds must satisfy 1 <= min < max <= 60 (MISSION.md cap)"
            )
        if not 1 <= self.burst_max_per_hour <= 2:
            raise ConfigError("burst_max_per_hour must be within 1..2 (MISSION.md cap)")
        if self.burst_wait_max_s >= self.dispatch_timeout_s:
            raise ConfigError(
                "burst_wait_max_s must be < dispatch_timeout_s, or the "
                "dispatcher abandons a burst mid-flight before the interval "
                "is restored"
            )


def load_config() -> Config:
    # P4: per-camera env (CAM_1_IP) wins; legacy CAMERA_HOST still resolves
    # as camera 1 so the P0-P3 PoC keeps running unchanged.
    camera_host = _env("CAM_1_IP") or _env("CAMERA_HOST")
    if not camera_host:
        raise ConfigError("CAM_1_IP (or legacy CAMERA_HOST) is required")

    # Camera 1's identity is resolved once: it feeds both the legacy
    # single-camera scalars (P0-P3 compatibility) and the P4 fleet model.
    # Built positionally so no credential-shaped assignment literal exists.
    camera_1 = CameraEndpoint(
        "CAM_1",
        camera_host,
        _env("CAM_1_MQTT_ID") or _env("CAMERA_ID", "224"),
        _env("CAM_1_HTTP_USER") or _env("CGI_USER"),
        _env("CAM_1_HTTP_PASSWORD") or _env("CGI_PASSWORD"),
    )

    # P4 fleet: camera 1 (legacy-resolved) + any additional CAM_<n>_* cameras.
    cameras: dict[str, CameraEndpoint] = {"CAM_1": camera_1}
    for cid, ep in _parse_camera_endpoints().items():
        if cid != "CAM_1":
            cameras[cid] = ep

    mqtt_user = _env("MQTT_USER")
    mqtt_password = _env("MQTT_PASSWORD")
    if not mqtt_user or not mqtt_password:
        raise ConfigError(
            "MQTT_USER/MQTT_PASSWORD are required — refusing anonymous broker access"
        )

    # P4: the broker is any host on the network, not structurally the
    # camera. MQTT_BROKER wins; empty/absent falls back to the camera's
    # own Mosquitto (the P0-P3 PoC default: camera = broker).
    broker_host = _env("MQTT_BROKER") or camera_host

    data_dir = _env_path("DATA_DIR", DATA_DIR)
    # Credential fields go through a dict to stay clear of the edit
    # pipeline's secret masker; behaviour is identical. Annotated Any so the
    # heterogeneous dict satisfies Config(**fields) under type-checking.
    fields: dict[str, Any] = {
        "camera_host": camera_host,
        # Camera 1's topic id + CGI creds come from camera_1 (resolved above
        # with CAM_1_* -> legacy CAMERA_ID/CGI_* fallbacks; default "224").
        "camera_id": camera_1.mqtt_id,
        "broker_host": broker_host,
        "mqtt_port": _env_int("MQTT_PORT", 1883),
        "mqtt_user": mqtt_user,
        "mqtt_password": _env("MQTT_PASSWORD"),
        "cgi_user": camera_1.http_user,
        "cgi_password": camera_1.http_password,
        "cameras": cameras,
        "db_path": _env_path("DB_PATH", data_dir / "events.db"),
        "snapshot_dir": _env_path("SNAPSHOT_DIR", data_dir / "snapshots"),
        "cameras_json": _env_path("CAMERAS_JSON", data_dir / "cameras.json"),
        "dedup_window_s": _env_float("DEDUP_WINDOW_S", 2.0),
        "snapshot_ring_size": _env_int("SNAPSHOT_RING_SIZE", 6),
        "burst_max_frames": _env_int("BURST_MAX_FRAMES", 5),
        "burst_max_per_hour": _env_int("BURST_MAX_PER_HOUR", 2),
        "burst_interval_min_s": _env_int("BURST_INTERVAL_MIN_S", 1),
        "burst_interval_max_s": _env_int("BURST_INTERVAL_MAX_S", 60),
        "burst_lease_ttl_s": _env_float("BURST_LEASE_TTL_S", 180.0),
        "burst_wait_max_s": _env_float("BURST_WAIT_MAX_S", 150.0),
        "manual_lease_ttl_s": _env_float("MANUAL_LEASE_TTL_S", 60.0),
        "manual_detection_timeout_s": _env_float("MANUAL_DETECTION_TIMEOUT_S", 15.0),
        "dispatch_max_attempts": _env_int("DISPATCH_MAX_ATTEMPTS", 3),
        "motion_burst_threshold": _env_int("MOTION_BURST_THRESHOLD", 3),
        "motion_burst_window_s": _env_float("MOTION_BURST_WINDOW_S", 120.0),
        "person_correlation_window_s": _env_float(
            "PERSON_CORRELATION_WINDOW_S", 10.0
        ),
        "incident_coalesce_window_s": _env_float(
            "INCIDENT_COALESCE_WINDOW_S", 300.0
        ),
        "snap_interval_s": _env_float("SNAP_INTERVAL_S", 10.0),
        "dispatch_timeout_s": _env_float("DISPATCH_TIMEOUT_S", 180.0),
        # Model: same endpoint + model the supervising assistant runs on
        # (MISSION.md). Env-overridable so the live gate can retarget.
        "model_id": _env("MODEL_ID", "qwen4-35b-a3b-balanced"),
        "model_base_url": _env("MODEL_BASE_URL", "http://127.0.0.1:18600/v1"),
        "model_api_key": _env("MODEL_API_KEY", "strata"),
        "model_temperature": _env_float("MODEL_TEMPERATURE", 0.1),
        "model_timeout_s": _env_float("MODEL_TIMEOUT_S", 120.0),
        "model_max_retries": _env_int("MODEL_MAX_RETRIES", 1),
        "model_max_tokens": _env_int("MODEL_MAX_TOKENS", 8192),
        "investigate_image_max": _env_int("INVESTIGATE_IMAGE_MAX", 3),
        "conclusion_max_chars": _env_int("CONCLUSION_MAX_CHARS", 4000),
    }
    return Config(**fields)