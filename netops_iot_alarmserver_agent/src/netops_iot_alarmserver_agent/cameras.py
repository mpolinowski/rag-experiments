"""Camera fleet model + geometry (P4).

Distills a calibrated floor plan into ``cameras.json`` and provides the
runtime lookups the agent needs for vicinity-based rediscovery:

* nearest neighbours by **normalized** pixel distance (resolution-independent,
  pure arithmetic — no model, no ML; MISSION.md P4),
* ``cameras/<mqtt_id>/…`` topic prefix -> logical ``camera_id`` routing,
* heading-based burst-order ranking (a **tiebreaker only**, never a gate),
* a compact context summary for the agent prompt.

Raw pixels and the floor-plan image are calibration-time concerns only; at
runtime the agent reasons over this model, never over the plan.

Heading convention: compass bearing in degrees, ``0`` = north (image up, -y),
``90`` = east (+x), ``180`` = south (+y), ``270`` = west (-x).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

SCHEMA_VERSION = 1

# PoC adjacency defaults (MISSION.md). Production replaces the cutoff
# heuristic with user-defined camera groups (zones/rooms).
DEFAULT_NEIGHBOR_CUTOFF = 0.35  # normalized distance; beyond -> not a neighbor
DEFAULT_MAX_NEIGHBORS = 2

PROVENANCE_AUTO = "auto_extracted"
PROVENANCE_CONFIRMED = "user_confirmed"


class CameraSpec(BaseModel):
    """One calibrated camera."""

    id: str  # logical id used in events, tool args and env var names (e.g. "CAM_1")
    mqtt_id: str  # broker topic id: cameras/<mqtt_id>/…
    position_norm: list[float]  # [x, y] in the unit square (x/width, y/height)
    heading_deg: float = 0.0  # lens direction; tiebreaker only, never a gate
    fov_deg: float = 90.0  # assumed unless the camera reports it
    neighbors: list[str] = Field(default_factory=list)  # derived; stored for lookup
    provenance: str = PROVENANCE_AUTO  # auto_extracted | user_confirmed

    @field_validator("id", "mqtt_id")
    @classmethod
    def _nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must be a non-empty string")
        return v.strip()

    @field_validator("position_norm")
    @classmethod
    def _pos_pair(cls, v: list[float]) -> list[float]:
        if len(v) != 2:
            raise ValueError("position_norm must be [x, y]")
        return [float(v[0]), float(v[1])]

    @field_validator("provenance")
    @classmethod
    def _known_provenance(cls, v: str) -> str:
        if v not in (PROVENANCE_AUTO, PROVENANCE_CONFIRMED):
            raise ValueError(f"provenance must be one of "
                             f"{PROVENANCE_AUTO!r}, {PROVENANCE_CONFIRMED!r}")
        return v


class CameraFleet(BaseModel):
    """The calibrated camera fleet — the on-disk ``cameras.json`` document."""

    schema_version: int = SCHEMA_VERSION
    floorplan: str = ""  # path to the plan the positions came from (provenance)
    calibrated_at: str = ""  # ISO date of the last calibration
    image_px: list[int] = Field(default_factory=lambda: [1920, 1080])
    cameras: list[CameraSpec] = Field(default_factory=list)

    @field_validator("image_px")
    @classmethod
    def _image_px(cls, v: list[int]) -> list[int]:
        if len(v) != 2 or v[0] <= 0 or v[1] <= 0:
            raise ValueError("image_px must be [width, height] with positive ints")
        return [int(v[0]), int(v[1])]

    # --- lookups ------------------------------------------------------------

    def camera_by_id(self, camera_id: str) -> CameraSpec | None:
        for cam in self.cameras:
            if cam.id == camera_id:
                return cam
        return None

    def camera_by_mqtt_id(self, mqtt_id: str) -> CameraSpec | None:
        """Resolve an incoming ``cameras/<mqtt_id>/…`` topic prefix to a camera."""
        for cam in self.cameras:
            if cam.mqtt_id == mqtt_id:
                return cam
        return None

    def ids(self) -> list[str]:
        return [cam.id for cam in self.cameras]


# --- geometry -----------------------------------------------------------------


def normalize_position(x_px: float, y_px: float, image_px: list[int]) -> list[float]:
    """Pixel coords -> unit-square coords, so re-scans at other resolutions
    don't shift distances (MISSION.md P4)."""
    w, h = image_px
    if w <= 0 or h <= 0:
        raise ValueError("image_px dimensions must be positive")
    return [x_px / w, y_px / h]


def pairwise_distance(a: CameraSpec, b: CameraSpec) -> float:
    """Euclidean distance between two normalized positions."""
    ax, ay = a.position_norm
    bx, by = b.position_norm
    return math.hypot(ax - bx, ay - by)


def _bearing_deg(src: list[float], dst: list[float]) -> float:
    """Compass bearing from ``src`` to ``dst`` (0=N/up, 90=E/+x), image coords."""
    dx = dst[0] - src[0]
    dy = dst[1] - src[1]  # image y grows downward, so "south"
    angle = math.degrees(math.atan2(dx, -dy))
    return angle % 360.0


def _angular_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def compute_neighbors(
    fleet: CameraFleet,
    *,
    cutoff: float = DEFAULT_NEIGHBOR_CUTOFF,
    max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
) -> CameraFleet:
    """Fill every camera's ``neighbors`` list (returned as a new fleet).

    Nearest-first by normalized distance, keeping at most ``max_neighbors``
    and dropping anything farther than ``cutoff``. Stored on the model so
    runtime rediscovery is a lookup, not a recompute (MISSION.md P4).
    """
    result = fleet.model_copy(deep=True)
    for cam in result.cameras:
        others = [o for o in result.cameras if o.id != cam.id]
        ranked = sorted(others, key=lambda o: pairwise_distance(cam, o))
        kept = [o.id for o in ranked if pairwise_distance(cam, o) <= cutoff]
        cam.neighbors = kept[:max_neighbors]
    return result


def neighbors_of(fleet: CameraFleet, camera_id: str) -> list[CameraSpec]:
    """The stored neighbors of ``camera_id``, in stored order."""
    cam = fleet.camera_by_id(camera_id)
    if cam is None:
        return []
    out = []
    for nid in cam.neighbors:
        neighbor = fleet.camera_by_id(nid)
        if neighbor is not None:
            out.append(neighbor)
    return out


def rank_neighbors_by_heading(fleet: CameraFleet, camera_id: str) -> list[CameraSpec]:
    """Order ``camera_id``'s neighbors for burst attempts (tiebreaker only).

    Prefers neighbors whose lens heading most directly faces the alarming
    camera — they are watching the area the subject was last seen in. This
    only reorders; every neighbor within the cutoff stays a candidate. A
    heading from a single frame is unreliable, so this is never a hard gate
    (MISSION.md P4).
    """
    cam = fleet.camera_by_id(camera_id)
    neighbors = neighbors_of(fleet, camera_id)
    if cam is None:
        return neighbors

    def score(n: CameraSpec) -> tuple[float, str]:
        bearing = _bearing_deg(n.position_norm, cam.position_norm)
        return (_angular_diff(n.heading_deg, bearing), n.id)

    return sorted(neighbors, key=score)


def summary_for_context(fleet: CameraFleet) -> list[dict[str, Any]]:
    """Compact per-camera summary for the agent prompt (id, mqtt_id,
    neighbors, heading). Full geometry stays behind a tool, not the prompt
    (MISSION.md P4)."""
    return [
        {
            "id": cam.id,
            "mqtt_id": cam.mqtt_id,
            "neighbors": list(cam.neighbors),
            "heading_deg": cam.heading_deg,
            "provenance": cam.provenance,
        }
        for cam in fleet.cameras
    ]


# --- credential env var mapping ----------------------------------------------


def env_var_names(camera_id: str) -> dict[str, str]:
    """The ``.env`` variable names that hold one camera's credentials.

    Camera-first naming globs cleanly (``CAM_*_IP``). Secrets live only in
    ``.env``; the agent validates that required vars exist and never types
    or echoes a value (MISSION.md P4).
    """
    cid = camera_id.strip()
    return {
        "ip": f"{cid}_IP",
        "http_user": f"{cid}_HTTP_USER",
        "http_password": f"{cid}_HTTP_PASSWORD",
        "mqtt_id": f"{cid}_MQTT_ID",
    }


# --- persistence ----------------------------------------------------------------


def load_fleet(path: Path | str) -> CameraFleet:
    """Read and validate ``cameras.json``. Raises on missing/invalid files."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"cameras.json not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return CameraFleet.model_validate(data)


def save_fleet(fleet: CameraFleet, path: Path | str) -> Path:
    """Write ``cameras.json`` (gitignored; installation-specific)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(fleet.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return p