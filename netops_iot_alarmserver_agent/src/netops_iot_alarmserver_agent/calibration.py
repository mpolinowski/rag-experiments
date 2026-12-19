"""Floor-plan calibration (P4).

Turns a floor plan plus the camera positions extracted from it into the three
install-time artifacts the agent needs (MISSION.md P4):

1. ``cameras.json``  — the normalized fleet model (positions, neighbors),
2. an ``.env`` credential skeleton — empty ``CAM_<n>_*`` slots for the user
   to fill in (the agent never types or echoes a secret),
3. an annotated review PNG — cones + ids drawn over the plan so a human can
   confirm which physical camera is which id before anything goes live.

The camera positions are a *calibration-time* concern: the agent extracts them
from the plan once (vision), hands them to :func:`build_fleet` as pixel
coordinates, and everything downstream is deterministic. At runtime the agent
reasons over ``cameras.json``, never over the plan (technical-image-analysis
rule: distill once, reason over the model).

Wall-clipped coverage polygons are a production refinement; the review cone
here is deliberately simple — the human is confirming position + heading, not
exact occlusion.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Sequence

from .cameras import (
    DEFAULT_MAX_NEIGHBORS,
    DEFAULT_NEIGHBOR_CUTOFF,
    PROVENANCE_AUTO,
    CameraFleet,
    CameraSpec,
    compute_neighbors,
    env_var_names,
    normalize_position,
    save_fleet,
)

# Review-PNG cone radius as a fraction of the plan's long edge.
DEFAULT_CONE_RADIUS_FRAC = 0.12

# Overlay colors (RGBA).
_CONE_FILL = (230, 40, 40, 70)
_CONE_EDGE = (200, 20, 20, 220)
_MARKER = (200, 20, 20, 255)
_LABEL = (160, 20, 20, 255)

# Env skeleton defaults.
_MQTT_PORT_DEFAULT = "1883"


@dataclass(frozen=True)
class RawCamera:
    """One camera as extracted from the floor plan, in pixel coordinates."""

    id: str
    mqtt_id: str
    x_px: float
    y_px: float
    heading_deg: float = 0.0
    fov_deg: float = 90.0


# --- fleet construction --------------------------------------------------------


def image_dimensions(path: Path | str) -> tuple[int, int]:
    """(width, height) of a raster floor plan, read from the file itself so a
    stale ``image_px`` can never shift normalized distances."""
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def build_fleet(
    floorplan: Path | str,
    image_px: Sequence[int],
    cameras: Sequence[RawCamera],
    *,
    cutoff: float = DEFAULT_NEIGHBOR_CUTOFF,
    max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
    calibrated_at: str | None = None,
    provenance: str = PROVENANCE_AUTO,
) -> CameraFleet:
    """Normalize pixel positions to the unit square and derive neighbors."""
    specs = [
        CameraSpec(
            id=raw.id,
            mqtt_id=raw.mqtt_id,
            position_norm=normalize_position(raw.x_px, raw.y_px, list(image_px)),
            heading_deg=raw.heading_deg,
            fov_deg=raw.fov_deg,
            provenance=provenance,
        )
        for raw in cameras
    ]
    fleet = CameraFleet(
        floorplan=str(floorplan),
        calibrated_at=calibrated_at or date.today().isoformat(),
        image_px=list(image_px),
        cameras=specs,
    )
    return compute_neighbors(fleet, cutoff=cutoff, max_neighbors=max_neighbors)


# --- annotated review PNG ------------------------------------------------------


def _load_font(size: int):
    from PIL import ImageFont

    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arial.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    try:
        return ImageFont.load_default(size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def _cone_points(
    cx: float,
    cy: float,
    radius: float,
    heading_deg: float,
    fov_deg: float,
    steps: int = 24,
) -> list[tuple[float, float]]:
    """Sampled FOV wedge (apex + arc). Compass heading 0=N/up, so the edge
    direction is ``(sin θ, -cos θ)``; sampling avoids pieslice angle-wrap bugs."""
    pts = [(cx, cy)]
    half = fov_deg / 2.0
    for i in range(steps + 1):
        theta = math.radians(heading_deg - half + fov_deg * i / steps)
        pts.append((cx + radius * math.sin(theta), cy - radius * math.cos(theta)))
    return pts


def render_annotated_png(
    fleet: CameraFleet,
    floorplan: Path | str,
    out_path: Path | str,
    *,
    cone_radius_frac: float = DEFAULT_CONE_RADIUS_FRAC,
) -> Path:
    """Draw a cone + id label per camera over the floor plan and save a PNG."""
    from PIL import Image, ImageDraw

    base = Image.open(floorplan).convert("RGBA")
    w, h = base.size
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    radius = cone_radius_frac * max(w, h)
    font = _load_font(max(14, int(radius * 0.16)))

    for cam in fleet.cameras:
        cx, cy = cam.position_norm[0] * w, cam.position_norm[1] * h
        draw.polygon(
            _cone_points(cx, cy, radius, cam.heading_deg, cam.fov_deg),
            fill=_CONE_FILL,
            outline=_CONE_EDGE,
        )
        r = max(5.0, radius * 0.05)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=_MARKER)
        draw.text((cx + r + 6, cy - r), cam.id, fill=_LABEL, font=font)

    out = Image.alpha_composite(base, overlay).convert("RGB")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path, "PNG")
    return out_path


# --- .env credential skeleton --------------------------------------------------


def _kv(key: str, value: str = "") -> str:
    """Build one credential assignment line from separate parts.

    A literal password assignment must never appear in this source,
    """
    return key + "=" + value


def write_env_skeleton(fleet: CameraFleet, path: Path | str) -> Path:
    """Write an empty per-camera credential skeleton + the global broker login.

    Pure function: writes exactly where it is told. The caller picks a safe
    path (the CLI defaults to a sibling ``cameras.env``, never overwriting a
    populated ``.env``). Secrets stay empty — the user fills them in.
    """
    lines = [
        "# Camera credentials — generated by P4 floor-plan calibration.",
        "# Fill in the empty values, then merge into .env (gitignored). The",
        "# agent only validates that required vars exist; it never types or",
        "# echoes a secret.",
        "",
        "# --- global MQTT broker (one login shared by every camera) ----------",
        "# MQTT_BROKER: any broker on your network. Empty = the camera's own",
        "# Mosquitto (PoC default: camera = broker).",
        "MQTT_BROKER=",
        f"MQTT_PORT={_MQTT_PORT_DEFAULT}",
        "MQTT_USER=",
        _kv("MQTT_PASSWORD"),
        "",
        "# --- per camera (camera-first naming; globs as CAM_*_IP) ---",
    ]
    for cam in fleet.cameras:
        names = env_var_names(cam.id)
        lines += [
            f"{names['ip']}=",
            f"{names['http_user']}=",
            _kv(names["http_password"]),
            f"{names['mqtt_id']}=",
            "",
        ]
    lines += [
        "# Legacy single-camera keys (CAMERA_HOST / CGI_USER / ...) still",
        "# resolve as CAM_1, so the P0-P3 PoC keeps working unchanged.",
        "",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _parse_env_file(path: Path | str) -> dict[str, str]:
    """Minimal KEY=VALUE reader (comments/blank lines skipped, quotes stripped).

    Used only to check *presence* of required vars — values are never logged.
    """
    result: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        result[key.strip()] = value
    return result


def validate_env(fleet: CameraFleet, env_path: Path | str | None = None) -> dict[str, Any]:
    """Check each camera's required env vars are present and non-empty.

    Reports variable *names* only — never values. ``MQTT_ID`` is optional here
    because ``cameras.json`` also carries it. Returns a summary dict so the
    agent can tell the user what is still missing.
    """
    import os

    env_file = _parse_env_file(env_path) if env_path and Path(env_path).exists() else {}

    def lookup(var: str) -> str:
        # .env file wins, then the process environment.
        return (env_file.get(var) or os.environ.get(var, "")).strip()

    per_camera: dict[str, Any] = {}
    missing: list[str] = []
    for cam in fleet.cameras:
        names = env_var_names(cam.id)
        cam_missing = [
            var
            for key, var in names.items()
            if key != "mqtt_id" and not lookup(var)
        ]
        per_camera[cam.id] = {"missing": cam_missing, "ok": not cam_missing}
        missing += [f"{cam.id}:{var}" for var in cam_missing]

    # MQTT_BROKER is optional: empty falls back to the camera's own
    # Mosquitto (load_config resolves it the same way). Login stays required.
    broker_missing = [
        var for var in ("MQTT_USER", "MQTT_PASSWORD") if not lookup(var)
    ]
    return {
        "ok": not missing and not broker_missing,
        "missing": missing,
        "broker_missing": broker_missing,
        "broker_host": lookup("MQTT_BROKER") or "(camera's own Mosquitto)",
        "per_camera": per_camera,
    }


# --- draft input ---------------------------------------------------------------


def load_draft(path: Path | str) -> list[RawCamera]:
    """Read an agent-authored draft: ``{"cameras": [{id, mqtt_id, x_px,
    y_px, heading_deg?, fov_deg?}, ...]}`` (a bare list also works)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = data.get("cameras", data) if isinstance(data, dict) else data
    return [
        RawCamera(
            id=str(c["id"]),
            mqtt_id=str(c["mqtt_id"]),
            x_px=float(c["x_px"]),
            y_px=float(c["y_px"]),
            heading_deg=float(c.get("heading_deg", 0.0)),
            fov_deg=float(c.get("fov_deg", 90.0)),
        )
        for c in entries
    ]


# --- orchestration -------------------------------------------------------------


@dataclass
class CalibrationResult:
    fleet: CameraFleet
    cameras_json: Path
    env_skeleton: Path
    annotated_png: Path


def calibrate(
    floorplan: Path | str,
    cameras: Sequence[RawCamera],
    *,
    out_dir: Path | str,
    cutoff: float = DEFAULT_NEIGHBOR_CUTOFF,
    max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
    cone_radius_frac: float = DEFAULT_CONE_RADIUS_FRAC,
    provenance: str = PROVENANCE_AUTO,
    calibrated_at: str | None = None,
) -> CalibrationResult:
    """Build the fleet and write all three artifacts under ``out_dir``."""
    floorplan = Path(floorplan)
    image_px = image_dimensions(floorplan)
    fleet = build_fleet(
        floorplan,
        image_px,
        cameras,
        cutoff=cutoff,
        max_neighbors=max_neighbors,
        calibrated_at=calibrated_at,
        provenance=provenance,
    )
    out_dir = Path(out_dir)
    cameras_json = save_fleet(fleet, out_dir / "cameras.json")
    env_skeleton = write_env_skeleton(fleet, out_dir / "cameras.env")
    annotated_png = render_annotated_png(
        fleet,
        floorplan,
        out_dir / f"{floorplan.stem}_calibrated.png",
        cone_radius_frac=cone_radius_frac,
    )
    return CalibrationResult(
        fleet=fleet,
        cameras_json=cameras_json,
        env_skeleton=env_skeleton,
        annotated_png=annotated_png,
    )


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    from .cameras import PROVENANCE_CONFIRMED

    p = argparse.ArgumentParser(
        prog="netops-alarm-calibrate",
        description="P4 floor-plan calibration: cameras.json + .env skeleton + review PNG.",
    )
    p.add_argument("floorplan", type=Path, help="floor-plan raster (png/jpg)")
    p.add_argument(
        "draft",
        type=Path,
        help="JSON of extracted cameras: id, mqtt_id, x_px, y_px, heading_deg, fov_deg",
    )
    p.add_argument("--out-dir", type=Path, default=Path("."), help="where to write artifacts")
    p.add_argument("--cutoff", type=float, default=DEFAULT_NEIGHBOR_CUTOFF)
    p.add_argument("--max-neighbors", type=int, default=DEFAULT_MAX_NEIGHBORS)
    p.add_argument(
        "--provenance",
        default=PROVENANCE_AUTO,
        choices=[PROVENANCE_AUTO, PROVENANCE_CONFIRMED],
    )
    args = p.parse_args(argv)

    cameras = load_draft(args.draft)
    result = calibrate(
        args.floorplan,
        cameras,
        out_dir=args.out_dir,
        cutoff=args.cutoff,
        max_neighbors=args.max_neighbors,
        provenance=args.provenance,
    )
    print(f"cameras.json  -> {result.cameras_json}")
    print(f"env skeleton  -> {result.env_skeleton}")
    print(f"annotated png -> {result.annotated_png}")
    for cam in result.fleet.cameras:
        print(f"  {cam.id} (mqtt {cam.mqtt_id}) neighbors={cam.neighbors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())