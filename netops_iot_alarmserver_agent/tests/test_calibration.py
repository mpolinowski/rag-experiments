"""P4 calibration tool tests.

Floor plan + extracted camera specs -> cameras.json + .env skeleton + annotated
review PNG. A small synthetic floor plan (built with Pillow) keeps these tests
hermetic — no dependence on the real JPEG, and no real credentials anywhere.
"""

from __future__ import annotations

import json

import pytest
from PIL import Image, ImageDraw

from netops_iot_alarmserver_agent.calibration import (
    RawCamera,
    build_fleet,
    calibrate,
    image_dimensions,
    load_draft,
    render_annotated_png,
    validate_env,
    write_env_skeleton,
)
from netops_iot_alarmserver_agent.cameras import PROVENANCE_AUTO, load_fleet

# Two cameras on a 400x300 plan. Normalized distance is exactly 0.5, so the
# default cutoff (0.35) leaves them unlinked; a 0.6 cutoff links them.
CAMS = [
    RawCamera(id="CAM_1", mqtt_id="155", x_px=100, y_px=150, heading_deg=270, fov_deg=90),
    RawCamera(id="CAM_2", mqtt_id="224", x_px=300, y_px=150, heading_deg=0, fov_deg=90),
]


@pytest.fixture
def floorplan(tmp_path):
    """A 400x300 synthetic plan: light background, dark border walls."""
    path = tmp_path / "plan.png"
    im = Image.new("RGB", (400, 300), (240, 240, 235))
    ImageDraw.Draw(im).rectangle([20, 20, 380, 280], outline=(40, 40, 40), width=3)
    im.save(path)
    return path


# --- geometry ------------------------------------------------------------------


def test_image_dimensions_reads_plan(floorplan):
    assert image_dimensions(floorplan) == (400, 300)


def test_build_fleet_normalizes_positions(floorplan):
    fleet = build_fleet(floorplan, (400, 300), CAMS)
    cam1, cam2 = fleet.cameras
    assert cam1.position_norm == pytest.approx([0.25, 0.5])
    assert cam2.position_norm == pytest.approx([0.75, 0.5])
    assert fleet.image_px == [400, 300]
    assert fleet.floorplan == str(floorplan)
    assert fleet.calibrated_at  # stamped, non-empty


def test_build_fleet_stamps_provenance(floorplan):
    fleet = build_fleet(floorplan, (400, 300), CAMS, provenance=PROVENANCE_AUTO)
    assert all(c.provenance == PROVENANCE_AUTO for c in fleet.cameras)


def test_build_fleet_default_cutoff_excludes_distant(floorplan):
    # Normalized distance 0.5 > default cutoff 0.35 -> no neighbors.
    fleet = build_fleet(floorplan, (400, 300), CAMS)
    assert fleet.cameras[0].neighbors == []
    assert fleet.cameras[1].neighbors == []


def test_build_fleet_wide_cutoff_links_both(floorplan):
    fleet = build_fleet(floorplan, (400, 300), CAMS, cutoff=0.6)
    assert fleet.cameras[0].neighbors == ["CAM_2"]
    assert fleet.cameras[1].neighbors == ["CAM_1"]


# --- annotated review PNG ------------------------------------------------------


def test_render_annotated_png_valid_and_same_size(floorplan, tmp_path):
    fleet = build_fleet(floorplan, (400, 300), CAMS)
    out = tmp_path / "annotated.png"
    render_annotated_png(fleet, floorplan, out)
    assert out.exists()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"  # PNG magic
    with Image.open(out) as im:
        assert im.size == (400, 300)
        assert im.mode == "RGB"


def test_render_annotated_png_drew_markers(floorplan, tmp_path):
    fleet = build_fleet(floorplan, (400, 300), CAMS)
    out = tmp_path / "annotated.png"
    render_annotated_png(fleet, floorplan, out)
    with Image.open(out) as im:
        data = im.convert("RGB").tobytes()
    red = sum(
        1
        for i in range(0, len(data), 3)
        if data[i] > 150 and data[i + 1] < 100 and data[i + 2] < 100
    )
    assert red > 0  # cones / position markers were actually drawn


# --- .env credential skeleton --------------------------------------------------


def test_write_env_skeleton_has_empty_per_camera_slots(floorplan, tmp_path):
    fleet = build_fleet(floorplan, (400, 300), CAMS)
    env_path = tmp_path / "cameras.env"
    write_env_skeleton(fleet, env_path)
    text = env_path.read_text()
    for var in (
        "CAM_1_IP=", "CAM_1_HTTP_USER=", "CAM_1_HTTP_PASSWORD=", "CAM_1_MQTT_ID=",
        "CAM_2_IP=", "CAM_2_MQTT_ID=",
        "MQTT_BROKER=", "MQTT_PORT=1883", "MQTT_USER=", "MQTT_PASSWORD=",
    ):
        assert var in text


def test_write_env_skeleton_leaves_values_empty(floorplan, tmp_path):
    fleet = build_fleet(floorplan, (400, 300), CAMS)
    env_path = tmp_path / "cameras.env"
    write_env_skeleton(fleet, env_path)
    parsed = {}
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            parsed[key.strip()] = value.strip()
    # Nothing is pre-filled — the user supplies every value.
    assert parsed["CAM_1_IP"] == ""
    assert parsed["CAM_1_HTTP_PASSWORD"] == ""
    assert parsed["MQTT_PASSWORD"] == ""
    # No camera / mqtt ids leaked into the skeleton.
    text = env_path.read_text()
    assert "155" not in text
    assert "224" not in text


# --- draft input ---------------------------------------------------------------


def test_load_draft_parses_camera_specs(tmp_path):
    draft = tmp_path / "draft.json"
    draft.write_text(
        json.dumps(
            {
                "cameras": [
                    {"id": "CAM_1", "mqtt_id": "155", "x_px": 10, "y_px": 20,
                     "heading_deg": 90, "fov_deg": 60},
                    {"id": "CAM_2", "mqtt_id": "224", "x_px": 30, "y_px": 40},
                ]
            }
        )
    )
    cams = load_draft(draft)
    assert len(cams) == 2
    assert cams[0].id == "CAM_1"
    assert cams[0].heading_deg == 90
    assert cams[0].fov_deg == 60
    assert cams[1].heading_deg == 0.0  # default
    assert cams[1].fov_deg == 90.0  # default


# --- orchestration -------------------------------------------------------------


def test_calibrate_writes_all_three_artifacts(floorplan, tmp_path):
    result = calibrate(floorplan, CAMS, out_dir=tmp_path / "out")
    assert result.cameras_json.exists()
    assert result.env_skeleton.exists()
    assert result.annotated_png.exists()
    # cameras.json round-trips through the fleet loader.
    fleet = load_fleet(result.cameras_json)
    assert [c.id for c in fleet.cameras] == ["CAM_1", "CAM_2"]
    assert result.fleet.image_px == [400, 300]


# --- credential validation -----------------------------------------------------


def test_validate_env_flags_missing_credentials(floorplan, tmp_path):
    fleet = build_fleet(floorplan, (400, 300), CAMS)
    env_path = tmp_path / "cameras.env"
    write_env_skeleton(fleet, env_path)
    report = validate_env(fleet, env_path)
    assert report["ok"] is False
    assert "CAM_1:CAM_1_IP" in report["missing"]
    assert "CAM_2:CAM_2_HTTP_PASSWORD" in report["missing"]


def test_validate_env_passes_when_filled(floorplan, tmp_path):
    # TEST-NET-1 (192.0.2.x) placeholders only — never real credentials.
    fleet = build_fleet(floorplan, (400, 300), CAMS)
    env_path = tmp_path / "filled.env"
    env_path.write_text(
        "\n".join(
            [
                "MQTT_BROKER=broker.example",
                "MQTT_PORT=1883",
                "MQTT_USER=test-user",
                "MQTT_PASSWORD=test-pass",
                "CAM_1_IP=192.0.2.10",
                "CAM_1_HTTP_USER=test-http-user-1",
                "CAM_1_HTTP_PASSWORD=test-http-pass-1",
                "CAM_1_MQTT_ID=155",
                "CAM_2_IP=192.0.2.11",
                "CAM_2_HTTP_USER=test-http-user-2",
                "CAM_2_HTTP_PASSWORD=test-http-pass-2",
                "CAM_2_MQTT_ID=224",
            ]
        )
        + "\n"
    )
    report = validate_env(fleet, env_path)
    assert report["ok"] is True
    assert report["missing"] == []


def test_validate_env_ok_without_mqtt_broker(floorplan, tmp_path):
    # MQTT_BROKER is optional: empty falls back to the camera's own
    # Mosquitto, so a fully filled env without it must still pass.
    fleet = build_fleet(floorplan, (400, 300), CAMS)
    env_path = tmp_path / "filled.env"
    env_path.write_text(
        "\n".join(
            [
                "MQTT_PORT=1883",
                "MQTT_USER=test-user",
                "MQTT_PASSWORD=test-pass",
                "CAM_1_IP=192.0.2.10",
                "CAM_1_HTTP_USER=test-http-user-1",
                "CAM_1_HTTP_PASSWORD=test-http-pass-1",
                "CAM_1_MQTT_ID=155",
                "CAM_2_IP=192.0.2.11",
                "CAM_2_HTTP_USER=test-http-user-2",
                "CAM_2_HTTP_PASSWORD=test-http-pass-2",
                "CAM_2_MQTT_ID=224",
            ]
        )
        + "\n"
    )
    report = validate_env(fleet, env_path)
    assert report["ok"] is True
    assert report["broker_host"] == "(camera's own Mosquitto)"