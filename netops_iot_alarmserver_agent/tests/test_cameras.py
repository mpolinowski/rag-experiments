"""Tests for the P4 camera fleet model + geometry (cameras.py).

Positions are in the unit square so adjacency behavior is deterministic.
Fixture fleet (all on y=0.5, spaced along x):

    CAM_1 [0.5, 0.5] heading 90 (east)   mqtt 155
    CAM_2 [0.6, 0.5] heading 0  (north)  mqtt 224
    CAM_3 [0.9, 0.5] heading 90 (east)   mqtt 300

Distances: CAM_1<->CAM_2 = 0.1, CAM_2<->CAM_3 = 0.3, CAM_1<->CAM_3 = 0.4.
With cutoff 0.35: CAM_1 and CAM_3 are NOT neighbors of each other.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from netops_iot_alarmserver_agent.cameras import (
    PROVENANCE_AUTO,
    PROVENANCE_CONFIRMED,
    CameraFleet,
    CameraSpec,
    compute_neighbors,
    env_var_names,
    load_fleet,
    neighbors_of,
    normalize_position,
    pairwise_distance,
    rank_neighbors_by_heading,
    save_fleet,
    summary_for_context,
)


def _cam(cid: str, mqtt: str, pos: list[float], heading: float = 0.0) -> CameraSpec:
    return CameraSpec(
        id=cid,
        mqtt_id=mqtt,
        position_norm=pos,
        heading_deg=heading,
        provenance=PROVENANCE_AUTO,
    )


def _get(fleet: CameraFleet, cid: str) -> CameraSpec:
    """Fetch a camera the test knows exists (narrows the Optional for type check)."""
    cam = fleet.camera_by_id(cid)
    assert cam is not None
    return cam


@pytest.fixture
def fleet() -> CameraFleet:
    return CameraFleet(
        floorplan="docs/floorplan/test.jpg",
        calibrated_at="2026-12-19",
        image_px=[1000, 1000],
        cameras=[
            _cam("CAM_1", "155", [0.5, 0.5], heading=90.0),
            _cam("CAM_2", "224", [0.6, 0.5], heading=0.0),
            _cam("CAM_3", "300", [0.9, 0.5], heading=90.0),
        ],
    )


# --- model validation ---------------------------------------------------------


def test_camera_spec_with_empty_id_raises():
    with pytest.raises(ValidationError):
        _cam("  ", "155", [0.5, 0.5])


def test_camera_spec_with_wrong_length_position_raises():
    with pytest.raises(ValidationError):
        CameraSpec(id="CAM_1", mqtt_id="155", position_norm=[0.5, 0.5, 0.5])


def test_camera_spec_with_unknown_provenance_raises():
    with pytest.raises(ValidationError):
        CameraSpec(
            id="CAM_1",
            mqtt_id="155",
            position_norm=[0.5, 0.5],
            provenance="guessed",
        )


def test_camera_fleet_with_nonpositive_image_px_raises():
    with pytest.raises(ValidationError):
        CameraFleet(image_px=[0, 100])


def test_camera_spec_id_is_stripped():
    cam = _cam("  CAM_1  ", "155", [0.5, 0.5])
    assert cam.id == "CAM_1"


# --- normalization + distance -------------------------------------------------


def test_normalize_position_divides_by_image_dimensions():
    assert normalize_position(500, 250, [1000, 500]) == [0.5, 0.5]


def test_normalize_position_with_zero_width_raises():
    with pytest.raises(ValueError):
        normalize_position(10, 10, [0, 100])


def test_pairwise_distance_is_euclidean_on_normalized_coords(fleet):
    cam1 = fleet.camera_by_id("CAM_1")
    cam2 = fleet.camera_by_id("CAM_2")
    assert pairwise_distance(cam1, cam2) == pytest.approx(0.1)


# --- adjacency ----------------------------------------------------------------


def test_compute_neighbors_drops_beyond_cutoff(fleet):
    result = compute_neighbors(fleet, cutoff=0.35, max_neighbors=2)
    # CAM_1 <-> CAM_3 is 0.4 > 0.35, so they are not neighbors of each other.
    assert _get(result, "CAM_1").neighbors == ["CAM_2"]
    assert _get(result, "CAM_3").neighbors == ["CAM_2"]


def test_compute_neighbors_keeps_nearest_first_within_cutoff(fleet):
    result = compute_neighbors(fleet, cutoff=0.35, max_neighbors=2)
    # CAM_2's nearest is CAM_1 (0.1), then CAM_3 (0.3, within cutoff).
    assert _get(result, "CAM_2").neighbors == ["CAM_1", "CAM_3"]


def test_compute_neighbors_respects_max_neighbors(fleet):
    result = compute_neighbors(fleet, cutoff=1.0, max_neighbors=1)
    assert _get(result, "CAM_2").neighbors == ["CAM_1"]


def test_compute_neighbors_excludes_self(fleet):
    result = compute_neighbors(fleet, cutoff=1.0, max_neighbors=5)
    for cam in result.cameras:
        assert cam.id not in cam.neighbors


def test_compute_neighbors_does_not_mutate_input(fleet):
    before = [list(c.neighbors) for c in fleet.cameras]
    compute_neighbors(fleet, cutoff=0.35)
    after = [list(c.neighbors) for c in fleet.cameras]
    assert before == after == [[], [], []]


def test_neighbors_of_unknown_camera_returns_empty(fleet):
    result = compute_neighbors(fleet)
    assert neighbors_of(result, "CAM_999") == []


# --- heading tiebreaker -------------------------------------------------------


def test_rank_neighbors_by_heading_prefers_camera_facing_the_alarm(fleet):
    result = compute_neighbors(fleet, cutoff=0.35)
    # CAM_2 alarmed. CAM_1 (heading east) faces toward CAM_2; CAM_3 (heading
    # east) faces away (CAM_2 is west of it). CAM_1 must rank first.
    ranked = rank_neighbors_by_heading(result, "CAM_2")
    assert [c.id for c in ranked] == ["CAM_1", "CAM_3"]


def test_rank_neighbors_by_heading_keeps_all_candidates(fleet):
    result = compute_neighbors(fleet, cutoff=0.35)
    ranked = rank_neighbors_by_heading(result, "CAM_2")
    # A tiebreaker only reorders — it never drops a neighbor.
    assert len(ranked) == len(_get(result, "CAM_2").neighbors)


def test_rank_neighbors_by_heading_unknown_camera_returns_empty(fleet):
    assert rank_neighbors_by_heading(fleet, "CAM_999") == []


# --- routing ------------------------------------------------------------------


def test_camera_by_mqtt_id_resolves_topic_prefix(fleet):
    assert fleet.camera_by_mqtt_id("155").id == "CAM_1"
    assert fleet.camera_by_mqtt_id("224").id == "CAM_2"


def test_camera_by_mqtt_id_unknown_returns_none(fleet):
    assert fleet.camera_by_mqtt_id("999") is None


def test_ids_lists_logical_ids(fleet):
    assert fleet.ids() == ["CAM_1", "CAM_2", "CAM_3"]


# --- context summary ----------------------------------------------------------


def test_summary_for_context_exposes_id_mqtt_neighbors_heading(fleet):
    result = compute_neighbors(fleet, cutoff=0.35)
    summary = summary_for_context(result)
    assert summary[0] == {
        "id": "CAM_1",
        "mqtt_id": "155",
        "neighbors": ["CAM_2"],
        "heading_deg": 90.0,
        "provenance": PROVENANCE_AUTO,
    }


# --- credential env var mapping ----------------------------------------------


def test_env_var_names_use_camera_first_naming():
    assert env_var_names("CAM_1") == {
        "ip": "CAM_1_IP",
        "http_user": "CAM_1_HTTP_USER",
        "http_password": "CAM_1_HTTP_PASSWORD",
        "mqtt_id": "CAM_1_MQTT_ID",
    }


# --- persistence --------------------------------------------------------------


def test_save_then_load_fleet_round_trips(tmp_path: Path, fleet):
    result = compute_neighbors(fleet, cutoff=0.35)
    path = save_fleet(result, tmp_path / "cameras.json")
    loaded = load_fleet(path)
    assert loaded.model_dump() == result.model_dump()
    assert _get(loaded, "CAM_2").neighbors == ["CAM_1", "CAM_3"]


def test_load_fleet_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_fleet(tmp_path / "nope.json")


def test_save_fleet_writes_valid_json(tmp_path: Path, fleet):
    path = save_fleet(fleet, tmp_path / "cameras.json")
    data = json.loads(path.read_text())
    assert data["schema_version"] == 1
    assert {c["id"] for c in data["cameras"]} == {"CAM_1", "CAM_2", "CAM_3"}