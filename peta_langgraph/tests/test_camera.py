"""Camera HTTP layer against the in-process fake device."""

import pytest

from peta_langgraph import camera
from peta_langgraph.camera import (
    current_state,
    device_settings_from_env,
    execute_plan,
    read_command,
)


def test_parse_flat_handles_flat_shape():
    body = 'cmd="getodattr";\nenable="1";\n'

    assert camera.parse_flat(body) == {"cmd": "getodattr", "enable": "1"}


def test_parse_group_handles_int_and_label_shapes():
    body = 'enable[1]="1";\ns[1]="85";\nweek0[\'planrec\']="PPPP";\n'

    groups = camera.parse_group(body)

    assert groups["1"] == {"enable": "1", "s": "85"}
    assert groups["planrec"] == {"week0": "PPPP"}


def test_current_state_normalizes_flat_and_group_commands(mock_camera, camera_env):
    mock_camera.seed("odattr", enable="1")
    mock_camera.seed("mdattr", key="1", enable="1", s="85")
    device = device_settings_from_env()

    assert current_state(device, "odattr") == {"fields": {"enable": "1"}}

    state = current_state(device, "mdattr")
    assert state["key_field"] == "area"
    assert state["groups"]["1"] == {"enable": "1", "s": "85"}


def test_read_command_rejects_unknown_id(mock_camera, camera_env):
    with pytest.raises(ValueError, match="Unknown command"):
        read_command(device_settings_from_env(), "doesnotexist")


def test_read_command_with_wrong_credentials_raises_empty_response_error(
    mock_camera, camera_env, monkeypatch
):
    monkeypatch.setenv("CAMERA_SECRET", "wrong-password")

    with pytest.raises(RuntimeError, match="empty response"):
        read_command(device_settings_from_env(), "odattr")


def test_execute_plan_writes_and_verifies(mock_camera, camera_env):
    mock_camera.seed("odattr", enable="0")

    result = execute_plan(
        device_settings_from_env(),
        [{"command_id": "odattr", "params": {"enable": "1"}}],
    )

    assert result["ok"] is True
    assert mock_camera.store["odattr"]["enable"] == "1"
    assert result["verification"]["odattr"]["verified"] is True


def test_execute_plan_rejects_bad_plan_without_writing(mock_camera, camera_env):
    mock_camera.seed("odattr", enable="0")

    result = execute_plan(
        device_settings_from_env(),
        # odattr is flat-scoped: carrying a key is a validation error.
        [{"command_id": "odattr", "key": "1", "params": {"enable": "1"}}],
    )

    assert result["ok"] is False
    assert "Plan validation failed" in result["error"]
    assert mock_camera.store["odattr"] == {"enable": "0"}  # nothing written


def test_execute_plan_reports_rejected_write(mock_camera, camera_env):
    mock_camera.seed("odattr", enable="0")
    mock_camera.refuse_ids.add("odattr")

    result = execute_plan(
        device_settings_from_env(),
        [{"command_id": "odattr", "params": {"enable": "1"}}],
    )

    assert result["ok"] is False
    assert "301" in result["results"][0]["error"]


def test_execute_plan_without_credentials_fails_cleanly(monkeypatch):
    monkeypatch.delenv("CAMERA_BASE_URL", raising=False)
    monkeypatch.delenv("CAMERA_USERNAME", raising=False)
    monkeypatch.delenv("CAMERA_SECRET", raising=False)

    result = execute_plan(
        device_settings_from_env(),
        [{"command_id": "odattr", "params": {"enable": "1"}}],
    )

    assert result["ok"] is False
    assert "No camera configured" in result["error"]


def test_device_settings_from_env_rejects_embedded_credentials(monkeypatch):
    monkeypatch.setenv("CAMERA_BASE_URL", "http://user:***@192.168.x.x")

    with pytest.raises(ValueError, match="must not embed credentials"):
        device_settings_from_env()


def test_device_settings_from_env_rejects_bad_scheme(monkeypatch):
    monkeypatch.setenv("CAMERA_BASE_URL", "ftp://192.168.x.x")

    with pytest.raises(ValueError, match="http"):
        device_settings_from_env()