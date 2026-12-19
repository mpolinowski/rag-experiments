"""Env-resolution tests for the P4 multi-camera config surface.

load_config() reads os.environ only (config.py never calls load_dotenv —
that happens at the main.py / mcp_evidence entry points), so monkeypatched
env vars are the whole surface. Every test starts from a cleared set of
camera/broker keys so a stray export in the developer's shell, or a .env
loaded by another test module, cannot change the outcome.
"""

import pytest

from netops_iot_alarmserver_agent.config import (
    CameraEndpoint,
    ConfigError,
    load_config,
)

# Everything load_config() resolves that could leak in from the shell or a
# sibling test module. Cleared before each test; the ones that can trip
# __post_init__ validation are included so bounds typos can't flake.
_ENV_KEYS_TO_CLEAR = (
    # per-camera fleet keys (P4)
    "CAM_1_IP", "CAM_1_MQTT_ID", "CAM_1_HTTP_USER", "CAM_1_HTTP_PASSWORD",
    "CAM_2_IP", "CAM_2_MQTT_ID", "CAM_2_HTTP_USER", "CAM_2_HTTP_PASSWORD",
    "CAM_3_IP", "CAM_3_MQTT_ID", "CAM_10_IP", "CAM_10_MQTT_ID",
    # legacy single-camera keys (P0-P3)
    "CAMERA_HOST", "CAMERA_ID", "CGI_USER", "CGI_PASSWORD",
    # broker login (global, required) + broker host (optional, P4)
    "MQTT_USER", "MQTT_PASSWORD", "MQTT_BROKER",
    # storage paths — redirected to tmp so no test touches data/
    "DATA_DIR", "DB_PATH", "SNAPSHOT_DIR", "CAMERAS_JSON",
    # burst bounds — __post_init__ rejects out-of-cap values
    "BURST_MAX_FRAMES", "BURST_MAX_PER_HOUR",
    "BURST_INTERVAL_MIN_S", "BURST_INTERVAL_MAX_S",
    "BURST_WAIT_MAX_S", "DISPATCH_TIMEOUT_S",
)


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Clean env + broker login + tmp data dir. Returns monkeypatch."""
    for key in _ENV_KEYS_TO_CLEAR:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MQTT_USER", "broker-user")
    monkeypatch.setenv("MQTT_PASSWORD", "broker-secret")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    return monkeypatch


def test_legacy_only_env_resolves_single_camera_fleet(env):
    # GIVEN only the legacy single-camera keys:
    env.setenv("CAMERA_HOST", "10.0.0.5")
    env.setenv("CAMERA_ID", "777")
    env.setenv("CGI_USER", "legacy-user")
    env.setenv("CGI_PASSWORD", "legacy-secret")

    # WHEN config resolves:
    cfg = load_config()

    # THEN camera 1 mirrors the legacy values in the fleet model, and the
    # legacy scalars keep describing the same camera (P0-P3 compatibility):
    assert set(cfg.cameras) == {"CAM_1"}
    ep = cfg.cameras["CAM_1"]
    assert isinstance(ep, CameraEndpoint)
    assert (ep.id, ep.host, ep.mqtt_id) == ("CAM_1", "10.0.0.5", "777")
    assert ep.http_user == "legacy-user"
    assert cfg.camera_host == "10.0.0.5"
    assert cfg.camera_id == "777"
    assert cfg.cgi_user == "legacy-user"
    assert cfg.topic_prefix == "cameras/777/"


def test_camera_one_env_wins_over_legacy_keys(env):
    env.setenv("CAM_1_IP", "192.168.2.224")
    env.setenv("CAMERA_HOST", "10.0.0.5")
    env.setenv("CAM_1_MQTT_ID", "224")
    env.setenv("CAMERA_ID", "777")
    env.setenv("CAM_1_HTTP_USER", "new-user")
    env.setenv("CGI_USER", "legacy-user")

    cfg = load_config()

    ep = cfg.cameras["CAM_1"]
    assert ep.host == "192.168.2.224"
    assert ep.mqtt_id == "224"
    assert ep.http_user == "new-user"
    # The legacy scalars follow the winning CAM_1_* values, not the legacy ones.
    assert cfg.camera_host == "192.168.2.224"
    assert cfg.camera_id == "224"
    assert cfg.cgi_user == "new-user"


def test_missing_camera_one_raises_even_when_camera_two_is_set(env):
    # Camera 2 alone is not a fleet — the P0-P3 pipeline is camera-1 keyed,
    # so load_config() fails closed rather than inventing a camera 1.
    env.setenv("CAM_2_IP", "192.168.2.155")
    env.setenv("CAM_2_MQTT_ID", "155")

    with pytest.raises(ConfigError):
        load_config()


def test_multiple_cameras_parse_in_id_order(env):
    env.setenv("CAM_1_IP", "192.168.2.224")
    env.setenv("CAM_1_MQTT_ID", "224")
    env.setenv("CAM_2_IP", "192.168.2.155")
    env.setenv("CAM_2_MQTT_ID", "155")
    env.setenv("CAM_2_HTTP_USER", "cam2-user")
    env.setenv("CAM_2_HTTP_PASSWORD", "cam2-secret")

    cfg = load_config()

    assert list(cfg.cameras) == ["CAM_1", "CAM_2"]
    cam2 = cfg.cameras["CAM_2"]
    assert cam2.host == "192.168.2.155"
    assert cam2.mqtt_id == "155"
    assert cam2.http_user == "cam2-user"
    assert cam2.http_password == "cam2-secret"
    # Camera 2's creds must not bleed into camera 1's legacy scalars.
    assert cfg.camera_host == "192.168.2.224"
    assert cfg.cgi_password == ""


def test_camera_entry_without_ip_or_mqtt_id_is_skipped_as_noise(env):
    # A stray CAM_2_HTTP_USER with no IP and no topic id routes nowhere;
    # the parser drops it instead of building an unreachable endpoint.
    env.setenv("CAM_1_IP", "192.168.2.224")
    env.setenv("CAM_2_HTTP_USER", "orphan")

    cfg = load_config()
    assert set(cfg.cameras) == {"CAM_1"}


def test_multi_digit_camera_numbers_are_all_parsed(env):
    env.setenv("CAM_1_IP", "192.168.2.224")
    env.setenv("CAM_10_IP", "192.168.2.233")
    env.setenv("CAM_10_MQTT_ID", "233")
    env.setenv("CAM_2_IP", "192.168.2.155")
    env.setenv("CAM_2_MQTT_ID", "155")

    cfg = load_config()
    assert set(cfg.cameras) == {"CAM_1", "CAM_2", "CAM_10"}
    assert cfg.cameras["CAM_10"].host == "192.168.2.233"


def test_default_mqtt_id_matches_poc_hardware(env):
    # No CAM_1_MQTT_ID and no legacy CAMERA_ID: the default "224" matches
    # the PoC camera, so an unconfigured .env still resolves a sane prefix.
    env.setenv("CAM_1_IP", "192.168.2.224")

    cfg = load_config()
    assert cfg.cameras["CAM_1"].mqtt_id == "224"
    assert cfg.topic_prefix == "cameras/224/"


def test_endpoint_for_mqtt_id_resolves_fleet_entries(env):
    env.setenv("CAM_1_IP", "192.168.2.224")
    env.setenv("CAM_1_MQTT_ID", "224")
    env.setenv("CAM_2_IP", "192.168.2.155")
    env.setenv("CAM_2_MQTT_ID", "155")

    cfg = load_config()
    hit = cfg.endpoint_for_mqtt_id("155")
    assert isinstance(hit, CameraEndpoint)
    assert hit.id == "CAM_2"
    # Unknown topic ids return None — capture.py treats that as "not ours".
    assert cfg.endpoint_for_mqtt_id("999") is None


def test_endpoint_derives_topic_prefix_and_cgi_url(env):
    env.setenv("CAM_1_IP", "192.168.2.224")
    env.setenv("CAM_1_MQTT_ID", "224")

    ep = load_config().cameras["CAM_1"]
    assert ep.topic_prefix == "cameras/224/"
    assert ep.cgi_base_url == "http://192.168.2.224"


def test_mqtt_broker_env_overrides_camera_as_broker_host(env):
    # P4: the broker is any host on the network — not structurally the
    # camera. MQTT_BROKER wins over the camera address.
    env.setenv("CAM_1_IP", "192.0.2.10")
    env.setenv("CAM_1_MQTT_ID", "155")
    env.setenv("MQTT_BROKER", "192.0.2.99")

    cfg = load_config()
    assert cfg.camera_host == "192.0.2.10"
    assert cfg.broker_host == "192.0.2.99"


def test_broker_host_falls_back_to_camera_host_without_mqtt_broker(env):
    # PoC default: a single camera runs its own Mosquitto, so with no
    # MQTT_BROKER set the camera host IS the broker.
    env.setenv("CAM_1_IP", "192.0.2.10")

    cfg = load_config()
    assert cfg.broker_host == "192.0.2.10"
