"""Bootstrap config: direct-vs-Pipelock MCP routing and credential split.

The routing contract under test:

* no listener token  -> MCP client config points straight at the gateway
  (the pre-Pipelock shape, kept so a machine without Pipelock still runs);
* listener token     -> the client points at the Pipelock MCP listener, the
  listener credential rides ``Proxy-Authorization`` (consumed by Pipelock)
  and the gateway token rides ``Authorization`` (forwarded to Peta).
"""

from __future__ import annotations

import pytest

from peta_langgraph import config as cfg


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch, tmp_path):
    """Deterministic env + a token file that does not exist unless a test
    creates it (the repo's own pipelock/mcp-listener.token must not leak in)."""
    monkeypatch.setenv("peta_api_token", "test-gateway-token")
    monkeypatch.setenv("PIPELOCK_MCP_TOKEN", "")
    monkeypatch.setattr(cfg, "PIPELOCK_MCP_TOKEN_FILE", tmp_path / "absent.token")
    cfg.reset_settings()
    yield
    cfg.reset_settings()


def test_no_listener_token_routes_direct_to_gateway():
    settings = cfg.get_settings()
    assert settings.pipelock_enabled is False
    spec = settings.mcp_client_config()["peta"]
    assert spec["url"] == "http://localhost:3002/mcp"
    assert spec["headers"] == {"Authorization": "Bearer test-gateway-token"}


def test_env_token_routes_through_pipelock_with_split_credentials():
    import os

    os.environ["PIPELOCK_MCP_TOKEN"] = "listener-secret"
    cfg.reset_settings()
    settings = cfg.get_settings()

    assert settings.pipelock_enabled is True
    spec = settings.mcp_client_config()["peta"]
    assert spec["transport"] == "http"
    assert spec["url"] == cfg.DEFAULT_PIPELOCK_MCP_URL
    # Listener credential authenticates the agent to Pipelock; the gateway
    # token must still ride Authorization for Pipelock to forward upstream.
    assert spec["headers"]["Proxy-Authorization"] == "Bearer listener-secret"
    assert spec["headers"]["Authorization"] == "Bearer test-gateway-token"


def test_token_file_is_the_fallback_source(monkeypatch, tmp_path):
    import os

    os.environ.pop("PIPELOCK_MCP_TOKEN", None)
    token_file = tmp_path / "mcp-listener.token"
    token_file.write_text("file-token\n")
    monkeypatch.setattr(cfg, "PIPELOCK_MCP_TOKEN_FILE", token_file)
    cfg.reset_settings()

    settings = cfg.get_settings()
    assert settings.pipelock_enabled is True
    headers = settings.mcp_client_config()["peta"]["headers"]
    assert headers["Proxy-Authorization"] == "Bearer file-token"


def test_url_env_override(monkeypatch):
    import os

    monkeypatch.setenv("PIPELOCK_MCP_URL", "http://pipelock.internal:8889/mcp")
    monkeypatch.setenv("PIPELOCK_MCP_TOKEN", "t")
    cfg.reset_settings()
    settings = cfg.get_settings()
    assert settings.mcp_client_config()["peta"]["url"] == "http://pipelock.internal:8889/mcp"


def test_pipelock_enabled_needs_both_url_and_token(monkeypatch, tmp_path):
    settings = cfg.Settings(
        gateway_url="http://localhost:3002/mcp",
        api_token="t",
        llm_model="m",
        llm_base_url="http://localhost:11434/v1",
        pipelock_mcp_url="http://localhost:8889/mcp",
        pipelock_listener_token="",
    )
    assert settings.pipelock_enabled is False
    # …and the direct shape is what an enabled=False settings object yields.
    assert settings.mcp_client_config()["peta"]["url"] == "http://localhost:3002/mcp"