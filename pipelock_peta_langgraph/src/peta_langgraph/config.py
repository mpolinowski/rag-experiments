"""Bootstrap configuration for the Peta PoC agent.

This module deliberately knows nothing about the camera: device credentials
live encrypted in the Peta vault and are injected into the registered
REST gateway container at launch time. The only secret here is the gateway
token that bootstraps the client connection — see MISSION.md for the
secret-flow contract.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Repo-root .env, resolved from this file's location so the package works
# no matter which directory the process is started from.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")


class ConfigError(RuntimeError):
    """Raised when a required bootstrap setting is missing or malformed."""


def _require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ConfigError(
            f"Missing required environment variable {name}. "
            "Copy .env.example to .env and fill it in."
        )
    return value


def _mask(token: str) -> str:
    """Show just enough of a token to recognise it without leaking it."""
    return f"{token[:6]}…{token[-4:]}" if len(token) > 12 else "…"


# Where Pipelock's MCP listener serves the wrapped gateway, and where its
# per-deployment auth token lives (gitignored; generated once via
# ``openssl rand -hex 32``). The listener credential is distinct from the
# Peta gateway token: it authenticates the agent *to Pipelock*, while the
# gateway token rides through in ``Authorization`` for Pipelock to forward.
PIPELOCK_MCP_URL_ENV = "PIPELOCK_MCP_URL"
PIPELOCK_MCP_TOKEN_ENV = "PIPELOCK_MCP_TOKEN"
PIPELOCK_MCP_TOKEN_FILE = Path(__file__).resolve().parents[2] / "pipelock" / "mcp-listener.token"
DEFAULT_PIPELOCK_MCP_URL = "http://localhost:8889/mcp"


def _pipelock_listener_token() -> str:
    """The MCP listener token: env wins, else the gitignored token file."""
    token = os.environ.get(PIPELOCK_MCP_TOKEN_ENV, "").strip()
    if token:
        return token
    try:
        return PIPELOCK_MCP_TOKEN_FILE.read_text().strip()
    except OSError:
        return ""


@dataclass(frozen=True)
class Settings:
    gateway_url: str
    api_token: str
    llm_model: str
    llm_base_url: str
    pipelock_mcp_url: str = ""
    pipelock_listener_token: str = ""

    @property
    def gateway_headers(self) -> dict[str, str]:
        """Auth header the LangChain MCP client sends to the Peta gateway."""
        return {"Authorization": f"Bearer {self.api_token}"}

    @property
    def pipelock_enabled(self) -> bool:
        """True when MCP traffic should be mediated by Pipelock."""
        return bool(self.pipelock_mcp_url and self.pipelock_listener_token)

    def mcp_client_config(self) -> dict:
        """Connection spec for langchain-mcp-adapters MultiServerMCPClient.

        With a Pipelock listener token present, the client connects to the
        Pipelock MCP listener instead of the gateway directly: Pipelock scans
        every tool description, tool argument and tool response in both
        directions, then forwards to the Peta gateway. Two credentials ride
        on the same request and mean different things:

        * ``Proxy-Authorization`` — the listener credential, consumed by
          Pipelock at the boundary (never forwarded upstream);
        * ``Authorization`` — the Peta gateway token, preserved by Pipelock
          for the upstream (Pipelock's listener auth uses Proxy-Authorization
          precisely so client Authorization headers pass through intact).

        Without a listener token the connection stays direct to the gateway
        (the pre-Pipelock shape) — no silent downgrade when mediation is
        intended: an empty token simply means Pipelock is not deployed here.
        """
        if self.pipelock_enabled:
            return {
                "peta": {
                    "transport": "http",
                    "url": self.pipelock_mcp_url,
                    "headers": {
                        "Proxy-Authorization": f"Bearer {self.pipelock_listener_token}",
                        **self.gateway_headers,
                    },
                }
            }
        return {
            "peta": {
                "transport": "http",
                "url": self.gateway_url,
                "headers": self.gateway_headers,
            }
        }


@lru_cache
def get_settings() -> Settings:
    return Settings(
        gateway_url=os.environ.get("peta_gateway_url", "http://localhost:3002/mcp"),
        api_token=_require("peta_api_token"),
        llm_model=os.environ.get("LLM_MODEL", "qwen4:latest"),
        llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        pipelock_mcp_url=os.environ.get(PIPELOCK_MCP_URL_ENV, DEFAULT_PIPELOCK_MCP_URL),
        pipelock_listener_token=_pipelock_listener_token(),
    )


def reset_settings() -> None:
    """Drop the cached settings (tests, credential rotation)."""
    get_settings.cache_clear()


__all__ = [
    "ConfigError",
    "Settings",
    "get_settings",
    "reset_settings",
]