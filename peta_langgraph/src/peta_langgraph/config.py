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


@dataclass(frozen=True)
class Settings:
    gateway_url: str
    api_token: str
    llm_model: str
    llm_base_url: str

    @property
    def gateway_headers(self) -> dict[str, str]:
        """Auth header the LangChain MCP client sends to the Peta gateway."""
        return {"Authorization": f"Bearer {self.api_token}"}

    def mcp_client_config(self) -> dict:
        """Connection spec for langchain-mcp-adapters MultiServerMCPClient."""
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