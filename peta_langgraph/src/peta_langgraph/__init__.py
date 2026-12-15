"""LangGraph PoC: INSTAR camera tools through the Peta secrets-vault gateway.

The agent in this package never sees device credentials: they live encrypted in
Peta and are injected into the registered REST gateway container at launch
(see MISSION.md).
"""

from peta_langgraph.config import (
    ConfigError,
    Settings,
    get_settings,
    reset_settings,
)
from peta_langgraph.config import _mask

__all__ = [
    "ConfigError",
    "Settings",
    "get_settings",
    "reset_settings",
    "main",
]


def main() -> None:
    """Bootstrap smoke test: print what the agent will talk to, secrets masked."""
    settings = get_settings()
    print(f"gateway: {settings.gateway_url}")
    print(f"llm:     {settings.llm_model} @ {settings.llm_base_url}")
    print(f"token:   {_mask(settings.api_token)}")