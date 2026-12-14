"""Instar camera MCP server - stdio transport, spawned by Peta.

Peta launches this process (Console -> Tool Configuration -> Custom ->
Stdio Command) and injects the device credentials into its environment from
the encrypted vault: ``CAMERA_BASE_URL`` / ``CAMERA_USERNAME`` /
``CAMERA_SECRET``. Nothing is read from disk in this repo.

Tools exposed:

* ``camera_command_reference`` - the static registry (what may be read/written)
* ``camera_read``             - raw GET body for one command
* ``camera_state``            - normalized current state of one command
* ``camera_apply_plan``       - the ONLY write path: validates, writes,
  reads back and verifies. The human-approval gate lives in the LangGraph
  agent graph, which is the only caller meant to reach it.

Run as ``python -m peta_langgraph.camera_mcp`` (that is the command Peta
is configured to spawn); it speaks MCP over stdio.
"""

from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP

from . import commands as C
from .camera import current_state, device_settings_from_env, execute_plan, read_command

mcp = FastMCP("instar-camera")


def _settings():
    # Resolved per call so a missing/invalid environment surfaces as a tool
    # error instead of killing the process at spawn time.
    return device_settings_from_env()


@mcp.tool()
def camera_command_reference() -> str:
    """List every camera command the agent may read or write, with bounds."""
    return C.command_reference()


@mcp.tool()
def camera_read(command_id: str) -> str:
    """Read one command's current raw state from the camera (e.g. 'mdattr')."""
    return read_command(_settings(), command_id)


@mcp.tool()
def camera_state(command_id: str) -> str:
    """Read one command's normalized current state as JSON."""
    return json.dumps(current_state(_settings(), command_id), indent=2)


@mcp.tool()
def camera_apply_plan(plan: str) -> str:
    """Execute a human-approved change plan.

    ``plan`` is a JSON array of {"command_id", "key"?, "params"} entries.
    The plan is re-validated, written, then read back and verified.
    """
    try:
        changes: Any = json.loads(plan)
    except json.JSONDecodeError as exc:
        return json.dumps({"ok": False, "error": f"plan is not valid JSON: {exc}"})
    return json.dumps(execute_plan(_settings(), changes), indent=2)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()