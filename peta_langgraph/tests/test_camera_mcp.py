"""MCP server surface: direct tool calls plus a real stdio handshake.

The stdio test is the same probe Peta runs when the Console validates a
Custom (Stdio Command) tool: spawn ``python -m peta_langgraph.camera_mcp``,
initialize, list tools. If this passes, the Console's Add Custom Tool test
passes.
"""

import asyncio
import json
import os
import sys

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import TextContent

from peta_langgraph import camera_mcp

TOOL_NAMES = {
    "camera_read",
    "camera_state",
    "camera_apply_plan",
    "camera_command_reference",
}


def test_tool_functions_serve_state_and_plans(mock_camera, camera_env):
    mock_camera.seed("odattr", enable="1")

    state = json.loads(camera_mcp.camera_state("odattr"))
    assert state == {"fields": {"enable": "1"}}

    plan = json.dumps([{"command_id": "odattr", "params": {"enable": "0"}}])
    result = json.loads(camera_mcp.camera_apply_plan(plan))
    assert result["ok"] is True
    assert mock_camera.store["odattr"]["enable"] == "0"

    bad = json.loads(camera_mcp.camera_apply_plan("not json"))
    assert bad["ok"] is False
    assert "not valid JSON" in bad["error"]

    reference = camera_mcp.camera_command_reference()
    assert "odattr" in reference and "mdattr" in reference


def test_stdio_server_completes_mcp_handshake(mock_camera, camera_env):
    mock_camera.seed("odattr", enable="1")

    async def run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "peta_langgraph.camera_mcp"],
            env={
                "PATH": os.environ.get("PATH", ""),
                "CAMERA_BASE_URL": mock_camera.base_url,
                "CAMERA_USERNAME": "admin",
                "CAMERA_SECRET": "test-secret",
            },
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                tools = await session.list_tools()
                assert TOOL_NAMES <= {tool.name for tool in tools.tools}

                result = await session.call_tool(
                    "camera_state", {"command_id": "odattr"}
                )
                assert isinstance(result.content[0], TextContent)
                assert json.loads(result.content[0].text) == {
                    "fields": {"enable": "1"}
                }

                plan = json.dumps([{"command_id": "odattr", "params": {"enable": "0"}}])
                result = await session.call_tool("camera_apply_plan", {"plan": plan})
                assert json.loads(result.content[0].text)["ok"] is True

    asyncio.run(run())