"""Bridge tests (P2): in-process FastMCP -> LangChain tools, with fencing.

The bridge is the only path between MCP tool results and the model, so
the tests cover: schema wiring, both call paths, error propagation, and
the <untrusted-data> fence that wraps every camera-derived result.
"""

from __future__ import annotations

import asyncio

import pytest
from fastmcp import FastMCP
from langchain_core.tools import StructuredTool

from netops_iot_alarmserver_agent import bridge


@pytest.fixture
def dummy_server() -> FastMCP:
    server = FastMCP("dummy")

    @server.tool
    def echo_text(text: str) -> str:
        """Echo the text back.

        Args:
            text: something to echo.
        """
        return f"echo: {text}"

    @server.tool
    def boom() -> str:
        """Always fails.

        This tool exists to test error propagation.
        """
        raise ValueError("kaboom")

    return server


@pytest.fixture
def tools(dummy_server, monkeypatch) -> list[StructuredTool]:
    # Fence the dummy tools too: every real evidence tool is camera-derived.
    monkeypatch.setattr(bridge, "_FENCED_TOOLS", frozenset({"echo_text", "boom"}))
    return bridge.build_tools(dummy_server)


def by_name(tools: list[StructuredTool]) -> dict[str, StructuredTool]:
    return {t.name: t for t in tools}


class TestBuildTools:
    def test_lists_every_server_tool(self, dummy_server, tools):
        assert {t.name for t in tools} == {"echo_text", "boom"}

    def test_schema_maps_types_and_descriptions(self, tools):
        echo = by_name(tools)["echo_text"]
        schema = echo.args_schema.model_json_schema()
        assert "text" in schema["properties"]
        assert schema["properties"]["text"]["type"] == "string"


class TestCallPaths:
    def test_sync_invoke_returns_fenced_result(self, tools):
        echo = by_name(tools)["echo_text"]
        out = echo.invoke({"text": "hello"})
        assert "<untrusted-data>" in out
        assert "echo: hello" in out

    def test_async_invoke_returns_fenced_result(self, tools):
        echo = by_name(tools)["echo_text"]

        async def _go():
            return await echo.ainvoke({"text": "hello"})

        out = asyncio.run(_go())
        assert "<untrusted-data>" in out
        assert "echo: hello" in out

    def test_unfenced_tools_pass_through(self, dummy_server, monkeypatch):
        monkeypatch.setattr(bridge, "_FENCED_TOOLS", frozenset())
        tools = bridge.build_tools(dummy_server)
        out = by_name(tools)["echo_text"].invoke({"text": "plain"})
        assert out == "echo: plain"
        assert "<untrusted-data>" not in out

    def test_error_result_is_bounded_dict_not_exception(self, dummy_server, monkeypatch):
        # Unfenced path: the bridge's raw contract is a bounded error dict.
        # fastmcp raises ToolError by default, so this pins raise_on_error=False.
        monkeypatch.setattr(bridge, "_FENCED_TOOLS", frozenset())
        tools = bridge.build_tools(dummy_server)
        boom = by_name(tools)["boom"]
        out = boom.invoke({})
        assert isinstance(out, dict)
        assert out["is_error"] is True
        assert "kaboom" in out["message"]

    def test_error_result_still_gets_fenced(self, tools):
        # Fenced path: a tool failure must not escape the untrusted-data fence.
        out = by_name(tools)["boom"].invoke({})
        assert "<untrusted-data>" in out
        assert "kaboom" in out

    def test_sync_call_inside_running_loop_fails_loudly(self, tools):
        echo = by_name(tools)["echo_text"]

        async def _inside():
            return echo.func(text="nested")

        with pytest.raises(RuntimeError, match="running event loop"):
            asyncio.run(_inside())


class TestFence:
    def test_fence_wraps_strings_and_structures(self):
        assert "<untrusted-data>" in bridge.fence("raw text")
        assert "raw text" in bridge.fence("raw text")
        fenced = bridge.fence({"a": 1})
        assert "<untrusted-data>" in fenced and '"a": 1' in fenced