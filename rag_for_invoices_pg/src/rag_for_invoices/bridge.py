"""P4 — LangChain-side bridge over the in-process FastMCP server.

Binds the server's tools into LangChain ``StructuredTool``s through a thin
in-process client:

    ``async with Client(FastMCPTransport(mcp)) as client: ...``

This is ported from the invoice_extractor POC ``agent.py``; the
``langchain-mcp-adapters`` package is used deliberately **not** because it
imports ``mcp.shared.context.RequestContext``, which the MCP SDK version
installed here is built against without it (the POC hit the ImportError and
worked around it). All we need anyway is ``list_tools`` + ``call_tool``.

``build_tool`` works sync and async: the coroutine runs in its own in
process session per call (handshake is free in-process), and the sync
``func`` path uses ``asyncio.run`` — safe for the LangGraph worker-thread
invocation that has no running event loop. If a loop IS running, the sync
path raises a clear RuntimeError pointing at the async path instead of
dying with asyncio's bare error (``_run``).
"""

from __future__ import annotations

from typing import Any, Callable

import pydantic
from fastmcp import FastMCP
from fastmcp.client import Client, FastMCPTransport
from langchain_core.tools import StructuredTool


_MAPPING = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _py_type(spec: dict) -> tuple[Any, bool]:
    """Map a JSON-schema property spec to (closest Python type, nullable?).

    Union (e.g. FastMCP optional params) — pick the first non-null branch;
    nullability is a property of the spec, not an assumption.
    """
    for union_key in ("anyOf", "oneOf"):
        if union_key in spec:
            nullable = False
            for opt in spec[union_key]:
                t = (opt or {}).get("type")
                if t == "null":
                    nullable = True
                elif t:
                    return _MAPPING.get(t, str), nullable
            return Any, True
    t = spec.get("type")
    return _MAPPING.get(t, str), t == "null"


def _schema_to_model(name: str, json_schema: dict) -> type[pydantic.BaseModel]:
    """Build a pydantic model from an MCP tool's JSON input schema.

    Nullability and defaults follow the server's own schema exactly: a
    ``limit: integer = 50`` stays ``int`` defaulting to 50 — sending ``None``
    for a non-nullable parameter is a protocol error the server rejects.
    (LangChain fills omitted args with the field default, so ``None`` is
    never invented for a spec that does not allow it.)
    """
    props = (json_schema or {}).get("properties") or {}
    required = set((json_schema or {}).get("required") or [])
    fields: dict[str, Any] = {}
    for key, spec in props.items():
        spec = spec or {}
        py_type, nullable = _py_type(spec)
        desc = spec.get("description")
        if nullable:
            fields[key] = (py_type | None, pydantic.Field(default=None, description=desc))
        elif spec.get("default") is not None or key in required:
            default = spec.get("default")
            if default is None:
                fields[key] = (py_type, pydantic.Field(description=desc))
            else:
                fields[key] = (py_type, pydantic.Field(default=default, description=desc))
        else:
            # Non-nullable, no default, not listed in required: treat as
            # optional-None rather than a crash — the server will reject a
            # real absence more gracefully than a client-side crash.
            fields[key] = (py_type | None, pydantic.Field(default=None, description=desc))
    return pydantic.create_model(f"{name}_ArgsSchema", **fields)


def _build_tool(tool_def: Any, mcp: FastMCP) -> StructuredTool:
    """Wrap one FastMCP tool definition into a LangChain StructuredTool.

    A fresh in-process client is created per call (the handshake is free in
    process) so sync and async call paths never share a session across
    event loops / threads.
    """
    name = tool_def.name

    async def _invoke(**kwargs: Any) -> Any:
        async with Client(FastMCPTransport(mcp)) as client:
            result = await client.call_tool(name, kwargs)
        if result.is_error:
            texts = [getattr(c, "text", "") for c in (result.content or [])]
            return {"is_error": True, "message": " ".join(texts) or "tool returned an error"}
        data = result.data
        if data is None:
            texts = [getattr(c, "text", "") for c in (result.content or [])]
            return " ".join(texts)
        return data

    def func(**kwargs: Any) -> Any:
        # Sync entrypoint: LangGraph invokes sync tools from worker threads
        # that have no running event loop, so asyncio.run is safe there.
        # From inside a running loop the raw call would die with a bare
        # "RuntimeError: asyncio.run() cannot be called from a running
        # event loop" — _run names the tool and points at the coroutine.
        return _run(lambda: _invoke(**kwargs), f"tool {name!r}")

    return StructuredTool(
        name=name,
        description=tool_def.description or "",
        args_schema=_schema_to_model(name, tool_def.input_schema or {}),
        func=func,
        coroutine=_invoke,
    )


def _run(factory: Callable[[], Any], context: str) -> Any:
    """Run a coroutine factory in a fresh event loop — or fail loud.

    ``asyncio.run`` is only legal when no loop is running (the LangGraph
    worker-thread case both call sites rely on). If a loop IS running,
    ``asyncio.run`` raises a bare RuntimeError with no hint that an async
    path exists — so we raise a message that names what happened and where
    to go instead.
    """
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(factory())
    raise RuntimeError(
        f"sync call from inside a running event loop ({context}) — "
        "await the async path (the tool's coroutine) instead"
    ) from None


def build_tools(mcp: FastMCP) -> list[StructuredTool]:
    """Bind every tool the server exposes to a LangChain StructuredTool."""
    tool_defs = _run(lambda: _list(mcp), "build_tools")

    return [_build_tool(tool_def, mcp) for tool_def in tool_defs]


async def _list(mcp: FastMCP) -> list[Any]:
    async with Client(FastMCPTransport(mcp)) as client:
        return await client.list_tools()


__all__ = ["_py_type", "_schema_to_model", "_build_tool", "_run", "build_tools"]
