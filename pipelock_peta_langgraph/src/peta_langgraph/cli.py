"""Terminal chat loop — the Phase 6 acceptance path.

Flow per turn:

1. The user types a question or a change request.
2. Read-only questions are answered straight from the gateway read tool.
3. A change request makes the model call ``propose_change``; the graph pauses
   on ``interrupt()`` and the CLI prints the normalized plan.
4. Approve → the graph resumes, the actor node executes, the model reports
   the real result. Reject → nothing is written, ever.

Live write path (Phase 6): approved writes go through the gateway's private
set tool over MCP (``gateway_write.build_gateway_executor``) — the agent
process holds zero camera credentials. The set tool stays unbound for the
LLM; only the executor seam can reach it. If the gateway exposes no set tool
but ``CAMERA_*`` env credentials exist, the direct-HTTP seam
(``camera.execute_plan``) is the fallback. With neither, approving fails
loudly with "no executor wired" instead of writing anything.
"""

from __future__ import annotations

import asyncio
import sys
import uuid

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from peta_langgraph.agent import (
    ApprovalPending,
    arun_query,
    aresume_query,
    build_graph,
)
from peta_langgraph.camera import (
    DeviceSettings,
    device_settings_from_env,
    execute_plan,
)
from peta_langgraph.commands import format_change_lines
from peta_langgraph.config import ConfigError, _mask, get_settings
from peta_langgraph.gateway_write import build_gateway_executor

# Substrings that identify the gateway's tool surface. Prefix-based on purpose:
# the wire names carry a volatile numeric suffix (…-_8, …-_10, …) that must
# never be hardcoded here or in the agent.
_READ_MARKER = "instar_get"
_SET_MARKER = "instar_set"


def _build_model(llm_model: str, llm_base_url: str) -> ChatOpenAI:
    """OpenAI-compatible client pointed at Ollama; the key is a formality."""
    return ChatOpenAI(
        model=llm_model,
        base_url=llm_base_url,
        api_key=SecretStr("not-needed"),
    )


async def _load_gateway_tools(client_config: dict) -> list:
    """Fetch the gateway's tool surface; the read tool is the only one bound."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(client_config)
    return await client.get_tools(server_name="peta")


def _select_read_tools(tools: list) -> list:
    """Keep only the read tool(s); the set tool stays private to the actor path."""
    reads = [t for t in tools if _READ_MARKER in t.name.lower()]
    sets = [t for t in tools if _SET_MARKER in t.name.lower()]
    if not reads:
        raise RuntimeError(
            "gateway exposed no read tool (expected a name containing "
            f"{_READ_MARKER!r}); got {[t.name for t in tools]!r}"
        )
    if len(reads) > 1:
        # Same ambiguity stance as _select_set_tool: binding "whichever read
        # tool comes first" would silently pick one of several surfaces.
        raise RuntimeError(
            f"expected exactly one gateway read tool, got {[t.name for t in reads]!r}"
        )
    if sets:
        print(
            f"note: gateway set tool(s) {[t.name for t in sets]} stay unbound — "
            "the LLM can never call them",
            file=sys.stderr,
        )
    return reads


def _select_set_tool(tools: list):
    """The gateway's set tool, or None when the gateway exposes none.

    Selected by the same volatile-suffix-proof substring as the read tool;
    more than one is an ambiguity we refuse to guess through.
    """
    sets = [t for t in tools if _SET_MARKER in t.name.lower()]
    if not sets:
        return None
    if len(sets) > 1:
        raise RuntimeError(
            f"expected exactly one gateway set tool, got {[t.name for t in sets]!r}"
        )
    return sets[0]


def _build_executor(device: DeviceSettings, get_tool, set_tool):
    """Async seam the actor node calls. ``None`` only when nothing can write.

    Phase 6 order of preference: the gateway set tool (no local camera
    credentials needed), then the direct-HTTP seam (``CAMERA_*`` env), then
    nothing — which fails loudly at approval time, never half-writes.
    """
    if set_tool is not None:
        return build_gateway_executor(set_tool, get_tool)
    if device.configured:

        async def _execute(changes: list[dict]) -> dict:
            # execute_plan is sync (urllib); blocking the loop here is fine
            # for a serial, single-user CLI — the same reason OCR runs serially.
            return execute_plan(device, changes)

        return _execute
    return None


def _prompt_decision(plan: dict) -> dict:
    """Show the plan and collect approve/reject. Loops until a real decision."""
    print("\n--- approval required ---")
    print(f"plan {plan.get('plan_id')}:")
    for line in format_change_lines(plan.get("changes") or []):
        print(f"  {line}")
    while True:
        try:
            answer = input("[a]pprove / [r]eject > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nnothing was written; session ended")
            raise SystemExit(0)
        if answer in ("a", "approve", "yes"):
            return {"decision": "approve", "plan_id": plan.get("plan_id")}
        if answer in ("r", "reject", "no", ""):
            return {"decision": "reject", "plan_id": plan.get("plan_id")}
        print("please answer 'a' or 'r'")


def _print_result(result) -> None:
    """Print the model's final reply, if any."""
    messages = result.get("messages") if isinstance(result, dict) else None
    if not messages:
        return
    last = messages[-1]
    content = getattr(last, "content", None)
    if content:
        print(f"agent> {content}")


def main() -> int:
    try:
        settings = get_settings()
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    device = device_settings_from_env()
    print(f"gateway: {settings.gateway_url}")
    if settings.pipelock_enabled:
        print(f"mcp:     {settings.pipelock_mcp_url} (mediated by Pipelock)")
    else:
        print("mcp:     direct to gateway (no Pipelock listener token found)")
    print(f"llm:     {settings.llm_model} @ {settings.llm_base_url}")
    print(f"token:   {_mask(settings.api_token)}")

    # One event loop for the whole session. The MCP client caches its tool
    # sessions on the loop that created them, so per-call asyncio.run would
    # resurrect dead-loop sessions on the second query (see agent.py notes).
    return asyncio.run(_chat_session(settings, device))


async def _chat_session(settings, device) -> int:
    try:
        gateway_tools = await _load_gateway_tools(settings.mcp_client_config())
        read_tools = _select_read_tools(gateway_tools)
        set_tool = _select_set_tool(gateway_tools)
    except Exception as exc:  # noqa: BLE001 - bootstrap failure, report and exit
        print(f"gateway connection failed: {exc}", file=sys.stderr)
        return 1

    executor = _build_executor(device, read_tools[0], set_tool)
    if set_tool is not None:
        print(f"camera:  writes relay through the gateway set tool {set_tool.name!r} (no local credentials)")
    elif device.configured:
        print(f"camera:  {device.base_url} (writes execute directly)")
    else:
        print("camera:  no write path — approvals will fail with 'no executor wired'")

    graph = build_graph(
        model=_build_model(settings.llm_model, settings.llm_base_url),
        settings=device,
        gateway_read_tool=read_tools[0],
        executor=executor,
    )
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    print("type a question, or describe a camera change. 'exit' to quit.\n")

    while True:
        try:
            line = (await asyncio.to_thread(input, "you> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.lower() in ("exit", "quit"):
            break

        try:
            result = await arun_query(graph, line, thread_id)
        except ApprovalPending as pending:
            # Force decision mode: the only way out of a paused thread is the
            # user's verdict. A new query here would just re-trigger the prompt.
            # ``aresume_query`` raises again if execution leads to a fresh
            # proposal, so keep prompting until the graph actually completes —
            # a single resume would strand back-to-back approvals.
            while True:
                decision = await asyncio.to_thread(_prompt_decision, pending.plan)
                try:
                    result = await aresume_query(graph, decision, thread_id)
                except ApprovalPending as next_pending:
                    pending = next_pending
                    continue
                break

        _print_result(result)

    print("bye")
    return 0


if __name__ == "__main__":
    sys.exit(main())