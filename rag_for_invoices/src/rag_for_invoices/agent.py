"""P6 — the chat agent: a LangGraph react agent over the server's tool set.

Everything the agent learns about invoices comes from the four retrieval
tools in ``bridge.py`` (themselves the MCP server's ``server.py`` tools).
This module holds **no** file access and **no** database access — not even
for the stores. If the agent answers, it answered from a tool result.

The model is a ChatOpenAI pointed at Ollama's OpenAI-compatible endpoint
(``OLLAMA_BASE_URL/v1``); the system prompt is ``prompts.system_prompt()``
plus ``prompts.retrieval_guidance()``, resolved at call time so env
overrides and (P7) Langfuse prompt registration both stay live.

Run one question end-to-end:

    from rag_for_invoices import agent
    answer = agent.chat("What did Nordwind charge in March?")
"""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from rag_for_invoices import prompts
from rag_for_invoices.config import Config, load_config


def make_model(cfg: Config | None = None) -> ChatOpenAI:
    """The LLM: Ollama's OpenAI-compatible endpoint with the configured model."""
    cfg = cfg if cfg is not None else load_config()
    return ChatOpenAI(
        model=cfg.llm_model,
        base_url=cfg.ollama_chat_url,
        api_key="ollama",
        temperature=0.2,
    )


def system_prompt(cfg: Config | None = None) -> str:  # noqa: ARG001 - P7 seam
    """The agent's role + retrieval contract, resolved through prompts.py.

    The ``cfg`` parameter is P7's Langfuse seam: today it stays unused; P7
    routes the same slot through ``langfuse_integration`` instead."""
    return prompts.system_prompt() + "\n" + prompts.retrieval_guidance()


def build_agent(model: Any = None, tools: Any | None = None) -> Any:
    """Compile the react agent.

    ``model`` and ``tools`` default to the Ollama model and the
    server's tools via bridge (tests inject scripted doubles for both).
    Returns langchain's compiled agent graph — ``stream``/``invoke`` it
    with ``{"messages": [...]}`` exactly like the POC did.
    """
    from rag_for_invoices import bridge, server  # lazy: keep agent importable w/o FastMCP

    model = model if model is not None else make_model()
    tools = tools if tools is not None else bridge.build_tools(server.mcp)
    return create_agent(model, tools, system_prompt=system_prompt())


def chat(
    question: str,
    model: Any = None,
    tools: Any | None = None,
    cfg: Config | None = None,  # noqa: ARG001 - P7 seam (run_scope goes here)
) -> str:
    """Ask one question, return the agent's final answer text.

    Runs the compiled graph to completion (agent loop until it stops
    issuing tool calls) and takes the last message's content — the POC's
    run pattern. ``cfg`` is reserved for P7's Langfuse run scope."""
    agent = build_agent(model=model, tools=tools)

    final_state = None
    for state in agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        stream_mode="values",
    ):
        final_state = state

    if final_state is None:
        raise RuntimeError("agent produced no state at all — model misbehaved")
    messages = final_state["messages"]
    last = messages[-1]
    content = last.content
    # OpenAI-style content can be a list of parts; normalize to plain text.
    if isinstance(content, list):
        parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content]
        content = "".join(parts)
    return content


__all__ = ["make_model", "system_prompt", "build_agent", "chat"]
