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

import uuid
from typing import Any

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from rag_for_invoices import langfuse_integration as lf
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


def system_prompt(cfg: Config | None = None) -> str:  # noqa: ARG001 - reserved
    """The agent's role + retrieval contract, resolved through prompts.py.

    Call-time resolution is the P7 seam: prompts.py routes a blank env var
    through ``langfuse_integration.prompt_text`` (staging→production label
    ordering, local fallback last). Call it inside ``lf.run_scope()`` so
    the run's single A/B draw applies — ``chat`` guarantees this."""
    return prompts.system_prompt() + "\n" + prompts.retrieval_guidance()


def trace_metadata(label: str) -> dict[str, Any]:
    """The trace metadata for a Langfuse run under A/B label ``label``.

    ``{"ab_label": <label>, <prompt_name>: <experiment tag or "default">}``
    for all four registry prompts — each prompt's Langfuse
    ``config["prompt_experiment"]`` when Langfuse served it, ``"default"``
    when the local fallback text was used. Cheap: the lookups are
    cache-served (the same calls the run already made). Never raises —
    with Langfuse off every tag is ``"default"``."""
    metadata: dict[str, Any] = {"ab_label": label}
    for spec in prompts.prompt_specs():
        _, config = lf.prompt_text_with_config(spec.name, spec.fallback)
        tag = config.get("prompt_experiment")
        metadata[spec.name] = tag if isinstance(tag, str) and tag.strip() else "default"
    return metadata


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
    cfg: Config | None = None,  # noqa: ARG001 - reserved
    session_id: str | None = None,
    label: str | None = None,
    tags: tuple[str, ...] = (),
    metadata: dict[str, Any] | None = None,
) -> str:
    """Ask one question, return the agent's final answer text.

    Runs the compiled graph to completion (agent loop until it stops
    issuing tool calls) and takes the last message's content — the POC's
    run pattern.

    P7: the whole run (prompt resolution + graph stream) is wrapped in
    ``lf.run_scope()`` — one A/B draw per question, so system prompt,
    retrieval guidance and any Langfuse prompt inside them share the same
    variant — and in ``lf.tracing()`` with the ``CallbackHandler`` from
    ``lf.run_config()`` attached to the stream config. With Langfuse off
    both wrappers are no-ops and the stream config is ``{}``.
    ``session_id`` (default: a fresh uuid per call) groups chat turns into
    one Langfuse session; pass a stable id from a conversational CLI.

    ``label`` pins the A/B variant for the whole run (``"staging"`` or
    ``"production"``); ``None`` (default) lets ``lf.run_scope`` draw one
    variant per question. ``tags`` are extra Langfuse trace tags appended
    to the trace's base tags — the A/B harness uses these to mark
    ``experiment: ab-eval``, the variant and the question id. ``metadata``
    is extra trace metadata merged over the default A/B/prompt metadata
    (your keys win on collision); ``None`` (default) sends only the
    default. All three are no-ops when Langfuse is off."""
    with lf.run_scope(label) as run_label:
        # build_agent resolves the system prompt INSIDE the run scope —
        # same variant as everything else this run sees.
        agent = build_agent(model=model, tools=tools)
        graph_config = lf.run_config({})

        final_state = None
        with lf.tracing(
            lf.TRACE_NAME,
            session_id or uuid.uuid4().hex,
            tags=lf.TRACE_TAGS + tags,
            metadata=trace_metadata(run_label) if metadata is None else {**trace_metadata(run_label), **metadata},
        ):
            for state in agent.stream(
                {"messages": [{"role": "user", "content": question}]},
                graph_config,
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


__all__ = ["make_model", "system_prompt", "trace_metadata", "build_agent", "chat"]
