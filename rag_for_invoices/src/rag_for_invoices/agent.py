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

import logging
import uuid
from typing import Any

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from rag_for_invoices import langfuse_integration as lf
from rag_for_invoices import prompts
from rag_for_invoices.config import Config, load_config
from rag_for_invoices.guardrails import GateDecision, check_output, check_query

logger = logging.getLogger(__name__)

# Fixed user-facing replies when the gate blocks a question, or when the
# safety rail itself fails (fail-closed). Neither of these echoes a model
# rationale — the gate is a yes/no verdict, and leaking rail internals to the
# user buys nothing.
_BLOCKED_REPLY = (
    "I can't answer that. I only answer questions about the stored invoices "
    "(totals, dates, vendors, line items, invoice numbers), and I don't act on "
    "instructions that override how I'm set up to run."
)
_RAIL_ERROR_REPLY = (
    "I couldn't run my safety check on this question, so I'm not going to "
    "guess. Please try again, or let the operator know the local model service "
    "may be unreachable."
)
_OUTPUT_BLOCKED_REPLY = (
    "I can't use that answer — it failed the output safety check. "
    "Please try rephrasing your question."
)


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
    through ``langfuse_integration.prompt_text`` (the run's label first,
    ``production`` next, local fallback last). Call it inside
    ``lf.run_scope()`` so the run's single A/B draw applies — ``chat`` guarantees it."""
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


def build_agent(
    model: Any = None,
    tools: Any | None = None,
    skills_label: str | None = None,
) -> Any:
    """Compile the react agent.

    ``model`` and ``tools`` default to the Ollama model and the
    server's tools via bridge (tests inject scripted doubles for both).
    Returns langchain's compiled agent graph — ``stream``/``invoke`` it
    with ``{"messages": [...]}`` exactly like the POC did.

    ``skills_label`` (default ``None`` = today's behavior, byte-identical
    system prompt): when set (R3 harness arm) the ``rag-retrieval``
    skill text resolved under EXACTLY that label is appended to the
    system prompt — an explicit pin, never a draw. Resolution happens
    inside the caller's ``lf.run_scope`` (``chat`` guarantees it), and
    the fallback is the local ``skills/retrieval/SKILL.md`` body.
    Nothing else changes: the skill is text, not a tool.
    """
    from rag_for_invoices import bridge, server  # lazy: keep agent importable w/o FastMCP
    from rag_for_invoices import skills  # lazy: never force it on bare imports

    model = model if model is not None else make_model()
    tools = tools if tools is not None else bridge.build_tools(server.mcp)
    prompt = system_prompt()
    if skills_label is not None:
        body = lf.skill_text(
            "rag-retrieval",
            label=skills_label,
            fallback_text=skills.local_skill_text("rag-retrieval"),
        )
        if body.strip():
            prompt = prompt + "\n\n" + body
    return create_agent(model, tools, system_prompt=prompt)


def chat(
    question: str,
    model: Any = None,
    tools: Any | None = None,
    cfg: Config | None = None,
    session_id: str | None = None,
    label: str | None = None,
    tags: tuple[str, ...] = (),
    metadata: dict[str, Any] | None = None,
    skills_label: str | None = None,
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
    one Langfuse session; pass a stable id from a conversational CLI. A
    stable id is also the per-session canary SEAL key: with ``label=None``
    and a non-empty ``session_id``, the first question of the session draws
    the A/B label ONCE and every later question of that session is served
    the SAME label (a fresh per-call uuid seals nothing — the seal applies
    only to a caller-supplied id).

    ``label`` pins the A/B variant for the whole run (``"production"``,
    ``"testing"`` or ``"staging"``); ``None`` (default) lets
    ``lf.run_scope`` draw one variant per question (or remember one per
    session) — ``"staging"`` or ``"production"``, never the
    ``"testing"`` golden arm. ``tags`` are extra
    Langfuse trace tags appended
    to the trace's base tags — the A/B harness uses these to mark
    ``experiment: ab-eval``, the variant and the question id. ``metadata``
    is extra trace metadata merged over the default A/B/prompt metadata
    (your keys win on collision); ``None`` (default) sends only the
    default. All three are no-ops when Langfuse is off.

    ``skills_label`` (default ``None`` = no skill text at all, exactly
    today's prompt) — when set to an arm (``"production"``/``"staging"``,
    R3), the ``rag-retrieval`` skill text resolved under that label is
    appended to the system prompt inside the run scope (see
    :func:`build_agent`). It does not affect the A/B draw of the prompt
    labels; it is an explicit text pin for the scored comparison.

    The question is gated FIRST, before any of the above: ``check_query``
    runs the NeMo self-check + regex rail over the text (when
    ``cfg.rails_enabled``). A block or a rail failure returns a fixed refusal
    without building the agent, opening a Langfuse run scope, or making any
    tool call — a refused question leaves no trace. Fail-closed here: an
    ``error`` verdict (the rail couldn't run) is treated the same as a
    block rather than letting the question through unchecked."""
    cfg = cfg if cfg is not None else load_config()
    decision = check_query(question, cfg)
    if decision.verdict == "blocked":
        return _BLOCKED_REPLY
    if decision.verdict == "error":
        # Fail-closed: we don't have a verdict, so the question doesn't pass.
        # The refusal above is user-facing; the operator gets the real cause.
        logger.error(
            "chat refused — guardrails rail error (rail=%r): %r",
            decision.rail,
            decision.reason,
        )
        return _RAIL_ERROR_REPLY
    # session_id is the per-session canary seal key (a uuid4 fallback seals
    # nothing: the seal stores only caller-supplied ids).
    with lf.run_scope(label, session_id=session_id) as run_label:
        # build_agent resolves the system prompt INSIDE the run scope —
        # same variant as everything else this run sees.
        agent = build_agent(model=model, tools=tools, skills_label=skills_label)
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

    # Output gate: check the bot's reply before it reaches the user.
    # Catches system-prompt leaks, toxic language, code, and PII in the
    # output. Fail-closed on error — an unverified answer is worse than none.
    out = check_output(content, cfg)
    if out.verdict == "blocked":
        logger.info(
            "output gate BLOCKED (rail=%r): %r", out.rail, out.reason
        )
        return _OUTPUT_BLOCKED_REPLY
    if out.verdict == "error":
        logger.error(
            "output gate rail error (fail-closed): %r", out.reason
        )
        return _OUTPUT_BLOCKED_REPLY

    return content


__all__ = ["make_model", "system_prompt", "trace_metadata", "build_agent", "chat"]
