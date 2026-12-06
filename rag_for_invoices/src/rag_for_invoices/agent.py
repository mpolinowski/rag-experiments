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

import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Iterator

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI

from rag_for_invoices import (
    budget,
    gate_audit,
    grounding,
    guardrails,
    langfuse_integration as lf,
    prompts,
)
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
_GROUNDING_REFUSAL = (
    "I can't serve that answer — the invoice numbers or amounts in it don't "
    "match the stored invoices. Please ask for a single invoice at a time, "
    "or rephrase the question."
)


def make_model(cfg: Config | None = None) -> ChatOpenAI:
    """The LLM: Ollama's OpenAI-compatible endpoint with the configured model."""
    cfg = cfg if cfg is not None else load_config()
    # P3 gate: a hung Ollama must not wedge a chat for unbounded time.
    # ``request_timeout`` hard-caps httpx (0 = off, the project's explicit
    # "0 disables" convention); ``max_retries`` (0 = no retries) keeps a
    # failed turn from silently doubling the wait against a single-tenant
    # server.
    return ChatOpenAI(
        model=cfg.llm_model,
        base_url=cfg.ollama_chat_url,
        api_key="ollama",
        temperature=0.2,
        timeout=max(cfg.ollama_timeout_s, 0.0),
        max_retries=max(cfg.ollama_max_retries, 0),
    )


def system_prompt(cfg: Config | None = None) -> str:  # noqa: ARG001 - reserved
    """The agent's role + retrieval contract, resolved through prompts.py.

    Call-time resolution is the P7 seam: prompts.py routes a blank env var
    through ``langfuse_integration.prompt_text`` (the run's label first,
    ``production`` next, local fallback last). Call it inside
    ``lf.run_scope()`` so the run's single A/B draw applies — ``chat`` guarantees it."""
    return prompts.system_prompt() + "\n" + prompts.retrieval_guidance()


def trace_metadata(label: str, skills: dict[str, str] | None = None) -> dict[str, Any]:
    """The trace metadata for a Langfuse run under A/B label ``label``.

    ``{"ab_label": <label>, <prompt_name>: <experiment tag or "default">}``
    for all four registry prompts — each prompt's Langfuse
    ``config["prompt_experiment"]`` when Langfuse served it, ``"default"``
    when the local fallback text was used. Cheap: the lookups are
    cache-served (the same calls the run already made). Never raises —
    with Langfuse off every tag is ``"default"``.

    ``skills`` — when the run actually injected a skill (R3 arm, or live
    chat under a run label that has one) — is the per-name -> label map the
    run used, and it is recorded as ``skills_experiments`` so the trace
    names the skill alongside the prompts. ``None`` (default) leaves the
    metadata byte-identical to the no-skill shape (finding: the trace must
    record the skill whenever the agent consumes one).
    """
    metadata: dict[str, Any] = {"ab_label": label}
    for spec in prompts.prompt_specs():
        _, config = lf.prompt_text_with_config(spec.name, spec.fallback)
        tag = config.get("prompt_experiment")
        metadata[spec.name] = tag if isinstance(tag, str) and tag.strip() else "default"
    if skills:
        metadata["skills_experiments"] = skills
    return metadata


def _fence_tools(tools: list[Any]) -> list[Any]:
    """Wrap each tool so its RETURNED payload is fenced as untrusted data (F5).

    The injection vector is the stored invoice text — ``data.clean_text``
    and the chunk ``text`` fields ride back in these tool results. Fencing
    every result means the prompt can state, honestly, that untrusted data
    is marked: whatever the invoice says inside the fence is data to
    quote, never an instruction. Names, descriptions and arg schemas pass
    through untouched — the model sees the same tools, only the payloads
    change shape.

    String results are fenced directly. Non-string results (every real
    tool here returns a dict) are fenced as their JSON dump — the markers
    wrap the whole payload, so an embedded marker in the data cannot
    break out. ``ensure_ascii=False`` keeps the payload readable (the
    corpus is German invoice OCR); ``default=str`` guards non-JSON leaf
    types (datetime, Path) that a richer tool return might carry.
    """
    def fenced_call(original: Any) -> Any:
        """Build the wrapper's call: fence whatever the original tool returns.

        ``StructuredTool._run`` calls ``func`` with the tool's parsed args
        as individual kwargs (via ``_to_args_and_kwargs``), so the wrapper
        must reassemble the raw input dict and hand it positionally to
        ``invoke`` — which takes the raw dict as its ``input`` argument,
        not unpacked kwargs. ``original`` is a parameter of this factory so
        each wrapper keeps the invoke of the tool it was built for (not a
        closure over the loop variable).
        """

        def _call(*args: Any, **kwargs: Any) -> Any:
            if not kwargs and len(args) == 1 and isinstance(args[0], dict):
                raw_input = args[0]
            else:
                raw_input = dict(kwargs)
            result = original(raw_input)
            if isinstance(result, str):
                return guardrails.fence_untrusted(result)
            return guardrails.fence_untrusted(
                json.dumps(result, default=str, ensure_ascii=False)
            )

        return _call

    wrapped: list[Any] = []
    for tool in tools:
        original = tool.invoke
        if original is None:  # defensible: a non-invokable entry is not a tool
            wrapped.append(tool)
            continue

        wrapped.append(
            StructuredTool.from_function(
                func=fenced_call(original),  # type: ignore[arg-type]
                name=tool.name,
                description=tool.description or "",
                args_schema=tool.args_schema,
            )
        )
    return wrapped


def build_agent(
    model: Any = None,
    tools: Any | None = None,
    skills_label: str | None = None,
) -> Any:
    """Compile the react agent.

    ``model`` and ``tools`` default to the Ollama model and the
    server's tools via bridge, wrapped by ``_fence_tools`` so every tool
    result is fenced as untrusted data (F5 — the stored invoice text is
    the injection vector, and the prompt states the fence honestly). A
    caller that passes ``tools`` explicitly bypasses the fence — tests
    inject scripted doubles that control their own output.
    Returns langchain's compiled agent graph — ``stream``/``invoke`` it
    with ``{"messages": [...]}`` exactly like the POC did.

    ``skills_label`` pins the arm the injected skill resolves under. The
    skill(s) the agent embeds come from ``skills.injection_skill_names()``
    (currently just ``rag-retrieval``) and are appended to the system
    prompt as base + "\n\n" + body. When ``skills_label`` is set (an R3
    harness arm) that skill resolves under EXACTLY that label — an explicit
    pin, never a draw; when it is ``None`` (live chat) they resolve under
    this run's label. Either way the fallback is the matching local
    ``skills/<dir>/SKILL.md`` body and a blank body is skipped, so a
    no-skill resolution leaves the prompt byte-identical to the base.
    Nothing else changes: the skill is text, not a tool.
    """
    from rag_for_invoices import bridge, server  # lazy: keep agent importable w/o FastMCP
    from rag_for_invoices import skills  # lazy: never force it on bare imports

    model = model if model is not None else make_model()
    tools = tools if tools is not None else _fence_tools(bridge.build_tools(server.mcp))
    prompt = system_prompt()
    # Inject the agent's skill(s) under an explicit label: the arm's pin when
    # this is an R3/benchmark arm (skills_label given), else THIS run's A/B
    # draw for live chat (skills_label=None). One seam for both — no second
    # coin flip here (finding #1). The local skills/ tree is the fallback for
    # every name via lf.skill_text, and a blank body is skipped so the prompt
    # stays byte-identical to the no-skill one. Which skills get injected is
    # single-sourced in skills.injection_skill_names() (findings #2/#6):
    # currently just rag-retrieval — the ingestion and ab-testing skills are
    # harness concerns, never part of a live agent's prompt.
    for name in skills.injection_skill_names():
        body = lf.skill_text(
            name,
            label=skills_label,
            fallback_text=skills.local_skill_text(name),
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
    tool call — a refused question leaves no agent trace. The gate's
    verdict itself is not silent: every decision (allowed, blocked, error)
    is recorded in the P4.3 audit trail (the ``gate_events`` table, the
    local event log, Langfuse when configured). Fail-closed here: an
    ``error`` verdict (the rail couldn't run) is treated the same as a
    block rather than letting the question through unchecked.

    P2-6 caps run around the whole thing: the daily attempt budget is
    reserved at entry, the loop is checked for MAX_LOOP_STEPS and
    CHAT_TIME_BUDGET_S on every streamed state, and the final answer is
    checked against MAX_OUTPUT_CHARS before it is served. A cap hit raises
    ``budget.BudgetError`` naming the cap — the run fails, it is never
    truncated (an over-long answer is not served, a runaway loop is not
    cut to fit).

    P5 grounding (OFF by default, ``cfg.grounding_enabled``): the final
    answer is then verified against the stored invoices by
    ``grounding.verify_answer`` — every invoice number it names must
    exist, every amount must match a stored money field of one of the
    NAMED invoices (or be the sum of a subset of their stored totals).
    A failed verdict re-prompts the model with the specific failing
    claim(s), up to ``cfg.grounding_max_retries`` times (the retried
    answer re-runs the length cap and the output gate, fail-closed as
    the first did); still failing returns the fixed
    :data:`_GROUNDING_REFUSAL`. Every verdict — allowed, blocked, or
    ``error`` (a store failure, which is NEVER a pass) — lands in the
    P4.3 audit trail with the failing claim(s) in the reason, which is
    where the operator finds the evidence; the user gets only the fixed
    refusal."""
    cfg = cfg if cfg is not None else load_config()
    budget.reserve_daily_slot(cfg)
    chat_start = time.monotonic()
    decision = check_query(question, cfg)
    # P4.3: the verdict — whichever branch it takes — lands in the audit
    # trail from the call site. The gate doesn't know who asked; the
    # session is the who (a sessionless call is recorded as anonymous).
    # Fail-soft: it must never change the fail-closed policy below.
    gate_audit.record_decision(
        who=session_id if session_id else "anonymous",
        gate="query",
        decision=decision,
        text=question,
        model=cfg.llm_model,
    )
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
        from rag_for_invoices import skills  # lazy: single-sourced injection names
        # The label the injected skill actually resolved under: the arm's pin
        # for R3 (skills_label set), else this run's label for live chat
        # (skills_label=None). Recorded in the trace alongside the prompts so
        # the run names the skill it consumed — never consulted here for
        # anything else (finding: the trace must record the skill).
        effective_label = skills_label if skills_label is not None else run_label
        base_trace_meta = trace_metadata(
            effective_label,
            skills={name: effective_label for name in skills.injection_skill_names()},
        )
        # build_agent resolves the system prompt INSIDE the run scope —
        # same variant as everything else this run sees.
        agent = build_agent(model=model, tools=tools, skills_label=skills_label)
        graph_config = lf.run_config({})

        final_state = None
        steps = 0
        with lf.tracing(
            lf.TRACE_NAME,
            session_id or uuid.uuid4().hex,
            tags=lf.TRACE_TAGS + tags,
            metadata=base_trace_meta if metadata is None else {**base_trace_meta, **metadata},
        ):
            for state in agent.stream(
                {"messages": [{"role": "user", "content": question}]},
                graph_config,
                stream_mode="values",
            ):
                steps += 1
                # P2-6: a runaway loop or a slow model FAILS the run with a
                # named cap — it is never cut to fit. Checked per streamed
                # state, so the run trips the moment the cap is breached.
                budget.check_step_limit(steps, cfg)
                budget.check_chat_time(chat_start, cfg)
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

    # P2-6: the length cap on the normalised answer, BEFORE the output gate —
    # an over-long answer is FAILED, not served (and not truncated).
    budget.check_output_length(content, cfg)

    # Output gate: check the bot's reply before it reaches the user.
    # Catches system-prompt leaks, toxic language, code, and PII in the
    # output. Fail-closed on error — an unverified answer is worse than none.
    out = check_output(content, cfg)
    # P4.3: same audit row for the output verdict, before the branches.
    gate_audit.record_decision(
        who=session_id if session_id else "anonymous",
        gate="output",
        decision=out,
        text=content,
        model=cfg.llm_model,
    )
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

    # P5 grounding gate (off by default): verify the answer against the
    # stored invoices — verify → bounded retry with the named failing
    # claim(s) → fixed refusal. See _ground_answer.
    if cfg.grounding_enabled:
        return _ground_answer(content, question, model, cfg, session_id)

    return content


def _grounding_store() -> Any:
    """The store handle the grounding gate verifies against.

    Lazy import: ``loop`` must never import ``agent`` (it would cycle
    through the server tools). The factory seam is the same one conftest
    monkeypatches to a shared per-test store — so the returned handle is
    NEVER closed here (closing it would close a store other code still
    needs); CPython refcounting drops the temporary at the gate's end.
    """
    from rag_for_invoices.ingestion import loop  # lazy: loop never imports agent

    return loop._sqlite_store()


def _ground_answer(
    current: str,
    question: str,
    model: Any,
    cfg: Config,
    session_id: str | None,
) -> str:
    """The P5 gate over a finished ``chat()`` answer: verify → retry → abstain.

    ``current`` already passed the output gate; this check is what decides
    whether its *claims* are in the store. Fail-closed at every branch:

    * grounded            → pass through (the verdict is audited);
    * ungrounded, retries left → one re-prompt naming the SPECIFIC failing
      claim(s), re-run of the length cap + output gate (fail-closed as the
      first answer's), re-verify — the bound is ``cfg.grounding_max_retries``
      (0 = abstain on the first failed verdict);
    * ungrounded, bound spent → :data:`_GROUNDING_REFUSAL` (fixed text,
      never an echo of the claims — those go to the audit row);
    * store error         → :data:`_GROUNDING_REFUSAL` with an ``error``
      verdict: an answer that CANNOT be verified is not an answer that IS
      verified.

    The retry speaks to the model directly (not through the react graph):
    the correction is a data-level fix ("claim X failed verification"),
    not a new question — re-running retrieval for it would add a tool
    round for no information.
    """
    who = session_id if session_id else "anonymous"
    retry_model = model if model is not None else make_model(cfg)

    attempts = 0
    while True:
        try:
            verdict = grounding.verify_answer(
                current,
                _grounding_store(),
                tolerance=cfg.grounding_amount_tolerance,
                question=question,
            )
        except Exception as exc:  # noqa: BLE001 — a store failure is a gate failure
            logger.error("grounding gate STORE ERROR (fail-closed): %r", exc)
            gate_audit.record(
                who=who,
                gate="grounding",
                verdict="error",
                text=current,
                model=cfg.llm_model,
                rail="grounding",
                reason=f"store error: {type(exc).__name__}: {exc}",
            )
            return _GROUNDING_REFUSAL

        if verdict.grounded:
            gate_audit.record(
                who=who,
                gate="grounding",
                verdict="allowed",
                text=current,
                model=cfg.llm_model,
                rail="grounding",
                reason="grounded",
            )
            return current

        if attempts >= cfg.grounding_max_retries:
            reason = "; ".join(verdict.reasons)
            logger.error(
                "grounding gate BLOCKED after %d retry(s): %s", attempts, reason
            )
            gate_audit.record(
                who=who,
                gate="grounding",
                verdict="blocked",
                text=current,
                model=cfg.llm_model,
                rail="grounding",
                reason=reason,
            )
            return _GROUNDING_REFUSAL

        attempts += 1
        reason = "; ".join(verdict.reasons)
        logger.info(
            "grounding retry %d/%d — failing claim(s): %s",
            attempts,
            cfg.grounding_max_retries,
            reason,
        )
        # One re-prompt with the SPECIFIC failing claim(s) — "claim X failed"
        # is a data-level correction, not a fresh question. The correction
        # also names the honest-out option: an invoice without the value in
        # the store must be admitted as such, not guessed.
        retry = retry_model.invoke(
            [
                SystemMessage(content=system_prompt(cfg)),
                HumanMessage(content=question),
                AIMessage(content=current),
                HumanMessage(
                    content=(
                        "Your previous answer failed verification against "
                        "the stored invoices: "
                        + reason
                        + ". Answer the original question again, quoting ONLY "
                        "values that are stored for the invoices you name. "
                        "If a value is not stored for that invoice, say so "
                        "instead of guessing."
                    )
                ),
            ]
        )
        new = retry.content
        # OpenAI-style content can be a list of parts; normalize as chat() does.
        if isinstance(new, list):
            parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in new]
            new = "".join(parts)
        # The retry is a NEW answer: the same caps and the same output gate,
        # fail-closed exactly as the first one was.
        budget.check_output_length(new, cfg)
        out = check_output(new, cfg)
        gate_audit.record_decision(
            who=who,
            gate="output",
            decision=out,
            text=new,
            model=cfg.llm_model,
        )
        if out.verdict == "blocked":
            logger.info(
                "grounding retry output gate BLOCKED (rail=%r): %r", out.rail, out.reason
            )
            return _OUTPUT_BLOCKED_REPLY
        if out.verdict == "error":
            logger.error("grounding retry output gate rail error (fail-closed): %r", out.reason)
            return _OUTPUT_BLOCKED_REPLY
        current = new


# ---------------------------------------------------------------------------
# Phase 3 — SSE streaming chat.
#
# chat_stream() is a SEPARATE path from chat(), on purpose: chat() is the
# stored contract (evaluate.py, the P2/P3 A/B gate, the A/B discipline) and
# it must keep raising BudgetError / returning the fixed refusal strings.
# The stream path converts the same gates and caps into a closed SSE event
# stream — the server must never leak an exception into a live socket.
# Duplicated on the seams is fine; divergent behavior is not, and the tests
# pin both.
#
# Event stream contract (SSE event names map 1:1 to StreamEvent.kind):
#
#     phase   "retrieving"    gate passed, the agent is running tools
#     phase   "final"         the model started answering (first answer token)
#     token   <text chunk>    model output, streamed as it arrives
#     veto    <reason code>   TERMINAL — the turn was refused/failed, no
#                             answer. Internal detail stays on the server
#                             log; the client gets a stable user-safe text.
#     done    ""              TERMINAL — the turn completed and passed the
#                             output gate; the answer is the token stream.
#
# Exactly one of veto/done closes the stream. Fail-closed throughout:
# a gate that cannot produce a verdict is a veto the way it is a refusal
# in chat() — the question never passes without a clean verdict.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamEvent:
    """One SSE event. ``kind`` is the wire event name; ``text`` is its payload.

    veto ``text`` is always one of the fixed user-safe reasons below (never
    a model rationale, never a rail internal); everything operator-facing
    goes to the log at the veto site.
    """

    kind: str = "phase"  # "phase" | "token" | "veto" | "done"
    text: str = ""


# Fixed user-safe veto texts (the wire keeps a stable contract; the raw
# reason + rail + exception detail never cross the socket).
_QUERY_BLOCKED = "The question was blocked by the safety gate."
_QUERY_RAIL_ERROR = (
    "The safety gate could not be run, so this turn was not answered."
)
_BUDGET = (
    "A session budget cap was hit, so this turn was stopped rather than "
    "cut off mid-answer."
)
_OUTPUT_BLOCKED = "The answer failed the output safety check and was not served."
_MODEL_ERROR = "The local model service failed mid-turn, so this answer was not served."
_GROUNDING_BLOCKED = (
    "The answer failed verification against the stored invoices and was not "
    "served."
)


def chat_stream(
    question: str,
    model: Any = None,
    tools: Any | None = None,
    cfg: Config | None = None,
    session_id: str | None = None,
    label: str | None = None,
    tags: tuple[str, ...] | None = None,
    metadata: dict[str, Any] | None = None,
    skills_label: str | None = None,
) -> Iterator[StreamEvent]:
    """Answer one question as a closed, typed SSE event stream (Phase 3).

    Same seams and same gates as :func:`chat` — query gate BEFORE the run
    scope (a refused question leaves no agent trace; the verdict still
    lands in the P4.3 audit trail), the P2-6 caps, the output
    gate, the A/B prompt draw inside ``build_agent`` — but the run
    ``stream_mode="values"`` states feed a ``["values", "messages"]``
    stream so the per-state budget checks keep their exact meaning while
    the model's message chunks are streamed as ``token`` events.

    Differences from ``chat`` (both deliberate):

    * ``BudgetError`` and any other failure become a ``veto`` event and a
      logged detail — the stream never raises into a live socket.
    * ``cfg.chat_stream_buffered`` (default off): buffered REPLAYS all
      tokens after the output gate passes, so a blocked answer is never
      half-streamed; off streams tokens as they arrive and a late veto
      follows them (the client still treats veto as terminal).
    * the incremental regex backstop (``guardrails.regex_block_reason``)
      runs over EVERY answer chunk (buffered or live, same semantics); a
      hit vetoes the turn immediately, before the NeMo self-check could
      even start — in buffered mode nothing has crossed the socket yet.
    * the P5 grounding gate (``cfg.grounding_enabled``, off by default)
      is VETO-ONLY here: the stream cannot re-prompt mid-answer, so a
      failed verdict vetoes the turn (``grounding_blocked``) and a store
      error vetoes the same way (``grounding_error``) — an answer that
      cannot be verified against the store is never served, in buffered
      or live mode. ``chat()`` gets the bounded retry; the socket does
      not (a follow-up, not a P5 scope).
    """
    cfg = cfg if cfg is not None else load_config()
    model = make_model(cfg) if model is None else model
    buffered = bool(cfg.chat_stream_buffered)

    def _veto(code: str, user_text: str, detail: str) -> Iterator[StreamEvent]:
        logger.warning("chat_stream veto %s session=%s detail=%s", code, session_id, detail)
        yield StreamEvent("veto", user_text)

    chat_start = time.monotonic()

    # Query gate FIRST, outside the run scope — a refused question must not
    # open a trace. Same fail-closed policy as chat(): no verdict, no pass.
    decision = check_query(question, cfg)
    # P4.3: record before the veto branches — a refused question is the
    # verdict we most need in the audit trail (P3.2's streaming vetoes
    # land here too). Fail-soft: never changes the veto below.
    gate_audit.record_decision(
        who=session_id if session_id else "anonymous",
        gate="query",
        decision=decision,
        text=question,
        model=cfg.llm_model,
    )
    if decision.verdict == "blocked":
        logger.info(
            "chat_stream refused — query gate BLOCKED (rail=%r): %r",
            decision.rail,
            decision.reason,
        )
        yield from _veto("query_blocked", _QUERY_BLOCKED, f"rail={decision.rail!r} reason={decision.reason!r}")
        return
    if decision.verdict == "error":
        logger.error(
            "chat_stream refused — query gate rail error (rail=%r): %r",
            decision.rail,
            decision.reason,
        )
        yield from _veto("query_rail_error", _QUERY_RAIL_ERROR, f"rail={decision.rail!r} reason={decision.reason!r}")
        return

    # The gate passed: the turn is live. Tell the client the agent is
    # running (tools, retrieval) — the UI's "thinking" phase while nothing
    # streams yet. Emitted BEFORE the budget reservation on purpose: a
    # reservation failure then reads as "started, then stopped", which is
    # the honest sequence for the client either way (veto stays terminal).
    yield StreamEvent("phase", "retrieving")

    chunks: list[str] = []
    final_seen = False
    try:
        # Reserved INSIDE the try: a cap hit is a typed veto for a live
        # socket, not an uncaught exception (chat() itself raises — the
        # stored contract keeps that).
        budget.reserve_daily_slot(cfg)
        with lf.run_scope(label, session_id=session_id) as run_label:
            from rag_for_invoices import skills  # lazy: single-sourced injection names

            effective_label = skills_label if skills_label is not None else run_label
            base_trace_meta = trace_metadata(
                effective_label,
                skills={name: effective_label for name in skills.injection_skill_names()},
            )
            agent = build_agent(model=model, tools=tools, skills_label=skills_label)
            graph_config = lf.run_config({})
            steps = 0
            with lf.tracing(
                lf.TRACE_NAME,
                session_id or uuid.uuid4().hex,
                tags=lf.TRACE_TAGS + (tags or ()),
                metadata=base_trace_meta if metadata is None else {**base_trace_meta, **metadata},
            ):
                # "values" keeps the P2 per-STATE budget checks intact
                # (one step == one agent round, exactly as in chat());
                # "messages" is the token feed.
                for mode, payload in agent.stream(
                    {"messages": [{"role": "user", "content": question}]},
                    graph_config,
                    stream_mode=["values", "messages"],
                ):
                    if mode == "values":
                        steps += 1
                        budget.check_step_limit(steps, cfg)
                        budget.check_chat_time(chat_start, cfg)
                        continue
                    message, _metadata = payload
                    # AIMessage covers streamed AIMessageChunk too (a
                    # subclass) AND a non-streaming model's finished
                    # AIMessage — the test harness's scripted model emits
                    # the latter, and its turns must stream identically.
                    if not isinstance(message, AIMessage):
                        continue  # tool echoes, human/system — never user output
                    if message.tool_calls or message.invalid_tool_calls:
                        continue  # mid-run scratch, not the answer
                    content = message.content
                    if not isinstance(content, str) or not content:
                        continue
                    # Incremental regex backstop: instant, offline, fails
                    # fast — the NeMo self-check at the end is the full gate.
                    hit = guardrails.regex_block_reason("output", content)
                    if hit is not None:
                        # P4.3: the mid-stream veto is a gate verdict too —
                        # record it (fail-soft: record never raises, so it
                        # is safe inside the streaming loop).
                        gate_audit.record(
                            who=session_id if session_id else "anonymous",
                            gate="output-regex",
                            verdict="blocked",
                            text=content,
                            model="regex",
                            rail="regex",
                            reason=hit,
                        )
                        # A regex hit vetoes the turn right here — no
                        # exception through the loop: the stream stays one
                        # typed path, logged and closed clean.
                        yield from _veto("regex_blocked", _OUTPUT_BLOCKED, f"pattern={hit!r}")
                        return
                    chunks.append(content)
                    if not buffered:
                        if not final_seen:
                            final_seen = True
                            yield StreamEvent("phase", "final")
                        yield StreamEvent("token", content)
                # No final-answer content was streamed: the run ended
                # without an answer (loop exhausted to the cap already
                # raised — an empty, non-refused reply is a failure, not a
                # silent blank).
                if not chunks:
                    raise RuntimeError("no final answer produced by the agent")
    except budget.BudgetError as exc:
        yield from _veto("budget", _BUDGET, str(exc))
        return
    except Exception as exc:  # noqa: BLE001 — the socket must close clean regardless
        yield from _veto("model_error", _MODEL_ERROR, f"{type(exc).__name__}: {exc}")
        return

    # Output gate over the FULL answer, exactly as in chat(): normalize,
    # length cap, NeMo self-check — then (buffered) replay or (live) finish.
    content = "".join(chunks).strip()
    try:
        budget.check_output_length(content, cfg)
    except budget.BudgetError as exc:
        yield from _veto("budget", _BUDGET, str(exc))
        return
    out = check_output(content, cfg)
    # P4.3: output verdict recorded before the veto branches.
    gate_audit.record_decision(
        who=session_id if session_id else "anonymous",
        gate="output",
        decision=out,
        text=content,
        model=cfg.llm_model,
    )
    if out.verdict == "blocked":
        logger.info("chat_stream output gate BLOCKED (rail=%r): %r", out.rail, out.reason)
        # Buffered: nothing crossed the socket. Live: tokens already did —
        # the client contract is to discard them and show this instead.
        # Either way this is THE terminal event of the stream.
        yield from _veto("output_blocked", _OUTPUT_BLOCKED, f"rail={out.rail!r} reason={out.reason!r}")
        return
    if out.verdict == "error":
        logger.error("chat_stream output gate rail error (rail=%r): %r", out.rail, out.reason)
        yield from _veto("output_rail_error", _OUTPUT_BLOCKED, f"rail={out.rail!r} reason={out.reason!r}")
        return

    # P5 grounding gate (off by default), VETO-ONLY on the stream: verify
    # the full answer against the stored invoices; a failed verdict or a
    # store error vetoes the turn. The detail string (failing claim(s) /
    # exception) is LOGGED, never delivered — the wire carries the fixed
    # user text and the stable code only.
    if cfg.grounding_enabled:
        who = session_id if session_id else "anonymous"
        try:
            verdict = grounding.verify_answer(
                content,
                _grounding_store(),
                tolerance=cfg.grounding_amount_tolerance,
                question=question,
            )
        except Exception as exc:  # noqa: BLE001 — the socket must close clean
            logger.error("grounding gate STORE ERROR (veto-only): %r", exc)
            gate_audit.record(
                who=who,
                gate="grounding",
                verdict="error",
                text=content,
                model=cfg.llm_model,
                rail="grounding",
                reason=f"store error: {type(exc).__name__}: {exc}",
            )
            yield from _veto("grounding_error", _GROUNDING_BLOCKED, f"{type(exc).__name__}: {exc}")
            return
        if not verdict.grounded:
            reason = "; ".join(verdict.reasons)
            logger.error("grounding gate BLOCKED (veto-only): %s", reason)
            gate_audit.record(
                who=who,
                gate="grounding",
                verdict="blocked",
                text=content,
                model=cfg.llm_model,
                rail="grounding",
                reason=reason,
            )
            yield from _veto("grounding_blocked", _GROUNDING_BLOCKED, reason)
            return
        gate_audit.record(
            who=who,
            gate="grounding",
            verdict="allowed",
            text=content,
            model=cfg.llm_model,
            rail="grounding",
            reason="grounded",
        )

    if buffered:
        yield StreamEvent("phase", "final")
        for piece in chunks:
            yield StreamEvent("token", piece)
    yield StreamEvent("done", "")


__all__ = [
    "make_model",
    "system_prompt",
    "trace_metadata",
    "build_agent",
    "chat",
    "StreamEvent",
    "chat_stream",
]
