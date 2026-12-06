"""Gate verdict audit (P4.3) — every guardrail decision, recorded once.

Each guardrail verdict — the chat/query gate, the chat/output gate, the
chat_stream query gate, the streaming regex backstop, and the ingestion
gate on both finalize seams — lands in three places from the *call site*:

* the local JSONL event log (``observability.record_event``) — always,
  survives a Langfuse outage; the audit row's evidence line;
* Langfuse (best effort) — the operator-facing copy;
* the ``gate_events`` SQLite table — the queryable copy (the
  ``gate-audit`` CLI and the ``query_gate_events`` MCP tool read it).

The recording deliberately lives in ``loop.py`` / ``agent.py``, NOT inside
``guardrails.py``: the test seams monkeypatch ``check_ingestion`` /
``check_query`` / ``check_output`` wholesale, so anything recorded inside
the gate functions would be invisible to them — and the gate functions
don't know *who* asked (session id / image path), which is the "who"
column of the audit table.

Fail-soft by contract: a recording failure must never change the verdict
or the user-facing outcome (a blocked answer is blocked whether or not the
audit row landed). Failures are logged at ``error``/``warning`` — a gate
decision that vanishes from the audit trail is exactly the failure mode
this table exists to prevent. Sibling imports are local to the functions:
a module-level import of ``ingestion.loop`` would close an import cycle.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["record", "record_decision"]


def record(
    *,
    who: str,
    gate: str,
    verdict: str,
    text: str | None = None,
    model: str | None = None,
    rail: str | None = None,
    reason: str | None = None,
) -> None:
    """Record one gate verdict. Never raises — see the module docstring.

    ``who`` is the caller's identity (session id on the chat seams, image
    path on the ingestion seams); ``gate`` the decision point
    (``query`` / ``output`` / ``output-regex`` / ``ingestion``);
    ``verdict`` the gate's own vocabulary (``allowed`` / ``blocked`` /
    ``error``; the regex backstop records ``blocked`` with
    ``rail="regex"`` and the matched pattern as ``reason``).
    """
    # 1. Local event log — always, and record_event's own contract is
    #    never-raise (returns None + logs when the write fails). This copy
    #    is the one that survives a Langfuse outage.
    from . import observability  # local: keep import side-effect-free

    observability.record_event(
        "gate_event",
        who=who,
        gate=gate,
        verdict=verdict,
        rail=rail,
        reason=reason,
        model=model,
        text=text,
    )

    # 2. Langfuse — best-effort copy. Deliberately NOT fallback_event():
    #    that hard-codes the event name "pipeline_fallback", which would
    #    pollute the fallback-alert counters with ordinary verdicts.
    from . import langfuse_integration as lf

    client = lf._get_client()
    if client is not None:
        try:
            client.create_event(
                name="gate_event",
                input={"who": who, "gate": gate, "text": text},
                output={
                    "verdict": verdict,
                    "rail": rail,
                    "reason": reason,
                    "model": model,
                },
            )
        except Exception as exc:  # noqa: BLE001 — the verdict is already decided
            logger.warning("Langfuse gate event (gate=%s) failed: %s", gate, exc)

    # 3. The SQLite audit table — the queryable copy. Per-call temporary
    #    from the loop's factory, closed by refcounting (the server.py
    #    ownership rule), so a gate-audit failure degrades to a logged
    #    error, never an exception through the caller's gate branch.
    from .ingestion import loop  # local: gate_audit -> loop is a hard cycle otherwise

    # The factory call sits inside the try too: "never raises" covers a
    # broken factory, not just a broken record.
    try:
        store = loop._sqlite_store()
        store.record_gate_event(
            who=who,
            gate=gate,
            verdict=verdict,
            rail=rail,
            reason=reason,
            text=text,
            model=model,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "gate_events audit row not recorded (gate=%s verdict=%s who=%s): %s",
            gate,
            verdict,
            who,
            exc,
        )


def record_decision(
    *,
    who: str,
    gate: str,
    decision: Any,
    text: str | None = None,
    model: str | None = None,
) -> None:
    """Record a ``guardrails.GateDecision`` verdict (convenience over
    :func:`record`).

    For the rail-backed gates, which all return the same
    ``GateDecision(verdict, rail, reason)`` shape. The streaming regex
    backstop has no GateDecision — it calls :func:`record` directly with
    ``verdict="blocked"``, ``rail="regex"`` and the matched pattern.
    """
    record(
        who=who,
        gate=gate,
        verdict=decision.verdict,
        text=text,
        model=model,
        rail=decision.rail,
        reason=decision.reason,
    )
