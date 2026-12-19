"""Dispatcher: hands the pydantic report to the agent, fail closed.

The MCP protocol is request/response — a tool cannot push an event to
an agent. Escalation is app code: the watcher calls
``agent.invoke(report)`` itself, synchronously, under a timeout.

Failure behavior (never silently drop an incident):

- Agent raises or times out  -> incident requeued (status back to
  ``new``), dispatch recorded in the audit trail. After the retry
  budget is exhausted the incident lands in ``needs_human``.
- Agent runs but never calls resolve/escalate -> same requeue path:
  an unresolved incident is not a finished investigation.
- Success (agent recorded an outcome) -> incident already carries its
  terminal status; the dispatcher just audits the run.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Any, Protocol

from netops_agent.report import IncidentReport
from netops_agent.store import STATUS_RESOLVED, STATUS_ESCALATED, Store


class AgentLike(Protocol):
    def investigate(self, message_text: str) -> str: ...


@dataclass
class DispatchResult:
    status: str  # resolved | escalated | requeued | timeout | error
    detail: str = ""


class Dispatcher:
    def __init__(
        self,
        *,
        store: Store,
        agent: AgentLike,
        timeout_s: float = 180.0,
    ) -> None:
        self.store = store
        self.agent = agent
        self.timeout_s = timeout_s

    def dispatch(self, report: IncidentReport) -> dict[str, Any]:
        """Synchronous dispatch with timeout. Returns {status, detail}."""
        incident_id = report.incident_id
        message = report.to_agent_message()

        self.store.mark_dispatched(
            incident_id, ts=time.time(), report_json=report.model_dump_json()
        )

        pool = ThreadPoolExecutor(max_workers=1)
        try:
            future = pool.submit(self.agent.investigate, message)
            try:
                final_text = future.result(timeout=self.timeout_s)
            except FutureTimeout:
                self.store.requeue_incident(
                    incident_id,
                    ts=time.time(),
                    reason=f"agent timed out after {self.timeout_s:.0f}s",
                )
                return {"status": "timeout", "detail": "agent timed out"}
            except Exception as exc:
                self.store.requeue_incident(
                    incident_id, ts=time.time(), reason=f"agent error: {exc}"
                )
                return {"status": "error", "detail": str(exc)}
        finally:
            pool.shutdown(wait=False)

        # Did the agent actually record an outcome?
        incident = self.store.get_incident(incident_id)
        status = (incident or {}).get("status", "new")
        if status in (STATUS_RESOLVED, STATUS_ESCALATED):
            self.store.record_action(
                incident_id=incident_id,
                tool="agent_run",
                actor="agent",
                arguments={},
                result={
                    "status": status,
                    # the five-part conclusion IS the audit artifact —
                    # keep it, bounded so the actions table stays small
                    "final_text": final_text[:4000],
                    "final_text_len": len(final_text),
                },
            )
            return {"status": status, "detail": final_text}

        # Agent finished without recording an outcome — fail closed.
        self.store.requeue_incident(
            incident_id,
            ts=time.time(),
            reason="agent finished without resolve/escalate",
        )
        return {"status": "requeued", "detail": "no outcome recorded"}