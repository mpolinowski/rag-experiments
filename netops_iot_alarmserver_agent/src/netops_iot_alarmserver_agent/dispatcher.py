"""Fail-closed dispatch (P1), ported from netops_agent in spirit.

An incident goes to an Investigator — the P2 agent behind this protocol
seam. Every failure path requeues the incident; after max_attempts the
incident goes to needs_human and stays there. Nothing silently drops:

- investigator answers        -> verdict recorded; the agent itself
                                 resolves or escalates the incident (P2)
- timeout / crash / anything -> attempt recorded as failed, incident
                                 requeued to open for retry
- budget exhausted            -> needs_human, never auto-retried again

The timeout worker is a daemon thread: a hung investigator must never
block process exit. That is a stopgap — P2's agent calls get real
cancellation.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Protocol

from .store import (
    STATUS_INVESTIGATING,
    STATUS_NEEDS_HUMAN,
    STATUS_OPEN,
    Store,
)

# Dispatch detail/verdict text is bounded like every other stored string.
MAX_DETAIL_CHARS = 4000


class AgentUnavailable(RuntimeError):
    """The investigator did not answer in time."""


class Investigator(Protocol):
    """P2 wires the real agent in here. Input: the incident row. Output:
    a verdict dict (bounded to MAX_DETAIL_CHARS when recorded)."""

    def investigate(self, incident: dict[str, Any]) -> dict[str, Any]: ...


def _bounded(text: str) -> str:
    return text[:MAX_DETAIL_CHARS]


def _call_with_timeout(fn, arg: Any, timeout_s: float) -> Any:
    result: dict[str, Any] = {}
    error: list[BaseException] = []

    def run() -> None:
        try:
            result["value"] = fn(arg)
        except BaseException as exc:  # relayed to the caller, never swallowed
            error.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        raise AgentUnavailable(f"investigator timed out after {timeout_s:.0f}s")
    if error:
        raise error[0]
    return result["value"]


class Dispatcher:
    def __init__(
        self,
        store: Store,
        investigator: Investigator,
        *,
        timeout_s: float = 30.0,
        max_attempts: int = 3,
        clock=time.time,
    ):
        self._store = store
        self._investigator = investigator
        self._timeout_s = timeout_s
        self._max_attempts = max_attempts
        self._clock = clock

    def dispatch(self, incident_id: int) -> str:
        """Run one dispatch attempt. Returns the incident's resulting status."""
        incident = self._store.get_incident(incident_id)
        if incident is None:
            raise KeyError(f"incident {incident_id} not found")
        if incident["status"] == STATUS_NEEDS_HUMAN:
            # A human owns it now; no automatic retries behind their back.
            return STATUS_NEEDS_HUMAN

        now = self._clock()
        self._store.set_incident_status(incident_id, STATUS_INVESTIGATING, ts=now)
        attempt = int(incident["dispatch_count"]) + 1

        try:
            verdict = _call_with_timeout(
                self._investigator.investigate, incident, self._timeout_s
            )
        except AgentUnavailable as exc:
            return self._record_failure(
                incident_id, attempt, now, outcome="timeout", detail=str(exc)
            )
        except Exception as exc:  # investigator crash — still fail closed
            return self._record_failure(
                incident_id, attempt, now, outcome="error", detail=str(exc)
            )

        detail = _bounded(json.dumps(verdict, default=str, sort_keys=True))
        self._store.record_dispatch(
            incident_id=incident_id, ts=now, attempt=attempt,
            outcome="ok", detail=detail,
        )
        # The investigator decides the outcome (P2): it may have resolved
        # the incident, escalated it, or left it investigating. Report
        # what it actually is now, not a stale guess.
        updated = self._store.get_incident(incident_id)
        return updated["status"] if updated else STATUS_INVESTIGATING

    def _record_failure(
        self,
        incident_id: int,
        attempt: int,
        now: float,
        *,
        outcome: str,
        detail: str,
    ) -> str:
        dispatch_count = self._store.record_dispatch(
            incident_id=incident_id, ts=now, attempt=attempt,
            outcome=outcome, detail=_bounded(detail),
        )
        if dispatch_count >= self._max_attempts:
            self._store.set_incident_status(
                incident_id,
                STATUS_NEEDS_HUMAN,
                ts=now,
                resolution=(
                    f"dispatch budget exhausted after {self._max_attempts} attempts"
                ),
            )
            return STATUS_NEEDS_HUMAN
        # Requeue for retry (netops_agent: back to new; here: back to open).
        self._store.set_incident_status(incident_id, STATUS_OPEN, ts=now)
        return STATUS_OPEN