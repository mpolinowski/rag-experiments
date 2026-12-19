"""Incident coalescing (P1) — one open incident per (camera_id, rule).

Ported from netops_agent's store-side coalescing, adapted to the rule-alert
shape. The ledger is the only thing that turns RuleAlerts into incidents:

- first match in a window OPENS an incident (status: open)
- further matches for the same (rule, camera) inside the coalesce window
  ABSORB into it (match_count grows, window slides, status untouched)
- resolved incidents also absorb — post-resolution suppression: a rule that
  just fired and was resolved does not immediately re-open for the same
  window (MISSION.md rules v1)
- needs_human incidents do NOT absorb: a human owns that one, but a fresh
  burst after hand-off deserves its own incident

window_key: the schema predates a dedicated column (P0 locked the schema,
it never migrates mid-build). In v1 every rule keys windows by camera, so
(rule, camera_id) is the window key; multi-camera correlation rules (P4+)
will add the column when they exist.
"""

from __future__ import annotations

from dataclasses import dataclass

from .rules import RuleAlert
from .store import (
    STATUS_INVESTIGATING,
    STATUS_NEEDS_HUMAN,
    STATUS_OPEN,
    STATUS_RESOLVED,
    Store,
)

# Statuses that absorb a new match instead of opening a second incident.
# needs_human is excluded on purpose (see module docstring).
ABSORBING_STATUSES = (STATUS_OPEN, STATUS_INVESTIGATING, STATUS_RESOLVED)


@dataclass(frozen=True)
class IncidentOutcome:
    """What the ledger did with one alert."""

    incident_id: int
    created: bool
    absorbed: bool
    status: str
    match_count: int
    detail: str


class IncidentLedger:
    def __init__(self, store: Store, *, coalesce_window_s: float = 300.0):
        self._store = store
        self._coalesce_window_s = coalesce_window_s

    def register(self, alert: RuleAlert, *, ts: float) -> IncidentOutcome:
        existing = self._store.find_incident(
            alert.rule,
            alert.camera_id,
            statuses=ABSORBING_STATUSES,
            since_ts=ts - self._coalesce_window_s,
        )
        if existing is not None:
            self._store.absorb_incident(
                int(existing["id"]), ts=ts, detail=alert.detail
            )
            return IncidentOutcome(
                incident_id=int(existing["id"]),
                created=False,
                absorbed=True,
                status=str(existing["status"]),
                match_count=int(existing["match_count"]) + 1,
                detail=alert.detail,
            )
        incident_id = self._store.create_incident(
            rule=alert.rule,
            camera_id=alert.camera_id,
            severity=alert.severity,
            detail=alert.detail,
            ts=ts,
        )
        return IncidentOutcome(
            incident_id=incident_id,
            created=True,
            absorbed=False,
            status=STATUS_OPEN,
            match_count=1,
            detail=alert.detail,
        )