"""The incident report: pydantic v2 model handed to the agent as a HumanMessage.

The report is the contract between the deterministic watcher and the
LLM. Everything in it is prepared by code — counters, coalesced
evidence samples, per-rule catch-case strings. The agent receives a
hypothesis, not a raw log dump, and its job is to verify or refute it
against the evidence store.

Bounded by design: evidence samples are capped, the JSON stays small
enough that a reasoning model's context is spent on investigation,
not on reading logs.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from netops_agent import rules


class Severity(str, Enum):
    info = "info"
    warning = "warning"
    high = "high"


class RuleName(str, Enum):
    rate_burst = "rate_burst"
    path_scan = "path_scan"
    error_burst = "error_burst"
    auth_probe = "auth_probe"


class EvidenceSample(BaseModel):
    """One recorded request, as the agent may cite it."""

    ts: float
    ip: str
    method: str = ""
    path: str = ""
    status: int | None = None
    user_agent: str = ""


MAX_EVIDENCE_SAMPLES = 8


class IncidentReport(BaseModel):
    """What the dispatcher hands the agent when a rule fires."""

    incident_id: int
    rule: RuleName
    severity: Severity
    ip: str
    detail: str = Field(description="prepared catch-case string from the rule engine")
    metric: dict[str, object] = Field(default_factory=dict)
    suggested_checks: list[str] = Field(default_factory=list)
    evidence: list[EvidenceSample] = Field(default_factory=list)
    fired_at: float = 0.0
    match_count: int = 1
    prior_history_note: str = Field(
        default="",
        description="what the store already knew about this IP before the alert",
    )

    @classmethod
    def from_alert(
        cls,
        *,
        incident_id: int,
        alert: rules.Alert,
        evidence: list[dict],
        prior_history_note: str = "",
        fired_at: float = 0.0,
        match_count: int = 1,
    ) -> "IncidentReport":
        """Build from a rule Alert plus bounded evidence rows.

        ``evidence`` entries are event dicts from the store; the newest
        ones are kept, capped at MAX_EVIDENCE_SAMPLES.
        """
        newest = sorted(evidence, key=lambda e: e.get("ts", 0.0), reverse=True)[
            :MAX_EVIDENCE_SAMPLES
        ]
        samples = [
            EvidenceSample(
                ts=float(e.get("ts", 0.0)),
                ip=str(e.get("ip", "")),
                method=str(e.get("method", "")),
                path=str(e.get("path", "")),
                status=e.get("status"),
                user_agent=str(e.get("user_agent", "")),
            )
            for e in reversed(newest)
        ]
        try:
            rule = RuleName(alert.rule)
        except ValueError:
            rule = RuleName.rate_burst  # defensive: unknown rule still reports
        try:
            severity = Severity(alert.severity)
        except ValueError:
            severity = Severity.warning
        return cls(
            incident_id=incident_id,
            rule=rule,
            severity=severity,
            ip=alert.ip,
            detail=alert.detail,
            metric=dict(alert.metric),
            suggested_checks=list(alert.checks),
            evidence=samples,
            fired_at=fired_at,
            match_count=match_count,
            prior_history_note=prior_history_note,
        )

    def to_agent_message(self) -> str:
        """The exact text the dispatcher sends as a HumanMessage."""
        return (
            "INCOMING INCIDENT REPORT\n"
            "========================\n"
            f"{self.model_dump_json(indent=2)}\n"
            "\n"
            "Investigate this incident with the evidence tools "
            "(get_ip_history, get_event_summary, get_incident, recent_events). "
            "Then record the outcome with resolve_incident (benign / false "
            "positive / explained) or escalate_incident (needs a human). "
            "End with your five-part conclusion: Finding / Evidence / Likely "
            "cause / Next checks / Unknowns."
        )