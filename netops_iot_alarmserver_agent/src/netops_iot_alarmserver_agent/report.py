"""Incident reports and the bounded five-part conclusion (P2).

Two halves of the same contract between the deterministic pipeline and
the LLM:

1. ``build_incident_message`` — the HumanMessage the dispatcher hands
   the agent. Everything in it is prepared by code: the rule that
   fired, the camera, the timestamp, a bounded field set. The agent
   receives a hypothesis, not a raw store dump.

2. ``persist_conclusion`` — the agent's final message, validated
   against the five-part format from prompts.py, bounded to
   ``max_chars`` (default 4000, MISSION.md), and persisted twice:
   ``incidents.agent_report`` (the incident's own record) and
   ``audit_records`` (the bounded audit trail). A malformed conclusion
   is still persisted — bounded and flagged — because losing it tells
   the next investigator nothing.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from .store import Store

# The five-part format is the prompt/pipeline contract (prompts.py).
FIVE_PART_HEADERS = (
    "Finding:",
    "Evidence:",
    "Likely cause:",
    "Next checks:",
    "Unknowns:",
)

DEFAULT_MAX_CHARS = 4000
_TRUNCATION_MARKER = "\n…[truncated]"


def _utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def build_incident_message(
    incident: dict[str, Any],
    *,
    images_attached: int = 0,
    max_detail_chars: int = 1000,
) -> str:
    """The exact text the dispatcher sends as the incident's HumanMessage.

    Bounded by design: the detail string is capped, only incident-level
    fields ride along, and the agent's evidence comes from tool calls —
    a reasoning model's context is spent on investigation, not reading
    a store dump.
    """
    detail = str(incident.get("detail") or "")[:max_detail_chars]
    report = {
        "incident_id": int(incident["id"]),
        "rule": str(incident.get("rule", "")),
        "camera_id": str(incident.get("camera_id", "")),
        "severity": str(incident.get("severity", "")),
        "status": str(incident.get("status", "")),
        "detail": detail,
        "opened_ts": float(incident.get("created_ts", 0.0)),
        "opened_utc": _utc(float(incident.get("created_ts", 0.0))),
        "match_count": int(incident.get("match_count", 1)),
        "dispatch_count": int(incident.get("dispatch_count", 0)),
    }
    image_note = (
        f"{images_attached} snapshot(s) from around the alarm time are "
        "attached to this message as images."
        if images_attached
        else "No snapshots were available for attachment; rely on the "
        "decoded evidence store and say so in Unknowns if visuals matter."
    )
    return (
        "INCOMING INCIDENT REPORT\n"
        "========================\n"
        f"{json.dumps(report, indent=2)}\n"
        f"\n{image_note}\n"
        "\nInvestigate this incident with the evidence tools "
        "(get_incident, list_recent_events, get_detection_result, "
        "get_snapshots). Then end with your five-part conclusion: "
        "Finding / Evidence / Likely cause / Next checks / Unknowns."
    )


def parse_five_part(text: str) -> dict[str, str]:
    """Split a conclusion into its five sections.

    Sections are matched on the exact headers from prompts.py. Text
    before the first header is ignored; text after a header belongs to
    that section. Missing sections simply do not appear in the result —
    ``missing_sections`` reports them.
    """
    sections: dict[str, str] = {}
    current: str | None = None
    buffer: list[str] = []
    for line in text.splitlines():
        header = next((h for h in FIVE_PART_HEADERS if line.strip().startswith(h)), None)
        if header is not None:
            if current is not None:
                sections[current] = "\n".join(buffer).strip()
            current = header
            buffer = [line.strip()[len(header):].strip()]
        elif current is not None:
            buffer.append(line)
    if current is not None:
        sections[current] = "\n".join(buffer).strip()
    return sections


def missing_sections(text: str) -> list[str]:
    present = set(parse_five_part(text))
    return [h for h in FIVE_PART_HEADERS if h not in present]


def bounded(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Clamp a conclusion to the audit bound, marking truncation."""
    if len(text) <= max_chars:
        return text
    keep = max_chars - len(_TRUNCATION_MARKER)
    return text[:keep].rstrip() + _TRUNCATION_MARKER


def persist_conclusion(
    store: Store,
    *,
    incident_id: int,
    conclusion: str,
    ts: float,
    max_chars: int = DEFAULT_MAX_CHARS,
    actor: str = "agent",
    tool: str = "investigate",
    arguments: str | None = None,
) -> dict[str, Any]:
    """Bound, validate, and persist one conclusion. Returns a small report.

    Writes ``incidents.agent_report`` and one ``audit_records`` row.
    Never raises on malformed format — a flagged incomplete conclusion
    is still evidence for whoever picks the incident up next.
    """
    final = bounded(conclusion, max_chars)
    missing = missing_sections(conclusion)
    store.record_agent_report(incident_id, report=final, ts=ts)
    store.record_audit(
        ts=ts,
        actor=actor,
        tool=tool,
        arguments=arguments,
        result=final,
    )
    return {
        "chars": len(final),
        "format": "ok" if not missing else "incomplete",
        "missing_sections": missing,
        "truncated": len(final) < len(conclusion),
    }