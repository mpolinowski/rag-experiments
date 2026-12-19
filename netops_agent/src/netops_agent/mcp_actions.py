"""Actions MCP server: record outcomes, never execute remediation.

The agent's ONLY write surface, and it is deliberately tiny: mark an
incident resolved or escalate it to a human. Blocking IPs, editing
firewall rules, restarting services — all stay with humans. The PoC
proves the loop closes (incident -> investigation -> recorded
outcome -> audit trail) without giving the model destructive power.

Both tools are idempotent: re-resolving a resolved incident returns
current state instead of corrupting the state machine.
"""

from __future__ import annotations

import time
from typing import Any

from fastmcp import FastMCP

from netops_agent.config import load_config
from netops_agent.store import Store

mcp = FastMCP("netops-actions")

_VALID_RESOLUTIONS = ("false_positive", "benign", "explained", "duplicate")


def _store() -> Store:
    return Store(load_config().db_path)


@mcp.tool
def resolve_incident(incident_id: int, resolution: str, notes: str = "") -> dict[str, Any]:
    """Mark an incident resolved. Idempotent — re-resolving returns current state.

    Use when the investigation concluded the alert is benign, a false
    positive, already explained, or a duplicate of another incident.
    resolution must be one of: false_positive, benign, explained,
    duplicate. notes is free text for the audit trail.

    Args:
        incident_id: numeric incident id from the report.
        resolution: one of false_positive, benign, explained, duplicate.
        notes: optional free-text explanation for the audit trail.
    """
    try:
        incident_id = int(incident_id)
    except (TypeError, ValueError):
        return {"error": "incident_id must be an integer"}
    resolution = (resolution or "").strip().lower()
    if resolution not in _VALID_RESOLUTIONS:
        return {
            "error": f"resolution must be one of {_VALID_RESOLUTIONS}",
            "got": resolution,
        }
    if not (notes or "").strip():
        return {"error": "notes must not be empty — record WHY it is resolved"}
    result = _store().resolve_incident(
        incident_id, ts=time.time(), resolution=resolution, actor="agent"
    )
    if "error" in result:
        return result
    result["notes"] = notes
    result["recorded_by"] = "agent"
    return result


@mcp.tool
def escalate_incident(incident_id: int, reason: str) -> dict[str, Any]:
    """Escalate an incident to a human supervisor. Idempotent.

    Use when the evidence is ambiguous, the incident looks like a real
    attack, or anything needs human action (IP block, WAF rule). The
    agent cannot block IPs — escalation is how that request reaches a
    human.

    Args:
        incident_id: numeric incident id from the report.
        reason: why a human is needed; goes into the audit trail.
    """
    try:
        incident_id = int(incident_id)
    except (TypeError, ValueError):
        return {"error": "incident_id must be an integer"}
    reason = (reason or "").strip()
    if not reason:
        return {"error": "reason must not be empty"}
    result = _store().escalate_incident(
        incident_id, ts=time.time(), reason=reason, actor="agent"
    )
    if "error" in result:
        return result
    result["recorded_by"] = "agent"
    return result


def main() -> None:
    """Run the actions server over stdio."""
    mcp.run()


if __name__ == "__main__":
    main()