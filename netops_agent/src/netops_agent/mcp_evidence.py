"""Evidence MCP server: narrow, read-only, parameterized queries.

The agent's sensory organ over the SQLite store. Deliberately NOT a
generic SQL tool: every query is a named, bounded, read-only function.
No ``run_query``, no ``execute`` — the tool surface IS the security
boundary for what the agent can learn about the fleet.

fastmcp 4.x docstring rule: the agent-visible description is the body
prose BEFORE any ``Args:`` section — everything after is dropped by
the Google-style parser. Keep descriptions in the body.
"""

from __future__ import annotations

import time
from typing import Any

from fastmcp import FastMCP

from netops_agent.config import load_config
from netops_agent.store import Store

mcp = FastMCP("netops-evidence")

_MAX_LIMIT = 500
_MAX_WINDOW_S = 86_400  # 24h cap on agent-specified windows


def _store() -> Store:
    return Store(load_config().db_path)


def _clamp_limit(limit: int) -> int:
    return max(1, min(int(limit), _MAX_LIMIT))


@mcp.tool
def get_ip_history(ip: str, limit: int = 50) -> dict[str, Any]:
    """Every recorded request for one IP, newest first.

    Use this to see WHAT an IP requested and whether sensitive hits
    succeeded. limit is capped at 500 rows.

    Args:
        ip: client IP address to look up.
        limit: maximum rows to return (1-500).
    """
    ip = (ip or "").strip()
    if not ip:
        return {"error": "ip must be a non-empty string"}
    limit = _clamp_limit(limit)
    rows = _store().ip_history(ip, limit=limit)
    return {
        "ip": ip,
        "count": len(rows),
        "rows": [
            {
                "ts": r["ts"],
                "method": r["method"],
                "path": r["path"],
                "status": r["status"],
                "bytes": r["bytes"],
                "user_agent": r["user_agent"],
            }
            for r in rows
        ],
    }


@mcp.tool
def get_event_summary(ip: str, window_s: float = 3600.0) -> dict[str, Any]:
    """Windowed aggregates for one IP: request count, distinct paths,
    status breakdown, top paths, first/last seen.

    This is the first question to ask about an incident IP: how loud
    is it right now, and does it look like normal traffic? window_s
    is capped at 86400 (24h).

    Args:
        ip: client IP address to summarize.
        window_s: look-back window in seconds (capped at 86400).
    """
    ip = (ip or "").strip()
    if not ip:
        return {"error": "ip must be a non-empty string"}
    window_s = max(1.0, min(float(window_s), _MAX_WINDOW_S))
    now = time.time()
    return _store().ip_summary(ip, since_ts=now - window_s)


@mcp.tool
def get_incident(incident_id: int) -> dict[str, Any]:
    """The incident row plus its full action audit trail.

    Use this to check what the watcher saw, how many times a rule
    re-matched, and what has already been done about this incident.

    Args:
        incident_id: numeric incident id from the report.
    """
    try:
        incident_id = int(incident_id)
    except (TypeError, ValueError):
        return {"error": "incident_id must be an integer"}
    store = _store()
    incident = store.get_incident(incident_id)
    if incident is None:
        return {"error": f"incident {incident_id} not found"}
    return {
        "incident": incident,
        "actions": store.incident_actions(incident_id),
    }


@mcp.tool
def recent_events(window_s: float = 300.0, limit: int = 100) -> dict[str, Any]:
    """The most recent traffic across all IPs — situational awareness.

    Use this to see what else is happening in the window around an
    incident (e.g. whether the same IP hit multiple paths, or whether
    other IPs are doing the same thing). window_s capped at 86400,
    limit capped at 500.

    Args:
        window_s: look-back window in seconds (capped at 86400).
        limit: maximum rows to return (1-500).
    """
    window_s = max(1.0, min(float(window_s), _MAX_WINDOW_S))
    limit = _clamp_limit(limit)
    now = time.time()
    rows = _store().recent_events(since_ts=now - window_s, limit=limit)
    return {
        "window_start": now - window_s,
        "count": len(rows),
        "rows": [
            {
                "ts": r["ts"],
                "ip": r["ip"],
                "method": r["method"],
                "path": r["path"],
                "status": r["status"],
                "user_agent": r["user_agent"],
            }
            for r in rows
        ],
    }


def main() -> None:
    """Run the evidence server over stdio."""
    mcp.run()


if __name__ == "__main__":
    main()