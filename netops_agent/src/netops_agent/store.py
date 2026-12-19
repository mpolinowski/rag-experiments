"""SQLite evidence store: every request, every incident, every action.

Design rules (from the netops reference module):

- Evidence is structured rows, not log lines. The agent's conclusions
  must cite rows it actually queried — this store is the only source
  of ground truth.
- The store is append-only for events: the watcher NEVER discards a
  parsed request, even when no rule fires. Quiet history is the
  correlation base ("this IP was silent for 2h, then started scanning"
  is only visible if the quiet was recorded).
- Incidents carry an explicit state machine:
  ``new -> dispatched -> resolved | escalated``, plus ``needs_human``
  when dispatch retries are exhausted. Re-matching a rule on an open
  incident increments ``match_count`` instead of double-waking.
- Every action (dispatch, agent run, resolve, escalation) is audited
  in ``actions``. "Who did what, when, with which arguments" must be
  reconstructable from the database alone.

Schema lives in one place (SCHEMA) so tests and both MCP servers agree.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    ip TEXT NOT NULL,
    method TEXT,
    path TEXT,
    status INTEGER,
    bytes INTEGER,
    user_agent TEXT,
    raw_line TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_events_ip_ts ON events(ip, ts);
CREATE INDEX IF NOT EXISTS idx_events_path ON events(path);

CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY,
    created_ts REAL NOT NULL,
    updated_ts REAL NOT NULL,
    rule TEXT NOT NULL,
    severity TEXT NOT NULL,
    ip TEXT NOT NULL,
    detail TEXT NOT NULL,
    match_count INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'new',
    dispatches INTEGER NOT NULL DEFAULT 0,
    agent_report TEXT,
    resolution TEXT,
    resolved_ts REAL
);
CREATE INDEX IF NOT EXISTS idx_incidents_status ON incidents(status);
CREATE INDEX IF NOT EXISTS idx_incidents_ip ON incidents(ip);

CREATE TABLE IF NOT EXISTS actions (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    incident_id INTEGER,
    tool TEXT NOT NULL,
    actor TEXT NOT NULL,
    arguments TEXT,
    result TEXT
);
CREATE INDEX IF NOT EXISTS idx_actions_incident ON actions(incident_id);

CREATE TABLE IF NOT EXISTS parse_errors (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    line TEXT NOT NULL
);
"""

# Incident status values — single source of truth for the state machine.
STATUS_NEW = "new"
STATUS_DISPATCHED = "dispatched"
STATUS_RESOLVED = "resolved"
STATUS_ESCALATED = "escalated"
STATUS_NEEDS_HUMAN = "needs_human"
OPEN_STATUSES = (STATUS_NEW, STATUS_DISPATCHED)


def connect(path: str | Path) -> sqlite3.Connection:
    """Open a connection with row access by name and WAL on."""
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    return con


class Store:
    """Thin, synchronous wrapper over the SQLite evidence store.

    Connection-per-operation keeps the watcher (long-lived process) and
    the MCP servers (short-lived, possibly concurrent tool calls) from
    sharing sqlite handles across threads — WAL handles the concurrency.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = connect(self.path)
        try:
            con.executescript(SCHEMA)
            con.commit()
        finally:
            con.close()

    # --- events -----------------------------------------------------------

    def insert_event(
        self,
        *,
        ts: float,
        ip: str,
        method: str = "",
        path: str = "",
        status: int | None = None,
        bytes_sent: int | None = None,
        user_agent: str = "",
        raw_line: str = "",
    ) -> int:
        con = connect(self.path)
        try:
            cur = con.execute(
                "INSERT INTO events(ts, ip, method, path, status, bytes, "
                "user_agent, raw_line) VALUES(?,?,?,?,?,?,?,?)",
                (ts, ip, method, path, status, bytes_sent, user_agent, raw_line),
            )
            con.commit()
            return int(cur.lastrowid)
        finally:
            con.close()

    def insert_parse_error(self, *, ts: float, line: str) -> None:
        con = connect(self.path)
        try:
            con.execute(
                "INSERT INTO parse_errors(ts, line) VALUES(?,?)", (ts, line)
            )
            con.commit()
        finally:
            con.close()

    def count_events(self) -> int:
        con = connect(self.path)
        try:
            return int(con.execute("SELECT COUNT(*) FROM events").fetchone()[0])
        finally:
            con.close()

    def recent_events(self, *, since_ts: float, limit: int = 200) -> list[dict[str, Any]]:
        con = connect(self.path)
        try:
            rows = con.execute(
                "SELECT * FROM events WHERE ts >= ? ORDER BY ts DESC LIMIT ?",
                (since_ts, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            con.close()

    def ip_history(self, ip: str, *, limit: int = 100) -> list[dict[str, Any]]:
        """Every recorded request for one IP, newest first."""
        con = connect(self.path)
        try:
            rows = con.execute(
                "SELECT * FROM events WHERE ip = ? ORDER BY ts DESC LIMIT ?",
                (ip, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            con.close()

    def ip_summary(self, ip: str, *, since_ts: float) -> dict[str, Any]:
        """Windowed aggregate over one IP — the agent's first question."""
        con = connect(self.path)
        try:
            row = con.execute(
                "SELECT COUNT(*) AS requests, COUNT(DISTINCT path) AS distinct_paths, "
                "MIN(ts) AS first_seen, MAX(ts) AS last_seen, "
                "SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END) AS error_requests "
                "FROM events WHERE ip = ? AND ts >= ?",
                (ip, since_ts),
            ).fetchone()
            by_status = con.execute(
                "SELECT status, COUNT(*) AS n FROM events WHERE ip = ? AND ts >= ? "
                "GROUP BY status ORDER BY n DESC",
                (ip, since_ts),
            ).fetchall()
            top_paths = con.execute(
                "SELECT path, COUNT(*) AS n FROM events WHERE ip = ? AND ts >= ? "
                "GROUP BY path ORDER BY n DESC LIMIT 10",
                (ip, since_ts),
            ).fetchall()
            return {
                "ip": ip,
                "window_start": since_ts,
                "requests": row["requests"],
                "distinct_paths": row["distinct_paths"],
                "first_seen": row["first_seen"],
                "last_seen": row["last_seen"],
                "error_requests": row["error_requests"],
                "status_breakdown": {str(r["status"]): r["n"] for r in by_status},
                "top_paths": [dict(r) for r in top_paths],
            }
        finally:
            con.close()

    # --- incidents ----------------------------------------------------------

    def open_or_update_incident(
        self,
        *,
        ts: float,
        rule: str,
        severity: str,
        ip: str,
        detail: str,
        coalesce_window_s: float,
    ) -> tuple[int, bool]:
        """Coalescing entry point. Returns (incident_id, is_new).

        An open/dispatched incident for the same (rule, ip) inside the
        coalesce window absorbs the match (``match_count += 1``) instead
        of spawning a duplicate — no double-waking the agent.

        A RESOLVED/ESCALATED incident for the same (rule, ip) inside the
        window also absorbs (post-resolution suppression): the same
        ongoing burst must not spawn a fresh agent run every poll after
        the previous one closed. The incident keeps its terminal status;
        match_count records that it kept matching.
        """
        con = connect(self.path)
        try:
            existing = con.execute(
                "SELECT id, status FROM incidents WHERE rule = ? AND ip = ? "
                "AND status IN (?, ?, ?, ?) AND updated_ts >= ? "
                "ORDER BY updated_ts DESC LIMIT 1",
                (
                    rule,
                    ip,
                    STATUS_NEW,
                    STATUS_DISPATCHED,
                    STATUS_RESOLVED,
                    STATUS_ESCALATED,
                    ts - coalesce_window_s,
                ),
            ).fetchone()
            if existing:
                con.execute(
                    "UPDATE incidents SET match_count = match_count + 1, "
                    "updated_ts = ?, detail = ? WHERE id = ?",
                    (ts, detail, existing["id"]),
                )
                con.commit()
                return int(existing["id"]), False
            cur = con.execute(
                "INSERT INTO incidents(created_ts, updated_ts, rule, severity, "
                "ip, detail, status) VALUES(?,?,?,?,?,?,?)",
                (ts, ts, rule, severity, ip, detail, STATUS_NEW),
            )
            con.commit()
            return int(cur.lastrowid), True
        finally:
            con.close()

    def get_incident(self, incident_id: int) -> dict[str, Any] | None:
        con = connect(self.path)
        try:
            row = con.execute(
                "SELECT * FROM incidents WHERE id = ?", (incident_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            con.close()

    def list_incidents(
        self, *, status: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        con = connect(self.path)
        try:
            if status:
                rows = con.execute(
                    "SELECT * FROM incidents WHERE status = ? "
                    "ORDER BY updated_ts DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM incidents ORDER BY updated_ts DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            con.close()

    def mark_dispatched(self, incident_id: int, *, ts: float, report_json: str) -> None:
        """new/needs_human -> dispatched; counts the dispatch attempt."""
        con = connect(self.path)
        try:
            con.execute(
                "UPDATE incidents SET status = ?, updated_ts = ?, dispatches = "
                "dispatches + 1, agent_report = ? WHERE id = ?",
                (STATUS_DISPATCHED, ts, report_json, incident_id),
            )
            con.commit()
        finally:
            con.close()

    def requeue_incident(self, incident_id: int, *, ts: float, reason: str) -> str:
        """dispatch failed/timed out -> back in the queue, or needs_human.

        Fail closed: an incident is never silently dropped. When the
        dispatch budget is exhausted it lands in ``needs_human`` — a
        human sees it, the loop does not spin.
        """
        con = connect(self.path)
        try:
            row = con.execute(
                "SELECT dispatches FROM incidents WHERE id = ?", (incident_id,)
            ).fetchone()
            if row is None:
                return STATUS_NEEDS_HUMAN
            exhausted = row["dispatches"] >= 3
            status = STATUS_NEEDS_HUMAN if exhausted else STATUS_NEW
            con.execute(
                "UPDATE incidents SET status = ?, updated_ts = ? WHERE id = ?",
                (status, ts, incident_id),
            )
            con.commit()
            self.record_action(
                incident_id=incident_id,
                tool="requeue_incident",
                actor="watcher",
                arguments={"reason": reason},
                result=status,
            )
            return status
        finally:
            con.close()

    def resolve_incident(
        self,
        incident_id: int,
        *,
        ts: float,
        resolution: str,
        actor: str,
    ) -> dict[str, Any]:
        """Idempotent transition to resolved. Returns the incident state.

        Re-resolving an already-resolved incident is a no-op that
        returns current state — the actions server relies on this so a
        retried tool call can never corrupt the state machine.
        """
        con = connect(self.path)
        try:
            row = con.execute(
                "SELECT * FROM incidents WHERE id = ?", (incident_id,)
            ).fetchone()
            if row is None:
                return {"error": f"incident {incident_id} not found"}
            if row["status"] not in (STATUS_RESOLVED, STATUS_ESCALATED):
                con.execute(
                    "UPDATE incidents SET status = ?, resolution = ?, "
                    "resolved_ts = ?, updated_ts = ? WHERE id = ?",
                    (STATUS_RESOLVED, resolution, ts, ts, incident_id),
                )
                con.commit()
            current = con.execute(
                "SELECT * FROM incidents WHERE id = ?", (incident_id,)
            ).fetchone()
            self.record_action(
                incident_id=incident_id,
                tool="resolve_incident",
                actor=actor,
                arguments={"resolution": resolution},
                result=current["status"],
            )
            return dict(current)
        finally:
            con.close()

    def escalate_incident(
        self,
        incident_id: int,
        *,
        ts: float,
        reason: str,
        actor: str,
    ) -> dict[str, Any]:
        """Idempotent transition to escalated (supervisor handoff)."""
        con = connect(self.path)
        try:
            row = con.execute(
                "SELECT * FROM incidents WHERE id = ?", (incident_id,)
            ).fetchone()
            if row is None:
                return {"error": f"incident {incident_id} not found"}
            if row["status"] not in (STATUS_RESOLVED, STATUS_ESCALATED):
                con.execute(
                    "UPDATE incidents SET status = ?, resolution = ?, "
                    "resolved_ts = ?, updated_ts = ? WHERE id = ?",
                    (STATUS_ESCALATED, reason, ts, ts, incident_id),
                )
                con.commit()
            current = con.execute(
                "SELECT * FROM incidents WHERE id = ?", (incident_id,)
            ).fetchone()
            self.record_action(
                incident_id=incident_id,
                tool="escalate_incident",
                actor=actor,
                arguments={"reason": reason},
                result=current["status"],
            )
            return dict(current)
        finally:
            con.close()

    # --- audit --------------------------------------------------------------

    def record_action(
        self,
        *,
        incident_id: int | None,
        tool: str,
        actor: str,
        arguments: dict[str, Any] | None,
        result: Any,
    ) -> int:
        con = connect(self.path)
        try:
            cur = con.execute(
                "INSERT INTO actions(ts, incident_id, tool, actor, arguments, result) "
                "VALUES(?,?,?,?,?,?)",
                (
                    time.time(),
                    incident_id,
                    tool,
                    actor,
                    json.dumps(arguments, ensure_ascii=False, default=str)
                    if arguments is not None
                    else None,
                    json.dumps(result, ensure_ascii=False, default=str)
                    if isinstance(result, (dict, list))
                    else str(result),
                ),
            )
            con.commit()
            return int(cur.lastrowid)
        finally:
            con.close()

    def incident_actions(self, incident_id: int) -> list[dict[str, Any]]:
        con = connect(self.path)
        try:
            rows = con.execute(
                "SELECT * FROM actions WHERE incident_id = ? ORDER BY ts",
                (incident_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            con.close()