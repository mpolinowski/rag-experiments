"""SQLite evidence store.

Rules (ported from netops_agent, adapted to the MQTT feed):
- structured rows, not raw log lines
- keep every event; only identical redeliveries collapse — capture-level
  dedup window here, plus per-bucket idempotency in the UNIQUE constraint
  as a second line of defence
- parse errors land in parse_errors — fail closed, nothing vanishes
- the schema grows with the phases (P0 events/snapshots/parse_errors,
  P1 incidents/dispatch, P3 actuations, P4 camera scoping); additive
  columns are ALTERed in _migrate so pre-existing evidence DBs survive
  upgrades instead of being thrown away.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .parser import AlarmEvent

# Incident lifecycle (MISSION.md data model). The schema defaults to 'open';
# these constants are the only legal transitions:
#   open -> investigating  (dispatch started)
#   investigating -> resolved | needs_human
#   open -> needs_human    (dispatch budget exhausted before success)
STATUS_OPEN = "open"
STATUS_INVESTIGATING = "investigating"
STATUS_RESOLVED = "resolved"
STATUS_NEEDS_HUMAN = "needs_human"

# Event kinds that count as evidence of camera life (camera_dark heartbeat).
ALARM_ACTIVITY_KINDS = (
    "alarm_state",
    "alarm_triggers",
    "alarm_object_state",
    "detection",
    "detection_manual",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id            INTEGER PRIMARY KEY,
    ts_recv       REAL NOT NULL,
    ts_published  REAL,
    ts_bucket     INTEGER NOT NULL,
    topic         TEXT NOT NULL,
    suffix        TEXT NOT NULL,
    kind          TEXT NOT NULL,
    raw_val       TEXT,
    decoded       TEXT,
    payload       TEXT,
    content_hash  TEXT NOT NULL,
    snapshot_path TEXT,
    UNIQUE (topic, content_hash, ts_bucket)
);
CREATE INDEX IF NOT EXISTS idx_events_ts   ON events (ts_recv);
CREATE INDEX IF NOT EXISTS idx_events_kind ON events (kind);
CREATE INDEX IF NOT EXISTS idx_events_topic ON events (topic);

CREATE TABLE IF NOT EXISTS parse_errors (
    id      INTEGER PRIMARY KEY,
    ts_recv REAL NOT NULL,
    topic   TEXT NOT NULL,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshots (
    id           INTEGER PRIMARY KEY,
    ts           REAL NOT NULL,
    camera_id    TEXT,
    path         TEXT NOT NULL UNIQUE,
    bytes        INTEGER NOT NULL,
    content_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS incidents (
    id            INTEGER PRIMARY KEY,
    rule          TEXT NOT NULL,
    camera_id     TEXT NOT NULL,
    severity      TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'open',
    created_ts    REAL NOT NULL,
    updated_ts    REAL NOT NULL,
    detail        TEXT,
    match_count   INTEGER NOT NULL DEFAULT 1,
    dispatch_count INTEGER NOT NULL DEFAULT 0,
    agent_report  TEXT,
    resolution    TEXT,
    resolved_ts   REAL
);
CREATE INDEX IF NOT EXISTS idx_incidents_status ON incidents (status);

CREATE TABLE IF NOT EXISTS dispatches (
    id          INTEGER PRIMARY KEY,
    incident_id INTEGER NOT NULL REFERENCES incidents (id),
    ts          REAL NOT NULL,
    attempt     INTEGER NOT NULL,
    outcome     TEXT NOT NULL,
    detail      TEXT
);

CREATE TABLE IF NOT EXISTS actuations (
    id          INTEGER PRIMARY KEY,
    ts          REAL NOT NULL,
    incident_id INTEGER,
    camera_id   TEXT,
    tool        TEXT NOT NULL,
    arguments   TEXT,
    granted     INTEGER NOT NULL,
    result      TEXT,
    limit_name  TEXT
);

CREATE TABLE IF NOT EXISTS audit_records (
    id        INTEGER PRIMARY KEY,
    ts        REAL NOT NULL,
    actor     TEXT NOT NULL,
    tool      TEXT NOT NULL,
    arguments TEXT,
    result    TEXT
);
"""


class Store:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            self._migrate(conn)

    def _migrate(self, conn: sqlite3.Connection) -> None:
        """Idempotent ALTERs for DBs created before a column existed.

        executescript(SCHEMA) uses CREATE TABLE IF NOT EXISTS, so an
        existing table never gains new columns on its own — P4 added
        actuations.camera_id and old evidence DBs need the ALTER.
        """
        cols = {row[1] for row in conn.execute("PRAGMA table_info(actuations)")}
        if "camera_id" not in cols:
            conn.execute("ALTER TABLE actuations ADD COLUMN camera_id TEXT")
        # P4: snapshot attribution. Pre-migration rows stay NULL (single-
        # camera era — everything belonged to the configured camera);
        # the capture layer stamps camera_id from now on.
        cols = {row[1] for row in conn.execute("PRAGMA table_info(snapshots)")}
        if "camera_id" not in cols:
            conn.execute("ALTER TABLE snapshots ADD COLUMN camera_id TEXT")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        # Capture and rules processes share this DB; wait instead of failing
        # on a transient write lock.
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    # --- writes ---------------------------------------------------------

    def insert_event(
        self, event: AlarmEvent, *, bucket_s: float = 2.0
    ) -> int | None:
        """Insert one event; returns the row id, or None if it was an
        idempotent duplicate of an existing (topic, hash, bucket) row."""
        ts_bucket = int(event.ts_recv // bucket_s)
        decoded_json = (
            json.dumps(event.decoded, sort_keys=True)
            if event.decoded is not None
            else None
        )
        payload_json = (
            json.dumps(event.payload, sort_keys=True)
            if event.payload is not None
            else None
        )
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO events
                    (ts_recv, ts_published, ts_bucket, topic, suffix, kind,
                     raw_val, decoded, payload, content_hash, snapshot_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (topic, content_hash, ts_bucket) DO NOTHING
                """,
                (
                    event.ts_recv,
                    event.ts_published,
                    ts_bucket,
                    event.topic,
                    event.suffix,
                    event.kind,
                    event.raw_val,
                    decoded_json,
                    payload_json,
                    event.content_hash,
                    event.snapshot_path,
                ),
            )
            return cur.lastrowid if cur.rowcount else None

    def insert_snapshot(
        self, *, ts: float, path: str, nbytes: int, content_hash: str,
        camera_id: str | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO snapshots (ts, camera_id, path, bytes, content_hash)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (path) DO NOTHING
                """,
                (ts, camera_id, path, nbytes, content_hash),
            )
            return cur.lastrowid if cur.rowcount else 0

    def insert_parse_error(
        self, *, ts_recv: float, topic: str, payload: str, max_chars: int = 4096
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO parse_errors (ts_recv, topic, payload) VALUES (?, ?, ?)",
                (ts_recv, topic, payload[:max_chars]),
            )
            return cur.lastrowid

    # --- reads ----------------------------------------------------------

    def events(
        self,
        *,
        kind: str | None = None,
        kinds: tuple[str, ...] | None = None,
        camera_id: str | None = None,
        since: float | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM events"
        clauses: list[str] = []
        params: list[Any] = []
        if kinds is not None:
            marks = ",".join("?" * len(kinds))
            clauses.append(f"kind IN ({marks})")
            params.extend(kinds)
        elif kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if camera_id is not None:
            # camera_id lives in the topic prefix (cameras/{id}/...), not a
            # column; the trailing slash keeps 224 from matching 2240.
            clauses.append("topic LIKE ?")
            params.append(f"cameras/{camera_id}/%")
        if since is not None:
            clauses.append("ts_recv >= ?")
            params.append(since)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            return [dict(row) for row in conn.execute(sql, params)]

    def count_events(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def count_by_kind(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT kind, COUNT(*) AS n FROM events GROUP BY kind ORDER BY kind"
            ).fetchall()
        return {row["kind"]: row["n"] for row in rows}

    def snapshots(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM snapshots ORDER BY ts DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def parse_errors(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM parse_errors ORDER BY id LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def parse_error_count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM parse_errors").fetchone()[0]

    # --- incidents (P1) -----------------------------------------------------
    # Lifecycle: open -> investigating -> resolved | needs_human.
    # Coalescing lives in incidents.py; these are the persistence primitives.

    def create_incident(
        self,
        *,
        rule: str,
        camera_id: str,
        severity: str,
        detail: str,
        ts: float,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO incidents
                    (rule, camera_id, severity, status, created_ts, updated_ts,
                     detail, match_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (rule, camera_id, severity, STATUS_OPEN, ts, ts, detail),
            )
            if cur.lastrowid is None:  # pragma: no cover — INSERT always ids
                raise RuntimeError("incident insert returned no row id")
            return int(cur.lastrowid)

    def find_incident(
        self,
        rule: str,
        camera_id: str,
        *,
        statuses: tuple[str, ...],
        since_ts: float,
    ) -> dict[str, Any] | None:
        """Most recent incident for (rule, camera) still within a window."""
        marks = ",".join("?" * len(statuses))
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT * FROM incidents
                WHERE rule = ? AND camera_id = ?
                  AND status IN ({marks})
                  AND updated_ts >= ?
                ORDER BY id DESC LIMIT 1
                """,
                (rule, camera_id, *statuses, since_ts),
            ).fetchone()
        return dict(row) if row is not None else None

    def absorb_incident(self, incident_id: int, *, ts: float, detail: str) -> None:
        """A matching alert landed on an existing incident: count it, refresh
        the window, keep the latest detail. Status never changes here."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE incidents
                SET match_count = match_count + 1, updated_ts = ?, detail = ?
                WHERE id = ?
                """,
                (ts, detail, incident_id),
            )

    def set_incident_status(
        self,
        incident_id: int,
        status: str,
        *,
        ts: float,
        resolution: str | None = None,
    ) -> None:
        with self._connect() as conn:
            if status == STATUS_RESOLVED:
                conn.execute(
                    """
                    UPDATE incidents
                    SET status = ?, updated_ts = ?, resolved_ts = ?, resolution = ?
                    WHERE id = ?
                    """,
                    (status, ts, ts, resolution, incident_id),
                )
            elif resolution is not None:
                # Closing notes ride along with any status change (e.g. the
                # budget-exhausted reason stamped on needs_human).
                conn.execute(
                    "UPDATE incidents SET status = ?, updated_ts = ?, resolution = ?"
                    " WHERE id = ?",
                    (status, ts, resolution, incident_id),
                )
            else:
                conn.execute(
                    "UPDATE incidents SET status = ?, updated_ts = ? WHERE id = ?",
                    (status, ts, incident_id),
                )

    def get_incident(self, incident_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM incidents WHERE id = ?", (incident_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def list_incidents(
        self, *, status: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM incidents"
        params: list[Any] = []
        if status is not None:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            return [dict(row) for row in conn.execute(sql, params)]

    def record_dispatch(
        self,
        *,
        incident_id: int,
        ts: float,
        attempt: int,
        outcome: str,
        detail: str | None = None,
    ) -> int:
        """Log one dispatch attempt and bump the incident's counter. Returns
        the new dispatch_count so callers can enforce the retry budget."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dispatches (incident_id, ts, attempt, outcome, detail)
                VALUES (?, ?, ?, ?, ?)
                """,
                (incident_id, ts, attempt, outcome, detail),
            )
            conn.execute(
                """
                UPDATE incidents SET dispatch_count = dispatch_count + 1
                WHERE id = ?
                """,
                (incident_id,),
            )
            row = conn.execute(
                "SELECT dispatch_count FROM incidents WHERE id = ?", (incident_id,)
            ).fetchone()
        return int(row["dispatch_count"])

    def dispatches_for(self, incident_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM dispatches WHERE incident_id = ? ORDER BY id",
                (incident_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    # --- agent conclusions (P2) ----------------------------------------------

    def record_agent_report(self, incident_id: int, *, report: str, ts: float) -> None:
        """Persist the investigator's bounded conclusion on the incident."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE incidents SET agent_report = ?, updated_ts = ? WHERE id = ?",
                (report, ts, incident_id),
            )

    def record_audit(
        self,
        *,
        ts: float,
        actor: str,
        tool: str,
        arguments: str | None = None,
        result: str | None = None,
    ) -> int:
        """One bounded audit row: who did what, with what args, got what back."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO audit_records (ts, actor, tool, arguments, result)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ts, actor, tool, arguments, result),
            )
            return int(cur.lastrowid or 0)

    # --- rule reads (P1) ----------------------------------------------------

    def last_activity_ts(
        self, kinds: tuple[str, ...], camera_id: str | None = None
    ) -> float | None:
        """Newest event timestamp among the given kinds (camera liveness)."""
        marks = ",".join("?" * len(kinds))
        sql = f"SELECT MAX(ts_recv) AS ts FROM events WHERE kind IN ({marks})"
        params: list[Any] = list(kinds)
        if camera_id is not None:
            sql += " AND topic LIKE ?"  # camera identity lives in the topic
            params.append(f"cameras/{camera_id}/%")
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        return float(row["ts"]) if row and row["ts"] is not None else None

    def last_snapshot_ts(self) -> float | None:
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(ts) AS ts FROM snapshots").fetchone()
        return float(row["ts"]) if row and row["ts"] is not None else None

    def latest_state_payload(
        self, suffix: str, *, camera_id: str | None = None
    ) -> dict[str, Any] | None:
        """Parsed payload of the newest state event for a topic suffix —
        e.g. the retained snapinterval the camera republishes. With
        ``camera_id``, only that camera's topics are considered (P4: a
        neighbour burst must not read another camera's interval)."""
        sql = "SELECT payload FROM events WHERE kind = 'state' AND suffix = ?"
        params: list[Any] = [suffix]
        if camera_id is not None:
            sql += " AND topic LIKE ?"
            params.append(f"cameras/{camera_id}/%")
        sql += " ORDER BY id DESC LIMIT 1"
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        if row is None or row["payload"] is None:
            return None
        try:
            parsed = json.loads(row["payload"])
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    # --- actuations (P3 enforcement layer) ----------------------------------
    # Every actuation request — granted OR rejected — lands here as one row
    # (MISSION.md: log both outcomes with a reason). Lease convention: a
    # granted row with result IS NULL is an actuation still in flight; the
    # enforcement layer treats it as holding its camera/incident until
    # complete_actuation() writes the result.

    def record_actuation(
        self,
        *,
        incident_id: int | None,
        tool: str,
        arguments: dict[str, Any],
        granted: bool,
        ts: float,
        result: dict[str, Any] | None = None,
        limit_name: str | None = None,
        camera_id: str | None = None,
    ) -> int:
        """Log one actuation request (granted or rejected).

        ``camera_id`` is the target camera's MQTT id when the request was
        aimed at a specific device (P4 neighbour bursts); NULL means the
        incident's own camera — the pre-P4 convention.
        """
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO actuations
                    (ts, incident_id, camera_id, tool, arguments, granted,
                     result, limit_name)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    incident_id,
                    camera_id,
                    tool,
                    json.dumps(arguments, sort_keys=True),
                    int(granted),
                    json.dumps(result, sort_keys=True) if result is not None else None,
                    limit_name,
                ),
            )
            if cur.lastrowid is None:  # pragma: no cover — INSERT always ids
                raise RuntimeError("actuation insert returned no row id")
            return int(cur.lastrowid)

    def complete_actuation(self, actuation_id: int, *, result: dict[str, Any]) -> None:
        """Close an in-flight actuation: writes its result, releasing the lease."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE actuations SET result = ? WHERE id = ?",
                (json.dumps(result, sort_keys=True), actuation_id),
            )

    def latest_open_actuation(
        self,
        tool: str,
        *,
        incident_id: int | None = None,
        camera_id: str | None = None,
        since_ts: float,
    ) -> dict[str, Any] | None:
        """Newest granted actuation still in flight (result IS NULL) within
        the lease window, scoped to one incident or one camera."""
        clauses = ["tool = ?", "granted = 1", "result IS NULL", "ts >= ?"]
        params: list[Any] = [tool, since_ts]
        if incident_id is not None:
            clauses.append("incident_id = ?")
            params.append(incident_id)
        if camera_id is not None:
            # Prefer the actuation row's own camera_id (targeted bursts,
            # P4); NULL rows predate that column and fall back to the
            # incident's own camera — the pre-P4 convention.
            clauses.append(
                "(camera_id = ?"
                " OR (camera_id IS NULL"
                "     AND incident_id IN (SELECT id FROM incidents"
                "                        WHERE camera_id = ?)))"
            )
            params.extend([camera_id, camera_id])
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT * FROM actuations
                WHERE {' AND '.join(clauses)}
                ORDER BY ts DESC, id DESC LIMIT 1
                """,
                params,
            ).fetchone()
        return dict(row) if row is not None else None

    def count_granted_actuations(
        self,
        tool: str,
        *,
        camera_id: str,
        since_ts: float,
        incident_id: int | None = None,
    ) -> int:
        """Granted actuations of one tool since a timestamp (rate-limit
        check). With ``incident_id`` the count is per (incident, camera):
        a second incident on the same camera gets its own budget. Camera
        scope prefers the actuation row's own ``camera_id`` (targeted
        bursts, P4); NULL rows fall back to the incident's camera."""
        clauses = ["a.tool = ?", "a.granted = 1", "a.ts >= ?"]
        params: list[Any] = [tool, since_ts]
        if incident_id is not None:
            clauses.append("a.incident_id = ?")
            params.append(incident_id)
        clauses.append(
            "(a.camera_id = ?"
            " OR (a.camera_id IS NULL AND i.camera_id = ?))"
        )
        params.extend([camera_id, camera_id])
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT COUNT(*) FROM actuations a
                JOIN incidents i ON i.id = a.incident_id
                WHERE {' AND '.join(clauses)}
                """,
                params,
            ).fetchone()
        return int(row[0])

    def snapshots_in_window(
        self, lo: float, hi: float, *, camera_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Snapshot rows within [lo, hi], oldest first — the incident's
        visual window. The snapshots table carries no incident link (frames
        are stamped by the capture layer, incidents opened by the rules),
        so the window around the incident's created_ts is the join. With
        ``camera_id`` the result is scoped to that camera: a multi-camera
        store must never attach a neighbour's frames to this incident."""
        clauses = ["ts >= ?", "ts <= ?"]
        params: list[Any] = [lo, hi]
        if camera_id is not None:
            clauses.append("camera_id = ?")
            params.append(camera_id)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM snapshots WHERE {' AND '.join(clauses)}"
                " ORDER BY ts, id",
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def snapshots_since(
        self, since_ts: float, *, camera_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Snapshot rows at or after since_ts, oldest first — the burst
        collector's frame source. With ``camera_id`` the result is scoped
        to that camera: a neighbour burst must never collect the alarming
        camera's heartbeat frames as if they were its own. NULL rows
        (pre-migration, single-camera era) are excluded from camera-scoped
        queries — an unattributable frame is not evidence."""
        clauses = ["ts >= ?"]
        params: list[Any] = [since_ts]
        if camera_id is not None:
            clauses.append("camera_id = ?")
            params.append(camera_id)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM snapshots WHERE {' AND '.join(clauses)}"
                " ORDER BY ts, id",
                params,
            ).fetchall()
        return [dict(row) for row in rows]
