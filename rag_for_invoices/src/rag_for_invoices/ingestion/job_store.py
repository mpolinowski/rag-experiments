"""Durable job queue for the inbox batch (P3.7).

``process-inbox`` is no longer fire-and-forget: every image gets a row in a
``jobs`` table whose state is visible in the database while it runs,

    QUEUED -> EXTRACTING -> SCORING -> FINALIZING
            -> (row removed)          plain winner, the cycle closed clean
            -> MANUAL_REVIEW         needs a human, original moved to the
                                     quarantine dir (``<outbox>/quarantine/``)
            -> ERRORED               cycle crashed, image stays in the inbox
                                     for ``reprocess``

The table shares the attempt store's SQLite file (separate connection, same
file), so one directory holds everything an operator needs: the live queue
plus the full attempt history behind it. The queue holds *work*, not
history — a plain winner's row is deleted, because the attempt table is the
audit trail. A process death mid-image therefore leaves a row in a
non-terminal state (EXTRACTING/SCORING/FINALIZING), which is itself
meaningful: it tells you exactly which image to reprocess.

Terminal states are the only ones ``finish()`` accepts, so the queue can
never be left claiming an image is working when it isn't.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..config import load_config

# The P3.7 state set.
STATE_QUEUED = "QUEUED"
STATE_EXTRACTING = "EXTRACTING"
STATE_SCORING = "SCORING"
STATE_FINALIZING = "FINALIZING"
STATE_MANUAL_REVIEW = "MANUAL_REVIEW"
STATE_ERRORED = "ERRORED"

TERMINAL_STATES = (STATE_MANUAL_REVIEW, STATE_ERRORED)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    """One row per image currently in the pipeline — or stuck in it.

    Mirrors ``AttemptStore`` deliberately: lazy config resolution when no
    path is given, ``check_same_thread=False`` (the batch loop runs from
    worker threads), schema created at construction. Sharing the file with
    the attempt store keeps the two consistent even when the process dies
    between writes.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            db_path = load_config().db_dir / "attempts.sqlite"
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                image      TEXT PRIMARY KEY,  -- resolved absolute path (AttemptStore._key contract)
                state      TEXT NOT NULL,
                attempt    INTEGER,           -- the attempt number in flight, when known
                detail     TEXT,              -- error text (ERRORED) or the review note (MANUAL_REVIEW)
                updated_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    # --- keying: same contract as AttemptStore._key -------------------------
    @staticmethod
    def _key(image: str | Path) -> str:
        return str(Path(image).resolve())

    @property
    def db_path(self) -> Path:
        return self._db_path

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "JobStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --- mutations ------------------------------------------------------------
    def upsert(self, image: str | Path, state: str, *, detail: str | None = None) -> None:
        """Insert or fully reset the row for ``image`` (QUEUED, FINALIZING,
        terminal states). A fresh ``QUEUED`` clears the previous run's detail
        and attempt, so a re-ingest starts clean."""
        self._conn.execute(
            """
            INSERT INTO jobs (image, state, attempt, detail, updated_at)
            VALUES (?, ?, NULL, ?, ?)
            ON CONFLICT(image) DO UPDATE SET
                state = excluded.state,
                attempt = NULL,
                detail = excluded.detail,
                updated_at = excluded.updated_at
            """,
            (self._key(image), state, detail, _now()),
        )
        self._conn.commit()

    def set_state(self, image: str | Path, state: str, attempt: int | None = None) -> None:
        """Transition an existing row (EXTRACTING/SCORING/...); keeps detail."""
        self._conn.execute(
            """
            UPDATE jobs
            SET state = ?,
                attempt = COALESCE(?, attempt),
                updated_at = ?
            WHERE image = ?
            """,
            (state, attempt, _now(), self._key(image)),
        )
        self._conn.commit()

    def finish(self, image: str | Path, state: str, *, detail: str | None = None) -> None:
        """Terminal transition only — MANUAL_REVIEW or ERRORED.

        Anything else is a bug: the queue must never be left claiming an
        image is still working.
        """
        if state not in TERMINAL_STATES:
            raise ValueError(
                f"job state {state!r} is not terminal "
                f"(expected one of {', '.join(TERMINAL_STATES)})"
            )
        self.upsert(image, state, detail=detail)

    def remove(self, image: str | Path) -> None:
        """Drop the row — the work is done and the attempt table is the history."""
        self._conn.execute("DELETE FROM jobs WHERE image = ?", (self._key(image),))
        self._conn.commit()

    # --- reads -----------------------------------------------------------------
    def get(self, image: str | Path) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM jobs WHERE image = ?", (self._key(image),)
        ).fetchone()
        return dict(row) if row is not None else None

    def list(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM jobs ORDER BY updated_at DESC, image"
        ).fetchall()
        return [dict(r) for r in rows]

    def counts(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT state, COUNT(*) AS n FROM jobs GROUP BY state"
        ).fetchall()
        return {r["state"]: r["n"] for r in rows}

    def snapshot(self) -> dict[str, Any]:
        """The operator-facing view: rows + state counts, one dict."""
        return {"jobs": self.list(), "counts": self.counts()}

    # --- the per-image hook the batch loop drives ------------------------------
    def hook(self, image: str | Path) -> Callable[[str, int | None], None]:
        """State setter for one image: ``job(STATE_EXTRACTING, 2)`` and so on.

        QUEUED is an upsert (the row may not exist yet); the rest are
        transitions on the existing row."""
        def _set(state: str, attempt: int | None = None) -> None:
            if state == STATE_QUEUED:
                self.upsert(image, STATE_QUEUED)
            else:
                self.set_state(image, state, attempt)
        return _set
