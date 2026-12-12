"""Local event spine: one append-only JSONL for non-silent fallbacks and
retrieval-serve telemetry (P2-4 / P2-5).

Every non-deterministic fallback hit — a prompt/skill served from its local
default text, a BM25 search that came back empty or under cutoff, a
guardrail gate that errored, a cap/budget exceeded by a question — lands
here as one JSON line. That file is the *alert source*:
``scripts/fallback_alert.py`` counts the fallback-family lines from the
last 24 hours and fails loudly. It is also the sample spine for the P2-5
drift check: every retrieval serves one ``retrieval_confidence`` line
(top-1 confidence), and ``scripts/psi_check.py`` PSI-compares those —
plus the attempt-store extraction scores — against a 30-day baseline. The remote Langfuse event (see
``langfuse_integration.fallback_event``) is best-effort beside this line —
an outage is precisely when the remote half is unavailable, and the local
record must still exist then, because "no events" must never be ambiguous
with "no fallbacks happened".

Recording never raises: telemetry must not kill the pipeline it observes.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from .config import PACKAGE_DIR

logger = logging.getLogger(__name__)

__all__ = [
    "default_event_path",
    "get_search_context",
    "iter_events",
    "record_event",
    "set_search_context",
]

# Writes come from agent worker threads (``agent.chat`` runs concurrently)
# and from the ingestion process — one lock keeps in-process lines whole.
# Across processes the write is a single line write, so a torn line can
# only ever appear to a concurrent *reader* mid-flush, and :func:`iter_events`
# skips lines it cannot parse anyway.
_write_lock = threading.Lock()


def default_event_path() -> Path:
    """``$RAG_EVENT_LOG`` when set, else ``<package>/logs/events.jsonl``.

    Resolved at call time (never at import) so tests and the alert script
    can point the log anywhere without patching module state."""
    raw = os.environ.get("RAG_EVENT_LOG", "").strip()
    if raw:
        return Path(raw)
    return PACKAGE_DIR / "logs" / "events.jsonl"


def record_event(kind: str, **fields: object) -> Path | None:
    """Append one JSON line — ``ts`` (UTC ISO), ``kind``, then ``fields`` —
    and return the path it was written to.

    ``kind`` is the family of the
    hit (``prompt_fallback`` / ``skill_fallback`` / ``bm25_circuit_open`` /
    ``rails_error`` / ``cap_exceeded`` / ``budget_exceeded``) — the alert
    script groups and thresholds on it — or the telemetry sample
    (``retrieval_confidence``, one line per search serve) that the PSI
    drift check consumes.
    Returns ``None`` (and logs) when the line could not be written: a
    fallback must still be *served*, just without its evidence line.
    """
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "kind": kind,
        **fields,
    }
    try:
        line = json.dumps(payload, ensure_ascii=False)
        path = default_event_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _write_lock:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return path
    except (OSError, TypeError, ValueError) as exc:
        logger.warning(
            "event log write failed (%s event for %r): %s",
            kind,
            fields.get("name", "<unnamed>"),
            exc,
        )
        return None


def iter_events(path: Path | str | None = None) -> list[dict]:
    """Parse the JSONL at ``path`` (default: :func:`default_event_path`).

    A missing file yields ``[]`` — the "zero fallbacks so far" state, which
    the alert script reports as a healthy run, not as an error. Malformed or
    unparseable lines are skipped, never fatal: the alert must count what is
    readable, including a file a writer is appending to mid-flight."""
    target = Path(path) if path is not None else default_event_path()
    if not target.exists():
        return []
    events: list[dict] = []
    try:
        raw = target.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "kind" in parsed:
            events.append(parsed)
    return events


# ---------------------------------------------------------------------------
# Harness search attribution — which golden question a retrieval_confidence
# event belongs to.
#
# evaluate.py pins (qid, variant) per question before invoking the agent;
# the retrieval tools read it back when they record their event. A plain
# module global, not a ContextVar: retrieval tools may run on worker threads,
# and a ContextVar is not reliably copied into a thread pool. The harness is
# sequential, so the global is safe; live chat never sets it, leaving the
# values None on those events.
# ---------------------------------------------------------------------------
_search_context: dict = {"qid": None, "variant": None}


def set_search_context(qid: str | None, variant: str | None) -> None:
    """Pin the (question id, variant) attribution for subsequent retrieval events."""
    _search_context["qid"] = qid
    _search_context["variant"] = variant


def get_search_context() -> dict:
    """Return the current attribution pin (values are None for live chat)."""
    return dict(_search_context)
