"""P2-6 caps and daily chat budget.

The MISSION contract here is "a cap hit fails the run — it does not
truncate it". So every check in this module either passes silently or
raises :class:`BudgetError` naming the offending cap BY ENV VAR NAME — the
A/B CI gate greps that name out of the failure — and before raising it
writes the operator-facing event line (``cap_exceeded`` /
``budget_exceeded``), so ``scripts/fallback_alert.py`` and a human can see
WHICH cap fired when. Telemetry first, failure second: it is the rail
gate's ordering and it matters the same way (the event must exist even if
a caller swallows the exception).

The checks are pure over a frozen :class:`~rag_for_invoices.config.Config`.
The one piece of state is the daily counter: a JSON file whose path is
resolved AT CALL TIME from ``$RAG_CHAT_BUDGET_STATE`` (default: the
package db dir) — the same call-time env pattern as
``observability.default_event_path``, so tests redirect it to ``tmp_path``
with zero module state to reset.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from .config import Config

logger = logging.getLogger(__name__)

__all__ = [
    "BudgetError",
    "check_chat_time",
    "check_output_length",
    "check_step_limit",
    "daily_budget_state_path",
    "reserve_daily_slot",
]


class BudgetError(RuntimeError):
    """A cap or the daily budget was hit: the run FAILED, it was not cut.

    Subclasses ``RuntimeError`` so the ``evaluate.run_variant`` row contract
    (any Exception from ``agent.chat`` → named failure, run continues) stays
    intact, while callers that want caps distinct from ordinary tool errors
    can catch this. The message names the cap's env var (``MAX_LOOP_STEPS``
    & co.) — CI greps for it so a blocked run says which cap fired.
    """


def daily_budget_state_path() -> Path:
    """Where the daily chat budget's counter lives, resolved at call time.

    ``$RAG_CHAT_BUDGET_STATE`` (if set and non-blank) wins; otherwise the
    package db dir. Call-time resolution is the contract: the tests point
    it at ``tmp_path`` and production never writes test state — and there
    is no module global to reset either.
    """
    override = os.getenv("RAG_CHAT_BUDGET_STATE")
    if override is not None and override.strip():
        return Path(override).expanduser()
    from .config import load_config  # local: keep this function env-pure

    return load_config().db_dir / "chat_budget.json"


def _fail(kind: str, env_name: str, got: Any, limit: Any) -> None:
    """Event line FIRST, then the named raise (telemetry must survive even a
    caller that swallows the exception — same order as the rail gate)."""
    from . import observability  # local: keep module import side-effect-free

    observability.record_event(kind, cap=env_name, got=got, limit=limit)
    raise BudgetError(
        f"cap {env_name} hit: got {got}, limit {limit} — the run FAILED, it was not truncated"
    )


def check_step_limit(steps: int, cfg: Config) -> None:
    """Fail the run once the agent's step count goes past ``MAX_LOOP_STEPS``.

    ``steps`` is the just-finished agent round. ``0`` disables the cap (the
    explicit opt-out)."""
    cap = cfg.max_loop_steps
    if cap and steps > cap:
        _fail("cap_exceeded", "MAX_LOOP_STEPS", steps, cap)


def check_chat_time(start: float, cfg: Config) -> None:
    """Fail the run once wall-clock since ``start`` exceeds ``CHAT_TIME_BUDGET_S``.

    ``start`` is a ``time.monotonic()`` reading taken at chat entry — the
    latency SLO cap. ``0`` disables."""
    cap = cfg.chat_time_budget_s
    if cap:
        elapsed = time.monotonic() - start
        if elapsed > cap:
            _fail("cap_exceeded", "CHAT_TIME_BUDGET_S", round(elapsed, 3), cap)


def check_output_length(text: str, cfg: Config) -> None:
    """Fail the run if the final answer's length beats ``MAX_OUTPUT_CHARS``.

    Runs on the normalised text (after list-part flattening), right before
    the output gate: an over-long answer is never served, even a clean one.
    ``0`` disables."""
    cap = cfg.max_output_chars
    if cap and len(text) > cap:
        _fail("cap_exceeded", "MAX_OUTPUT_CHARS", len(text), cap)


def reserve_daily_slot(cfg: Config) -> None:
    """Reserve one of today's (UTC) ``DAILY_CHAT_BUDGET`` chat attempts.

    The state file is ``{"date": "YYYY-MM-DD", "used": n}`` and the day
    change IS the reset — a stale date reads as zero, so the counter never
    lingers. Read or write failure lets the answer path continue with a
    warning: the budget must be able to TRIP (and fail the run) but it must
    not take the pipeline down the way a rail outage does.
    """
    cap = cfg.daily_chat_budget
    if not cap:
        return
    state_path = daily_budget_state_path()
    today = time.strftime("%Y-%m-%d", time.gmtime())
    used = _read_count(state_path, today)
    if used >= cap:
        _fail("budget_exceeded", "DAILY_CHAT_BUDGET", used, cap)
    try:
        _write_count(state_path, today, used + 1)
    except OSError as exc:
        logger.warning(
            "daily chat budget could not be persisted (%s) — serving anyway", exc
        )


def _read_count(path: Path, today: str) -> int:
    """Today's used count; missing file, day change, or a corrupt file all
    read as zero (a broken counter must not lock the door)."""
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return 0
    except (OSError, ValueError) as exc:
        logger.warning("daily chat budget state unreadable (%s) — starting fresh", exc)
        return 0
    if not isinstance(stored, dict) or stored.get("date") != today:
        return 0
    try:
        return max(0, int(stored.get("used", 0)))
    except (TypeError, ValueError):
        return 0


def _write_count(path: Path, date: str, used: int) -> None:
    """Atomic-ish replace: temp file in the same dir, then ``os.replace`` —
    a crash mid-write leaves either the old counter or the new one, never a
    truncated JSON file in the default location."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".chat-budget-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"date": date, "used": used}, fh)
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
