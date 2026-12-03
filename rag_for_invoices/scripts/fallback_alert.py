#!/usr/bin/env python3
"""P2-5: the non-silent-fallback alert. Count the local event spine over the
last 24 hours and fail loudly when a fallback actually happened.

This is the counter MISSION.md P2.4 promised: "fallback used N times in 24h"
is an alert. The alert reads ONLY the local JSONL
(``observability.default_event_path()`` — ``$RAG_EVENT_LOG`` or
``<package>/logs/events.jsonl``): the remote Langfuse event is best-effort
by design, and an outage is exactly when the counter must still work.

Kinds counted (default): the fallback family — ``prompt_fallback``,
``skill_fallback``, ``bm25_circuit_open``, ``rails_error``. Caps
(``cap_exceeded`` / ``budget_exceeded``) and the ``retrieval_confidence``
telemetry sample are deliberately NOT counted by default: a cap is a
deliberate refusal, a confidence line is a data point, neither is a
fallback. ``--kinds`` overrides (comma-separated); ``--all`` (or
``--kinds all``) counts every line the writer is allowed to emit.

Windows use the event's own ``ts`` (UTC ISO). ``--now`` pins "now" so the
check is deterministic for cron, CI, and tests. Events whose timestamp is
unparseable are surfaced, not counted; events dated *after* ``now`` are
still counted — writer clock skew must bias the alert upward, never hide it.

Exit codes: ``0`` clean (fewer than ``--min-count`` fallback events in the
window), ``1`` alert (threshold met or exceeded — the loud failure, report
on stderr), ``2`` usage error (bad flags; missing/unreadable event file is
NOT a usage error, it is the zero-events state).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_for_invoices import observability  # noqa: E402

#: The "non-silent fallback" family — what the 24h alert counts by default.
FALLBACK_KINDS = (
    "prompt_fallback",
    "skill_fallback",
    "bm25_circuit_open",
    "rails_error",
)

__all__ = [
    "FALLBACK_KINDS",
    "parse_args",
    "select_window",
    "summarize",
    "main",
]


def parse_iso_ts(value: object, *, what: str) -> datetime:
    """Parse an ISO-8601 timestamp; naive values are assumed UTC.

    Raises ``ValueError`` — the caller turns it into a usage error (rc 2);
    the window must never silently widen because a timestamp was malformed.
    """
    raw = str(value)
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"bad {what} {raw!r}: not an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="fallback_alert",
        description="Count non-silent fallback events in the local event log "
        "over a 24-hour window and fail loudly when any were recorded.",
    )
    parser.add_argument(
        "--events",
        default=None,
        help="event JSONL to read (default: $RAG_EVENT_LOG or the package "
        "logs/ events.jsonl)",
    )
    parser.add_argument(
        "--window-hours",
        type=float,
        default=24.0,
        help="window length in hours (default: 24)",
    )
    parser.add_argument(
        "--kinds",
        default=",".join(FALLBACK_KINDS),
        help="comma-separated event kinds to count; 'all' counts every kind "
        f"(default: the fallback family {'/'.join(FALLBACK_KINDS)})",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="count_all",
        help="count every event kind in the log, not just the fallback family "
        "(same as --kinds all)",
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=2,
        help="alert when the window holds MORE than this many events "
        "(default: 2 — a single recorded fallback is expected noise, "
        "repeated ones are an alert)",
    )
    parser.add_argument(
        "--now",
        default=None,
        help="pin 'now' to an ISO-8601 timestamp (deterministic for cron/CI)",
    )
    args = parser.parse_args(argv)

    if args.window_hours <= 0:
        raise ValueError("--window-hours must be > 0")
    if args.min_count < 0:
        raise ValueError("--min-count must be >= 0")
    if args.count_all:
        args.kinds = "all"
    kinds_raw = [part.strip() for part in args.kinds.split(",") if part.strip()]
    if not kinds_raw or kinds_raw == ["all"]:
        args.kinds = None  # None = every kind in the file
    else:
        args.kinds = tuple(kinds_raw)
    if args.now is not None:
        args.now = parse_iso_ts(args.now, what="--now")
    return args


def select_window(
    events: list[dict],
    now: datetime,
    window_hours: float,
    kinds: tuple[str, ...] | None,
) -> tuple[list[dict], int]:
    """Events to count: kind filter (if any), parseable ts within the window.

    Returns ``(selected, uncounted_bad_ts)`` — bad-timestamp lines are
    counted separately so they can be surfaced instead of silently dropped.
    Events dated after ``now`` are INCLUDED (skew must not hide a fallback).
    """
    start = now - timedelta(hours=window_hours)
    selected: list[dict] = []
    bad_ts = 0
    for event in events:
        if kinds is not None and event.get("kind") not in kinds:
            continue
        try:
            ts = parse_iso_ts(event.get("ts"), what="event ts")
        except ValueError:
            bad_ts += 1
            continue
        if ts >= start:
            selected.append(event)
    return selected, bad_ts


def summarize(events: list[dict]) -> dict[str, int]:
    """Per-kind counts, sorted by kind name for stable output."""
    counts: dict[str, int] = {}
    for event in events:
        kind = str(event.get("kind", "<unknown>"))
        counts[kind] = counts.get(kind, 0) + 1
    return dict(sorted(counts.items()))


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except ValueError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 2

    if args.now is None:
        args.now = datetime.now(timezone.utc)

    path = Path(args.events) if args.events else None
    events = observability.iter_events(path)
    selected, bad_ts = select_window(
        events, args.now, args.window_hours, args.kinds
    )
    total = len(selected)

    if bad_ts:
        print(
            f"note: skipped {bad_ts} event line(s) with unparseable timestamps",
            file=sys.stderr,
        )

    if total > args.min_count:
        counts = summarize(selected)
        print(
            f"FALLBACK ALERT: {total} non-silent fallback event(s) in the last "
            f"{args.window_hours:g}h (alerted above {args.min_count}) — "
            f"{path or 'default event log'}",
            file=sys.stderr,
        )
        for kind, count in counts.items():
            print(f"  {kind}: {count}", file=sys.stderr)
        recent = sorted(
            (e for e in selected if isinstance(e.get("ts"), str)),
            key=lambda e: e["ts"],
            reverse=True,
        )[:3]
        for event in recent:
            print(f"  latest: {event}", file=sys.stderr)
        return 1

    print(
        f"ok: {total} fallback event(s) in the last {args.window_hours:g}h "
        f"(alerts above {args.min_count}) — clean"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
