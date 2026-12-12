#!/usr/bin/env python3
"""P2-5: the weekly PSI drift check over two serving distributions.

Two distributions are PSI-compared against a 30-day baseline (classic
population-stability-index read: ``< 0.1`` stable, ``0.1-0.25`` meaningful
shift, ``>= 0.25`` significant drift — both thresholds configurable):

1. **extraction scores** — ``preprocessing_attempts.score`` from the
   attempt store (every attempt the quality gate has scored, windowed by
   ``created_at``);
2. **retrieval top-1 confidence** — the ``retrieval_confidence`` lines the
   search tools append to the local event spine on every served search
   (windowed by event ``ts``).

Windows are DISJOINT so the check compares "now" against the past, not
against itself: current = the last ``--current-days`` (default 7), baseline
= the ``--baseline-days`` (default 30) days immediately before it.

Baseline source, in order: a ``--baseline`` pin, then the default pin at
``<package>/logs/psi_baseline.json`` if that file exists, then the sliding
30-day window (``--sliding`` forces that last option). A pin spans
``baseline_days + current_days`` of history — the same reach the sliding
baseline has when the pin is written. The baseline SOURCE is echoed in the
report so a weekly run is auditable.

Zero-variance is tolerated on purpose: if the baseline has all its mass in
one bin, an identical current period scores PSI 0 (stable) and a shifted
one scores large (drift) — a constant distribution is a legitimate
reference, not an error. Current bins with no mass contribute exactly 0,
so mass that *vanished* is not read as fake drift either.

Insufficient data is SURFACED as ``no_verdict`` (insufficient samples),
never hidden and never an error — a fresh install with fewer samples than
``--min-samples`` on a side must not red-flag itself.

Create a pin with ``--pin`` (defaults to the default pin path). Exit
codes: ``0`` stable / watch / no verdict, ``1`` drift on at least one
distribution (the loud failure, on stderr), ``2`` usage error or invalid
baseline pin.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_for_invoices import observability  # noqa: E402
from rag_for_invoices.config import PACKAGE_DIR, load_config  # noqa: E402

NUM_BINS = 10
#: Floor applied to zero baseline proportions before the log(): keeps PSI
#: finite and reads "baseline empty, current busy" as strong drift.
EPS = 1e-6
DEFAULT_PIN_PATH = PACKAGE_DIR / "logs" / "psi_baseline.json"
DISTRIBUTION_EXTRACT = "extraction_score"
DISTRIBUTION_RETRIEVAL = "retrieval_top1_confidence"

__all__ = [
    "NUM_BINS",
    "DISTRIBUTION_EXTRACT",
    "DISTRIBUTION_RETRIEVAL",
    "histogram",
    "psi",
    "assess_distribution",
    "extraction_samples",
    "confidence_samples",
    "write_pin",
    "read_pin",
    "main",
]

# One side's data: (values, timestamp) pairs, oldest first.
SampleSeries = tuple[list[float], list[datetime]]


def parse_iso_ts(value: object, *, what: str) -> datetime:
    """Parse an ISO-8601 timestamp; naive values are assumed UTC.

    Raises ``ValueError`` — the window must never silently widen because a
    timestamp was malformed."""
    raw = str(value)
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"bad {what} {raw!r}: not an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


# ------------------------------------------------------------ PSI math ---


def clamp_unit(value: float) -> float:
    """Clamp a [0,1]-contracted value into range instead of corrupting a bin."""
    return max(0.0, min(1.0, float(value)))


def histogram(values: list[float], bins: int = NUM_BINS) -> list[float]:
    """Proportion of values per bin, summed to 1. Empty input: all zeros."""
    if not values:
        return [0.0] * bins
    counts = [0] * bins
    for value in values:
        idx = min(int(clamp_unit(value) * bins), bins - 1)
        counts[idx] += 1
    n = len(values)
    return [c / n for c in counts]


def psi(baseline: list[float], current: list[float]) -> float:
    """Population stability index of ``current`` vs ``baseline``.

    Zero-variance tolerant: an all-mass-in-one-bin baseline scores 0 against
    an identical current and large against a shifted one. Bins with no
    current mass contribute exactly 0; a zero baseline bin with current mass
    is floored to ``EPS`` so the shift reads as strong drift, not NaN."""
    if len(baseline) != len(current):
        raise ValueError("baseline and current must share a bin count")
    total = 0.0
    for base, cur in zip(baseline, current):
        if cur == 0.0:
            continue
        total += cur * math.log(cur / max(base, EPS))
    return max(total, 0.0)


def assess_distribution(
    name: str,
    base_hist: list[float] | None,
    n_base: int,
    current_values: list[float],
    min_samples: int,
    warn: float,
    fail: float,
) -> dict[str, Any]:
    """One distribution's verdict. ``base_hist=None`` means no usable
    baseline (surfaced as ``no_verdict``, never an error — see module doc)."""
    n_cur = len(current_values)
    if base_hist is None:
        return _no_verdict(
            name, "no baseline samples to compare against", n_base, n_cur
        )
    if n_cur < min_samples or n_base < min_samples:
        return _no_verdict(
            name,
            f"insufficient samples (baseline n={n_base}, current n={n_cur}; "
            f"need >= {min_samples} on each side)",
            n_base,
            n_cur,
        )
    score = psi(base_hist, histogram(current_values))
    if score >= fail:
        verdict = "drift"
    elif score >= warn:
        verdict = "watch"
    else:
        verdict = "stable"
    return {
        "name": name,
        "verdict": verdict,
        "psi": round(score, 4),
        "n_baseline": n_base,
        "n_current": n_cur,
        "reason": None,
    }


def _no_verdict(name: str, reason: str, n_base: int, n_cur: int) -> dict[str, Any]:
    return {
        "name": name,
        "verdict": "no_verdict",
        "psi": None,
        "n_baseline": n_base,
        "n_current": n_cur,
        "reason": reason,
    }


# ------------------------------------------------------------- data reads ---


def extraction_samples(db_path: Path) -> SampleSeries:
    """(scores, timestamps) of every attempt row, oldest-first.

    Read-only, and never creates the file or the table: a fresh install
    (no attempts yet) is the empty state, not an error."""
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.OperationalError:
        return [], []
    try:
        rows = conn.execute(
            "SELECT score, created_at FROM preprocessing_attempts "
            "WHERE score IS NOT NULL"
        ).fetchall()
    except sqlite3.OperationalError:
        return [], []
    finally:
        conn.close()
    scores: list[float] = []
    stamps: list[datetime] = []
    for score, created in rows:
        try:
            score_value = float(score)
            stamp = parse_iso_ts(created, what="attempt created_at")
        except (TypeError, ValueError):
            continue  # a corrupt row is skipped, not fatal — same as the event log
        scores.append(score_value)
        stamps.append(stamp)
    return scores, stamps


def confidence_samples(events: list[dict]) -> SampleSeries:
    """(top1 confidences, timestamps) from ``retrieval_confidence`` lines.

    Both fields are validated before either is appended, so a line with a
    good confidence but an unparseable timestamp is dropped whole rather
    than stranding a confidence with no timestamp (or vice versa)."""
    scores: list[float] = []
    stamps: list[datetime] = []
    for event in events:
        if event.get("kind") != "retrieval_confidence":
            continue
        value = event.get("top1_confidence")
        try:
            score = float(value)
            stamp = parse_iso_ts(event.get("ts"), what="event ts")
        except (TypeError, ValueError):
            continue  # a corrupt line is skipped, not fatal
        scores.append(score)
        stamps.append(stamp)
    return scores, stamps


def window(
    values: list[float],
    stamps: list[datetime],
    start: datetime,
    end: datetime,
    inclusive_end: bool = True,
) -> list[float]:
    """Samples inside the window (the baseline window uses an exclusive end
    so the two windows never share a boundary sample)."""
    if inclusive_end:
        return [v for v, ts in zip(values, stamps) if start <= ts <= end]
    return [v for v, ts in zip(values, stamps) if start <= ts < end]


def default_attempts_db() -> Path:
    """Config-bound attempt-store file, resolved at call time."""
    return load_config().db_dir / "attempts.sqlite"


# ------------------------------------------------------------------ pins ---


def build_pin_payload(
    now: datetime,
    baseline_days: int,
    extraction: SampleSeries,
    retrieval: SampleSeries,
    current_days: int = 7,
) -> dict[str, Any]:
    """The pin document: pinned_at + per-distribution (n, proportions|None).

    The pin window spans ``baseline_days + current_days`` of history — the
    same reach the sliding baseline window has at the moment the pin is
    written. A distribution with no mass in that window is pinned as
    ``n=0, proportions=null`` — later runs fall back to the sliding window
    for it rather than dropping it, and the fallback is visible in the
    report."""
    # The pin must reach as far back as the sliding baseline would, or the
    # frozen reference would drop the oldest part of the period it replaces.
    start = now - timedelta(days=baseline_days + current_days)
    series = {
        DISTRIBUTION_EXTRACT: extraction,
        DISTRIBUTION_RETRIEVAL: retrieval,
    }
    distributions: dict[str, Any] = {}
    for name in (DISTRIBUTION_EXTRACT, DISTRIBUTION_RETRIEVAL):
        values = window(*series[name], start, now)
        distributions[name] = {
            "n": len(values),
            "proportions": histogram(values) if values else None,
        }
    return {
        "pinned_at": now.isoformat(),
        "bins": NUM_BINS,
        "baseline_days": baseline_days,
        "current_days": current_days,
        DISTRIBUTION_EXTRACT: distributions[DISTRIBUTION_EXTRACT],
        DISTRIBUTION_RETRIEVAL: distributions[DISTRIBUTION_RETRIEVAL],
    }


def write_pin(
    path: Path,
    now: datetime,
    baseline_days: int,
    extraction: SampleSeries,
    retrieval: SampleSeries,
    current_days: int = 7,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_pin_payload(now, baseline_days, extraction, retrieval, current_days)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def read_pin(path: Path) -> dict[str, Any]:
    """Load and validate a pin file; anything malformed is a usage error.

    A bin-count or proportion mismatch means the pin came from a different
    build or is corrupted — comparing against it silently would poison a
    CI gate far worse than refusing to run."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"baseline pin {path} is unreadable or invalid: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"baseline pin {path} must be a JSON object")
    if payload.get("bins") != NUM_BINS:
        raise ValueError(f"baseline pin {path} uses {payload.get('bins')!r} bins, expected {NUM_BINS}")
    for name in (DISTRIBUTION_EXTRACT, DISTRIBUTION_RETRIEVAL):
        entry = payload.get(name, {"n": 0, "proportions": None})
        if not isinstance(entry, dict):
            raise ValueError(f"baseline pin {path}: {name} must be an object with n/proportions")
        n = entry.get("n")
        proportions = entry.get("proportions")
        if not isinstance(n, int) or n < 0:
            raise ValueError(f"baseline pin {path}: {name}.n is {n!r}, expected an int >= 0")
        if proportions is None:
            if n != 0:
                raise ValueError(
                    f"baseline pin {path}: {name} has n={n} but null proportions"
                )
            continue
        if not isinstance(proportions, list) or len(proportions) != NUM_BINS:
            raise ValueError(
                f"baseline pin {path}: {name}.proportions must be a list of {NUM_BINS}"
            )
        try:
            values = [float(p) for p in proportions]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"baseline pin {path}: {name}.proportions non-numeric") from exc
        if any(not 0.0 <= p <= 1.0 for p in values) or abs(sum(values) - 1.0) > 1e-6:
            raise ValueError(
                f"baseline pin {path}: {name}.proportions must be [0,1] proportions summing to 1"
            )
    return payload


def resolve_baseline(
    name: str,
    pin_payload: dict[str, Any] | None,
    base_window_values: list[float],
) -> tuple[list[float] | None, int, str | None]:
    """(baseline histogram, n, source) for one distribution.

    Pin first (when it carries a reference for this distribution), then the
    sliding window, then "no baseline"."""
    if pin_payload is not None:
        entry = pin_payload.get(name)
        if isinstance(entry, dict) and isinstance(entry.get("proportions"), list):
            return entry["proportions"], int(entry["n"]), "pin"
    if base_window_values:
        return histogram(base_window_values), len(base_window_values), "sliding window"
    return None, 0, None


# -------------------------------------------------------------------- CLI ---


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="psi_check",
        description="PSI drift check: extraction scores and retrieval "
        "top-1 confidence vs a 30-day baseline (or pinned reference).",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="attempts SQLite file (default: the config-bound attempts db)",
    )
    parser.add_argument(
        "--events",
        default=None,
        help="event JSONL to sample from (default: $RAG_EVENT_LOG or the "
        "package logs/ events.jsonl)",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="pinned-baseline JSON file to compare against (create one with --pin)",
    )
    parser.add_argument(
        "--sliding",
        action="store_true",
        help="force the sliding 30-day window as baseline even if a pin exists",
    )
    parser.add_argument(
        "--pin",
        action="store_true",
        help="write the recent history (baseline + current window) as the baseline pin, then exit 0",
    )
    parser.add_argument(
        "--baseline-days",
        type=int,
        default=30,
        help="baseline window length in days (default: 30)",
    )
    parser.add_argument(
        "--current-days",
        type=int,
        default=7,
        help="current window length in days (default: 7)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=30,
        help="minimum samples per side for a verdict (default: 30)",
    )
    parser.add_argument(
        "--warn",
        type=float,
        default=0.1,
        help="PSI at/above which the verdict is 'watch' (default: 0.1)",
    )
    parser.add_argument(
        "--fail",
        type=float,
        default=0.25,
        help="PSI at/above which the check fails (default: 0.25)",
    )
    parser.add_argument(
        "--now",
        default=None,
        help="pin 'now' to an ISO-8601 timestamp (deterministic for cron/CI)",
    )
    args = parser.parse_args(argv)

    if args.baseline_days < 1 or args.current_days < 1:
        raise ValueError("--baseline-days and --current-days must be >= 1")
    if args.min_samples < 1:
        raise ValueError("--min-samples must be >= 1")
    if args.warn < 0 or args.fail < 0:
        raise ValueError("--warn and --fail must be >= 0")
    if args.fail < args.warn:
        raise ValueError("--fail must be >= --warn (drift must be at least as loud as watch)")
    if args.now is not None:
        args.now = parse_iso_ts(args.now, what="--now")
    return args


def run(args: argparse.Namespace) -> int:
    now = args.now if args.now is not None else datetime.now(timezone.utc)
    db_path = Path(args.db) if args.db else default_attempts_db()
    events_path = Path(args.events) if args.events else None

    extraction = extraction_samples(db_path)
    retrieval = confidence_samples(observability.iter_events(events_path))

    if args.pin:
        pin_path = Path(args.baseline) if args.baseline else DEFAULT_PIN_PATH
        write_pin(
            pin_path, now, args.baseline_days, extraction, retrieval,
            current_days=args.current_days,
        )
        payload = json.loads(pin_path.read_text(encoding="utf-8"))
        print(
            f"pinned baseline {pin_path}: "
            f"{DISTRIBUTION_EXTRACT} n={payload[DISTRIBUTION_EXTRACT]['n']}, "
            f"{DISTRIBUTION_RETRIEVAL} n={payload[DISTRIBUTION_RETRIEVAL]['n']}"
        )
        if payload[DISTRIBUTION_EXTRACT]["n"] == 0 and payload[DISTRIBUTION_RETRIEVAL]["n"] == 0:
            print(
                "note: the pin window held no samples on either side; the check "
                "will fall back to the sliding window until traffic accumulates",
                file=sys.stderr,
            )
        return 0

    # Baseline source: explicit pin > default pin > sliding window.
    pin_payload: dict[str, Any] | None = None
    if args.baseline and not args.sliding:
        pin_payload = read_pin(Path(args.baseline))  # malformed -> ValueError -> rc 2
        baseline_source = f"pin {args.baseline}"
    elif not args.sliding and DEFAULT_PIN_PATH.exists():
        pin_payload = read_pin(DEFAULT_PIN_PATH)
        baseline_source = f"default pin {DEFAULT_PIN_PATH}"
    else:
        baseline_source = "sliding window"

    baseline_start = now - timedelta(days=args.current_days + args.baseline_days)
    baseline_end = now - timedelta(days=args.current_days)
    baseline = {
        DISTRIBUTION_EXTRACT: window(
            *extraction, baseline_start, baseline_end, inclusive_end=False
        ),
        DISTRIBUTION_RETRIEVAL: window(
            *retrieval, baseline_start, baseline_end, inclusive_end=False
        ),
    }
    current = {
        name: window(*series, now - timedelta(days=args.current_days), now)
        for name, series in (
            (DISTRIBUTION_EXTRACT, extraction),
            (DISTRIBUTION_RETRIEVAL, retrieval),
        )
    }

    results = []
    for name in (DISTRIBUTION_EXTRACT, DISTRIBUTION_RETRIEVAL):
        base_hist, n_base, source = resolve_baseline(name, pin_payload, baseline[name])
        result = assess_distribution(
            name, base_hist, n_base, current[name],
            args.min_samples, args.warn, args.fail,
        )
        result["baseline_source"] = source
        results.append(result)

    # Report: everything on stdout, the failure on stderr.
    print(
        f"psi_check: baseline={baseline_source} now={now.isoformat()} "
        f"min_samples={args.min_samples} warn={args.warn} fail={args.fail}"
    )
    any_drift = False
    any_watch = False
    for result in results:
        psi_text = f"psi={result['psi']}" if result["psi"] is not None else "psi=n/a"
        line = (
            f"  {result['name']}: {result['verdict']} {psi_text} "
            f"n_baseline={result['n_baseline']} n_current={result['n_current']} "
            f"(baseline: {result['baseline_source']})"
        )
        if result["verdict"] == "drift":
            any_drift = True
            print(line, file=sys.stderr)
            print(
                f"DRIFT: {result['name']} PSI {result['psi']} >= {args.fail} — "
                f"the serving distribution moved.",
                file=sys.stderr,
            )
        else:
            if result["reason"]:
                line = f"{line} — {result['reason']}"
            print(line)
            any_watch = any_watch or result["verdict"] == "watch"

    if any_drift:
        print(
            "PSI CHECK FAILED: at least one distribution drifted beyond the "
            f"fail threshold ({args.fail}). Re-review the prompts/model and "
            "re-pin the baseline only if the change is intentional.",
            file=sys.stderr,
        )
        return 1
    if any_watch:
        print(
            f"PSI CHECK: watch — a distribution shifted between {args.warn} and "
            f"{args.fail}; no action yet, the next run should confirm."
        )
    else:
        print(
            "PSI CHECK: ok — no distribution above 'stable' (or insufficient "
            "samples for a verdict)."
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except ValueError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 2
    try:
        return run(args)
    except ValueError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
