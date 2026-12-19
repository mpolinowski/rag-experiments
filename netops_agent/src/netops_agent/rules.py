"""Deterministic rule engine: windowed predicates over stored events.

The model is not the detector. Rules are pure functions over event
lists — no DB, no clock reads, no LLM. "Is this traffic interesting?"
is decided in code, every request, in microseconds. The agent earns
its keep AFTER a rule fires: triage, correlation, narrative.

Each rule carries its own catch-case strings (``describe`` /
``suggested_checks``) so the incident report ships a prepared natural-
language explanation per rule, not just raw counters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

# Paths that indicate probing rather than normal use. Matched
# case-insensitively as substrings.
SENSITIVE_PATHS = (
    "/login",
    "/admin",
    "/wp-login",
    "/wp-admin",
    "/.env",
    "/phpmyadmin",
    "/actuator",
    "/etc/passwd",
    "/config",
    "/.git",
    "/backup",
    "/shell",
    "/cgi-bin",
)


@dataclass(frozen=True)
class Alert:
    """One rule firing for one IP in one window."""

    rule: str
    severity: str  # info | warning | high
    ip: str
    detail: str
    metric: dict[str, Any] = field(default_factory=dict)
    checks: tuple[str, ...] = ()


# A rule sees one IP's events inside the window plus the window end.
RuleFn = Callable[[str, list[dict[str, Any]], float], "Alert | None"]


def _rate_burst(ip: str, events: list[dict[str, Any]], now: float, *,
                window_s: float = 60.0, threshold: int = 30) -> Alert | None:
    """> threshold requests from one IP inside window_s."""
    recent = [e for e in events if now - e["ts"] <= window_s]
    if len(recent) < threshold:
        return None
    span = recent[-1]["ts"] - recent[0]["ts"] if len(recent) > 1 else 0.0
    return Alert(
        rule="rate_burst",
        severity="warning",
        ip=ip,
        detail=(
            f"{ip} made {len(recent)} requests in {window_s:.0f}s "
            f"(threshold {threshold}), spanning {span:.1f}s"
        ),
        metric={"requests": len(recent), "window_s": window_s, "span_s": round(span, 2)},
        checks=(
            "Compare request rate against this IP's historical baseline (get_ip_history)",
            "Check whether the burst targets one path (crawler) or many (scanner)",
        ),
    )


def _path_scan(ip: str, events: list[dict[str, Any]], now: float, *,
               window_s: float = 60.0, threshold: int = 15) -> Alert | None:
    """> threshold DISTINCT paths from one IP inside window_s — scanner signature."""
    recent = [e for e in events if now - e["ts"] <= window_s]
    distinct = {e["path"] for e in recent}
    if len(distinct) < threshold:
        return None
    error_hits = sum(1 for e in recent if (e.get("status") or 0) >= 400)
    return Alert(
        rule="path_scan",
        severity="high",
        ip=ip,
        detail=(
            f"{ip} touched {len(distinct)} distinct paths in {window_s:.0f}s "
            f"(threshold {threshold}); {error_hits} of {len(recent)} requests errored"
        ),
        metric={
            "distinct_paths": len(distinct),
            "requests": len(recent),
            "error_requests": error_hits,
            "window_s": window_s,
        },
        checks=(
            "List the distinct paths (get_event_summary top_paths) and look for "
            "probe patterns (.env, /admin, backup files)",
            "Check first_seen: a brand-new IP scanning is louder than a known one",
        ),
    )


def _error_burst(ip: str, events: list[dict[str, Any]], now: float, *,
                 window_s: float = 60.0, threshold: int = 20) -> Alert | None:
    """> threshold 4xx/5xx responses from one IP inside window_s."""
    recent = [e for e in events if now - e["ts"] <= window_s]
    errors = [e for e in recent if (e.get("status") or 0) >= 400]
    if len(errors) < threshold:
        return None
    return Alert(
        rule="error_burst",
        severity="info",
        ip=ip,
        detail=(
            f"{ip} generated {len(errors)} error responses (>=400) in {window_s:.0f}s "
            f"(threshold {threshold}) out of {len(recent)} requests"
        ),
        metric={
            "error_requests": len(errors),
            "requests": len(recent),
            "window_s": window_s,
        },
        checks=(
            "Check the status mix (get_event_summary status_breakdown): "
            "404-heavy suggests enumeration, 5xx suggests real breakage",
            "Verify the errors are client-side probing, not a server fault we caused",
        ),
    )


def _auth_probe(ip: str, events: list[dict[str, Any]], now: float, *,
                window_s: float = 120.0, threshold: int = 5) -> Alert | None:
    """>= threshold hits on sensitive/auth paths from one IP."""
    recent = [e for e in events if now - e["ts"] <= window_s]
    hits = [
        e for e in recent
        if any(p in (e.get("path") or "").lower() for p in SENSITIVE_PATHS)
    ]
    if len(hits) < threshold:
        return None
    sample_paths = sorted({e["path"] for e in hits})[:5]
    return Alert(
        rule="auth_probe",
        severity="high",
        ip=ip,
        detail=(
            f"{ip} hit {len(hits)} sensitive/auth paths in {window_s:.0f}s "
            f"(threshold {threshold}); examples: {', '.join(sample_paths)}"
        ),
        metric={
            "sensitive_hits": len(hits),
            "window_s": window_s,
            "sample_paths": sample_paths,
        },
        checks=(
            "Check whether any sensitive request returned 200 (get_ip_history) — "
            "a hit that succeeded is a different class of incident",
            "Look for credential-stuffing patterns: repeated POSTs to /login",
        ),
    )


# Ordered: louder rules first so the most specific alert wins a tie.
RULES: tuple[tuple[str, RuleFn], ...] = (
    ("path_scan", _path_scan),
    ("auth_probe", _auth_probe),
    ("rate_burst", _rate_burst),
    ("error_burst", _error_burst),
)

RULE_NAMES = tuple(name for name, _ in RULES)


def evaluate_ip(ip: str, events: list[dict[str, Any]], now: float) -> list[Alert]:
    """Run every rule against one IP's events. Pure: same input, same output."""
    alerts: list[Alert] = []
    for _, rule_fn in RULES:
        alert = rule_fn(ip, events, now)
        if alert is not None:
            alerts.append(alert)
    return alerts


def evaluate(events_by_ip: dict[str, list[dict[str, Any]]], now: float) -> list[Alert]:
    """Run every rule over every IP. Returns all firings, loudest rule first."""
    alerts: list[Alert] = []
    for ip, events in events_by_ip.items():
        alerts.extend(evaluate_ip(ip, events, now))
    return alerts


def group_events_by_ip(events: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Bucket event dicts by ip, oldest first inside each bucket."""
    by_ip: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        by_ip.setdefault(event["ip"], []).append(event)
    for bucket in by_ip.values():
        bucket.sort(key=lambda e: e["ts"])
    return by_ip