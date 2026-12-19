"""Code rules over the evidence store (P1).

Pure functions: they read store windows and emit RuleAlerts. No model calls,
no prompts — deterministic thresholds only (MISSION.md rules v1). The agent
(P2) investigates incidents; it never decides whether an alert exists.

Rules:
- motion_burst — >= N trigger publications within W seconds for one camera.
  Audio-only triggers (bit 64) count here; they never open person_flag.
- person_flag — area/PIR trigger correlated with a person object bitmask
  within a small skew window. Immediate, high severity.
- camera_dark — no life signal (snapshot stream or alarm events) for
  3x snapinterval, or a recent LWT. The 10s snapshot stream is the
  heartbeat; silence is evidence, not resolution.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .config import Config
from .parser import TRIGGER_FLAGS
from .store import ALARM_ACTIVITY_KINDS, Store

# Area/PIR trigger flags — the alarm sources person_flag trusts. Manual
# (bit 128) and audio (bit 64) are deliberately excluded.
AREA_PIR_FLAGS = frozenset(
    {name for bit, name in TRIGGER_FLAGS.items() if name.startswith("area") or name == "pir"}
)

# camera_dark: no life signal for DARK_FACTOR * snapinterval -> offline.
DARK_FACTOR = 3
# An LWT message this recent means the camera itself said goodbye.
LWT_STALE_S = 120.0

# Event kinds the burst/person rules consume (both carry decoded flags).
RULE_KINDS = ("alarm_triggers", "alarm_object_state")

# Retained config topic that reports the camera's actual snapshot interval.
SNAPINTERVAL_SUFFIX = "status/smarthome/mqtt/snapinterval"


@dataclass(frozen=True)
class RuleAlert:
    """One rule fired. window_key is the coalescing key (v1: the camera)."""

    rule: str
    camera_id: str
    severity: str
    detail: str
    window_key: str


@dataclass(frozen=True)
class RuleEvent:
    """Normalized store row, ready for pure rule logic."""

    ts: float
    kind: str
    suffix: str
    raw: str
    flags: tuple[str, ...]


def to_rule_event(row: dict[str, Any]) -> RuleEvent:
    decoded = row.get("decoded")
    if isinstance(decoded, str):
        try:
            decoded = json.loads(decoded)
        except json.JSONDecodeError:
            decoded = None
    flags: tuple[str, ...] = ()
    if isinstance(decoded, dict):
        raw_flags = decoded.get("flags")
        if isinstance(raw_flags, list):
            flags = tuple(str(f) for f in raw_flags)
    return RuleEvent(
        ts=float(row["ts_recv"]),
        kind=str(row["kind"]),
        suffix=str(row["suffix"]),
        raw=str(row.get("raw_val") or ""),
        flags=flags,
    )


def motion_burst(
    camera_id: str,
    events: list[RuleEvent],
    *,
    now: float,
    threshold: int,
    window_s: float,
) -> RuleAlert | None:
    """>= threshold trigger publications within window_s for one camera.

    A "trigger publication" is an alarm_triggers event with at least one
    decoded flag: triggers=0 (idle / retained resync) does not count, while
    audio-only (bit 64) does — audio alone is not a person event, but it is
    motion-adjacent activity worth counting.
    """
    cutoff = now - window_s
    triggers = [
        e
        for e in events
        if e.kind == "alarm_triggers" and e.flags and cutoff < e.ts <= now
    ]
    if len(triggers) < threshold:
        return None
    latest = max(triggers, key=lambda e: e.ts)
    return RuleAlert(
        rule="motion_burst",
        camera_id=camera_id,
        severity="medium",
        detail=(
            f"{len(triggers)} trigger events in {window_s:.0f}s; "
            f"latest flags: {', '.join(latest.flags)}"
        ),
        window_key=camera_id,
    )


def person_flag(
    camera_id: str,
    events: list[RuleEvent],
    *,
    now: float,
    correlation_window_s: float,
) -> RuleAlert | None:
    """Area/PIR trigger correlated with a person object bitmask.

    The two topics arrive as separate publications in the same alarm cycle;
    they are correlated by a small symmetric skew window, not by topic
    pairing. Audio-only and manual triggers never open this rule.
    """
    area_pir = [
        e for e in events if e.kind == "alarm_triggers" and AREA_PIR_FLAGS & set(e.flags)
    ]
    person = [
        e for e in events if e.kind == "alarm_object_state" and "person" in e.flags
    ]
    for trig in area_pir:
        for obj in person:
            if abs(obj.ts - trig.ts) <= correlation_window_s:
                return RuleAlert(
                    rule="person_flag",
                    camera_id=camera_id,
                    severity="high",
                    detail=(
                        f"area/PIR trigger ({', '.join(sorted(trig.flags))}) with "
                        f"person object ({', '.join(sorted(obj.flags))}) within "
                        f"{correlation_window_s:.0f}s"
                    ),
                    window_key=camera_id,
                )
    return None


def camera_dark(
    camera_id: str,
    *,
    now: float,
    last_snapshot_ts: float | None,
    last_alarm_ts: float | None,
    snap_interval_s: float,
    last_lwt_ts: float | None = None,
) -> RuleAlert | None:
    """No life signal for 3x snapinterval, or a recent LWT -> offline.

    A camera never seen by the store is *unknown*, not dark — the rule only
    fires once there is evidence the camera was alive at some point.
    """
    if last_lwt_ts is not None and now - last_lwt_ts <= LWT_STALE_S:
        return RuleAlert(
            rule="camera_dark",
            camera_id=camera_id,
            severity="high",
            detail="camera offline: LWT fired",
            window_key=camera_id,
        )
    if last_snapshot_ts is None and last_alarm_ts is None:
        return None  # never seen — unknown, not dark
    last_activity = max(
        t for t in (last_snapshot_ts, last_alarm_ts) if t is not None
    )
    dark_for = now - last_activity
    if dark_for > DARK_FACTOR * snap_interval_s:
        return RuleAlert(
            rule="camera_dark",
            camera_id=camera_id,
            severity="high",
            detail=(
                f"no life signal for {dark_for:.0f}s "
                f"(> {DARK_FACTOR}x snapinterval {snap_interval_s:.0f}s)"
            ),
            window_key=camera_id,
        )
    return None


def resolve_snap_interval(store: Store, config: Config) -> float:
    """The retained snapinterval topic wins; config is the fallback."""
    payload = store.latest_state_payload(SNAPINTERVAL_SUFFIX)
    if payload is not None:
        raw_val = payload.get("val")
        try:
            value = float(raw_val) if raw_val is not None else None
        except (TypeError, ValueError):
            value = None
        if value is not None and value > 0:
            return value
    return config.snap_interval_s


def evaluate_rules(store: Store, config: Config, now: float) -> list[RuleAlert]:
    """One evaluation pass over the store window. Deterministic: same rows
    and same `now` always produce the same alerts."""
    camera_id = config.camera_id
    since = now - max(config.motion_burst_window_s, config.person_correlation_window_s)
    rows = store.events(
        kinds=RULE_KINDS, since=since, camera_id=camera_id, limit=1000
    )
    events = [to_rule_event(row) for row in rows]

    alerts: list[RuleAlert] = []
    person = person_flag(
        camera_id,
        events,
        now=now,
        correlation_window_s=config.person_correlation_window_s,
    )
    if person is not None:
        alerts.append(person)
    burst = motion_burst(
        camera_id,
        events,
        now=now,
        threshold=config.motion_burst_threshold,
        window_s=config.motion_burst_window_s,
    )
    if burst is not None:
        alerts.append(burst)
    dark = camera_dark(
        camera_id,
        now=now,
        last_snapshot_ts=store.last_snapshot_ts(),
        last_alarm_ts=store.last_activity_ts(ALARM_ACTIVITY_KINDS, camera_id),
        snap_interval_s=resolve_snap_interval(store, config),
    )
    if dark is not None:
        alerts.append(dark)
    return alerts