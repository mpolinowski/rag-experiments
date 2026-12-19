"""The watcher loop: poll -> parse -> STORE EVERYTHING -> rules -> wake or sleep.

Gating contract (agreed with the design owner):

- Every parsed request is stored, even when no rule fires. The wake-up
  is what gets discarded, never the event — quiet history is the
  agent's correlation base.
- A rule firing opens or absorbs an incident. Only NEW (or requeued)
  incidents wake the agent; a re-match on an already-dispatched
  incident just increments match_count.
- Dispatch is synchronous with a timeout (see dispatcher): a hung
  model call must not silently stop traffic monitoring.
- Parse failures are counted and stored, never fatal.

``run_once`` is the test seam: one poll cycle, fully deterministic
with a FakeLogSource and a fake dispatcher. ``run`` is the blocking
production loop around it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from netops_agent import parser, rules
from netops_agent.capture import LogSource
from netops_agent.config import Config, load_config
from netops_agent.report import IncidentReport
from netops_agent.store import (
    STATUS_ESCALATED,
    STATUS_RESOLVED,
    Store,
)

MAX_RULE_WINDOW_S = 120.0  # widest window any rule reads from


class Dispatcher(Protocol):
    def dispatch(self, report: IncidentReport) -> dict[str, Any]: ...


@dataclass
class WatcherStats:
    polls: int = 0
    lines_read: int = 0
    events_stored: int = 0
    parse_errors: int = 0
    alerts_fired: int = 0
    incidents_new: int = 0
    incidents_absorbed: int = 0
    dispatched: int = 0
    seen_hashes: int = 0


class Watcher:
    def __init__(
        self,
        *,
        store: Store,
        source: LogSource,
        dispatcher: Dispatcher,
        cfg: Config | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.store = store
        self.source = source
        self.dispatcher = dispatcher
        self.token = time.time()  # start from now; do not replay history
        self._seen: set[str] = set()
        self.stats = WatcherStats()

    # --- one cycle ---------------------------------------------------------

    def run_once(self, now: float | None = None) -> WatcherStats:
        """One poll cycle. Returns cumulative stats — tests assert on these."""
        now = now if now is not None else time.time()
        self.stats.polls += 1

        try:
            lines, new_token = self.source.lines_since(self.token)
        except Exception as exc:  # container gone, docker hiccup — keep polling
            self.token = time.time()  # wall-clock fallback: never rewind
            print(f"[watcher] log source error (cycle skipped): {exc}")
            return self.stats
        self.token = new_token

        # --- parse + store EVERY event (fail closed on the line) -----------
        for line in lines:
            self.stats.lines_read += 1
            fingerprint = line.strip()
            if fingerprint in self._seen:
                # overlap re-read from the previous cycle
                self.stats.seen_hashes += 1
                continue
            self._seen.add(fingerprint)
            try:
                event = parser.parse_line(line)
            except parser.ParseError:
                self.stats.parse_errors += 1
                self.store.insert_parse_error(ts=now, line=line[:500])
                continue
            self.store.insert_event(
                ts=event.ts,
                ip=event.ip,
                method=event.method,
                path=event.path,
                status=event.status,
                bytes_sent=event.bytes_sent,
                user_agent=event.user_agent,
                raw_line=event.raw_line,
            )
            self.stats.events_stored += 1

        # keep the dedup set bounded (memory, not correctness)
        if len(self._seen) > 5000:
            self._seen = set(list(self._seen)[-2000:])

        # --- evaluate rules over the window ---------------------------------
        recent = self.store.recent_events(
            since_ts=now - MAX_RULE_WINDOW_S, limit=5000
        )
        by_ip = rules.group_events_by_ip(recent)
        alerts = rules.evaluate(by_ip, now)

        # --- coalesce + dispatch --------------------------------------------
        for alert in alerts:
            self.stats.alerts_fired += 1
            incident_id, is_new = self.store.open_or_update_incident(
                ts=now,
                rule=alert.rule,
                severity=alert.severity,
                ip=alert.ip,
                detail=alert.detail,
                coalesce_window_s=self.cfg.coalesce_window_s,
            )
            incident = self.store.get_incident(incident_id)
            if incident is None:  # defensive: coalesce just inserted it
                continue
            if not is_new and incident["status"] == "dispatched":
                # already with the agent — absorb, do not re-wake
                self.stats.incidents_absorbed += 1
                continue
            if not is_new and incident["status"] in (
                STATUS_RESOLVED,
                STATUS_ESCALATED,
            ):
                # post-resolution suppression: the same ongoing burst was
                # already investigated and closed — record the match,
                # do NOT wake the agent again
                self.stats.incidents_absorbed += 1
                continue
            if not is_new:
                # requeued (dispatch failed earlier) — retry is legitimate
                self.stats.incidents_absorbed += 1

            if is_new:
                self.stats.incidents_new += 1
            self._dispatch(incident_id=incident_id, alert=alert, now=now)

        return self.stats

    def _dispatch(self, *, incident_id: int, alert: rules.Alert, now: float) -> None:
        incident = self.store.get_incident(incident_id)
        assert incident is not None
        history = self.store.ip_history(alert.ip, limit=5)
        prior_note = (
            f"Store holds at least {len(history)} recent rows for this IP; "
            f"oldest of the last {len(history)} goes back to ts {history[-1]['ts']:.0f}"
            if history
            else "No prior rows for this IP — first sighting in the store."
        )
        report = IncidentReport.from_alert(
            incident_id=incident_id,
            alert=alert,
            evidence=self.store.ip_history(alert.ip, limit=20),
            prior_history_note=prior_note,
            fired_at=now,
            match_count=incident["match_count"],
        )
        self.store.record_action(
            incident_id=incident_id,
            tool="dispatch",
            actor="watcher",
            arguments={"rule": alert.rule, "severity": alert.severity},
            result="dispatched",
        )
        result = self.dispatcher.dispatch(report)
        self.stats.dispatched += 1
        print(
            f"[watcher] dispatched incident {incident_id} "
            f"({alert.rule} on {alert.ip}): {result.get('status', '?')}"
        )

    # --- production loop ------------------------------------------------------

    def run(self, stop_check=None) -> None:
        """Blocking loop. ``stop_check`` (callable -> bool) ends it cleanly."""
        print(f"[watcher] polling docker logs of {self.cfg.container!r} "
              f"every {self.cfg.poll_interval_s}s; db={self.store.path}")
        while True:
            if stop_check is not None and stop_check():
                print("[watcher] stop requested")
                return
            self.run_once()
            time.sleep(self.cfg.poll_interval_s)