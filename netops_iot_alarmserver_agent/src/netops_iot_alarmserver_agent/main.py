"""Entry points: ``netops-alarm-watch`` (capture loop, P0),
``netops-alarm-rules`` (rules loop over the evidence store, P1+P2),
``netops-alarm-evidence-mcp`` (the evidence MCP server, P2 — see
mcp_evidence.py) and ``netops-alarm-calibrate`` (floor-plan calibration —
see calibration.py).

Run without arguments they watch/evaluate until interrupted; ``--seconds N``
bounds the capture run (used for the P0 live-capture smoke gate).

P2: rules_main wires the real agent investigator behind the fail-closed
dispatcher. The agent is built lazily (first incident), so the rules
loop pays model-construction cost only when a rule actually fires.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from .capture import AlarmWatcher, FeedHandler, SnapshotRing
from .config import PROJECT_ROOT, Config, ConfigError, load_config
from .incidents import IncidentLedger, IncidentOutcome
from .rules import evaluate_rules
from .store import Store

log = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="netops-alarm-watch",
        description="Watch the INSTAR camera MQTT alarm feed into the evidence store.",
    )
    ap.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="stop after N seconds (smoke runs); default: watch until interrupted",
    )
    ap.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return ap.parse_args(argv)


def watch_main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    # .env is this PoC's configuration source of truth (MISSION.md).
    # override=True so a stale shell export can't silently win over it —
    # that failure mode looks exactly like "broker says not authorised".
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    try:
        config = load_config()
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    store = Store(config.db_path)
    ring = SnapshotRing(config.snapshot_dir, config.snapshot_ring_size)
    handler = FeedHandler(store, config, snapshot_ring=ring)
    watcher = AlarmWatcher(config, handler)

    log.info(
        "watching %s:%s under topic prefix %s (db=%s)",
        config.broker_host,
        config.mqtt_port,
        config.topic_prefix,
        config.db_path,
    )
    try:
        watcher.run(stop_after_s=args.seconds)
    except KeyboardInterrupt:
        log.info("interrupted — stopping")
    except (ConnectionError, OSError) as exc:
        log.error("cannot reach broker at %s:%s — %s", config.broker_host, config.mqtt_port, exc)
        return 1

    stats = handler.stats()
    log.info(
        "done: %d messages received, %d events stored, %d duplicates ignored, "
        "%d parse errors, %d snapshots on disk",
        watcher.messages_received,
        stats["events_stored"],
        stats["duplicates_ignored"],
        stats["parse_errors"],
        len(ring.frames()),
    )
    by_kind = store.count_by_kind()
    if by_kind:
        log.info("store by kind: %s", by_kind)
    return 0


# --- P1: rules loop ---------------------------------------------------------


def run_rules_cycle(
    store: Store,
    config: Config,
    ledger: IncidentLedger,
    *,
    dispatcher=None,
    now: float | None = None,
    log_fn=print,
) -> list[IncidentOutcome]:
    """One evaluation pass: rules -> coalescing -> (optional) dispatch.

    ``now`` is injectable so tests and the live gate can drive the cycle
    deterministically. ``dispatcher`` is None until P2 wires the agent;
    incidents then open and wait, which is the honest P1 behaviour.
    """
    now = time.time() if now is None else now
    alerts = evaluate_rules(store, config, now)
    outcomes: list[IncidentOutcome] = []
    for alert in alerts:
        outcome = ledger.register(alert, ts=now)
        outcomes.append(outcome)
        if outcome.created:
            log_fn(
                f"  incident #{outcome.incident_id} OPENED "
                f"{alert.rule} [{alert.severity}]: {alert.detail}"
            )
            if dispatcher is not None:
                status = dispatcher.dispatch(outcome.incident_id)
                log_fn(f"  incident #{outcome.incident_id} dispatch -> {status}")
        else:
            log_fn(
                f"  absorbed into incident #{outcome.incident_id} "
                f"({alert.rule}, match #{outcome.match_count})"
            )
    return outcomes


def _parse_rules_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="netops-alarm-rules",
        description="Evaluate code rules over the evidence store and open incidents.",
    )
    ap.add_argument("--db", help="path to the evidence store (default: config)")
    ap.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="seconds between evaluations (default: 5)",
    )
    ap.add_argument(
        "--once",
        action="store_true",
        help="run a single cycle and exit (harness/gate use)",
    )
    ap.add_argument("--quiet", action="store_true", help="do not log evaluations")
    return ap.parse_args(argv)


def rules_main(argv: list[str] | None = None) -> int:
    args = _parse_rules_args(argv)
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    # Same handler as watch_main: without it, the investigator's INFO
    # lines (e.g. "conclusion persisted ... N images") go nowhere — the
    # investigation trail is exactly what an operator needs to see.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    try:
        config = load_config()
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.db:
        config = replace(config, db_path=Path(args.db).expanduser())

    store = Store(config.db_path)
    ledger = IncidentLedger(
        store, coalesce_window_s=config.incident_coalesce_window_s
    )
    # P2: the real agent investigator behind the fail-closed dispatcher.
    dispatcher = _build_dispatcher(store, config)
    log_fn = (lambda *a: None) if args.quiet else print

    try:
        while True:
            run_rules_cycle(store, config, ledger, dispatcher=dispatcher, log_fn=log_fn)
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        log_fn("interrupted — stopping")
    return 0


def _build_dispatcher(store: Store, config: Config):
    """Fail-closed dispatcher wired to the real (lazy) agent investigator.

    Imports are function-local: the langchain/langgraph stack is only
    paid for when the rules loop actually runs, never for capture-only
    or probe invocations of this module.

    P3: the investigator gets the evidence MCP (read) AND the actuation
    MCP (bounded, enforced writes). The actuation publisher connects to
    the broker lazily — only when the agent actually calls an
    actuation tool.
    """
    from . import agent, bridge, mcp_actuation, mcp_evidence
    from .dispatcher import Dispatcher

    tools = bridge.build_tools(mcp_evidence.create_server(store))
    actuator = mcp_actuation.Actuator(
        store, config, mcp_actuation.MqttPublisher(config)
    )
    tools += bridge.build_tools(mcp_actuation.create_actuation_server(actuator))
    investigator = agent.Investigator(tools, store, config)
    return Dispatcher(
        store,
        investigator,
        timeout_s=config.dispatch_timeout_s,
        max_attempts=config.dispatch_max_attempts,
    )


if __name__ == "__main__":
    sys.exit(watch_main())