"""LangGraph state machine + LangFuse traces (MISSION.md P4).

The graph is the single code path: the CLI runs it, and the offline suite runs
the SAME graph with an injected fake draft client. The nodes are the
deterministic pieces from P0-P3 wired into an explicit state machine —

    intake -> match -> queue -> [draft] -> [signoff] -> report

— with fail-closed exits: a bad dataset, a rejected sign-off file, or ANY
unexpected node failure ends the run with an error state, never a partial
report and never a raw traceback (every node runs behind ``_fail_closed``).
Drafting and sign-off are conditional nodes: no draft client means no
drafting, no decisions means no sign-off, and the report still gets built
from what ran.

LangFuse tracing follows the family pattern (rag_for_invoices
langfuse_integration): opt-in via env keys, fail-soft everywhere, one trace
per run with a span per node, and a ``draft_fallback`` event per template
fallback. Telemetry never breaks the pipeline, and a fallback is never
silent — not in stderr, not on the draft, not in the trace.
"""

from __future__ import annotations

import contextlib
import functools
import os
import sys
import uuid
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from . import __version__
from .config import ReconcileConfig
from .draft import annotate_queue
from .feeder import load_lane_b_records
from .loader import detect_domain, load_dataset, load_inventory_dataset
from .queue import SignoffError, build_inventory_queue, build_queue
from .recommend import attach_recommendations, build_recommendations
from .reconcile import reconcile, reconcile_inventory
from .report import build_report

TRACE_NAME = "ERP P2P Reconciliation"
TRACE_TAGS = ("erp-p2p", "langgraph")

# Env names follow the rag_for_invoices family (.env already uses them); the
# Langfuse SDK reads LANGFUSE_BASE_URL natively, so no translation is needed.
_LANGFUSE_KEY_ENVS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")


class PipelineState(TypedDict, total=False):
    """The channels the machine passes between nodes. Everything except the
    inputs is produced by exactly one node, so no reducers are needed."""

    # inputs
    fixtures: Path
    lane_b: Path | None         # Lane B export dir; None = fixture invoices
    config: ReconcileConfig
    draft_client: Any | None      # injected seam; None = skip drafting
    decisions: list[dict] | None  # parsed sign-off records; [] = skip sign-off
    langfuse: Any | None          # fail-soft client; None = untraced run
    # pipeline outputs
    domain: str                 # "p2p" | "inventory"; set by _intake
    dataset: Any
    result: Any
    queue: Any
    notes: list
    applied: list
    report: dict
    run_id: str
    error: str | None


# --- nodes ------------------------------------------------------------------

def _intake(state: PipelineState) -> dict:
    """Load the dataset. Fail-closed: a bad dataset ends the run.

    The domain is detected from the fixtures directory (stock_book.json →
    inventory; purchase_orders.json → P2P); a mixed directory fails loudly
    here instead of guessing. With a Lane B directory, extracted records
    replace the fixture invoice source (MISSION.md extension #1):
    invoices.json is skipped and the feeder's mapped records go through the
    same fail-closed validation. Lane B is P2P-only — extracted invoices are
    purchase-order documents by definition.
    """
    lane_b = state.get("lane_b")
    try:
        domain = detect_domain(state["fixtures"])
        if domain == "inventory":
            if lane_b is not None:
                return {
                    "error": "intake failed: --lane-b applies to the P2P "
                             "domain only; inventory fixtures contain no "
                             "invoice source to replace"
                }
            dataset = load_inventory_dataset(state["fixtures"])
        else:
            dataset = load_dataset(state["fixtures"], skip_invoices=lane_b is not None)
            if lane_b is not None:
                po_skus = {po.po_id: {line.sku for line in po.lines}
                           for po in dataset.purchase_orders}
                dataset.invoices = load_lane_b_records(
                    lane_b, dataset.items, po_skus, dataset.parse_errors)
    except FileNotFoundError as exc:
        return {"error": f"intake failed: {exc}"}
    except ValueError as exc:
        # detect_domain rejects an ambiguous mixed fixtures directory.
        return {"error": f"intake failed: {exc}"}
    return {"dataset": dataset, "domain": domain}


def _match(state: PipelineState) -> dict:
    """The deterministic three-way match (P1). Pure computation, no I/O.
    Inventory runs the stock analogue: book vs. derived ledger vs. count."""
    if state.get("domain") == "inventory":
        return {"result": reconcile_inventory(state["dataset"], state["config"])}
    return {"result": reconcile(state["dataset"], state["config"])}


def _build_queue(state: PipelineState) -> dict:
    """Collect held lines and orphan GRs into the exception queue (P2).

    Recommendation mode: every entry carries a drafted correction proposal
    (JSON-safe dict) — still no automatic writes, just a proposal recorded
    for human approval. Recommendation mode stays P2P-only (MISSION.md
    extension #4): correction proposals are drafted against PO/GR/invoice
    records; inventory holds queue the same exception shape without them.
    """
    result = state["result"]
    if state.get("domain") == "inventory":
        queue = build_inventory_queue(result)
    else:
        queue = build_queue(result)
        attach_recommendations(queue, build_recommendations(result.verdicts, result.orphans))
    return {"queue": queue}


def _draft(state: PipelineState) -> dict:
    """Draft grounded reviewer notes (P3). The client is injected, so the
    offline suite never touches the network. Fallbacks emit a trace event."""
    client = state.get("langfuse")

    def on_fallback(entry_id: str, reason: str) -> None:
        # A fallback is never silent: stderr for the operator, an event in the
        # trace for the auditor.
        print(f"warning: draft for {entry_id} fell back to template ({reason})",
              file=sys.stderr)
        _trace_event(client, "draft_fallback",
                     {"entry_id": entry_id, "reason": reason})

    notes = annotate_queue(state["queue"], state["draft_client"],
                           on_fallback=on_fallback)
    return {"notes": notes}


def _signoff(state: PipelineState) -> dict:
    """Record human sign-off decisions (P4 stub). All-or-nothing: a rejected
    file ends the run with an error and nothing recorded."""
    decisions = state.get("decisions") or []
    if not decisions:
        return {"applied": []}
    try:
        applied = state["queue"].apply_decisions(decisions)
    except SignoffError as exc:
        return {"error": str(exc)}
    return {"applied": applied}


def _report(state: PipelineState) -> dict:
    """Batch metrics over everything that ran (P4)."""
    return {"report": build_report(state["dataset"], state["result"],
                                   state["queue"])}


# --- the fail-closed guard ----------------------------------------------------

def _fail_closed(node):
    """Wrap a node so ANY unexpected failure becomes an error state.

    The graph's contract is fail-closed end to end: intake and sign-off check
    for bad inputs explicitly, but this guard covers every node — a NaN
    tolerance, a poisoned fixture, or a bug in a pure-computation node becomes
    ``{"error": ...}`` and the run stops, never a traceback and never a partial
    report. Deliberately broad: this IS the firewall.
    """
    @functools.wraps(node)
    def guarded(state: PipelineState) -> dict:
        try:
            return node(state)
        except Exception as exc:
            return {"error": f"{node.__name__} failed: "
                             f"{type(exc).__name__}: {exc}"}
    return guarded


# --- routing ----------------------------------------------------------------

def _after_node(state: PipelineState) -> str:
    """One router for every conditional edge: an error state stops the run."""
    return "stop" if state.get("error") else "ok"


def _after_queue(state: PipelineState) -> str:
    if state.get("error"):
        return "stop"
    return "draft" if state.get("draft_client") is not None else "signoff"


def build_pipeline() -> Any:
    """Compile the state machine. Same graph for offline and live runs."""
    graph = StateGraph(PipelineState)
    graph.add_node("intake", _fail_closed(_intake))
    graph.add_node("match", _fail_closed(_match))
    graph.add_node("queue", _fail_closed(_build_queue))
    graph.add_node("draft", _fail_closed(_draft))
    graph.add_node("signoff", _fail_closed(_signoff))
    graph.add_node("report", _fail_closed(_report))

    graph.set_entry_point("intake")
    graph.add_conditional_edges("intake", _after_node,
                                {"ok": "match", "stop": END})
    graph.add_conditional_edges("match", _after_node,
                                {"ok": "queue", "stop": END})
    graph.add_conditional_edges("queue", _after_queue,
                                {"draft": "draft", "signoff": "signoff",
                                 "stop": END})
    graph.add_conditional_edges("draft", _after_node,
                                {"ok": "signoff", "stop": END})
    graph.add_conditional_edges("signoff", _after_node,
                                {"ok": "report", "stop": END})
    graph.add_edge("report", END)
    return graph.compile()


# --- LangFuse (fail-soft; the family's rules) --------------------------------

def langfuse_client() -> Any | None:
    """The client when LangFuse is configured AND reachable, else None.

    Never raises: an observability outage must not stop a reconciliation.
    Unconfigured keys are silent (no trace, no warning); a configured but
    unreachable instance warns once on stderr and runs untraced.
    """
    try:
        if not all(os.environ.get(name) for name in _LANGFUSE_KEY_ENVS):
            return None
        from langfuse import Langfuse

        client = Langfuse(
            base_url=os.environ.get("LANGFUSE_BASE_URL"),
            environment=os.environ.get("LANGFUSE_TRACING_ENVIRONMENT"),
            release=__version__,
        )
        client.auth_check()
        return client
    except Exception as exc:
        print(f"warning: LangFuse tracing disabled ({exc})", file=sys.stderr)
        return None


def _callback_handler(client: Any) -> Any:
    """Node spans for the graph run. Reads the same env config as the client."""
    from langfuse.langchain import CallbackHandler

    return CallbackHandler()


def _tracing_scope(run_id: str, fixtures: str, lane_b: str | None = None) -> Any:
    """Name the trace and tag it with the run id. No-op without the SDK."""
    try:
        from langfuse import propagate_attributes

        metadata: dict[str, Any] = {"version": __version__,
                                    "fixtures": fixtures}
        if lane_b is not None:
            # Omitted when absent: the SDK drops None attributes noisily on
            # every run, and noise on the success path is noise.
            metadata["lane_b"] = lane_b
        return propagate_attributes(
            session_id=run_id,
            trace_name=TRACE_NAME,
            tags=list(TRACE_TAGS),
            metadata=metadata,
        )
    except ImportError:
        return contextlib.nullcontext()


def _trace_event(client: Any | None, name: str, data: dict) -> None:
    """One telemetry event. Best-effort by contract: never raises."""
    if client is None:
        return
    try:
        client.create_event(name=name, input=data)
    except Exception:
        pass


# --- the entry point ---------------------------------------------------------

def run_pipeline(
    fixtures: str | Path,
    *,
    config: ReconcileConfig | None = None,
    draft_client: Any | None = None,
    decisions: list[dict] | None = None,
    lane_b: str | Path | None = None,
) -> PipelineState:
    """Run the whole machine. Returns the final state — check ``error`` first.

    On success the state carries ``dataset``, ``result``, ``queue``, ``notes``
    (when drafted), ``applied`` (when sign-off ran) and ``report``.

    With ``lane_b`` (a Lane B export directory), extracted records replace the
    fixture invoice source — the two-lane demo (document → record →
    reconciliation). The fixture dataset still supplies items, POs and GRs.
    """
    run_id = uuid.uuid4().hex
    client = langfuse_client()
    initial: PipelineState = {
        "fixtures": Path(fixtures),
        "lane_b": Path(lane_b) if lane_b is not None else None,
        "config": config or ReconcileConfig(),
        "draft_client": draft_client,
        "decisions": decisions or [],
        "langfuse": client,
        "run_id": run_id,
    }

    invoke_config: dict[str, Any] = {}
    if client is not None:
        invoke_config = {"callbacks": [_callback_handler(client)]}

    graph = build_pipeline()
    with _tracing_scope(run_id, str(initial["fixtures"]),
                        str(lane_b) if lane_b is not None else None):
        final: PipelineState = graph.invoke(initial, config=invoke_config)

    if client is not None:
        try:
            client.flush()
        except Exception:
            pass  # telemetry never breaks the pipeline
    return final