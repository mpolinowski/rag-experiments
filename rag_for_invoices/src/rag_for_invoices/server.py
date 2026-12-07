"""FastMCP server: the extraction-side capabilities (P4) and the retrieval
tools (P5) as one tool surface.

Twelve sync tools, JSON dict returns, documented args/returns. Tool
descriptions are plain body prose on purpose: fastmcp 4.x runs the docstring
through a Google-style parser and drops everything from ``Args:`` /
``Returns:`` onward — only text before the first section heading survives
into the agent-visible description.

    ``list_invoices()``
        Images waiting in the inbox.
        Returns ``{"inbox_dir": str, "count": int, "images": [name, ...]}``
        (sorted names; non-image files ignored — same rule as the inbox scan).

    ``extract_invoice(image_path)``
        Attempt #1 of a fresh preprocessing cycle for one invoice image.
        Returns a mid-cycle report when the cycle stays open —
        ``{"success": false, "finalized": false, "image", "cycle",
        "attempt", "outcome", "score", "config", "metrics", "json",
        "markdown", "hint"}`` — or the finalize report when the cycle
        closed — ``{"success", "finalized": true, "image", "cycle",
        "best": {...}, "json", "markdown", "storage", "winner_image"}``.

    ``process_inbox()``
        The unattended batch: every inbox image runs the best-of-4 loop and
        finalizes into ``outbox/<YYYY-MM-DD>/``. Returns the loop's report —
        ``{"inbox", "outbox", "processed", "errors",
        "results": [{...per image...}, ...]}`` — or ``{"error": str}``
        when the inbox dir is missing.

    ``bm25_search(query, k=5)``
        Keyword ranking over every ingested row's clean text.
        Returns ``{"query", "k", "cutoff", "hits": [{"row_id", "confidence",
        "above_cutoff"}, ...]}`` — confidence normalized to 0–1, flag against
        ``BM25_CONFIDENCE_CUTOFF``, ``row_id`` for ``get_ground_truth``.
        Empty ``hits`` = genuine no-match.

    ``vector_search(query, k=5)``
        Semantic fallback over the ingested markdown chunks.
        Returns ``{"query", "k", "hits": [{"invoice_id", "confidence",
        "above_cutoff": false, "text"}, ...]}`` — confidence from cosine
        distance, cutoff flag always false (the gate belongs to BM25; the
        agent judges).

    ``get_ground_truth(row_id)``
        The authoritative row a hit points at:
        ``{"row_id", "found", "data": <full row incl. tracking columns and
        clean_text> | null, "image_path" | null}``.

    ``query_invoices(invoice_date?, invoice_date_from?, invoice_date_to?,
    bill_from?, bill_to?, extraction_status?, limit=50)``
        Exact-filter list (AND of the given predicates, parameterized only —
        values never spliced into SQL).
        Returns ``{"count", "rows": [<full row dict>, ...]}``; zero rows is a
        normal no-match, not an error.

    ``query_gate_events(gate?, verdict?, who?, limit=50)``
        The guardrail decision audit trail (P4.3), newest first.
        Returns ``{"count", "events": [<gate_event row dict>, ...]}`` —
        ``who`` (session id / image path), ``gate`` (query / output /
        output-regex / ingestion), ``verdict`` (allowed / blocked / error),
        ``rail``, ``reason``, ``text_excerpt``, ``model``, ``created_at``.
        Zero events is a normal no-match, not an error.

    ``run_prompt_test()``
        A/B comparison of every prompt variant that exists in Langfuse
        (production, testing, staging) over the gold dataset, one pinned
        run per variant. Non-blocking: labels whose four prompts are not
        all present are reported as ``"N/A"\u200b"`` — never a hard abort.
        Dataset comes from the Langfuse dataset ``ab-gold-dataset`` when
        available, otherwise falls back to ``tests/ab_dataset.jsonl``.
        Returns a dict: ``{"experiment", "dataset_source", "production",
        "testing", "staging", "tested": [...], "summary"}`` — each variant
        key is either ``{"hits", "total", "errors", "results"}`` (ran) or
        ``{"status": "na", "missing_prompts": [...]}`` (not available).

The tools delegate straight to ``ingestion.loop`` — the same entry points the
CLI and tests drive — with inbox/outbox defaulting to the config-bound dirs.
Stores come from the loop's module-level factories (``loop._sqlite_store`` /
``loop._chroma_store``), so the conftest harness and offline OCR mocks apply
unchanged; each call builds its own ``AttemptStore`` and closes it in
``finally``. The factory stores are deliberately *not* closed here: they are
per-call temporaries, and the conftest harness monkeypatches those very
factories to return shared instances, so a tool-side ``close()`` would close
a store other code still needs.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from . import langfuse_integration
from . import observability
from . import skills  # single-source the injected-skill name (finding #2)
from .config import PACKAGE_DIR, load_config
from .ingestion import loop
from .ingestion.preprocessing.attempt_store import AttemptStore
from .prompts import prompt_names
from .storage import bm25_search as _bm25_rank
from .storage import normalize_score as _confidence

mcp = FastMCP("rag-for-invoices")

logger = logging.getLogger(__name__)


@mcp.tool
def list_invoices() -> dict:
    """List the invoice images waiting in the inbox (unprocessed).

    Takes no arguments.

    Returns a dict: ``{"inbox_dir": str, "count": int, "images": [name, ...]}``
    — the inbox directory, how many images are waiting, and their sorted
    file names (image extensions only; everything else is left alone by the
    inbox scan). An absent or empty inbox yields ``count = 0``.
    """
    cfg = load_config()
    inbox = Path(cfg.inbox_dir)
    if not inbox.is_dir():
        return {"inbox_dir": str(inbox), "count": 0, "images": []}
    images = sorted(
        p.name
        for p in inbox.iterdir()
        if p.is_file() and p.suffix.lower() in loop.IMAGE_EXTENSIONS
    )
    return {"inbox_dir": str(inbox), "count": len(images), "images": images}


@mcp.tool
def extract_invoice(image_path: str) -> dict:
    """Start a fresh preprocessing + extraction cycle for one invoice image.

    ``image_path`` is an absolute or relative path to the invoice image.

    This is attempt #1 of the best-of-4 policy: the image is preprocessed
    (baseline knobs), both extraction passes run on the enhanced copy, the
    result is scored, and the attempt is recorded. If the score already
    passes the success threshold the cycle finalizes — JSON/markdown outputs
    land beside the source image (which stays in place) and the
    ground-truth row is upserted; otherwise the cycle stays open and the
    report carries a hint for the retry knobs.

    Returns a dict that always starts with ``{"success": bool,
    "finalized": bool, ...}``.

    Mid-cycle (cycle still open) — the attempt report plus a retry hint:
    ``{"success": false, "finalized": false, "image", "cycle", "attempt",
    "outcome": "RETRYABLE" | "ERROR", "score": float, "config": {...},
    "metrics": {...}, "json": {...}, "markdown": {...}, "hint": str}``.

    Cycle closed — the finalize report (``success`` mirrors
    ``best.outcome == "SUCCESS"``):
    ``{"success": bool, "finalized": true, "image", "cycle",
    "best": {"attempt", "score", "outcome", "config"},
    "json": {"success", "status", "failed_fields"?, "output": <.json path>},
    "markdown": {"success", "status", "output_md": <.md path>,
    "output_html": <.html path>},
    "storage": {"row_id", "image", "disposition": "in-place", "chunks"},
    "winner_image": <promoted . path>}``.

    Bad input: ``{"success": false, "error": str}``.
    """
    store = AttemptStore()
    try:
        result = loop.extract_invoice_from_image(image_path, store)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        return {"success": False, "error": str(exc)}
    finally:
        store.close()

    if "attempt" in result:
        # Mid-cycle: the attempt's numbers + the hint that steers the retry.
        return {"success": False, "finalized": False, **result}
    # Cycle closed: the best attempt's outcome decides success.
    return {
        "success": result["best"]["outcome"] == loop.OUTCOME_SUCCESS,
        "finalized": True,
        **result,
    }


@mcp.tool
def process_inbox() -> dict:
    """Run the unattended inbox → outbox batch.

    Every image in the inbox gets one full best-of-4 attempt cycle with the
    deterministic knob schedule (attempts 2–4 stack on attempt 1), then
    finalizes into ``outbox/<YYYY-MM-DD>/``: ``<stem>_original.<ext>``
    (moved, never deleted), ``<stem>_processed.<ext>`` and
    ``<stem>_<timestamp>_invoice.md`` when a payload exists. Failures
    finalize too (``extraction_status`` = ERROR) — nothing is lost, and a
    crash inside one image's cycle is contained to that image (it stays in
    the inbox and lands in ``errors``; the batch keeps going).

    Takes no arguments — inbox and outbox are the config-bound project directories.

    Returns the batch report — ``{"inbox", "outbox", "processed": int,
    "errors": [{"image", "error"}], "results": [{"image", "cycle", "best_score",
    "best": {"attempt", "score", "outcome", "config"}, "disposition",
    "extraction_status", "original_path", "processed_path",
    "markdown_path", "row_id", "chunks"}, ...]}`` with results in
    sorted inbox order. Missing inbox dir: ``{"error": str}``.
    """
    cfg = load_config()
    store = AttemptStore()
    try:
        report = loop.process_inbox(cfg.inbox_dir, cfg.outbox_dir, store)
    except FileNotFoundError as exc:
        return {"error": str(exc)}
    finally:
        store.close()
    return report


@mcp.tool
def reprocess(image: str) -> dict:
    """Re-run one image through a full extraction cycle (P3.7).

    The image can be anywhere the batch left it: still in the inbox after an
    ``ERRORED`` cycle, in ``<outbox>/quarantine/`` after a ``MANUAL_REVIEW``,
    or a day-dir original. A cycle a crashed run left open is settled first
    (its attempts stay in the history), then one full best-of-4 cycle runs
    into ``outbox/<YYYY-MM-DD>/`` — same schedule, same finalize, same job
    states as the batch.

    Returns the per-image report (``cycle``, ``best``/``best_score``,
    ``extraction_status``, paths, ``row_id``, ``chunks``; plus
    ``quarantine`` when it still needs a human). Missing image or a
    settleable-state problem: ``{"error": str}`` — the tool never raises."""
    store = AttemptStore()
    try:
        return loop.reprocess(image, store)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        return {"error": str(exc)}
    finally:
        store.close()


@mcp.tool
def quarantine_list() -> dict:
    """The operator's review queue (P3.7): what a human still has to look at.

    Every job row in a terminal state — ``MANUAL_REVIEW`` with its review
    note (``detail``), ``ERRORED`` with its crash text, newest first — plus
    the contents of ``<outbox>/quarantine/``. Read-only; the quarantine dir
    is included in the answer as ``quarantine_dir`` so the operator can
    open the originals directly."""
    store = AttemptStore()
    try:
        return loop.quarantine_list(store)
    except Exception as exc:  # noqa: BLE001 — the tool's failure is a string, never an escape
        return {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        store.close()


# --- retrieval (P5) ----------------------------------------------------------
#
# Read-only tools. Their contract is deliberately narrow: they rank rows and
# point at the ground-truth row — they never compose a final answer. The
# answer, and the fallback decision ("bm25 below cutoff, so try vector"), is
# the agent's job (P6). Stores come from the loop's factories so the conftest
# harness and offline mocks apply exactly like for the extraction tools.


def _at_least_one(value: object, default: int) -> int:
    """``k``/``limit`` guards: a hostile ``0`` or ``"nonsense"`` still returns
    *some* usable value instead of an empty or crashed call."""
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return default


def _vector_confidence(cosine_distance: float) -> float:
    """Cosine distance (0 = identical, 2 = opposite) onto ``[0, 1]``.

    Linear map ``1 - d / 2``: d=0 → 1.0, orthogonal (d=1) → 0.5, opposite
    (d=2) → 0.0, clamped — it mirrors how a reader feels about a match, and
    needs no tuning constant. Vector hits carry ``above_cutoff: False``
    by design: the cutoff exists for BM25 only; the agent decides whether a
    vector hit is good enough."""
    d = float(cosine_distance)
    return max(0.0, 1.0 - d / 2.0)


@mcp.tool
def bm25_search(query: str, k: int = 8) -> dict:
    """Rank all ingested invoices by BM25 keyword similarity to a question.

    ``query`` is a natural-language question or a set of keywords (vendor
    name, invoice number, amounts, dates — whatever distinguishes one
    invoice). ``k`` caps the number of hits (default 8).

    Every hit carries the SQLite ``row_id`` (use ``get_ground_truth`` with
    it), a ``confidence`` normalized to 0–1, and ``above_cutoff`` — whether
    that confidence meets the configured ``BM25_CONFIDENCE_CUTOFF`` (echoed
    as ``cutoff`` in the response).

    Returns ``{"query": str, "k": int, "cutoff": float, "hits":
    [{"row_id": int, "confidence": float, "above_cutoff": bool}, ...]}``
    best-first. An empty ``hits`` list means nothing shared enough tokens —
    a real "no match" answer, not an error.
    """
    cutoff = load_config().bm25_confidence_cutoff
    k = _at_least_one(k, 8)
    raw = _bm25_rank(loop._sqlite_store().all_rows(), query, k=k)
    hits = [
        {
            "row_id": int(hit["row_id"]),
            "confidence": round(_confidence(hit["score"]), 4),
            "above_cutoff": _confidence(hit["score"]) >= cutoff,
        }
        for hit in raw
    ]
    # P2-4: a zero-hit search or an all-under-cutoff search means the agent
    # will answer from "no matches" — the retrieval circuit is open. Record
    # it so the fallback alert covers retrieval, not just prompts and rails.
    if not hits or all(not h["above_cutoff"] for h in hits):
        langfuse_integration.fallback_event(
            "bm25_circuit_open",
            name="bm25_search",
            query=query,
            k=k,
            cutoff=cutoff,
            reason="zero_hits" if not hits else "under_cutoff",
            hit_count=len(hits),
        )
    # P2-5: one telemetry line per served search — the top-1 confidence the
    # agent will act on. The PSI drift check feeds on these; empty searches
    # stay covered by the circuit-open line above, so only hit-bearing
    # responses emit here.
    if hits:
        confs = [h["confidence"] for h in hits]
        ctx = observability.get_search_context() or {}
        observability.record_event(
            "retrieval_confidence",
            source="bm25",
            top1_confidence=hits[0]["confidence"],
            hit_count=len(hits),
            avg_confidence=round(sum(confs) / len(confs), 4),
            min_confidence=min(confs),
            above_cutoff_count=sum(1 for h in hits if h["above_cutoff"]),
            qid=ctx.get("qid"),
            variant=ctx.get("variant"),
        )
    return {"query": query, "k": k, "cutoff": cutoff, "hits": hits}


@mcp.tool
def vector_search(query: str, k: int = 8) -> dict:
    """Semantic (embedding) search over the ingested invoices' markdown.

    The fallback when BM25 underperforms: matches on meaning, not just
    shared tokens, so paraphrases and near-miss spellings can still hit.
    ``query`` is a natural-language question; ``k`` caps the hits (default 8).

    Each hit carries the SQLite row id under ``invoice_id`` (same id space
    as ``bm25_search``, for ``get_ground_truth``), the matched chunk ``text``,
    and a ``confidence`` normalized to 0–1 from the cosine distance
    (higher = closer). ``above_cutoff`` is always ``false`` here — the cutoff
    gate belongs to BM25; treat these results as "plausible, verify against
    ground truth".

    Returns ``{"query": str, "k": int, "hits": [{"invoice_id": int,
    "confidence": float, "above_cutoff": bool, "text": str}, ...]}``.
    An empty ``hits`` list means nothing was ingested (or nothing matched).
    """
    k = _at_least_one(k, 8)
    raw = loop._chroma_store().search(query, k=k)
    hits = [
        {
            "invoice_id": int(hit["invoice_id"]),
            "confidence": round(_vector_confidence(hit["score"]), 4),
            "above_cutoff": False,
            "text": hit["text"],
        }
        for hit in raw
    ]
    # P2-5: same sample as bm25_search, different seam — the PSI check bins
    # both sources together, distinguished by the ``source`` field.
    if hits:
        confs = [h["confidence"] for h in hits]
        ctx = observability.get_search_context() or {}
        observability.record_event(
            "retrieval_confidence",
            source="vector_search",
            top1_confidence=hits[0]["confidence"],
            hit_count=len(hits),
            avg_confidence=round(sum(confs) / len(confs), 4),
            min_confidence=min(confs),
            above_cutoff_count=0,  # by design: the cutoff gate belongs to BM25
            qid=ctx.get("qid"),
            variant=ctx.get("variant"),
        )
    return {"query": query, "k": k, "hits": hits}


@mcp.tool
def get_ground_truth(row_id: int) -> dict:
    """Fetch one invoice row — the authoritative record a search hit points at.

    ``row_id`` is the integer id ``bm25_search`` / ``vector_search`` hits
    carry (``row_id`` there, ``invoice_id`` here).

    Returns ``{"row_id": int, "found": true, "data": <full row>,
    "image_path": str | null}`` where ``data`` holds every stored field:
    the extracted invoice (``invoice_number``, ``invoice_date``,
    ``bill_from``, ``bill_to``, ``total``, ...), ``created_at`` /
    ``updated_at``, the tracking columns (``extraction_status``,
    ``ocr_retries``, ``best_score``, ``markdown_path``, ``original_path``,
    ``processed_path``) and ``clean_text``. Quote what is in ``data`` —
    including fields holding the string ``"ERROR"`` verbatim — and never
    invent a value that is not there. Unknown id:
    ``{"row_id": ..., "found": false, "data": null, "image_path": null}``.
    """
    try:
        rid = int(row_id)
    except (TypeError, ValueError):
        return {"row_id": row_id, "found": False, "data": None, "image_path": None}
    row = loop._sqlite_store().get(rid)
    if row is None:
        return {"row_id": rid, "found": False, "data": None, "image_path": None}
    return {
        "row_id": rid,
        "found": True,
        "data": row,
        "image_path": row.get("image_path"),
    }


@mcp.tool
def query_invoices(
    invoice_date: str | None = None,
    invoice_date_from: str | None = None,
    invoice_date_to: str | None = None,
    due_date: str | None = None,
    due_date_from: str | None = None,
    due_date_to: str | None = None,
    bill_from: str | None = None,
    bill_to: str | None = None,
    extraction_status: str | None = None,
    limit: int = 50,
) -> dict:
    """Exact-filter lookup over stored invoices — the "list invoices where …"
    path, and the one to try *first* for date, party or status questions.

    All parameters are optional and combine with AND; pass only what the
    question actually constrains. ``invoice_date`` is an exact ISO date
    (``YYYY-MM-DD``); ``invoice_date_from`` / ``invoice_date_to`` bound an
    inclusive range. ``due_date`` is an exact ISO date for the payment
    due date; ``due_date_from`` / ``due_date_to`` bound an inclusive range.
    ``bill_from`` / ``bill_to`` are case-insensitive
    substring matches anywhere in that party's name, address, phone, email
    or contact (so a fragment of a vendor name works).
    ``extraction_status`` is an exact match — ``"ERROR"`` finds the
    rows whose extraction failed, ``"SUCCESS"`` the clean ones. ``limit``
    caps the rows returned (default 50).

    Returns ``{"count": int, "rows": [<full row dict>, ...]}`` in storage
    order — each row is a ``get_ground_truth`` ``data`` object. ``count`` 0
    is a normal "no such invoice" answer, not an error — fall back to
    ``bm25_search`` / ``vector_search`` before answering "not found".
    """
    try:
        rows = loop._sqlite_store().query(
            invoice_date=invoice_date,
            date_from=invoice_date_from,
            date_to=invoice_date_to,
            due_date=due_date,
            due_date_from=due_date_from,
            due_date_to=due_date_to,
            bill_from=bill_from,
            bill_to=bill_to,
            extraction_status=extraction_status,
            limit=_at_least_one(limit, 50),
        )
    except ValueError as exc:
        return {"count": 0, "rows": [], "error": str(exc)}
    return {"count": len(rows), "rows": rows}


@mcp.tool
def query_gate_events(
    gate: str | None = None,
    verdict: str | None = None,
    who: str | None = None,
    limit: int = 50,
) -> dict:
    """The guardrail decision audit trail (P4.3) — who was gated, at which
    gate, with which verdict, newest first.

    Every gate verdict lands here from the call site: the chat/query gate,
    the chat/output gate, the streaming regex backstop, and the ingestion
    gate on both finalize seams. ``gate`` names the decision point —
    ``"query"``, ``"output"``, ``"output-regex"`` or ``"ingestion"``;
    ``verdict`` the gate's own vocabulary — ``"allowed"``, ``"blocked"`` or
    ``"error"`` (the regex backstop records ``"blocked"`` with
    ``rail="regex"`` and the matched pattern as ``reason``); ``who`` the
    caller's identity — a chat session id (or ``"anonymous"``) on the chat
    seams, the image path on the ingestion seams.

    All parameters are optional and combine with AND; pass only what the
    question actually constrains. ``gate``, ``verdict`` and ``who`` are
    exact matches. ``limit`` caps the events returned (default 50).

    Returns ``{"count": int, "events": [<gate_event row dict>, ...]}``
    newest first — each event carries ``who``, ``gate``, ``verdict``,
    ``rail``, ``reason``, ``text_excerpt`` (the gated text), ``model`` (the
    model under review, or ``"regex"``) and ``created_at`` (UTC). ``count``
    0 is a normal "no such event" answer, not an error.
    """
    rows = loop._sqlite_store().query_gate_events(
        gate=gate,
        verdict=verdict,
        who=who,
        limit=_at_least_one(limit, 50),
    )
    return {"count": len(rows), "events": rows}


# ── A/B prompt test ───────────────────────────────────────────────────

#: evaluate.py lives at the project root (a POC outside the package).
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_AB_TEST_EXPERIMENT = "ab-test"
_DATASET_LANGFUSE_NAME = "ab-gold-dataset"
#: The R3 gold arm pair: skill text is the ONLY thing that differs.
_AB_SKILL_ARMS = ("production", "staging")
#: R3 injects exactly ONE skill into the system prompt (the retrieval
#: path is what is being scored). Spec §5 per-arm gate: the production
#: arm always runs (skills degrade per name to the local fallback); the
#: staging arm runs IFF a staging version exists for EVERY INJECTED skill —
#: only the retrieved skill is embedded in the system prompt, so a
#: non-injected skill missing its staging version cannot confound the A/B.
#: The injected name lives in ONE place (skills.injection_skill_names) so the
#: R3 marker, agent.build_agent, and the tests all agree (findings #2/#6).
_AB_INJECTED_SKILL = skills.injection_skill_names()[0]
_EVALUATE_MODULE: Any | None = None


def _evaluate_module() -> Any:
    """The ``evaluate.py`` harness loaded from the project root, once.

    ``evaluate.py`` is a runnable script, not importable library surface,
    so it is loaded by file path. It keeps no state (no clients, no
    stores — ``run_variant`` imports the agent lazily per call), so one
    module instance serves every call. Tests monkeypatch this seam.
    """
    global _EVALUATE_MODULE
    if _EVALUATE_MODULE is None:
        spec = importlib.util.spec_from_file_location(
            "rag_for_invoices_evaluate", PROJECT_ROOT / "evaluate.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _EVALUATE_MODULE = module
    return _EVALUATE_MODULE


def _load_gold_dataset() -> tuple[list[dict[str, Any]], str]:
    """Load the gold dataset: Langfuse first, local JSONL fallback.

    Returns ``(rows, source)`` where ``source`` identifies which store
    served the rows (used in the response for transparency).

    P2-6: ``GOLD_MAX_ITEMS`` is a hard stop on BOTH branches — rows beyond
    it are not run at all, and the source string says so, so the response's
    ``dataset_source`` is an honest account of what actually executed.
    """
    from . import langfuse_integration
    from .config import load_config

    max_items = load_config().gold_max_items
    note = "" if not max_items else f" (capped to {max_items} by GOLD_MAX_ITEMS)"

    rows = langfuse_integration.get_dataset_items(_DATASET_LANGFUSE_NAME)
    if rows is not None:
        if max_items and len(rows) > max_items:
            rows = rows[:max_items]
        return rows, f"langfuse:{_DATASET_LANGFUSE_NAME}{note}"

    evaluate = _evaluate_module()
    rows = evaluate.load_dataset(evaluate.DEFAULT_DATASET)
    if max_items and len(rows) > max_items:
        rows = rows[:max_items]
    return rows, f"local:{evaluate.DEFAULT_DATASET}{note}"


# ── P4.4: A/B verdict log ─────────────────────────────────────────────────
# One line per verdict — a completed run, an abort, the "no change" report
# alike — appended to AB_LOG.md. Per the P4.4 spec deviation (operator
# decision) this local log is the ONLY verdict writeback: Langfuse receives
# no A/B verdict event. Gate refusals are NOT logged: a refusal is not a
# verdict.


def _ab_log_path() -> Path:
    """``$RAG_AB_LOG`` when set, else ``<package>/logs/AB_LOG.md``.

    Resolved at call time (never at import), mirroring
    ``observability.default_event_path`` — tests and the operator can
    redirect the log without patching module state."""
    raw = os.environ.get("RAG_AB_LOG", "").strip()
    if raw:
        return Path(raw)
    return PACKAGE_DIR / "logs" / "AB_LOG.md"


# One lock keeps in-process verdict lines whole (tool calls may land on
# different worker threads); across processes the write is a single short
# line in append mode, the same argument as observability._write_lock.
_ab_write_lock = threading.Lock()

_AB_LOG_HEADER = (
    "# AB_LOG — one line per run_prompt_test verdict (R1/R2 or R3 run).\n"
    "# Append-only audit trail of prompt decisions; see RUNBOOK.md → A/B.\n"
)


def _log_ab_verdict(run_kind: str, response: dict[str, Any]) -> None:
    """Append one line to AB_LOG.md for an A/B verdict.

    Fail-soft, exactly like ``observability.record_event``: a broken log
    path must never change the verdict or escape as a tool error — the
    MCP contract here is "the failure result is a clear value, never an
    exception", and a log hiccup is not a verdict either way."""
    detail = response.get("reason") or response.get("summary") or "<no detail>"
    outcome = response.get("status", "complete")
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"- {ts} — {run_kind} / {outcome}: {detail}\n"
    try:
        path = _ab_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        fresh = not path.exists()
        with _ab_write_lock:
            with path.open("a", encoding="utf-8") as fh:
                if fresh:
                    fh.write(_AB_LOG_HEADER)
                fh.write(line)
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("AB_LOG append failed (%s): %s", run_kind, exc)


def _run_skill_gold_ab(prompt_names: list[str]) -> dict[str, Any]:
    """The R3 gold A/B: same pinned prompt on both arms, skills differ.

    Per-arm gate (spec §5): the ``production`` arm **always runs** — a
    skill without a ``production`` version, or a Langfuse outage, degrades
    that skill to its local ``skills/`` fallback. A valid config, not an
    error. The ``staging`` arm runs only when *every INJECTED* skill (the
    single retrieved skill, from ``skills.injection_skill_names()``) carries a
    ``staging`` version — a non-injected skill missing staging cannot
    confound the A/B. Otherwise it is reported as
    ``{"status": "na", "missing_skills": [...], "prompt": <pin>}`` and
    production still runs.

    The one remaining zero-run shape is the prompt-pin failure: no label
    with ALL prompts present → ``{"status": "aborted", "reason"}`` (a
    per-name-degraded pin would make the arms differ in what R3 is not
    measuring).
    """
    from . import langfuse_integration
    from . import skills as skills_mod

    # ── 1) Pin the prompt: first label with ALL prompts present. ──
    # Unlike R1/R2, "production" here is not a free-ride fallback: a pin
    # that had to degrade a name per prompt would make the two arms
    # differ in things R3 is not measuring. Offline (Langfuse off) this
    # rejects — R3 is a live-Langfuse harness, like the skill gate below.
    pin: str | None = None
    missing_by_label: dict[str, list[str]] = {}
    for label in ("production", "testing", "staging"):
        missing = [
            n for n in prompt_names
            if not langfuse_integration.prompt_exists(n, label)
        ]
        if missing:
            missing_by_label[label] = missing
        else:
            pin = label
            break
    if pin is None:
        detail = "; ".join(
            f"{label}: missing {', '.join(missing)}"
            for label, missing in missing_by_label.items()
        )
        response = {
            "experiment": _AB_TEST_EXPERIMENT,
            "status": "aborted",
            "reason": f"no fully-present prompt label to pin — {detail}",
        }
        _log_ab_verdict("R3", response)
        return response

    # ── 2) Per-arm skill gates (spec §5). ──
    # Production always runs: a skill without a ``production`` version
    # (or a Langfuse outage) degrades per name to the local ``skills/``
    # fallback — a valid config, not an error. Staging runs only when the
    # INJECTED skill carries a ``staging`` version: it is the only skill text
    # that actually reaches the prompt, so its staging state — not that of a
    # non-injected skill — is what can confound a skills A/B. A half-staging
    # injected skill still means one arm serves production text on it and the
    # other staging, which is exactly the confounded case we refuse to score.
    # Staying out is a report, not an abort.
    missing_staging_skills = [
        name for name in skills_mod.injection_skill_names()
        if not langfuse_integration.skill_exists(name, "staging")
    ]
    arms_to_run = ["production"]
    if not missing_staging_skills:
        arms_to_run.append("staging")

    # ── 3) Dataset (Langfuse first, local fallback). ──
    try:
        rows, dataset_source = _load_gold_dataset()
    except Exception as exc:  # noqa: BLE001 — report, never escape
        response = {
            "experiment": _AB_TEST_EXPERIMENT,
            "status": "aborted",
            "reason": f"dataset: {type(exc).__name__}: {exc}",
        }
        _log_ab_verdict("R3", response)
        return response

    # ── 4) Arms: identical prompt pin & rows, skill text is the variable.
    evaluate = _evaluate_module()
    response: dict[str, Any] = {
        "experiment": _AB_TEST_EXPERIMENT,
        "dataset_source": dataset_source,
        "prompt": pin,
    }
    if missing_staging_skills:
        response["staging"] = {
            "status": "na",
            "missing_skills": missing_staging_skills,
            "prompt": pin,
        }
    for arm in arms_to_run:
        try:
            res, errs = evaluate.run_variant(
                pin,
                rows,
                None,
                experiment=f"{_AB_TEST_EXPERIMENT}-{arm}",
                skills_label=arm,
            )
            response[arm] = {
                "hits": sum(1 for r in res if r["matched"]),
                "total": len(res),
                "errors": list(errs),
                "results": res,
                # Causality marker: the exact skill text this arm's chat
                # path ran with — the response itself proves what text each
                # arm scored under. It may equal the production arm's text
                # only if the staged version is a zero-delta copy; with the
                # staging arm N/A (gate above), a production value equal to
                # the local fallback is simply the degraded-but-valid config.
                "served_skills": {
                    _AB_INJECTED_SKILL: langfuse_integration.skill_text(
                        _AB_INJECTED_SKILL,
                        label=arm,
                        fallback_text=skills_mod.local_skill_text(_AB_INJECTED_SKILL),
                    )
                },
            }
        except Exception as exc:  # noqa: BLE001 — report, never escape
            response[arm] = {
                "status": "error",
                "reason": f"{type(exc).__name__}: {exc}",
            }

    tested = [
        arm for arm in _AB_SKILL_ARMS if "status" not in response.get(arm, {})
    ]
    response["tested"] = tested
    if len(tested) == len(_AB_SKILL_ARMS):
        response["summary"] = (
            f"R3 skills A/B: tested {', '.join(tested)} under pinned prompt "
            f"{pin!r}; compare served_skills for the causal delta."
        )
    else:
        parts = []
        for arm in _AB_SKILL_ARMS:
            if arm in tested:
                continue
            entry = response.get(arm, {})
            if entry.get("status") == "na" and "missing_skills" in entry:
                parts.append(
                    f"{arm} N/A (staging missing for: "
                    f"{', '.join(entry['missing_skills'])})"
                )
            elif "reason" in entry:
                parts.append(f"{arm}: {entry['reason']}")
        response["summary"] = f"R3 skills A/B: {', '.join(parts)}"
    _log_ab_verdict("R3", response)
    return response


@mcp.tool
def run_prompt_test(skills: bool = False) -> dict[str, Any]:
    """Run the gold dataset against every variant that exists in Langfuse.

    Operator gate (P4.4): ``AB_TEST_OPERATOR`` must be on for this
    process, otherwise the tool refuses with the abort shape below —
    BEFORE any dataset load, prompt lookup, or log write. A refusal is
    not a verdict: zero runs, and no AB_LOG.md line.

    ``skills=False`` (default) — the classic R1/R2 prompt A/B: always
    runs "production" (degrades to the hardcoded fallbacks if Langfuse
    is off). Also runs "testing" and "staging" when all four prompts
    carry those labels; otherwise that variant is reported as ``"N/A"``
    with the list of missing prompts — never a hard abort, so the
    caller always gets a usable response.

    ``skills=True`` — the R3 gold A/B, treating skills like prompts:
    production vs staging are the two arms and the ONLY thing that may
    differ is the skill text served to the chat path. The prompt label
    is pinned (first label with all four prompts present) and identical
    for both arms. Per-arm skill gates (spec §5): production **always**
    runs — skills degrade per name to their local ``skills/`` fallback,
    which is a valid config, not an error. Staging runs only when the
    injected skill carries a ``staging`` version (it is the only skill text
    that reaches the prompt, so its — not any other skill's — staging state
    is what gates the arm); otherwise that arm is reported N/A while
    production still runs::

        {"status": "na", "missing_skills": [...], "prompt": "<pin>"}

    Each arm that ran carries ``served_skills`` — the exact skill text
    that arm's system prompt was built with, so the response itself is
    the causality marker: what text each arm scored under.

    Dataset source (both modes): the Langfuse dataset
    ``ab-gold-dataset`` when it exists and has items, otherwise the
    local ``tests/ab_dataset.jsonl`` fallback.

    Returns a dict with keys:
      - ``experiment``: ``"ab-test"``
      - ``dataset_source``: which store served the gold rows
      - ``production`` / ``testing`` / ``staging``: either
        ``{"hits", "total", "errors", "results"}`` (ran; R3 arms also
        carry ``served_skills``) or
        ``{"status": "na", "missing_prompts": [...]}`` (R1/R2) /
        ``{"status": "na", "missing_skills": [...], "prompt": <pin>}``
        (R3, staging arm not gated in)
      - ``tested``: list of labels that actually ran
      - ``summary``: one-line human-readable recap
    """
    from . import langfuse_integration
    from .prompts import prompt_names

    # P4.4 operator gate: an A/B experiment is a deliberate act, not a
    # convenience. Until AB_TEST_OPERATOR is on, refuse BEFORE any
    # dataset load, prompt lookup, or log write — zero runs, zero
    # verdicts, no AB_LOG entry. One gate here covers R1/R2 and the
    # R3 skills branch alike.
    if not load_config().ab_test_operator:
        return {
            "experiment": _AB_TEST_EXPERIMENT,
            "status": "aborted",
            "reason": (
                "A/B testing is disabled: AB_TEST_OPERATOR is not on for "
                "this process. Enable it (see RUNBOOK.md → A/B) to run "
                "experiments from this box."
            ),
        }

    if skills:
        return _run_skill_gold_ab(prompt_names())

    # Load the dataset (Langfuse first, local fallback).
    try:
        rows, dataset_source = _load_gold_dataset()
    except Exception as exc:  # noqa: BLE001 — report the failure, never escape it
        response = {
            "experiment": _AB_TEST_EXPERIMENT,
            "status": "aborted",
            "reason": f"dataset: {type(exc).__name__}: {exc}",
        }
        _log_ab_verdict("R1/R2", response)
        return response

    # Determine which variants to run. Production always runs (the prompt
    # resolver degrades to the hardcoded fallback when Langfuse is off or
    # the label is absent, which is a valid production configuration).
    # Testing and staging must have ALL four prompts present under their
    # label, or the run would silently fall back to production per name
    # and the score would be meaningless.
    names = prompt_names()
    to_run: set[str] = {"production"}
    not_tested: dict[str, list[str]] = {}

    for label in ("testing", "staging"):
        missing = [
            n for n in names
            if not langfuse_integration.prompt_exists(n, label)
        ]
        if missing:
            not_tested[label] = missing
        else:
            to_run.add(label)

    # Run each enabled variant.
    evaluate = _evaluate_module()
    results: dict[str, dict[str, Any]] = {}
    for label in ("production", "testing", "staging"):
        if label not in to_run:
            continue
        try:
            res, errs = evaluate.run_variant(
                label, rows, None, experiment=_AB_TEST_EXPERIMENT
            )
            results[label] = {
                "hits": sum(1 for r in res if r["matched"]),
                "total": len(res),
                "errors": list(errs),
                "results": res,
            }
        except Exception as exc:  # noqa: BLE001 — report the failure, never escape it
            results[label] = {
                "status": "error",
                "reason": f"{type(exc).__name__}: {exc}",
            }

    # Build the response: all three keys always present.
    response: dict[str, Any] = {
        "experiment": _AB_TEST_EXPERIMENT,
        "dataset_source": dataset_source,
    }
    for label in ("production", "testing", "staging"):
        if label in results:
            response[label] = results[label]
        elif label in not_tested:
            response[label] = {
                "status": "na",
                "missing_prompts": not_tested[label],
            }
        else:
            response[label] = {"status": "na", "reason": "not run"}

    tested = [l for l in ("production", "testing", "staging") if l in results]
    response["tested"] = tested

    if not_tested:
        parts = [f"{l} (missing: {', '.join(not_tested[l])})" for l in not_tested]
        response["summary"] = (
            f"Tested: {', '.join(tested)}. Not tested: {'; '.join(parts)}."
        )
    else:
        response["summary"] = f"All 3 variants tested: {', '.join(tested)}."

    _log_ab_verdict("R1/R2", response)
    return response


@mcp.tool
def get_skill(name: str) -> dict[str, Any]:
    """Read back the LOCAL skill text for one named skill.

    Read-only access to the local ``skills/`` store — the same source
    ``build_agent``'s chat path degrades to when Langfuse carries no version
    under the current label, so this is what the system prompt's injected
    skill looks like today. ``{"name", "text"}`` for a registered skill;
    ``{"name", "error"}`` for an unknown name (so "no such skill" stays
    distinguishable from empty text). Never mutates state, never raises to
    the caller.
    """
    try:
        text = skills.get_skill(name)
    except KeyError:
        return {
            "name": name,
            "error": f"unknown skill: {name!r} "
                     f"(registered: {', '.join(skills.skill_names())})",
        }
    return {"name": name, "text": text}
