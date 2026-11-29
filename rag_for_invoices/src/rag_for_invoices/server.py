"""FastMCP server: the extraction-side capabilities (P4) and the retrieval
tools (P5) as one tool surface.

Eight sync tools, JSON dict returns, documented args/returns. Tool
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
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from . import langfuse_integration
from .config import load_config
from .ingestion import loop
from .ingestion.preprocessing.attempt_store import AttemptStore
from .prompts import prompt_names
from .storage import bm25_search as _bm25_rank
from .storage import normalize_score as _confidence

mcp = FastMCP("rag-for-invoices")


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


# ── A/B prompt test ───────────────────────────────────────────────────

#: evaluate.py lives at the project root (a POC outside the package).
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_AB_TEST_EXPERIMENT = "ab-test"
_DATASET_LANGFUSE_NAME = "ab-gold-dataset"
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
    """
    from . import langfuse_integration

    rows = langfuse_integration.get_dataset_items(_DATASET_LANGFUSE_NAME)
    if rows is not None:
        return rows, f"langfuse:{_DATASET_LANGFUSE_NAME}"

    evaluate = _evaluate_module()
    rows = evaluate.load_dataset(evaluate.DEFAULT_DATASET)
    return rows, f"local:{evaluate.DEFAULT_DATASET}"


@mcp.tool
def run_prompt_test() -> dict[str, Any]:
    """Run the gold dataset against every prompt variant that exists in Langfuse.

    Always runs "production" (degrades to the hardcoded fallbacks if
    Langfuse is off). Also runs "testing" and "staging" when all four
    prompts carry those labels; otherwise that variant is reported as
    ``"N/A"`` with the list of missing prompts — never a hard abort, so
    the caller always gets a usable response.

    Dataset source: the Langfuse dataset ``ab-gold-dataset`` when it
    exists and has items, otherwise the local ``tests/ab_dataset.jsonl``
    fallback.

    Returns a dict with keys:
      - ``experiment``: ``"ab-test"``
      - ``dataset_source``: which store served the gold rows
      - ``production`` / ``testing`` / ``staging``: either
        ``{"hits", "total", "errors", "results"}`` (ran) or
        ``{"status": "na", "missing_prompts": [...]}`` (not available)
      - ``tested``: list of labels that actually ran
      - ``summary``: one-line human-readable recap
    """
    from . import langfuse_integration
    from .prompts import prompt_names

    # Load the dataset (Langfuse first, local fallback).
    try:
        rows, dataset_source = _load_gold_dataset()
    except Exception as exc:  # noqa: BLE001 — report the failure, never escape it
        return {
            "experiment": _AB_TEST_EXPERIMENT,
            "status": "aborted",
            "reason": f"dataset: {type(exc).__name__}: {exc}",
        }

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

    return response
