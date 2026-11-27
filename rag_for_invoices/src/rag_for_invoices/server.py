"""P4 — FastMCP server: the extraction-side capabilities as tools.

Three sync tools, JSON dict returns, documented args/returns. Tool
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

The tools delegate straight to ``ingestion.loop`` — the same entry points the
CLI and tests drive — with inbox/outbox defaulting to the config-bound dirs.
Stores come from the loop's module-level factories (``loop._sqlite_store`` /
``loop._chroma_store``), so the conftest harness and offline OCR mocks apply
unchanged; each call builds its own ``AttemptStore`` and closes it in
``finally`` (POC convention: no store outlives a tool call).
"""

from __future__ import annotations

from pathlib import Path

from fastmcp import FastMCP

from .config import load_config
from .ingestion import loop
from .ingestion.preprocessing.attempt_store import AttemptStore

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
