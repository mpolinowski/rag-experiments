"""Command-line entry point: ``erp-p2p-reconcile``.

Read-only by construction — this process loads fixtures, reconciles through the
LangGraph state machine, and prints a report. It never writes back to any
system; the final line says so out loud.

The CLI is a thin shell over ``graph.run_pipeline``: the same state machine the
offline suite exercises, with the draft client injected at the seam. Sign-off
decisions arrive as a JSON sheet (``--signoff``) and are validated all-or-nothing
before a single one is recorded.
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from dotenv import load_dotenv

from . import __version__
from .config import ReconcileConfig, load_model_config
from .draft import openai_compatible_client
from .graph import run_pipeline
from .queue import render_review
from .report import render_report

# Repo root: src/erp_p2p_reconciliation_agent/cli.py -> two levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="erp-p2p-reconcile",
        description="Read-only three-way match (PO x goods receipt x invoice) "
                    "over a fixture dataset.",
    )
    parser.add_argument("fixtures_pos", nargs="?", default=None,
                        metavar="FIXTURES",
                        help="fixtures directory (default: fixtures/demo)")
    parser.add_argument("--fixtures", dest="fixtures", default=None,
                        metavar="DIR",
                        help="fixtures directory (same as the positional form)")
    parser.add_argument("--lane-b", metavar="DIR", default=None,
                        help="Lane B export directory (rag_for_invoices_pg "
                             "extraction JSON): replaces the fixture invoice "
                             "source — the two-lane demo (document -> record "
                             "-> reconciliation)")
    parser.add_argument("--json", action="store_true",
                        help="emit a JSON report to stdout instead of text")
    parser.add_argument("--qty-tolerance", type=int, default=0, metavar="N",
                        help="allowed quantity deviation in base units (default: 0 = exact)")
    parser.add_argument("--price-tolerance", type=_decimal, default=Decimal("0.005"),
                        metavar="R", help="allowed relative price deviation, e.g. 0.005 = 0.5%% "
                                          "(default: 0.005)")
    parser.add_argument("--review", action="store_true",
                        help="render the exception queue: three source records "
                             "side by side per hold")
    parser.add_argument("--queue-file", metavar="PATH", default=None,
                        help="persist the exception queue (entries + decisions) "
                             "to a JSON file")
    parser.add_argument("--draft", action="store_true",
                        help="draft grounded reviewer notes for the queue with "
                             "the local model endpoint (schema-checked, grounded; "
                             "falls back to deterministic templates, logged)")
    parser.add_argument("--signoff", metavar="PATH", default=None,
                        help="JSON sheet of sign-off decisions to record: a list "
                             "of {entry_id, action, decided_by, note?}. Validated "
                             "all-or-nothing — a rejected sheet records nothing")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    # Tolerances are declared business rules (config.py's own standard: fail
    # loudly, not silently drift). A negative tolerance holds every line —
    # including perfect matches — and a NaN/Infinity price tolerance crashes
    # the matcher's comparisons or silently disables them. Usage error,
    # exit 2, before anything runs. (qty_tolerance is type=int, so argparse
    # already rejects NaN/Infinity/fractions there.)
    if args.qty_tolerance < 0:
        print(f"error: --qty-tolerance must be >= 0, got {args.qty_tolerance}",
              file=sys.stderr)
        return 2
    if not _tolerance_ok(args.price_tolerance):
        print(f"error: --price-tolerance must be a finite number >= 0, "
              f"got {args.price_tolerance}", file=sys.stderr)
        return 2

    # MISSION.md's success command uses --fixtures; the positional form stays
    # supported for the tests and for old habits.
    fixtures_dir = args.fixtures or args.fixtures_pos or "fixtures/demo"

    # Family pattern: the repo .env (gitignored) may carry the LangFuse keys
    # and endpoint settings. override=False — an exported variable always wins.
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    if not Path(fixtures_dir).is_dir():
        print(f"error: fixtures directory not found: {fixtures_dir}",
              file=sys.stderr)
        return 2

    lane_b_dir: Path | None = None
    if args.lane_b is not None:
        lane_b_dir = Path(args.lane_b)
        if not lane_b_dir.is_dir():
            print(f"error: Lane B directory not found: {lane_b_dir}",
                  file=sys.stderr)
            return 2
        if not any(lane_b_dir.glob("*.json")):
            # Not fatal — an empty export day is legitimate — but an operator
            # who typo'd the path should hear about it: every PO line goes open.
            print(f"warning: no Lane B records (*.json) in {lane_b_dir} — "
                  "every PO line will be open", file=sys.stderr)
        if (Path(fixtures_dir) / "invoices.json").is_file():
            print(f"note: {Path(fixtures_dir) / 'invoices.json'} ignored — "
                  "--lane-b replaces the fixture invoice source",
                  file=sys.stderr)

    decisions: list[dict] | None = None
    if args.signoff is not None:
        try:
            decisions = _load_decision_sheet(Path(args.signoff))
        except (OSError, ValueError) as exc:
            # File-level problems are usage errors: fix the sheet, rerun.
            print(f"error: {exc}", file=sys.stderr)
            return 2

    config = ReconcileConfig(qty_tolerance=args.qty_tolerance,
                             price_tolerance=args.price_tolerance)
    draft_client = (openai_compatible_client(load_model_config())
                    if args.draft else None)

    state = run_pipeline(fixtures_dir, config=config,
                         draft_client=draft_client, decisions=decisions,
                         lane_b=lane_b_dir)
    if state.get("error"):
        # Fail closed: a bad dataset or a rejected sign-off sheet ends the run
        # here — no partial report, nothing persisted.
        print(f"error: {state['error']}", file=sys.stderr)
        return 1

    result = state["result"]
    dataset = state["dataset"]
    queue = state["queue"]
    report = state["report"]

    if args.draft:
        notes = state.get("notes") or []
        model_count = sum(1 for note in notes if note.source == "model")
        print(f"drafted {len(notes)} notes: {model_count} model, "
              f"{len(notes) - model_count} fallback", file=sys.stderr)

    if args.queue_file:
        queue.save(args.queue_file)

    if args.json:
        print(json.dumps(_report_dict(result, dataset, report), indent=2))
    else:
        _print_report(result, dataset, report=report, review=args.review,
                      queue=queue, queue_file=args.queue_file)
    # The report always prints, but a dataset that failed to load is not a
    # clean run: exit non-zero so automation notices. An all-zero report must
    # never masquerade as success.
    return 1 if dataset.parse_errors else 0


def _load_decision_sheet(path: Path) -> list[dict]:
    """Parse the sign-off sheet.

    File-level problems (missing file, malformed JSON, wrong shape) are raised
    here — usage errors. Record-level validation (known entry, valid action,
    named owner) happens in the queue, fail closed.
    """
    try:
        sheet = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"sign-off file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"sign-off file is not valid JSON: {exc}") from None
    if not isinstance(sheet, list):
        raise ValueError(
            f"sign-off file must contain a JSON list of decisions, "
            f"got {type(sheet).__name__}"
        )
    return sheet


def _decimal(value: str) -> Decimal:
    try:
        return Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"invalid decimal: {value!r}")


def _tolerance_ok(value: Decimal) -> bool:
    """True when a tolerance is a usable business rule: finite and >= 0.

    Non-finite tolerances are unusable: comparisons with NaN raise
    ``InvalidOperation`` (both NaN kinds), and an infinite tolerance silently
    disables the check. ``is_finite()`` returns False for every non-finite
    value without raising, so the short-circuit screens them before any
    comparison; the ``except`` backstops Decimal edge semantics.
    """
    try:
        return value.is_finite() and value >= 0
    except InvalidOperation:
        return False


def _print_report(result, dataset, report=None, review=False, queue=None,
                  queue_file=None) -> None:
    # Domain-branched rendering (MISSION.md extension #4). The P2P wording is
    # unchanged byte-for-byte; inventory swaps PO/GR/invoice references for
    # stock book/movement/cycle-count ones.
    is_inventory = not hasattr(dataset, "purchase_orders")
    print(f"erp-p2p-reconcile v{__version__}")
    if is_inventory:
        print(f"dataset: {len(dataset.items)} items, {len(dataset.stock_book)} stock book entries, "
              f"{len(dataset.movements)} movements, {len(dataset.counts)} cycle counts")
    else:
        print(f"dataset: {len(dataset.items)} items, {len(dataset.purchase_orders)} POs, "
              f"{len(dataset.goods_receipts)} GRs, {len(dataset.invoices)} invoices")
    if dataset.parse_errors:
        print(f"parse errors: {len(dataset.parse_errors)} (records excluded)")
        for err in dataset.parse_errors:
            print(f"  - [{err.file}] {err.record}: {err.reason}")
    print()
    print(f"verdicts: {len(result.passed)} passed, {len(result.held)} held, "
          f"{len(result.open_lines)} open")
    if review and queue is not None:
        print()
        print(render_review(queue))
    else:
        for verdict in result.held:
            suffix = f"/{verdict.subtype}" if verdict.subtype else ""
            ref = verdict.sku if is_inventory else f"{verdict.po_id} {verdict.sku}"
            print(f"  HELD  {ref}: {verdict.primary_code}{suffix}")
            print(f"        {verdict.detail}")
        for verdict in result.passed:
            ref = verdict.sku if is_inventory else f"{verdict.po_id} {verdict.sku}"
            print(f"  PASS  {ref}: {verdict.detail}")
        for verdict in result.open_lines:
            ref = verdict.sku if is_inventory else f"{verdict.po_id} {verdict.sku}"
            print(f"  OPEN  {ref}: {verdict.detail}")
        if result.orphans:
            if is_inventory:
                print(f"orphan cycle counts: {len(result.orphans)}")
                for orphan in result.orphans:
                    print(f"  ORPHAN {orphan.count_id} -> {orphan.sku}: {orphan.reason}")
            else:
                print(f"orphan goods receipts: {len(result.orphans)}")
                for orphan in result.orphans:
                    print(f"  ORPHAN {orphan.gr_id} -> {orphan.po_id} ({orphan.sku}): {orphan.reason}")
    if report is not None:
        print()
        print(render_report(report))
    if queue_file is not None and queue is not None:
        print(f"queue persisted to {queue_file} ({len(queue)} entries)")
    print()
    print("read-only: nothing was posted, written back, or adjusted.")


def _report_dict(result, dataset, report=None) -> dict:
    # Domain-branched JSON payload (MISSION.md extension #4). P2P keys and
    # order are unchanged; inventory swaps the dataset block and orphan shape.
    is_inventory = not hasattr(dataset, "purchase_orders")
    parse_errors = [
        {"file": err.file, "record": err.record, "reason": err.reason}
        for err in dataset.parse_errors
    ]
    if is_inventory:
        dataset_block = {
            "items": len(dataset.items),
            "stock_book_entries": len(dataset.stock_book),
            "movements": len(dataset.movements),
            "cycle_counts": len(dataset.counts),
            "parse_errors": parse_errors,
        }
        orphans = [
            {"count_id": orphan.count_id, "sku": orphan.sku,
             "reason": orphan.reason}
            for orphan in result.orphans
        ]
    else:
        dataset_block = {
            "items": len(dataset.items),
            "purchase_orders": len(dataset.purchase_orders),
            "goods_receipts": len(dataset.goods_receipts),
            "invoices": len(dataset.invoices),
            "parse_errors": parse_errors,
        }
        orphans = [
            {"gr_id": orphan.gr_id, "po_id": orphan.po_id, "sku": orphan.sku,
             "reason": orphan.reason}
            for orphan in result.orphans
        ]
    payload = {
        "version": __version__,
        "dataset": dataset_block,
        "summary": {
            "passed": len(result.passed),
            "held": len(result.held),
            "open": len(result.open_lines),
            "orphans": len(result.orphans),
        },
        "verdicts": [_verdict_dict(verdict) for verdict in result.verdicts],
        "orphans": orphans,
    }
    if report is not None:
        # P4 batch metrics: the hand-reconcilable numbers, JSON-safe.
        payload["metrics"] = report
    return payload


def _verdict_dict(verdict) -> dict:
    # Stock verdicts carry book/derived/counted quantities instead of the
    # ordered/received/billed triple; P2P keys and order are unchanged.
    common = {
        "sku": verdict.sku,
        "status": verdict.status,
        "primary_code": verdict.primary_code,
        "codes": list(verdict.codes),
        "subtype": verdict.subtype,
    }
    if hasattr(verdict, "po_id"):
        return {
            "po_id": verdict.po_id,
            "supplier": verdict.supplier,
            **common,
            "ordered_units": verdict.ordered_units,
            "received_units": verdict.received_units,
            "billed_units": verdict.billed_units,
            "detail": verdict.detail,
            "evidence": verdict.evidence,
        }
    return {
        **common,
        "book_qty": verdict.book_qty,
        "derived_qty": verdict.derived_qty,
        "counted_units": verdict.counted_units,
        "detail": verdict.detail,
        "evidence": verdict.evidence,
    }


if __name__ == "__main__":
    sys.exit(main())