"""Command-line entry point: ``erp-p2p-reconcile``.

Read-only by construction — this process loads fixtures, reconciles, and prints
a report. It never writes back to any system; the final line says so out loud.
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import __version__
from .config import ReconcileConfig, load_model_config
from .draft import annotate_queue, openai_compatible_client
from .loader import load_dataset
from .queue import build_queue, render_review
from .reconcile import reconcile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="erp-p2p-reconcile",
        description="Read-only three-way match (PO x goods receipt x invoice) "
                    "over a fixture dataset.",
    )
    parser.add_argument("fixtures", nargs="?", default="fixtures/demo",
                        help="fixtures directory (default: fixtures/demo)")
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
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    try:
        dataset = load_dataset(Path(args.fixtures))
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    config = ReconcileConfig(qty_tolerance=args.qty_tolerance,
                             price_tolerance=args.price_tolerance)
    result = reconcile(dataset, config)
    queue = build_queue(result)

    if args.draft:
        # Draft BEFORE persisting, so the queue file carries the notes too.
        notes = annotate_queue(
            queue,
            openai_compatible_client(load_model_config()),
            on_fallback=lambda entry_id, reason: print(
                f"warning: draft for {entry_id} fell back to template ({reason})",
                file=sys.stderr,
            ),
        )
        model_count = sum(1 for note in notes if note.source == "model")
        print(f"drafted {len(notes)} notes: {model_count} model, "
              f"{len(notes) - model_count} fallback", file=sys.stderr)

    if args.queue_file:
        queue.save(args.queue_file)

    if args.json:
        print(json.dumps(_report_dict(result, dataset), indent=2))
    else:
        _print_report(result, dataset, review=args.review, queue=queue,
                      queue_file=args.queue_file)
    return 0


def _decimal(value: str) -> Decimal:
    try:
        return Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"invalid decimal: {value!r}")


def _print_report(result, dataset, review=False, queue=None, queue_file=None) -> None:
    print(f"erp-p2p-reconcile v{__version__}")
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
            print(f"  HELD  {verdict.po_id} {verdict.sku}: {verdict.primary_code}{suffix}")
            print(f"        {verdict.detail}")
        for verdict in result.passed:
            print(f"  PASS  {verdict.po_id} {verdict.sku}: {verdict.detail}")
        for verdict in result.open_lines:
            print(f"  OPEN  {verdict.po_id} {verdict.sku}: {verdict.detail}")
        if result.orphans:
            print(f"orphan goods receipts: {len(result.orphans)}")
            for orphan in result.orphans:
                print(f"  ORPHAN {orphan.gr_id} -> {orphan.po_id} ({orphan.sku}): {orphan.reason}")
    if queue_file is not None and queue is not None:
        print(f"queue persisted to {queue_file} ({len(queue)} entries)")
    print()
    print("read-only: nothing was posted, written back, or adjusted.")


def _report_dict(result, dataset) -> dict:
    return {
        "version": __version__,
        "dataset": {
            "items": len(dataset.items),
            "purchase_orders": len(dataset.purchase_orders),
            "goods_receipts": len(dataset.goods_receipts),
            "invoices": len(dataset.invoices),
            "parse_errors": [
                {"file": err.file, "record": err.record, "reason": err.reason}
                for err in dataset.parse_errors
            ],
        },
        "summary": {
            "passed": len(result.passed),
            "held": len(result.held),
            "open": len(result.open_lines),
            "orphans": len(result.orphans),
        },
        "verdicts": [_verdict_dict(verdict) for verdict in result.verdicts],
        "orphans": [
            {"gr_id": orphan.gr_id, "po_id": orphan.po_id, "sku": orphan.sku,
             "reason": orphan.reason}
            for orphan in result.orphans
        ],
    }


def _verdict_dict(verdict) -> dict:
    return {
        "po_id": verdict.po_id,
        "supplier": verdict.supplier,
        "sku": verdict.sku,
        "status": verdict.status,
        "primary_code": verdict.primary_code,
        "codes": list(verdict.codes),
        "subtype": verdict.subtype,
        "ordered_units": verdict.ordered_units,
        "received_units": verdict.received_units,
        "billed_units": verdict.billed_units,
        "detail": verdict.detail,
        "evidence": verdict.evidence,
    }


if __name__ == "__main__":
    sys.exit(main())
