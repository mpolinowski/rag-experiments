"""Batch metrics report (MISSION.md P4).

The numbers a buyer's office actually tracks (erp/23): lines auto-matched,
exceptions raised per batch, and the manual effort those exceptions would
otherwise consume. Every figure here is a count over structures the
deterministic core already produced — hand-reconcilable against the fixtures
by construction. The only estimate is the handling-time assumption, declared
here, labeled in the output, and never used to decide anything.
"""

from __future__ import annotations

# Declared assumption for the effort figure: minutes of manual three-way
# matching one auto-matched line would otherwise consume. It scales the
# report; it never gates a verdict. Business rules live in code, not in a
# prompt — change it by editing this constant.
MANUAL_MATCH_MINUTES_PER_LINE = 5


def build_report(dataset, result, queue) -> dict:
    """Counts over one run. JSON-safe; no estimates except ``effort``."""
    passed = len(result.passed)
    held = len(result.held)
    open_lines = len(result.open_lines)
    fully_matched = passed + held

    by_code: dict[str, int] = {}
    for verdict in result.held:
        by_code[verdict.primary_code] = by_code.get(verdict.primary_code, 0) + 1

    drafted = [e for e in queue.entries if e.draft]
    decided = queue.decided()
    # Latest decision per entry: the queue is an audit trail, but the report
    # counts where each entry stands NOW.
    approve = sum(1 for e in decided if e.decisions[-1].action == "approve")
    reject = sum(1 for e in decided if e.decisions[-1].action == "reject")

    # Dataset block is domain-specific (P2P counts POs/GRs/invoices; inventory
    # counts book entries/movements/counts). Everything below the block is
    # shape-generic: InventoryResult duck-types passed/held/open_lines exactly
    # like ReconcileResult, so rates and effort work unchanged.
    if hasattr(dataset, "purchase_orders"):
        dataset_block = {
            "items": len(dataset.items),
            "purchase_orders": len(dataset.purchase_orders),
            "goods_receipts": len(dataset.goods_receipts),
            "invoices": len(dataset.invoices),
            "parse_errors": len(dataset.parse_errors),
        }
    else:
        dataset_block = {
            "items": len(dataset.items),
            "stock_book_entries": len(dataset.stock_book),
            "movements": len(dataset.movements),
            "cycle_counts": len(dataset.counts),
            "parse_errors": len(dataset.parse_errors),
        }

    return {
        "dataset": dataset_block,
        "lines": {
            "total": len(result.verdicts),
            "passed": passed,
            "held": held,
            "open": open_lines,
            "orphans": len(result.orphans),
            "fully_matched": fully_matched,
        },
        "rates": {
            # Exception rate: the held share of lines that actually went
            # through full matching. Open lines never got an invoice to match
            # against — they are incomplete, not exceptions.
            "exception_rate": (held / fully_matched) if fully_matched else None,
            "auto_match_rate": (passed / fully_matched) if fully_matched else None,
        },
        "held_by_code": dict(sorted(by_code.items())),
        "drafts": {
            "total": len(drafted),
            "model": sum(1 for e in drafted if e.draft["source"] == "model"),
            "fallback": sum(1 for e in drafted if e.draft["source"] == "fallback"),
        },
        "signoff": {
            "decided": len(decided),
            "undecided": len(queue) - len(decided),
            "approve": approve,
            "reject": reject,
        },
        "effort": {
            "auto_matched_lines": passed,
            "minutes_per_line": MANUAL_MATCH_MINUTES_PER_LINE,
            "hours_avoided": round(passed * MANUAL_MATCH_MINUTES_PER_LINE / 60, 2),
            "assumption": (
                f"{MANUAL_MATCH_MINUTES_PER_LINE} min of manual three-way "
                "matching per auto-matched line"
            ),
        },
    }


def render_report(report: dict) -> str:
    """The text view. The assumption is labeled in the output on purpose:
    an estimate presented as a measurement is how reports get discredited."""
    lines = report["lines"]
    rates = report["rates"]
    drafts = report["drafts"]
    signoff = report["signoff"]
    effort = report["effort"]

    # Domain-branched labels; the P2P wording is unchanged byte-for-byte.
    if "purchase_orders" in report["dataset"]:
        record_label = "lines"
        open_label = "open (no invoice)"
        orphan_label = "orphan goods receipts"
    else:
        record_label = "stock records"
        open_label = "open"
        orphan_label = "orphan cycle counts"

    out = [
        "batch metrics:",
        f"  {record_label}: {lines['total']} total — {lines['passed']} auto-matched, "
        f"{lines['held']} held, {lines['open']} {open_label}",
        f"  {orphan_label}: {lines['orphans']}",
    ]
    if rates["exception_rate"] is not None:
        out.append(
            f"  exception rate: {rates['exception_rate'] * 100:.1f}% "
            f"({lines['held']} held of {lines['fully_matched']} fully-matched lines)"
        )
    if report["held_by_code"]:
        codes = ", ".join(
            f"{code} {count}" for code, count in report["held_by_code"].items()
        )
        out.append(f"  held by code: {codes}")
    if drafts["total"]:
        out.append(
            f"  drafts: {drafts['total']} notes "
            f"({drafts['model']} model, {drafts['fallback']} fallback)"
        )
    out.append(
        f"  sign-off: {signoff['decided']} recorded "
        f"({signoff['approve']} approve, {signoff['reject']} reject), "
        f"{signoff['undecided']} awaiting review"
    )
    out.append(
        f"  effort avoided: {effort['auto_matched_lines']} auto-matched lines "
        f"x {effort['minutes_per_line']} min (assumed) = "
        f"{effort['hours_avoided']} h"
    )
    return "\n".join(out)