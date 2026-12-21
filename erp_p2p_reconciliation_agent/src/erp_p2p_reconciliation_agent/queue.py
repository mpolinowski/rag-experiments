"""Exception queue + persisted decisions (MISSION.md P2).

Held lines and orphan goods receipts land here, each carrying the source records
behind it — three-way evidence for line holds. Pass lines never enter the queue
(their evidence is attached on the verdict, but they are not exceptions).

The queue persists to a JSON file so decisions survive a run and stay queryable
— the audit trail *is* the demo. Human sign-off (approve / reject, by a NAMED
owner) is recorded through ``apply_decisions`` — the sign-off stub (P4): the
file of decisions is validated all-or-nothing before a single one is recorded.
The drafting layer that suggests a fix for each entry is P3.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .models import (
    InventoryOrphanFinding,
    InventoryResult,
    LineVerdict,
    OrphanFinding,
    ReconcileResult,
    StockVerdict,
)

# The sign-off vocabulary. Deliberately small: approve the hold, or reject it.
# "Approve" confirms the exception stands for follow-up OUTSIDE this system;
# "reject" clears it. Nothing here posts to an ERP — that is the whole point.
VALID_ACTIONS: tuple[str, ...] = ("approve", "reject")

# The sign-off record schema. Unknown fields are violations, not noise: a
# typo'd key on a sheet ("decided_at2") would otherwise vanish silently while
# the operator believes the field landed.
_SIGNOFF_FIELDS: tuple[str, ...] = ("entry_id", "action", "decided_by",
                                    "decided_at", "note")

_QUEUE_VERSION = "0.1.0"


class SignoffError(Exception):
    """A sign-off decision file was rejected. Nothing was recorded."""


@dataclass(frozen=True)
class Decision:
    """One human sign-off decision on an exception entry.

    ``decided_by`` is required and non-empty: a named person owns judgment
    steps (sdlc/03). ``decided_at`` is an ISO-8601 timestamp, injected so tests
    stay deterministic.
    """

    action: str
    decided_by: str
    decided_at: str
    note: str = ""


@dataclass
class ExceptionEntry:
    """One exception in the queue: a held line, an orphan goods receipt, or
    their inventory-domain counterparts (a held stock SKU, an orphan cycle
    count). The entry shape is domain-agnostic on purpose — sign-off,
    drafting and persistence do not care which domain produced the hold."""

    entry_id: str
    kind: str               # "line_hold" | "orphan_gr" | "stock_hold" | "orphan_count"
    supplier: str | None
    sku: str
    primary_code: str
    subtype: str | None
    detail: str
    evidence: dict          # source records side by side (JSON-safe)
    # P3 drafting layer output (JSON-safe DraftNote fields), if drafted.
    # A plain dict on purpose: the queue store must not import the model layer.
    draft: dict | None = None
    # Recommendation mode: drafted correction for human approval.
    # JSON-safe Recommendation fields, if a recommendation exists.
    recommendation: dict | None = None
    decisions: list[Decision] = field(default_factory=list)


def build_queue(result: ReconcileResult) -> "ExceptionQueue":
    """Collect every exception from a reconcile result.

    Pass lines are excluded by construction: only ``held`` verdicts and orphan
    findings become entries. Open lines (no invoice yet) are not exceptions —
    there is nothing to review until an invoice arrives — so they stay out too.
    """
    entries: list[ExceptionEntry] = []
    for verdict in result.held:
        entries.append(_entry_from_verdict(verdict))
    for orphan in result.orphans:
        entries.append(_entry_from_orphan(orphan))
    return ExceptionQueue(entries)


def _entry_from_verdict(verdict: LineVerdict) -> ExceptionEntry:
    return ExceptionEntry(
        entry_id=f"{verdict.po_id}/{verdict.sku}",
        kind="line_hold",
        supplier=verdict.supplier,
        sku=verdict.sku,
        primary_code=verdict.primary_code,
        subtype=verdict.subtype,
        detail=verdict.detail,
        evidence=verdict.evidence,
    )


def _entry_from_orphan(orphan: OrphanFinding) -> ExceptionEntry:
    return ExceptionEntry(
        entry_id=orphan.gr_id,
        kind="orphan_gr",
        supplier=None,
        sku=orphan.sku,
        primary_code="orphan_gr",
        subtype=None,
        detail=f"{orphan.gr_id} -> {orphan.po_id}: {orphan.reason}",
        evidence={
            "gr_id": orphan.gr_id,
            "po_id": orphan.po_id,
            "sku": orphan.sku,
            "reason": orphan.reason,
        },
    )


def build_inventory_queue(result: InventoryResult) -> "ExceptionQueue":
    """The inventory analogue of build_queue: one entry per held stock verdict
    and one per orphan cycle count. Pass SKUs are excluded by construction —
    same rule, same queue shape, same sign-off wiring as the P2P domain."""
    entries: list[ExceptionEntry] = []
    for verdict in result.held:
        entries.append(_entry_from_stock_verdict(verdict))
    for orphan in result.orphans:
        entries.append(_entry_from_count_orphan(orphan))
    return ExceptionQueue(entries)


def _entry_from_stock_verdict(verdict: StockVerdict) -> ExceptionEntry:
    return ExceptionEntry(
        entry_id=f"STK/{verdict.sku}",
        kind="stock_hold",
        supplier=None,
        sku=verdict.sku,
        primary_code=verdict.primary_code,
        subtype=verdict.subtype,
        detail=verdict.detail,
        evidence=verdict.evidence,
    )


def _entry_from_count_orphan(orphan: InventoryOrphanFinding) -> ExceptionEntry:
    return ExceptionEntry(
        entry_id=orphan.count_id,
        kind="orphan_count",
        supplier=None,
        sku=orphan.sku,
        primary_code="orphan_count",
        subtype=None,
        detail=f"{orphan.count_id} -> {orphan.sku}: {orphan.reason}",
        evidence={
            "count_id": orphan.count_id,
            "sku": orphan.sku,
            "reason": orphan.reason,
        },
    )


class ExceptionQueue:
    """The exception queue: queryable, persistable, decision-recording."""

    def __init__(self, entries: list[ExceptionEntry] | None = None):
        self.entries: list[ExceptionEntry] = entries if entries is not None else []

    def __len__(self) -> int:
        return len(self.entries)

    # --- querying -----------------------------------------------------------

    def find(self, entry_id: str) -> ExceptionEntry | None:
        for entry in self.entries:
            if entry.entry_id == entry_id:
                return entry
        return None

    def by_code(self, code: str) -> list[ExceptionEntry]:
        return [e for e in self.entries if e.primary_code == code]

    def undecided(self) -> list[ExceptionEntry]:
        return [e for e in self.entries if not e.decisions]

    def decided(self) -> list[ExceptionEntry]:
        return [e for e in self.entries if e.decisions]

    # --- decisions ----------------------------------------------------------

    def record_decision(
        self,
        entry_id: str,
        action: str,
        decided_by: str,
        note: str = "",
        decided_at: str | None = None,
    ) -> Decision:
        """Record a human sign-off decision on an entry. Fail-closed.

        Raises ``KeyError`` for an unknown entry, ``ValueError`` for an unknown
        action or a missing owner. Multiple decisions per entry are allowed —
        the queue is an audit trail, not a one-shot latch.
        """
        entry = self.find(entry_id)
        if entry is None:
            raise KeyError(f"no exception entry {entry_id!r}")
        if action not in VALID_ACTIONS:
            raise ValueError(
                f"invalid action {action!r}; expected one of {list(VALID_ACTIONS)}"
            )
        if not decided_by or not decided_by.strip():
            raise ValueError("decided_by must be a named owner")

        decision = Decision(
            action=action,
            decided_by=decided_by.strip(),
            decided_at=decided_at
            or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            note=note,
        )
        entry.decisions.append(decision)
        return decision

    def apply_decisions(self, decisions: list[dict]) -> list[Decision]:
        """The sign-off stub (P4): record human decisions, all-or-nothing.

        Every record is validated BEFORE any is applied, so a malformed file
        cannot leave a half-signed queue — fail closed, same rule as the
        loader. The audit trail is the product, so every field is checked:
        ``decided_at`` must be a valid ISO-8601 string when present (it is
        passed through untouched — tests and signed-off sheets stay
        deterministic — but never written into the trail as a raw object);
        unknown fields are rejected. A missing ``decided_at`` is stamped now.
        """
        problems: list[str] = []
        for index, record in enumerate(decisions):
            if not isinstance(record, dict):
                problems.append(
                    f"decision {index}: expected an object, "
                    f"got {type(record).__name__}"
                )
                continue
            unknown = sorted(set(record) - set(_SIGNOFF_FIELDS))
            if unknown:
                problems.append(
                    f"decision {index}: unknown field(s) {unknown}; "
                    f"expected any of {list(_SIGNOFF_FIELDS)}"
                )
            entry_id = record.get("entry_id")
            if entry_id is None or self.find(entry_id) is None:
                problems.append(f"decision {index}: unknown entry_id {entry_id!r}")
            if record.get("action") not in VALID_ACTIONS:
                problems.append(
                    f"decision {index}: action {record.get('action')!r} must be "
                    f"one of {list(VALID_ACTIONS)}"
                )
            if not str(record.get("decided_by") or "").strip():
                problems.append(
                    f"decision {index}: decided_by is required (a named owner)"
                )
            if "note" in record and not isinstance(record["note"], str):
                problems.append(f"decision {index}: note must be a string")
            if "decided_at" in record:
                decided_at = record["decided_at"]
                if not isinstance(decided_at, str):
                    problems.append(
                        f"decision {index}: decided_at must be an ISO-8601 "
                        f"string, got {type(decided_at).__name__}"
                    )
                else:
                    try:
                        datetime.fromisoformat(decided_at)
                    except ValueError:
                        problems.append(
                            f"decision {index}: decided_at {decided_at!r} is not "
                            f"a valid ISO-8601 timestamp"
                        )
        if problems:
            raise SignoffError(
                "sign-off rejected, nothing recorded:\n  - " + "\n  - ".join(problems)
            )

        applied: list[Decision] = []
        for record in decisions:
            applied.append(
                self.record_decision(
                    record["entry_id"],
                    record["action"],
                    record["decided_by"],
                    note=record.get("note", ""),
                    decided_at=record.get("decided_at"),
                )
            )
        return applied

    # --- persistence --------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist the queue (entries + decisions) as a JSON file."""
        payload = {
            "version": _QUEUE_VERSION,
            "entries": [asdict(entry) for entry in self.entries],
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ExceptionQueue":
        """Load a persisted queue. Fail-closed on anything malformed.

        Malformed files raise ``ValueError`` with an actionable message —
        never a raw ``JSONDecodeError``/``KeyError`` traceback.
        """
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"{path}: queue file not readable: {exc}") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: queue file is not valid JSON: {exc}") \
                from exc
        if not isinstance(data, dict) or "entries" not in data:
            raise ValueError(f"{path}: not a queue file (missing 'entries')")
        entries_raw = data["entries"]
        if not isinstance(entries_raw, list):
            raise ValueError(f"{path}: 'entries' must be a list")
        try:
            entries = [_entry_from_dict(record) for record in entries_raw]
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}: malformed queue entry: {exc}") from exc
        return cls(entries)


def _entry_from_dict(record: dict) -> ExceptionEntry:
    decisions = [Decision(**dec) for dec in record.get("decisions", [])]
    return ExceptionEntry(
        entry_id=record["entry_id"],
        kind=record["kind"],
        supplier=record.get("supplier"),
        sku=record["sku"],
        primary_code=record["primary_code"],
        subtype=record.get("subtype"),
        detail=record["detail"],
        evidence=record["evidence"],
        draft=record.get("draft"),
        recommendation=record.get("recommendation"),
        decisions=decisions,
    )


# --- review view ------------------------------------------------------------


def render_review(queue: ExceptionQueue) -> str:
    """Human-readable review: the source records side by side per hold.

    This is the reviewer's screen — no web UI, just text (out-of-scope: a web UI
    is explicitly not in v1). Pass lines are absent; only exceptions show up.
    """
    stock_holds = [e for e in queue.entries if e.kind == "stock_hold"]
    orphan_counts = [e for e in queue.entries if e.kind == "orphan_count"]
    if stock_holds or orphan_counts:
        summary = (
            f"{len(stock_holds)} stock holds, "
            f"{len(orphan_counts)} orphan cycle counts"
        )
    else:
        line_holds = [e for e in queue.entries if e.kind == "line_hold"]
        orphans = [e for e in queue.entries if e.kind == "orphan_gr"]
        summary = (
            f"{len(line_holds)} line holds, "
            f"{len(orphans)} orphan goods receipts"
        )
    lines = [
        f"EXCEPTION QUEUE — {len(queue.entries)} entries ({summary})",
        "",
    ]
    for index, entry in enumerate(queue.entries, start=1):
        lines.extend(_render_entry(index, entry))
        lines.append("")
    return "\n".join(lines)


def _render_entry(index: int, entry: ExceptionEntry) -> list[str]:
    header = f"[{index}] {entry.entry_id} — {entry.primary_code}"
    if entry.subtype:
        header += f"/{entry.subtype}"
    out = [header]
    if entry.supplier:
        out.append(f"    supplier   : {entry.supplier}")
    out.append(f"    detail     : {entry.detail}")
    if entry.kind == "line_hold":
        out.extend(_render_line_evidence(entry.evidence))
    elif entry.kind == "stock_hold":
        out.extend(_render_stock_evidence(entry.evidence))
    out.extend(_render_draft(entry))
    out.extend(_render_recommendation(entry))
    out.append(f"    decisions  : {_render_decisions(entry)}")
    return out


def _render_draft(entry: ExceptionEntry) -> list[str]:
    """The P3 drafted note, if one exists. Drafts are opt-in (--draft), so an
    undrafted run renders exactly as it did before the drafting layer existed."""
    draft = entry.draft
    if not draft:
        return []
    lines = [
        f"    draft       : [{draft['source']}] {draft['note']}",
        f"                   suggested: {draft['suggested_action']}",
    ]
    if draft.get("verifier"):
        # The fallback receipt: why the model's output was rejected.
        lines.append(f"                   verifier : {draft['verifier']}")
    return lines


def _render_recommendation(entry: ExceptionEntry) -> list[str]:
    """The recommendation mode output, if one exists.

    Recommendations are drafted corrections for human approval — still no
    automatic writes, just a proposal recorded in the queue. A hand-edited
    queue file may carry a partial or malformed recommendation; rendering
    degrades to placeholders instead of crashing the review view.
    """
    rec = entry.recommendation
    if not isinstance(rec, dict):
        return []
    kind = rec.get("kind", "unknown")
    target = rec.get("target", "unknown")
    rationale = rec.get("rationale", "")
    lines = [
        f"    recommend   : [{kind}] target={target}",
        f"                   {rationale}",
    ]
    if rec.get("suggested_values"):
        lines.append(f"                   values   : {rec['suggested_values']}")
    return lines


def _render_line_evidence(evidence: dict) -> list[str]:
    item = evidence["item"]
    po = evidence["po_line"]
    out = [
        f"    item master  : {item['sku']} — pack {item['pack_size']} "
        f"{item['base_uom']}/case, master price {item['unit_price']}",
        f"    purchase order: {po['po_id']} — {po['qty']} {po['uom']} "
        f"@ {po['unit_price']}",
    ]
    gr_lines = evidence["gr_lines"]
    if gr_lines:
        for gr in gr_lines:
            out.append(f"    goods receipt : {gr['gr_id']} — {gr['qty']} {gr['uom']}")
    else:
        out.append("    goods receipt : (none — this is the finding)")
    for inv in evidence["invoice_lines"]:
        pack = (
            f" x {inv['units_per_case']}/case" if inv["uom"] == "case" else ""
        )
        out.append(
            f"    invoice      : {inv['invoice_id']} — {inv['qty']} {inv['uom']}"
            f"{pack} @ {inv['unit_price']}"
        )
    return out


def _render_stock_evidence(evidence: dict) -> list[str]:
    """The inventory evidence view: item master, stock book, movement log and
    cycle count side by side — the stock analogue of _render_line_evidence.
    A missing count renders as "(none — this is the finding)", the same
    convention the goods-receipt block uses for a missing GR."""
    item = evidence["item"]
    book = evidence["stock_book"]
    out = [
        f"    item master  : {item['sku']} — pack {item['pack_size']} "
        f"{item['base_uom']}/case, master price {item['unit_price']}",
        f"    stock book   : opening {book['opening_balance']}, "
        f"book qty {book['book_qty']}, derived {evidence['derived_qty']}",
    ]
    movements = evidence["movements"]
    if movements:
        for mv in movements:
            out.append(
                f"    movement     : {mv['movement_id']} — {mv['kind']} "
                f"{mv['qty']} (ref {mv['ref']})"
            )
    else:
        out.append("    movement     : (none)")
    count = evidence["cycle_count"]
    if count is None:
        out.append("    cycle count  : (none — this is the finding)")
    else:
        pack = (
            f" x {count['units_per_case']}/case" if count["uom"] == "case" else ""
        )
        out.append(
            f"    cycle count  : {count['count_id']} — {count['counted_qty']} "
            f"{count['uom']}{pack} ({count['counted_at']}, {count['counted_by']})"
        )
    return out


def _render_decisions(entry: ExceptionEntry) -> str:
    if not entry.decisions:
        return "(none)"
    parts = []
    for d in entry.decisions:
        part = f"{d.action} by {d.decided_by} at {d.decided_at}"
        if d.note:
            part += f" — {d.note}"
        parts.append(part)
    return "; ".join(parts)
