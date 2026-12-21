"""P2 gate: the exception queue.

Held lines and orphan goods receipts land here; pass and open lines never do.
Every line hold carries the three-way evidence. Decisions are recorded by a
named owner, persisted, and queryable. The sign-off stub (P4) drives
``apply_decisions`` on top of this data layer.
"""

import json
from pathlib import Path

import pytest

from erp_p2p_reconciliation_agent.config import ReconcileConfig
from erp_p2p_reconciliation_agent.loader import load_dataset
from erp_p2p_reconciliation_agent.queue import (
    VALID_ACTIONS,
    ExceptionQueue,
    SignoffError,
    build_queue,
    render_review,
)
from erp_p2p_reconciliation_agent.reconcile import reconcile

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "demo"

FIXED_AT = "2026-12-20T12:00:00+00:00"


def _queue() -> ExceptionQueue:
    dataset = load_dataset(FIXTURES)
    return build_queue(reconcile(dataset, ReconcileConfig()))


# --- what enters the queue --------------------------------------------------

def test_queue_holds_every_exception_and_nothing_else():
    # Demo set: 4 held lines + 1 orphan GR = 5 entries.
    assert len(_queue()) == 5


def test_pass_lines_never_enter_the_queue():
    entry_ids = {entry.entry_id for entry in _queue().entries}
    # Clean three-way matches stay out ...
    assert "PO-2026-0001/WIDGET-12" not in entry_ids
    assert "PO-2026-0003/BOLT-M8" not in entry_ids
    # ... and so does the unbilled (open) line — nothing to review yet.
    assert "PO-2026-0004/WIDGET-12" not in entry_ids
    # But held lines do.
    assert "PO-2026-0001/BOLT-M8" in entry_ids


def test_orphan_gr_is_queued_with_its_reason():
    orphans = _queue().by_code("orphan_gr")
    assert len(orphans) == 1
    assert orphans[0].entry_id == "GR-2026-0003"
    assert orphans[0].evidence["reason"] == "PO not found"


# --- evidence on the queue --------------------------------------------------

def test_every_line_hold_carries_the_source_records():
    line_holds = [e for e in _queue().entries if e.kind == "line_hold"]
    assert len(line_holds) == 4
    for entry in line_holds:
        evidence = entry.evidence
        assert "item" in evidence, entry.entry_id
        assert "po_line" in evidence, entry.entry_id
        assert evidence["invoice_lines"], entry.entry_id  # a held line was invoiced
        # Only the missing_gr finding legitimately has no goods receipt.
        if entry.primary_code != "missing_gr":
            assert evidence["gr_lines"], entry.entry_id


# --- decisions --------------------------------------------------------------

def test_record_decision_and_query_it_back():
    queue = _queue()
    decision = queue.record_decision(
        "PO-2026-0001/BOLT-M8", "approve", "Ken",
        note="supplier confirmed 0.16", decided_at=FIXED_AT,
    )
    assert decision.action == "approve"
    assert decision.decided_by == "Ken"
    assert decision.decided_at == FIXED_AT

    entry = queue.find("PO-2026-0001/BOLT-M8")
    assert entry.decisions == [decision]
    assert len(queue.decided()) == 1
    assert len(queue.undecided()) == 4


def test_decision_on_unknown_entry_fails_loud():
    with pytest.raises(KeyError):
        _queue().record_decision("PO-9999/NOPE", "approve", "Ken", decided_at=FIXED_AT)


def test_invalid_action_is_rejected_and_nothing_is_recorded():
    queue = _queue()
    with pytest.raises(ValueError):
        queue.record_decision("PO-2026-0001/BOLT-M8", "post_it", "Ken",
                              decided_at=FIXED_AT)
    assert queue.find("PO-2026-0001/BOLT-M8").decisions == []


def test_decision_requires_a_named_owner():
    # A named person owns judgment steps (sdlc/03) — no anonymous sign-off.
    with pytest.raises(ValueError):
        _queue().record_decision("PO-2026-0001/BOLT-M8", "approve", "   ",
                                 decided_at=FIXED_AT)


def test_valid_actions_are_the_small_sign_off_vocabulary():
    assert VALID_ACTIONS == ("approve", "reject")


# --- the sign-off stub (P4): apply_decisions --------------------------------

def test_apply_decisions_records_a_valid_sheet():
    queue = _queue()
    applied = queue.apply_decisions([
        {"entry_id": "PO-2026-0001/BOLT-M8", "action": "approve",
         "decided_by": "Ken", "note": "supplier confirmed 0.16",
         "decided_at": FIXED_AT},
        {"entry_id": "GR-2026-0003", "action": "reject", "decided_by": "Mike"},
    ])
    assert len(applied) == 2
    bolt = queue.find("PO-2026-0001/BOLT-M8").decisions[0]
    assert bolt.action == "approve"
    assert bolt.decided_at == FIXED_AT          # passed through, not restamped
    assert bolt.note == "supplier confirmed 0.16"
    orphan = queue.find("GR-2026-0003").decisions[0]
    assert orphan.action == "reject"
    assert orphan.decided_by == "Mike"
    assert len(queue.decided()) == 2


def test_apply_decisions_is_all_or_nothing():
    # A rejected sheet cannot leave a half-signed queue behind.
    queue = _queue()
    with pytest.raises(SignoffError):
        queue.apply_decisions([
            {"entry_id": "PO-2026-0001/BOLT-M8", "action": "approve",
             "decided_by": "Ken"},
            {"entry_id": "PO-9999/NOPE", "action": "approve",
             "decided_by": "Ken"},
        ])
    assert all(entry.decisions == [] for entry in queue.entries)


def test_apply_decisions_reports_every_problem_at_once():
    queue = _queue()
    with pytest.raises(SignoffError) as excinfo:
        queue.apply_decisions([
            "not-a-decision-object",
            {"entry_id": "PO-9999/NOPE", "action": "approve",
             "decided_by": "   "},
            {"entry_id": "PO-2026-0001/BOLT-M8", "action": "post_it",
             "decided_by": "Ken", "note": 42},
        ])
    message = str(excinfo.value)
    # All three records fail; every problem is listed, none applied.
    assert "decision 0" in message
    assert "decision 1" in message
    assert "decision 2" in message
    assert all(entry.decisions == [] for entry in queue.entries)


def test_apply_decisions_rejects_non_iso_decided_at():
    # decided_at is an audit field: a JSON object, a number, or a garbage
    # string in the sheet is rejected all-or-nothing — never written into the
    # trail as a raw object. A missing decided_at still stamps now.
    queue = _queue()
    with pytest.raises(SignoffError) as excinfo:
        queue.apply_decisions([
            {"entry_id": "PO-2026-0001/BOLT-M8", "action": "approve",
             "decided_by": "Ken", "decided_at": {"totally": "not a timestamp"}},
        ])
    assert "decided_at" in str(excinfo.value)
    assert queue.find("PO-2026-0001/BOLT-M8").decisions == []

    with pytest.raises(SignoffError):
        queue.apply_decisions([
            {"entry_id": "PO-2026-0001/BOLT-M8", "action": "approve",
             "decided_by": "Ken", "decided_at": "last tuesday-ish"},
        ])
    assert queue.find("PO-2026-0001/BOLT-M8").decisions == []


def test_apply_decisions_rejects_unknown_fields():
    # A typo'd field ("decided_at2") is a schema violation, same rule as the
    # draft schema: loud rejection, not silent ignoring — the operator must
    # hear that the field never landed.
    queue = _queue()
    with pytest.raises(SignoffError) as excinfo:
        queue.apply_decisions([
            {"entry_id": "PO-2026-0001/BOLT-M8", "action": "approve",
             "decided_by": "Ken", "decided_at2": FIXED_AT},
        ])
    assert "unknown field" in str(excinfo.value)
    assert queue.find("PO-2026-0001/BOLT-M8").decisions == []


# --- persistence ------------------------------------------------------------

def test_queue_persists_and_reloads_with_decisions(tmp_path):
    queue = _queue()
    queue.record_decision("PO-2026-0001/BOLT-M8", "reject", "Ken",
                          decided_at=FIXED_AT, note="price re-check pending")
    path = tmp_path / "queue.json"
    queue.save(path)

    reloaded = ExceptionQueue.load(path)
    assert len(reloaded) == len(queue)

    entry = reloaded.find("PO-2026-0001/BOLT-M8")
    assert len(entry.decisions) == 1
    assert entry.decisions[0].action == "reject"
    assert entry.decisions[0].decided_by == "Ken"
    assert entry.decisions[0].note == "price re-check pending"
    # Evidence survives the round-trip intact.
    assert entry.evidence["item"]["sku"] == "BOLT-M8"
    assert entry.evidence["po_line"]["po_id"] == "PO-2026-0001"


def test_queue_file_is_human_readable_json(tmp_path):
    # The audit trail is the demo — it should be a file a person can open.
    path = tmp_path / "queue.json"
    _queue().save(path)
    data = json.loads(path.read_text())
    assert data["version"] == "0.1.0"
    assert len(data["entries"]) == 5
    assert all("evidence" in entry for entry in data["entries"])


def test_load_rejects_garbage(tmp_path):
    path = tmp_path / "queue.json"
    path.write_text('{"not": "a queue"}')
    with pytest.raises(ValueError):
        ExceptionQueue.load(path)


def test_load_reports_malformed_entries_actionably(tmp_path):
    # Fail-closed means a message a human can act on — not a KeyError or
    # JSONDecodeError traceback. Valid JSON, wrong shape: still a ValueError.
    path = tmp_path / "queue.json"
    path.write_text('{"entries": [{"nope": 1}]}')
    with pytest.raises(ValueError) as excinfo:
        ExceptionQueue.load(path)
    assert "malformed" in str(excinfo.value)

    path.write_text("not json at all")
    with pytest.raises(ValueError) as excinfo:
        ExceptionQueue.load(path)
    assert "not valid JSON" in str(excinfo.value)


def test_signoff_sheet_survives_a_save_load_round_trip(tmp_path):
    # The audit trail is the whole point: a sign-off sheet applied to the queue
    # must come back from disk intact — actions, owners, notes, timestamps,
    # and decision order.
    queue = _queue()
    applied = queue.apply_decisions([
        {"entry_id": "PO-2026-0001/BOLT-M8", "action": "approve",
         "decided_by": "Ken", "note": "supplier confirmed 0.16",
         "decided_at": FIXED_AT},
        {"entry_id": "GR-2026-0003", "action": "reject", "decided_by": "Mike"},
        # A second decision supersedes the first: order matters in the trail.
        {"entry_id": "PO-2026-0001/BOLT-M8", "action": "reject",
         "decided_by": "Ken", "note": "actually, chase the supplier first",
         "decided_at": "2026-12-21T09:30:00+00:00"},
    ])
    assert len(applied) == 3

    path = tmp_path / "queue.json"
    queue.save(path)
    reloaded = ExceptionQueue.load(path)

    assert len(reloaded) == len(queue)
    bolt = reloaded.find("PO-2026-0001/BOLT-M8")
    assert [d.action for d in bolt.decisions] == ["approve", "reject"]
    assert bolt.decisions[0].decided_at == FIXED_AT   # pass-through, intact
    assert bolt.decisions[0].note == "supplier confirmed 0.16"
    assert bolt.decisions[0].decided_by == "Ken"
    assert bolt.decisions[1].decided_at == "2026-12-21T09:30:00+00:00"
    assert bolt.decisions[1].note == "actually, chase the supplier first"

    orphan = reloaded.find("GR-2026-0003")
    assert orphan.decisions[0].action == "reject"
    assert orphan.decisions[0].decided_by == "Mike"
    # No decided_at in the sheet: record_decision stamped one, and the stamp
    # must survive the round-trip too.
    assert orphan.decisions[0].decided_at

    assert len(reloaded.decided()) == 2
    assert len(reloaded.undecided()) == 3

    # The reloaded queue is still functional: the audit trail keeps accepting
    # decisions, and they persist again.
    target = reloaded.undecided()[0].entry_id
    reloaded.record_decision(target, "approve", "Priya")
    path2 = tmp_path / "queue2.json"
    reloaded.save(path2)
    again = ExceptionQueue.load(path2)
    assert len(again.find(target).decisions) == 1
    assert again.find(target).decisions[0].decided_by == "Priya"


# --- review view ------------------------------------------------------------

def test_render_review_shows_three_records_side_by_side():
    text = render_review(_queue())
    assert "EXCEPTION QUEUE" in text
    assert "PO-2026-0001/BOLT-M8" in text
    assert "item master" in text
    assert "purchase order" in text
    assert "goods receipt" in text
    assert "invoice" in text
    assert "price_drift" in text
    assert "(none)" in text  # no decisions recorded yet


def test_render_review_reflects_a_recorded_decision():
    queue = _queue()
    queue.record_decision("PO-2026-0001/BOLT-M8", "approve", "Ken",
                          decided_at=FIXED_AT)
    text = render_review(queue)
    assert "approve by Ken" in text


def test_render_review_survives_a_partial_recommendation():
    # A hand-edited queue file may carry a half-finished recommendation; the
    # review view degrades to placeholders instead of crashing.
    queue = _queue()
    queue.entries[0].recommendation = {"kind": "qty_correction"}
    text = render_review(queue)
    assert "[qty_correction] target=unknown" in text


def test_render_review_ignores_a_non_dict_recommendation():
    queue = _queue()
    queue.entries[0].recommendation = "not a dict"
    text = render_review(queue)  # must not raise
    assert "recommend" not in text
