"""Inventory-domain replication (MISSION.md extension #4).

Same discipline as the P2P gold set: every taxonomy code fires on the
fixtures and a test asserts it; multi-defect, precedence and boundary cases
live here in memory, never in the fixtures. The independent re-check
recomputes the ledger arithmetic from the raw fixture JSON sharing no code
path with the loader or the reconciler.
"""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from erp_p2p_reconciliation_agent.cli import _print_report, _report_dict, _verdict_dict
from erp_p2p_reconciliation_agent.config import ReconcileConfig
from erp_p2p_reconciliation_agent.draft import _fallback
from erp_p2p_reconciliation_agent.graph import run_pipeline
from erp_p2p_reconciliation_agent.loader import detect_domain, load_inventory_dataset
from erp_p2p_reconciliation_agent.models import (
    INVENTORY_CODE_PRIORITY,
    CycleCount,
    InventoryDataset,
    Item,
    StockBookEntry,
    StockMovement,
)
from erp_p2p_reconciliation_agent.queue import build_inventory_queue, render_review
from erp_p2p_reconciliation_agent.reconcile import reconcile_inventory
from erp_p2p_reconciliation_agent.report import build_report, render_report

INVENTORY = Path(__file__).resolve().parents[1] / "fixtures" / "inventory"
DEMO = Path(__file__).resolve().parents[1] / "fixtures" / "demo"


@pytest.fixture(scope="module")
def dataset():
    return load_inventory_dataset(INVENTORY)


@pytest.fixture(scope="module")
def result(dataset):
    return reconcile_inventory(dataset, ReconcileConfig())


@pytest.fixture(scope="module")
def verdict_map(result):
    return {v.sku: v for v in result.verdicts}


def _broken_client(messages):
    """The injectable seam fails: every note falls back to its template."""
    raise RuntimeError("endpoint down")


def _write(tmp_path, name, data):
    (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")


# --- the gold set ------------------------------------------------------------
# (sku, status, primary_code, subtype, book_qty, derived_qty, counted_units)

GOLD = {
    "WIDGET-12": ("pass", None, None, 240, 240, 240),
    "BOLT-M8": ("held", "stock_mismatch", "shortage", 500, 500, 495),
    "GASKET-BAG": ("held", "unit_mismatch", None, 200, 200, 160),
    "CABLE-3M": ("held", "ledger_drift", None, 60, 62, 60),
    "PLUG-M10": ("held", "missing_count", None, 165, 165, None),
}


def test_gold_set_verdicts_are_exact(verdict_map):
    for sku, expected in GOLD.items():
        v = verdict_map[sku]
        assert (
            v.status, v.primary_code, v.subtype,
            v.book_qty, v.derived_qty, v.counted_units,
        ) == expected, f"gold mismatch on {sku}"


def test_every_inventory_code_fires_on_the_gold_fixtures(result):
    fired = {code for v in result.verdicts for code in v.codes}
    assert fired == set(INVENTORY_CODE_PRIORITY)


def test_orphan_count_fires_for_untracked_but_mastered_sku(result):
    assert len(result.orphans) == 1
    orphan = result.orphans[0]
    assert (orphan.count_id, orphan.sku) == ("CC-0005", "SPACER-08")
    assert orphan.reason == "SKU not tracked in stock book"


def test_gold_dataset_loads_without_parse_errors(dataset):
    assert dataset.parse_errors == []
    assert len(dataset.items) == 6
    assert len(dataset.stock_book) == 5
    assert len(dataset.movements) == 10
    assert len(dataset.counts) == 5


def test_derived_quantities_recomputed_independently(dataset, verdict_map):
    # Share no code path with the loader or the reconciler: read the raw
    # fixture JSON and recompute opening + Σ receipts − Σ issues by hand.
    book = {e["sku"]: e for e in
            json.loads((INVENTORY / "stock_book.json").read_text())}
    moves = json.loads((INVENTORY / "stock_movements.json").read_text())
    for sku, entry in book.items():
        net = sum(
            m["qty"] if m["kind"] == "receipt" else -m["qty"]
            for m in moves if m["sku"] == sku
        )
        expected = entry["opening_balance"] + net
        assert verdict_map[sku].derived_qty == expected, f"drift on {sku}"


# --- precedence and multi-defect (in memory — never in the fixtures) ---------

def _single_sku_dataset(book_qty, opening, movements, counts, pack_size=10):
    return InventoryDataset(
        items={"MULTI": Item(
            sku="MULTI", description="multi-defect test item",
            base_uom="unit", pack_size=pack_size, unit_price=Decimal("1.00"),
        )},
        stock_book={"MULTI": StockBookEntry(
            sku="MULTI", opening_balance=opening, book_qty=book_qty,
        )},
        movements=movements,
        counts=counts,
        parse_errors=[],
    )


def test_unit_mismatch_outranks_ledger_drift_and_suppresses_count_comparison():
    # Pack claim contradicts the master AND the book contradicts its own
    # ledger: unit_mismatch is primary; the untrustworthy count figure is
    # computed for evidence but never compared against the book.
    ds = _single_sku_dataset(
        book_qty=200, opening=100,
        movements=[StockMovement(
            movement_id="M1", sku="MULTI", kind="receipt", qty=80, ref="R1",
        )],
        counts=[CycleCount(
            count_id="C1", sku="MULTI", counted_qty=2, uom="case",
            units_per_case=40, counted_at="2026-12-20", counted_by="t",
        )],
    )
    v = reconcile_inventory(ds, ReconcileConfig()).verdicts[0]
    assert v.codes == ("unit_mismatch", "ledger_drift")
    assert v.primary_code == "unit_mismatch"
    assert v.subtype is None
    assert v.counted_units == 80  # 2 × 40: evidence only, not compared


def test_overage_subtype_when_count_exceeds_book():
    ds = _single_sku_dataset(
        book_qty=100, opening=100, movements=[],
        counts=[CycleCount(
            count_id="C1", sku="MULTI", counted_qty=110, uom="unit",
            units_per_case=None, counted_at="2026-12-20", counted_by="t",
        )],
    )
    v = reconcile_inventory(ds, ReconcileConfig()).verdicts[0]
    assert v.primary_code == "stock_mismatch"
    assert v.subtype == "overage"


def test_qty_tolerance_allows_small_deviation():
    ds = _single_sku_dataset(
        book_qty=100, opening=100, movements=[],
        counts=[CycleCount(
            count_id="C1", sku="MULTI", counted_qty=103, uom="unit",
            units_per_case=None, counted_at="2026-12-20", counted_by="t",
        )],
    )
    v = reconcile_inventory(ds, ReconcileConfig(qty_tolerance=5)).verdicts[0]
    assert v.status == "pass"


def test_qty_tolerance_still_holds_beyond_it():
    ds = _single_sku_dataset(
        book_qty=100, opening=100, movements=[],
        counts=[CycleCount(
            count_id="C1", sku="MULTI", counted_qty=106, uom="unit",
            units_per_case=None, counted_at="2026-12-20", counted_by="t",
        )],
    )
    v = reconcile_inventory(ds, ReconcileConfig(qty_tolerance=5)).verdicts[0]
    assert v.status == "held"
    assert v.subtype == "overage"


# --- domain detection ---------------------------------------------------------

def test_detect_domain_inventory():
    assert detect_domain(INVENTORY) == "inventory"


def test_detect_domain_p2p():
    assert detect_domain(DEMO) == "p2p"


def test_detect_domain_rejects_a_mixed_directory(tmp_path):
    # Guessing a domain from a mixed directory is how a run silently
    # reconciles the wrong records — it must fail loudly instead.
    (tmp_path / "items.json").write_text("[]", encoding="utf-8")
    (tmp_path / "purchase_orders.json").write_text("[]", encoding="utf-8")
    (tmp_path / "stock_book.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        detect_domain(tmp_path)


def test_missing_inventory_files_are_parse_errors_not_crashes(tmp_path):
    ds = load_inventory_dataset(tmp_path)
    assert len(ds.parse_errors) == 4
    assert all(err.record == "(file)" for err in ds.parse_errors)


# --- loader fail-closed rejections --------------------------------------------

_MASTER = [{"sku": "A", "description": "A", "base_uom": "unit",
            "pack_size": 10, "unit_price": 1.00}]
_BOOK = [{"sku": "A", "opening_balance": 0, "book_qty": 0}]


def test_book_entry_for_unknown_sku_is_rejected(tmp_path):
    _write(tmp_path, "items.json", _MASTER)
    _write(tmp_path, "stock_book.json",
           [{"sku": "GHOST", "opening_balance": 0, "book_qty": 0}])
    _write(tmp_path, "stock_movements.json", [])
    _write(tmp_path, "cycle_counts.json", [])
    ds = load_inventory_dataset(tmp_path)
    assert len(ds.parse_errors) == 1
    assert "not in item master" in ds.parse_errors[0].reason


def test_movement_for_untracked_sku_is_rejected(tmp_path):
    _write(tmp_path, "items.json", _MASTER)
    _write(tmp_path, "stock_book.json", _BOOK)
    _write(tmp_path, "stock_movements.json",
           [{"movement_id": "M1", "sku": "A", "kind": "receipt", "qty": 5,
             "ref": "R1"}])
    # A is mastered but the book entry above tracks it — now a movement for
    # a SKU the stock book does NOT track must be rejected.
    _write(tmp_path, "stock_book.json", [])
    ds = load_inventory_dataset(tmp_path)
    assert any("not tracked in stock book" in e.reason for e in ds.parse_errors)


def test_movement_qty_must_be_a_positive_integer(tmp_path):
    _write(tmp_path, "items.json", _MASTER)
    _write(tmp_path, "stock_book.json", _BOOK)
    _write(tmp_path, "stock_movements.json",
           [{"movement_id": "M1", "sku": "A", "kind": "receipt", "qty": 0,
             "ref": "R1"}])
    _write(tmp_path, "cycle_counts.json", [])
    ds = load_inventory_dataset(tmp_path)
    assert any("positive integer" in e.reason for e in ds.parse_errors)


def test_count_for_sku_outside_the_master_is_rejected(tmp_path):
    _write(tmp_path, "items.json", _MASTER)
    _write(tmp_path, "stock_book.json", _BOOK)
    _write(tmp_path, "stock_movements.json", [])
    _write(tmp_path, "cycle_counts.json",
           [{"count_id": "C1", "sku": "GHOST", "counted_qty": 5,
             "uom": "unit", "counted_at": "2026-12-20", "counted_by": "t"}])
    ds = load_inventory_dataset(tmp_path)
    assert any("not in item master" in e.reason for e in ds.parse_errors)


def test_case_count_requires_a_pack_claim(tmp_path):
    _write(tmp_path, "items.json", _MASTER)
    _write(tmp_path, "stock_book.json", _BOOK)
    _write(tmp_path, "stock_movements.json", [])
    _write(tmp_path, "cycle_counts.json",
           [{"count_id": "C1", "sku": "A", "counted_qty": 2, "uom": "case",
             "counted_at": "2026-12-20", "counted_by": "t"}])
    ds = load_inventory_dataset(tmp_path)
    assert any("units_per_case" in e.reason for e in ds.parse_errors)


def test_unit_count_must_not_carry_a_pack_claim(tmp_path):
    _write(tmp_path, "items.json", _MASTER)
    _write(tmp_path, "stock_book.json", _BOOK)
    _write(tmp_path, "stock_movements.json", [])
    _write(tmp_path, "cycle_counts.json",
           [{"count_id": "C1", "sku": "A", "counted_qty": 5, "uom": "unit",
             "units_per_case": 10, "counted_at": "2026-12-20",
             "counted_by": "t"}])
    ds = load_inventory_dataset(tmp_path)
    assert any("units_per_case" in e.reason for e in ds.parse_errors)


def test_duplicate_count_for_the_same_sku_is_rejected(tmp_path):
    # v1 reconciles ONE count per SKU. A second count is a contradiction
    # with no code to land in, so it is rejected at the gate — never
    # silently dropped in favour of whichever row came first in the file.
    _write(tmp_path, "items.json", _MASTER)
    _write(tmp_path, "stock_book.json", _BOOK)
    _write(tmp_path, "stock_movements.json", [])
    _write(tmp_path, "cycle_counts.json", [
        {"count_id": "C1", "sku": "A", "counted_qty": 5, "uom": "unit",
         "counted_at": "2026-12-20", "counted_by": "t"},
        {"count_id": "C2", "sku": "A", "counted_qty": 7, "uom": "unit",
         "counted_at": "2026-12-20", "counted_by": "t"},
    ])
    ds = load_inventory_dataset(tmp_path)
    assert len(ds.parse_errors) == 1
    assert "duplicate count for sku: A" in ds.parse_errors[0].reason
    # The first count survives; the contradiction is reported, not discarded.
    assert len(ds.counts) == 1


def test_counted_at_must_be_iso8601(tmp_path):
    # Same timestamp discipline as the sign-off sheet's decided_at: a date
    # a human cannot file is a record the loader rejects.
    _write(tmp_path, "items.json", _MASTER)
    _write(tmp_path, "stock_book.json", _BOOK)
    _write(tmp_path, "stock_movements.json", [])
    _write(tmp_path, "cycle_counts.json",
           [{"count_id": "C1", "sku": "A", "counted_qty": 5, "uom": "unit",
             "counted_at": "last tuesday", "counted_by": "t"}])
    ds = load_inventory_dataset(tmp_path)
    assert any("ISO-8601" in e.reason for e in ds.parse_errors)


# --- queue ---------------------------------------------------------------------

def test_build_inventory_queue_shape(dataset, result):
    queue = build_inventory_queue(result)
    assert {e.entry_id for e in queue.entries} == {
        "STK/BOLT-M8", "STK/CABLE-3M", "STK/GASKET-BAG", "STK/PLUG-M10",
        "CC-0005",
    }
    assert {e.kind for e in queue.entries} == {"stock_hold", "orphan_count"}


def test_pass_sku_never_enters_the_queue(result):
    queue = build_inventory_queue(result)
    assert all(e.sku != "WIDGET-12" for e in queue.entries)


def test_render_review_inventory_header(dataset, result):
    text = render_review(build_inventory_queue(result))
    assert "4 stock holds, 1 orphan cycle counts" in text
    assert "STK/BOLT-M8" in text
    assert "item master  : BOLT-M8" in text
    # A missing count renders as the finding, not as a blank line.
    assert "(none — this is the finding)" in text


# --- draft fallback wording ----------------------------------------------------

def test_stock_hold_fallback_cites_the_stock_records(result):
    queue = build_inventory_queue(result)
    hold = next(e for e in queue.entries if e.kind == "stock_hold")
    note = _fallback(hold, "endpoint down")
    assert "item master, stock book, movement log and cycle-count records" \
        in note.note


def test_orphan_count_fallback_and_inventory_suggestions(result):
    queue = build_inventory_queue(result)
    orphan = next(e for e in queue.entries if e.kind == "orphan_count")
    note = _fallback(orphan, "endpoint down")
    assert "cycle-count reference" in note.note
    # The suggestion names what to do; it lives on suggested_action, not the note.
    assert "stock book entry" in note.suggested_action

    drift = next(e for e in queue.entries if e.primary_code == "ledger_drift")
    note = _fallback(drift, "endpoint down")
    assert "Reconcile the stock book against the movement log" \
        in note.suggested_action


# --- report and CLI payloads ----------------------------------------------------

def test_build_report_inventory_dataset_block(dataset, result):
    report = build_report(dataset, result, build_inventory_queue(result))
    assert report["dataset"]["stock_book_entries"] == 5
    assert report["dataset"]["movements"] == 10
    assert report["dataset"]["cycle_counts"] == 5
    assert "purchase_orders" not in report["dataset"]
    text = render_report(report)
    assert "stock records: 5 total" in text
    assert "orphan cycle counts: 1" in text


def test_report_dict_inventory_shape(result, dataset):
    payload = _report_dict(result, dataset)
    assert set(payload["dataset"]) == {
        "items", "stock_book_entries", "movements", "cycle_counts",
        "parse_errors",
    }
    assert payload["orphans"][0]["count_id"] == "CC-0005"


def test_verdict_dict_stock_shape(verdict_map):
    d = _verdict_dict(verdict_map["BOLT-M8"])
    assert {"book_qty", "derived_qty", "counted_units"} <= set(d)
    assert "po_id" not in d
    assert "ordered_units" not in d


def test_print_report_inventory_branch(verdict_map, result, dataset, capsys):
    _print_report(result, dataset)
    out = capsys.readouterr().out
    assert "5 stock book entries, 10 movements, 5 cycle counts" in out
    assert "HELD  BOLT-M8: stock_mismatch/shortage" in out
    assert "PASS  WIDGET-12" in out
    assert "ORPHAN CC-0005 -> SPACER-08" in out


# --- evidence ------------------------------------------------------------------

def test_evidence_carries_all_three_representations(verdict_map):
    ev = verdict_map["BOLT-M8"].evidence
    assert ev["item"]["sku"] == "BOLT-M8"
    assert ev["stock_book"]["book_qty"] == 500
    assert ev["stock_book"]["opening_balance"] == 480
    assert ev["derived_qty"] == 500
    assert len(ev["movements"]) == 2
    assert ev["cycle_count"]["count_id"] == "CC-0002"


def test_missing_count_attaches_as_none_in_evidence(verdict_map):
    assert verdict_map["PLUG-M10"].evidence["cycle_count"] is None


# --- the graph: one machine, both domains ---------------------------------------

def test_inventory_pipeline_runs_end_to_end():
    state = run_pipeline(INVENTORY)
    assert state.get("error") is None
    assert state["domain"] == "inventory"
    assert state["report"]["lines"]["passed"] == 1
    assert state["report"]["lines"]["held"] == 4
    assert state["report"]["lines"]["orphans"] == 1
    assert len(state["queue"]) == 5


def test_inventory_pipeline_falls_back_when_draft_endpoint_down():
    state = run_pipeline(INVENTORY, draft_client=_broken_client)
    assert state.get("error") is None
    assert state["report"]["drafts"]["total"] == 5
    assert state["report"]["drafts"]["fallback"] == 5


def test_inventory_signoff_records_decisions():
    sheet = json.loads((INVENTORY / "signoff.json").read_text())
    state = run_pipeline(INVENTORY, decisions=sheet)
    assert state.get("error") is None
    assert len(state["applied"]) == 2
    assert state["report"]["signoff"]["undecided"] == 3


def test_rejected_signoff_sheet_records_nothing():
    sheet = [
        {"entry_id": "STK/BOLT-M8", "action": "approve", "decided_by": "K"},
        {"entry_id": "STK/NOPE", "action": "approve", "decided_by": "K"},
    ]
    state = run_pipeline(INVENTORY, decisions=sheet)
    assert state.get("error") is not None