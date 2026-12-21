"""P0 gate: the CLI runs end-to-end offline and reports without writing anything."""

import json
import shutil
from pathlib import Path

from erp_p2p_reconciliation_agent.cli import main

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "demo"
FIXTURES = str(FIXTURES_DIR)
SIGNOFF_SHEET = str(FIXTURES_DIR / "signoff.json")
INVENTORY_FIXTURES = str(
    Path(__file__).resolve().parents[1] / "fixtures" / "inventory")


def test_cli_json_report(capsys):
    rc = main([FIXTURES, "--json"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dataset"]["parse_errors"] == []
    assert report["summary"] == {"passed": 2, "held": 4, "open": 1, "orphans": 1}


def test_cli_text_report(capsys):
    rc = main([FIXTURES])
    assert rc == 0
    out = capsys.readouterr().out
    assert "HELD" in out and "PASS" in out and "OPEN" in out
    assert "price_drift" in out and "short_ship" in out
    assert "read-only" in out


def test_cli_missing_dir_exits_2(capsys):
    rc = main(["/no/such/fixtures/dir"])
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_cli_tolerances_are_configurable(capsys):
    # With a 10% price tolerance, the 0.16-vs-0.15 BOLT drift no longer fires.
    rc = main([FIXTURES, "--json", "--price-tolerance", "0.10"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    bolt = next(v for v in report["verdicts"]
                if v["po_id"] == "PO-2026-0001" and v["sku"] == "BOLT-M8")
    assert bolt["status"] == "pass"


def test_cli_invalid_tolerances_exit_2(capsys):
    # Tolerances are declared business rules: a negative tolerance would hold
    # every line (including perfect matches), and NaN/sNaN/Infinity would
    # crash the matcher's Decimal comparisons or silently disable them.
    # Usage error, exit 2, before anything runs.
    for flag, value in [("--qty-tolerance", "-1"),
                        ("--price-tolerance", "NaN"),
                        ("--price-tolerance", "sNaN"),
                        ("--price-tolerance", "Infinity"),
                        ("--price-tolerance", "-0.01")]:
        rc = main([FIXTURES, flag, value])
        assert rc == 2, f"{flag} {value} should be a usage error"
    assert "error:" in capsys.readouterr().err


def test_cli_parse_errors_exit_nonzero(tmp_path, capsys):
    # The report still prints in full, but a dataset that failed to load is
    # not a clean run: exit non-zero so automation notices. An all-zero report
    # must never masquerade as success.
    dest = tmp_path / "fixtures"
    shutil.copytree(FIXTURES_DIR, dest)
    items = json.loads((dest / "items.json").read_text())
    items.append({"sku": "BAD", "description": "x", "base_uom": "box",
                  "pack_size": 5, "unit_price": 1.0})
    (dest / "items.json").write_text(json.dumps(items))
    rc = main([str(dest), "--json"])
    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    assert report["dataset"]["parse_errors"] != []  # the report still prints


def test_cli_review_renders_the_exception_queue(capsys):
    rc = main([FIXTURES, "--review"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "EXCEPTION QUEUE" in out
    assert "item master" in out and "purchase order" in out
    assert "goods receipt" in out and "invoice" in out
    assert "read-only" in out


def test_cli_queue_file_persists_the_queue(tmp_path, capsys):
    queue_file = tmp_path / "queue.json"
    rc = main([FIXTURES, "--queue-file", str(queue_file)])
    assert rc == 0
    assert "queue persisted" in capsys.readouterr().out
    data = json.loads(queue_file.read_text())
    assert len(data["entries"]) == 5  # 4 held lines + 1 orphan GR


def test_cli_queue_file_works_with_json_report(tmp_path, capsys):
    # JSON goes to stdout untouched; the queue file is the side artifact.
    queue_file = tmp_path / "queue.json"
    rc = main([FIXTURES, "--json", "--queue-file", str(queue_file)])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["held"] == 4
    assert queue_file.exists()


# --- P4: batch metrics --------------------------------------------------------

def test_cli_text_report_includes_batch_metrics(capsys):
    rc = main([FIXTURES])
    out = capsys.readouterr().out
    assert "batch metrics" in out
    assert "exception rate" in out
    assert "(assumed)" in out  # the effort figure is labeled, not smuggled in


def test_cli_json_report_carries_the_metrics_block(capsys):
    rc = main([FIXTURES, "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["metrics"]["lines"] == {
        "total": 7, "passed": 2, "held": 4, "open": 1, "orphans": 1,
        "fully_matched": 6,
    }
    assert report["metrics"]["signoff"]["decided"] == 0


# --- P4: the sign-off stub ----------------------------------------------------

def test_cli_signoff_sheet_records_a_decision(tmp_path, capsys):
    sheet = tmp_path / "signoff.json"
    sheet.write_text(json.dumps([
        {"entry_id": "PO-2026-0001/BOLT-M8", "action": "approve",
         "decided_by": "Ken", "note": "supplier confirmed"},
    ]))
    rc = main([FIXTURES, "--review", "--signoff", str(sheet)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "approve by Ken" in out
    assert "sign-off: 1 recorded (1 approve, 0 reject), 4 awaiting review" in out


def test_cli_demo_signoff_sheet_approves_one_hold(capsys):
    # The success demo ships with its sign-off sheet (MISSION.md).
    rc = main([FIXTURES, "--review", "--signoff", SIGNOFF_SHEET])
    assert rc == 0
    out = capsys.readouterr().out
    assert "approve by" in out
    assert "sign-off: 1 recorded" in out


def test_cli_rejected_signoff_sheet_fails_closed(tmp_path, capsys):
    sheet = tmp_path / "signoff.json"
    sheet.write_text(json.dumps([
        {"entry_id": "PO-9999/NOPE", "action": "approve", "decided_by": "Ken"},
    ]))
    rc = main([FIXTURES, "--signoff", str(sheet)])
    assert rc == 1
    assert "sign-off rejected" in capsys.readouterr().err


def test_cli_malformed_signoff_sheet_exits_2(tmp_path, capsys):
    sheet = tmp_path / "signoff.json"
    sheet.write_text("{ this is not json")
    rc = main([FIXTURES, "--signoff", str(sheet)])
    assert rc == 2
    assert "not valid JSON" in capsys.readouterr().err


def test_cli_missing_signoff_sheet_exits_2(tmp_path, capsys):
    rc = main([FIXTURES, "--signoff", str(tmp_path / "nope.json")])
    assert rc == 2
    assert "not found" in capsys.readouterr().err


# --- Lane B feeder: --lane-b (MISSION.md extension #1) -------------------------

LANE_B_DEMO = str(Path(__file__).resolve().parents[1] / "fixtures" / "lane_b_demo")


def test_cli_lane_b_run_replaces_the_invoice_source(capsys):
    rc = main([FIXTURES, "--lane-b", LANE_B_DEMO, "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["dataset"]["parse_errors"] == []
    # Same verdicts as the fixture run: the feeder swaps the SOURCE, not the rules.
    assert report["summary"] == {"passed": 2, "held": 4, "open": 1, "orphans": 1}
    assert report["metrics"]["lines"]["fully_matched"] == 6
    # The fixture invoice source was replaced — say so out loud.
    assert "ignored" in captured.err


def test_cli_lane_b_missing_dir_exits_2(capsys):
    rc = main([FIXTURES, "--lane-b", "/no/such/lane_b"])
    assert rc == 2
    assert "Lane B directory not found" in capsys.readouterr().err


def test_cli_lane_b_empty_dir_warns_and_opens_every_line(tmp_path, capsys):
    rc = main([FIXTURES, "--lane-b", str(tmp_path), "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "no Lane B records" in captured.err
    report = json.loads(captured.out)
    assert report["dataset"]["invoices"] == 0
    # No invoice to match: every PO line is open, nothing passes or holds.
    assert report["summary"] == {"passed": 0, "held": 0, "open": 7, "orphans": 1}


# --- golden: the P2P report wording is pinned -----------------------------------
#
# MISSION extension #4 claims the inventory branch left the P2P report
# byte-identical. This golden pins the console output for fixtures/demo
# (generated from the pre-inventory build): a future wording change must
# update it ON PURPOSE, not as a side effect of touching the shared
# renderer.

_GOLDEN_P2P_TEXT_REPORT = 'erp-p2p-reconcile v0.1.0\ndataset: 4 items, 4 POs, 3 GRs, 3 invoices\n\nverdicts: 2 passed, 4 held, 1 open\n  HELD  PO-2026-0001 BOLT-M8: price_drift\n        price_drift: INV-2026-0001 unit price 0.16 vs PO 0.15\n  HELD  PO-2026-0001 GASKET-BAG: qty_mismatch/short_ship\n        qty_mismatch: received 180 vs ordered 200\n  HELD  PO-2026-0001 CABLE-3M: unit_mismatch\n        unit_mismatch: INV-2026-0001 claims 2 units/case; master pack size is 1\n  HELD  PO-2026-0002 WIDGET-12: missing_gr\n        missing_gr: invoiced but no goods receipt on file\n  PASS  PO-2026-0001 WIDGET-12: matched: ordered 24 = received 24 = billed 24\n  PASS  PO-2026-0003 BOLT-M8: matched: ordered 100 = received 100 = billed 100\n  OPEN  PO-2026-0004 WIDGET-12: no invoice on file; 24 units ordered, 0 received\norphan goods receipts: 1\n  ORPHAN GR-2026-0003 -> PO-2026-0099 (WIDGET-12): PO not found\n\nbatch metrics:\n  lines: 7 total — 2 auto-matched, 4 held, 1 open (no invoice)\n  orphan goods receipts: 1\n  exception rate: 66.7% (4 held of 6 fully-matched lines)\n  held by code: missing_gr 1, price_drift 1, qty_mismatch 1, unit_mismatch 1\n  sign-off: 0 recorded (0 approve, 0 reject), 5 awaiting review\n  effort avoided: 2 auto-matched lines x 5 min (assumed) = 0.17 h\n\nread-only: nothing was posted, written back, or adjusted.\n'


def test_p2p_report_wording_is_pinned(capsys):
    rc = main([FIXTURES])
    assert rc == 0
    assert capsys.readouterr().out == _GOLDEN_P2P_TEXT_REPORT


def test_p2p_json_payload_key_order_is_pinned(capsys):
    """Same claim, machine side: top-level keys, the dataset block and the
    verdict key order must not drift while the inventory branch shares the
    renderers."""
    rc = main([FIXTURES, "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert list(payload) == ["version", "dataset", "summary", "verdicts",
                             "orphans", "metrics"]
    assert list(payload["dataset"]) == [
        "items", "purchase_orders", "goods_receipts", "invoices",
        "parse_errors"]
    assert payload["dataset"] == {
        "items": 4, "purchase_orders": 4, "goods_receipts": 3,
        "invoices": 3, "parse_errors": []}
    assert list(payload["verdicts"][0]) == [
        "po_id", "supplier", "sku", "status", "primary_code", "codes",
        "subtype", "ordered_units", "received_units", "billed_units",
        "detail", "evidence"]


def test_inventory_json_payload_key_order_is_pinned(capsys):
    """The second domain shares the renderers: pin its top-level keys, the
    dataset block and the verdict key order (book_qty / derived_qty /
    counted_units) so a future change to the shared report code can't
    silently reshape inventory output."""
    rc = main([INVENTORY_FIXTURES, "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert list(payload) == ["version", "dataset", "summary", "verdicts",
                             "orphans", "metrics"]
    assert list(payload["dataset"]) == [
        "items", "stock_book_entries", "movements", "cycle_counts",
        "parse_errors"]
    assert payload["dataset"] == {
        "items": 6, "stock_book_entries": 5, "movements": 10,
        "cycle_counts": 5, "parse_errors": []}
    assert list(payload["verdicts"][0]) == [
        "sku", "status", "primary_code", "codes", "subtype",
        "book_qty", "derived_qty", "counted_units", "detail", "evidence"]
    assert list(payload["orphans"][0]) == ["count_id", "sku", "reason"]
