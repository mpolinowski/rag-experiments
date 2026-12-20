"""P0 gate: the CLI runs end-to-end offline and reports without writing anything."""

import json
from pathlib import Path

from erp_p2p_reconciliation_agent.cli import main

FIXTURES = str(Path(__file__).resolve().parents[1] / "fixtures" / "demo")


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
