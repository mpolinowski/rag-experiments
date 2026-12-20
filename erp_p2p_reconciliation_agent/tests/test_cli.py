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
