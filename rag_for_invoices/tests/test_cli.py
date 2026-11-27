"""P8 — the CLI.

Drives ``main.main()`` with a pinned argv; the two external seams are
monkeypatched at the source modules (``agent.chat`` for the LLM side,
``server.process_inbox`` for the batch side), so no Ollama and no real
inbox is ever touched.

Covered:
    * chat: answer on stdout, exit 0, question forwarded
    * chat: --session forwarded as session_id
    * chat: agent failure -> stderr message, exit 1
    * process-inbox: human-readable report on stdout, exit 0
    * process-inbox --json: raw JSON report (parseable and complete)
    * process-inbox: per-image crashes -> report still printed, exit 1
    * process-inbox: missing inbox -> exit 1
    * process-inbox: batch-level exception -> stderr, exit 1
    * no subcommand -> argparse usage error, exit 2
"""

import json

import pytest

import rag_for_invoices.main as cli


def _patch_chat(monkeypatch, **kwargs):
    """Patch ``agent.chat``; returns the fake (records its calls)."""
    calls: dict = {}

    def fake_chat(question, model=None, tools=None, cfg=None, session_id=None):
        calls["question"] = question
        calls["session_id"] = session_id
        for k, v in kwargs.items():
            if k == "exc":
                raise v
            calls[k] = (k, v)
        return kwargs.get("answer", "ok")

    monkeypatch.setattr("rag_for_invoices.agent.chat", fake_chat)
    return calls


def _patch_inbox(monkeypatch, report=None, exc=None):
    def fake_process_inbox():
        if exc is not None:
            raise exc
        return report

    monkeypatch.setattr("rag_for_invoices.server.process_inbox", fake_process_inbox)


SAMPLE_REPORT = {
    "inbox": "/data/inbox",
    "outbox": "/data/outbox",
    "processed": 2,
    "errors": [],
    "results": [
        {
            "image": "/data/inbox/nordwind_0304.jpg",
            "cycle": 3,
            "best_score": 0.81,
            "best": {"attempt": 2, "score": 0.81, "outcome": "SUCCESS", "config": {}},
            "disposition": "outbox",
            "extraction_status": "OK",
            "original_path": "/data/outbox/2026-11-26/nordwind_0304_original.jpg",
            "processed_path": "/data/outbox/2026-11-26/nordwind_0304_processed.jpg",
            "markdown_path": "/data/outbox/2026-11-26/nordwind_0304_invoice.md",
            "row_id": 1,
            "chunks": 4,
        },
        {
            "image": "/data/inbox/broken_1111.jpg",
            "cycle": 7,
            "best_score": 0.0,
            # Failing extractions finalize too — the row exists with ERROR.
            "best": {"attempt": 4, "score": 0.0, "outcome": "ERROR", "config": {}},
            "disposition": "outbox",
            "extraction_status": "ERROR",
            "original_path": "/data/outbox/2026-11-26/broken_1111_original.jpg",
            "processed_path": None,
            "markdown_path": None,
            "row_id": 2,
            "chunks": 0,
        },
    ],
}


def test_chat_prints_answer_on_stdout_and_returns_zero(monkeypatch, capsys):
    calls = _patch_chat(monkeypatch, answer="Nordwind charged 1,200.00 on 2025-03-04.")
    rc = cli.main(["chat", "What did Nordwind charge in March?"])

    out = capsys.readouterr()
    assert rc == 0
    assert out.out == "Nordwind charged 1,200.00 on 2025-03-04.\n"
    assert out.err == ""
    assert calls["question"] == "What did Nordwind charge in March?"
    assert calls["session_id"] is None


def test_chat_forwards_session_id(monkeypatch, capsys):
    calls = _patch_chat(monkeypatch, answer="ok")
    rc = cli.main(["chat", "anything", "--session", "e2e-2026-11-27"])

    assert rc == 0
    assert calls["session_id"] == "e2e-2026-11-27"


def test_chat_failure_reports_to_stderr_and_returns_one(monkeypatch, capsys):
    _patch_chat(monkeypatch, exc=ConnectionError("ollama is not up"))
    rc = cli.main(["chat", "What did Nordwind charge?"])

    out = capsys.readouterr()
    assert rc == 1
    assert out.out == ""
    assert "ollama is not up" in out.err


def test_process_inbox_prints_human_report_and_returns_zero(monkeypatch, capsys):
    _patch_inbox(monkeypatch, report=SAMPLE_REPORT)
    rc = cli.main(["process-inbox"])

    out = capsys.readouterr()
    assert rc == 0
    assert out.err == ""
    assert "processed 2 image(s) from /data/inbox" in out.out
    assert "nordwind_0304.jpg" in out.out
    assert "broken_1111.jpg" in out.out
    assert "row=1" in out.out
    assert "status=ERROR" in out.out  # row-level failures are printed, not hidden


def test_process_inbox_json_flag_prints_raw_report(monkeypatch, capsys):
    _patch_inbox(monkeypatch, report=SAMPLE_REPORT)
    rc = cli.main(["process-inbox", "--json"])

    out = capsys.readouterr()
    assert rc == 0
    parsed = json.loads(out.out)
    assert parsed == SAMPLE_REPORT


def test_process_inbox_with_image_crashes_still_prints_and_returns_one(monkeypatch, capsys):
    report = {
        **SAMPLE_REPORT,
        "processed": 1,
        "errors": [
            {
                "image": "/data/inbox/crashy_0001.jpg",
                "error": "OSError: disk full while writing the enhanced image",
            }
        ],
    }
    _patch_inbox(monkeypatch, report=report)
    rc = cli.main(["process-inbox"])

    out = capsys.readouterr()
    assert rc == 1
    assert "crashy_0001.jpg" in out.out
    assert "disk full" in out.out


def test_process_inbox_json_flag_with_image_crashes_returns_one(monkeypatch, capsys):
    report = {**SAMPLE_REPORT, "errors": [{"image": "/x.jpg", "error": "boom"}]}
    _patch_inbox(monkeypatch, report=report)
    rc = cli.main(["process-inbox", "--json"])

    out = capsys.readouterr()
    assert rc == 1
    assert json.loads(out.out)["errors"] == [{"image": "/x.jpg", "error": "boom"}]


def test_process_inbox_missing_inbox_returns_one(monkeypatch, capsys):
    _patch_inbox(monkeypatch, report={"error": "inbox not found: /data/inbox"})
    rc = cli.main(["process-inbox"])

    out = capsys.readouterr()
    assert rc == 1
    assert "inbox not found" in out.out


def test_process_inbox_batch_exception_reports_to_stderr_and_returns_one(monkeypatch, capsys):
    _patch_inbox(monkeypatch, exc=RuntimeError("ollama died mid-batch"))
    rc = cli.main(["process-inbox"])

    out = capsys.readouterr()
    assert rc == 1
    assert out.out == ""
    assert "ollama died mid-batch" in out.err


def test_missing_subcommand_is_a_usage_error():
    with pytest.raises(SystemExit) as excinfo:
        cli.main([])
    assert excinfo.value.code == 2
