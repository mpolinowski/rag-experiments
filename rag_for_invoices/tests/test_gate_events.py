"""P4.3 — gate_events audit: every guardrail decision recorded and queryable.

A verdict is a decision, not an accident. Each record carries who (the
chat session id, or the inbox image path on the ingestion seams), the
gated text, the gate, the verdict, and the rail / reason / model.
Sinks, in order:

    1. event log JSONL     (offline append — survives a restart)
    2. Langfuse event      (operator dashboard — fail-soft)
    3. SQLite gate_events  (CLI ``gate-audit`` + MCP ``query_gate_events``)

Each sink degrades independently, and none of them can block the
ingest/chat cycle — the guardrail verdict itself stays decisive. All
paths here run offline: no nemoguardrails import (the autouse
``rails_off`` short-circuits the real gates; the blocked paths use
direct ``GateDecision`` doubles), no Ollama, Langfuse faked at
``_get_client`` — and the fail-soft behavior is proven by
construction, not by faith.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from fastmcp.client import Client, FastMCPTransport
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import rag_for_invoices
from rag_for_invoices import agent, gate_audit, guardrails, observability
from rag_for_invoices import langfuse_integration as lf
from rag_for_invoices import server
from rag_for_invoices.config import load_config
from rag_for_invoices.ingestion import invoice_html, invoice_json, loop


class _FakeClient:
    """Just enough of the Langfuse client for the gate-event sink.

    ``create_event(**kwargs)`` appends to ``events`` (or raises
    ``event_error``); ``update_current_observation`` is a no-op so the
    module-level scope functions stay quiet under the ``rails_off`` /
    keyless conditions the autouse fixtures produce.
    """

    def __init__(self, events: list | None = None, event_error: Exception | None = None):
        self.events = events if events is not None else []
        self.event_error = event_error
        self.observation_updates: list = []

    def update_current_observation(self, *_args, **_kwargs):
        self.observation_updates.append(_kwargs)

    def create_event(self, **kwargs):
        if self.event_error is not None:
            raise self.event_error
        self.events.append(kwargs)


class _NStateStub:
    """A compiled-agent double that streams exactly ``n`` states, the last
    one carrying the final answer — the stream_mode="values" shape
    chat() consumes (copied from tests/test_agent.py)."""

    def __init__(self, n_states: int, final: str = "done") -> None:
        self._n = n_states
        self._final = final

    def stream(self, input_, config, stream_mode="values"):
        for i in range(self._n):
            content = self._final if i == self._n - 1 else f"intermediate {i}"
            yield {"messages": [AIMessage(content=content)]}


class ScriptedModel(BaseChatModel):
    """One scripted AIMessage per agent-loop iteration — self-contained
    copy of the double in tests/test_agent_stream.py."""

    script: list

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if not self.script:
            raise AssertionError("agent loop made one more LLM call than scripted")
        out = self.script.pop(0)
        return ChatResult(generations=[ChatGeneration(message=out)])

    @property
    def _llm_type(self) -> str:
        return "stream-scripted-fake"

    def bind_tools(self, tools, **kwargs):
        return self


def _kinds(events) -> list[str]:
    return [e.kind for e in events]


# -- the SQLite audit table ----------------------------------------------------


class TestStore:
    def test_record_then_query_round_trips_all_fields(self, storage):
        row_id = storage.sqlite().record_gate_event(
            who="sess-77",
            gate="ingestion",
            verdict="blocked",
            rail="pii",
            reason="customer PII in the extraction",
            text="Acme Corp, 42 Rue de Rivoli, Paris",
            model="qwen3.8:latest",
        )
        assert isinstance(row_id, int) and row_id >= 1

        rows = storage.sqlite().query_gate_events()
        assert len(rows) == 1
        row = rows[0]
        assert row["id"] == row_id
        assert row["who"] == "sess-77"
        assert row["gate"] == "ingestion"
        assert row["verdict"] == "blocked"
        assert row["rail"] == "pii"
        assert row["reason"] == "customer PII in the extraction"
        # the gated text is stored verbatim — the record the gate saw it
        assert row["text_excerpt"] == "Acme Corp, 42 Rue de Rivoli, Paris"
        assert row["model"] == "qwen3.8:latest"
        assert row["created_at"]  # UTC iso, filled by the store


    def test_query_empty_store_returns_empty_list(self, storage):
        assert storage.sqlite().query_gate_events() == []


    def test_filters_are_exact_and_combined_with_and(self, storage):
        s = storage.sqlite()
        s.record_gate_event(who="sess-a", gate="query", verdict="blocked", rail="pii")
        s.record_gate_event(who="sess-a", gate="output", verdict="allowed")
        s.record_gate_event(who="sess-b", gate="query", verdict="blocked", rail="code")

        assert [r["gate"] for r in s.query_gate_events(who="sess-a")] == ["output", "query"]
        assert [r["rail"] for r in s.query_gate_events(gate="query")] == ["code", "pii"]
        assert [r["verdict"] for r in s.query_gate_events(verdict="allowed")] == ["allowed"]
        # AND, not OR: sess-a has no output-blocked row
        assert s.query_gate_events(who="sess-a", verdict="blocked", gate="output") == []
        assert len(s.query_gate_events(who="sess-a", gate="query")) == 1


    def test_query_is_newest_first_and_limit_is_applied(self, storage):
        s = storage.sqlite()
        for i in range(5):
            s.record_gate_event(who=f"w{i}", gate="query", verdict="blocked")
        rows = s.query_gate_events(limit=3)
        assert [r["who"] for r in rows] == ["w4", "w3", "w2"]


    def test_limit_zero_or_garbage_falls_back_to_sane_defaults(self, storage):
        """0 is coerced to 1 (a zero-row audit answer would read as a
        bug), garbage to the 50 default — the caller never gets an
        empty result it didn't ask for."""
        s = storage.sqlite()
        for i in range(5):
            s.record_gate_event(who=f"w{i}", gate="query", verdict="blocked")
        assert len(s.query_gate_events(limit=0)) == 1
        assert len(s.query_gate_events(limit="3")) == 3
        assert len(s.query_gate_events(limit=None)) == 5


# -- gate_audit.record: the fail-soft sink order -------------------------------


class TestRecord:
    def _gate_events(self, event_log: str) -> list[dict]:
        return [e for e in observability.iter_events(event_log) if e["kind"] == "gate_event"]

    def test_record_lands_in_all_three_sinks(self, storage, event_log, monkeypatch):
        fake = _FakeClient()
        monkeypatch.setattr(lf, "_get_client", lambda: fake)

        gate_audit.record(
            who="sess-1",
            gate="output",
            verdict="blocked",
            text="the gated text",
            rail="code",
            reason="code in the answer",
            model="qwen3.8:latest",
        )

        # 1) event log JSONL
        [evt] = self._gate_events(event_log)
        assert evt["who"] == "sess-1"
        assert evt["gate"] == "output"
        assert evt["verdict"] == "blocked"
        assert evt["rail"] == "code"
        assert evt["reason"] == "code in the answer"
        assert evt["model"] == "qwen3.8:latest"
        assert evt["text"] == "the gated text"

        # 2) Langfuse — the exact event the module sends
        assert fake.events == [
            {
                "name": "gate_event",
                "input": {"who": "sess-1", "gate": "output", "text": "the gated text"},
                "output": {"verdict": "blocked", "rail": "code", "reason": "code in the answer",
                           "model": "qwen3.8:latest"},
            }
        ]

        # 3) SQLite
        [row] = storage.sqlite().query_gate_events()
        assert row["who"] == "sess-1" and row["gate"] == "output" and row["verdict"] == "blocked"

    def test_langfuse_failure_is_swallowed_and_the_rest_still_lands(
        self, storage, event_log, monkeypatch, caplog
    ):
        """Sink 2 fails → the record still reaches sink 1 and sink 3, with a
        WARNING for the operator and no exception into the chat cycle."""
        fake = _FakeClient(event_error=RuntimeError("langfuse down"))
        monkeypatch.setattr(lf, "_get_client", lambda: fake)

        gate_audit.record(
            who="sess-2", gate="query", verdict="blocked", text="q", rail="pii", reason="r"
        )

        assert "Langfuse gate event (gate=query)" in caplog.text
        assert caplog.records and any(
            r.levelname == "WARNING" and "gate=query" in r.getMessage() for r in caplog.records
        )
        assert len(self._gate_events(event_log)) == 1
        assert len(storage.sqlite().query_gate_events()) == 1

    def test_store_failure_is_swallowed_and_the_log_still_lands(
        self, storage, event_log, monkeypatch, caplog
    ):
        """Sink 3 fails → JSONL + Langfuse still carry the verdict; an ERROR
        names the gate so the missing row is findable in the operator log."""

        def _raise(*_a, **_k):
            raise RuntimeError("db down")

        # the conftest factory hands out this same instance — patch both the
        # instance method and the factory's target so no path slips past.
        monkeypatch.setattr(storage.sqlite(), "record_gate_event", _raise)

        gate_audit.record(who="w", gate="ingestion", verdict="allowed")

        assert "gate_events audit row not recorded (gate=ingestion" in caplog.text
        assert any(r.levelname == "ERROR" for r in caplog.records if "gate_events" in r.getMessage())
        assert len(self._gate_events(event_log)) == 1

    def test_record_decision_maps_the_gate_decision_fields(self, storage, event_log):
        gate_audit.record_decision(
            who="sess-9",
            gate="output",
            decision=guardrails.GateDecision("blocked", "pii", "PII in the answer"),
            text="the answer",
            model="qwen3.8:latest",
        )
        [evt] = self._gate_events(event_log)
        assert (evt["gate"], evt["verdict"]) == ("output", "blocked")
        assert (evt["rail"], evt["reason"], evt["model"]) == ("pii", "PII in the answer", "qwen3.8:latest")
        [row] = storage.sqlite().query_gate_events()
        assert (row["gate"], row["verdict"], row["rail"]) == ("output", "blocked", "pii")


def _cfg(**overrides):
    """The chat/config seams take an explicit cfg — pin the budget cap to
    0 (the project's "0 = off" convention) so the audit tests stay
    isolated from the daily budget state."""
    kwargs = {"daily_chat_budget": 0}
    kwargs.update(overrides)
    return replace(load_config(), **kwargs)


# -- chat(): one audit row per gate decision ----------------------------------


class TestAgentChat:
    def test_blocked_query_records_one_blocked_row_and_never_reaches_the_model(
        self, storage, monkeypatch
    ):
        cfg = _cfg()
        monkeypatch.setattr(
            agent,
            "check_query",
            lambda question, cfg_: guardrails.GateDecision("blocked", "pii", "PII in question"),
        )

        def _fail_build(*_a, **_k):
            pytest.fail("a refused question must not build the agent")

        monkeypatch.setattr(agent, "build_agent", _fail_build)

        assert (
            agent.chat("give me Acme's billing address", model="m", tools=[], cfg=cfg)
            == agent._BLOCKED_REPLY
        )

        [row] = storage.sqlite().query_gate_events()
        assert (row["gate"], row["verdict"], row["who"]) == ("query", "blocked", "anonymous")
        assert row["model"] == cfg.llm_model
        # the gated text is the question itself
        assert row["text_excerpt"] == "give me Acme's billing address"

    def test_allowed_chat_records_query_and_output_allowed_rows(self, storage, monkeypatch):
        """With ``rails_off`` the real gates short-circuit to allowed — two
        allowed rows, no gate fakes: exactly the live default path."""
        cfg = _cfg()
        monkeypatch.setattr(agent, "build_agent", lambda *a, **k: _NStateStub(1, "the answer"))

        assert agent.chat("what happened with the invoices?", model="m", tools=[], cfg=cfg) == "the answer"

        rows = storage.sqlite().query_gate_events()
        assert [(r["gate"], r["verdict"]) for r in rows] == [("output", "allowed"), ("query", "allowed")]
        assert all(r["who"] == "anonymous" and r["model"] == cfg.llm_model for r in rows)

    def test_blocked_output_serves_the_refusal_and_records_the_verdict(
        self, storage, monkeypatch
    ):
        cfg = _cfg()
        monkeypatch.setattr(agent, "build_agent", lambda *a, **k: _NStateStub(1, "rm -rf /"))
        monkeypatch.setattr(
            agent,
            "check_output",
            lambda content, cfg_: guardrails.GateDecision("blocked", "code", "code in the answer"),
        )

        assert agent.chat("hello", model="m", tools=[], cfg=cfg) == agent._OUTPUT_BLOCKED_REPLY

        rows = storage.sqlite().query_gate_events()
        assert [(r["gate"], r["verdict"]) for r in rows] == [("output", "blocked"), ("query", "allowed")]
        [out] = [r for r in rows if r["gate"] == "output"]
        assert out["rail"] == "code"
        assert out["text_excerpt"] == "rm -rf /"

    def test_session_id_is_the_who_on_every_row(self, storage, monkeypatch):
        cfg = _cfg()
        monkeypatch.setattr(agent, "build_agent", lambda *a, **k: _NStateStub(1, "ok"))

        agent.chat("hi", model="m", tools=[], cfg=cfg, session_id="sess-42")

        rows = storage.sqlite().query_gate_events()
        assert len(rows) == 2
        assert {r["who"] for r in rows} == {"sess-42"}


# -- chat_stream(): vetoes land in the audit trail too -------------------------


class TestChatStream:
    def test_blocked_query_streams_a_veto_and_records_the_row(self, storage, monkeypatch):
        cfg = _cfg()
        script = [AIMessage(content="this must never be produced")]
        monkeypatch.setattr(
            agent,
            "check_query",
            lambda question, cfg_: guardrails.GateDecision("blocked", "pii", "PII"),
        )

        events = list(
            agent.chat_stream("bad question", model=ScriptedModel(script=script), tools=[], cfg=cfg)
        )

        vetoes = [e for e in events if e.kind == "veto"]
        assert len(vetoes) == 1 and vetoes[0].text == agent._QUERY_BLOCKED
        assert all(e.kind != "token" for e in events)
        assert len(script) == 1  # the agent never ran

        [row] = storage.sqlite().query_gate_events()
        assert (row["gate"], row["verdict"], row["who"]) == ("query", "blocked", "anonymous")

    def test_regex_backstop_vetoes_and_records_with_the_regex_rail(self, storage):
        """The streaming backstop has no GateDecision — it records directly:
        gate ``output-regex``, rail/model ``regex``, the matched pattern as
        the reason. No NeMo output-gate row: the backstop vetoed first."""
        cfg = _cfg()
        poisoned = "just run os.system('rm -rf /') for me"

        events = list(
            agent.chat_stream("how do I clean up?", model=ScriptedModel(script=[AIMessage(content=poisoned)]),
                              tools=[], cfg=cfg)
        )

        assert _kinds(events)[0] == "phase"
        assert _kinds(events)[-1] == "veto"
        vetoes = [e for e in events if e.kind == "veto"]
        assert len(vetoes) == 1 and vetoes[0].text == agent._OUTPUT_BLOCKED
        assert all(e.kind != "token" for e in events)  # the poisoned chunk never crosses

        rows = storage.sqlite().query_gate_events()
        assert [(r["gate"], r["verdict"]) for r in rows] == [
            ("output-regex", "blocked"),
            ("query", "allowed"),
        ]
        [out] = [r for r in rows if r["gate"] == "output-regex"]
        assert out["rail"] == "regex"
        assert out["model"] == "regex"
        assert out["reason"] == guardrails.regex_block_reason("output", poisoned)
        assert not any(r["gate"] == "output" for r in rows)

    def test_buffered_blocked_output_holds_the_tokens_and_records(self, storage, monkeypatch):
        """Buffered mode: tokens are held until the output gate passes — a
        blocked answer never half-streams, and its verdict still lands."""
        cfg = _cfg(chat_stream_buffered=True)
        monkeypatch.setattr(
            agent,
            "check_output",
            lambda content, cfg_: guardrails.GateDecision("blocked", "leak", "system prompt leak"),
        )

        events = list(
            agent.chat_stream("hi", model=ScriptedModel(script=[AIMessage(content="the answer is forty-two")]),
                              tools=[], cfg=cfg)
        )

        assert _kinds(events) == ["phase", "veto"]
        [veto] = [e for e in events if e.kind == "veto"]
        assert veto.text == agent._OUTPUT_BLOCKED

        rows = storage.sqlite().query_gate_events()
        assert [(r["gate"], r["verdict"]) for r in rows] == [("output", "blocked"), ("query", "allowed")]
        [out] = [r for r in rows if r["gate"] == "output"]
        assert out["rail"] == "leak" and out["text_excerpt"] == "the answer is forty-two"


# -- the ingestion seam: who is the image path --------------------------------


INBOX = Path(rag_for_invoices.__file__).resolve().parent / "inbox"
GOOD_PAYLOAD = {
    "invoice_number": "INV-2026-0042",
    "invoice_date": "2026-04-14",
    "currency": "EUR",
    "bill_from": {"name": "ACME GmbH", "address": "Industriestraße 1",
                  "email": "billing@acme.example"},
    "bill_to": {"name": "Nordwind Logistik", "address": "Hafenweg 7"},
    "line_items": [
        {"description": f"Line {i + 1}", "quantity": 1, "unit": "hour",
         "unit_price": 900.0, "amount": 900.0}
        for i in range(8)
    ],
    "subtotal": 7200.0,
    "total": 7200.0,
}


def _copy_images(inbox: Path, names: list[str]) -> None:
    inbox.mkdir(exist_ok=True)
    for name in names:
        (inbox / name).write_bytes((INBOX / name).read_bytes())


def _mock_generate(monkeypatch):
    """OCR faked at the ``generate`` seam — one good payload for everything
    (the dispatch-on-base64 variant in tests/test_inbox_outbox.py is for
    multi-role batches; here every image plays "good")."""

    def fake(prompt: str, b64: str) -> str:
        return json.dumps(GOOD_PAYLOAD, ensure_ascii=False)

    monkeypatch.setattr(invoice_html, "generate", fake)
    monkeypatch.setattr(invoice_json, "generate", fake)


def _gate(monkeypatch, **kw):
    monkeypatch.setattr(loop, "check_ingestion", lambda text: guardrails.GateDecision(**kw))


class TestIngestionSeam:
    def test_allowed_extraction_records_the_ingestion_row(self, store, storage, tmp_path, monkeypatch):
        inbox = tmp_path / "inbox"
        outbox = tmp_path / "outbox"
        outbox.mkdir()
        _copy_images(inbox, ["invoice1.jpg"])
        _mock_generate(monkeypatch)
        _gate(monkeypatch, verdict="allowed", rail=None, reason="rails disabled")

        report = loop.process_inbox(inbox, outbox, store)
        assert report["processed"] == 1
        assert report["errors"] == []
        result = report["results"][0]
        assert result["row_id"] is not None
        assert result["chunks"] >= 1

        [row] = storage.sqlite().query_gate_events()
        assert (row["gate"], row["verdict"]) == ("ingestion", "allowed")
        # who, on this seam, is the image itself
        assert row["who"] == str(inbox / "invoice1.jpg")
        assert row["model"] == load_config().llm_model
        # the gated text is the winning extraction — verbatim
        assert row["text_excerpt"] == Path(result["markdown_path"]).read_text()
        assert "INV-2026-0042" in row["text_excerpt"]

    def test_blocked_extraction_records_the_row_but_writes_no_stores(
        self, store, storage, tmp_path, monkeypatch
    ):
        inbox = tmp_path / "inbox"
        outbox = tmp_path / "outbox"
        outbox.mkdir()
        _copy_images(inbox, ["invoice1.jpg"])
        _mock_generate(monkeypatch)
        _gate(monkeypatch, verdict="blocked", rail="pii", reason="PII in the extraction")

        report = loop.process_inbox(inbox, outbox, store)
        assert report["processed"] == 1
        assert report["errors"] == []  # blocked is data, not an error
        result = report["results"][0]
        assert result["extraction_status"] == "GUARDRAIL_BLOCKED"

        [row] = storage.sqlite().query_gate_events()
        assert (row["gate"], row["verdict"], row["rail"]) == ("ingestion", "blocked", "pii")
        assert row["who"] == str(inbox / "invoice1.jpg")
        assert row["reason"] == "PII in the extraction"
        # the verdict is recorded, the stores are not: zero store writes
        assert storage.sqlite().get_by_image_path(inbox / "invoice1.jpg") is None
        assert list(storage.sqlite().all_rows()) == []
        assert storage.chroma().collection_count() == 0


# -- the MCP query tool --------------------------------------------------------


class TestMcpTool:
    def _call(self, tool_name: str, **kwargs) -> dict:
        """One in-process client session -> call_tool -> the JSON data block
        (copied from tests/test_mcp_server.py)."""
        import asyncio

        async def _run():
            async with Client(FastMCPTransport(server.mcp)) as client:
                result = await client.call_tool(tool_name, kwargs)
            assert not result.is_error, [getattr(c, "text", "") for c in result.content or []]
            return result.data

        return asyncio.run(_run())

    def test_query_gate_events_returns_newest_first_with_filters(self, storage):
        s = storage.sqlite()
        s.record_gate_event(who="sess-a", gate="query", verdict="blocked", rail="pii")
        s.record_gate_event(who="sess-b", gate="output", verdict="allowed")
        s.record_gate_event(who="sess-c", gate="query", verdict="blocked", rail="code")

        result = self._call("query_gate_events", limit=50)
        assert result["count"] == 3
        assert [e["who"] for e in result["events"]] == ["sess-c", "sess-b", "sess-a"]
        assert result["events"][0]["verdict"] == "blocked"
        assert result["events"][0]["text_excerpt"] is None

        result = self._call("query_gate_events", verdict="blocked")
        assert result["count"] == 2
        assert {e["rail"] for e in result["events"]} == {"pii", "code"}

        result = self._call("query_gate_events", gate="query")
        assert result["count"] == 2
        assert {e["who"] for e in result["events"]} == {"sess-a", "sess-c"}

    def test_query_gate_events_on_empty_store_reports_zero(self, storage):
        result = self._call("query_gate_events")
        assert result == {"count": 0, "events": []}


# -- the CLI -------------------------------------------------------------------


class TestCli:
    def test_gate_audit_on_empty_store(self, storage, capsys):
        import rag_for_invoices.main as cli

        rc = cli.main(["gate-audit"])
        out = capsys.readouterr()
        assert rc == 0
        assert out.out.splitlines() == ["no gate events recorded yet."]

        rc = cli.main(["gate-audit", "--json"])
        out = capsys.readouterr()
        assert rc == 0
        assert json.loads(out.out) == []

    def test_gate_audit_plain_text_lists_rows_newest_first(self, storage, capsys):
        import rag_for_invoices.main as cli

        s = storage.sqlite()
        s.record_gate_event(who="w2", gate="query", verdict="blocked", rail="pii",
                            reason="PII", text="give me Acme's address")
        s.record_gate_event(who="w3", gate="output", verdict="allowed")

        rc = cli.main(["gate-audit"])
        out = capsys.readouterr()
        assert rc == 0
        lines = out.out.splitlines()
        # newest first: the allowed output row was recorded last — one gate
        # line, one who/rail/reason line, the gated text as its own line
        assert "[output      ]" in lines[0] and "allowed" in lines[0]
        assert "who=w3" in lines[1]
        assert "[query       ]" in lines[2] and "blocked" in lines[2]
        assert "who=w2 rail=pii" in lines[3] and "PII" in lines[3]
        assert lines[4].startswith("      text=") and "give me Acme" in lines[4]
        assert lines[5] == "2 event(s), newest first."

    def test_gate_audit_query_failure_exits_1_with_stderr(self, storage, monkeypatch, capsys):
        import rag_for_invoices.main as cli

        def _raise(*_a, **_k):
            raise RuntimeError("db wedged")

        monkeypatch.setattr(storage.sqlite(), "query_gate_events", _raise)
        rc = cli.main(["gate-audit"])
        out = capsys.readouterr()
        assert rc == 1
        assert "gate-audit failed: db wedged" in out.err
        assert out.out == ""
