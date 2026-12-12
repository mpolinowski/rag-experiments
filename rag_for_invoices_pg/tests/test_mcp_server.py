"""P4 — MCP server + bridge.

The FastMCP **client session** drives the server tools in-process (no Ollama,
no network): OCR is faked at the ``generate`` seam exactly like P3 (dispatch
on the enhanced image's base64), and ``config.load_config`` is pinned to
``tmp_path`` dirs so the real inbox/outbox/db never move.

Covered:

    * tool list (extraction + retrieval) + JSON input schemas (the agent's
      contract)
    * ``list_invoices`` / ``extract_invoice`` / ``process_inbox`` result
      shapes through a real client session
    * ``run_prompt_test``: the ``testing`` presence gate, per-variant /
      per-question numbers through the real ``evaluate.py`` harness with a
      faked ``agent.chat``, and the fail-soft string paths
    * the bridge: ``build_tools`` args models + sync (``func``) and async
      (``coroutine``) call paths invoking real tool bodies
"""

import base64
import importlib.util
import json
from pathlib import Path

import pytest
import requests
from fastmcp.client import Client, FastMCPTransport

import rag_for_invoices
from rag_for_invoices import agent, bridge, langfuse_integration, server
from rag_for_invoices import config as config_mod
from rag_for_invoices.config import Config
from rag_for_invoices.ingestion import invoice_html, invoice_json, loop
from rag_for_invoices.ingestion.preprocessing.config import PreprocessConfig
from rag_for_invoices.ingestion.preprocessing.engine import (
    encode_image,
    load_image,
    process as real_process,
)

INBOX = Path(rag_for_invoices.__file__).resolve().parent / "inbox"
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Same payloads as P3 (deterministic scores: 1.0 / 0.4667 — passes/fails).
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

PARTIAL_PAYLOAD = {
    "invoice_number": "INV-9001",
    "invoice_date": "2026-05-02",
    "bill_from": {"name": "Inkwell Press"},
    "bill_to": "ERROR",
    "line_items": [
        {"description": f"Line {i + 1}", "quantity": 1, "unit": "hour",
         "unit_price": 100.0, "amount": 100.0}
        for i in range(8)
    ],
    "total": "ERROR",
}


# -- fakes --------------------------------------------------------------------


def _attempt_configs(count: int) -> list[PreprocessConfig]:
    """The knob chain loop.process_inbox actually applies (cumulative)."""
    cfgs = [PreprocessConfig.from_dict(None)]
    cfg = cfgs[0]
    for attempt in range(2, count + 1):
        cfg = cfg.with_overrides(loop.INBOX_KNOB_SCHEDULE[attempt])
        cfgs.append(cfg)
    return cfgs


def _b64_to_kind(inbox: Path, kinds: dict[str, str]) -> dict[str, str]:
    """Map each enhanced image's base64 (what the model sees) to its role."""
    mapping: dict[str, str] = {}
    for name, kind in kinds.items():
        attempts = 1 if kind == "good" else 4
        image = inbox / name
        for cfg in _attempt_configs(attempts):
            data = encode_image(real_process(load_image(image), cfg), image)
            mapping[base64.b64encode(data).decode()] = kind
    return mapping


def _mock_generate_dispatch(monkeypatch, b64_to_kind: dict[str, str]) -> None:
    def fake(prompt: str, b64: str) -> str:
        kind = b64_to_kind.get(b64)
        if kind is None:
            raise AssertionError(
                f"fake OCR saw an unexpected enhanced image (b64 prefix {b64[:24]}…)"
            )
        if kind == "down":
            raise requests.exceptions.ConnectionError("Ollama down")
        return json.dumps(GOOD_PAYLOAD if kind == "good" else PARTIAL_PAYLOAD)

    monkeypatch.setattr(invoice_html, "generate", fake)
    monkeypatch.setattr(invoice_json, "generate", fake)


def _stub_config(inbox: Path, outbox: Path, dbs: Path) -> Config:
    return Config(
        inbox_dir=inbox,
        outbox_dir=outbox,
        db_dir=dbs,
        ollama_base_url="http://stub",
        ollama_chat_url="http://stub/v1",
        llm_model="stub-llm",
        ocr_model="stub-ocr",
        embedding_model="stub-embed",
        bm25_confidence_cutoff=0.30,
        langfuse_base_url=None,
        langfuse_public_key=None,
        langfuse_secret_key=None,
        langfuse_tracing_environment="test",
        langfuse_ab_ratio=0.0,
        # P4.4: the operator gate is ON in this stub — the run_prompt_test
        # tests drive the tool deliberately; the refusal path has its own
        # tests against the REAL config (no dirs fixture).
        ab_test_operator=True,
        rails_enabled=False,
        # P2-6 caps at their production defaults — explicit here because a
        # direct Config(...) without them is a TypeError, which is exactly
        # the guardrail this stub exercises.
        max_loop_steps=20,
        max_output_chars=8000,
        chat_time_budget_s=120.0,
        daily_chat_budget=500,
        gold_max_items=200,
        # P3 service-boundary knobs at their production defaults — explicit
        # for the same reason as the P2-6 caps above.
        rails_timeout_s=30.0,
        rails_max_attempts=1,
        ollama_timeout_s=60.0,
        ollama_max_retries=0,
        session_ttl_s=1800.0,
        session_window_turns=10,
        chat_api_token=None,
        chat_rate_limit_per_min=30,
        chat_stream_buffered=False,
        # P4.2 retention knob at its production default — same rule as above.
        retention_days=90,
        # P5 grounding knobs at their production defaults — same rule as above.
        grounding_enabled=False,
        grounding_max_retries=1,
        grounding_amount_tolerance=None,
        # Postgres backend knob: the stub pins the SQLite + Chroma path
        # (postgres_dsn=None) regardless of what .env carries, and the
        # embedding dimension matches conftest's FakeEmbeddings.
        postgres_dsn=None,
        embedding_dim=16,
    )


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """Pin config (server tools + AttemptStore default) to tmp dirs."""
    inbox, outbox = tmp_path / "inbox", tmp_path / "outbox"
    inbox.mkdir()
    cfg = _stub_config(inbox, outbox, tmp_path / "dbs")
    monkeypatch.setattr(server, "load_config", lambda: cfg)
    monkeypatch.setattr(config_mod, "load_config", lambda: cfg)
    return inbox, outbox


def _copy_images(inbox: Path, names: list[str]) -> None:
    for name in names:
        (inbox / name).write_bytes((INBOX / name).read_bytes())


def _call(tool_name: str, **kwargs) -> dict:
    """One in-process client session -> call_tool -> the JSON data block."""
    import asyncio

    async def _run():
        async with Client(FastMCPTransport(server.mcp)) as client:
            result = await client.call_tool(tool_name, kwargs)
        assert not result.is_error, [getattr(c, "text", "") for c in result.content or []]
        return result.data

    return asyncio.run(_run())


# -- tool surface --------------------------------------------------------------


class TestToolSurface:
    def test_exposes_the_extraction_and_retrieval_tools(self):
        tools = _call("list_invoices")  # noqa: F841 — schema check below instead
        import asyncio

        async def _list():
            async with Client(FastMCPTransport(server.mcp)) as client:
                return await client.list_tools()

        tools = asyncio.run(_list())
        assert sorted(t.name for t in tools) == [
            "bm25_search",
            "extract_invoice",
            "get_ground_truth",
            "get_skill",
            "list_invoices",
            "process_inbox",
            "quarantine_list",
            "query_gate_events",
            "query_invoices",
            "reprocess",
            "run_prompt_test",
            "vector_search",
        ]

    def test_get_skill_returns_local_text_and_rejects_unknown_name(self):
        from typing import Any, cast
        from rag_for_invoices import skills

        good = cast(dict[str, Any], _call("get_skill", name="rag-retrieval"))
        assert good["name"] == "rag-retrieval"
        assert good["text"] == skills.get_skill("rag-retrieval")
        assert good["text"].strip()  # the local skill is non-empty

        bad = cast(dict[str, Any], _call("get_skill", name="no-such-skill"))
        assert "error" in bad
        assert "no-such-skill" in bad["error"]
        assert "text" not in bad

    def test_extract_invoice_requires_string_image_path(self):
        import asyncio

        async def _list():
            async with Client(FastMCPTransport(server.mcp)) as client:
                return await client.list_tools()

        by_name = {t.name: t for t in asyncio.run(_list())}
        tool = by_name["extract_invoice"]
        schema = tool.input_schema
        assert "image_path" in schema["required"]
        assert schema["properties"]["image_path"].get("type") == "string"

    def test_argless_tools_expose_empty_schemas(self):
        import asyncio

        async def _list():
            async with Client(FastMCPTransport(server.mcp)) as client:
                return await client.list_tools()

        by_name = {t.name: t for t in asyncio.run(_list())}
        for name in ("list_invoices", "process_inbox"):
            assert by_name[name].input_schema.get("properties") in (None, {}), name

    def test_descriptions_document_the_return_shapes(self):
        import asyncio

        async def _list():
            async with Client(FastMCPTransport(server.mcp)) as client:
                return await client.list_tools()

        by_name = {t.name: t for t in asyncio.run(_list())}
        for name in ("list_invoices", "extract_invoice", "process_inbox"):
            assert "Returns" in by_name[name].description, name
        # The agent must see the success AND failure shapes of the ab-test.
        prompt_tool = by_name["run_prompt_test"]
        assert "Returns" in prompt_tool.description
        assert "ab-test" in prompt_tool.description
        assert "staging" in prompt_tool.description
        assert "image_path" in by_name["extract_invoice"].description
        # The agent must know the knobs exist — they drive the retry path.
        assert "hint" in by_name["extract_invoice"].description


# -- list_invoices --------------------------------------------------------------


class TestListInvoices:
    def test_lists_waiting_images_and_skips_non_images(self, dirs):
        inbox, _ = dirs
        _copy_images(inbox, ["invoice13.jpg", "invoice1.jpg"])
        (inbox / "notes.txt").write_text("not an invoice")

        data = _call("list_invoices")

        assert data == {
            "inbox_dir": str(inbox),
            "count": 2,
            "images": ["invoice1.jpg", "invoice13.jpg"],
        }

    def test_missing_inbox_dir_reports_zero(self, tmp_path, monkeypatch):
        cfg = _stub_config(tmp_path / "no-inbox", tmp_path / "outbox", tmp_path / "dbs")
        monkeypatch.setattr(server, "load_config", lambda: cfg)

        data = _call("list_invoices")

        assert data == {
            "inbox_dir": str(tmp_path / "no-inbox"),
            "count": 0,
            "images": [],
        }


# -- extract_invoice --------------------------------------------------------------


class TestExtractInvoice:
    def test_good_image_finalizes_on_attempt_one(self, dirs, monkeypatch):
        inbox, _ = dirs
        _copy_images(inbox, ["invoice1.jpg"])
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, {"invoice1.jpg": "good"}))

        data = _call("extract_invoice", image_path=str(inbox / "invoice1.jpg"))

        # Finalize report (single-image path): the cycle's best attempt up top,
        # json/markdown/storage blocks, and the promoted winner image.
        assert data["success"] is True
        assert data["finalized"] is True
        assert data["best"]["attempt"] == 1
        assert data["best"]["score"] == pytest.approx(1.0)
        assert data["best"]["outcome"] == "SUCCESS"
        assert data["json"]["success"] is True
        assert Path(data["json"]["output"]).is_file()
        assert Path(data["markdown"]["output_md"]).is_file()
        # In-place finalize: the source stays where it is; outputs and the
        # winner image land beside it (moving into the outbox is the batch
        # path's job — process_inbox, not extract_invoice).
        assert data["storage"]["disposition"] == "in-place"
        assert isinstance(data["storage"]["row_id"], int)
        assert data["storage"]["chunks"] > 0
        assert Path(data["winner_image"]).is_file()
        assert Path(data["winner_image"]).name == "invoice1_processed.jpg"
        assert (inbox / "invoice1.jpg").is_file()

    def test_partial_image_comes_back_mid_cycle_with_a_hint(self, dirs, monkeypatch):
        inbox, _ = dirs
        _copy_images(inbox, ["invoice8.jpg"])
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, {"invoice8.jpg": "partial"}))

        data = _call("extract_invoice", image_path=str(inbox / "invoice8.jpg"))

        # Mid-cycle report: this attempt's numbers, the failed-field metrics,
        # and a hint steering the next retry.
        assert data["success"] is False
        assert data["finalized"] is False
        assert data["outcome"] == "RETRYABLE"
        assert data["score"] < 0.5
        assert data["attempt"] == 1
        assert data["json"]["failed_fields"]
        assert data["metrics"] is not None
        assert "retry_preprocessing" in data["hint"]

    def test_missing_image_returns_an_error_dict(self, dirs):
        inbox, _ = dirs

        data = _call("extract_invoice", image_path=str(inbox / "ghost.jpg"))

        assert set(data) == {"success", "error"}
        assert data["success"] is False
        assert "ghost.jpg" in data["error"]


# -- process_inbox ------------------------------------------------------------------


class TestProcessInbox:
    def test_mixed_batch_finalizes_into_outbox_and_empties_inbox(self, dirs, monkeypatch):
        inbox, outbox = dirs
        kinds = {
            "invoice1.jpg": "good",
            "invoice2.jpg": "good",
            "invoice3.jpg": "good",
            "invoice13.jpg": "down",  # Ollama unreachable the whole cycle
        }
        _copy_images(inbox, list(kinds))
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, kinds))

        data = _call("process_inbox")

        # Batch report shape.
        assert data["inbox"] == str(inbox)
        assert data["outbox"] == str(outbox)
        assert data["processed"] == 4
        assert data["errors"] == []
        assert len(data["results"]) == 4

        by_image = {r["image"]: r for r in data["results"]}
        good = by_image[str(inbox / "invoice1.jpg")]
        assert good["disposition"] == "outbox"
        assert good["extraction_status"] == "SUCCESS"
        assert good["best"]["attempt"] == 1
        assert good["best"]["score"] == pytest.approx(1.0)
        assert good["best"]["outcome"] == "SUCCESS"
        assert "config" in good["best"]
        assert good["row_id"] is not None
        assert Path(good["markdown_path"]).is_file()
        assert good["chunks"] > 0

        down = by_image[str(inbox / "invoice13.jpg")]
        assert down["extraction_status"] == "ERROR"
        assert down["best_score"] == pytest.approx(0.0)
        assert down["ocr_retries"] == 4  # all four scheduled attempts ran
        # All attempts erred at score 0 — the tie goes to the earliest attempt.
        assert down["best"]["attempt"] == 1
        assert down["markdown_path"] is None
        assert down["processed_path"] is None
        assert down["row_id"] is not None
        assert down["chunks"] == 0

        # The layout promise: inbox emptied, day dir holds originals.
        assert list(inbox.iterdir()) == []
        # P3.7 adds a quarantine dir for cycles that need a human — exclude it.
        day_dirs = [p for p in outbox.iterdir() if p.is_dir() and p.name != "quarantine"]
        assert len(day_dirs) == 1
        day = day_dirs[0]
        # "invoice13" sorts before "invoice1_..." ('3' < '_'), hence the order.
        originals = sorted(p.name for p in day.iterdir() if p.name.endswith("_original.jpg"))
        assert originals == [
            "invoice13_original.jpg",
            "invoice1_original.jpg",
            "invoice2_original.jpg",
            "invoice3_original.jpg",
        ]

        # P3.7: a cycle that spent its budget with no payload lands as
        # MANUAL_REVIEW — the original is *copied* into quarantine (the
        # day-dir original is the tracking row's reference and stays), and
        # the report points at the copy.
        assert down["quarantine"] == str(outbox / "quarantine" / "invoice13_original.jpg")
        assert (outbox / "quarantine" / "invoice13_original.jpg").read_bytes() == (
            day / "invoice13_original.jpg"
        ).read_bytes()
        # A plain winner needs no human: no quarantine key at all.
        assert "quarantine" not in good


# -- bridge -----------------------------------------------------------------------


class TestBridge:
    def test_build_tools_binds_every_tool_with_generated_args_models(self):
        tools = bridge.build_tools(server.mcp)
        by_name = {t.name: t for t in tools}
        assert set(by_name) == {
            "list_invoices",
            "extract_invoice",
            "process_inbox",
            "quarantine_list",
            "reprocess",
            "bm25_search",
            "vector_search",
            "get_ground_truth",
            "get_skill",
            "query_invoices",
            "query_gate_events",
            "run_prompt_test",
        }
        schema = by_name["extract_invoice"].args_schema
        assert "image_path" in schema.model_fields
        assert schema.model_fields["image_path"].annotation is str
        assert by_name["process_inbox"].args_schema.model_fields == {}

    def test_args_model_respects_server_nullability_and_defaults(self):
        """Regression: the bridge maps the server's JSON schema 1:1. A
        non-nullable parameter (``query_invoices``'s ``limit: integer = 50``)
        stays a plain ``int`` defaulting to 50 — if this drifted back to
        ``Optional[int]``, the bridge would send ``limit=None`` and the
        server rejects it (int_type validation error). Nullable unions stay optional."""
        import types

        by_name = {t.name: t for t in bridge.build_tools(server.mcp)}
        q = by_name["query_invoices"].args_schema

        limit_field = q.model_fields["limit"]
        assert limit_field.annotation is int
        assert limit_field.is_required() is False
        assert limit_field.default == 50

        date_field = q.model_fields["invoice_date"]
        assert isinstance(date_field.annotation, types.UnionType)
        assert type(None) in date_field.annotation.__args__
        assert date_field.default is None

    def test_sync_path_invokes_a_real_tool_body(self, dirs, monkeypatch):
        inbox, _ = dirs
        _copy_images(inbox, ["invoice1.jpg"])
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, {"invoice1.jpg": "good"}))

        tools = {t.name: t for t in bridge.build_tools(server.mcp)}
        data = tools["extract_invoice"].func(image_path=str(inbox / "invoice1.jpg"))

        # Same finalize report shape as the client-session path.
        assert data["success"] is True
        assert data["finalized"] is True
        assert data["best"]["outcome"] == "SUCCESS"

    def test_async_path_runs_the_same_way(self, dirs, monkeypatch):
        import asyncio

        inbox, _ = dirs
        _copy_images(inbox, ["invoice2.jpg"])
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, {"invoice2.jpg": "good"}))

        tools = {t.name: t for t in bridge.build_tools(server.mcp)}
        data = asyncio.run(
            tools["extract_invoice"].coroutine(image_path=str(inbox / "invoice2.jpg"))
        )

        # Same finalize report shape as the client-session path.
        assert data["success"] is True
        assert data["finalized"] is True
        assert data["best"]["outcome"] == "SUCCESS"
        assert data["storage"]["disposition"] == "in-place"

    def test_error_dicts_come_through_the_bridge_intact(self, dirs):
        inbox, _ = dirs

        tools = {t.name: t for t in bridge.build_tools(server.mcp)}
        data = tools["extract_invoice"].func(image_path=str(inbox / "ghost.jpg"))

        assert set(data) == {"success", "error"}
        assert data["success"] is False

    def test_sync_entries_from_a_running_loop_fail_loud(self, dirs, monkeypatch):
        """Regression: ``_run``. Inside a running event loop, a bare
        ``asyncio.run`` dies with ``"RuntimeError: asyncio.run() cannot be
        called from a running event loop"`` — no hint the async path exists.
        Both sync entrypoints (``tool.func`` and ``build_tools``) must name
        themselves and point at the coroutine instead (review finding,
        bridge asyncio guard)."""
        import asyncio

        inbox, _ = dirs
        _copy_images(inbox, ["invoice1.jpg"])
        _mock_generate_dispatch(monkeypatch, _b64_to_kind(inbox, {"invoice1.jpg": "good"}))
        extract = {t.name: t for t in bridge.build_tools(server.mcp)}["extract_invoice"]

        async def call_func_in_loop():
            return extract.func(image_path=str(inbox / "invoice1.jpg"))

        with pytest.raises(RuntimeError, match=r"extract_invoice") as func_exc:
            asyncio.run(call_func_in_loop())
        message = str(func_exc.value)
        assert "running event loop" in message
        assert "coroutine" in message

        async def build_in_loop():
            return bridge.build_tools(server.mcp)

        with pytest.raises(RuntimeError, match=r"build_tools"):
            asyncio.run(build_in_loop())

        # And the async path keeps working under the same running loop —
        # the guard must not break what asyncio already supports.
        async def async_path_in_loop():
            return await extract.coroutine(image_path=str(inbox / "invoice1.jpg"))

        data = asyncio.run(async_path_in_loop())
        assert data["success"] is True
        assert data["finalized"] is True
        assert data["best"]["outcome"] == "SUCCESS"


# -- run_prompt_test ----------------------------------------------------------------


class _FakeChat:
    """Records every ``agent.chat`` call; canned, variant-keyed answers."""

    def __init__(self):
        self.calls: list = []

    def chat(
        self,
        question: str,
        *,
        session_id: str | None = None,
        label: str | None = None,
        tags: tuple = (),
        metadata: dict | None = None,
        model: object | None = None,
        cfg: object | None = None,
        skills_label: str | None = None,
    ) -> str:
        self.calls.append(
            {
                "question": question,
                "session_id": session_id,
                "label": label,
                "tags": tuple(tags),
                "metadata": metadata,
                "skills_label": skills_label,
            }
        )
        return f"canned-{label}"


class _FakeEvaluate:
    """Stand-in for the evaluate.py harness: counts calls, raises on cue."""

    def __init__(self, usage_error: str | None = None):
        self.UsageError = type("UsageError", (Exception,), {})
        self.DEFAULT_DATASET = Path("/missing/ab_dataset.jsonl")
        self.usage_error = usage_error
        self.loads = 0
        self.runs = 0
        # (label, experiment, skills_label) per run_variant call — order kept.
        self.run_calls: list[tuple[str, str, str | None]] = []

    def load_dataset(self, path):
        self.loads += 1
        if self.usage_error is not None:
            raise self.UsageError(self.usage_error)
        return []

    def run_variant(self, label, rows, limit, experiment="ab-eval", skills_label=None):
        self.runs += 1
        self.run_calls.append((label, experiment, skills_label))
        return [], []


@pytest.fixture
def evaluate_mod():
    """The real evaluate.py, loaded by file — the same seam the server uses."""
    spec = importlib.util.spec_from_file_location("evaluate_for_server_test", PROJECT_ROOT / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _RowsEvaluate(_FakeEvaluate):
    """`_FakeEvaluate` that lets the row count through: `load_dataset`
    echoes the dataset in, and `run_variant` hands back the rows it was
    given — so each label block's `total` in the response is exactly the
    number of questions the harness actually ran (the post-cap count)."""

    def load_dataset(self, path):
        self.loads += 1
        return list(path)

    def run_variant(self, label, rows, limit, experiment="ab-eval", skills_label=None):
        self.runs += 1
        self.run_calls.append((label, experiment, skills_label))
        # The server computes hits from r["matched"] — fake rows must look
        # like the real evaluated rows, or the label block degrades to
        # {"status": "error"} and loses `total`.
        return [{**r, "matched": True} for r in rows], []


class TestMaxItemsCap:
    """P2-6: A/B over the gold set HARD-STOPS at GOLD_MAX_ITEMS. A 250-row
    dataset with the default cap must report exactly 200 questions and name
    the cap in `dataset_source` — on BOTH the Langfuse and local branches —
    and GOLD_MAX_ITEMS=0 runs the full set as an explicit, visible choice."""

    @staticmethod
    def _rows(n: int) -> list[dict]:
        return [
            {"id": f"g{i:03d}", "question": f"Q{i}?", "answer": f"A{i}"}
            for i in range(n)
        ]

    def test_langfuse_dataset_capped_to_default(self, monkeypatch):
        """250 items in Langfuse, cap 200 → exactly 200 questions run and
        the cap is named in dataset_source — never a silent oversample."""
        # These tests drive the real load_config() (no dirs fixture), so the
        # P4.4 operator gate must be explicitly on — never a hidden .env bet.
        monkeypatch.setenv("AB_TEST_OPERATOR", "true")
        evaluate = _RowsEvaluate()
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(
            langfuse_integration, "get_dataset_items", lambda name: self._rows(250)
        )
        monkeypatch.setattr(
            langfuse_integration, "prompt_exists", lambda n, l: True
        )
        monkeypatch.setattr(agent, "chat", _FakeChat().chat)

        data = _call("run_prompt_test")

        assert data["tested"] == ["production", "testing", "staging"]
        assert all(data[label]["total"] == 200 for label in data["tested"])
        assert data["dataset_source"].startswith("langfuse:")
        assert "capped to 200 by GOLD_MAX_ITEMS" in data["dataset_source"]

    def test_local_dataset_capped_to_default(self, monkeypatch):
        """No Langfuse dataset, 250-row local JSONL, cap 200 → the local
        branch is capped the same way (both code paths, one policy)."""
        monkeypatch.setenv("AB_TEST_OPERATOR", "true")
        evaluate = _RowsEvaluate()
        evaluate.DEFAULT_DATASET = self._rows(250)
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(
            langfuse_integration, "get_dataset_items", lambda name: None
        )
        monkeypatch.setattr(
            langfuse_integration, "prompt_exists", lambda n, l: True
        )
        monkeypatch.setattr(agent, "chat", _FakeChat().chat)

        data = _call("run_prompt_test")

        assert data["tested"] == ["production", "testing", "staging"]
        assert all(data[label]["total"] == 200 for label in data["tested"])
        assert data["dataset_source"].startswith("local:")
        assert "capped to 200 by GOLD_MAX_ITEMS" in data["dataset_source"]

    def test_zero_cap_runs_full_set_as_an_explicit_choice(self, monkeypatch):
        """GOLD_MAX_ITEMS=0 is an opt-OUT, not a failure: all 250 rows run,
        and the source line says nothing about a cap — the operator chose
        this, and it's auditable exactly because it's visible."""
        monkeypatch.setenv("AB_TEST_OPERATOR", "true")
        monkeypatch.setenv("GOLD_MAX_ITEMS", "0")
        evaluate = _RowsEvaluate()
        evaluate.DEFAULT_DATASET = self._rows(250)
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(
            langfuse_integration, "get_dataset_items", lambda name: None
        )
        monkeypatch.setattr(
            langfuse_integration, "prompt_exists", lambda n, l: True
        )
        monkeypatch.setattr(agent, "chat", _FakeChat().chat)

        data = _call("run_prompt_test")

        assert data["tested"] == ["production", "testing", "staging"]
        assert all(data[label]["total"] == 250 for label in data["tested"])
        assert "capped" not in data["dataset_source"]


class TestRunPromptTest:
    # -- all-three happy path (real harness) ---------------------------------

    def test_all_three_variants_run_when_all_present(self, monkeypatch, evaluate_mod):
        """All 3 labels present → 3-way run, every key in the response dict."""
        chat = _FakeChat()
        monkeypatch.setattr(agent, "chat", chat.chat)
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate_mod)

        # No staging prompts in the test env → mock them all as present.
        monkeypatch.setattr(langfuse_integration, "prompt_exists", lambda n, l: True)
        # No Langfuse dataset → fall back to local JSONL.
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)

        data = _call("run_prompt_test")

        rows = evaluate_mod.load_dataset(evaluate_mod.DEFAULT_DATASET)
        ids = [r["id"] for r in rows]
        assert rows, "gold dataset is expected to be non-empty"

        assert data["experiment"] == "ab-test"
        assert data["dataset_source"].startswith("local:")
        assert data["tested"] == ["production", "testing", "staging"]
        assert "3 variants" in data["summary"]

        for label in ("production", "testing", "staging"):
            block = data[label]
            assert block["total"] == len(rows)
            assert [r["id"] for r in block["results"]] == ids
            expected_hits = sum(
                evaluate_mod.score_question(row, f"canned-{label}") for row in rows
            )
            assert block["hits"] == expected_hits
            assert block["errors"] == []
            for r in block["results"]:
                assert r["answer"] == f"canned-{label}"
                assert r["question"]

        # Production first, then testing, then staging — each variant pinned.
        assert [c["label"] for c in chat.calls] == (
            ["production"] * len(rows)
            + ["testing"] * len(rows)
            + ["staging"] * len(rows)
        )
        qid_by_question = {r["question"]: r["id"] for r in rows}
        for c in chat.calls:
            qid = qid_by_question[c["question"]]
            assert c["session_id"].startswith(f"ab-test-{c['label']}-")
            assert (
                "experiment: ab-test" in c["tags"]
                and f"variant: {c['label']}" in c["tags"]
                and f"question: {qid}" in c["tags"]
            )
            assert c["metadata"] == {"experiment": "ab-test", "question_id": qid}

    # -- N/A paths -------------------------------------------------------------

    def test_missing_testing_prompt_reports_na_and_still_runs_others(self, monkeypatch):
        """testing missing → testing is N/A; production + staging still run."""
        evaluate = _FakeEvaluate()
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)

        # extraction-md lacks a "testing" label; everything else is present.
        def exists(name: str, label: str) -> bool:
            if label == "testing":
                return name != "extraction-md"
            return True  # staging: all present

        monkeypatch.setattr(langfuse_integration, "prompt_exists", exists)

        result = _call("run_prompt_test")

        assert isinstance(result, dict)
        assert result["experiment"] == "ab-test"
        assert result["tested"] == ["production", "staging"]
        assert result["testing"]["status"] == "na"
        assert "extraction-md" in result["testing"]["missing_prompts"]
        assert "system" not in result["testing"]["missing_prompts"]
        # production and staging actually ran (run_variant was called twice).
        assert evaluate.runs == 2

    def test_missing_staging_prompt_reports_na_and_still_runs_others(self, monkeypatch):
        """staging missing → staging is N/A; production + testing still run."""
        evaluate = _FakeEvaluate()
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)

        def exists(name: str, label: str) -> bool:
            if label == "staging":
                return name != "system"
            return True  # testing: all present

        monkeypatch.setattr(langfuse_integration, "prompt_exists", exists)

        result = _call("run_prompt_test")

        assert isinstance(result, dict)
        assert result["tested"] == ["production", "testing"]
        assert result["staging"]["status"] == "na"
        assert "system" in result["staging"]["missing_prompts"]
        assert evaluate.runs == 2

    def test_both_testing_and_staging_missing_only_production_runs(self, monkeypatch):
        """Both testing and staging absent → only production runs, both N/A."""
        evaluate = _FakeEvaluate()
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)

        # No experimental labels exist at all (Langfuse off, or never published).
        monkeypatch.setattr(
            langfuse_integration, "prompt_exists",
            lambda n, l: l == "production",
        )

        result = _call("run_prompt_test")

        assert isinstance(result, dict)
        assert result["tested"] == ["production"]
        assert result["testing"]["status"] == "na"
        assert result["staging"]["status"] == "na"
        # All four prompts are missing for both labels.
        assert len(result["testing"]["missing_prompts"]) == 4
        assert len(result["staging"]["missing_prompts"]) == 4
        assert evaluate.runs == 1  # only production ran

    # -- dataset source --------------------------------------------------------

    def test_dataset_from_langfuse_when_available(self, monkeypatch):
        """get_dataset_items returns rows → those are used, local is skipped."""
        evaluate = _FakeEvaluate()
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)

        lf_rows = [{"id": "lf-1", "question": "Q?", "match": {"any": ["A"]}}]
        monkeypatch.setattr(
            langfuse_integration, "get_dataset_items",
            lambda name: lf_rows if name == server._DATASET_LANGFUSE_NAME else None,
        )
        monkeypatch.setattr(langfuse_integration, "prompt_exists", lambda n, l: True)

        result = _call("run_prompt_test")

        assert isinstance(result, dict)
        # The default cap applies to the selection too — the source line
        # says the policy in force, even when the set is smaller than it.
        assert result["dataset_source"].startswith(
            f"langfuse:{server._DATASET_LANGFUSE_NAME}"
        )
        assert "capped to 200 by GOLD_MAX_ITEMS" in result["dataset_source"]
        # The local load_dataset was NOT called (no fallback needed).
        assert evaluate.loads == 0

    def test_dataset_falls_back_to_local_when_langfuse_empty(self, monkeypatch):
        """get_dataset_items returns None → local JSONL is used."""
        evaluate = _FakeEvaluate()
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)
        monkeypatch.setattr(langfuse_integration, "prompt_exists", lambda n, l: True)

        result = _call("run_prompt_test")

        assert isinstance(result, dict)
        assert result["dataset_source"].startswith("local:")
        assert evaluate.loads == 1

    def test_dataset_error_returns_aborted_dict(self, monkeypatch):
        """Both Langfuse and local dataset fail → aborted dict, not a string."""
        evaluate = _FakeEvaluate(usage_error="dataset has no questions")
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)
        monkeypatch.setattr(langfuse_integration, "prompt_exists", lambda n, l: True)

        result = _call("run_prompt_test")

        assert isinstance(result, dict)
        assert result["status"] == "aborted"
        assert "no questions" in result["reason"]

    # -- runtime failure -------------------------------------------------------

    def test_run_variant_error_returns_error_dict(self, monkeypatch):
        """run_variant raises → per-variant error dict, not a string."""
        evaluate = _FakeEvaluate()

        def boom(label, rows, limit, experiment="ab-eval"):
            evaluate.runs += 1
            raise RuntimeError("ollama exploded")

        evaluate.run_variant = boom
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)
        monkeypatch.setattr(langfuse_integration, "prompt_exists", lambda n, l: True)

        result = _call("run_prompt_test")

        assert isinstance(result, dict)
        assert result["tested"] == ["production", "testing", "staging"]
        for label in ("production", "testing", "staging"):
            assert result[label]["status"] == "error"
            assert "ollama exploded" in result[label]["reason"]


# -- run_prompt_test(skills=True): the R3 skills A/B -----------------------------


class TestRunSkillGoldAb:
    """R3 (spec §5): ONE pinned prompt on both arms, the injected skill
    text is the variable. Production always runs; staging only when the
    WHOLE registry carries a staging version.

    Note: unlike R1/R2 (where ``run_prompt_test()`` without ``skills``),
    R3 pins one label shared by both arms — so the response shape is
    different too: top-level ``prompt`` is the pin, and each ran arm
    carries its ``served_skills`` causality marker.
    """

    @staticmethod
    def _arm_text(monkeypatch, by_arm: dict[str, str]) -> None:
        """skill_text seam: arm-keyed text when the label matches, else
        whatever local fallback the caller passed (the production path)."""

        def skill_text(
            name: str, label: str | None = None, fallback_text: str | None = None
        ) -> str:
            if label is not None and label in by_arm:
                return by_arm[label]
            return fallback_text if fallback_text is not None else ""

        monkeypatch.setattr(langfuse_integration, "skill_text", skill_text)

    def test_both_arms_run_under_one_pin_with_distinct_skill_texts(self, monkeypatch):
        """Happy path: both arms ran, same pin, distinct service text,
        chat call carries per-arm skills_label with the chat prompt label
        equal to the SAME pin."""
        evaluate = _FakeEvaluate()
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "prompt_exists", lambda n, l: True)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)
        monkeypatch.setattr(langfuse_integration, "skill_exists", lambda n, l: True)
        self._arm_text(
            monkeypatch, {"production": "PROD_SKILL_TEXT", "staging": "STAG_SKILL_TEXT"}
        )

        data = _call("run_prompt_test", skills=True)

        # Pin = first label that has all prompts → with everything present,
        # that's "production". Both arms run under the SAME pin label.
        assert data["prompt"] == "production"
        assert data["tested"] == ["production", "staging"]
        assert len(evaluate.run_calls) == 2
        assert all(label == "production" for label, _, _ in evaluate.run_calls)
        assert [skills_label for _, _, skills_label in evaluate.run_calls] == [
            "production",
            "staging",
        ]
        assert [experiment for _, experiment, _ in evaluate.run_calls] == [
            f"{server._AB_TEST_EXPERIMENT}-production",
            f"{server._AB_TEST_EXPERIMENT}-staging",
        ]
        # The service text distinguishes the arms by the label pin — this IS
        # the causal delta.
        assert data["production"]["served_skills"] == {
            server._AB_INJECTED_SKILL: "PROD_SKILL_TEXT"
        }
        assert data["staging"]["served_skills"] == {
            server._AB_INJECTED_SKILL: "STAG_SKILL_TEXT"
        }
        assert "tested production, staging" in data["summary"]

    def test_staging_arm_runs_when_only_non_injected_skill_lacks_staging(self, monkeypatch):
        """Finding #2: a NON-injected skill missing a ``staging`` version must
        NOT veto the staging arm — only the injected skill's staging gates it.
        The non-injected skill's text never reaches the prompt, so its staging
        state cannot confound a skills A/B; both arms run under the same pin."""
        from rag_for_invoices import skills as skills_mod

        injected = server._AB_INJECTED_SKILL
        non_injected = next(n for n in skills_mod.skill_names() if n != injected)

        evaluate = _FakeEvaluate()
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "prompt_exists", lambda n, l: True)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)

        def skill_exists(name: str, label: str) -> bool:
            if label == "staging":
                return name == injected  # only the INJECTED skill has staging
            return True  # production: all present

        monkeypatch.setattr(langfuse_integration, "skill_exists", skill_exists)
        self._arm_text(
            monkeypatch, {"production": "PROD_SKILL_TEXT", "staging": "STAG_SKILL_TEXT"}
        )

        data = _call("run_prompt_test", skills=True)

        assert data["tested"] == ["production", "staging"]
        assert data["prompt"] == "production"
        assert data["production"]["served_skills"] == {injected: "PROD_SKILL_TEXT"}
        assert data["staging"]["served_skills"] == {injected: "STAG_SKILL_TEXT"}
        assert [skills_label for _, _, skills_label in evaluate.run_calls] == [
            "production",
            "staging",
        ]
        assert "tested production, staging" in data["summary"]
        assert non_injected not in data["summary"]  # not the arm's blocker

    def test_staging_arm_na_when_injected_skill_lacks_staging(self, monkeypatch):
        """The INJECTED skill without a ``staging`` version → staging stays
        out (reported ``na``, naming the injected skill in ``missing_skills``),
        production still runs with the degraded local fallback text. Only the
        injected skill's staging gates the arm (finding #2)."""
        missing_name = server._AB_INJECTED_SKILL

        evaluate = _FakeEvaluate()
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "prompt_exists", lambda n, l: True)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)

        def skill_exists(name: str, label: str) -> bool:
            if label == "staging":
                return name != missing_name
            return True  # production: all present

        monkeypatch.setattr(langfuse_integration, "skill_exists", skill_exists)
        # Production-only text (staging unavailable); production arm degrades
        # to local — here "local" is the fallback we return.
        self._arm_text(monkeypatch, {"production": "LOCAL_FALLBACK_TEXT"})

        data = _call("run_prompt_test", skills=True)

        assert data["tested"] == ["production"]
        assert data["prompt"] == "production"
        assert data["staging"] == {
            "status": "na",
            "missing_skills": [missing_name],
            "prompt": "production",
        }
        # Production ran with the local fallback as service text.
        assert data["production"]["served_skills"] == {
            server._AB_INJECTED_SKILL: "LOCAL_FALLBACK_TEXT"
        }
        # Only production ran.
        assert [skills_label for _, _, skills_label in evaluate.run_calls] == [
            "production"
        ]
        assert "staging N/A" in data["summary"]
        assert missing_name in data["summary"]

    def test_pin_failure_aborts_even_when_all_skills_present(self, monkeypatch):
        """No label with all prompts → ``aborted`` (zero-run shape), even
        when the skill registry is fully present."""
        evaluate = _FakeEvaluate()
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "prompt_exists", lambda n, l: False)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)
        monkeypatch.setattr(langfuse_integration, "skill_exists", lambda n, l: True)
        self._arm_text(monkeypatch, {"production": "PROD", "staging": "STAG"})

        data = _call("run_prompt_test", skills=True)

        assert data["experiment"] == server._AB_TEST_EXPERIMENT
        assert data["status"] == "aborted"
        assert "no fully-present prompt label" in data["reason"]
        # Zero runs: neither the harness nor the chat was ever invoked.
        assert evaluate.run_calls == []
        assert evaluate.runs == 0

    def test_default_run_never_touches_skill_seams(self, monkeypatch, evaluate_mod):
        """Isolation: a plain ``run_prompt_test()`` (R1/R2 path) never calls
        ``skill_exists`` / ``skill_text`` — those are R3 seams only.

        Patch both to raise, and if they get called the assertion propagates
        through the real evaluate module's run (which calls agent.chat)."""
        chat = _FakeChat()
        monkeypatch.setattr(agent, "chat", chat.chat)
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate_mod)
        monkeypatch.setattr(langfuse_integration, "prompt_exists", lambda n, l: True)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)

        def explode(*args, **kwargs):
            raise AssertionError("skill seam touched by a non-R3 run")

        monkeypatch.setattr(langfuse_integration, "skill_exists", explode)
        monkeypatch.setattr(langfuse_integration, "skill_text", explode)

        data = _call("run_prompt_test")  # default: skills=False

        # The R1/R2 3-way run still happens.
        assert data["tested"] == ["production", "testing", "staging"]
        # No skills_label on any of the chat calls (they should be None).
        assert all(c["skills_label"] is None for c in chat.calls)


# -- P4.4: operator gate + AB_LOG ------------------------------------------------


class TestOperatorGate:
    """P4.4: ``AB_TEST_OPERATOR`` is the gate on the tool itself.

    Off = refusal BEFORE any dataset load, prompt lookup, or log write.
    A refusal is not a verdict — zero runs, and no AB_LOG.md line: the
    audit trail records decisions the system made, not attempts to make
    them. Tests drive the real ``load_config()`` (no ``dirs`` fixture) so
    they never ride on a .env value that happens to be on this box."""

    @staticmethod
    def _gate_off(monkeypatch) -> None:
        # delenv, not setenv("false"): the config default (False) is the
        # contract under test — a test that asserts on an env value it
        # itself chose would pass even if the default flipped to True.
        monkeypatch.delenv("AB_TEST_OPERATOR", raising=False)

    def test_gate_off_refuses_r1_r2_before_any_dataset_load(self, monkeypatch):
        self._gate_off(monkeypatch)

        def explode(*args, **kwargs):
            raise AssertionError("gate-off must not reach the dataset path")

        monkeypatch.setattr(server, "_load_gold_dataset", explode)
        monkeypatch.setattr(server, "_evaluate_module", explode)
        monkeypatch.setattr(langfuse_integration, "prompt_exists", explode)

        data = _call("run_prompt_test")

        assert data["experiment"] == server._AB_TEST_EXPERIMENT
        assert data["status"] == "aborted"
        assert "AB_TEST_OPERATOR" in data["reason"]

    def test_gate_off_refuses_r3_before_any_dataset_load(self, monkeypatch):
        self._gate_off(monkeypatch)

        def explode(*args, **kwargs):
            raise AssertionError("gate-off must not reach the R3 path")

        monkeypatch.setattr(server, "_run_skill_gold_ab", explode)
        monkeypatch.setattr(langfuse_integration, "prompt_exists", explode)

        data = _call("run_prompt_test", skills=True)

        assert data["status"] == "aborted"
        assert "AB_TEST_OPERATOR" in data["reason"]

    def test_gate_off_writes_no_ab_log_line(self, monkeypatch, ab_log):
        """A refusal leaves the audit trail untouched — the file must not
        even be created (header or otherwise)."""
        self._gate_off(monkeypatch)
        data = _call("run_prompt_test")
        assert data["status"] == "aborted"
        assert not ab_log.exists()


class TestAbLog:
    """P4.4: every verdict — a completed run, an abort, the "no change"
    report — appends exactly one line to AB_LOG.md. Fail-soft: a broken
    log path never changes the verdict and never escapes."""

    @staticmethod
    def _gate_on(monkeypatch) -> None:
        monkeypatch.setenv("AB_TEST_OPERATOR", "true")

    @staticmethod
    def _wire_r1_r2(monkeypatch, evaluate):
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)
        monkeypatch.setattr(langfuse_integration, "prompt_exists", lambda n, l: True)
        monkeypatch.setattr(agent, "chat", _FakeChat().chat)

    def test_completed_run_logs_a_line_with_the_summary(self, monkeypatch, ab_log):
        self._gate_on(monkeypatch)
        evaluate = _RowsEvaluate()
        evaluate.DEFAULT_DATASET = [
            {"id": f"g{i}", "question": f"Q{i}?", "answer": f"A{i}"} for i in range(3)
        ]
        self._wire_r1_r2(monkeypatch, evaluate)

        data = _call("run_prompt_test")
        assert data["tested"] == ["production", "testing", "staging"]

        assert ab_log.exists(), "a completed run must leave a verdict line"
        lines = ab_log.read_text(encoding="utf-8").splitlines()
        verdicts = [ln for ln in lines if ln.startswith("- ")]
        assert len(verdicts) == 1
        assert "R1/R2 / complete" in verdicts[0]
        assert "All 3 variants tested" in verdicts[0]

    def test_dataset_abort_logs_a_line_with_the_reason(self, monkeypatch, ab_log):
        self._gate_on(monkeypatch)
        evaluate = _FakeEvaluate(usage_error="dataset has no questions")
        self._wire_r1_r2(monkeypatch, evaluate)

        data = _call("run_prompt_test")
        assert data["status"] == "aborted"

        lines = ab_log.read_text(encoding="utf-8").splitlines()
        verdicts = [ln for ln in lines if ln.startswith("- ")]
        assert len(verdicts) == 1
        assert "R1/R2 / aborted" in verdicts[0]
        assert "no questions" in verdicts[0]

    def test_r3_pin_failure_abort_logs_a_line(self, monkeypatch, ab_log):
        self._gate_on(monkeypatch)
        evaluate = _FakeEvaluate()
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "prompt_exists", lambda n, l: False)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)
        monkeypatch.setattr(langfuse_integration, "skill_exists", lambda n, l: True)
        TestRunSkillGoldAb._arm_text(monkeypatch, {"production": "PROD", "staging": "STAG"})

        data = _call("run_prompt_test", skills=True)
        assert data["status"] == "aborted"

        lines = ab_log.read_text(encoding="utf-8").splitlines()
        verdicts = [ln for ln in lines if ln.startswith("- ")]
        assert len(verdicts) == 1
        assert "R3 / aborted" in verdicts[0]
        assert "no fully-present prompt label" in verdicts[0]

    def test_r3_dataset_abort_logs_a_line(self, monkeypatch, ab_log):
        """R3's second zero-run shape: the pin is fine, but the dataset
        fails after the gates — still a verdict, still a line."""
        self._gate_on(monkeypatch)
        evaluate = _FakeEvaluate(usage_error="dataset has no questions")
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "prompt_exists", lambda n, l: True)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)
        monkeypatch.setattr(langfuse_integration, "skill_exists", lambda n, l: True)
        TestRunSkillGoldAb._arm_text(monkeypatch, {"production": "PROD", "staging": "STAG"})

        data = _call("run_prompt_test", skills=True)
        assert data["status"] == "aborted"
        assert "no questions" in data["reason"]

        lines = ab_log.read_text(encoding="utf-8").splitlines()
        verdicts = [ln for ln in lines if ln.startswith("- ")]
        assert len(verdicts) == 1
        assert "R3 / aborted" in verdicts[0]
        assert "no questions" in verdicts[0]

    def test_partial_run_no_change_is_still_a_verdict(self, monkeypatch, ab_log):
        """'No change' (some variants N/A) is a decision that was made —
        it gets a line, naming what ran and what was skipped."""
        self._gate_on(monkeypatch)
        evaluate = _RowsEvaluate()
        evaluate.DEFAULT_DATASET = [
            {"id": f"g{i}", "question": f"Q{i}?", "answer": f"A{i}"} for i in range(2)
        ]
        monkeypatch.setattr(server, "_evaluate_module", lambda: evaluate)
        monkeypatch.setattr(langfuse_integration, "get_dataset_items", lambda name: None)
        # No prompt carries a testing/staging label: both variants N/A
        # (production always runs, the label is never consulted for it).
        monkeypatch.setattr(
            langfuse_integration,
            "prompt_exists",
            lambda n, l: l == "production",
        )
        monkeypatch.setattr(agent, "chat", _FakeChat().chat)

        data = _call("run_prompt_test")
        assert data["tested"] == ["production"]
        assert data["testing"]["status"] == "na"

        lines = ab_log.read_text(encoding="utf-8").splitlines()
        verdicts = [ln for ln in lines if ln.startswith("- ")]
        assert len(verdicts) == 1
        assert "R1/R2 / complete" in verdicts[0]
        assert "Not tested" in verdicts[0]

    def test_broken_log_path_never_changes_the_verdict(self, monkeypatch, ab_log):
        """Fail-soft (the record_event contract): point the log at an
        EXISTING DIRECTORY so the append raises — the verdict must come
        back unchanged and no exception may escape."""
        self._gate_on(monkeypatch)
        monkeypatch.setenv("RAG_AB_LOG", str(ab_log.parent / "a-directory"))
        (ab_log.parent / "a-directory").mkdir()
        evaluate = _FakeEvaluate(usage_error="dataset has no questions")
        self._wire_r1_r2(monkeypatch, evaluate)

        data = _call("run_prompt_test")  # must not raise

        assert data["status"] == "aborted"
        assert "no questions" in data["reason"]
        assert not ab_log.exists()
