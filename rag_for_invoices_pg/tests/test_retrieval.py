"""P5 — retrieval tools over a seeded DB (no Ollama, no network).

Four read-only tools, one job: rank rows and point at the ground-truth row —
never compose the final answer (that's the agent's contract, P6).

Seed corpus: three rows with distinct ``zqx*`` marker tokens in their clean
text, one shared vendor fragment ("Nordwind"), one ERROR row. Cutoff
expectations are pinned to the measured ``bm25s`` anchors on this corpus —
a two-token match lands ≈0.43 (above the 0.30 cutoff), a single-token match
≈0.27 (below it), an absent token yields no hits.
"""

from dataclasses import replace

import pytest

from rag_for_invoices import bridge, observability, server
from rag_for_invoices.config import load_config
from rag_for_invoices.ingestion.invoice_json import Invoice
from rag_for_invoices.observability import iter_events

CUTOFF = 0.30


def read_jsonl(path):
    """Lines of the redirected event log (``event_log`` fixture)."""
    return list(iter_events(path))


def _seed(harness, *, stem, vendor, customer, date, total, status):
    """One stored invoice: row + tracking status + bm25-able clean text."""
    values = Invoice(
        invoice_number=f"INV-{stem}",
        invoice_date=date,
        currency="EUR",
        total=total,
        bill_from={
            "name": vendor,
            "address": f"{vendor} HQ",
            "email": f"ap@{stem}.example",
        },
        bill_to={"name": customer, "address": "1 Customer Way"},
        line_items=[],
    ).model_dump()
    row_id = harness.sqlite().upsert_invoice(values, f"/seed/{stem}.png")
    harness.sqlite().set_tracking(row_id, extraction_status=status)
    return row_id


def _seed_corpus(harness) -> dict[str, int]:
    """The three-row corpus every scenario below builds on."""
    ids = {
        "w1": _seed(
            harness,
            stem="w1",
            vendor="Nordwind Logistics AB",
            customer="Acme Corp",
            date="2026-03-15",
            total=1250.0,
            status="SUCCESS",
        ),
        "w2": _seed(
            harness,
            stem="w2",
            vendor="Nordwind Freight GmbH",
            customer="Globex Corp",
            date="2026-07-02",
            total=890.0,
            status="ERROR",
        ),
        "w3": _seed(
            harness,
            stem="w3",
            vendor="Zqxcom Inc",
            customer="Acme Corp",
            date="2026-07-30",
            total=450.0,
            status="SUCCESS",
        ),
    }
    texts = {
        "w1": "invoice record: zqxwidget zqxvoltage equipment rental services",
        "w2": "invoice record: zqxglobe freight logistics services",
        "w3": "invoice record: zqxcom consulting professional hours",
    }
    for stem, row_id in ids.items():
        harness.sqlite().set_clean_text(row_id, texts[stem])
    return ids


@pytest.fixture
def tools(tmp_path, monkeypatch) -> dict:
    """Bridge-bound tool bodies, with a deterministic 0.30 cutoff stubbed."""
    cfg = replace(
        load_config(),
        inbox_dir=tmp_path / "inbox",
        outbox_dir=tmp_path / "outbox",
        db_dir=tmp_path / "dbs",
        bm25_confidence_cutoff=CUTOFF,
    )
    monkeypatch.setattr(server, "load_config", lambda: cfg)
    by_name = {t.name: t for t in bridge.build_tools(server.mcp)}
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
    return by_name


def _call(tools, name, **kwargs):
    return tools[name].func(**kwargs)


# -- bm25_search ---------------------------------------------------------------


class TestBm25Search:
    def test_two_token_query_lands_above_cutoff(self, storage, tools):
        ids = _seed_corpus(storage)

        data = _call(tools, "bm25_search", query="zqxwidget zqxvoltage")

        assert set(data) == {"query", "k", "cutoff", "hits"}
        assert data["cutoff"] == CUTOFF
        assert data["k"] == 8
        assert data["hits"], "a real two-token match must score"
        top = data["hits"][0]
        assert top["row_id"] == ids["w1"]
        assert top["confidence"] > CUTOFF
        assert top["above_cutoff"] is True

    def test_single_token_query_stays_below_cutoff(self, storage, tools):
        _seed_corpus(storage)

        data = _call(tools, "bm25_search", query="zqxwidget")

        assert data["hits"], "one shared token is a weak match, not zero"
        assert all(hit["above_cutoff"] is False for hit in data["hits"])
        assert all(0.0 < hit["confidence"] < CUTOFF for hit in data["hits"])

    def test_absent_token_gives_empty_hits(self, storage, tools):
        _seed_corpus(storage)

        data = _call(tools, "bm25_search", query="zzqqabsent")

        assert data["hits"] == []
        assert data["query"] == "zzqqabsent"

    def test_empty_corpus_returns_empty_hits(self, tools):
        # No rows at all: "nothing matched", not a crash.
        data = _call(tools, "bm25_search", query="zqxwidget")
        assert data["hits"] == []

    # -- fallback observability (P2-4) ------------------------------------

    def test_circuit_open_zero_hit_query_is_recorded(self, storage, tools, event_log):
        _seed_corpus(storage)

        data = _call(tools, "bm25_search", query="zzqqabsent")  # no shared token

        assert data["hits"] == []
        lines = read_jsonl(event_log)
        assert [line["kind"] for line in lines] == ["bm25_circuit_open"]
        line = lines[0]
        assert line["name"] == "bm25_search"
        assert line["reason"] == "zero_hits"
        assert line["query"] == "zzqqabsent"
        assert line["hit_count"] == 0
        assert line["cutoff"] == CUTOFF

    def test_circuit_open_under_cutoff_query_is_recorded(self, storage, tools, event_log):
        _seed_corpus(storage)

        # One shared token: real (non-empty) hits, all below the cutoff.
        # Both lines land: the circuit is open (a fallback state) AND the
        # non-empty hits were served, so the P2-5 confidence sample rides along.
        data = _call(tools, "bm25_search", query="zqxwidget")

        lines = read_jsonl(event_log)
        assert [line["kind"] for line in lines] == [
            "bm25_circuit_open",
            "retrieval_confidence",
        ]
        open_line = lines[0]
        assert open_line["reason"] == "under_cutoff"
        assert open_line["hit_count"] == len(data["hits"])
        sample = lines[1]
        assert sample["source"] == "bm25"
        assert sample["top1_confidence"] == data["hits"][0]["confidence"]

    def test_circuit_closed_when_a_hit_clears_the_cutoff(self, storage, tools, event_log):
        _seed_corpus(storage)

        # A strong match: the top hit clears the cutoff — circuit closed,
        # and opening it would be a false positive.
        data = _call(tools, "bm25_search", query="zqxwidget zqxvoltage")

        assert data["hits"] and any(hit["above_cutoff"] for hit in data["hits"])
        # The P2-5 confidence sample may land in the log — it is a monitor,
        # not a fallback state.
        assert "bm25_circuit_open" not in [line["kind"] for line in read_jsonl(event_log)]

    def test_hostile_k_still_returns_a_usable_call(self, storage, tools):
        _seed_corpus(storage)

        data = _call(tools, "bm25_search", query="zqxwidget", k=0)

        assert data["k"] == 1  # clamped, not zero
        assert isinstance(data["hits"], list)

    def test_description_documents_shape_without_section_headings(self, tools):
        import asyncio

        async def _describe():
            from fastmcp.client import Client
            from fastmcp.client.transports import FastMCPTransport

            async with Client(FastMCPTransport(server.mcp)) as client:
                listed = await client.list_tools()
            return {t.name: t.description for t in listed}

        desc = asyncio.run(_describe())["bm25_search"]
        assert "row_id" in desc
        assert "above_cutoff" in desc
        assert "Returns" in desc  # prose survives the parser...
        assert "Args:" not in desc  # ...headings don't
        assert "Returns:" not in desc


# -- vector_search -------------------------------------------------------------


class TestVectorSearch:
    def test_searches_ingested_chunks_and_carries_row_id(self, storage, tools):
        ids = _seed_corpus(storage)
        chroma = storage.chroma()
        chroma.add_chunks(
            ids["w2"],
            "# Freight\n\nZqxglobe handled the zqxdelta port crossing for Globex.",
        )
        chroma.add_chunks(
            ids["w3"],
            "# Consulting\n\nZqxcom billed zqxdelta hours to Acme Corp.",
        )

        data = _call(tools, "vector_search", query="zqxdelta")

        assert set(data) == {"query", "k", "hits"}
        assert {hit["invoice_id"] for hit in data["hits"]} == {ids["w2"], ids["w3"]}
        for hit in data["hits"]:
            assert hit["above_cutoff"] is False  # the gate belongs to BM25
            assert 0.0 <= hit["confidence"] <= 1.0
            assert hit["text"].strip()

    def test_empty_collection_returns_empty_hits(self, storage, tools):
        _seed_corpus(storage)  # rows exist, but nothing was ever ingested

        data = _call(tools, "vector_search", query="zqxdelta")

        assert data["hits"] == []


# -- P2-5: retrieval_confidence samples --------------------------------------


class TestRetrievalConfidence:
    def test_served_top1_is_sampled_into_the_event_log(self, storage, tools, event_log):
        _seed_corpus(storage)

        data = _call(tools, "bm25_search", query="zqxwidget zqxvoltage")

        lines = read_jsonl(event_log)
        assert [line["kind"] for line in lines] == ["retrieval_confidence"]
        line = lines[0]
        assert line["source"] == "bm25"
        assert line["top1_confidence"] == data["hits"][0]["confidence"]
        assert line["hit_count"] == len(data["hits"])

    def test_vector_top1_is_sampled_separately_from_bm25(self, storage, tools, event_log):
        ids = _seed_corpus(storage)
        chroma = storage.chroma()
        chroma.add_chunks(ids["w2"], "# Freight\n\nZqxglobe took the zqxsigma crossing.")

        _call(tools, "bm25_search", query="zqxwidget")  # one BM25 search
        data = _call(tools, "vector_search", query="zqxsigma")

        samples = [l for l in read_jsonl(event_log) if l["kind"] == "retrieval_confidence"]
        assert len(samples) == 2  # one per served search, each tool's own sample
        vector = [line for line in samples if line["source"] == "vector_search"]
        assert len(vector) == 1
        assert vector[0]["top1_confidence"] == data["hits"][0]["confidence"]
        assert vector[0]["hit_count"] == len(data["hits"])

    def test_empty_hits_do_not_sample_confidence(self, storage, tools, event_log):
        _seed_corpus(storage)

        data = _call(tools, "bm25_search", query="zzqqabsent")

        assert data["hits"] == []
        samples = [
            line for line in read_jsonl(event_log) if line["kind"] == "retrieval_confidence"
        ]
        assert samples == []  # an empty circuit-open line still lands, a sample never

    def test_harness_context_tags_the_sample(self, storage, tools, event_log):
        # The A/B harness pins (qid, variant) around each gold question; the
        # tool must stamp both onto the event line so the metrics table joins.
        _seed_corpus(storage)
        observability.set_search_context(qid="q-harness", variant="production")
        try:
            data = _call(tools, "bm25_search", query="zqxwidget zqxvoltage")
        finally:
            observability.set_search_context(None, None)

        samples = [
            line for line in read_jsonl(event_log) if line["kind"] == "retrieval_confidence"
        ]
        assert len(samples) == 1
        line = samples[0]
        assert line["qid"] == "q-harness"
        assert line["variant"] == "production"
        assert line["hit_count"] == len(data["hits"])
        assert line["min_confidence"] <= line["avg_confidence"] <= line["top1_confidence"]


# -- get_ground_truth ------------------------------------------------------------


class TestGetGroundTruth:
    def test_returns_the_full_authoritative_row(self, storage, tools):
        ids = _seed_corpus(storage)

        data = _call(tools, "get_ground_truth", row_id=ids["w1"])

        assert data["found"] is True
        assert data["row_id"] == ids["w1"]
        row = data["data"]
        assert row["invoice_number"] == "INV-w1"
        assert row["invoice_date"] == "2026-03-15"
        assert row["total"] == pytest.approx(1250.0)
        assert row["bill_from_name"] == "Nordwind Logistics AB"
        assert row["extraction_status"] == "SUCCESS"
        assert row["created_at"]
        assert data["image_path"] == "/seed/w1.png"

    def test_error_fields_pass_through_verbatim(self, storage, tools):
        ids = _seed_corpus(storage)

        data = _call(tools, "get_ground_truth", row_id=ids["w2"])

        assert data["data"]["extraction_status"] == "ERROR"

    def test_unknown_row_id_reports_not_found(self, tools):
        data = _call(tools, "get_ground_truth", row_id=999999)
        assert data == {"row_id": 999999, "found": False, "data": None, "image_path": None}

    def test_non_integer_row_id_is_rejected_by_the_schema(self, storage, tools):
        # The ``int`` type is enforced at the schema boundary — a string must
        # surface as a tool error, never degenerate into a silent
        # "not found". (The ``int()`` in the body is a second line of defense
        # for direct, non-client invocation.)
        from fastmcp.exceptions import ToolError

        with pytest.raises(ToolError):
            _call(tools, "get_ground_truth", row_id="not-a-row")


# -- query_invoices ---------------------------------------------------------------


class TestQueryInvoices:
    def test_no_filters_returns_every_row(self, storage, tools):
        ids = _seed_corpus(storage)

        data = _call(tools, "query_invoices")

        assert data["count"] == 3
        assert {row["id"] for row in data["rows"]} == set(ids.values())
        for row in data["rows"]:
            assert row["invoice_number"].startswith("INV-")

    def test_vendor_substring_matches_both_nordwind_rows(self, storage, tools):
        ids = _seed_corpus(storage)

        data = _call(tools, "query_invoices", bill_from="nordwind")

        assert data["count"] == 2
        assert {row["id"] for row in data["rows"]} == {ids["w1"], ids["w2"]}

    def test_customer_substring_is_case_insensitive(self, storage, tools):
        ids = _seed_corpus(storage)

        data = _call(tools, "query_invoices", bill_to="ACME")

        assert data["count"] == 2  # w1, w3
        assert {row["id"] for row in data["rows"]} == {ids["w1"], ids["w3"]}

    def test_exact_date(self, storage, tools):
        ids = _seed_corpus(storage)

        data = _call(tools, "query_invoices", invoice_date="2026-07-02")

        assert data["count"] == 1
        assert data["rows"][0]["id"] == ids["w2"]

    def test_inclusive_date_range(self, storage, tools):
        ids = _seed_corpus(storage)

        data = _call(tools, "query_invoices", invoice_date_from="2026-07-01")

        assert data["count"] == 2  # 07-02, 07-30
        assert {row["id"] for row in data["rows"]} == {ids["w2"], ids["w3"]}

        data = _call(tools, "query_invoices", invoice_date_to="2026-06-01")
        assert data["count"] == 1
        assert data["rows"][0]["id"] == ids["w1"]

    def test_error_status_filter(self, storage, tools):
        ids = _seed_corpus(storage)

        data = _call(tools, "query_invoices", extraction_status="ERROR")

        assert data["count"] == 1
        assert data["rows"][0]["id"] == ids["w2"]
        assert data["rows"][0]["extraction_status"] == "ERROR"

    def test_date_and_customer_combine_with_and(self, storage, tools):
        ids = _seed_corpus(storage)

        data = _call(
            tools, "query_invoices", bill_to="acme", invoice_date_from="2026-07-01"
        )

        assert data["count"] == 1  # w3: Acme + July
        assert data["rows"][0]["id"] == ids["w3"]

    def test_no_match_is_zero_rows_not_an_error(self, storage, tools):
        _seed_corpus(storage)

        data = _call(tools, "query_invoices", bill_from="nordwint")  # typo

        assert data == {"count": 0, "rows": []}

    def test_limit_caps_the_rows(self, storage, tools):
        _seed_corpus(storage)

        data = _call(tools, "query_invoices", limit=1)

        assert data["count"] == 1
        assert len(data["rows"]) == 1


# -- bridge surfacing -------------------------------------------------------------


class TestRetrievalToolsInBridge:
    def test_bridge_binds_all_tools(self, tools):
        assert set(tools) == {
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

    def test_retrieval_args_models_match_the_tool_signatures(self, tools):
        bm25 = tools["bm25_search"].args_schema.model_fields
        assert set(bm25) == {"query", "k"}
        assert bm25["query"].annotation is str

        vec = tools["vector_search"].args_schema.model_fields
        assert set(vec) == {"query", "k"}

        gt = tools["get_ground_truth"].args_schema.model_fields
        assert set(gt) == {"row_id"}

        qi = tools["query_invoices"].args_schema.model_fields
        assert set(qi) == {
            "invoice_date",
            "invoice_date_from",
            "invoice_date_to",
            "due_date",
            "due_date_from",
            "due_date_to",
            "bill_from",
            "bill_to",
            "extraction_status",
            "limit",
        }
