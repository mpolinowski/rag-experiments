"""Offline tests for the local fallback event spine (P2-4).

The contract under test: the JSONL line is the *system of record* for
fallback events — written first, always, and independent of whether a
Langfuse client is present. These tests exercise the spine directly; the
remote half (best-effort Langfuse mirror) is covered in test_langfuse.
"""

from __future__ import annotations

from pathlib import Path

from rag_for_invoices import observability as obs
from rag_for_invoices.observability import iter_events, record_event


class TestRecordEvent:
    def test_line_shape_and_append_order(self, event_log):
        record_event("prompt_fallback", name="qgen_7b", labels=["a", "b"])
        record_event("rails_error", exc_type="RuntimeError", exc="boom")

        lines = iter_events(event_log)
        assert [line["kind"] for line in lines] == ["prompt_fallback", "rails_error"]

        # ``ts`` first (stable sort order), then the kind, then the fields.
        assert list(lines[0]) == ["ts", "kind", "name", "labels"]
        assert lines[0]["ts"].startswith("20")  # ISO UTC timestamp
        assert lines[1]["exc_type"] == "RuntimeError"
        assert lines[1]["exc"] == "boom"

    def test_record_event_returns_the_written_path(self, event_log):
        assert record_event("cap_exceeded") == Path(event_log)
        assert record_event("rails_error", name="query") == Path(event_log)
        assert Path(event_log).read_text().count("\n") == 2

    def test_uncreatable_directory_is_fail_soft(self, monkeypatch, tmp_path):
        # A logs/ directory that cannot be created (a *file* sitting in the
        # way of the parent) must not raise — a fallback alert must never
        # take the pipeline down with it.
        blocker = tmp_path / "wall"
        blocker.write_text("")

        monkeypatch.setenv("RAG_EVENT_LOG", str(tmp_path / "wall" / "deeper" / "events.jsonl"))
        result = record_event("rails_error")

        assert result is None


class TestIterEvents:
    def test_missing_file_yields_empty_list(self, event_log):
        assert iter_events(event_log) == []

    def test_corrupt_lines_are_skipped_not_fatal(self, event_log):
        path = Path(event_log)
        path.write_text(
            "not json at all\n"
            '{"ts": "2026-01-01T00:00:00Z", "kind": "prompt_fallback", "name": "x"}\n'
            "[]\n"
        )

        lines = iter_events(event_log)

        assert [line["kind"] for line in lines] == ["prompt_fallback"]

    def test_default_event_path_resolves_live_env(self, monkeypatch, tmp_path):
        expected = tmp_path / "elsewhere" / "events.jsonl"
        monkeypatch.setenv("RAG_EVENT_LOG", str(expected))

        assert obs.default_event_path() == expected


class TestSearchContext:
    def test_set_and_reset_round_trip(self):
        # Module-global state, so this test pins and then resets its own pair —
        # it must leave the context cleared for whatever runs next.
        obs.set_search_context(qid="q-1", variant="production")
        assert obs.get_search_context() == {"qid": "q-1", "variant": "production"}

        obs.set_search_context(None, None)
        assert obs.get_search_context() == {"qid": None, "variant": None}
