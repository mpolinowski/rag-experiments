"""Shared fixtures for the test suite (extraction core, offline storage)."""

from __future__ import annotations

import math
import zlib
from pathlib import Path

import pytest

from rag_for_invoices.ingestion import loop
from rag_for_invoices.ingestion.preprocessing.attempt_store import AttemptStore
from rag_for_invoices.storage import ChromaStore, InvoiceStore


class FakeEmbeddings:
    """Deterministic offline embeddings: normalized one-hot word-bag over 16
    dims, bucketed by crc32. No network, no model — just enough structure for
    chunking to succeed.

    langchain 1.x requires BOTH ``embed_documents`` and ``embed_query``
    (singular) on every Embeddings implementation."""

    _DIM = 16

    def _embed(self, words: list[str]) -> list[float]:
        v = [0.0] * self._DIM
        for w in words:
            v[zlib.crc32(w.encode()) % self._DIM] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: list[str]):
        return [self._embed(t.lower().split()) for t in texts]

    def embed_query(self, text: str):
        return self._embed(text.lower().split())


class StorageHarness:
    """The offline storage stack behind ``loop``'s config-bound factories.

    Real ``InvoiceStore`` + ``ChromaStore``, but rooted in ``tmp_path`` —
    created lazily on first call so tests that never reach the winner
    branch of ``_finalize`` never pay for a Chroma client. Every test that
    finalizes a payload must use this; the real ``db_dir`` stays untouched."""

    def __init__(self, db_dir: Path):
        self._db_dir = db_dir
        self._sqlite: InvoiceStore | None = None
        self._chroma: ChromaStore | None = None

    def sqlite(self) -> InvoiceStore:
        if self._sqlite is None:
            self._sqlite = InvoiceStore(self._db_dir / "invoices.sqlite")
        return self._sqlite

    def chroma(self) -> ChromaStore:
        if self._chroma is None:
            self._chroma = ChromaStore(self._db_dir / "chroma", FakeEmbeddings())
        return self._chroma

    def close(self) -> None:
        if self._sqlite is not None:
            self._sqlite.close()
            self._sqlite = None
        if self._chroma is not None:
            self._chroma.close()
            self._chroma = None


@pytest.fixture(autouse=True)
def langfuse_off(monkeypatch):
    """P7 guard: no test may talk to the live Langfuse server.

    The project ``.env`` carries working keys and the local server runs —
    so every test starts with the keys removed and the integration module's
    cached client/caches cleared. Tests that want the Langfuse-*on* path
    (tests/test_langfuse.py) install a fake client explicitly, which this
    does not touch."""
    from rag_for_invoices import langfuse_integration as lf

    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_AB_RATIO", raising=False)
    lf.reset()
    yield
    lf.reset()


@pytest.fixture(autouse=True)
def rails_off(monkeypatch):
    """P? guard: no test may talk to the live guardrails stack (Ollama, etc.).

    ``rails_enabled`` defaults to True in production — the security control
    is "on" out of the box — but the suite is fully offline, so every test
    starts with the gate short-circuited and the client cache cleared. Tests
    that exercise the gate itself (tests/test_guardrails.py, and the seam
    tests below) patch ``guardrails._get_rails`` / ``agent.check_query`` /
    ``loop.check_ingestion`` and re-enable the flag explicitly; none of them
    can reach the real ``nemoguardrails`` import."""
    from rag_for_invoices import guardrails

    monkeypatch.setenv("RAILS_ENABLED", "false")
    guardrails.reset()
    yield
    guardrails.reset()


@pytest.fixture
def store(tmp_path):
    # Deliberately a not-yet-existing path: the store is expected to create
    # its own parent directories (DB lives with the install, not in CWD).
    attempt_store = AttemptStore(tmp_path / "nested" / "deep" / "attempts.sqlite")
    yield attempt_store
    attempt_store.close()


@pytest.fixture(autouse=True)
def storage(tmp_path, monkeypatch) -> StorageHarness:
    """Point ``loop``'s storage factories at ``tmp_path`` (fake embeddings).

    Autouse because any test that reaches the winner branch of ``_finalize``
    would otherwise write into the real install's ``db_dir`` and talk to a
    live Ollama — the harness must exist for *every* test. Tests that want to
    assert against the backing stores just request ``storage`` by name and
    reach for ``storage.sqlite()`` / ``storage.chroma()``."""
    harness = StorageHarness(tmp_path / "dbs")
    monkeypatch.setattr(loop, "_embeddings", lambda: FakeEmbeddings())
    monkeypatch.setattr(loop, "_sqlite_store", harness.sqlite)
    monkeypatch.setattr(loop, "_chroma_store", harness.chroma)
    yield harness
    harness.close()


@pytest.fixture(autouse=True)
def event_log(tmp_path, monkeypatch) -> Path:
    """P2-4 guard: no test may write into the real package's event log.

    The local fallback JSONL (``observability``) resolves its path at call
    time from ``$RAG_EVENT_LOG``, so the env redirect is all that is needed
    — there is no module state to reset. Tests that assert on the event
    lines request ``event_log`` by name and read the returned path."""
    from rag_for_invoices import observability

    path = tmp_path / "events.jsonl"
    monkeypatch.setenv("RAG_EVENT_LOG", str(path))
    assert observability.default_event_path() == path
    yield path


@pytest.fixture(autouse=True)
def ab_log(tmp_path, monkeypatch) -> Path:
    """P4.4 guard: no test may append verdicts to the real package's
    AB_LOG.md (the ``logs/`` dir holds live E2E artifacts).

    ``server._ab_log_path`` resolves from ``$RAG_AB_LOG`` at call time —
    same env-redirect contract as ``event_log``, no module state to reset.
    Tests that assert on verdict lines request ``ab_log`` by name."""
    from rag_for_invoices import server

    path = tmp_path / "AB_LOG.md"
    monkeypatch.setenv("RAG_AB_LOG", str(path))
    assert server._ab_log_path() == path
    yield path


@pytest.fixture(autouse=True)
def chat_budget_state(tmp_path, monkeypatch) -> Path:
    """P2-6 guard: no test may tick the real package's daily chat budget.

    ``budget.daily_budget_state_path()`` resolves the counter file at call
    time from ``$RAG_CHAT_BUDGET_STATE`` — same env-redirect contract as
    ``event_log``, so there is no module state to reset."""
    from rag_for_invoices import budget

    path = tmp_path / "chat_budget.json"
    monkeypatch.setenv("RAG_CHAT_BUDGET_STATE", str(path))
    assert budget.daily_budget_state_path() == path
    yield path
