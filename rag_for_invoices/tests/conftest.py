"""Shared fixtures for the extraction test suite (P1)."""

from __future__ import annotations

import pytest

from rag_for_invoices.ingestion.preprocessing.attempt_store import AttemptStore


@pytest.fixture
def store(tmp_path):
    # Deliberately a not-yet-existing path: the store is expected to create
    # its own parent directories (DB lives with the install, not in CWD).
    attempt_store = AttemptStore(tmp_path / "nested" / "deep" / "attempts.sqlite")
    yield attempt_store
    attempt_store.close()
