"""Storage layer for extracted invoices.

Three stores, one ground truth:

- ``sqlite_store`` — one row per invoice (schema generated from the Pydantic
  ``Invoice`` model), keyed by the image path; re-ingestion updates the row
  in place and keeps the same id. Six tracking columns (``extraction_status``,
  ``ocr_retries``, ``best_score``, ``markdown_path``, ``original_path``,
  ``processed_path``) are managed by P3's inbox->outbox move.
- ``chroma_store``  — Markdown chunks from the HTML/Markdown pass, embedded
  and appended (never replaced) into a persistent ChromaDB collection. Every
  chunk carries the SQLite row id as metadata.
- ``bm25``          — lightweight in-memory BM25 ranking over the cleaned
  ``clean_text`` column of every ingested invoice.

``postgres_store`` mirrors ``sqlite_store`` and ``chroma_store`` server-side
— same method surface, same identity fold, same score conventions — behind
``POSTGRES_DSN``. ``ingestion/loop.py`` picks the backend per call, so every
consumer sees one contract either way.

``clean_text`` / ``tokenize`` live in ``ingestion.text_clean`` (single copy)
and are re-exported here so retrieval code has one import site.

Retrieval is always linkable back to its SQLite row. Retrieval *tools* on top
of these are a later phase; these are plain function/class APIs with offline
tests.
"""

from ..ingestion.text_clean import clean_text, tokenize
from .bm25 import normalize_score, search as bm25_search
from .chroma_store import ChromaStore
from .postgres_store import PostgresChunkStore, PostgresInvoiceStore
from .sqlite_store import InvoiceStore, schema_columns

__all__ = [
    "InvoiceStore",
    "schema_columns",
    "ChromaStore",
    "PostgresChunkStore",
    "PostgresInvoiceStore",
    "bm25_search",
    "normalize_score",
    "clean_text",
    "tokenize",
]
