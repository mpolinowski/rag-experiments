"""rag_for_invoices: local RAG invoice assistant.

Ollama OCR extraction, four-way storage (SQLite ground truth + BM25 +
ChromaDB chunks + outbox files), MCP retrieval tools, a LangGraph chat
agent, and a thin ``rag-for-invoices`` CLI (``rag_for_invoices.main``,
wired in ``pyproject.toml`` as ``rag-for-invoices = rag_for_invoices.main:main``).

Note: do NOT re-export the ``main`` function here — that would shadow the
``rag_for_invoices.main`` module and break ``import rag_for_invoices.main``.
"""

__all__: list[str] = []
