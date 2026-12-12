"""rag_multisearch — Postgres-only multisearch reproduction.

One database, three retrieval shapes over the same rows:
  * keyword  — pg_textsearch BM25 (`<@> to_bm25query`, negative scores)
  * semantic — pgvector cosine (`<=>`, embeddings from local Ollama)
  * hybrid   — reciprocal rank fusion of the two, in SQL

The point is comparison against rag_for_invoices' three-service stack
(SQLite ground truth + bm25s + Chroma), not replacing it.
"""