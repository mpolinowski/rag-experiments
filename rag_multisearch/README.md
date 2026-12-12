# rag-multisearch

Postgres-only reproduction of the multisearch experiment: **one database,
three retrieval shapes, zero external search services.**

| mode | engine | score semantics |
|---|---|---|
| keyword | pg_textsearch BM25 (`<@> to_bm25query`) | **negative** — more negative = better |
| semantic | pgvector cosine (`<=>`) | distance 0–2, lower = better |
| hybrid | RRF over `row_number()` ranks, fused **in SQL** | positive, higher = better |

Source data: the 7 invoices from `rag_for_invoices`' SQLite ground truth
(`src/rag_for_invoices/db/invoices.sqlite`), embedded with local Ollama
(`qwen3-embedding:0.6b`, 1024-dim). No cloud calls anywhere.

![rag-multisearch architecture](./rag_multisearch_architecture.png)

## Why this exists

`rag_for_invoices` spreads retrieval across three services (SQLite ground
truth + bm25s corpus + Chroma chunks). This project asks: can Postgres alone
do the same job? The comparison target is the MCP `bm25_search` /
`vector_search` tool contracts in `rag_for_invoices/src/rag_for_invoices/
server.py`.

## Quick start

```bash
# 1. Postgres 18 + extensions (pg_textsearch 1.6.1, pgvector 0.8.7, both
#    from PGDG apt — no source build)
docker compose up -d          # exposes host port 5433 (5432 = Langfuse)

# 2. Python side
uv sync
uv run rag-multisearch-ingest   # reads source SQLite -> embeds -> upserts

# 3. Frontend
uv run rag-multisearch-ui        # http://localhost:8400
```

Ingestion is idempotent (upsert by primary key). Re-run it whenever the
source SQLite changes.

## Configuration

Process env > `.env` (copy `.env.example`) > defaults in
`src/rag_multisearch/config.py`. Notable knobs: `PG_PORT` (5433),
`UI_PORT` (8400), `EMBED_MODEL`, `EMBED_DIM` (must match `vector(N)` in
`sql/01_schema.sql`), `SOURCE_SQLITE`.

## Deviations from the upstream demo

1. **HNSW instead of diskann/vectorcale.** vectorscale is not packaged for
   PG18 in PGDG; semantic search uses pgvector's HNSW index with
   `vector_cosine_ops` — same operator class, same `<=>` query path. At 7
   rows the index access method is functionally irrelevant either way.
2. **One vector per invoice, not per chunk.** The repo's Chroma store chunks
   at 1000/150; this reproduction embeds each invoice's `clean_text` whole
   (demo-faithful). Retrieval granularity differs by design.
3. **Hybrid fusion lives in the database.** In `rag_for_invoices` the agent
   judges the fusion; here RRF weights are explicit SQL parameters. That moves
   a judgment call into storage — a deliberate difference, not an oversight.
4. **Raw scores are surfaced, never normalized.** The repo's MCP layer
   normalizes BM25 to `s/(1+s)` with a 0.30 confidence cutoff and maps vector
   distance as `1 - d/2`. The UI shows the raw pg_textsearch/pgvector numbers
   so the comparison stays honest.

## Known quirks

- `embedding` is pinned to `vector(1024)`. Swapping `EMBED_MODEL` for a
  different-dimension model requires re-ingest **and** a DDL change.
- The bm25 index is built over a generated `search_text` column
  (invoice_number + bill_from + bill_to + clean_text), mirroring the demo's
  `articles` shape.
