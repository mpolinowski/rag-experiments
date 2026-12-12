-- Invoice schema: the demo's `articles` shape, adapted to the rag_for_invoices
-- ground truth. One row per invoice (demo-faithful: ONE vector per document —
-- the repo's Chroma store chunks at 1000/150 instead; see README).
--
-- embedding is vector(1024): qwen3-embedding:0.6b's dimension, verified live.
-- If you swap EMBED_MODEL, change this DDL to match or inserts will fail.

CREATE TABLE IF NOT EXISTS invoices (
  id                integer PRIMARY KEY,
  invoice_number    text,
  invoice_date      text,
  due_date          text,
  currency          text,
  bill_from_name    text,
  bill_to_name      text,
  subtotal          double precision,
  tax_amount        double precision,
  total             double precision,
  payment_terms     text,
  extraction_status text,
  clean_text        text,
  -- Demo's generated-column trick: one rankable text field per row.
  search_text       text GENERATED ALWAYS AS (
    coalesce(invoice_number, '') || ' ' ||
    coalesce(bill_from_name, '') || ' ' ||
    coalesce(bill_to_name, '') || ' ' ||
    coalesce(clean_text, '')
  ) STORED,
  embedding          vector(1024)
);

-- BM25 keyword index (pg_textsearch). Scores from `<@>` are NEGATIVE:
-- more negative = better match. Thresholds are corpus/query-specific,
-- not probabilities.
CREATE INDEX IF NOT EXISTS invoices_search_bm25 ON invoices
  USING bm25(search_text) WITH (text_config = 'english');

-- Semantic index. The demo uses vectorscale's diskann; vectorscale is not
-- packaged for PG18, so this is pgvector HNSW — same vector_cosine_ops
-- operator class, same `<=>` query path. At 7 rows either is a formality.
CREATE INDEX IF NOT EXISTS invoices_embedding_hnsw ON invoices
  USING hnsw (embedding vector_cosine_ops);