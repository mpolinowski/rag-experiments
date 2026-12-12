"""The three retrieval shapes — direct ports of the demo's search_*.sql.

Score semantics, kept honest and raw (no normalization here):
  * keyword: pg_textsearch BM25, scores are NEGATIVE — more negative = better.
    The repo's MCP ``bm25_search`` normalizes to s/(1+s) and applies a 0.30
    cutoff; these are the pre-normalization numbers.
  * semantic: pgvector cosine DISTANCE via ``<=>`` (0 = identical, 2 =
    opposite). similarity = 1 - distance is included for convenience; the
    repo's ``_vector_confidence`` maps distance differently (1 - d/2).
  * hybrid: plain RRF over row_number() ranks, fused IN SQL — weights are
    explicit parameters, not agent judgment.
"""

from __future__ import annotations

import psycopg

# Headline markers: distinctive enough to survive escaping in the UI, ASCII
# enough that ts_headline's option parser never chokes.
_HEADLINE_OPTS = "StartSel=BM25START,StopSel=BM25END,MaxWords=45,MinWords=18,MaxFragments=2"

_KEYWORD_SQL = f"""
WITH candidates AS MATERIALIZED (
    SELECT id, search_text <@> to_bm25query(%(q)s, 'invoices_search_bm25') AS score
    FROM invoices
    ORDER BY search_text <@> to_bm25query(%(q)s, 'invoices_search_bm25')
    LIMIT %(limit)s
), top_results AS MATERIALIZED (
    SELECT * FROM candidates WHERE score < 0 ORDER BY score, id LIMIT %(limit)s
)
SELECT a.id, a.invoice_number, a.bill_from_name, a.bill_to_name, a.total,
       t.score,
       ts_headline('english', coalesce(a.clean_text, ''),
                   plainto_tsquery('english', %(q)s), '{_HEADLINE_OPTS}') AS snippet
FROM top_results t JOIN invoices a USING (id)
ORDER BY t.score, a.id
"""

_SEMANTIC_SQL = f"""
WITH top_results AS MATERIALIZED (
    SELECT id, embedding <=> %(embedding)s::vector AS distance
    FROM invoices
    WHERE embedding IS NOT NULL
    ORDER BY embedding <=> %(embedding)s::vector
    LIMIT %(limit)s
)
SELECT a.id, a.invoice_number, a.bill_from_name, a.bill_to_name, a.total,
       t.distance, 1 - t.distance AS similarity,
       ts_headline('english', coalesce(a.clean_text, ''),
                   plainto_tsquery('english', %(q)s), '{_HEADLINE_OPTS}') AS snippet
FROM top_results t JOIN invoices a USING (id)
ORDER BY t.distance, a.id
"""

_HYBRID_SQL = f"""
WITH keyword_candidates AS MATERIALIZED (
    SELECT id, search_text <@> to_bm25query(%(q)s, 'invoices_search_bm25') AS score
    FROM invoices
    ORDER BY search_text <@> to_bm25query(%(q)s, 'invoices_search_bm25')
    LIMIT %(candidates)s
), vector_candidates AS MATERIALIZED (
    SELECT id, embedding <=> %(embedding)s::vector AS distance
    FROM invoices
    WHERE embedding IS NOT NULL
    ORDER BY embedding <=> %(embedding)s::vector
    LIMIT %(candidates)s
), keyword_ranks AS (
    SELECT id, row_number() OVER (ORDER BY score, id) AS rank
    FROM keyword_candidates WHERE score < 0
), vector_ranks AS (
    SELECT id, row_number() OVER (ORDER BY distance, id) AS rank
    FROM vector_candidates
), contributions AS (
    SELECT id, %(kw_weight)s::double precision / (60 + rank) AS contribution
    FROM keyword_ranks
    UNION ALL
    SELECT id, %(vec_weight)s::double precision / (60 + rank) AS contribution
    FROM vector_ranks
), top_results AS MATERIALIZED (
    SELECT id, sum(contribution) AS score
    FROM contributions
    GROUP BY id ORDER BY score DESC, id LIMIT %(limit)s
)
SELECT a.id, a.invoice_number, a.bill_from_name, a.bill_to_name, a.total,
       t.score,
       ts_headline('english', coalesce(a.clean_text, ''),
                   plainto_tsquery('english', %(q)s), '{_HEADLINE_OPTS}') AS snippet
FROM top_results t JOIN invoices a USING (id)
ORDER BY t.score DESC, a.id
"""


def keyword_search(conn: psycopg.Connection, q: str, limit: int = 8) -> list[dict]:
    """BM25 keyword search. Raw negative scores; empty list when nothing scores < 0."""
    with conn.cursor() as cur:
        cur.execute(_KEYWORD_SQL, {"q": q, "limit": limit})
        return [dict(row) for row in cur.fetchall()]


def semantic_search(
    conn: psycopg.Connection, q: str, embedding: list[float], limit: int = 8
) -> list[dict]:
    """Cosine-distance search over stored embeddings."""
    with conn.cursor() as cur:
        cur.execute(_SEMANTIC_SQL, {"q": q, "embedding": embedding, "limit": limit})
        return [dict(row) for row in cur.fetchall()]


def hybrid_search(
    conn: psycopg.Connection,
    q: str,
    embedding: list[float],
    kw_weight: float,
    vec_weight: float,
    candidates: int,
    limit: int,
) -> list[dict]:
    """RRF fusion of the two retrievals, fused in SQL."""
    with conn.cursor() as cur:
        cur.execute(
            _HYBRID_SQL,
            {
                "q": q,
                "embedding": embedding,
                "kw_weight": kw_weight,
                "vec_weight": vec_weight,
                "candidates": candidates,
                "limit": limit,
            },
        )
        return [dict(row) for row in cur.fetchall()]