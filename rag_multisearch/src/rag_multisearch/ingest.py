"""Ingest the rag_for_invoices SQLite ground truth into Postgres.

Reads ``invoices`` from the source SQLite (read-only), embeds each row's
text via local Ollama, and upserts into the Postgres table by primary key —
re-running is idempotent, the same rows update in place.

Exit codes follow the repo's standalone-script convention:
``0`` ok, ``1`` other failure, ``2`` Ollama API error. Errors go to stderr.
"""

from __future__ import annotations

import sqlite3
import sys

from . import config, db
from .embed import EmbeddingError, embed

# Columns carried over from the source ground-truth table.
_SOURCE_COLUMNS = (
    "id, invoice_number, invoice_date, due_date, currency, "
    "bill_from_name, bill_to_name, subtotal, tax_amount, total, "
    "payment_terms, extraction_status, clean_text"
)

_UPSERT_SQL = """
INSERT INTO invoices (
    id, invoice_number, invoice_date, due_date, currency,
    bill_from_name, bill_to_name, subtotal, tax_amount, total,
    payment_terms, extraction_status, clean_text, embedding
) VALUES (
    %(id)s, %(invoice_number)s, %(invoice_date)s, %(due_date)s, %(currency)s,
    %(bill_from_name)s, %(bill_to_name)s, %(subtotal)s, %(tax_amount)s, %(total)s,
    %(payment_terms)s, %(extraction_status)s, %(clean_text)s, %(embedding)s
)
ON CONFLICT (id) DO UPDATE SET
    invoice_number    = EXCLUDED.invoice_number,
    invoice_date      = EXCLUDED.invoice_date,
    due_date          = EXCLUDED.due_date,
    currency          = EXCLUDED.currency,
    bill_from_name    = EXCLUDED.bill_from_name,
    bill_to_name      = EXCLUDED.bill_to_name,
    subtotal          = EXCLUDED.subtotal,
    tax_amount        = EXCLUDED.tax_amount,
    total             = EXCLUDED.total,
    payment_terms     = EXCLUDED.payment_terms,
    extraction_status = EXCLUDED.extraction_status,
    clean_text        = EXCLUDED.clean_text,
    embedding         = EXCLUDED.embedding
"""

# Fields concatenated when clean_text is missing — better than embedding NULL.
_FALLBACK_FIELDS = ("invoice_number", "bill_from_name", "bill_to_name", "currency", "payment_terms")


def _read_source() -> list[sqlite3.Row]:
    if not config.SOURCE_SQLITE.exists():
        raise FileNotFoundError(
            f"source SQLite not found: {config.SOURCE_SQLITE} "
            "(set SOURCE_SQLITE or pass a path)"
        )
    con = sqlite3.connect(f"file:{config.SOURCE_SQLITE}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return con.execute(f"SELECT {_SOURCE_COLUMNS} FROM invoices ORDER BY id").fetchall()
    finally:
        con.close()


def _embed_text(row: sqlite3.Row) -> str:
    clean = row["clean_text"]
    if clean and clean.strip():
        return clean
    parts = [str(row[field]) for field in _FALLBACK_FIELDS if row[field]]
    return " ".join(parts)


def ingest() -> dict:
    """Read → embed → upsert. Returns a small summary dict."""
    rows = _read_source()
    if not rows:
        raise RuntimeError(f"no rows in {config.SOURCE_SQLITE}")

    vectors = embed([_embed_text(row) for row in rows])

    records = [
        {
            "id": row["id"],
            "invoice_number": row["invoice_number"],
            "invoice_date": row["invoice_date"],
            "due_date": row["due_date"],
            "currency": row["currency"],
            "bill_from_name": row["bill_from_name"],
            "bill_to_name": row["bill_to_name"],
            "subtotal": row["subtotal"],
            "tax_amount": row["tax_amount"],
            "total": row["total"],
            "payment_terms": row["payment_terms"],
            "extraction_status": row["extraction_status"],
            "clean_text": row["clean_text"],
            "embedding": vectors[i],
        }
        for i, row in enumerate(rows)
    ]

    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(_UPSERT_SQL, records)

    return {"rows": len(records), "embedded": len(vectors), "dim": config.EMBED_DIM}


def main(argv: list[str] | None = None) -> int:
    try:
        summary = ingest()
    except EmbeddingError as exc:
        print(f"ingest: Ollama error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, RuntimeError, sqlite3.Error) as exc:
        print(f"ingest: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 — a DB failure must not traceback-spew
        print(f"ingest: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        # Close the pool explicitly; otherwise its worker threads trip a
        # PythonFinalizationError at interpreter shutdown.
        db.close_pool()
    print(
        f"ingest: {summary['rows']} invoices ({summary['embedded']} embedded, "
        f"dim {summary['dim']}) -> {config.PG_HOST}:{config.PG_PORT}/{config.PG_DB}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())