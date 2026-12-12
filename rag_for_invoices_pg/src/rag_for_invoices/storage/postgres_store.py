"""Postgres backend: the SQLite ground truth and Chroma chunks, server-side.

Backend selection is one branch in ``ingestion/loop.py``: with
``POSTGRES_DSN`` set, the loop factories serve both stores from Postgres;
unset, the SQLite + Chroma path stays byte-identical. This module mirrors
``sqlite_store.InvoiceStore`` and ``chroma_store.ChromaStore`` method for
method — same return shapes, same identity semantics — adapting SQL only
where the dialect demands it:

- ``?`` placeholders -> ``%s``;
- ``GROUP_CONCAT`` -> ``string_agg``;
- ``lastrowid`` -> ``INSERT ... RETURNING id``;
- ``INSERT OR IGNORE`` -> ``INSERT ... ON CONFLICT DO NOTHING``;
- the identity fold trims with ``btrim`` over the same six code points
  SQLite trims, spelled with ``chr()`` so neither side depends on string
  literal escape processing — ``(invoice_number, due_date)`` buckets
  therefore agree byte for byte across backends.

Connection pooling mirrors ``rag_multisearch``: one pool per DSN, per-
connection setup (pgvector type registration, English text search config,
statement timeout), autocommit with ``dict_row``. Retrieval failures
propagate — only an empty table yields zero hits (the no-error-masking
rule from AGENTS.md applies here verbatim).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, get_args, get_origin

import psycopg
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownTextSplitter
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel

from ..config import load_config
from ..ingestion.invoice_json import Invoice
from ..ingestion.text_clean import clean_text
from .sqlite_store import (
    # ``schema_columns`` / ``TRACKING_COLUMNS`` / ``_base`` are imported on
    # purpose: the column set is single-source-of-truth logic shared by both
    # backends — the DDL below is generated from the same Pydantic model, so
    # the two schemas cannot drift. If they ever do, the schema-parity tests
    # fail.
    IdentityUpsert,
    TRACKING_COLUMNS,
    _base,
    schema_columns,
)

# --- connection pooling --------------------------------------------------------

_pools: dict[str, ConnectionPool] = {}


def _configure(conn: psycopg.Connection) -> None:
    """Per-connection setup, run once when the pool opens each connection.

    Mirrors ``rag_multisearch.db._configure`` exactly: vector type
    registration, English text search config, and a statement timeout so a
    pathological query can't pin the single-tenant server forever.
    """
    register_vector(conn)
    conn.execute("SET default_text_search_config = 'english'")
    conn.execute("SET statement_timeout = '20s'")


def pool_for(dsn: str) -> ConnectionPool:
    """The process-wide pool for this DSN, created on first use.

    Keyed by DSN so tests (or a future multi-tenant install) can hold more
    than one backend alive. No lock: the ingestion loop is serial by design
    and a worst-case double-create only orphans one pool.
    """
    pool = _pools.get(dsn)
    if pool is None:
        pool = ConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=4,
            open=True,
            configure=_configure,
            kwargs={"autocommit": True, "row_factory": dict_row},
        )
        _pools[dsn] = pool
    return pool


# --- identity fold (mirrors sqlite_store._IDENTITY_BLANK / _IDENTITY_EXPR) ---------
#
# Same fold, same six trimmed code points (tab, LF, VT, FF, CR, space) —
# spelled with chr() instead of SQLite's char() so both sides stay literal-
# escape-free. Postgres unique indexes treat NULL keys as distinct (like
# SQLite), so no-identity rows never collide with each other under
# ``enforce_identity_uniqueness``.


_PG_IDENTITY_BLANK = (
    "btrim(due_date, chr(9)||chr(10)||chr(11)||chr(12)||chr(13)||chr(32)) = ''"
)
_PG_IDENTITY_EXPR = (
    "CASE WHEN invoice_number IS NULL OR invoice_number = '' OR invoice_number = 'ERROR' "
    "THEN NULL "
    "ELSE invoice_number || chr(1) || "
    f"CASE WHEN due_date IS NULL OR {_PG_IDENTITY_BLANK} OR due_date = 'ERROR' "
    "THEN '' ELSE due_date END "
    "END"
)

# SQLite -> Postgres type map for the generated schema. SQLite INTEGER is
# 64-bit, so BIGINT (not PG's 32-bit INTEGER) keeps the capacity contract;
# REAL is a double, so DOUBLE PRECISION. An unmapped type raises KeyError —
# schema drift must be loud, not silently coerced.
_PG_TYPE = {"TEXT": "TEXT", "REAL": "DOUBLE PRECISION", "INTEGER": "BIGINT"}


def _chunk_id(row_id: int, index: int) -> str:
    """Mirrors ``chroma_store._chunk_id`` — the deterministic chunk id is
    the re-ingest contract (upsert in place, prune orphans), backend-blind.
    Defined here rather than imported so this module doesn't drag chromadb
    into the Postgres import path."""
    return f"inv{row_id}_chunk{index}"

# --- schema DDL -------------------------------------------------------------------
#
# Generated from the same ``schema_columns()`` source as the SQLite DDL, so
# the two schemas cannot drift. The mapping mirrors sqlite_store._sql_type
# (INTEGER for pydantic ints, TEXT for everything else), with two
# deliberate differences:
#
#   * ``id`` is BIGSERIAL here — SQLite's INTEGER PRIMARY KEY AUTOINCREMENT
#     has no equivalent, and Postgres wants a serial.
#   * Timestamp columns are TEXT (see sqlite_store's ``created_at`` comment)
#     to keep byte-for-byte parity between the backends — no timestamptz
#     rounding games.

def _ddl_column(name: str, sql_type: str) -> str:
    if name == "id":
        return "id BIGSERIAL PRIMARY KEY"
    if name == "image_path":
        return "image_path TEXT NOT NULL UNIQUE"
    return f"{name} {_PG_TYPE[sql_type]}"


def _ensure_schema_sql() -> str:
    cols = schema_columns()
    invoice_ddl = ",\n    ".join(_ddl_column(name, sql_type) for name, sql_type in cols)
    tracking_ddl = ",\n    ".join(
        f"{name} {_PG_TYPE[sql_type]}" for name, sql_type in TRACKING_COLUMNS
    )
    # Store-managed prefix, mirroring sqlite_store's explicit DDL: the Invoice
    # model carries none of these, so the generated model DDL never contains
    # them. clean_text feeds the BM25 index below; created_at/updated_at are
    # stamped by every write path. Without them the schema builds "successfully"
    # and then dies at the first real query — declare them here, once.
    managed_ddl = (
        "id BIGSERIAL PRIMARY KEY,\n        "
        "image_path TEXT NOT NULL UNIQUE,\n        "
        "created_at TEXT NOT NULL,\n        "
        "updated_at TEXT NOT NULL,\n        "
        "clean_text TEXT"
    )
    return f"""
    CREATE TABLE IF NOT EXISTS invoices (
        {managed_ddl},
        {invoice_ddl},
        {tracking_ddl}
    );
    CREATE TABLE IF NOT EXISTS invoice_sources (
        invoice_id BIGINT NOT NULL,
        image_path TEXT NOT NULL,
        ingested_at TEXT NOT NULL,
        note TEXT,
        PRIMARY KEY (invoice_id, image_path)
    );
    CREATE TABLE IF NOT EXISTS gate_events (
        id BIGSERIAL PRIMARY KEY,
        who TEXT NOT NULL,
        gate TEXT NOT NULL,
        verdict TEXT NOT NULL,
        rail TEXT,
        reason TEXT,
        text_excerpt TEXT,
        model TEXT,
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_gate_events_gate_verdict
        ON gate_events (gate, verdict);
    CREATE INDEX IF NOT EXISTS invoices_clean_text_bm25 ON invoices
        USING bm25(clean_text) WITH (text_config = 'english');
    """


def _ensure_chunk_schema_sql(dim: int) -> str:
    # The vector dimension is a DDL literal, not a query parameter —
    # Postgres won't bind one inside a type declaration.
    return f"""
    CREATE TABLE IF NOT EXISTS invoice_chunks (
        id TEXT PRIMARY KEY,
        invoice_id INTEGER NOT NULL,
        chunk_index INTEGER NOT NULL,
        text TEXT NOT NULL,
        embedding vector({dim}),
        source_file TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_invoice_chunks_invoice
        ON invoice_chunks (invoice_id);
    CREATE INDEX IF NOT EXISTS invoice_chunks_embedding_hnsw
        ON invoice_chunks USING hnsw (embedding vector_cosine_ops);
    """


# --- invoice store --------------------------------------------------------------------


class PostgresInvoiceStore:
    """Postgres mirror of :class:`sqlite_store.InvoiceStore` — same contract,
    same method surface, same identity fold, same error strings. The pool is
    module-level (keyed by DSN), so a store instance is a cheap handle, not an
    owner: ``close()`` is a deliberate no-op (see the module's pooling note).
    """

    def __init__(self, dsn: str, model: type[BaseModel] = Invoice):
        self._model = model
        self._columns = schema_columns(model)
        # REAL-typed columns are float-normalized at the bind boundary (see
        # ``_bind_value``). Schema-driven, so a model change can't drift:
        # whatever ``schema_columns`` / ``TRACKING_COLUMNS`` say is REAL is
        # exactly what gets coerced.
        self._real_cols = {
            name
            for name, sql_type in (*self._columns, *TRACKING_COLUMNS)
            if sql_type == "REAL"
        }
        self._dsn = dsn
        self._pool = pool_for(dsn)
        self.ensure_schema()

    # -- schema --

    def ensure_schema(self) -> None:
        # One multi-statement string: psycopg3 sends a parameterless execute as
        # a simple query, so every statement runs (verified against the live
        # server). Idempotent — every statement is IF NOT EXISTS.
        with self._pool.connection() as conn:
            conn.execute(_ensure_schema_sql())

    # -- writes --

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _flatten(self, values: dict) -> dict[str, Any]:
        """Map a payload dict onto the generated columns.

        Byte-for-byte the same fold as ``sqlite_store.InvoiceStore._flatten``
        — the two backends must produce identical row dicts, or the
        schema-parity tests (and the migration) are meaningless."""
        row: dict[str, Any] = {}
        for name, field in self._model.model_fields.items():
            raw = values.get(name)
            base = _base(field.annotation)
            if get_origin(base) is list:
                row[name] = None if raw is None else json.dumps(raw, ensure_ascii=False)
            elif isinstance(base, type) and issubclass(base, BaseModel):
                for k in base.model_fields:
                    row[f"{name}_{k}"] = raw.get(k) if isinstance(raw, dict) else None
            else:
                row[name] = raw
        return row

    def upsert_invoice(self, values: dict, image_path) -> int:
        """Insert or update (keyed by image path) and return row id.

        The id is stable across re-ingestion of the same image — that is the
        contract the chunk store and BM25 rely on. Tracking columns are not in
        ``self._columns``, so they survive re-ingestion untouched.

        SELECT-then-INSERT/UPDATE instead of ON CONFLICT DO UPDATE: a PG upsert
        pre-evaluates the BIGSERIAL default even when it takes the UPDATE path,
        so a plain upsert burns one sequence value per re-ingest (silent id
        gaps). Explicit branching spends the sequence only for new rows — the
        same reason as the SQLite side."""
        row = self._flatten(values)
        col_names = [c for c, _ in self._columns]
        missing = [c for c in col_names if c not in row]
        if missing:  # invariant: flattening covers the schema
            raise ValueError(f"payload flattening missed columns: {missing}")
        img = str(Path(image_path).resolve())
        now = self._now()
        cols = ", ".join(col_names)
        set_clause = ", ".join(f"{c} = %s" for c in col_names)
        values_param = [self._bind_value(c, row[c]) for c in col_names]

        with self._pool.connection() as conn:
            existing = conn.execute(
                "SELECT id FROM invoices WHERE image_path = %s", (img,)
            ).fetchone()
            if existing is not None:
                conn.execute(
                    f"UPDATE invoices SET {set_clause}, updated_at = %s WHERE id = %s",
                    [*values_param, now, existing["id"]],
                )
                return int(existing["id"])
            try:
                cur = conn.execute(
                    f"INSERT INTO invoices "
                    f"(image_path, created_at, updated_at, {cols}) "
                    f"VALUES (%s, %s, %s, {', '.join(['%s'] * len(col_names))}) "
                    f"RETURNING id",
                    [img, now, now, *values_param],
                )
                row_id = int(cur.fetchone()["id"])
            except psycopg.IntegrityError:
                # Usually a lost race with another writer: the row exists by
                # now — update it. But under the identity unique index the
                # violation can also be *someone else's* identity claim (same
                # number+due, different image). Then no row exists at this
                # path, and a path-keyed upsert cannot dedupe — let the
                # IntegrityError propagate instead of crashing on a dead
                # lookup.
                existing = conn.execute(
                    "SELECT id FROM invoices WHERE image_path = %s", (img,)
                ).fetchone()
                if existing is None:
                    raise
                row_id = int(existing["id"])
                conn.execute(
                    f"UPDATE invoices SET {set_clause}, updated_at = %s WHERE id = %s",
                    [*values_param, now, row_id],
                )
            return row_id

    # -- identity upsert (P1) --

    @staticmethod
    def _identity(values: dict) -> tuple[str, str | None] | None:
        """The ``(invoice_number, due_date)`` identity of a payload, or ``None``
        when it cannot be established.

        Byte-for-byte the same fold as ``sqlite_store.InvoiceStore._identity``
        — the identity contract is backend-blind, and the bucket-agreement
        tests enforce it. *Missing*, blank, or failed (``"ERROR"``) due dates
        all land in the same "no due date" bucket (``due`` comes back
        ``None``) — a dedupeable bucket, mirrored exactly by
        ``_PG_IDENTITY_EXPR`` on the SQL side."""
        num = values.get("invoice_number")
        if not isinstance(num, str) or not num or num == "ERROR":
            return None
        due = values.get("due_date")
        # None (missing), a blank string and a failed 'ERROR' due all join
        # the same no-due-date identity — str(None) would key on the literal
        # 'None' and match nothing, so the fold must be explicit.
        # _PG_IDENTITY_EXPR / _PG_IDENTITY_BLANK mirror this exact fold on the
        # SQL side — change either side and the bucket-agreement tests will
        # catch the drift.
        if due is None or due == "ERROR" or (isinstance(due, str) and not due.strip()):
            return (num, None)
        if not isinstance(due, str):
            return (num, str(due))
        return (num, due)

    @staticmethod
    def _as_amount(value: Any) -> float | None:
        """Numeric form of a total for identity-level comparison: floats and
        tolerant strings like ``"$1,234.56"``; anything unparseable (``None``,
        ``"ERROR"``) comes back as ``None`` — unverifiable, i.e. a conflict.
        Same fold as the SQLite mirror; identity comparison must not depend on
        the backend."""
        if value is None or value == "ERROR":
            return None
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value.strip().replace("$", "").replace(",", ""))
            except ValueError:
                return None
        return None

    def _bind_value(self, column: str, value: Any) -> Any:
        """Normalize REAL-typed values at the bind boundary.

        SQLite's REAL affinity is tolerant — ``"$1,234.56"`` sticks in a REAL
        column as TEXT because SQLite never enforces column types on bind.
        Postgres enforces DOUBLE PRECISION: binding that string raises. So the
        PG write path routes REAL columns (the four Invoice amount fields,
        tracking ``best_score``) through ``_as_amount`` first.

        This is a *deliberate* divergence: PG stores true floats, SQLite stores
        tolerant text. The identity fold stays backend-blind — ``_as_amount``
        accepts both forms — so dedupe behavior is identical either way."""
        if column in self._real_cols:
            return self._as_amount(value)
        return value

    def _find_for_identity(self, invoice_number: str, due_date: str | None) -> dict | None:
        """Lowest-id row already holding this identity, if any."""
        if due_date is None:
            # Stored '', ' ' and 'ERROR' all count as "no due date" — lenient
            # payloads store any of them raw, and the fold must agree with
            # _PG_IDENTITY_EXPR (both go through _PG_IDENTITY_BLANK).
            sql = (
                "SELECT * FROM invoices "
                f"WHERE invoice_number=%s AND (due_date IS NULL OR {_PG_IDENTITY_BLANK} OR due_date = 'ERROR') "
                "ORDER BY id LIMIT 1"
            )
            params: tuple = (invoice_number,)
        else:
            sql = (
                "SELECT * FROM invoices WHERE invoice_number=%s AND due_date=%s "
                "ORDER BY id LIMIT 1"
            )
            params = (invoice_number, due_date)
        with self._pool.connection() as conn:
            r = conn.execute(sql, params).fetchone()
            return dict(r) if r else None

    def upsert_invoice_by_identity(self, values: dict, image_path) -> IdentityUpsert:
        """Upsert keyed by the invoice *identity* — ``(invoice_number,
        due_date)`` — instead of the image path. The P1 invariant: one row per
        invoice, row id stable, so chunk/BM25 links stay valid across the
        re-ingest.

        Same four actions as the SQLite mirror, same strings:

        - ``created``     — identity not present: new row (path-keyed insert).
        - ``merged``      — a lower-id row holds this identity with the same
          total: that row, untouched; this image is recorded as a source so
          the audit trail survives whatever happens to the duplicate.
        - ``quarantined`` — a lower-id row holds this identity with a different
          (or unverifiable) total: the stored row's *data* wins, untouched;
          the conflict reason is in ``conflict``, and the stored row is
          flagged ``extraction_status='MANUAL_REVIEW'`` so it surfaces in the
          review queue. A stored value is never silently overwritten.
        - ``unidentified``— no reliable identity: the legacy path-keyed upsert.
        """
        identity = self._identity(values)
        if identity is None:
            return IdentityUpsert(self.upsert_invoice(values, image_path), "unidentified")
        num, due = identity
        kept = self._find_for_identity(num, due)
        if kept is None:
            return IdentityUpsert(self.upsert_invoice(values, image_path), "created")
        kept_id = int(kept["id"])
        img = str(Path(image_path).resolve())
        new_total = self._as_amount(values.get("total"))
        kept_total = self._as_amount(kept.get("total"))
        if (
            new_total is not None
            and kept_total is not None
            and round(new_total, 2) == round(kept_total, 2)
        ):
            self.add_invoice_source(
                kept_id, img, note="merged: identity and total match the stored row"
            )
            return IdentityUpsert(kept_id, "merged")
        conflict = (
            f"identity match with conflicting total: "
            f"new={values.get('total')!r} stored={kept.get('total')!r}"
        )
        self.add_invoice_source(kept_id, img, note=conflict)
        # The stored row stays, but it now encodes a contradiction: flag it
        # for a human instead of letting the conflict sit invisible.
        self.set_tracking(kept_id, extraction_status="MANUAL_REVIEW")
        return IdentityUpsert(kept_id, "quarantined", conflict)

    def add_invoice_source(self, invoice_id: int, image_path, note: str | None = None) -> None:
        """Record an image path that resolved to this row's identity (a merged
        or quarantined duplicate, P1). Idempotent per (row, path) via the
        composite primary key; the link is why a later dedupe can delete the
        duplicate row without losing the provenance of where that identity was
        seen."""
        path = str(Path(image_path).resolve())
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO invoice_sources "
                "(invoice_id, image_path, ingested_at, note) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (invoice_id, path, self._now(), note),
            )

    def delete_invoice(self, row_id: int) -> bool:
        """Delete the row and every source entry linked to it, atomically.
        Returns whether a row was actually deleted. The row's *chunks* are the
        caller's to remove (``PostgresChunkStore.delete_chunks_for_row``) —
        the stores stay independent, and this one stays the one owning row
        deletion."""
        with self._pool.connection() as conn, conn.transaction():
            conn.execute("DELETE FROM invoice_sources WHERE invoice_id=%s", (row_id,))
            cur = conn.execute("DELETE FROM invoices WHERE id=%s", (row_id,))
            return cur.rowcount > 0

    def duplicate_identities(self) -> list[dict]:
        """Identities with more than one physical row — P1 invariant violations
        (pre-dedupe duplicates). ``[]`` means the store is dedupe-clean. Same
        shape as the SQLite mirror."""
        with self._pool.connection() as conn:
            cur = conn.execute(
                f"""
                SELECT {_PG_IDENTITY_EXPR} AS identity_key,
                       string_agg(id::text, ',') AS ids
                FROM invoices
                WHERE {_PG_IDENTITY_EXPR} IS NOT NULL
                GROUP BY {_PG_IDENTITY_EXPR}
                HAVING COUNT(*) > 1
                """
            )
            return [
                {
                    "identity_key": r["identity_key"],
                    "row_ids": sorted(int(x) for x in r["ids"].split(",")),
                }
                for r in cur
            ]

    def enforce_identity_uniqueness(self) -> None:
        """Install the unique index on the invoice identity (P1 invariant).

        Raises ``psycopg.IntegrityError`` (propagated, per the no-error-masking
        rule) if the store still holds more than one row per identity: call it
        *after* the dedupe, never as a substitute for it. Postgres unique
        indexes treat NULL keys as distinct (like SQLite's), so the many
        no-identity rows never collide with each other here any more than they
        do on the SQLite side."""
        with self._pool.connection() as conn:
            conn.execute(
                f"CREATE UNIQUE INDEX IF NOT EXISTS idx_invoices_identity "
                # Expression indexes need DOUBLE parens: with a single pair
                # Postgres parses the contents as a column list, and a CASE
                # there is a syntax error.
                f"ON invoices (({_PG_IDENTITY_EXPR}))"
            )

    def set_clean_text(self, row_id: int, text: str) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "UPDATE invoices SET clean_text=%s, updated_at=%s WHERE id=%s",
                (text, self._now(), row_id),
            )

    def set_tracking(self, row_id: int, **columns: Any) -> None:
        """Update this row's lifecycle tracking columns (P3 inbox/outbox).

        Same contract as the SQLite mirror: only ``TRACKING_COLUMNS`` is
        accepted; an unknown key — or an empty call — raises ``ValueError``
        with the identical message."""
        allowed = {name for name, _ in TRACKING_COLUMNS}
        unknown = [name for name in columns if name not in allowed]
        if unknown:
            raise ValueError(f"unknown tracking column(s) in set_tracking: {sorted(unknown)}")
        if not columns:
            raise ValueError("set_tracking needs at least one column to update")
        set_clause = ", ".join(f"{c} = %s" for c in columns)
        with self._pool.connection() as conn:
            conn.execute(
                f"UPDATE invoices SET {set_clause}, updated_at=%s WHERE id=%s",
                [
                    *[self._bind_value(c, v) for c, v in columns.items()],
                    self._now(),
                    row_id,
                ],
            )

    # -- reads --

    def get(self, row_id: int) -> dict | None:
        with self._pool.connection() as conn:
            r = conn.execute("SELECT * FROM invoices WHERE id=%s", (row_id,)).fetchone()
        return dict(r) if r else None

    def get_by_image_path(self, image_path) -> dict | None:
        with self._pool.connection() as conn:
            r = conn.execute(
                "SELECT * FROM invoices WHERE image_path=%s",
                (str(Path(image_path).resolve()),),
            ).fetchone()
        return dict(r) if r else None

    def find_by_invoice_number(self, invoice_number: str) -> dict | None:
        """Row whose ``invoice_number`` equals the value exactly, or None.

        The erasure entry point: an invoice number must resolve to exactly
        one row (the identity index guarantees that), never a prefix match —
        erasing the wrong invoice is a compliance failure, not a near-miss."""
        with self._pool.connection() as conn:
            r = conn.execute(
                "SELECT * FROM invoices WHERE invoice_number = %s ORDER BY id LIMIT 1",
                (invoice_number,),
            ).fetchone()
        return dict(r) if r else None

    def find_by_path(self, path: str) -> dict | None:
        """Row whose tracking book points at ``path`` (exact match on
        ``original_path`` / ``processed_path`` / ``markdown_path``), or None.

        The row's own ``image_path`` is the *source* location (pre-move), so
        a file that now sits in the outbox can only be found through these
        columns — they are the only record of where produced files live."""
        with self._pool.connection() as conn:
            r = conn.execute(
                """
                SELECT * FROM invoices
                WHERE original_path = %s OR processed_path = %s OR markdown_path = %s
                ORDER BY id LIMIT 1
                """,
                (str(path), str(path), str(path)),
            ).fetchone()
        return dict(r) if r else None

    def all_rows(self):
        """``(id, clean_text)`` for the BM25 corpus — rows that have text."""
        with self._pool.connection() as conn:
            cur = conn.execute(
                "SELECT id, clean_text FROM invoices "
                "WHERE clean_text IS NOT NULL AND clean_text <> '' ORDER BY id"
            )
            for r in cur:
                yield int(r["id"]), r["clean_text"]

    # -- allowed-queries engine (P5) --

    _PARTY_FIELDS = ("name", "address", "phone", "email", "contact")

    def query(
        self,
        *,
        invoice_date: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        due_date: str | None = None,
        due_date_from: str | None = None,
        due_date_to: str | None = None,
        bill_from: str | None = None,
        bill_to: str | None = None,
        extraction_status: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        """Filter rows with a fixed allow-list of parameterized predicates.

        This is the only SQL path for ad-hoc questions: callers may pass
        *values* only — the column names are fixed here, so nothing a caller
        (or a model) can produce is ever spliced into the statement.

        ``bill_from`` / ``bill_to`` are case-insensitive substring matches
        over that party's name/address/phone/email/contact columns; dates are
        ISO strings, so lexicographic comparison is chronological (exact
        ``invoice_date`` and/or ``date_from``/``date_to`` range).
        ``extraction_status`` is an exact match (``'ERROR'`` and friends).
        Predicates combine with AND; an empty result is a normal "no match"
        answer, never an error.
        """
        owned = {name for name, _ in self._columns}
        clauses: list[str] = []
        params: list[Any] = []

        if invoice_date:
            clauses.append("invoice_date = %s")
            params.append(str(invoice_date))
        if date_from:
            clauses.append("invoice_date >= %s")
            params.append(str(date_from))
        if date_to:
            clauses.append("invoice_date <= %s")
            params.append(str(date_to))

        if due_date:
            clauses.append("due_date = %s")
            params.append(str(due_date))
        if due_date_from:
            clauses.append("due_date >= %s")
            params.append(str(due_date_from))
        if due_date_to:
            clauses.append("due_date <= %s")
            params.append(str(due_date_to))

        for prefix, term in (("bill_from", bill_from), ("bill_to", bill_to)):
            if not term:
                continue
            columns = [f"{prefix}_{field}" for field in self._PARTY_FIELDS]
            missing = [c for c in columns if c not in owned]
            if missing:  # the schema is model-generated; keep the two in step
                raise ValueError(
                    f"party filter references columns not in the schema: {missing}"
                )
            clauses.append(
                "(" + " OR ".join(f"LOWER({c}) LIKE %s" for c in columns) + ")"
            )
            pattern = f"%{str(term).lower()}%"
            params.extend([pattern] * len(columns))

        if extraction_status:
            clauses.append("extraction_status = %s")
            params.append(str(extraction_status))

        sql = "SELECT * FROM invoices"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id LIMIT %s"
        try:
            max_rows = max(1, int(limit))
        except (TypeError, ValueError):
            max_rows = 50
        with self._pool.connection() as conn:
            rows = conn.execute(sql, [*params, max_rows]).fetchall()
        return [dict(r) for r in rows]

    # -- gate audit (P4.3) --

    def record_gate_event(
        self,
        *,
        who: str,
        gate: str,
        verdict: str,
        rail: str | None = None,
        reason: str | None = None,
        text: str | None = None,
        model: str | None = None,
    ) -> int:
        """Append one already-decided gate verdict to the ``gate_events``
        audit table and return its id.

        The caller has the verdict — this only records it (append-only;
        nothing here re-decides or mutates). ``who`` is the caller's
        identity (session id or image path), ``gate`` the decision point
        (``query`` / ``output`` / ``output-regex`` / ``ingestion``),
        ``rail`` the rail that fired (or ``"regex"`` for the streaming
        backstop), ``model`` the model whose output was under review, and
        ``text`` the gated text (stored verbatim — the audit table is the
        record the gate saw it). Failures propagate: a missing audit row
        is the silent-gap-in-the-log failure this table exists to prevent.

        The pool runs autocommit, so there is no ``commit()`` — the ``id``
        comes back through ``RETURNING`` instead of ``lastrowid``.
        """
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO gate_events
                    (who, gate, verdict, rail, reason, text_excerpt, model, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (who, gate, verdict, rail, reason, text, model, self._now()),
            ).fetchone()
        return int(row["id"])

    def query_gate_events(
        self,
        gate: str | None = None,
        verdict: str | None = None,
        who: str | None = None,
        limit: int | float | str = 50,
    ) -> list[dict]:
        """Newest-first lookup over the ``gate_events`` audit table.

        All filters optional and combined with AND; ``gate``, ``verdict``
        and ``who`` are exact matches. ``limit`` caps the rows (default 50,
        minimum 1 — garbage coerces to the 50 default). An empty audit log
        yields ``[]``.
        """
        clauses: list[str] = []
        params: list[object] = []
        if gate:
            clauses.append("gate = %s")
            params.append(str(gate))
        if verdict:
            clauses.append("verdict = %s")
            params.append(str(verdict))
        if who:
            clauses.append("who = %s")
            params.append(str(who))
        sql = "SELECT * FROM gate_events"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id DESC LIMIT %s"
        try:
            max_rows = max(1, int(limit))
        except (TypeError, ValueError):
            max_rows = 50
        with self._pool.connection() as conn:
            rows = conn.execute(sql, [*params, max_rows]).fetchall()
        return [dict(r) for r in rows]

    def bm25_rank(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        """Rank the whole cleaned corpus against ``query``, best first.

        The store-boundary shape shared by both backends: the SQLite path
        delegates to :mod:`.bm25` over the same ``(row_id, clean_text)``
        pairs ``all_rows()`` yields; the Postgres path ranks in the database
        (pg_textsearch) and adapts its negative raw scores to the same
        positive-magnitude contract, so ``normalize_score`` and the
        confidence cutoff behave identically on either backend.

        pg_textsearch scores matched rows negatively (more negative =
        better) and gives non-matching rows exactly ``0.0``; the inner
        query takes the best ``k`` rows by raw score, the outer one drops
        everything that didn't score below zero — the same "top-k, then
        discard zero-score rows" discipline as :mod:`.bm25`'s
        ``score > 0.0`` filter. The query is normalized through the app
        tokenizer first (the stored ``clean_text`` *is* its output), so
        both backends honor one query contract: hyphens, dots and casing
        in the query can never diverge from how the corpus was tokenized.
        Degenerate queries (empty, stopword-only) yield ``[]`` before any
        SQL runs, matching the in-memory guards in ``bm25.search``.
        """
        if not (query or "").strip():
            return []
        # The stored clean_text is app-tokenizer output: space-joined
        # [a-z0-9]+ tokens, punctuation gone. Handing the RAW query to
        # to_bm25query lets PG's parser re-split it a *different* way
        # ("43806.88" stays one float token; "INV-2024" reads the hyphens
        # as signs), so a query whose intent matches the stored text exactly
        # can still score zero — or weak enough to die on the confidence
        # cutoff. Normalize through the same function that produced the
        # stored column, so the query's token stream equals the corpus's;
        # the SQLite path tokenizes its query the same way (bm25.py).
        normalized = clean_text(query)
        if not normalized:
            return []
        expr = "clean_text <@> to_bm25query(%s, 'invoices_clean_text_bm25')"
        sql = (
            f"SELECT row_id, score FROM ("
            f"  SELECT id AS row_id, {expr} AS score"
            f"  FROM invoices"
            f"  ORDER BY {expr}"
            f"  LIMIT %s"
            f") candidates WHERE score < 0 ORDER BY score"
        )
        with self._pool.connection() as conn:
            rows = conn.execute(sql, [normalized, normalized, k]).fetchall()
        # Adapt pg_textsearch's negative-magnitude scores to the positive
        # convention ``normalize_score`` / the 0.30 cutoff expect.
        return [
            {"row_id": int(r["row_id"]), "score": -float(r["score"])} for r in rows
        ]

    # -- lifecycle --

    def close(self) -> None:
        """No-op: the pool is module-level and keyed by DSN, so a store
        instance is a cheap handle, not an owner. Closing it here would
        pull connections out from under every other holder of the same
        DSN — the deliberate asymmetry with ``AttemptStore`` (which is
        genuinely ours and *is* closed)."""

    def __enter__(self) -> "PostgresInvoiceStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --- chunk store ------------------------------------------------------------------------


class PostgresChunkStore:
    """Postgres mirror of :class:`chroma_store.ChromaStore` — same method
    surface, same deterministic chunk ids (``inv<row_id>_chunk<i>``), same
    upsert-then-prune re-ingest contract, same distance-scored search
    results. Retrieval failures propagate; only an empty table yields zero
    hits (the no-error-masking rule from AGENTS.md, verbatim).

    Like :class:`PostgresInvoiceStore`, ``close()`` is a deliberate no-op:
    the pool is module-level and keyed by DSN, so a store instance is a cheap
    handle, not an owner.
    """

    def __init__(
        self,
        dsn: str,
        embeddings: Embeddings,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ):
        self._embeddings = embeddings
        self._splitter = MarkdownTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self._pool = pool_for(dsn)
        with self._pool.connection() as conn:
            conn.execute(_ensure_chunk_schema_sql(load_config().embedding_dim))

    # -- writes ----------------------------------------------------------------

    def add_chunks(self, row_id: int, markdown: str) -> int:
        """Split, embed, and upsert the row's chunks. Returns the chunk count
        (0 when the markdown is empty).

        Deterministic ids mean a re-ingest replaces rather than duplicates,
        and any chunks of this row that no longer exist are deleted by id —
        targeted cleanup, never a table reset."""
        if not markdown or not markdown.strip():
            return 0
        # langchain 1.x split_text() yields plain strings; older versions
        # yield Documents — accept both so this doesn't break on upgrade.
        parts = self._splitter.split_text(markdown)
        texts = [p if isinstance(p, str) else p.page_content for p in parts]
        if not texts:
            return 0
        new_ids = [_chunk_id(row_id, i) for i in range(len(texts))]
        vectors = self._embeddings.embed_documents(texts)

        stale = self._existing_ids(row_id) - set(new_ids)

        with self._pool.connection() as conn:
            cur = conn.cursor()
            cur.executemany(
                """
                INSERT INTO invoice_chunks
                    (id, invoice_id, chunk_index, text, embedding, source_file)
                VALUES (%s, %s, %s, %s, %s::vector, NULL)
                ON CONFLICT (id) DO UPDATE SET
                    invoice_id = EXCLUDED.invoice_id,
                    chunk_index = EXCLUDED.chunk_index,
                    text = EXCLUDED.text,
                    embedding = EXCLUDED.embedding
                """,
                [(new_ids[i], row_id, i, texts[i], vectors[i])
                 for i in range(len(texts))],
            )
            if stale:
                conn.execute(
                    "DELETE FROM invoice_chunks "
                    "WHERE invoice_id = %s AND id = ANY(%s::text[])",
                    (row_id, sorted(stale)),
                )
        return len(texts)

    def _existing_ids(self, row_id: int) -> set[str]:
        """Chunk ids of this row already stored (empty set when it has none).
        A query failure here propagates: silently treating that as "nothing
        stale" would skip pruning and leave orphan chunks behind, and an
        empty table returns an empty result rather than raising."""
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT id FROM invoice_chunks WHERE invoice_id = %s", (row_id,)
            ).fetchall()
        return {str(r["id"]) for r in rows}

    def delete_chunks_for_row(self, row_id: int) -> int:
        """Remove all of this row's chunks by id and return how many went.

        Targeted deletion — the same discipline as ``add_chunks`` pruning stale
        ids — never a table reset. A lookup failure propagates instead of
        reading as "nothing to delete": silently skipping cleanup would leave
        orphan chunks behind with no trace in the report."""
        ids = self._existing_ids(row_id)
        if ids:
            with self._pool.connection() as conn:
                conn.execute(
                    "DELETE FROM invoice_chunks WHERE id = ANY(%s::text[])",
                    (sorted(ids),),
                )
        return len(ids)

    # -- reads -------------------------------------------------------------------

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Best-first hits: ``[{"invoice_id", "text", "score"}, ...]``.

        ``score`` is the cosine *distance* pgvector reports — lower is
        closer — the same semantics Chroma's cosine space exposes, so
        ``server._vector_confidence`` converts either backend identically.
        An empty table yields ``[]``, which means "not ingested yet".
        Real failures (embedding backend down, broken store) raise — a
        swallowed error would masquerade as "no invoice matches", which is
        the one answer this tool must never return on a broken search."""
        with self._pool.connection() as conn:
            total = conn.execute(
                "SELECT count(*) AS n FROM invoice_chunks"
            ).fetchone()["n"]
            if total == 0:
                return []
            vector = self._embeddings.embed_query(query)
            rows = conn.execute(
                "SELECT invoice_id, text, embedding <=> %s::vector AS score "
                "FROM invoice_chunks "
                "ORDER BY embedding <=> %s::vector "
                "LIMIT %s",
                (vector, vector, k),
            ).fetchall()
        return [
            {
                "invoice_id": r["invoice_id"],
                "text": r["text"],
                "score": float(r["score"]),
            }
            for r in rows
        ]

    def collection_count(self) -> int:
        with self._pool.connection() as conn:
            return int(
                conn.execute(
                    "SELECT count(*) AS n FROM invoice_chunks"
                ).fetchone()["n"]
            )

    def close(self) -> None:
        """No-op: the pool is module-level and keyed by DSN, so a store
        instance is a cheap handle, not an owner (same reasoning as
        ``PostgresInvoiceStore.close``)."""
