"""SQLite ground truth: one row per ingested invoice.

The column schema is generated from the Pydantic ``Invoice`` model, so
changing the extraction schema is the single source of truth and the table
shape follows. Mapping rules (per field annotation):

- scalars keep their name (``str`` -> TEXT, ``float`` -> REAL, ``int`` -> INTEGER);
- ``Optional[Party]`` sub-models flatten to ``<parent>_<field>`` columns;
- list-shaped fields (``line_items``, ``payment_methods`) store JSON TEXT.

Re-ingestion is an upsert keyed by the image path: the row id survives
updates, which is what keeps Chroma chunk metadata and BM25 hits from
dangling.

Re-ingest of the *same invoice under a different image* goes through
``upsert_invoice_by_identity`` (P1): one row per ``(invoice_number,
due_date)`` pair, row id stable; duplicate images are linked in the
``invoice_sources`` table (the audit trail) and quarantined — never
silently overwritten — when their totals disagree.

The trailing ``extraction_status`` / ``ocr_retries`` / ``best_score`` /
``markdown_path`` / ``original_path`` / ``processed_path`` columns are the
tracking book the ingestion loop and the inbox->outbox move (P3) write
into. They are plain DDL, not part of the model-generated schema, so
``upsert_invoice`` leaves them alone — P3 owns their lifecycle.
"""

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin

from pydantic import BaseModel

from ..ingestion.invoice_json import Invoice

@dataclass(frozen=True)
class IdentityUpsert:
    """Result of ``upsert_invoice_by_identity``.

    ``action``: ``created`` (new row) | ``merged`` (same identity + total,
    stored row kept untouched) | ``quarantined`` (same identity, conflicting
    or unverifiable totals — the stored row wins, the caller must surface
    ``conflict`` as MANUAL_REVIEW) | ``unidentified`` (no reliable identity
    in the payload — fell back to the path-keyed upsert)."""

    row_id: int
    action: str
    conflict: str | None = None


# Tracking columns (P3 manages these; see module docstring).
TRACKING_COLUMNS: list[tuple[str, str]] = [
    ("extraction_status", "TEXT"),
    ("ocr_retries", "INTEGER"),
    ("best_score", "REAL"),
    ("markdown_path", "TEXT"),
    ("original_path", "TEXT"),
    ("processed_path", "TEXT"),
]


# One identity per invoice (P1 invariant). This SQL is the single source of
# truth for what counts as *the same invoice* — the finder
# (``_find_for_identity``), the duplicate detector (``duplicate_identities``)
# and the unique index (``enforce_identity_uniqueness``) all derive from it,
# so the three cannot drift apart. The fold must mirror
# ``InvoiceStore._identity`` *exactly* (the one that ran first in the probes):
#   invoice_number  NULL / '' / 'ERROR'    -> no identity (rows never compared)
#   due_date        NULL / blank / 'ERROR' -> '' — one "no due date" identity
#   due_date        anything else          -> the stored value, verbatim
# A blank due date (null, '', ' ') and a failed one ('ERROR') both join the
# no-due-date bucket — only a *real* date is kept verbatim as its own
# identity component.
# char(1) is the unit separator: plain concatenation would let number "AB"
# with due "C" collide with number "A" and due "BC". SQLite treats NULL index
# keys as all distinct, so the no-identity rows never collide with each other
# under the unique index.
# The blank check uses an explicit character set on purpose: SQLite string
# literals do not process backslash escapes and a plain TRIM is space-only,
# which would miss the \t \n \v \f \r that Python str.strip() folds. (Unicode
# whitespace beyond those six is unreachable here; OCR due dates don't carry
# it, and if one did, both sides treat it as a value, not a blank.)
_IDENTITY_BLANK = (
    "TRIM(due_date, char(9)||char(10)||char(11)||char(12)||char(13)||char(32)) = ''"
)
_IDENTITY_EXPR = (
    "CASE WHEN invoice_number IS NULL OR invoice_number = '' OR invoice_number = 'ERROR' "
    "THEN NULL "
    "ELSE invoice_number || char(1) || "
    f"CASE WHEN due_date IS NULL OR {_IDENTITY_BLANK} OR due_date = 'ERROR' "
    "THEN '' ELSE due_date END "
    "END"
)


# --- column generation -------------------------------------------------------


def _base(annotation: Any) -> Any:
    """Unwrap ``Optional[X]`` -> ``X``; anything else unchanged."""
    if get_origin(annotation) in (Union, UnionType):
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return annotation


def _sql_type(annotation: Any) -> str | None:
    """SQLite type for a scalar annotation, ``None`` for compound types."""
    base = _base(annotation)
    if base is str:
        return "TEXT"
    if base is float:
        return "REAL"
    if base in (int, bool):
        return "INTEGER"
    return None


def schema_columns(model: type[BaseModel] = Invoice) -> list[tuple[str, str]]:
    """Ordered ``(column, sql_type)`` for every field of ``model``."""
    cols: list[tuple[str, str]] = []
    for name, field in model.model_fields.items():
        base = _base(field.annotation)
        if get_origin(base) is list:
            cols.append((name, "TEXT"))
            continue
        if isinstance(base, type) and issubclass(base, BaseModel):
            for sub_name, sub_field in base.model_fields.items():
                cols.append((f"{name}_{sub_name}", _sql_type(sub_field.annotation) or "TEXT"))
            continue
        cols.append((name, _sql_type(field.annotation) or "TEXT"))
    return cols


# --- store --------------------------------------------------------------------


class InvoiceStore:
    """One SQLite file, one ``invoices`` table. ``id`` is the shared join key
    that Chroma chunks and BM25 hits carry back to the ground truth."""

    def __init__(self, db_path, model: type[BaseModel] = Invoice):
        self._model = model
        self._columns = schema_columns(model)
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: the store crosses thread boundaries —
        # created and closed on one thread, used from the fastmcp worker
        # thread the tool body runs in. Safe while callers stay sequential
        # (they do: one session, one tool call at a time); sqlite3 itself
        # offers no lock here, so that assumption must be kept.
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.ensure_schema()

    # -- schema --

    def ensure_schema(self) -> None:
        table = ", ".join(f"{name} {sql}" for name, sql in self._columns)
        tracking = ", ".join(f"{name} {sql}" for name, sql in TRACKING_COLUMNS)
        self._conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS invoices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                clean_text TEXT,
                {table},
                {tracking}
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS invoice_sources (
                invoice_id INTEGER NOT NULL,
                image_path TEXT NOT NULL,
                ingested_at TEXT NOT NULL,
                note TEXT,
                PRIMARY KEY (invoice_id, image_path)
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gate_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                who TEXT NOT NULL,
                gate TEXT NOT NULL,
                verdict TEXT NOT NULL,
                rail TEXT,
                reason TEXT,
                text_excerpt TEXT,
                model TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_gate_events_gate_verdict
            ON gate_events (gate, verdict)
            """
        )
        self._conn.commit()

    # -- writes --

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _flatten(self, values: dict) -> dict[str, Any]:
        """Map a payload dict onto the generated columns.

        Works for both a validated ``model_dump()`` and a lenient payload
        (failing fields are ``"ERROR"`` strings or ``None`` — both store
        fine; the caller's report carries the failure paths). Every generated
        column is present in the result — absent sub-model fields land as
        ``None`` — so the upsert can build its statement blindly."""
        row: dict[str, Any] = {}
        for name, field in self._model.model_fields.items():
            raw = values.get(name)
            base = _base(field.annotation)
            if get_origin(base) is list:
                row[name] = None if raw is None else json.dumps(raw, ensure_ascii=False)
            elif isinstance(base, type) and issubclass(base, BaseModel):
                # The model routinely omits optional sub-model fields (a party
                # dict that only has a name is valid and common) — fill with
                # None instead of dropping the column. Unknown keys are junk
                # and deliberately ignored; the schema stays the source of truth.
                for k in base.model_fields:
                    row[f"{name}_{k}"] = raw.get(k) if isinstance(raw, dict) else None
            else:
                row[name] = raw
        return row

    def upsert_invoice(self, values: dict, image_path) -> int:
        """Insert or update (keyed by image path) and return row id.

        The id is stable across re-ingestion of the same image — that is the
        contract Chroma and BM25 rely on. Tracking columns are not in
        ``self._columns``, so they survive re-ingestion untouched."""
        row = self._flatten(values)
        col_names = [c for c, _ in self._columns]
        missing = [c for c in col_names if c not in row]
        if missing:  # invariant: flattening covers the schema
            raise ValueError(f"payload flattening missed columns: {missing}")
        img = str(Path(image_path).resolve())
        now = self._now()
        cols = ", ".join(col_names)
        set_clause = ", ".join(f"{c} = ?" for c in col_names)
        values_param = [row[c] for c in col_names]

        # SELECT-then-INSERT/UPDATE instead of ON CONFLICT DO UPDATE: SQLite's
        # upsert pre-evaluates the autoincrement default even when it takes the
        # UPDATE path, so a plain upsert burns one sequence value per re-ingest
        # (silent id gaps). Explicit branching spends the sequence only for
        # genuinely new rows.
        existing = self._conn.execute(
            "SELECT id FROM invoices WHERE image_path = ?", (img,)
        ).fetchone()
        if existing is not None:
            self._conn.execute(
                f"UPDATE invoices SET {set_clause}, updated_at = ? WHERE id = ?",
                [*values_param, now, existing["id"]],
            )
            self._conn.commit()
            return int(existing["id"])
        try:
            cur = self._conn.execute(
                f"INSERT INTO invoices "
                f"(image_path, created_at, updated_at, {cols}) "
                f"VALUES (?, ?, ?, {', '.join('?' * len(col_names))})",
                [img, now, now, *values_param],
            )
            row_id = int(cur.lastrowid)
        except sqlite3.IntegrityError:
            # Usually a lost race with another writer: the row exists by now
            # — update it. But under the identity unique index the violation
            # can also be *someone else's* identity claim (same number+due,
            # different image). Then no row exists at this path, and a
            # path-keyed upsert cannot dedupe — let the IntegrityError
            # propagate instead of crashing on a dead lookup.
            existing = self._conn.execute(
                "SELECT id FROM invoices WHERE image_path = ?", (img,)
            ).fetchone()
            if existing is None:
                raise
            row_id = existing["id"]
            self._conn.execute(
                f"UPDATE invoices SET {set_clause}, updated_at = ? WHERE id = ?",
                [*values_param, now, row_id],
            )
        self._conn.commit()
        return row_id

    # -- identity upsert (P1) --

    @staticmethod
    def _identity(values: dict) -> tuple[str, str | None] | None:
        """The ``(invoice_number, due_date)`` identity of a payload, or ``None``
        when it cannot be established.

        *Missing*, blank, or *failed* (``"ERROR"`` marker) due dates all land
        in the same "no due date" identity (``due`` comes back ``None``) — a
        dedupeable bucket, mirrored exactly by ``_IDENTITY_EXPR`` on the SQL
        side. Without an established identity at all (no usable
        ``invoice_number``) there is nothing to dedupe against; the row falls
        back to the path-keyed upsert — data kept, dedupe forgone."""
        num = values.get("invoice_number")
        if not isinstance(num, str) or not num or num == "ERROR":
            return None
        due = values.get("due_date")
        # None (missing), a blank string and a failed 'ERROR' due all join
        # the same no-due-date identity — str(None) would key on the literal
        # 'None' and match nothing, so the fold must be explicit.
        # _IDENTITY_EXPR / _IDENTITY_BLANK mirror this exact fold on the SQL
        # side — change either side and the bucket-agreement tests will catch
        # the drift.
        if due is None or due == "ERROR" or (isinstance(due, str) and not due.strip()):
            return (num, None)
        if not isinstance(due, str):
            return (num, str(due))
        return (num, due)

    @staticmethod
    def _as_amount(value: Any) -> float | None:
        """Numeric form of a total for identity-level comparison: floats and
        tolerant strings like ``"$1,234.56"``; anything unparseable (``None``,
        ``"ERROR"``) comes back as ``None`` — unverifiable, i.e. a conflict."""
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

    def _find_for_identity(self, invoice_number: str, due_date: str | None) -> dict | None:
        """Lowest-id row already holding this identity, if any."""
        if due_date is None:
            # Stored '', ' ' and 'ERROR' all count as "no due date" — lenient
            # payloads store any of them raw, and the fold must agree with
            # _IDENTITY_EXPR (both go through _IDENTITY_BLANK).
            sql = (
                "SELECT * FROM invoices "
                f"WHERE invoice_number=? AND (due_date IS NULL OR {_IDENTITY_BLANK} OR due_date = 'ERROR') "
                "ORDER BY id LIMIT 1"
            )
            params: tuple = (invoice_number,)
        else:
            sql = (
                "SELECT * FROM invoices WHERE invoice_number=? AND due_date=? "
                "ORDER BY id LIMIT 1"
            )
            params = (invoice_number, due_date)
        r = self._conn.execute(sql, params).fetchone()
        return dict(r) if r else None

    def upsert_invoice_by_identity(self, values: dict, image_path) -> IdentityUpsert:
        """Upsert keyed by the invoice *identity* — ``(invoice_number,
        due_date)`` — instead of the image path. The P1 invariant: one row per
        invoice, row id stable, so Chroma/BM25 links stay valid across the
        re-ingest.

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
        or quarantined duplicate, P1). Idempotent per (row, path); the link is
        why a later dedupe can delete the duplicate row without losing the
        provenance of where that identity was seen."""
        path = str(Path(image_path).resolve())
        self._conn.execute(
            "INSERT OR IGNORE INTO invoice_sources "
            "(invoice_id, image_path, ingested_at, note) VALUES (?, ?, ?, ?)",
            (invoice_id, path, self._now(), note),
        )
        self._conn.commit()

    def delete_invoice(self, row_id: int) -> bool:
        """Delete the row and every source entry linked to it. Returns whether
        a row was actually deleted. The row's Chroma *chunks* are the caller's
        to remove (``ChromaStore.delete_chunks_for_row``) — the stores stay
        independent, and this one stays the one owning row deletion."""
        self._conn.execute("DELETE FROM invoice_sources WHERE invoice_id=?", (row_id,))
        cur = self._conn.execute("DELETE FROM invoices WHERE id=?", (row_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def duplicate_identities(self) -> list[dict]:
        """Identities with more than one physical row — P1 invariant violations
        (pre-dedupe duplicates). ``[]`` means the store is dedupe-clean."""
        cur = self._conn.execute(
            f"""
            SELECT {_IDENTITY_EXPR} AS identity_key, GROUP_CONCAT(id) AS ids
            FROM invoices
            WHERE {_IDENTITY_EXPR} IS NOT NULL
            GROUP BY {_IDENTITY_EXPR}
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

        Raises ``sqlite3.IntegrityError`` (propagated, per the no-error-masking
        rule) if the store still holds more than one row per identity: call it
        *after* the dedupe, never as a substitute for it. On a clean store it
        makes one-row-per-invoice a database-level guarantee — a stray
        same-identity insert from any path, including the legacy
        ``upsert_invoice``, then fails loudly instead of silently forking."""
        self._conn.execute(
            f"CREATE UNIQUE INDEX IF NOT EXISTS idx_invoices_identity ON invoices ({_IDENTITY_EXPR})"
        )
        self._conn.commit()

    def set_clean_text(self, row_id: int, text: str) -> None:
        self._conn.execute(
            "UPDATE invoices SET clean_text=?, updated_at=? WHERE id=?",
            (text, self._now(), row_id),
        )
        self._conn.commit()

    def set_tracking(self, row_id: int, **columns: Any) -> None:
        """Update this row's lifecycle tracking columns (P3 inbox/outbox).

        ``upsert_invoice`` deliberately never touches these (they must survive
        a re-ingest of the same image), so this is their only writer. Only
        ``TRACKING_COLUMNS`` is accepted: an unknown key — or an empty call —
        means the caller is confused and must not get to write the table."""
        allowed = {name for name, _ in TRACKING_COLUMNS}
        unknown = [name for name in columns if name not in allowed]
        if unknown:
            raise ValueError(f"unknown tracking column(s) in set_tracking: {sorted(unknown)}")
        if not columns:
            raise ValueError("set_tracking needs at least one column to update")
        set_clause = ", ".join(f"{c} = ?" for c in columns)
        self._conn.execute(
            f"UPDATE invoices SET {set_clause}, updated_at=? WHERE id=?",
            [*columns.values(), self._now(), row_id],
        )
        self._conn.commit()

    # -- reads --

    def get(self, row_id: int) -> dict | None:
        cur = self._conn.execute("SELECT * FROM invoices WHERE id=?", (row_id,))
        r = cur.fetchone()
        return dict(r) if r else None

    def get_by_image_path(self, image_path) -> dict | None:
        cur = self._conn.execute(
            "SELECT * FROM invoices WHERE image_path=?", (str(Path(image_path).resolve()),)
        )
        r = cur.fetchone()
        return dict(r) if r else None

    def find_by_invoice_number(self, invoice_number: str) -> dict | None:
        """Row whose ``invoice_number`` equals the value exactly, or None.

        The erasure entry point: an invoice number must resolve to exactly
        one row (the identity index guarantees that), never a prefix match —
        erasing the wrong invoice is a compliance failure, not a near-miss."""
        cur = self._conn.execute(
            "SELECT * FROM invoices WHERE invoice_number = ? ORDER BY id LIMIT 1",
            (invoice_number,),
        )
        r = cur.fetchone()
        return dict(r) if r else None

    def find_by_path(self, path: str) -> dict | None:
        """Row whose tracking book points at ``path`` (exact match on
        ``original_path`` / ``processed_path`` / ``markdown_path``), or None.

        The row's own ``image_path`` is the *source* location (pre-move), so
        a file that now sits in the outbox can only be found through these
        columns — they are the only record of where produced files live."""
        cur = self._conn.execute(
            """
            SELECT * FROM invoices
            WHERE original_path = ? OR processed_path = ? OR markdown_path = ?
            ORDER BY id LIMIT 1
            """,
            (str(path), str(path), str(path)),
        )
        r = cur.fetchone()
        return dict(r) if r else None

    def all_rows(self):
        """``(id, clean_text)`` for the BM25 corpus — rows that have text."""
        cur = self._conn.execute(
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
            clauses.append("invoice_date = ?")
            params.append(str(invoice_date))
        if date_from:
            clauses.append("invoice_date >= ?")
            params.append(str(date_from))
        if date_to:
            clauses.append("invoice_date <= ?")
            params.append(str(date_to))

        if due_date:
            clauses.append("due_date = ?")
            params.append(str(due_date))
        if due_date_from:
            clauses.append("due_date >= ?")
            params.append(str(due_date_from))
        if due_date_to:
            clauses.append("due_date <= ?")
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
                "(" + " OR ".join(f"LOWER({c}) LIKE ?" for c in columns) + ")"
            )
            pattern = f"%{str(term).lower()}%"
            params.extend([pattern] * len(columns))

        if extraction_status:
            clauses.append("extraction_status = ?")
            params.append(str(extraction_status))

        sql = "SELECT * FROM invoices"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id LIMIT ?"
        try:
            max_rows = max(1, int(limit))
        except (TypeError, ValueError):
            max_rows = 50
        rows = self._conn.execute(sql, [*params, max_rows]).fetchall()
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
        """
        cursor = self._conn.execute(
            """
            INSERT INTO gate_events
                (who, gate, verdict, rail, reason, text_excerpt, model, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (who, gate, verdict, rail, reason, text, model, self._now()),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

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
            clauses.append("gate = ?")
            params.append(str(gate))
        if verdict:
            clauses.append("verdict = ?")
            params.append(str(verdict))
        if who:
            clauses.append("who = ?")
            params.append(str(who))
        sql = "SELECT * FROM gate_events"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id DESC LIMIT ?"
        try:
            max_rows = max(1, int(limit))
        except (TypeError, ValueError):
            max_rows = 50
        rows = self._conn.execute(sql, [*params, max_rows]).fetchall()
        return [dict(r) for r in rows]

    def bm25_rank(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        """Rank the whole cleaned corpus against ``query``, best first.

        The store-boundary shape shared by both backends: the SQLite path
        delegates to :mod:`.bm25` over the same ``(row_id, clean_text)``
        pairs ``all_rows()`` yields; the Postgres path ranks in the database
        (pg_textsearch) and adapts its negative raw scores to the same
        positive-magnitude contract, so ``normalize_score`` and the
        confidence cutoff behave identically on either backend.
        """
        from . import bm25 as _bm25

        return _bm25.search(self.all_rows(), query, k=k)

    # -- lifecycle --

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "InvoiceStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
