"""Postgres backend contract: the identity seams and the PG-specific surface,
pinned against a real server.

Gated at module level — the whole file skips unless ``POSTGRES_DSN`` resolves
(via config, so ``.env`` counts) *and* the server answers a probe. Tests run
against a throwaway ``raginvoices_test`` database derived from the configured
DSN and reset to pristine between tests; the live database is never touched.

The identity vocabulary (``created`` / ``merged`` / ``quarantined`` /
``unidentified``), the no-due-date bucket, quarantine, source links, delete
cascade, duplicate detection and the unique index are the *same contract*
``test_identity_upsert.py`` pins for SQLite — those tests mirror it one for
one so the two backends cannot drift. PG-specific surface (REAL coercion at
the bind boundary, pg_textsearch ranking, gate events, chunk distance
semantics, the party-filter schema guard) gets its own classes below.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from pydantic import BaseModel

from conftest import FakeEmbeddings
from rag_for_invoices.config import load_config
from rag_for_invoices.storage.postgres_store import (
    PostgresChunkStore,
    PostgresInvoiceStore,
)
from rag_for_invoices.storage.sqlite_store import IdentityUpsert

_SEP = "\x01"  # unit separator in the identity key (see _PG_IDENTITY_EXPR)


def _payload(invoice_number, due_date, total) -> dict:
    return {
        "invoice_number": invoice_number,
        "due_date": due_date,
        "total": total,
    }


# --- gate ---------------------------------------------------------------

_DSN = (load_config().postgres_dsn or "").strip()


def _probe(dsn: str) -> bool:
    try:
        with psycopg.connect(dsn, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
        return True
    except psycopg.Error:
        return False


if not _DSN or not _probe(_DSN):
    pytest.skip(
        "postgres backend tests need a reachable POSTGRES_DSN",
        allow_module_level=True,
    )

# Throwaway database derived from the configured DSN — the suite never writes
# to the live ``raginvoices`` database.
_TEST_DB = make_conninfo(_DSN, dbname="raginvoices_test")


def _ensure_test_database() -> None:
    """Create ``raginvoices_test`` if it isn't there yet, with its extensions.

    CREATE DATABASE cannot run inside a transaction, so it goes through an
    autocommit connection to the *base* database. Probe-first keeps repeat
    runs idempotent; a genuinely broken server fails loudly here — this is
    the gate deciding whether the suite may run, not a search path.

    The image installs the extensions into the *live* database via
    ``sql/00_extensions.sql`` (the store layer deliberately creates only
    tables and indexes); a throwaway database created here starts bare, so
    the harness plays DBA for it. Same two statements, minus the version
    gate — the image already pinned the versions."""
    if not _probe(_TEST_DB):
        with psycopg.connect(_DSN, connect_timeout=5, autocommit=True) as conn:
            conn.execute(
                sql.SQL("CREATE DATABASE {}").format(sql.Identifier("raginvoices_test"))
            )
    with psycopg.connect(_TEST_DB, connect_timeout=5, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS pg_textsearch")
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")


def _fetch(sql_text: str, params: tuple = ()) -> list[dict]:
    """Direct read for the source-link / count assertions that the SQLite
    mirror makes through ``db._conn``."""
    with psycopg.connect(_TEST_DB, row_factory=dict_row) as conn:
        return [dict(r) for r in conn.execute(sql_text, params).fetchall()]


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    """Pristine tables for every test — the PG mirror of SQLite's tmp_path DB.

    ``RESTART IDENTITY`` puts the BIGSERIALs back at 1, so the row-id
    arithmetic in the mirrored tests (``row_id + 1`` must be *absent*)
    behaves exactly like a fresh SQLite file. ``invoice_chunks`` is dropped
    and recreated so its embedding column is pinned to the 16-dim
    FakeEmbeddings shape no matter what an earlier run left behind."""
    monkeypatch.setenv("EMBEDDING_DIM", "16")
    _ensure_test_database()
    PostgresInvoiceStore(_TEST_DB)  # idempotent ensure_schema — tables exist
    with psycopg.connect(_TEST_DB, autocommit=True) as conn:
        conn.execute("DROP INDEX IF EXISTS idx_invoices_identity")
        conn.execute("TRUNCATE invoices, invoice_sources, gate_events RESTART IDENTITY")
        conn.execute("DROP TABLE IF EXISTS invoice_chunks")
    yield


@pytest.fixture
def inv() -> PostgresInvoiceStore:
    return PostgresInvoiceStore(_TEST_DB)


@pytest.fixture
def chunks() -> PostgresChunkStore:
    return PostgresChunkStore(_TEST_DB, FakeEmbeddings())


# --- identity contract: mirrors test_identity_upsert.py one for one ---------


class TestUpsertByIdentity:
    def test_first_ingest_of_fresh_identity_creates_row(self, inv, tmp_path):
        r = inv.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", 1234.56), tmp_path / "a.jpg"
        )

        assert r.action == "created"
        assert r.conflict is None
        assert inv.get(r.row_id)["invoice_number"] == "INV-2026-0573"

    def test_same_identity_equal_total_merges_without_touching_stored_row(
        self, inv, tmp_path
    ):
        first = inv.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", "$1,234.56"), tmp_path / "a.jpg"
        )
        # A real run would have written the tracking book on the first ingest.
        inv.set_tracking(first.row_id, extraction_status="SUCCESS")
        second = inv.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", 1234.56), tmp_path / "b.jpg"
        )

        assert second.action == "merged"
        assert second.row_id == first.row_id  # row id is stable — chunk ids key on it
        # The stored row must survive verbatim (merge = link, never overwrite)
        # — data AND its tracking book.
        kept = inv.get(first.row_id)
        # PG enforces DOUBLE PRECISION where SQLite's REAL affinity tolerates
        # text: "$1,234.56" is coerced to a true float at the bind boundary.
        # That divergence is deliberate — the identity fold stays backend-blind.
        assert kept["total"] == 1234.56
        assert isinstance(kept["total"], float)
        assert kept["extraction_status"] == "SUCCESS"
        # The loser image is recorded as a source of the kept row — the audit
        # trail survives whatever happens to the duplicate.
        src = _fetch(
            "SELECT image_path FROM invoice_sources WHERE invoice_id=%s",
            (first.row_id,),
        )
        assert len(src) == 1
        assert src[0]["image_path"].endswith("b.jpg")

    def test_conflicting_total_quarantines_and_keeps_stored_row(self, inv, tmp_path):
        first = inv.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", 1234.56), tmp_path / "a.jpg"
        )
        second = inv.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", 77.7), tmp_path / "b.jpg"
        )

        assert second.action == "quarantined"
        assert second.row_id == first.row_id  # the stored row wins, untouched
        # The conflict reason must be enough to drive MANUAL_REVIEW upstream.
        assert "1234.56" in second.conflict and "77.7" in second.conflict
        assert inv.get(first.row_id)["total"] == 1234.56
        # And the stored row is flagged for a human — the contradiction must
        # not sit invisible in the tracking book.
        assert inv.get(first.row_id)["extraction_status"] == "MANUAL_REVIEW"
        # The quarantined image is still linked — the contradiction is data.
        src = _fetch(
            "SELECT note FROM invoice_sources WHERE invoice_id=%s", (first.row_id,)
        )
        assert len(src) == 1 and "conflicting total" in src[0]["note"]

    def test_unverifiable_total_is_a_conflict_not_a_merge(self, inv, tmp_path):
        inv.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", 100.0), tmp_path / "a.jpg"
        )
        # 'ERROR' marker: OCR failed on the total — unverifiable, so the
        # conservative call is to quarantine, never to guess.
        r = inv.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", "ERROR"), tmp_path / "b.jpg"
        )
        assert r.action == "quarantined" and r.conflict
        assert inv.get(r.row_id)["total"] == 100.0


class TestNoDueDateBucket:
    """None / '' / whitespace-only / 'ERROR' dues are ONE identity.

    Mirrors the SQLite regression pair: str(None) keying on the literal
    string 'None' (so re-ingest of "no due date" forked a new row), and the
    SQL side folding '' but not ' ' — here ``_PG_IDENTITY_EXPR`` must agree
    with the Python-side fold or the buckets diverge."""

    def test_null_blank_and_error_dues_all_merge_into_one_row(
        self, inv, tmp_path
    ):
        first = inv.upsert_invoice_by_identity(
            _payload("INV-2026-0999", None, 42.0), tmp_path / "a.jpg"
        )
        for i, due in enumerate(["", "   ", "ERROR"], start=1):
            r = inv.upsert_invoice_by_identity(
                _payload("INV-2026-0999", due, 42.0),
                tmp_path / f"b{i}.jpg",
            )
            assert r.action == "merged"
            assert r.row_id == first.row_id
        # No forks: every re-ingest landed on the single row.
        assert inv.get(first.row_id) is not None
        assert all(inv.get(r) is None for r in (first.row_id + 1, first.row_id + 2))
        # All merged images are sources of that one row (the created row's own
        # image is not — upsert_invoice_by_identity links only the losers).
        n = _fetch(
            "SELECT COUNT(*) AS n FROM invoice_sources WHERE invoice_id=%s",
            (first.row_id,),
        )[0]["n"]
        assert n == 3

    def test_real_due_date_is_a_distinct_identity(self, inv, tmp_path):
        a = inv.upsert_invoice_by_identity(
            _payload("INV-2026-0999", None, 42.0), tmp_path / "a.jpg"
        )
        b = inv.upsert_invoice_by_identity(
            _payload("INV-2026-0999", "2026-07-15", 42.0), tmp_path / "b.jpg"
        )
        assert a.action == "created" and b.action == "created"
        assert b.row_id != a.row_id  # same number, different due = different invoice


class TestUnidentifiedFallback:
    def test_missing_or_error_invoice_number_falls_back_to_path_keyed_upsert(
        self, inv, tmp_path
    ):
        a = inv.upsert_invoice_by_identity(
            _payload(None, "2026-06-30", 1.0), tmp_path / "a.jpg"
        )
        b = inv.upsert_invoice_by_identity(
            _payload("ERROR", "2026-06-30", 2.0), tmp_path / "b.jpg"
        )

        assert a.action == "unidentified" and b.action == "unidentified"
        # Both rows exist, keyed by their (different) image paths.
        assert inv.get(a.row_id)["total"] == 1.0
        assert inv.get(b.row_id)["total"] == 2.0
        assert a.row_id != b.row_id

    def test_unidentified_rows_coexist_with_each_other(self, inv, tmp_path):
        # No identity means nothing to dedupe on: coexistence must be allowed
        # (Postgres unique indexes treat NULL keys as distinct, like SQLite).
        a = inv.upsert_invoice_by_identity(
            _payload(None, "x", 1.0), tmp_path / "a.jpg"
        )
        b = inv.upsert_invoice_by_identity(
            _payload("", "x", 2.0), tmp_path / "b.jpg"
        )
        inv.enforce_identity_uniqueness()  # must not raise
        assert a.row_id != b.row_id

class TestSourceLinksAndDeletion:
    def test_add_invoice_source_is_idempotent_per_row_and_path(self, inv, tmp_path):
        row_id = inv.upsert_invoice_by_identity(
            _payload("INV-2026-0101", "2026-01-31", 5.0), tmp_path / "a.jpg"
        ).row_id
        p1 = tmp_path / "dup1.jpg"
        p2 = tmp_path / "dup2.jpg"

        inv.add_invoice_source(row_id, p1, note="first")
        inv.add_invoice_source(row_id, p1, note="second — same image re-linked")
        inv.add_invoice_source(row_id, p2)

        rows = _fetch(
            "SELECT image_path FROM invoice_sources WHERE invoice_id=%s "
            "ORDER BY image_path",
            (row_id,),
        )
        assert len(rows) == 2
        assert rows[0]["image_path"].endswith("dup1.jpg")
        assert rows[1]["image_path"].endswith("dup2.jpg")

    def test_delete_invoice_cascades_sources_and_reports_absent_row(
        self, inv, tmp_path
    ):
        row_id = inv.upsert_invoice_by_identity(
            _payload("INV-2026-0101", "2026-01-31", 5.0), tmp_path / "a.jpg"
        ).row_id
        inv.add_invoice_source(row_id, tmp_path / "dup.jpg", note="link to lose")

        assert inv.delete_invoice(row_id) is True
        assert inv.get(row_id) is None
        n = _fetch(
            "SELECT COUNT(*) AS n FROM invoice_sources WHERE invoice_id=%s",
            (row_id,),
        )[0]["n"]
        assert n == 0  # the source link went with the row
        assert inv.delete_invoice(row_id) is False  # absent id: False, not error


class TestDuplicateDetectionAndIndex:
    def test_duplicate_identities_groups_rows_and_reports_clean_with_empty_list(
        self, inv, tmp_path
    ):
        assert inv.duplicate_identities() == []
        # Legacy path-keyed upsert with the SAME identity under two paths —
        # a pre-dedupe invariant violation, exactly the live-store shape.
        a = inv.upsert_invoice(_payload("DUP-1", "2026-05-05", 10.0), tmp_path / "a.jpg")
        b = inv.upsert_invoice(_payload("DUP-1", "2026-05-05", 20.0), tmp_path / "b.jpg")

        dups = inv.duplicate_identities()
        assert dups == [
            {
                "identity_key": f"DUP-1{_SEP}2026-05-05",
                "row_ids": sorted([a, b]),
            }
        ]
        inv.delete_invoice(b)
        assert inv.duplicate_identities() == []

    def test_enforce_identity_uniqueness_rejects_dirty_store(self, inv, tmp_path):
        inv.upsert_invoice(_payload("DUP-1", "2026-05-05", 10.0), tmp_path / "a.jpg")
        inv.upsert_invoice(_payload("DUP-1", "2026-05-05", 20.0), tmp_path / "b.jpg")

        with pytest.raises(psycopg.IntegrityError):
            inv.enforce_identity_uniqueness()

    def test_enforce_identity_uniqueness_accepts_clean_store(self, inv, tmp_path):
        # Distinct identities plus two no-identity cohabitants — Postgres
        # unique indexes treat NULL keys as distinct, like SQLite's.
        inv.upsert_invoice(_payload("INV-A", "2026-01-31", 1.0), tmp_path / "a.jpg")
        inv.upsert_invoice(_payload("INV-A", "2026-02-28", 2.0), tmp_path / "b.jpg")
        inv.upsert_invoice(_payload(None, "x", 3.0), tmp_path / "c.jpg")
        inv.upsert_invoice(_payload(None, "x", 4.0), tmp_path / "d.jpg")

        inv.enforce_identity_uniqueness()  # must not raise
        # Once the index is in, the legacy path-keyed upsert of another
        # same-identity row must fail loudly — not TypeError, not silence.
        # (upsert_invoice re-raises when the violation belongs to someone
        # else's identity claim: no row exists at *this* image path.)
        with pytest.raises(psycopg.IntegrityError):
            inv.upsert_invoice(_payload("INV-A", "2026-01-31", 9.0), tmp_path / "e.jpg")


class TestIdentityUpsertShape:
    def test_identity_upsert_is_frozen_result(self):
        r = IdentityUpsert(row_id=3, action="merged")
        with pytest.raises(FrozenInstanceError):
            r.row_id = 4  # type: ignore[misc]
        assert r.conflict is None


# --- PG-specific surface --------------------------------------------------


class TestAmountCoercion:
    """REAL columns are float-normalized at the bind boundary — a *deliberate*
    divergence: PG stores true floats, SQLite's REAL affinity tolerates text.
    The identity fold stays backend-blind either way (``_as_amount`` accepts
    both forms), so dedupe behavior is identical."""

    def test_string_total_is_stored_as_true_float(self, inv, tmp_path):
        row_id = inv.upsert_invoice(
            _payload("INV-2026-0573", "2026-06-30", "$1,234.56"), tmp_path / "a.jpg"
        )
        row = inv.get(row_id)
        assert row["total"] == 1234.56
        assert isinstance(row["total"], float)

    def test_unparseable_and_bool_amounts_store_as_null(self, inv, tmp_path):
        # "ERROR" is the OCR failure marker, never a number: unverifiable
        # amounts land as NULL rather than poisoning the identity fold.
        row_id = inv.upsert_invoice(
            _payload("INV-2026-0574", "2026-06-30", "ERROR"), tmp_path / "a.jpg"
        )
        assert inv.get(row_id)["total"] is None
        # bool is an int subclass — the defensive fold rejects it explicitly.
        row_id = inv.upsert_invoice(
            _payload("INV-2026-0575", "2026-06-30", True), tmp_path / "b.jpg"
        )
        assert inv.get(row_id)["total"] is None

    def test_set_tracking_coerces_real_columns(self, inv, tmp_path):
        row_id = inv.upsert_invoice(
            _payload("INV-2026-0576", "2026-06-30", 1.0), tmp_path / "a.jpg"
        )
        inv.set_tracking(row_id, best_score="$0.42")
        row = inv.get(row_id)
        assert row["best_score"] == 0.42
        assert isinstance(row["best_score"], float)

    def test_set_tracking_rejects_unknown_and_empty_calls(self, inv, tmp_path):
        row_id = inv.upsert_invoice(
            _payload("INV-2026-0577", "2026-06-30", 1.0), tmp_path / "a.jpg"
        )
        with pytest.raises(ValueError, match="unknown tracking column"):
            inv.set_tracking(row_id, nope=1)
        with pytest.raises(ValueError, match="at least one column"):
            inv.set_tracking(row_id)



class TestPartyFilterGuard:
    """The party filter is the only ad-hoc SQL path: values only, fixed
    column names, and a schema guard whose error message must match the
    SQLite mirror's shape."""

    def test_party_filter_matches_case_insensitively(self, inv, tmp_path):
        acme = inv.upsert_invoice(
            {
                **_payload("INV-2026-0578", "2026-06-30", 10.0),
                "bill_from": {"name": "Acme Corp", "email": "ap@acme.example"},
            },
            tmp_path / "a.jpg",
        )
        inv.upsert_invoice(
            {
                **_payload("INV-2026-0579", "2026-06-30", 20.0),
                "bill_from": {"name": "Nordwind Logistics AB"},
            },
            tmp_path / "b.jpg",
        )

        # Case-insensitive substring match across the party's columns.
        assert [r["id"] for r in inv.query(bill_from="ACME")] == [acme]
        # A miss is a normal "no match" answer, never an error.
        assert inv.query(bill_from="no-such-vendor") == []
        # bill_to is an independent filter — nothing was billed *to* Acme here.
        assert inv.query(bill_to="acme") == []

    def test_party_filter_on_schema_without_party_columns_raises(self):
        class NoPartyModel(BaseModel):
            invoice_number: str | None = None
            total: float | None = None

        stripped = PostgresInvoiceStore(_TEST_DB, NoPartyModel)
        # The schema is model-generated; the guard keeps the two in step —
        # identical message shape to the SQLite mirror.
        with pytest.raises(
            ValueError, match="party filter references columns not in the schema"
        ):
            stripped.query(bill_from="acme")


class TestBm25Rank:
    """pg_textsearch via the ``<@>`` operator. The store boundary returns
    positive scores (callers apply ``normalize_score`` and the 0.30
    confidence cutoff), so we assert ordering/positivity/exclusion — never
    exact values. Every behavior below was probed against the live server:
    non-matching rows score exactly 0.0 and are dropped, the english text
    config stems ("widget" matches "widgets") and strips stopwords."""

    def test_empty_and_whitespace_queries_return_empty(self, inv):
        assert inv.bm25_rank("") == []
        assert inv.bm25_rank("   ") == []

    def test_stopword_only_query_returns_empty(self, inv, tmp_path):
        # "the" is stripped by the english config: every row scores 0.0 and
        # the zero-score exclusion yields [] — the same guard shape the
        # in-memory bm25.search has.
        rid = inv.upsert_invoice(
            _payload("A-1", "2026-01-31", 1.0), tmp_path / "a.jpg"
        )
        inv.set_clean_text(rid, "the invoice for widgets")
        assert inv.bm25_rank("the") == []

    def test_matching_row_ranks_first_with_positive_score(self, inv, tmp_path):
        a = inv.upsert_invoice(
            _payload("A-1", "2026-01-31", 1.0), tmp_path / "a.jpg"
        )
        b = inv.upsert_invoice(
            _payload("B-1", "2026-02-28", 2.0), tmp_path / "b.jpg"
        )
        inv.set_clean_text(a, "quarterly widgets invoice for zebra corp")
        inv.set_clean_text(b, "monthly sprocket invoice for acme corp")

        hits = inv.bm25_rank("zebra")
        assert [h["row_id"] for h in hits] == [a]
        assert hits[0]["score"] > 0

    def test_scores_are_positive_and_best_first(self, inv, tmp_path):
        ids = []
        for i, term in enumerate(["zebra", "widget", "sprocket"]):
            rid = inv.upsert_invoice(
                _payload(f"I-{i}", "2026-01-31", float(i)), tmp_path / f"{i}.jpg"
            )
            inv.set_clean_text(rid, f"{term} {term} invoice for corp")
            ids.append(rid)

        # Multi-term queries OR-match: the zebra and widget rows come back,
        # the sprocket row does not; scores are positive, best first.
        hits = inv.bm25_rank("zebra widget")
        assert {h["row_id"] for h in hits} == {ids[0], ids[1]}
        scores = [h["score"] for h in hits]
        assert all(s > 0 for s in scores)
        assert scores == sorted(scores, reverse=True)

    def test_k_caps_results(self, inv, tmp_path):
        for i in range(4):
            rid = inv.upsert_invoice(
                _payload(f"I-{i}", "2026-01-31", 1.0), tmp_path / f"{i}.jpg"
            )
            inv.set_clean_text(rid, f"invoice number I-{i}")
        assert len(inv.bm25_rank("invoice", k=2)) == 2

    def test_query_with_no_match_returns_empty(self, inv, tmp_path):
        rid = inv.upsert_invoice(
            _payload("A-1", "2026-01-31", 1.0), tmp_path / "a.jpg"
        )
        inv.set_clean_text(rid, "widgets invoice")
        assert inv.bm25_rank("zzz-no-such-term") == []

    def test_null_clean_text_row_does_not_break_ranking(self, inv, tmp_path):
        rid = inv.upsert_invoice(
            _payload("A-1", "2026-01-31", 1.0), tmp_path / "a.jpg"
        )
        inv.set_clean_text(rid, "findable widget invoice")
        # A row whose clean_text is still NULL (extraction never got that
        # far) must not raise or poison the ranking — it simply never matches.
        inv.upsert_invoice(_payload("B-1", "2026-02-28", 2.0), tmp_path / "b.jpg")
        assert [h["row_id"] for h in inv.bm25_rank("findable")] == [rid]

    def test_hyphenated_invoice_number_query_matches_stored_tokens(self, inv, tmp_path):
        # Production shape: the stored clean_text is app-tokenizer output, so
        # "INV-2024-0847" landed as "inv 2024 0847". PG's own parser reads
        # the raw query's hyphens as signs (tokens "-2024"/"-0847"), so only
        # the bare "inv" token would match — a weak, cutoff-bait score where
        # SQLite returns a strong three-token match. The query must be
        # normalized through the same tokenizer that produced the column.
        rid = inv.upsert_invoice(
            _payload("A-1", "2026-01-31", 1.0), tmp_path / "a.jpg"
        )
        inv.set_clean_text(rid, "inv 2024 0847 acme corp total due")
        hits = inv.bm25_rank("INV-2024-0847")
        assert [h["row_id"] for h in hits] == [rid]
        # Pin the fix: normalized, the query matches three stored tokens
        # (inv, 2024, 0847); raw, only "inv" would. A multi-token match
        # must outscore the single shared token.
        assert hits[0]["score"] > inv.bm25_rank("inv")[0]["score"]

    def test_dotted_amount_query_matches_stored_tokens(self, inv, tmp_path):
        # Same divergence, other shape: "43806.88" is stored as two tokens
        # ("43806 88"). PG's parser keeps the dotted form as one token that
        # matches nothing; a normalized query splits it the same way the
        # corpus was split.
        rid = inv.upsert_invoice(
            _payload("A-1", "2026-01-31", 1.0), tmp_path / "a.jpg"
        )
        inv.set_clean_text(rid, "total due 43806 88 usd")
        assert [h["row_id"] for h in inv.bm25_rank("43806.88")] == [rid]


class TestGateEvents:
    """The gate_events audit table, PG mirror of test_gate_events.py's store
    contract: append-only, newest-first, exact-match filters, tolerant limit
    coercion. ``text`` lands verbatim in ``text_excerpt`` — the audit table is
    the record the gate saw it, not a summary of it."""

    def test_empty_audit_log_yields_empty_list(self, inv):
        assert inv.query_gate_events() == []

    def test_record_returns_ids_and_query_is_newest_first(self, inv):
        first = inv.record_gate_event(who="w1", gate="query", verdict="blocked")
        second = inv.record_gate_event(who="w2", gate="output", verdict="allowed")
        third = inv.record_gate_event(who="w3", gate="query", verdict="blocked")

        assert first < second < third
        rows = inv.query_gate_events()
        assert [r["id"] for r in rows] == [third, second, first]

    def test_filters_are_exact_and_combined_with_and(self, inv):
        inv.record_gate_event(who="sess-a", gate="query", verdict="blocked", rail="pii")
        inv.record_gate_event(who="sess-a", gate="output", verdict="allowed")
        inv.record_gate_event(who="sess-b", gate="query", verdict="blocked", rail="code")

        assert [r["gate"] for r in inv.query_gate_events(who="sess-a")] == [
            "output",
            "query",
        ]
        assert [r["rail"] for r in inv.query_gate_events(gate="query")] == ["code", "pii"]
        assert [r["verdict"] for r in inv.query_gate_events(verdict="allowed")] == [
            "allowed"
        ]
        # Combined filters AND together; an over-constrained query is a normal
        # empty answer, not an error.
        assert inv.query_gate_events(who="sess-a", verdict="blocked", gate="output") == []
        assert len(inv.query_gate_events(who="sess-a", gate="query")) == 1

    def test_limit_coercion_matches_the_sqlite_mirror(self, inv):
        for i in range(5):
            inv.record_gate_event(who=f"w{i}", gate="query", verdict="blocked")

        assert len(inv.query_gate_events(limit=3)) == 3
        # 0 is not "no rows" — it clamps to the 1-row minimum, like SQLite's.
        assert len(inv.query_gate_events(limit=0)) == 1
        # Garbage coerces to the 50 default; None is the same story.
        assert len(inv.query_gate_events(limit="garbage")) == 5
        assert len(inv.query_gate_events(limit=None)) == 5

    def test_gated_text_is_stored_verbatim_in_text_excerpt(self, inv):
        inv.record_gate_event(
            who="sess-a",
            gate="output",
            verdict="blocked",
            rail="pii",
            text="call me at (555) 010-9999",
            model="llama3.1:8b",
        )
        [row] = inv.query_gate_events()
        # The audit table keeps the gated text as-is — no truncation, no
        # rewriting; that verbatim record is the whole point of the table.
        assert row["text_excerpt"] == "call me at (555) 010-9999"
        assert row["rail"] == "pii"
        assert row["model"] == "llama3.1:8b"


class TestChunkStore:
    """pgvector-backed mirror of ChromaStore's contract: deterministic chunk
    ids, upsert-then-prune re-ingest, distance-scored search where an empty
    table is the only zero-hit answer. Distances are asserted via
    FakeEmbeddings' exact geometry (identical word sets → distance 0,
    disjoint word sets → distance 1); test words were chosen so their crc32
    buckets never collide."""

    def test_empty_or_whitespace_markdown_returns_zero(self, chunks):
        assert chunks.add_chunks(1, "") == 0
        assert chunks.add_chunks(1, "   \n\n  ") == 0
        assert chunks.collection_count() == 0

    def test_add_chunks_returns_count_and_count_tracks_the_table(self, chunks):
        n = chunks.add_chunks(7, "widget invoice for acme corp")
        assert n >= 1
        assert chunks.collection_count() == n

    def test_reingest_replaces_rather_than_duplicates(self, chunks):
        first = chunks.add_chunks(1, "widget invoice for acme corp")
        again = chunks.add_chunks(1, "widget invoice for acme corp")
        assert again == first
        assert chunks.collection_count() == first

    def test_shrinking_reingest_prunes_stale_chunks(self):
        # A tiny chunk_size forces the splitter to produce several chunks, so
        # the shrink path has stale ids to prune.
        store = PostgresChunkStore(_TEST_DB, FakeEmbeddings(), chunk_size=40, chunk_overlap=0)
        long_md = "widget sprocket invoice " * 20
        many = store.add_chunks(3, long_md)
        assert many >= 2
        one = store.add_chunks(3, "widget invoice")
        assert one == 1
        assert store.collection_count() == 1

    def test_search_on_empty_table_yields_no_hits(self, chunks):
        assert chunks.search("widget") == []
        assert chunks.collection_count() == 0

    def test_identical_content_scores_zero_distance(self, chunks):
        # add_chunks returns the chunk COUNT (Chroma's contract), not a row
        # id — the row identity is the invoice_id we passed in.
        assert chunks.add_chunks(11, "widget widget invoice") >= 1
        # Query identical to the chunk text -> identical word-bag -> cosine
        # distance exactly 0. (A *subset* query would give 1 - 2/sqrt(5);
        # zero distance requires identical content.)
        hits = chunks.search("widget widget invoice")
        assert hits
        assert hits[0]["invoice_id"] == 11
        assert hits[0]["score"] == pytest.approx(0.0, abs=1e-9)

    def test_unrelated_query_is_far_and_best_first_ordering_holds(self, chunks):
        chunks.add_chunks(1, "widget widget")
        chunks.add_chunks(2, "sprocket sprocket")
        hits = chunks.search("zzzqqq")  # disjoint crc32 bucket from both rows
        assert len(hits) == 2
        # Orthogonal unit vectors → cosine distance ≈ 1 for both rows; the
        # ordering contract only cares that both come back, scored as distance.
        assert all(h["score"] > 0.9 for h in hits)

    def test_near_query_ranks_exact_match_first(self, chunks):
        # Row id 42 (deliberately not the chunk count) so the assertion
        # proves invoice_id round-trips, not a count coincidence.
        assert chunks.add_chunks(42, "widget widget") >= 1
        chunks.add_chunks(2, "sprocket sprocket")
        hits = chunks.search("widget", k=5)
        assert hits[0]["invoice_id"] == 42
        assert hits[0]["score"] < hits[1]["score"]

    def test_k_caps_hits(self, chunks):
        for i in range(4):
            chunks.add_chunks(100 + i, f"gizmo{i} invoice")
        assert len(chunks.search("invoice", k=2)) == 2

    def test_delete_chunks_for_row_is_targeted(self):
        chunks = PostgresChunkStore(_TEST_DB, FakeEmbeddings())
        chunks.add_chunks(1, "widget invoice")
        chunks.add_chunks(2, "sprocket invoice")
        before = chunks.collection_count()

        removed = chunks.delete_chunks_for_row(1)
        assert removed >= 1
        # Row 2's chunks survive — targeted deletion, never a table reset.
        assert chunks.collection_count() == before - removed
        assert chunks.delete_chunks_for_row(1) == 0

    def test_close_is_a_deliberate_no_op(self, chunks):
        # The pool is module-level and keyed by DSN: closing one handle must
        # not pull connections out from under any other holder. Pin the
        # asymmetry so a future "cleanup" doesn't turn it into a real close.
        chunks.close()
        assert chunks.add_chunks(1, "widget invoice") >= 1
        assert chunks.collection_count() == chunks.collection_count()
