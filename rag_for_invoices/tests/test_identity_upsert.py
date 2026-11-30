"""P1 identity upsert contract: one row per ``(invoice_number, due_date)``.

These tests pin the seams the loop rewire and the dedupe script depend on:
the ``IdentityUpsert`` action vocabulary, the no-due-date bucket (``None`` /
``''`` / whitespace / ``'ERROR'`` are all *one* identity — the ``str(None)``
regression and the whitespace fold are both covered), the quarantine rule
(equal totals merge, anything else keeps the stored row untouched), and the
source-link / delete cascade that keeps the audit trail whole.

Image paths may point at files that don't exist — the identity seams do no
file I/O (the path is an audit column, not a source to read)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
import sqlite3

from rag_for_invoices.storage.sqlite_store import IdentityUpsert

_SEP = "\x01"  # unit separator in the identity key (see _IDENTITY_EXPR)


def _payload(invoice_number, due_date, total) -> dict:
    return {
        "invoice_number": invoice_number,
        "due_date": due_date,
        "total": total,
    }


class TestUpsertByIdentity:
    def test_first_ingest_of_fresh_identity_creates_row(self, storage, tmp_path):
        db = storage.sqlite()
        r = db.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", 1234.56), tmp_path / "a.jpg"
        )

        assert r.action == "created"
        assert r.conflict is None
        assert db.get(r.row_id)["invoice_number"] == "INV-2026-0573"

    def test_same_identity_equal_total_merges_without_touching_stored_row(
        self, storage, tmp_path
    ):
        db = storage.sqlite()
        first = db.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", "$1,234.56"), tmp_path / "a.jpg"
        )
        second = db.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", 1234.56), tmp_path / "b.jpg"
        )

        assert first.action == "created"
        # A real run would have written the tracking book on the first ingest.
        db.set_tracking(first.row_id, extraction_status="SUCCESS")
        second = db.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", 1234.56), tmp_path / "b.jpg"
        )
        assert second.action == "merged"
        assert second.row_id == first.row_id  # row id is stable — Chroma keys depend on it
        # The stored row must survive verbatim (merge = link, never overwrite)
        # — data AND its tracking book.
        kept = db.get(first.row_id)
        assert kept["total"] == "$1,234.56"
        assert kept["extraction_status"] == "SUCCESS"
        # The loser image is recorded as a source of the kept row — the audit
        # trail survives whatever happens to the duplicate.
        src = db._conn.execute(
            "SELECT image_path FROM invoice_sources WHERE invoice_id=?", (first.row_id,)
        ).fetchall()
        assert len(src) == 1
        assert src[0]["image_path"].endswith("b.jpg")

    def test_conflicting_total_quarantines_and_keeps_stored_row(
        self, storage, tmp_path
    ):
        db = storage.sqlite()
        first = db.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", 1234.56), tmp_path / "a.jpg"
        )
        second = db.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", 77.7), tmp_path / "b.jpg"
        )

        assert second.action == "quarantined"
        assert second.row_id == first.row_id  # the stored row wins, untouched
        # The conflict reason must be enough to drive MANUAL_REVIEW upstream.
        assert "1234.56" in second.conflict and "77.7" in second.conflict
        assert db.get(first.row_id)["total"] == 1234.56
        # And the stored row is flagged for a human — the contradiction must
        # not sit invisible in the tracking book.
        assert db.get(first.row_id)["extraction_status"] == "MANUAL_REVIEW"
        # The quarantined image is still linked — the contradiction is data.
        src = db._conn.execute(
            "SELECT note FROM invoice_sources WHERE invoice_id=?", (first.row_id,)
        ).fetchall()
        assert len(src) == 1 and "conflicting total" in src[0]["note"]

    def test_unverifiable_total_is_a_conflict_not_a_merge(self, storage, tmp_path):
        db = storage.sqlite()
        db.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", 100.0), tmp_path / "a.jpg"
        )
        # 'ERROR' marker: OCR failed on the total — unverifiable, so the
        # conservative call is to quarantine, never to guess.
        r = db.upsert_invoice_by_identity(
            _payload("INV-2026-0573", "2026-06-30", "ERROR"), tmp_path / "b.jpg"
        )
        assert r.action == "quarantined" and r.conflict
        assert db.get(r.row_id)["total"] == 100.0


class TestNoDueDateBucket:
    """None / '' / whitespace-only / 'ERROR' dues are ONE identity.

    Regression for two distinct bugs: str(None) keying on the literal string
    'None' (so re-ingest of "no due date" forked a new row), and the SQL side
    folding '' but not ' ' (so the Python and SQL buckets could diverge)."""

    def test_null_blank_and_error_dues_all_merge_into_one_row(
        self, storage, tmp_path
    ):
        db = storage.sqlite()
        first = db.upsert_invoice_by_identity(
            _payload("INV-2026-0999", None, 42.0), tmp_path / "a.jpg"
        )
        for i, due in enumerate(["", "   ", "ERROR"], start=1):
            r = db.upsert_invoice_by_identity(
                _payload("INV-2026-0999", due, 42.0),
                tmp_path / f"b{i}.jpg",
            )
            assert r.action == "merged"
            assert r.row_id == first.row_id
        # No forks: every re-ingest landed on the single row.
        assert db.get(first.row_id) is not None
        assert all(db.get(r) is None for r in (first.row_id + 1, first.row_id + 2))
        # All four images are sources of that one row.
        n = db._conn.execute(
            "SELECT COUNT(*) AS n FROM invoice_sources WHERE invoice_id=?",
            (first.row_id,),
        ).fetchone()["n"]
        assert n == 3

    def test_real_due_date_is_a_distinct_identity(self, storage, tmp_path):
        db = storage.sqlite()
        a = db.upsert_invoice_by_identity(
            _payload("INV-2026-0999", None, 42.0), tmp_path / "a.jpg"
        )
        b = db.upsert_invoice_by_identity(
            _payload("INV-2026-0999", "2026-07-15", 42.0), tmp_path / "b.jpg"
        )
        assert a.action == "created" and b.action == "created"
        assert b.row_id != a.row_id  # same number, different due = different invoice


class TestUnidentifiedFallback:
    def test_missing_or_error_invoice_number_falls_back_to_path_keyed_upsert(
        self, storage, tmp_path
    ):
        db = storage.sqlite()
        a = db.upsert_invoice_by_identity(
            _payload(None, "2026-06-30", 1.0), tmp_path / "a.jpg"
        )
        b = db.upsert_invoice_by_identity(
            _payload("ERROR", "2026-06-30", 2.0), tmp_path / "b.jpg"
        )

        assert a.action == "unidentified" and b.action == "unidentified"
        # Both rows exist, keyed by their (different) image paths.
        assert db.get(a.row_id)["total"] == 1.0
        assert db.get(b.row_id)["total"] == 2.0
        assert a.row_id != b.row_id

    def test_unidentified_rows_coexist_with_each_other(self, storage, tmp_path):
        # No identity means nothing to dedupe on: coexistence must be allowed
        # (both Python side and the unique index treat them as distinct).
        db = storage.sqlite()
        a = db.upsert_invoice_by_identity(
            _payload(None, "x", 1.0), tmp_path / "a.jpg"
        )
        b = db.upsert_invoice_by_identity(
            _payload("", "x", 2.0), tmp_path / "b.jpg"
        )
        db.enforce_identity_uniqueness()  # must not raise
        assert a.row_id != b.row_id


class TestSourceLinksAndDeletion:
    def test_add_invoice_source_is_idempotent_per_row_and_path(self, storage, tmp_path):
        db = storage.sqlite()
        row_id = db.upsert_invoice_by_identity(
            _payload("INV-2026-0101", "2026-01-31", 5.0), tmp_path / "a.jpg"
        ).row_id
        p1 = tmp_path / "dup1.jpg"
        p2 = tmp_path / "dup2.jpg"

        db.add_invoice_source(row_id, p1, note="first")
        db.add_invoice_source(row_id, p1, note="second — same image re-linked")
        db.add_invoice_source(row_id, p2)

        rows = db._conn.execute(
            "SELECT image_path FROM invoice_sources WHERE invoice_id=? ORDER BY image_path",
            (row_id,),
        ).fetchall()
        assert len(rows) == 2
        assert rows[0]["image_path"].endswith("dup1.jpg")
        assert rows[1]["image_path"].endswith("dup2.jpg")

    def test_delete_invoice_cascades_sources_and_reports_absent_row(
        self, storage, tmp_path
    ):
        db = storage.sqlite()
        row_id = db.upsert_invoice_by_identity(
            _payload("INV-2026-0101", "2026-01-31", 5.0), tmp_path / "a.jpg"
        ).row_id
        db.add_invoice_source(row_id, tmp_path / "dup.jpg", note="link to lose")

        assert db.delete_invoice(row_id) is True
        assert db.get(row_id) is None
        n = db._conn.execute(
            "SELECT COUNT(*) AS n FROM invoice_sources WHERE invoice_id=?", (row_id,)
        ).fetchone()["n"]
        assert n == 0  # the source link went with the row
        assert db.delete_invoice(row_id) is False  # absent id: False, not error


class TestDuplicateDetectionAndIndex:
    def test_duplicate_identities_groups_rows_and_reports_clean_with_empty_list(
        self, storage, tmp_path
    ):
        db = storage.sqlite()
        assert db.duplicate_identities() == []
        # Legacy path-keyed upsert with the SAME identity under two paths —
        # a pre-dedupe invariant violation, exactly the live-store shape.
        a = db.upsert_invoice(
            _payload("DUP-1", "2026-05-05", 10.0), tmp_path / "a.jpg"
        )
        b = db.upsert_invoice(
            _payload("DUP-1", "2026-05-05", 20.0), tmp_path / "b.jpg"
        )

        dups = db.duplicate_identities()
        assert dups == [
            {
                "identity_key": f"DUP-1{_SEP}2026-05-05",
                "row_ids": sorted([a, b]),
            }
        ]
        db.delete_invoice(b)
        assert db.duplicate_identities() == []

    def test_enforce_identity_uniqueness_rejects_dirty_store(self, storage, tmp_path):
        db = storage.sqlite()
        db.upsert_invoice(_payload("DUP-1", "2026-05-05", 10.0), tmp_path / "a.jpg")
        db.upsert_invoice(_payload("DUP-1", "2026-05-05", 20.0), tmp_path / "b.jpg")

        with pytest.raises(sqlite3.IntegrityError):
            db.enforce_identity_uniqueness()

    def test_enforce_identity_uniqueness_accepts_clean_store(self, storage, tmp_path):
        db = storage.sqlite()
        # Distinct identities plus two no-identity cohabitants.
        db.upsert_invoice(_payload("INV-A", "2026-01-31", 1.0), tmp_path / "a.jpg")
        db.upsert_invoice(_payload("INV-A", "2026-02-28", 2.0), tmp_path / "b.jpg")
        db.upsert_invoice(_payload(None, "x", 3.0), tmp_path / "c.jpg")
        db.upsert_invoice(_payload(None, "x", 4.0), tmp_path / "d.jpg")

        db.enforce_identity_uniqueness()  # must not raise
        # Once the index is in, the legacy path-keyed upsert of another
        # same-identity row must fail loudly — not TypeError, not silence.
        with pytest.raises(sqlite3.IntegrityError):
            db.upsert_invoice(_payload("INV-A", "2026-01-31", 9.0), tmp_path / "e.jpg")


class TestIdentityUpsertShape:
    def test_identity_upsert_is_frozen_result(self):
        r = IdentityUpsert(row_id=3, action="merged")
        with pytest.raises(FrozenInstanceError):
            r.row_id = 4  # type: ignore[misc]
        assert r.conflict is None
