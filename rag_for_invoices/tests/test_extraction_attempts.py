"""Attempt history lifecycle — the retry loop's memory (P1).

The store is where a cycle lives: attempts are recorded in order, the
finalize step names the winner, and the whole history must survive across
processes. Everything here drives the real SQLite file through the
``store`` fixture (a fresh DB per test).
"""

import pytest

from rag_for_invoices.ingestion.preprocessing.attempt_store import AttemptStore

# Absolute, nonexistent on purpose: the store treats the key as data, never
# as a file handle. Absolute paths keep resolve() deterministic.
IMAGE_KEY = "/data/inbox/invoice1.jpg"


def _config(**overrides) -> dict:
    base = {"clahe_clip": 2.0, "clahe_tile": 8, "sharpen_strength": 0.0}
    base.update(overrides)
    return base


def test_attempts_new_store_has_no_cycle(store: AttemptStore):
    assert store.latest_cycle(IMAGE_KEY) is None
    assert store.cycle_is_closed(IMAGE_KEY) is False
    assert store.cycle_history(IMAGE_KEY) == {}


def test_attempts_next_attempt_requires_an_open_cycle(store: AttemptStore):
    with pytest.raises(RuntimeError, match="no extraction cycle"):
        store.next_attempt(IMAGE_KEY)


def test_attempts_next_attempt_tracks_recorded_attempts(store: AttemptStore):
    store.record_attempt(IMAGE_KEY, 1, 1, _config(), 0.3, {}, "RETRYABLE", b"img")

    assert store.next_attempt(IMAGE_KEY) == (1, 2)
    store.record_attempt(IMAGE_KEY, 1, 2, _config(clahe_clip=3.0), 0.4667, {}, "RETRYABLE", b"img")

    assert store.next_attempt(IMAGE_KEY) == (1, 3)


def test_attempts_record_roundtrip_preserves_payload_metrics_and_html(store: AttemptStore):
    """Non-ASCII payloads must come back byte-faithful — invoices are often
    CJK, and ensure_ascii would corrupt what the agent reads back."""
    payload = {
        "invoice_number": "請求書-2026-0042",
        "bill_from": {"name": "株式会社"},
        "line_items": [{"description": "開発費用", "quantity": 1, "unit_price": 1200.0, "amount": 1200.0}],
        "total": 1200.0,
    }
    metrics = {"payload_ok": True, "missing_fields": [], "line_count": 1, "sum_mismatches_total": False}
    html = "<table><tr><th>説明</th><td>開発費用</td></table>"

    store.record_attempt(
        IMAGE_KEY, 1, 1, _config(), 0.9, metrics, "SUCCESS", b"bytes",
        payload=payload, html=html,
    )

    (row,) = store.attempts_in_cycle(IMAGE_KEY, 1)
    assert row["payload"] is not None
    import json
    assert json.loads(row["payload"]) == payload
    assert json.loads(row["metrics"]) == metrics
    assert row["html"] == html
    assert row["outcome"] == "SUCCESS"
    assert float(row["score"]) == 0.9


def test_attempts_enhanced_image_bytes_roundtrip(store: AttemptStore):
    raw = b"\x89PNG\r\n\x1a\nfakes-enhanced-bytes"
    store.record_attempt(IMAGE_KEY, 1, 1, _config(), 1.0, {}, "SUCCESS", raw)
    store.record_attempt(IMAGE_KEY, 1, 2, _config(), 0.0, {}, "ERROR", None)

    assert store.enhanced_bytes(IMAGE_KEY, 1, 1) == raw
    # A hard-failure attempt stored no enhanced image at all.
    assert store.enhanced_bytes(IMAGE_KEY, 1, 2) is None
    assert store.enhanced_bytes(IMAGE_KEY, 9, 9) is None


def test_attempts_upsert_same_slot_replaces_in_place(store: AttemptStore):
    """Re-recording a taken slot overwrites it — it must not create a second
    row for the same (image, cycle, attempt)."""
    first_id = store.record_attempt(IMAGE_KEY, 1, 1, _config(), 0.3, {}, "RETRYABLE", b"a")
    second_id = store.record_attempt(IMAGE_KEY, 1, 1, _config(clahe_clip=4.0), 0.7, {}, "SUCCESS", b"b")

    assert first_id == second_id
    rows = store.attempts_in_cycle(IMAGE_KEY, 1)
    assert len(rows) == 1
    assert float(rows[0]["score"]) == 0.7
    assert rows[0]["outcome"] == "SUCCESS"
    assert bytes(rows[0]["enhanced_image"]) == b"b"
    import json
    assert json.loads(rows[0]["config"])["clahe_clip"] == 4.0


def test_attempts_finalize_best_ids_the_winner_and_closes_cycle(store: AttemptStore):
    id_a = store.record_attempt(IMAGE_KEY, 1, 1, _config(), 0.3, {}, "RETRYABLE", b"a")
    id_b = store.record_attempt(IMAGE_KEY, 1, 2, _config(clahe_clip=3.0), 0.9, {}, "SUCCESS", b"b")

    store.finalize_best(IMAGE_KEY, 1, id_b, "/data/inbox/invoice1_processed.jpg")

    assert store.cycle_is_closed(IMAGE_KEY) is True
    rows = {r["id"]: r for r in store.attempts_in_cycle(IMAGE_KEY, 1)}
    assert int(rows[id_b]["best"]) == 1
    assert rows[id_b]["best_processed_path"] == "/data/inbox/invoice1_processed.jpg"
    assert int(rows[id_a]["best"]) == 0
    assert rows[id_a]["best_processed_path"] is None


def test_attempts_finalize_best_is_idempotent_and_moves_flag(store: AttemptStore):
    """Re-finalizing just moves the winner flag — no stale double-winner."""
    id_a = store.record_attempt(IMAGE_KEY, 1, 1, _config(), 0.9, {}, "SUCCESS", b"a")
    id_b = store.record_attempt(IMAGE_KEY, 1, 2, _config(clahe_clip=3.0), 0.8, {}, "RETRYABLE", b"b")

    store.finalize_best(IMAGE_KEY, 1, id_a, "path-a.jpg")
    store.finalize_best(IMAGE_KEY, 1, id_b, "path-b.jpg")

    rows = {r["id"]: r for r in store.attempts_in_cycle(IMAGE_KEY, 1)}
    winners = [r for r in rows.values() if int(r["best"]) == 1]
    assert len(winners) == 1
    assert winners[0]["best_processed_path"] == "path-b.jpg"


def test_attempts_finalized_cycle_refuses_further_attempts(store: AttemptStore):
    """A closed cycle can't grow — the next attempt must come from a fresh
    extract (its own cycle), never a sneak into the old one."""
    id_a = store.record_attempt(IMAGE_KEY, 1, 1, _config(), 0.3, {}, "RETRYABLE", b"a")
    store.finalize_best(IMAGE_KEY, 1, id_a, "x.jpg")

    with pytest.raises(RuntimeError, match="already finalized"):
        store.next_attempt(IMAGE_KEY)


def test_attempts_best_score_before_scopes_to_earlier_cycles(store: AttemptStore):
    """Powers the best-preservation guard: only *kept* winners of strictly
    earlier cycles count, and the best one of them wins."""
    store.record_attempt(IMAGE_KEY, 1, 1, _config(), 0.4, {}, "SUCCESS", b"a")
    store.finalize_best(IMAGE_KEY, 1,
                        store.attempts_in_cycle(IMAGE_KEY, 1)[0]["id"], "a.jpg")
    store.record_attempt(IMAGE_KEY, 2, 1, _config(), 0.9, {}, "SUCCESS", b"b")
    store.record_attempt(IMAGE_KEY, 2, 2, _config(), 0.6, {}, "RETRYABLE", b"c")
    store.finalize_best(IMAGE_KEY, 2,
                        store.attempts_in_cycle(IMAGE_KEY, 2)[0]["id"], "b.jpg")
    # A cycle with no finalized winner holds no "best" at all — even at a
    # higher score, it stays out of the floor.
    store.record_attempt(IMAGE_KEY, 3, 1, _config(), 0.99, {}, "RETRYABLE", b"d")

    assert store.best_score_before(IMAGE_KEY, 1) is None
    assert store.best_score_before(IMAGE_KEY, 2) == 0.4
    assert store.best_score_before(IMAGE_KEY, 3) == 0.9
    # A later cycle finalizing a *lower* kept score never lowers the floor.
    store.record_attempt(IMAGE_KEY, 4, 1, _config(), 0.5, {}, "SUCCESS", b"e")
    store.finalize_best(IMAGE_KEY, 4,
                        store.attempts_in_cycle(IMAGE_KEY, 4)[0]["id"], "e.jpg")
    assert store.best_score_before(IMAGE_KEY, 5) == 0.9


def test_attempts_cycle_history_reports_attempts_and_winner(store: AttemptStore):
    id_a = store.record_attempt(IMAGE_KEY, 1, 1, _config(), 0.3,
                               {"line_count": 2}, "RETRYABLE", b"aaaa")
    id_b = store.record_attempt(IMAGE_KEY, 1, 2, _config(clahe_tile=12), 0.9,
                               {"line_count": 8}, "SUCCESS", b"bbbbbbbb")
    store.finalize_best(IMAGE_KEY, 1, id_b, "/data/inbox/invoice1_processed.jpg")

    history = store.cycle_history(IMAGE_KEY)

    assert history["cycle"] == 1
    assert [a["attempt"] for a in history["attempts"]] == [1, 2]
    assert history["best_attempt_id"] == id_b
    assert history["best_processed_path"] == "/data/inbox/invoice1_processed.jpg"
    assert history["original_image_path"] == IMAGE_KEY
    # BLOB length, not the blob — the agent-facing report stays light.
    assert [a["enhanced_image_bytes"] for a in history["attempts"]] == [4, 8]
    loser, winner = history["attempts"]
    assert loser["payload"] is None
    assert loser["outcome"] == "RETRYABLE"
    assert winner["best"] is True


def test_attempts_image_key_is_stored_resolved(tmp_path, monkeypatch):
    """The same image keyed by different relative spellings must land in the
    same cycle — or the agent's retry loop splits its own history."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "inv.jpg").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)

    store = AttemptStore(tmp_path / "attempts.sqlite")
    try:
        store.record_attempt("data/inv.jpg", 1, 1, _config(), 0.5, {}, "RETRYABLE", None)

        assert store.latest_cycle("data/inv.jpg") == 1
        assert store.latest_cycle("./data/inv.jpg") == 1  # same key, different spelling
        row = store.attempts_in_cycle("data/inv.jpg", 1)[0]
        assert str(row["image_key"]) == str((tmp_path / "data" / "inv.jpg").resolve())
    finally:
        store.close()


def test_attempts_per_image_isolation(store: AttemptStore):
    """One image's cycle must never leak into another image's history."""
    other = "/data/inbox/invoice2.jpg"
    store.record_attempt(IMAGE_KEY, 1, 1, _config(), 0.3, {}, "RETRYABLE", b"a")

    assert store.latest_cycle(other) is None
    assert store.attempts_in_cycle(other, 1) == []
    assert store.cycle_history(other) == {}
