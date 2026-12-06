#!/usr/bin/env python3
"""Synthetic fixtures for the P4.5 quality-drop (PSI) drill.

Three time-blobs of samples, relative to a pinned `now` (2026-12-06T12:00Z):

  Blob A  healthy   40 samples, 23-30 days before now
  Blob B  healthy   40 samples,  9-16 days before now
  Blob C  degraded  60 samples,  0.5-6 days before now

Run A (--now = now - 8d):  current window = Blob B, baseline = Blob A
                           -> healthy vs healthy -> stable, exit 0.
Run B (--now = now):       current window = Blob C, baseline = A + B
                           -> healthy vs degraded -> drift, exit 1.

Both sides stay above the default --min-samples of 30 in both runs.
Deterministic: fixed seed, no network, no Ollama.
"""
import json
import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
rng = random.Random(465)
# Timestamps newer than this are the degraded era (Blob C: 0.5-6 days old).
degraded_cut = (NOW - timedelta(days=6)).isoformat()


def ts(days_ago_lo: float, days_ago_hi: float) -> str:
    """ISO-8601 UTC timestamp uniformly between two 'days before NOW' bounds."""
    days = rng.uniform(days_ago_lo, days_ago_hi)
    return (NOW - timedelta(days=days)).isoformat()


def blob(days_lo: float, days_hi: float, n: int, score_lo: float, score_hi: float):
    out = []
    for _ in range(n):
        out.append((ts(days_lo, days_hi), round(rng.uniform(score_lo, score_hi), 4)))
    return out


# (created_at, score) for the attempts db — healthy eras score high,
# the degraded era scores low (the simulated extraction-quality drop).
attempts = (
    blob(23.0, 30.0, 40, 0.88, 0.92)   # Blob A
    + blob(9.0, 16.0, 40, 0.88, 0.92)  # Blob B
    + blob(0.5, 6.0, 60, 0.35, 0.45)   # Blob C (degraded)
)

# (ts, top1_confidence) for the events spine — same eras, same shape:
# healthy eras retrieve with high top-1 confidence, the degraded era with low.
def conf(created: str) -> float:
    # healthy eras (old) retrieve with high top-1 confidence; the degraded
    # era (new) with low.
    return rng.uniform(0.65, 0.75) if created < degraded_cut else rng.uniform(0.20, 0.30)


events = [(created, round(conf(created), 4)) for created, _ in attempts]

db_path = HERE / "attempts_drill.sqlite"
db_path.unlink(missing_ok=True)
con = sqlite3.connect(db_path)
con.execute(
    """CREATE TABLE preprocessing_attempts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        image_key TEXT NOT NULL,
        cycle INTEGER NOT NULL,
        attempt INTEGER NOT NULL,
        config TEXT NOT NULL,
        score REAL NOT NULL,
        metrics TEXT NOT NULL,
        outcome TEXT NOT NULL,
        payload TEXT,
        html TEXT,
        enhanced_image BLOB,
        best INTEGER NOT NULL DEFAULT 0,
        best_processed_path TEXT,
        created_at TEXT NOT NULL,
        UNIQUE (image_key, cycle, attempt)
    )"""
)
con.executemany(
    "INSERT INTO preprocessing_attempts "
    "(image_key, cycle, attempt, config, score, metrics, outcome, created_at) "
    "VALUES (?, 1, ?, '{}', ?, '{}', 'SUCCESS', ?)",
    [(f"drill/synth-{i:02d}.jpg", i, score, created) for i, (created, score) in enumerate(attempts)],
)
con.commit()
con.close()

events_path = HERE / "events_drill.jsonl"
with events_path.open("w", encoding="utf-8") as f:
    for created, confidence in events:
        f.write(json.dumps({
            "ts": created,
            "kind": "retrieval_confidence",
            "source": "bm25",
            "top1_confidence": confidence,
            "hit_count": 7,
        }) + "\n")

# A clean 24h window (no fallback-family events) for the fallback-alert
# drill's pass path — recent timestamps relative to the real clock.
real_now = datetime.now(timezone.utc)
clean_path = HERE / "events_clean.jsonl"
with clean_path.open("w", encoding="utf-8") as f:
    for hours_ago in (1.0, 3.0, 6.0, 12.0):
        f.write(json.dumps({
            "ts": (real_now - timedelta(hours=hours_ago)).isoformat(),
            "kind": "retrieval_confidence",
            "source": "vector_search",
            "top1_confidence": 0.71,
            "hit_count": 7,
        }) + "\n")

print(f"attempts: {db_path} ({len(attempts)} rows)")
print(f"events:   {events_path} ({len(events)} lines)")
print(f"clean:    {clean_path} (no fallback-family events)")
print(f"now pin:  {NOW.isoformat()}")
print(f"run A now: {(NOW - timedelta(days=8)).isoformat()}")
