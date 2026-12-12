"""P2-5: the psi_check and fallback_alert scripts over deterministically seeded data.

Both scripts are pure readers over the same artifacts the loop and tools
write (the attempts sqlite, the event JSONL spine). These tests seed those
artifacts directly — no Ollama, no Langfuse — and drive the scripts through
their public module API and ``main()``.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fallback_alert as fal  # noqa: E402
import psi_check as psi  # noqa: E402

from rag_for_invoices.ingestion.preprocessing.attempt_store import AttemptStore  # noqa: E402
from rag_for_invoices.observability import iter_events  # noqa: E402

# A fixed "today" so the windows never move under the tests.
NOW = datetime(2026, 12, 3, tzinfo=timezone.utc)
# Current window (last 7 days from NOW): Nov 26 .. Dec 3.
BASELINE_TS = "2026-11-01T00:00:00+00:00"  # inside the 30-day baseline window
CURRENT_TS = "2026-11-28T00:00:00+00:00"  # inside the 7-day current window
OLD_TS = "2026-09-01T00:00:00+00:00"  # outside both windows
MIN = 10  # --min-samples for the CLI tests

# -- psi pure math ---------------------------------------------------------------


class TestPsiMath:
    def test_histogram_proportions_sum_to_one(self):
        # 10 samples in 4 distinct bins: proportions 3/10, 1/10, 5/10, 1/10.
        values = [0.05] * 3 + [0.75] + [0.5] * 5 + [0.2]

        hist = psi.histogram(values)

        assert len(hist) == psi.NUM_BINS
        assert hist[0] == pytest.approx(0.3)
        assert hist[5] == pytest.approx(0.5)
        assert hist[7] == pytest.approx(0.1)
        assert sum(hist) == pytest.approx(1.0)

    def test_values_outside_the_unit_interval_clamp_into_bins(self):
        assert psi.histogram([-0.3])[0] == 1.0  # below zero -> first bin
        assert psi.histogram([1.0])[-1] == 1.0  # exactly 1.0 -> last bin
        assert psi.histogram([1.7])[-1] == 1.0  # above one clamped, not a crash

    def test_identical_distributions_score_zero(self):
        hist = psi.histogram([0.3, 0.6, 0.45])

        assert psi.psi(hist, hist) == 0.0

    def test_disjoint_mass_scores_strong_drift(self):
        base = [1.0] + [0.0] * (psi.NUM_BINS - 1)
        cur = [0.0] + [1.0] + [0.0] * (psi.NUM_BINS - 2)

        score = psi.psi(base, cur)

        assert math.isfinite(score)
        assert score >= 0.25  # far past the classic fail threshold

    def test_bins_with_no_current_mass_contribute_exactly_zero(self):
        base = [0.5, 0.5] + [0.0] * 8
        cur = [0.5, 0.0] + [0.5] + [0.0] * 7

        # bin 1 lost all its mass: 0 * log(0/eps) = 0, exactly.
        expected = 0.5 * math.log(0.5 / psi.EPS)
        assert psi.psi(base, cur) == pytest.approx(expected)

    def test_bin_count_mismatch_is_rejected(self):
        with pytest.raises(ValueError):
            psi.psi([1.0, 0.0], [1.0])


class TestAssess:
    def test_insufficient_samples_is_no_verdict_not_failure(self):
        base_hist = psi.histogram([0.5] * 20)

        for name, base_n, cur in (
            ("no current", 20, []),
            ("no baseline", 5, [0.5] * 30),
        ):
            result = psi.assess_distribution(
                "d", base_hist, base_n, cur, min_samples=MIN, warn=0.1, fail=0.25
            )
            assert result["verdict"] == "no_verdict", name
            assert result["psi"] is None
            assert result["reason"]

    def test_zero_variance_baseline_identical_current_is_stable(self):
        base_hist = [1.0] + [0.0] * (psi.NUM_BINS - 1)  # all mass one bin

        result = psi.assess_distribution(
            "d", base_hist, 40, [0.02] * 12, min_samples=MIN, warn=0.1, fail=0.25
        )

        assert result["verdict"] == "stable"
        assert result["psi"] == 0.0

    def test_zero_variance_baseline_shifted_current_is_drift(self):
        base_hist = [1.0] + [0.0] * (psi.NUM_BINS - 1)

        result = psi.assess_distribution(
            "d", base_hist, 40, [0.77] * 12, min_samples=MIN, warn=0.1, fail=0.25
        )

        assert result["verdict"] == "drift"
        assert result["psi"] >= 0.25

    def test_no_usable_baseline_is_no_verdict(self):
        result = psi.assess_distribution("d", None, 0, [0.5] * 20, 10, 0.1, 0.25)

        assert result["verdict"] == "no_verdict"
        assert "no baseline" in result["reason"]


# -- readers and windows ---------------------------------------------------------


def seed_attempts(path: Path, pairs: list[tuple[float, datetime]]) -> Path:
    """Attempts rows with caller-controlled timestamps (schema via the store)."""
    store = AttemptStore(db_path=path)
    for i, (score, stamp) in enumerate(pairs, start=1):
        key = f"img{i}"
        store.record_attempt(key, 1, 1, {}, score, {}, "kept", None)
        # AttemptStore stores keys as resolved absolute paths — UPDATE must
        # target the stored form, or the stamp update silently matches nothing.
        store._conn.execute(
            "UPDATE preprocessing_attempts SET created_at = ? WHERE image_key = ?",
            (stamp.isoformat(), str(Path(key).resolve())),
        )
    store._conn.commit()
    store.close()
    return path


def write_events(path: Path, events: list[dict]) -> Path:
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return path


def retrieval_event(ts: str, confidence: float) -> dict:
    return {
        "ts": ts,
        "seq": 1,
        "kind": "retrieval_confidence",
        "source": "bm25",
        "top1_confidence": confidence,
        "hit_count": 1,
    }


class TestReaders:
    def test_extraction_samples_reads_attempt_rows(self, tmp_path):
        pairs = [
            (0.9, datetime.fromisoformat(CURRENT_TS)),
            (0.4, datetime.fromisoformat(BASELINE_TS)),
            (0.7, datetime.fromisoformat(BASELINE_TS)),
        ]
        path = seed_attempts(tmp_path / "attempts.sqlite", pairs)

        scores, stamps = psi.extraction_samples(path)

        assert len(scores) == 3 and len(stamps) == 3
        assert sorted(scores) == [0.4, 0.7, 0.9]
        assert sorted(stamps) == sorted(p for _, p in pairs)

    def test_extraction_samples_missing_db_is_empty_state(self, tmp_path):
        assert psi.extraction_samples(tmp_path / "nope.sqlite") == ([], [])

    def test_confidence_samples_keeps_only_valid_confidence_lines(self, tmp_path):
        good = [retrieval_event(CURRENT_TS, 0.6), retrieval_event(BASELINE_TS, 0.7)]
        write_events(
            tmp_path / "events.jsonl",
            [
                *good,
                {"ts": "not-a-date", "seq": 2, "kind": "retrieval_confidence",
                 "source": "bm25", "top1_confidence": 0.5, "hit_count": 1},
                {"ts": CURRENT_TS, "seq": 3, "kind": "prompt_fallback", "name": "x"},
                {"ts": CURRENT_TS, "seq": 4, "kind": "retrieval_confidence",
                 "source": "bm25", "top1_confidence": None, "hit_count": 1},
            ],
        )

        scores, stamps = psi.confidence_samples(list(iter_events(tmp_path / "events.jsonl")))

        assert scores == [0.6, 0.7]
        assert len(stamps) == 2

    def test_window_inclusive_and_exclusive_boundaries(self):
        stamps = [
            datetime(2026, 11, 25, tzinfo=timezone.utc),  # before start
            datetime(2026, 11, 26, tzinfo=timezone.utc),  # exactly start
            datetime(2026, 12, 1, tzinfo=timezone.utc),   # inside
            datetime(2026, 12, 3, tzinfo=timezone.utc),   # exactly end
        ]
        values = [1.0, 2.0, 3.0, 4.0]
        start = datetime(2026, 11, 26, tzinfo=timezone.utc)
        end = datetime(2026, 12, 3, tzinfo=timezone.utc)

        assert psi.window(values, stamps, start, end) == [2.0, 3.0, 4.0]
        assert psi.window(values, stamps, start, end, inclusive_end=False) == [2.0, 3.0]


# -- pins ------------------------------------------------------------------------


def sample_series(n: int, value: float, stamp: datetime) -> tuple[list[float], list[datetime]]:
    return [value] * n, [stamp] * n


class TestPins:
    def test_write_then_read_roundtrip(self, tmp_path):
        path = tmp_path / "pin.json"
        extraction = sample_series(3, 0.9, datetime.fromisoformat(BASELINE_TS))
        retrieval = sample_series(2, 0.5, datetime.fromisoformat(CURRENT_TS))

        psi.write_pin(path, NOW, 30, extraction, retrieval)

        payload = psi.read_pin(path)
        assert payload["extraction_score"]["n"] == 3
        assert payload["retrieval_top1_confidence"]["n"] == 2
        assert sum(payload["retrieval_top1_confidence"]["proportions"]) == pytest.approx(1.0)

    def test_read_pin_accepts_zero_n_null_proportions(self, tmp_path):
        entry = {"n": 0, "proportions": None}
        path = tmp_path / "pin.json"
        path.write_text(
            json.dumps({"bins": psi.NUM_BINS, "pinned_at": NOW.isoformat(),
                        psi.DISTRIBUTION_EXTRACT: entry, psi.DISTRIBUTION_RETRIEVAL: dict(entry)}),
            encoding="utf-8",
        )

        payload = psi.read_pin(path)

        assert payload[psi.DISTRIBUTION_EXTRACT]["proportions"] is None

    @pytest.mark.parametrize(
        "text",
        [
            "[1, 2, 3]",  # not an object at all
            json.dumps({"bins": 5}),  # wrong bin count
            json.dumps({"bins": psi.NUM_BINS, psi.DISTRIBUTION_EXTRACT: 42}),  # entry not an object
            json.dumps({"bins": psi.NUM_BINS,
                        psi.DISTRIBUTION_EXTRACT: {"n": 3, "proportions": None}}),  # n>0, no mass
            json.dumps({"bins": psi.NUM_BINS,
                        psi.DISTRIBUTION_EXTRACT: {"n": -1, "proportions": None}}),  # negative n
            json.dumps({"bins": psi.NUM_BINS,
                        psi.DISTRIBUTION_EXTRACT: {"n": 10, "proportions": [0.5] * psi.NUM_BINS}}),
            # proportions must sum to 1
            "{broken json",
        ],
    )
    def test_read_pin_rejects_malformed_pins(self, tmp_path, text):
        path = tmp_path / "pin.json"
        path.write_text(text, encoding="utf-8")

        with pytest.raises(ValueError):
            psi.read_pin(path)


# -- psi_check CLI -----------------------------------------------------------------


@pytest.fixture
def psi_env(tmp_path, monkeypatch):
    """Hermetic package dirs: the default pin lives under tmp, never the repo."""
    monkeypatch.setattr(psi, "DEFAULT_PIN_PATH", tmp_path / "psirepo" / "psi_baseline.json")
    return tmp_path


def seed_both(tmp_path):
    """Matching baseline + current populations on BOTH distributions -> stable."""
    base = datetime.fromisoformat(BASELINE_TS)
    cur = datetime.fromisoformat(CURRENT_TS)
    db = seed_attempts(
        tmp_path / "attempts.sqlite",
        [(0.9, base)] * 12 + [(0.9, cur)] * 12,
    )
    events_path = write_events(
        tmp_path / "events.jsonl",
        [retrieval_event(BASELINE_TS, 0.6)] * 12 + [retrieval_event(CURRENT_TS, 0.6)] * 12,
    )
    return db, events_path


PSI_COMMON = ["--min-samples", str(MIN), "--now", NOW.isoformat()]


class TestPsiCli:
    def test_stable_check_exits_zero(self, psi_env, capsys):
        db, events = seed_both(psi_env)

        rc = psi.main(["--db", str(db), "--events", str(events), *PSI_COMMON])

        out = capsys.readouterr().out
        assert rc == 0
        assert "baseline=sliding window" in out
        # the two distribution verdicts, both stable (don't count 'stable'
        # in the summary line too)
        verdicts = [
            line.split(":", 1)[1].strip().split()[0]
            for line in out.splitlines()
            if "n_baseline=" in line
        ]
        assert verdicts == ["stable", "stable"]
        assert "DRIFT" not in out

    def test_drift_on_one_distribution_fails_loudly(self, psi_env, capsys):
        db = seed_attempts(
            psi_env / "attempts.sqlite",
            [(0.9, datetime.fromisoformat(BASELINE_TS))] * 12
            + [(0.9, datetime.fromisoformat(CURRENT_TS))] * 12,
        )
        log = write_events(
            psi_env / "events.jsonl",
            [retrieval_event(BASELINE_TS, 0.6)] * 12
            + [retrieval_event(CURRENT_TS, 0.97)] * 12,  # shifted population
        )

        rc = psi.main(["--db", str(db), "--events", str(log), *PSI_COMMON])

        cap = capsys.readouterr()
        assert rc == 1
        assert "DRIFT" in cap.err
        assert psi.DISTRIBUTION_RETRIEVAL in cap.err
        assert "extraction_score" in cap.out and "stable" in cap.out  # the other side still reports
        assert "PSI CHECK FAILED" in cap.err

    def test_insufficient_data_is_surfaced_not_failed(self, psi_env, capsys):
        log = write_events(
            psi_env / "events.jsonl",
            [retrieval_event(BASELINE_TS, 0.6)] * 3 + [retrieval_event(OLD_TS, 0.6)] * 50,
        )
        db = seed_attempts(psi_env / "attempts.sqlite", [])

        rc = psi.main(["--db", str(db), "--events", str(log), *PSI_COMMON])

        out = capsys.readouterr().out
        assert rc == 0
        assert out.count("no_verdict") == 2
        assert "insufficient samples" in out

    def test_pin_is_written_then_reused_by_later_runs(self, psi_env, capsys):
        base = datetime.fromisoformat(BASELINE_TS)
        cur = datetime.fromisoformat(CURRENT_TS)
        db = seed_attempts(psi_env / "attempts.sqlite", [(0.9, base)] * 12 + [(0.9, cur)] * 12)
        # The pin freezes half the retrieval traffic at 0.6 and half at 0.8.
        old_log = write_events(
            psi_env / "events_old.jsonl",
            [retrieval_event(BASELINE_TS, 0.6)] * 12 + [retrieval_event(BASELINE_TS, 0.8)] * 12,
        )

        rc = psi.main(["--pin", "--db", str(db), "--events", str(old_log), *PSI_COMMON])

        assert rc == 0
        assert "pinned baseline" in capsys.readouterr().out
        assert psi.DEFAULT_PIN_PATH.exists()

        # Later run: the pin (not the sliding window) is the baseline. The
        # current window skews toward 0.8 (3 of 12 still at 0.6) — a 'watch'
        # shift, still below the fail threshold. Extraction is unchanged,
        # so only retrieval may read 'watch'.
        new_log = write_events(
            psi_env / "events_new.jsonl",
            [retrieval_event(CURRENT_TS, 0.6)] * 3 + [retrieval_event(CURRENT_TS, 0.8)] * 9,
        )
        rc = psi.main(["--db", str(db), "--events", str(new_log), *PSI_COMMON])

        out = capsys.readouterr().out
        assert rc == 0
        assert "default pin" in out
        assert "watch" in out

    def test_sliding_flag_bypasses_an_existing_pin(self, psi_env, capsys):
        db, events = seed_both(psi_env)
        psi.main(["--pin", "--db", str(db), "--events", str(events), *PSI_COMMON])
        capsys.readouterr()

        rc = psi.main(["--sliding", "--db", str(db), "--events", str(events), *PSI_COMMON])

        assert rc == 0
        assert "baseline=sliding window" in capsys.readouterr().out

    def test_malformed_explicit_pin_is_a_usage_error_not_a_guess(self, psi_env, capsys):
        bad = psi_env / "bad_pin.json"
        bad.write_text("{not json", encoding="utf-8")
        db, events = seed_both(psi_env)

        rc = psi.main(["--baseline", str(bad), "--db", str(db), "--events", str(events), *PSI_COMMON])

        err = capsys.readouterr().err
        assert rc == 2
        assert "usage error" in err
        assert "bad_pin.json" in err

    def test_bad_timestamps_and_flags_are_usage_errors(self, psi_env):
        for bad_args in (
            ["--now", "not-a-timestamp"],
            ["--baseline-days", "0"],
            ["--current-days", "0"],
            ["--min-samples", "0"],
            ["--warn", "0.2", "--fail", "0.1"],
        ):
            rc = psi.main(bad_args + ["--db", "x", "--events", "y"])
            assert rc == 2, bad_args


# -- fallback_alert ----------------------------------------------------------------


def fb(ts: str, kind: str, **fields) -> dict:
    return {"ts": ts, "seq": 1, "kind": kind, **fields}


# The alert scripts are deterministic when "now" is pinned; the tests pin it
# into the seeded events' day (CURRENT_TS + 12h) rather than trusting wall
# clock, so a suite run at any later date still exercises the same window.
FALLBACK_NOW = "2026-11-28T12:00:00+00:00"
FALLBACK_COMMON = ["--min-count", "2", "--now", FALLBACK_NOW]


class TestFallbackAlert:
    def test_healthy_log_exits_zero(self, tmp_path, capsys):
        log = write_events(
            tmp_path / "events.jsonl", [fb(CURRENT_TS, "prompt_fallback", name="x")] * 2
        )

        rc = fal.main(["--events", str(log), *FALLBACK_COMMON])

        out = capsys.readouterr().out
        assert rc == 0
        assert "ok: 2 fallback event(s)" in out
        assert "clean" in out

    def test_threshold_reached_fails_loudly(self, tmp_path, capsys):
        log = write_events(
            tmp_path / "events.jsonl",
            [fb(CURRENT_TS, "rails_error", name="r")] * 3,
        )

        rc = fal.main(["--events", str(log), *FALLBACK_COMMON])

        cap = capsys.readouterr()
        assert rc == 1
        assert "FALLBACK ALERT: 3 non-silent fallback event(s) in the last 24h" in cap.err
        assert "rails_error: 3" in cap.err  # per-kind breakdown, on the failure line's side

    def test_caps_and_confidence_samples_are_excluded_by_default(self, tmp_path, capsys):
        log = write_events(
            tmp_path / "events.jsonl",
            [fb(CURRENT_TS, "cap_reached", cap="x")] * 5
            + [retrieval_event(CURRENT_TS, 0.9)] * 5
            + [fb(CURRENT_TS, "prompt_fallback")] * 1,
        )

        assert fal.main(["--events", str(log), *FALLBACK_COMMON]) == 0  # 1 < 2
        assert "ok: 1 fallback event(s)" in capsys.readouterr().out

        rc = fal.main(["--events", str(log), "--all", "--now", FALLBACK_NOW])
        assert rc == 1
        cap = capsys.readouterr()
        assert "11 non-silent fallback event(s)" in cap.err  # every kind counted with --all
        assert "cap_reached: 5" in cap.err
        assert "retrieval_confidence: 5" in cap.err

    def test_kinds_flag_selects_a_subfamily(self, tmp_path, capsys):
        log = write_events(
            tmp_path / "events.jsonl",
            [fb(CURRENT_TS, "cap_reached")] * 3 + [fb(CURRENT_TS, "prompt_fallback")],
        )

        assert fal.main(["--events", str(log), "--kinds", "cap_reached",
                         "--now", FALLBACK_NOW]) == 1
        assert fal.main(["--events", str(log), "--kinds", "rails_error",
                         "--now", FALLBACK_NOW]) == 0

    def test_window_hours_excludes_old_events(self, tmp_path, capsys):
        recent = "2026-12-02T23:00:00+00:00"  # 1h before NOW: inside 24h
        stale = "2026-12-01T00:00:00+00:00"   # >27h before NOW: outside 24h
        log = write_events(
            tmp_path / "events.jsonl",
            [fb(recent, "prompt_fallback")] * 3 + [fb(stale, "prompt_fallback")] * 3,
        )

        rc = fal.main(
            ["--events", str(log), "--now", NOW.isoformat(), "--window-hours", "24"]
        )

        assert rc == 1
        cap = capsys.readouterr()
        assert "3 non-silent fallback event(s)" in cap.err
        assert "prompt_fallback: 3" in cap.err

    def test_bad_timestamps_are_surfaced_not_counted(self, tmp_path, capsys):
        log = write_events(
            tmp_path / "events.jsonl",
            [fb(CURRENT_TS, "prompt_fallback")] * 2
            + [{"ts": "garbage", "seq": 3, "kind": "prompt_fallback"}],
        )

        # 2 valid lines < min-count 2? no — equal, so min-count 3 to stay clean:
        # the point is the bad line is surfaced and NOT counted.
        assert fal.main(
            ["--events", str(log), "--min-count", "3", "--now", FALLBACK_NOW]
        ) == 0
        cap = capsys.readouterr()
        assert "ok: 2 fallback event(s)" in cap.out
        assert "skipped 1 event line(s) with unparseable timestamps" in cap.err

    def test_missing_log_is_the_zero_events_state(self, tmp_path, capsys):
        rc = fal.main(["--events", str(tmp_path / "nope.jsonl")])

        assert rc == 0
        assert "ok: 0 fallback event(s)" in capsys.readouterr().out
