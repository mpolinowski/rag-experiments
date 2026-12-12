"""P2-6 caps and the daily chat budget.

The contract under test: a cap hit FAILS the run with a named
``BudgetError`` naming the offending env var — it is never truncated —
and the event line (``cap_exceeded`` / ``budget_exceeded``) is written
BEFORE the raise, so the alert script sees it even if a caller swallows
the exception. The daily counter is state on a JSON file whose path is
call-time via ``$RAG_CHAT_BUDGET_STATE`` (redirected to ``tmp_path`` by
conftest's autouse ``chat_budget_state`` fixture).
"""

import json
from dataclasses import replace

import pytest

from rag_for_invoices import budget
from rag_for_invoices.config import load_config


def _cfg(**overrides) -> "object":
    return replace(load_config(), **overrides)


# --- config parsing -----------------------------------------------------------


def test_cap_env_vars_resolve_to_their_defaults(monkeypatch):
    for var in ("MAX_LOOP_STEPS", "MAX_OUTPUT_CHARS", "CHAT_TIME_BUDGET_S",
                "DAILY_CHAT_BUDGET", "GOLD_MAX_ITEMS"):
        monkeypatch.delenv(var, raising=False)
    cfg = load_config()
    assert cfg.max_loop_steps == 20
    assert cfg.max_output_chars == 8000
    assert cfg.chat_time_budget_s == 120.0
    assert cfg.daily_chat_budget == 500
    assert cfg.gold_max_items == 200


def test_cap_env_vars_accept_explicit_values(monkeypatch):
    monkeypatch.setenv("MAX_LOOP_STEPS", "4")
    monkeypatch.setenv("MAX_OUTPUT_CHARS", "1234")
    monkeypatch.setenv("CHAT_TIME_BUDGET_S", "0.5")
    monkeypatch.setenv("DAILY_CHAT_BUDGET", "7")
    monkeypatch.setenv("GOLD_MAX_ITEMS", "0")
    cfg = load_config()
    assert (cfg.max_loop_steps, cfg.max_output_chars, cfg.chat_time_budget_s,
            cfg.daily_chat_budget, cfg.gold_max_items) == (4, 1234, 0.5, 7, 0)


@pytest.mark.parametrize("var", ["MAX_LOOP_STEPS", "MAX_OUTPUT_CHARS",
                                 "DAILY_CHAT_BUDGET", "GOLD_MAX_ITEMS"])
def test_garbage_cap_value_raises_a_runtime_error(monkeypatch, var):
    """A bad MAX_LOOP_STEPS=abc must not silently switch a cost cap off."""
    monkeypatch.setenv(var, "abc")
    with pytest.raises(RuntimeError, match=var):
        load_config()


def test_garbage_time_budget_raises_a_runtime_error(monkeypatch):
    monkeypatch.setenv("CHAT_TIME_BUDGET_S", "soon")
    with pytest.raises(RuntimeError, match="CHAT_TIME_BUDGET_S"):
        load_config()


# --- step cap -----------------------------------------------------------------


def test_check_step_limit_passes_up_to_and_including_the_cap():
    cfg = _cfg(max_loop_steps=3)
    for steps in (1, 2, 3):
        budget.check_step_limit(steps, cfg)  # no raise


def test_check_step_limit_past_the_cap_raises_naming_the_env_var():
    cfg = _cfg(max_loop_steps=3)
    with pytest.raises(budget.BudgetError, match="MAX_LOOP_STEPS.*got 4.*limit 3"):
        budget.check_step_limit(4, cfg)


def test_check_step_limit_zero_is_the_explicit_opt_out():
    budget.check_step_limit(10_000, _cfg(max_loop_steps=0))


# --- output length cap --------------------------------------------------------


def test_check_output_length_passes_at_exactly_the_cap():
    cfg = _cfg(max_output_chars=10)
    budget.check_output_length("x" * 10, cfg)


def test_check_output_length_over_the_cap_raises_naming_the_env_var():
    cfg = _cfg(max_output_chars=10)
    with pytest.raises(budget.BudgetError, match="MAX_OUTPUT_CHARS.*got 11.*limit 10"):
        budget.check_output_length("x" * 11, cfg)


def test_check_output_length_zero_is_the_explicit_opt_out():
    budget.check_output_length("x" * 10_000, _cfg(max_output_chars=0))


# --- chat time cap -------------------------------------------------------------


def test_check_chat_time_passes_within_the_budget(monkeypatch):
    calls = {"monotonic": 0.0}
    monkeypatch.setattr(budget.time, "monotonic", lambda: calls["monotonic"])
    calls["monotonic"] = 0.0
    budget.check_chat_time(start=0.0, cfg=_cfg(chat_time_budget_s=1.0))
    calls["monotonic"] = 0.9
    budget.check_chat_time(start=0.0, cfg=_cfg(chat_time_budget_s=1.0))


def test_check_chat_time_over_the_budget_raises_naming_the_env_var(monkeypatch):
    calls = {"monotonic": 0.0}
    monkeypatch.setattr(budget.time, "monotonic", lambda: calls["monotonic"])
    calls["monotonic"] = 1.5
    with pytest.raises(
        budget.BudgetError, match="CHAT_TIME_BUDGET_S.*got 1.5.*limit 1"
    ):
        budget.check_chat_time(start=0.0, cfg=_cfg(chat_time_budget_s=1.0))


def test_check_chat_time_zero_is_the_explicit_opt_out(monkeypatch):
    calls = {"monotonic": 0.0}
    monkeypatch.setattr(budget.time, "monotonic", lambda: calls["monotonic"])
    calls["monotonic"] = 99_999.0
    budget.check_chat_time(start=0.0, cfg=_cfg(chat_time_budget_s=0.0))


# --- cap events: telemetry before the failure ---------------------------------


def test_cap_hit_writes_a_cap_exceeded_event_before_raising(event_log):
    from rag_for_invoices import observability

    cfg = _cfg(max_loop_steps=3)
    with pytest.raises(budget.BudgetError):
        budget.check_step_limit(4, cfg)
    lines = observability.iter_events(event_log)
    assert [e["kind"] for e in lines] == ["cap_exceeded"]
    assert lines[0]["cap"] == "MAX_LOOP_STEPS"
    assert lines[0]["got"] == 4
    assert lines[0]["limit"] == 3


def test_budget_exhaustion_writes_a_budget_exceeded_event(monkeypatch, tmp_path):
    from rag_for_invoices import observability

    state = tmp_path / "budget.json"
    monkeypatch.setenv("RAG_CHAT_BUDGET_STATE", str(state))
    cfg = _cfg(daily_chat_budget=1)
    budget.reserve_daily_slot(cfg)
    with pytest.raises(budget.BudgetError, match="DAILY_CHAT_BUDGET"):
        budget.reserve_daily_slot(cfg)
    lines = observability.iter_events(observability.default_event_path())
    assert [e["kind"] for e in lines] == ["budget_exceeded"]
    assert lines[0]["cap"] == "DAILY_CHAT_BUDGET"


# --- daily budget state ---------------------------------------------------------


def _today_utc() -> str:
    import time

    return time.strftime("%Y-%m-%d", time.gmtime())


def test_daily_budget_allows_cap_attempts_then_fails(monkeypatch, tmp_path):
    state = tmp_path / "budget.json"
    monkeypatch.setenv("RAG_CHAT_BUDGET_STATE", str(state))
    cfg = _cfg(daily_chat_budget=2)
    budget.reserve_daily_slot(cfg)
    budget.reserve_daily_slot(cfg)
    with pytest.raises(budget.BudgetError, match="DAILY_CHAT_BUDGET"):
        budget.reserve_daily_slot(cfg)
    assert json.loads(state.read_text()) == {"date": _today_utc(), "used": 2}


def test_daily_budget_zero_is_the_explicit_opt_out(tmp_path, monkeypatch):
    state = tmp_path / "budget.json"
    monkeypatch.setenv("RAG_CHAT_BUDGET_STATE", str(state))
    budget.reserve_daily_slot(_cfg(daily_chat_budget=0))
    budget.reserve_daily_slot(_cfg(daily_chat_budget=0))
    assert not state.exists()  # never even touched


def test_daily_budget_resets_on_a_new_utc_day(monkeypatch, tmp_path):
    """The day change IS the reset: a stale date reads as zero — the first
    reservation succeeds against a file that claimed 99999 used, and the cap
    then applies to the FRESH count as usual (one allowed, next trips)."""
    state = tmp_path / "budget.json"
    monkeypatch.setenv("RAG_CHAT_BUDGET_STATE", str(state))
    state.write_text(
        json.dumps({"date": "2020-01-01", "used": 99999}), encoding="utf-8"
    )
    budget.reserve_daily_slot(_cfg(daily_chat_budget=1))  # stale reads as 0
    with pytest.raises(budget.BudgetError, match="DAILY_CHAT_BUDGET"):
        budget.reserve_daily_slot(_cfg(daily_chat_budget=1))


def test_corrupt_state_file_starts_fresh(monkeypatch, caplog):
    """A broken counter must not lock the door — warn, and count from zero."""
    # The autouse chat_budget_state fixture redirects the counter into
    # tmp_path; corrupt THAT file, not some other path that is never read.
    state = budget.daily_budget_state_path()
    state.write_text("{not json", encoding="utf-8")
    with caplog.at_level("WARNING"):
        budget.reserve_daily_slot(_cfg(daily_chat_budget=2))
        budget.reserve_daily_slot(_cfg(daily_chat_budget=2))
    with pytest.raises(budget.BudgetError, match="DAILY_CHAT_BUDGET"):
        budget.reserve_daily_slot(_cfg(daily_chat_budget=2))
    assert any("starting fresh" in r.message for r in caplog.records)


def test_daily_budget_write_failure_warns_and_keeps_serving(monkeypatch, tmp_path, caplog):
    """A budget that cannot persist must not kill the answer path: it
    warns loudly (operators see it in stderr) and fails open — the
    counter reads back as zero, so the trip simply does not fire today."""
    state = tmp_path / "budget.json"
    state.write_text(json.dumps({"date": _today_utc(), "used": 0}), encoding="utf-8")
    monkeypatch.setenv("RAG_CHAT_BUDGET_STATE", str(state))

    def _exploding_replace(*args, **kwargs):
        raise OSError("disk full (test)")

    monkeypatch.setattr(budget.os, "replace", _exploding_replace)

    with caplog.at_level("WARNING"):
        budget.reserve_daily_slot(_cfg(daily_chat_budget=1))
        budget.reserve_daily_slot(_cfg(daily_chat_budget=1))
    assert [r for r in caplog.records if "could not be persisted" in r.message]
