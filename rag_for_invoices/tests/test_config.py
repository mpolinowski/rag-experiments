"""Config contract for the P2-6 cap knobs.

These are the dials `budget.py` reads at every check, and the contract is the
same as `RAG_OCR_MAX_RETRIES`: unset -> generous default, a present value is
honoured, a garbage value FAILS at config time naming the variable (a cap that
silent-misparses behind an unattended gold A/B is exactly the bad failure
mode), and `0` is the explicit opt-out — a value, never an accident.
"""

import pytest

from rag_for_invoices import config

_CAP_VARS = (
    "MAX_LOOP_STEPS",
    "MAX_OUTPUT_CHARS",
    "CHAT_TIME_BUDGET_S",
    "DAILY_CHAT_BUDGET",
    "GOLD_MAX_ITEMS",
)


def _unset_caps(monkeypatch) -> None:
    for var in _CAP_VARS:
        monkeypatch.delenv(var, raising=False)


def test_cap_defaults_when_unset(monkeypatch):
    _unset_caps(monkeypatch)
    cfg = config.load_config()
    assert cfg.max_loop_steps == 20
    assert cfg.max_output_chars == 8000
    assert cfg.chat_time_budget_s == 120.0
    assert cfg.daily_chat_budget == 500
    assert cfg.gold_max_items == 200


def test_cap_process_env_honoured(monkeypatch):
    """Process env beats .env beats default — the precedence the whole
    config module promises, exercised on the new knobs."""
    _unset_caps(monkeypatch)
    monkeypatch.setenv("MAX_LOOP_STEPS", "7")
    monkeypatch.setenv("MAX_OUTPUT_CHARS", "1234")
    monkeypatch.setenv("CHAT_TIME_BUDGET_S", "5.5")
    monkeypatch.setenv("DAILY_CHAT_BUDGET", "42")
    monkeypatch.setenv("GOLD_MAX_ITEMS", "0")
    cfg = config.load_config()
    assert cfg.max_loop_steps == 7
    assert cfg.max_output_chars == 1234
    assert cfg.chat_time_budget_s == 5.5
    assert cfg.daily_chat_budget == 42
    assert cfg.gold_max_items == 0


def test_zero_is_a_value(monkeypatch):
    """`0` means 'opted out' for the per-question caps and must resolve to
    0, not to the default or to None — `budget._fail` relies on falsy-0 to
    switch the check off, and there is no third state."""
    _unset_caps(monkeypatch)
    monkeypatch.setenv("MAX_LOOP_STEPS", "0")
    monkeypatch.setenv("GOLD_MAX_ITEMS", "0")
    cfg = config.load_config()
    assert cfg.max_loop_steps == 0
    assert cfg.gold_max_items == 0


@pytest.mark.parametrize("var", _CAP_VARS)
def test_garbage_cap_fails_naming_the_variable(monkeypatch, var):
    """A misparsing cap must be LOUD at config time: the error names the
    variable and its bad value, so the operator's terminal tells them which
    knob to fix — never a silently-disabled guard."""
    _unset_caps(monkeypatch)
    monkeypatch.setenv(var, "lots")
    with pytest.raises(RuntimeError, match=var):
        config.load_config()


def test_blank_cap_keeps_default(monkeypatch):
    """Blank is unset for these knobs (same contract as the optional-string
    helpers): a stray empty line in .env must not zero the cap out."""
    _unset_caps(monkeypatch)
    monkeypatch.setenv("MAX_LOOP_STEPS", "   ")
    cfg = config.load_config()
    assert cfg.max_loop_steps == 20
