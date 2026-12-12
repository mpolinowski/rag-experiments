"""Attempt budget + preprocessing-knob validation (P1).

``PreprocessConfig`` is the retry search space: three knobs, bounded,
value-based. Bad values must die at the boundary so the engine never sees
garbage, and the diff API must refuse silent no-op retries.
"""

from __future__ import annotations

import dataclasses

import pytest

from rag_for_invoices.ingestion.preprocessing.config import (
    DEFAULTS,
    FIELD_RANGES,
    MAX_ATTEMPTS,
    PreprocessConfig,
)


def test_extraction_budget_allows_four_attempts_per_cycle():
    # Attempt 1 is the extract call itself; attempts 2..4 are retries with knob diffs.
    assert MAX_ATTEMPTS == 4


def test_extraction_default_config_is_pure_defaults():
    cfg = PreprocessConfig()
    assert cfg.is_default
    assert set(DEFAULTS) == set(FIELD_RANGES)
    for name in FIELD_RANGES:
        assert getattr(cfg, name) == DEFAULTS[name]


def test_extraction_range_bounds_are_inclusive():
    lo, hi = FIELD_RANGES["clahe_clip"]
    assert PreprocessConfig(clahe_clip=lo).clahe_clip == lo
    assert PreprocessConfig(clahe_clip=hi).clahe_clip == hi


def test_extraction_out_of_range_knob_rejected_at_the_boundary():
    with pytest.raises(ValueError, match="clahe_clip"):
        PreprocessConfig(clahe_clip=FIELD_RANGES["clahe_clip"][0] - 0.5)

    with pytest.raises(ValueError, match="clahe_tile"):
        PreprocessConfig(clahe_tile=FIELD_RANGES["clahe_tile"][1] + 1)


def test_extraction_non_integer_tile_rejected():
    with pytest.raises(ValueError, match="integer grid"):
        PreprocessConfig(clahe_tile=8.5)


def test_extraction_unknown_knob_rejected_in_diff_apis():
    with pytest.raises(ValueError, match="bogus"):
        PreprocessConfig.from_dict({"bogus": 1})

    with pytest.raises(ValueError, match="bogus"):
        PreprocessConfig().with_overrides({"bogus": 1})


def test_extraction_from_dict_builds_defaults_plus_changes():
    cfg = PreprocessConfig.from_dict({"clahe_clip": 3.0})
    assert cfg.clahe_clip == 3.0
    assert cfg.clahe_tile == DEFAULTS["clahe_tile"]
    assert cfg.sharpen_strength == DEFAULTS["sharpen_strength"]
    assert not cfg.is_default


def test_extraction_from_dict_empty_is_pure_defaults():
    assert PreprocessConfig.from_dict({}) == PreprocessConfig()


def test_extraction_with_overrides_changes_only_listed_knobs():
    base = PreprocessConfig(clahe_clip=3.0)
    changed = base.with_overrides({"sharpen_strength": 0.4})
    assert changed.clahe_clip == 3.0  # kept
    assert changed.sharpen_strength == 0.4  # changed
    assert changed.clahe_tile == base.clahe_tile  # kept
    assert not changed.is_default


def test_extraction_with_overrides_rejects_an_empty_diff():
    # A retry that changes nothing is a no-op — the API names it instead of
    # letting the agent hide it.
    with pytest.raises(ValueError, match="at least one knob"):
        PreprocessConfig().with_overrides({})


def test_extraction_config_roundtrips_through_asdict():
    # The attempt history stores `dataclasses.asdict(cfg)`; restoring from the
    # same dict must be lossless.
    cfg = PreprocessConfig(clahe_clip=3.5, clahe_tile=12, sharpen_strength=0.5)
    assert PreprocessConfig.from_dict(dataclasses.asdict(cfg)) == cfg
