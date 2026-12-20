"""Reconciliation tolerances — declared business rules, never model judgement.

A tolerance is a config value the buyer sets; the matcher compares against it
deterministically. The LLM never decides whether a line is within tolerance.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ReconcileConfig:
    """Thresholds for the deterministic three-way match.

    qty_tolerance
        Allowed deviation in BASE UNITS between ordered/received/billed.
        0 = exact match (the default for v1).
    price_tolerance
        Allowed RELATIVE deviation of the billed unit price from the PO unit
        price, as a fraction. ``Decimal("0.005")`` = 0.5%.
    """

    qty_tolerance: int = 0
    price_tolerance: Decimal = Decimal("0.005")


# --- model config (P3) ------------------------------------------------------

# The drafting layer talks to a local OpenAI-compatible endpoint (Strata /
# Ollama), the same pattern as the netops family. Settings resolve at CALL
# time, never at import: tests and the offline suite never depend on the
# endpoint being up.
_DEFAULT_BASE_URL = "http://127.0.0.1:18600/v1"
_DEFAULT_MODEL_ID = "qwen4-35b-a3b-balanced"
# The local strata endpoint wants a bearer token present, not a real secret.
_DEFAULT_API_KEY = "strata"

# Drafting is transcription, not creation. The MISSION fixes temperature at
# 0-0.2; a config that could violate the layer's own trust model is a hole,
# so the clamp lives here, in code.
TEMPERATURE_MIN = 0.0
TEMPERATURE_MAX = 0.2


@dataclass(frozen=True)
class ModelConfig:
    """Endpoint settings for the P3 drafting layer (env-overridable)."""

    base_url: str = _DEFAULT_BASE_URL
    model_id: str = _DEFAULT_MODEL_ID
    api_key: str = _DEFAULT_API_KEY
    temperature: float = 0.1
    timeout_s: float = 60.0


def load_model_config() -> ModelConfig:
    """Resolve model settings from the environment. Raises on garbage numbers:
    a typo'd temperature should fail loudly, not silently drift."""
    return ModelConfig(
        base_url=os.environ.get("ERP_P2P_MODEL_BASE_URL", _DEFAULT_BASE_URL),
        model_id=os.environ.get("ERP_P2P_MODEL_ID", _DEFAULT_MODEL_ID),
        api_key=os.environ.get("ERP_P2P_MODEL_API_KEY", _DEFAULT_API_KEY),
        temperature=_clamped_temperature(
            os.environ.get("ERP_P2P_MODEL_TEMPERATURE")
        ),
        timeout_s=_parse_float("ERP_P2P_MODEL_TIMEOUT_S",
                               os.environ.get("ERP_P2P_MODEL_TIMEOUT_S"), 60.0),
    )


def _clamped_temperature(raw: str | None) -> float:
    value = _parse_float("ERP_P2P_MODEL_TEMPERATURE", raw, 0.1)
    return min(max(value, TEMPERATURE_MIN), TEMPERATURE_MAX)


def _parse_float(name: str, raw: str | None, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
