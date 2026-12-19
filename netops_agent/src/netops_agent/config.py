"""Environment-driven configuration for the netops PoC.

Everything is env-overridable; the defaults target this machine (docker
nginx on :8080, the local strata model endpoint) so the PoC runs with
zero setup. The model defaults to the SAME endpoint and model the
supervising assistant runs on — same hardware, same brain.

Resolve config at call time (``load_config()``), never at import: tests
monkeypatch env vars and expect the new values to take effect.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value if value else default


def _env_float(name: str, default: float) -> float:
    raw = _env(name, "")
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = _env(name, "")
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    """One frozen snapshot of the PoC's settings."""

    # --- evidence store -------------------------------------------------
    db_path: Path = DATA_DIR / "netops.db"

    # --- capture (watcher) ----------------------------------------------
    container: str = "netops-nginx"
    poll_interval_s: float = 2.0
    # seconds of log overlap on each poll; deduped by line hash
    overlap_s: float = 1.0
    offset_file: Path = DATA_DIR / "watcher.offset"

    # --- rule windows / thresholds (defaults; see rules.py) -------------
    coalesce_window_s: float = 300.0
    max_dispatch_retries: int = 2

    # --- agent dispatch ---------------------------------------------------
    agent_timeout_s: float = 180.0

    # --- model: same endpoint + model as the supervising assistant -------
    model_id: str = "qwen4-35b-a3b-balanced"
    model_base_url: str = "http://127.0.0.1:18600/v1"
    model_api_key: str = "strata"  # local endpoint does not check it
    model_temperature: float = 0.1
    model_timeout_s: float = 120.0
    model_max_retries: int = 1
    # reasoning models burn tokens before emitting content; keep headroom
    model_max_tokens: int = 8192


def load_config() -> Config:
    """Read the current environment into a Config snapshot."""
    db_raw = _env("NETOPS_DB_PATH", "")
    db_path = Path(db_raw) if db_raw else DATA_DIR / "netops.db"
    offset_raw = _env("NETOPS_OFFSET_FILE", "")
    offset_file = Path(offset_raw) if offset_raw else DATA_DIR / "watcher.offset"
    return Config(
        db_path=db_path,
        container=_env("NETOPS_CONTAINER", "netops-nginx"),
        poll_interval_s=_env_float("NETOPS_POLL_INTERVAL_S", 2.0),
        offset_file=offset_file,
        coalesce_window_s=_env_float("NETOPS_COALESCE_WINDOW_S", 300.0),
        max_dispatch_retries=_env_int("NETOPS_MAX_DISPATCH_RETRIES", 2),
        agent_timeout_s=_env_float("NETOPS_AGENT_TIMEOUT_S", 180.0),
        model_id=_env("NETOPS_MODEL_ID", "qwen4-35b-a3b-balanced"),
        model_base_url=_env("NETOPS_MODEL_BASE_URL", "http://127.0.0.1:18600/v1"),
        model_api_key=_env("NETOPS_MODEL_API_KEY", "strata"),
        model_temperature=_env_float("NETOPS_MODEL_TEMPERATURE", 0.1),
        model_timeout_s=_env_float("NETOPS_MODEL_TIMEOUT_S", 120.0),
        model_max_retries=_env_int("NETOPS_MODEL_MAX_RETRIES", 1),
        model_max_tokens=_env_int("NETOPS_MODEL_MAX_TOKENS", 8192),
    )