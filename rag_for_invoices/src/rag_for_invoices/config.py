"""Central configuration — everything resolves from the environment.

Precedence: process env var > project ``.env`` file > default in this module.
Importing this module never touches the network, so it is safe offline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# This file lives in src/rag_for_invoices/<package>/config.py
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent  # the rag_for_invoices/ project root

# Loaded with override=False so a real env var always wins over the file.
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number, got {raw!r}") from exc


def _optional(name: str) -> str | None:
    # Unset AND blank are the same "off" case: load_config must never raise
    # over a missing optional var — that is exactly the fail-soft contract.
    value = os.getenv(name)
    if value is None:
        return None
    return value if value.strip() else None


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean env var. Anything other than a clear negative (0/false/
    off/no, case-insensitive) is treated as true — same spirit as the float
    helper: a typo'd value should make itself felt, not silently disable a
    feature that the operator expected to be on."""
    raw = os.getenv(name)
    if raw is None:
        return default
    if raw.strip().lower() in ("0", "false", "off", "no"):
        return False
    return True


@dataclass(frozen=True)
class Config:
    """Resolved runtime configuration. Frozen: construct once, share freely."""

    # Runtime directories (inbox/outbox live next to the code by design).
    inbox_dir: Path
    outbox_dir: Path
    db_dir: Path

    # Ollama (local, single-tenant).
    ollama_base_url: str
    ollama_chat_url: str  # OpenAI-compatible endpoint for chat/embeddings
    llm_model: str
    ocr_model: str
    embedding_model: str

    # Retrieval contract.
    bm25_confidence_cutoff: float

    # Langfuse. Enabling tracing requires all three of the key vars to be set.
    langfuse_base_url: str | None
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_tracing_environment: str
    langfuse_ab_ratio: float

    # NeMo Guardrails gate on user queries and on OCR text at ingest time.
    # ON by default: this is a security control, so the default position is
    # "check, then answer", and opting out is the explicit act.
    rails_enabled: bool


def load_config() -> Config:
    """Read config from the environment. Call at runtime, not import time,
    so tests can monkeypatch env vars and re-resolve."""
    base_url = _env("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    return Config(
        inbox_dir=PACKAGE_DIR / "inbox",
        outbox_dir=PACKAGE_DIR / "outbox",
        db_dir=PACKAGE_DIR / "db",
        ollama_base_url=base_url,
        ollama_chat_url=f"{base_url}/v1",
        llm_model=_env("LLM_MODEL", "qwen3.8:latest"),
        ocr_model=_env("OCR_MODEL", "glm-ocr:latest"),
        embedding_model=_env("EMBEDDING_MODEL", "qwen3-embedding:0.6b"),
        bm25_confidence_cutoff=_env_float("BM25_CONFIDENCE_CUTOFF", 0.30),
        langfuse_base_url=_optional("LANGFUSE_BASE_URL"),
        langfuse_public_key=_optional("LANGFUSE_PUBLIC_KEY"),
        langfuse_secret_key=_optional("LANGFUSE_SECRET_KEY"),
        langfuse_tracing_environment=_env("LANGFUSE_TRACING_ENVIRONMENT", "development"),
        langfuse_ab_ratio=_env_float("LANGFUSE_AB_RATIO", 0.5),
        rails_enabled=_env_bool("RAILS_ENABLED", True),
    )


def langfuse_enabled(cfg: Config) -> bool:
    """Tracing is fail-soft: it only turns on when all three vars are set.
    Missing keys => hardcoded prompts, no telemetry, never a crash."""
    return all(
        (
            cfg.langfuse_base_url,
            cfg.langfuse_public_key,
            cfg.langfuse_secret_key,
        )
    )
