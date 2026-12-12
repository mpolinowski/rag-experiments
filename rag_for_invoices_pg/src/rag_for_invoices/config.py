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


def _env_int_opt(name: str, default: int | None) -> int | None:
    """Optional integer knob: unset/blank keeps ``default``; a present but
    garbage value makes itself felt (a bad ``MAX_LOOP_STEPS=abc`` must not
    silently switch a cost cap off). ``0`` is a legal value, meaning "no
    cap" — that is the explicit opt-out."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float_opt(name: str, default: float | None) -> float | None:
    """Optional float knob, same contract as :func:`_env_int_opt`."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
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

    # Postgres backend selector (POSTGRES_DSN): set → ground truth + BM25 +
    # vector chunks live in Postgres (pg_textsearch + pgvector); unset/blank →
    # the historical SQLite + in-memory BM25 + Chroma path, byte-identical.
    postgres_dsn: str | None

    # Dimension of the embedding model's vectors. Only the Postgres vector
    # column needs it up front; SQLite/Chroma tolerate any width. Default 1024
    # matches qwen3-embedding:0.6b; DSN-gated tests pin it to 16 (FakeEmbeddings).
    embedding_dim: int

    # Langfuse. Enabling tracing requires all three of the key vars to be set.
    langfuse_base_url: str | None
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_tracing_environment: str
    langfuse_ab_ratio: float
    # P4.4: operator gate for ``run_prompt_test`` (A/B experiments). Default
    # OFF: an unattended system never burns shared Ollama on experiment
    # traffic — running one is an explicit operator act. A refusal is a
    # refusal, not a run verdict: zero runs and no AB_LOG entry.
    ab_test_operator: bool     # AB_TEST_OPERATOR

    # NeMo Guardrails gate on user queries and on OCR text at ingest time.
    # ON by default: this is a security control, so the default position is
    # "check, then answer", and opting out is the explicit act.
    rails_enabled: bool

    # P2-6 per-question caps. A chat run that hits one is FAILED with a
    # named BudgetError — it is never truncated — so the defaults stay
    # generous enough for a healthy scripted answer. ``0`` on a cap is the
    # explicit opt-out (e.g. MAX_LOOP_STEPS=0 = unbounded loop).
    max_loop_steps: int        # MAX_LOOP_STEPS: agent rounds (LLM steps) per question
    max_output_chars: int      # MAX_OUTPUT_CHARS: final answer length, chars
    chat_time_budget_s: float  # CHAT_TIME_BUDGET_S: wall-clock seconds per question
    daily_chat_budget: int     # DAILY_CHAT_BUDGET: chat() attempts per UTC day

    # P2-6 A/B hard stop (MISSION spec: max_items, default 200): gold rows
    # beyond it are not run at all — run_prompt_test and the skill A/B alike.
    gold_max_items: int        # GOLD_MAX_ITEMS: gold rows per arm per A/B run

    # --- Phase 3: service boundary ---------------------------------------

    # NeMo judge caps (P3.5): the judge burns shared single-tenant Ollama and
    # must not eat the whole CHAT_TIME_BUDGET_S on one stalled call. Engine-side
    # knobs (NeMo "parameters", reserved from the request body) — see
    # guardrails._rails_config. ``1`` attempt is deliberate: a retry of a dead
    # Ollama just doubles the outage time.
    rails_timeout_s: float     # RAILS_TIMEOUT_S: total seconds for one judge call
    rails_max_attempts: int    # RAILS_MAX_ATTEMPTS: attempts per judge call (0 = NeMo default)

    # chat model transport (make_model → ChatOpenAI request_timeout/max_retries):
    # a dead Ollama must fail the seam with a clean error, never hang forever.
    ollama_timeout_s: float    # OLLAMA_TIMEOUT_S: HTTP timeout per chat/embedding request
    ollama_max_retries: int    # OLLAMA_MAX_RETRIES: retries per request (0 = none)

    # working memory (P3.3): per-session turn history in the in-process store.
    session_ttl_s: float       # SESSION_TTL_S: idle seconds before a session is dropped
    session_window_turns: int  # SESSION_WINDOW_TURNS: turns kept per session (0 = keep all)

    # service boundary (P3.4): auth + per-caller rate limit for POST /chat.
    chat_api_token: str | None      # CHAT_API_TOKEN: bearer token; unset = auth off (dev only)
    chat_rate_limit_per_min: int    # CHAT_RATE_LIMIT_PER_MIN: chat calls per caller per 60 s (0 = off)

    # streaming (P3.2): True = buffer the whole answer, run the output gate,
    # then replay tokens (veto costs zero delivered text); False = incremental
    # tokens with a ``veto`` event stopping the stream.
    chat_stream_buffered: bool     # CHAT_STREAM_BUFFERED

    # retention (P4.2): horizon for the prune job — attempts rows older than
    # today minus this many days are pruned, and outbox day-dirs older than
    # the cutoff move to outbox/archive/. 0 = pruning explicitly disabled.
    retention_days: int            # RETENTION_DAYS (default 90)

    # grounding (P5): the deterministic answer verifier. OFF by default
    # (the gate is opt-in until its evidence lands — MISSION P5 §6):
    # grounded=True answers pass; a failed verdict re-prompts once with the
    # named failing claim(s), then abstains with a fixed refusal.
    grounding_enabled: bool        # GROUNDING_ENABLED (default false)
    # GROUNDING_MAX_RETRIES: how many times a failed answer is re-prompted
    # before abstaining (0 = abstain on the first failure).
    grounding_max_retries: int     # GROUNDING_MAX_RETRIES (default 1)
    # GROUNDING_AMOUNT_TOLERANCE: absolute-difference override for amount
    # matching; None = the shared quality._within_tolerance rounding rule.
    grounding_amount_tolerance: float | None  # GROUNDING_AMOUNT_TOLERANCE (default unset)


def load_config() -> Config:
    """Read config from the environment. Call at runtime, not import time,
    so tests can monkeypatch env vars and re-resolve."""
    base_url = _env("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    # DATA_DIR (P4.1): the base dir for the three runtime stores. Unset (or
    # blank) → the historical in-package layout, so an existing install keeps
    # working untouched; set → inbox/outbox/db all live under it. A single
    # knob instead of three: the stores are one unit and shouldn't split.
    data_dir_raw = _optional("DATA_DIR")
    data_dir = Path(data_dir_raw).expanduser() if data_dir_raw else PACKAGE_DIR
    return Config(
        inbox_dir=data_dir / "inbox",
        outbox_dir=data_dir / "outbox",
        db_dir=data_dir / "db",
        ollama_base_url=base_url,
        ollama_chat_url=f"{base_url}/v1",
        llm_model=_env("LLM_MODEL", "qwen4:latest"),
        ocr_model=_env("OCR_MODEL", "glm-ocr:latest"),
        embedding_model=_env("EMBEDDING_MODEL", "qwen3-embedding:0.6b"),
        bm25_confidence_cutoff=_env_float("BM25_CONFIDENCE_CUTOFF", 0.30),
        postgres_dsn=_optional("POSTGRES_DSN"),
        embedding_dim=_env_int_opt("EMBEDDING_DIM", 1024),
        langfuse_base_url=_optional("LANGFUSE_BASE_URL"),
        langfuse_public_key=_optional("LANGFUSE_PUBLIC_KEY"),
        langfuse_secret_key=_optional("LANGFUSE_SECRET_KEY"),
        langfuse_tracing_environment=_env("LANGFUSE_TRACING_ENVIRONMENT", "development"),
        # P4.4: production default 0 — the A/B gate is an explicit operator
        # act, not a background probability. Rollback of a promotion is
        # setting this back to 0 (RUNBOOK.md).
        langfuse_ab_ratio=_env_float("LANGFUSE_AB_RATIO", 0.0),
        ab_test_operator=_env_bool("AB_TEST_OPERATOR", False),
        rails_enabled=_env_bool("RAILS_ENABLED", True),
        # P2-6 caps: fail the run, never truncate. 0 = explicit opt-out.
        max_loop_steps=_env_int_opt("MAX_LOOP_STEPS", 20),
        max_output_chars=_env_int_opt("MAX_OUTPUT_CHARS", 8000),
        chat_time_budget_s=_env_float_opt("CHAT_TIME_BUDGET_S", 120.0),
        daily_chat_budget=_env_int_opt("DAILY_CHAT_BUDGET", 500),
        gold_max_items=_env_int_opt("GOLD_MAX_ITEMS", 200),
        # Phase 3.
        rails_timeout_s=_env_float_opt("RAILS_TIMEOUT_S", 30.0),
        rails_max_attempts=_env_int_opt("RAILS_MAX_ATTEMPTS", 1),
        ollama_timeout_s=_env_float_opt("OLLAMA_TIMEOUT_S", 60.0),
        ollama_max_retries=_env_int_opt("OLLAMA_MAX_RETRIES", 0),
        session_ttl_s=_env_float_opt("SESSION_TTL_S", 1800.0),
        session_window_turns=_env_int_opt("SESSION_WINDOW_TURNS", 10),
        chat_api_token=_optional("CHAT_API_TOKEN"),
        chat_rate_limit_per_min=_env_int_opt("CHAT_RATE_LIMIT_PER_MIN", 30),
        chat_stream_buffered=_env_bool("CHAT_STREAM_BUFFERED", False),
        retention_days=_env_int_opt("RETENTION_DAYS", 90),
        # Phase 5.
        grounding_enabled=_env_bool("GROUNDING_ENABLED", False),
        grounding_max_retries=_env_int_opt("GROUNDING_MAX_RETRIES", 1),
        grounding_amount_tolerance=_env_float_opt("GROUNDING_AMOUNT_TOLERANCE", None),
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
