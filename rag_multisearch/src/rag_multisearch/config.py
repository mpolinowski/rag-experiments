"""Central configuration — process env > project ``.env`` > defaults here.

Mirrors rag_for_invoices' config precedence so the two projects behave the
same way under a debugger. Importing this module never touches the network.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# This file lives in src/rag_multisearch/config.py
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent  # the rag_multisearch/ project root

load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc


PG_HOST = _env("PG_HOST", "localhost")
PG_PORT = _env_int("PG_PORT", 5433)  # 5432 belongs to the Langfuse Postgres
PG_USER = _env("PG_USER", "multisearch")
PG_PASSWORD = _env("PG_PASSWORD", "multisearch")
PG_DB = _env("PG_DB", "multisearch")

OLLAMA_URL = _env("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = _env("EMBED_MODEL", "qwen3-embedding:0.6b")
# Must match the vector(N) in sql/01_schema.sql. qwen3-embedding:0.6b = 1024.
EMBED_DIM = _env_int("EMBED_DIM", 1024)

UI_HOST = _env("UI_HOST", "0.0.0.0")
UI_PORT = _env_int("UI_PORT", 8400)

# Where ingestion reads invoice rows from, by default.
SOURCE_SQLITE = Path(
    _env(
        "SOURCE_SQLITE",
        str(PROJECT_ROOT.parent / "rag_for_invoices" / "src" / "rag_for_invoices" / "db" / "invoices.sqlite"),
    )
)


def database_url() -> str:
    """A full DATABASE_URL wins over the discrete PG_* knobs."""
    explicit = os.getenv("DATABASE_URL")
    if explicit:
        return explicit
    return f"postgresql://{PG_USER}:{PG_PASSWORD}@{PG_HOST}:{PG_PORT}/{PG_DB}"