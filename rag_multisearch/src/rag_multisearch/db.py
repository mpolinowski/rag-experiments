"""Connection pool + per-connection setup.

The configure callback mirrors the demo's: vector type registration, English
text search config, and a statement timeout so a pathological query can't pin
the single-tenant Postgres forever.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector

from . import config

_pool: ConnectionPool | None = None


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)
    conn.execute("SET default_text_search_config = 'english'")
    conn.execute("SET statement_timeout = '20s'")


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            config.database_url(),
            min_size=1,
            max_size=4,
            open=True,
            configure=_configure,
            kwargs={"autocommit": True, "row_factory": dict_row},
        )
    return _pool


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    with get_pool().connection() as conn:
        yield conn