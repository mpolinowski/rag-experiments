"""Parse nginx JSON access-log lines into structured events.

The capture seam is ``log_format json`` in nginx.conf (see
docker/nginx.conf) — NOT keyword greps on raw stdout. Every parsed
request becomes an evidence row; unparseable lines are counted and
stored as parse errors, never fatal (fail closed on the line, open on
the pipeline).

``$time_iso8601`` carries a numeric offset, which
``datetime.fromisoformat`` handles directly on Python 3.11+.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class ParsedEvent:
    """One successfully parsed request, ready for the store."""

    ts: float
    ip: str
    method: str
    path: str
    status: int | None
    bytes_sent: int | None
    user_agent: str
    raw_line: str


class ParseError(ValueError):
    """A log line that is not a valid event — counted, never raised to the caller."""


def _to_epoch(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ParseError(f"unparseable timestamp: {value!r}") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    raise ParseError(f"bad timestamp type: {type(value).__name__}")


def parse_line(line: str) -> ParsedEvent:
    """Parse one nginx JSON log line.

    Raises ParseError on anything malformed — the watcher turns that
    into a parse_error row, the pipeline keeps running.
    """
    line = line.strip()
    if not line:
        raise ParseError("empty line")
    try:
        data = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ParseError(f"not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ParseError("JSON is not an object")

    ip = data.get("remote_addr") or data.get("ip")
    if not ip or not isinstance(ip, str):
        raise ParseError("missing remote_addr")

    ts = _to_epoch(data.get("time") or data.get("ts"))

    status = data.get("status")
    if status is not None:
        try:
            status = int(status)
        except (TypeError, ValueError):
            status = None

    bytes_sent = data.get("bytes")
    if bytes_sent is not None:
        try:
            bytes_sent = int(bytes_sent)
        except (TypeError, ValueError):
            bytes_sent = None

    return ParsedEvent(
        ts=ts,
        ip=ip,
        method=str(data.get("method") or data.get("request_method") or ""),
        path=str(data.get("path") or data.get("request_uri") or ""),
        status=status,
        bytes_sent=bytes_sent,
        user_agent=str(data.get("user_agent") or data.get("ua") or ""),
        raw_line=line,
    )