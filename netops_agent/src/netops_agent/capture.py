"""Capture layer: offset-polling log source, injectable for tests.

A persistent ``docker logs -f`` dies on container restart and misses
everything during the gap. The PoC instead polls ``docker logs --since``
with a persisted wall-clock token and a 1s overlap, deduping re-read
lines by hash. If the container is gone or logs fail, the cycle is
skipped with a warning — the watcher keeps running, monitoring resumes
when the container returns (wall-clock fallback: the token never
rewinds, so a gap means lost lines, not duplicated ones).

Tests inject a FakeLogSource; nothing here imports docker at module
load, so the whole pipeline is testable without Docker.
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from typing import Protocol


class LogSource(Protocol):
    """Reads new log lines since a token; returns (lines, new_token)."""

    def lines_since(self, token: float) -> tuple[list[str], float]: ...


@dataclass
class DockerLogsSource:
    """Polls ``docker logs --since <ts>`` for one container."""

    container: str
    overlap_s: float = 1.0

    def lines_since(self, token: float) -> tuple[list[str], float]:
        since = max(0.0, token - self.overlap_s)
        proc = subprocess.run(
            ["docker", "logs", "--since", f"{since:.3f}", self.container],
            capture_output=True,
            text=True,
            timeout=15,
        )
        # docker logs writes the container's stream to stdout; access log
        # lines land there. stderr carries docker's own bookkeeping.
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        return lines, time.time()


class FakeLogSource:
    """Replays a fixed list of lines; hands out a monotonic token per call.

    ``batches`` is a list of line-lists, one per poll cycle. Exhausted
    batches yield nothing (the watcher then idles, as it would against
    a quiet nginx).
    """

    def __init__(self, batches: list[list[str]]) -> None:
        self.batches = list(batches)
        self.calls = 0

    def lines_since(self, token: float) -> tuple[list[str], float]:
        self.calls += 1
        batch = self.batches.pop(0) if self.batches else []
        return batch, token + 1.0