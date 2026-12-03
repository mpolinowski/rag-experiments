"""Single-writer contract (Phase 3 §4) — offline.

Two ingest runs over the same inbox must serialize, never interleave.
The mutex is `flock(2)` on the inbox DIRECTORY itself, so it works
across processes (the production case) and is provable with threads in
this suite — the kernel contemplates the lock per open file, so two
fds in one process contend exactly like two processes would. No Ollama:
the batch seam is stubbed.
"""

import threading
import time
import types

import pytest

from rag_for_invoices import main as main_module
from rag_for_invoices import server


# --- the lock itself -------------------------------------------------------------


def test_lock_raises_timeout_while_another_fd_holds_it(tmp_path):
    holder_acquired = threading.Event()
    release = threading.Event()

    def hold():
        with main_module._inbox_lock(tmp_path):
            holder_acquired.set()
            release.wait(timeout=10)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert holder_acquired.wait(timeout=5), "holder never acquired"

    with pytest.raises(TimeoutError, match="writer lock"):
        with main_module._inbox_lock(tmp_path, timeout_s=0.3):
            pass

    release.set()  # let the holder exit so the test process stays clean
    holder.join(timeout=5)


def test_second_writer_waits_then_proceeds_after_release(tmp_path):
    """The serialization itself: writer #2 blocks while #1 is running,
    then proceeds once the lock is free — not dropped, not interleaved."""
    second_outcome = []
    second_done = threading.Event()

    def second():
        with main_module._inbox_lock(tmp_path, timeout_s=5.0):
            second_outcome.append("acquired")
        second_done.set()

    contender = threading.Thread(target=second, daemon=True)
    with main_module._inbox_lock(tmp_path):
        time.sleep(0.05)
        contender.start()
        time.sleep(0.3)  # first still holds → second must still be blocked
        assert second_outcome == [], (
            "second writer must not proceed while the first holds the lock"
        )
        time.sleep(0.5)  # the `with` body ends here → first releases
    assert second_done.wait(timeout=5), (
        "second writer must acquire the lock once the first releases"
    )
    assert second_outcome == ["acquired"]
    contender.join(timeout=5)


def test_missing_inbox_dir_is_tolerated(tmp_path):
    """A missing inbox is `process_inbox`'s error to report (exit 1),
    not the lock's: it yields unlocked instead of raising."""
    with main_module._inbox_lock(tmp_path / "no-such-inbox"):
        pass


def test_lock_releases_cleanly_so_the_same_fd_owner_can_rerun(tmp_path):
    with main_module._inbox_lock(tmp_path):
        pass
    # a normal rerun is never its own deadlock:
    with main_module._inbox_lock(tmp_path):
        pass


# --- `process-inbox` CLI path ------------------------------------------------------


def test_process_inbox_exits_1_when_the_lock_is_still_held(
    tmp_path, monkeypatch, capsys
):
    """The CLI must NOT start a second writer: it reports to stderr and
    returns 1 — and the batch stub must never run. (The production
    timeout is 300 s; we shrink the *default* for the test so the CLI
    path fails fast instead of polling for five minutes.)"""
    calls = []
    monkeypatch.setattr(
        server, "process_inbox", lambda: calls.append(True) or {"results": [], "errors": []}
    )
    monkeypatch.setattr(
        "rag_for_invoices.config.load_config",
        lambda: types.SimpleNamespace(inbox_dir=tmp_path),
    )

    real_lock = main_module._inbox_lock

    def fast_default_lock(inbox_dir, timeout_s=0.3, poll_s=0.05):
        return real_lock(inbox_dir, timeout_s=timeout_s, poll_s=poll_s)

    monkeypatch.setattr(main_module, "_inbox_lock", fast_default_lock)

    holder_acquired = threading.Event()
    release = threading.Event()

    def hold():
        with main_module._inbox_lock(tmp_path):
            holder_acquired.set()
            release.wait(timeout=20)  # plenty longer than the shrunken default

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert holder_acquired.wait(timeout=5)

    rc = main_module._process_inbox(as_json=False)
    release.set()
    holder.join(timeout=5)

    out = capsys.readouterr()
    assert rc == 1, "a contended inbox must not be processed a second time"
    assert "writer lock" in out.err, "the reason goes to stderr, stdout stays clean"
    assert calls == [], "the ingestion body must not have run"


def test_process_inbox_acquires_the_lock_and_reports_success(
    tmp_path, monkeypatch, capsys
):
    """Uncontended: the lock is acquired around the batch, released on
    exit, and the report hits stdout with exit 0 (AGENTS.md contract)."""
    monkeypatch.setattr(
        server, "process_inbox", lambda: {"results": [], "errors": []}
    )
    monkeypatch.setattr(
        "rag_for_invoices.config.load_config",
        lambda: types.SimpleNamespace(inbox_dir=tmp_path),
    )

    rc = main_module._process_inbox(as_json=False)

    out = capsys.readouterr()
    assert rc == 0
    assert "processed 0 image(s)" in out.out
    # and the lock is actually free again for the next run:
    with main_module._inbox_lock(tmp_path):
        pass
