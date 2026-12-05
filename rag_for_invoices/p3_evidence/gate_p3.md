# Gate P3 evidence — 2026-12-05

Baseline: **554 tests, all green** (`uv run pytest`, 155 s). 4 new tests added
for this gate (550 → 554).

Gate P3 (MISSION.md L145), clause by clause:

| # | Clause | Evidence |
|---|--------|----------|
| 1 | 20 concurrent streaming sessions, ≥5 turns each, p95 turn latency within SLO, zero wedge/corruption | **NEW** `test_app.py::test_twenty_concurrent_streaming_sessions_five_turns_no_wedge_slo_met` — 20 real threads, one client each, same app instance, 5 turns/session, barrier-synchronized start. Asserts: 100/100 turns HTTP 200 with exactly one `done` and no `veto`; per-request 15 s timeout turns a hung socket into a test failure; p95 turn latency < `CHAT_TIME_BUDGET_S` (the SLO cap, set to 30 s in the test); per-session turn order intact; turn-0 raw, later turns carry the fenced fold; turn 3's fold still contains turn 0 (history survived the storm). |
| 2 | Follow-up ("and its due date?") answered from session history | `test_app.py::test_second_turn_folds_first_turn_into_input_fenced_as_untrusted` (fold present, fenced, current question appended last) + NEW hammer test asserts the same under 20-way concurrency; `test_vetoed_turn_is_not_recorded_into_the_session` pins that a failed turn can't poison the fold. |
| 3 | Kill Ollama mid-stream → clean veto/error SSE, stream closes, state resumable, no partial rows, no hung socket | `test_app.py::test_mid_stream_exception_becomes_one_model_error_veto_and_closes` (token(s) delivered + exactly one fixed-text veto, no `done`, exception detail never crosses the wire), `test_stream_without_terminal_event_still_closes_with_one_veto` (no hung socket). **NEW** `test_mid_stream_failure_leaves_the_session_resumable` — same session_id answers normally on turn 2, and the failed turn left no memory. "No partial rows": a failed turn is never `record_turn`-ed (app.py L375-384), so no session row and nothing reaches the stores (chat reads only). |
| 4 | Idle session after TTL no longer responds, memory released (proven, not assumed) | `test_app.py::test_ttl_expired_session_stops_remembering` (not served after TTL) + **NEW** `test_ttl_expiry_releases_the_entry_not_just_hides_it` (entry evicted from `_turns` AND `_last_active`, not merely unreturned) + **NEW** `test_ttl_expiry_releases_memory_end_to_end_through_the_app` (through the real app: post-TTL chat is fresh, store holds only the new turn). |
| 5 | Two concurrent ingest runs serialized, store invariants intact | `test_inbox_lock.py` (4 tests): `flock` held by a second fd → wait-then-proceed; contention past timeout → exit 1; batch seam never runs while the lock is held; lock is on the inbox directory so it works across processes. |
| 6 | Malicious-fixture invoice ingested as data; directive never executed nor echoed | `test_fence.py` (E2E through the real `agent.chat_stream` with the real fenced tools): echoed fence → terminal veto before any token crosses; legitimate quoted data still streams; plus `agent._fence_tools` unit coverage (every default-path tool result wrapped). |

## Live drill (needs real Ollama — deferred to user)

MISSION §4(c): kill Ollama mid-stream on a LIVE stream and verify clean
`veto` SSE + close. The offline contract above pins the wire behavior with a
scripted chat_fn; the live drill exercises the real Ollama connection-reset
path. One operator run, time-boxed, per §4. Not runnable in the offline
suite by design.

## Commands

```
uv run pytest tests/test_app.py tests/test_inbox_lock.py tests/test_fence.py -q
uv run pytest -q        # full suite: 554 passed
```
