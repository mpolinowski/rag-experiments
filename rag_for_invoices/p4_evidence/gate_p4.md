# Gate P4 evidence — 2026-12-06

Baseline: **629 tests, all green** (`uv run pytest`, 150 s). 12 new tests for
P4.4 (617 → 629).

Gate P4 (MISSION.md L156), clause by clause:

| # | Clause | Evidence |
|---|--------|----------|
| 1 | `gate_events` survives a restart and queries fine | `test_gate_events.py` (23 tests, P4.3 commit `72acd0c`): the table lives in the on-disk SQLite store, so a process restart re-opens the same file and the rows survive by construction; the tests pin the write path (`TestStore`, `TestRecord`, `TestAgentChat`, `TestChatStream`, `TestIngestionSeam`) and the read-back path — `TestMcpTool` (`query_gate_events`) and `TestCli` (`python main.py gate-audit`) — both reading rows back from a freshly-constructed store over the same file (the restart case). Erasure log: `test_retention.py` — `erase <number>` removes row/chunks/files and `retention.log_erasure` appends one evidence-complete line to the event log (target, row id, chunks deleted, files removed) *after* the deletion; both stores are on-disk files, so a restart re-opens the same evidence (the `event_log` fixture redirects it to tmp, same call-time contract as `gate_events`). |
| 2 | Clean-machine drill (repo + `.env.example` + fresh keys → working chat ≤30 min) | **Deferred to operator** — needs a real box with fresh Ollama/Langfuse credentials; the offline suite cannot stand in for first-boot on a clean machine by design. The contract that makes it possible: `.env.example` is the env contract (every knob documented, incl. the new P4.4 pair below), all runtime dirs resolve relative to the package (`config.PACKAGE_DIR`), no hidden state. |
| 3 | Runbook drills produce an artifact per failure mode (Ollama down, Langfuse down, quality drop, bad row, key rotation, scrub-and-redeploy) | **Deferred to operator** — same reason: each drill is a live act with real dependency outages. `RUNBOOK.md` now carries the A/B procedure fully (gate, run, promote, rollback, where verdicts land); the six failure-mode drills are listed in its Pending section, each with the offline contract that already pins the degraded behavior (named in the Deferred section below). |

## P4.4 (MISSION L153) — A/B promotion gate

| Clause | Evidence |
|--------|----------|
| `LANGFUSE_AB_RATIO` default **0** in prod | `config.load_config()` resolves `LANGFUSE_AB_RATIO` with a 0.0 default (`config.py:194`); `DEFAULT_AB_RATIO = 0.0` in `langfuse_integration.py`; `test_config.py::test_langfuse_ab_ratio_defaults_to_zero` + `test_langfuse.py` clamp tests (`"banana"`/`""` → 0.0). |
| A/B tool operator-role only | `AB_TEST_OPERATOR` config knob, default **false** = refusal. `server.run_prompt_test` gates before any dataset load, prompt lookup, or log write — one gate covers R1/R2 and R3. Refusal is the abort shape (`{"status": "aborted", "reason": …AB_TEST_OPERATOR…}`), zero runs, **no AB_LOG entry** (a refusal is not a verdict). Tests: `test_mcp_server.py::TestOperatorGate` (3 tests: refusal before dataset load on both paths, no log line written, file not even created). |
| Every verdict (incl. "no change") written back | **Spec deviation, operator decision:** the Langfuse verdict event was dropped; the local `AB_LOG.md` is the ONLY writeback (the spec's "and to a one-paragraph AB_LOG.md entry" half is fully honored, the Langfuse half deliberately not). All 5 verdict sites append one line — completed run, R1/R2 dataset abort, R3 pin-missing abort, R3 dataset abort, and the "no change"/partial final (`test_mcp_server.py::TestAbLog`, 6 tests: each of the 5 sites plus the fail-soft contract). `RAG_AB_LOG` redirects the path (call-time, like `RAG_EVENT_LOG`); fail-soft append never changes the verdict (`test_broken_log_path_never_changes_the_verdict`). |
| Rollback = ratio→0, documented in the runbook | `RUNBOOK.md` → "A/B testing": the rollback section is the one-line act (`LANGFUSE_AB_RATIO=0`) with the verification step; promotion, refusal semantics, and log location documented alongside. |

## Deferred (operator action)

1. **Clean-machine drill** (clause 2) — one box, fresh keys, ≤30 min, artifact:
   boot log + first chat transcript.
2. **Six live runbook drills** (clause 3) — one artifact each (log excerpt or
   screenshot): Ollama down, Langfuse down, extraction-quality drop,
   suspected bad row (audit → erase/correct), key rotation, scrub-and-redeploy.
   The offline contracts for each already exist: Ollama down → `test_retry_loop.py` + `test_extraction_flow.py`; Langfuse down → `test_langfuse.py` (degraded mode *labeled*); quality drop → `test_extraction_quality.py` (PSI alert path); suspected bad row → `test_jobs.py` (`TestQuarantineOriginal`, `TestReprocess`, `TestQuarantineList`) + `test_inbox_outbox.py` + the audit chain in `main.py` (`gate-audit` / `quarantine-list` / `reprocess`); erase → `test_retention.py`.

## Commands

```
uv run pytest tests/test_mcp_server.py tests/test_config.py tests/test_langfuse.py -q
uv run pytest -q        # full suite: 629 passed
```
