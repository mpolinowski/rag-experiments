# RUNBOOK

Operator procedures for `rag_for_invoices`. One section per failure mode or
deliberate act; each ends in a state you can verify, not a prayer.

## A/B testing (P4.4)

`run_prompt_test` is a deliberate act, gated twice:

- **`AB_TEST_OPERATOR`** — operator role. Off by default. With it off, the
  tool refuses *before* any dataset load, prompt lookup, or log write:
  zero runs, zero verdicts, no AB_LOG line. The refusal is the abort
  shape (`{"status": "aborted", "reason": "A/B testing is disabled: …"}`),
  so a scripted caller can tell gate-refusal from real aborts only by
  the reason text.
- **`LANGFUSE_AB_RATIO`** — the promotion gate. Prod default is **0**:
  no traffic ever gets a "testing"-labeled variant until an operator
  explicitly raises it.

### Run an A/B experiment

1. On the box running the experiment: `AB_TEST_OPERATOR=true` (env or `.env`).
2. `LANGFUSE_AB_RATIO=0` stays — the experiment scores variants without
   serving any of them to live traffic.
3. Call `run_prompt_test` (`skills=true` for the R3 skills A/B).
4. Read the verdict: per-variant hits/totals/errors, `tested`, `summary`.

Every verdict — a completed run, an abort, the "no change" report alike —
appends one line to **AB_LOG.md**:

- default location: `src/rag_for_invoices/logs/AB_LOG.md`
- override with `RAG_AB_LOG=/path/to/AB_LOG.md`

Format: `- <UTC timestamp> — <R1/R2|R3> / <status>: <reason or summary>`.
Append-only. A broken log path never changes the verdict (the append
fails soft, a warning is logged) — but the verdict is still only
auditable where it was written, so check the warning.

### Promote a tested variant

Set `LANGFUSE_AB_RATIO` to the fraction of runs that should see the
"testing" variant (e.g. `0.1`). This is the promotion act — it changes
what live traffic gets.

### Roll back a promotion

```
LANGFUSE_AB_RATIO=0
```

That's the whole rollback — it already works (the resolver degrades to
the "production"-labeled variant when the ratio excludes a run). Verify
by reading the config the running process resolved (or restarting it —
`load_config()` reads env at call time) and confirm live answers come
back from the production prompts.

### Where decisions live

- **AB_LOG.md** is the only verdict writeback (P4.4 spec deviation,
  operator decision: the Langfuse verdict event was dropped in favor of
  the local-only log). If you audit prompt history, this file is the
  source of truth.
- `gate_events` / events.jsonl hold gate *verdicts* (safety), not A/B
  outcomes — don't look for promotions there.

---

## Pending (P4.5)

Live runbook drills (each to be executed once with artifacts): Ollama
down, Langfuse down, extraction-quality drop (PSI alert), suspected bad
row (audit → erase/correct), key rotation, scrub-and-redeploy.
