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

## Answer grounding (P5)

The chat seam runs every answer through a **deterministic verifier**
(`grounding.py`) before it can be delivered: every invoice number the
answer names must exist in the store, and every amount must match a
stored money field (total / subtotal / tax / line-item amount or unit
price) of one of the **named** invoices within the shared rounding
rule — or be the sum of a subset of the named invoices' stored totals
(aggregate answers like "3 invoices totalling $2,140.00"). No LLM is
involved in the verdict; the model can be wrong, the check cannot drift.

**Off by default** (`GROUNDING_ENABLED=false`) — enable it only after
the P5 evidence landed; the knob is deliberate, like `AB_TEST_OPERATOR`.

- `GROUNDING_MAX_RETRIES` — how many times a failed answer is re-prompted
  with the **named failing claim(s)** before the agent abstains with a
  fixed refusal (default 1; 0 = abstain on the first failed verdict).
- `GROUNDING_AMOUNT_TOLERANCE` — absolute-difference override for amount
  matching; unset = the shared rule `max(0.02, 1% of reference)`
  (same regime as extraction-quality scoring — don't run two regimes).

### Behaviour at the seams

- **`chat()`**: verify → on failure, re-prompt once per retry budget with
  the specific failing claim, re-run the output gates, re-verify. Still
  failing → fixed refusal naming nothing, verdict `blocked` in
  `gate_events` with the failing claim(s) in the reason (that's the
  operator's evidence — the user never sees raw claims).
- **`chat_stream()`**: the same check runs over the completed answer,
  **veto-only** — the stream delivers no answer tokens, then the
  `grounding_blocked` / `grounding_error` veto event. (Buffered mode
  replays nothing; live mode's client discards on veto. Re-prompting
  inside a stream is a follow-up, not a P5 scope.)
- **A store error is never a pass.** The verifier propagates it; the gate
  maps it to an `error` verdict + fixed refusal (chat) or
  `grounding_error` veto (stream). A broken lookup that looks like
  "no matches" is the failure mode this gate exists to refuse.
- **`evaluate.py`** reports `N/M grounded` per variant regardless of the
  knob — the gold-set score is the evidence that decides when to turn it
  on.

### Where to look after a block

1. `gate_events` (or events.jsonl): `gate='grounding'`, `verdict` in
   `blocked`/`error`, the reason carries the exact failing claim(s).
2. The store row for the named invoice — is the amount really stored?
   A correct answer that fails grounding is a *verifier* bug, not a
   model bug: file it with the claim and the row.

---

## Pending (P4.5)

Live runbook drills (each to be executed once with artifacts): Ollama
down, Langfuse down, extraction-quality drop (PSI alert), suspected bad
row (audit → erase/correct), key rotation, scrub-and-redeploy.
