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
  **veto-only** — the stream ends with the `grounding_blocked` /
  `grounding_error` veto event. (Buffered mode delivers no answer tokens
  at all; in live mode the tokens have already streamed when the veto
  lands, and the bundled UI appends the veto marker rather than
  discarding. Re-prompting inside a stream is a follow-up, not a P5
  scope.)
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

## Drill status (P4.5)

Six live failure-mode drills, one artifact each in `p4_evidence/drills/`.

**Executed (2026-12-06):**

- **Ollama down** — `ollama_down_output.txt`. Dead endpoint
  (`OLLAMA_BASE_URL=http://127.0.0.1:9`) + `uv run rag-for-invoices chat …`:
  rails on (default) → blocked at the query gate, generic refusal, exit 0;
  `RAILS_ENABLED=false` → `chat failed: Connection error.`, exit 1. Audit:
  `gate_events` row `verdict=blocked rail="self check input"`.
- **Extraction-quality drop (PSI)** — `psi_quality_drop_fixture.py` builds a
  synthetic 140-row attempts DB + `retrieval_confidence` events; stable era →
  `scripts/psi_check.py` exit 0, degraded era → exit 1 (psi ≈ 13 on both
  metrics). Real store: `no_verdict` — 15 attempts, below the 30-sample floor
  (`psi_real_store.txt`).
- **Fallback alert** — `fallback_alert_output.txt`: real `events.jsonl` fires
  (54 `bm25_circuit_open` in the last 24 h → exit 1); clean synthetic window
  passes (exit 0).
- **Langfuse down (3 legs)** — `langfuse_down_output.txt`.
  Leg 1: **empty-string keys**
  (`LANGFUSE_PUBLIC_KEY= LANGFUSE_SECRET_KEY= uv run rag-for-invoices chat …`)
  → correct answer, exit 0, `prompt_fallback`/`skill_fallback` events.
  Gotcha: do NOT use `env -u LANGFUSE_PUBLIC_KEY …` —
  `load_dotenv(override=False)` re-injects the `.env` values for any
  variable that is unset, so `env -u` silently restores the real pair;
  an empty string counts as "already set" and sticks.
  Leg 2: real keys + `LANGFUSE_BASE_URL=http://127.0.0.1:9` → rails
  self-check times out at `RAILS_TIMEOUT_S=30` → chat fails closed
  (documented rail-error policy, not the Langfuse outage); leg 2b with
  `RAILS_ENABLED=false` isolates the agent → correct answer + non-fatal
  `Failed to export spans batch`.
  Leg 3: `lf_block_langchain.py` wrapper → tracing disabled, correct
  answer, exit 0 (`RAILS_TIMEOUT_S=180`).
  Offline contract: `test_langfuse.py`.
- **Key rotation** — `key_rotation_output.txt`: dead pair
  (`LANGFUSE_PUBLIC_KEY=pk-lf-00000000000000000000000000000000` + matching
  `sk-lf-…`) against the real `LANGFUSE_BASE_URL` → 401 on prompt fetch,
  chat still serves the correct answer, exit 0. Trace flow proven via
  synthetic OTLP POST to `/api/public/otel/v1/traces` (Basic auth) → 200
  with the real pair, 401 with the dead pair; note Langfuse is
  **v4 events_only** — `/api/public/traces` returns an upgrade notice,
  not trace data.
- **Bad row (audit → erase → restore)** — `bad_row_audit_erase_restore.txt`.
  Audit: the documented find is the pre-fix `INV-2026-0576` bad row (store
  total corrected to `43806.88`; see the correction record), plus the stale
  `0.9` attempt history on that identity. Erase of the disposable
  `INV-2026-0465`: verified (row, 1 chroma chunk, 3 outbox files gone;
  first `{"kind":"erase"}` spine event). Findings from the restore attempts:
  (1) the **kept-previous silent no-op** — a re-ingest after erase skipped
  the winner write because the kept row was gone; fixed in both finalize
  seams with a regression test (`test_inbox_outbox.py`); (2) the ingestion
  **email-PII backstop blocked the restore** — `billing@acmecorp.com` is a
  first-class stored column (`bill_from_email`), so a gate vetoing it
  hard-blocks every legitimate re-ingest; scoped fix drops `_PII_EMAIL`
  from `_INGESTION_PATTERNS` only (query/output backstops unchanged; the LLM
  judge still polices contextual PII), with regression tests in
  `test_guardrails.py`. Offline contract: `test_retention.py`,
  `test_jobs.py`.

- **Scrub-and-redeploy** — `scrub_redeploy_output.txt` (+
  `scrub_redeploy_report.json`, empty `scrub_redeploy_stderr.log`).
  Backup `db/` + `outbox/` → `/tmp/opencode/scrub_backup` (diff-verified),
  wipe, re-ingest all 15 `inbox/*.jpg` — `process-inbox --json`, exit 0,
  15/15 processed, 0 errors. Finding: `INV-2026-0576` demoted to
  `MANUAL_REVIEW` with a divergent total (`142016.88` vs audited
  `43806.88`) — the judge correctly caught a mis-extraction instead of
  storing it as SUCCESS — and `INV-2026-0465` demoted by quarantined
  duplicate attempts. Chat still answered against the redeployed store.
  Per the contract ("restore the backup if anything is off"): backup
  restored (diff-verified), final state == audited target (7 rows all
  SUCCESS, 7 chunks, outbox intact). Note: the re-ingest consumes the
  inbox (images move into the outbox triplets), which the db+outbox backup
  contract does not cover — any `process-inbox` run eats the real inbox.
  Detection symptom: a big batch of `FileNotFoundError` failures on
  `inbox/invoice*.jpg` (tests read fixture bytes from the real package
  inbox). This copy is untracked, so `git restore` does nothing here;
  restore byte-identical from the sibling original project, where the 15
  fixtures ARE git-tracked: `cp
  ../rag_for_invoices/src/rag_for_invoices/inbox/*.jpg
  src/rag_for_invoices/inbox/`, then verify with `diff -rq`.
  outbox `*_original.jpg` files are byte-for-byte copies of the inbox
  sources.
- **Restart-survival proof (live leg of P4 clause 1)** —
  `restart_survival_output.txt` (+ `restart_survival_gate_audit.txt`,
  `restart_survival_erase_event.json`), run last after the restore.
  Fresh process: `gate-audit` exit 0 — the full six-drill spine intact
  (973 `gate_event` rows: query 481 / output 471 / grounding 4 / ingestion
  17; 968 allowed, 5 blocked); the erasure log is readable from a fresh
  process (exactly one `erase` event — the bad-row drill's
  `INV-2026-0465` audit → erase → restore cycle). Rows and evidence
  survive the restart.

**All six drills executed (2026-12-06), one artifact per failure mode,
every verdict PASS.**

---

## Postgres search backend

`POSTGRES_DSN` is the runtime switch: set → `PostgresInvoiceStore` /
`PostgresChunkStore` serve rows and chunks; blank → the SQLite + ChromaDB
path, byte-identical. There is no migration step — the store layer creates
its tables (`invoices`, `invoice_sources`, `gate_events`,
`invoice_chunks`), the pg_textsearch BM25 index, and the pgvector HNSW
index on first connection. One carve-out: `db/attempts.sqlite` (the OCR
jobs / attempt journal) stays SQLite under **both** backends — it's a
single-machine pipeline journal, not a retrieval surface, so the migration
deliberately leaves it alone.

### Bring the server up

```bash
docker compose up -d postgres-search    # host port ${PG_PORT:-5434}
```

Port map on this machine: 5432 = Langfuse's Postgres, 5433 =
rag_multisearch, 5434 = invoices. Credentials default to
`raginvoices`/`raginvoices`/`raginvoices`; override with `PG_USER`,
`PG_PASSWORD`, `PG_DB`, `PG_PORT`.

### Verify it is live

```bash
docker exec rag_for_invoices_pg-postgres-search-1 \
  psql -U raginvoices -d raginvoices \
  -c "SELECT extname, extversion FROM pg_extension"
# expect: pg_textsearch 1.6.x, vector 0.8.x
```

Then point the app at it (`POSTGRES_DSN` in `.env`) and confirm the tables
exist after the first batch: `\dt` should show the four tables above.

### Test gating

`tests/test_postgres_store.py` skips itself at module level unless
`POSTGRES_DSN` resolves to a reachable server. It runs against a throwaway
`raginvoices_test` database derived from the DSN, reset between tests — it
never writes to the live database. Blank DSN → "1 skipped", the other 710
tests unaffected.

### Nuclear option: reset a corrupt volume

```bash
docker compose rm -f postgres-search
docker volume rm rag_for_invoices_pg_rfinv-pgdata
docker compose up -d postgres-search
```

`sql/00_extensions.sql` runs on first init of a *fresh* volume only, so the
recreation reinstalls the extensions and the version gate automatically.

### Gotchas

- `POSTGRES_INITDB_ARGS` must keep `--encoding=UTF8`: initdb derives
  SQL_ASCII from `--locale=C` otherwise, and psycopg then hands back TEXT
  columns as undecodable bytes.
- pg_textsearch needs `shared_preload_libraries=pg_textsearch` (the compose
  `command:` handles it); without the preload, `CREATE EXTENSION` fails with
  "library not loaded".
- The BM25 index uses the `english` text config, so stems merge
  ("widget" matches "widgets") — stemming parity with the in-memory
  `bm25.py` path is approximate by design. Query-side tokenization
  divergence is closed: `bm25_rank` normalizes the query through the app
  tokenizer (`clean_text` — the same function that produced the stored
  column) before `to_bm25query`. Without that, PG's parser would keep
  `43806.88` as one float token and read `INV-2024-0847`'s hyphens as
  signs, while the stored `clean_text` holds `43806 88` / `inv 2024 0847`.
