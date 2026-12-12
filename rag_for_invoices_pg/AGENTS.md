# AGENTS.md

Working agreements for agents (and humans) editing `rag_for_invoices`.

One-line shape: unattended OCR extraction of invoice images (best-of-4 scoring
loop), four-way storage (SQLite ground truth + BM25 corpus + Chroma chunks +
outbox files — or Postgres `pg_textsearch` + `pgvector` in place of the first
three when `POSTGRES_DSN` is set), and a LangGraph agent that answers questions
by *quoting stored values, never inventing them*. All local Ollama, no cloud
calls.

## Ground rules

- **Tests are the contract.** `uv run pytest` from the package root — 755
  tests with a live `POSTGRES_DSN`, all green before a change ships (with the
  DSN blank: 710 passed + 1 skipped — the PG module gates itself on a
  reachable server). New behavior gets a test in the same change.
- **The suite is fully offline** by design: `tests/conftest.py` swaps the
  embedding seam for `FakeEmbeddings`, monkeypatches the loop's store
  factories (`loop._sqlite_store` / `loop._chroma_store`) to shared
  per-test instances under `tmp_path`, and — via the autouse `langfuse_off`
  and `rails_off` fixtures — strips the Langfuse keys and disables the
  guardrails gate for every test. Guardrails tests exercise the contract
  through seams only (`guardrails._get_rails`, `agent.check_query`,
  `loop.check_ingestion`) and re-enable the flag explicitly; none of them
  may reach a real `nemoguardrails` import (it patches asyncio on import).
  Don't write tests that call Ollama or Langfuse.
- **The Postgres backend is a runtime seam, not a fork.** `POSTGRES_DSN` set
  → `PostgresInvoiceStore` / `PostgresChunkStore` (pg_textsearch BM25 +
  pgvector); blank → the SQLite + Chroma path, byte-identical. Both backends
  honor one contract: BM25 normalized `s/(1+s)` against the 0.30 cutoff,
  vector confidence `1 - d/2`, NULL identity keys stay distinct, retrieval
  failures propagate (only an empty collection yields zero hits).
  `tests/test_postgres_store.py` runs against a throwaway `raginvoices_test`
  database derived from the DSN and skips itself when no server is reachable —
  it never writes to the live database.
- **Error masking is a bug, not a feature.** `ChromaStore.search()` and
  `_existing_ids()` must let failures propagate; only an *empty collection*
  yields zero hits (via the `count() == 0` guard). Never re-introduce
  `except Exception: return [] / return set()` around retrieval code — a
  store failure disguised as "no invoice matches" is the dangerous failure
  mode, and the write path relies on a broken lookup raising instead of
  pruning chunks it never saw.
- **Exit codes:** `main.py` → `0` done, `1` failure (report still printed),
  `2` usage error. Standalone ingestion scripts (`invoice_json.py`,
  `invoice_html.py`) → `0` ok, `1` other failure, `2` Ollama API error.
  Errors go to stderr; stdout stays pipeline-clean.
- **Config precedence:** process env > `<project>/.env` > defaults in
  `config.py`. `load_config()` runs at call time, so tests can re-resolve.

## Deliberate choices — don't "fix" these

- **`server.py` tools never close factory stores.** `loop._sqlite_store()` /
  `loop._chroma_store()` return per-call temporaries — CPython refcounting
  drops the handles at statement end; it's not a leak. The conftest harness
  monkeypatches those *exact* factories to shared instances, so a tool-side
  `close()` would close a store other code still needs. The `AttemptStore`
  is genuinely ours and *is* closed in `finally` — that's the exception.
- **`bridge.py` runs each sync tool call with `asyncio.run`.** LangGraph
  worker-thread invocation has no running loop, and the in-process FastMCP
  handshake is free. Per-call client churn is paid on purpose. Keep the
  `langchain-mcp-adapters` workaround: that package imports
  `mcp.shared.context.RequestContext`, which the installed MCP SDK build
  doesn't carry — all we need is `list_tools` + `call_tool`.
- **Runtime dirs live inside the package**: `src/rag_for_invoices/{inbox,
  outbox, db}` (see `PACKAGE_DIR` in `config.py`). They currently hold the
  fixture batch and E2E artifacts — don't wipe or "clean" them as part of an
  unrelated change. `inbox/*.jpg` are synthetic (Acme Corp / (555) numbers),
  not real PII.
- **Ollama is single-tenant.** OCR runs serially by design; don't parallelize
  extraction "for speed".
- **The guardrails fail policy is asymmetric — deliberately.** The chat seam
  (`agent.chat`) fails **closed**: an `error` verdict (the rail couldn't
  produce a verdict at all) returns the fixed `_RAIL_ERROR_REPLY` and the
  question is never answered — no verdict, nothing passes. The two ingestion
  seams (`loop._finalize` / `_finalize_to_outbox`) fail **open**: a rail
  infrastructure outage is not a verdict about *this* invoice, and an
  unattended batch must not silently drop good extractions — but the
  failure is recorded in the report so the batch stays auditable.
  `blocked` is always `blocked` on both seams: zero store writes, cycle
  still closes, and a fully-blocked batch exits 0. Don't "unify" these
  policies or make ingestion close on rail errors.
- **Blocked extraction is data, not an error.** The verdict lands as
  `extraction_status: "GUARDRAIL_BLOCKED"` in the report, with **no row
  written at all** (no ground-truth, no clean_text, no chunks — and no
  tracking row in the inbox scan; one would clobber a re-ingest). It never
  produces an `errors[]` entry: a block is a decision the system made, not
  a thing that broke.
- **`run_prompt_test` is built on a test seam — keep it.** The tool loads
  `evaluate.py` *by file* through `server._evaluate_module()` (cached in
  `_EVALUATE_MODULE`); tests shadow that module global with fakes, so the
  file path is the real integration. The `prompt_exists` presence gate runs
  **before** any dataset load or run: a "testing" side with no
  `testing`-labeled variant in Langfuse would silently serve production,
  scoring production against itself — a meaningless number, so the tool
  refuses (zero runs) and lists only the missing prompt names. And the tool
  returns failure **strings** (`"ab-test aborted …"`), never raises — the
  MCP contract is "the tool's failure result is a clear string, never an
  escape"; don't convert it to exceptions.
- **`nemoguardrails` is imported lazily, by design.** The module import
  (which patches asyncio) happens inside `guardrails._get_rails` on the
  first *real* gate run, never at `rag_for_invoices` import time and never
  in the test suite. The suite's `rails_off` fixture keeps
  `RAILS_ENABLED` false so every gate short-circuits to "allowed" before
  the factory is ever touched. Don't move the import to module top level.
- **PG stores diverge where the contract says so.** Amounts are coerced at the
  bind boundary (`_as_amount`) into real NUMERIC — SQLite's tolerant REAL
  affinity is deliberately *not* mirrored. `close()` on a pooled PG store is a
  no-op (the `psycopg_pool` owns the connection); empty or whitespace-only BM25
  queries return `[]` before any SQL runs.
- **`attempts.sqlite` stays SQLite in PG mode — by design.** The migration
  moves the *retrieval* storage (ground truth, BM25 corpus, chunks) to Postgres
  when `POSTGRES_DSN` is set; the OCR best-of-4 mechanics (`jobs` +
  `preprocessing_attempts`: cycles, attempt rows, enhanced bytes) stay in
  `db/attempts.sqlite` under both backends. It's a single-machine pipeline
  journal, not a retrieval surface, and `attempt_store.py` lazy-imports
  `load_config` so config-level `dirs` patching routes its rows in tests.
  Don't "finish" the migration by moving it to PG without a real reason.
- **Grounding ships dark on purpose.** `GROUNDING_ENABLED=false` is the
  default; the gate exists, is tested, and stays off until the gold-set
  `N/M grounded` evidence says otherwise (`evaluate.py` prints it
  regardless of the knob). Don't flip it "because it should be on," and
  don't delete it because it's off — the P5 evidence flow is the whole
  point. Residual defects and schema latents: `MISSION_NEXT.md`.

## Known quirks

- `pytest` is a **runtime** dependency in `pyproject.toml` — it should really
  be dev-only for a library; left as-is for the POC.
- `requests` is a runtime dep by design: the standalone ingestion scripts
  use it directly against Ollama's HTTP API.
