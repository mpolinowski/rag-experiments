# MISSION — rag-for-invoices

**Goal.** A local-first LangGraph agent (Ollama only, no cloud) that
(a) extracts invoice data from photos in `inbox/` via OCR, stores each
invoice in 4 ways, and
(b) answers invoice questions under a strict retrieval contract:
BM25 first → vector fallback (only below confidence) → SQL ground truth
ALWAYS before answering. All agent↔data interaction goes through MCP
tools; the agent never touches files or databases directly (the only
exception: reading md/image files from the outbox when it returns them
per user request). Every run is traced in Langfuse with A/B-able prompts.

## Locked decisions (user, 2026-11-24)

| # | Topic | Decision |
|---|-------|----------|
| 1 | Customer identity (SQL by-pass) | `bill_from`/`bill_to` text, `LIKE` matching. No new schema fields. |
| 2 | Cron | Agent-triggered only for now. No scheduler. (Revisit in "Later".) |
| 3 | BM25→vector gate | Hard gate, normalized confidence, `.env`-configurable, default **0.30**. |
| 4 | A/B | As in `langfuse_backend` branch: `staging` label exists → A/B active; ratio in `.env`, default **0.5**. |
| 5 | Architecture | Single app. Tools as in-process FastMCP (POC bridge pattern). No separate MCP process. |
| 6 | Subagents | Max **one** active at a time — one shared Ollama model. Prefer main-session work. |

## Templates (read only what the phase says, once)

- **POC** `/home/kentaro/Projects/mcp-servers/invoice_extractor` — port source:
  `preprocessing/`, `storage/`, `tools/invoice_json.py`, `tools/invoice_html.py`,
  `tools/main.py`, `agent.py` (bridge part only).
- **Agent template** `/home/kentaro/Projects/instar-wiki-agent/src/instar_wiki_agent/agent.py` —
  LangGraph wiring + the WORKING ChromaDB cosine-retrieval code (fixed in master).
- **Langfuse template** same repo, branch `langfuse_backend`:
  `src/instar_wiki_agent/langfuse_integration.py` (self-contained port target)
  + `tests/test_langfuse.py` (test pattern) + LANGFUSE_* section of `.env.example`.
- **Test data** `src/rag_for_invoices/inbox/*.jpg` (15 real invoices).
  Never commit outbox artifacts or the sqlite/chroma DBs.

## Ported vs. new (honest accounting)

- **Port (adapt imports, don't re-derive):** preprocessing engine, quality/attempt
  policy, OCR JSON+Markdown passes, sqlite/bm25/chroma stores, FastMCP bridge.
- **New (design work):** inbox→outbox lifecycle, single ingestion flow wiring all
  4 stores, 4 retrieval tools + SQL whitelist, ERROR/retry columns in SQL,
  LangGraph contract agent + prompts, Langfuse port + A/B.

## Target layout

```
src/rag_for_invoices/
  config.py                # .env + all fallbacks (model, dirs, cutoff, A/B, prompts)
  ingestion/               # port: preprocessing/, OCR passes, ingest glue
  storage/                 # port: sqlite_store, bm25, chroma_store, text_clean
  retrieval/               # new: bm25_search, vector_search, get_ground_truth, query_invoices
  server.py                # FastMCP tools (extraction + retrieval)
  bridge.py                # in-process FastMCP → StructuredTool (POC pattern)
  prompts.py               # system/content prompts, .env-fallback aware
  agent.py                 # LangGraph react agent + contract prompts
  langfuse_integration.py  # port from langfuse_backend branch
  main.py                  # CLI: chat | process-inbox
  inbox/  outbox/          # runtime dirs (outbox gitignored)
tests/                     # pytest; OCR mocked except P8
```

## Execution rules (why this plan is shaped this way)

1. **One phase = one concern = one context window.** Each phase lists its read
   budget — do not read beyond it. Compaction is the enemy.
2. Exit test red → fix inside the phase before moving on. Never stack red phases.
3. `uv sync` when deps change (P0, P7). `pytest` + `git commit` at every phase end.
4. Ollama is a single-tenant bottleneck: no OCR calls while a subagent runs,
   subagents max one at a time, E2E runs alone.
5. Inbox files move to outbox ONLY after the final attempt is finalized and all
   4 stores are written (fail-safe order).

---

## Phases

### P0 — Scaffold, deps, config
**Concern:** importable package, all config resolved, models alive.
- Add missing deps: `bm25s`, `fastmcp`, `langfuse`, `pytest`.
- `config.py` + `.env` + committed `.env.example`: OLLAMA base URL,
  `LLM_MODEL=qwen3.8:latest`, `OCR_MODEL=glm-ocr:latest`,
  `EMBEDDING_MODEL=qwen3-embedding:0.6b`, dirs (inbox/outbox/db),
  `BM25_CONFIDENCE_CUTOFF=0.30`, `LANGFUSE_BASE_URL/PUBLIC_KEY/SECRET_KEY/
  TRACING_ENVIRONMENT`, `LANGFUSE_AB_RATIO=0.5`, `PROMPT_*` fallbacks
  (placeholders in P0, real text in P6).
- Ollama health check: all 3 models respond.
- **Read budget:** POC `pyproject.toml` only.
- **Exit:** `uv run python -c "from rag_for_invoices import config"` OK; model check green.
- **Commit:** `P0: scaffold + config`

### P1 — Extraction core (port; no agent, no MCP)
**Concern:** image → payload + markdown + quality report, with retry knobs.
- Port `preprocessing/{config,engine,quality,attempt_store}.py`,
  `tools/invoice_json.py`, `tools/invoice_html.py`, `storage/text_clean.py` → `ingestion/`.
- Strip POC namespace/asset-dir assumptions; keep quality formula, attempt
  budget (MAX_ATTEMPTS=4) and knob ranges untouched.
- Tests (OCR mocked): quality scoring, attempt policy, ERROR-marker path,
  retry-knob validation.
- **Read budget:** those 8 files, one batch.
- **Exit:** `pytest -k extraction` green on 3 inbox images with mocked OCR.
- **Commit:** `P1: extraction core port`

### P2 — Storage wiring (4 stores, one flow)
**Concern:** one successful attempt lands in all 4 stores under one stable id.
- Port `storage/{sqlite_store,bm25,chroma_store}.py` → `storage/`.
- Extend the SQLite schema with tracked columns: `extraction_status`,
  `ocr_retries`, `best_score`, `markdown_path`, `original_path`, `processed_path`.
- Wire: payload → sqlite upsert (id) → BM25 insert → Chroma chunks → markdown
  written. Keep the POC contract: upsert keyed by final image path, id stable,
  Chroma/BM25 hold the id back to ground truth.
- **Read budget:** the 3 POC storage files.
- **Exit:** one-image ingest test (fake OCR): sqlite row + bm25 doc + chroma
  chunks + .md file all present, sharing the same id.
- **Commit:** `P2: storage wiring`

### P3 — Inbox → outbox lifecycle
**Concern:** batch job with retry policy and hold-only-best-attempt.
- `process_inbox()`: scan `inbox/`, per image best-of-4 attempt loop using
  `RetryChanges` between attempts; score with the P1 quality report.
- Finalize (success OR retry limit reached) into
  `outbox/<YYYY-MM-DD>/<stem>_original.jpg`, `<stem>_processed.jpg`,
  `<stem>_<date>-HHMMSS_invoice.md`; SQL `*_path` columns point there.
  Timestamp suffix in the md name prevents same-stem collisions.
- Move (not copy) the source out of inbox only after stores are written;
  failures finalize too, with `extraction_status=ERROR` + retry record —
  nothing is ever lost.
- **Read budget:** none (P1/P2 ports only).
- **Exit:** `pytest -k inbox` green on a 15-image batch with mocked OCR
  (mixed pass/fail): layout correct, inbox empty, statuses right.
- **Commit:** `P3: inbox → outbox lifecycle`

### P4 — MCP server + bridge
**Concern:** all extraction-side capabilities reachable as FastMCP tools;
agent-side bridge works sync + async.
- `server.py`: `list_invoices()`, `extract_invoice(image_path)`,
  `process_inbox()` — with documented args/returns.
- `bridge.py`: port the POC `agent.py` bridge (per-call client, args model
  generated from tool JSON schema — NOT langchain-mcp-adapters, the POC
  explains why).
- **Read budget:** POC `tools/main.py` + `agent.py` (bridge section).
- **Exit:** `pytest -k mcp` green: FastMCP client session invokes
  `process_inbox` with mocked OCR, tool schemas + result shapes correct.
- **Commit:** `P4: mcp server + bridge`

### P5 — Retrieval tools (new; the heart of the contract)
**Concern:** read tools that return ground-truth pointers, never a final answer.
- `bm25_search(query, k)` → hits with normalized confidence (0–1),
  `above_cutoff` flag vs. `BM25_CONFIDENCE_CUTOFF`, carry row id.
- `vector_search(query, k)` → Chroma cosine, using the WORKING master pattern
  from instar-wiki; same response shape; carry row id.
- `get_ground_truth(row_id)` → all invoice fields + `created_at`,
  `extraction_status`, `ocr_retries`, `*_path` columns.
- `query_invoices(...)` — allowed-queries list, parameters only, never raw SQL:
  `invoice_date` (exact or range), `bill_from`/`bill_to` `LIKE`,
  `extraction_status = 'ERROR'`, any combination thereof. Zero rows → caller
  falls back to bm25→vector path (that logic lives in the agent).
- **Read budget:** instar-wiki `agent.py` — retrieval sections only (grep,
  don't read the whole 43 KB).
- **Exit:** `pytest -k retrieval` green on a seeded DB: high-confidence bm25
  hit → ground truth; sub-cutoff → vector fallback → ground truth;
  date+customer combo; typo → zero rows.
- **Commit:** `P5: retrieval tools`

### P6 — LangGraph agent + prompts (new)
**Concern:** the agent enforces the retrieval contract and nothing else.
- `prompts.py` + `PROMPT_*` in `.env` (with the hardcoded fallback strings):
  system prompt (role; contract: bm25 → vector only below cutoff → SQL
  ALWAYS before answering; quote `"ERROR"` fields verbatim, never invent
  values; md/image files returned only if info insufficient or explicitly
  requested), retrieval-guidance prompt, extraction passes get their prompts
  from .env too (POC text as default).
- `agent.py`: LangGraph react agent (instar-wiki pattern) over `bridge.py`
  tools. No direct file/db access anywhere in this module.
- **Read budget:** instar-wiki `agent.py` graph-wiring section (grep).
- **Exit:** scripted chat tests assert tool-call order: date query →
  `query_invoices` first; normal question above cutoff → bm25 → ground truth
  with vector NOT called; unknown name → bm25 → vector → ground truth;
  "give me the raw file" → ground truth + md read only.
- **Commit:** `P6: langgraph agent + prompts`

### P7 — Langfuse (port)
**Concern:** tracing + prompt management + A/B, fail-soft everywhere.
- Port `langfuse_integration.py` → `rag_for_invoices/langfuse_integration.py`;
  register prompt names: system, retrieval-guidance, extraction-json,
  extraction-md.
- Wire `run_scope` around agent runs (one A/B draw per run, all prompts same
  variant) and trace tool calls.
- `.env` keys as in the branch; `staging` label exists → A/B, else
  production; Langfuse down/unknown → `.env` fallback, never a crash.
- **Read budget:** the branch file + its `tests/test_langfuse.py`.
- **Exit:** `pytest -k langfuse` green with Langfuse OFF (fallback served)
  and with a stub server ON (staging draw picks staging variant when present).
- **Commit:** `P7: langfuse port`

### P8 — CLI, E2E, docs
**Concern:** the whole loop works on real Ollama; README proves it.
- `main.py`: `rag-for-invoices chat "..."`, `rag-for-invoices process-inbox`.
- Real E2E (solo, no subagents, Ollama warm): `process-inbox` over the 15
  real invoices → verify all 4 stores hold every finalized invoice.
- 5 scripted questions through `chat`: one date by-pass, one ERROR-state
  query, one below-cutoff vector-fallback case, one "give me the files",
  one plain lookup.
- `README.md`: setup (`.env`, the 3 Ollama models), usage, config table,
  a commented cron/systemd-timer line (decision #2 says "not now"),
  edge cases, known model quirks carried over from the POC README
  (currency comes back as `"$"`, array elements occasionally dropped,
  dates ISO-normalized).
- **Exit:** E2E transcript committed under a `docs/` or `e2e/` note + README.
- **Commit:** `P8: CLI + E2E + README`

---

## Risks & gotchas

- **GLM-OCR quirks (POC README, confirmed behavior):** currency as `"$"`,
  occasional dropped array elements, ISO-normalized dates. Prompt the agent to
  quote them and treat `"ERROR"` markers as data, not to repair them.
- **Chroma cosine:** trust only the fixed master pattern in instar-wiki;
  re-deriving it is how the original bug happened.
- **Re-ingestion identity:** upsert keys on final image path — an outbox copy
  is a new path, so re-extracting an invoice is a NEW row. Acceptable now;
  see "Later".
- **Ollama is single-tenant:** serial OCR/test execution, subagents
  one-at-a-time, E2E runs with nothing else touching the model.

## Later (not in the critical path)

- Cron / systemd-timer line calling `process-inbox`, if we actually want it.
- A real `customer_id` field if invoices in practice carry hard customer IDs.
- Dedupe of re-extracted invoices (same document, new outbox path).
- A second Ollama instance or separate OCR endpoint — would unblock
  subagent parallelism.
