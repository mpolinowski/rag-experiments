# RAG Pipeline for Invoice ingestion and Agentic Retrieval

Local RAG invoice assistant: unattended OCR extraction of invoice images,
four-way storage, and a chat agent that answers questions about what was
ingested — quoting stored values verbatim and never inventing ones.

Built entirely on local Ollama models. No cloud LLM calls.

![](./rag_invoice_architecture.png)

## How it works

```
inbox/*.jpg
    │  (batch, serial — Ollama is single-tenant)
    ▼
glm-ocr:latest  ──>  candidate fields  ──>  scoring loop (max 4 attempts)
                                                       │
                            ┌──────────────────────────┼──────────────────────┐
                            ▼                          ▼                      ▼
                     SQLite row            ChromaDB chunks              outbox/
                     (ground truth,   (sentence chunks +            <YYYY-MM-DD>/
                      BM25 corpus)     embeddings)                   original + processed image + invoice.md
                                                       │
                                                       ▼
   chat question ──> BM25 first (confidence gate) ──> Chroma fallback
                    ──> tools (SQLite query, store read) ──> qwen3.8:latest answer
```

All four stores are populated for **every finalized invoice**, including
failures: a failed extraction still lands a SQLite row (with
`extraction_status = ERROR`) and is moved to the outbox, so nothing is
silently lost and there is exactly one authoritative copy of each image.

## Setup

Requires Python 3.14+ (`pyproject.toml` pins `requires-python >=3.14`;
`uv` picks the right interpreter) and a local Ollama server with three models:

```bash
# 0. Models (skip if already present — the E2E was run on these)
ollama pull qwen3.8:latest       # LLM / answer generation
ollama pull glm-ocr:latest       # OCR extraction
ollama pull qwen3-embedding:0.6b # ChromaDB embeddings

# 1. Environment
uv sync

# 2. Copy .env from this repo's .env (or fill in per the table below)
cp .env.example .env             # .env.example documents every variable
```

`.env` variables and their defaults:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `LLM_MODEL` | `qwen3.8:latest` | chat / answer model |
| `OCR_MODEL` | `glm-ocr:latest` | invoice field extraction |
| `EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | ChromaDB embeddings |
| `BM25_CONFIDENCE_CUTOFF` | `0.30` | raw BM25 score normalized to `[0,1)`; below this the agent skips the BM25 path and falls back to vector search |
| `LANGFUSE_SECRET_KEY` / `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_BASE_URL` | empty | tracing (see below). **Leave empty to disable Langfuse entirely — the app runs fine without it.** |
| `LANGFUSE_TRACING_ENVIRONMENT` | `development` | tag for Langfuse sessions |
| `LANGFUSE_AB_RATIO` | `0.5` | fraction of drawn runs served the `staging` canary (the rest get `production`); `testing` is pin-only and never drawn |
| `PROMPT_SYSTEM` / `PROMPT_RETRIEVAL_GUIDANCE` / `PROMPT_EXTRACTION_JSON` / `PROMPT_EXTRACTION_MD` | empty | prompt overrides; empty = in-code POC text in `prompts.py` |
| `RAILS_ENABLED` | `true` | the guardrails safety gate on chat questions and finalized OCR text (local Ollama judge + regex backstop); `false` bypasses the gate entirely |

Directories (`inbox/`, `outbox/`, `chroma/`, `db/`) are created relative to
the package; nothing to configure unless you relocate them.

## Usage

```bash
# One-shot: extract everything currently in inbox/ (moves files to outbox/)
rag-for-invoices process-inbox
rag-for-invoices process-inbox --json   # raw report, for scripts

# Ask the store anything
rag-for-invoices chat "What did Nordwind charge in March?"
rag-for-invoices chat "Give me the files for invoices over 500" --session e2e-x
```

Exit codes: `0` done; `1` failure (report is still printed — nothing hidden);
`2` usage error. The standalone ingestion scripts
(`ingestion/invoice_json.py`, `ingestion/invoice_html.py`) follow the same
non-zero-on-failure contract, with errors on stderr so stdout stays clean for
pipelines (there, `2` means *Ollama API error*).

### MCP server

The whole surface also ships as MCP tools (`server.py`) for agent clients:
`list_invoices`, `extract_invoice`, `process_inbox`, `bm25_search`,
`vector_search`, `get_ground_truth`, `query_invoices`, and `run_prompt_test`
(the A/B prompt comparison — see `skills/ab-testing/SKILL.md`). The CLI and the MCP server share
the same code paths — the CLI is a thin shell.

### Scheduled runs (decision #2 — not wired up yet)

Intentionally not part of this delivery. If you want it later, the shape is:

```bash
# cron (one line — batch is serial by design; Ollama is single-tenant)
# 0 2 * * *   cd /path/to/rag_for_invoices && .venv/bin/rag-for-invoices process-inbox >> outbox.log 2>&1

# ...or a systemd timer running a unit whose ExecStart is the same command.
```

## Testing

```bash
uv run pytest    # 170 tests, passes with Ollama killed and no models pulled
```

The suite runs fully offline: `tests/conftest.py` replaces the embedding
seam with `FakeEmbeddings` and monkeypatches the loop's store factories
(`_sqlite_store` / `_chroma_store`) to shared instances in a per-test
`tmp_path` — so there's nothing to clean up and no shared state to fight.

## Edge cases and guarantees

- **Failed extractions still finalize.** After 4 scoring attempts, even an
  ERROR row gets written (SQLite) and the image is moved to the outbox as
  `<stem>_original.<ext>`. An invoice is never left in limbo.
- **One copy, always moved.** `inbox/` is a drop zone, not a store. After a
  batch, every file lives exactly once under `outbox/<YYYY-MM-DD>/`.
- **Outbox naming:** `<stem>_original.<ext>`, `<stem>_processed.<ext>`
  (when an enhanced image exists), `<stem>_<stamp>_invoice.md` (when a
  payload exists).
- **`ERROR`-state rows are data, not crashes.** The agent is instructed to
  quote `"ERROR"` marker fields verbatim and never repair or invent values;
  the outbox files are offered instead of a guess.
- **BM25 gate.** Raw BM25 scores are unbounded; they're normalized to `[0,1)`
  before being compared against `BM25_CONFIDENCE_CUTOFF`. Below the cutoff the
  agent switches to Chroma vector search instead of trusting weak keyword
  matches.
- **Search failures are loud.** A failed store lookup or embedding call
  raises — it never masquerades as "no invoice matches" (the write path
  depends on this: a broken lookup must not prune chunks it never saw).
  An *empty* collection is the only input that yields zero hits.
- **Ollama is single-tenant.** OCR runs serially; don't run `process-inbox`
  concurrently with anything else that hits the same Ollama instance.
- **Idempotent re-runs.** Re-batching the same image re-scores it; rows are
  keyed to the source image, so a second batch over the same stem updates
  rather than duplicates.

## Known model quirks (verified in the POC, carried over)

These are **model behavior, not schema problems** — downstream consumers
should treat them as such:

- `currency` comes back as `"$"` rather than `USD`.
- The model occasionally drops array elements (seen with `payment_methods`).
- Dates are returned ISO-normalized even when the invoice prints prose dates.

## E2E evidence

A real, solo, full-Ollama run on 2026-11-27 is recorded under `e2e/`:

- [`E2E-2026-11-27.md`](e2e/E2E-2026-11-27.md) — the end-to-end note
- `process-inbox.txt` — the batch report (all **15 invoices SUCCESS**, exit 0)
- `chat_1.txt` … `chat_5.txt` — the five scripted chat questions, verbatim

**All four stores were verified** after the batch: SQLite **15 rows (all
`SUCCESS`)**, BM25 corpus **15 rows with `clean_text`**, ChromaDB **16 chunks
across all 15 distinct `invoice_id`s**, outbox **45 files**
(15 originals + 15 processed + 15 markdown). Test suite: **170 passed**.

The five scripted questions covered: a date by-pass, an ERROR-state / not-in-store
query, a below-cutoff → vector-fallback case, an explicit "give me the files"
request, and a plain lookup — all answered from the store, with no fabrication.
