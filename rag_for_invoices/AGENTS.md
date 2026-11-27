# AGENTS.md

Working agreements for agents (and humans) editing `rag_for_invoices`.

One-line shape: unattended OCR extraction of invoice images (best-of-4 scoring
loop), four-way storage (SQLite ground truth + BM25 corpus + Chroma chunks +
outbox files), and a LangGraph agent that answers questions by *quoting stored
values, never inventing them*. All local Ollama, no cloud calls.

## Ground rules

- **Tests are the contract.** `uv run pytest` from the package root — 170
  tests, all green before a change ships. New behavior gets a test in the
  same change.
- **The suite is fully offline** by design: `tests/conftest.py` swaps the
  embedding seam for `FakeEmbeddings` and monkeypatches the loop's store
  factories (`loop._sqlite_store` / `loop._chroma_store`) to shared
  per-test instances under `tmp_path`. Don't write tests that call Ollama.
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

## Known quirks

- `pytest` is a **runtime** dependency in `pyproject.toml` — it should really
  be dev-only for a library; left as-is for the POC.
- `requests` is a runtime dep by design: the standalone ingestion scripts
  use it directly against Ollama's HTTP API.
