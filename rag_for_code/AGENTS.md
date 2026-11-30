# AGENTS.md

Working agreement for agents (and humans) modifying this package.

**Shape:** two-stage RAG over a commented codebase.
Ingest: `*.py` + README + Dockerfile → Python-aware chunking → local Ollama
`qwen3-embedding:0.6b` → Chroma `object_detection`.
Query: natural language → **stage 1** vector search over chunks → **stage 2**
AST-based expansion to the enclosing function/class.
Local only, no generation step.

## Ground rules

- **Run in the venv, never system `python3`.** The LangChain/Chroma deps live in
  `.venv` (Python 3.14.7):
  `.venv/bin/python src/rag_for_code/test_*.py`.
- **The retrieval probes are the contract.** Re-running
  `test_object_detection_ingestion.py` re-ingests and answers the 8 fixed
  natural-language questions. "Is the right code retrievable?" is the oracle —
  there is **no** pytest suite; don't invent one to look like success.
- **Local only.** Embeddings are Ollama on `http://localhost:11434/v1`. Do not
  introduce a hosted embedding endpoint or any cloud call.
- **Ollama is single-tenant per request.** Ingest and search are serial by design;
  don't parallelize embedding calls "for speed".
- **The metadata contract is load-bearing.** Every chunk carries
  `absolute_path`, `start_index`, `chunk_index`, `source`, `language`. Stage 2
  depends on `absolute_path` + `start_index` to find the file and offset.
  Never drop or rename them when touching the ingest code.
- **`db/` is the E2E artifact** (a populated ~7.4 MB Chroma store). Treat it as
  generated (re-runnable) and keep it **out of git**, but don't casually wipe it
  mid-session — that's your working state.

## Deliberate choices — do NOT "fix" these

- **Two stages are the point.** Don't collapse this into a single
  `similarity_search`. Its whole value is stage 2 returning a *complete* function
  or class.
- **Language-aware chunking** (`RecursiveCharacterTextSplitter.from_language(PYTHON)`)
  over naive splitting — chosen deliberately. `test_manual_embedding.py` is where
  the two are compared; keep it as the reference.
- **`add_start_index=True`** is what makes stage 2 possible. Removing "redundant"
  splitter options breaks the bridge.
- **Hard-coded Ollama config (no `.env`)** is a PoC trade-off. Accept it; adding a
  config layer is a different task.
- **`test_manual_embedding.py` is a throwaway probe** — it prints and writes
  nothing to the store. Do not wire it into the pipeline or make it "real".
- **`rag_intro` / `rag-od` entry points** only print scaffold boilerplate. The
  real workhorses are the `test_*.py` scripts. Don't "fix" `pyproject.toml` by
  pointing it at a `main()` that doesn't exist.
- **Binary payloads are skipped on ingest** (`UnicodeDecodeError`/`OSError` →
  `continue`). Weights and `.bin` model files are corpus, not code. Keep that.
- **Stage-2 fallbacks** (character window → module header) exist so config
  modules return *something*. Don't "simplify" stage 2 to only the happy path.

## Known quirks

- **`pypdf>=6.20.1` is an unused leftover** from scaffolding — no script imports
  it. (Likewise `cryptography`, almost certainly transitive. Leave both alone.)
- **No `.env` / `.env.example`.** All configuration is hard-coded in the scripts.
- **The corpus is a vendored toolkit** under
  `src/rag_for_code/assets/object-detection/` — it ships its own README, tests,
  model servers, and (on disk) credentials + weights. It is the *data*, not a
  dependency of this package.

## Do NOT commit

The remote is a **public GitHub repo** (`mpolinowski/rag-experiments`). These
sensitive/generated files currently sit on disk **untracked** — never `git add -A`
them. `.gitignore` now covers them, but the rule stands:

- `assets/object-detection/.my.cnf` — **MySQL credentials**
- `assets/object-detection/login` — token/credential file
- `assets/object-detection/face_recognition/**/*.npy` — **biometric face embeddings**
- `assets/object-detection/**/SmolVLM*-Observer-8bit/*.bin`, and all other
  model weights (`.bin` / `.onnx` / `.pt` / `.onnx` / `.safetensors`)
- `src/rag_for_code/db/` — the generated vector store
- `.venv/` — the environment

If you're adding files, check they aren't any of the above before staging.
