# RAG for Code — Semantic Search over a Commented Codebase

A self-contained RAG PoC that proves a **two-stage retrieval** pattern for code:
given a large, docstring-annotated codebase, a natural-language question should
retrieve the *right code* **and** the *complete enclosing function or class* —
so a coding agent gets a usable implementation, not a ~1000-character slice.

Built on the same stack as the sibling PoCs: **LangChain 1.x**, **ChromaDB**,
and **local Ollama** embeddings. No cloud LLM calls.

![RAG for Code architecture](./rag_for_code_architecture.png)

## How it works

```text
                       INGEST (test_object_detection_ingestion.py)

  assets/object-detection/**/*.py  +  README.md  +  Dockerfile
                        |
                        v
        RecursiveCharacterTextSplitter.from_language("python")
                        |   [chunk 1000 / overlap 150 / add_start_index]
                        v
        qwen3-embedding:0.6b  (local Ollama, OpenAI-compatible API)
                        |
                        v
          Chroma collection "object_detection"   (persisted under db/)
                        |
     +------------------+------------------------------------------------+
     |                                                          |
     v                                                          v
   SEARCH (test_rag_retrieval.py)                      PROBE (test_manual_embedding.py)
     |                                                          |
 natural-language query                              "does the chunker + embedding
     |                                                  model behave as expected?"
     v                                                          |
  stage 1: vector search over chunks                            |
   (top-k, metadata: absolute_path + start_index)               |
     |                                                          v
     v                                                     (prints only)
  stage 2: PARENT-DOCUMENT EXPANSION
     |   AST -> smallest enclosing def/class
     |   around hit.start_index  [fallback: char window, 12k cap]
     v
  complete function / class  ->  the unit a coding agent actually needs
```

The corpus is a real, commented edge-perception toolkit (face recognition, ANPR
plate OCR, SmolVLM2 scene observation, motion detection, YOLO object detection)
vendored under `src/rag_for_code/assets/object-detection/`. It is deliberately
challenging: multi-file, many acronyms, and it has module/function **docstrings**
added to test whether good documentation makes the right sections retrievable.

## Setup

Prereqs:

- Python **3.14+** — the env is a `uv` venv (`.venv`, Python 3.14.7).
- [Ollama](https://ollama.com/) with the embedding model pulled:

  ```bash
  ollama pull qwen3-embedding:0.6b
  ```

Install the package:

```bash
cd rag_for_code
uv sync
```

The embedding endpoint and model are **hard-coded** in the scripts to
`http://localhost:11434/v1` / `qwen3-embedding:0.6b` — there is no `.env` to edit.
(Changing the model or host means editing `test_object_detection_ingestion.py`
and `test_rag_retrieval.py`, which both build the same embeddings object.)

## Usage

All scripts run in the `uv` venv (LangChain/Chroma live there, not system
`python3`):

```bash
# 1. Rebuild the Chroma index from the codebase, then run the 8 fixed
#    natural-language retrieval probes against it.
.venv/bin/python src/rag_for_code/test_object_detection_ingestion.py

# 2. Query the populated index, stage-1 vector search + stage-2 parent expansion.
.venv/bin/python src/rag_for_code/test_rag_retrieval.py

# 3. Throwaway probe: compare language-aware vs naive chunking and sanity-check
#    the embedding model on a known motion-detection snippet. Prints only.
.venv/bin/python src/rag_for_code/test_manual_embedding.py
```

`rag-od` / `rag_intro` (the console entry points in `pyproject.toml`) only print
scaffold boilerplate — the real workhorses are the three `test_*.py` scripts above.

## Two-stage retrieval: the actual point of this PoC

* **Stage 1 — chunk search.** Embed the natural-language query with the same
  model and `similarity_search(k)` over the chunks. The hit's metadata carries
  `absolute_path` and `start_index` (set at ingest via `add_start_index=True`).
* **Stage 2 — parent-document expansion.** Parse the owning file with `ast`, find
  the **smallest enclosing `def`/`async def`/`class`** whose line range
  contains the hit's `start_index`, and return that whole block. If there is no
  enclosing function/class (e.g. a config or constants module), it falls back to
  a character window around the hit, then to a module header. The returned
  context is capped at `MAX_CONTEXT_CHARS = 12_000` so it stays LLM-sized.

This is the difference between "here is a snippet near your answer" and "here is
the complete function that implements your answer" — the unit a coding agent can
actually reason about and edit.

## Retrieval probes (this PoC's "tests")

`test_object_detection_ingestion.py` embeds a fixed set of 8 natural-language
questions and ranks the `top-5` chunks for each — the test oracle for "does the
codebase retrieve well?". The corpus has module and function docstrings added to
verify that good documentation actually surfaces the right sections:

1. How are incoming jobs picked up and queued in the pipeline?
2. How is motion in alarm videos detected before object detection runs?
3. How does the YOLO object-detection model server talk to clients over Redis?
4. How is the face-recognition model trained and where is it stored?
5. How does the plate OCR model server return the plate text?
6. How is the VLM scene description for an alarm generated?
7. How are detection results committed to the database after object detection?
8. What happens when a model server doesn't respond within the timeout?

## Guarantees & edge cases

- **Local only.** Embeddings run on Ollama; nothing leaves the machine.
- **Idempotent.** Re-running ingestion re-chunks and re-embeds into the same
  collection; Chroma persists under `src/rag_for_code/db/object_detection/`.
- **Binary-safe ingest.** Files that fail `read_text` (model weights, `.bin`s)
  are skipped, not crashed on.
- **Never empty.** Stage-2 always returns *something* (function, window, or
  module header), and it is bounded at 12k chars.

## Known quirks

- **No config layer.** The Ollama endpoint + model are hard-coded; there is no
  `.env`/`.env.example`. Acceptable for a PoC, not for a service.
- **`pypdf>=6.20.1` is a leftover** — no script in this package imports it.
- **No pytest suite.** The quality gate is the retrieval probes + the manual
  embedding probe, not unit tests.
- **`db/` is a generated 7.4 MB artifact**, not a fixture — re-run ingestion to
  rebuild it, and don't `git add` it (see `AGENTS.md`).

## What this PoC is *not*

It stops at **grounding**: it retrieves and expands to the right code. It does
*not* generate an answer with an LLM — that's the sibling `rag_for_invoices`
agent's job. The output here is the high-quality context you would hand to a
coding agent.
