---
name: rag-ab-testing
description: "Use when setting up prompt/skill variants, running them through the gold dataset, or writing the quality recap for the user."
---

# A/B testing (prompts today; + skills per MISSION_LF.md)

The repo is **Langfuse-first, no-git**: versioning lives in Langfuse (prompt + skill versions + labels), not in branches. A/B works by tagging a **full** variant under shared labels, running that tagged set as **one unit** against a small gold dataset, then comparing — a single untagged prompt is a silent partial mix, so the harness refuses to score it.

## The labels

- **`production`** — what ships. Because the fallback is hardcoded, `production` **always runs**, even with Langfuse off (then it silently uses the built-in fallbacks — a valid configuration).
- **`testing`** — the candidate you're evaluating.
- **`staging`** — (optional) a second candidate.

Split: `LANGFUSE_AB_RATIO` (default 0.5) allocates agent traffic. **One label is drawn per *run*** (not per prompt/skill) via `run_scope()` — that's what makes a run an atomic unit and the test meaningful. No env-var override for the pin; the label comes from `run_scope` alone.

## The presence gate (how a variant becomes valid)

A `testing`/`staging` variant **only runs when every** name in `prompt_names()` — today `system`, `retrieval-guidance`, `extraction-json`, `extraction-md` — carries that label. If even one is missing, the run would be a **silent partial mix** and its score is meaningless, so the harness **skips it as `N/A`** and reports exactly which items are missing. **Non-blocking:** the caller always gets a usable response.

> When skills join (see `MISSION_LF.md`), the same gate extends to `skill_names()` so a mixed skill set can't be scored either.

## How to run it

Two equivalent entry points:

- **MCP tool — preferred:** `run_prompt_test()`. Loads the gold dataset (Langfuse dataset **`ab-gold-dataset`** first, else local **`tests/ab_dataset.jsonl`**), runs `production` + any fully-present `testing`/`staging`, returns:
  ```json
  {"experiment":"ab-test","dataset_source":"…",
   "production":{"hits":"int","total":"int","errors":[…],"results":[…]},
   "testing":{"hits":"…"} | {"status":"na","missing_prompts":[…]},
   "staging":{"…"},"tested":[…],"summary":"one line"}
  ```
- **Local CLI:** `uv run python evaluate.py --label testing` (or `--label production`). The `--label` here pins **one** variant explicitly; it is *not* the ratio sampler (that's `LANGFUSE_AB_RATIO` for live agent traffic).

## How to read a result

- `hits` / `total` per variant = the **hit rate** (a "hit" = the expected value is present in the response).
- The per-prompt breakdown lives in `results[]`. **Report it per prompt and per variant**, e.g. `system: 4/5 (80%)`, `extraction-json: 5/5 (100%)` — then the overall score, one line.
- **Don't average across prompts** and call it "the model improved" — say **which** prompt/skill moved.

## The structured response to the user (P7 contract)

Lead with: does the candidate (`testing`) beat `production`, per prompt/skill? Then the per-prompt hit rates, the `dataset_source` (Langfuse vs local JSONL), which variants were `N/A` + why (the missing items), and **one recommendation** (promote / not yet / needs more gold examples). Be honest about confidence: one variant on a small gold set is a **signal, not a verdict** — name that.

## Fail-soft + offline ground rules

- Every Langfuse call is wrapped in try/except; a missing/unreachable Langfuse degrades to the hardcoded fallbacks — **never** aborts a run.
- Tests stay **fully offline**: fake Langfuse clients, in-memory stores, mocked OCR + local fake embeddings. **Never** write a test that calls the real LLM, the real Langfuse, or Ollama (AGENTS.md).
- Credentials live in `.env` (`LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`, read-protected) — **never print or commit** them.

## Related

`langfuse_integration.py` (`run_scope`, label A/B, `prompt_exists`, `get_dataset_items`), `evaluate.py`, `server.py` (`run_prompt_test`), `prompts.py` (`prompt_names`). The skills-side mirror plan lives in **`MISSION_LF.md`**.
