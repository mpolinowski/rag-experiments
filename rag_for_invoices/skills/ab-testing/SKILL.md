---
name: rag-ab-testing
description: "Use when setting up prompt/skill variants, running them through the gold dataset, or writing the quality recap for the user."
---

# A/B testing (prompts and skills)

Variant management is **Langfuse-first**: prompt and skill versions + labels live in Langfuse; the repo keeps the hardcoded floors (what `production` degrades to), not branches. A/B works by tagging a **full** variant under shared labels, running that tagged set as **one unit** against a small gold dataset, then comparing — a single untagged prompt is a silent partial mix, so the harness refuses to score it.

## The labels

- **`production`** — what ships. Because the fallback is hardcoded, `production` **always runs**, even with Langfuse off (then it silently uses the built-in fallbacks — a valid configuration). It's the floor for every name.
- **`staging`** — the **live-traffic canary**. The A/B **draw** serves a run the `staging` variants and degrades *per name* to `production` whenever that name has no `staging` version. This is what the ratio turns up and down.
- **`testing`** — the **pin-only golden arm**. It is *never* part of the live-traffic draw; you reach it only by an explicit pin — `run_scope("testing")`, `agent.chat(label="testing")`, or the CLI `evaluate.py --order testing`. This is the arm the harness scores.

The **draw**: `LANGFUSE_AB_RATIO` (default 0.5) is the fraction of *drawn runs* served the `staging` canary; the rest get `production`. **One label is drawn per *run*** (not per prompt/skill) via `run_scope()` — that's what makes a run an atomic unit and the test meaningful — and a drawn run never leaves `production`/`staging` and never reaches the fallback. `testing` is off the draw entirely: pinning it is an explicit choice, not a coin flip, and there is no env-var equivalent.

## The presence gate (how a variant becomes valid)

A `testing`/`staging` variant **only runs when every** name in `prompt_names()` — today `system`, `retrieval-guidance`, `extraction-json`, `extraction-md` — carries that label. If even one is missing, the run would be a **silent partial mix** and its score is meaningless, so the harness **skips it as `N/A`** and reports exactly which items are missing. **Non-blocking:** the caller always gets a usable response.

> The skills arm (R3) has its own analogue: the **staging** skill arm runs only when the **injected** skill (exactly one — `skills.injection_skill_names()`, the text that actually reaches the system prompt; a non-injected skill can't confound an arm, so it isn't gated) carries a `staging` version, and the **prompt pin** must be a label with all four prompts present. Otherwise the response carries `missing_skills` / `aborted` — never a scored partial mix.

## How to run it

**MCP tool `run_prompt_test(skills=…)`** — one switch, two A/Bs. Both modes load the gold dataset (Langfuse dataset **`ab-gold-dataset`** first, else local **`tests/ab_dataset.jsonl`**).

- **`run_prompt_test(skills=False)`** — the R1/R2 **prompt** A/B (the default). Runs `production` + any fully-present `testing`/`staging`:
  ```json
  {"experiment":"ab-test","dataset_source":"…",
   "production":{"hits":int,"total":int,"errors":[…],"results":[…]},
   "testing":{"hits":…} | {"status":"na","missing_prompts":[…]},
   "staging":{"hits":…} | {"status":"na","missing_prompts":[…]},
   "tested":["production"],"summary":"one line"}
  ```
- **`run_prompt_test(skills=True)`** — the R3 **skills** A/B: `production` vs `staging` with the **skill text as the only variable**. The prompt label is **pinned** to the first label (in `production` → `testing` → `staging` order) where **all four** prompts are present — a pin that would have to degrade any name per prompt is refused, zero runs: `{"status":"aborted","reason":"no fully-present prompt label to pin — …"}` (a per-name-degraded pin would make the arms differ in more than the skill, which is R3's only variable). Arms run tagged `ab-test-production` / `ab-test-staging`; the **staging** arm is gated on the injected skill (see the presence-gate note above) and each arm that ran carries its own causal evidence:
  ```json
  {"experiment":"ab-test","dataset_source":"…","prompt":"<pin>",
   "production":{"hits":int,"total":int,"errors":[…],"results":[…],
                 "served_skills":{"rag-retrieval":"<exact skill text>"}},
   "staging":{"hits":…,"served_skills":{"rag-retrieval":"…"}}
            | {"status":"na","missing_skills":[…],"prompt":"<pin>"},
   "tested":["production","staging"],"summary":"one line"}
  ```
  `served_skills` is the exact text each arm's system prompt was built with — the response itself proves what text each arm scored under; don't assume.
- **Local CLI** (prompt A/B only): `uv run python evaluate.py --order testing` — `--order` names the variant order explicitly (default `production,testing`); it is *not* the ratio sampler (that's `LANGFUSE_AB_RATIO`, live agent traffic). Guardrails are **off** by default on the CLI (`--rails-on` flips them). The skills A/B is MCP-only — there is no `--skills` flag.

## How to read a result

- `hits` / `total` per variant = the **hit rate** (a "hit" = the expected value is present in the response).
- The per-prompt breakdown lives in `results[]`. **Report it per prompt and per variant**, e.g. `system: 4/5 (80%)`, `extraction-json: 5/5 (100%)` — then the overall score, one line.
- **Don't average across prompts** and call it "the model improved" — say **which** prompt/skill moved.

## The structured response to the user (P7 contract)

Lead with: does a candidate arm (`testing` and/or `staging`) beat `production`, per prompt/skill? Then the per-prompt hit rates, the `dataset_source` (Langfuse vs local JSONL), which variants were `N/A` + why (the missing items), and **one recommendation** (promote / not yet / needs more gold examples). Be honest about confidence: one variant on a small gold set is a **signal, not a verdict** — name that.

## Fail-soft + offline ground rules

- Every Langfuse call is wrapped in try/except; a missing/unreachable Langfuse degrades to the hardcoded fallbacks — **never** aborts a run.
- Tests stay **fully offline**: fake Langfuse clients, in-memory stores, mocked OCR + local fake embeddings. **Never** write a test that calls the real LLM, the real Langfuse, or Ollama (AGENTS.md).
- Credentials live in `.env` (`LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`, read-protected) — **never print or commit** them.

## Related

`langfuse_integration.py` (`run_scope`, label A/B, `prompt_exists`, `skill_exists`, `skill_text`, `get_dataset_items`), `evaluate.py` (`run_variant(skills_label=…)`), `server.py` (`run_prompt_test`, `_run_skill_gold_ab`), `prompts.py` (`prompt_names`), `skills.py` (`injection_skill_names`, `local_skill_text`).
