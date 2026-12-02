# REPORT.md — Skill management in Langfuse (MISSION_LF.md)

What shipped, what didn't, and why. Spec: `MISSION_LF.md`. All of the
unimplemented items are *conscientious deferrals or deliberate deviations*,
not gaps in the mirror itself — the Langfuse-first skill plumbing, the
fail-soft contract, and the offline test suite are all in place.

## What was implemented

### §2 — `skills.py` (the `prompts.py` mirror)

3-skill registry with call-time resolution, same shape as `prompts.py`:

```
env var (SKILL_*)  >  Langfuse skill registry  >  local skills/<dir>/SKILL.md
```

- Registry: `rag-retrieval`, `rag-ingestion-ocr`, `rag-ab-testing`
  (one entry per Langfuse skill; the stable names in §1).
- Resolution order is identical to the prompt side: a non-blank env var
  always wins (local override without touching Langfuse), then the
  Langfuse skill registry via `lf.skill_text(..., fallback_text=<local
  SKILL.md body>)`, then the local file. `_local_text` degrades unreadable
  files to `""` rather than raising — a skill is guidance text, and
  failing a question over it is error-masking in reverse.
- Public surface: `skill_names()`, `skill_specs()`, `local_skill_text(name)`
  (the explicit-fallback seam — no env/Langfuse at all), per-skill
  accessors (`skill_retrieval()`, `skill_ingestion_ocr()`,
  `skill_ab_testing()`) and `get_skill(name)`.
- `skills.py` never touches the network itself; the Langfuse path is
  fail-soft at the seam.

### §1/§3 — skill seams in `langfuse_integration.py`

Faithful mirror of the prompt seams, all fail-soft, all cached:

- `skill_text(name, label=None, fallback_text="")` — the
  `prompt_text`/`skill_md_with_config` equivalent. The unlabeled path
  honors `run_scope`'s draw: it tries the run's label per name and
  degrades to `production`, then `fallback_text` — exactly the
  per-name-staged-degradation the spec's §4/§5 depend on.
- `skill_exists(name, label)` — the `prompt_exists` presence probe.
  Deliberately touches **neither** the success nor the failure cache, so
  probing presence never poisons in-flight fetches (proven by test).
- `_extract_skill_md(files)` — the "assemble a skill's files into one md"
  delta (§3), in the single-file shape: prefer `SKILL.md`, else the first
  file with inlined content, else raise (caught by the fail-soft seams).
- Caching: reuses the shared success/failure TTL maps (success 60s,
  failure 30s) instead of a parallel skill-specific map — see §"Deviations"
  on `config.skill_cache_ttl`.
- `reset()` clears everything the way it always did.

### §4 — consumption at the agent seam (option (a), per the choice in spec §6.4)

- `agent.build_agent(skills_label=None)` — when set (R3 harness arm),
  resolves the `rag-retrieval` skill text under **exactly** that label
  (an explicit pin, never a draw) inside the caller's `lf.run_scope`,
  appends it to `system_prompt()` as base + `"\n\n"` + body, with the
  local `skills/retrieval/SKILL.md` body as fallback. An empty/blank
  resolved body is **not** appended (a trailing newline pair would count
  as "served", which it was not). `skills_label=None` keeps the prompt
  byte-identical and the skill seam is never even consulted.
- `agent.chat(skills_label=None)` threads the pin straight into
  `build_agent`; the A/B draw of prompt labels is unaffected.
- `evaluate.run_variant(..., skills_label=None)` passes it through to
  `agent.chat` per row, with guardrails scoped off for the harness run
  (as already the case for prompts).

### §5 — presence gate extends to skills (the P7 rule)

In `server.py`, the classic R1/R2 path is unchanged and the new R3 path
`run_prompt_test(skills=True)` runs `_run_skill_gold_ab()`:

1. **Prompt pin** — first label in `(production, testing, staging)`
   that has ALL prompts present. A degraded pin would make the arms differ
   in things R3 isn't measuring, so a pin failure is the **only**
   zero-run shape: `{"status": "aborted", "reason": "no fully-present
   prompt label …"}`.
2. **Per-arm gate** — the `production` arm **always runs**; a skill
   without a `production` version (or a Langfuse outage) degrades to that
   skill's local `skills/` fallback text. A valid config, not an error.
   The `staging` arm runs **only if every registered skill** carries a
   `staging` version; otherwise it's reported as
   `{"status": "na", "missing_skills": [...], "prompt": <pin>}` and
   production still runs.
3. **Arms** — both scored under the SAME pinned prompt label and the SAME
   rows; `skills_label=<arm>` is the only difference each arm sees.
   Each ran arm returns `served_skills: {"rag-retrieval": <exact text>}`
   as the **causality marker** — the response itself proves what text
   each arm ran under.
4. **Summary** — `tested` lists arms without a `status` key; a
   half-staging registry reads as "staging N/A (staging missing for: …)".
   Non-blocking, always returns a response — as the spec requires.

### §7 — env additions

Per-skill env overrides, same shape as `PROMPT_*_FALLBACK`:
`SKILL_RAG_RETRIEVAL`, `SKILL_RAG_INGESTION_OCR`,
`SKILL_RAG_AB_TESTING`. `LANGFUSE_AB_RATIO` is reused, unchanged.
No label-pin env var was added (the R3 pin is derived from presence,
not from env — consistent with the existing prompt rule).

### §6.7 — offline tests (mirror of the prompt test coverage)

Every one of the spec's §6.7 bullets is covered:

- resolution order (env → Langfuse label → local file) — `test_skills.py`
  + `test_langfuse.py`
- `skill_exists` true/false and cache-cleanliness — `test_langfuse.py`
- single-file assembly and blank-content failure — `test_langfuse.py`
- presence gate: staging-arm `na` with missing skill, production-arm
  still running; pin failure aborting with zero runs — `test_mcp_server.py`
- cache TTL hit (single registry hit) and miss (failure cached, no
  re-probe) — `test_langfuse.py`
- `build_agent` prompt injection and `chat` threading — `test_agent.py`
- default-run isolation (R1/R2 path never touches a skill seam) —
  `test_mcp_server.py`

Full result: **318 passed, 0 failed, ~68s, fully offline** (conftest
still strips Langfuse keys and disables guardrails; no Ollama/Langfuse
calls anywhere in the suite).

## What was not implemented, and why

### §3 multi-file assembly — deferred by the spec's own decision

Spec §3 says "start single-file; split a skill into real sub-files only
when a skill genuinely grows a supporting document. The API already
carries `files`; the assembler is the only thing that has to change."
So `_extract_skill_md` handles the single-file shape (prefer
`SKILL.md`, else first-file-with-content) and the multi-file renderer
(assembly into `## <path>` headings) is **not** written. The seam is in
place; adding the renderer is a local change in one function.

### §6.6 migration script — not written

The migration script (`create_version` → `set_labels` → verify) would
automate a round-trip that **hasn't been verified** yet
(spec §8 "Unverified — confirm before step 6"). Writing it would burn in
an unconfirmed payload shape and a possibly-rejected label convention.
Provisioning the three skills in Langfuse is a manual one-time step
(UI or `hf`/`langfuse` CLI) until the round-trip check is run in a
scratch project.

### §8 — the unverified seam (honest status)

`langfuse.get_client().api.skills` is a `SkillsClient`, and
`get(include_content=true)` is what the whole skill path reads from —
that is the one live seam. The **write/mutation** endpoints
(`create_version`, `set_labels`, `delete_version`) and the exact
`SkillFile` payload shape (path→content vs content-only, and whether
`get(include_content=true)` returns rendered text or raw file bytes)
**remain unverified**. This is a scratch-project check, out of scope for
the offline test suite by design.

### §9 — follow-ups (out of scope, noted for the record)

- Bundling `skills/` with the `pyproject`/wheel (fallbacks still plain
  files read at runtime).
- A `{path: content}` client helper once multi-file is needed.
- A server-side `related:` frontmatter field so the main→sub link becomes
  data instead of name-convention.
- A "skill coverage" recap: how many gold rows exercised each sub-skill.

## Deviations from the spec (deliberate, not accidental)

- **Tool name**: `run_prompt_test(skills=False)` kept — the spec's §5
  suggested a rename to `run_ab_test`. Renaming a tool that already has
  callers and MCP history is a higher cost than adding a flag, and the
  existing `run_prompt_test(skills=False)` path is byte-compat with
  today's behavior.
- **Main `rag-for-invoices` index skill**: not a registry entry.
  `skills/SKILL.md` (the main→sub pointer) exists on disk and is read as
  a file, but the registry — which the presence gate and `served_skills`
  both key on — is exactly the 3 sub-skills. The index is a pointer;
  A/B-labeling it adds nothing R3 consumes, and including it in the gate
  would make `na` reporting name a skill that isn't scored.
- **`config.skill_cache_ttl` / `LANGFUSE_SKILL_CACHE_TTL_SECONDS`**:
  not added. The skill path reuses the existing (single) TTL map for
  both success and failure; a second TTL field with no distinct meaning
  would be a config surface with no behavior behind it.
- **R3 pin mechanism**: the pin (which label to score under) is chosen by
  the prompt-presence gate and carried through as an explicit
  `skills_label` argument down to `build_agent`. It is *not* a
  `run_scope` draw — R3 needs the SAME label for both arms, which a
  per-run distribution draw cannot guarantee.
- **Seam naming**: `skill_text` / `skill_exists` instead of the spec's
  `skill_md_with_config` / `skill_exists` — same contract, shorter name,
  and `skill_text` makes explicit it returns a string (not a config
  dict) which is what the mirror is.

## What is ready to use

- `uv run pytest` → 318 passed, fully offline.
- `run_prompt_test(skills=True)` → R3 gold A/B, always returns a response
  (aborted with a clear reason, or one/two arms ran with `served_skills`
  proving what each arm scored under).
- `agent.chat(skills_label="staging")` → the arm's `rag-retrieval` text
  resolved under that label appended to the system prompt.
- `skills.skill_retrieval()` / `get_skill("rag-retrieval")` → resolved
  skill markdown, env → Langfuse → local, fail-soft.
