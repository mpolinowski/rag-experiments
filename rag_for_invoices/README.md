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

### Prompt management in Langfuse (A/B styles)

Prompts resolve at **call time**, in this order: an env var (`PROMPT_*`) > the
Langfuse registry > the hardcoded floor in `prompts.py`. The registry is the
centerpiece of this PoC: all four prompts are registered in Langfuse, and each
carries **three styles** under the `production` / `staging` / `testing` labels.
The pipeline degrades gracefully at every step — with Langfuse missing or
unreachable it silently serves the hardcoded text, so the hardcoded prompts are
the **floor**, not a bug. Two of the four are deliberately **model-locked**: the
GLM-OCR instructions are verbatim, so their three labels are identical. The
other two are the live **A/B surface**, where each label is a *different way of
writing the same retrieval contract*.

**The four registered prompts:**

| Prompt | Role | `production` style | `staging` style | `testing` style |
|---|---|---|---|---|
| `system` | the agent's role + the retrieval contract | **Prose contract** — role, then the contract as prioritized policy prose | **Step SOP** — an explicit Step 1–4 procedure to follow in order | **Role + Hard Constraints** — `# Role` / `# Procedure` / `# Hard Constraints (MUST / MUST-NOT)` |
| `retrieval-guidance` | tool mechanics appended to `system` | **Compact mechanics** — terse tool → return-shape → one gotcha bullets | **Decision tree** — an if/else routing tree + a quick-reference table | **Per-tool reference** — one self-contained section per tool (When to use / Parameters / Returns / Gotchas) |
| `extraction-json` | the JSON extraction pass | *locked* (identical) — GLM-OCR verbatim: `请按下列JSON格式输出图中信息:` | *locked* — identical | *locked* — identical |
| `extraction-md` | the markdown extraction pass | *locked* (identical) — GLM-OCR verbatim: `Text Recognition:` | *locked* — identical | *locked* — identical |

**What makes the three styles different (prompt-engineering standpoint).**
The three styles hold the *content* constant and vary three independent axes:

1. **Structure** — prose contract (production) vs. numbered SOP (staging) vs.
   sectioned role + constraints (testing): the same rules, three shapes to read
   them in.
2. **Constraint expressivity** — constraints embedded in prose (easy to skim
   past) vs. appended as conditional steps vs. explicit `MUST / MUST-NOT`
   bullets that are individually falsifiable (e.g. *"don't call
   `vector_search` when an above-cutoff bm25 hit exists"*). More explicit means
   more you can gate on, at a token cost.
3. **Token budget** — compact (guidance `production`, no section headers) vs.
   decision-table (`staging`) vs. exhaustive per-tool (`testing`, one section
   per tool). Cheapest-and-dense on one end, most-explicit-and-costly on the other.

**Why it's worth experimenting.** The Qwen answer model follows whichever
structure is clearest *to it* — and you can't know that by reading the prompt,
only by running it. So the PoC A/Bs the three paradigms on the small gold set
(`run_prompt_test` / `evaluate.py --label …`) and reads the **per-label** hit
rate: `production` is the pinned incumbent (and because the hardcoded floor is
the production-style text, fail-soft never diverges from it), `staging` is the
live-traffic canary you promote or roll back, and `testing` is the new structure
you're evaluating before it may become production. Three styles = three
hypotheses about how to phrase the same contract so a real model actually obeys it.

### Skill management in Langfuse (A/B styles)

Prompts are already in Langfuse; **skills aren't yet.** This is the skills-side
mirror of the PoC: the three local skills (`rag-retrieval`,
`rag-ingestion-ocr`, `rag-ab-testing`) expressed in the **same three styles**
the prompts use, so a skill can be A/B'd exactly the way a prompt is. Each style
below is ready to be created in Langfuse as the matching `production` /
`staging` / `testing` label for that skill name.

**The three skills, as three styles:**

| Skill | `production` style | `staging` style | `testing` style |
|---|---|---|---|
| `rag-retrieval` | **Prose contract** — the priority-order contract + rules as flowing policy | **Step SOP** — classify → first search → escalate → fetch & answer | **Role + Hard Constraints** — `# Role` / `# Procedure` / `# Hard Constraints` |
| `rag-ingestion-ocr` | **Prose contract** — best-of-4 flow + tunable knobs as policy | **Step SOP** — run → read hint → nudge one knob → finalize | **Role + Hard Constraints** — the bounded cycle + MUST/MUST-NOT rules |
| `rag-ab-testing` | **Prose contract** — the full-tagged-set rule + labels as policy | **Step SOP** — build full variant → pick arm → run → read recap | **Role + Hard Constraints** — the "never score a partial mix" gate |

> **Why three styles, for skills too.** Same logic as prompts, applied to
> *behavior instead of prose*: the three styles are three hypotheses about how
> to phrase a contract so the model *acts* on it — prose policy, procedural SOP,
> or falsifiable constraints. Skill A/B reuses the prompt machinery: the presence
> gate extends to `skill_names()`, the draw serves a **full tagged skill set**,
> and `production` always runs (it degrades to the bundled skill file, so
> fail-soft holds). The only new surface is that the *variant* is a skill body,
> not a prompt body.

**`rag-retrieval` — the three styles**

*`production` (prose contract):*

```text
rag-retrieval — the retrieval contract.

Answer every factual question strictly from what the tools return — never from
memory, never invented. The search tools rank rows and point at the
ground-truth row; they never compose the answer. The answer, and the fallback
decision, are yours to make.

Contract, in priority order: (1) a structured fact — a date/range, a
vendor/customer name, or an extraction status — calls query_invoices before
anything else, because exact-field filtering outranks relevance (an invoice
*number* is the exception: no number filter exists, so a number-anchored
question goes straight to bm25_search). (2) otherwise start with the query as
distinctive nouns — bm25_search(query); an above-cutoff hit is decisive.
(3) escalate to vector_search only when bm25_search returned no above-cutoff
hit — never run both when the cutoff is met; empty hits means the corpus lacks
the token, not that the row is missing. (4) pick one row, call
get_ground_truth(row_id), and answer strictly from its data.

Rules: never invent a value (if a field is the literal "ERROR", quote it
verbatim and report it missing — do not repair, guess, or substitute); keep
invoices separate (no blending, no merge/sum/average unless the user explicitly
asks, then name the invoices included); quote stored values exactly as stored
(currency, decimals, date format) and name the invoice_number of each; use raw
files only when the structured fields lack the answer; zero rows / empty hits is
a normal "no such invoice", not an error.
```

*`staging` (step SOP):*

```text
rag-retrieval — step by step.

Step 1 — Classify the question. A date/range, a vendor or customer name, or an
extraction status makes it structured. An invoice number makes it
number-anchored. Otherwise it is free-text.
Step 2 — First search. Structured  → query_invoices(...). Number-anchored or
free-text  → bm25_search(query), using the distinctive nouns only.
Step 3 — Escalate only if needed. If bm25_search has no above-cutoff hit, call
vector_search(query). Never run both when the cutoff is met.
Step 4 — Fetch and answer. Call get_ground_truth(row_id); answer only from its
data; name the invoice_number of every invoice you answer about.

Do this: quote stored values exactly as stored. Keep invoices separate. Quote an
"ERROR" field verbatim and mark it missing.
Don't do this: invent a value. Blend fields across invoices. Run bm25 and
vector together when a cutoff hit exists.
```

*`testing` (role + hard constraints):*

```text
# Role
You answer invoice questions strictly from tool results in this conversation.
You have no other knowledge, and you never invent anything.

# Procedure
1. A structured fact (date/range, vendor or customer name, extraction status) →
   query_invoices first. Exception: an invoice number → bm25_search.
2. Otherwise bm25_search(query) with the distinctive nouns; an above-cutoff hit
   wins.
3. Only when bm25_search has no above-cutoff hit → vector_search(query).
4. get_ground_truth(row_id) → answer only from its data; name the invoice_number.

# Hard Constraints
You MUST NOT: invent or substitute a value; blend fields across invoices;
sum, average, or merge across invoices unless the user explicitly asks; run
bm25_search and vector_search when a bm25 cutoff hit already exists.
You MUST: quote a literal "ERROR" field verbatim and report it missing; keep
currency, decimals, and date format exactly as stored; name the invoice_number
of every invoice answered; answer in the user's language; say plainly when no
invoice matches.
```

**`rag-ingestion-ocr` — the three styles**

*`production` (prose contract):*

```text
rag-ingestion-ocr — best-of-4 extraction.

One image in, one scored extraction out. Attempt 1 runs on the baseline knobs;
if the score misses the 0.5 success threshold the agent gets a retry hint and
may nudge a knob for attempts 2–4. Changes are cumulative — an unset knob keeps
the previous attempt's value, so retries stack on attempt 1.

Only three knobs are agent-tunable. clahe_clip (1.0–4.0, default 2.0) for a flat
or low-contrast page — raise it for a washed-out page. clahe_tile (4–16 integer,
default 8) when the contrast fix is too local (tile too big) or too blotchy
(tile too small). sharpen_strength (0.0–0.8, off by default) only for blur — it
is off on purpose because sharpening amplifies sensor noise, so leave it off for
a noisy scan and start low. Everything else — downscale to a 2048 long edge,
shadow removal, deskew — is fixed by design and runs on a preprocessed copy; the
original image is never modified in place.

Quality is a deterministic [0,1] score; success needs a score of 0.5 or higher
AND no named hard check failing (line_sum_mismatch, tax_math_mismatch,
bill_from_equals_bill_to). A mid-cycle result carries a hint naming the next knob
to try; a finalized result names the winning attempt.
```

*`staging` (step SOP):*

```text
rag-ingestion-ocr — step by step.

Step 1 — Run attempt 1 on the baseline knobs. Read the score and the
failed_fields / metrics.
Step 2 — Below 0.5 (or a hard check failing) with attempts left? Read the hint.
Nudge exactly one agent-tunable knob — clahe_clip, clahe_tile, or
sharpen_strength — and re-run. An unset knob keeps its previous value (the
changes are cumulative).
Step 3 — Repeat until the score is 0.5 or higher with no hard check failing, or
the 4-attempt budget is used up — then the cycle finalizes and the best attempt
is the winner.

Tunable knobs: clahe_clip 1.0–4.0 (default 2.0) for flat/low contrast;
clahe_tile 4–16 integer (default 8) for contrast that is too local vs too
blotchy; sharpen_strength 0.0–0.8 (off by default) for blur only — it amplifies
noise.

Do this: one knob change per attempt, then re-read failed_fields / metrics.
Don't do this: invent a field to force a pass; re-run the identical config;
exceed 4 attempts.
```

*`testing` (role + hard constraints):*

```text
# Role
You improve OCR extraction quality over a bounded best-of-4 cycle. You never
invent or fake a field to force a pass.

# Procedure
1. Run attempt 1 on the baseline knobs; read the score plus failed_fields and
   metrics.
2. If the score is below 0.5 or a hard check fails and attempts remain, change
   exactly one tunable knob and re-run.
3. Stop on success (score 0.5 or higher with no hard check failing) or when the
   4-attempt budget is used up, then finalize the best attempt as the winner.

# Hard Constraints
You MUST NOT: invent or fabricate a field; change more than one knob per
attempt; re-run an identical config; exceed 4 attempts; treat a sub-threshold
score as something to fix by faking.
You MUST: quote a failed field as "ERROR" or report it missing; treat a
below-threshold result as a valid outcome; keep the original image untouched;
use only the three tunable knobs (clahe_clip 1.0–4.0, clahe_tile 4–16 integer,
sharpen_strength 0.0–0.8).
```

**`rag-ab-testing` — the three styles**

*`production` (prose contract):*

```text
rag-ab-testing — the A/B loop.

Versioning is Langfuse-first and git-free: every variant is a full tagged set,
not a single prompt. A lone untagged prompt is a silent partial mix, so the
harness refuses to score it.

Three labels carry meaning. production is what ships and always runs — because
the fallback is hardcoded, it stays valid even with Langfuse off, and it is the
floor for every name. staging is the live-traffic canary: LANGFUSE_AB_RATIO sets
the drawn share, and a run degrades per name to production whenever that name has
no staging version. testing is the pin-only golden arm: it is never part of the
draw and is reached only by an explicit pin (run_scope("testing"),
agent.chat(label="testing"), or --label testing) — that is the arm the harness
scores.

A variant only runs when every name carries the label; if even one is missing the
run would be a silent partial mix, so the harness reports it N/A naming the
missing items, and the caller still gets a usable response. Run it with the
run_prompt_test MCP tool (or evaluate.py --label), score each variant per prompt
against production, name the moving prompt, and give one honest recommendation —
a single variant on a small gold set is a signal, not a verdict.
```

*`staging` (step SOP):*

```text
rag-ab-testing — step by step.

Step 1 — Build a full variant. Every name (system, retrieval-guidance,
extraction-json, extraction-md) must carry the label; if one is missing the run
is a silent partial mix and the harness reports N/A.
Step 2 — Pick the arm. A live-traffic arm is staging (the draw). A scored arm is
testing (pinned with --label testing or run_scope("testing")).
Step 3 — Run it. run_prompt_test() loads the gold set (Langfuse ab-gold-dataset,
else tests/ab_dataset.jsonl) and returns per-variant hits / total plus the N/A
list.
Step 4 — Read it. Compare each variant to production per prompt (e.g.
system: 4/5) and give one recommendation: promote, not yet, or needs more gold.

Do this: report per prompt. Don't do this: average across prompts and call it
"the model improved"; score a partial mix; print Langfuse credentials; write a
test that calls the real Langfuse or Ollama.
```

*`testing` (role + hard constraints):*

```text
# Role
You A/B a full tagged skill or prompt variant against production on a small gold
set, and you write the honest recap. You never score a partial mix.

# Procedure
1. Ensure the variant is complete — every name carries the label; otherwise the
   harness reports it N/A (the caller still gets a usable response).
2. Run the chosen arm: staging (the live-traffic draw) or testing (pinned via
   --label testing / run_scope("testing")).
3. Load the gold set (Langfuse ab-gold-dataset, else tests/ab_dataset.jsonl) and
   return each variant's hits / total.
4. Compare each variant to production per prompt and give one recommendation:
   promote, not yet, or needs more gold.

# Hard Constraints
You MUST NOT: score a variant missing even one name; print or commit Langfuse
credentials; write a test that calls the real Langfuse or Ollama; report an
averaged "the model improved" instead of the moving prompt.
You MUST: report hit rates per prompt and name the moving prompt; state the
dataset source (Langfuse vs local); name every N/A arm with its missing items;
label one variant on a small gold set as signal, not verdict.
```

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
