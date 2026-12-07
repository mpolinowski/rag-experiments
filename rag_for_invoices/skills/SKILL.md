---
name: rag-for-invoices
description: "Use when working on the rag_for_invoices system (invoice OCR ingestion, RAG retrieval, A/B testing, or the answer-verification gates) — the map of specialized sub-skills and which one to fetch for the task at hand."
---

# rag_for_invoices — skill map

One system, three task surfaces plus a cross-cutting gate stack. Don't act from this file alone — **fetch the sub-skill that matches the task before doing it.** A sub-skill carries the grounded contract, the exact knobs/ranges, and the ground rules the code enforces; this index only routes you.

This index exists because the source of the knowledge (AGENTS.md) is one monolith. Splitting it into small, independently-tracked skills means each area can be versioned, A/B-labelled, and retrieved on demand — the same way the system already does it with prompts.

## Sub-skills — fetch the one you need

| Fetch this Langfuse skill | Use it when |
|---|---|
| `rag-ingestion-ocr` | OCR is missing, wrong, or low-scoring on an image — the preprocessing knobs the agent may adjust, the best-of-4 retry policy, and what each failure signature means. |
| `rag-retrieval` | Answering "which invoice / what value / list them" — the `bm25 → vector → ground truth` contract and the no-invention rules. |
| `rag-ab-testing` | Setting up prompt/skill variants, running them through the gold dataset, reading the results, and writing the quality recap for the user. |

**Each sub-skill is an *independent* Langfuse skill** — its own name, version, and its own `production` / `staging` / `testing` labels, so it's versioned and A/B-resolved **independently of the prompts**: a drawn run can serve `rag-retrieval` under its `staging` canary while the prompts stay on `production`, and any skill can be pinned to the `testing` golden arm for scoring. There is no Langfuse parent-child type; the main→sub link is a **name convention**: this index lists the sub-skill *names*, and the agent fetches one by name when it needs that specialization.

## The three surfaces (what the agent needs to know up front)

1. **OCR ingestion** — inbox image → best-of-4 preprocessing+extraction → scored → SQLite row + BM25 text + Chroma chunks. Adjustable knobs: `clahe_clip`, `clahe_tile`, `sharpen_strength`.
2. **RAG retrieval** — answer a question strictly from tool returns: `query_invoices` (structured facts) → `bm25_search` (first) → `vector_search` (fallback) → `get_ground_truth` (answer source). Never invent.
3. **A/B testing** — label a *full* variant (`production` / `staging` / `testing`), run it as one unit against the gold set, compare hit rates per prompt/skill.

## Cross-cutting gates (P4–P5) — not a surface, a spine

Every answer passes deterministic gates before it ships: daily budget, query
safety (NeMo Guardrails — fails **closed** on the chat seam, open on ingestion),
step/time/length caps, output safety, and — since P5 — **answer grounding**
(`grounding.verify_answer` checks invoice numbers and amounts against the SQL
store; **off by default**, `GROUNDING_ENABLED=false`, enabled on evidence via
`evaluate.py`'s `N/M grounded`). Every verdict lands in the `gate_events` audit
table. Operational detail: `RUNBOOK.md`; residual defects: `MISSION_NEXT.md`.

## Fail-soft (applies to every skill and prompt here)

Every skill and prompt **degrades to a hardcoded fallback** when Langfuse is absent, unreachable, or the label is missing — the system behaves identically offline. A skill fetch must **never** hard-fail a run. The presence gate guarantees a "variant" only scores when *all* items under that label are present (no silent partial mixes).

Skills version the same way prompts do: the same Langfuse labels, the same fail-soft chain to the local `skills/` floors, and their own A/B (R3) via `run_prompt_test(skills=True)` — see `skills/ab-testing/SKILL.md`.
