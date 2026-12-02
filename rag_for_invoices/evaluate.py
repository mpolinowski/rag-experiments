#!/usr/bin/env python3
"""P8 — A/B prompt evaluation harness.

Runs the chat agent with the SAME gold question against both Langfuse
prompt variants — pinned, no coin flip — and scores the answers with
hard-match gold strings (no LLM judge, no fuzz). The point is to decide
"ship testing or keep production" with a repeatable, offline-checkable
number instead of eyeballing traces.

Usage:
    python evaluate.py                     # production first, then testing
    python evaluate.py --limit 3           # smoke run: first 3 questions
    python evaluate.py --order testing,production   # perturbed order

The gold dataset lives in ``tests/ab_dataset.jsonl`` (one JSON object per
line: ``id``, ``question``, and a ``match`` spec). Match semantics:

    "any": [...]          pass if ANY listed value appears in the answer
    "all": [[...], [...]] pass if EVERY group has at least one hit

Entry forms (case-insensitive):
    plain text            substring of the answer
    "re:<pattern>"        regular expression (applied with re.IGNORECASE)

Exit codes (mirrors rag_for_invoices.main):
    0  both variants ran — scored, even if some answers missed the gold
    1  execution failure — at least one question raised; report still printed
    2  usage error — dataset or arguments are wrong

stdout carries only the report; errors and per-question failures go to
stderr. Langfuse traces are tagged ``experiment: ab-eval`` + the variant +
the question id, and carry the question id in metadata — the verdict can
be read straight back from the dashboard.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import uuid
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "tests" / "ab_dataset.jsonl"


class UsageError(Exception):
    """Bad dataset or arguments — exits 2, no report to print."""


# --- gold dataset -----------------------------------------------------------


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """Parse and validate the JSONL gold dataset.

    Every row needs a unique ``id``, a non-blank ``question`` and a
    ``match`` with exactly one of ``any`` / ``all``. Malformed rows are
    a usage error: guessing at gold strings would corrupt the verdict.
    """
    if not path.is_file():
        raise UsageError(f"dataset not found: {path}")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise UsageError(f"{path.name}:{lineno}: invalid JSON: {exc}") from exc
        _validate_row(row, lineno)
        if row["id"] in seen:
            raise UsageError(f"{path.name}:{lineno}: duplicate question id {row['id']!r}")
        seen.add(row["id"])
        rows.append(row)
    if not rows:
        raise UsageError(f"dataset has no questions: {path}")
    return rows


def _validate_row(row: Any, lineno: int) -> None:
    if not isinstance(row, dict):
        raise UsageError(f"line {lineno}: row must be a JSON object")
    for key in ("id", "question"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise UsageError(f"line {lineno}: missing or empty {key!r}")
    match = row.get("match")
    if not isinstance(match, dict) or set(match) not in ({"any"}, {"all"}):
        raise UsageError(f"line {lineno}: match must have exactly one of 'any' / 'all'")
    _validate_groups(match["any"] if "any" in match else None, lineno, "any")
    groups = match["all"] if "all" in match else []
    if any(not isinstance(g, list) for g in groups):
        raise UsageError(f"line {lineno}: 'all' must be a list of value lists")
    for g in groups:
        _validate_groups(g, lineno, "all")


def _validate_groups(values: Any, lineno: int, where: str) -> None:
    if values is None:
        return
    if not isinstance(values, list) or not values:
        raise UsageError(f"line {lineno}: match[{where}] must be a non-empty list")
    for v in values:
        if not isinstance(v, str) or not v.strip():
            raise UsageError(f"line {lineno}: match[{where}] entries must be non-blank strings")


# --- scoring (pure — importable in tests with no agent, no Ollama) ----------


def _entry_matches(entry: str, answer: str) -> bool:
    if entry.startswith("re:"):
        return re.search(entry[3:], answer, re.IGNORECASE) is not None
    return entry.casefold() in answer.casefold()


def score_question(row: dict[str, Any], answer: str) -> bool:
    """Hard-match one gold spec against one answer. Any entry hit = pass;
    'all' requires every group to hit. Blanks never match (the dataset
    validator keeps them out)."""
    match = row["match"]
    if "any" in match:
        return any(_entry_matches(e, answer) for e in match["any"])
    return all(
        any(_entry_matches(e, answer) for e in group)
        for group in match["all"]
    )


# --- variant runs (lazy agent import: --help and dataset checks stay light) -


def run_variant(
    label: str,
    rows: list[dict[str, Any]],
    limit: int | None,
    experiment: str = "ab-eval",
    skills_label: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Ask every (up to ``limit``) gold question with the run pinned to
    ``label``. Returns (results, errors); errors are per-question
    exception messages — the run continues, the failing question counts
    against the variant, and they surface in the report and stderr.

    ``experiment`` names the trace tag / metadata axis
    (``experiment: <name>``); the CLI harness runs ``"ab-eval"`` and the
    MCP prompt-eval tool runs ``"ab-test"`` so the two kinds of runs stay
    separable in Langfuse.

    ``skills_label`` (default ``None`` = today's behavior) pins the
    ``rag-retrieval`` skill TEXT for the R3 golden A/B: both arms run under
    the SAME prompt ``label`` (pinned and identical), only the skill text
    injected into the system prompt differs per arm. It is passed straight
    through to ``agent.chat`` / ``build_agent`` — never a draw."""
    from rag_for_invoices import agent  # lazy: heavy graph imports
    from rag_for_invoices.config import load_config

    # Disable guardrails for the A/B run: the measurement should reflect
    # prompt quality, not an extra NeMo judge call on every gold question.
    # In production (agent.chat called from chat.py / server.py) the guardrails
    # are always active — this override is scoped to the evaluation harness.
    rails_off_cfg = dataclasses.replace(load_config(), rails_enabled=False)

    session = f"{experiment}-{label}-{uuid.uuid4().hex[:8]}"
    selected = rows if limit is None else rows[: max(limit, 0)]
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    for row in selected:
        qid = row["id"]
        try:
            answer = agent.chat(
                row["question"],
                session_id=session,
                label=label,
                tags=(
                    f"experiment: {experiment}",
                    f"variant: {label}",
                    f"question: {qid}",
                ),
                metadata={"experiment": experiment, "question_id": qid},
                skills_label=skills_label,
                cfg=rails_off_cfg,
            )
        except Exception as exc:  # noqa: BLE001 — report continues; see exit codes
            print(f"[{label}] {qid}: agent raised {type(exc).__name__}: {exc}", file=sys.stderr)
            errors.append(f"{label}/{qid}: {type(exc).__name__}: {exc}")
            results.append({"id": qid, "question": row["question"], "answer": None, "matched": False})
            continue
        results.append(
            {
                "id": qid,
                "question": row["question"],
                "answer": answer,
                "matched": score_question(row, answer),
            }
        )
    return results, errors


# --- report ------------------------------------------------------------------


def _snippet(text: str, width: int = 100) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def print_report(label: str, results: list[dict[str, Any]]) -> None:
    hits = sum(1 for r in results if r["matched"])
    for r in results:
        mark = "ok  " if r["matched"] else "MISS"
        line = f"  {mark} {r['id']}"
        if not r["matched"]:
            shown = _snippet(r["answer"]) if r["answer"] else "(no answer)"
            line += f"  ->  {shown}"
        print(line)
    print(f"{label}: {hits}/{len(results)} matched")


# --- main --------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="A/B evaluation: pin production/testing/staging prompts, ask gold questions, hard-match the answers.",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="gold dataset (JSONL)")
    parser.add_argument(
        "--langfuse-dataset",
        default=None,
        help="name of a Langfuse dataset to try first (falls back to --dataset)",
    )
    parser.add_argument("--limit", type=int, default=None, help="only ask the first N questions")
    parser.add_argument(
        "--order",
        default="production,testing",
        help="comma-separated variant order, e.g. 'testing,production,production' (default: production,testing)",
    )
    args = parser.parse_args(argv)

    # Load dataset: Langfuse first if --langfuse-dataset is given.
    rows: list[dict[str, Any]] | None = None
    if args.langfuse_dataset:
        from rag_for_invoices import langfuse_integration
        rows = langfuse_integration.get_dataset_items(args.langfuse_dataset)

    if rows is None:
        try:
            rows = load_dataset(args.dataset)
        except UsageError as exc:
            print(f"usage error: {exc}", file=sys.stderr)
            return 2
    if args.limit is not None and args.limit < 1:
        print("usage error: --limit must be >= 1", file=sys.stderr)
        return 2
    order = [v.strip() for v in args.order.split(",") if v.strip()]
    valid_labels = {"production", "testing", "staging"}
    if len(order) != len(set(order)) or not set(order) <= valid_labels or "production" not in order:
        print(
            f"usage error: --order needs 'production' plus any of testing/staging "
            f"(no duplicates) (got: {args.order!r})",
            file=sys.stderr,
        )
        return 2

    reports: dict[str, tuple[list[dict[str, Any]], list[str]]] = {}
    for label in order:
        results, errors = run_variant(label, rows, args.limit)
        reports[label] = (results, errors)

    print()
    print(f"A/B evaluation — {len(rows)} gold question(s), order: {', '.join(order)}")
    for label in order:
        print()
        print(f"== {label} ==".ljust(30))
        results, errors = reports[label]
        print_report(label, results)
        for msg in errors:
            print(f"  !! {msg}")

    # Verdict: compare all variants against production.
    prod_hits = sum(1 for r in reports["production"][0] if r["matched"])
    print()
    print("Verdict:")
    for label in order:
        if label == "production":
            continue
        hits = sum(1 for r in reports[label][0] if r["matched"])
        if hits > prod_hits:
            print(f"  {label} {hits} > production {prod_hits}: looks better — re-run before shipping.")
        elif hits == prod_hits:
            print(f"  {label} {hits} = production {prod_hits}: keep production.")
        else:
            print(
                f"  {label} {hits} < production {prod_hits}: worse — "
                f"keep production and inspect the tagged traces in Langfuse "
                f"(experiment: ab-eval, variant: {label})."
            )

    failed = sum(len(errs) for _, errs in reports.values())
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
