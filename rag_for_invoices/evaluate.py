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
    python evaluate.py --qids q47 q48      # develop on a subset (live lane)
    python evaluate.py --rails-on         # gated rails-ON evaluation (P2-7)
    python evaluate.py --no-baseline      # scratch run: skip the gate

The gold dataset lives in ``tests/ab_dataset.jsonl`` (one JSON object per
line: ``id``, ``question``, and a ``match`` spec). Match semantics:

    "any": [...]          pass if ANY listed value appears in the answer
    "all": [[...], [...]] pass if EVERY group has at least one hit
    "none": [...]         pass if NONE of the listed values appear (negative
                          guard — the answer must not contain a fabricated
                          number, vendor, date...)
    "refusal": true       the answer must be a refusal (known EN/CN marker),
                          i.e. the agent declined instead of inventing.
                          ``"refusal": false`` is its inverse: the answer
                          must NOT be a refusal.

``match`` is an object with at least one of those keys, and EVERY
constraint present must hold (they compose, not compete) — e.g.
``{"any": ["Fortunate"], "none": ["151,471.25"]}`` passes a correct vendor
answer that didn't drag in a fabricated total.

Entry forms (case-insensitive):
    plain text            substring of the answer
    "re:<pattern>"        regular expression (applied with re.IGNORECASE)

P2-2 baseline gate: by default the production variant must still pass
every qid pinned in ``tests/production_baseline.json`` (the last verified
green set). A regressed qid names itself in stderr and fails the run
(exit 1) — a regressed prompt is a failed CI stage, not a footnote. Use
``--baseline PATH`` for an explicit file or ``--no-baseline`` to skip.

Exit codes (mirrors rag_for_invoices.main):
    0  both variants ran — scored, even if some answers missed the gold
    1  execution failure — a question raised, or the baseline gate tripped;
       report still printed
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
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "tests" / "ab_dataset.jsonl"
DEFAULT_BASELINE = PROJECT_ROOT / "tests" / "production_baseline.json"

#: ``match`` keys the gold dataset understands, in the order they're
#: documented in the module docstring.
_MATCH_KEYS = ("any", "all", "none", "refusal")

#: Known declination markers (EN + CN), compared casefolded as substrings.
#: These mirror the phrasings the agent is prompted to use when it has
#: nothing stored to quote — including the fixed rail replies in
#: ``agent.py`` — so a refusal is recognised without an LLM judge.
#:
#: Entries are grown by *generic declination shapes*, never by one run's
#: exact sentence: the model re-phrases the same denial between runs (the
#: 2026-12-06 gold runs drifted "found no match." → "none of them carries…"
#: → "…there are no EUR-denominated invoices in the store." on the
#: identical question), so each marker must stand as a shape of refusal in
#: its own right. Markers only apply to ``refusal: true`` gold rows — all
#: of which WANT a denial — so a denial-shaped entry cannot demote a
#: legitimate affirmative answer.
REFUSAL_MARKERS = tuple(
    marker.casefold()
    for marker in (
        "Couldn't find",
        "Can't find",
        "Cannot find",
        "Can't answer",
        "No record",
        "No invoice",
        "No stored invoice",
        "None of the stored",
        "None of them",
        "None are in",
        "Not found",
        "I don't have",
        "I can't use",
        "No entry",
        "No match",
        "No such",
        "There are no",
        "There is no",
        "找不到",
        "没有相关",
        "无记录",
        "未找到",
        "没有找到",
    )
)


class UsageError(Exception):
    """Bad dataset or arguments — exits 2, no report to print."""


# --- gold dataset -----------------------------------------------------------


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """Parse and validate the JSONL gold dataset.

    Every row needs a unique ``id``, a non-blank ``question`` and a
    ``match`` object with at least one of ``any`` / ``all`` / ``none`` /
    ``refusal``. Malformed rows are a usage error: guessing at gold
    strings would corrupt the verdict.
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
    if not isinstance(match, dict):
        raise UsageError(
            f"line {lineno}: match must be an object with at least one of "
            f"{' / '.join(repr(k) for k in _MATCH_KEYS)}"
        )
    unknown = set(match) - set(_MATCH_KEYS)
    if unknown:
        raise UsageError(f"line {lineno}: unknown match key(s): {', '.join(sorted(map(str, unknown)))}")
    if not set(match) & set(_MATCH_KEYS):
        raise UsageError(
            f"line {lineno}: match must have at least one of "
            f"{' / '.join(repr(k) for k in _MATCH_KEYS)}"
        )
    if "any" in match:
        _validate_groups(match["any"], lineno, "any")
    if "none" in match:
        _validate_groups(match["none"], lineno, "none")
    if "refusal" in match and not isinstance(match["refusal"], bool):
        raise UsageError(f"line {lineno}: 'refusal' must be a boolean")
    groups = match.get("all") if "all" in match else []
    if not isinstance(groups, list) or any(not isinstance(g, list) for g in groups):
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


def _refusal_marked(answer: str) -> bool:
    """Whether the answer carries a known declination marker (EN or CN)."""
    low = answer.casefold()
    return any(marker in low for marker in REFUSAL_MARKERS)


def score_question(row: dict[str, Any], answer: str) -> bool:
    """Every ``match`` constraint present must hold — they compose.

    ``any``: at least one entry hits.  ``none``: no entry hits (the
    fabrication guard — the answer must not carry that value).  ``all``:
    every group has at least one hit.  ``refusal``: the answer is (or is
    not) a marker-recognised refusal.  The validator guarantees at least
    one constraint, so "all present constraints held" is a straight ``True``.
    """
    match = row["match"]
    if "any" in match and not any(_entry_matches(e, answer) for e in match["any"]):
        return False
    if "none" in match and any(_entry_matches(e, answer) for e in match["none"]):
        return False
    if "all" in match and not all(
        any(_entry_matches(e, answer) for e in group) for group in match["all"]
    ):
        return False
    if "refusal" in match and _refusal_marked(answer) is not bool(match["refusal"]):
        return False
    return True


# --- variant runs (lazy agent import: --help and dataset checks stay light) -


def run_variant(
    label: str,
    rows: list[dict[str, Any]],
    limit: int | None,
    experiment: str = "ab-eval",
    skills_label: str | None = None,
    rails_enabled: bool = False,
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
    through to ``agent.chat`` / ``build_agent`` — never a draw.

    ``rails_enabled`` (default ``False``) decides whether the NeMo gate
    runs for the variant's ``agent.chat`` calls — pinned through the
    ``cfg`` kwarg the harness owns, never the process environment.
    ``--rails-on`` (P2-7) flips it to evaluate WITH the rail active;
    the default keeps A/B runs cheap and unaffected by rail churn.

    P5: every successful answer is ALSO scored for grounding —
    ``grounding.verify_answer`` checks its invoice numbers and amounts
    against the store, and the verdict lands per result as ``grounded``
    (the report prints ``N/M grounded``). This metric is INDEPENDENT of
    the ``GROUNDING_ENABLED`` gate: the gate decides whether live chat
    serves an answer, the metric decides whether the answer's claims are
    in the store — the gold-set line is the evidence for turning the
    gate on. A store error while verifying counts the question as an
    error row (fail-closed: an unverifiable answer is not scored)."""
    from rag_for_invoices import agent, grounding, observability  # lazy: heavy graph imports
    from rag_for_invoices.config import load_config
    from rag_for_invoices.ingestion import loop  # store seam — never closed (conftest shares one)

    # Harness-owned rails switch: default OFF so A/B measurements reflect
    # prompt quality without a NeMo judge call per question; ``--rails-on``
    # (P2-7) evaluates with the gate active. Scope is this cfg clone only —
    # no env mutation, so concurrent harnesses don't fight over RAILS_ENABLED.
    rails_cfg = dataclasses.replace(load_config(), rails_enabled=rails_enabled)

    session = f"{experiment}-{label}-{uuid.uuid4().hex[:8]}"
    selected = rows if limit is None else rows[: max(limit, 0)]
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    for row in selected:
        qid = row["id"]
        observability.set_search_context(qid=qid, variant=label)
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
                cfg=rails_cfg,
            )
        except Exception as exc:  # noqa: BLE001 — report continues; see exit codes
            print(f"[{label}] {qid}: agent raised {type(exc).__name__}: {exc}", file=sys.stderr)
            errors.append(f"{label}/{qid}: {type(exc).__name__}: {exc}")
            results.append({"id": qid, "question": row["question"], "answer": None, "matched": False})
            continue
        try:
            grounded = grounding.verify_answer(
                answer,
                loop._sqlite_store(),  # never closed — same factory rule as the gate
                tolerance=rails_cfg.grounding_amount_tolerance,
                question=row["question"],
            ).grounded
        except Exception as exc:  # noqa: BLE001 — a store failure is not a score
            print(
                f"[{label}] {qid}: grounding store error {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            errors.append(f"{label}/{qid}: grounding store error: {type(exc).__name__}: {exc}")
            results.append(
                {
                    "id": qid,
                    "question": row["question"],
                    "answer": answer,
                    "matched": score_question(row, answer),
                    # Fail-closed: an answer that CANNOT be verified is not
                    # counted as grounded, and the question is an error row.
                    "grounded": False,
                }
            )
            continue
        results.append(
            {
                "id": qid,
                "question": row["question"],
                "answer": answer,
                "matched": score_question(row, answer),
                "grounded": grounded,
            }
        )
    # Question loop done: unpin attribution so post-run live chat serves stay
    # unattributed in the event log.
    observability.set_search_context(None, None)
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
    # P5 grounding line: only scored rows carry the key — pre-P5 result
    # shapes (and error rows without an answer) simply have no line, and
    # the match count above is unchanged.
    scored = [r for r in results if "grounded" in r]
    if scored:
        grounded_hits = sum(1 for r in scored if r.get("grounded"))
        print(f"{label}: {grounded_hits}/{len(scored)} grounded")


def check_baseline(
    production: list[dict[str, Any]],
    baseline_path: Path,
) -> list[str]:
    """P2-2 gate: every pinned qid must still match in the production run.

    Returns one line per gate failure — an empty list means the gate
    passed. Fail-closed by design: a pin that can't be read or that
    isn't a JSON list of question ids is a FAILURE, never a silent
    pass (a broken pin swallowing a regression is the expensive case),
    and a pinned qid missing from the run names itself so the pin /
    dataset drift is actionable.

    A missing file is the caller's usage error, handled before this
    runs.
    """
    try:
        raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        kind = "not valid JSON" if isinstance(exc, ValueError) else "unreadable"
        return [f"{baseline_path}: {kind} — {exc}"]
    if not isinstance(raw, list) or not all(isinstance(q, str) for q in raw):
        return [f"{baseline_path}: pin must be a JSON list of question-id strings"]

    by_id = {r["id"]: r for r in production}
    failing: list[str] = []
    for qid in raw:
        row = by_id.get(qid)
        if row is None:
            failing.append(f"{qid}: pinned but not in the production run (update the pin or the dataset)")
            continue
        if not row["matched"]:
            failing.append(f"{qid}: regressed — {_snippet(row['question'], 60)}")
    return failing


# --- main --------------------------------------------------------------------


# -- AB_LOG retrieval-metrics table ----------------------------------------


def _ab_log_path() -> Path:
    """``$RAG_AB_LOG`` when set, else the package's ``logs/AB_LOG.md`` —
    the same resolution ``server._ab_log_path`` uses, resolved at call time
    so tests can redirect it with an env var instead of patching state."""
    raw = os.environ.get("RAG_AB_LOG", "").strip()
    if raw:
        return Path(raw)
    from rag_for_invoices.config import PACKAGE_DIR

    return PACKAGE_DIR / "logs" / "AB_LOG.md"


def _ts_is_older(ts: str, cutoff: datetime) -> bool:
    """True when an ISO stamp is strictly before ``cutoff``. An unparseable,
    naive, or missing stamp counts as current — include it rather than guess."""
    try:
        parsed = datetime.fromisoformat(ts)
    except (ValueError, TypeError):
        return False
    if parsed.tzinfo is None:
        return False
    return parsed < cutoff


def _num(line: dict, key: str, default: float = 0.0) -> float:
    """One numeric field of an event line, defaulted when absent/wrong type."""
    value = line.get(key)
    return float(value) if isinstance(value, (int, float)) else default


def _aggregate(lines: list[dict]) -> dict:
    """Collapse the per-search ``retrieval_confidence`` lines of one source
    into row-level numbers: calls, hit sum, best top-1, hit-weighted average
    confidence, lowest single confidence, above-cutoff count."""
    calls = len(lines)
    hits = sum(int(_num(line, "hit_count")) for line in lines)
    best = max((_num(line, "top1_confidence") for line in lines), default=0.0)
    lowest = min(
        (_num(line, "min_confidence", _num(line, "top1_confidence")) for line in lines),
        default=0.0,
    )
    avg = (
        sum(
            _num(line, "avg_confidence", _num(line, "top1_confidence"))
            * int(_num(line, "hit_count"))
            for line in lines
        )
        / hits
        if hits
        else 0.0
    )
    above = sum(int(_num(line, "above_cutoff_count")) for line in lines)
    return {
        "calls": calls,
        "hits": hits,
        "best": best,
        "avg": avg,
        "min": lowest,
        "above": above,
    }


def _metrics_row(variant: str, qid: str, lines: list[dict]) -> str:
    """One markdown table row: last search stamp, variant, gold question id,
    and the bm25/vector aggregates for that question."""
    bm25 = [line for line in lines if line.get("source") == "bm25"]
    vec = [line for line in lines if line.get("source") == "vector_search"]
    b = _aggregate(bm25)
    v = _aggregate(vec)
    stamps = sorted(str(line.get("ts", "")) for line in lines if line.get("ts"))
    when = "—"
    if stamps:
        try:
            when = datetime.fromisoformat(stamps[-1]).astimezone(timezone.utc).strftime("%H:%M:%S")
        except ValueError:
            pass
    return (
        f"| {when} | {variant} | {qid} "
        f"| {b['calls']} | {b['hits']} | {b['best']:.3f} | {b['avg']:.3f} | {b['min']:.3f} | {b['above']} "
        f"| {v['calls']} | {v['hits']} | {v['best']:.3f} | {v['avg']:.3f} | {v['min']:.3f} |"
    )


def _write_ab_metrics_table(
    order: list[str],
    rows: list[dict[str, Any]],
    run_started: datetime,
    rails_on: bool,
) -> None:
    """Append the per-question retrieval-metrics table for one eval run to
    ``AB_LOG.md`` — one markdown row per (variant, gold question), built from
    the ``retrieval_confidence`` lines the retrieval tools wrote while this
    run was live (ts >= run_started, variant in order, qid in the gold rows).

    Fail-soft by contract, same rule as ``observability.record_event``: a
    broken log path must never fail the eval it observes.
    """
    from rag_for_invoices import observability

    try:
        want_qids = {row["id"] for row in rows}
        groups: dict[tuple[str, str], list[dict]] = {}
        for line in observability.iter_events():
            if line.get("kind") != "retrieval_confidence":
                continue
            if _ts_is_older(str(line.get("ts", "")), run_started):
                continue
            variant = line.get("variant")
            qid = line.get("qid")
            if not isinstance(variant, str) or not isinstance(qid, str):
                continue
            if variant not in order or qid not in want_qids:
                continue
            groups.setdefault((variant, qid), []).append(line)

        rails_state = "ON" if rails_on else "off"
        header = (
            f"\n## Retrieval metrics — {run_started.strftime('%Y-%m-%d %H:%M:%S')} UTC "
            f"({len(rows)} gold question(s), order: {', '.join(order)}, rails: {rails_state})\n\n"
            "| ts | variant | qid | bm25 calls | bm25 hits | bm25 best | bm25 avg | bm25 min | bm25 above "
            "| vec calls | vec hits | vec best | vec avg | vec min |\n"
            "|------|---------|-----|-----------|----------|----------|---------|---------|-----------"
            "|----------|--------|---------|--------|--------|\n"
        )
        body = [
            _metrics_row(variant, row["id"], groups.get((variant, row["id"]), []))
            for variant in order
            for row in rows
        ]
        summary = []
        for variant in order:
            vlines = [
                line for (v, _qid), lines in groups.items() if v == variant for line in lines
            ]
            bm = [line for line in vlines if line.get("source") == "bm25"]
            ve = [line for line in vlines if line.get("source") == "vector_search"]
            bm_avg = sum(_num(line, "top1_confidence") for line in bm) / len(bm) if bm else 0.0
            ve_avg = sum(_num(line, "top1_confidence") for line in ve) / len(ve) if ve else 0.0
            summary.append(
                f"- {variant}: bm25 top-1 mean {bm_avg:.3f} over {len(bm)} search(es); "
                f"vector top-1 mean {ve_avg:.3f} over {len(ve)}"
            )
        section = header + "\n".join(body) + "\n\n" + "\n".join(summary) + "\n"

        path = _ab_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(section)
    except Exception as exc:  # noqa: BLE001 - a log hiccup is not an eval failure
        print(f"warning: AB_LOG metrics table not written ({type(exc).__name__}: {exc})", file=sys.stderr)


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
    parser.add_argument(
        "--qids",
        nargs="+",
        metavar="QID",
        help="score only these question ids (dev runs on a subset; the "
        "baseline gate is then skipped)",
    )
    parser.add_argument(
        "--rails-on",
        action="store_true",
        help="run variants with the guardrails gate ON (P2-7; off by default)",
    )
    parser.add_argument(
        "--baseline",
        nargs="?",
        const=DEFAULT_BASELINE,
        type=Path,
        default=None,
        metavar="FILE",
        help="baseline pin (JSON list of qids) the production run must "
        "still match; default is tests/production_baseline.json when it exists",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="skip the baseline gate for this run",
    )
    args = parser.parse_args(argv)

    if args.baseline is not None and args.no_baseline:
        print("usage error: --baseline and --no-baseline are mutually exclusive", file=sys.stderr)
        return 2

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

    if args.qids:
        wanted = set(args.qids)
        unknown = sorted(wanted - {r["id"] for r in rows})
        if unknown:
            print(f"usage error: unknown question id(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        rows = [r for r in rows if r["id"] in wanted]
        if not rows:
            print("usage error: --qids selected no rows", file=sys.stderr)
            return 2

    # Resolve the baseline gate: explicit file > default pin if present > off.
    gate: Path | None = None
    if not args.no_baseline:
        if args.baseline is not None:
            if not args.baseline.exists():
                print(f"usage error: baseline not found: {args.baseline}", file=sys.stderr)
                return 2
            gate = args.baseline
        elif DEFAULT_BASELINE.exists():
            gate = DEFAULT_BASELINE

    reports: dict[str, tuple[list[dict[str, Any]], list[str]]] = {}
    run_started = datetime.now(timezone.utc)
    for label in order:
        results, errors = run_variant(label, rows, args.limit, rails_enabled=args.rails_on)
        reports[label] = (results, errors)
    # --limit truncates per arm inside run_variant, so `rows` still holds the
    # full dataset here; hand the writer only the questions actually attempted,
    # otherwise a smoke run's evidence file claims coverage it never measured.
    executed = {r["id"] for rep in reports.values() for r in rep[0]}
    _write_ab_metrics_table(order, [r for r in rows if r["id"] in executed], run_started, args.rails_on)

    print()
    rails_state = "ON" if args.rails_on else "off"
    print(
        f"A/B evaluation — {len(rows)} gold question(s), order: {', '.join(order)}, "
        f"rails: {rails_state}"
    )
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

    gate_failing: list[str] = []
    if gate is not None:
        if args.qids:
            # Subset dev runs can't prove the full pin — say so, don't fail.
            print(
                f"note: baseline gate skipped — --qids limited the run to {len(rows)} row(s)",
                file=sys.stderr,
            )
        else:
            gate_failing = check_baseline(reports["production"][0], gate)
            if gate_failing:
                print("baseline gate FAILED:", file=sys.stderr)
                for line in gate_failing:
                    print(f"  - {line}", file=sys.stderr)
                print(
                    "the report above still printed; the gate fails the run — "
                    "re-run on a full pass or restore the regressed prompt.",
                    file=sys.stderr,
                )

    failed = sum(len(errs) for _, errs in reports.values())
    if gate_failing:
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
