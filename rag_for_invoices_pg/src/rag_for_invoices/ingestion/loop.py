"""The extraction retry loop: attempt policy, cycle lifecycle, finalize.

Ported from the ``invoice_extractor`` POC's ``tools/main.py`` — the same
behavior, without the MCP layer; one deliberate difference — the source
image stays where it is (the POC moves it to ``outbox/`` on finalize):

  * ``extract_invoice_from_image`` — attempt #1 of a fresh cycle.
  * ``retry_preprocessing``        — attempts #2..#4 on the still-open cycle.
  * ``get_attempt_history``        — the latest cycle's attempts for inspection.
  * ``process_inbox``              — P3: best-of-4 per inbox image, finalized
                                     into ``outbox/<YYYY-MM-DD>/``.

Cycle policy (one source image = one cycle, ``MAX_ATTEMPTS`` = 4):
  * attempt #1 is the extract call; attempts 2..4 are retries with different
    knob sets (cumulative — unlisted knobs keep the previous value);
  * every attempt is scored deterministically in [0..1] (no model confidence)
    and recorded in the attempt store — the enhanced image, the payload,
    and the metrics all live in the row, so finalize can reconstruct the
    winner from the database in a later call;
  * a cycle closes on its first SUCCESS or when the budget is spent — the
    closing step (``_finalize``) picks the cycle's best attempt, refuses to
    clobber a better extraction an earlier cycle already kept, writes the
    JSON/HTML/Markdown outputs beside the source, upserts the ground-truth
    row + chunks, and promotes the winner's enhanced image to
    ``<stem>_processed.<ext>``.

Functions take an explicit ``AttemptStore`` — the caller owns its
connection (and closes it), keeping the loop library-shaped and testable.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from datetime import datetime
from pathlib import Path

import requests
from langchain_openai import OpenAIEmbeddings

from .. import gate_audit, langfuse_integration
from ..config import load_config
from ..guardrails import check_ingestion
from ..storage import (
    ChromaStore,
    InvoiceStore,
    PostgresChunkStore,
    PostgresInvoiceStore,
    clean_text,
)
from .invoice_html import extract_invoice, render_markdown
from .invoice_json import extract_invoice_lenient
from .job_store import (
    STATE_ERRORED,
    STATE_EXTRACTING,
    STATE_FINALIZING,
    STATE_MANUAL_REVIEW,
    STATE_QUEUED,
    STATE_SCORING,
    TERMINAL_STATES,
    JobStore,
)
from .preprocessing.attempt_store import AttemptStore
from .preprocessing.config import FIELD_RANGES, MAX_ATTEMPTS, PreprocessConfig
from .preprocessing.engine import encode_image, load_image, process
from .preprocessing.quality import (
    OUTCOME_ERROR,
    OUTCOME_MANUAL_REVIEW,
    OUTCOME_RETRYABLE,
    OUTCOME_SUCCESS,
    SUCCESS_THRESHOLD,
    assess,
)

logger = logging.getLogger(__name__)


# --- storage factories (config-bound; tests monkeypatch these) ------------------


def _embeddings():
    """A one-shot embeddings client on Ollama's OpenAI-compatible endpoint
    (same base URL the OCR model uses) — tests never see this one."""
    cfg = load_config()
    return OpenAIEmbeddings(
        model=cfg.embedding_model,
        base_url=cfg.ollama_chat_url,
        api_key="ollama",
        check_embedding_ctx_length=False,
        chunk_size=32,
    )


def _sqlite_store():
    """Ground-truth invoice rows — SQLite file or Postgres table.

    The backend is decided per call by ``load_config().postgres_dsn``
    (process env > .env > defaults): set, the Postgres mirror serves the
    rows; unset or blank, the SQLite path stays byte-identical. The
    factory names are the seam tests monkeypatch — keep them."""
    cfg = load_config()
    if cfg.postgres_dsn:
        return PostgresInvoiceStore(cfg.postgres_dsn)
    return InvoiceStore(cfg.db_dir / "invoices.sqlite")


def _chroma_store():
    """Chunk / vector storage — persistent directory or Postgres table.

    Same ``postgres_dsn`` branch as :func:`_sqlite_store`, decided per
    call so the two stores can never disagree about which backend is
    live."""
    cfg = load_config()
    if cfg.postgres_dsn:
        return PostgresChunkStore(cfg.postgres_dsn, _embeddings())
    return ChromaStore(cfg.db_dir / "chroma", _embeddings())


def _report_failure(error: Exception) -> dict:
    if isinstance(error, requests.RequestException):
        status = "api_error"  # Ollama unreachable — both model passes need it.
    else:
        status = "error"
    return {"success": False, "status": status, "error": f"{type(error).__name__}: {error}"}


# --- attempt loop ----------------------------------------------------------------


def _outcome_for(payload: dict | None, score: float, attempt: int) -> str:
    """Outcome policy. ``assess`` only scores — the status is this module's
    job, because only the loop layer knows the attempt budget."""
    if payload is None:
        # No model round-trip at all — Ollama down or an unparseable pass —
        # score 0.0 floor. A model that came back, however badly, is worth
        # reviewing at the end of the budget, so only a missing payload is
        # a hard ERROR.
        return OUTCOME_ERROR
    if score >= SUCCESS_THRESHOLD:
        return OUTCOME_SUCCESS
    if attempt < MAX_ATTEMPTS:
        return OUTCOME_RETRYABLE
    return OUTCOME_MANUAL_REVIEW  # budget exhausted; best attempt kept for review


def _should_finalize(outcome: str, attempt: int) -> bool:
    """A cycle closes as soon as it has a winner (SUCCESS) or has spent its
    whole budget — never in between."""
    return outcome == OUTCOME_SUCCESS or attempt >= MAX_ATTEMPTS


def _fresh_cycle_for_extract(store: AttemptStore, image: Path) -> int:
    """Cycle number for a new extract call.

    An *open* cycle must be finished with retries (or by spending its
    budget) — extract never silently restarts it under the agent's feet."""
    latest = store.latest_cycle(image)
    if latest is not None and not store.cycle_is_closed(image):
        raise RuntimeError(
            f"cycle {latest} for {image} is still open — call "
            f"retry_preprocessing for attempts 2-{MAX_ATTEMPTS}; only once the "
            "cycle is finalized can extract_invoice_from_image start a fresh one"
        )
    return (latest or 0) + 1


def _run_attempt(
    image: Path,
    store: AttemptStore,
    cycle: int,
    attempt: int,
    cfg: PreprocessConfig,
    job: JobStore | None = None,
) -> dict:
    """One attempt, end to end.

    Preprocess → write the enhanced image to a scratch file (the source is
    never touched) → the two extraction passes on the scratch (JSON payload,
    then HTML → markdown) → clean up the scratch → score → record. Returns
    that attempt's working report: outcome, score, config, metrics, and the
    json + markdown pass blocks. This records the attempt row; persistence of
    the winner happens at finalize.

    ``job`` is the optional durable-queue row (P3.7): set, and the attempt
    drives it through EXTRACTING → SCORING as it goes. ``None`` — the
    agent-facing extract/retry tools — leaves the queue untouched."""
    if job is not None:
        job.set_state(image, STATE_EXTRACTING, attempt)

    # The engine accepts a path (loads it via load_image, same decode) — but
    # the loop must hand it the ORIGINAL path verbatim: a caller patching
    # ``loop.process`` receives exactly what we were given to process.
    enhanced = process(image, cfg)
    enhanced_bytes = encode_image(enhanced, image)

    scratch = image.parent / f"{image.stem}__preproc_{cycle}_{attempt}{image.suffix}"
    payload: dict | None = None
    failed: list[str] = []
    json_block: dict
    html: str | None = None
    md_block: dict
    try:
        scratch.write_bytes(enhanced_bytes)

        # --- Pass 1: structured JSON (strict, but never refuses a payload). ---
        try:
            payload, failed = extract_invoice_lenient(scratch)
            json_block = {
                "success": not failed,
                "status": "ok" if not failed else "errors_marked",
                "failed_fields": failed,
            }
        except FileNotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001 — record a failed attempt, don't crash the loop
            # Ollama unreachable / transport error: no model round-trip at all.
            json_block = _report_failure(exc)  # api_error — no payload
            json_block["output"] = None

        # --- Pass 2: HTML + Markdown, independent of the JSON pass outcome. ---
        try:
            html = extract_invoice(scratch)
            markdown = render_markdown(html)
            non_empty = bool(markdown.strip())
            md_block = {"success": non_empty, "status": "ok" if non_empty else "empty"}
        except FileNotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001 — record a failed attempt, don't crash the loop
            html = None
            md_block = _report_failure(exc)
            md_block["output_md"] = None
            md_block["output_html"] = None
    finally:
        scratch.unlink(missing_ok=True)

    if job is not None:
        job.set_state(image, STATE_SCORING, attempt)
    quality = assess(payload, failed)
    outcome = _outcome_for(payload, quality.score, attempt)
    if quality.hard_failures and outcome == OUTCOME_SUCCESS:
        # A high score on a self-contradictory payload is not a pass — the
        # named checks are the verdict the score can't give. Downgrade to
        # manual review; the attempt still counts toward the cycle, so the
        # agent may retry with different knobs or the cycle finalizes with
        # its budget spent.
        outcome = OUTCOME_MANUAL_REVIEW
    if quality.missing_fields and outcome == OUTCOME_SUCCESS:
        # Same principle, weaker signal: a payload that failed to extract
        # some of the six headline fields is not a pass, no matter how good
        # its numbers look — a 5-of-6-fields payload can still score above
        # 0.8, which the score formula cannot express. Downgrade to manual
        # review so the missing field is visible before anything is stored.
        outcome = OUTCOME_MANUAL_REVIEW
    config_dict = dataclasses.asdict(cfg)
    store.record_attempt(
        image,
        cycle,
        attempt,
        config_dict,
        quality.score,
        quality.to_metrics_dict(),
        outcome,
        enhanced_bytes if payload is not None else None,  # BLOB contract: NULL when extraction failed
        payload,
        html,
    )
    # P1: the per-field breakdown goes to Langfuse as structured metadata,
    # so an ingestion-quality drop shows WHICH fields fail, not just the
    # aggregate score. No-op (and failure-proof) when Langfuse is off.
    langfuse_integration.ingestion_event(
        quality.to_metrics_dict(),
        image_path=str(image),
        outcome=outcome,
    )
    return {
        "outcome": outcome,
        "score": quality.score,
        "config": config_dict,
        "metrics": quality.to_metrics_dict(),
        "json": json_block,
        "markdown": md_block,
    }


def _attempt_report(image: Path, cycle: int, attempt: int, result: dict) -> dict:
    """Mid-cycle answer: the attempt's numbers + a hint steering the agent."""
    report: dict = {"image": str(image), "cycle": cycle, "attempt": attempt, **result}
    # Hard-check failures outrank every other hint: the fields may all be
    # present but contradict each other, and 'metrics.hard_failures' names
    # exactly which. (Pinned RETRYABLE text below stays untouched.)
    hard_failures = result["metrics"].get("hard_failures") or []
    if result["outcome"] != OUTCOME_SUCCESS and result["outcome"] != OUTCOME_ERROR and hard_failures:
        report["hint"] = (
            f"the payload passed scoring but failed the named consistency "
            f"checks: {', '.join(hard_failures)} (see 'metrics.hard_failures'). "
            "The fields it got contradict each other — a high score is not a "
            f"pass. Attempt {attempt} of {MAX_ATTEMPTS} is recorded; retry with "
            "different knobs while budget remains, or let the cycle finalize "
            "for manual review."
        )
    elif (
        result["outcome"] == OUTCOME_MANUAL_REVIEW
        and result["metrics"].get("missing_fields")
        and not hard_failures
    ):
        # The missing-field gate fired: the attempt scored as a pass but
        # failed to extract some of the six headline fields, so it was held
        # for manual review. (Only here — the hard-failures hint above keeps
        # precedence, and the pinned RETRYABLE text below stays untouched.)
        missing = result["metrics"]["missing_fields"]
        report["hint"] = (
            f"the payload scored {result['score']:.4f} but is missing the "
            f"field(s) {', '.join(missing)} (see 'metrics.missing_fields'), so "
            f"it was held for manual review instead of passing. Attempt "
            f"{attempt} of {MAX_ATTEMPTS} is recorded; retry with different "
            "knobs while budget remains, or let the cycle finalize for "
            "manual review."
        )
    elif result["outcome"] == OUTCOME_RETRYABLE:
        report["hint"] = (
            f"score {result['score']:.4f} is below the {SUCCESS_THRESHOLD} pass "
            f"threshold; attempt {attempt} of {MAX_ATTEMPTS} is recorded. Inspect "
            "'json.failed_fields' and 'metrics.missing_fields', then call "
            "retry_preprocessing with a *different* knob set (changes are "
            "cumulative on this attempt's config) — remaining budget: "
            f"{MAX_ATTEMPTS - attempt} attempt(s)."
        )
    elif result["outcome"] == OUTCOME_ERROR:
        report["hint"] = (
            "the model pass failed entirely (see 'json.error') — score 0.0. "
            f"Attempt {attempt} of {MAX_ATTEMPTS} is recorded; check that the "
            "OCR service is reachable, then retry_preprocessing, or let the "
            "budget run out for manual review."
        )
    return report


def _render_markdown_guarded(html: str | None) -> str | None:
    """Re-derive markdown from a *stored* HTML copy at finalize time.

    ``render_markdown`` is deterministic on a string, but the input comes out
    of the database — a corrupt row shouldn't sink the whole finalize."""
    if html is None:
        return None
    try:
        return render_markdown(html)
    except Exception:  # noqa: BLE001
        return None


def _payload_failed_fields(payload: dict) -> list[str]:
    """Top-level fields marked ``"ERROR"`` in a lenient payload — the
    lenient pass's own failure markers, re-derived at finalize."""
    return [name for name, value in payload.items() if value == "ERROR"]


def _finalize(image: Path, store: AttemptStore, cycle: int) -> dict:
    """Close the cycle.

    Picks the cycle's best attempt — a consistent attempt beats a
    contradictory one at a higher score (see ``_best_attempt``); attempt
    order breaks score ties — refuses to clobber a better extraction kept by
    an earlier cycle, and — on a win — writes the output files, upserts the
    ground-truth row, chunks the markdown, and promotes the winning enhanced
    image. Legacy report shape is preserved (``image/json/markdown/storage``)
    on top of the cycle keys.
    The source image stays where it is (the POC moves it to ``outbox/`` at
    this step; here the disposition is ``"in-place"``)."""
    attempts = store.cycle_history(image).get("attempts", [])
    if not attempts:
        raise RuntimeError(f"cycle {cycle} for {image} has no attempts to finalize")
    best = _best_attempt(attempts)
    best_score = best["score"]

    report: dict = {
        "image": str(image),
        "cycle": cycle,
        "best": {
            "attempt": best["attempt"],
            "score": best_score,
            "outcome": best["outcome"],
            "config": best["config"],
        },
    }

    # Best-preservation guard: a later cycle never overwrites an extraction
    # an earlier cycle already kept and scored at least this well. Only while
    # that kept row still exists — if it was erased afterwards, nothing is
    # preserved and this cycle must be stored (the in-place twin of the
    # ``_finalize_to_outbox`` guard).
    kept = store.best_score_before(image, cycle)
    if (
        kept is not None
        and kept >= best_score
        and _sqlite_store().get_by_image_path(image) is not None
    ):
        report["json"] = {"success": False, "status": "kept-previous", "output": None}
        report["markdown"] = {
            "success": False,
            "status": "kept-previous",
            "output_md": None,
            "output_html": None,
        }
        report["storage"] = {
            "row_id": None,
            "image": None,
            "disposition": "kept-previous",
            "chunks": 0,
            "reason": (
                f"an earlier cycle already kept an extraction scored {kept}; this "
                f"cycle's best was {best_score} — the existing row and outputs are "
                "untouched"
            ),
        }
        # Close the cycle so it can never be re-finalized on top of the kept one.
        store.finalize_best(image, cycle, best["id"], None)
        return report

    payload = best["payload"]
    html = best["html"]

    if payload is None:
        # No attempt in the cycle ever produced a payload (e.g. Ollama was
        # down the whole time): there is no ground-truth row, so nothing is
        # stored — legacy behavior, markdown/HTML outputs beside the source.
        markdown = _render_markdown_guarded(html)
        md_path = html_path = None
        if html is not None and markdown is not None:
            html_path = image.with_name(image.stem + ".html")
            md_path = image.with_name(image.stem + ".md")
            html_path.write_text(html, encoding="utf-8")
            md_path.write_text(markdown, encoding="utf-8")
        markdown_ok = md_path is not None and bool(markdown.strip())
        report["json"] = {
            "success": False,
            "status": "no_payload",
            "failed_fields": list(best["metrics"].get("missing_fields", [])),
            "output": None,
        }
        report["markdown"] = {
            "success": markdown_ok,
            "status": "ok" if markdown_ok else ("empty" if md_path is not None else "no_html"),
            "output_md": str(md_path) if md_path else None,
            "output_html": str(html_path) if html_path else None,
        }
        report["storage"] = {
            "row_id": None,
            "disposition": "none",
            "chunks": 0,
            "reason": "no ground-truth row (the JSON pass produced no payload)",
        }
        store.finalize_best(image, cycle, best["id"], None)
        return report

    # A winner: persist it in place — the source never moves, so the outputs
    # land beside it and the ground-truth row is keyed by the source path.
    markdown = _render_markdown_guarded(html)
    json_path = image.with_name(image.stem + ".json")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path = html_path = None
    if html is not None and markdown is not None:
        html_path = image.with_name(image.stem + ".html")
        md_path = image.with_name(image.stem + ".md")
        html_path.write_text(html, encoding="utf-8")
        md_path.write_text(markdown, encoding="utf-8")

    failed_fields = _payload_failed_fields(payload)
    report["json"] = {
        "success": not failed_fields,
        "status": "ok" if not failed_fields else "errors_marked",
        "failed_fields": failed_fields,
        "output": str(json_path),
    }
    markdown_ok = md_path is not None and bool((markdown or "").strip())
    report["markdown"] = {
        "success": markdown_ok,
        "status": "ok" if markdown_ok else ("empty" if md_path is not None else "no_html"),
        "output_md": str(md_path) if md_path else None,
        "output_html": str(html_path) if html_path else None,
    }

    # Guardrail gate on the untrusted OCR text, BEFORE any store write.
    # A ``blocked`` verdict is data, not an exception: no ground-truth row,
    # no clean_text, no chunks — zero store writes — and the cycle still
    # closes below with the winning enhanced image promoted, exactly like a
    # normal win. The JSON/MD/HTML files written above are artifacts, not
    # store writes; they stay on disk.
    decision = check_ingestion(markdown or "")
    # P4.3: the verdict — whichever branch it takes — lands in the audit
    # trail from the call site. The gate function doesn't know who asked;
    # here the "who" is the image. Recording is fail-soft by contract: it
    # must never change the verdict or the fail-open/blocked behavior below.
    gate_audit.record_decision(
        who=str(image),
        gate="ingestion",
        decision=decision,
        text=markdown or "",
        model=load_config().llm_model,
    )
    if decision.verdict == "error":
        # Fail OPEN here (the chat seam fails closed — deliberately): a rail
        # infrastructure outage is not a verdict about this text, and an
        # unattended pipeline must not silently drop good extractions. The
        # report keeps the failure so the batch stays auditable.
        logger.error(
            "guardrails ingestion gate error (rail=%r): %r",
            decision.rail,
            decision.reason,
        )
        report["guardrails"] = {
            "verdict": decision.verdict,
            "rail": decision.rail,
            "reason": decision.reason,
        }

    if decision.verdict == "blocked":
        report["extraction_status"] = "GUARDRAIL_BLOCKED"
        report["guardrails"] = {
            "verdict": decision.verdict,
            "rail": decision.rail,
            "reason": decision.reason,
        }
        report["storage"] = {
            "row_id": None,
            "image": str(image),
            "disposition": "in-place",
            "chunks": 0,
            "reason": "blocked by the guardrail gate — no ground-truth row and no chunks",
        }
    else:
        # Ground truth: one row per invoice — keyed by the invoice *identity*
        # (invoice_number, due_date), with the legacy path-keyed upsert as
        # the fallback for identities the OCR couldn't resolve.
        inv_store = _sqlite_store()
        upsert = inv_store.upsert_invoice_by_identity(payload, str(image))
        storage_report: dict = {
            "row_id": upsert.row_id,
            "identity_action": upsert.action,
            "image": str(image),
            "disposition": "in-place",
            "chunks": 0,
        }
        if upsert.conflict:
            # Quarantined: a stored row holds this identity with a
            # different (or unverifiable) total. The stored row wins — its
            # data, clean_text, and chunks all stay — and it was flagged
            # MANUAL_REVIEW in the store. The contradiction survives in
            # the report and the source link.
            storage_report["conflict"] = upsert.conflict
            report["extraction_status"] = "MANUAL_REVIEW"
        elif upsert.action == "merged":
            # Re-ingest of an already-stored identity whose total matches:
            # the stored row stays verbatim; this image was linked as a
            # source. Overwriting its text/chunks from a different run
            # would violate the stored-row-untouched contract.
            storage_report["note"] = "merged: identity and total match the stored row"
        elif md_path is not None and bool((markdown or "").strip()):
            # created / unidentified: a fresh row owns this run's text.
            inv_store.set_clean_text(upsert.row_id, clean_text(markdown))
            storage_report["chunks"] = _chroma_store().add_chunks(upsert.row_id, markdown)
        else:
            storage_report["note"] = "clean_text/Chroma skipped (no non-empty markdown)"
        report["storage"] = storage_report

    # Promote the winning enhanced image beside the source; the losers
    # live only in the attempt table's BLOBs.
    processed_path = image.parent / f"{image.stem}_processed{image.suffix}"
    proc_bytes = store.enhanced_bytes(image, cycle, best["attempt"])
    if proc_bytes is not None:
        processed_path.write_bytes(proc_bytes)
        report["winner_image"] = str(processed_path)
        store.finalize_best(image, cycle, best["id"], str(processed_path))
    else:
        store.finalize_best(image, cycle, best["id"], None)
    return report


# --- entry points -----------------------------------------------

def extract_invoice_from_image(
    image_path: str | Path,
    store: AttemptStore,
    changes: dict | None = None,
) -> dict:
    """Attempt #1 of a fresh preprocessing cycle for one invoice image.

    Preprocess with ``changes`` (defaults when omitted), run the extraction
    pass on the enhanced scratch image, score it, record it. A SUCCESS (or a
    4th attempt, whichever the policy says) finalizes the cycle and returns
    the finalize report; otherwise the mid-cycle attempt report comes back
    with a hint for the next retry.

    Refuses: a missing image, an unknown / out-of-range knob, an image whose
    cycle is still open (finish it with ``retry_preprocessing`` first).
    """
    image = Path(image_path)
    if not image.is_file():
        raise FileNotFoundError(f"image not found: {image}")
    # Knob validation at the boundary — the engine never sees garbage.
    cfg = PreprocessConfig.from_dict(changes)

    cycle = _fresh_cycle_for_extract(store, image)
    result = _run_attempt(image, store, cycle, 1, cfg)
    if _should_finalize(result["outcome"], 1):
        return _finalize(image, store, cycle)
    return _attempt_report(image, cycle, 1, result)


def retry_preprocessing(image_path: str | Path, store: AttemptStore, changes: dict) -> dict:
    """Attempt #2–#4 on the image's still-open cycle, with different knobs.

    ``changes`` sets at least one of the three knobs and is applied on top of
    the previous attempt's settings (cumulative tuning — a knob you don't list
    keeps its last value). Outcomes are the same as the extract call: the
    report shows this attempt's score, metrics, and outcome; a ``SUCCESS``
    (or the 4th attempt, whichever comes first) finalizes the cycle with its
    best attempt.

    Refuses: an empty ``changes`` (a retry that changes nothing is a no-op),
    an out-of-range / unknown knob, an image with no open cycle (call
    ``extract_invoice_from_image`` first), or an exhausted budget (call
    ``get_attempt_history`` to see what happened, then extract a fresh cycle).
    """
    image = Path(image_path)
    if not changes:
        raise ValueError(f"changes must set at least one knob — allowed: {sorted(FIELD_RANGES)}")

    # Cycle-state checks come first: the refusal must say the budget's gone,
    # not "file missing".
    cycle, attempt = store.next_attempt(image)
    if attempt > MAX_ATTEMPTS:
        raise RuntimeError(
            f"cycle {cycle} for {image} already has {MAX_ATTEMPTS} attempts — "
            "the budget is exhausted; call get_attempt_history to inspect the "
            "cycle, then extract_invoice_from_image to start a fresh one"
        )
    if not image.is_file():
        raise FileNotFoundError(f"image not found: {image}")
    # Cumulative tuning: the last recorded attempt's knobs + this diff.
    attempts = store.cycle_history(image).get("attempts", [])
    last_config = attempts[-1]["config"] if attempts else None
    cfg = PreprocessConfig.from_dict(last_config).with_overrides(changes)
    result = _run_attempt(image, store, cycle, attempt, cfg)
    if _should_finalize(result["outcome"], attempt):
        return _finalize(image, store, cycle)
    return _attempt_report(image, cycle, attempt, result)


# --- P3: unattended inbox scan -----------------------------------------------------


#: Image extensions the inbox scan picks up; anything else is left untouched.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

#: Deterministic retry schedule for the unattended scan: knobs for attempts
#: 2-4, applied cumulatively exactly like ``retry_preprocessing`` would. A
#: fixed schedule keeps the batch reproducible and makes the (image, attempt)
#: -> payload dispatch testable with fakes.
INBOX_KNOB_SCHEDULE: dict[int, dict] = {
    2: {"clahe_clip": 3.0},
    3: {"clahe_tile": 12, "sharpen_strength": 0.3},
    4: {"clahe_clip": 4.0, "sharpen_strength": 0.5},
}


def _move_original(image: Path, day_dir: Path) -> Path:
    """Move the inbox source into the day dir — the ground truth is safe.

    An atomic rename onto ``<stem>_original<ext>``; a re-scan of the same
    stem on the same day overwrites the previous copy, which is exactly what
    a second pass of the same invoice means."""
    target = day_dir / f"{image.stem}_original{image.suffix}"
    image.replace(target)
    return target


def _best_attempt(attempts: list[dict]) -> dict:
    """The cycle's winner.

    A consistent attempt beats a contradictory one with a higher score —
    MISSION's "verdict > score": a self-contradictory 1.0 must not displace
    a consistent 0.9. An attempt is contradictory when its stored metrics
    list a non-empty ``hard_failures``; pre-P1 rows lack the metric and read
    as clean, so old history still orders by score. The pools fall back
    (all-payload → all) only when nothing cleaner exists, so an all-failed
    or all-no-payload cycle still hands *something* over for review."""
    def _row_has_payload(row: dict) -> bool:
        return row.get("payload") is not None

    def _row_hard_fails(row: dict) -> bool:
        metrics = row.get("metrics")
        return bool(metrics and metrics.get("hard_failures"))

    pool = [a for a in attempts if _row_has_payload(a) and not _row_hard_fails(a)]
    if not pool:
        pool = [a for a in attempts if _row_has_payload(a)]
    if not pool:
        pool = list(attempts)
    return max(pool, key=lambda r: (r["score"], -r["attempt"]))


def _finalize_to_outbox(
    image: Path,
    store: AttemptStore,
    cycle: int,
    ocr_retries: int,
    now: datetime,
    day_dir: Path,
) -> dict:
    """Close a scan cycle into ``outbox/<day>/``.

    Winner (payload present on the best attempt): upsert the ground-truth row,
    chunk non-empty markdown, write ``<stem>_processed.<ext>`` (the BLOB bytes
    the model saw) and ``<stem>_<stamp>_invoice.md`` into the day dir, then
    point the tracking book at them. No winner (no payload at all): still
    upsert a tracking-only row — the invoice was seen and must not be lost —
    with no processed image and no markdown.

    The source is only moved out of the inbox after every store write
    succeeded: a mid-write crash leaves the image reprocessable, and a crash
    during an attempt leaves it untouched (both surface as batch errors,
    never as lost invoices)."""
    attempts = store.cycle_history(image).get("attempts", [])
    if not attempts:
        raise RuntimeError(f"cycle {cycle} for {image} has no attempts to finalize")
    best = _best_attempt(attempts)
    best_score = best["score"]
    base = {
        "cycle": cycle,
        "ocr_retries": ocr_retries,
        "best_score": best_score,
        "best": {
            "attempt": best["attempt"],
            "score": best_score,
            "outcome": best["outcome"],
            "config": best["config"],
        },
    }
    inv_store = _sqlite_store()

    # Best-preservation guard: an earlier cycle already kept an extraction at
    # least this good — the existing row, outputs, and files are untouched.
    # The guard only holds while that kept row still exists: an operator who
    # erased it afterwards left nothing preserved, so this cycle must be
    # stored — erase + re-ingest of the same image is the restore path, and a
    # skipped write there would report SUCCESS and restore nothing.
    kept = store.best_score_before(image, cycle)
    if kept is not None and kept >= best_score:
        kept_row = inv_store.get_by_image_path(image)
        if kept_row is not None:
            moved = _move_original(image, day_dir)
            store.finalize_best(image, cycle, best["id"], None)
            return {
                **base,
                "disposition": "kept-previous",
                "extraction_status": best["outcome"],
                "original_path": str(moved),
                "processed_path": None,
                "markdown_path": None,
                "row_id": kept_row["id"],
                "chunks": 0,
            }

    if best["payload"] is None:
        # Every attempt failed (e.g. Ollama was down the whole cycle): no
        # ground-truth payload to store, but the row exists so the tracking
        # book — and any re-scan — knows this invoice was seen and failed.
        # Empty payload resolves no identity, so this is the ``unidentified``
        # path-keyed branch of the identity upsert — same row as before.
        row_id = inv_store.upsert_invoice_by_identity({}, str(image)).row_id
        moved = _move_original(image, day_dir)
        inv_store.set_tracking(
            row_id,
            extraction_status=best["outcome"],
            ocr_retries=ocr_retries,
            best_score=best_score,
            markdown_path=None,
            original_path=str(moved),
            processed_path=None,
        )
        store.finalize_best(image, cycle, best["id"], None)
        return {
            **base,
            "disposition": "outbox",
            "extraction_status": best["outcome"],
            "identity_action": "unidentified",
            "original_path": str(moved),
            "processed_path": None,
            "markdown_path": None,
            "row_id": row_id,
            "chunks": 0,
        }

    # A winner: the outputs and the row come first, the file move last.
    payload = best["payload"]
    markdown = _render_markdown_guarded(best["html"]) or ""
    md_path = day_dir / f"{image.stem}_{now.strftime('%Y-%m-%d-%H%M%S')}_invoice.md"
    if markdown.strip():
        md_path.write_text(markdown, encoding="utf-8")

    processed_path = day_dir / f"{image.stem}_processed{image.suffix}"
    proc_bytes = store.enhanced_bytes(image, cycle, best["attempt"])
    if proc_bytes is None:
        raise RuntimeError(
            f"winner attempt {best['attempt']} of {image} has no stored enhanced "
            "image — the attempt table and the BLOB contract disagree"
        )
    processed_path.write_bytes(proc_bytes)

    # Guardrail gate on the untrusted OCR text, BEFORE the store writes.
    # Same fail policies as ``_finalize``: ``blocked`` → zero store writes
    # (no row, no clean_text, no chunks, and NO tracking row — there is no
    # row to point at, and writing one would clobber a re-ingest), the
    # original still moves into the day dir, the cycle still closes.
    # ``error`` → fail open, note it, proceed: an unattended scan must not
    # silently drop good extractions over a rail outage.
    decision = check_ingestion(markdown)
    # P4.3: record at the decision point, BEFORE the blocked early-return
    # below — a blocked verdict writes no invoice row, but it must still
    # leave an audit row. Fail-soft: never changes the verdict below.
    gate_audit.record_decision(
        who=str(image),
        gate="ingestion",
        decision=decision,
        text=markdown,
        model=load_config().llm_model,
    )
    if decision.verdict == "error":
        logger.error(
            "guardrails ingestion gate error (rail=%r): %r",
            decision.rail,
            decision.reason,
        )

    if decision.verdict == "blocked":
        moved = _move_original(image, day_dir)
        store.finalize_best(image, cycle, best["id"], str(processed_path))
        return {
            **base,
            "disposition": "outbox",
            "extraction_status": "GUARDRAIL_BLOCKED",
            "original_path": str(moved),
            "processed_path": str(processed_path),
            "markdown_path": str(md_path) if markdown.strip() else None,
            "row_id": None,
            "chunks": 0,
            "guardrails": {
                "verdict": decision.verdict,
                "rail": decision.rail,
                "reason": decision.reason,
            },
        }

    upsert = inv_store.upsert_invoice_by_identity(payload, str(image))
    row_id = upsert.row_id
    md_written = bool(markdown.strip())
    if md_written and upsert.action in ("created", "unidentified"):
        # A fresh row owns this run's text; a stored row (merged or
        # quarantined) wins verbatim — data, clean_text, and chunks all stay.
        inv_store.set_clean_text(row_id, clean_text(markdown))
        chunks = _chroma_store().add_chunks(row_id, markdown)
    else:
        chunks = 0
    # Quarantined: the upsert already flagged the stored row MANUAL_REVIEW —
    # the report below must agree; best["outcome"] must never clobber it.
    quarantined = upsert.conflict is not None

    moved = _move_original(image, day_dir)
    if upsert.action in ("created", "unidentified"):
        # A fresh or path-keyed row is ours: record this run in the tracking
        # book. A stored row (merged or quarantined) stays untouched — the
        # first run's tracking book wins, so it keeps pointing at the
        # original that created the row, not at whichever duplicate landed
        # last.
        inv_store.set_tracking(
            row_id,
            extraction_status=best["outcome"],
            ocr_retries=ocr_retries,
            best_score=best_score,
            markdown_path=str(md_path) if md_written else None,
            original_path=str(moved),
            processed_path=str(processed_path),
        )
    store.finalize_best(image, cycle, best["id"], str(processed_path))
    result: dict = {
        **base,
        "disposition": "outbox",
        "extraction_status": "MANUAL_REVIEW" if quarantined else best["outcome"],
        "identity_action": upsert.action,
        "original_path": str(moved),
        "processed_path": str(processed_path),
        "markdown_path": str(md_path) if md_written else None,
        "row_id": row_id,
        "chunks": chunks,
    }
    if quarantined:
        # The stored row holds this identity; the stored extraction wins.
        # The contradiction is data: it must read plainly out of the report.
        result["conflict"] = upsert.conflict
    if decision.verdict == "error":
        # Failed-open: the row exists, but the batch must show the rail
        # never got a verdict on this one.
        result["guardrails"] = {
            "verdict": decision.verdict,
            "rail": decision.rail,
            "reason": decision.reason,
        }
    return result


# --- P3.7: durable jobs ---------------------------------------------------------
#
# The batch is a queue now: each image gets a ``jobs`` row (same SQLite
# file as the attempt store) that an operator can watch while it runs and
# read after the process is gone. Plain winners delete their row — the
# attempt table is the history; everything that needs a human keeps it.


def _settle_open_cycle(image: Path, store: AttemptStore) -> None:
    """Close the cycle a crashed run left open, so a fresh cycle may start.

    ``_fresh_cycle_for_extract`` refuses to restart an open cycle — right
    for the agent tools, but a killed batch needs exactly that escape
    hatch. Closing with no promoted image is lossless: the attempt rows
    keep the full history, and a later rerun still wins through the
    kept-previous guard."""
    latest = store.latest_cycle(image)
    if latest is None or store.cycle_is_closed(image):
        return
    attempts = store.cycle_history(image).get("attempts", [])
    best = max(attempts, key=lambda a: (a["score"], a["id"])) if attempts else None
    store.finalize_best(image, latest, best["id"] if best is not None else None, None)


def _quarantine_original(report: dict, outbox: Path) -> Path:
    """Copy a reviewed original into ``<outbox>/quarantine/``.

    It is a **copy, not a move**: the day-dir original is the reference the
    tracking row points at (``original_path``), and the no-winner ERROR path
    keeps it there on purpose — moving it would break that reference. The
    copy is byte-identical, so reprocessing from it hits the same identity
    and never spawns a duplicate row.

    A re-scan of the same stem on the same day lands a second
    ``<stem>_original<ext>``; the quarantine dir must not clobber the
    earlier review, so collisions get a ``_1``, ``_2``, ... suffix."""
    src = Path(report["original_path"])
    quarantine = outbox / "quarantine"
    quarantine.mkdir(parents=True, exist_ok=True)
    dest = quarantine / src.name
    counter = 1
    while dest.exists():
        dest = quarantine / f"{src.stem}_{counter}{src.suffix}"
        counter += 1
    dest.write_bytes(src.read_bytes())
    return dest


def _settle_job(image: Path, report: dict, outbox: Path, job: JobStore) -> dict:
    """Land the job's terminal state from the finalize report.

    ``GUARDRAIL_BLOCKED`` (the rail said no), a quarantined identity
    conflict (``extraction_status`` "MANUAL_REVIEW"), a budget spent below
    threshold, or a cycle whose attempts produced no payload at all →
    ``MANUAL_REVIEW``: the day-dir original is copied to the quarantine
    dir and the job row keeps the note. A plain winner — or a kept-previous rerun
    of one — needs no human, so the row is deleted and the attempt table
    stays the audit trail. A *successful reprocess of a review-queue copy*
    additionally archives that copy's bytes under
    ``<outbox>/quarantine/resolved/`` (``quarantine_resolved`` in the
    report): ``_move_original`` already carried it into the day dir, so
    without the archive the item would leave the review queue with no
    trace at the quarantine location — only the event log.

    The rail-``error`` fail-open case deliberately lands here as success:
    the row was written, and an unattended batch must not start flagging
    invoices over a rail outage — the report's ``guardrails`` block is the
    audit trail for that."""
    status = report.get("extraction_status")
    best_outcome = (report.get("best") or {}).get("outcome")
    needs_review = status in ("GUARDRAIL_BLOCKED", "MANUAL_REVIEW") or best_outcome in (
        OUTCOME_MANUAL_REVIEW,
        OUTCOME_ERROR,
    )
    if report.get("disposition") == "kept-previous":
        # An earlier cycle already kept an extraction at least this good —
        # whatever needs review was flagged when that row was created; this
        # run is just a rerun of a known invoice.
        needs_review = False
    if needs_review:
        dest = _quarantine_original(report, outbox)
        job.finish(image, STATE_MANUAL_REVIEW, detail=f"{status} — quarantined: {dest}")
        report["quarantine"] = str(dest)
    else:
        job.remove(image)
        resolved = _archive_resolved_copy(image, report, outbox)
        if resolved is not None:
            report["quarantine_resolved"] = str(resolved)
    return report


def _archive_resolved_copy(image: Path, report: dict, outbox: Path) -> Path | None:
    """Archive a successfully-resolved review-queue copy under
    ``<outbox>/quarantine/resolved/``.

    ``_move_original`` has already carried the copy into the day dir
    (``report["original_path"]``), and the job row is deleted by the caller
    — so both queue entries (top-level quarantine file + job row) vanish.
    The archive is a byte copy, not the reference: the day-dir original and
    any tracking-row ``original_path`` keep pointing at the day dir. The
    ``resolved/`` subdir is outside ``quarantine_list``'s top-level file
    scan, so the queue reads clean while the trace stays where the queue
    lives. Collisions (a re-resolve of the same stem) get a ``_1``, ``_2``,
    ... suffix, exactly like ``_quarantine_original``.

    Returns the archive path, or ``None`` when the source was not a copy in
    the review queue (the common case: reprocess from inbox or day dir)."""
    quarantine = Path(outbox) / "quarantine"
    if image.resolve().parent != quarantine.resolve():
        return None
    src = Path(report.get("original_path") or "")
    if not src.is_file():
        return None
    dest_dir = quarantine / "resolved"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / image.name
    counter = 1
    while dest.exists():
        dest = dest_dir / f"{image.stem}_{counter}{image.suffix}"
        counter += 1
    dest.write_bytes(src.read_bytes())
    return dest


def _process_one_image(
    image: Path,
    outbox: Path,
    now: datetime,
    day_dir: Path,
    store: AttemptStore,
    job: JobStore,
) -> dict:
    """One image, full budget — the shared body of ``process_inbox`` and
    ``reprocess``.

    Settle whatever a crashed run left open, then run the deterministic
    attempt schedule (attempt 1 baseline, retries stack the fixed schedule
    cumulatively; a SUCCESS closes the cycle early — that is also what keeps
    a good image from ever sending its worse variants to the model),
    finalize into the day dir, and land the job's terminal state."""
    job.upsert(image, STATE_QUEUED)
    _settle_open_cycle(image, store)
    cycle = _fresh_cycle_for_extract(store, image)

    cfg = PreprocessConfig.from_dict(None)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if attempt in INBOX_KNOB_SCHEDULE:
            cfg = cfg.with_overrides(INBOX_KNOB_SCHEDULE[attempt])
        result = _run_attempt(image, store, cycle, attempt, cfg, job=job)
        if _should_finalize(result["outcome"], attempt):
            break

    job.set_state(image, STATE_FINALIZING)
    report = _finalize_to_outbox(image, store, cycle, attempt, now, day_dir)
    return _settle_job(image, report, outbox, job)


def process_inbox(inbox, outbox, store: AttemptStore) -> dict:
    """P3: the unattended inbox → outbox scan, as durable jobs (P3.7).

    Every image in ``inbox`` gets one full cycle — best-of-``MAX_ATTEMPTS``
    with a deterministic knob schedule — and finalizes into
    ``outbox/<YYYY-MM-DD>/``:

      * ``<stem>_original.<ext>``    the source, moved, never deleted
      * ``<stem>_processed.<ext>``   the winning enhanced bytes (absent when
                                     no attempt produced a payload)
      * ``<stem>_<stamp>_invoice.md`` the winning markdown (same condition)

    Each image also drives a row in the ``jobs`` table (same SQLite file as
    ``store``): QUEUED → EXTRACTING → SCORING → FINALIZING, then the row is
    deleted (plain winner) or terminal — ``MANUAL_REVIEW`` (review note in
    ``detail``, original copied to ``<outbox>/quarantine/``) or ``ERRORED``
    (cycle crashed, the image stays in the inbox for ``reprocess``).

    Non-image files stay where they are. A crash inside one image's cycle is
    contained to that image — it lands in ``errors`` and its job row; the
    batch keeps going. Returns
    ``{"inbox", "outbox", "processed", "errors", "results"}`` with the
    results in sorted inbox order, one per processed image (row id,
    disposition, tracking paths, chunk count).

    ``store`` is this process's ``AttemptStore``; the ground-truth and chunk
    stores come from the config-bound factories (tests override both)."""
    inbox = Path(inbox)
    outbox = Path(outbox)
    if not inbox.is_dir():
        raise FileNotFoundError(f"inbox not found: {inbox}")

    now = datetime.now()
    day_dir = outbox / now.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        (
            p
            for p in inbox.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name,
    )

    errors: list[dict] = []
    results: list[dict] = []
    job = JobStore(db_path=store.db_path)
    try:
        for image in images:
            try:
                report = _process_one_image(image, outbox, now, day_dir, store, job)
            except Exception as exc:  # noqa: BLE001 — one image must not sink the batch
                job.finish(image, STATE_ERRORED, detail=f"{type(exc).__name__}: {exc}")
                errors.append({"image": str(image), "error": f"{type(exc).__name__}: {exc}"})
            else:
                results.append({"image": str(image), **report})
    finally:
        job.close()

    return {
        "inbox": str(inbox),
        "outbox": str(outbox),
        "processed": len(results),
        "errors": errors,
        "results": results,
    }


def reprocess(image: str | Path, store: AttemptStore, outbox: str | Path | None = None) -> dict:
    """P3.7: re-run one image through a full extraction cycle.

    The image can be anywhere the batch left it: still in the inbox after an
    ``ERRORED`` cycle, in the quarantine dir after a ``MANUAL_REVIEW``, or a
    day-dir original. A cycle a crashed run left open is settled first (its
    attempts stay in the history), then one full best-of-``MAX_ATTEMPTS``
    cycle runs — same schedule, same finalize — into
    ``<outbox>/<YYYY-MM-DD>/``, and the image's job row lands its terminal
    state like the batch does.

    ``outbox`` defaults to the config's outbox dir; tests pass one under
    ``tmp_path``. Returns the per-image report (plus ``quarantine`` when it
    needs a human); raises ``FileNotFoundError`` for a missing image."""
    image = Path(image).expanduser()
    if not image.exists():
        raise FileNotFoundError(f"image not found: {image}")
    if outbox is None:
        outbox = load_config().outbox_dir
    outbox = Path(outbox)
    now = datetime.now()
    day_dir = outbox / now.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)

    job = JobStore(db_path=store.db_path)
    try:
        return _process_one_image(image, outbox, now, day_dir, store, job)
    finally:
        job.close()


def quarantine_list(store: AttemptStore, outbox: str | Path | None = None) -> dict:
    """P3.7: the operator's review queue — what a human still has to look at.

    Every job row in a terminal state (``MANUAL_REVIEW`` with its review
    note, ``ERRORED`` with its crash text, newest first) plus the quarantine
    dir's contents (top-level files only — the ``resolved/`` archive subdir
    is listed separately as ``resolved``). ``outbox`` defaults to the
    config's outbox dir; the quarantine dir is ``<outbox>/quarantine/``."""
    if outbox is None:
        outbox = load_config().outbox_dir
    quarantine = Path(outbox) / "quarantine"
    files = sorted(p.name for p in quarantine.iterdir() if p.is_file()) if quarantine.is_dir() else []
    resolved_dir = quarantine / "resolved"
    resolved = (
        sorted(p.name for p in resolved_dir.iterdir() if p.is_file())
        if resolved_dir.is_dir()
        else []
    )
    with JobStore(db_path=store.db_path) as job:
        jobs = [row for row in job.list() if row["state"] in TERMINAL_STATES]
    return {
        "quarantine_dir": str(quarantine),
        "jobs": jobs,
        "files": files,
        "resolved": resolved,
    }


def get_attempt_history(
    image_path: str | Path,
    store: AttemptStore,
    max_attempts: int = 20,
) -> dict:
    """The latest preprocessing cycle for an image, for inspection and tuning.

    Returns every attempt's knob set, score, metrics, and outcome (in attempt
    order, up to ``max_attempts`` newest), plus who won (``best_attempt_id``)
    and the promoted winner image (``best_processed_path``). The image doesn't
    have to exist on disk — its resolved path still resolves to its cycle.

    When the image has never been through extraction the result is
    ``{"image": ..., "cycle": None, "attempts": []}``.
    """
    image = Path(image_path)
    if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts < 1:
        raise ValueError(f"max_attempts must be a positive integer, got {max_attempts!r}")

    hist = store.cycle_history(image)
    if not hist:
        return {"image": str(image), "cycle": None, "attempts": []}
    return {
        "image": str(image),
        "cycle": hist["cycle"],
        "attempts": hist["attempts"][-max_attempts:],
        "best_attempt_id": hist["best_attempt_id"],
        "original_image_path": hist["original_image_path"],
        "best_processed_path": hist["best_processed_path"],
    }
