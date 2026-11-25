"""The extraction retry loop: attempt policy, cycle lifecycle, finalize.

Ported from the ``invoice_extractor`` POC's ``tools/main.py`` — the same
behavior, without the MCP layer and the HTML/Markdown passes:

  * ``extract_invoice_from_image`` — attempt #1 of a fresh cycle.
  * ``retry_preprocessing``        — attempts #2..#4 on the still-open cycle.
  * ``get_attempt_history``        — the latest cycle's attempts for inspection.

Cycle policy (one source image = one cycle, ``MAX_ATTEMPTS`` = 4):
  * attempt #1 is the extract call; attempts 2..4 are retries with different
    knob sets (cumulative — unlisted knobs keep the previous value);
  * every attempt is scored deterministically in [0..1] (no model confidence)
    and recorded in the attempt store — the enhanced image, the payload,
    and the metrics all live in the row, so finalize can reconstruct the
    winner from the database in a later call;
  * a cycle closes on its first SUCCESS or when the budget is spent — the
    closing step (``_finalize``) picks the cycle's best attempt, refuses to
    clobber a better extraction an earlier cycle already kept, and promotes
    the winner's enhanced image to ``<stem>_processed.<ext>``.

Functions take an explicit ``AttemptStore`` — the caller owns its
connection (and closes it), keeping the loop library-shaped and testable.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import requests

from .invoice_json import extract_invoice_lenient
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


def _report_failure(error: Exception) -> dict:
    if isinstance(error, requests.RequestException):
        status = "api_error"  # Ollama unreachable — the model pass needs it.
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
) -> dict:
    """One attempt, end to end.

    Preprocess → write the enhanced image to a scratch file (the source is
    never touched) → extraction on the scratch → clean up the scratch →
    score → record. Returns that attempt's working report: outcome, score,
    config, metrics, and the json pass block. This records the attempt row;
    persistence of the winner happens at finalize."""
    enhanced = process(load_image(image), cfg)
    enhanced_bytes = encode_image(enhanced, image)

    scratch = image.parent / f"{image.stem}__preproc_{cycle}_{attempt}{image.suffix}"
    payload: dict | None = None
    failed: list[str] = []
    json_block: dict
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
    finally:
        scratch.unlink(missing_ok=True)

    quality = assess(payload, failed)
    outcome = _outcome_for(payload, quality.score, attempt)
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
    )
    return {
        "outcome": outcome,
        "score": quality.score,
        "config": config_dict,
        "metrics": quality.to_metrics_dict(),
        "json": json_block,
    }


def _attempt_report(image: Path, cycle: int, attempt: int, result: dict) -> dict:
    """Mid-cycle answer: the attempt's numbers + a hint steering the agent."""
    report: dict = {"image": str(image), "cycle": cycle, "attempt": attempt, **result}
    if result["outcome"] == OUTCOME_RETRYABLE:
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


def _payload_failed_fields(payload: dict) -> list[str]:
    """Top-level fields marked ``"ERROR"`` in a lenient payload — the
    lenient pass's own failure markers, re-derived at finalize."""
    return [name for name, value in payload.items() if value == "ERROR"]


def _finalize(image: Path, store: AttemptStore, cycle: int) -> dict:
    """Close the cycle.

    Picks the best attempt of the cycle (max score, tie → earliest attempt),
    refuses to clobber a better extraction kept by an earlier cycle, and — on
    a payload win — writes the JSON output beside the source and promotes the
    winning enhanced image. Ground-truth row + chunk storage arrive with the
    storage wiring phase."""
    attempts = store.cycle_history(image).get("attempts", [])
    if not attempts:
        raise RuntimeError(f"cycle {cycle} for {image} has no attempts to finalize")
    # attempts is attempt-ordered, so max(score, -attempt) = best score,
    # earliest attempt wins ties.
    best = max(attempts, key=lambda r: (r["score"], -r["attempt"]))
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
    # an earlier cycle already kept and scored at least this well.
    kept = store.best_score_before(image, cycle)
    if kept is not None and kept >= best_score:
        report["json"] = {"success": False, "status": "kept-previous", "output": None}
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

    if payload is None:
        # No attempt in the cycle ever produced a payload (e.g. Ollama was
        # down the whole time): nothing extractable to keep.
        report["json"] = {
            "success": False,
            "status": "no_payload",
            "failed_fields": list(best["metrics"].get("missing_fields", [])),
            "output": None,
        }
        report["storage"] = {
            "row_id": None,
            "disposition": "none",
            "chunks": 0,
            "reason": "no ground-truth row (the JSON pass produced no payload)",
        }
        store.finalize_best(image, cycle, best["id"], None)
        return report

    # A winner: the source never moves — the JSON output is written beside it.
    failed_fields = _payload_failed_fields(payload)
    json_path = image.parent / f"{image.stem}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report["json"] = {
        "success": not failed_fields,
        "status": "ok" if not failed_fields else "errors_marked",
        "failed_fields": failed_fields,
        "output": str(json_path),
    }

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
