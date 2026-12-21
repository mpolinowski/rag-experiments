"""LLM drafting layer + grounding verifier + deterministic fallback (P3).

The model drafts reviewer notes over mismatches the code has ALREADY classified.
It never re-classifies, never decides, and never touches the queue vocabulary —
those are code's job (reconcile.py, queue.py). "Model proposes, code disposes."

Three hard guarantees (MISSION.md P3 gate):

1. Schema-checked — model output must be a JSON object with exactly the keys
   ``note`` and ``suggested_action``, both non-empty strings. Anything else is
   rejected; extra keys are violations, not niceties.
2. Grounded — every number in a drafted note must appear verbatim in the
   entry's own detail/evidence text. An invented figure ("6.7% above PO")
   fails the verifier and is discarded, even when it is arithmetically
   derivable: a number in no source record is a number in no audit trail.
3. Fallback, logged — any schema/grounding/endpoint failure drops to a
   deterministic template, and the rejection reason is recorded on the draft
   (``verifier``) and reported through ``on_fallback``. Never silent, never a
   crash: drafting is advisory and must not take a reconcile run down.

The endpoint is an OpenAI-compatible ``/chat/completions`` URL (local Strata,
same pattern as the netops family), called with stdlib urllib so the package
stays dependency-free. The client is an injected seam: the offline suite
injects fakes and never touches the network; only the ``live``-marked test
dials out.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass

from .config import ModelConfig, load_model_config
from .queue import ExceptionEntry, ExceptionQueue

# The client seam: takes chat messages, returns the model's raw text.
ModelClient = Callable[[list[dict[str, str]]], str]

# Strict output schema. The model has exactly two jobs — write a note, suggest
# an action — so the schema allows exactly those two keys.
_DRAFT_KEYS = ("note", "suggested_action")
_MAX_NOTE_CHARS = 1000

# Deterministic per-code suggestions for the fallback path. Templates in code,
# not model output: the fallback must work when the model does not.
_SUGGESTED_ACTIONS = {
    "price_drift": "Confirm the supplier's price change or dispute the invoice line.",
    "missing_gr": "Check the receiving log for the missing goods receipt.",
    "qty_mismatch": "Confirm the shipment deviation with the supplier and the warehouse.",
    "unit_mismatch": "Have the supplier reissue the invoice with the correct pack size.",
    "orphan_gr": "Identify which purchase order this receipt belongs to.",
}

# Inventory-domain suggestions (MISSION.md extension #4). Keyed lookup stays
# per-code, but the two domains share the code name "unit_mismatch" with
# different meanings — supplier invoice vs. count sheet — so the inventory
# dict is separate and _fallback picks by entry.kind.
_INVENTORY_SUGGESTED_ACTIONS = {
    "ledger_drift": "Reconcile the stock book against the movement log and post the missing or corrected transaction.",
    "missing_count": "Schedule a cycle count for this SKU.",
    "stock_mismatch": "Verify the physical stock and investigate the deviation before adjusting the book.",
    "unit_mismatch": "Correct the count sheet's pack claim or the item master.",
    "orphan_count": "Identify which stock book entry this count belongs to.",
}
_DEFAULT_SUGGESTION = "Review the attached records before signing off."

_SOURCE_MODEL = "model"
_SOURCE_FALLBACK = "fallback"


class DraftError(Exception):
    """Model output failed schema validation, or the endpoint misbehaved."""


@dataclass(frozen=True)
class DraftNote:
    """One drafted reviewer note. ``source`` says where it came from.

    ``verifier`` is None for a clean model draft; for a fallback it carries the
    rejection reason (schema violation, ungrounded numbers, endpoint error) —
    the receipt that proves the fallback was logged, not silent.
    """

    entry_id: str
    note: str
    reason_code: str  # from the classification, never from the model
    suggested_action: str
    source: str  # "model" | "fallback"
    verifier: str | None


# --- the grounding verifier -------------------------------------------------

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")


def _extract_numbers(text: str) -> set[str]:
    """Literal numeric tokens, thousand separators dropped."""
    return {m.group(0).replace(",", "") for m in _NUMBER_RE.finditer(text)}


def check_grounding(note: str, corpus: str) -> tuple[bool, list[str]]:
    """Every number in ``note`` must appear verbatim in ``corpus``.

    Literal string matching is deliberate ("appear verbatim", MISSION.md): a
    model that computes 6.7% from 0.16 vs 0.15 has invented a number that is
    in no source record, and the verifier must catch it. False rejections are
    the safe direction — they fall back to the template, which is always
    grounded by construction.
    """
    corpus_numbers = _extract_numbers(corpus)
    ungrounded = sorted(n for n in _extract_numbers(note) if n not in corpus_numbers)
    return (not ungrounded, ungrounded)


def _grounding_corpus(entry: ExceptionEntry) -> str:
    """The only facts a draft may cite: the entry's own detail + evidence."""
    return entry.detail + " " + json.dumps(entry.evidence, sort_keys=True)


# --- schema validation ------------------------------------------------------

def _parse_model_output(raw: str) -> tuple[str, str]:
    """Strict schema: a JSON object with exactly {note, suggested_action}.

    Raises DraftError on anything else — wrong shape, wrong types, missing or
    extra keys, empty strings, absurd length.
    """
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise DraftError(f"response is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DraftError("response JSON is not an object")

    keys = set(payload)
    problems = []
    missing = sorted(set(_DRAFT_KEYS) - keys)
    extra = sorted(keys - set(_DRAFT_KEYS))
    if missing:
        problems.append(f"missing keys {missing}")
    if extra:
        problems.append(f"unexpected keys {extra}")
    if problems:
        raise DraftError("schema violation: " + "; ".join(problems))

    note, action = payload["note"], payload["suggested_action"]
    if not isinstance(note, str) or not note.strip():
        raise DraftError("'note' must be a non-empty string")
    if not isinstance(action, str) or not action.strip():
        raise DraftError("'suggested_action' must be a non-empty string")
    if len(note) > _MAX_NOTE_CHARS:
        raise DraftError(f"'note' exceeds {_MAX_NOTE_CHARS} characters")
    return note.strip(), action.strip()


# --- the prompt -------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a procurement reconciliation assistant writing short notes for "
    "human reviewers of purchase-order exceptions. You never make decisions "
    "and you never invent facts. Reply with a single JSON object and nothing "
    "else."
)

# Inventory-domain prompt (MISSION.md extension #4): same contract — short
# grounded notes, no decisions, JSON only — different records.
_INVENTORY_SYSTEM_PROMPT = (
    "You are an inventory reconciliation assistant writing short notes for "
    "human reviewers of stock exceptions. You never make decisions "
    "and you never invent facts. Reply with a single JSON object and nothing "
    "else."
)

_INVENTORY_KINDS = ("stock_hold", "orphan_count")


def _draft_messages(entry: ExceptionEntry) -> list[dict[str, str]]:
    """The prompt: the entry's OWN facts, the final classification, and the
    two rules that keep the model inside the audit trail."""
    facts = {
        "sku": entry.sku,
        "primary_code": entry.primary_code,
        "subtype": entry.subtype,
        "detail": entry.detail,
        "evidence": entry.evidence,
    }
    if entry.kind in _INVENTORY_KINDS:
        system = _INVENTORY_SYSTEM_PROMPT
        flagged = "this stock record"
    else:
        system = _SYSTEM_PROMPT
        flagged = "this purchase-order line"
    user = (
        f"A reconciliation engine has flagged {flagged}. "
        "The classification in the facts below is FINAL — do not re-classify "
        "it and do not question it.\n\n"
        f"{json.dumps(facts, indent=2, sort_keys=True)}\n\n"
        "Draft a reviewer note. Rules:\n"
        "- \"note\": 1-3 sentences for a human reviewer. Use ONLY numbers that "
        "appear in the facts above, exactly as written. Do not compute "
        "percentages or differences.\n"
        "- \"suggested_action\": one short sentence. The reviewer decides; you "
        "only suggest.\n"
        "- Reply with JSON only: "
        '{"note": "...", "suggested_action": "..."}.'
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# --- the endpoint client ----------------------------------------------------

def openai_compatible_client(cfg: ModelConfig | None = None) -> ModelClient:
    """The default client: one POST to an OpenAI-compatible endpoint.

    Stdlib only, on purpose — the drafting layer is a single structured call,
    not an agentic loop, and it does not justify a dependency.
    """
    cfg = cfg or load_model_config()
    url = cfg.base_url.rstrip("/") + "/chat/completions"

    def complete(messages: list[dict[str, str]]) -> str:
        body = json.dumps(
            {
                "model": cfg.model_id,
                "messages": messages,
                "temperature": cfg.temperature,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {cfg.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=cfg.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            # ValueError covers a non-JSON body; URLError covers connection
            # and HTTP errors. Both are endpoint failures, not programming bugs.
            raise DraftError(f"endpoint call failed: {exc}") from exc
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise DraftError(f"malformed endpoint response: {exc}") from exc

    return complete


# --- drafting ---------------------------------------------------------------

def draft_entry(entry: ExceptionEntry, client: ModelClient) -> DraftNote:
    """Draft one note. Every model failure falls back — drafting is advisory
    and must never take a reconcile run down.

    The reason code is the classification's, never the model's: even a
    "helpful" model that injects one fails the schema check.
    """
    try:
        raw = client(_draft_messages(entry))
        note, suggested_action = _parse_model_output(raw)
    except Exception as exc:
        # DraftError and JSON problems are the expected failures; anything a
        # badly-behaved client raises still falls back, with the reason logged.
        return _fallback(entry, f"{type(exc).__name__}: {exc}")

    grounded, ungrounded = check_grounding(note, _grounding_corpus(entry))
    if not grounded:
        return _fallback(entry, f"ungrounded numbers in model note: {ungrounded}")

    return DraftNote(
        entry_id=entry.entry_id,
        note=note,
        reason_code=entry.primary_code,
        suggested_action=suggested_action,
        source=_SOURCE_MODEL,
        verifier=None,
    )


def _fallback(entry: ExceptionEntry, reason: str) -> DraftNote:
    """The deterministic template. Grounded by construction: it cites only the
    entry's own detail, which is part of the grounding corpus, and the template
    words carry no numbers of their own."""
    if entry.kind == "orphan_gr":
        records = "the attached goods-receipt reference"
    elif entry.kind == "orphan_count":
        records = "the attached cycle-count reference"
    elif entry.kind == "stock_hold":
        records = ("the attached item master, stock book, movement log "
                   "and cycle-count records")
    else:
        records = "the attached item master, PO, goods receipt and invoice records"
    if entry.kind in _INVENTORY_KINDS:
        suggestion = _INVENTORY_SUGGESTED_ACTIONS.get(
            entry.primary_code, _DEFAULT_SUGGESTION
        )
    else:
        suggestion = _SUGGESTED_ACTIONS.get(entry.primary_code, _DEFAULT_SUGGESTION)
    return DraftNote(
        entry_id=entry.entry_id,
        note=f"{entry.detail.rstrip('. ')}. Review {records} before signing off.",
        reason_code=entry.primary_code,
        suggested_action=suggestion,
        source=_SOURCE_FALLBACK,
        verifier=reason,
    )


def annotate_queue(
    queue: ExceptionQueue,
    client: ModelClient,
    *,
    on_fallback: Callable[[str, str], None] | None = None,
) -> list[DraftNote]:
    """Draft a note for every queued entry; attach it to the entry.

    ``on_fallback(entry_id, reason)`` fires each time the deterministic
    template is used — the CLI wires it to stderr so a fallback is never
    silent. Returns the notes in queue order.
    """
    notes: list[DraftNote] = []
    for entry in queue.entries:
        note = draft_entry(entry, client)
        entry.draft = asdict(note)
        if note.source == _SOURCE_FALLBACK and on_fallback is not None:
            on_fallback(note.entry_id, note.verifier or "unspecified reason")
        notes.append(note)
    return notes