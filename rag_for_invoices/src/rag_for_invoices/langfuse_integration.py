"""Opt-in Langfuse integration: tracing of every chat run + managed prompts.

Ported from instar-wiki's ``langfuse_backend`` implementation (P7).
Everything here is fail-soft, so the pipeline runs identically with Langfuse
missing, unconfigured, or unreachable:

1. **Tracing** — when both API keys are present, every ``agent.chat()`` run
   is sent to Langfuse: the graph run, every LLM generation, and every tool
   call (``CallbackHandler`` on the graph config + ``propagate_attributes``
   for the trace name/session, the same pattern as the
   ``langgraph_hello_langfuse`` reference app).

2. **Prompt management** — the pipeline's four prompts (see ``prompts.py``,
   resolved at call time) come from the Langfuse prompt registry first
   (``client.get_prompt(name, type="text", label=...)``) and fall back to
   the hardcoded POC strings in ``prompts.py`` on ANY problem: missing
   dependency, missing keys, unreachable server, unknown prompt, missing
   label.

3. **A/B canary** — variants mix by run: each drawn run is bucketed
   exactly ONCE (``run_scope``), with probability ``LANGFUSE_AB_RATIO``
   (default 0.5) the whole run is served the ``staging`` (release-canary)
   variants and otherwise ``production``. A name that has no ``staging``
   version transparently resolves to ``production`` for that run, so a
   drawn run never leaves production/staging and never reaches the
   hard-coded fallback — no API pre-check, per name.
   ``testing`` is the harness/developer golden arm, reachable ONLY by
   explicit pin (``run_scope("testing")``, ``agent.chat(label="testing")``)
   and never served by a draw.

   **Per-session seal** — with a non-empty ``session_id`` and no canonical
   pin, the canary draw happens ONCE PER SESSION (on the session's first
   unlabeled question) and the result is remembered: every later question
   with the same ``session_id`` sees the SAME label for the lifetime of
   the process, including questions that a per-run draw would not have
   sampled (see :func:`session_seal`). A canonical pin (``production`` /
   ``testing`` / ``staging``) is authoritative: it is served as-is and
   neither reads nor writes the seal. An explicitly *un*canonical label is
   treated as "no decision": the session's seal decides.

4. **Skill management** — the pipeline skills (see ``skills.py``) come from
   the Langfuse skill registry on the same fail-soft terms:
   ``client.api.skills.get(skill_name=..., label=..., include_content=True)``,
   then per-skill degradation ``<drawn label> -> production -> local file``
   (``skills/<dir>/SKILL.md``). A skill with no ``staging`` version stays
   on its ``production`` text; a fully missing skill resolves to the local
   file. Nothing raises.

Configuration (environment / ``.env`` — all optional):

    LANGFUSE_BASE_URL               e.g. http://localhost:3000
    LANGFUSE_PUBLIC_KEY             e.g. pk-lf-...
    LANGFUSE_SECRET_KEY             e.g. sk-lf-...
    LANGFUSE_TRACING_ENVIRONMENT    development / staging / production
    LANGFUSE_AB_RATIO               fraction of drawn runs that may get the
                                    "staging" canary variants (default 0.5;
                                    0.0 disables A/B)

There is deliberately NO env var for pinning the registry label: the run's
label comes from :func:`run_scope` alone. An env override that re-resolved
the "production" draw to something else would silently corrupt A/B results
(reviewed-and-rejected behavior).

In-process caches bound the damage of an unreachable server: a successful
fetch is served from memory, and a failed lookup is not retried for
``FAILURE_TTL_SECONDS`` (per name AND label).
"""

from __future__ import annotations

import contextvars
import logging
import os
import random
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)

# Trace identity for the chat agent: one trace per question; the session id
# is the CLI conversation, so related turns group together in Langfuse.
TRACE_NAME = "RAG for Invoices Agent"
TRACE_TAGS = ("rag-for-invoices", "langgraph")

# P1: name of the structured event emitted per extraction attempt — one
# Langfuse Event observation whose metadata carries the per-field quality
# breakdown, so an ingestion-quality drop is diagnosable by field.
INGESTION_EVENT_NAME = "extraction_attempt"

# P2: one event name for every non-deterministic fallback hit — the local
# JSONL line (``observability.record_event``) is the alert source of truth,
# and this Langfuse Event is the best-effort remote copy beside it.
FALLBACK_EVENT_NAME = "pipeline_fallback"

# A/B: fraction of drawn runs that may be served the "staging" canary variant.
# P4.4: default 0 — the gate is an explicit operator act (spec: PROD default
# is 0), not a background probability; rollback of a promotion = back to 0
# (RUNBOOK.md), and the run's verdict lands in AB_LOG.md.
DEFAULT_AB_RATIO = 0.0
_AB_RATIO_ENV = "LANGFUSE_AB_RATIO"

# The A/B variant of the run currently executing (one draw per run, see
# run_scope). A contextvar (not a plain global) so concurrent sessions on
# different threads can't inherit each other's variant.
_run_label: contextvars.ContextVar[str] = contextvars.ContextVar(
    "langfuse_run_label", default="production"
)

# In-process prompt cache: serve successful fetches from memory, and do not
# hammer an unreachable server for every agent call. Keyed by (name, label)
# so the A/B variants don't share cache entries.
_SUCCESS_TTL_SECONDS = 60.0
_FAILURE_TTL_SECONDS = 30.0

_lock = threading.Lock()
_client: Any = None
_client_failed = False
_success: dict[tuple[str, str], tuple[float, str, dict[str, Any]]] = {}  # (name, label) -> (mono time, text, config)
_failure: dict[tuple[str, str], float] = {}              # (name, label) -> last failed lookup


def is_configured() -> bool:
    """True when both API keys are present (only then do we talk to Langfuse)."""
    return bool(
        os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
        and os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    )


def _get_client() -> Any:
    """The shared Langfuse client, or None when Langfuse is off/unavailable.

    ``None`` also means "nevermind": callers must treat it as a no-op path
    and must never raise on it.
    """
    global _client, _client_failed
    with _lock:
        if _client is not None:
            return _client
        if _client_failed or not is_configured():
            return None
        try:
            # Imported lazily: the package is an optional dependency at
            # runtime (tests, bare clones) and must never block startup.
            from langfuse import get_client

            _client = get_client()
        except Exception as exc:  # noqa: BLE001 - fail soft, never at import
            logger.warning("Langfuse is configured but unusable: %s", exc)
            _client_failed = True
        return _client


# --------------------------------------------------------------------------- #
# Prompt management                                                            #
# --------------------------------------------------------------------------- #

def ab_ratio() -> float:
    """Fraction of drawn runs that may be served the ``staging`` canary variant.

    Read from the environment at call time (tests can flip it); garbage or
    out-of-range values fall back to the 0.5 default rather than crashing a
    run over a config typo.
    """
    raw = os.environ.get(_AB_RATIO_ENV, "").strip()
    if not raw:
        return DEFAULT_AB_RATIO
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "Invalid %s=%r; using the default %s",
            _AB_RATIO_ENV, raw, DEFAULT_AB_RATIO,
        )
        return DEFAULT_AB_RATIO
    if not 0.0 <= value <= 1.0:
        logger.warning(
            "%s=%s is outside [0, 1]; clamping", _AB_RATIO_ENV, raw
        )
        value = min(1.0, max(0.0, value))
    return value


_CANONICAL_LABELS = ("production", "testing", "staging")

# Per-session canary seals, in insertion order (used for eviction). The
# cap keeps a long-lived, unattended process from growing the dict without
# bound; an evicted session simply draws again on its next question, so the
# canary bucket can flip exactly once after very heavy churn.
_SESSION_SEALS: dict[str, str] = {}
_SESSION_SEAL_CAP = 10_000


def session_seal(session_id: str) -> str:
    """The label sealed for ``session_id``, or ``""`` when none yet.

    Read-only view of the per-session canary seal (see :func:`run_scope`):
    the session's first unlabeled question draws the label and remembers
    it; every later question with the same ``session_id`` is served the
    SAME label. ``""`` means "not sealed yet" (or no session id given).
    """
    sid = (session_id or "").strip()
    if not sid:
        return ""
    with _lock:
        return _SESSION_SEALS.get(sid, "")


def _store_seal(session_id: str, label: str) -> None:  # pragma: no branch
    with _lock:
        _SESSION_SEALS[session_id] = label
        while len(_SESSION_SEALS) > _SESSION_SEAL_CAP:
            _SESSION_SEALS.pop(next(iter(_SESSION_SEALS)), None)


@contextmanager
def run_scope(label: str | None = None,
              session_id: str | None = None) -> Iterator[str]:
    """Bind this run's A/B variant for every prompt lookup inside the block.

    With ``label=None`` (the normal live path) the variant is decided once,
    then bound: with probability :func:`ab_ratio` the whole run is served
    the ``staging`` canary variants, otherwise ``production``. One draw per
    run (or per session, see below) keeps every prompt of a turn on the
    SAME variant. An explicit ``"testing"`` (the harness/developer golden
    arm), ``"staging"``, or ``"production"`` short-circuits the decision
    (harness arms, tests, forced variants) — a drawn run never serves
    ``testing``.

    Per-session seal: with a non-empty ``session_id`` and no canonical pin,
    the decision happens ONCE PER SESSION — on the session's first
    unlabeled question — and is remembered (see :func:`session_seal`);
    every later question with the same ``session_id`` is served the SAME
    label, including questions a per-run draw would not have sampled. A
    canonical pin is authoritative on its own: it neither reads nor writes
    the seal. An explicitly *un*canonical label is treated as "no
    decision": the session's seal decides (the explicit string is
    discarded, as it always was).

    Deliberately there is NO env-var pin for the label (reviewed and
    rejected): an env pin re-buckets traffic silently and corrupts the A/B
    numbers exactly as a broken draw would.

    Yields the variant that was chosen.
    """
    if label not in _CANONICAL_LABELS:
        sid = (session_id or "").strip()
        label = session_seal(sid) if sid else ""
        if not label:
            label = "staging" if random.random() < ab_ratio() else "production"
            if sid:
                _store_seal(sid, label)
    token = _run_label.set(label)
    try:
        yield label
    finally:
        _run_label.reset(token)


def _labels_for_run() -> tuple[str, ...]:
    """This run's label first; experimental labels degrade to production per name.

    This is the "variant exists -> use it, otherwise -> production" rule:
    an experimental run (``testing`` or ``staging``) tries its own label
    first and only falls through to production when that specific name has
    no version under the experimental label (or Langfuse is unreachable).
    """
    label = _run_label.get()
    if label in ("testing", "staging"):
        return (label, "production")
    return ("production",)


def _prompt_with_label(name: str, label: str) -> tuple[str, dict[str, Any]] | None:
    """One label-specific lookup, cached. ``None`` on any failure (never raises).

    Returns the prompt text alongside its Langfuse ``config`` dict so
    callers can surface experiment metadata. A missing or non-dict
    ``config`` degrades to ``{}`` rather than raising: the config is
    metadata, not the prompt.
    """
    key = (name, label)
    now = time.monotonic()
    with _lock:
        cached = _success.get(key)
        if cached is not None and now - cached[0] < _SUCCESS_TTL_SECONDS:
            return cached[1], cached[2]
        failed_at = _failure.get(key)
        if failed_at is not None and now - failed_at < _FAILURE_TTL_SECONDS:
            return None

    if _get_client() is None:
        return None

    try:
        prompt = _get_client().get_prompt(name=name, type="text", label=label)
        text = prompt.compile()
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Langfuse prompt compiled to an empty string")
        raw_config = getattr(prompt, "config", None)
        config = raw_config if isinstance(raw_config, dict) else {}
    except Exception as exc:  # noqa: BLE001 - every failure is a fallback
        logger.info(
            "Langfuse prompt %r (label %r) unavailable (%s)", name, label, exc
        )
        with _lock:
            _failure[key] = time.monotonic()
        return None

    with _lock:
        _success[key] = (time.monotonic(), text, config)
    return text, config


def _first_present(labels, fetch, fallback_text):
    """Try ``fetch(label)`` for each label in turn (in this exact order) and
    return the first non-``None`` result; ``fallback_text`` if it yields none.

    One seam for the two "resolve under the run's labels in order (or a
    pinned single label), else the fallback" loops that used to be
    copy-pasted — the prompt path (:func:`prompt_text_with_config`) and the
    skill path (:func:`skill_text`). The two resolvers disagree on the
    failure signal — ``_prompt_with_label`` returns ``None`` on a miss, while
    ``_skill_with_label`` raises on one — so a caller may do EITHER, and the
    helper treats both as "not this label": any exception is swallowed and
    the loop moves to the next label, and a ``None`` result is skipped.
    ``fetch`` stays a closure so a call site that wants to log its own failure
    reason can still do so inside it.
    """
    for lbl in labels:
        try:
            resolved = fetch(lbl)
        except Exception:  # noqa: BLE001 - one resolver's failure is a skip
            continue
        if resolved is not None:
            return resolved
    return fallback_text


def prompt_text_with_config(name: str, fallback: str) -> tuple[str, dict[str, Any]]:
    """Resolve a text prompt from Langfuse, with its ``config`` alongside.

    Same label ordering and fallback semantics as :func:`prompt_text`. The
    second element is the Langfuse ``config`` dict for the resolved prompt
    (e.g. ``{"prompt_experiment": "jinxed"}``), or ``{}`` when the local
    ``fallback`` string is what gets used. Nothing ever raises.

    A fallback that gets *served* (the local default text instead of a
    published version — exactly the GLM-OCR outage that 404'd in the P1
    E2E) is recorded via :func:`fallback_event`, so an outage stops being
    invisible. The served text is byte-identical to the status quo.
    """
    labels = _labels_for_run()
    sentinel = (fallback, {})
    result = _first_present(labels, lambda lbl: _prompt_with_label(name, lbl), sentinel)
    if result is sentinel:
        fallback_event("prompt_fallback", name=name, labels=labels, slot="prompt")
    return result


def prompt_text(name: str, fallback: str) -> str:
    """Resolve a text prompt from Langfuse, with the local fallback.

    Resolution order: this run's A/B variant first (see :func:`run_scope`).
    A testing or staging run degrades per name to ``production``, and the
    ``fallback`` string is the last resort. Nothing ever raises, no matter
    what is missing (keys, server, prompt, label). Successful fetches are
    cached in-process (per name AND label), so steady-state cost is zero.
    """
    text, _config = prompt_text_with_config(name, fallback)
    return text


def prompt_exists(name: str, label: str) -> bool:
    """Whether the prompt registry currently serves ``name`` under ``label``.

    Fail-soft in every direction: Langfuse off, unreachable, or the prompt
    absent all yield ``False`` — this never raises. The probe deliberately
    touches neither the success nor the failure cache, so probing for a
    label's presence (e.g. before running an A/B evaluation) can neither
    poison in-flight prompt fetches nor be answered stale from memory.
    """
    if _get_client() is None:
        return False
    try:
        prompt = _get_client().get_prompt(name=name, type="text", label=label)
    except Exception:  # noqa: BLE001 - presence is advisory, never fatal
        return False
    return prompt is not None


def _extract_skill_md(files: Any) -> str:
    """The usable ``SKILL.md`` body from a ``SkillVersion``'s file list.

    Prefers the file whose path is (or ends with) ``SKILL.md`` — the root
    file is the skill's entry point; falls back to the first file with
    non-blank inlined content. Raises ``RuntimeError`` when the version
    carries no usable file (no files, none inlined) — the caller decides
    the fallback.
    """
    if not isinstance(files, (list, tuple)) or not files:
        raise RuntimeError("skill version has no files")
    usable = [f for f in files if (getattr(f, "content", None) or "").strip()]
    if not usable:
        raise RuntimeError("skill version has no file with inlined content")
    # Serve ONE entry point: the file named SKILL.md if present, else the
    # first inlined file. (The injection contract — and R3's served_skills
    # marker — key off a single SKILL.md body, so we do not concatenate.)
    served = usable[0]
    for f in usable:
        path = str(getattr(f, "path", "") or "")
        if path == "SKILL.md" or path.endswith("/SKILL.md"):
            served = f
            break
    # A skill version can bundle several inlined files; we only ever serve one.
    # That is the signature of a re-upload that renamed or added the entry file,
    # so it is a real misconfiguration signal, not routine noise — flag at
    # warning (finding #3) instead of dropping the rest silently.
    if len(usable) > 1:
        ignored = [
            str(getattr(f, "path", "")) for f in usable if f is not served
        ]
        logger.warning(
            "skill version served %s only — %d other inlined file(s) ignored: %s",
            str(getattr(served, "path", "")), len(usable) - 1, ", ".join(ignored),
        )
    return served.content


def _skill_with_label(name: str, label: str) -> str:
    """One label-specific skill lookup, cached — RAISES on any failure.

    Mirror of :func:`_prompt_with_label` for the skill registry
    (``client.api.skills.get(skill_name=..., label=..., include_content=
    True)``): a missing name/label, an unreachable server, or a version
    with no usable file is a failure; the caller degrades per name.
    Success AND failure are cached exactly like prompts (per name AND
    label, same TTLs, same ``_success``/``_failure`` maps, so ``reset()``
    clears both), which keeps an unreachable registry from being re-probed
    on every question.
    """
    key = (name, label)
    now = time.monotonic()
    with _lock:
        cached = _success.get(key)
        if cached is not None and now - cached[0] < _SUCCESS_TTL_SECONDS:
            return cached[1]
        if _failure.get(key) is not None and now - _failure[key] < _FAILURE_TTL_SECONDS:
            raise RuntimeError(f"Langfuse skill {name!r} (label {label!r}) recently failed")

    if _get_client() is None:
        raise RuntimeError("langfuse is not active")

    try:
        version = _get_client().api.skills.get(
            skill_name=name, label=label, include_content=True
        )
        text = _extract_skill_md(version.files)
    except Exception as exc:  # noqa: BLE001 - any failure is a fallback
        logger.info(
            "Langfuse skill %r (label %r) unavailable (%s)", name, label, exc
        )
        with _lock:
            _failure[key] = time.monotonic()
        raise RuntimeError(
            f"Langfuse skill {name!r} (label {label!r}) unavailable: {exc}"
        ) from exc

    with _lock:
        _success[key] = (time.monotonic(), text, {})
    return text


def skill_text(name: str, label: str | None = None, fallback_text: str = "") -> str:
    """Resolve the ``SKILL.md`` text of a skill from Langfuse, fail-soft.

    Resolution order: this run's A/B variant first (see :func:`run_scope`)
    — a ``testing``/``staging`` run degrades per name to ``production``
    (a skill with no ``staging`` version stays on production text, not on
    the local file) — and ``fallback_text`` (the local
    ``skills/<dir>/SKILL.md`` body, see ``skills.py``) is the last resort.
    Nothing ever raises, no matter what is missing.

    As with :func:`prompt_text_with_config`, a fallback that gets served is
    recorded (``skill_fallback``) — serving the local SKILL.md body is the
    non-deterministic case P2-4 exists to make visible.
    """
    labels = _labels_for_run() if label is None else (label,)
    result = _first_present(
        labels, lambda lbl: _skill_with_label(name, lbl), fallback_text
    )
    if result is fallback_text:
        fallback_event("skill_fallback", name=name, labels=labels, slot="skill")
    return result


def skill_probe(name: str, label: str) -> str:
    """Classify ``name`` under ``label`` against the skill registry, fail-soft.

    Returns one of three buckets — and ONLY these:

    * ``"present"`` — a version is deployed under ``label`` and at least one
      of its inlined files is a usable ``SKILL.md`` (so :func:`skill_exists`
      reads ``True``);
    * ``"no-usable-file"`` — a version IS deployed under ``label`` but none of
      its files is a usable entry point (re-uploaded and renamed, blanked, or
      the entry file dropped — a genuinely *malformed* version);
    * ``"no-version"`` — no version under this name/label at all (not deployed
      yet, wrong arm, or Langfuse off / unreachable, where the registry cannot
      serve anything anyway).

    This is the split the boolean :func:`skill_exists` deliberately hides —
    "a version is there but broken" and "a version was never there" both used
    to read as ``False``. A bad day (re-uploading a skill and renaming the
    entry file) now lands in ``"no-usable-file"`` instead of masquerading as
    "not there yet", so the two are tellable apart in a script or a report.
    Advisory probe: touches neither cache, never raises, and is safe to run
    from a gate or a test both.
    """
    client = _get_client()
    if client is None:
        return "no-version"
    try:
        version = client.api.skills.get(
            skill_name=name, label=label, include_content=True
        )
    except Exception:  # noqa: BLE001 - no version under this name/label
        return "no-version"
    try:
        _extract_skill_md(version.files)
    except Exception:  # noqa: BLE001 - a version is there, but unusable
        return "no-usable-file"
    return "present"


def skill_exists(name: str, label: str) -> bool:
    """Whether the skill registry currently serves ``name`` under ``label``.

    The ``prompt_exists`` contract, verbatim, against the skill registry —
    R3's presence gate depends on exactly this shape (one skill without a
    staging version => that skill stays in production, all three missing
    => N/A, never a half-mixed arm). The probe touches neither cache, so a
    gate can neither poison in-flight fetches nor be answered stale.
    Fail-soft: Langfuse off or unreachable => ``False`` (the registry
    cannot serve anything anyway). It deliberately reads both "no version"
    and "no usable file" as ``False`` — presence is a gate, not a diagnostic;
    see :func:`skill_probe` for the split.
    """
    return skill_probe(name, label) == "present"


def get_dataset_items(name: str) -> list[dict[str, Any]] | None:
    """Fetch a named dataset from Langfuse, mapped to gold-row format.

    Returns a list of ``{"id", "question", "match"}`` dicts (the same shape
    as the local ``ab_dataset.jsonl`` rows), or ``None`` when the dataset
    doesn't exist, is empty, or Langfuse is unreachable. Never raises.

    Expected Langfuse item shape:
        input:         {"id": "...", "question": "..."}   (or a plain question string)
        expected_output: {"match": {"any": [...]}}        (or a bare match dict)
    """
    client = _get_client()
    if client is None:
        return None
    try:
        dataset = client.get_dataset(name=name)
    except Exception:  # noqa: BLE001 - fail soft
        logger.debug("get_dataset_items(%s) failed", name, exc_info=True)
        return None
    if dataset is None:
        return None
    data = getattr(dataset, "items", None)
    if not data:
        return None

    rows: list[dict[str, Any]] = []
    for item in data:
        row_input = getattr(item, "input", None)
        expected = getattr(item, "expected_output", None)

        # Parse input: dict with id+question, or a plain question string.
        if isinstance(row_input, dict):
            row_id = str(row_input.get("id") or getattr(item, "id", "") or f"item-{len(rows)}")
            question = str(row_input.get("question", "")).strip()
        elif isinstance(row_input, str) and row_input.strip():
            row_id = str(getattr(item, "id", "") or f"item-{len(rows)}")
            question = row_input.strip()
        else:
            continue  # skip malformed items

        # Parse expected_output: {"match": {...}} or a bare match dict.
        if isinstance(expected, dict) and "match" in expected:
            match = expected["match"]
        elif isinstance(expected, dict) and ("any" in expected or "all" in expected):
            match = expected
        else:
            continue  # skip items with no usable match spec

        if not question:
            continue
        rows.append({"id": row_id, "question": question, "match": match})

    return rows if rows else None


# --------------------------------------------------------------------------- #
# Tracing                                                                      #
# --------------------------------------------------------------------------- #

def run_config(base: dict[str, Any], trace_name: str = TRACE_NAME) -> dict[str, Any]:
    """Graph config for ``invoke``/``stream``: base config + Langfuse wiring.

    With Langfuse off (or unavailable) this returns the base config
    unmodified except for identity, so the no-tracing path has no overhead
    and no import of the langfuse package at all beyond this point.
    """
    config = dict(base)
    if _get_client() is None:
        return config
    try:
        from langfuse.langchain import CallbackHandler
    except Exception:  # noqa: BLE001 - tracing degraded, run itself fine
        logger.warning("langfuse.langchain unavailable; tracing disabled")
        return config
    config["callbacks"] = [CallbackHandler()]
    config["run_name"] = trace_name
    return config


@contextmanager
def tracing(
    trace_name: str,
    session_id: str,
    tags: tuple[str, ...] = TRACE_TAGS,
    metadata: dict[str, Any] | None = None,
) -> Iterator[None]:
    """Attribute the surrounding run as a named trace for this session.

    A plain no-op context manager when Langfuse is off, so this is always
    safe to wrap a graph call in.
    """
    if _get_client() is None:
        yield
        return
    try:
        from langfuse import propagate_attributes
    except Exception:  # noqa: BLE001 - tracing degraded, run itself fine
        yield
        return
    with propagate_attributes(
        trace_name=trace_name,
        session_id=session_id,
        tags=list(tags),
        metadata=metadata,
    ):
        yield


def flush() -> None:
    """Push queued telemetry (a no-op without Langfuse)."""
    client = _get_client()
    if client is None:
        return
    try:
        client.flush()
    except Exception as exc:  # noqa: BLE001 - never lose a run over telemetry
        logger.warning("Langfuse flush failed: %s", exc)


def ingestion_event(
    metrics: dict[str, Any] | None,
    *,
    image_path: str | None = None,
    outcome: str | None = None,
) -> None:
    """Record one extraction attempt as a structured Langfuse event (P1).

    The per-field score breakdown from ``quality.assess`` (``score``,
    ``missing_fields``, ``hard_failures``, the line/total consistency
    components, ...) lands as the event's metadata, so an ingestion-quality
    drop shows in Langfuse *which fields fail*, not just the aggregate
    score. The image path and the attempt's outcome live in the event's
    input/output for easy filtering.

    Same fail-soft contract as the rest of this module: a no-op when
    Langfuse is unconfigured or the client failed to create, and failures
    are logged, never raised — telemetry must not break an unattended
    ingestion run.
    """
    client = _get_client()
    if client is None:
        return
    try:
        client.create_event(
            name=INGESTION_EVENT_NAME,
            input={"image_path": image_path},
            output={"outcome": outcome},
            metadata=metrics,
        )
    except Exception as exc:  # noqa: BLE001 - never lose an ingestion over telemetry
        logger.warning("Langfuse ingestion event failed: %s", exc)


def fallback_event(kind: str, *, name: str, **fields: object) -> None:
    """Record one non-deterministic fallback hit (P2-4: "no silent fallbacks").

    The local JSONL line (``observability.record_event``) is written FIRST
    and always — ``scripts/fallback_alert.py`` counts it, and the outage
    that causes most fallbacks is precisely when the remote Langfuse half
    is unreachable. The Langfuse event is the best-effort copy beside it.

    Never raises either way: recording must not mask the fallback that was
    actually served. ``kind`` is the hit family (``prompt_fallback`` /
    ``skill_fallback`` / ``bm25_circuit_open`` / ``rails_error``);
    ``name`` is the resolved-by-name (prompt/skill name, tool, gate kind);
    ``fields`` is alert metadata.
    """
    from . import observability  # local: keep module import side-effect-free

    observability.record_event(kind, name=name, **fields)
    client = _get_client()
    if client is None:
        return
    try:
        client.create_event(
            name=FALLBACK_EVENT_NAME,
            input={"kind": kind, "name": name},
            output={str(k): v for k, v in fields.items()},
        )
    except Exception as exc:  # noqa: BLE001 - telemetry never masks the fallback
        logger.warning(
            "Langfuse fallback event (kind=%s name=%s) failed: %s", kind, name, exc
        )


def reset() -> None:
    """Drop the cached client and prompt caches (tests, and good hygiene)."""
    global _client, _client_failed
    with _lock:
        _client = None
        _client_failed = False
        _success.clear()
        _failure.clear()
        _SESSION_SEALS.clear()


__all__ = [
    "DEFAULT_AB_RATIO",
    "TRACE_NAME",
    "TRACE_TAGS",
    "ab_ratio",
    "fallback_event",
    "flush",
    "get_dataset_items",
    "ingestion_event",
    "is_configured",
    "prompt_exists",
    "prompt_text",
    "prompt_text_with_config",
    "reset",
    "run_config",
    "run_scope",
    "session_seal",
    "skill_text",
    "skill_exists",
    "skill_probe",
    "tracing",
]
