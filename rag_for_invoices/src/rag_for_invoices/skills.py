"""The pipeline skills, each resolved the same way as the prompts:

    environment variable (SKILL_*)  >  Langfuse skill registry  >  local file (skills/<dir>/SKILL.md)

The env keys live in the project ``.env``, and, when non-blank, always win
— that is the local override for a skill without touching Langfuse. A
missing or blank var degrades to the Langfuse skill registry
(``skill_text`` in ``langfuse_integration``), and a missing/unreachable
registry degrades to the local ``SKILL.md`` file checked next to this
package. Resolution happens at **call time**, not import time — a
restarted process picks up ``.env`` edits, Langfuse skill edits, AND local
file edits, and tests can monkeypatch the env and re-resolve within the
process. This module never touches the network: the Langfuse path is
fail-soft on its own (``langfuse_integration.skill_text`` never raises).

Three skills, three surfaces — the same split the source of the knowledge
(AGENTS.md) was split into, so each can be versioned, A/B-labelled and
retrieved on demand independently:

- ``rag-retrieval``      — the chat/answer path: bm25 → vector → ground truth
- ``rag-ingestion-ocr``  — the unattended OCR ingestion path (loop + scoring)
- ``rag-ab-testing``     — the A/B testing contract (harness, canary, R3)

``rag-ab-testing`` is a *skill for the harness*, not a skill fetched by the
pipeline at runtime — the other two are what a live system prompt may embed.

The registry names are the stable Langfuse skill names (one Langfuse skill
per name, ``SKILL.md`` frontmatter ``name:`` must match).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# Importing config also loads the project .env (override=False: real env
# vars always win). That side effect is deliberate — it is the seam the
# Langfuse lookup and the local-file fallback will sit behind (PROJECT_ROOT
# is where ``skills/<dir>/SKILL.md`` is anchored).
from rag_for_invoices.config import PROJECT_ROOT


@dataclass(frozen=True)
class Skill:
    """One named skill slot.

    name:       stable registry name — also the Langfuse skill name,
                never rename it once registered.
    env_var:    env var that, when non-blank, overrides ``local_path``.
    local_path: the local ``SKILL.md``; served when the env var is unset or
                blank AND Langfuse cannot serve the skill. A relative path
                is anchored at ``PROJECT_ROOT`` (the project root, this
                package's grand-parent directory).
    """

    name: str
    env_var: str
    local_path: str


# --- registry ---------------------------------------------------------------

_REGISTRY = {
    spec.name: spec
    for spec in (
        Skill(
            name="rag-retrieval",
            env_var="SKILL_RAG_RETRIEVAL",
            local_path="skills/retrieval/SKILL.md",
        ),
        Skill(
            name="rag-ingestion-ocr",
            env_var="SKILL_RAG_INGESTION_OCR",
            local_path="skills/ingestion-ocr/SKILL.md",
        ),
        Skill(
            name="rag-ab-testing",
            env_var="SKILL_RAG_AB_TESTING",
            local_path="skills/ab-testing/SKILL.md",
        ),
    )
}


def _local_text(spec: Skill) -> str:
    """The local ``SKILL.md`` body, or ``""`` when unreadable.

    A missing/unreadable local file must degrade to ``""`` (the resolver's
    last resort) rather than raising: a skill is guidance text, and failing
    the whole question over it is the error-masking-in-reverse — a real
    outage of an advisory surface becoming a hard failure.
    """
    path = spec.local_path
    if not os.path.isabs(path):
        path = str(PROJECT_ROOT / path)
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError as exc:
        import logging

        logging.getLogger(__name__).warning(
            "local skill file for %r unreadable (%s): serving empty", spec.name, exc
        )
        return ""


def local_skill_text(name: str) -> str:
    """The local ``SKILL.md`` body for ``name``, no env/Langfuse at all.

    The explicit-fallback seam (e.g. ``build_agent`` resolves an arm's skill
    text under a pinned label and degrades to the local file on failure) —
    deliberately separate from :func:`get_skill`, which is the full
    env > Langfuse > local chain.
    """
    return _local_text(_REGISTRY[name])


def _resolve(name: str) -> str:
    """Env var (non-blank) > Langfuse skill registry > local ``SKILL.md``.

    The env var is the local override: it intentionally wins over Langfuse,
    so a skill can be pinned in ``.env`` without touching the registry. A
    blank/unset var routes to the Langfuse skill registry — which is
    fail-soft on its own, returning :func:`_local_text` on any problem."""
    spec = _REGISTRY[name]
    value = os.environ.get(spec.env_var, "").strip()
    if value:
        return value
    # Lazy import: keeps skills.py importable and trivial when Langfuse is
    # never configured (tests, bare clones).
    from rag_for_invoices import langfuse_integration as lf

    # Keyword, on purpose: positional would bind the file text to ``label``.
    return lf.skill_text(name, fallback_text=_local_text(spec))


def skill_names() -> tuple[str, ...]:
    """The stable registry names, in registration order (provisioning relies on these)."""
    return tuple(_REGISTRY)


def injection_skill_names() -> tuple[str, ...]:
    """THE single source of truth for which skill(s) the live agent's prompt embeds.

    Distinct from :func:`skill_names` (the whole registry): only the
    retrieval skill is appended to the chat/answer prompt. The other two are
    harness concerns and deliberately never injected — ``rag-ingestion-ocr``
    belongs to the ingestion pipeline and ``rag-ab-testing`` to the benchmark
    sweep, neither to a live agent's system prompt.

    This is the one place the "what the agent actually consumes" list lives:
    ``agent.build_agent`` (live chat AND the A/B arms) derives its injected
    set from it, and ``server`` derives the R3 staging gate from it — so the
    injected name is no longer a ``"rag-retrieval"`` literal in three files
    (findings #2 and #6), and the R3 gate no longer demands a ``staging``
    version of a skill the agent never embeds (finding #2).
    """
    return ("rag-retrieval",)


def skill_specs() -> tuple[Skill, ...]:
    """The registry entries, in registration order (provisioning iterates these)."""
    return tuple(_REGISTRY.values())


def skill_retrieval() -> str:
    """The chat/answer-path skill: bm25 → vector → ground truth."""
    return _resolve("rag-retrieval")


def skill_ingestion_ocr() -> str:
    """The unattended OCR ingestion path (loop + best-of-4 scoring)."""
    return _resolve("rag-ingestion-ocr")


def skill_ab_testing() -> str:
    """The A/B testing contract (harness, canary seal, R3 ab-test)."""
    return _resolve("rag-ab-testing")


def get_skill(name: str) -> str:
    """Resolve the skill registered under ``name`` (see skill_names)."""
    return _resolve(name)


__all__ = [
    "Skill",
    "skill_names",
    "injection_skill_names",
    "skill_specs",
    "skill_retrieval",
    "skill_ingestion_ocr",
    "skill_ab_testing",
    "get_skill",
    "local_skill_text",
]
