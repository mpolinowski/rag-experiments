"""Skill resolution and registry contract.

Same shape as ``test_prompts.py``: (1) resolution order — env var wins when
non-blank, the Langfuse skill registry serves next (verified at the seam),
and the local ``skills/<dir>/SKILL.md`` body is the last resort; (2) the
three registry names are stable (provisioning and the R3 gate register and
gate exactly these); (3) the local files are real files — ``local_skill_text``
must not drift from what is checked in next to the package.
"""

import pytest

from rag_for_invoices import skills
from rag_for_invoices.config import PROJECT_ROOT


@pytest.fixture(autouse=True)
def _no_skill_env(monkeypatch):
    """The suite is offline, but ``SKILL_*`` are *local* overrides: a stray
    value from the environment (or a developer's shell) must never leak
    into a resolution test. conftest does not know these vars — this file
    owns them."""
    for spec in skills.skill_specs():
        monkeypatch.delenv(spec.env_var, raising=False)
    yield


def test_registry_names_are_stable_and_complete():
    assert skills.skill_names() == (
        "rag-retrieval",
        "rag-ingestion-ocr",
        "rag-ab-testing",
    )


def test_registry_entries_match_env_var_and_local_path():
    assert [
        (spec.name, spec.env_var, spec.local_path)
        for spec in skills.skill_specs()
    ] == [
        ("rag-retrieval", "SKILL_RAG_RETRIEVAL", "skills/retrieval/SKILL.md"),
        (
            "rag-ingestion-ocr",
            "SKILL_RAG_INGESTION_OCR",
            "skills/ingestion-ocr/SKILL.md",
        ),
        ("rag-ab-testing", "SKILL_RAG_AB_TESTING", "skills/ab-testing/SKILL.md"),
    ]
    # one env slot per registry slot, one local file per slot
    assert {s.name for s in skills.skill_specs()} == set(skills.skill_names())
    assert {s.env_var for s in skills.skill_specs()} == {
        "SKILL_RAG_RETRIEVAL", "SKILL_RAG_INGESTION_OCR", "SKILL_RAG_AB_TESTING"
    }
    assert {s.local_path for s in skills.skill_specs()} == {
        "skills/retrieval/SKILL.md",
        "skills/ingestion-ocr/SKILL.md",
        "skills/ab-testing/SKILL.md",
    }


def test_lookup_by_registry_name_matches_dedicated_resolvers():
    assert skills.get_skill("rag-retrieval") == skills.skill_retrieval()
    assert skills.get_skill("rag-ingestion-ocr") == skills.skill_ingestion_ocr()
    assert skills.get_skill("rag-ab-testing") == skills.skill_ab_testing()


def test_local_skill_text_matches_checked_in_file():
    for spec in skills.skill_specs():
        checked_in = (PROJECT_ROOT / spec.local_path).read_text(encoding="utf-8")
        assert skills.local_skill_text(spec.name) == checked_in
        assert len(checked_in.strip()) > 0, f"{spec.name}'s local file is empty"


def test_local_skill_text_unknown_name_raises_key_error():
    with pytest.raises(KeyError):
        skills.local_skill_text("not-a-registered-skill")


def test_root_router_map_is_not_a_registry_skill():
    # skills/SKILL.md is the human-readable index of the folder — it is
    # deliberately NOT a resolvable registry name (provisioning and the R3
    # gate must never serve it as the text of one of the three skills).
    names = set(skills.skill_names())
    assert "rag-for-invoices" not in names
    assert "root" not in names
    assert "skills/SKILL.md" not in {s.local_path for s in skills.skill_specs()}
    for name in names:
        with pytest.raises(KeyError):
            skills.local_skill_text(name + "-root")


def test_env_override_wins_for_every_slot(monkeypatch):
    for spec in skills.skill_specs():
        monkeypatch.setenv(spec.env_var, f"CUSTOM-{spec.env_var}")
        assert skills.get_skill(spec.name) == f"CUSTOM-{spec.env_var}"
    # the override wins even though Langfuse is off here — the env var never
    # routes through the registry at all
    assert skills.skill_retrieval() == "CUSTOM-SKILL_RAG_RETRIEVAL"
    assert skills.skill_ingestion_ocr() == "CUSTOM-SKILL_RAG_INGESTION_OCR"
    assert skills.skill_ab_testing() == "CUSTOM-SKILL_RAG_AB_TESTING"


def test_blank_env_degrades_to_langfuse_registry_then_local_file(monkeypatch):
    from rag_for_invoices import langfuse_integration as lf

    recorded = []

    def fake_skill_text(name, label=None, fallback_text=""):
        recorded.append((name, label, fallback_text))
        return "LANGFUSE-REGISTRY-TEXT"

    monkeypatch.setattr(lf, "skill_text", fake_skill_text)
    # whitespace counts as unset: the registry must be consulted
    monkeypatch.setenv("SKILL_RAG_RETRIEVAL", "   ")
    assert skills.skill_retrieval() == "LANGFUSE-REGISTRY-TEXT"
    # and the call shape must be exact: no label, the local file as
    # fallback_text (keyword — positional would bind it to label)
    name, label, fallback_text = recorded[0]
    assert (name, label) == ("rag-retrieval", None)
    assert fallback_text == skills.local_skill_text("rag-retrieval")


def test_unreadable_local_file_degrades_to_empty(monkeypatch, tmp_path):
    # A missing local file must degrade to "" (the resolver's last resort),
    # not raise — an advisory surface failing a whole question would be the
    # error-masking-in-reverse. Point the anchor at an empty dir: all three
    # skills become "unreadable" at once.
    monkeypatch.setattr(skills, "PROJECT_ROOT", tmp_path)
    for name in skills.skill_names():
        assert skills.local_skill_text(name) == ""
        assert skills.get_skill(name) == ""  # Langfuse off (conftest) too
