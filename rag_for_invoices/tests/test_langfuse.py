"""P7 — the opt-in Langfuse integration (``rag_for_invoices.langfuse_integration``).

Ported from instar-wiki's ``langfuse_backend`` test suite (branch
``langfuse_backend``), with prompt names mapped to this project's registry
(system / retrieval-guidance / extraction-json / extraction-md) and the
agent-level tests pointed at ``agent.system_prompt`` / ``prompts.*``.

Fully hermetic: no live Langfuse is contacted. The shared client is
replaced by a fake or switched off entirely, exercising exactly the
contract the app depends on: prompts resolve from Langfuse when it works,
and fall back to the local text in ``prompts.py`` on ANY problem (keys
off, server down, prompt missing) without ever raising.

Run with pytest::

    uv run pytest -k langfuse -q
"""

from __future__ import annotations

import logging

import pytest

from rag_for_invoices import agent
from rag_for_invoices import langfuse_integration as lf
from rag_for_invoices import prompts
from rag_for_invoices.observability import iter_events


# --------------------------------------------------------------------------- #
# Fakes                                                                        #
# --------------------------------------------------------------------------- #

class _FakePrompt:
    def __init__(self, text: str, config: object | None = None) -> None:
        self._text = text
        # Deliberately no isinstance check: a non-dict config flows through
        # here too, so the production code's defensive handling gets tested.
        self.config = config if config is not None else {}

    def compile(self) -> str:
        return self._text


def _prompt_entry(entry: "str | dict[str, str]", label: str) -> str | None:
    """Resolve a fake prompt entry for ``label``.

    A plain string is the shorthand: it serves whichever label is
    requested. A ``{label: text}`` map models "Langfuse has versions with
    exactly these labels" — a missing key means the label does not exist.
    """
    if isinstance(entry, dict):
        return entry.get(label)
    return entry


def _config_entry(entry: object, label: str) -> object:
    """Resolve a fake prompt ``config`` for ``label`` (``None`` → ``{}``).

    Grammar mirrors :func:`_prompt_entry`: a bare dict is the config for
    ANY label; a dict keyed by a run label
    (``{"production": …, "testing": …}``) selects per label.
    """
    if entry is None:
        return {}
    if isinstance(entry, dict) and label in entry:
        return entry[label]
    return entry


class _FakeSkillFile:
    def __init__(self, path: str, content: str | None) -> None:
        self.path = path
        self.content = content


class _FakeSkillVersion:
    def __init__(self, files: list[_FakeSkillFile]) -> None:
        self.files = files


class _FakeSkillsApi:
    """Fake surface of ``client.api.skills.get``.

    ``skills`` maps ``skill_name -> {label: version}``, where a version is a
    :class:`_FakeSkillVersion` (or an Exception instance, which is raised
    instead — models a server error on that exact label). A missing skill
    or missing label raises, like the real "not found" path.
    """

    def __init__(
        self,
        skills: dict[str, dict[str, object]],
        error: Exception | None = None,
    ) -> None:
        self._skills = skills
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def get(
        self,
        skill_name: str,
        label: str,
        include_content: bool = True,
    ) -> _FakeSkillVersion:
        del include_content  # the fake always inlines content
        self.calls.append((skill_name, label))
        if self.error is not None:
            raise self.error
        entry = self._skills.get(skill_name)
        if entry is None:
            raise RuntimeError(f"skill not found: {skill_name}")
        version = entry.get(label)
        if version is None:
            raise RuntimeError(f"skill {skill_name!r} has no version labeled {label!r}")
        if isinstance(version, BaseException):
            raise version
        return version


class _FakeApi:
    """``client.api`` — the skills endpoint lives under ``.skills``."""

    def __init__(self, skills: _FakeSkillsApi) -> None:
        self.skills = skills


class _FakeClient:
    def __init__(
        self,
        prompts: dict[str, "str | dict[str, str]"] | None = None,
        error: Exception | None = None,
        configs: dict[str, object] | None = None,
        event_error: Exception | None = None,
        skills: dict[str, dict[str, object]] | None = None,
        skill_error: Exception | None = None,
    ) -> None:
        self.prompts = prompts or {}
        self.configs = configs or {}
        self.error = error
        self.event_error = event_error
        self.calls: list[tuple[str, str, str]] = []
        self.events: list[dict] = []
        self.api = _FakeApi(_FakeSkillsApi(skills or {}, error=skill_error))

    def get_prompt(self, name: str, type: str, label: str):
        self.calls.append((name, type, label))
        if self.error is not None:
            raise self.error
        entry = self.prompts.get(name)
        if entry is None:
            raise RuntimeError(f"prompt not found: {name}")
        text = _prompt_entry(entry, label)
        if text is None:
            raise RuntimeError(f"no version of {name} labeled {label!r}")
        return _FakePrompt(text, _config_entry(self.configs.get(name), label))

    def create_event(self, **kwargs) -> None:
        if self.event_error is not None:
            raise self.event_error
        self.events.append(kwargs)


@pytest.fixture
def offline(monkeypatch):
    """Langfuse treated as off: no keys, no client, no network — even if a
    developer's environment or .env has live keys (the conftest autouse
    guard also strips them, but this fixture is self-sufficient)."""
    lf.reset()
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    for var in (  # PROMPT_* overrides must not leak in
        "PROMPT_SYSTEM", "PROMPT_RETRIEVAL_GUIDANCE",
        "PROMPT_EXTRACTION_JSON", "PROMPT_EXTRACTION_MD",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LANGFUSE_PROMPT_LABEL", "testing")  # must not leak in
    monkeypatch.setattr(lf, "is_configured", lambda: False)
    yield
    lf.reset()


@pytest.fixture
def install_client(monkeypatch):
    """Langfuse configured, with a fake client in place of the real one."""
    def _install(client: _FakeClient) -> _FakeClient:
        lf.reset()
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
        for var in ("PROMPT_SYSTEM", "PROMPT_RETRIEVAL_GUIDANCE",
                    "PROMPT_EXTRACTION_JSON", "PROMPT_EXTRACTION_MD"):
            monkeypatch.delenv(var, raising=False)  # env overrides must not leak in
        # Never let a developer's shell environment steer a random draw.
        monkeypatch.delenv("LANGFUSE_AB_RATIO", raising=False)
        monkeypatch.setattr(lf, "_client", client)
        return client
    return _install


def install_client_ab_ratio(monkeypatch, raw: str) -> None:
    """Set the A/B ratio AFTER ``install_client``: the fixture strips
    ``LANGFUSE_AB_RATIO`` (a developer's shell must not steer a random draw),
    so re-set it deliberately inside the test."""
    monkeypatch.setenv("LANGFUSE_AB_RATIO", raw)


# --------------------------------------------------------------------------- #
# prompt_text: Langfuse first, local fallback always                           #
# --------------------------------------------------------------------------- #

def test_prompt_text_returns_fallback_when_langfuse_is_off(offline) -> None:
    assert lf.prompt_text("system", "local text") == "local text"


def test_unreachable_langfuse_falls_back_and_caches_the_failure(install_client) -> None:
    client = install_client(_FakeClient(error=ConnectionError("no route to host")))

    assert lf.prompt_text("p", "local") == "local"
    # Second lookup within the failure TTL must NOT hit the server again.
    assert lf.prompt_text("p", "local") == "local"
    assert len(client.calls) == 1


def test_missing_prompt_in_registry_falls_back_to_the_local_string(install_client) -> None:
    install_client(_FakeClient(prompts={}))
    assert lf.prompt_text("retrieval-guidance", "local rules") == "local rules"


def test_prompt_resolves_from_langfuse_with_the_production_label(install_client) -> None:
    client = install_client(_FakeClient(prompts={"system": "from langfuse"}))

    assert lf.prompt_text("system", "local") == "from langfuse"
    assert lf.prompt_text("system", "local") == "from langfuse"
    # Fetched once (cached), always as a text prompt with label "production".
    assert client.calls == [("system", "text", "production")]


def test_prompt_label_env_var_never_steers_the_run_label(monkeypatch, install_client) -> None:
    """Regression (reviewed bug): the removed ``LANGFUSE_PROMPT_LABEL`` env
    var used to re-resolve the ``production`` draw through the environment,
    so a stray shell value silently corrupted A/B results. The run's label
    now comes from ``lf.run_scope()`` ALONE: a production run must issue
    exactly the ``production`` label, no matter what the legacy var says."""
    monkeypatch.setenv("LANGFUSE_PROMPT_LABEL", "testing")
    client = install_client(
        _FakeClient(prompts={"p": {"production": "PROD TEXT", "testing": "STAGE TEXT"}})
    )

    with lf.run_scope("production"):
        assert lf.prompt_text("p", "local") == "PROD TEXT"

    # The env var did not leak in: exactly one lookup, with the run's label.
    assert client.calls == [("p", "text", "production")]
    assert not hasattr(lf, "prompt_label")


def test_empty_prompt_from_langfuse_falls_back(install_client) -> None:
    install_client(_FakeClient(prompts={"p": "   "}))
    assert lf.prompt_text("p", "local") == "local"


# --------------------------------------------------------------------------- #
# prompt_exists: fail-soft presence probing                                    #
# --------------------------------------------------------------------------- #

def test_prompt_exists_true_when_the_labeled_version_is_in_the_registry(install_client) -> None:
    install_client(_FakeClient(prompts={"system": {"production": "P", "testing": "T"}}))
    assert lf.prompt_exists("system", "testing") is True
    assert lf.prompt_exists("system", "production") is True


def test_prompt_exists_false_when_the_label_version_is_missing(install_client) -> None:
    install_client(_FakeClient(prompts={"system": {"production": "P"}}))
    assert lf.prompt_exists("system", "testing") is False


def test_prompt_exists_false_when_langfuse_is_off(offline) -> None:
    assert lf.prompt_exists("system", "testing") is False


def test_prompt_exists_false_when_unreachable(install_client) -> None:
    install_client(_FakeClient(error=ConnectionError("no route to host")))
    assert lf.prompt_exists("system", "testing") is False


def test_prompt_exists_probe_does_not_poison_a_later_fetch(install_client) -> None:
    """A failed probe must not suppress a later ``prompt_text`` fetch within
    the failure TTL: the probe records nothing in the cache, so once the
    registry actually has the prompt the real fetch still reaches the
    server and serves it."""
    client = install_client(_FakeClient(prompts={}))

    assert lf.prompt_exists("system", "production") is False

    client.prompts["system"] = "from langfuse"
    assert lf.prompt_text("system", "local") == "from langfuse"
    assert ("system", "text", "production") in client.calls


# --------------------------------------------------------------------------- #
# A/B testing: ratio parsing, run scoping, per-variant resolution             #
# --------------------------------------------------------------------------- #

def test_ab_ratio_defaults_to_zero_without_the_env_var(monkeypatch) -> None:
    """P4.4: the promotion gate is OFF by default — a typo'd or missing
    value must not serve testing variants to live traffic."""
    monkeypatch.delenv("LANGFUSE_AB_RATIO", raising=False)
    assert lf.ab_ratio() == 0.0


def test_ab_ratio_parses_and_clamps_values(monkeypatch) -> None:
    cases = {
        "0.4": 0.4,
        " 0.25 ": 0.25,
        "1": 1.0,
        "1.7": 1.0,        # clamped into [0, 1]
        "-0.2": 0.0,       # clamped into [0, 1]
        "banana": 0.0,     # garbage -> the 0.0 default, never a crash
        "": 0.0,           # empty -> the 0.0 default
    }
    for raw, expected in cases.items():
        monkeypatch.setenv("LANGFUSE_AB_RATIO", raw)
        assert lf.ab_ratio() == pytest.approx(expected), raw


def test_run_scope_ratio_1_serves_staging_every_time(monkeypatch) -> None:
    """The drawn run is the canary, not the golden arm: at ratio 1 the
    draw MUST serve ``staging`` — never the ``testing`` harness variant."""
    monkeypatch.setenv("LANGFUSE_AB_RATIO", "1.0")
    for _ in range(25):
        with lf.run_scope() as label:
            assert label == "staging"


def test_drawn_run_without_staging_version_degrades_to_production(install_client, monkeypatch) -> None:
    """(a) Non-blocking per name: a drawn run at ratio 1 still serves a name
    that has no ``staging`` version as ``production`` — it never fails,
    never falls to the hard-coded fallback, never leaks ``testing``."""
    client = install_client(_FakeClient(prompts={"p": {"production": "PROD TEXT"}}))
    install_client_ab_ratio(monkeypatch, "1.0")

    with lf.run_scope():
        assert lf.prompt_text("p", "local") == "PROD TEXT"

    # First the missing staging label, then the production degradation.
    assert [c[2] for c in client.calls] == ["staging", "production"]


def test_drawn_run_mixed_staged_and_unstaged_names(install_client, monkeypatch) -> None:
    """(b) Deliberate chimera, one drawn run: a staged name gets ``staging``
    while an unstaged name degrades to ``production`` — and ``testing``
    (the golden arm) is never fetched even though it exists for both."""
    client = install_client(
        _FakeClient(
            prompts={
                "staged": {"production": "S-PROD", "staging": "S-CANARY", "testing": "S-GOLD"},
                "unstaged": {"production": "U-PROD", "testing": "U-GOLD"},
            }
        )
    )
    install_client_ab_ratio(monkeypatch, "1.0")

    with lf.run_scope():
        assert lf.prompt_text("staged", "fallback") == "S-CANARY"
        assert lf.prompt_text("unstaged", "FALLBACK") == "U-PROD"

    labels_requested = [c[2] for c in client.calls]
    assert "staging" in labels_requested      # the staged name is canary
    assert "production" in labels_requested   # the unstaged one degrades
    assert "testing" not in labels_requested  # the golden arm is pin-only


def test_run_scope_ratio_0_serves_production_every_time(monkeypatch) -> None:
    monkeypatch.setenv("LANGFUSE_AB_RATIO", "0.0")
    for _ in range(25):
        with lf.run_scope() as label:
            assert label == "production"


def test_testing_run_serves_the_testing_versions(install_client) -> None:
    client = install_client(
        _FakeClient(prompts={"p": {"production": "PROD TEXT", "testing": "STAGE TEXT"}})
    )

    with lf.run_scope("testing"):
        assert lf.prompt_text("p", "local") == "STAGE TEXT"

    assert lf.prompt_text("p", "local") == "PROD TEXT"
    assert [c[2] for c in client.calls] == ["testing", "production"]


def test_testing_run_without_testing_version_degrades_to_production(install_client) -> None:
    client = install_client(_FakeClient(prompts={"p": {"production": "PROD TEXT"}}))

    with lf.run_scope("testing"):
        assert lf.prompt_text("p", "local") == "PROD TEXT"
        # The failed testing lookup is cached too: second call does not retry it.
        assert lf.prompt_text("p", "local") == "PROD TEXT"

    # First the missing testing label, then production.
    assert [c[2] for c in client.calls] == ["testing", "production"]


def test_production_run_never_fetches_the_testing_versions(install_client) -> None:
    client = install_client(
        _FakeClient(prompts={"p": {"production": "PROD TEXT", "testing": "STAGE TEXT"}})
    )

    with lf.run_scope("production"):
        assert lf.prompt_text("p", "local") == "PROD TEXT"

    # Staging exists, but a production run must not look at it at all.
    assert [c[2] for c in client.calls] == ["production"]


def test_testing_run_mixes_names_with_and_without_testing_versions(install_client) -> None:
    install_client(
        _FakeClient(
            prompts={
                "a": {"production": "A-PROD", "testing": "A-STAGE"},
                "b": {"production": "B-PROD"},
            }
        )
    )

    with lf.run_scope("testing"):
        assert lf.prompt_text("a", "local") == "A-STAGE"
        assert lf.prompt_text("b", "local") == "B-PROD"


# --------------------------------------------------------------------------- #
# prompt_text_with_config: resolved text + its Langfuse config                #
# --------------------------------------------------------------------------- #

def test_prompt_text_with_config_returns_langfuse_config(install_client) -> None:
    client = install_client(
        _FakeClient(
            prompts={"p": "from langfuse"},
            configs={"p": {"prompt_experiment": "jinxed"}},
        )
    )

    text, config = lf.prompt_text_with_config("p", "local")

    assert text == "from langfuse"
    assert config == {"prompt_experiment": "jinxed"}
    assert client.calls == [("p", "text", "production")]


def test_prompt_text_with_config_fallback_has_empty_config(install_client) -> None:
    install_client(_FakeClient(prompts={}))

    text, config = lf.prompt_text_with_config("p", "local")

    assert text == "local"
    assert config == {}


def test_prompt_text_with_config_degrades_non_dict_config_to_empty(install_client) -> None:
    install_client(_FakeClient(prompts={"p": "text"}, configs={"p": "not a dict"}))

    text, config = lf.prompt_text_with_config("p", "local")

    assert text == "text"
    assert config == {}


def test_testing_run_resolves_the_testing_label_config(install_client) -> None:
    install_client(
        _FakeClient(
            prompts={"p": {"production": "PROD TEXT", "testing": "STAGE TEXT"}},
            configs={
                "p": {
                    "production": {"prompt_experiment": "default"},
                    "testing": {"prompt_experiment": "jinxed"},
                }
            },
        )
    )

    with lf.run_scope("testing"):
        text, config = lf.prompt_text_with_config("p", "local")

    assert text == "STAGE TEXT"
    assert config == {"prompt_experiment": "jinxed"}


# --------------------------------------------------------------------------- #
# trace_metadata: the A/B label + each prompt's experiment tag                #
# --------------------------------------------------------------------------- #

def test_trace_metadata_offline_defaults_every_prompt(offline) -> None:
    # GIVEN Langfuse is off entirely, even with a testing env label set:
    metadata = agent.trace_metadata("production")

    # THEN the local-fallback path tags every prompt as "default":
    assert metadata == {
        "ab_label": "production",
        "system": "default",
        "retrieval-guidance": "default",
        "extraction-json": "default",
        "extraction-md": "default",
    }


def test_trace_metadata_production_run_tags_each_prompt_experiment(install_client) -> None:
    install_client(
        _FakeClient(
            prompts={
                "system": "system",
                "retrieval-guidance": "guidance",
                "extraction-json": "json",
                # extraction-md is deliberately missing -> local fallback.
            },
            configs={
                "system": {"prompt_experiment": "default"},
                "retrieval-guidance": {"prompt_experiment": "tight-lens"},
                "extraction-json": {"prompt_experiment": "tight-lens"},
            },
        )
    )

    metadata = agent.trace_metadata("production")

    assert metadata["ab_label"] == "production"
    assert metadata["system"] == "default"
    assert metadata["retrieval-guidance"] == "tight-lens"
    assert metadata["extraction-json"] == "tight-lens"
    assert metadata["extraction-md"] == "default"


def test_trace_metadata_testing_run_tags_the_testing_experiments(install_client) -> None:
    install_client(
        _FakeClient(
            prompts={
                "system": {"production": "PROD SYSTEM", "testing": "STAGE SYSTEM"},
                "extraction-md": "MD",  # production only
            },
            configs={
                "system": {
                    "production": {"prompt_experiment": "default"},
                    "testing": {"prompt_experiment": "jinxed"},
                },
            },
        )
    )

    with lf.run_scope("testing"):
        metadata = agent.trace_metadata("testing")

    # The testing variant's tag wins for the system prompt...
    assert metadata["system"] == "jinxed"
    # ...while names without a testing version degrade to "default".
    assert metadata["retrieval-guidance"] == "default"
    assert metadata["extraction-json"] == "default"
    assert metadata["extraction-md"] == "default"
    assert metadata["ab_label"] == "testing"


# --------------------------------------------------------------------------- #
# Agent level: resolution order + one variant per run                         #
# --------------------------------------------------------------------------- #

def test_system_prompt_uses_local_prompts_when_offline(offline) -> None:
    prompt = agent.system_prompt()

    # Both segments are the local POC fallbacks:
    assert "invoice desk assistant" in prompt  # the system fallback
    assert "bm25_search" in prompt
    assert "query_invoices" in prompt
    assert "get_ground_truth" in prompt
    assert "Tool mechanics" in prompt  # the retrieval-guidance fallback


def test_env_var_override_wins_over_langfuse(monkeypatch, install_client) -> None:
    """This project's added layer (env > Langfuse > fallback), pinned."""
    install_client(_FakeClient(prompts={"system": "from langfuse"}))
    monkeypatch.setenv("PROMPT_SYSTEM", "PROMPT FROM ENV")

    assert prompts.system_prompt() == "PROMPT FROM ENV"


def test_system_prompt_uses_the_langfuse_prompt_when_available(install_client) -> None:
    install_client(_FakeClient(prompts={"system": "REMOTE BASE PROMPT"}))

    prompt = agent.system_prompt()

    assert "REMOTE BASE PROMPT" in prompt
    # The local base prompt was replaced (not merely prefixed):
    assert "invoice desk assistant" not in prompt
    # Unregistered segments still fall back to their local text:
    assert "Tool mechanics" in prompt


def test_extraction_prompts_fall_back_to_the_local_constants(offline) -> None:
    assert prompts.extraction_json_instruction() == prompts.EXTRACTION_JSON_FALLBACK
    assert prompts.extraction_md_instruction() == prompts.EXTRACTION_MD_FALLBACK


def test_extraction_md_prompt_resolves_from_langfuse(install_client) -> None:
    install_client(_FakeClient(prompts={"extraction-md": "REMOTE EXTRACTION MD"}))
    assert prompts.extraction_md_instruction() == "REMOTE EXTRACTION MD"


def test_all_agent_prompts_share_one_variant_within_a_run(install_client) -> None:
    install_client(
        _FakeClient(
            prompts={
                "system": {"production": "BASE-PROD", "testing": "BASE-STAGE"},
                "retrieval-guidance": {
                    "production": "GUID-PROD", "testing": "GUID-STAGE",
                },
                "extraction-json": {"production": "JSON-PROD", "testing": "JSON-STAGE"},
                "extraction-md": {"production": "MD-PROD", "testing": "MD-STAGE"},
            }
        )
    )

    with lf.run_scope("testing"):
        # One draw per run: EVERY prompt of the turn is on the same variant –
        # a testing base prompt with production guidance (or the reverse) is
        # exactly the mix A/B testing must not produce.
        system = agent.system_prompt()
        assert "BASE-STAGE" in system
        assert "GUID-STAGE" in system
        assert prompts.extraction_json_instruction() == "JSON-STAGE"
        assert prompts.extraction_md_instruction() == "MD-STAGE"

    # ...and the variant resets after the run: production is served again.
    system = agent.system_prompt()
    assert "BASE-PROD" in system
    assert prompts.extraction_md_instruction() == "MD-PROD"


def test_run_scope_variant_does_not_leak_across_scopes(install_client) -> None:
    install_client(
        _FakeClient(prompts={"p": {"production": "P-TEXT", "testing": "S-TEXT"}})
    )

    with lf.run_scope("testing"):
        assert lf.prompt_text("p", "local") == "S-TEXT"

    # Nested scopes must never bleed the outer variant back in.
    with lf.run_scope("production"):
        assert lf.prompt_text("p", "local") == "P-TEXT"
        with lf.run_scope("testing"):
            assert lf.prompt_text("p", "local") == "S-TEXT"

    assert lf.prompt_text("p", "local") == "P-TEXT"


# --------------------------------------------------------------------------- #
# Tracing: no-op without Langfuse, handler attached with it                   #
# --------------------------------------------------------------------------- #

def test_run_config_is_untouched_when_langfuse_is_off(offline) -> None:
    base = {"configurable": {"thread_id": "t1"}}
    config = lf.run_config(base)

    assert config == base
    assert "callbacks" not in config
    assert "run_name" not in config


def test_run_config_attaches_the_langfuse_handler(install_client) -> None:
    install_client(_FakeClient())
    base = {"configurable": {"thread_id": "t1"}}

    config = lf.run_config(base, trace_name=lf.TRACE_NAME)

    assert len(config["callbacks"]) == 1
    assert config["run_name"] == lf.TRACE_NAME
    # The base config is preserved.
    assert config["configurable"] == {"thread_id": "t1"}


def test_tracing_is_a_noop_context_when_langfuse_is_off(offline) -> None:
    with lf.tracing(trace_name=lf.TRACE_NAME, session_id="s"):
        assert True


def test_reset_clears_caches(install_client) -> None:
    client = install_client(_FakeClient(prompts={"p": "text"}))
    lf.prompt_text("p", "local")
    assert len(client.calls) == 1

    # After reset() the caches are gone: the next lookup fetches again
    # instead of serving the (expired-by-reset) cached text.
    lf.reset()
    client = install_client(_FakeClient(prompts={"p": "text v2"}))
    assert lf.prompt_text("p", "local") == "text v2"
    assert len(client.calls) == 1


# --------------------------------------------------------------------------- #
# ingestion_event: per-attempt structured event (P1 gate)                      #
# --------------------------------------------------------------------------- #

def test_ingestion_event_records_the_attempt_shape(install_client) -> None:
    client = install_client(_FakeClient())
    metrics = {
        "score": 0.85,
        "hard_failures": [],
        "missing_fields": ["total"],
        "line_count": 8,
    }

    lf.ingestion_event(
        metrics,
        image_path="/tmp/inbox/invoice1.jpg",
        outcome="SUCCESS",
    )

    assert len(client.events) == 1
    event = client.events[0]
    assert event["name"] == lf.INGESTION_EVENT_NAME
    assert event["input"] == {"image_path": "/tmp/inbox/invoice1.jpg"}
    assert event["output"] == {"outcome": "SUCCESS"}
    assert event["metadata"] == metrics


def test_ingestion_event_is_a_noop_when_langfuse_is_off(offline) -> None:
    lf.ingestion_event(
        {"score": 0.5},
        image_path="/tmp/inbox/invoice1.jpg",
        outcome="RETRYABLE",
    )
    assert lf._client is None


def test_ingestion_event_failure_is_logged_never_raised(install_client, caplog) -> None:
    client = install_client(_FakeClient(event_error=ConnectionError("boom")))

    with caplog.at_level(logging.WARNING, logger="rag_for_invoices.langfuse_integration"):
        lf.ingestion_event(
            {"score": 0.5},
            image_path="/tmp/inbox/invoice1.jpg",
            outcome="MANUAL_REVIEW",
        )

    assert client.events == []
    assert any("Langfuse ingestion event failed" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------- #
# fallback_event: the P2-4 observability seam (local-first, remote best-      #
# effort)                                                                      #
# --------------------------------------------------------------------------- #

def test_fallback_event_writes_local_line_and_remote_event(
    install_client, event_log
) -> None:
    client = install_client(_FakeClient())

    lf.fallback_event("prompt_fallback", name="qgen_7b", labels=["production", "staging"])

    # The local line is primary: the alert counts it.
    lines = [line for line in iter_events(event_log)
             if line["kind"] == "prompt_fallback"]
    assert lines and lines[0]["name"] == "qgen_7b"
    assert lines[0]["labels"] == ["production", "staging"]

    # The remote mirror is the pretty surface, not the system of record.
    assert len(client.events) == 1
    event = client.events[0]
    assert event["name"] == lf.FALLBACK_EVENT_NAME
    assert event["input"]["kind"] == "prompt_fallback"
    assert event["input"]["name"] == "qgen_7b"
    assert event["output"]["labels"] == ["production", "staging"]


def test_fallback_event_local_line_survives_remote_failure(
    install_client, event_log
) -> None:
    client = install_client(_FakeClient(event_error=ConnectionError("boom")))

    # Must not raise: the recording path sits inside per-attempt hot loops.
    lf.fallback_event("rails_error", name="query", exc_type="RuntimeError", exc="x")

    assert client.events == []
    lines = [line for line in iter_events(event_log) if line["kind"] == "rails_error"]
    assert lines and lines[0]["name"] == "query"


def test_fallback_event_reaches_the_local_line_when_langfuse_is_off(
    offline, event_log
) -> None:
    # No client at all: the local line is exactly why the alert keeps
    # working through a total Langfuse outage.
    lf.fallback_event("bm25_circuit_open", name="bm25_search", reason="zero_hits")

    lines = [line for line in iter_events(event_log)
             if line["kind"] == "bm25_circuit_open"]
    assert len(lines) == 1
    assert lines[0]["reason"] == "zero_hits"


def test_prompt_fallback_records_when_no_label_served_the_prompt(
    install_client, event_log
) -> None:
    # The P1 E2E signature: the prompt exists for neither requested label,
    # so the fallback text is served — and that is now a recorded event.
    install_client(_FakeClient(prompts={}))  # get_prompt raises for every name

    text, config = lf.prompt_text_with_config("ghost_prompt", fallback="local default")

    assert text == "local default"
    assert config == {}
    lines = [line for line in iter_events(event_log)
             if line["kind"] == "prompt_fallback"]
    assert lines and lines[0]["name"] == "ghost_prompt"


# --------------------------------------------------------------------------- #
# skill_text / skill_exists: the R3 skill-registry seams (fail-soft)          #
# --------------------------------------------------------------------------- #

def _skill_md(text: str) -> _FakeSkillVersion:
    return _FakeSkillVersion([_FakeSkillFile("SKILL.md", text)])


def test_skill_text_serves_the_langfuse_version_for_explicit_label(install_client) -> None:
    client = install_client(_FakeClient(skills={
        "rag-retrieval": {"staging": _skill_md("langfuse staging text")},
    }))

    assert lf.skill_text(
        "rag-retrieval", label="staging", fallback_text="LOCAL"
    ) == "langfuse staging text"

    # Second call within the success TTL is served from the cache: the
    # registry is hit exactly once, and the fallback is never consulted.
    assert lf.skill_text(
        "rag-retrieval", label="staging", fallback_text="LOCAL"
    ) == "langfuse staging text"
    assert client.api.skills.calls == [("rag-retrieval", "staging")]


def test_skill_text_missing_version_falls_back_and_caches_the_failure(install_client) -> None:
    """A skill without a ``staging`` version degrades to the local fallback;
    the failure is cached, so it isn't re-probed on every question."""
    client = install_client(_FakeClient(skills={
        "rag-retrieval": {"production": _skill_md("prod text")},
    }))

    assert lf.skill_text("rag-retrieval", label="staging", fallback_text="LOCAL") == "LOCAL"
    # Within the failure TTL: served from the failure cache, no second probe.
    assert lf.skill_text("rag-retrieval", label="staging", fallback_text="LOCAL") == "LOCAL"
    assert client.api.skills.calls == [("rag-retrieval", "staging")]


def test_skill_text_server_error_falls_back_without_raising(install_client) -> None:
    client = install_client(_FakeClient(
        skills={"rag-retrieval": {"staging": _skill_md("never served")}},
        skill_error=ConnectionError("no route to host"),
    ))

    assert lf.skill_text("rag-retrieval", label="staging", fallback_text="LOCAL") == "LOCAL"
    assert client.api.skills.calls == [("rag-retrieval", "staging")]


def test_skill_text_version_without_usable_content_falls_back(install_client) -> None:
    """A version that exists but carries no inlined content is a failure
    for retrieval purposes: local fallback, never an empty string."""
    client = install_client(_FakeClient(skills={
        "rag-retrieval": {"staging": _FakeSkillVersion([_FakeSkillFile("SKILL.md", "   ")])},
    }))

    assert lf.skill_text("rag-retrieval", label="staging", fallback_text="LOCAL") == "LOCAL"


def test_skill_text_client_off_returns_fallback(offline) -> None:
    assert lf.skill_text("rag-retrieval", label="staging", fallback_text="LOCAL") == "LOCAL"
    assert lf.skill_text("rag-retrieval", fallback_text="LOCAL") == "LOCAL"


def test_skill_text_without_label_degrades_staging_then_production(install_client) -> None:
    """The unlabeled path (agent.chat with a run label) tries the run's
    label first and degrades per name to production — a skill missing its
    experimental version stays on production text, not the local file."""
    client = install_client(_FakeClient(skills={
        "rag-ingestion-ocr": {
            "staging": _skill_md("STAGING OCR"),
            "production": _skill_md("PROD OCR"),
        },
        "rag-retrieval": {  # intentional: no staging version
            "production": _skill_md("PROD RETRIEVAL"),
        },
    }))

    with lf.run_scope(label="staging"):
        assert lf.skill_text("rag-ingestion-ocr", fallback_text="LOCAL") == "STAGING OCR"
        assert lf.skill_text("rag-retrieval", fallback_text="LOCAL") == "PROD RETRIEVAL"


def test_skill_exists_reports_presence_and_stays_out_of_the_caches(install_client) -> None:
    client = install_client(_FakeClient(skills={
        "rag-retrieval": {"staging": _skill_md("text")},
        "rag-ab-testing": {"staging": _FakeSkillVersion([_FakeSkillFile("SKILL.md", "")])},
    }))

    assert lf.skill_exists("rag-retrieval", "staging") is True
    # Missing skill, missing label, or no usable content: all "absent".
    assert lf.skill_exists("rag-ingestion-ocr", "staging") is False
    assert lf.skill_exists("rag-ab-testing", "production") is False
    assert lf.skill_exists("rag-ab-testing", "staging") is False
    # The probes must not poison the caches: rag-retrieval/staging has only
    # been PROBED so far, and the first real fetch still hits the registry.
    assert [c for c in client.api.skills.calls if c[0] == "rag-retrieval"] \
        == [("rag-retrieval", "staging")]
    assert lf.skill_text("rag-retrieval", label="staging", fallback_text="") == "text"
    assert [c for c in client.api.skills.calls if c[0] == "rag-retrieval"] \
        == [("rag-retrieval", "staging"), ("rag-retrieval", "staging")]


def test_skill_exists_returns_false_when_langfuse_is_off(offline) -> None:
    assert lf.skill_exists("rag-retrieval", "staging") is False


def test_skill_probe_distinguishes_absent_from_malformed(install_client) -> None:
    """The probe splits "not deployed" from "deployed but unusable" — the
    distinction skill_exists deliberately hides (both read as False). A bad
    day (a skill re-uploaded with a renamed or blanked entry file) now lands
    in no-usable-file instead of masquerading as "not there yet"."""
    install_client(
        _FakeClient(
            skills={
                "rag-retrieval": {"staging": _skill_md("text")},
                "rag-ab-testing": {"staging": _FakeSkillVersion(
                    [_FakeSkillFile("SKILL.md", "")])},  # present, blank
            }
        )
    )
    # present: deployed AND usable under the pinned arm
    assert lf.skill_probe("rag-retrieval", "staging") == "present"
    # deployed under that arm, but no usable entry file -> genuinely malformed
    assert lf.skill_probe("rag-ab-testing", "staging") == "no-usable-file"
    # deployed under one arm, absent (no version) under another
    assert lf.skill_probe("rag-ab-testing", "production") == "no-version"
    # the gate contract is unchanged: exists tracks only the "present" bucket
    assert lf.skill_exists("rag-retrieval", "staging") is True
    assert lf.skill_exists("rag-ab-testing", "staging") is False
    assert lf.skill_exists("rag-ab-testing", "production") is False


def test_skill_probe_reads_no_version_when_langfuse_is_off(offline) -> None:
    """Off the client the advisory probe is "no-version" (never "present"),
    and the gate keeps reading False — the split is what changed, not the
    failure mode."""
    assert lf.skill_probe("rag-retrieval", "staging") == "no-version"
    assert lf.skill_probe("rag-ab-testing", "staging") == "no-version"
    assert lf.skill_exists("rag-retrieval", "staging") is False


def test_extract_skill_md_prefers_the_root_skill_md_over_first_inlined() -> None:
    """The skill entry point wins: SKILL.md beats an inlined helper file
    that merely happens to come first in the file list."""
    files = [
        _FakeSkillFile("notes/readme.md", "NOTES"),
        _FakeSkillFile("SKILL.md", "SKILL BODY"),
        _FakeSkillFile("refs/guide.md", "   "),  # not usable (blank)
    ]
    assert lf._extract_skill_md(files) == "SKILL BODY"


def test_extract_skill_md_falls_back_to_first_file_with_inlined_content() -> None:
    files = [
        _FakeSkillFile("refs/guide.md", "GUIDE"),
        _FakeSkillFile("notes/notes.md", "NOTES"),
    ]
    assert lf._extract_skill_md(files) == "GUIDE"


def test_extract_skill_md_raises_on_non_list_inputs() -> None:
    with pytest.raises(RuntimeError, match="no files"):
        lf._extract_skill_md(None)
    with pytest.raises(RuntimeError, match="no files"):
        lf._extract_skill_md([])
