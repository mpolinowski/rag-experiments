"""Guardrails gate: verdict contract, short-circuits, fail-safe surface.

Nothing in this file touches ``nemoguardrails``: the lazy client factory
(``guardrails._get_rails``) is swapped for a stub implementing the client
API (``.check(messages)``), so the suite stays offline and the tests pin
what the gate does with each rail *result* — including a rail that raises
— without a single real rail being constructed. The real factory is left
intact for production; it is only ever reached past the patched seam."""

from dataclasses import FrozenInstanceError, replace

import pytest

from rag_for_invoices import guardrails
from rag_for_invoices.config import load_config
from rag_for_invoices.observability import iter_events


class StubResult:
    """Duck-typed rail result: ``status`` / ``rail`` / ``reason`` attributes,
    exactly what ``_run_gate`` reads via ``getattr``."""

    def __init__(self, status, rail=None, reason=None):
        self.status = status
        self.rail = rail
        self.reason = reason


class StubClient:
    """Duck-typed ``Guardrails`` client: records the check, returns a fixed
    result, or raises a fixed error."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.checks = 0
        self.seen_messages = None
        self.seen_output = None

    def check(self, messages):
        self.checks += 1
        self.seen_messages = messages
        if self.error is not None:
            raise self.error
        return self.result

    def check_output(self, text):
        self.checks += 1
        self.seen_output = text
        if self.error is not None:
            raise self.error
        return self.result


def _install(monkeypatch, client: StubClient) -> None:
    monkeypatch.setattr(guardrails, "_get_rails", lambda cfg, kind: client)


def _install_bomb(monkeypatch) -> None:
    """A ``_get_rails`` that fails loudly if ever called — proof the gate
    short-circuited before asking for a client at all."""

    def bomb(cfg, kind):
        raise AssertionError("a guardrail client was requested on a short-circuit path")

    monkeypatch.setattr(guardrails, "_get_rails", bomb)


@pytest.fixture
def enabled_cfg():
    # The conftest rails_off fixture keeps RAILS_ENABLED=false globally;
    # these tests opt IN explicitly so the disabled-path is isolated.
    return replace(load_config(), rails_enabled=True)


GATES = [
    pytest.param(guardrails.check_query, id="query"),
    pytest.param(guardrails.check_ingestion, id="ingestion"),
    pytest.param(guardrails.check_output, id="output"),
]


class TestVerdictMapping:
    @pytest.mark.parametrize("gate", GATES)
    def test_passed_status_is_allowed(self, gate, enabled_cfg, monkeypatch):
        text = "What is the total on the March invoice?"
        client = StubClient(result=StubResult("passed", rail="self check input"))
        _install(monkeypatch, client)

        decision = gate(text, enabled_cfg)

        assert decision.verdict == "allowed"
        assert decision.allowed is True
        assert client.checks == 1
        if "output" in getattr(gate, "__name__", ""):
            assert client.seen_output == text
        else:
            assert client.seen_messages == [{"role": "user", "content": text}]

    @pytest.mark.parametrize("gate", GATES)
    @pytest.mark.parametrize("status", ["blocked", "modified", "mystery-status"],
                            ids=["blocked", "modified", "unknown"])
    def test_anything_other_than_passed_is_blocked(
        self, gate, enabled_cfg, monkeypatch, status
    ):
        client = StubClient(result=StubResult(status, rail="regex check input",
                                               reason="match"))
        _install(monkeypatch, client)

        decision = gate("Some document text.", enabled_cfg)

        # We never pass a rail-modified or unrecognized text onward: both
        # doors close to "blocked".
        assert decision.verdict == "blocked"
        assert decision.allowed is False
        assert decision.rail == "regex check input"

    @pytest.mark.parametrize("gate", GATES)
    def test_rail_exception_is_an_error_verdict_never_raised(
        self, gate, enabled_cfg, monkeypatch
    ):
        client = StubClient(error=RuntimeError("model endpoint exploded"))
        _install(monkeypatch, client)

        # No pytest.raises here, on purpose: a rail crash is infrastructure
        # state, and each seam applies its own fail policy to an "error"
        # verdict (the chat seam closes, the ingestion seam opens).
        decision = gate("Some document text.", enabled_cfg)

        assert decision.verdict == "error"
        assert decision.allowed is False
        assert "RuntimeError" in decision.reason
        assert "model endpoint exploded" in decision.reason

    @pytest.mark.parametrize("gate", GATES)
    def test_rail_exception_is_a_recorded_rails_error_event(
        self, gate, enabled_cfg, monkeypatch, event_log
    ):
        # P2-4: an "error" verdict means the gate fell back to deciding
        # without a verdict — the one fallback kind the alert used to miss.
        # Offline proof: the local JSONL line lands even with no Langfuse.
        client = StubClient(error=RuntimeError("model endpoint exploded"))
        _install(monkeypatch, client)

        decision = gate("Some document text.", enabled_cfg)
        lines = [line for line in iter_events(event_log)
                 if line["kind"] == "rails_error"]

        assert decision.verdict == "error"
        assert len(lines) == 1
        assert lines[0]["name"] in {"query", "ingestion", "output"}
        assert lines[0]["exc_type"] == "RuntimeError"
        assert "model endpoint exploded" in lines[0]["exc"]


class TestShortCircuits:
    @pytest.mark.parametrize("gate", GATES)
    def test_rails_disabled_allows_without_requesting_a_client(
        self, gate, monkeypatch
    ):
        monkeypatch.setenv("RAILS_ENABLED", "false")
        cfg = replace(load_config(), rails_enabled=False)
        _install_bomb(monkeypatch)

        decision = gate("Whatever text.", cfg)

        assert decision.verdict == "allowed"
        assert decision.allowed is True
        assert decision.reason == "rails disabled"

    @pytest.mark.parametrize("gate", GATES)
    @pytest.mark.parametrize("blank", ["", "   \n\t "], ids=["empty", "whitespace"])
    def test_blank_text_allows_without_requesting_a_client(
        self, gate, enabled_cfg, monkeypatch, blank
    ):
        _install_bomb(monkeypatch)

        decision = gate(blank, enabled_cfg)

        # An honest no-op: nothing to judge, and the client is never built.
        assert decision.verdict == "allowed"
        assert decision.allowed is True
        assert decision.reason == "empty input"

    @pytest.mark.parametrize("gate", GATES)
    def test_rail_result_attributes_carry_through(self, gate, enabled_cfg, monkeypatch):
        client = StubClient(result=StubResult("blocked", rail="self check input",
                                               reason="injected instructions"))
        _install(monkeypatch, client)

        decision = gate("Text.", enabled_cfg)

        assert decision.rail == "self check input"
        assert decision.reason == "injected instructions"


class TestGateDecision:
    def test_frozen_shape_and_allowed_property(self):
        assert guardrails.GateDecision(verdict="allowed").allowed is True
        assert guardrails.GateDecision(verdict="blocked").allowed is False
        assert guardrails.GateDecision(verdict="error").allowed is False

        d = guardrails.GateDecision(verdict="error", reason="x")
        with pytest.raises(FrozenInstanceError):
            d.verdict = "allowed"


def test_reset_clears_the_cached_clients():
    """Safe-contract surface: reset() empties the client cache. (A live
    re-construction would need the real rail import — out of scope offline.)"""
    guardrails._cache["fake-key"] = object()
    assert guardrails.reset() is None
    assert guardrails._cache == {}
