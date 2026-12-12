"""Guardrails gate: verdict contract, short-circuits, fail-safe surface.

Nothing in this file touches ``nemoguardrails``: the lazy client factory
(``guardrails._get_rails``) is swapped for a stub implementing the client
API (one ``.check(messages)`` for both directions, the message role
selecting the rail kind), so the suite stays offline and the tests pin
what the gate does with each rail *result* — including a rail that raises
— without a single real rail being constructed. The real factory is left
intact for production; it is only ever reached past the patched seam."""

import re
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
    result, or raises a fixed error.

    nemoguardrails >= 0.25 has one check API for both directions — the
    message ROLE selects input vs. output rails, so the stub records the
    messages it was handed (that role IS the gate's contract)."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.checks = 0
        self.seen_messages = None

    def check(self, messages):
        self.checks += 1
        self.seen_messages = messages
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
            # The output gate must hand the rail an ASSISTANT message —
            # that role is what selects the output rails in the engine.
            assert client.seen_messages == [{"role": "assistant", "content": text}]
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


class TestEnvelopeFailureClassification:
    """NeMo's fail-closed envelope (nemoguardrails 0.25.0, IORails engine):
    a client-side transport error — connection refused, request timeout —
    never carries an HTTP status, so it arrives as status=BLOCKED with a
    client-facing reason of the form ``"{action_name} error[: msg]"``
    (rail_guard._client_facing_reason). Ground truth from a live probe: a
    real block's reason is the bare rail/surface name. The word "error" is
    the only signal that survives the bridge, so classification is
    conservative: only a positive match reclassifies to ``error`` —
    everything ambiguous stays ``blocked`` (under-classification preserves
    today's safe behavior; over-classification would violate "blocked is
    always blocked" at the ingestion seam, where ``error`` fails OPEN)."""

    @pytest.mark.parametrize("gate", GATES)
    @pytest.mark.parametrize(
        "reason",
        [
            "self check input error: Connection error.",
            "self check output error",
            "regex check input error: ReadTimeout",
        ],
        ids=["with-msg", "bare-form", "regex-rail"],
    )
    def test_envelope_failure_reason_classifies_as_error(
        self, gate, enabled_cfg, monkeypatch, reason
    ):
        # GIVEN a BLOCKED result whose reason carries the envelope marker:
        client = StubClient(result=StubResult("blocked", rail="self check input",
                                               reason=reason))
        _install(monkeypatch, client)

        # WHEN the gate runs:
        decision = gate("Some document text.", enabled_cfg)

        # THEN it is infrastructure state, not a verdict about the text:
        assert decision.verdict == "error"
        assert decision.allowed is False
        assert decision.reason == reason

    @pytest.mark.parametrize("gate", GATES)
    @pytest.mark.parametrize(
        "reason",
        [None, "self check input", "match", "", "errored somehow"],
        ids=["none", "surface-name", "regex-hit", "empty", "not-a-word"],
    )
    def test_ambiguous_blocked_reasons_stay_blocked(
        self, gate, enabled_cfg, monkeypatch, reason
    ):
        # The conservative direction: anything that is not a clear envelope
        # failure stays ``blocked``. A real block's reason is the bare rail/
        # surface name — it must never be reclassified.
        client = StubClient(result=StubResult("blocked", rail="self check input",
                                               reason=reason))
        _install(monkeypatch, client)

        decision = gate("Some document text.", enabled_cfg)

        assert decision.verdict == "blocked"
        assert decision.allowed is False

    @pytest.mark.parametrize("gate", GATES)
    def test_modified_status_with_error_word_in_reason_stays_blocked(
        self, gate, enabled_cfg, monkeypatch
    ):
        # The classifier is scoped to status=BLOCKED: a rail-modified text is
        # a real decision, never reclassified as infrastructure failure.
        client = StubClient(result=StubResult("modified", rail="self check input",
                                               reason="self check input error: x"))
        _install(monkeypatch, client)

        decision = gate("Some document text.", enabled_cfg)

        assert decision.verdict == "blocked"

    @pytest.mark.parametrize("gate", GATES)
    def test_envelope_failure_is_a_recorded_rails_error_event(
        self, gate, enabled_cfg, monkeypatch, event_log
    ):
        # Same observability contract as the exception path: an envelope
        # failure is rail-infrastructure state, and the "N fallbacks in 24h"
        # alert must see it. Offline proof: the local JSONL line lands even
        # with no Langfuse.
        client = StubClient(result=StubResult(
            "blocked",
            rail="self check input",
            reason="self check input error: Connection error.",
        ))
        _install(monkeypatch, client)

        decision = gate("Some document text.", enabled_cfg)
        lines = [line for line in iter_events(event_log)
                 if line["kind"] == "rails_error"]

        assert decision.verdict == "error"
        assert len(lines) == 1
        assert lines[0]["name"] in {"query", "ingestion", "output"}
        assert lines[0]["exc_type"] == "rail_envelope_failure"
        assert "Connection error" in lines[0]["exc"]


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


class TestIngestionEmailPolicy:
    """P4 bad-row drill finding: the ingestion email-PII backstop hard-blocked
    the documented erase → reprocess restore path, because every fixture
    invoice carries a vendor email (``billing@acmecorp.com``) and
    ``bill_from_email`` / ``bill_to_email`` are first-class stored columns.
    A vendor email is expected invoice data, so the ingestion backstop must
    not veto it — while the other two seams keep the email backstop, and
    ingestion keeps its phone/card backstops."""

    def test_ingestion_backstop_does_not_block_vendor_email(self):
        # GIVEN realistic OCR markdown carrying the exact vendor email header
        # that blocked the INV-2026-0465 restore:
        text = (
            "Acme Corporation\n"
            "123 Business Street\n"
            "Email: billing@acmecorp.com\n"
            "Invoice Number: INV-2026-0465\n"
            "Total: $10,361.75\n"
        )

        # THEN the ingestion regex backstop finds nothing to block on:
        assert guardrails.regex_block_reason("ingestion", text) is None

    def test_query_and_output_backstops_still_block_email(self):
        # The fix is ingestion-scoped: a pasted personal email is not
        # expected in either of those directions, so the backstop stays.
        text = "contact me at john.doe@example.com please"

        for kind in ("query", "output"):
            assert guardrails.regex_block_reason(kind, text) == guardrails._PII_EMAIL

    def test_ingestion_backstop_still_blocks_phone_and_card(self):
        # Removing email from the ingestion set must not have loosened the
        # other PII backstops:
        phone = "call the vendor at +1 555 123 4567"
        card = "card 4242424242424242 on file"

        assert guardrails.regex_block_reason("ingestion", phone) == guardrails._PII_PHONE
        assert guardrails.regex_block_reason("ingestion", card) == guardrails._PII_CARD


class TestPolicyPromptVariables:
    """The judge prompts must stay in sync with what the rail ACTION renders.

    nemoguardrails 0.25.0's built-in ``self check input`` / ``self check output``
    actions render our custom prompts with a fixed context: input gets
    ``user_input``; output gets ``user_input, bot_response, bot_thinking``
    (see ``library/self_check/{input_check,output_check}/actions.py``). A
    template variable outside that set renders as the empty string under the
    library's non-strict Jinja — a gate that judges a blank text and passes
    everything. That is exactly how the pre-0.25 ``{{ assistant_output }}``
    name broke silently after the variable was renamed to ``bot_response``.
    """

    RENDERS = {
        # direction -> exact template variables the 0.25 self_check action
        # puts in view while rendering the prompt for that direction.
        "input": {"user_input"},
        "output": {"user_input", "bot_response", "bot_thinking"},
    }
    JUDGED_TEXT = {"input": "user_input", "output": "bot_response"}

    @staticmethod
    def _variables(prompt: str) -> set[str]:
        return set(re.findall(r"\{\{\s*(\w+)\s*\}\}", prompt))

    @pytest.mark.parametrize(
        ("kind", "direction"),
        [("query", "input"), ("ingestion", "input"), ("output", "output")],
    )
    def test_prompt_variables_are_a_subset_of_the_render_context(self, kind, direction):
        # GIVEN a policy prompt for the rail direction:
        prompt, _ = guardrails._POLICIES[kind]

        # WHEN we list the template variables the prompt expects:
        variables = self._variables(prompt)

        # THEN every variable must be one the action's render context provides:
        missing = variables - self.RENDERS[direction]
        assert not missing, (
            f"policy {kind!r} references {sorted(missing)} but the 0.25 "
            f"{direction!r} action renders {sorted(self.RENDERS[direction])}"
        )

    @pytest.mark.parametrize(
        ("kind", "direction"),
        [("query", "input"), ("ingestion", "input"), ("output", "output")],
    )
    def test_prompt_actually_shows_the_text_being_judged(self, kind, direction):
        # GIVEN a policy prompt — the whole point of the LLM judge is that it
        # sees the text under review:
        prompt, _ = guardrails._POLICIES[kind]

        # THEN the judged-text variable appears (a blank "Bot output:" or
        # "User message:" would let a blind judge pass everything):
        assert self.JUDGED_TEXT[direction] in self._variables(prompt)


def test_reset_clears_the_cached_clients():
    """Safe-contract surface: reset() empties the client cache. (A live
    re-construction would need the real rail import — out of scope offline.)"""
    guardrails._cache["fake-key"] = object()
    assert guardrails.reset() is None
    assert guardrails._cache == {}
