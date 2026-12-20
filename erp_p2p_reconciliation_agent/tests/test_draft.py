"""P3 gate: grounded notes only; injected fake numbers rejected by the verifier;
fallback exercised and logged; all model output schema-checked.

Offline by construction: the model client is an injected seam, so nothing here
touches the network or needs a credential. The single ``live``-marked test is
the only thing that dials the real endpoint.
"""

import json
from pathlib import Path

import pytest

from erp_p2p_reconciliation_agent import cli
from erp_p2p_reconciliation_agent.config import load_model_config
from erp_p2p_reconciliation_agent.draft import (
    DraftError,
    annotate_queue,
    check_grounding,
    draft_entry,
)
from erp_p2p_reconciliation_agent.config import ReconcileConfig
from erp_p2p_reconciliation_agent.loader import load_dataset
from erp_p2p_reconciliation_agent.queue import ExceptionQueue, build_queue, render_review
from erp_p2p_reconciliation_agent.reconcile import reconcile

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "demo"

# A note built ONLY from numbers that exist in the BOLT-M8 evidence:
# 0.16 (invoice price), 0.15 (PO price), 500 (qty), plus the record ids.
GROUNDED_NOTE = (
    "The invoice INV-2026-0001 prices BOLT-M8 at 0.16 per unit while the PO "
    "line says 0.15. The goods receipt of 500 units matches the order."
)


def _queue() -> ExceptionQueue:
    dataset = load_dataset(FIXTURES)
    return build_queue(reconcile(dataset, ReconcileConfig()))


class FakeClient:
    """The injectable seam: returns a canned response, or raises it."""

    def __init__(self, response):
        self.response = response
        self.calls = []

    def __call__(self, messages):
        self.calls.append(messages)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _model_response(note=GROUNDED_NOTE, action="Confirm the price change."):
    return json.dumps({"note": note, "suggested_action": action})


# --- the happy path ---------------------------------------------------------

def test_clean_model_output_passes_schema_and_grounding():
    queue = _queue()
    entry = queue.find("PO-2026-0001/BOLT-M8")
    client = FakeClient(_model_response())

    note = draft_entry(entry, client)

    assert note.source == "model"
    assert note.verifier is None
    assert note.note == GROUNDED_NOTE
    # The reason code is the classification's, never the model's.
    assert note.reason_code == entry.primary_code == "price_drift"
    # The seam saw a prompt built from the entry's own facts.
    assert len(client.calls) == 1
    assert "price_drift" in client.calls[0][1]["content"]


# --- schema checks (gate clause: all model output schema-checked) -----------

@pytest.mark.parametrize("raw", [
    "Sorry, I cannot help with that.",                       # not JSON
    "[]",                                                     # JSON, not object
    json.dumps({"note": "only one key"}),                     # missing a key
    json.dumps({"note": "", "suggested_action": "x"}),        # empty note
    json.dumps({"note": 42, "suggested_action": "x"}),        # wrong type
    json.dumps({"note": "ok", "suggested_action": "ok",
                "decision": "post it"}),                      # extra key
])
def test_malformed_model_output_falls_back_and_is_logged(raw):
    queue = _queue()
    entry = queue.find("PO-2026-0001/BOLT-M8")

    note = draft_entry(entry, FakeClient(raw))

    assert note.source == "fallback"
    assert note.verifier  # the rejection reason is recorded, not silent
    assert note.reason_code == entry.primary_code


# --- the grounding verifier (gate clause: injected fake numbers rejected) ---

def test_invented_number_is_rejected():
    queue = _queue()
    entry = queue.find("PO-2026-0001/BOLT-M8")
    client = FakeClient(_model_response(
        note="The invoice is 999.99 per unit against a PO price of 0.15."
    ))

    note = draft_entry(entry, client)

    assert note.source == "fallback"
    assert "999.99" in note.verifier


def test_model_computed_percentage_is_rejected():
    # 6.7% is derivable from 0.16 vs 0.15 — but it is in NO source record.
    queue = _queue()
    entry = queue.find("PO-2026-0001/BOLT-M8")
    client = FakeClient(_model_response(
        note="BOLT-M8 was billed 6.7% above the PO price of 0.15."
    ))

    note = draft_entry(entry, client)

    assert note.source == "fallback"
    assert "6.7" in note.verifier


def test_check_grounding_unit():
    ok, ungrounded = check_grounding("billed 0.16 vs 0.15", "price 0.16 vs PO 0.15")
    assert ok
    assert ungrounded == []

    ok, ungrounded = check_grounding("billed 0.16 vs 0.99", "price 0.16 vs PO 0.15")
    assert not ok
    assert ungrounded == ["0.99"]


def test_thousand_separators_are_normalised():
    ok, _ = check_grounding("received 1,200 units", "qty 1200")
    assert ok


# --- endpoint failures ------------------------------------------------------

def test_endpoint_error_falls_back():
    queue = _queue()
    entry = queue.find("PO-2026-0001/BOLT-M8")

    note = draft_entry(entry, FakeClient(DraftError("connection refused")))

    assert note.source == "fallback"
    assert "DraftError" in note.verifier


# --- the fallback (gate clause: fallback exercised and logged) --------------

def test_fallback_is_grounded_for_every_entry():
    queue = _queue()
    client = FakeClient("garbage")  # force the fallback for all five
    for entry in queue.entries:
        note = draft_entry(entry, client)
        assert note.source == "fallback"
        corpus = entry.detail + " " + json.dumps(entry.evidence)
        ok, ungrounded = check_grounding(note.note, corpus)
        assert ok, f"{entry.entry_id}: {ungrounded}"


def test_fallback_carries_a_code_specific_suggestion():
    queue = _queue()
    client = FakeClient("garbage")
    suggestions = {e.entry_id: draft_entry(e, client).suggested_action
                   for e in queue.entries}
    assert suggestions["PO-2026-0001/BOLT-M8"].startswith("Confirm the supplier")
    assert suggestions["GR-2026-0003"].startswith("Identify which purchase order")


def test_annotate_queue_drafts_every_entry_and_reports_fallbacks():
    queue = _queue()
    fallbacks = []
    notes = annotate_queue(
        queue,
        FakeClient("garbage"),
        on_fallback=lambda entry_id, reason: fallbacks.append((entry_id, reason)),
    )
    assert len(notes) == len(queue) == 5
    assert all(e.draft is not None for e in queue.entries)
    assert len(fallbacks) == 5  # every one fell back; every one was reported
    assert all(reason for _, reason in fallbacks)


# --- drafts live in the queue, and survive persistence ----------------------

def test_drafts_round_trip_through_the_queue_file(tmp_path):
    queue = _queue()
    # The SAME note text is grounded for BOLT-M8 and ungrounded everywhere
    # else — per-entry grounding, not per-batch.
    annotate_queue(queue, FakeClient(_model_response()))

    path = tmp_path / "queue.json"
    queue.save(path)
    reloaded = ExceptionQueue.load(path)

    bolt = reloaded.find("PO-2026-0001/BOLT-M8")
    assert bolt.draft["source"] == "model"
    assert bolt.draft["note"] == GROUNDED_NOTE

    gasket = reloaded.find("PO-2026-0001/GASKET-BAG")
    assert gasket.draft["source"] == "fallback"  # same note, different entry
    assert gasket.draft["verifier"]

    json.dumps(reloaded.entries[0].draft)  # JSON-safe by construction


def test_render_review_shows_the_draft_with_its_receipt():
    queue = _queue()
    annotate_queue(queue, FakeClient("garbage"))  # fallback -> verifier shown
    text = render_review(queue)
    assert "[fallback]" in text
    assert "suggested:" in text
    assert "verifier :" in text


def test_render_review_is_unchanged_without_drafts():
    # Drafts are opt-in; an undrafted queue renders exactly as in P2.
    assert "draft" not in render_review(_queue())


# --- config (netops pattern: resolved at call time, clamped in code) --------

def test_model_config_defaults_stay_inside_the_mission_bounds():
    cfg = load_model_config()
    assert cfg.base_url == "http://127.0.0.1:18600/v1"
    assert 0.0 <= cfg.temperature <= 0.2  # MISSION: temperature 0-0.2


def test_model_config_env_overrides_and_clamp(monkeypatch):
    monkeypatch.setenv("ERP_P2P_MODEL_BASE_URL", "http://example:1234/v1")
    monkeypatch.setenv("ERP_P2P_MODEL_TEMPERATURE", "0.9")  # out of range
    cfg = load_model_config()
    assert cfg.base_url == "http://example:1234/v1"
    assert cfg.temperature == 0.2  # clamped, not trusted


@pytest.mark.parametrize("var", ["ERP_P2P_MODEL_TEMPERATURE",
                                 "ERP_P2P_MODEL_TIMEOUT_S"])
def test_model_config_rejects_garbage_numbers(monkeypatch, var):
    monkeypatch.setenv(var, "hot")
    with pytest.raises(ValueError):
        load_model_config()


# --- CLI surface -------------------------------------------------------------

def test_cli_draft_annotates_and_persists(tmp_path, monkeypatch):
    queue_file = tmp_path / "queue.json"
    monkeypatch.setattr(cli, "openai_compatible_client",
                        lambda cfg=None: FakeClient(_model_response()))

    rc = cli.main([str(FIXTURES), "--draft", "--queue-file", str(queue_file)])

    assert rc == 0
    data = json.loads(queue_file.read_text())
    bolt = next(e for e in data["entries"]
                if e["entry_id"] == "PO-2026-0001/BOLT-M8")
    assert bolt["draft"]["source"] == "model"


def test_cli_draft_logs_fallbacks_on_stderr(capsys, monkeypatch):
    monkeypatch.setattr(cli, "openai_compatible_client",
                        lambda cfg=None: FakeClient("garbage"))

    rc = cli.main([str(FIXTURES), "--draft", "--json"])

    assert rc == 0
    captured = capsys.readouterr()
    assert "fell back to template" in captured.err
    assert "0 model, 5 fallback" in captured.err
    # JSON on stdout stays pure JSON — drafts ride the queue, not the report.
    report = json.loads(captured.out)
    assert report["summary"]["held"] == 4


# --- live (deselected by default; -m 'not live' in addopts) -----------------

@pytest.mark.live
def test_live_draft_against_local_endpoint():
    # The only test that dials out. Invariants, not vibes: no crash, every
    # draft has a known source, and any model draft re-checks as grounded.
    queue = _queue()
    from erp_p2p_reconciliation_agent.draft import openai_compatible_client

    notes = annotate_queue(queue, openai_compatible_client(load_model_config()))

    for note in notes:
        assert note.source in ("model", "fallback")
        if note.source == "fallback":
            assert note.verifier  # logged, never silent
        else:
            entry = queue.find(note.entry_id)
            corpus = entry.detail + " " + json.dumps(entry.evidence)
            ok, _ = check_grounding(note.note, corpus)
            assert ok