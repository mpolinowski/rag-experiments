"""Investigator tests (P2): message assembly, multimodal attachment,
conclusion persistence — with a stub agent, no LLM required.

The real model is exercised by the live gate (MISSION.md P2 gate) and
test_live_multimodal.py; everything structural is covered here.
"""

from __future__ import annotations

from typing import Any

import pytest

from netops_iot_alarmserver_agent import agent, bridge, mcp_evidence
from netops_iot_alarmserver_agent.config import Config

TS0 = 1797566400.0


def make_config(tmp_path, **overrides) -> Config:
    """A complete Config for offline tests (no env required)."""
    defaults = dict(
        camera_host="192.0.2.1",
        camera_id="224",
        mqtt_port=1883,
        mqtt_user="test-user",
        mqtt_password="***",
        cgi_user="test-cgi",
        cgi_password="***",
        db_path=tmp_path / "evidence.db",
        snapshot_dir=tmp_path / "snapshots",
    )
    defaults.update(overrides)
    return Config(**defaults)

FULL_CONCLUSION = (
    "Finding: a real person entered Area1.\n"
    "Evidence: triggers=7, object=16, YOLO person 0.81.\n"
    "Likely cause: real intrusion.\n"
    "Next checks: confirm with the supervisor.\n"
    "Unknowns: none."
)


def _stub_agent(content: str = FULL_CONCLUSION, capture: list | None = None):
    """A fake compiled agent that records what it was given."""

    class Stub:
        def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
            messages = payload["messages"]
            body = messages[0].content
            if capture is not None:
                capture.append(body)
            text = body if isinstance(body, str) else "".join(
                p.get("text", "") for p in body if p.get("type") == "text"
            )
            assert "INCOMING INCIDENT REPORT" in text

            class Msg:
                pass

            msg = Msg()
            msg.content = content
            return {"messages": [msg]}

    return Stub()


class _ContentMessage:
    """Minimal stand-in for a langchain message with multimodal content."""

    def __init__(self, content):
        self.content = content


def _make_investigator(seeded_store, tmp_path, capture=None, **cfg_overrides):
    from netops_iot_alarmserver_agent import agent as agent_mod

    cfg = make_config(tmp_path, **cfg_overrides)
    store = seeded_store["store"]
    tools = bridge.build_tools(mcp_evidence.create_server(store))
    stub = _stub_agent(capture=capture)
    return agent_mod.Investigator(
        tools, store, cfg, agent_factory=lambda t, c: stub
    ), cfg


class TestInvestigate:
    def test_complete_conclusion_resolves_the_incident(self, seeded_store, tmp_path):
        """Lifecycle: a full five-part conclusion closes the incident."""
        inv, _ = _make_investigator(seeded_store, tmp_path)
        incident = seeded_store["store"].get_incident(seeded_store["incident_id"])
        verdict = inv.investigate(incident)

        assert verdict["status"] == "resolved"
        row = seeded_store["store"].get_incident(seeded_store["incident_id"])
        assert row["status"] == "resolved"
        assert row["resolved_ts"] is not None
        assert "agent conclusion persisted" in row["resolution"]

    def test_incomplete_conclusion_escalates_to_needs_human(self, seeded_store, tmp_path):
        """Lifecycle: a conclusion missing sections escalates — fail closed."""
        inv, _ = _make_investigator(seeded_store, tmp_path)
        inv._agent = _stub_agent(
            content=(
                "Finding: something happened.\n"
                "Evidence: triggers=7.\n"
                "Likely cause: unknown."
            )
        )
        incident = seeded_store["store"].get_incident(seeded_store["incident_id"])
        verdict = inv.investigate(incident)

        assert verdict["format"] == "incomplete"
        assert verdict["status"] == "needs_human"
        row = seeded_store["store"].get_incident(seeded_store["incident_id"])
        assert row["status"] == "needs_human"
        assert "Next checks:" in row["resolution"]
        assert "Unknowns:" in row["resolution"]

    def test_persists_conclusion_and_returns_verdict(self, seeded_store, tmp_path):
        inv, _ = _make_investigator(seeded_store, tmp_path)
        incident = seeded_store["store"].get_incident(seeded_store["incident_id"])
        verdict = inv.investigate(incident)

        assert verdict["incident_id"] == seeded_store["incident_id"]
        assert verdict["format"] == "ok"
        assert verdict["model"] == "qwen4-35b-a3b-balanced"

        row = seeded_store["store"].get_incident(seeded_store["incident_id"])
        assert row["agent_report"] == FULL_CONCLUSION
        with seeded_store["store"]._connect() as conn:
            assert conn.execute("SELECT COUNT(*) FROM audit_records").fetchone()[0] == 1

    def test_message_carries_incident_json_and_image_blocks(self, seeded_store, tmp_path):
        capture: list = []
        inv, _ = _make_investigator(seeded_store, tmp_path, capture=capture)
        incident = seeded_store["store"].get_incident(seeded_store["incident_id"])
        inv.investigate(incident)

        body = capture[0]
        assert isinstance(body, list)  # multimodal content blocks
        texts = [p for p in body if p.get("type") == "text"]
        images = [p for p in body if p.get("type") == "image_url"]
        assert len(texts) == 1
        assert "person_flag" in texts[0]["text"]
        assert len(images) == 1
        assert images[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    def test_empty_conclusion_raises_for_dispatcher_retry(self, seeded_store, tmp_path):
        inv, _ = _make_investigator(seeded_store, tmp_path)
        # Override the stub to return nothing.
        inv._agent = _stub_agent(content="   ")
        incident = seeded_store["store"].get_incident(seeded_store["incident_id"])
        with pytest.raises(RuntimeError, match="empty conclusion"):
            inv.investigate(incident)

    def test_missing_snapshot_file_is_skipped_not_fatal(self, seeded_store, tmp_path, snapshot_file):
        inv, _ = _make_investigator(seeded_store, tmp_path)
        snapshot_file.unlink()  # the store row survives; the file does not
        incident = seeded_store["store"].get_incident(seeded_store["incident_id"])
        verdict = inv.investigate(incident)
        assert verdict["images_attached"] == 0
        assert verdict["format"] == "ok"

    def test_image_cap_is_respected(self, seeded_store, tmp_path, snapshot_file):
        store = seeded_store["store"]
        # Five more frames inside the visual window; cap is 2.
        for i in range(5):
            path = snapshot_file.parent / f"more_{i}.jpeg"
            path.write_bytes(snapshot_file.read_bytes())
            store.insert_snapshot(
                ts=TS0 - 1 + i, path=str(path), nbytes=10, content_hash=f"h-m{i}",
                camera_id="224",
            )
        inv, _ = _make_investigator(seeded_store, tmp_path, investigate_image_max=2)
        incident = store.get_incident(seeded_store["incident_id"])
        verdict = inv.investigate(incident)
        assert verdict["images_attached"] == 2


class TestFinalText:
    def test_extracts_string_content(self):
        result = {"messages": [_ContentMessage("the answer")]}
        assert agent._final_text(result) == "the answer"

    def test_extracts_text_from_multimodal_parts(self):
        result = {
            "messages": [
                _ContentMessage([
                    {"type": "text", "text": "partial "},
                    {"type": "text", "text": "finished"},
                ])
            ]
        }
        assert agent._final_text(result) == "partial finished"

    def test_skips_blank_messages(self):
        result = {
            "messages": [
                _ContentMessage(""),
                _ContentMessage("real answer"),
            ]
        }
        assert agent._final_text(result) == "real answer"

    def test_no_messages_returns_empty(self):
        assert agent._final_text({"messages": []}) == ""


class TestAttachableSnapshots:
    def test_orders_chronologically_and_respects_window(self, seeded_store, tmp_path, snapshot_file):
        store = seeded_store["store"]
        # Frames inside the visual window, one before and one after the alarm.
        frames = {
            "near_before.jpeg": TS0 - 1.5,
            "near_after.jpeg": TS0 + 4,
        }
        ts_by_path = {}
        for name, ts in frames.items():
            p = snapshot_file.parent / name
            p.write_bytes(snapshot_file.read_bytes())
            store.insert_snapshot(
                ts=ts, path=str(p), nbytes=10, content_hash=f"h-{name}",
                camera_id="224",
            )
            ts_by_path[str(p)] = ts
        # The conftest-seeded frame (TS0-2) is in-window too; register it.
        ts_by_path[str(snapshot_file)] = TS0 - 2
        incident = store.get_incident(seeded_store["incident_id"])  # opened TS0-1

        paths = agent._attachable_snapshots(store, incident, max_images=3)
        # The seeded TS0-2 frame plus both new ones are in window; the result
        # must be chronological (the message reads like the timeline).
        ts_list = [ts_by_path[str(p)] for p in paths]
        assert ts_list == sorted(ts_list)
        assert len(paths) == 3

    def test_out_of_window_frames_are_excluded(self, seeded_store, tmp_path, snapshot_file):
        store = seeded_store["store"]
        stale = snapshot_file.parent / "stale.jpeg"
        stale.write_bytes(snapshot_file.read_bytes())
        store.insert_snapshot(
            ts=TS0 - 5000, path=str(stale), nbytes=10, content_hash="h-stale",
            camera_id="224",
        )
        incident = store.get_incident(seeded_store["incident_id"])

        paths = agent._attachable_snapshots(store, incident, max_images=5)
        assert all("stale" not in str(p) for p in paths)

    def test_neighbour_camera_frames_are_excluded(self, seeded_store, tmp_path, snapshot_file):
        """Same incident camera scoping as the evidence tool: the
        investigator must never see a neighbour's frame as this incident's
        visual evidence."""
        store = seeded_store["store"]
        nb = snapshot_file.parent / "neighbour.jpeg"
        nb.write_bytes(snapshot_file.read_bytes())
        store.insert_snapshot(
            ts=TS0 + 4, path=str(nb), nbytes=10, content_hash="h-nb",
            camera_id="155",
        )
        incident = store.get_incident(seeded_store["incident_id"])
        paths = agent._attachable_snapshots(store, incident, max_images=5)
        # Compare file NAMES, not substrings of the whole path: pytest's
        # tmp_path dir is named after this test, which contains "neighbour".
        assert all(p.name != "neighbour.jpeg" for p in paths)

    def test_max_images_zero_attaches_nothing(self, seeded_store, tmp_path):
        store = seeded_store["store"]
        incident = store.get_incident(seeded_store["incident_id"])
        assert agent._attachable_snapshots(store, incident, max_images=0) == []