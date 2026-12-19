"""Report tests (P2): the incident-message contract and the bounded
five-part conclusion.

The conclusion is the incident's permanent record — these tests pin the
format contract, the 4000-character bound, and the two persistence
writes (incidents.agent_report + audit_records).
"""

from __future__ import annotations

import json

import pytest

from netops_iot_alarmserver_agent import report

TS0 = 1797566400.0

FULL_CONCLUSION = (
    "Finding: a real person entered Area1 at 14:32 UTC.\n"
    "Evidence: triggers=7 (area1+pir), object bitmask=16 (person), "
    "YOLO person 0.81, snapshot shows a figure at the gate.\n"
    "Likely cause: real intrusion, not a false alarm.\n"
    "Next checks: confirm with the site supervisor.\n"
    "Unknowns: whether the person left the frame afterwards."
)

INCIDENT = {
    "id": 7,
    "rule": "person_flag",
    "camera_id": "224",
    "severity": "warning",
    "status": "open",
    "detail": "person objects + triggers on Area1",
    "created_ts": TS0,
    "match_count": 2,
    "dispatch_count": 0,
}


class TestBuildIncidentMessage:
    def test_contains_rule_camera_and_timestamp(self):
        msg = report.build_incident_message(INCIDENT)
        assert "person_flag" in msg
        assert "224" in msg
        assert "INCOMING INCIDENT REPORT" in msg
        # The JSON block must be parseable and complete.
        payload = json.loads(msg.split("\n\n", 1)[0].split("=\n", 1)[1])
        assert payload["incident_id"] == 7
        assert payload["match_count"] == 2

    def test_mentions_attached_images(self):
        msg = report.build_incident_message(INCIDENT, images_attached=2)
        assert "2 snapshot(s)" in msg

    def test_without_images_says_so(self):
        msg = report.build_incident_message(INCIDENT, images_attached=0)
        assert "No snapshots" in msg

    def test_detail_is_bounded(self):
        incident = dict(INCIDENT, detail="x" * 5000)
        msg = report.build_incident_message(incident, max_detail_chars=100)
        # The raw 5000-char detail must not ride along whole.
        assert "x" * 200 not in msg


class TestParseFivePart:
    def test_all_sections_present(self):
        sections = report.parse_five_part(FULL_CONCLUSION)
        assert set(sections) == set(report.FIVE_PART_HEADERS)
        assert sections["Finding:"].startswith("a real person")
        assert report.missing_sections(FULL_CONCLUSION) == []

    def test_missing_sections_are_reported(self):
        partial = "Finding: only a finding here.\nLikely cause: unknown."
        missing = report.missing_sections(partial)
        assert "Evidence:" in missing
        assert "Next checks:" in missing
        assert "Finding:" not in missing

    def test_leading_text_is_ignored(self):
        noisy = "Sure, here is my analysis:\n" + FULL_CONCLUSION
        sections = report.parse_five_part(noisy)
        assert sections["Finding:"].startswith("a real person")


class TestBounded:
    def test_under_limit_unchanged(self):
        assert report.bounded("short", 4000) == "short"

    def test_over_limit_truncated_with_marker(self):
        long_text = "y" * 5000
        out = report.bounded(long_text, 1000)
        assert len(out) <= 1000
        assert out.endswith(report._TRUNCATION_MARKER)


class TestPersistConclusion:
    def test_writes_agent_report_and_audit_row(self, store):
        incident_id = store.create_incident(
            rule="person_flag", camera_id="224", severity="warning",
            detail="d", ts=TS0,
        )
        result = report.persist_conclusion(
            store, incident_id=incident_id, conclusion=FULL_CONCLUSION, ts=TS0 + 5
        )
        assert result["format"] == "ok"
        assert result["chars"] == len(FULL_CONCLUSION)

        row = store.get_incident(incident_id)
        assert row["agent_report"] == FULL_CONCLUSION

        with store._connect() as conn:
            audits = conn.execute(
                "SELECT actor, tool, result FROM audit_records"
            ).fetchall()
        assert len(audits) == 1
        assert audits[0]["actor"] == "agent"
        assert audits[0]["tool"] == "investigate"
        assert audits[0]["result"] == FULL_CONCLUSION

    def test_incomplete_format_is_flagged_but_still_persisted(self, store):
        incident_id = store.create_incident(
            rule="motion_burst", camera_id="224", severity="warning",
            detail="d", ts=TS0,
        )
        result = report.persist_conclusion(
            store,
            incident_id=incident_id,
            conclusion="Finding: burst detected.\nThat is all I have.",
            ts=TS0 + 1,
        )
        assert result["format"] == "incomplete"
        assert "Evidence:" in result["missing_sections"]
        # A flagged conclusion is still evidence — never dropped.
        assert store.get_incident(incident_id)["agent_report"].startswith("Finding:")

    def test_long_conclusion_is_bounded_on_persist(self, store):
        incident_id = store.create_incident(
            rule="person_flag", camera_id="224", severity="warning",
            detail="d", ts=TS0,
        )
        result = report.persist_conclusion(
            store,
            incident_id=incident_id,
            conclusion="Finding: " + "z" * 9000,
            ts=TS0 + 1,
            max_chars=500,
        )
        assert result["truncated"] is True
        assert result["chars"] <= 500
        assert len(store.get_incident(incident_id)["agent_report"]) <= 500