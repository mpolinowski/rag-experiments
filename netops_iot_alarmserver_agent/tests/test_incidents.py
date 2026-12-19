"""Incident coalescing tests (P1).

The contract (MISSION.md rules v1 + netops_agent port): one open incident
per (camera_id, rule) within the window; resolved incidents keep absorbing
(post-resolution suppression); needs_human does not absorb.
"""

import pytest

from netops_iot_alarmserver_agent.incidents import ABSORBING_STATUSES, IncidentLedger
from netops_iot_alarmserver_agent.rules import RuleAlert
from netops_iot_alarmserver_agent.store import (
    STATUS_INVESTIGATING,
    STATUS_NEEDS_HUMAN,
    STATUS_OPEN,
    STATUS_RESOLVED,
    Store,
)

TS0 = 1797566400.0
CAMERA = "224"


def _alert(rule="motion_burst", camera_id=CAMERA, severity="medium"):
    return RuleAlert(rule=rule, camera_id=camera_id, severity=severity,
                     detail=f"{rule} fired", window_key=camera_id)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "events.db")


@pytest.fixture
def ledger(store):
    return IncidentLedger(store, coalesce_window_s=300.0)


class TestCoalescing:
    def test_first_registration_opens(self, store, ledger):
        outcome = ledger.register(_alert(), ts=TS0)
        assert outcome.created and not outcome.absorbed
        assert outcome.status == STATUS_OPEN
        assert outcome.match_count == 1
        row = store.get_incident(outcome.incident_id)
        assert row["status"] == STATUS_OPEN
        assert row["rule"] == "motion_burst"
        assert row["camera_id"] == CAMERA

    def test_second_match_absorbs(self, store, ledger):
        first = ledger.register(_alert(), ts=TS0)
        second = ledger.register(_alert(), ts=TS0 + 10)
        assert second.incident_id == first.incident_id
        assert second.absorbed and not second.created
        assert second.match_count == 2
        row = store.get_incident(first.incident_id)
        assert row["match_count"] == 2
        assert row["updated_ts"] == TS0 + 10  # window slides

    def test_investigating_incident_absorbs_without_status_change(self, store, ledger):
        first = ledger.register(_alert(), ts=TS0)
        store.set_incident_status(first.incident_id, STATUS_INVESTIGATING, ts=TS0 + 1)
        second = ledger.register(_alert(), ts=TS0 + 2)
        assert second.incident_id == first.incident_id
        assert second.status == STATUS_INVESTIGATING
        assert store.get_incident(first.incident_id)["status"] == STATUS_INVESTIGATING

    def test_resolved_incident_absorbs_post_resolution_suppression(self, store, ledger):
        first = ledger.register(_alert(), ts=TS0)
        store.set_incident_status(first.incident_id, STATUS_RESOLVED, ts=TS0 + 5,
                                  resolution="false alarm")
        second = ledger.register(_alert(), ts=TS0 + 10)
        # Suppressed: no re-open, the resolved incident just counts the match.
        assert second.incident_id == first.incident_id
        assert second.status == STATUS_RESOLVED
        row = store.get_incident(first.incident_id)
        assert row["match_count"] == 2
        assert row["resolved_ts"] == TS0 + 5  # resolution timestamp untouched

    def test_match_after_window_opens_new_incident(self, store, ledger):
        first = ledger.register(_alert(), ts=TS0)
        later = ledger.register(_alert(), ts=TS0 + 301)  # outside 300s window
        assert later.incident_id != first.incident_id
        assert later.created

    def test_needs_human_does_not_absorb(self, store, ledger):
        first = ledger.register(_alert(), ts=TS0)
        store.set_incident_status(first.incident_id, STATUS_NEEDS_HUMAN, ts=TS0 + 1,
                                  resolution="budget exhausted")
        later = ledger.register(_alert(), ts=TS0 + 2)
        # A human owns the first one; a fresh burst gets its own incident.
        assert later.incident_id != first.incident_id
        assert later.created

    def test_different_rules_do_not_coalesce(self, store, ledger):
        burst = ledger.register(_alert(rule="motion_burst"), ts=TS0)
        person = ledger.register(_alert(rule="person_flag", severity="high"), ts=TS0)
        assert burst.incident_id != person.incident_id

    def test_different_cameras_do_not_coalesce(self, store, ledger):
        here = ledger.register(_alert(camera_id="224"), ts=TS0)
        there = ledger.register(_alert(camera_id="999"), ts=TS0)
        assert here.incident_id != there.incident_id

    def test_absorbing_statuses_exclude_needs_human(self):
        assert STATUS_NEEDS_HUMAN not in ABSORBING_STATUSES
        assert set(ABSORBING_STATUSES) == {STATUS_OPEN, STATUS_INVESTIGATING, STATUS_RESOLVED}