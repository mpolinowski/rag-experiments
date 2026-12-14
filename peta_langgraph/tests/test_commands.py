"""Plan validation: the gate between what the LLM proposes and what may run."""

import pytest

from peta_langgraph import commands


def test_validate_changes_accepts_flat_and_group_changes():
    plan = [
        {"command_id": "odattr", "params": {"enable": "1"}},
        {"command_id": "mdattr", "key": "1", "params": {"enable": "1", "s": "50"}},
    ]

    validated = commands.validate_changes(plan)

    assert validated[0] == {"command_id": "odattr", "key": None, "params": {"enable": "1"}}
    assert validated[1]["key"] == "1"
    assert validated[1]["params"]["s"] == "50"


def test_validate_changes_rejects_unknown_command():
    with pytest.raises(ValueError, match="not allowed"):
        commands.validate_changes([{"command_id": "nope", "params": {"enable": "1"}}])


def test_validate_changes_rejects_group_command_without_key():
    with pytest.raises(ValueError, match="missing required key"):
        commands.validate_changes([{"command_id": "mdattr", "params": {"enable": "1"}}])


def test_validate_changes_rejects_key_on_flat_command():
    with pytest.raises(ValueError, match="takes no key"):
        commands.validate_changes(
            [{"command_id": "odattr", "key": "1", "params": {"enable": "1"}}]
        )


def test_validate_changes_rejects_out_of_range_integer():
    with pytest.raises(ValueError, match="must be 1..100"):
        commands.validate_changes(
            [{"command_id": "mdattr", "key": "1", "params": {"s": "999"}}]
        )


def test_validate_changes_rejects_malformed_schedule():
    with pytest.raises(ValueError, match="96"):
        commands.validate_changes(
            [{"command_id": "scheduleex", "key": "planrec", "params": {"week0": "PP"}}]
        )


def test_validate_changes_rejects_duplicate_change_for_same_key():
    plan = [
        {"command_id": "mdattr", "key": "1", "params": {"enable": "1"}},
        {"command_id": "mdattr", "key": "1", "params": {"s": "50"}},
    ]

    with pytest.raises(ValueError, match="duplicate"):
        commands.validate_changes(plan)


def test_validate_changes_rejects_empty_plan():
    with pytest.raises(ValueError, match="non-empty"):
        commands.validate_changes([])


def test_format_change_lines_renders_group_key():
    lines = commands.format_change_lines(
        [{"command_id": "mdattr", "key": "1", "params": {"enable": "1", "s": "85"}}]
    )

    assert lines == ["- mdattr/area=1: enable=1, s=85"]


def test_command_reference_lists_every_registered_command():
    reference = commands.command_reference()

    for command_id in commands.WRITABLE_IDS:
        assert command_id in reference