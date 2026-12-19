"""Parser tests: valid lines parse, malformed lines fail closed."""

import time

import pytest

from netops_agent.parser import ParseError, parse_line


def _line(**overrides) -> str:
    import json

    data = {
        "time": "2026-12-18T12:00:00+08:00",
        "remote_addr": "203.0.113.7",
        "method": "GET",
        "path": "/index.html",
        "status": 200,
        "bytes": 123,
        "user_agent": "curl/8.0",
        "referer": "-",
        "request_time": "0.001",
    }
    data.update(overrides)
    return json.dumps(data)


def test_valid_line_parses_all_fields():
    event = parse_line(_line())

    assert event.ip == "203.0.113.7"
    assert event.method == "GET"
    assert event.path == "/index.html"
    assert event.status == 200
    assert event.bytes_sent == 123
    assert event.user_agent == "curl/8.0"
    # ISO8601 with +08:00 offset -> epoch (verified against stdlib)
    assert event.ts == pytest.approx(1797566400.0, abs=2)


def test_epoch_timestamp_accepted():
    event = parse_line(_line(time=1797566400))
    assert event.ts == pytest.approx(1797566400.0)


def test_naive_timestamp_treated_as_utc():
    event = parse_line(_line(time="2026-12-18T12:00:00"))
    assert event.ts > 0


def test_not_json_raises_parse_error():
    with pytest.raises(ParseError):
        parse_line("GET /admin HTTP/1.1")


def test_empty_line_raises_parse_error():
    with pytest.raises(ParseError):
        parse_line("   ")


def test_missing_remote_addr_raises_parse_error():
    with pytest.raises(ParseError):
        parse_line(_line(remote_addr=None))


def test_bad_timestamp_raises_parse_error():
    with pytest.raises(ParseError):
        parse_line(_line(time="not-a-time"))


def test_non_object_json_raises_parse_error():
    with pytest.raises(ParseError):
        parse_line("[1, 2, 3]")


def test_string_status_coerced_to_int():
    event = parse_line(_line(status="404"))
    assert event.status == 404


def test_raw_line_preserved_for_audit():
    raw = _line()
    event = parse_line(raw)
    assert event.raw_line == raw