"""Rule engine tests: pure predicates over event lists, no store, no clock."""

from netops_agent.rules import evaluate, evaluate_ip, group_events_by_ip

NOW = 1766030400.0


def _events(ip, count, *, status=200, path="/", start=NOW - 30):
    return [
        {
            "ts": start + i * 0.5,
            "ip": ip,
            "method": "GET",
            "path": path,
            "status": status,
            "user_agent": "scanner/1.0",
        }
        for i in range(count)
    ]


# --- rate_burst -------------------------------------------------------------


def test_rate_burst_fires_at_threshold():
    events = _events("1.2.3.4", 30)
    alerts = evaluate_ip("1.2.3.4", events, NOW)
    assert any(a.rule == "rate_burst" for a in alerts)


def test_rate_burst_silent_below_threshold():
    events = _events("1.2.3.4", 29)
    alerts = evaluate_ip("1.2.3.4", events, NOW)
    assert not any(a.rule == "rate_burst" for a in alerts)


def test_rate_burst_ignores_old_events():
    events = _events("1.2.3.4", 40, start=NOW - 3600)
    alerts = evaluate_ip("1.2.3.4", events, NOW)
    assert not any(a.rule == "rate_burst" for a in alerts)


# --- path_scan ----------------------------------------------------------------


def test_path_scan_fires_on_distinct_paths():
    events = [
        {**e, "path": f"/probe{i}", "status": 404}
        for i, e in enumerate(_events("5.6.7.8", 16))
    ]
    alerts = evaluate_ip("5.6.7.8", events, NOW)
    scan = [a for a in alerts if a.rule == "path_scan"]
    assert len(scan) == 1
    assert scan[0].metric["distinct_paths"] == 16
    assert scan[0].severity == "high"


def test_path_scan_silent_on_repeated_path():
    events = _events("5.6.7.8", 30, path="/index.html")
    alerts = evaluate_ip("5.6.7.8", events, NOW)
    assert not any(a.rule == "path_scan" for a in alerts)


# --- error_burst ---------------------------------------------------------------


def test_error_burst_fires_on_4xx_cluster():
    events = _events("9.9.9.9", 25, status=404)
    alerts = evaluate_ip("9.9.9.9", events, NOW)
    assert any(a.rule == "error_burst" for a in alerts)


def test_error_burst_silent_on_success():
    events = _events("9.9.9.9", 25, status=200)
    alerts = evaluate_ip("9.9.9.9", events, NOW)
    assert not any(a.rule == "error_burst" for a in alerts)


# --- auth_probe -----------------------------------------------------------------


def test_auth_probe_fires_on_sensitive_hits():
    paths = ["/login", "/admin", "/wp-login.php", "/.env", "/phpmyadmin"]
    events = [
        {**e, "path": p, "status": 404} for p, e in zip(paths, _events("4.4.4.4", 5))
    ]
    alerts = evaluate_ip("4.4.4.4", events, NOW)
    probe = [a for a in alerts if a.rule == "auth_probe"]
    assert len(probe) == 1
    assert "/.env" in probe[0].detail


def test_auth_probe_silent_on_normal_paths():
    events = _events("4.4.4.4", 8, path="/index.html")
    alerts = evaluate_ip("4.4.4.4", events, NOW)
    assert not any(a.rule == "auth_probe" for a in alerts)


# --- purity / grouping -------------------------------------------------------------


def test_evaluate_is_pure_and_deterministic():
    events_by_ip = {"1.1.1.1": _events("1.1.1.1", 30)}
    first = evaluate(events_by_ip, NOW)
    second = evaluate(events_by_ip, NOW)
    assert [(a.rule, a.ip, a.detail) for a in first] == [
        (a.rule, a.ip, a.detail) for a in second
    ]


def test_evaluate_isolates_ips():
    events_by_ip = {
        "1.1.1.1": _events("1.1.1.1", 30),
        "2.2.2.2": _events("2.2.2.2", 5),
    }
    alerts = evaluate(events_by_ip, NOW)
    assert all(a.ip == "1.1.1.1" for a in alerts)


def test_group_events_by_ip_sorts_ascending():
    rows = [
        {"ts": 3.0, "ip": "a"},
        {"ts": 1.0, "ip": "a"},
        {"ts": 2.0, "ip": "b"},
    ]
    grouped = group_events_by_ip(rows)
    assert [e["ts"] for e in grouped["a"]] == [1.0, 3.0]
    assert [e["ts"] for e in grouped["b"]] == [2.0]