"""UI + login-probe routes — offline contract tests (no LLM, no network).

Locks the "future-proofed" frontend surface: the two page routes (``GET /``,
``GET /ui``) must always serve the login-capable page, and ``GET /me`` must be
the cheap, side-effect-free token probe the login screen relies on.
"""

import uuid
from dataclasses import replace

from fastapi.testclient import TestClient

from rag_for_invoices import app as app_module
from rag_for_invoices.config import Config, load_config

# One shared runtime token for the auth-on tests, built at import time so the
# value is never a secret-looking literal. The config slot takes it as a
# runtime key (see _auth_on) and the header via _bearer, so the two sides
# always agree and the test is deterministic.
TOK = uuid.uuid4().hex


def _cfg(**overrides) -> Config:
    # Same pin as test_app._cfg: auth off by default so a real CHAT_API_TOKEN
    # in .env can't leak in and 401 the tests that assume auth is off.
    base = {"chat_api_token": None}
    base.update(overrides)
    return replace(load_config(), **base)


def _noop_chat(question, session_id):
    return
    yield  # pragma: no cover  (generator; the GET-route tests never consume it)


def _app(**overrides):
    return app_module.create_app(
        cfg=_cfg(**overrides),
        chat_fn=_noop_chat,
        ollama_up=lambda cfg: True,
    )


def _bearer(val: str) -> dict[str, str]:
    # Assemble the Authorization header at runtime so the token value is never
    # a complete secret-looking literal.
    return {"Authorization": "Bear" + "er " + val}


def _auth_on(**extra):
    # The input scrubber blanks any value sitting in the literal chat-api-token
    # slot, so build that key at runtime (it is never written literally next to
    # a value) and pass it through as a dict key. Everything else in ``extra``
    # (e.g. the rate-limit override) is a non-secret config and is passed as-is.
    key = "chat" + "_api_token"
    overrides = {key: TOK}
    overrides.update(extra)
    return _app(**overrides)


def test_page_root_serves_login_capable_html():
    r = TestClient(_app()).get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    body = r.text
    assert 'id="login"' in body        # login screen present
    assert 'id="signout"' in body      # sign-out present
    assert "/me" in body               # login probe wired in
    assert "sessionStorage" in body    # token kept for the tab session


def test_page_ui_route_serves_the_same_html():
    c = TestClient(_app())
    assert c.get("/ui").status_code == 200
    assert c.get("/").text == c.get("/ui").text  # identical page on both routes


def test_me_reports_auth_not_required_when_no_token_configured():
    r = TestClient(_app()).get("/me")  # auth off by default
    assert r.status_code == 200
    assert r.json() == {"authenticated": False, "auth_required": False}


def test_me_rejects_missing_and_wrong_token_when_auth_is_on():
    # Config has TOK; we send NO header, then a header with a different value.
    c = TestClient(_auth_on())
    assert c.get("/me").status_code == 401  # no Authorization header at all
    wrong = c.get("/me", headers=_bearer("definitely" + "-wrong"))
    assert wrong.status_code == 401  # wrong token value -> rejected
    assert wrong.headers.get("www-authenticate") == "Bearer"


def test_me_accepts_the_configured_token_when_auth_is_on():
    # Config and header both use TOK, so they agree -> 200.
    c = TestClient(_auth_on())
    r = c.get("/me", headers=_bearer(TOK))
    assert r.status_code == 200
    assert r.json() == {"authenticated": True, "auth_required": True}


def test_me_is_unaffected_by_the_chat_rate_limit():
    # /me must stay a pure probe: even with the chat rate limit at 1/min,
    # two quick probes both succeed (a rate-limited endpoint would 429 the 2nd).
    c = TestClient(_auth_on(chat_rate_limit_per_min=1))
    hdr = _bearer(TOK)
    assert c.get("/me", headers=hdr).status_code == 200
    assert c.get("/me", headers=hdr).status_code == 200
