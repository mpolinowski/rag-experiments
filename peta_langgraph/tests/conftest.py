"""Shared fixtures: an in-process fake INSTAR camera + injected env."""

from __future__ import annotations

import base64
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from peta_langgraph import commands as C


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass  # keep test output clean

    def do_GET(self) -> None:
        mock: MockCamera = getattr(self.server, "mock")
        if self.headers.get("Authorization", "") != mock.basic_auth():
            # The real device answers unauthenticated requests with an empty 200.
            self._respond(b"")
            return
        params = {
            key: values[0]
            for key, values in urllib.parse.parse_qs(
                urllib.parse.urlsplit(self.path).query
            ).items()
        }
        self._respond(mock.handle_params(params).encode("utf-8"))

    def _respond(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class MockCamera:
    """Threaded HTTP fake for the INSTAR /param.cgi contract.

    Mirrors the device's two quirks: unauthenticated reads get an empty 200,
    and refused writes answer HTTP 200 with a ``response="301"`` body line.
    Seed ``store`` (flat) / ``store_groups`` (group) before reading.
    """

    def __init__(self, username: str = "admin", password: str = "test-secret"):
        self.username = username
        self.password = password
        self.store: dict[str, dict[str, str]] = {}
        self.store_groups: dict[str, dict[str, dict[str, str]]] = {}
        self.refuse_ids: set[str] = set()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        setattr(self._server, "mock", self)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def basic_auth(self) -> str:
        token = base64.b64encode(
            f"{self.username}:{self.password}".encode("utf-8")
        ).decode("ascii")
        return f"Basic {token}"

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> "MockCamera":
        self._thread.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def seed(self, command_id: str, key: str | None = None, **fields: str) -> None:
        command = C.COMMANDS_BY_ID[command_id]
        if command.scope == "group":
            assert key is not None, f"{command_id} is group-scoped"
            self.store_groups.setdefault(command_id, {}).setdefault(key, {}).update(fields)
        else:
            assert key is None, f"{command_id} is flat-scoped"
            self.store.setdefault(command_id, {}).update(fields)

    def handle_params(self, params: dict[str, str]) -> str:
        cmd = params.get("cmd", "")
        if cmd.startswith("get"):
            return self._render_get(cmd[3:])
        if cmd.startswith("set"):
            return self._render_set(cmd[3:], params)
        return ""

    def _render_get(self, command_id: str) -> str:
        command = C.COMMANDS_BY_ID.get(command_id)
        if command is None:
            return ""
        if command.scope == "flat":
            return "".join(
                f'{field}="{value}";\n'
                for field, value in self.store.get(command_id, {}).items()
            )
        lines: list[str] = []
        for key, fields in self.store_groups.get(command_id, {}).items():
            for field, value in fields.items():
                if key.isdigit():
                    lines.append(f'{field}[{key}]="{value}";\n')
                else:
                    lines.append(f"""{field}['{key}']="{value}";\n""")
        return "".join(lines)

    def _render_set(self, command_id: str, params: dict[str, str]) -> str:
        if command_id in self.refuse_ids:
            return 'response="301";\n'
        command = C.COMMANDS_BY_ID.get(command_id)
        if command is None:
            return ""
        fields = {k: v for k, v in params.items() if k != "cmd"}
        if command.scope == "group":
            key = fields.pop(command.key_field or "", "")
            self.store_groups.setdefault(command_id, {}).setdefault(key, {}).update(fields)
        else:
            self.store.setdefault(command_id, {}).update(fields)
        return 'response="200";\n'


@pytest.fixture
def mock_camera():
    with MockCamera() as camera:
        yield camera


@pytest.fixture
def camera_env(mock_camera, monkeypatch):
    """Point CAMERA_* environment variables at the fake camera.

    Credentials come from the mock instance itself, so client and server can
    never disagree about what the password is.
    """
    monkeypatch.setenv("CAMERA_BASE_URL", mock_camera.base_url)
    monkeypatch.setenv("CAMERA_USERNAME", mock_camera.username)
    monkeypatch.setenv("CAMERA_SECRET", mock_camera.password)