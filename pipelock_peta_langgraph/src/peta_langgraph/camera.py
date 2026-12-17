"""Camera HTTP layer: read the device, and write / verify an approved plan.

Behaviour-identical port of ``instar-wiki-agent/src/instar_wiki_agent/camera.py``
with one deliberate difference: device settings come from environment variables
(``CAMERA_BASE_URL`` / ``CAMERA_USERNAME`` / ``CAMERA_SECRET``), so no credential
lives on disk here. In the live design Peta injects the vault secrets into the
gateway container, not into this process; the env path is what the test suite
exercises against the mock camera.

Two entry points cover everything (per the "one function per direction" rule):

* ``read_command(device, command_id)``  - the ONLY way to read the camera.
* ``execute_plan(device, changes)``      - the ONLY way to write the camera.

The LLM never constructs a device URL and never reaches ``execute_plan``
directly; only the approved actor node in the graph calls it.

GET responses use one of three line shapes, all handled here:

    key="value";                 flat                 (getodattr)
    key[N]="value";              indexed by int       (getmdattr, getcoverattr)
    key['label']="value";        indexed by string    (setscheduleex, setsdaction)
"""

from __future__ import annotations

import base64
import os
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from . import commands as C

# All device traffic uses this fixed CGI path. The parameter name/value come
# from the static registry - never from the model.
CGI_PATH = "/param.cgi"

NO_CAMERA_MESSAGE = (
    "No camera configured: set CAMERA_BASE_URL, CAMERA_USERNAME and "
    "CAMERA_SECRET in the environment (Peta injects them from the vault)."
)

# --- response line shapes -------------------------------------------------
# Response shapes: ``key="value"`` (flat), ``key[N]="value"`` (int-indexed
# group), ``key['label']="value"`` (string-indexed group). Field names may
# contain digits (scheduleex uses week0..week6), so the name class is
# [A-Za-z_][A-Za-z0-9_]* everywhere — the upstream regex dropped digits and
# silently mis-parsed week0-style fields.
_FLAT_RE = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*)="([^"]*)";', re.M)
_IDX_INT_RE = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]="([^"]*)";', re.M)
_IDX_STR_RE = re.compile(r"""^([A-Za-z_][A-Za-z0-9_]*)\['([^']*)'\]="([^"]*)";""", re.M)
_RESPONSE_STATUS_RE = re.compile(r'^response="([^"]*)";', re.M)


def response_status(body: str) -> str | None:
    """The device's own status code carried in a response body, or None.

    The camera signals refusals with HTTP 200 and a non-200 code in the body
    (``response="301"`` etc.), and the gateway relays that same line through
    its tool output - this is the single place both seams read it.
    """
    match = _RESPONSE_STATUS_RE.search(body)
    return match.group(1) if match else None


# ---------------------------------------------------------------------------
# Device settings (injected by Peta, never stored in this repo)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeviceSettings:
    """Connection details for one INSTAR device, sourced from the environment."""

    base_url: str = ""
    username: str = ""
    password: str = ""
    timeout: float = 10.0

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.username and self.password)


def device_settings_from_env() -> DeviceSettings:
    """Build ``DeviceSettings`` from the injected CAMERA_* environment.

    Raises ``ValueError`` on a malformed base URL; embedded credentials are
    rejected outright - they belong in the separate username/secret variables,
    not in the URL.
    """
    base_url = os.environ.get("CAMERA_BASE_URL", "").strip().rstrip("/")
    username = os.environ.get("CAMERA_USERNAME", "").strip()
    password = os.environ.get("CAMERA_SECRET", "")

    if base_url:
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(
                "CAMERA_BASE_URL must be an http(s) URL like http://<camera-host>"
            )
        if parsed.username or parsed.password:
            raise ValueError(
                "CAMERA_BASE_URL must not embed credentials; "
                "use CAMERA_USERNAME / CAMERA_SECRET instead"
            )

    return DeviceSettings(base_url=base_url, username=username, password=password)


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------


def parse_flat(body: str) -> dict[str, str]:
    """Parse ``key="value";`` lines (the flat command shape)."""
    return {field: value for field, value in _FLAT_RE.findall(body)}


def parse_group(body: str) -> dict[str, dict[str, str]]:
    """Parse indexed lines into ``{key: {field: value}}``.

    Handles both integer indices (``enable[1]="0";``) and string section
    labels (``week0['planrec']="PP.."``;``). Keys are returned as strings.
    """
    groups: dict[str, dict[str, str]] = {}
    for field, index, value in _IDX_INT_RE.findall(body):
        groups.setdefault(index, {})[field] = value
    for field, label, value in _IDX_STR_RE.findall(body):
        groups.setdefault(label, {})[field] = value
    return groups


def current_state(device: DeviceSettings, command_id: str) -> dict[str, Any]:
    """Read the current state of one command, normalized by its scope.

    flat  -> ``{"fields": {name: value}}``
    group -> ``{"key_field": ..., "groups": {key: {name: value}}}``
    """
    command = C.COMMANDS_BY_ID[command_id]
    body = read_command(device, command_id)
    if command.scope == "group":
        return {"key_field": command.key_field, "groups": parse_group(body)}
    return {"fields": {k: v for k, v in parse_flat(body).items() if k not in {"cmd", "response"}}}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _device_request(device: DeviceSettings, path: str, params: dict[str, str]) -> str:
    """GET a fixed CGI path on the camera with basic auth.

    Raises ``RuntimeError`` on an unconfigured camera, on empty or non-200
    responses - the camera answers unauthenticated requests with an empty 200
    body, which must be treated as a failure instead of fed to callers as
    empty state. The body is also checked for a ``response="…"`` status line:
    the camera signals refusals with HTTP 200 and a non-200 code in the body
    (verified live - a write it rejects answers ``response="301"``), which
    must surface as an error instead of ``applied: True``.
    """
    if not device.configured:
        raise RuntimeError(NO_CAMERA_MESSAGE)
    if not path.startswith("/") or path.startswith("//"):
        raise ValueError(f"Invalid CGI path: {path!r}")

    url = device.base_url + path
    if params:
        url += "?" + urllib.parse.urlencode(params)

    headers = {"User-Agent": "INSTAR-Config-Agent/1.0"}
    if device.username and device.password:
        token = base64.b64encode(
            f"{device.username}:{device.password}".encode("utf-8")
        ).decode("ascii")
        headers["Authorization"] = f"Basic {token}"

    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=device.timeout) as response:
        # urlopen raises HTTPError for 4xx/5xx, so this check only fires for
        # exotic 2xx codes; the real non-200 error path is the exception above.
        if response.status != 200:
            raise RuntimeError(f"Device returned HTTP {response.status}")
        body = response.read().decode("utf-8", errors="replace")

    if not body.strip():
        raise RuntimeError(
            "Device returned an empty response (check URL and credentials)"
        )
    # Trust the body's own status line, not just the HTTP one: a refused
    # write arrives as HTTP 200 with ``response="…"`` != 200 and the value
    # left unchanged. (``cmd`` must lead the query or the camera refuses -
    # Python builds params in the right order by construction.)
    status = response_status(body)
    if status is not None and status != "200":
        raise RuntimeError(f"Device rejected the request (response='{status}')")
    return body


# ---------------------------------------------------------------------------
# The single GET entry point
# ---------------------------------------------------------------------------


def read_command(device: DeviceSettings, command_id: str) -> str:
    """Read one command's current state from the camera.

    This is the ONLY function that performs a device read. ``command_id`` must
    be a registered command id (e.g. "mdattr", "odattr"); the get CGI
    (``get<id>``) is resolved from the registry.
    """
    command = C.COMMANDS_BY_ID.get(command_id)
    if command is None:
        raise ValueError(
            f"Unknown command {command_id!r}. "
            f"Known: {', '.join(C.COMMANDS_BY_ID)}"
        )
    return _device_request(device, CGI_PATH, {"cmd": command.get_cgi})


# ---------------------------------------------------------------------------
# The single SET entry point: execute the approved plan
# ---------------------------------------------------------------------------


def _build_write(
    command: C.CameraCommand,
    key: str | None,
    current_fields: dict[str, str],
    overrides: dict[str, str],
) -> dict[str, str]:
    """Build the full-field write params for one change.

    INSTAR set commands expect a coherent field set, so we carry through every
    registered field present in the current read, then apply the approved
    overrides on top. Fields outside the registry are never sent.
    """
    params: dict[str, str] = {"cmd": command.set_cgi}
    if command.scope == "group":
        if command.key_field is None or key is None:  # pragma: no cover - validated upstream
            raise ValueError(f"{command.id}: group command is missing its key")
        params[command.key_field] = key
    for field in command.fields:
        if field.name in current_fields:
            params[field.name] = current_fields[field.name]
    params.update(overrides)
    return params


def _failure(error: str, *, partial: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = {"ok": False, "error": error}
    if partial:
        result["warning"] = "Some writes may have already landed; inspect the camera."
    return result


def execute_plan(device: DeviceSettings, changes: Any) -> dict[str, Any]:
    """Execute a validated plan against the camera: write each change, then
    read the settings back to verify. Returns a JSON-serialisable result.

    ``changes`` is a raw plan (re-validated here as a defence in depth). This
    is the ONLY function that writes to the device. Nothing is written until a
    specific change has been read + built successfully, and a malformed change
    aborts the whole plan before any further write.
    """
    try:
        validated = C.validate_changes(changes)
    except ValueError as exc:
        return _failure(f"Plan validation failed: {exc}")

    results: list[dict[str, Any]] = []
    writes: list[tuple[C.CameraCommand, str | None, dict[str, str], dict[str, str]]] = []

    # Phase 1: read + build every write up front so a bad later change is
    # discovered before ANY write is sent.
    for change in validated:
        command = C.COMMANDS_BY_ID[change["command_id"]]
        try:
            body = read_command(device, change["command_id"])
        except Exception as exc:  # noqa: BLE001 - surface as a clean failure
            return _failure(
                f"Could not read current state of {command.id}: {exc}. Nothing was written."
            )

        if command.scope == "group":
            groups = parse_group(body)
            current = groups.get(change["key"], {})
            if not current:
                return _failure(
                    f"{command.id}: no current state found for "
                    f"{command.key_field}={change['key']!r}. Nothing was written."
                )
        else:
            current = parse_flat(body)

        try:
            write_params = _build_write(
                command, change["key"], current, change["params"]
            )
        except ValueError as exc:
            return _failure(str(exc))

        writes.append((command, change["key"], write_params, change["params"]))

    # Phase 2: send the writes.
    for command, key, write_params, _overrides in writes:
        label = command.id + (f"/{key}" if key is not None else "")
        try:
            _device_request(device, CGI_PATH, write_params)
            results.append({"command": label, "applied": True})
        except Exception as exc:  # noqa: BLE001
            results.append({"command": label, "applied": False, "error": str(exc)})
            return {
                "ok": False,
                "results": results,
                "warning": "Stopped on the first failed write; earlier writes may have landed.",
            }

    # Phase 3: read back and verify the overwritten fields.
    verification: dict[str, Any] = {}
    for command, key, _write_params, overrides in writes:
        label = command.id + (f"/{key}" if key is not None else "")
        try:
            after_body = read_command(device, command.id)
            if command.scope == "group":
                after = parse_group(after_body).get(key, {})
            else:
                after = parse_flat(after_body)
            matches = all(after.get(field) == value for field, value in overrides.items())
            verification[label] = {"verified": matches, "expected": overrides, "got": {f: after.get(f) for f in overrides}}
        except Exception as exc:  # noqa: BLE001
            verification[label] = {"verified": False, "error": f"unable to read back: {exc}"}

    all_verified = all(item.get("verified") for item in verification.values())
    result: dict[str, Any] = {
        "ok": all_verified,
        "results": results,
        "verification": verification,
    }
    if not all_verified:
        result["warning"] = (
            "The camera read back different values than proposed. "
            "Inspect the camera before retrying."
        )
    else:
        result["executed_at"] = time.time()
    return result


__all__ = [
    "CGI_PATH",
    "DeviceSettings",
    "NO_CAMERA_MESSAGE",
    "current_state",
    "device_settings_from_env",
    "execute_plan",
    "parse_flat",
    "parse_group",
    "read_command",
    "response_status",
]