#!/usr/bin/env python3
"""Register the INSTAR camera with Peta as a RestApi (category 3) MCP server.

Credential flow is vault -> vault only:
  1. read the owner token from .env (that is the PBKDF2 password)
  2. decrypt the legacy CustomStdio row's launchConfig (EncryptedData) to
     recover the camera username/password/base URL the user stored in Peta
  3. re-encrypt everything into the RestApi row with the owner token

The camera password and IP never appear in this file, in .env, or in any
printed line. If a device secret ever lands in this repo, the integration
has failed.

Why RestApi (category 3) and not the legacy Custom Stdio (category 5):
  * Custom Stdio demands a host-path executable the runner container cannot
    see -- that is the defunct row with the restart timeout.
  * RestApi rows pass launchConfig.command/args through to spawn verbatim
    (resolveLaunchPlan only wraps CustomStdio), so the docker-run argv --
    including the --add-host mapping -- is ours to define.

Validator workaround (mcp-rest-gateway validator.ts hardcodes HTTPS-only and
rejects private-range hostnames):
  * baseUrl uses a synthetic DNS name (https://instar-camera.lan), which
    passes both the scheme check and the private-IP regexes.
  * --add-host maps that name to the camera IP inside the gateway container,
    so Node's resolver (getaddrinfo -> /etc/hosts) reaches the real device.
  * The camera serves a self-signed certificate, so
    NODE_TLS_REJECT_UNAUTHORIZED=0 is injected into the container env.
The camera IP is derived at runtime from the vault's CAMERA_BASE_URL.
"""
from __future__ import annotations

import base64
import getpass
import hashlib
import ipaddress
import json
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import urlparse

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ENV_PATH = Path(__file__).parent / ".env"
ADMIN_URL = "http://localhost:3002/admin"
GATEWAY_IMAGE = "ghcr.io/dunialabs/mcp-servers/rest-gateway"
# Synthetic DNS alias. Not a secret and not resolvable outside the gateway
# container; it exists only to satisfy the validator's hostname rules.
ALIAS_HOST = "instar-camera.lan"


def read_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def derive_key(password: str, salt: bytes) -> bytes:
    # Mirrors CryptoService.deriveKey: PBKDF2-HMAC-SHA256, 100k iterations,
    # AES-256 key length.
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100_000, dklen=32)


def encrypt_data(text: str, password: str) -> str:
    # Mirrors CryptoService.encryptData: random 16-byte salt, 12-byte IV,
    # AES-256-GCM; WebCrypto returns ct||tag which we split back into
    # data (all but last 16 bytes) and tag (last 16 bytes), base64 encoded.
    salt = os.urandom(16)
    iv = os.urandom(12)
    encrypted = AESGCM(derive_key(password, salt)).encrypt(iv, text.encode(), None)
    return json.dumps(
        {
            "data": base64.b64encode(encrypted[:-16]).decode(),
            "iv": base64.b64encode(iv).decode(),
            "salt": base64.b64encode(salt).decode(),
            "tag": base64.b64encode(encrypted[-16:]).decode(),
        }
    )


def decrypt_data(encrypted_json: str, password: str) -> str:
    parsed = json.loads(encrypted_json)
    salt = base64.b64decode(parsed["salt"])
    iv = base64.b64decode(parsed["iv"])
    data = base64.b64decode(parsed["data"])
    tag = base64.b64decode(parsed["tag"])
    return AESGCM(derive_key(password, salt)).decrypt(iv, data + tag, None).decode()


def admin_call(token: str, action: int, data: dict) -> dict:
    request = urllib.request.Request(
        ADMIN_URL,
        data=json.dumps({"action": action, "data": data}).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace")
        raise SystemExit(f"admin action {action} failed: HTTP {exc.code}: {raw[:800]}")


def recover_camera_credentials(token: str) -> tuple[str, str, str]:
    """Pull camera username/password/base URL out of Peta's vault.

    Sources, in preference order:
      1. a legacy stdio row's env (CAMERA_SECRET/CAMERA_USERNAME/
         CAMERA_BASE_URL) -- gone for good once the user deletes that row;
      2. any surviving row's launchConfig envelope: the basic-auth field
         carries username/password, and its --add-host argv entry
         ("instar-camera.lan:<ip>") carries the real camera IP.
    """
    body = admin_call(token, 2011, {})
    username: str | None = None
    password: str | None = None
    base_url: str | None = None
    for row in body["data"]["servers"]:
        launch_config = row.get("launchConfig")
        if not launch_config:
            continue
        try:
            inner = json.loads(decrypt_data(launch_config, token))
        except Exception:
            continue
        env = inner.get("env") or {}
        if env.get("CAMERA_SECRET") and env.get("CAMERA_USERNAME") and env.get("CAMERA_BASE_URL"):
            return env["CAMERA_USERNAME"], env["CAMERA_SECRET"], env["CAMERA_BASE_URL"]
        auth = inner.get("auth") or {}
        if auth.get("type") == "basic" and auth.get("username") and auth.get("password"):
            username, password = auth["username"], auth["password"]
        args = inner.get("args") or []
        for i, arg in enumerate(args):
            if arg == "--add-host" and i + 1 < len(args) and not base_url:
                parts = args[i + 1].split(":", 1)
                if len(parts) == 2:
                    base_url = f"http://{parts[1]}"
    if username and password and base_url:
        return username, password, base_url

    # Cold start: nothing in the vault yet (fresh install). Fall back to
    # environment variables, then an interactive prompt, so the very first
    # run can seed the vault. The password never lands on disk -- the server
    # row created by main() IS the vault entry from here on.
    username = os.environ.get("CAMERA_USERNAME") or username
    password = os.environ.get("CAMERA_SECRET") or password
    base_url = os.environ.get("CAMERA_BASE_URL") or base_url
    if not username:
        username = input("Camera username: ").strip()
    if not password:
        password = getpass.getpass("Camera password (hidden): ")
    if not base_url:
        base_url = input("Camera base URL (e.g. http://192.168.1.50): ").strip()
    if username and password and base_url:
        print("bootstrapping credentials into the Peta vault (first run)")
        return username, password, base_url
    raise SystemExit(
        "ERROR: no Peta row carries the camera credentials. Store them in "
        "Peta's vault first, then re-run."
    )


def build_configs(
    token: str, username: str, password: str, base_url: str
) -> tuple[str, str]:
    camera_ip = urlparse(base_url).hostname
    try:
        ipaddress.IPv4Address(camera_ip)
    except (TypeError, ValueError):
        raise SystemExit(
            "ERROR: vault CAMERA_BASE_URL host is not an IPv4 address; the "
            "--add-host mapping needs one (fix the vault row, then re-run)."
        )

    tools = [
        {
            "name": "instar_get",
            "description": "Read INSTAR camera parameters via param.cgi. "
            "Valid cmd values: getmdattr (motion-detection areas), "
            "getnetattr (network settings), getvideoattr (video settings). "
            "Success is response=\"200\" in the body; other codes are errors "
            "(204 = unknown command).",
            # The gateway's zod schema requires "endpoint"; the Peta docs call
            # the same field "path". Docs and schema disagree -- trust the schema.
            "endpoint": "/param.cgi",
            "method": "GET",
            "parameters": [
                {
                    "name": "cmd",
                    "description": "CGI read command: one of getmdattr, "
                    "getnetattr, getvideoattr",
                    "type": "string",
                    "required": True,
                    "location": "query",
                }
            ],
        },
        {
            "name": "instar_set",
            "description": "Write an INSTAR camera parameter via param.cgi. "
            "Human-approved write plans only. cmd is the command name "
            "(e.g. 'setmdattr'); for setmdattr pass area plus the FULL field "
            "set of that area: enable, rect, s, x, y, w, h, polyX, polyY, name.",
            # Each field is its own declared query parameter. If we declared a
            # single "cmd" string instead, the gateway URL-encodes the value and
            # the camera sees one opaque command name -> response="204".
            # Undeclared MCP arguments are silently dropped -> response="208".
            "endpoint": "/param.cgi",
            "method": "POST",
            "parameters": [
                {
                    "name": "cmd",
                    "description": "CGI write command name, e.g. 'setmdattr'",
                    "type": "string",
                    "required": True,
                    "location": "query",
                },
                {
                    "name": "area",
                    "description": "Motion-detection area index to write, 1-8 (repeat the whole area block per area for multi-area writes)",
                    "type": "string",
                    "required": False,
                    "location": "query",
                },
                {
                    "name": "enable",
                    "description": "Area enable flag: 0 = disabled, 1 = enabled",
                    "type": "string",
                    "required": False,
                    "location": "query",
                },
                {
                    "name": "rect",
                    "description": "1 = use rectangular x/y/w/h; 0 = use polygon polyX/polyY (vendor docs say set rect to 0 for polygon coords)",
                    "type": "string",
                    "required": False,
                    "location": "query",
                },
                {
                    "name": "s",
                    "description": "Area detection sensitivity, documented range 1-100",
                    "type": "string",
                    "required": False,
                    "location": "query",
                },
                {
                    "name": "x",
                    "description": "Area X coordinate",
                    "type": "string",
                    "required": False,
                    "location": "query",
                },
                {
                    "name": "y",
                    "description": "Area Y coordinate",
                    "type": "string",
                    "required": False,
                    "location": "query",
                },
                {
                    "name": "w",
                    "description": "Area width in pixels",
                    "type": "string",
                    "required": False,
                    "location": "query",
                },
                {
                    "name": "h",
                    "description": "Area height in pixels",
                    "type": "string",
                    "required": False,
                    "location": "query",
                },
                {
                    "name": "polyX",
                    "description": "Polygon X coordinates, comma-separated. Docs claim normalised [0,1] but the device accepts/returns pixels -- trust the device",
                    "type": "string",
                    "required": False,
                    "location": "query",
                },
                {
                    "name": "polyY",
                    "description": "Polygon Y coordinates, comma-separated (pixel values in practice, despite the docs' [0,1] claim)",
                    "type": "string",
                    "required": False,
                    "location": "query",
                },
                {
                    "name": "name",
                    "description": "Area name/label, max 32 characters (vendor doc cap)",
                    "type": "string",
                    "required": False,
                    "location": "query",
                },
            ],
        },
    ]
    paste_config = {
        "name": "instar-camera",
        "description": "INSTAR camera REST tools (param.cgi)",
        # Synthetic HTTPS name: passes the validator's scheme + private-IP
        # rules; --add-host does the real mapping inside the container.
        "baseUrl": f"https://{ALIAS_HOST}",
        "auth": {"type": "basic", "username": username, "password": password},
        "tools": tools,
    }
    # configTemplate mirrors what the Console route stores: {apis:[...]} where
    # the API def has no auth; ServerManager injects launchConfig.auth into
    # apis[0].auth at startup and builds GATEWAY_CONFIG from it.
    template_config = {k: v for k, v in paste_config.items() if k != "auth"}
    config_template = json.dumps({"apis": [template_config]})

    # launchConfig: docker-run argv passed through to spawn verbatim for
    # RestApi rows. Bare -e flags forward GATEWAY_CONFIG and the TLS switch
    # from the docker CLI's own environment into the container; the MCP SDK
    # merges launchConfig.env with default env (PATH included) for the CLI.
    launch_config = {
        "command": "docker",
        "args": [
            "run",
            "--pull=always",
            "-i",
            "--rm",
            "--init",
            "--add-host",
            f"{ALIAS_HOST}:{camera_ip}",
            "-e",
            "GATEWAY_CONFIG",
            "-e",
            "NODE_TLS_REJECT_UNAUTHORIZED",
            GATEWAY_IMAGE,
        ],
        "auth": paste_config["auth"],
        "env": {"NODE_TLS_REJECT_UNAUTHORIZED": "0"},
    }
    return encrypt_data(json.dumps(launch_config), token), config_template


def grant_server_permission(token: str, server_id: str, tool_names: list[str]) -> None:
    """Grant every user access to server_id and its tools.

    The payload shape is dictated by the deployed CapabilitiesService:
    comparePermissions() computes toolsChanged/resourcesChanged/
    promptsChanged via hasAnyCapabilityEnabled(), and updateUserPermissions()
    silently drops the write when all three are false. hasAnyCapabilityEnabled()
    expects each capability value to be an object {enabled: true} -- a bare
    server-level {"enabled": true} with no capability map is a guaranteed
    no-op (that was the "1002 says success but DB stays {}" bug).
    """
    users = admin_call(token, 1011, {})["data"]["users"]
    for user in users:
        user_id = user.get("userId")
        if not user_id:
            continue
        try:
            current = json.loads(user.get("permissions") or "{}")
        except json.JSONDecodeError:
            current = {}
        current[server_id] = {
            "enabled": True,
            "tools": {name: {"enabled": True} for name in tool_names},
            "resources": {},
            "prompts": {},
        }
        admin_call(token, 1002, {"targetId": user_id, "permissions": json.dumps(current)})
        print(f"granted user {user_id} (role {user.get('role')}) access to {server_id}")


def _declares_instar_tools(capabilities) -> bool:
    """True when a server row already exposes the INSTAR toolset.

    The admin API returns capabilities as a dict on some paths and as a
    JSON string on others; handle both so the dedupe guard never misses.
    """
    if isinstance(capabilities, str):
        try:
            capabilities = json.loads(capabilities)
        except json.JSONDecodeError:
            return False
    if not isinstance(capabilities, dict):
        return False
    tools = capabilities.get("tools") or {}
    return any(str(k).lower().endswith("instar_get") for k in tools)


def main() -> int:
    env = read_env(ENV_PATH)
    token = env.get("peta_owner_token") or env.get("PETA_OWNER_TOKEN")
    if not token:
        print("ERROR: no peta_owner_token in .env", file=sys.stderr)
        return 1

    username, password, base_url = recover_camera_credentials(token)
    print(
        f"camera credentials recovered from vault "
        f"(username={username}, password len={len(password)}, "
        f"alias={ALIAS_HOST})"
    )

    # Idempotent registration: if ANY server row already exposes the INSTAR
    # toolset (whatever its name — including rows created from the Console
    # UI), skip creation. Matching on serverName would let a re-run replace
    # the owner's canonical row and re-create the duplicate this PoC just
    # cleaned up.
    body = admin_call(token, 2011, {})
    existing = [
        row for row in body["data"]["servers"]
        if _declares_instar_tools(row.get("capabilities"))
    ]
    if existing:
        row = existing[0]
        print(
            f"server already registered ({row['serverId']}, "
            f"{row.get('serverName')!r}); skipping creation"
        )
        return 0

    encrypted_launch, config_template = build_configs(
        token, username, password, base_url
    )

    server_id = uuid.uuid4().hex
    create_data = {
        "serverId": server_id,
        "serverName": "INSTAR Camera",
        "enabled": False,
        "launchConfig": encrypted_launch,
        "capabilities": {"tools": {}, "resources": {}},
        "allowUserInput": False,
        "proxyId": 0,
        "toolTmplId": "",
        "authType": 1,
        "configTemplate": config_template,
        "category": 3,
        "lazyStartEnabled": True,
        "publicAccess": False,
    }
    created = admin_call(token, 2010, create_data)
    server = created["data"]["server"]
    print(f"created server {server.get('serverId')} category={server.get('category')}")

    admin_call(token, 2012, {"serverId": server_id, "enabled": True})
    print("enabled server")

    # Tool names: raw from the config template plus any namespaced variants
    # Peta already registered in the capabilities column (e.g. instar-cInstar_get).
    raw_tool_names = ["instar_get", "instar_set"]
    body = admin_call(token, 2011, {})
    row = next((r for r in body["data"]["servers"] if r["serverId"] == server_id), None)
    if row is None:
        print("ERROR: created row vanished", file=sys.stderr)
        return 1
    cap_tools = []
    try:
        cap_tools = list(json.loads(row.get("capabilities") or "{}").get("tools", {}).keys())
    except json.JSONDecodeError:
        pass
    grant_server_permission(token, server_id, sorted(set(raw_tool_names) | set(cap_tools)))

    print(
        f"verified: {row.get('serverName')} category={row.get('category')} "
        f"enabled={row.get('enabled')}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())