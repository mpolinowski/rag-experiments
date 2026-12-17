# EVIDENCE — durable proof log

Every claim in this PoC must be reproducible from a command recorded here.
Timestamps HKT (UTC+8), dates 2026-12-15 unless noted.

## 1. Falsifiable secret-hygiene grep — PASS

    grep -riE "192\.168\.2\.2[0-9]{2}|INSTAR_DEVICE" src/ .env .env.example
    # exit=1, no matches

The camera IP and device credential exist nowhere on disk. The agent reaches the
camera only through Peta (`http://localhost:3002/mcp`, Bearer access token); the
device password lives only inside the Peta vault and is injected into the spawned
rest-gateway container at launch.

## 2. Real camera write through Peta — PASS

Harness: a throwaway probe script kept outside the repo (scratch-only, not
retained — the repo carries no ad-hoc probes). The table below is the observed
record of three live legs against the real camera:

| leg | request | body response | observed |
|---|---|---|---|
| baseline | `getmdattr` | `200` | `enable[1]="1"; s[1]="72"; w[1]="960"; h[1]="1080"` (read-back) |
| toggle | `setmdattr area=1 enable=0 …` | `response="200"` | read-back shows `enable[1]="0"` |
| restore | `setmdattr area=1 enable=1 …` | `response="200"` | read-back shows `enable[1]="1"` |

Camera left in baseline state. Only sanctioned write form: motion-detection-area
toggle with read-before / write / read-after / restore.

## 3. Write-shape root cause (the 208 → 204 → 200 saga)

| shape sent | body response | why |
|---|---|---|
| flat args, no `area` param | `208` MISSING_PARAM | undeclared MCP arguments are silently dropped by the gateway schema |
| array-indexed args (`enable[1]`) | `208` MISSING_PARAM | same: schema expects flat per-field keys |
| one `&`-joined `cmd` string | `204` UNKNOWN_COMMAND | gateway URL-encodes the whole string into one opaque value |
| **per-field declared query parameters** | **`200`** | one declared query parameter per field; `area=N` repeated per area for multi-area writes |

Fix lives in `register_camera_server.py` (`instar_set` schema).

## 4. Console UI visibility — owner-only external API

Probed 2026-12-15 against `http://localhost:3100/api/external/*`:

- owner token (`peta_owner_token`, console role 1): `user-capabilities` returns
  `INSTAR Camera` (category 3, `enabled: true`, `status: 4`) with both tools
  `instar-cInstar_get` / `instar-cInstar_set` enabled.
- API token (`peta_api_token`, role 3): every external-API endpoint returns
  `E2003 Permission denied: only owner can access external API`, for any userid.

Conclusion: the Console UI's data pages are gated to the owner role. A session
logged in with the API token renders empty — that is the "can't see the tools"
symptom. Log in with the owner token to see (and screenshot) the registration.

## 5. Peta core facts (probed live)

- Server row: `5e070772ea354020b59c46e98dd6cfcd`, name `INSTAR Camera`,
  category 3 (RestApi), enabled. Admin API JSON keys are camelCase
  (`serverName`, `serverId`); Postgres columns are snake_case (`user_id` core,
  `userid` console).
- Users: `3493e648…` (role 1, owner) and `7ff2f194…` (role 3). Both hold
  permissions rows: per-server `{ "<tool>": { "enabled": true } }` maps — a bare
  server-level `{"enabled": true}` is a silent no-op (deployed
  `CapabilitiesService.js` discards writes whose capability flags compare equal).
- Crypto: PBKDF2-SHA256 100k iters, 16-byte salt → AES-256-GCM, 12-byte IV.
- Admin actions: 2010 create, 2011 list, 2012 update/enable, 2013 delete;
  `/user` action 1001 = user's available capabilities (Console UI source).

## 6. INSTAR application-level response codes

These are body codes (`response="<code>"`), not HTTP statuses. HTTP 200 ≠ success.

| code | name | class | what to do |
|---|---|---|---|
| 200 | SUCCESS | ok | done |
| 201 | UNKNOWN_PARAM | caller bug | fix request; never retry |
| 202 | INVALID_VALUE | caller bug | fix request values |
| 203 | NOT_IMPLEMENTED | capability limit | feature absent on this firmware |
| 204 | UNKNOWN_COMMAND | caller bug | fix command name |
| 205 | READ_CONFIG_ERROR | device | read path failed; retry with backoff |
| 206 | WRITE_CONFIG_ERROR | device | write path failed; retry with backoff |
| 207 | UNKNOWN | device | device-side; log and surface |
| 208 | MISSING_PARAM | caller bug | fix request; never retry |
| 209 | OS_ERROR | device | device-side |
| 210 | LOGIC_ERROR | device | device-side |
| 211 | NO_PERMISSION | credential | vault credential / allow-list issue |
| 212 | INVALID_ACTION | caller bug | fix request |
| 213 | BUSY | retryable | backoff and retry |
| 214 | INTERNAL_ERROR | device | device-side |
| 215 | DISABLED | retryable | feature off; backoff then retry |
| 216 | NOT_AVAIL | capability limit | feature absent |
| 217 | NOT_HARDWARE_SUPPORTED | capability limit | hardware limit |
| 218 | IP_BLOCKED | credential | IP allow-list; check vault/network |
| 219 | INSUFFICIENT_RIGHTS | credential | vault credential lacks rights |
| 301 | SYNTAX_ERROR | caller bug | fix request syntax |
| 302 | UPLOAD_FAILED | device | upload path failed |
| 303 | UD_SOCKET_ERROR | device | daemon socket failed |

Caller-bug codes (201/204/208/212/301) mean the request is wrong — retrying the
same shape reproduces the failure forever. That was the 208/204 saga: three
request shapes, three caller bugs, one fix (per-field declared parameters).

## 7. UI-created duplicate row repaired (2026-12-15)

The user added the server a second time from the Console UI
(`instar-camera`, server_id `5fb4c4da…`, proxy_id 1) while the registration
script's row (`INSTAR Camera`, `5e070772…`, proxy_id 0) already existed.
The UI row failed agent-side reads with `ENOTFOUND instar-camera.lan`, then
`HTTP 401` after the first fix. Two independent causes, both confirmed live:

| cause | symptom | fix |
|---|---|---|
| UI row's `launch_config` argv lacked `--add-host instar-camera.lan:192.168.2.x` and the TLS-tolerance env | `ENOTFOUND` at gateway startup | rewrote the row's launch config via Admin API 2012 with the working argv |
| the decrypted launch config is fixed at container spawn; DB edits do not reach a running gateway container | `HTTP 401` persisted after a correct credential write | `docker stop` the rest-gateway containers to force respawn from DB state |

Operational lesson: **launch-config changes only take effect after the spawned
gateway container is killed** (the config is fixed at container spawn, not
re-read per call). `config_template` is stored plaintext by core by
design; credentials at rest live only in the encrypted `launch_config` blob
(PBKDF2-SHA256 100k → AES-256-GCM, key = owner token).

Both rows now pass the full loop through the agent path (`/mcp`, Bearer token):
read `getmdattr` → write `setmdattr enable=0` → read-back `0` → restore
`enable=1` → read-back `1`. Camera left at baseline.

**Dedupe executed (owner decision, 2026-12-15):** the script-created row
(`5e070772…`) was deleted via Admin API 2013; the UI-created row
(`5fb4c4da…`, tools `…-_10`) is canonical. Post-delete verification:
`/mcp` lists exactly `instar-cInstar_get_-_10` / `instar-cInstar_set_-_10`
and a live `getmdattr` returns the camera's current state.

## 8. Credential rotation demo (2026-12-16)

The secret-flow contract (config.py reads credentials from the process
environment only; nothing is persisted by the agent) was proven falsifiable
by an actual rotation, not by inspection:

| step | action | observed |
|---|---|---|
| 1 | old `peta_api_token` used for reads | full MCP surface + live `getmdattr` |
| 2 | owner destroys the old token in the Peta Console | — |
| 3 | old token reused against `/mcp` | `HTTPStatusError: Client error '401 Unauthorized' for url 'http://localhost:3002/mcp'` — loud, immediate, nothing cached |
| 4 | `.env` rotated to the new token (`/tmp/opencode/rotate_env.py`, outside the repo) | single live credential on disk, git-ignored |
| 5 | new token used for reads | full tool surface + live `getmdattr`; 36/36 tests green; camera at baseline |

The old token stays revoked permanently. The 401 is the demo: a dead
credential cannot produce a plausible-looking answer, it produces an error.
No agent code changed for the rotation — the code path is env-only by
construction, so swapping the value in the environment was the entire
rotation procedure.

## 9. Gateway write path + Phase 6 acceptance (2026-12-16)

Live write through the gateway executor, full cycle on mdattr area 1 —
the agent process holds zero camera credentials the whole time (`.env`
carries exactly three Peta-side keys: `peta_api_token`,
`peta_master_password`, `peta_owner_token`):

| step | seam | observed |
|---|---|---|
| baseline | read tool | `s[1]="72"` |
| write | set tool via `build_gateway_executor` | body `response="200"`, `applied: True` |
| executor verify | read-back inside the executor | `{"s": "73"}` — matches |
| independent verify | fresh read | `s[1]="73"` |
| restore + verify | set then read-back | `s[1]="72"` |

The full CLI loop ran the same cycle across two turns of one session
(change 72→73, then restore 73→72), both approve → write → read-back
verified. The persistent-loop fix from Phase 5 held: no dead-loop
resurrection on the second turn.

Findings from driving the deployed gateway, in the order they bit:

| finding | detail | consequence |
|---|---|---|
| deployed zod ≠ registration source | `register_camera_server.py` declares `area`/`rect` as `"required": False`, and the client-visible schema exposes no top-level `required` list — yet the deployed gateway rejects every call missing them: `MCP error -32602: Input validation error: Invalid arguments for tool instar-cInstar_set: area Required, rect Required` | the set tool as deployed carries **mdattr writes only** (mdattr naturally supplies `area`+`rect`); odattr et al. are rejected before reaching the camera. Trust the deployed gateway's behaviour, not the source that registers it |
| MCP validation errors are text, not exceptions | zod failures arrive as tool-result content blocks | `_extract_text` normalises all three result shapes (str / content-block list / `(content, artifact)` tuple); the executor judges success only by the body's `response="200"` line — a missing status line is a failure, by design |
| undeclared args are dropped silently | the gateway schema filters them pre-flight | the executor's coverage gate checks every touched field (+ group key field) against the set tool's declared properties, whole-plan, pre-write; gaps abort with zero writes. Live set schema declares exactly `area, cmd, enable, h, name, polyX, polyY, rect, s, w, x, y` — the mdattr surface |
| query order is the gateway's choice | the camera requires `cmd` to lead the query | writes landed `response="200"`, so the deployed gateway preserves order — but it is the first suspect if a write ever comes back refused |
| transient first-call read glitch | the first MCP call of a fresh process once returned a body that parsed empty; retry succeeded | the executor's empty-body read failure surfaced it loudly instead of reporting "no such key" — the fail-loudly design earning its keep |

Secrets-hygiene demo (falsifiable checks, re-run over tracked files):

- `git grep -E "192\.168\.2\.2[0-9]{2}"` over tracked files → **zero hits**
  (this log keeps the pattern form, never the literal — a proof log carrying
  the secret would falsify the very demo it records).
- `git grep -i INSTAR_DEVICE` → 3 hits, all name-only mentions inside the
  docs explaining the grep pattern itself (EVIDENCE §1, MISSION thesis,
  README) — no values anywhere.
- `CAMERA_*` env-var *names* appear only in code and tests that read env
  by design (the direct-HTTP seam and its test harness); the gateway write
  path holds none of them. `peta/instar-camera-restapi.yaml` carries a
  `REPLACE_ME` placeholder, not a credential.
- Thesis grep `grep -ri "192.168.x.x\|INSTAR_DEVICE" src/ .env` → empty.

Rotation demo: §8 above. What was rotated is the **agent-side token**
(`peta_api_token`, destroyed in the Peta Console → 401 → rotate → full
tool surface). Device-credential rotation (the camera password, via the
device's own admin UI plus a Peta vault re-seed) stays out of scope —
MISSION.md "Out of scope" reconciled accordingly.
## 10. Pipelock security boundary (2026-12-16) — PASS

Pipelock (`ghcr.io/pipelab-org/pipelock:3.8.0`) runs as a compose service in
front of the gateway: the agent's MCP client points at the Pipelock listener
(`127.0.0.1:8889`), Pipelock forwards to `host.docker.internal:3002/mcp` after
scanning. Config: `pipelock/pipelock.yaml`, generated by the image itself
(`docker run --rm ghcr.io/pipelab-org/pipelock:3.8.0 generate config --preset
generic-agent`, 711 lines), `mode: balanced`, warn actions for non-core
findings, 66 DLP patterns, core-credential floor hard-blocks regardless of
mode. Listener auth: 32-byte hex token (`pipelock/mcp-listener.token`,
chmod 600, gitignored — it is the only new secret and it is not a device
credential).

What was proven, in order:

| Check | Result |
|---|---|
| Container health | `docker compose ps` → `pipelock … healthy`; startup log: `MCP: http://0.0.0.0:8889 -> http://host.docker.internal:3002/mcp`, mode=balanced |
| Lifecycle through the listener | initialize 200 (SSE), notifications/initialized 202, tools/list full result, DELETE 200 — all via curl with `Proxy-Authorization` + `Authorization` split |
| Tool surface | `tools/list` through Pipelock returns exactly the two gateway tools (`instar-cInstar_get_-_1`, `instar-cInstar_set_-_1`) — identical to direct |
| App wiring (no LLM touched) | `cli._load_gateway_tools()` + tool selection through Pipelock: read tool bound, set tool private, live `getmdattr` read returned real camera state, exit 0 |
| Live read parity | direct gateway and via-Pipelock `tools/call getmdattr` returned byte-identical camera state in the same session |
| **Exfiltration block** | synthetic AWS example key (`AKIAIOSFODNN7EXAMPLE` — a docs placeholder, not a real credential) injected into a tool-call argument: listener returned `{"code":-32001,"message":"pipelock: request blocked by MCP input scanning","data":{"block_reason":"dlp_match"}}`; log: scanner `mcp_input_dlp`, reason "AWS Access ID", MITRE T1048, direction `input`. The gateway never saw the request — blocked at the boundary, in balanced mode, before any camera call |

Environment repairs made while proving this (neither is a Pipelock defect):

- `tools/call` initially failed with `Owner token not available` — the *same*
  error hitting the gateway directly, i.e. gateway-side owner-session state,
  not the boundary. Repaired by an owner-token admin-API call (action 2011,
  the registration script's own path); after that both paths worked.
- The gateway's wake of the camera server once failed to resolve the
  rest-gateway image (`Temporary failure in name resolution` inside the
  daemon); a manual `docker pull` confirmed it was transient — the image was
  already local and the wake succeeded on retry.

Known limitation (documented, not fixed): Pipelock's HTTP listener buffers
SSE responses, so the gateway's server→client GET stream is held open instead
of forwarded; the MCP client logs two SSE parse errors at session teardown.
The gateway pushes nothing in this PoC, so no functionality is lost — every
client-facing operation (initialize, list, call, delete) is unaffected.

Constraint honored: the Ollama-served model was never invoked during any of
the above. All probes were scratch scripts in `/tmp` (per the EVIDENCE
policy), using the app's own config path and venv, no LLM calls.

Test suite after integration: **59 passed** (54 before; +5 in
`tests/test_config.py` covering direct-vs-mediated routing, token split
headers, token-file fallback, URL override, and enabled-needs-both).

Secrets hygiene re-run after integration: listener token gitignored;
`grep -riE "192\.168\.2\.2[0-9]{2}|INSTAR_DEVICE" src/ pipelock/ .env`
→ empty; the only secret material anywhere in the tree is the Peta tokens in
`.env` (untracked) and the listener token (gitignored, 600).
