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