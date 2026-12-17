# MISSION — Peta LangGraph PoC

**Goal:** Port the INSTAR camera capability out of `~/Projects/instar-wiki-agent`
into a fresh LangGraph agent in this repo — with one twist: **all camera secrets
live in Peta's encrypted vault, never in `.env`.** The camera is registered as a
Peta RestApi (category 3) server; core spawns the `rest-gateway` container with
vault-resident credentials, and the LangGraph agent consumes it through Peta's
gateway (`http://localhost:3002/mcp`, Bearer `peta_api_token`). (The transport
was originally Custom→Stdio; revised to RestApi on 2026-12-15 — Decision #6.)

**Thesis to prove by the end:** this repo contains zero camera credentials (verify with
`grep -ri "192.168.x.x\|INSTAR_DEVICE" src/ .env`), yet the agent can read camera state and
execute human-approved write plans — because Peta stores and injects the secrets.

---

## Verified facts (2026-12-14, checked live)

| Fact | Evidence |
|---|---|
| Peta Core up and healthy | `GET :3002/health` → 200, `peta-core 1.2.2`, postgres healthy, uptime 34m |
| Console up | `:3100` → HTTP 200; screenshot `assets/…06.png` shows the empty "Tool Configuration" page |
| `peta_api_token` authenticates to the gateway | Live MCP `initialize` → 200, session `977542da…`, serverInfo `peta-core 1.2.2` |
| No tools registered yet | `tools/list` through the gateway → `totalCount: 0` — this is the Phase 4 baseline |
| Deployment layout | `~/Downloads/peta-core/SETUP/peta-deployment/`; `BACKEND_PORT=3002`, `CONSOLE_PORT=3100`, `PETA_AUTH_AUTOSTART=*** |
| LLM available locally | Ollama serves both `qwen3.8:latest` (the source agent's model) and `qwen4:latest` (this PoC's pick, Decision #4) at `http://localhost:11434/v1` |
| Camera API contract | `/param.cgi` CGI over HTTP Basic auth. Three response line shapes: `key="value";` (flat), `key[N]="value";` (int index), `key['label']="value";` (string index). Unauthenticated requests get an **empty HTTP 200**; refused writes get HTTP 200 with body `response="301"` — both must be treated as failures, not empty state |
| Source agent graph | `StateGraph`: `evaluator_node → agent_node → tool_node ⇄ approval_node (interrupt-based HITL) → actor_node` (actor is the ONLY write path). `InMemorySaver` checkpointer; resume via `Command` |
| Source camera layer | `camera.py` (289 lines, pure stdlib urllib) + `commands.py` (622-line static CGI registry, flat/group scopes, deterministic validation). `tests/test_camera.py` (43 KB) is the behavioural spec |
| Peta secret model | Server types: CustomRemote (2), CustomStdio (5), RestApi (3). `launchConfig` is encrypted with the owner token (PBKDF2 + AES-256-GCM → `{data,iv,salt,tag}`) and stored in Postgres. `configTemplate.credentials` declares the secret fields the Console prompts for; values are injected into the downstream server at launch/connect time |

## Architecture

```
┌─────────────────────────────┐        ┌───────────────────────────────┐
│ LangGraph agent (Phase 5)   │        │ Peta Core :3002 (MCP gateway) │
│ evaluator → agent → tools    │◄──────►│ auth · policy · audit ·       │
│ approval (interrupt) → actor │  MCP   │ encrypted vault (Postgres)    │
└─────────────────────────────┘  Bearer └──────────────┬────────────────┘
                          peta_api_token               │ lazy-spawns on first request,
                                                       ▼  injects vault credentials
                                       ┌───────────────────────────────┐
                                       │ rest-gateway container         │
                                       │ creds arrive via Peta-injected │
                                       │ env at launch — never from .env │
                                       └──────────────┬────────────────┘
                                                     │ HTTP Basic auth
                                                     ▼
                                       INSTAR camera /param.cgi
                                       (192.168.x.x — real device; creds live ONLY in the Peta vault)
```

Secret flow: camera URL/user/pass are entered **once** in Console when the tool
is added → Peta encrypts them with the owner token → injected into the
rest-gateway container at launch → the agent never sees them. The only secret in
this repo's `.env` is the bootstrap `peta_api_token` (unavoidable: it's how the
agent authenticates to the vault in the first place).

## Resolved decisions (2026-12-14)

1. **Camera is real**: `192.168.x.x` reachable with the provided login. Unit tests still run against a mock fixture for determinism; a live smoke probe lands in Phase 4.
2. **Scope: camera tools only.** Wiki search and codebase RAG stay out of this PoC — they are noise relative to the secrets story.
3. ~~**Transport: Custom → Stdio Command.**~~ **Superseded by #6.** The Console Add-Tool form (screenshots 07/08) offers a Connection Type toggle (Remote URL / Stdio Command) on the Custom tab, plus a REST API tab accepting pasted JSON/YAML/OpenAPI 3.x. Stdio keeps the secrets story airtight: Peta spawns the camera MCP server and injects env credentials from the encrypted vault. Fallback if the stdio form lacks env fields: register as Remote URL and store creds via the Admin API.
4. **LLM: `qwen4:latest`** on the shared Ollama (`:11434`, 37 GB, verified) — the same server the assistant's own runtime uses. Keep test runs short and serial to avoid clashing.
5. **Git: track `peta_langgraph` in the parent `rag-experiments` repo**, matching the sibling-project convention; the parent `.gitignore` already excludes `.env` at any level.
6. **Transport (revised 2026-12-15): RestApi (category 3), not Custom→Stdio.** Per the user's guide (`Install_Peta_MCP_Server_Gateway_REST_API.txt`), the camera is registered as a Peta RestApi server; core spawns `ghcr.io/dunialabs/mcp-servers/rest-gateway` with `GATEWAY_CONFIG` assembled from the configTemplate plus vault-resident basic auth. The camera credential exists only inside the encrypted vault (`launchConfig.auth`) and the gateway container's runtime env — never in this repo. The gateway enforces HTTPS and rejects private-range IPs, so the config uses a synthetic hostname (`https://instar-camera.lan`) resolved via `--add-host`, with `NODE_TLS_REJECT_UNAUTHORIZED=0` for the camera's self-signed cert. Falsifiable grep verified: **0 hits** for the camera IP anywhere in the repo.

---

## Phases

### Phase 0 — Verify inputs ✅ (done, this document)

### Phase 1 — Repo skeleton & config
- [x] Git strategy decided: track `peta_langgraph` in the parent `rag-experiments` repo (sibling-project convention; parent `.gitignore` already excludes `.env` at any level).
- [x] Fill `pyproject.toml` dependencies: `langgraph`, `langchain`, `langchain-mcp-adapters`, an OpenAI-compatible client for Ollama (`langchain-openai` with `base_url=http://localhost:11434/v1`), `python-dotenv`, `pytest` (dev). (The direct `mcp` dep added here for the stdio server was removed 2026-12-15 when that design was deleted — `mcp` remains installed transitively via `langchain-mcp-adapters`.)
- [x] Create package layout: `src/peta_langgraph/{config.py, camera.py, commands.py}` + `tests/`. (Originally sketched as `{config.py, camera_mcp/, agent/}`; `camera_mcp/` was deleted with the stdio design, and `agent/` arrives with Phase 5.)
- [x] `config.py`: reads **only** Peta bootstrap settings (`peta_gateway_url`, `peta_api_token`, `LLM_MODEL`, `LLM_BASE_URL`) from `.env`. No camera fields exist — that's the point.
- [x] Write `.env.example` (Peta values only) and confirm `.gitignore` covers `.env`.
- **Accept:** `uv sync` clean; `uv run python -c "import peta_langgraph"` works; `.env.example` defines only gateway + LLM keys — no device fields.

### Phase 2 — Camera core (ported, tested against a mock)
- [x] Copy `commands.py` registry verbatim (static data, deterministic validation — don't rewrite it).
- [x] Port `camera.py` HTTP layer (parsers for the three line shapes, `read_command`, `current_state`, `execute_plan` with read-back verification). Keep the empty-200 and `response="301"` failure semantics. (Port fix: the parser regexes must allow digits in field names — upstream's `[A-Za-z_]+` silently drops `week0`-style schedule fields.)
- [x] Port the pure-logic tests from `tests/test_camera.py` (parsers, plan validation, auth-failure handling) against a **mock camera fixture** (local HTTP server mimicking `/param.cgi`) for determinism; the real camera is confirmed reachable, so Phase 4 adds a live smoke probe.
- **Accept:** `uv run pytest` green, no network access required.

### Phase 3 — Camera capability layer + tool surface (transport revised 2026-12-15)

> **Revision (Decision #6):** this phase originally targeted a Custom→Stdio MCP
> server (`camera_mcp/`, env-injected creds). The transport moved to RestApi
> (category 3): Peta core spawns the `rest-gateway` container instead of our
> process, so the stdio module was deleted as dead code and the curated tool
> surface now lives in the RestApi config that `register_camera_server.py`
> builds. The capability layer (`camera.py` / `commands.py`) is
> transport-agnostic and stays — it carries the tested CGI contract (three
> response shapes, HTTP-200-with-failure-body, plan validation).

- [x] Build the curated tool surface: state reads, validated writes with read-back verification, read-only command registry. Live tool names via the gateway: `instar-cInstar_get_-_10` / `instar-cInstar_set_-_10` (Phase 4); the human-approval gate lives in the Phase-5 graph interrupt, mirroring the source design.
- [x] Secrets arrive via Peta-injected env into the rest-gateway container at launch — nothing in this repo reads or stores them.
- [x] Transport: ~~Custom → Stdio Command~~ → **RestApi (category 3)**, Decision #6.
- **Accept:** `uv run pytest` green against the mock camera; `grep -ri passw src/` finds no literal credentials.

### Phase 4 — Register in Peta ✅ (done 2026-12-15, via Admin API)
- [x] Tool registered in Peta: `register_camera_server.py` creates the RestApi (category 3) server **INSTAR Camera** (action 2010), enables it (2012), grants permissions to all users (1002). Wire tool names carry a volatile numeric suffix (`-_8` at registration time, `-_10` on the live gateway today) — the CLI matches by prefix (`instar_get`/`instar_set`), never by suffix.
- [x] `tools/list` through the gateway returns **2 tools** (baseline was 0). Two root causes killed the earlier attempts: (1) the gateway's config schema requires `endpoint` (docs say `path` — trust the schema) and enforces HTTPS + blocks private-range IPs (worked around with synthetic hostname `instar-camera.lan` + `--add-host`); (2) the deployed `CapabilitiesService.comparePermissions()` **silently drops** a 1002 permission write unless at least one capability category contains `{enabled: true}` objects — a bare `{"enabled": true}` server entry was always a no-op.
- [x] Real tool call round-trips: `instar_get cmd=getmdattr` through `:3002/mcp` returned **live motion-detection areas from the real camera** (better than the mock fixture plan). Core lazy-spawns the `rest-gateway` container on first request; `GATEWAY_CONFIG` reaches it via bare `-e NAME` argv passthrough.
- **Accept:** ✅ met — `tools/list` shows camera tools; a real call returns parsed camera state.

### Phase 5 — LangGraph agent ✅ (done 2026-12-16)
- [x] Port the graph from `agent.py`: `agent_node ⇄ tools_node` loop, `approval_node (interrupt)` → `actor_node`, `InMemorySaver` checkpointer, resume via `Command`. **Difference from source:** no `evaluator_node` (camera-only scope — nothing to evaluate yet); the port keeps the propose/approve/act separation that matters.
- [x] Difference from source: tools come from the **Peta gateway** via `langchain-mcp-adapters` `MultiServerMCPClient` (streamable HTTP, Bearer token) instead of in-process functions. Only the *read* tool is bound to the LLM; the *set* tool stays private to the approved actor path — the model can never call it.
- [x] Keep HITL: write plans pause on `interrupt()`; approve/reject via the minimal CLI (`peta_langgraph.cli`). Live-verified: proposal pauses, reject writes nothing.
- [x] LLM: Ollama `qwen4:latest` via OpenAI-compatible endpoint (same server as the assistant's runtime — keep runs short and serial).
- **Accept:** ✅ met — chat loop answers read-only queries from the live gateway; a write proposal pauses for approval; approve → plan executes against the mock camera (test); reject → nothing written (test + live).
- **Gotcha found live:** `langchain-mcp-adapters` caches MCP sessions per client on the loop that created them — a fresh `asyncio.run` per query resurrects dead-loop sessions ("Event loop is closed" on the second turn). The CLI now drives the graph through the async helpers (`arun_query`/`aresume_query`) on one persistent loop; the sync wrappers remain for tests.

### Phase 6 — End-to-end proof & docs ✅ (done 2026-12-16)
- [x] Run the full loop against the real camera (`192.168.x.x`, confirmed reachable); the mock fixture remains the deterministic test target. Live CLI demo: propose → approve → gateway write → read-back verify, twice (72→73→72 on mdattr area 1), zero camera credentials in the agent process (`EVIDENCE.md` §9).
- [x] **Secrets-hygiene demo:** `git grep` over tracked files — zero camera-IP literals, zero device-credential values (the only `INSTAR_DEVICE` hits are name-only mentions in the docs explaining the grep pattern). Rotation demo executed as "revoke the old gateway token": old token → 401, rotate `.env` → full tool surface (`EVIDENCE.md` §8). Device-credential rotation (camera password, device-side) stays out of scope — see below.
- [x] README: architecture diagram, the secret-flow story, setup steps; wire in the nine `assets/` screenshots (done: 01–08 incl. 07a/07b).
- [x] Commit everything; tag `poc-complete`.
- **Accept:** ✅ met — thesis grep comes up empty over tracked files; the README setup steps (install → one token → register → chat) are the full reproduction path, ending in the live propose/approve/verify loop.

## Issues & Resolutions (2026-12-15)

Durable proof for every line below: `EVIDENCE.md`.

1. **`setmdattr` wrote nothing (`208`), then `204`.** Caller bugs, not device
   bugs: undeclared MCP arguments are silently dropped by the gateway schema
   (`208`), and a single `&`-joined `cmd` string gets URL-encoded into one
   opaque value (`204`). Fix: one declared query parameter per field, with
   `area=N` repeated per area. Verified `response="200"` with toggle + restore.
2. **Permission grants silently discarded.** Deployed `CapabilitiesService`
   drops writes whose capability flags compare unchanged, and requires each
   capability value to be an object `{enabled: true}`. Fix: grant per-capability
   objects under both raw and namespaced tool names.
3. **Gateway schema rejected the LAN camera** (`must use HTTPS`). Fix: RestApi
   category 3 with a synthetic hostname + `--add-host` + self-signed cert
   tolerated at runtime; the real IP never lands on disk.
4. **Key-case split-brain.** Admin API JSON is camelCase (`serverName`),
   Postgres is snake_case (`user_id` / `userid`). Client code must translate.
5. **Console UI showed no tools.** The Console's external API is
   owner-only (`E2003` for role 3). A session logged in with the API token
   renders empty by design. Log in with the owner token.
6. **UI-created duplicate row dead on arrival.** The UI row's launch config
   lacked the `--add-host` argv (→ `ENOTFOUND`), and core caches the
   decrypted launch config in the live stdio process (→ stale `401` after a
   credential fix until the gateway container is killed). Repaired via Admin
   API 2012 + container respawn; both rows then read and wrote the camera.
   Deduped per owner decision: script row deleted (Admin API 2013), UI row
   canonical. See `EVIDENCE.md` §7.

### INSTAR application-level response codes

Body codes (`response="<code>"`), not HTTP statuses; HTTP 200 ≠ success.
Full classification with retry policy: `EVIDENCE.md` §6. Caller-bug codes
(201, 204, 208, 212, 301) must be fixed, never retried:
200 SUCCESS · 201 UNKNOWN_PARAM · 202 INVALID_VALUE · 203 NOT_IMPLEMENTED ·
204 UNKNOWN_COMMAND · 205 READ_CONFIG_ERROR · 206 WRITE_CONFIG_ERROR ·
207 UNKNOWN · 208 MISSING_PARAM · 209 OS_ERROR · 210 LOGIC_ERROR ·
211 NO_PERMISSION · 212 INVALID_ACTION · 213 BUSY · 214 INTERNAL_ERROR ·
215 DISABLED · 216 NOT_AVAIL · 217 NOT_HARDWARE_SUPPORTED · 218 IP_BLOCKED ·
219 INSUFFICIENT_RIGHTS · 301 SYNTAX_ERROR · 302 UPLOAD_FAILED · 303 UD_SOCKET_ERROR.

## Out of scope
- Wiki search / codebase RAG tools (open question 2), Elasticsearch, Chroma.
- Peta's own OAuth/peta-auth stack (deliberately disabled: `PETA_AUTH_AUTOSTART=***
- Multi-user/production hardening; device-credential rotation (the camera password via the device's own admin UI plus a Peta vault re-seed). Agent-side token rotation *was* demonstrated 2026-12-16: revoke `peta_api_token` → 401 → rotate → full tool surface (`EVIDENCE.md` §8).

## Risks
- ~~**Stdio form fields unconfirmed**~~ — resolved 2026-12-15 by Decision #6: the transport is RestApi (category 3), so the stdio question is moot. Credentials live in the vault and reach the rest-gateway container at launch.
- **Camera unreachable** → mock camera carries the whole PoC; that's fine, the thesis is about where secrets live, not about the camera.
- **Peta approval vs agent interrupt:** the source agent already owns HITL via `interrupt()`; Peta also has `dangerLevel` gating. PoC uses the agent's interrupt (port it as-is); Peta-side dangerLevel is a stretch goal, not a dependency.
