# MISSION — Peta LangGraph PoC

**Goal:** Port the INSTAR camera capability out of `~/Projects/instar-wiki-agent`
into a fresh LangGraph agent in this repo — with one twist: **all camera secrets
live in Peta's encrypted vault, never in `.env`.** The camera is wrapped by a custom
MCP server we build, registered in Peta Console, and consumed by the LangGraph agent
through Peta's gateway (`http://localhost:3002/mcp`, Bearer `peta_api_token`).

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
| LLM available locally | Ollama serving `qwen3.8:latest` — the same model the source agent uses (`LLM_BASE_URL=http://localhost:11434/v1`) |
| Camera API contract | `/param.cgi` CGI over HTTP Basic auth. Three response line shapes: `key="value";` (flat), `key[N]="value";` (int index), `key['label']="value";` (string index). Unauthenticated requests get an **empty HTTP 200**; refused writes get HTTP 200 with body `response="301"` — both must be treated as failures, not empty state |
| Source agent graph | `StateGraph`: `evaluator_node → agent_node → tool_node ⇄ approval_node (interrupt-based HITL) → actor_node` (actor is the ONLY write path). `InMemorySaver` checkpointer; resume via `Command` |
| Source camera layer | `camera.py` (289 lines, pure stdlib urllib) + `commands.py` (622-line static CGI registry, flat/group scopes, deterministic validation). `tests/test_camera.py` (43 KB) is the behavioural spec |
| Peta secret model | Server types: CustomRemote (2), CustomStdio (5), RestApi (3). `launchConfig` is encrypted with the owner token (PBKDF2 + AES-256-GCM → `{data,iv,salt,tag}`) and stored in Postgres. `configTemplate.credentials` declares the secret fields the Console prompts for; values are injected into the downstream server at launch/connect time |

## Architecture

```
┌─────────────────────────────┐        ┌───────────────────────────────┐
│ LangGraph agent (this repo) │        │ Peta Core :3002 (MCP gateway) │
│ evaluator → agent → tools    │◄──────►│ auth · policy · audit ·       │
│ approval (interrupt) → actor │  MCP   │ encrypted vault (Postgres)    │
└─────────────────────────────┘  Bearer └──────────────┬────────────────┘
                          peta_api_token               │ launches / connects,
                                                       ▼  injects credentials
                                       ┌───────────────────────────────┐
                                       │ camera MCP server (we build it)│
                                       │ creds arrive via Peta-injected │
                                       │ env/headers — never from .env  │
                                       └──────────────┬────────────────┘
                                                     │ HTTP Basic auth
                                                     ▼
                                       INSTAR camera /param.cgi
                                       (192.168.x.x — real device; creds live ONLY in the Peta vault)
```

Secret flow: camera URL/user/pass are entered **once** in Console when the custom tool
is added → Peta encrypts them with the owner token → injected into the camera MCP server
at launch → the agent never sees them. The only secret in this repo's `.env` is the
bootstrap `peta_api_token` (unavoidable: it's how the agent authenticates to the vault
in the first place).

## Resolved decisions (2026-12-14)

1. **Camera is real**: `192.168.x.x` reachable with the provided login. Unit tests still run against a mock fixture for determinism; a live smoke probe lands in Phase 4.
2. **Scope: camera tools only.** Wiki search and codebase RAG stay out of this PoC — they are noise relative to the secrets story.
3. **Transport: Custom → Stdio Command.** The Console Add-Tool form (screenshots 07/08) offers a Connection Type toggle (Remote URL / Stdio Command) on the Custom tab, plus a REST API tab accepting pasted JSON/YAML/OpenAPI 3.x. Stdio keeps the secrets story airtight: Peta spawns the camera MCP server and injects env credentials from the encrypted vault. Fallback if the stdio form lacks env fields: register as Remote URL and store creds via the Admin API.
4. **LLM: `qwen4:latest`** on the shared Ollama (`:11434`, 37 GB, verified) — the same server the assistant's own runtime uses. Keep test runs short and serial to avoid clashing.
5. **Git: track `peta_langgraph` in the parent `rag-experiments` repo**, matching the sibling-project convention; the parent `.gitignore` already excludes `.env` at any level.

---

## Phases

### Phase 0 — Verify inputs ✅ (done, this document)

### Phase 1 — Repo skeleton & config
- [x] Git strategy decided: track `peta_langgraph` in the parent `rag-experiments` repo (sibling-project convention; parent `.gitignore` already excludes `.env` at any level).
- [x] Fill `pyproject.toml` dependencies: `langgraph`, `langchain`, `langchain-mcp-adapters`, an OpenAI-compatible client for Ollama (`langchain-openai` with `base_url=http://localhost:11434/v1`), `mcp` (or `fastmcp`) for the server side, `python-dotenv`, `pytest` (dev).
- [x] Create package layout: `src/peta_langgraph/{config.py, camera_mcp/, agent/}` + `tests/`.
- [x] `config.py`: reads **only** Peta bootstrap settings (`peta_gateway_url`, `peta_api_token`, `LLM_MODEL`, `LLM_BASE_URL`) from `.env`. No camera fields exist — that's the point.
- [x] Write `.env.example` (Peta values only) and confirm `.gitignore` covers `.env`.
- **Accept:** `uv sync` clean; `uv run python -c "import peta_langgraph"` works; `.env.example` defines only gateway + LLM keys — no device fields.

### Phase 2 — Camera core (ported, tested against a mock)
- [x] Copy `commands.py` registry verbatim (static data, deterministic validation — don't rewrite it).
- [x] Port `camera.py` HTTP layer (parsers for the three line shapes, `read_command`, `current_state`, `execute_plan` with read-back verification). Keep the empty-200 and `response="301"` failure semantics. (Port fix: the parser regexes must allow digits in field names — upstream's `[A-Za-z_]+` silently drops `week0`-style schedule fields.)
- [x] Port the pure-logic tests from `tests/test_camera.py` (parsers, plan validation, auth-failure handling) against a **mock camera fixture** (local HTTP server mimicking `/param.cgi`) for determinism; the real camera is confirmed reachable, so Phase 4 adds a live smoke probe.
- **Accept:** `uv run pytest` green, no network access required.

### Phase 3 — Camera MCP server
- [x] Build the MCP server exposing a curated tool surface: `camera_read(command_id)` + `camera_state(command_id)` (reads), `camera_apply_plan(plan_json)` (validate → write → read-back verify; the human-approval gate lives in the Phase-4 graph interrupt, mirroring the source design), `camera_command_reference()` (read-only registry dump).
- [x] Secrets arrive via Peta-injected env (`CAMERA_BASE_URL`, `CAMERA_USERNAME`, `CAMERA_SECRET`) — the server must not read them from any file in this repo.
- [x] Transport decided: **Custom → Stdio Command** (form confirmed via screenshot 07). Peta spawns our server process and injects env credentials. Fallback if the stdio form lacks env fields: register as Remote URL and store creds via the Admin API.
- **Accept:** a standalone client lists and calls both tools against the mock camera; `grep -ri passw src/ camera_mcp/` finds no literal credentials.

### Phase 4 — Register in Peta Console  *(the step you're at)*
- [ ] Add the custom MCP tool in Console (together / with your screenshot of the form): declare credential fields for camera URL/user/pass; values go into the encrypted `launchConfig`, nowhere on disk in this repo.
- [ ] Verify through the gateway: `tools/list` with `peta_api_token` now returns the camera tools (baseline was `totalCount: 0`).
- [ ] Verify a real tool call round-trips: agent-side MCP client → gateway → camera MCP server → mock camera → state back.
- **Accept:** `tools/list` shows camera tools; one `camera_get_state` call through `:3002/mcp` returns parsed fields.

### Phase 5 — LangGraph agent
- [ ] Port the graph from `agent.py`: `evaluator_node → agent_node → tool_node → approval_node (interrupt) → actor_node`, `InMemorySaver` checkpointer, resume via `Command`.
- [ ] Difference from source: tools come from the **Peta gateway** via `langchain-mcp-adapters` `MultiServerMCPClient` (streamable HTTP, Bearer token) instead of in-process functions.
- [ ] Keep HITL: write plans pause on `interrupt()`; approve/reject via a minimal CLI (or Streamlit, matching source `main.py`).
- [ ] LLM: Ollama `qwen4:latest` via OpenAI-compatible endpoint (same server as the assistant's runtime — keep runs short and serial).
- **Accept:** chat loop answers read-only queries; a write proposal pauses for approval; approve → plan executes against the mock camera; reject → nothing written.

### Phase 6 — End-to-end proof & docs
- [ ] Run the full loop against the real camera (`192.168.x.x`, confirmed reachable); the mock fixture remains the deterministic test target.
- [ ] **Secrets-hygiene demo:** confirm no tracked file contains the camera IP or device credential values (`git grep` over `peta_langgraph/`); rotate the device creds entirely inside Console and show the agent still works.
- [ ] README: architecture diagram, the secret-flow story, setup steps; wire in the six `assets/` screenshots.
- [ ] Commit everything; tag `poc-complete`.
- **Accept:** fresh-clone walkthrough in README reproduces the demo; thesis grep comes up empty.

## Out of scope
- Wiki search / codebase RAG tools (open question 2), Elasticsearch, Chroma.
- Peta's own OAuth/peta-auth stack (deliberately disabled: `PETA_AUTH_AUTOSTART=***
- Multi-user/production hardening, real credential rotation.

## Risks
- **Stdio form fields unconfirmed** — the Custom tab offers the Stdio Command connection type, but its env/credential fields haven't been seen yet; if they're missing, fall back to Remote URL with creds stored via Admin API. Architecture survives either way; only Phase 3/4 wiring changes.
- **Camera unreachable** → mock camera carries the whole PoC; that's fine, the thesis is about where secrets live, not about the camera.
- **Peta approval vs agent interrupt:** the source agent already owns HITL via `interrupt()`; Peta also has `dangerLevel` gating. PoC uses the agent's interrupt (port it as-is); Peta-side dangerLevel is a stretch goal, not a dependency.