# A lean PoC for Peta

A lean proof that an agent can work live infrastructure **while holding zero
camera credentials on disk** — and it is proven end-to-end: Peta registration
script, tested camera capability layer, LangGraph agent with `interrupt()`-gated
write plans, and a gateway write executor. Approved writes reach the real camera
through Peta's MCP gateway over MCP; the agent process holds exactly one secret,
a Peta access token. See MISSION.md for the phase history and EVIDENCE.md for
the durable proof log.

The agent's entire secret surface is one Peta access token. The camera password
lives only inside Peta's encrypted vault and is injected into the spawned
rest-gateway container at launch. The falsifiable check for the whole repo:

    grep -riE "192\.168\.2\.2[0-9]{2}|INSTAR_DEVICE" src/ .env
    # must return nothing — and the agent still talks to the camera
    # (the literal address is deliberately never written into tracked files)


![A lean PoC for Peta - Architecture Chart](./assets/peta_langgraph_architecture.png)

## Motivation

**Pipelock** is an open-source security firewall for AI agents: it sits between
the agent and everything the agent can reach — HTTP, WebSocket, MCP — and
mediates every frame in both directions, detecting credential exfiltration
(DLP), prompt injection, SSRF and tool poisoning, and leaving a structured
audit trail of every verdict. It is a boundary you put *around* an agent, not
one you build inside it.

Why this app wants it: Peta solves *who holds the credentials* — the agent
carries one access token, the camera secret never leaves the vault. But the
wire between agent and gateway was still unscanned: a confused or compromised
agent could smuggle out anything it could see, and nothing would log the
attempt. Pipelock adds the second, orthogonal boundary — every MCP request and
response passes its listener before reaching Peta, and the core-credential
floor hard-blocks exfiltration even in balanced/warn mode. That block is
proven live in EVIDENCE.md §10 with a synthetic AWS key: rejected at the
listener, gateway never saw it.

What is integrated: a `docker-compose.yml` service runs
`ghcr.io/pipelab-org/pipelock:3.8.0` in front of the gateway (listener
`:8889` → `host.docker.internal:3002/mcp`), and `config.py::mcp_client_config()`
points the agent's MCP client there with split-credential headers — the
listener token is consumed by Pipelock, the Peta token forwarded unchanged.
The config is generated from the `generic-agent` preset (`mode: balanced`),
the routing is covered by five tests, and with no listener token present the
agent falls back to direct gateway access. The agent's secret surface stays
exactly one token either way.

The Peta side of the story, unchanged: an agent with tool access to real
infrastructure is only as safe as the credentials its execution environment
happens to carry. The default pattern — device secrets in `.env`, basic-auth
headers hand-built in application code — scales badly: every new integration
reinvents credential management, and every agent gets whatever the environment
file leaks.

Peta changes where authority lives. Agents receive limited access tokens instead
of actual API credentials; sensitive operations can require human approval; tool
execution becomes auditable; credentials are managed centrally in an encrypted
vault (PBKDF2-SHA256 → AES-256-GCM). The strongest selling point is not
encryption — it is separating **the authority to request an operation** from
**the authority to execute it** with privileged credentials.

This repo is a deliberately lean proof of that boundary: one camera, two tools
(read / write), writes gated behind human approval. No vector store, no wiki RAG,
no multi-agent machinery. If the boundary holds here, it holds for the next
integration too.

## What's in the box

| Piece | Status |
|---|---|
| `register_camera_server.py` | Live: registers the camera as a Peta RestApi (category 3) server, seeds the vault, grants per-tool permissions |
| `peta/instar-camera-restapi.yaml` | The Console paste-config matching what the registration script builds |
| `src/peta_langgraph/camera.py` + `commands.py` | Tested capability layer: three `/param.cgi` response shapes, HTTP-200-with-failure-body quirk, plan validation |
| `src/peta_langgraph/config.py` | Bootstrap settings only — no camera fields exist, that's the point |
| `src/peta_langgraph/agent.py` + `cli.py` | The agent: `propose_change` → `interrupt()` approval → actor write. Only the *read* tool binds to the LLM; the set tool stays private to the executor |
| `src/peta_langgraph/gateway_write.py` | Approved writes go through the gateway's private set tool over MCP, behind a pre-write field-coverage gate — a write succeeds only when the camera's own `response="200"` body line comes back |
| `pipelock/` + `docker-compose.yml` | Pipelock sits in front of the gateway: every MCP request from the agent is DLP-scanned and audited before it reaches Peta (`mode: balanced`, credential floor hard-blocks). See [Pipelock security boundary](#pipelock-security-boundary) |
| `tests/` | Offline test suite (mock camera), the behavioural spec for the CGI contract |

## Setup

Prerequisites: Docker (Peta core on `:3002`, Console on `:3100`, two Postgres
containers), Ollama serving `qwen4:latest` on `:11434`.

1. **Clone and install**

        uv sync

2. **Configure the agent's only secrets**

        cp .env.example .env

   Fill in `peta_owner_token` and `peta_api_token` (Console → Access Tokens).
   Never put the camera IP or password here — if a device secret ever lands in
   this file, the integration has failed.

3. **Register the camera server and seed the vault**

        python register_camera_server.py

   On a cold start the script prompts for the camera base URL, username and
   password (hidden input), registers the RestApi server through Peta's Admin
   API, stores the credential in the vault, and grants per-tool permissions for
   both registered users. The password never touches disk.

4. **Start the Pipelock boundary** (recommended — the agent still works without
   it, but then its MCP traffic reaches Peta unscanned)

        openssl rand -hex 32 > pipelock/mcp-listener.token
        chmod 600 pipelock/mcp-listener.token
        docker compose up -d pipelock

   The listener token is the only secret here and it is gitignored. Verify with
   `docker compose ps` (expect `healthy`) — `EVIDENCE.md` records the last
   verified run.

5. **Chat with the camera**

        uv run peta-langgraph

    Prints the gateway URL, the LLM backend, and a masked token — proof that
    `.env` resolves and no camera material enters the process. Read-only
    questions are answered straight from the gateway; change requests trigger
    the approval loop below.

## The write path

Describe a change and the agent proposes it; the graph pauses on `interrupt()`
and the CLI prints the normalized plan. Approve → the executor writes; reject →
nothing is written, ever.

```
you> set the motion detection area 1 sensitivity to 73
--- approval required ---
plan a08776bb002f:
  - mdattr/area=1: s=73
[a]pprove / [r]eject > a
agent> ... applied ... verified against the device (got: {"s": "73"})
```

Approved writes flow through the gateway's private set tool over MCP
(`gateway_write.py`): the executor re-validates the plan, gates every touched
field against the set tool's declared schema *before* any write (the gateway
silently drops undeclared arguments — a half-declared plan would be an
incoherent write), sends the change, and reads it back. Success is judged by
the camera's own `response="200"` body line, never by HTTP status. The set tool
is never bound to the LLM — only the executor seam can reach it, and the agent
process holds no camera credentials at any point. If the gateway exposes no set
tool but `CAMERA_*` env credentials exist, the direct-HTTP seam
(`camera.execute_plan`) is the fallback; with neither, approving fails loudly
instead of writing anything.

## Pipelock security boundary

Peta keeps the camera credential out of the agent. Pipelock adds the second
boundary: nothing the agent says on the wire — in either direction — reaches
Peta unscanned. The agent's MCP client is pointed at Pipelock's listener
(`http://localhost:8889/mcp`, `docker-compose.yml`); Pipelock forwards to the
gateway (`host.docker.internal:3002/mcp`) after inspecting every request and
response.

What this buys, in the posture this repo ships (`pipelock/pipelock.yaml`,
generated from the `generic-agent` preset, `mode: balanced`):

- **Credential exfiltration is hard-blocked.** A tool-call argument carrying
  an AWS access ID, GitHub token, private key, etc. is rejected at the
  listener before the gateway ever sees it — even in balanced mode, where
  non-core findings only warn. Verified live with a synthetic key; see
  EVIDENCE.md.
- **Auditable tool traffic.** Every MCP method, scanner verdict and block is
  a structured log line (`docker compose logs pipelock`).
- **The agent still holds one secret.** The listener token authenticates the
  agent to Pipelock; the Peta access token is forwarded unchanged and stays
  the agent's only credential. No camera material exists in either process.

Wiring lives in `config.py::mcp_client_config()` — when the listener token
resolves (env `PIPELOCK_MCP_TOKEN` or the token file), the MCP client gets
Pipelock's URL plus two headers: `Proxy-Authorization` (consumed by Pipelock)
and `Authorization` (forwarded to Peta). Set `PIPELOCK_MCP_URL` to point
somewhere else; delete the token file and the agent falls back to direct
gateway access, printing which path it took at startup.

Known limitation: Pipelock's HTTP listener buffers SSE responses, so the
gateway's server→client stream (it pushes nothing in this PoC) is held open
and the MCP client logs two parse errors at session teardown. Functional
calls — `tools/list`, `tools/call`, session delete — are unaffected; the
recorded evidence below uses exactly those.

## Console UI

![Peta - UI Login](./assets/Peta_Langgraph_Secrets_Vault_01.png)

![Peta - UI Overview](./assets/Peta_Langgraph_Secrets_Vault_02.png)

![Peta - UI Create First Access Token](./assets/Peta_Langgraph_Secrets_Vault_03.png)

![Peta - UI Configure First Access Token](./assets/Peta_Langgraph_Secrets_Vault_04.png)

![Peta - UI First Access Token Created](./assets/Peta_Langgraph_Secrets_Vault_05.png)

![Peta - UI Add a MCP Tool Overview Page](./assets/Peta_Langgraph_Secrets_Vault_06.png)

![Peta - UI Custom MCP Tool Added](./assets/Peta_Langgraph_Secrets_Vault_07a.png)

![Peta - UI Custom MCP Tool Added](./assets/Peta_Langgraph_Secrets_Vault_07b.png)

![Peta - UI Custom MCP Tool Added](./assets/Peta_Langgraph_Secrets_Vault_08.png)

> __Note__: You can find the server configuration used in the screenshots above under `./peta/instar-camera-restapi.yaml`

See `EVIDENCE.md` for the durable proof log and `MISSION.md` for the phase
plan, issues & resolutions, and response-code classification.
