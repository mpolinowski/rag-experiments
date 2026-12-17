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

An agent with tool access to real infrastructure is only as safe as the
credentials its execution environment happens to carry. The default pattern —
device secrets in `.env`, basic-auth headers hand-built in application code —
scales badly: every new integration reinvents credential management, and every
agent gets whatever the environment file leaks.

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
| `tests/` | Offline test suite (mock camera), the behavioural spec for the CGI contract |
| `docker-compose.yml` | The Peta stack, locally: two Postgres, the Core gateway (`:3002`) and the Console (`:3100`) — `docker compose up -d` (Setup step 3) |

## Setup

Prerequisites: Docker and Ollama serving `qwen4:latest` on `:11434`. The Peta
stack itself — gateway on `:3002`, Console on `:3100`, two Postgres — is
started from this repo (steps 2–3 below).

1. **Clone and install**

        uv sync

2. **Fill in the Peta stack section of `.env`** — ports, database passwords
   and JWT secrets for the gateway, Console and Postgres (generate each one
   with `openssl rand -hex 24`). Leave `peta_owner_token`/`peta_api_token` as
   placeholders for now: they come from the Console you start in step 3.

3. **Start the Peta stack**:

        docker compose up -d

   `docker-compose.yml` runs the whole Peta side locally — two Postgres, the
   Core gateway (`:3002`) and the Console (`:3100`) — mirroring the deploy
   script in the Peta Core checkout (`SETUP/deploy-peta-local.sh`). First
   run: also `mkdir -p skills cloudflared` (bind-mount targets). If another
   Peta deployment is already running, stop it first — container names and
   ports `3002`/`3100`/`5434`/`5435` would collide. Wait until the gateway
   reports healthy (`docker ps`).

4. **Configure the agent's only secrets** — create the two access tokens in
   the Console (`http://localhost:3100` → Access Tokens) and fill
   `peta_owner_token` and `peta_api_token` into `.env`. Never put the camera
   IP or password here: those live encrypted in the Peta vault and are
   injected into the spawned `rest-gateway` container, so they never appear
   on the agent's command line, in its environment, or in `ps` output.

5. **Register the camera server and seed the vault**

        python register_camera_server.py

   On a cold start the script prompts for the camera base URL, username and
   password (hidden input), registers the RestApi server through Peta's Admin
   API, stores the credential in the vault, and grants per-tool permissions for
   both registered users. The password never touches disk.

6. **Chat with the camera**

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
