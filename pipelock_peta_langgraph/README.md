# Pipelock in front of a live-infra agent

This repo is a **Pipelock deployment**: the agent firewall wrapped around a
working LangGraph agent that controls a real INSTAR camera through Peta's MCP
gateway. The camera agent is the testbed, not the product — it exists to give
Pipelock genuine traffic to mediate: real tool calls against real hardware,
block verdicts reproducible on demand, nothing simulated.

What follows: the wiring, the shipped security posture, an honest assessment of
what the boundary buys and costs — including the parts of the product this PoC
leaves switched off — and how to run it.

The repo's falsification check still holds — run it yourself:

    grep -riE "192\.168\.2\.2[0-9]{2}|INSTAR_DEVICE" src/ .env
    # must return nothing — and the agent still talks to the camera
    # (the literal address is deliberately never written into tracked files)


![Pipelock in front of a live-infra agent — Architecture Chart](./assets/pipelock_peta_langgraph_architecture.png)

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
proven live with a synthetic AWS key: rejected at the listener, gateway never
saw it.

What is integrated: a `docker-compose.yml` service runs
`ghcr.io/pipelab-org/pipelock:3.8.0` in front of the gateway (listener
`:8889` → `host.docker.internal:3002/mcp`), and `config.py::mcp_client_config()`
points the agent's MCP client there with split-credential headers — the
listener token is consumed by Pipelock, the Peta token forwarded unchanged.
The config is generated from the `generic-agent` preset (`mode: balanced`),
the routing is covered by five tests, and with no listener token present the
agent falls back to direct gateway access. The agent's secret surface stays
exactly one token either way. The same `docker-compose.yml`
also runs the Peta stack itself — gateway, Console and two Postgres — so the
whole PoC comes up from one file.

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
| `pipelock/` + `docker-compose.yml` | Pipelock sits in front of the gateway: every MCP request from the agent is DLP-scanned and audited before it reaches Peta (`mode: balanced`, credential floor hard-blocks); the same file also runs the Peta stack itself
(gateway `:3002`, Console `:3100`, two Postgres). See [Pipelock security boundary](#pipelock-security-boundary) |
| `tests/` | Offline test suite (mock camera), the behavioural spec for the CGI contract |

## Assessment: what Pipelock buys, and what it costs

The sales pitch minus the marketing. Everything below reflects the posture
this repo actually ships: `pipelock/pipelock.yaml` (generic-agent preset,
`mode: balanced`) in front of the gateway, wired through `config.py`.

### What it buys

- **A proven exfiltration hard-stop.** During integration, a synthetic AWS key
  injected into a tool argument was rejected at the listener (`-32001`,
  `dlp_match`, MITRE T1048) — the gateway never saw the request. 66 DLP
  patterns plus content-entropy detection on the input path.
- **A floor that ignores config edits.** The core-credential floor (AWS keys,
  GitHub tokens, private keys) hard-blocks *regardless of mode*. Downgrading
  the preset cannot open that door.
- **Scanning in both directions.** Tool descriptions, call arguments,
  responses, request bodies — the full wire, not just the outbound half.
- **Behavioral defense, not just patterns.** Per-session threat scoring with
  graduated escalation (`adaptive_enforcement`: warn→block once a session is
  elevated, block-all at critical), a 300-second tool-chain window for
  multi-step exfiltration, and seed-phrase detection (12+ words,
  checksum-verified) for wallet-heist patterns.
- **An audit trail for free.** JSON logging of every verdict — allowed calls
  included — a redacting flight recorder, and a 10-second dashboard snapshot.
- **Drop-in wiring.** Split credentials in `mcp_client_config()`, five
  routing tests, one compose service with a healthcheck, and a documented
  kill switch. The agent graph did not change.

### What it costs

- **Balanced means warn outside the floor.** Tool policy, tool-chain
  detection and body scanning only log. Prevention outside the credential
  floor rides on adaptive escalation — score-based, not rule-based.
- **The kill switch is silent.** Delete the token file and the agent goes
  direct to the gateway with no alarm. Fine as a documented off-switch;
  dangerous as an unnoticed one. Production should monitor the direct path.
- **A new single point of failure.** Tool access now depends on the Pipelock
  container. Fail-closed is the right posture, but it is one more moving part
  to patch — and when it dies, the agent is mute.
- **SSE is buffered.** Documented under
  [Pipelock security boundary](#pipelock-security-boundary): zero functional
  loss today, a real constraint the moment the gateway pushes server→client
  events.
- **Latency is unmeasured.** Every frame is scanned in both directions; the
  parity tests were functional, not performance. Measure before scaling.
- **It guards the MCP path only.** Anything that bypasses `:8889` — direct
  gateway calls, the Console, other tooling — is untouched. A checkpoint,
  not a perimeter.
- **Part of the product is dormant.** The preset ships half its modules
  switched off. They are production-build backlog, not decoration:

#### Dormant features

| Feature | State in `pipelock.yaml` | What it does | Production-build note |
|---|---|---|---|
| `websocket_proxy` | `enabled: false` | WebSocket mediation: scans text frames (1 MB cap, binary frames off, compression stripped, origin rewrite, 1 h connection cap) | Enable if the agent ever opens a WS connection |
| `mcp_session_binding` | `enabled: false` (opt-in per config) | Binds an agent's MCP session to its listener session | Worth reconsidering once sessions carry state worth hijacking |
| `tls_interception` | `enabled: false` | MITM-decrypts the agent's HTTPS egress via a custom CA (24 h cert TTL, 5 MB response cap, passthrough domains) | Needs CA provisioning plus a passthrough policy (Ollama, Peta) |
| `airlock` | `enabled: false` | Per-session graduated quarantine: soft → hard → drain, driven by threat-level triggers (soft 5 min / hard 15 min timers) | Config comment: enable with deliberate trigger/timer tuning per deployment |
| `sentry` | `enabled: false` | Ships error/verdict telemetry to Sentry (DSN empty) | Wire up once a DSN exists — decide first whether verdict logs should leave the host at all |

Two more production notes from the same config: `flight_recorder` is enabled
but **inert** until `dir` and `signing_key_path` are set (run `pipelock init`,
which generates both), and `reverse_proxy` / `ssrf.ip_allowlist` exist only as
comments — they are parsed as absent.

## Setup

Prerequisites: Docker and Ollama serving `qwen4:latest` on `:11434`. The Peta
stack itself — gateway on `:3002`, Console on `:3100`, two Postgres — is
started from this repo's `docker-compose.yml` (step 3 below).

1. **Clone and install**

        uv sync

2. **Configure `.env`.** `cp .env.example .env`, then fill in the *Peta
   stack* section — ports, database passwords and JWT secrets for the
   gateway, Console and Postgres (generate each one with `openssl rand -hex
   24`). Leave `peta_owner_token`/`peta_api_token` as placeholders for now:
   they come from the Console you start in step 3.

3. **Start the Peta stack**:

        docker compose up -d postgres-core peta-core postgres-console peta-console

   The same `docker-compose.yml` also runs the Peta side itself — two
   Postgres, the Core gateway (`:3002`) and the Console (`:3100`) —
   mirroring the deploy script in the Peta Core checkout
   (`SETUP/deploy-peta-local.sh`). Name the services explicitly: a bare
   `docker compose up -d` also starts `pipelock`, which needs the listener
   token from step 6. First run: also `mkdir -p skills cloudflared`
   (bind-mount targets). If another Peta deployment is already running,
   stop it first — container names and ports `3002`/`3100`/`5434`/`5435`
   would collide. Wait until `peta-core` reports healthy (`docker ps`).

4. **Create the agent's only secret** — in the Console
   (`http://localhost:3100` → Access Tokens), fill `peta_owner_token` and
   `peta_api_token` into `.env`. The agent holds exactly one secret: the
   Peta access token. It never sees camera credentials — the gateway
   injects those into the spawned `rest-gateway` container at launch, so
   they never appear on the agent's command line, in its environment, or in
   `ps` output.

5. **Register the camera server and seed the vault**

        python register_camera_server.py

   On a cold start the script prompts for the camera base URL, username and
   password (hidden input), registers the RestApi server through Peta's Admin
   API, stores the credential in the vault, and grants per-tool permissions for
   both registered users. The password never touches disk.

6. **Start the Pipelock boundary** (recommended — the agent still works without
   it, but then its MCP traffic reaches Peta unscanned)

        openssl rand -hex 32 > pipelock/mcp-listener.token
        chmod 600 pipelock/mcp-listener.token
        docker compose up -d pipelock

   The listener token is the only secret here and it is gitignored. Verify with
   `docker compose ps` (expect `healthy`).

7. **Chat with the camera**

        uv run pipelock-peta-langgraph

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
  non-core findings only warn. Verified live with a synthetic key
  during integration testing.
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

The image also ships an HTTP/HTTPS egress proxy (`:8888`); this wiring
deliberately does **not** publish it. The agent's only remote traffic is the
gateway — already mediated on `:8889` — and localhost Ollama, so there is no
egress HTTP to scan, and a published proxy would be an open relay for local
processes. If you ever wire egress scanning for real, narrow `api_allowlist`
first: the generic-agent preset carries no localhost/gateway entries and would
break the agent's own calls.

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
