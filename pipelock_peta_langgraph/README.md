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
exactly one token either way. Two product features beyond the scan-and-log
core are enabled and live: `airlock` (per-session graduated quarantine —
soft at high threat, hard at critical, on the shipped 5/15-minute timers) and
`flight_recorder` with a generated signing key, so every verdict leaves a
redacted, tamper-evident receipt on a bind mount that survives container
recreation. The same `docker-compose.yml`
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
| `benchmarks/` | Wire-latency harness (`mcp_latency.py`) and plot renderer (`plot_latency.py`) for the boundary; see [Latency test bench](#latency-test-bench) |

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
  multi-step exfiltration, seed-phrase detection (12+ words,
  checksum-verified) for wallet-heist patterns — and `airlock` quarantine: a
  session that escalates is soft-quarantined (5 min) or hard-quarantined
  (15 min) even where the individual verdicts only warn.
- **An audit trail you can verify after the fact.** JSON logging of every
  verdict — allowed calls included — plus a live flight recorder: redacted,
  Ed25519-signed receipts on a bind mount, so the evidence chain survives
  container recreation and re-verifies offline.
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
- **Latency is a per-frame tax — measured, not theoretical.** ~12 ms p50 on
  `tools/list` (19.5 ms through the boundary vs 7.7 ms direct), growing to
  ~34 ms on a 1 KiB payload and ~134 ms at 16 KiB; see
  [Latency test bench](#latency-test-bench). Small for interactive agent
  turns, but every frame is scanned in both directions — measure your own
  traffic shape before scaling.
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
| `sentry` | `enabled: false` | Ships error/verdict telemetry to Sentry (DSN empty) | Wire up once a DSN exists — decide first whether verdict logs should leave the host at all |

`airlock` and `flight_recorder` left this table when they went live: the
quarantine runs on the shipped trigger/timer defaults, and the recorder's
`dir` + `signing_key_path` are set with a generated key (Setup step 6). One
production note remains: `reverse_proxy` / `ssrf.ip_allowlist` exist only as
comments — they are parsed as absent.

* __Airlock__ is the enforcement layer. Every message crossing between the LangGraph agent and the camera gateway passes through Pipelock's boundary, which scans both directions: credential detection (AWS keys, private keys, tokens), prompt-injection patterns, and per-session adaptive threat scoring. When a session starts behaving badly, the airlock escalates — warn → soft block → hard isolation. It's fail-closed by design: if it can't safely inspect a response, the response doesn't go out. Think of it as a security screening checkpoint that physically sits between your AI and your infrastructure.

* __Flight Recorder__ is the evidence layer. Every request, every block, every verdict is written into a chain signed with Ed25519. The private key never leaves the deployment, and the chain is verifiable offline — pipelock verify-receipt walks the whole chain and proves it wasn't tampered with, including across container restarts (we tested exactly that). If security asks "prove nothing bad got through and nobody altered the logs after the fact," this answers it without trusting anyone's word.
Airlock stops things. Flight Recorder proves what happened. You need both for the story to hold.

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

   The listener token is the only secret here and it is gitignored. The
   flight recorder also needs its Ed25519 receipt-signing key before first
   start — once per deployment, gitignored, and 0600-only (the loader
   rejects anything looser; the CLI writes that itself):

        mkdir -p pipelock/keys pipelock/recorder
        docker compose run --rm --no-deps \
          -v "$PWD/pipelock/keys:/keys" pipelock \
          signing key generate --purpose receipt-signing \
          --out /keys/flight-recorder-signing.json

   Verify with `docker compose ps` (expect `healthy`).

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

## Latency test bench

`benchmarks/mcp_latency.py` measures what the boundary actually costs on the
wire, against the same live gateway the agent uses — no mocks. Five cases,
interleaved sample-by-sample so drift hits both paths equally: `tools/list`,
a benign `tools/call` on the camera's read tool, the same call padded to
~1 KiB and ~16 KiB, and finally a call carrying a synthetic AWS key that the
credential floor must block. Each case runs on a fresh session pair, 30 timed
samples plus 3 unmeasured warmups per path. The blocked case runs last: DLP
blocks score the adaptive threat level, and a session that earned one could
carry that score into the clean cases.

The delta is *total wiring overhead* — listener auth, streamable-HTTP framing
and scanning — not pure scan time. The harness's 2026-12-18 run measured all
five cases cleanly, 30/30 samples per path:

| case | p50 pipelock | p50 direct | Δ p50 | p95 pipelock | p95 direct | Δ p95 |
|---|---|---|---|---|---|---|
| tools/list | 19.54 ms | 7.74 ms | +11.79 ms | 24.41 ms | 8.93 ms | +15.48 ms |
| benign tools/call | 42.44 ms | 19.67 ms | +22.77 ms | 47.15 ms | 24.08 ms | +23.07 ms |
| +1 KiB padding | 54.02 ms | 20.17 ms | +33.85 ms | 60.18 ms | 27.88 ms | +32.30 ms |
| +16 KiB padding | 155.85 ms | 21.60 ms | +134.25 ms | 176.41 ms | 25.59 ms | +150.82 ms |
| blocked (DLP) | 6.87 ms | 20.51 ms | −13.64 ms | 7.91 ms | 29.07 ms | −21.16 ms |

![MCP wire latency — Pipelock boundary vs direct gateway](./assets/pipelock_latency.png)

The blocked case is the sanity check: the boundary rejects the synthetic AWS
key before the camera is ever contacted, so it is *faster* than a direct call
that completes the round trip — and all 30 boundary samples carry the
`blocked:dlp` verdict. Overhead grows with payload size (roughly a 12 ms
wiring base plus a per-KiB scan cost), which is the scanning work showing up
honestly rather than hidden in the mean.

Three properties worth knowing before shipping the boundary, all observed in
the wild and now absorbed or documented:

- **Camera sleep/wake race.** The gateway puts the camera server to sleep
  after ~7 minutes idle; the first tool call after wake can come back as a
  garbled frame. Through the boundary the response scanner fails closed —
  reply withheld, session torn down; direct, the client rejects the
  malformed reply. Each camera case pre-warms both paths with one unmeasured
  call, retried with a settle pause, so the race burns off outside the
  measurement window.
- **Gateway rate limit, not a Pipelock lockout.** An earlier run's sustained
  429s turned out to be peta-core's per-user rate limit: Console-issued API
  tokens ship with `ratelimit=100` requests/min, and the bench's
  ~350-request run exceeded it mid-suite. The gateway's 429 replies are
  unparseable to the boundary's response scanner, which fails closed on each
  one (`block_class: infrastructure_error`) until the listener locks the
  client out. The bench user now carries `ratelimit=10000` (the Owner
  default); restore the stock limit via the Console if you prefer it and
  accept the lockout.
- **SSE side-channel noise.** The scanner also trips on the gateway's
  server→client SSE frames it cannot parse as MCP responses (~190 blocked
  frames per bench run, one withheld camera reply during wake). None of them
  touch a measured sample — every POST response parses — but the client logs
  a parse error per frame.

The first two are properties worth knowing before shipping the boundary:
fail-closed is the right default, but it converts one garbled frame into a
dead session, and an upstream 429 storm reads to the scanner exactly like a
malformed-protocol attack.

Reproduce:

    uv run python benchmarks/mcp_latency.py   # writes benchmarks/results/*.json
    uv run python benchmarks/plot_latency.py  # renders assets/pipelock_latency.png

Run it alone. The camera is real hardware behind a shared gateway: a
co-tenant container polling the camera at ~30 ms cadence was enough to
garble frames mid-run during integration. The harness is LLM-free and
read-only by construction — it only ever calls the camera's `get` tool, never
the gateway's private `set` tool.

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
