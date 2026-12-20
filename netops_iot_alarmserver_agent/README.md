# NetOps IoT Alarmserver Agent

**Event-driven agentic architecture for IoT security.** An INSTAR camera alarm feed — MQTT push, not polling — that a **multimodal AI agent** investigates with real evidence: decoded sensor bitmasks, YOLO object arrays, and live snapshot frames. Deterministic rules decide *whether* an incident exists; the agent decides *what it means* and may take **bounded, audited actions**.

This is a deliberate step up from its predecessor in the NetOps family (`netops_agent`, PoC #1): that watcher was **passive** — a tool that read webserver logs and polled at intervals, notifying the agent only after something happened. This application replaces polling with a true **event-driven pipeline**: cameras push alarm events over MQTT the moment they fire, and every payload flows through a nine-seam machine — **capture → normalize → store → rules → incidents → dispatch → investigate → act → audit** — into an **extended investigation loop** where a LangGraph agent reasons over multimodal evidence before deciding.

What it demonstrates, in recruiter terms:

- **Event-driven agentic architecture** — active push ingestion (MQTT QoS1, retained state, Last-Will-Testament liveness) instead of interval polling
- **Multimodal agent orchestration** — LangGraph + tool calling over an OpenAI-compatible vision model; snapshots ride the image channel, never the prompt text
- **Model Context Protocol (MCP)** — read-only evidence servers and an enforced actuation server, bridged in-process to the agent
- **Rules in code, verdicts by the model** — escalation conditions are pure, testable functions; the LLM never decides whether an incident exists
- **Fail-closed dispatch & human-in-the-loop escalation** — timeout → requeue → 3 strikes → `needs_human`; nothing is silently dropped
- **Bounded actuation** — leases, rate limits, hard ceilings, `finally`-guaranteed device-state restore; every attempt logged, allowed *or* rejected
- **Trust boundaries & prompt-injection fencing** — anyone on the LAN can publish to this feed; every untrusted string reaches the model inside `<untrusted-data>` wrappers
- **Observability & audit trail** — seven SQLite tables, idempotent ingestion, bounded five-part conclusions persisted as artifacts
- **Verifier-first engineering** — 297 offline tests (recorded MQTT fixtures, fake clock, in-memory SQLite — no hardware, no LLM), plus live-hardware probing against real INSTAR cameras

![NetOps IoT Alarmserver Agent](./docs/netops_iot_alarmserver_agent_architecture.png)

## What this app actually does

Follow the diagram left to right; every step maps to a module in `src/`.

**1. Capture — the cameras push, we never poll.** Each INSTAR camera connects as an MQTT client to a shared broker (`$MQTT_BROKER` — the broker is decoupled from any single camera) and publishes under `cameras/<mqtt_id>/…`: alarm trigger bitmasks, YOLO object arrays, base64 snapshots, heartbeats, and a Last-Will-Testament. `capture.py` (`AlarmWatcher`) subscribes with QoS1, resyncs retained state on reconnect, dedupes redeliveries, logs outage gaps, and stamps everything with **receive time** — the device clock ran ~7 h off, so the receipt time is the only truth. Snapshots land in a bounded ring (`data/snapshots/`, latest 6) for pre-incident context.

**2. Normalize — decode the wire, not the docs.** `parser.py` decodes the trigger bitmask structurally (the INSTAR wiki's combined-trigger table contains an arithmetic error — 567 vs the correct 576 — so the wire is the truth, property-tested), whitelists YOLO classes, and produces a pydantic `AlarmEvent`. Anything unparseable fails closed into `parse_errors` — it never crashes the loop and never gets invented.

**3. Store — keep every event, discard only wake-ups.** `store.py` writes to `data/events.db` (SQLite): `events`, `snapshots`, `incidents`, `dispatches`, `actuations`, `audit_records`, `parse_errors`. Idempotent upserts mean QoS1 redeliveries and actuation echoes can never double-count. History is cheap; missing evidence is fatal.

**4. Rules — deterministic, pure functions.** `rules.py` evaluates store windows: `motion_burst` (≥3 triggers in 120 s), `person_flag` (area/PIR trigger × `person` object bitmask → priority; audio-only triggers never qualify), and `camera_dark` (no life signal for 3× snapshot interval, or a recent LWT — silence is a signal, a camera that said goodbye is a different incident than one that went quiet). Rules are **code, not prompts**: testable, versioned, and impossible to prompt-inject into existence.

**5. Incidents — coalesce, suppress, don't spam.** `incidents.py` keeps one open incident per (camera, rule). Resolved incidents also absorb late echoes, so one motion burst produces exactly one investigation — including after the agent has already resolved it.

**6. Dispatch — fail closed.** `dispatcher.py` hands the incident to the agent with a timeout; a hung or exploding agent is requeued, and after 3 strikes the incident goes to `needs_human`. A daemon-thread timeout worker exists because a blocking invoke can't be interrupted. Every dispatch attempt lands in `dispatches`.

**7. Investigate — the extended loop.** `agent.py` builds a LangGraph agent (`create_agent` + `ChatOpenAI`) that receives the incident report, the decoded evidence, the camera-fleet summary (`cameras.json`: positions, headings, neighbors — so a subject rediscovered at a different camera is recognized, not re-reported from scratch), and up to 3 snapshot frames **as image content blocks** — base64 never touches the prompt text. The agent pulls what it still needs through evidence tools, then commits to a bounded five-part conclusion: summary, evidence, likely cause, action taken, follow-up.

**8. Act — the agent decides, the tool layer enforces.** Two MCP servers back the loop. `mcp_evidence.py` is a narrow read-only surface (`get_incident`, `list_recent_events`, `list_cameras`, `get_detection_result`, `get_snapshots`) — it cannot write. `mcp_actuation.py` is the only write path: `request_snapshot_burst` (leased — one in flight per incident, ≤5 frames, ≤2/hour per camera, snapshot interval restored in `finally` no matter what), `run_manual_detection` (once per incident), and `resolve_incident` with a fixed decision enum (`notify_supervisor | resolved | false_alarm | needs_human`). Leases, ceilings, and rejections are enforced in the tool, not requested from the model — and every attempt, allowed or rejected, is written to `actuations` with a reason. Rejection is a normal outcome, not an error.

**9. Audit — conclusions are artifacts.** The agent's conclusion (≤4000 chars, five parts) is persisted to `audit_records`. An unverdictable conclusion doesn't count: if the agent can't produce the artifact, the incident stays open and escalates to a human.

The write-back wire at the top of the diagram closes the circle: the actuation server's MQTT commands and HTTP CGI calls reach the cameras — the same untrusted boundary the whole pipeline fences at the front.

## Setup

### Prerequisites

- **Python ≥ 3.14** and [uv](https://docs.astral.sh/uv/)
- An **OpenAI-compatible, vision-capable model endpoint** (the agent needs image input to investigate snapshots)
- An **MQTT broker** reachable by your cameras — any broker works; in the PoC every camera connects as a client to one shared broker
- **INSTAR cameras** publishing the alarm feed (the PoC was built and live-verified against two real cameras)

### 1. Clone and install

```bash
git clone <this repo>
cd netops_iot_alarmserver_agent
uv sync            # creates .venv, installs all deps
```

### 2. Teach the agent your camera fleet — floor-plan calibration

**Do this before the first run.** The agent can't reason about *which* camera saw *what*, or recognize a subject that moves between cameras, without a fleet model. The flow is: you provide a floor plan → the agent analyzes it → calibration generates the fleet model and the `.env` skeleton → you fill in the credentials.

**a. Create a floor plan.** A clean raster (PNG/JPG, ≥1920 px wide) of where your cameras sit. Lessons learned calibrating a real plan:

- Mark each camera with a style/color the base plan's own artwork never uses (small black triangles in the original plan were indistinguishable from camera marks)
- **Label every marker with its id as text** (`CAM_1`, …) — text labels are the most reliable extraction anchor
- Use a body + cone shape to convey heading (a labeled dot is fine if only position matters); avoid markers ≤20 px that merge into linework
- Ship an **unmarked control copy** of the plan — diffing marked-vs-unmarked cleanly separates added cameras from original artwork
- Include a **scale bar** if you want distance reasoning: without known dimensions you get routing ("CAM_2 is west"), not timing ("~4 s") — fine for rediscovery either way
- **No usable plan?** Fall back to a verbal room list (which rooms each camera covers) or hand-edit `data/cameras.json` — the calibration tool also accepts a hand-written draft JSON
- Recalibrate whenever a camera moves


![Floorplan Annotation](./docs/Floorplan_Annotation.png)

**b. Have the agent analyze it.** Hand the floor plan to your vision-capable agent (the screenshot above shows the RAW floorplan with camera locations on the left and the one processed by the agent on the right) and have it extract the camera markers into a draft JSON:

```json
{"cameras": [{"id": "CAM_1", "mqtt_id": "155", "x_px": 1234, "y_px": 567,
              "heading_deg": 270, "fov_deg": 90}]}
```

**c. Run calibration** (deterministic — no model call needed for this step):

```bash
uv run netops-alarm-calibrate docs/floorplan/YourPlan.jpg draft.json --out-dir data
```

This produces three artifacts in `data/`:

- `cameras.json` — the normalized fleet model (positions, headings, FOVs, computed neighbors, provenance stamp)
- `cameras.env` — a credential skeleton with **empty** `CAM_<n>_*` slots
- `YourPlan_calibrated.png` — the plan annotated with extracted cones and ids, for your review

**d. Review the annotated PNG — this step is mandatory.** Auto-extraction from hand-drawn plans is error-prone (a calibration session misread small plan symbols; only a marked-vs-unmarked diff gave a trustworthy answer). Confirm positions and headings against the annotated PNG before trusting the geometry.

**e. Fill out the `.env`.** Merge `data/cameras.env` into a `.env` file at the project root (gitignored) and fill in your installation's values:

```bash
# global MQTT broker (one login shared by every camera)
MQTT_BROKER=192.168.x.x        # any broker on your network; empty falls back to CAM_1_IP
MQTT_PORT=1883
MQTT_USER=...
MQTT_PASSWORD=***

# one block per camera
CAM_1_IP=192.168.x.x           # camera IP address
CAM_1_HTTP_USER=...            # camera admin login (HTTP CGI)
CAM_1_HTTP_PASSWORD=***
CAM_1_MQTT_ID=155              # camera's MQTT client id on the broker
CAM_2_IP=...                   # ...and so on for every camera

# model endpoint (defaults point at a local OpenAI-compatible server)
MODEL_ID=qwen4-35b-a3b-balanced
MODEL_BASE_URL=http://127.0.0.1:18600/v1
MODEL_API_KEY=***
```

The agent only validates that required vars exist — it never types, echoes, or stores a secret. Legacy single-camera keys (`CAMERA_HOST`, `CGI_USER`, `CGI_PASSWORD`, `CAMERA_ID`) still resolve as `CAM_1`, so a one-camera install works without the `CAM_n_` prefix.

### 3. Run it

```bash
uv run netops-alarm-watch      # capture + rules + dispatch loop — the main event
```

`.env` at the project root is the configuration source of truth (loaded with `override=True` so a stale shell export can't silently win — that failure mode looks exactly like "broker says not authorised").

Other entry points:

| Command | What it does |
|---|---|
| `uv run netops-alarm-watch` | Full pipeline: MQTT capture → rules → dispatch → agent |
| `uv run netops-alarm-rules` | Rules + dispatch pass over already-stored events (no capture) |
| `uv run netops-alarm-evidence-mcp` | The read-only evidence MCP server over stdio |
| `uv run netops-alarm-calibrate` | Floor-plan calibration (see step 2 above) |

### 4. Tests

```bash
uv run pytest        # offline suite: recorded MQTT fixtures, fake clock, in-memory SQLite
                     # no network, no hardware, no LLM — 297 tests
uv run pytest -m live   # live probes: real camera, broker, and model endpoint (env-gated)
```

The offline suite is the default and the contract: it grows, it never regresses. Live tests are deselected unless explicitly requested, because they touch real devices.

## Notes & limitations (PoC scope)

- Credentials live in env/`.env` only — no secret handling beyond validation (production auth hardening, TLS, and a hardened broker are out of scope)
- No retention policies beyond the snapshot ring; no HA; no UI
- Multi-camera *correlation* (one subject across cameras in a single incident) is not implemented — rediscovery via fleet neighbors is
- The actuation surface is deliberately small: snapshot bursts, one manual detection, and resolution decisions. Blocking a camera, WAF-style bans, and restarts stay with humans, by design
