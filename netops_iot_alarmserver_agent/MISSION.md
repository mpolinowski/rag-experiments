# MISSION — netops_iot_alarmserver_agent

> PoC #2 in the NetOps agent family (see `../netops_agent`, commit `c6638cd`).
> First application: a **passive** log stream (nginx access logs, offset polling).
> This one: an **active push** source — an INSTAR IP camera's alarm server publishing
> to its built-in Mosquitto broker over MQTT.
>
> The point is not the camera. The point is proving that the build pattern (the seams)
> generalizes across source types while the agent-facing contract stays identical:
> capture → normalize → store → rules-in-code → incidents → fail-closed dispatch →
> multimodal investigator → enforced tools → bounded audit.

## Purpose

Build a standalone watcher that subscribes to the camera's MQTT alarm feed, decodes
events **in code**, persists everything, and escalates incidents to a multimodal
LangGraph investigator that can gather visual evidence and decide on **bounded**
camera actuation. The agent decides; the tool layer enforces the limits.

**Success = one live demo:** CGI-simulate motion → watcher records → incident opens →
agent investigates (bitmask + YOLO array + a snapshot it pulled itself) → agent acts
within limits → decision written to the incident DB.

## Ground truth — probed on live hardware, 2026-12-19

Every API claim below was verified against the real camera today (raw logs preserved
in `docs/probes/2026-12-19/`). This table is the contract; the parser is built from it.

| # | Fact | Detail | Evidence |
|---|------|--------|----------|
| 1 | Broker | The camera runs Mosquitto itself: `192.168.2.224:1883`, MQTT credentials in `.env` (`$MQTT_USER`/`$MQTT_PASSWORD`). HTTP CGI uses **separate** basic-auth, also in `.env` (`$CGI_USER`/`$CGI_PASSWORD`). **P4:** broker host decoupled from the camera — `$MQTT_BROKER` names any broker on the network (empty = the camera's own Mosquitto). | live pub/sub + CGI |
| 2 | Topic layout | Prefix `cameras/224/`. State under `status/…`, commands at bare paths (`alarm/pushalarm`, `alarm/triggered/objects/manual`, `smarthome/mqtt/snapinterval`). | registry + live |
| 3 | `status/alarm/triggered/triggers` (APIv2) | **Bitmask**: Area1=1, Area2=2, Area3=4, Area4=8, Area5=256, Area6=512, Area7=1024, Area8=2048, PIR=16, Input=32, Audio=64, Manual=128. Wiki table arithmetically confirmed live for 1, 8, 16, 64, 128. The doc's "Area6 & Audio = 567" row is a **typo** (512+64=576) → decode bitwise, never build a lookup dict from the doc table. | live probes + wiki |
| 4 | `status/alarm/triggered` (APIv1) | Coarse signal only: `0`=idle, `1`=alarm, `99`=manual push (pushalarm → 99 with triggers=128). During CGI test injection it can echo scenario ids 1–10 — a test artifact, not real operation. Authoritative signal is `triggers`. | live |
| 5 | `status/alarm/triggered/object` | **Bitmask**: person=1, vehicle=2, animal=4, `0`=none (7 = all three). TASK.md's earlier `{"val":"4"}` = animal. | live (4 scenarios) |
| 6 | `status/alarm/triggered/objects` | Raw YOLO output: 8-slot array of `{class, confidence, x, y, w, h}`; classes seen: person/animal/none; unused slots padded `none`/0.0. | live + TASK.md |
| 7 | CGI test injection | `GET /param.cgi?cmd=testmqtt&active=N&object=M` — **`active` is a scenario id (1–10), not a bitmask**: 1=Area1, 6=Audio, 7=Area1+PIR, 10=Area4+PIR (each verified to produce the matching `triggers` value). `object` is the object bitmask. | live (all 4 TASK.md examples) |
| 8 | Manual object detection | Pub `alarm/triggered/objects/manual` `{"val":"movingobjects"}` → result array on `status/alarm/triggered/objects/manual`. Verified: person @ 0.97 in TASK.md example; all-`none` on our empty scene. | live |
| 9 | Snapshots | `status/task/photoseries/snap/base64` → `{"val":"data:image/jpeg;base64,…"}`, ~25 KB/frame at current settings. `status/smarthome/mqtt/snapinterval` is retained, currently `10`; settable 1–60 via `smarthome/mqtt/snapinterval`. | live |
| 10 | Retained state | Config/state topics are retained (snapinterval, schedules, push config). Alarm state topics become retained (`val:"0"`) after the first alarm cycle — a fresh subscriber gets current state immediately. **Transitions during an outage are still lost → log the gap.** | live retained-check |
| 11 | Heartbeat | The camera periodically republishes some state (`status/alarm/actions/mute/state/*` observed every ~15–20 s). The snapshot topic at 10 s intervals is a second, cheaper liveness signal. | live capture |
| 12 | Actuation echoes | Manual detection produced secondary state republishes (the prior scenario re-announced itself). Watcher must be idempotent and **absorb actuation-induced echoes** — they must not re-open incidents. | live |
| 13 | Device clock | Camera OSD timestamp was ~7 h off from local time → **stamp events at broker receive time**, never trust device/payload time. | live |
| 14 | Multimodal path | Strata endpoint serves `qwen4-35b-a3b-balanced` with `input_modalities: ["text","image"]`. Verified end-to-end: a real camera snapshot sent as an image content block returned a correct scene description ("empty indoor stairwell, no people"). | live probe |
| 15 | Device cooldown | `smarthome/alarmserver/interval` `[0,600]` throttles alarm requests device-side → **silence ≠ resolution**. | registry (not re-probed) |
| 16 | Shared broker / multi-camera | INSTAR cameras act as broker **or** client. Verified live 2026-12-19 with a second unit: it connects **as a client** to the original camera's broker and publishes under its own `cameras/<id>/…` prefix, authenticating with the **same single MQTT login**. Production = **one broker + cameras as clients** → MQTT auth is global (one `MQTT_USER`/`MQTT_PASSWORD`), never per-camera; per-camera HTTP CGI basic-auth is separate and also lives in `.env`. | live pub/sub + CGI |

### Reproduction commands (trusted contract — verified on live hardware)

Credentials live in `.env` (gitignored; template: `.env.sample`). Load them before
running the commands below:

```bash
set -a; source .env; set +a
```

```bash
# Manual alarm push (→ triggers=128, triggered=99)
mosquitto_pub -h 192.168.2.224 -p 1883 -u "$MQTT_USER" -P "$MQTT_PASSWORD" \
  -t "cameras/224/alarm/pushalarm" -m '{"val":"1"}'

# Watch the alarm state topics
mosquitto_sub -h 192.168.2.224 -p 1883 -u "$MQTT_USER" -P "$MQTT_PASSWORD" \
  -t "cameras/224/status/alarm/triggered/triggers"

# CGI-simulated detections (scenario id + object bitmask)
curl -u "$CGI_USER:$CGI_PASSWORD" 'http://192.168.2.224/param.cgi?cmd=testmqtt&active=1&object=1'   # Area1 + Person
curl -u "$CGI_USER:$CGI_PASSWORD" 'http://192.168.2.224/param.cgi?cmd=testmqtt&active=7&object=7'   # Area1+PIR + Person/Animal/Vehicle
curl -u "$CGI_USER:$CGI_PASSWORD" 'http://192.168.2.224/param.cgi?cmd=testmqtt&active=10&object=2'  # Area4+PIR + Vehicle
curl -u "$CGI_USER:$CGI_PASSWORD" 'http://192.168.2.224/param.cgi?cmd=testmqtt&active=6&object=0'   # Audio only

# Manual object detection on the current scene
mosquitto_pub -h 192.168.2.224 -p 1883 -u "$MQTT_USER" -P "$MQTT_PASSWORD" \
  -t "cameras/224/alarm/triggered/objects/manual" -m '{"val":"movingobjects"}'

# Snapshot cadence: read current (retained), set 1–60, restore after use
mosquitto_sub -h 192.168.2.224 -p 1883 -u "$MQTT_USER" -P "$MQTT_PASSWORD" \
  -t "cameras/224/status/smarthome/mqtt/snapinterval"
```

## Architecture

```
Camera (built-in Mosquitto :1883)
   │  MQTT QoS1 — cameras/224/status/alarm/#, …/task/photoseries/snap/base64,
   │             …/smarthome/mqtt/snapinterval, LWT topic
   ▼
capture.py ──── paho subscriber: reconnect + retained resync + receive-time stamping
   │            + dedupe (QoS1 redeliveries) + snapshot ring buffer (latest 6 frames)
   ▼
parser.py ───── pydantic AlarmEvent: bitwise trigger decode, object bitmask decode,
   │            YOLO array parse (whitelisted classes, bounded strings)
   ▼
store.py ────── SQLite: events (keep ALL), incidents, dispatches, snapshots,
   │            actuations, audit_records. Idempotent upserts.
   ▼
rules.py ────── code rules over store windows → open/close incidents
   ▼
dispatcher.py ─ fail-closed: timeout → requeue → 3 strikes → needs_human. Never drop.
   ▼
agent.py ────── LangGraph investigator (multimodal, same model as the assistant)
   │   ├── mcp_evidence.py   READ:  get_incident, list_recent_events, list_cameras,
   │   │                     get_detection_result, get_snapshots
   │   ├── mcp_actuation.py  WRITE: request_snapshot_burst, run_manual_detection,
   │   │                     resolve_incident  — lease + rate limit + hard ceilings
   │   └── bridge.py         in-process MCP→LangChain tool bridge; fenced results
   ▼
report.py ───── bounded five-part conclusion → audit_records (≤ 4000 chars)
```

**Ported from `netops_agent` unchanged in spirit:** store shape, coalescing +
post-resolution suppression, fail-closed dispatcher, `<untrusted-data>` fencing,
five-part bounded conclusion, offline/`-m live` test split, rules-in-code, bridge.
**New in this build:** MQTT capture reliability (resync/dedupe/heartbeat/LWT),
bitwise decoding, visual evidence path, enforced actuation.

## Modules

Mirrors `netops_agent` naming so the seams stay recognizable across applications.

| Module | Responsibility | Key decisions |
|--------|----------------|---------------|
| `config.py` | env-driven config | broker host/port/user/pass, camera prefix, CGI auth, model + base_url, limits (burst size, rate ceilings, snapshot ring size) |
| `capture.py` | paho-mqtt subscriber | subscribe `cameras/<id>/status/alarm/#` + snap topic + snapinterval state + configured LWT topic; on reconnect: retained replay gives current state, log the outage gap; stamp `receive_ts` at broker receipt; dedupe identical (topic, val) within a short window; snapshot ring buffer (latest 6 frames mirrored to disk, ~150 KB bounded) |
| `parser.py` | wire format → pydantic | `decode_triggers(val) → list[TriggerFlag]` (bitwise, one bit per flag, matched-flag list emitted); `decode_object(val) → list[ObjectClass]`; `parse_objects_array(val) → list[DetectedObject]` (class whitelist: person/animal/vehicle/none, confidence clamped 0–1, bbox ints); `AlarmEvent(camera_id, topic, raw, decoded, receive_ts)` |
| `store.py` | SQLite persistence | keep every event, discard only wake-ups; idempotent upsert key (topic, raw_val, receive_ts bucket); actuation + audit tables |
| `rules.py` | code rules | pure functions over store windows; never prompt the model |
| `incidents.py` | coalescing | one open incident per (camera_id, rule) within the window key |
| `dispatcher.py` | fail-closed dispatch | port: timeout → requeue → 3 strikes → `needs_human` |
| `agent.py` + `prompts.py` | LangGraph investigator | system prompt with fencing rules; tool calls via MCP servers |
| `mcp_evidence.py` | read-only evidence tools | narrow surface, no generic SQL |
| `mcp_actuation.py` | enforced actuation tools | see Tool surface |
| `bridge.py` | in-process MCP→LangChain tool bridge | port from the reference: fresh in-process client per call, `<untrusted-data>` fencing on tool results; no HTTP/SSE surface — the watcher/rules processes are the only runtime |
| `report.py` | conclusions | five-part bounded artifact, ≤ 4000 chars |
| `main.py` | entry points | `netops-alarm-watch` (capture loop), `netops-alarm-rules` (rules→dispatch→investigate loop; actuation tools bridged in-process). `netops-alarm-evidence-mcp` and `netops-alarm-calibrate` are separate scripts in `pyproject.toml` |

Dependencies: mirror `netops_agent`'s set (`fastmcp`, `langchain`,
`langchain-openai`, `langgraph`, `pydantic`, `pyyaml`, `python-dotenv`) **plus
`paho-mqtt`**. Pin at P0.

## Data model

```sql
events(id, ts_recv, ts_published, ts_bucket, topic, suffix, kind, raw_val,
       decoded, payload, content_hash, snapshot_path)        -- keep ALL; dedupe via
                                                              UNIQUE(topic, content_hash, ts_bucket)
parse_errors(id, ts_recv, topic, payload)                    -- fail closed: nothing vanishes
snapshots(id, ts, camera_id, path, bytes, content_hash)      -- ring frames on disk;
                                                              camera_id stamped since P4
incidents(id, rule, camera_id, severity, status, created_ts, updated_ts,
          detail, match_count, dispatch_count, agent_report, resolution, resolved_ts)
                                                              -- open|investigating|resolved|needs_human
dispatches(id, incident_id, ts, attempt, outcome, detail)
actuations(id, ts, incident_id, camera_id, tool, arguments, granted, result, limit_name)
                                                              -- granted + limit_name record every
                                                              -- allowed OR rejected attempt
audit_records(id, ts, actor, tool, arguments, result)        -- five-part, ≤ 4000 chars
```

Snapshots land on disk under `data/snapshots/` as a bounded **count-based ring**
(the latest N frames; eviction is count-based, not age-based pruning — answering
TASK.md's open question: **yes, save to disk, store path + camera_id in DB**). The
ring gives pre-alarm context for free; bursts give agent-requested high-cadence
frames. The agent attaches decoded images as image content blocks — never base64
in tool results or prompts.

## Rules (code, not prompts) — v1

1. **motion_burst** — ≥ N trigger events within W seconds for one camera → incident.
   Direct port of `rate_burst`; window key = (camera_id, rule).
2. **person_flag** — `triggers` includes any area/PIR **and** object bitmask includes
   person → immediate priority incident (person + visual evidence = investigate now).
3. **camera_dark** — no snapshot for 3× snapinterval **and** no alarm events, or LWT
   fires → offline incident. Uses the 10 s snapshot stream as the liveness heartbeat.
4. **Post-resolution suppression** (dispatcher-side, ported): one burst = one dispatch
   per rule; actuation echoes (fact #12) are absorbed, never re-open an incident.

Audio-only events (triggers=64, object=0) count toward motion_burst but don't open
person_flag incidents.

## MCP tool surface

### Evidence (read-only)

- `get_incident(incident_id)` → full context: events, decoded flags, YOLO arrays, snapshot paths
- `list_recent_events(camera_id, minutes)` → bounded event window
- `get_detection_result(incident_id)` → latest manual/auto object-detection array
- `get_snapshots(incident_id)` → paths only (≤ 8 frames in the incident's visual window, scoped to the incident's camera); the agent attaches them as images
- `list_cameras()` → the calibrated fleet: id, mqtt_id, neighbours, heading

### Actuation (the agent decides; the tool layer enforces)

| Tool | Enforcement |
|------|-------------|
| `request_snapshot_burst(count ≤ 5, interval 1–60 s, camera_id?)` | **lease**: one burst in flight per camera (TTL-bounded); sets `snapinterval`, collects N frames **scoped to the target camera**, **restores the previous interval in `finally`** (device state is borrowed, never owned); rate limit: max 2 bursts per (incident, camera) per hour; `camera_id` aims a burst at a fleet neighbour (logical `CAM_2` or MQTT `155` id) |
| `run_manual_detection()` | **lease**: once per incident; secondary state echoes absorbed by capture, not re-dispatched |
| `resolve_incident(decision, notes)` | decision enum: `notify_supervisor` \| `resolved` \| `false_alarm` \| `needs_human`; writes the bounded conclusion + closes the incident |

Every actuation attempt — allowed **or rejected** — is written to `actuations` with
the reason. Rejection is a normal, logged outcome, not an error. Limits live in
`config.py` (hard ceilings), never in prompt text.

## Reliability & trust

- **Untrusted publisher boundary:** anyone on the LAN can publish to the camera's
  broker. Every payload is fenced in `<untrusted-data>` wrappers before reaching the
  model; parser whitelists classes and bounds all strings; raw values stay in the
  store, never in prompts unframed.
- **Receive-time stamping** (fact #13): the device clock is wrong; the broker's
  receipt time is the truth.
- **Retained resync + gap logging** (fact #10): on reconnect, retained replay restores
  current state; the outage window is logged as a gap, not silently ignored.
- **Dedupe + echo absorption** (facts #10, #12): QoS1 redeliveries and actuation
  echoes are idempotently absorbed.
- **Cooldown awareness** (fact #15): the parser/rules never read device silence as
  resolution; only explicit `val:"0"` transitions or the agent's decision close an alarm.
- **Bounded everything:** conclusion ≤ 4000 chars, ring ≤ 6 frames, snapshot retention
  7 days, bursts ≤ 5 frames, dispatch ≤ 3 attempts.

## Test strategy

- **Offline suite (default, CI):** recorded MQTT fixtures (today's capture logs are
  the seed fixtures in `docs/probes/`), fake clock, in-memory SQLite. **No network,
  no hardware, no LLM.** Bitmask decode tests include the 567-typo regression
  (decoder must handle any value correctly) plus a property test:
  `decode(encode(flags)) == flags`. Enforcement tests assert every rejection path
  in `mcp_actuation` (lease held, rate exceeded, out-of-range args).
- **`-m live`:** hardware probes (CGI injection → expected `triggers`), multimodal
  check through the strata endpoint with the stored snapshot fixture. Gated on
  `CAMERA_HOST` env; never runs in CI.
- The suite grows, it never regresses.

## Phases & acceptance gates

| Phase | Scope | Gate |
|-------|-------|------|
| **P0** | scaffold, config, capture + parser on recorded fixtures, snapshot ring buffer | offline tests green; 5-min live capture smoke → events in store |
| **P1** | store, rules, incidents, dispatcher | CGI-injected alarm opens exactly one incident; suppression holds; stub-hung agent → requeue → `needs_human` |
| **P2** | investigator + evidence MCP + multimodal path | live end-to-end: CGI alarm → agent investigates with a real snapshot → bounded conclusion persisted |
| **P3** | actuation MCP with enforcement | agent requests a burst; second burst rejected + logged; device interval restored; decision recorded |
| **P4** *(optional)* | multi-camera reasoning | `cameras.json` calibration (floor plan → positions/ids/neighbors); vicinity rediscovery via `list_cameras` + camera-scoped bursts; global broker auth + `camera_id` routing | floor plan → `cameras.json`; agent re-discovers subject on a neighbor; concurrent burst to a distinct camera allowed + logged; capture-side N-prefix routing **deferred** (see below) |

## P4 — multi-camera reasoning & floor-plan calibration *(built 2026-12-19)*

A second INSTAR unit was verified live on **2026-12-19**: it connects **as an MQTT
client** to the original camera's broker and publishes under its own `cameras/<id>/…`
prefix, authenticating with the **same single broker login**. INSTAR cameras can be
broker *or* client; the production topology is **one broker + every camera a client**,
so MQTT auth is global (one `MQTT_USER`/`MQTT_PASSWORD`), never per-camera.

### The idea

Hand the agent a **floor plan** of where the cameras sit; it reasons about their
relative positions so that after an alarm on one camera it can **re-discover the
subject on nearby cameras** — the cross-camera follow-up a script can't do.

### Calibration model — `cameras.json` (never raw pixels at runtime)

Distill the plan **once** into `cameras.json` (gitignored; installation-specific):

```jsonc
{
  "schema_version": 1,
  "floorplan": "docs/floorplan/Floor_Plan1.jpg",
  "calibrated_at": "2026-12-19",
  "image_px": [1920, 1080],            // normalizes coordinates
  "cameras": [{
    "id": "CAM_1",                     // logical id used in events, tools, env
    "mqtt_id": "224",                  // broker topic id: cameras/<mqtt_id>/…
    "position_norm": [0.72, 0.38],     // x,y ÷ image_px → resolution-independent
    "heading_deg": 270,                // lens direction; tiebreaker only, never a gate
    "fov_deg": 90,                     // assumed unless the camera reports it
    "neighbors": ["CAM_2"],            // derived below; stored so runtime is a lookup
    "provenance": "user_confirmed"     // auto_extracted | user_confirmed
  }]
}
```

Inject a **summary** (id, mqtt_id, neighbors, heading) into the agent context; expose
full geometry (coverage polygons) through a tool, not the prompt.

### Vicinity — nearest neighbors by normalized pixel distance (PoC, no ML)

1. Normalize each camera's `(x, y)` by `image_px` → unit-square coords, so a re-scan at
   a different resolution doesn't shift distances.
2. Pairwise Euclidean distance between normalized positions.
3. **Cutoff:** keep the nearest N neighbors; drop anything farther than
   `neighbor_cutoff` (e.g. normalized distance > 0.35). Store the result in `neighbors`.

Pure arithmetic — no model, no training. **Production** replaces this with
**user-defined camera groups** (zones/rooms), which scales past the cutoff heuristic.

### Rediscovery flow (the payoff)

Alarm on `CAM_X` + snapshot →

1. Read `CAM_X`'s `neighbors` from `cameras.json`.
2. If the snapshot suggests motion, **rank neighbors by heading** (tiebreaker only —
   heading from one frame is unreliable, never a hard gate). Otherwise treat all equally.
3. `request_snapshot_burst` to the top neighbor(s) within the cutoff → re-identify the
   subject → continue the investigation across cameras.

A neighbor that is dark/offline (the `camera_dark` rule already exists) is skipped or
escalates to `needs_human`; never stall.

### Credentials — agent scaffolds, user fills (agent never touches a password)

1. Agent extracts cameras → writes draft `cameras.json`, an **annotated result PNG**
   (cones + ids over the plan), and a `.env` skeleton with **empty** per-camera slots.
2. User reviews the PNG (confirms which physical camera is which `id`), fills in `.env`.
   The agent **validates** required vars exist and maps `id → var names`; it never types
   or echoes a secret.

Per-camera, camera-first naming (globs cleanly): `CAM_<n>_IP`, `CAM_<n>_HTTP_USER`,
`CAM_<n>_HTTP_PASSWORD`, `CAM_<n>_MQTT_ID`. The broker login stays global
`MQTT_BROKER/PORT/USER/PASSWORD` (empty `MQTT_BROKER` → the camera's own host).
Legacy single-camera `.env` (`CAMERA_HOST`, `CGI_USER`,
…) still works as `CAM_1` so the P0–P3 PoC doesn't break.

### camera_id routing — as built (capture-side N-prefix routing deferred)

- `camera_id` on `snapshots` arrived **via migration**, not pre-existing schema: the
  capture layer stamps every frame with its own MQTT id, and every camera-scoped read
  (`snapshots_since`, `snapshots_in_window`) filters on it. Legacy NULL-camera rows
  survive the migration but are excluded from scoped reads — an unattributable frame
  is never evidence for a burst.
- `capture.py` subscribes to **its own camera's** prefix only; topics outside the
  prefix are rejected at parse. **One broker connection, N prefixes in one process
  is deferred** — it touches capture wiring, parse gating, and the test fleet, and
  single-camera operation doesn't need it.
- Evidence tools return `camera_id`; **`list_cameras()`** is built (id, mqtt_id,
  neighbors, heading).
- Actuation tools are camera-scoped: bursts target any fleet camera (logical `CAM_2`
  or MQTT `155`), and frame collection is scoped to the target camera.

### Enforcement — as built (real code, not config)

Lease and rate budget are **per camera**, not per incident: one burst in flight per
camera (TTL-bounded, so a hung burst can't lock the fleet), max 2 bursts per
(incident, camera) per hour. Concurrent bursts from one incident to distinct cameras
are therefore allowed and logged. Ceilings stay in `config.py` (`burst_max_frames`,
`burst_max_per_hour`, `burst_lease_ttl_s`, `burst_wait_max_s`), never in prompt
text.

### Calibration review is mandatory

Auto-extraction from a hand-drawn plan is error-prone — this session misread small plan
symbols, and only a marked-vs-unmarked diff gave a trustworthy answer. Flow: agent draft
→ **user confirms positions + headings via the PNG** → user fills credentials → agent
validates. Stamp `provenance` so the agent knows when to distrust geometry.

### Floor-plan input — how to provide it

> Promoted into `README.md` §2a ("Create a floor plan") — keep both in sync when
> calibration lessons change.

What makes a floor plan the agent can actually reason over (learned calibrating
`Floor_Plan1.jpg`):

- **Format:** clean raster plan (PNG/JPG), **≥ 1920 px wide**; markers must survive
  downscaling.
- **Markers distinct from the plan's own symbols.** The trap: small black triangles in
  the original artwork were indistinguishable from camera marks. Use a style/colour the
  base plan never uses.
- **Label every marker with its id as text** (`CAM_1`, …) — text is the most reliable
  extraction anchor, far better than glyph orientation. Done in `Floor_Plan1.jpg`
  ("Cam 1"/"Cam 2" labels, 2026-12-19) — future extractions anchor on those.
- **Body + cone shape** conveys heading (like `Floor_Plan_Cam.jpg`); a labeled dot
  suffices if only position matters.
- **Ship an unmarked control copy** (their `Floor_Plan_Template.jpg`). Diffing
  marked-vs-unmarked cleanly separates added cameras from original artwork — this is
  what resolved the triangles.
- **Avoid tiny markers** that merge into linework (≤ ~20 px vanished at scan scale).
- **Scale bar** (optional): without dimensions you get routing ("CAM_2 is west"), not
  timing ("~4 s"). Fine for rediscovery.
- **Keep it current:** recalibrate when a camera moves.
- **Fallbacks:** unmarked plan + a verbal room list, or a hand-edited `cameras.json`.

## Out of scope (PoC)

Auth hardening (PoC credentials in env, per "something secure later"), production
broker/TLS, retention policies beyond the ring, HA, any HTTP/SSE serve or chat UI
(there is none — the watcher/rules processes are the only runtime), multi-camera
correlation, capture-side N-prefix routing.