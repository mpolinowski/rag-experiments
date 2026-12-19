# NetOps Agent — AI-powered log analysis with a deterministic rules engine and a LangGraph investigator

**Passive network-traffic monitoring as an agentic AI system: nginx log capture → SQLite evidence store → deterministic rules engine → fail-closed dispatch → a LangGraph AI agent that investigates security events over MCP tools and records audited outcomes.**

The original proof-of-concept of the **NetOps family** — and the foundation its event-driven sibling builds on. `netops_agent` is deliberately **passive**: a watcher that reads webserver logs via offset polling and notifies the agent when a rule fires. That simplicity is the point — it proves the core thesis of the whole family with the smallest possible surface: **rules are code, verdicts are the model's**. No prompt can invent an incident; no incident can escape the audit trail. The successor ([`netops_iot_alarmserver_agent`](../netops_iot_alarmserver_agent/README.md), PoC #2) replaces the polling with an event-driven MQTT pipeline, adds multimodal evidence and enforced actuation — but every seam you see here is the same machine, running.

Built on the patterns from the `how-to-build-test-specialize-an-agent` skill (NetOps module) and `rag_for_invoices` (FastMCP + LangGraph on a local model endpoint).

What it demonstrates, in recruiter terms:

- **Agentic AI / LLM agent orchestration** — LangGraph `create_agent` with a real tool-calling loop over an OpenAI-compatible local endpoint
- **Model Context Protocol (MCP)** — two servers: a narrow read-only evidence surface and an idempotent, audited actions surface; bridged in-process to the agent *and* exposed over stdio for external MCP clients
- **Deterministic rules engine** — escalation conditions are pure windowed predicates; the LLM is explicitly **not** the detector
- **Evidence-driven investigation** — conclusions must cite database rows the agent actually queried; the same trigger branches on evidence (3 requests from an IP = noise; 300 requests over 40 paths = active scanner)
- **Fail-closed dispatch & human-in-the-loop design** — timeouts requeue, nothing is silently dropped; the agent can resolve or escalate, never block — IP bans, WAF rules, and restarts stay with humans, by design
- **Prompt-injection fencing** — every untrusted string (log line, path, status) reaches the model inside `<untrusted-data>` wrappers
- **Observability & audit trail** — every request, incident state change, and agent action persisted in SQLite
- **Verifier-first engineering** — 66 offline tests with injectable seams at every layer (fake log source, pure rule functions, fake agents including hanging and exploding ones); live-verified against a real model: it queried all four evidence tools, split verdicts across two concurrent incidents, and suppression held with exactly 2 dispatches

```
docker nginx (json log_format)
   │  offset polling (docker logs --since, persisted token, 1s overlap, dedup)
   ▼
parser ──fail closed──▶ parse_errors table
   │ every request stored (quiet history included)
   ▼
SQLite evidence store (events / incidents / actions)
   │
   ▼
rule engine (pure windowed predicates — the model is NOT the detector)
   │ rate_burst · path_scan · error_burst · auth_probe
   │ no trigger: sleep          trigger: coalesce → incident
   ▼
dispatcher (synchronous agent.invoke under a timeout, fail closed)
   │  pydantic IncidentReport as HumanMessage
   ▼
LangGraph investigator agent (same model as the supervising assistant)
   │  pulls evidence via narrow read-only MCP tools
   │  get_ip_history · get_event_summary · get_incident · recent_events
   ▼
records outcome via the actions MCP server (resolve / escalate — audited)
```

![NetOps Agent architecture — passive log capture, deterministic rule engine, and LangGraph AI investigator over MCP tools](./netops_agent_architecture.png)

## The design in one paragraph

The watcher stores **every** request and discards only wake-ups, never
events. Rules are deterministic code over windowed aggregates — an LLM
never decides whether traffic is interesting. When a rule fires, the
watcher opens (or absorbs) an incident and dispatches the agent with a
prepared pydantic report. The agent's reason to exist is the database:
the same trigger branches on evidence — first sighting with 3 requests
is noise, first sighting with 300 requests over 40 paths is an active
scanner. Its conclusions must cite rows it actually queried, in the
five-part format (Finding / Evidence / Likely cause / Next checks /
Unknowns), and it can only record outcomes — never block IPs.

## What actually happens, step by step

Follow the pipeline top to bottom; every step maps to a module in `src/`.

**1. Capture — passive by design.** `capture.py` polls `docker logs --since` with a persisted offset token: a 1 s overlap between polls, dedup on replay, no wall-clock rewinds. Quiet history is stored too — gaps are gaps, not replays. The polling is the one deliberately simple seam in the family; the event-driven successor swaps it for MQTT push without changing anything downstream.

**2. Parse — fail closed.** `parser.py` turns each nginx JSON access-log line into an event; a malformed line lands in `parse_errors`, never crashes the loop, never gets invented.

**3. Store — keep every request.** `store.py` writes to `data/netops.db` (SQLite): `events`, `incidents` (state machine), `actions` (audit), `parse_errors`. Idempotent by construction — the offset token and dedup make redeliveries harmless.

**4. Rules — code, not prompts.** `rules.py` evaluates windowed aggregates: `rate_burst` (too many requests too fast), `path_scan` (≥15 distinct paths in 60 s — the classic scanner signature), `error_burst`, `auth_probe`. Pure functions over event lists, each with a catch-case string baked in. No trigger → sleep; trigger → coalesce into an incident.

**5. Dispatch — fail closed.** `dispatcher.py` invokes the agent synchronously under a timeout; a hung or exploding agent requeues instead of blocking the watcher. The agent's input is a pydantic `IncidentReport` (v2) wrapped as a `HumanMessage` — a typed contract, not a string dump.

**6. Investigate — the evidence decides.** The LangGraph agent queries the store through four read-only MCP tools (`get_ip_history`, `get_event_summary`, `get_incident`, `recent_events`) and must cite the rows it actually queried in its five-part conclusion. It cannot act on the world — only on the record.

**7. Act — audited, bounded, idempotent.** Outcomes go through the actions MCP server: `resolve_incident` or `escalate_incident`, both idempotent, both written to the `actions` table with actor and result. The agent records decisions; humans execute consequences.

## Model

The agent uses the **same model the supervising assistant runs on**
(same hardware constraint): `qwen4-35b-a3b-balanced` at
`http://127.0.0.1:18600/v1` (OpenAI-compatible). Override via
`NETOPS_MODEL_ID` / `NETOPS_MODEL_BASE_URL` (plus `NETOPS_MODEL_API_KEY`,
`_TEMPERATURE` (0.1), `_TIMEOUT_S`, `_MAX_RETRIES`, `_MAX_TOKENS`). It is a reasoning model:
`max_tokens` defaults to 8192 because reasoning content consumes the
budget before answer tokens — a small budget returns `content: ""`
with `finish_reason: "length"`.

## Run it

```bash
# 1. traffic source
cd docker && docker compose up -d

# 2. install
uv sync

# 3. watcher (foreground; Ctrl-C to stop)
uv run netops-watch

# 4. simulate a scanner from another shell
for i in $(seq 1 20); do
  curl -s -o /dev/null "http://localhost:8080/probe$i"
done
curl -s -o /dev/null http://localhost:8080/.env
curl -s -o /dev/null http://localhost:8080/admin
```

The watcher stores all 23 rows, fires `path_scan` (≥15 distinct paths
in 60s), and dispatches the agent with the incident report. Watch the
watcher's stdout for `dispatched incident N`.

Inspect the evidence afterwards:

```bash
sqlite3 data/netops.db 'SELECT id, rule, ip, status, match_count FROM incidents;'
sqlite3 data/netops.db 'SELECT tool, actor, result FROM actions;'
sqlite3 data/netops.db 'SELECT COUNT(*) FROM events;'
```

## MCP servers (standalone)

The same tool implementations run over stdio for external MCP clients
(e.g. Hermes):

```bash
uv run netops-evidence-mcp   # read-only evidence tools
uv run netops-actions-mcp    # resolve/escalate, audited
```

## Tests

```bash
uv run pytest            # 66-test offline suite (no Docker, no LLM)
uv run pytest -m live    # Docker/LLM-dependent tests (deselected by default)
```

Every layer has a seam: the watcher runs against a `FakeLogSource`,
rules are pure functions over event lists, the dispatcher runs against
fake agents (including hanging and exploding ones), and the MCP tools
are tested through the real in-process bridge.

## Layout

| File | Role |
|---|---|
| `src/netops_agent/capture.py` | offset-polling log source (docker logs), injectable |
| `src/netops_agent/parser.py` | nginx JSON log line → event, fail closed |
| `src/netops_agent/store.py` | SQLite: events, incidents (state machine), actions audit |
| `src/netops_agent/rules.py` | pure windowed predicates + per-rule catch-case strings |
| `src/netops_agent/report.py` | pydantic v2 IncidentReport (the agent's input contract) |
| `src/netops_agent/watcher.py` | poll → store → rules → wake or sleep; `run_once` is the test seam |
| `src/netops_agent/dispatcher.py` | synchronous agent.invoke under timeout; fail closed |
| `src/netops_agent/agent.py` | ChatOpenAI → local endpoint; LangGraph `create_agent` |
| `src/netops_agent/bridge.py` | in-process FastMCP → LangChain StructuredTool (+ untrusted-data fences) |
| `src/netops_agent/mcp_evidence.py` | read-only evidence MCP server |
| `src/netops_agent/mcp_actions.py` | resolve/escalate MCP server (idempotent, audited) |
| `docker/` | nginx with `log_format json`, compose file |

## The NetOps family

| | PoC #1 — this repo | PoC #2 — [`netops_iot_alarmserver_agent`](../netops_iot_alarmserver_agent/README.md) |
|---|---|---|
| Trigger model | **Passive** — offset-polling webserver logs | **Event-driven** — cameras push over MQTT (QoS1, retained state, LWT) |
| Evidence modality | Text (decoded log events) | **Multimodal** — decoded bitmasks + YOLO arrays + snapshot images |
| Actuation | None — record outcomes only | **Bounded** — leased snapshot bursts, enforced ceilings, every attempt audited |
| Trust boundary | Single log file you own | Anyone on the LAN can publish → strongest fencing of the two |
| Shared machine | capture → parse → store → rules → incidents → dispatch → investigate → audit — **identical in both** | |

## Known limitations (PoC scope)

- Single container, single watcher process; no queue between watcher
  and dispatcher (synchronous invoke with timeout instead).
- Docker log polling loses lines during watcher downtime (wall-clock
  token never rewinds; a gap is a gap, not a replay).
- The actions server records outcomes only — IP blocking, WAF rules,
  and service restarts stay with humans, by design.
- Tool-calling through the local endpoint is verified by the live test,
  not by the offline suite.
