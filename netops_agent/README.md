# netops_agent — PoC: traffic capture → evidence store → rule engine → agent escalation

A proof-of-concept netops agent stack, built on the patterns from
`how-to-build-test-specialize-an-agent` (netops module) and
`rag_for_invoices` (FastMCP + LangGraph on a local model endpoint).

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

## Model

The agent uses the **same model the supervising assistant runs on**
(same hardware constraint): `qwen4-35b-a3b-balanced` at
`http://127.0.0.1:18600/v1` (OpenAI-compatible). Override via
`NETOPS_MODEL_ID` / `NETOPS_MODEL_BASE_URL`. It is a reasoning model:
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
uv run pytest            # full offline suite (no Docker, no LLM)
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

## Known limitations (PoC scope)

- Single container, single watcher process; no queue between watcher
  and dispatcher (synchronous invoke with timeout instead).
- Docker log polling loses lines during watcher downtime (wall-clock
  token never rewinds; a gap is a gap, not a replay).
- The actions server records outcomes only — IP blocking, WAF rules,
  and service restarts stay with humans, by design.
- Tool-calling through the local endpoint is verified by the live test,
  not by the offline suite.