#!/usr/bin/env bash
# P2 live gate — CGI alarm -> agent investigates with a REAL snapshot ->
# bounded conclusion persisted. MISSION.md P2 acceptance, end to end:
#
#   real camera CGI injection -> real MQTT capture -> real rules ->
#   real Investigator (real model, real evidence tools, real images) ->
#   incidents.agent_report + audit_records in a COPY of the evidence
#   store. data/events.db is never touched.
#
# Requirements: camera on the LAN (.env), broker reachable, strata model
# endpoint up (MODEL_BASE_URL, default http://127.0.0.1:18600/v1).
# Usage: docs/probes/2026-12-19/p2_live_gate.sh
set -euo pipefail
cd /home/kentaro/Projects/rag-experiments/netops_iot_alarmserver_agent

# .env is the config source of truth; the CLIs load it themselves, we
# source it here for the CGI credentials used in STEP C. Never echo it.
set -a
# shellcheck disable=SC1091
source .env
set +a

GATE_DIR="${TMPDIR:-/tmp}/p2_gate_$$"
GATE_DB="$GATE_DIR/evidence.db"
mkdir -p "$GATE_DIR"
trap 'rm -rf "$GATE_DIR"' EXIT

GATE_START=$(date +%s)
CAPTURE_WINDOW="${CAPTURE_WINDOW:-40}"

echo "== P2 live gate: CGI alarm -> real agent -> bounded conclusion =="
echo "== gate db: $GATE_DB (copy of live store; live store untouched) =="

echo
echo "== STEP A: copy the live evidence store =="
cp data/events.db "$GATE_DB"

echo
echo "== STEP B: start the watcher against the COPY ($CAPTURE_WINDOW s window) =="
# DB_PATH is not in .env, so the export survives load_dotenv(override=True).
DB_PATH="$GATE_DB" .venv/bin/netops-alarm-watch --seconds "$CAPTURE_WINDOW" \
  > "$GATE_DIR/watch.log" 2>&1 &
WATCH_PID=$!
sleep 4  # let the subscription settle before firing the alarm

echo
echo "== STEP C: fire the CGI simulated detection (active=1, object=1) =="
HTTP=$(curl -s -o "$GATE_DIR/cgi_response.txt" -w '%{http_code}' --max-time 10 \
  -u "$CGI_USER:$CGI_PASSWORD" \
  "http://$CAMERA_HOST/param.cgi?cmd=testmqtt&active=1&object=1")
echo "CGI HTTP $HTTP: $(head -c 200 "$GATE_DIR/cgi_response.txt")"

echo
echo "== STEP D: capture window elapsing (watcher self-stops) =="
wait "$WATCH_PID" || true
echo "-- watcher log (tail) --"
tail -n 6 "$GATE_DIR/watch.log"

echo
echo "== STEP E: rules pass -> real Investigator -> real model (timeout 600s) =="
timeout 600 .venv/bin/netops-alarm-rules --once --db "$GATE_DB" \
  2>&1 | tee "$GATE_DIR/rules.log"

echo
echo "== STEP F: verification =="

# F1: the hard contract, checked in code: an incident opened from the
# gate-window events, a non-empty bounded conclusion, all five parts,
# and an audit trail.
.venv/bin/python - "$GATE_DB" "$GATE_START" <<'PYEOF'
import sqlite3
import sys

db, start = sys.argv[1], float(sys.argv[2])
conn = sqlite3.connect(db)

incidents = conn.execute(
    "SELECT id, rule, severity, status, agent_report "
    "FROM incidents WHERE created_ts >= ?",
    (start,),
).fetchall()
assert incidents, "GATE FAIL: no incident opened from the CGI alarm"

for inc_id, rule, sev, status, report in incidents:
    assert report, f"GATE FAIL: incident #{inc_id} has no agent_report"
    assert len(report) <= 4000, f"GATE FAIL: report is {len(report)} chars > 4000"
    for header in ("Finding:", "Evidence:", "Likely cause:", "Next checks:", "Unknowns:"):
        assert header in report, f"GATE FAIL: incident #{inc_id} missing section {header!r}"

inc_id, rule, sev, status, report = incidents[0]
audits = conn.execute(
    "SELECT COUNT(*) FROM audit_records WHERE ts >= ?", (start,)
).fetchone()[0]
assert audits >= 1, "GATE FAIL: no audit rows recorded"

print(
    f"GATE OK: incident #{inc_id} ({rule}/{sev}) persisted a bounded "
    f"{len(report)}-char five-part conclusion; {audits} audit row(s); "
    f"{len(incidents)} incident(s) investigated"
)
PYEOF

# F2: the multimodal path actually ran — the investigator logs how many
# real snapshots it attached.
if ! grep 'conclusion persisted' "$GATE_DIR/rules.log"; then
  echo "GATE FAIL: no 'conclusion persisted' line in the rules log —"
  echo "          investigation did not run, or logging is not configured"
  exit 1
fi
IMAGES=$(grep -o '[0-9]\+ images' "$GATE_DIR/rules.log" | grep -o '^[0-9]\+' | head -1)
if [ "${IMAGES:-0}" -lt 1 ]; then
  echo "GATE FAIL: investigator attached 0 snapshots — multimodal path not exercised"
  exit 1
fi
echo "multimodal OK: $IMAGES real snapshot(s) attached"

# F3: the human-readable trail.
echo
echo "-- incidents opened in the gate window --"
sqlite3 -header -column "$GATE_DB" \
  "SELECT id, rule, severity, status, match_count, dispatch_count
   FROM incidents WHERE created_ts >= $GATE_START;"
echo
echo "-- audit trail --"
sqlite3 -header -column "$GATE_DB" \
  "SELECT datetime(ts, 'unixepoch') AS ts, actor, tool, length(result) AS chars
   FROM audit_records WHERE ts >= $GATE_START;"
echo
echo "-- stored conclusion (first 600 chars) --"
sqlite3 "$GATE_DB" \
  "SELECT substr(agent_report, 1, 600) FROM incidents
   WHERE agent_report IS NOT NULL ORDER BY created_ts DESC LIMIT 1;"

echo
echo "== P2 GATE PASS =="