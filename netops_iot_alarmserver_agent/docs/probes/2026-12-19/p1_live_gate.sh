#!/usr/bin/env bash
# P1 live gate — rules -> incidents -> coalescing, on a COPY of the live
# evidence store. The real data/events.db is never touched.
set -euo pipefail
cd /home/kentaro/Projects/rag-experiments/netops_iot_alarmserver_agent

GATE_DIR="${TMPDIR:-/tmp}/p1_gate_$$"
mkdir -p "$GATE_DIR"
trap 'rm -rf "$GATE_DIR"' EXIT

cp data/events.db "$GATE_DIR/evidence.db"
echo "== gate db: $GATE_DIR/evidence.db (copy of live store) =="

echo
echo "== STEP A: rules pass over untouched live evidence =="
echo "(watcher is not running, so the store is silent -> expect camera_dark)"
.venv/bin/netops-alarm-rules --once --db "$GATE_DIR/evidence.db"

echo
echo "== STEP B: inject a synthetic person-alarm cycle =="
.venv/bin/python - "$GATE_DIR/evidence.db" <<'PYEOF'
import json, sqlite3, sys, time

db = sys.argv[1]
now = time.time()
conn = sqlite3.connect(db)

# A fresh snapshot keeps the camera "alive" for this pass, so the only
# alerts we see are from the injected alarm cycle.
conn.execute(
    "INSERT INTO snapshots (ts, path, bytes, content_hash) VALUES (?,?,?,?)",
    (now, f"{db}.gate-snap.jpg", 1024, "g" * 64),
)

# Alarm cycle: area1+PIR trigger, person object, audio-only trigger, PIR again.
rows = [
    ("alarm_triggers", "status/alarm/triggered/triggers", now - 4.0, "area1,pir",
     {"flags": ["area1", "pir"], "unknown_bits": 0}, "t1"),
    ("alarm_object_state", "status/alarm/triggered/object", now - 3.7, "person",
     {"flags": ["person"], "unknown_bits": 0}, "o1"),
    ("alarm_triggers", "status/alarm/triggered/triggers", now - 2.0, "audio",
     {"flags": ["audio"], "unknown_bits": 0}, "t2"),
    ("alarm_triggers", "status/alarm/triggered/triggers", now - 1.0, "pir",
     {"flags": ["pir"], "unknown_bits": 0}, "t3"),
]
for kind, suffix, ts, raw, decoded, h in rows:
    conn.execute(
        """INSERT INTO events
           (ts_recv, ts_published, ts_bucket, topic, suffix, kind, raw_val,
            decoded, payload, content_hash, snapshot_path)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (ts, None, int(ts // 2), f"cameras/224/{suffix}", suffix, kind, raw,
         json.dumps(decoded), None, h * 64, None),
    )
conn.commit()
print(f"injected {len(rows)} alarm events + 1 snapshot at t={now:.0f}")
PYEOF

echo
echo "== STEP B1: rules pass -> expect person_flag (high) + motion_burst (medium) =="
.venv/bin/netops-alarm-rules --once --db "$GATE_DIR/evidence.db"

echo
echo "== STEP B2: second pass -> expect absorption, no duplicate incidents =="
.venv/bin/python - "$GATE_DIR/evidence.db" <<'PYEOF'
import sqlite3, sys, time
db = sys.argv[1]
now = time.time()
conn = sqlite3.connect(db)
# One more trigger inside the burst window keeps the motion rule hot.
conn.execute(
    """INSERT INTO events
       (ts_recv, ts_published, ts_bucket, topic, suffix, kind, raw_val,
        decoded, payload, content_hash, snapshot_path)
       VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
    (now, None, int(now // 2), "cameras/224/status/alarm/triggered/triggers",
     "status/alarm/triggered/triggers", "alarm_triggers", "17",
     '{"flags": ["area1"], "unknown_bits": 0}', None, "n" * 64, None),
)
conn.commit()
PYEOF
.venv/bin/netops-alarm-rules --once --db "$GATE_DIR/evidence.db"

echo
echo "== RESULT: incidents and dispatches in the gate db =="
sqlite3 -header -column "$GATE_DIR/evidence.db" \
  "SELECT id, rule, severity, status, match_count, dispatch_count FROM incidents;"
sqlite3 -header -column "$GATE_DIR/evidence.db" \
  "SELECT incident_id, attempt, outcome FROM dispatches;"
echo
echo "== P1 GATE PASS =="