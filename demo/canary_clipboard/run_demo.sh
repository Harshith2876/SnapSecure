#!/usr/bin/env bash
# Canary clipboard trap - live demo runner (localhost only).
#
# Brings up SnapSecure with `python run.py` (the single entrypoint: it runs the
# web app AND the clipboard honeypot in one process, sharing one trap registry),
# plants a canary on the clipboard, runs the simulated scraper, then prints the
# tripped canary from the trap's incident log. Stops SnapSecure at the end.
#
# Usage:  bash demo/canary_clipboard/run_demo.sh
#
# NOTE: run this on a desktop session (the plant/scraper use the real clipboard,
# and run.py starts the Windows clipboard guard). Everything stays on 127.0.0.1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
BASE="http://127.0.0.1:5000"           # run.py always serves on 5000
PY=".venv/Scripts/python.exe"
[ -x "$PY" ] || PY=".venv/bin/python"
[ -x "$PY" ] || PY="python"

echo "== 1/5  Starting SnapSecure (python run.py) =="
"$PY" run.py >/tmp/snapsecure_run_demo.log 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  curl -sf "${BASE}/" >/dev/null 2>&1 && break
  sleep 0.5
done
echo "   SnapSecure up (pid ${SERVER_PID}); trap endpoints live at ${BASE}/internal/trap/*"

echo "== 2/5  Planting a canary on the clipboard (user: alice) =="
"$PY" -m demo.canary_clipboard.plant --user-id alice --server "${BASE}"

echo "== 3/5  Running the simulated clipboard scraper (the attacker) =="
"$PY" -m demo.canary_clipboard.scraper_demo --target "${BASE}/internal/trap/submit"

echo "== 4/5  What the trap caught (incident log) =="
curl -s "${BASE}/internal/trap/incidents"
echo

echo "== 5/5  Done. Stopping SnapSecure. =="
# stops via the EXIT trap
