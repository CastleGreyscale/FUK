#!/bin/bash
# Start model downloads through FUK's own Models-tab API, then follow them.
#
#   prefetch.sh ltx2 ltx2:loras tool:ltx_hdr
#   prefetch.sh                  # start nothing, just follow running jobs
#
#   <model_key>         a models.json entry (POST /api/models/manage/<key>/download)
#   <model_key>:loras   its add-on LoRAs   (POST .../<key>/loras/download)
#   tool:<key>          a tool's weights   (POST .../tools/<key>/download)
#
# Going through the server rather than download_models.py means the same
# component patterns, HF/ModelScope fallback and LoRA placement as the UI, and
# the jobs show up in the Models panel while they run.
set -uo pipefail

API=http://localhost:8000/api/models/manage

for _ in $(seq 1 120); do
    curl -s -m 2 localhost:8000/health > /dev/null && break
    sleep 2
done
if ! curl -s -m 2 localhost:8000/health > /dev/null; then
    echo "[prefetch] server never came up — nothing started"
    exit 1
fi

for item in "$@"; do
    case "$item" in
        tool:*)  url="$API/tools/${item#tool:}/download" ;;
        *:loras) url="$API/${item%:loras}/loras/download" ;;
        *)       url="$API/$item/download" ;;
    esac
    # The download routes are queued as background threads; starting them all
    # at once lets small LoRA jobs finish while the base model is still coming.
    resp="$(curl -s -m 30 -X POST -H 'Content-Type: application/json' -d '{}' "$url")"
    echo "[prefetch] $item → $resp"
done

# One line per job: model status completed/total [current file or error].
# Exit code: 0 all finished, 1 something still running, 2 couldn't read the list.
# Kept free of quote characters bash would have to escape: this whole program
# sits inside a single-quoted string.
JOBS_PY='
import json, sys, time
try:
    jobs = json.load(sys.stdin).get("jobs", [])
except Exception as exc:
    print("[prefetch] could not read job list:", exc)
    sys.exit(2)
stamp = time.strftime("%H:%M:%S")
for j in jobs:
    extra = j.get("current") or j.get("error") or ", ".join(map(str, j.get("failed") or []))
    print("[prefetch]", stamp, str(j.get("model")) + ":", j.get("status"),
          "%s/%s" % (j.get("completed"), j.get("total")), extra or "")
if not jobs:
    print("[prefetch] no download jobs on this server")
sys.exit(1 if any(j.get("status") == "running" for j in jobs) else 0)
'

echo "[prefetch] following jobs (GET $API/jobs)"
read_errors=0
while true; do
    curl -s -m 10 "$API/jobs" | python3 -c "$JOBS_PY"
    case $? in
        0) echo "[prefetch] all jobs finished"; break ;;
        2) read_errors=$((read_errors + 1))
           # The server restarting (fukpod restart) also lands here; give it time.
           if [ "$read_errors" -ge 10 ]; then
               echo "[prefetch] giving up following — the downloads may still be running"
               exit 1
           fi ;;
        *) read_errors=0 ;;
    esac
    sleep 30
done
