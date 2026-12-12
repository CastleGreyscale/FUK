#!/bin/bash
# Pod-side safety net: terminate this pod after a long idle, but never while
# results are still on it.
#
# The workstation normally stops the pod (Pod panel → Stop, or its idle
# auto-stop). This covers the case where the workstation can't: it crashed, lost
# its connection, or was closed with a pod still running.
#
# Idle means, for FUK_POD_IDLE_MIN minutes (default 90, 0 disables):
#   - no SSH connection (the workstation's bridge keeps one open while it runs)
#   - no generation, task, LoRA training or dataset build running in FUK
#     (downloads alone don't count)
#
# Never terminates while any generation folder under the mirrored home has a
# metadata.json but neither .pulled (the bridge brought it back) nor
# .from_local (it was an input sent from the workstation). Likewise a dataset
# image, or a LoRA output folder with a loss.csv, newer than its .pulled. Work
# made directly in the pod's UI counts as not collected, so it holds the pod
# until pulled.
#
# Uses the RUNPOD_POD_ID / RUNPOD_API_KEY RunPod puts in every pod.
set -uo pipefail

W="${FUK_WORKSPACE:-/workspace/fuk}"
[ -f "$W/.pod_env" ] && { set -a; . "$W/.pod_env"; set +a; }
LIMIT_MIN="${FUK_POD_IDLE_MIN:-90}"

log() { echo "[watchdog $(date +%H:%M:%S)] $*"; }

if [ "$LIMIT_MIN" = "0" ]; then
    log "disabled (FUK_POD_IDLE_MIN=0)"
    exit 0
fi
if [ -z "${RUNPOD_POD_ID:-}" ] || [ -z "${RUNPOD_API_KEY:-}" ]; then
    log "RUNPOD_POD_ID / RUNPOD_API_KEY not set — can't terminate this pod, so not watching"
    exit 0
fi
log "watching: terminate after ${LIMIT_MIN} idle min, never with uncollected results"

busy() {
    # SSH sessions, including the workstation bridge's persistent one.
    [ "$(ss -Htn state established '( sport = :22 )' 2>/dev/null | wc -l)" -gt 0 ] && return 0
    curl -s -m 5 localhost:8000/api/status | grep -qE '"status":"(queued|running)"' && return 0
    curl -s -m 5 localhost:8000/api/training/status | grep -q '"running":true' && return 0
    curl -s -m 5 localhost:8000/api/dataset/list | grep -qE '"status":"(queued|running)"' && return 0
    # Downloads alone don't count: a throttled one can crawl for hours, and the
    # weights can always be fetched again. A job waiting on one is in /api/status.
    return 1
}

uncollected() {
    find "$W/home" -name metadata.json -path '*/cache/*' 2>/dev/null | while read -r meta; do
        d="$(dirname "$meta")"
        [ -e "$d/.pulled" ] || [ -e "$d/.from_local" ] || echo "$d"
    done
    # Dataset images and trained LoRAs: a rerun or a new run rewrites the file,
    # so an older .pulled doesn't count.
    { find "$W/home" -path '*/lora_datasets/*/generated/*/generated.png' 2>/dev/null
      find "$W/models/loras" -maxdepth 2 -name loss.csv 2>/dev/null; } | while read -r f; do
        d="$(dirname "$f")"
        [ -e "$d/.pulled" ] && ! [ "$f" -nt "$d/.pulled" ] || echo "$d"
    done
}

terminate() {
    local code
    code="$(curl -s -o /dev/null -w '%{http_code}' -m 30 -X DELETE \
        -H "Authorization: Bearer $RUNPOD_API_KEY" \
        "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID")"
    case "$code" in 200|202|204) return 0 ;; esac
    # Older API, in case the pod's injected key isn't accepted by v2.
    curl -s -m 30 -X POST -H 'Content-Type: application/json' \
        "https://api.runpod.io/graphql?api_key=$RUNPOD_API_KEY" \
        -d "{\"query\":\"mutation { podTerminate(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) }\"}" \
        | grep -qv '"errors"'
}

idle_since=$(date +%s)
warned_uncollected=""
while true; do
    sleep 60
    if busy; then
        idle_since=$(date +%s)
        continue
    fi
    idle_min=$(( ($(date +%s) - idle_since) / 60 ))
    [ "$idle_min" -lt "$LIMIT_MIN" ] && continue

    left="$(uncollected)"
    if [ -n "$left" ]; then
        if [ "$left" != "$warned_uncollected" ]; then
            log "idle ${idle_min} min but NOT terminating — results not yet collected:"
            echo "$left" | sed 's/^/    /'
            warned_uncollected="$left"
        fi
        continue
    fi

    log "idle ${idle_min} min, nothing left to collect — terminating pod $RUNPOD_POD_ID"
    if terminate; then
        log "terminate requested"
        exit 0
    fi
    log "terminate request failed; will retry in 10 min"
    idle_since=$(( $(date +%s) - (LIMIT_MIN - 10) * 60 ))
done
