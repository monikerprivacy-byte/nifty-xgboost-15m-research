#!/usr/bin/env bash
set -euo pipefail

ROOT="/Users/shakti/shakti_project"
LOG="${ROOT}/logs/shakti_loop_watchdog.log"
PATH="/Users/shakti/shakti_project/venv/bin:/Users/shakti/bin:/Library/Frameworks/Python.framework/Versions/3.10/bin:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export PATH

mkdir -p "${ROOT}/logs"

log() {
  printf '%s %s\n' "$(date -Iseconds)" "$*" >> "${LOG}"
}

loop_running() {
  local pid=""
  if [[ -s "${ROOT}/.hermes_1min_loop.pid" ]]; then
    pid="$(tr -dc '0-9' < "${ROOT}/.hermes_1min_loop.pid")"
  fi
  [[ -n "${pid}" ]] || return 1
  kill -0 "${pid}" 2>/dev/null || return 1
  ps -p "${pid}" -o command= | grep -q '[h]ermes_1min_loop.py'
}

# Step 1: Check heartbeat staleness
heartbeat_file="${ROOT}/.hermes_loop_heartbeat"
loop_dead=false

if [[ -f "${heartbeat_file}" ]]; then
  heartbeat_ts="$(cat "${heartbeat_file}")"
  if [[ -n "${heartbeat_ts}" ]]; then
    heartbeat_epoch="$(date -j -f "%Y-%m-%dT%H:%M:%S" "${heartbeat_ts%.*}" +%s 2>/dev/null || echo "0")"
    now_epoch="$(date +%s)"
    age=$(( now_epoch - heartbeat_epoch ))
    if [[ ${age} -gt 360 ]]; then
      log "heartbeat_stale: age=${age}s (max 360s)"
      loop_dead=true
    fi
  else
    loop_dead=true
  fi
else
  log "heartbeat_file_missing"
  loop_dead=true
fi

# Step 2: Verify via PID
if ${loop_dead}; then
  if loop_running; then
    log "heartbeat_dead_but_process_alive — updating heartbeat"
    date -Iseconds > "${heartbeat_file}"
    loop_dead=false
  fi
fi

# Step 3: Restart if dead
if ${loop_dead}; then
  log "loop_dead — starting recovery"
  /usr/bin/screen -wipe >/dev/null 2>&1 || true
  /usr/bin/screen -dmS shakti_loop sh -c \
    "cd '${ROOT}' && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 SHAKTI_APPLE_POLICY_ENABLED=1 SHAKTI_DUCKDB_MEMORY_LIMIT=3GB python3 -u hermes_1min_loop.py > ./research_output/loop_1min_screen.out 2>&1"
  sleep 3
  if loop_running; then
    log "loop_recovered"
    date -Iseconds > "${heartbeat_file}"
  else
    log "loop_recovery_failed"
  fi
fi
