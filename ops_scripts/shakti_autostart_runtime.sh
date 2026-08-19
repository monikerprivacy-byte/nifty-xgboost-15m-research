#!/usr/bin/env bash
set -euo pipefail

ROOT="/Users/shakti/shakti_project"
LOG="${ROOT}/logs/shakti_autostart_runtime.log"
PATH="/Users/shakti/shakti_project/venv/bin:/Users/shakti/bin:/Library/Frameworks/Python.framework/Versions/3.10/bin:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export PATH

mkdir -p "${ROOT}/logs" "${ROOT}/research_output"

log() {
  printf '%s %s\n' "$(date -Iseconds)" "$*" >> "${LOG}"
}

running_pattern() {
  local pattern="$1"
  ps -axo command= | grep -E "${pattern}" | grep -v '[g]rep -E' | grep -v 'autostart_runtime.sh' >/dev/null 2>&1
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

start_telegram_gateway_if_needed() {
  if running_pattern "hermes_cli.main gateway run"; then
    log "telegram_gateway=already_running"
    return 0
  fi
  if launchctl print "gui/$(id -u)/ai.hermes.gateway" >/dev/null 2>&1; then
    launchctl kickstart -k "gui/$(id -u)/ai.hermes.gateway" >/dev/null 2>&1 || true
    sleep 2
  fi
  if running_pattern "hermes_cli.main gateway run"; then
    log "telegram_gateway=started_by_launchd"
  else
    log "telegram_gateway=not_running_launchd_unavailable"
  fi
}

start_live_gateway_if_needed() {
  if running_pattern "uvicorn live_gateway:app"; then
    log "live_gateway=already_running"
    return 0
  fi
  /usr/bin/screen -wipe >/dev/null 2>&1 || true
  /usr/bin/screen -dmS shakti_gateway sh -c \
    "cd '${ROOT}' && env HOST=127.0.0.1 PORT=8900 AUTO_KILL_PORT=1 LIVE_SNAPSHOT_ROLLUP_ENABLED=0 /bin/bash ./run_live_gateway.sh > ./logs/live_gateway_screen_8900.out 2>&1"
  sleep 5
  if running_pattern "uvicorn live_gateway:app"; then
    log "live_gateway=started_screen"
  else
    log "live_gateway=start_failed"
    return 1
  fi
}

start_loop_if_needed() {
  if loop_running; then
    log "hermes_loop=already_running"
    return 0
  fi
  /usr/bin/screen -wipe >/dev/null 2>&1 || true
  /usr/bin/screen -dmS shakti_loop sh -c \
    "cd '${ROOT}' && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 SHAKTI_APPLE_POLICY_ENABLED=1 SHAKTI_DUCKDB_MEMORY_LIMIT=3GB python3 -u hermes_1min_loop.py > ./research_output/loop_1min_screen.out 2>&1"
  sleep 3
  if running_pattern "hermes_1min_loop.py"; then
    log "hermes_loop=started_screen"
  else
    log "hermes_loop=start_failed"
    return 1
  fi
}

main() {
  log "autostart_begin"
  start_telegram_gateway_if_needed || true
  start_live_gateway_if_needed
  start_loop_if_needed
  log "autostart_done"
}

main "$@"
