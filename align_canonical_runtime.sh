#!/usr/bin/env bash
set -euo pipefail

CANONICAL_ROOT="${SHAKTI_CANONICAL_ROOT:-/Users/shakti/shakti_project}"
FOREIGN_ROOT="${SHAKTI_FOREIGN_ROOT:-/Volumes/Untitled/shakti xgboost with 15m}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8900}"
RESTART_GATEWAY="${RESTART_GATEWAY:-1}"
ROLLUP_WATCH_SEC="${LIVE_SNAPSHOT_ROLLUP_WATCH_SEC:-300}"

kill_matches() {
  local pattern="${1:-}"
  [[ -n "${pattern}" ]] || return 0
  local pids
  pids="$(ps -ax -o pid=,command= | awk -v pat="${pattern}" 'index($0, pat) > 0 {print $1}')"
  [[ -n "${pids}" ]] || return 0
  while IFS= read -r pid; do
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    kill -15 "${pid}" >/dev/null 2>&1 || true
  done <<< "${pids}"
  sleep 1
  while IFS= read -r pid; do
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    kill -0 "${pid}" >/dev/null 2>&1 || continue
    kill -9 "${pid}" >/dev/null 2>&1 || true
  done <<< "${pids}"
}

echo "Stopping foreign-root live gateway processes under ${FOREIGN_ROOT}"
kill_matches "${FOREIGN_ROOT}/run_market_mode.sh"
kill_matches "${FOREIGN_ROOT}/run_live_gateway.sh"
kill_matches "${FOREIGN_ROOT}/utils/live_snapshot_rollup.py"
kill_matches "uvicorn live_gateway:app --host ${HOST} --port ${PORT}"

if [[ "${RESTART_GATEWAY}" == "1" ]]; then
  echo "Starting canonical market mode from ${CANONICAL_ROOT}"
  cd "${CANONICAL_ROOT}"
  nohup env \
    HOST="${HOST}" \
    PORT="${PORT}" \
    AUTO_KILL_PORT=1 \
    LIVE_SNAPSHOT_ROLLUP_WATCH_SEC="${ROLLUP_WATCH_SEC}" \
    /bin/bash "${CANONICAL_ROOT}/run_market_mode.sh" \
    > "${CANONICAL_ROOT}/logs/market_mode_start.out" 2>&1 &
  echo $! > "${CANONICAL_ROOT}/logs/market_mode_start.pid"
  sleep 4
fi

echo "Done."
