#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

LOG_DIR="${ROOT_DIR}/logs"
SHADOW_PID_FILE="${LOG_DIR}/shadow_intraday_index_15m_daemon.pid"
SHADOW_SUPERVISOR_PID_FILE="${LOG_DIR}/shadow_runtime_supervisor.pid"
SHADOW_DB_SNAPSHOT_PID_FILE="${LOG_DIR}/shadow_db_snapshot_refresh.pid"

kill_from_pid_file() {
  local pid_file="$1"
  if [[ -f "${pid_file}" ]]; then
    local pid
    pid="$(cat "${pid_file}" 2>/dev/null || true)"
    if [[ -n "${pid}" ]]; then
      kill "${pid}" >/dev/null 2>&1 || true
      sleep 1
      kill -9 "${pid}" >/dev/null 2>&1 || true
    fi
    rm -f "${pid_file}"
  fi
}

kill_from_pid_file "${SHADOW_PID_FILE}"
kill_from_pid_file "${SHADOW_SUPERVISOR_PID_FILE}"
kill_from_pid_file "${SHADOW_DB_SNAPSHOT_PID_FILE}"

pkill -f "run_shadow_db_snapshot_refresh.sh|shadow_execution_intraday_index_15m.py|shadow_runtime_supervisor.py" >/dev/null 2>&1 || true

echo "Stopped shadow-only processes."
