#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

LOG_DIR="${ROOT_DIR}/logs"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8900}"
pid_port_slug() {
  printf "%s" "${1:-}" | tr -c 'A-Za-z0-9._-' '_'
}

PORT_SLUG="$(pid_port_slug "${PORT}")"
MARKET_PID_FILE="${LOG_DIR}/market_mode_supervisor_${PORT_SLUG}.pid"
SHADOW_PID_FILE="${LOG_DIR}/shadow_intraday_index_15m_daemon_${PORT_SLUG}.pid"
SHADOW_SUPERVISOR_PID_FILE="${LOG_DIR}/shadow_runtime_supervisor_${PORT_SLUG}.pid"
SHADOW_DB_SNAPSHOT_PID_FILE="${LOG_DIR}/shadow_db_snapshot_refresh_${PORT_SLUG}.pid"
LIVE_ROLLUP_PID_FILE="${LOG_DIR}/live_snapshot_rollup_${PORT_SLUG}.pid"
LIVE_DUMP_PID_FILE="${LOG_DIR}/live_market_dump_${PORT_SLUG}.pid"
LIVE_ERROR_PID_FILE="${LOG_DIR}/live_panel_error_capture_${PORT_SLUG}.pid"
LEGACY_MARKET_PID_FILE="${LOG_DIR}/market_mode_supervisor.pid"
LEGACY_SHADOW_PID_FILE="${LOG_DIR}/shadow_intraday_index_15m_daemon.pid"
LEGACY_SHADOW_SUPERVISOR_PID_FILE="${LOG_DIR}/shadow_runtime_supervisor.pid"
LEGACY_SHADOW_DB_SNAPSHOT_PID_FILE="${LOG_DIR}/shadow_db_snapshot_refresh.pid"
LEGACY_LIVE_ROLLUP_PID_FILE="${LOG_DIR}/live_snapshot_rollup.pid"
LEGACY_LIVE_DUMP_PID_FILE="${LOG_DIR}/live_market_dump.pid"
LEGACY_LIVE_ERROR_PID_FILE="${LOG_DIR}/live_panel_error_capture.pid"
BOOTSTRAP_PID_FILE="${LOG_DIR}/shadow_startup_bootstrap.pid"
BOOTSTRAP_STATE_FILE="${LOG_DIR}/shadow_startup_bootstrap_state.json"

pid_command() {
  local pid="${1:-}"
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 1
  ps -p "${pid}" -o command= 2>/dev/null || true
}

command_matches_target_port() {
  local cmd="${1:-}"
  [[ -n "${cmd}" ]] || return 1
  if [[ "${cmd}" == *"PORT=${PORT}"* || "${cmd}" == *"--port ${PORT}"* || "${cmd}" == *"--port=${PORT}"* ]]; then
    return 0
  fi
  return 1
}

project_listener_pid_matches() {
  local pid="${1:-}"
  local cmd=""
  cmd="$(pid_command "${pid}")"
  [[ -n "${cmd}" ]] || return 1
  if [[ "${cmd}" == *"uvicorn live_gateway:app"* && "${cmd}" == *"--host ${HOST}"* && "${cmd}" == *"--port ${PORT}"* ]]; then
    return 0
  fi
  if [[ "${cmd}" == *"${ROOT_DIR}/run_live_gateway.sh"* || "${cmd}" == *"${ROOT_DIR}/run_market_mode.sh"* ]]; then
    command_matches_target_port "${cmd}" && return 0
  fi
  return 1
}

kill_from_pid_file() {
  local pid_file="$1"
  if [[ -f "${pid_file}" ]]; then
    local pid
    pid="$(cat "${pid_file}" 2>/dev/null || true)"
    if [[ -n "${pid}" ]]; then
      local child
      if command -v pgrep >/dev/null 2>&1; then
        while IFS= read -r child; do
          [[ "${child}" =~ ^[0-9]+$ ]] || continue
          [[ "${child}" == "${pid}" ]] && continue
          kill -15 "${child}" >/dev/null 2>&1 || true
        done < <(pgrep -P "${pid}" 2>/dev/null || true)
      fi
      kill "${pid}" >/dev/null 2>&1 || true
      sleep 1
      if command -v pgrep >/dev/null 2>&1; then
        while IFS= read -r child; do
          [[ "${child}" =~ ^[0-9]+$ ]] || continue
          [[ "${child}" == "${pid}" ]] && continue
          kill -9 "${child}" >/dev/null 2>&1 || true
        done < <(pgrep -P "${pid}" 2>/dev/null || true)
      fi
      kill -9 "${pid}" >/dev/null 2>&1 || true
    fi
    rm -f "${pid_file}"
  fi
}

kill_from_pid_file "${MARKET_PID_FILE}"
kill_from_pid_file "${SHADOW_PID_FILE}"
kill_from_pid_file "${SHADOW_SUPERVISOR_PID_FILE}"
kill_from_pid_file "${SHADOW_DB_SNAPSHOT_PID_FILE}"
kill_from_pid_file "${BOOTSTRAP_PID_FILE}"

kill_owned_listener_on_port() {
  local port="${1:-}"
  [[ "${port}" =~ ^[0-9]+$ ]] || return 0
  if ! command -v lsof >/dev/null 2>&1; then
    return 0
  fi
  local pid=""
  while IFS= read -r pid; do
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    project_listener_pid_matches "${pid}" || continue
    kill -15 "${pid}" >/dev/null 2>&1 || true
    sleep 1
    if kill -0 "${pid}" >/dev/null 2>&1; then
      kill -9 "${pid}" >/dev/null 2>&1 || true
    fi
  done < <(lsof -ti tcp:"${port}" -sTCP:LISTEN 2>/dev/null || true)
}

kill_matching_port_pattern() {
  local pattern="$1"
  local ps_out row pid cmd
  [[ -n "${pattern}" ]] || return 0
  ps_out="$(ps -ax -o pid=,command= 2>/dev/null || true)"
  while IFS= read -r row; do
    pid="$(awk '{print $1}' <<< "${row}")"
    cmd="${row#${pid}}"
    cmd="${cmd#"${cmd%%[![:space:]]*}"}"
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    [[ "${cmd}" == *"${pattern}"* ]] || continue
    command_matches_target_port "${cmd}" || continue
    kill -15 "${pid}" >/dev/null 2>&1 || true
    sleep 1
    if kill -0 "${pid}" >/dev/null 2>&1; then
      kill -9 "${pid}" >/dev/null 2>&1 || true
    fi
  done <<< "${ps_out}"
}

kill_owned_listener_on_port "${PORT}"
kill_from_pid_file "${LIVE_ROLLUP_PID_FILE}"
kill_from_pid_file "${LIVE_DUMP_PID_FILE}"
kill_from_pid_file "${LIVE_ERROR_PID_FILE}"
kill_from_pid_file "${LEGACY_LIVE_ROLLUP_PID_FILE}"
kill_from_pid_file "${LEGACY_LIVE_DUMP_PID_FILE}"
kill_from_pid_file "${LEGACY_LIVE_ERROR_PID_FILE}"
kill_from_pid_file "${LEGACY_MARKET_PID_FILE}"
kill_from_pid_file "${LEGACY_SHADOW_PID_FILE}"
kill_from_pid_file "${LEGACY_SHADOW_SUPERVISOR_PID_FILE}"
kill_from_pid_file "${LEGACY_SHADOW_DB_SNAPSHOT_PID_FILE}"
kill_owned_listener_on_port "${PORT}"
kill_matching_port_pattern "${ROOT_DIR}/run_live_gateway.sh"
kill_matching_port_pattern "${ROOT_DIR}/run_market_mode.sh"
rm -f "${BOOTSTRAP_STATE_FILE}"

echo "Stopped market + shadow processes."
