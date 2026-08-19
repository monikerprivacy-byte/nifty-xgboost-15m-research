#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

VENV_ACTIVATE="${ROOT_DIR}/venv/bin/activate"
VENV_PY="${ROOT_DIR}/venv/bin/python"
if [[ ! -f "${VENV_ACTIVATE}" || ! -x "${VENV_PY}" ]]; then
  echo "venv missing or invalid at: ${ROOT_DIR}/venv"
  echo "Create/fix venv first, then rerun."
  exit 1
fi

source "${VENV_ACTIVATE}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8900}"
RELOAD="${RELOAD:-0}"
LIVE_PROVIDER_PRIORITY_OVERRIDE="${LIVE_PROVIDER_PRIORITY_OVERRIDE:-dhan,upstox,db}"
LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE="${LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE:-ordered}"
LIVE_UPSTOX_WS_ENABLED="${LIVE_UPSTOX_WS_ENABLED:-1}"
LIVE_DISABLE_DHAN="${LIVE_DISABLE_DHAN:-0}"
LIVE_DISABLE_MSTOCK="${LIVE_DISABLE_MSTOCK:-1}"
LIVE_DISABLE_FYERS="${LIVE_DISABLE_FYERS:-1}"
LIVE_SNAPSHOT_ROLLUP_ENABLED="${LIVE_SNAPSHOT_ROLLUP_ENABLED:-0}"
LIVE_SNAPSHOT_ROLLUP_WATCH_SEC="${LIVE_SNAPSHOT_ROLLUP_WATCH_SEC:-60}"
LIVE_MARKET_DUMP_ENABLED="${LIVE_MARKET_DUMP_ENABLED:-0}"
LIVE_MARKET_DUMP_START_CLOCK="${LIVE_MARKET_DUMP_START_CLOCK:-09:15}"
LIVE_MARKET_DUMP_DEADLINE="${LIVE_MARKET_DUMP_DEADLINE:-15:30}"
LIVE_MARKET_DUMP_OUTPUT_DIR="${LIVE_MARKET_DUMP_OUTPUT_DIR:-}"
LIVE_MARKET_DUMP_CAPTURE_MODE="${LIVE_MARKET_DUMP_CAPTURE_MODE:-mechanics_compact}"
LIVE_PANEL_ERROR_CAPTURE_ENABLED="${LIVE_PANEL_ERROR_CAPTURE_ENABLED:-1}"
SHADOW_MAX_SESSIONS="${SHADOW_MAX_SESSIONS:-0}"
SHADOW_POLL_SEC="${SHADOW_POLL_SEC:-20}"
SHADOW_BASELINE_REFRESH_SEC="${SHADOW_BASELINE_REFRESH_SEC:-90}"
SHADOW_PAPER_AUTOTRADE="${SHADOW_PAPER_AUTOTRADE:-1}"
SHADOW_RUNTIME_CONFIG="${SHADOW_RUNTIME_CONFIG:-${ROOT_DIR}/data/shadow_runtime_v21.json}"
SHADOW_RUNTIME_V21_ENABLED="${SHADOW_RUNTIME_V21_ENABLED:-auto}"
SHADOW_SYMBOLS="${SHADOW_SYMBOLS:-NIFTY,BANKNIFTY}"
FORCE_RESTART="${FORCE_RESTART:-0}"
ROTATE_SHADOW_SESSION_FILES="${ROTATE_SHADOW_SESSION_FILES:-${FORCE_RESTART}}"
# 1 = detached daemon behavior (default), 0 = attached/foreground behavior.
LIVE_SHADOW_DAEMON_MODE="${LIVE_SHADOW_DAEMON_MODE:-1}"
SHADOW_AUTO_BACKFILL_ON_START="${SHADOW_AUTO_BACKFILL_ON_START:-0}"
SHADOW_AUTO_BACKFILL_STRICT="${SHADOW_AUTO_BACKFILL_STRICT:-0}"
SHADOW_AUTO_BACKFILL_DAYS="${SHADOW_AUTO_BACKFILL_DAYS:-2}"
SHADOW_AUTO_BACKFILL_INTERVALS="${SHADOW_AUTO_BACKFILL_INTERVALS:-15,1}"
SHADOW_AUTO_BACKFILL_SYMBOLS="${SHADOW_AUTO_BACKFILL_SYMBOLS:-NIFTY,BANKNIFTY,BANKEX}"
SHADOW_AUTO_BACKFILL_MAX_EXPIRIES="${SHADOW_AUTO_BACKFILL_MAX_EXPIRIES:-2}"
SHADOW_AUTO_BACKFILL_MAX_STRIKES="${SHADOW_AUTO_BACKFILL_MAX_STRIKES:-4}"
SHADOW_AUTO_BACKFILL_ALLOW_WITH_MARKET="${SHADOW_AUTO_BACKFILL_ALLOW_WITH_MARKET:-0}"
SHADOW_RUN_WITH_MARKET="${SHADOW_RUN_WITH_MARKET:-1}"
SHADOW_ISOLATE_DB_WITH_SNAPSHOT="${SHADOW_ISOLATE_DB_WITH_SNAPSHOT:-auto}"
SHADOW_DB_SNAPSHOT_WATCH_SEC="${SHADOW_DB_SNAPSHOT_WATCH_SEC:-180}"
SHADOW_DB_SNAPSHOT_DIR="${SHADOW_DB_SNAPSHOT_DIR:-${ROOT_DIR}/data/shadow_db_runtime}"
SHADOW_DB_PATH="${SHADOW_DB_PATH:-${SHADOW_DB_SNAPSHOT_DIR}/nifty_options_master.shadow.duckdb}"
SHADOW_PARQUET_MIRROR_DIR="${SHADOW_PARQUET_MIRROR_DIR:-}"
SHADOW_DUCKDB_READ_MODE="${SHADOW_DUCKDB_READ_MODE:-read_only}"
SHADOW_DUCKDB_RO_SNAPSHOT_TTL_SEC="${SHADOW_DUCKDB_RO_SNAPSHOT_TTL_SEC:-600}"
SHADOW_PREFER_PARQUET_FOR_INFERENCE="${SHADOW_PREFER_PARQUET_FOR_INFERENCE:-1}"
SHADOW_SAFE_WITH_MARKET_PROFILE="${SHADOW_SAFE_WITH_MARKET_PROFILE:-1}"
SHADOW_DEFER_START_UNTIL_BOOTSTRAP="${SHADOW_DEFER_START_UNTIL_BOOTSTRAP:-0}"
MARKET_API_STARTUP_WAIT_SEC="${MARKET_API_STARTUP_WAIT_SEC:-90}"
SHADOW_RUNTIME_HEALTH_WAIT_SEC="${SHADOW_RUNTIME_HEALTH_WAIT_SEC:-45}"

pid_port_slug() {
  printf "%s" "${1:-}" | tr -c 'A-Za-z0-9._-' '_'
}

PORT_SLUG="$(pid_port_slug "${PORT}")"
MARKET_PID_FILE="${LOG_DIR}/market_mode_supervisor_${PORT_SLUG}.pid"
SHADOW_PID_FILE="${LOG_DIR}/shadow_intraday_index_15m_daemon_${PORT_SLUG}.pid"
SHADOW_SUPERVISOR_PID_FILE="${LOG_DIR}/shadow_runtime_supervisor_${PORT_SLUG}.pid"
SHADOW_HEARTBEAT_FILE="${LOG_DIR}/shadow_intraday_index_15m_heartbeat.json"
SHADOW_HEARTBEAT_STALE_SEC="${SHADOW_HEARTBEAT_STALE_SEC:-90}"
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
DETACHED_LAUNCHER="${ROOT_DIR}/launch_detached_process.py"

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

pid_alive_from_file() {
  local pid_file="$1"
  local expected_pattern="${2:-}"
  if [[ ! -f "${pid_file}" ]]; then
    return 1
  fi
  local pid
  pid="$(cat "${pid_file}" 2>/dev/null || true)"
  if [[ -z "${pid}" ]]; then
    return 1
  fi
  if kill -0 "${pid}" >/dev/null 2>&1; then
    if [[ -n "${expected_pattern}" ]]; then
      local cmd
      cmd="$(ps -p "${pid}" -o command= 2>/dev/null || true)"
      if [[ "${cmd}" != *"${expected_pattern}"* ]]; then
        rm -f "${pid_file}"
        return 1
      fi
    fi
    return 0
  fi
  rm -f "${pid_file}"
  return 1
}

seed_pid_file_from_legacy() {
  local current_pid_file="$1"
  local legacy_pid_file="$2"
  local expected_pattern="${3:-}"
  [[ -f "${current_pid_file}" || ! -f "${legacy_pid_file}" ]] && return 0
  if pid_alive_from_file "${legacy_pid_file}" "${expected_pattern}"; then
    cp "${legacy_pid_file}" "${current_pid_file}" >/dev/null 2>&1 || true
  fi
}

listener_pid_for_port() {
  local port="${1:-}"
  [[ "${port}" =~ ^[0-9]+$ ]] || return 1
  command -v lsof >/dev/null 2>&1 || return 1
  local pid=""
  while IFS= read -r pid; do
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    printf "%s" "${pid}"
    return 0
  done < <(lsof -ti tcp:"${port}" -sTCP:LISTEN 2>/dev/null || true)
  return 1
}

kill_owned_listener_on_port() {
  local port="${1:-}"
  local pid=""
  pid="$(listener_pid_for_port "${port}" || true)"
  if [[ "${pid}" =~ ^[0-9]+$ ]] && project_listener_pid_matches "${pid}"; then
    kill -15 "${pid}" >/dev/null 2>&1 || true
    sleep 1
    if kill -0 "${pid}" >/dev/null 2>&1; then
      kill -9 "${pid}" >/dev/null 2>&1 || true
    fi
  fi
}

kill_from_pid_file() {
  local pid_file="$1"
  local pid=""
  [[ -f "${pid_file}" ]] || return 0
  pid="$(cat "${pid_file}" 2>/dev/null || true)"
  if [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" >/dev/null 2>&1; then
    local child=""
    if command -v pgrep >/dev/null 2>&1; then
      while IFS= read -r child; do
        [[ "${child}" =~ ^[0-9]+$ ]] || continue
        [[ "${child}" == "${pid}" ]] && continue
        kill -15 "${child}" >/dev/null 2>&1 || true
      done < <(pgrep -P "${pid}" 2>/dev/null || true)
    fi
    kill -15 "${pid}" >/dev/null 2>&1 || true
    sleep 1
    if command -v pgrep >/dev/null 2>&1; then
      while IFS= read -r child; do
        [[ "${child}" =~ ^[0-9]+$ ]] || continue
        [[ "${child}" == "${pid}" ]] && continue
        kill -9 "${child}" >/dev/null 2>&1 || true
      done < <(pgrep -P "${pid}" 2>/dev/null || true)
    fi
    if kill -0 "${pid}" >/dev/null 2>&1; then
      kill -9 "${pid}" >/dev/null 2>&1 || true
    fi
  fi
  rm -f "${pid_file}"
}

kill_owned_wrapper_pattern() {
  local pattern="${1:-}"
  local ps_out row pid cmd
  [[ -n "${pattern}" ]] || return 0
  ps_out="$(ps -ax -o pid=,command= 2>/dev/null || true)"
  while IFS= read -r row; do
    pid="$(awk '{print $1}' <<< "${row}")"
    cmd="${row#${pid}}"
    cmd="${cmd#"${cmd%%[![:space:]]*}"}"
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    [[ "${pid}" == "$$" ]] && continue
    [[ "${cmd}" == *"${pattern}"* ]] || continue
    command_matches_target_port "${cmd}" || continue
    kill -15 "${pid}" >/dev/null 2>&1 || true
    sleep 1
    if kill -0 "${pid}" >/dev/null 2>&1; then
      kill -9 "${pid}" >/dev/null 2>&1 || true
    fi
  done <<< "${ps_out}"
}

wait_for_market_api() {
  local timeout_sec="${1:-12}"
  local start_ts now_ts
  start_ts="$(date +%s)"
  while true; do
    if curl -sS --max-time 2 "http://${HOST}:${PORT}/api/health" >/dev/null 2>&1; then
      return 0
    fi
    now_ts="$(date +%s)"
    if (( now_ts - start_ts >= timeout_sec )); then
      return 1
    fi
    sleep 1
  done
}

find_market_mode_pid() {
  local pid=""
  pid="$(listener_pid_for_port "${PORT}" || true)"
  if [[ "${pid}" =~ ^[0-9]+$ ]] && project_listener_pid_matches "${pid}"; then
    printf "%s" "${pid}"
    return 0
  fi
  return 1
}

find_helper_pid_by_pattern() {
  local pattern="$1"
  local discriminator="${2:-}"
  local ps_out row pid cmd
  ps_out="$(ps -ax -o pid=,command= 2>/dev/null || true)"
  while IFS= read -r row; do
    pid="$(awk '{print $1}' <<< "${row}")"
    cmd="${row#${pid}}"
    cmd="${cmd#"${cmd%%[![:space:]]*}"}"
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    [[ "${pid}" == "$$" ]] && continue
    [[ "${cmd}" == *"${pattern}"* ]] || continue
    if [[ -n "${discriminator}" && "${cmd}" != *"${discriminator}"* ]]; then
      continue
    fi
    if kill -0 "${pid}" >/dev/null 2>&1; then
      printf "%s" "${pid}"
      return 0
    fi
  done <<< "${ps_out}"
  return 1
}

start_rollup_helper_attached() {
  : > "${LOG_DIR}/live_snapshot_rollup.out"
  WATCH_SEC="${LIVE_SNAPSHOT_ROLLUP_WATCH_SEC}" /bin/bash "${ROOT_DIR}/run_live_snapshot_rollup.sh" > "${LOG_DIR}/live_snapshot_rollup.out" 2>&1 &
  echo "$!" > "${LIVE_ROLLUP_PID_FILE}"
}

start_dump_helper_attached() {
  : > "${LOG_DIR}/live_market_dump_runner.out"
  local -a dump_args=(
    "--api-base" "http://${HOST}:${PORT}"
    "--pid-file" "${LIVE_DUMP_PID_FILE}"
    "--start-clock" "${LIVE_MARKET_DUMP_START_CLOCK}"
    "--deadline" "${LIVE_MARKET_DUMP_DEADLINE}"
    "--capture-mode" "${LIVE_MARKET_DUMP_CAPTURE_MODE}"
  )
  if [[ -n "${LIVE_MARKET_DUMP_OUTPUT_DIR}" ]]; then
    dump_args+=("--output-dir" "${LIVE_MARKET_DUMP_OUTPUT_DIR}")
  fi
  "${VENV_PY}" "${ROOT_DIR}/capture_live_market_dump.py" "${dump_args[@]}" > "${LOG_DIR}/live_market_dump_runner.out" 2>&1 &
  echo "$!" > "${LIVE_DUMP_PID_FILE}"
}

start_error_helper_attached() {
  : > "${LOG_DIR}/live_panel_error_capture_runner.out"
  "${VENV_PY}" "${ROOT_DIR}/capture_live_panel_errors.py" \
    --api-base "http://${HOST}:${PORT}" \
    --bootstrap-bytes 0 \
    --api-startup-grace-sec 120 \
    --pid-file "${LIVE_ERROR_PID_FILE}" \
    > "${LOG_DIR}/live_panel_error_capture_runner.out" 2>&1 &
  echo "$!" > "${LIVE_ERROR_PID_FILE}"
}

ensure_market_helpers_for_existing_listener() {
  local helper_pid=""
  if [[ "${LIVE_SNAPSHOT_ROLLUP_ENABLED}" == "1" ]]; then
    if pid_alive_from_file "${LIVE_ROLLUP_PID_FILE}" "${ROOT_DIR}/run_live_snapshot_rollup.sh"; then
      helper_pid="$(cat "${LIVE_ROLLUP_PID_FILE}" 2>/dev/null || true)"
    else
      helper_pid="$(find_helper_pid_by_pattern "${ROOT_DIR}/run_live_snapshot_rollup.sh" || true)"
    fi
    if [[ -n "${helper_pid}" ]]; then
      echo "${helper_pid}" > "${LIVE_ROLLUP_PID_FILE}"
    else
      start_rollup_helper_attached
    fi
  fi
  if [[ "${LIVE_MARKET_DUMP_ENABLED}" == "1" ]]; then
    if pid_alive_from_file "${LIVE_DUMP_PID_FILE}" "${ROOT_DIR}/capture_live_market_dump.py"; then
      helper_pid="$(cat "${LIVE_DUMP_PID_FILE}" 2>/dev/null || true)"
    else
      helper_pid="$(find_helper_pid_by_pattern "${ROOT_DIR}/capture_live_market_dump.py" "${LIVE_DUMP_PID_FILE}" || true)"
    fi
    if [[ -n "${helper_pid}" ]]; then
      echo "${helper_pid}" > "${LIVE_DUMP_PID_FILE}"
    else
      start_dump_helper_attached
    fi
  fi
  if [[ "${LIVE_PANEL_ERROR_CAPTURE_ENABLED}" == "1" ]]; then
    if pid_alive_from_file "${LIVE_ERROR_PID_FILE}" "${ROOT_DIR}/capture_live_panel_errors.py"; then
      helper_pid="$(cat "${LIVE_ERROR_PID_FILE}" 2>/dev/null || true)"
    else
      helper_pid="$(find_helper_pid_by_pattern "${ROOT_DIR}/capture_live_panel_errors.py" "${LIVE_ERROR_PID_FILE}" || true)"
    fi
    if [[ -n "${helper_pid}" ]]; then
      echo "${helper_pid}" > "${LIVE_ERROR_PID_FILE}"
    else
      start_error_helper_attached
    fi
  fi
}

find_shadow_runner_pid() {
  local ps_out row pid cmd
  ps_out="$(ps -ax -o pid=,command= 2>/dev/null || true)"
  while IFS= read -r row; do
    pid="$(awk '{print $1}' <<< "${row}")"
    cmd="${row#${pid}}"
    cmd="${cmd#"${cmd%%[![:space:]]*}"}"
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    [[ "${pid}" == "$$" ]] && continue
    [[ "${cmd}" == *"${ROOT_DIR}/shadow_execution_intraday_index_15m.py"* ]] || continue
    if kill -0 "${pid}" >/dev/null 2>&1; then
      printf "%s" "${pid}"
      return 0
    fi
  done <<< "${ps_out}"
  return 1
}

find_shadow_supervisor_pid() {
  local ps_out row pid cmd
  ps_out="$(ps -ax -o pid=,command= 2>/dev/null || true)"
  while IFS= read -r row; do
    pid="$(awk '{print $1}' <<< "${row}")"
    cmd="${row#${pid}}"
    cmd="${cmd#"${cmd%%[![:space:]]*}"}"
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    [[ "${pid}" == "$$" ]] && continue
    [[ "${cmd}" == *"${ROOT_DIR}/shadow_runtime_supervisor.py"* ]] || continue
    if kill -0 "${pid}" >/dev/null 2>&1; then
      printf "%s" "${pid}"
      return 0
    fi
  done <<< "${ps_out}"
  return 1
}

shadow_runtime_healthy() {
  SHADOW_PID_FILE_ENV="${SHADOW_PID_FILE}" \
  SHADOW_HEARTBEAT_FILE_ENV="${SHADOW_HEARTBEAT_FILE}" \
  SHADOW_HEARTBEAT_STALE_SEC_ENV="${SHADOW_HEARTBEAT_STALE_SEC}" \
  "${VENV_PY}" - <<'PY'
from pathlib import Path
import json
import os
import sys

from utils.shadow_runtime import shadow_runtime_status_from_files

payload = shadow_runtime_status_from_files(
    Path(os.environ["SHADOW_PID_FILE_ENV"]),
    Path(os.environ["SHADOW_HEARTBEAT_FILE_ENV"]),
    stale_after_sec=float(os.environ.get("SHADOW_HEARTBEAT_STALE_SEC_ENV", "90") or 90.0),
)
healthy = bool(payload.get("daemon_running")) and (
    bool(payload.get("heartbeat_fresh")) or not bool(payload.get("heartbeat_file_present"))
) and not bool(payload.get("should_restart"))
if healthy:
    raise SystemExit(0)
print(json.dumps(payload))
raise SystemExit(1)
PY
}

launch_detached_process() {
  local log_file="$1"
  shift
  "${VENV_PY}" "${DETACHED_LAUNCHER}" --cwd "${ROOT_DIR}" --log-file "${log_file}" -- "$@"
}

wait_for_shadow_runtime_healthy() {
  local timeout_sec="${1:-12}"
  local start_ts now_ts
  start_ts="$(date +%s)"
  while true; do
    if shadow_runtime_healthy >/dev/null 2>&1; then
      return 0
    fi
    now_ts="$(date +%s)"
    if (( now_ts - start_ts >= timeout_sec )); then
      return 1
    fi
    sleep 1
  done
}

cleanup_stale_shadow_runtime() {
  local stale_pid=""
  stale_pid="$(cat "${SHADOW_PID_FILE}" 2>/dev/null || true)"
  if [[ "${stale_pid}" =~ ^[0-9]+$ ]]; then
    kill -15 "${stale_pid}" >/dev/null 2>&1 || true
    sleep 1
    if kill -0 "${stale_pid}" >/dev/null 2>&1; then
      kill -9 "${stale_pid}" >/dev/null 2>&1 || true
    fi
  fi
  rm -f "${SHADOW_PID_FILE}" "${SHADOW_HEARTBEAT_FILE}"
}

cleanup_stale_shadow_supervisor() {
  local stale_pid=""
  stale_pid="$(cat "${SHADOW_SUPERVISOR_PID_FILE}" 2>/dev/null || true)"
  if [[ "${stale_pid}" =~ ^[0-9]+$ ]]; then
    kill -15 "${stale_pid}" >/dev/null 2>&1 || true
    sleep 1
    if kill -0 "${stale_pid}" >/dev/null 2>&1; then
      kill -9 "${stale_pid}" >/dev/null 2>&1 || true
    fi
  fi
  rm -f "${SHADOW_SUPERVISOR_PID_FILE}"
}

seed_pid_file_from_legacy "${MARKET_PID_FILE}" "${LEGACY_MARKET_PID_FILE}" "${ROOT_DIR}/run_market_mode.sh"
seed_pid_file_from_legacy "${SHADOW_PID_FILE}" "${LEGACY_SHADOW_PID_FILE}" "${ROOT_DIR}/shadow_execution_intraday_index_15m.py"
seed_pid_file_from_legacy "${SHADOW_SUPERVISOR_PID_FILE}" "${LEGACY_SHADOW_SUPERVISOR_PID_FILE}" "${ROOT_DIR}/shadow_runtime_supervisor.py"
seed_pid_file_from_legacy "${SHADOW_DB_SNAPSHOT_PID_FILE}" "${LEGACY_SHADOW_DB_SNAPSHOT_PID_FILE}" "${ROOT_DIR}/run_shadow_db_snapshot_refresh.sh"
seed_pid_file_from_legacy "${LIVE_ROLLUP_PID_FILE}" "${LEGACY_LIVE_ROLLUP_PID_FILE}" "${ROOT_DIR}/run_live_snapshot_rollup.sh"
seed_pid_file_from_legacy "${LIVE_DUMP_PID_FILE}" "${LEGACY_LIVE_DUMP_PID_FILE}" "${ROOT_DIR}/capture_live_market_dump.py"
seed_pid_file_from_legacy "${LIVE_ERROR_PID_FILE}" "${LEGACY_LIVE_ERROR_PID_FILE}" "${ROOT_DIR}/capture_live_panel_errors.py"

if [[ "${FORCE_RESTART}" == "1" ]]; then
  kill_from_pid_file "${LIVE_DUMP_PID_FILE}"
  kill_from_pid_file "${LIVE_ERROR_PID_FILE}"
  kill_from_pid_file "${LIVE_ROLLUP_PID_FILE}"
  kill_from_pid_file "${SHADOW_DB_SNAPSHOT_PID_FILE}"
  cleanup_stale_shadow_runtime
  cleanup_stale_shadow_supervisor
  kill_from_pid_file "${MARKET_PID_FILE}"
  kill_from_pid_file "${LEGACY_LIVE_DUMP_PID_FILE}"
  kill_from_pid_file "${LEGACY_LIVE_ERROR_PID_FILE}"
  kill_from_pid_file "${LEGACY_LIVE_ROLLUP_PID_FILE}"
  kill_from_pid_file "${LEGACY_SHADOW_DB_SNAPSHOT_PID_FILE}"
  kill_from_pid_file "${LEGACY_SHADOW_PID_FILE}"
  kill_from_pid_file "${LEGACY_SHADOW_SUPERVISOR_PID_FILE}"
  kill_from_pid_file "${LEGACY_MARKET_PID_FILE}"
  kill_owned_listener_on_port "${PORT}"
  kill_owned_wrapper_pattern "${ROOT_DIR}/run_live_gateway.sh"
  kill_owned_wrapper_pattern "${ROOT_DIR}/run_market_mode.sh"
  rm -f "${SHADOW_HEARTBEAT_FILE}"
fi

market_running=0
shadow_running=0
supervisor_running=0
started_market=0
started_shadow=0
market_api_bootstrapping=0
shadow_runtime_bootstrapping=0
if pid_alive_from_file "${MARKET_PID_FILE}" "${ROOT_DIR}/run_market_mode.sh"; then
  market_running=1
fi
if pid_alive_from_file "${SHADOW_PID_FILE}" "${ROOT_DIR}/shadow_execution_intraday_index_15m.py"; then
  if shadow_runtime_healthy >/dev/null 2>&1; then
    shadow_running=1
  else
    cleanup_stale_shadow_runtime
  fi
fi
if [[ "${market_running}" != "1" ]]; then
  existing_market_pid="$(find_market_mode_pid || true)"
  if [[ -n "${existing_market_pid}" ]]; then
    market_running=1
    echo "${existing_market_pid}" > "${MARKET_PID_FILE}"
  fi
fi
if [[ "${shadow_running}" != "1" ]]; then
  existing_shadow_pid="$(find_shadow_runner_pid || true)"
  if [[ -n "${existing_shadow_pid}" ]]; then
    echo "${existing_shadow_pid}" > "${SHADOW_PID_FILE}"
    if shadow_runtime_healthy >/dev/null 2>&1; then
      shadow_running=1
    else
      cleanup_stale_shadow_runtime
    fi
  fi
fi
if pid_alive_from_file "${SHADOW_SUPERVISOR_PID_FILE}" "${ROOT_DIR}/shadow_runtime_supervisor.py"; then
  supervisor_running=1
elif [[ "${shadow_running}" != "1" ]]; then
  existing_supervisor_pid="$(find_shadow_supervisor_pid || true)"
  if [[ -n "${existing_supervisor_pid}" ]]; then
    echo "${existing_supervisor_pid}" > "${SHADOW_SUPERVISOR_PID_FILE}"
    supervisor_running=1
  fi
fi
if [[ "${shadow_running}" != "1" && "${supervisor_running}" == "1" ]]; then
  if wait_for_shadow_runtime_healthy 15; then
    shadow_running=1
  else
    cleanup_stale_shadow_supervisor
    cleanup_stale_shadow_runtime
    rm -f "${SHADOW_DB_SNAPSHOT_PID_FILE}"
  fi
fi

if [[ "${FORCE_RESTART}" != "1" && "${market_running}" == "1" && "${shadow_running}" == "1" ]]; then
  echo "Live market + shadow already running. Existing session preserved."
  echo "Set FORCE_RESTART=1 for a clean restart."
  exit 0
fi

# Rotate only on an explicit fresh-cycle start.
if [[ "${ROTATE_SHADOW_SESSION_FILES}" == "1" && "${shadow_running}" != "1" ]]; then
  if [[ -f "${LOG_DIR}/shadow_intraday_index_15m_state.json" ]]; then
    mv "${LOG_DIR}/shadow_intraday_index_15m_state.json" "${LOG_DIR}/shadow_intraday_index_15m_state_$(date +%Y%m%d_%H%M%S).json"
  fi
  if [[ -f "${LOG_DIR}/shadow_intraday_index_15m_heartbeat.json" ]]; then
    mv "${LOG_DIR}/shadow_intraday_index_15m_heartbeat.json" "${LOG_DIR}/shadow_intraday_index_15m_heartbeat_$(date +%Y%m%d_%H%M%S).json"
  fi
  if [[ -f "${LOG_DIR}/shadow_intraday_index_15m_predictions.jsonl" ]]; then
    mv "${LOG_DIR}/shadow_intraday_index_15m_predictions.jsonl" "${LOG_DIR}/shadow_intraday_index_15m_predictions_$(date +%Y%m%d_%H%M%S).jsonl"
  fi
  if [[ -f "${LOG_DIR}/shadow_intraday_index_15m_summary_latest.json" ]]; then
    mv "${LOG_DIR}/shadow_intraday_index_15m_summary_latest.json" "${LOG_DIR}/shadow_intraday_index_15m_summary_$(date +%Y%m%d_%H%M%S).json"
  fi
  if [[ -f "${LOG_DIR}/shadow_intraday_index_15m_trades_summary_latest.json" ]]; then
    mv "${LOG_DIR}/shadow_intraday_index_15m_trades_summary_latest.json" "${LOG_DIR}/shadow_intraday_index_15m_trades_summary_$(date +%Y%m%d_%H%M%S).json"
  fi
fi

MARKET_PID=""
if [[ "${market_running}" == "1" ]]; then
  MARKET_PID="$(cat "${MARKET_PID_FILE}" 2>/dev/null || true)"
  echo "Market mode already running on http://${HOST}:${PORT} (pid=${MARKET_PID})."
  ensure_market_helpers_for_existing_listener
else
  echo "Starting market mode on http://${HOST}:${PORT} ..."
  : > "${LOG_DIR}/market_mode_supervisor.out"
  if [[ "${LIVE_SHADOW_DAEMON_MODE}" == "1" ]]; then
    MARKET_PID="$(
      launch_detached_process \
        "${LOG_DIR}/market_mode_supervisor.out" \
        env \
        HOST="${HOST}" \
        PORT="${PORT}" \
        RELOAD="${RELOAD}" \
        LIVE_PROVIDER_PRIORITY_OVERRIDE="${LIVE_PROVIDER_PRIORITY_OVERRIDE}" \
        LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE="${LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE}" \
        LIVE_UPSTOX_WS_ENABLED="${LIVE_UPSTOX_WS_ENABLED}" \
        LIVE_DISABLE_DHAN="${LIVE_DISABLE_DHAN}" \
        LIVE_DISABLE_MSTOCK="${LIVE_DISABLE_MSTOCK}" \
        LIVE_DISABLE_FYERS="${LIVE_DISABLE_FYERS}" \
        LIVE_SNAPSHOT_ROLLUP_ENABLED="${LIVE_SNAPSHOT_ROLLUP_ENABLED}" \
        LIVE_MARKET_DUMP_ENABLED="${LIVE_MARKET_DUMP_ENABLED}" \
        LIVE_MARKET_DUMP_CAPTURE_MODE="${LIVE_MARKET_DUMP_CAPTURE_MODE}" \
        LIVE_PANEL_ERROR_CAPTURE_ENABLED="${LIVE_PANEL_ERROR_CAPTURE_ENABLED}" \
        /bin/bash "${ROOT_DIR}/run_market_mode.sh"
    )"
  else
    env \
      HOST="${HOST}" \
      PORT="${PORT}" \
      RELOAD="${RELOAD}" \
      LIVE_PROVIDER_PRIORITY_OVERRIDE="${LIVE_PROVIDER_PRIORITY_OVERRIDE}" \
      LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE="${LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE}" \
      LIVE_UPSTOX_WS_ENABLED="${LIVE_UPSTOX_WS_ENABLED}" \
      LIVE_DISABLE_DHAN="${LIVE_DISABLE_DHAN}" \
      LIVE_DISABLE_MSTOCK="${LIVE_DISABLE_MSTOCK}" \
      LIVE_DISABLE_FYERS="${LIVE_DISABLE_FYERS}" \
      LIVE_SNAPSHOT_ROLLUP_ENABLED="${LIVE_SNAPSHOT_ROLLUP_ENABLED}" \
      LIVE_MARKET_DUMP_ENABLED="${LIVE_MARKET_DUMP_ENABLED}" \
      LIVE_MARKET_DUMP_CAPTURE_MODE="${LIVE_MARKET_DUMP_CAPTURE_MODE}" \
      LIVE_PANEL_ERROR_CAPTURE_ENABLED="${LIVE_PANEL_ERROR_CAPTURE_ENABLED}" \
      /bin/bash "${ROOT_DIR}/run_market_mode.sh" > "${LOG_DIR}/market_mode_supervisor.out" 2>&1 &
    MARKET_PID="$!"
    echo "${MARKET_PID}" > "${MARKET_PID_FILE}"
  fi
  sleep 2
  if ! kill -0 "${MARKET_PID}" >/dev/null 2>&1; then
    echo "Market mode failed to stay up. Check: ${LOG_DIR}/market_mode_supervisor.out"
    exit 1
  fi
  if ! wait_for_market_api "${MARKET_API_STARTUP_WAIT_SEC}"; then
    if kill -0 "${MARKET_PID}" >/dev/null 2>&1; then
      market_api_bootstrapping=1
      echo "Market mode still bootstrapping after ${MARKET_API_STARTUP_WAIT_SEC}s; continuing and leaving readiness to follow-up checks."
    else
      echo "Market mode did not expose a stable API on http://${HOST}:${PORT} within ${MARKET_API_STARTUP_WAIT_SEC}s. Check: ${LOG_DIR}/market_mode_supervisor.out"
      kill "${MARKET_PID}" >/dev/null 2>&1 || true
      rm -f "${MARKET_PID_FILE}"
      exit 1
    fi
  fi
  sleep 2
  if [[ "${LIVE_SHADOW_DAEMON_MODE}" == "1" && -f "${MARKET_PID_FILE}" ]]; then
    MARKET_PID="$(cat "${MARKET_PID_FILE}" 2>/dev/null || printf '%s' "${MARKET_PID}")"
  fi
  if ! kill -0 "${MARKET_PID}" >/dev/null 2>&1; then
    echo "Market mode exited during startup stability window. Check: ${LOG_DIR}/market_mode_supervisor.out"
    rm -f "${MARKET_PID_FILE}"
    exit 1
  fi
  started_market=1
fi

if [[ "${shadow_running}" != "1" && "${SHADOW_AUTO_BACKFILL_ON_START}" == "1" && "${SHADOW_DEFER_START_UNTIL_BOOTSTRAP}" != "1" ]]; then
  if [[ "${market_running}" == "1" || "${started_market}" == "1" ]] && [[ "${SHADOW_AUTO_BACKFILL_ALLOW_WITH_MARKET}" != "1" ]]; then
    echo "Skipping shadow auto-backfill because market mode is running. Set SHADOW_AUTO_BACKFILL_ALLOW_WITH_MARKET=1 to force it."
  else
    IFS=',' read -r -a _AUTO_IVS <<< "${SHADOW_AUTO_BACKFILL_INTERVALS}"
    echo "Auto-backfill before shadow start: symbols=${SHADOW_AUTO_BACKFILL_SYMBOLS} days=${SHADOW_AUTO_BACKFILL_DAYS} intervals=${SHADOW_AUTO_BACKFILL_INTERVALS}"
    for _iv in "${_AUTO_IVS[@]}"; do
      _iv="$(echo "${_iv}" | xargs)"
      if [[ -z "${_iv}" ]]; then
        continue
      fi
      echo "  -> Backfill ${_iv}m ..."
      if ! "${VENV_PY}" "${ROOT_DIR}/dhan_intraday_backfill.py" \
        --backfill-days "${SHADOW_AUTO_BACKFILL_DAYS}" \
        --interval "${_iv}" \
        --symbols "${SHADOW_AUTO_BACKFILL_SYMBOLS}" \
        --max-expiries-per-symbol "${SHADOW_AUTO_BACKFILL_MAX_EXPIRIES}" \
        --max-strikes-per-side "${SHADOW_AUTO_BACKFILL_MAX_STRIKES}" \
        --source-tag "shadow_autobackfill_${_iv}m_start" \
        --backfill-underlying-history \
        --backfill-rolling-iv
      then
        if [[ "${SHADOW_AUTO_BACKFILL_STRICT}" == "1" ]]; then
          echo "Auto-backfill failed for ${_iv}m (strict mode). Exiting."
          exit 1
        fi
        echo "Auto-backfill warning: ${_iv}m failed; continuing shadow startup."
      fi
    done
  fi
fi

if [[ "${shadow_running}" != "1" && ( "${market_running}" == "1" || "${started_market}" == "1" ) && "${SHADOW_RUN_WITH_MARKET}" != "1" ]]; then
  echo "Shadow runner blocked while market mode is active."
  echo "Run shadow separately, or set SHADOW_RUN_WITH_MARKET=1 if you explicitly want live + shadow together."
  exit 0
fi

shadow_safe_profile_applied=0
shadow_start_deferred=0
if [[ "${SHADOW_RUN_WITH_MARKET}" == "1" && "${SHADOW_SAFE_WITH_MARKET_PROFILE}" == "1" ]]; then
  shadow_safe_profile_applied=1
  SHADOW_ISOLATE_DB_WITH_SNAPSHOT="1"
  SHADOW_PREFER_PARQUET_FOR_INFERENCE="1"
  SHADOW_DUCKDB_READ_MODE="read_only"
  SHADOW_POLL_SEC="$(awk -v v="${SHADOW_POLL_SEC}" 'BEGIN{if (v < 20) print 20; else print v}')"
  SHADOW_DB_SNAPSHOT_WATCH_SEC="$(awk -v v="${SHADOW_DB_SNAPSHOT_WATCH_SEC}" 'BEGIN{if (v < 180) print 180; else print v}')"
  SHADOW_DUCKDB_RO_SNAPSHOT_TTL_SEC="$(awk -v v="${SHADOW_DUCKDB_RO_SNAPSHOT_TTL_SEC}" 'BEGIN{if (v < 600) print 600; else print v}')"
fi

if [[ "${shadow_running}" != "1" && "${SHADOW_DEFER_START_UNTIL_BOOTSTRAP}" == "1" ]]; then
  shadow_start_deferred=1
  echo "Shadow start deferred until bootstrap completes."
fi

shadow_db_snapshot_enabled="${SHADOW_ISOLATE_DB_WITH_SNAPSHOT}"
if [[ "${shadow_db_snapshot_enabled}" == "auto" ]]; then
  if [[ "${SHADOW_RUN_WITH_MARKET}" == "1" ]]; then
    shadow_db_snapshot_enabled="1"
  else
    shadow_db_snapshot_enabled="0"
  fi
fi
if [[ "${shadow_db_snapshot_enabled}" != "1" ]]; then
  shadow_db_snapshot_enabled="0"
fi

if [[ "${shadow_running}" != "1" && "${shadow_start_deferred}" != "1" && "${shadow_db_snapshot_enabled}" == "1" ]]; then
  echo "Preparing isolated shadow DB snapshot at ${SHADOW_DB_PATH} ..."
  ONCE=1 \
    SRC_DB="${ROOT_DIR}/data/nifty_options_master.duckdb" \
    DST_DIR="${SHADOW_DB_SNAPSHOT_DIR}" \
    DST_DB="${SHADOW_DB_PATH}" \
    WATCH_SEC="${SHADOW_DB_SNAPSHOT_WATCH_SEC}" \
    SHADOW_PID_FILE="${SHADOW_PID_FILE}" \
    /bin/bash "${ROOT_DIR}/run_shadow_db_snapshot_refresh.sh"
fi

SHADOW_ARGS=(
  --skip-build
  --max-sessions "${SHADOW_MAX_SESSIONS}"
  --poll-sec "${SHADOW_POLL_SEC}"
  --baseline-refresh-sec "${SHADOW_BASELINE_REFRESH_SEC}"
  --symbols "${SHADOW_SYMBOLS}"
)
if [[ -f "${SHADOW_RUNTIME_CONFIG}" ]]; then
  SHADOW_ARGS+=(--runtime-config "${SHADOW_RUNTIME_CONFIG}")
fi
if [[ "${SHADOW_RUNTIME_V21_ENABLED}" == "1" ]]; then
  SHADOW_ARGS+=(--runtime-v21)
elif [[ "${SHADOW_RUNTIME_V21_ENABLED}" == "0" ]]; then
  SHADOW_ARGS+=(--no-runtime-v21)
fi
if [[ "${SHADOW_PAPER_AUTOTRADE}" == "1" ]]; then
  SHADOW_ARGS+=(--paper-autotrade)
  SHADOW_MODE_LABEL="paper-autotrade=ON"
else
  SHADOW_ARGS+=(--no-paper-autotrade)
  SHADOW_MODE_LABEL="paper-autotrade=OFF (observation-only)"
fi

SHADOW_ENV=(
  PREFER_PARQUET_FOR_INFERENCE="${SHADOW_PREFER_PARQUET_FOR_INFERENCE}"
  DUCKDB_READ_MODE="${SHADOW_DUCKDB_READ_MODE}"
  DUCKDB_RO_SNAPSHOT_TTL_SEC="${SHADOW_DUCKDB_RO_SNAPSHOT_TTL_SEC}"
)
if [[ "${shadow_db_snapshot_enabled}" == "1" ]]; then
  SHADOW_ENV+=(
    SHAKTI_DB_PATH_OVERRIDE="${SHADOW_DB_PATH}"
  )
fi
if [[ -n "${SHADOW_PARQUET_MIRROR_DIR}" ]]; then
  SHADOW_ENV+=(
    SHAKTI_PARQUET_MIRROR_DIR_OVERRIDE="${SHADOW_PARQUET_MIRROR_DIR}"
  )
fi

SHADOW_PID=""
SHADOW_SUPERVISOR_PID=""
if [[ "${shadow_running}" == "1" ]]; then
  SHADOW_PID="$(cat "${SHADOW_PID_FILE}" 2>/dev/null || true)"
  echo "Shadow runner already running (pid=${SHADOW_PID})."
elif [[ "${shadow_start_deferred}" == "1" ]]; then
  echo "Shadow runner launch deferred."
else
  echo "Starting shadow runner (symbols=${SHADOW_SYMBOLS}, max_sessions=${SHADOW_MAX_SESSIONS}, poll_sec=${SHADOW_POLL_SEC}, baseline_refresh_sec=${SHADOW_BASELINE_REFRESH_SEC}, ${SHADOW_MODE_LABEL}, runtime_v21=${SHADOW_RUNTIME_V21_ENABLED}, cfg=${SHADOW_RUNTIME_CONFIG}, isolated_db=${shadow_db_snapshot_enabled}) ..."
  : > "${LOG_DIR}/shadow_intraday_index_15m_daemon.out"
  if [[ "${LIVE_SHADOW_DAEMON_MODE}" == "1" ]]; then
    : > "${LOG_DIR}/shadow_runtime_supervisor.out"
    SHADOW_SUPERVISOR_PID="$(
      launch_detached_process \
        "${LOG_DIR}/shadow_runtime_supervisor.out" \
        env \
        "${SHADOW_ENV[@]}" \
        "${VENV_PY}" "${ROOT_DIR}/shadow_runtime_supervisor.py" \
          --root-dir "${ROOT_DIR}" \
          --supervisor-pid-file "${SHADOW_SUPERVISOR_PID_FILE}" \
          --shadow-pid-file "${SHADOW_PID_FILE}" \
          --snapshot-pid-file "${SHADOW_DB_SNAPSHOT_PID_FILE}" \
          --heartbeat-file "${SHADOW_HEARTBEAT_FILE}" \
          --shadow-script "${ROOT_DIR}/shadow_execution_intraday_index_15m.py" \
          --snapshot-script "${ROOT_DIR}/run_shadow_db_snapshot_refresh.sh" \
          --shadow-log-file "${LOG_DIR}/shadow_intraday_index_15m_daemon.out" \
          --snapshot-log-file "${LOG_DIR}/shadow_db_snapshot_refresh.out" \
          --supervisor-log-file "${LOG_DIR}/shadow_runtime_supervisor.out" \
          --heartbeat-stale-sec "${SHADOW_HEARTBEAT_STALE_SEC}" \
          --poll-sec 5 \
          --restart-cooldown-sec 12 \
          --snapshot-enabled "${shadow_db_snapshot_enabled}" \
          --snapshot-watch-sec "${SHADOW_DB_SNAPSHOT_WATCH_SEC}" \
          --snapshot-src-db "${ROOT_DIR}/data/nifty_options_master.duckdb" \
          --snapshot-dst-dir "${SHADOW_DB_SNAPSHOT_DIR}" \
          --snapshot-dst-db "${SHADOW_DB_PATH}" \
          --shadow-args "${SHADOW_ARGS[@]}"
    )"
  else
    env "${SHADOW_ENV[@]}" "${VENV_PY}" "${ROOT_DIR}/shadow_execution_intraday_index_15m.py" "${SHADOW_ARGS[@]}" > "${LOG_DIR}/shadow_intraday_index_15m_daemon.out" 2>&1 &
    SHADOW_PID="$!"
    echo "${SHADOW_PID}" > "${SHADOW_PID_FILE}"
  fi
  sleep 2
  if [[ "${LIVE_SHADOW_DAEMON_MODE}" == "1" ]]; then
    if ! kill -0 "${SHADOW_SUPERVISOR_PID}" >/dev/null 2>&1; then
      echo "Shadow supervisor failed to stay up. Check: ${LOG_DIR}/shadow_runtime_supervisor.out"
      exit 1
    fi
  elif ! kill -0 "${SHADOW_PID}" >/dev/null 2>&1; then
    echo "Shadow runner failed to stay up. Check: ${LOG_DIR}/shadow_intraday_index_15m_daemon.out"
    exit 1
  fi
  if ! wait_for_shadow_runtime_healthy "${SHADOW_RUNTIME_HEALTH_WAIT_SEC}"; then
    shadow_boot_pid="$(cat "${SHADOW_PID_FILE}" 2>/dev/null || true)"
    shadow_boot_alive=0
    if [[ "${shadow_boot_pid}" =~ ^[0-9]+$ ]] && kill -0 "${shadow_boot_pid}" >/dev/null 2>&1; then
      shadow_boot_alive=1
    fi
    if [[ "${LIVE_SHADOW_DAEMON_MODE}" == "1" ]] && kill -0 "${SHADOW_SUPERVISOR_PID}" >/dev/null 2>&1; then
      shadow_runtime_bootstrapping=1
      echo "Shadow runner still bootstrapping after ${SHADOW_RUNTIME_HEALTH_WAIT_SEC}s; continuing under supervisor."
    elif [[ "${shadow_boot_alive}" == "1" ]]; then
      shadow_runtime_bootstrapping=1
      echo "Shadow runner still bootstrapping after ${SHADOW_RUNTIME_HEALTH_WAIT_SEC}s; continuing while daemon stays alive."
    else
      echo "Shadow runner did not publish a healthy heartbeat within ${SHADOW_RUNTIME_HEALTH_WAIT_SEC}s. Check: ${LOG_DIR}/shadow_intraday_index_15m_daemon.out"
      cleanup_stale_shadow_supervisor
      cleanup_stale_shadow_runtime
      exit 1
    fi
  fi
  if [[ "${LIVE_SHADOW_DAEMON_MODE}" == "1" && -f "${SHADOW_SUPERVISOR_PID_FILE}" ]]; then
    SHADOW_SUPERVISOR_PID="$(cat "${SHADOW_SUPERVISOR_PID_FILE}" 2>/dev/null || printf '%s' "${SHADOW_SUPERVISOR_PID}")"
  fi
  SHADOW_PID="$(cat "${SHADOW_PID_FILE}" 2>/dev/null || true)"
  started_shadow=1
fi

if [[ "${started_shadow}" == "1" && "${shadow_db_snapshot_enabled}" == "1" && "${LIVE_SHADOW_DAEMON_MODE}" != "1" ]]; then
  env \
    SRC_DB="${ROOT_DIR}/data/nifty_options_master.duckdb" \
    DST_DIR="${SHADOW_DB_SNAPSHOT_DIR}" \
    DST_DB="${SHADOW_DB_PATH}" \
    WATCH_SEC="${SHADOW_DB_SNAPSHOT_WATCH_SEC}" \
    SHADOW_PID_FILE="${SHADOW_PID_FILE}" \
    /bin/bash "${ROOT_DIR}/run_shadow_db_snapshot_refresh.sh" > "${LOG_DIR}/shadow_db_snapshot_refresh.out" 2>&1 &
  SNAPSHOT_PID="$!"
  echo "${SNAPSHOT_PID}" > "${SHADOW_DB_SNAPSHOT_PID_FILE}"
fi

echo
if [[ "${shadow_start_deferred}" == "1" ]]; then
  echo "Live started. Shadow pending bootstrap."
elif [[ "${shadow_runtime_bootstrapping}" == "1" ]]; then
  echo "Live started. Shadow bootstrapping under supervision."
else
  echo "Live + Shadow started."
fi
if [[ "${LIVE_SHADOW_DAEMON_MODE}" == "1" ]]; then
echo "Mode: daemon (detached)"
else
  echo "Mode: attached (daemon disabled)"
fi
echo "Market PID: ${MARKET_PID}  (${MARKET_PID_FILE})"
if [[ "${shadow_start_deferred}" == "1" ]]; then
  echo "Shadow PID: pending bootstrap (${SHADOW_PID_FILE})"
else
  echo "Shadow PID: ${SHADOW_PID}  (${SHADOW_PID_FILE})"
  if [[ "${LIVE_SHADOW_DAEMON_MODE}" == "1" ]]; then
    echo "Shadow supervisor PID: ${SHADOW_SUPERVISOR_PID}  (${SHADOW_SUPERVISOR_PID_FILE})"
  fi
fi
if [[ "${shadow_db_snapshot_enabled}" == "1" && "${shadow_start_deferred}" != "1" ]]; then
  echo "Shadow DB snapshot: ${SHADOW_DB_PATH} (watch=${SHADOW_DB_SNAPSHOT_WATCH_SEC}s, pid_file=${SHADOW_DB_SNAPSHOT_PID_FILE})"
fi
if [[ -n "${SHADOW_PARQUET_MIRROR_DIR}" ]]; then
  echo "Shadow parquet mirror: ${SHADOW_PARQUET_MIRROR_DIR}"
fi
if [[ "${shadow_safe_profile_applied}" == "1" ]]; then
  echo "Shadow co-run safe profile: ON (poll_sec=${SHADOW_POLL_SEC}, baseline_refresh_sec=${SHADOW_BASELINE_REFRESH_SEC}, duckdb_mode=${SHADOW_DUCKDB_READ_MODE})"
fi
if [[ "${market_api_bootstrapping}" == "1" ]]; then
  echo "Market API bootstrap grace: pending readiness (wait_sec=${MARKET_API_STARTUP_WAIT_SEC})"
fi
if [[ "${shadow_runtime_bootstrapping}" == "1" ]]; then
  echo "Shadow bootstrap grace: pending heartbeat/sample readiness (wait_sec=${SHADOW_RUNTIME_HEALTH_WAIT_SEC})"
fi
if [[ "${shadow_start_deferred}" == "1" ]]; then
  echo "Shadow bootstrap mode: ON"
fi
echo "Provider override: ${LIVE_PROVIDER_PRIORITY_OVERRIDE} (${LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE})"
echo "Upstox WS enabled: ${LIVE_UPSTOX_WS_ENABLED}"
echo "Disabled providers: dhan=${LIVE_DISABLE_DHAN} mstock=${LIVE_DISABLE_MSTOCK} fyers=${LIVE_DISABLE_FYERS}"
echo "Live helpers: rollup=${LIVE_SNAPSHOT_ROLLUP_ENABLED} dump=${LIVE_MARKET_DUMP_ENABLED} panel=${LIVE_PANEL_ERROR_CAPTURE_ENABLED}"
echo
echo "Logs:"
echo "  tail -f ${LOG_DIR}/market_mode_supervisor.out"
echo "  tail -f ${LOG_DIR}/shadow_intraday_index_15m_daemon.out"
echo
echo "Quick status:"
echo "  ps aux | grep -E \"live_gateway|run_market_mode|shadow_execution_intraday_index_15m\" | grep -v grep"
echo
echo "Stop all:"
echo "  /bin/bash ${ROOT_DIR}/stop_live_shadow_mode.sh"

if [[ "${LIVE_SHADOW_DAEMON_MODE}" != "1" ]]; then
  cleanup_attached() {
    if [[ -f "${SHADOW_DB_SNAPSHOT_PID_FILE}" ]]; then
      local _shadow_snap_pid
      _shadow_snap_pid="$(cat "${SHADOW_DB_SNAPSHOT_PID_FILE}" 2>/dev/null || true)"
      if [[ -n "${_shadow_snap_pid}" ]]; then
        kill "${_shadow_snap_pid}" >/dev/null 2>&1 || true
      fi
      rm -f "${SHADOW_DB_SNAPSHOT_PID_FILE}"
    fi
    if [[ "${started_shadow}" == "1" && -n "${SHADOW_PID}" ]]; then
      kill "${SHADOW_PID}" >/dev/null 2>&1 || true
      rm -f "${SHADOW_PID_FILE}"
    fi
    if [[ "${started_market}" == "1" && -n "${MARKET_PID}" ]]; then
      kill "${MARKET_PID}" >/dev/null 2>&1 || true
      rm -f "${MARKET_PID_FILE}"
    fi
  }
  trap cleanup_attached INT TERM EXIT
  echo
  echo "Attached mode active. Press Ctrl+C to stop both market + shadow."
  while true; do
    if ! kill -0 "${MARKET_PID}" >/dev/null 2>&1; then
      echo "Market mode exited. Stopping shadow..."
      exit 1
    fi
    if ! kill -0 "${SHADOW_PID}" >/dev/null 2>&1; then
      echo "Shadow runner exited. Stopping market..."
      exit 1
    fi
    sleep 2
  done
fi
