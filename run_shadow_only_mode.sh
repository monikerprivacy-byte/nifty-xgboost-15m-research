#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

VENV_ACTIVATE="${ROOT_DIR}/venv/bin/activate"
VENV_PY="${ROOT_DIR}/venv/bin/python"
DETACHED_LAUNCHER="${ROOT_DIR}/launch_detached_process.py"
if [[ ! -f "${VENV_ACTIVATE}" || ! -x "${VENV_PY}" ]]; then
  echo "venv missing or invalid at: ${ROOT_DIR}/venv"
  echo "Create/fix venv first, then rerun."
  exit 1
fi

source "${VENV_ACTIVATE}"

SHADOW_MAX_SESSIONS="${SHADOW_MAX_SESSIONS:-0}"
SHADOW_POLL_SEC="${SHADOW_POLL_SEC:-20}"
SHADOW_BASELINE_REFRESH_SEC="${SHADOW_BASELINE_REFRESH_SEC:-90}"
SHADOW_PAPER_AUTOTRADE="${SHADOW_PAPER_AUTOTRADE:-1}"
SHADOW_RUNTIME_CONFIG="${SHADOW_RUNTIME_CONFIG:-${ROOT_DIR}/data/shadow_runtime_v21.json}"
SHADOW_RUNTIME_V21_ENABLED="${SHADOW_RUNTIME_V21_ENABLED:-auto}"
SHADOW_SYMBOLS="${SHADOW_SYMBOLS:-NIFTY,BANKNIFTY}"
SHADOW_ISOLATE_DB_WITH_SNAPSHOT="${SHADOW_ISOLATE_DB_WITH_SNAPSHOT:-1}"
SHADOW_DB_SNAPSHOT_WATCH_SEC="${SHADOW_DB_SNAPSHOT_WATCH_SEC:-180}"
SHADOW_DB_SNAPSHOT_DIR="${SHADOW_DB_SNAPSHOT_DIR:-${ROOT_DIR}/data/shadow_db_runtime}"
SHADOW_DB_PATH="${SHADOW_DB_PATH:-${SHADOW_DB_SNAPSHOT_DIR}/nifty_options_master.shadow.duckdb}"
SHADOW_PARQUET_MIRROR_DIR="${SHADOW_PARQUET_MIRROR_DIR:-}"
SHADOW_DUCKDB_READ_MODE="${SHADOW_DUCKDB_READ_MODE:-read_only}"
SHADOW_DUCKDB_RO_SNAPSHOT_TTL_SEC="${SHADOW_DUCKDB_RO_SNAPSHOT_TTL_SEC:-600}"
SHADOW_PREFER_PARQUET_FOR_INFERENCE="${SHADOW_PREFER_PARQUET_FOR_INFERENCE:-1}"
LIVE_SHADOW_DAEMON_MODE="${LIVE_SHADOW_DAEMON_MODE:-1}"
FORCE_RESTART="${FORCE_RESTART:-0}"
ROTATE_SHADOW_SESSION_FILES="${ROTATE_SHADOW_SESSION_FILES:-${FORCE_RESTART}}"
SHADOW_RUNTIME_HEALTH_WAIT_SEC="${SHADOW_RUNTIME_HEALTH_WAIT_SEC:-45}"

SHADOW_PID_FILE="${LOG_DIR}/shadow_intraday_index_15m_daemon.pid"
SHADOW_SUPERVISOR_PID_FILE="${LOG_DIR}/shadow_runtime_supervisor.pid"
SHADOW_HEARTBEAT_FILE="${LOG_DIR}/shadow_intraday_index_15m_heartbeat.json"
SHADOW_HEARTBEAT_STALE_SEC="${SHADOW_HEARTBEAT_STALE_SEC:-90}"
SHADOW_DB_SNAPSHOT_PID_FILE="${LOG_DIR}/shadow_db_snapshot_refresh.pid"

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

find_snapshot_pid() {
  local ps_out row pid cmd
  ps_out="$(ps -ax -o pid=,command= 2>/dev/null || true)"
  while IFS= read -r row; do
    pid="$(awk '{print $1}' <<< "${row}")"
    cmd="${row#${pid}}"
    cmd="${cmd#"${cmd%%[![:space:]]*}"}"
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    [[ "${pid}" == "$$" ]] && continue
    [[ "${cmd}" == *"${ROOT_DIR}/run_shadow_db_snapshot_refresh.sh"* ]] || continue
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

cleanup_snapshot_runtime() {
  local stale_pid=""
  stale_pid="$(cat "${SHADOW_DB_SNAPSHOT_PID_FILE}" 2>/dev/null || true)"
  if [[ "${stale_pid}" =~ ^[0-9]+$ ]]; then
    kill -15 "${stale_pid}" >/dev/null 2>&1 || true
    sleep 1
    if kill -0 "${stale_pid}" >/dev/null 2>&1; then
      kill -9 "${stale_pid}" >/dev/null 2>&1 || true
    fi
  fi
  rm -f "${SHADOW_DB_SNAPSHOT_PID_FILE}"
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

if [[ "${FORCE_RESTART}" == "1" ]]; then
  pkill -f "run_shadow_db_snapshot_refresh.sh|shadow_execution_intraday_index_15m.py|shadow_runtime_supervisor.py" >/dev/null 2>&1 || true
  rm -f "${SHADOW_HEARTBEAT_FILE}"
  cleanup_snapshot_runtime
  cleanup_stale_shadow_supervisor
  cleanup_stale_shadow_runtime
fi

shadow_running=0
supervisor_running=0
started_shadow=0
shadow_runtime_bootstrapping=0
if pid_alive_from_file "${SHADOW_PID_FILE}" "${ROOT_DIR}/shadow_execution_intraday_index_15m.py"; then
  if shadow_runtime_healthy >/dev/null 2>&1; then
    shadow_running=1
  else
    cleanup_stale_shadow_runtime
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
    cleanup_snapshot_runtime
    cleanup_stale_shadow_runtime
  fi
fi

if [[ "${FORCE_RESTART}" != "1" && "${shadow_running}" == "1" ]]; then
  SHADOW_PID="$(cat "${SHADOW_PID_FILE}" 2>/dev/null || true)"
  echo "Shadow-only runner already running (pid=${SHADOW_PID})."
  echo "Set FORCE_RESTART=1 for a clean restart."
  exit 0
fi

if [[ "${ROTATE_SHADOW_SESSION_FILES}" == "1" && "${shadow_running}" != "1" ]]; then
  if [[ -f "${LOG_DIR}/shadow_intraday_index_15m_state.json" ]]; then
    mv "${LOG_DIR}/shadow_intraday_index_15m_state.json" "${LOG_DIR}/shadow_intraday_index_15m_state_$(date +%Y%m%d_%H%M%S).json"
  fi
  if [[ -f "${LOG_DIR}/shadow_intraday_index_15m_predictions.jsonl" ]]; then
    mv "${LOG_DIR}/shadow_intraday_index_15m_predictions.jsonl" "${LOG_DIR}/shadow_intraday_index_15m_predictions_$(date +%Y%m%d_%H%M%S).jsonl"
  fi
fi

shadow_db_snapshot_enabled="${SHADOW_ISOLATE_DB_WITH_SNAPSHOT}"
if [[ "${shadow_db_snapshot_enabled}" != "1" ]]; then
  shadow_db_snapshot_enabled="0"
fi

if [[ "${shadow_running}" != "1" && "${shadow_db_snapshot_enabled}" == "1" ]]; then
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

echo "Starting shadow-only runner (symbols=${SHADOW_SYMBOLS}, max_sessions=${SHADOW_MAX_SESSIONS}, poll_sec=${SHADOW_POLL_SEC}, baseline_refresh_sec=${SHADOW_BASELINE_REFRESH_SEC}, ${SHADOW_MODE_LABEL}, runtime_v21=${SHADOW_RUNTIME_V21_ENABLED}, cfg=${SHADOW_RUNTIME_CONFIG}, isolated_db=${shadow_db_snapshot_enabled}) ..."
: > "${LOG_DIR}/shadow_intraday_index_15m_daemon.out"
SHADOW_SUPERVISOR_PID=""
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
  echo "${SHADOW_SUPERVISOR_PID}" > "${SHADOW_SUPERVISOR_PID_FILE}"
else
  env "${SHADOW_ENV[@]}" "${VENV_PY}" "${ROOT_DIR}/shadow_execution_intraday_index_15m.py" "${SHADOW_ARGS[@]}" > "${LOG_DIR}/shadow_intraday_index_15m_daemon.out" 2>&1 &
  SHADOW_PID="$!"
  echo "${SHADOW_PID}" > "${SHADOW_PID_FILE}"
fi
sleep 2
if [[ "${LIVE_SHADOW_DAEMON_MODE}" == "1" ]]; then
  if ! kill -0 "${SHADOW_SUPERVISOR_PID}" >/dev/null 2>&1; then
    echo "Shadow-only supervisor failed to stay up. Check: ${LOG_DIR}/shadow_runtime_supervisor.out"
    exit 1
  fi
elif ! kill -0 "${SHADOW_PID}" >/dev/null 2>&1; then
  echo "Shadow-only runner failed to stay up. Check: ${LOG_DIR}/shadow_intraday_index_15m_daemon.out"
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
    echo "Shadow-only runner still bootstrapping after ${SHADOW_RUNTIME_HEALTH_WAIT_SEC}s; continuing under supervisor."
  elif [[ "${shadow_boot_alive}" == "1" ]]; then
    shadow_runtime_bootstrapping=1
    echo "Shadow-only runner still bootstrapping after ${SHADOW_RUNTIME_HEALTH_WAIT_SEC}s; continuing while daemon stays alive."
  else
    echo "Shadow-only runner did not publish a healthy heartbeat within ${SHADOW_RUNTIME_HEALTH_WAIT_SEC}s. Check: ${LOG_DIR}/shadow_intraday_index_15m_daemon.out"
    cleanup_stale_shadow_supervisor
    cleanup_stale_shadow_runtime
    exit 1
  fi
fi
SHADOW_PID="$(cat "${SHADOW_PID_FILE}" 2>/dev/null || true)"
started_shadow=1

SNAPSHOT_PID=""
if [[ "${started_shadow}" == "1" && "${shadow_db_snapshot_enabled}" == "1" && "${LIVE_SHADOW_DAEMON_MODE}" != "1" ]]; then
  existing_snapshot_pid="$(find_snapshot_pid || true)"
  if [[ -n "${existing_snapshot_pid}" ]]; then
    SNAPSHOT_PID="${existing_snapshot_pid}"
  else
    : > "${LOG_DIR}/shadow_db_snapshot_refresh.out"
    if [[ "${LIVE_SHADOW_DAEMON_MODE}" == "1" ]]; then
      SNAPSHOT_PID="$(
        launch_detached_process \
          "${LOG_DIR}/shadow_db_snapshot_refresh.out" \
          env \
          SRC_DB="${ROOT_DIR}/data/nifty_options_master.duckdb" \
          DST_DIR="${SHADOW_DB_SNAPSHOT_DIR}" \
          DST_DB="${SHADOW_DB_PATH}" \
          WATCH_SEC="${SHADOW_DB_SNAPSHOT_WATCH_SEC}" \
          SHADOW_PID_FILE="${SHADOW_PID_FILE}" \
          /bin/bash "${ROOT_DIR}/run_shadow_db_snapshot_refresh.sh"
      )"
    else
      env \
        SRC_DB="${ROOT_DIR}/data/nifty_options_master.duckdb" \
        DST_DIR="${SHADOW_DB_SNAPSHOT_DIR}" \
        DST_DB="${SHADOW_DB_PATH}" \
        WATCH_SEC="${SHADOW_DB_SNAPSHOT_WATCH_SEC}" \
        SHADOW_PID_FILE="${SHADOW_PID_FILE}" \
        /bin/bash "${ROOT_DIR}/run_shadow_db_snapshot_refresh.sh" > "${LOG_DIR}/shadow_db_snapshot_refresh.out" 2>&1 &
      SNAPSHOT_PID="$!"
    fi
  fi
  if [[ -n "${SNAPSHOT_PID}" ]]; then
    echo "${SNAPSHOT_PID}" > "${SHADOW_DB_SNAPSHOT_PID_FILE}"
  fi
fi

echo
if [[ "${shadow_runtime_bootstrapping}" == "1" ]]; then
  echo "Shadow-only started. Runtime still bootstrapping."
else
  echo "Shadow-only started."
fi
if [[ "${LIVE_SHADOW_DAEMON_MODE}" == "1" ]]; then
  echo "Mode: daemon (detached)"
else
  echo "Mode: attached"
fi
echo "Shadow PID: ${SHADOW_PID}  (${SHADOW_PID_FILE})"
if [[ "${LIVE_SHADOW_DAEMON_MODE}" == "1" ]]; then
  echo "Shadow supervisor PID: ${SHADOW_SUPERVISOR_PID}  (${SHADOW_SUPERVISOR_PID_FILE})"
fi
if [[ "${shadow_db_snapshot_enabled}" == "1" ]]; then
  echo "Shadow DB snapshot: ${SHADOW_DB_PATH} (watch=${SHADOW_DB_SNAPSHOT_WATCH_SEC}s, pid_file=${SHADOW_DB_SNAPSHOT_PID_FILE})"
fi
if [[ -n "${SHADOW_PARQUET_MIRROR_DIR}" ]]; then
  echo "Shadow parquet mirror: ${SHADOW_PARQUET_MIRROR_DIR}"
fi
if [[ "${shadow_runtime_bootstrapping}" == "1" ]]; then
  echo "Shadow bootstrap grace: pending heartbeat/sample readiness (wait_sec=${SHADOW_RUNTIME_HEALTH_WAIT_SEC})"
fi
echo "Freshness note: if live gateway is off, shadow will run on whatever data already exists in DB/snapshot."
echo "Logs:"
echo "  ${LOG_DIR}/shadow_intraday_index_15m_daemon.out"
if [[ "${shadow_db_snapshot_enabled}" == "1" ]]; then
  echo "  ${LOG_DIR}/shadow_db_snapshot_refresh.out"
fi
