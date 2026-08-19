#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

CANONICAL_ROOT="${SHAKTI_CANONICAL_ROOT:-/Users/shakti/shakti_project}"
if command -v python3 >/dev/null 2>&1 && [[ -n "${CANONICAL_ROOT}" ]]; then
  if ! ROOT_DIR="${ROOT_DIR}" CANONICAL_ROOT="${CANONICAL_ROOT}" python3 - <<'PY'
from pathlib import Path
import os
import sys

root_dir = Path(os.environ["ROOT_DIR"]).expanduser().resolve()
canon = Path(os.environ["CANONICAL_ROOT"]).expanduser().resolve()
if root_dir != canon:
    print(f"Refusing to start market mode from non-canonical root: {root_dir}", file=sys.stderr)
    print(f"Canonical root is: {canon}", file=sys.stderr)
    sys.exit(1)
PY
  then
    exit 1
  fi
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8900}"
RELOAD="${RELOAD:-0}"
LIVE_SNAPSHOT_ROLLUP_ENABLED="${LIVE_SNAPSHOT_ROLLUP_ENABLED:-1}"
LIVE_SNAPSHOT_ROLLUP_WATCH_SEC="${LIVE_SNAPSHOT_ROLLUP_WATCH_SEC:-300}"
LIVE_MARKET_DUMP_ENABLED="${LIVE_MARKET_DUMP_ENABLED:-0}"
LIVE_MARKET_DUMP_START_CLOCK="${LIVE_MARKET_DUMP_START_CLOCK:-09:15}"
LIVE_MARKET_DUMP_DEADLINE="${LIVE_MARKET_DUMP_DEADLINE:-15:30}"
LIVE_MARKET_DUMP_OUTPUT_DIR="${LIVE_MARKET_DUMP_OUTPUT_DIR:-}"
LIVE_MARKET_DUMP_CAPTURE_MODE="${LIVE_MARKET_DUMP_CAPTURE_MODE:-mechanics_compact}"
LIVE_MARKET_ARCHIVE_ENABLED="${LIVE_MARKET_ARCHIVE_ENABLED:-1}"
LIVE_PANEL_ERROR_CAPTURE_ENABLED="${LIVE_PANEL_ERROR_CAPTURE_ENABLED:-1}"
HELPER_WATCHDOG_SEC="${HELPER_WATCHDOG_SEC:-15}"
# Gateway supervisor fail-safe:
# - auto restart on non-zero exit
# - bounded retry with cooldown backoff to avoid restart storms
GATEWAY_AUTO_RESTART="${GATEWAY_AUTO_RESTART:-1}"
GATEWAY_RESTART_MAX="${GATEWAY_RESTART_MAX:-12}"
GATEWAY_RESTART_COOLDOWN_SEC="${GATEWAY_RESTART_COOLDOWN_SEC:-20}"
GATEWAY_RESTART_COOLDOWN_STEP_SEC="${GATEWAY_RESTART_COOLDOWN_STEP_SEC:-10}"
GATEWAY_RESTART_COOLDOWN_MAX_SEC="${GATEWAY_RESTART_COOLDOWN_MAX_SEC:-180}"
GATEWAY_RESTART_RC1_EXTRA_SEC="${GATEWAY_RESTART_RC1_EXTRA_SEC:-20}"
PY_BIN="${ROOT_DIR}/venv/bin/python"
resolve_certifi_ca() {
  "${PY_BIN}" - <<'PY' 2>/dev/null || true
import os
import sysconfig

purelib = sysconfig.get_paths().get("purelib")
if purelib:
    path = os.path.join(purelib, "certifi", "cacert.pem")
    if os.path.isfile(path):
        print(path)
PY
}

if [[ -x "${PY_BIN}" ]]; then
  CERTIFI_CA="$(resolve_certifi_ca)"
  if [[ -n "${CERTIFI_CA}" && -f "${CERTIFI_CA}" ]]; then
    export SSL_CERT_FILE="${SSL_CERT_FILE:-${CERTIFI_CA}}"
    export REQUESTS_CA_BUNDLE="${REQUESTS_CA_BUNDLE:-${CERTIFI_CA}}"
    export CURL_CA_BUNDLE="${CURL_CA_BUNDLE:-${CERTIFI_CA}}"
  fi
fi

# Ensure child launcher (`run_live_gateway.sh`) receives the intended market-mode
# host/port plus explicit helper ownership. Market mode is the single owner of
# rollup/dump/panel/archive helpers; the child gateway should not auto-spawn them.
export HOST PORT RELOAD
export LIVE_SNAPSHOT_ROLLUP_ENABLED LIVE_SNAPSHOT_ROLLUP_WATCH_SEC
export LIVE_MARKET_DUMP_ENABLED LIVE_MARKET_DUMP_START_CLOCK LIVE_MARKET_DUMP_DEADLINE LIVE_MARKET_DUMP_OUTPUT_DIR LIVE_MARKET_DUMP_CAPTURE_MODE
export LIVE_MARKET_ARCHIVE_ENABLED LIVE_PANEL_ERROR_CAPTURE_ENABLED HELPER_WATCHDOG_SEC
export LIVE_GATEWAY_HELPERS_OWNED_BY_PARENT="${LIVE_GATEWAY_HELPERS_OWNED_BY_PARENT:-1}"

pid_port_slug() {
  printf "%s" "${1:-}" | tr -c 'A-Za-z0-9._-' '_'
}

PORT_SLUG="$(pid_port_slug "${PORT}")"
MARKET_PID_FILE="${ROOT_DIR}/logs/market_mode_supervisor_${PORT_SLUG}.pid"
LIVE_ROLLUP_PID_FILE="${ROOT_DIR}/logs/live_snapshot_rollup_${PORT_SLUG}.pid"
LIVE_DUMP_PID_FILE="${ROOT_DIR}/logs/live_market_dump_${PORT_SLUG}.pid"
LIVE_ERROR_PID_FILE="${ROOT_DIR}/logs/live_panel_error_capture_${PORT_SLUG}.pid"
LEGACY_MARKET_PID_FILE="${ROOT_DIR}/logs/market_mode_supervisor.pid"
LEGACY_LIVE_ROLLUP_PID_FILE="${ROOT_DIR}/logs/live_snapshot_rollup.pid"
LEGACY_LIVE_DUMP_PID_FILE="${ROOT_DIR}/logs/live_market_dump.pid"
LEGACY_LIVE_ERROR_PID_FILE="${ROOT_DIR}/logs/live_panel_error_capture.pid"

market_mode_pid_alive() {
  local pid="${1:-}"
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 1
  kill -0 "${pid}" >/dev/null 2>&1 || return 1
}

market_mode_pid_matches() {
  local pid="${1:-}"
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 1
  local cmd
  cmd="$(ps -p "${pid}" -o command= 2>/dev/null || true)"
  [[ "${cmd}" == *"${ROOT_DIR}/run_market_mode.sh"* ]]
}

market_mode_cmd_matches_target() {
  local cmd="${1:-}"
  [[ -n "${cmd}" ]] || return 1
  [[ "${cmd}" == *"${ROOT_DIR}/run_market_mode.sh"* ]] || return 1
  if [[ "${cmd}" == *"PORT=${PORT}"* || "${cmd}" == *"--port ${PORT}"* || "${cmd}" == *"--port=${PORT}"* ]]; then
    return 0
  fi
  return 1
}

find_other_market_mode_pid() {
  local ps_out row pid cmd
  ps_out="$(ps -ax -o pid=,command= 2>/dev/null || true)"
  while IFS= read -r row; do
    pid="$(awk '{print $1}' <<< "${row}")"
    cmd="${row#${pid}}"
    cmd="${cmd#"${cmd%%[![:space:]]*}"}"
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    [[ "${pid}" == "$$" ]] && continue
    market_mode_cmd_matches_target "${cmd}" || continue
    if market_mode_pid_alive "${pid}"; then
      printf "%s" "${pid}"
      return 0
    fi
  done <<< "${ps_out}"
  return 1
}

remove_market_pid_file() {
  local pid_file owner_pid
  for pid_file in "${MARKET_PID_FILE}" "${LEGACY_MARKET_PID_FILE}"; do
    if [[ -f "${pid_file}" ]]; then
      owner_pid="$(cat "${pid_file}" 2>/dev/null || true)"
      if [[ "${owner_pid}" == "$$" ]]; then
        rm -f "${pid_file}"
      fi
    fi
  done
}

clear_helper_pid_files() {
  rm -f \
    "${LIVE_ROLLUP_PID_FILE}" \
    "${LIVE_DUMP_PID_FILE}" \
    "${LIVE_ERROR_PID_FILE}" \
    "${LEGACY_LIVE_ROLLUP_PID_FILE}" \
    "${LEGACY_LIVE_DUMP_PID_FILE}" \
    "${LEGACY_LIVE_ERROR_PID_FILE}"
}

claim_market_mode_pid() {
  mkdir -p "${ROOT_DIR}/logs"

  local existing_pid=""
  if [[ -f "${MARKET_PID_FILE}" ]]; then
    existing_pid="$(cat "${MARKET_PID_FILE}" 2>/dev/null || true)"
    if [[ "${existing_pid}" == "$$" ]]; then
      return 0
    fi
    if market_mode_pid_alive "${existing_pid}"; then
      if market_mode_pid_matches "${existing_pid}"; then
        echo "Market mode already running on http://${HOST}:${PORT} (pid=${existing_pid}). Refusing duplicate start."
        exit 0
      fi
      # Stale/reused PID file: process exists but is not this launcher.
      rm -f "${MARKET_PID_FILE}"
    else
      rm -f "${MARKET_PID_FILE}"
    fi
  fi

  existing_pid="$(find_other_market_mode_pid || true)"
  if [[ -n "${existing_pid}" ]]; then
    printf "%s\n" "${existing_pid}" > "${MARKET_PID_FILE}"
    echo "Market mode already running on http://${HOST}:${PORT} (pid=${existing_pid}). Refusing duplicate start."
    exit 0
  fi

  if ( set -o noclobber; printf "%s\n" "$$" > "${MARKET_PID_FILE}" ) 2>/dev/null; then
    return 0
  fi

  existing_pid="$(cat "${MARKET_PID_FILE}" 2>/dev/null || true)"
  if [[ "${existing_pid}" == "$$" ]]; then
    return 0
  fi
  if market_mode_pid_alive "${existing_pid}"; then
    if market_mode_pid_matches "${existing_pid}"; then
      echo "Market mode already running on http://${HOST}:${PORT} (pid=${existing_pid}). Refusing duplicate start."
      exit 0
    fi
  fi

  rm -f "${MARKET_PID_FILE}"
  printf "%s\n" "$$" > "${MARKET_PID_FILE}"
}

ps_out="$(ps -ax -o pid=,command= 2>/dev/null || true)"
sync_conflicts="$(printf "%s\n" "${ps_out}" | awk '
  BEGIN {IGNORECASE=1}
  /upstox_intraday_sync\.py|run_upstox_intraday_sync\.sh/ {print}
')"

if [[ -n "${sync_conflicts}" ]]; then
  echo "Market mode blocked: heavy Upstox sync is active." >&2
  echo "Finish/stop sync first, then start live market mode." >&2
  echo "${sync_conflicts}" >&2
  exit 2
fi

export PREFER_PARQUET_FOR_INFERENCE="${PREFER_PARQUET_FOR_INFERENCE:-1}"
export DUCKDB_READ_MODE="${DUCKDB_READ_MODE:-rw_prefer}"
export DUCKDB_RO_SNAPSHOT_TTL_SEC="${DUCKDB_RO_SNAPSHOT_TTL_SEC:-180}"
export DUCKDB_LOCK_WARN_INTERVAL_SEC="${DUCKDB_LOCK_WARN_INTERVAL_SEC:-180}"
export LIVE_PROVIDER_PRIORITY_OVERRIDE="${LIVE_PROVIDER_PRIORITY_OVERRIDE:-dhan,upstox,db}"
export LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE="${LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE:-ordered}"
export AUTO_KILL_PORT="${AUTO_KILL_PORT:-1}"
export LIVE_DISABLE_DHAN="${LIVE_DISABLE_DHAN:-0}"
export LIVE_DISABLE_MSTOCK="${LIVE_DISABLE_MSTOCK:-1}"
export LIVE_DISABLE_FYERS="${LIVE_DISABLE_FYERS:-1}"
export LIVE_UPSTOX_WS_ENABLED="${LIVE_UPSTOX_WS_ENABLED:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

echo "==============================================="
echo "MARKET MODE"
echo "==============================================="
echo "Purpose: live panel + live feed capture"
echo "Heavy sync: blocked"
echo "Parquet-first inference: ${PREFER_PARQUET_FOR_INFERENCE}"
echo "DuckDB read mode: ${DUCKDB_READ_MODE}"
echo "Provider override: ${LIVE_PROVIDER_PRIORITY_OVERRIDE} (${LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE})"
echo "Live snapshot parquet rollup: ${LIVE_SNAPSHOT_ROLLUP_ENABLED}"
echo "Gateway auto-restart: ${GATEWAY_AUTO_RESTART} (max=${GATEWAY_RESTART_MAX}, base=${GATEWAY_RESTART_COOLDOWN_SEC}s)"
echo "URL: http://${HOST}:${PORT}"
echo "==============================================="

rollup_pid=""
dump_pid=""
error_pid=""
helper_watchdog_pid=""
archive_log_path="${ROOT_DIR}/logs/live_market_archive_runner.out"
dump_latest_path="${ROOT_DIR}/logs/live_market_dump_latest.json"
error_latest_path="${ROOT_DIR}/logs/live_panel_error_capture_latest.json"
pid_alive() {
  local pid="${1:-}"
  [[ -n "${pid}" ]] || return 1
  kill -0 "${pid}" >/dev/null 2>&1
}
helper_pid_from_file() {
  local pid_file="${1:-}"
  [[ -n "${pid_file}" && -f "${pid_file}" ]] || return 1
  local pid=""
  pid="$(tr -d '[:space:]' < "${pid_file}" 2>/dev/null || true)"
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 1
  printf '%s' "${pid}"
}
helper_pid_matches_cmd() {
  local pid="${1:-}"
  local expected="${2:-}"
  [[ "${pid}" =~ ^[0-9]+$ && -n "${expected}" ]] || return 1
  local cmd=""
  cmd="$(ps -p "${pid}" -o command= 2>/dev/null || true)"
  [[ -n "${cmd}" && "${cmd}" == *"${expected}"* ]]
}
helper_pid_file_alive() {
  local pid_file="${1:-}"
  local expected="${2:-}"
  local pid=""
  pid="$(helper_pid_from_file "${pid_file}")" || return 1
  pid_alive "${pid}" || return 1
  helper_pid_matches_cmd "${pid}" "${expected}" || return 1
  printf '%s' "${pid}"
}
helper_pid_file_reset_if_stale() {
  local pid_file="${1:-}"
  local expected="${2:-}"
  [[ -n "${pid_file}" && -f "${pid_file}" ]] || return 0
  local pid=""
  pid="$(helper_pid_from_file "${pid_file}" || true)"
  if [[ -n "${pid}" ]] && pid_alive "${pid}" && helper_pid_matches_cmd "${pid}" "${expected}"; then
    return 0
  fi
  rm -f "${pid_file}"
}
helper_session_sealed() {
  local latest_path="${1:-}"
  [[ -n "${latest_path}" && -f "${latest_path}" && -x "${PY_BIN}" ]] || return 1
  local sealed=""
  sealed="$("${PY_BIN}" -c 'import json,sys
from datetime import datetime, time
from zoneinfo import ZoneInfo
p = sys.argv[1]
try:
    with open(p, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    if not obj.get("finished"):
        raise SystemExit(0)
    reason = str(obj.get("stop_reason", "") or "").strip()
    if reason not in {"market_closed_session", "deadline_reached"}:
        raise SystemExit(0)
    helper_txt = str(obj.get("start_at", "") or obj.get("now", "") or "").strip()
    if not helper_txt:
        raise SystemExit(0)
    tz = ZoneInfo("Asia/Kolkata")
    helper_dt = datetime.fromisoformat(helper_txt)
    if helper_dt.tzinfo is None:
        helper_dt = helper_dt.replace(tzinfo=tz)
    helper_dt = helper_dt.astimezone(tz)
    now_local = datetime.now(tz)
    if helper_dt.date() != now_local.date():
        raise SystemExit(0)
    if helper_dt.timetz().replace(tzinfo=None) < time(9, 15):
        raise SystemExit(0)
    print(reason)
except SystemExit:
    pass
except Exception:
    pass
' "${latest_path}" 2>/dev/null || true)"
  [[ -n "${sealed}" ]]
}
start_rollup_helper() {
  WATCH_SEC="${LIVE_SNAPSHOT_ROLLUP_WATCH_SEC}" /bin/bash "${ROOT_DIR}/run_live_snapshot_rollup.sh" > "${ROOT_DIR}/logs/live_snapshot_rollup.out" 2>&1 &
  rollup_pid="$!"
  printf "%s\n" "${rollup_pid}" > "${LIVE_ROLLUP_PID_FILE}"
  echo "Live snapshot rollup PID: ${rollup_pid}"
}
start_dump_helper() {
  local running_pid=""
  running_pid="$(helper_pid_file_alive "${LIVE_DUMP_PID_FILE}" "${ROOT_DIR}/capture_live_market_dump.py" || true)"
  if [[ -z "${running_pid}" ]]; then
    running_pid="$(helper_pid_file_alive "${LEGACY_LIVE_DUMP_PID_FILE}" "${ROOT_DIR}/capture_live_market_dump.py" || true)"
  fi
  if [[ -n "${running_pid}" ]]; then
    dump_pid="${running_pid}"
    echo "Live market dump PID: ${dump_pid}"
    return 0
  fi
  helper_pid_file_reset_if_stale "${LIVE_DUMP_PID_FILE}" "${ROOT_DIR}/capture_live_market_dump.py"
  helper_pid_file_reset_if_stale "${LEGACY_LIVE_DUMP_PID_FILE}" "${ROOT_DIR}/capture_live_market_dump.py"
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
  "${PY_BIN}" "${ROOT_DIR}/capture_live_market_dump.py" "${dump_args[@]}" > "${ROOT_DIR}/logs/live_market_dump_runner.out" 2>&1 &
  dump_pid="$!"
  echo "Live market dump PID: ${dump_pid}"
}
start_error_helper() {
  local running_pid=""
  running_pid="$(helper_pid_file_alive "${LIVE_ERROR_PID_FILE}" "${ROOT_DIR}/capture_live_panel_errors.py" || true)"
  if [[ -z "${running_pid}" ]]; then
    running_pid="$(helper_pid_file_alive "${LEGACY_LIVE_ERROR_PID_FILE}" "${ROOT_DIR}/capture_live_panel_errors.py" || true)"
  fi
  if [[ -n "${running_pid}" ]]; then
    error_pid="${running_pid}"
    echo "Live panel error capture PID: ${error_pid}"
    return 0
  fi
  helper_pid_file_reset_if_stale "${LIVE_ERROR_PID_FILE}" "${ROOT_DIR}/capture_live_panel_errors.py"
  helper_pid_file_reset_if_stale "${LEGACY_LIVE_ERROR_PID_FILE}" "${ROOT_DIR}/capture_live_panel_errors.py"
  "${PY_BIN}" "${ROOT_DIR}/capture_live_panel_errors.py" \
    --api-base "http://${HOST}:${PORT}" \
    --bootstrap-bytes 0 \
    --api-startup-grace-sec 120 \
    --pid-file "${LIVE_ERROR_PID_FILE}" \
    > "${ROOT_DIR}/logs/live_panel_error_capture_runner.out" 2>&1 &
  error_pid="$!"
  echo "Live panel error capture PID: ${error_pid}"
}
maybe_archive_sealed_session() {
  if [[ "${LIVE_MARKET_DUMP_ENABLED}" != "1" || "${LIVE_MARKET_ARCHIVE_ENABLED}" != "1" || ! -x "${PY_BIN}" ]]; then
    return 0
  fi
  local archive_out=""
  archive_out="$("${PY_BIN}" "${ROOT_DIR}/auto_archive_live_market_session.py" --quiet-skip 2>>"${archive_log_path}" || true)"
  if [[ -n "${archive_out}" ]]; then
    printf '%s\n' "${archive_out}" >> "${archive_log_path}"
  fi
}
ensure_helpers_running() {
  if [[ "${LIVE_SNAPSHOT_ROLLUP_ENABLED}" == "1" ]] && ! pid_alive "${rollup_pid}"; then
    start_rollup_helper
  fi
  local running_dump_pid=""
  running_dump_pid="$(helper_pid_file_alive "${LIVE_DUMP_PID_FILE}" "${ROOT_DIR}/capture_live_market_dump.py" || true)"
  if [[ -z "${running_dump_pid}" ]]; then
    running_dump_pid="$(helper_pid_file_alive "${LEGACY_LIVE_DUMP_PID_FILE}" "${ROOT_DIR}/capture_live_market_dump.py" || true)"
  fi
  if [[ -n "${running_dump_pid}" ]]; then
    dump_pid="${running_dump_pid}"
  fi
  if [[ -x "${PY_BIN}" && "${LIVE_MARKET_DUMP_ENABLED}" == "1" ]] && ! pid_alive "${dump_pid}" && ! helper_session_sealed "${dump_latest_path}"; then
    start_dump_helper
  fi
  local running_error_pid=""
  running_error_pid="$(helper_pid_file_alive "${LIVE_ERROR_PID_FILE}" "${ROOT_DIR}/capture_live_panel_errors.py" || true)"
  if [[ -z "${running_error_pid}" ]]; then
    running_error_pid="$(helper_pid_file_alive "${LEGACY_LIVE_ERROR_PID_FILE}" "${ROOT_DIR}/capture_live_panel_errors.py" || true)"
  fi
  if [[ -n "${running_error_pid}" ]]; then
    error_pid="${running_error_pid}"
  fi
  if [[ -x "${PY_BIN}" && "${LIVE_PANEL_ERROR_CAPTURE_ENABLED}" == "1" ]] && ! pid_alive "${error_pid}" && ! helper_session_sealed "${error_latest_path}"; then
    start_error_helper
  fi
}
helper_watchdog_loop() {
  while true; do
    sleep "${HELPER_WATCHDOG_SEC}" || break
    ensure_helpers_running
    maybe_archive_sealed_session
  done
}
cleanup() {
  remove_market_pid_file
  if [[ -n "${rollup_pid}" ]]; then
    kill "${rollup_pid}" >/dev/null 2>&1 || true
    wait "${rollup_pid}" >/dev/null 2>&1 || true
  fi
  if [[ -n "${dump_pid}" ]]; then
    kill "${dump_pid}" >/dev/null 2>&1 || true
    wait "${dump_pid}" >/dev/null 2>&1 || true
  fi
  if [[ -n "${error_pid}" ]]; then
    kill "${error_pid}" >/dev/null 2>&1 || true
    wait "${error_pid}" >/dev/null 2>&1 || true
  fi
  if [[ -n "${helper_watchdog_pid}" ]]; then
    kill "${helper_watchdog_pid}" >/dev/null 2>&1 || true
    wait "${helper_watchdog_pid}" >/dev/null 2>&1 || true
  fi
  clear_helper_pid_files
}
trap cleanup EXIT INT TERM

claim_market_mode_pid

ensure_helpers_running
maybe_archive_sealed_session
helper_watchdog_loop &
helper_watchdog_pid="$!"

run_count=0
while true; do
  run_count=$((run_count + 1))
  ensure_helpers_running
  maybe_archive_sealed_session
  set +e
  /bin/bash "${ROOT_DIR}/run_live_gateway.sh"
  rc=$?
  set -e
  if [[ "${rc}" -eq 0 ]]; then
    echo "Live gateway exited cleanly (rc=0)."
    exit 0
  fi

  echo "Live gateway exited with rc=${rc} (run=${run_count})."
  if [[ "${GATEWAY_AUTO_RESTART}" != "1" ]]; then
    echo "Gateway auto-restart disabled. Exiting market mode."
    exit "${rc}"
  fi

  if [[ "${GATEWAY_RESTART_MAX}" -gt 0 && "${run_count}" -ge "${GATEWAY_RESTART_MAX}" ]]; then
    echo "Gateway restart limit reached (${GATEWAY_RESTART_MAX}). Exiting market mode."
    exit "${rc}"
  fi

  cooldown=$((GATEWAY_RESTART_COOLDOWN_SEC + (run_count - 1) * GATEWAY_RESTART_COOLDOWN_STEP_SEC))
  if [[ "${rc}" -eq 1 ]]; then
    cooldown=$((cooldown + GATEWAY_RESTART_RC1_EXTRA_SEC))
  fi
  if [[ "${cooldown}" -gt "${GATEWAY_RESTART_COOLDOWN_MAX_SEC}" ]]; then
    cooldown="${GATEWAY_RESTART_COOLDOWN_MAX_SEC}"
  fi
  if [[ "${cooldown}" -lt 1 ]]; then
    cooldown=1
  fi
  echo "Restarting live gateway in ${cooldown}s ..."
  sleep "${cooldown}"
done
