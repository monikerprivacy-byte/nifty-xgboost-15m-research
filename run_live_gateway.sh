#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

CANONICAL_ROOT="${SHAKTI_CANONICAL_ROOT:-/Users/shakti/shakti_project}"
if command -v python3 >/dev/null 2>&1 && [[ -n "${CANONICAL_ROOT}" ]]; then
  if ! ROOT_DIR="${ROOT_DIR}" CANONICAL_ROOT="${CANONICAL_ROOT}" python3 - <<'PY'
from pathlib import Path
import os
import sys

root_dir = Path(os.environ["ROOT_DIR"]).expanduser().resolve()
canon = Path(os.environ["CANONICAL_ROOT"]).expanduser().resolve()
if root_dir != canon:
    print(f"Refusing to start live gateway from non-canonical root: {root_dir}", file=sys.stderr)
    print(f"Canonical root is: {canon}", file=sys.stderr)
    sys.exit(1)
PY
  then
    exit 1
  fi
fi

resolve_python() {
  local candidates=(
    "${ROOT_DIR}/venv/bin/python"
  )
  local py
  for py in "${candidates[@]}"; do
    [[ -n "${py}" && -x "${py}" ]] || continue
    if "${py}" - <<'PY' >/dev/null 2>&1
import importlib.util
import sys
mods = ("fastapi", "uvicorn", "duckdb", "xgboost", "numpy", "polars", "sklearn")
sys.exit(0 if all(importlib.util.find_spec(m) for m in mods) else 1)
PY
    then
      printf "%s" "${py}"
      return 0
    fi
  done
  return 1
}

if ! PY_BIN="$(resolve_python)"; then
  echo "Could not find a usable Python environment with required packages."
  echo "Tried:"
  echo "  - ${ROOT_DIR}/venv/bin/python"
  exit 1
fi

mkdir -p "${ROOT_DIR}/logs"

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

CERTIFI_CA="$(resolve_certifi_ca)"
if [[ -n "${CERTIFI_CA}" && -f "${CERTIFI_CA}" ]]; then
  export SSL_CERT_FILE="${SSL_CERT_FILE:-${CERTIFI_CA}}"
  export REQUESTS_CA_BUNDLE="${REQUESTS_CA_BUNDLE:-${CERTIFI_CA}}"
  export CURL_CA_BUNDLE="${CURL_CA_BUNDLE:-${CERTIFI_CA}}"
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8088}"
RELOAD="${RELOAD:-0}"
AUTO_KILL_PORT="${AUTO_KILL_PORT:-0}"
LIVE_SNAPSHOT_ROLLUP_ENABLED="${LIVE_SNAPSHOT_ROLLUP_ENABLED:-1}"
LIVE_SNAPSHOT_ROLLUP_WATCH_SEC="${LIVE_SNAPSHOT_ROLLUP_WATCH_SEC:-300}"
LIVE_GATEWAY_HELPERS_OWNED_BY_PARENT="${LIVE_GATEWAY_HELPERS_OWNED_BY_PARENT:-0}"
export PREDICT_N_JOBS="${PREDICT_N_JOBS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export SHAKTI_LOW_CPU_MODE="${SHAKTI_LOW_CPU_MODE:-1}"
export LIVE_PROVIDER_PRIORITY_OVERRIDE="${LIVE_PROVIDER_PRIORITY_OVERRIDE:-dhan,upstox,db}"
export LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE="${LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE:-ordered}"
export LIVE_DISABLE_DHAN="${LIVE_DISABLE_DHAN:-0}"
export LIVE_DISABLE_MSTOCK="${LIVE_DISABLE_MSTOCK:-1}"
export LIVE_DISABLE_FYERS="${LIVE_DISABLE_FYERS:-1}"
export LIVE_UPSTOX_WS_ENABLED="${LIVE_UPSTOX_WS_ENABLED:-1}"
export PREFER_PARQUET_FOR_INFERENCE="${PREFER_PARQUET_FOR_INFERENCE:-1}"
# Keep read connections in same DuckDB config mode as writer to avoid
# read-only snapshot fallback churn inside live gateway process.
export DUCKDB_READ_MODE="${DUCKDB_READ_MODE:-rw_prefer}"
# Keep snapshot reuse long enough to avoid rapid temp-file churn/EMFILE.
export DUCKDB_RO_SNAPSHOT_TTL_SEC="${DUCKDB_RO_SNAPSHOT_TTL_SEC:-60}"
export DUCKDB_LOCK_WARN_INTERVAL_SEC="${DUCKDB_LOCK_WARN_INTERVAL_SEC:-120}"
# Best effort: increase file descriptor limit to reduce EMFILE crashes in heavy live loops.
ulimit -n "${ULIMIT_NOFILE:-8192}" >/dev/null 2>&1 || true

pid_command() {
  local pid="${1:-}"
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 1
  ps -p "${pid}" -o command= 2>/dev/null || true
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
    return 0
  fi
  return 1
}

if command -v lsof >/dev/null 2>&1; then
  if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    if [[ "${AUTO_KILL_PORT}" == "1" ]]; then
      PIDS="$(lsof -ti tcp:"$PORT" -sTCP:LISTEN || true)"
      killed_owned_pid=0
      refused_foreign_pid=0
      if [[ -n "${PIDS}" ]]; then
        while IFS= read -r pid; do
          [[ -n "${pid}" ]] || continue
          if project_listener_pid_matches "${pid}"; then
            kill -15 "${pid}" >/dev/null 2>&1 || true
            killed_owned_pid=1
          else
            refused_foreign_pid=1
          fi
        done <<< "${PIDS}"
        if [[ "${killed_owned_pid}" == "1" ]]; then
          sleep 1
        fi
      fi
    fi
  fi
  if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $PORT is already in use. Stop that process or choose another port."
    echo "Example:"
    echo "  HOST=$HOST PORT=8900 RELOAD=$RELOAD ./run_live_gateway.sh"
    if [[ "${AUTO_KILL_PORT}" == "1" && "${refused_foreign_pid:-0}" == "1" ]]; then
      echo "AUTO_KILL_PORT=1 refused because the listener on $PORT is not owned by this project."
    else
      echo "Tip: AUTO_KILL_PORT=1 HOST=$HOST PORT=$PORT RELOAD=$RELOAD ./run_live_gateway.sh"
    fi
    exit 1
  fi
fi

if ! HOST="$HOST" PORT="$PORT" "${PY_BIN}" - <<'PY'
import os
import socket
import sys

host = os.environ.get("HOST", "127.0.0.1")
port = int(os.environ.get("PORT", "8088"))

s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind((host, port))
except OSError as e:
    print(f"[preflight] bind failed on {host}:{port} -> {e}", file=sys.stderr)
    sys.exit(2)
finally:
    s.close()
PY
then
  echo "Cannot bind ${HOST}:${PORT}. This is usually a local permission/policy issue."
  echo "Try:"
  echo "  1) Different port: HOST=${HOST} PORT=8900 RELOAD=${RELOAD} ./run_live_gateway.sh"
  echo "  2) Confirm no hidden characters in command and run directly from terminal."
  exit 1
fi

rollup_pid=""
start_rollup_helper() {
  WATCH_SEC="${LIVE_SNAPSHOT_ROLLUP_WATCH_SEC}" /bin/bash "${ROOT_DIR}/run_live_snapshot_rollup.sh" > "${ROOT_DIR}/logs/live_snapshot_rollup.out" 2>&1 &
  rollup_pid="$!"
}

cleanup() {
  if [[ -n "${rollup_pid}" ]]; then
    kill "${rollup_pid}" >/dev/null 2>&1 || true
    wait "${rollup_pid}" >/dev/null 2>&1 || true
  fi
}

trap cleanup EXIT INT TERM

if [[ "${LIVE_SNAPSHOT_ROLLUP_ENABLED}" == "1" && "${LIVE_GATEWAY_HELPERS_OWNED_BY_PARENT}" != "1" ]]; then
  start_rollup_helper
fi

echo "Starting Live Gateway on http://${HOST}:${PORT}"
set +e
if [[ "$RELOAD" == "1" ]]; then
  "${PY_BIN}" -m uvicorn live_gateway:app --host "$HOST" --port "$PORT" --reload
else
  "${PY_BIN}" -m uvicorn live_gateway:app --host "$HOST" --port "$PORT"
fi
rc=$?
set -e
if [[ "$rc" -ne 0 ]]; then
  echo "Live Gateway exited with code $rc."
  echo "If you see 'operation not permitted' while binding, choose another port or check OS/network restrictions."
fi
exit "$rc"
