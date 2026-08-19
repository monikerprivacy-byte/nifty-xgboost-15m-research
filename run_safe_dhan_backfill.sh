#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PY_BIN="${ROOT_DIR}/venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  echo "Missing python environment: ${PY_BIN}" >&2
  exit 1
fi

PRIMARY_DB="${PRIMARY_DB:-${ROOT_DIR}/data/nifty_options_master.duckdb}"
CANONICAL_PRIMARY_DB="${ROOT_DIR}/data/nifty_options_master.duckdb"
STAGE_DIR="${STAGE_DIR:-${ROOT_DIR}/data/backfill_stage}"
STAGE_DB="${STAGE_DB:-${STAGE_DIR}/nifty_options_master.backfill_stage.duckdb}"
BACKFILL_MODE="${BACKFILL_MODE:-auto}"
MERGE_STAGE_WHEN_SAFE="${MERGE_STAGE_WHEN_SAFE:-1}"
CLEANUP_STAGE_AFTER_MERGE="${CLEANUP_STAGE_AFTER_MERGE:-1}"
MERGE_STAGE_ONLY="${MERGE_STAGE_ONLY:-0}"
LIVE_PORT="${LIVE_PORT:-8900}"
LIVE_HOST="${LIVE_HOST:-127.0.0.1}"
SHADOW_PID_FILE="${SHADOW_PID_FILE:-${ROOT_DIR}/logs/shadow_intraday_index_15m_daemon.pid}"
MARKET_PID_FILE="${MARKET_PID_FILE:-${ROOT_DIR}/logs/market_mode_supervisor.pid}"
ALLOW_PRIMARY_1M_MIX="${ALLOW_PRIMARY_1M_MIX:-0}"
BACKFILL_DRY_RUN=0
REQUESTED_INTERVAL=""

for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" ]]; then
    BACKFILL_DRY_RUN=1
  fi
done

prev=""
for arg in "$@"; do
  if [[ "${prev}" == "--interval" ]]; then
    REQUESTED_INTERVAL="${arg}"
    prev=""
    continue
  fi
  case "${arg}" in
    --interval)
      prev="--interval"
      ;;
    --interval=*)
      REQUESTED_INTERVAL="${arg#--interval=}"
      prev=""
      ;;
    *)
      prev=""
      ;;
  esac
done

mkdir -p "${STAGE_DIR}"

pid_file_alive() {
  local pid_file="$1"
  [[ -f "${pid_file}" ]] || return 1
  local pid
  pid="$(cat "${pid_file}" 2>/dev/null || true)"
  [[ -n "${pid}" ]] || return 1
  kill -0 "${pid}" >/dev/null 2>&1
}

live_listener_active() {
  if command -v lsof >/dev/null 2>&1; then
    lsof -nP -iTCP:"${LIVE_PORT}" -sTCP:LISTEN 2>/dev/null | grep -q "${LIVE_HOST}:${LIVE_PORT}"
    return $?
  fi
  return 1
}

market_open_now() {
  "${PY_BIN}" - <<'PY'
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo
from settings import NSE_HOLIDAYS

now = datetime.now(ZoneInfo("Asia/Kolkata"))
is_holiday = now.date().isoformat() in set(NSE_HOLIDAYS)
is_weekday = now.weekday() < 5
is_session = dtime(9, 15) <= now.time().replace(tzinfo=None) <= dtime(15, 30)
raise SystemExit(0 if (is_weekday and not is_holiday and is_session) else 1)
PY
}

run_merge_if_safe() {
  [[ "${MERGE_STAGE_WHEN_SAFE}" == "1" ]] || return 0
  [[ -f "${STAGE_DB}" ]] || return 0
  if [[ "${BACKFILL_DRY_RUN}" == "1" ]]; then
    echo "Stage merge skipped: wrapper invoked with --dry-run."
    return 0
  fi
  if live_listener_active || pid_file_alive "${SHADOW_PID_FILE}" || pid_file_alive "${MARKET_PID_FILE}" || market_open_now; then
    echo "Stage merge skipped: live/shadow/market window still active."
    return 0
  fi
  echo "Merging staged backfill into primary DB ..."
  merge_args=(
    "${ROOT_DIR}/merge_staged_intraday_backfill.py"
    --primary-db "${PRIMARY_DB}"
    --stage-db "${STAGE_DB}"
  )
  if [[ "${CLEANUP_STAGE_AFTER_MERGE}" == "1" ]]; then
    merge_args+=(--cleanup-stage)
  fi
  "${PY_BIN}" "${merge_args[@]}"
}

selected_mode="${BACKFILL_MODE}"
if [[ "${selected_mode}" == "auto" ]]; then
  if live_listener_active || pid_file_alive "${SHADOW_PID_FILE}" || pid_file_alive "${MARKET_PID_FILE}" || market_open_now; then
    selected_mode="stage"
  else
    selected_mode="primary"
  fi
fi

if [[ "${MERGE_STAGE_ONLY}" == "1" ]]; then
  run_merge_if_safe
  exit 0
fi

if [[ "${selected_mode}" == "primary" ]]; then
  run_merge_if_safe
  target_db="${PRIMARY_DB}"
elif [[ "${selected_mode}" == "stage" ]]; then
  target_db="${STAGE_DB}"
else
  echo "Unsupported BACKFILL_MODE=${selected_mode}. Use auto|primary|stage." >&2
  exit 2
fi

if [[ "${ALLOW_PRIMARY_1M_MIX}" != "1" ]]; then
  interval_norm="$(printf '%s' "${REQUESTED_INTERVAL}" | tr '[:upper:]' '[:lower:]')"
  if [[ "${interval_norm}" == "1" || "${interval_norm}" == "1m" || "${interval_norm}" == "1min" || "${interval_norm}" == "1minute" ]]; then
    if [[ "$(cd "$(dirname "${target_db}")" && pwd)/$(basename "${target_db}")" == "$(cd "$(dirname "${CANONICAL_PRIMARY_DB}")" && pwd)/$(basename "${CANONICAL_PRIMARY_DB}")" ]]; then
      echo "Refusing to write 1m candles into primary DuckDB: ${CANONICAL_PRIMARY_DB}" >&2
      echo "Reason: primary intraday_options_data has no interval column, so 1m/15m mixing is unsafe for live/shadow context." >&2
      echo "Use a dedicated research DB path, or set ALLOW_PRIMARY_1M_MIX=1 only if you intentionally accept interval mixing risk." >&2
      exit 3
    fi
  fi
fi

echo "SAFE_DHAN_BACKFILL mode=${selected_mode} db=${target_db}"
"${PY_BIN}" "${ROOT_DIR}/dhan_intraday_backfill.py" "$@" --db-path "${target_db}"

if [[ "${selected_mode}" == "primary" ]]; then
  run_merge_if_safe
else
  echo "Backfill staged at ${STAGE_DB}"
  echo "Run off-market merge with:"
  echo "  MERGE_STAGE_ONLY=1 MERGE_STAGE_WHEN_SAFE=1 /bin/bash ${ROOT_DIR}/run_safe_dhan_backfill.sh"
fi
