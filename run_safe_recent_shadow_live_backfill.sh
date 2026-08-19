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
RESEARCH_1M_DB="${RESEARCH_1M_DB:-${ROOT_DIR}/data/backfill_stage/nifty_options_master.research_1m.duckdb}"
SHADOW_DB="${SHADOW_DB:-${ROOT_DIR}/data/shadow_db_runtime/nifty_options_master.shadow.duckdb}"
SESSION_DAYS="${SESSION_DAYS:-2}"
LOOKBACK_DAYS=1
SYMBOLS="${SYMBOLS:-NIFTY,BANKNIFTY,SENSEX,RELIANCE,HDFCBANK,BHARTIARTL,ICICIBANK,BAJFINANCE,SBIN,AXISBANK,KOTAKBANK}"
UPSTOX_SYMBOLS="${UPSTOX_SYMBOLS:-NIFTY,BANKNIFTY,RELIANCE,HDFCBANK,BHARTIARTL,ICICIBANK,BAJFINANCE,SBIN,AXISBANK,KOTAKBANK}"
INDEX_DHAN_SYMBOLS="${INDEX_DHAN_SYMBOLS:-NIFTY,BANKNIFTY,SENSEX}"
STOCK_DHAN_SYMBOLS="${STOCK_DHAN_SYMBOLS:-RELIANCE,HDFCBANK,BHARTIARTL,ICICIBANK,BAJFINANCE,SBIN,AXISBANK,KOTAKBANK}"
MAX_EXPIRIES_PER_SYMBOL="${MAX_EXPIRIES_PER_SYMBOL:-2}"
MAX_MONTHLY_EXPIRIES_PER_SYMBOL="${MAX_MONTHLY_EXPIRIES_PER_SYMBOL:-1}"
MAX_STRIKES_PER_SIDE="${MAX_STRIKES_PER_SIDE:-10}"
MAX_FUTURE_EXPIRY_DAYS="${MAX_FUTURE_EXPIRY_DAYS:-45}"
CONTRACT_HISTORY_LOOKBACK_DAYS="${CONTRACT_HISTORY_LOOKBACK_DAYS:-10}"
RUN_DHAN_STOCK_NARROW="${RUN_DHAN_STOCK_NARROW:-1}"
STOCK_DHAN_MAX_EXPIRIES_PER_SYMBOL="${STOCK_DHAN_MAX_EXPIRIES_PER_SYMBOL:-1}"
STOCK_DHAN_MAX_MONTHLY_EXPIRIES_PER_SYMBOL="${STOCK_DHAN_MAX_MONTHLY_EXPIRIES_PER_SYMBOL:-0}"
STOCK_DHAN_MAX_STRIKES_PER_SIDE="${STOCK_DHAN_MAX_STRIKES_PER_SIDE:-1}"
STOCK_DHAN_MAX_FUTURE_EXPIRY_DAYS="${STOCK_DHAN_MAX_FUTURE_EXPIRY_DAYS:-20}"
STOCK_DHAN_CONTRACT_HISTORY_LOOKBACK_DAYS="${STOCK_DHAN_CONTRACT_HISTORY_LOOKBACK_DAYS:-20}"
RUN_DHAN_STOCK_FULL="${RUN_DHAN_STOCK_FULL:-0}"
STOCK_DHAN_FULL_INCLUDE_MONTHLY="${STOCK_DHAN_FULL_INCLUDE_MONTHLY:-1}"
STOCK_DHAN_FULL_MAX_EXPIRIES_PER_SYMBOL="${STOCK_DHAN_FULL_MAX_EXPIRIES_PER_SYMBOL:-${MAX_EXPIRIES_PER_SYMBOL}}"
STOCK_DHAN_FULL_MAX_MONTHLY_EXPIRIES_PER_SYMBOL="${STOCK_DHAN_FULL_MAX_MONTHLY_EXPIRIES_PER_SYMBOL:-${MAX_MONTHLY_EXPIRIES_PER_SYMBOL}}"
STOCK_DHAN_FULL_MAX_STRIKES_PER_SIDE="${STOCK_DHAN_FULL_MAX_STRIKES_PER_SIDE:-${MAX_STRIKES_PER_SIDE}}"
STOCK_DHAN_FULL_MAX_FUTURE_EXPIRY_DAYS="${STOCK_DHAN_FULL_MAX_FUTURE_EXPIRY_DAYS:-${MAX_FUTURE_EXPIRY_DAYS}}"
STOCK_DHAN_FULL_CONTRACT_HISTORY_LOOKBACK_DAYS="${STOCK_DHAN_FULL_CONTRACT_HISTORY_LOOKBACK_DAYS:-${CONTRACT_HISTORY_LOOKBACK_DAYS}}"
DHAN_MAX_DAYS_PER_CALL="${DHAN_MAX_DAYS_PER_CALL:-2}"
DHAN_MAX_RETRIES="${DHAN_MAX_RETRIES:-3}"
DHAN_MIN_GAP_SEC="${DHAN_MIN_GAP_SEC:-0.10}"
DHAN_TIMEOUT_SEC="${DHAN_TIMEOUT_SEC:-25}"
UPSTOX_PROFILE="${UPSTOX_PROFILE:-stable}"
UPSTOX_MAX_CONTRACTS_PER_RUN="${UPSTOX_MAX_CONTRACTS_PER_RUN:-140}"
UPSTOX_CYCLES="${UPSTOX_CYCLES:-4}"
UPSTOX_MAX_RUNTIME_SEC="${UPSTOX_MAX_RUNTIME_SEC:-900}"
UPSTOX_DAYS_PER_REQUEST="${UPSTOX_DAYS_PER_REQUEST:-2}"
RUN_EOD="${RUN_EOD:-1}"
RUN_DHAN_PRIMARY="${RUN_DHAN_PRIMARY:-1}"
RUN_DHAN_RESEARCH_1M="${RUN_DHAN_RESEARCH_1M:-1}"
RUN_UPSTOX_15M="${RUN_UPSTOX_15M:-1}"
RUN_SHADOW_REFRESH="${RUN_SHADOW_REFRESH:-1}"
RUN_REPORT="${RUN_REPORT:-1}"
DRY_RUN="${DRY_RUN:-0}"
LIVE_PORT="${LIVE_PORT:-8900}"
LIVE_HOST="${LIVE_HOST:-127.0.0.1}"
AUTO_STOP_ACTIVE="${AUTO_STOP_ACTIVE:-0}"
START_DATE_OVERRIDE="${START_DATE_OVERRIDE:-}"
END_DATE_OVERRIDE="${END_DATE_OVERRIDE:-}"

show_help() {
  cat <<'EOF'
Usage:
  ./run_safe_recent_shadow_live_backfill.sh [options]

Options:
  --session-days N         Session day span ending today (default from SESSION_DAYS env)
  --start-date YYYY-MM-DD  Explicit report/backfill range start date
  --end-date YYYY-MM-DD    Explicit report/backfill range end date
  --auto-stop-active       Attempt stop_live_shadow_mode + force-kill residual project readers before backfill
  --full-stock-profile     Expand stock Dhan scope beyond narrow profile
  --stock-include-monthly  With --full-stock-profile, include monthly expiry stock pulls
  --dry-run                Print commands only
  -h, --help               Show this help

Notes:
  1) Defaults stay backward-compatible with existing safe-recent behavior.
  2) Either pass --session-days OR pass both --start-date + --end-date.
  3) Backfill providers are lookback-driven; explicit date range controls verification window and required lookback span.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --session-days)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --session-days" >&2
        exit 2
      fi
      SESSION_DAYS="$2"
      shift 2
      ;;
    --start-date)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --start-date" >&2
        exit 2
      fi
      START_DATE_OVERRIDE="$2"
      shift 2
      ;;
    --end-date)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --end-date" >&2
        exit 2
      fi
      END_DATE_OVERRIDE="$2"
      shift 2
      ;;
    --auto-stop-active)
      AUTO_STOP_ACTIVE=1
      shift
      ;;
    --full-stock-profile)
      RUN_DHAN_STOCK_FULL=1
      shift
      ;;
    --stock-include-monthly)
      STOCK_DHAN_FULL_INCLUDE_MONTHLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      show_help
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      show_help >&2
      exit 2
      ;;
  esac
done

STAMP="$(date +%Y%m%d_%H%M%S)"
SAFE_RECENT_15M_TAG="safe_recent_15m_${STAMP}"
SAFE_RECENT_60M_TAG="safe_recent_60m_${STAMP}"
SAFE_RECENT_1M_TAG="safe_recent_1m_${STAMP}"
SAFE_RECENT_UPSTOX_15M_TAG="safe_recent_upstox_15m_${STAMP}"

LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}" "$(dirname "${RESEARCH_1M_DB}")"
MASTER_LOG="${LOG_DIR}/safe_recent_shadow_live_backfill_${STAMP}.log"

absolute_path() {
  "${PY_BIN}" - <<'PY' "$1"
from pathlib import Path
import sys
print(Path(sys.argv[1]).expanduser().resolve())
PY
}

PRIMARY_DB="$(absolute_path "${PRIMARY_DB}")"
RESEARCH_1M_DB="$(absolute_path "${RESEARCH_1M_DB}")"
SHADOW_DB="$(absolute_path "${SHADOW_DB}")"

compute_range() {
  "${PY_BIN}" - <<'PY' "${SESSION_DAYS}" "${START_DATE_OVERRIDE}" "${END_DATE_OVERRIDE}"
from datetime import date, timedelta
import sys
session_days_raw = str(sys.argv[1] or "").strip()
start_raw = str(sys.argv[2] or "").strip()
end_raw = str(sys.argv[3] or "").strip()

try:
    session_days = int(session_days_raw or "2")
except Exception as exc:
    raise SystemExit(f"invalid session-days '{session_days_raw}': {exc}")
session_days = max(1, session_days)

today = date.today()

if bool(start_raw) != bool(end_raw):
    raise SystemExit("both --start-date and --end-date are required together")

if start_raw and end_raw:
    try:
        start_date = date.fromisoformat(start_raw)
        end_date = date.fromisoformat(end_raw)
    except Exception as exc:
        raise SystemExit(f"invalid date override: {exc}")
    if end_date < start_date:
        raise SystemExit("end-date must be >= start-date")
    if end_date > today:
        raise SystemExit(f"end-date cannot be in future ({end_date.isoformat()} > {today.isoformat()})")
    effective_session_days = (end_date - start_date).days + 1
    lookback = max(1, (today - start_date).days)
    mode = "custom_range"
else:
    lookback = max(1, session_days - 1)
    end_date = today
    start_date = end_date - timedelta(days=lookback)
    effective_session_days = session_days
    mode = "session_days"

print(start_date.isoformat())
print(end_date.isoformat())
print(effective_session_days)
print(lookback)
print(mode)
PY
}

RANGE_OUTPUT="$(compute_range)"
START_DATE="$(printf '%s\n' "${RANGE_OUTPUT}" | sed -n '1p')"
END_DATE="$(printf '%s\n' "${RANGE_OUTPUT}" | sed -n '2p')"
SESSION_DAYS="$(printf '%s\n' "${RANGE_OUTPUT}" | sed -n '3p')"
LOOKBACK_DAYS="$(printf '%s\n' "${RANGE_OUTPUT}" | sed -n '4p')"
RANGE_MODE="$(printf '%s\n' "${RANGE_OUTPUT}" | sed -n '5p')"

RUN_DHAN_STOCK_BACKFILL=0
STOCK_PROFILE_LABEL="DISABLED"
STOCK_DHAN_EFFECTIVE_MAX_EXPIRIES_PER_SYMBOL=0
STOCK_DHAN_EFFECTIVE_MAX_MONTHLY_EXPIRIES_PER_SYMBOL=0
STOCK_DHAN_EFFECTIVE_MAX_STRIKES_PER_SIDE=0
STOCK_DHAN_EFFECTIVE_MAX_FUTURE_EXPIRY_DAYS=0
STOCK_DHAN_EFFECTIVE_CONTRACT_HISTORY_LOOKBACK_DAYS=0
STOCK_DHAN_MONTHLY_FLAG=(--no-include-monthly-expiry)

if [[ "${RUN_DHAN_STOCK_FULL}" == "1" ]]; then
  RUN_DHAN_STOCK_BACKFILL=1
  STOCK_PROFILE_LABEL="FULL"
  STOCK_DHAN_EFFECTIVE_MAX_EXPIRIES_PER_SYMBOL="${STOCK_DHAN_FULL_MAX_EXPIRIES_PER_SYMBOL}"
  STOCK_DHAN_EFFECTIVE_MAX_MONTHLY_EXPIRIES_PER_SYMBOL="${STOCK_DHAN_FULL_MAX_MONTHLY_EXPIRIES_PER_SYMBOL}"
  STOCK_DHAN_EFFECTIVE_MAX_STRIKES_PER_SIDE="${STOCK_DHAN_FULL_MAX_STRIKES_PER_SIDE}"
  STOCK_DHAN_EFFECTIVE_MAX_FUTURE_EXPIRY_DAYS="${STOCK_DHAN_FULL_MAX_FUTURE_EXPIRY_DAYS}"
  STOCK_DHAN_EFFECTIVE_CONTRACT_HISTORY_LOOKBACK_DAYS="${STOCK_DHAN_FULL_CONTRACT_HISTORY_LOOKBACK_DAYS}"
  if [[ "${STOCK_DHAN_FULL_INCLUDE_MONTHLY}" == "1" ]]; then
    STOCK_DHAN_MONTHLY_FLAG=(--include-monthly-expiry)
  fi
elif [[ "${RUN_DHAN_STOCK_NARROW}" == "1" ]]; then
  RUN_DHAN_STOCK_BACKFILL=1
  STOCK_PROFILE_LABEL="NARROW"
  STOCK_DHAN_EFFECTIVE_MAX_EXPIRIES_PER_SYMBOL="${STOCK_DHAN_MAX_EXPIRIES_PER_SYMBOL}"
  STOCK_DHAN_EFFECTIVE_MAX_MONTHLY_EXPIRIES_PER_SYMBOL="${STOCK_DHAN_MAX_MONTHLY_EXPIRIES_PER_SYMBOL}"
  STOCK_DHAN_EFFECTIVE_MAX_STRIKES_PER_SIDE="${STOCK_DHAN_MAX_STRIKES_PER_SIDE}"
  STOCK_DHAN_EFFECTIVE_MAX_FUTURE_EXPIRY_DAYS="${STOCK_DHAN_MAX_FUTURE_EXPIRY_DAYS}"
  STOCK_DHAN_EFFECTIVE_CONTRACT_HISTORY_LOOKBACK_DAYS="${STOCK_DHAN_CONTRACT_HISTORY_LOOKBACK_DAYS}"
fi

live_listener_active() {
  if command -v lsof >/dev/null 2>&1; then
    lsof -nP -iTCP:"${LIVE_PORT}" -sTCP:LISTEN 2>/dev/null | grep -q "${LIVE_HOST}:${LIVE_PORT}"
    return $?
  fi
  return 1
}

shadow_or_live_process_active() {
  local ps_out
  ps_out="$(ps -ax -o pid=,command= 2>/dev/null || true)"
  printf "%s\n" "${ps_out}" | awk '
    BEGIN {IGNORECASE=1}
    /uvicorn live_gateway:app|run_live_gateway\.sh|run_market_mode\.sh|run_live_shadow_mode\.sh|shadow_execution_intraday_index_15m\.py|streamlit run app\.py|upstox_intraday_sync\.py|run_upstox_intraday_sync\.sh/ {print}
  ' | grep -q .
}

shadow_or_live_process_lines() {
  local ps_out
  ps_out="$(ps -ax -o pid=,ppid=,etime=,command= 2>/dev/null || true)"
  printf "%s\n" "${ps_out}" | awk '
    BEGIN {IGNORECASE=1}
    /uvicorn live_gateway:app|run_live_gateway\.sh|run_market_mode\.sh|run_live_shadow_mode\.sh|shadow_execution_intraday_index_15m\.py|streamlit run app\.py|upstox_intraday_sync\.py|run_upstox_intraday_sync\.sh/ {print}
  '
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

print_cmd() {
  printf 'RUN:'
  for arg in "$@"; do
    printf ' %q' "${arg}"
  done
  printf '\n'
}

phases_total=0
phases_failed=0

run_phase() {
  local label="$1"
  shift
  phases_total=$((phases_total + 1))
  echo "" | tee -a "${MASTER_LOG}"
  echo "----- [${label}] START $(date) -----" | tee -a "${MASTER_LOG}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    print_cmd "$@" | tee -a "${MASTER_LOG}"
    echo "----- [${label}] DRY_RUN -----" | tee -a "${MASTER_LOG}"
    return 0
  fi
  set +e
  "$@" 2>&1 | tee -a "${MASTER_LOG}"
  local rc=$?
  set -e
  if [[ "${rc}" -ne 0 ]]; then
    phases_failed=$((phases_failed + 1))
    echo "----- [${label}] FAIL (rc=${rc}) -----" | tee -a "${MASTER_LOG}"
    return "${rc}"
  fi
  echo "----- [${label}] PASS -----" | tee -a "${MASTER_LOG}"
}

force_kill_project_processes() {
  local lines pid
  lines="$(shadow_or_live_process_lines || true)"
  while IFS= read -r line; do
    pid="$(awk '{print $1}' <<< "${line}")"
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    kill -15 "${pid}" >/dev/null 2>&1 || true
  done <<< "${lines}"
  sleep 2
  lines="$(shadow_or_live_process_lines || true)"
  while IFS= read -r line; do
    pid="$(awk '{print $1}' <<< "${line}")"
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    if kill -0 "${pid}" >/dev/null 2>&1; then
      kill -9 "${pid}" >/dev/null 2>&1 || true
    fi
  done <<< "${lines}"
}

attempt_auto_stop_if_enabled() {
  [[ "${AUTO_STOP_ACTIVE}" == "1" ]] || return 0
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "AUTO_STOP_ACTIVE requested; DRY_RUN keeps process stop as no-op." | tee -a "${MASTER_LOG}"
    return 0
  fi
  echo "Auto-stop requested: stop_live_shadow_mode.sh" | tee -a "${MASTER_LOG}"
  /bin/bash "${ROOT_DIR}/stop_live_shadow_mode.sh" >> "${MASTER_LOG}" 2>&1 || true
  sleep 2
  if live_listener_active || shadow_or_live_process_active; then
    echo "Auto-stop fallback: force-kill residual project readers/sync workers." | tee -a "${MASTER_LOG}"
    force_kill_project_processes
  fi
}

{
  echo "===================================================="
  echo "SAFE RECENT SHADOW/LIVE BACKFILL"
  echo "===================================================="
  echo "Started: $(date)"
  echo "Range: ${START_DATE} -> ${END_DATE}"
  echo "Range mode: ${RANGE_MODE}"
  echo "Session days target: ${SESSION_DAYS}"
  echo "Provider lookback days: ${LOOKBACK_DAYS}"
  echo "Symbols: ${SYMBOLS}"
  echo "Dhan index symbols: ${INDEX_DHAN_SYMBOLS}"
  echo "Dhan stock symbols: ${STOCK_DHAN_SYMBOLS}"
  echo "Upstox symbols: ${UPSTOX_SYMBOLS}"
  echo "Max strikes/side: ${MAX_STRIKES_PER_SIDE}"
  if [[ "${RUN_DHAN_STOCK_BACKFILL}" == "1" ]]; then
    echo "Stock Dhan profile: ${STOCK_PROFILE_LABEL} | expiries=${STOCK_DHAN_EFFECTIVE_MAX_EXPIRIES_PER_SYMBOL} monthly=${STOCK_DHAN_EFFECTIVE_MAX_MONTHLY_EXPIRIES_PER_SYMBOL} strikes=${STOCK_DHAN_EFFECTIVE_MAX_STRIKES_PER_SIDE} lookback=${STOCK_DHAN_EFFECTIVE_CONTRACT_HISTORY_LOOKBACK_DAYS} include_monthly=$([[ "${STOCK_DHAN_MONTHLY_FLAG[0]}" == "--include-monthly-expiry" ]] && echo 1 || echo 0)"
  else
    echo "Stock Dhan profile: disabled"
  fi
  echo "Auto-stop active: ${AUTO_STOP_ACTIVE}"
  echo "Primary DB: ${PRIMARY_DB}"
  echo "Research 1m DB: ${RESEARCH_1M_DB}"
  echo "Shadow DB: ${SHADOW_DB}"
  echo "Log: ${MASTER_LOG}"
  echo "===================================================="
} | tee -a "${MASTER_LOG}"

if market_open_now; then
  echo "Refusing heavy backfill during market hours." | tee -a "${MASTER_LOG}" >&2
  exit 2
fi

if live_listener_active || shadow_or_live_process_active; then
  attempt_auto_stop_if_enabled
fi

if live_listener_active || shadow_or_live_process_active; then
  echo "Refusing heavy backfill while live/shadow/sync processes are active." | tee -a "${MASTER_LOG}" >&2
  echo "Stop live gateway, shadow runner, Streamlit, and heavy sync first." | tee -a "${MASTER_LOG}" >&2
  shadow_or_live_process_lines | sed 's/^/active_process: /' | tee -a "${MASTER_LOG}" >&2 || true
  exit 2
fi

if [[ "${RUN_EOD}" == "1" ]]; then
  run_phase \
    "EOD_BHAVCOPY_2D" \
    /bin/bash "${ROOT_DIR}/run_eod_bhavcopy_backfill.sh" "${START_DATE}" "${END_DATE}" || true
fi

if [[ "${RUN_DHAN_PRIMARY}" == "1" ]]; then
  if [[ -n "${INDEX_DHAN_SYMBOLS}" ]]; then
    run_phase \
      "DHAN_PRIMARY_15M_INDEX" \
      env PRIMARY_DB="${PRIMARY_DB}" BACKFILL_MODE=primary MERGE_STAGE_WHEN_SAFE=0 \
        /bin/bash "${ROOT_DIR}/run_safe_dhan_backfill.sh" \
        --backfill-days "${LOOKBACK_DAYS}" \
        --interval 15 \
        --symbols "${INDEX_DHAN_SYMBOLS}" \
        --max-expiries-per-symbol "${MAX_EXPIRIES_PER_SYMBOL}" \
        --include-monthly-expiry \
        --max-monthly-expiries-per-symbol "${MAX_MONTHLY_EXPIRIES_PER_SYMBOL}" \
        --max-strikes-per-side "${MAX_STRIKES_PER_SIDE}" \
        --max-future-expiry-days "${MAX_FUTURE_EXPIRY_DAYS}" \
        --contract-history-lookback-days "${CONTRACT_HISTORY_LOOKBACK_DAYS}" \
        --source-tag "${SAFE_RECENT_15M_TAG}" \
        --max-days-per-call "${DHAN_MAX_DAYS_PER_CALL}" \
        --max-retries "${DHAN_MAX_RETRIES}" \
        --min-gap-sec "${DHAN_MIN_GAP_SEC}" \
        --timeout-sec "${DHAN_TIMEOUT_SEC}" \
        --backfill-underlying-history \
        --backfill-rolling-iv || true
  fi

  if [[ "${RUN_DHAN_STOCK_BACKFILL}" == "1" && -n "${STOCK_DHAN_SYMBOLS}" ]]; then
    run_phase \
      "DHAN_PRIMARY_15M_STOCK_${STOCK_PROFILE_LABEL}" \
      env PRIMARY_DB="${PRIMARY_DB}" BACKFILL_MODE=primary MERGE_STAGE_WHEN_SAFE=0 \
        /bin/bash "${ROOT_DIR}/run_safe_dhan_backfill.sh" \
        --backfill-days "${LOOKBACK_DAYS}" \
        --interval 15 \
        --symbols "${STOCK_DHAN_SYMBOLS}" \
        --max-expiries-per-symbol "${STOCK_DHAN_EFFECTIVE_MAX_EXPIRIES_PER_SYMBOL}" \
        "${STOCK_DHAN_MONTHLY_FLAG[@]}" \
        --max-monthly-expiries-per-symbol "${STOCK_DHAN_EFFECTIVE_MAX_MONTHLY_EXPIRIES_PER_SYMBOL}" \
        --max-strikes-per-side "${STOCK_DHAN_EFFECTIVE_MAX_STRIKES_PER_SIDE}" \
        --max-future-expiry-days "${STOCK_DHAN_EFFECTIVE_MAX_FUTURE_EXPIRY_DAYS}" \
        --contract-history-lookback-days "${STOCK_DHAN_EFFECTIVE_CONTRACT_HISTORY_LOOKBACK_DAYS}" \
        --source-tag "${SAFE_RECENT_15M_TAG}" \
        --max-days-per-call "${DHAN_MAX_DAYS_PER_CALL}" \
        --max-retries "${DHAN_MAX_RETRIES}" \
        --min-gap-sec "${DHAN_MIN_GAP_SEC}" \
        --timeout-sec "${DHAN_TIMEOUT_SEC}" \
        --backfill-underlying-history \
        --backfill-rolling-iv || true
  fi

  if [[ -n "${INDEX_DHAN_SYMBOLS}" ]]; then
    run_phase \
      "DHAN_PRIMARY_60M_INDEX" \
      env PRIMARY_DB="${PRIMARY_DB}" BACKFILL_MODE=primary MERGE_STAGE_WHEN_SAFE=0 \
        /bin/bash "${ROOT_DIR}/run_safe_dhan_backfill.sh" \
        --backfill-days "${LOOKBACK_DAYS}" \
        --interval 60 \
        --symbols "${INDEX_DHAN_SYMBOLS}" \
        --max-expiries-per-symbol "${MAX_EXPIRIES_PER_SYMBOL}" \
        --include-monthly-expiry \
        --max-monthly-expiries-per-symbol "${MAX_MONTHLY_EXPIRIES_PER_SYMBOL}" \
        --max-strikes-per-side "${MAX_STRIKES_PER_SIDE}" \
        --max-future-expiry-days "${MAX_FUTURE_EXPIRY_DAYS}" \
        --contract-history-lookback-days "${CONTRACT_HISTORY_LOOKBACK_DAYS}" \
        --source-tag "${SAFE_RECENT_60M_TAG}" \
        --max-days-per-call "${DHAN_MAX_DAYS_PER_CALL}" \
        --max-retries "${DHAN_MAX_RETRIES}" \
        --min-gap-sec "${DHAN_MIN_GAP_SEC}" \
        --timeout-sec "${DHAN_TIMEOUT_SEC}" \
        --backfill-underlying-history \
        --backfill-rolling-iv || true
  fi

  if [[ "${RUN_DHAN_STOCK_BACKFILL}" == "1" && -n "${STOCK_DHAN_SYMBOLS}" ]]; then
    run_phase \
      "DHAN_PRIMARY_60M_STOCK_${STOCK_PROFILE_LABEL}" \
      env PRIMARY_DB="${PRIMARY_DB}" BACKFILL_MODE=primary MERGE_STAGE_WHEN_SAFE=0 \
        /bin/bash "${ROOT_DIR}/run_safe_dhan_backfill.sh" \
        --backfill-days "${LOOKBACK_DAYS}" \
        --interval 60 \
        --symbols "${STOCK_DHAN_SYMBOLS}" \
        --max-expiries-per-symbol "${STOCK_DHAN_EFFECTIVE_MAX_EXPIRIES_PER_SYMBOL}" \
        "${STOCK_DHAN_MONTHLY_FLAG[@]}" \
        --max-monthly-expiries-per-symbol "${STOCK_DHAN_EFFECTIVE_MAX_MONTHLY_EXPIRIES_PER_SYMBOL}" \
        --max-strikes-per-side "${STOCK_DHAN_EFFECTIVE_MAX_STRIKES_PER_SIDE}" \
        --max-future-expiry-days "${STOCK_DHAN_EFFECTIVE_MAX_FUTURE_EXPIRY_DAYS}" \
        --contract-history-lookback-days "${STOCK_DHAN_EFFECTIVE_CONTRACT_HISTORY_LOOKBACK_DAYS}" \
        --source-tag "${SAFE_RECENT_60M_TAG}" \
        --max-days-per-call "${DHAN_MAX_DAYS_PER_CALL}" \
        --max-retries "${DHAN_MAX_RETRIES}" \
        --min-gap-sec "${DHAN_MIN_GAP_SEC}" \
        --timeout-sec "${DHAN_TIMEOUT_SEC}" \
        --backfill-underlying-history \
        --backfill-rolling-iv || true
  fi
fi

if [[ "${RUN_DHAN_RESEARCH_1M}" == "1" ]]; then
  if [[ -n "${INDEX_DHAN_SYMBOLS}" ]]; then
    run_phase \
      "DHAN_RESEARCH_1M_INDEX" \
      env PRIMARY_DB="${RESEARCH_1M_DB}" BACKFILL_MODE=primary MERGE_STAGE_WHEN_SAFE=0 \
        /bin/bash "${ROOT_DIR}/run_safe_dhan_backfill.sh" \
        --backfill-days "${LOOKBACK_DAYS}" \
        --interval 1 \
        --symbols "${INDEX_DHAN_SYMBOLS}" \
        --max-expiries-per-symbol "${MAX_EXPIRIES_PER_SYMBOL}" \
        --include-monthly-expiry \
        --max-monthly-expiries-per-symbol "${MAX_MONTHLY_EXPIRIES_PER_SYMBOL}" \
        --max-strikes-per-side "${MAX_STRIKES_PER_SIDE}" \
        --max-future-expiry-days "${MAX_FUTURE_EXPIRY_DAYS}" \
        --contract-history-lookback-days "${CONTRACT_HISTORY_LOOKBACK_DAYS}" \
        --source-tag "${SAFE_RECENT_1M_TAG}" \
        --max-days-per-call "${DHAN_MAX_DAYS_PER_CALL}" \
        --max-retries "${DHAN_MAX_RETRIES}" \
        --min-gap-sec "${DHAN_MIN_GAP_SEC}" \
        --timeout-sec "${DHAN_TIMEOUT_SEC}" \
        --backfill-underlying-history \
        --backfill-rolling-iv || true
  fi

  if [[ "${RUN_DHAN_STOCK_BACKFILL}" == "1" && -n "${STOCK_DHAN_SYMBOLS}" ]]; then
    run_phase \
      "DHAN_RESEARCH_1M_STOCK_${STOCK_PROFILE_LABEL}" \
      env PRIMARY_DB="${RESEARCH_1M_DB}" BACKFILL_MODE=primary MERGE_STAGE_WHEN_SAFE=0 \
        /bin/bash "${ROOT_DIR}/run_safe_dhan_backfill.sh" \
        --backfill-days "${LOOKBACK_DAYS}" \
        --interval 1 \
        --symbols "${STOCK_DHAN_SYMBOLS}" \
        --max-expiries-per-symbol "${STOCK_DHAN_EFFECTIVE_MAX_EXPIRIES_PER_SYMBOL}" \
        "${STOCK_DHAN_MONTHLY_FLAG[@]}" \
        --max-monthly-expiries-per-symbol "${STOCK_DHAN_EFFECTIVE_MAX_MONTHLY_EXPIRIES_PER_SYMBOL}" \
        --max-strikes-per-side "${STOCK_DHAN_EFFECTIVE_MAX_STRIKES_PER_SIDE}" \
        --max-future-expiry-days "${STOCK_DHAN_EFFECTIVE_MAX_FUTURE_EXPIRY_DAYS}" \
        --contract-history-lookback-days "${STOCK_DHAN_EFFECTIVE_CONTRACT_HISTORY_LOOKBACK_DAYS}" \
        --source-tag "${SAFE_RECENT_1M_TAG}" \
        --max-days-per-call "${DHAN_MAX_DAYS_PER_CALL}" \
        --max-retries "${DHAN_MAX_RETRIES}" \
        --min-gap-sec "${DHAN_MIN_GAP_SEC}" \
        --timeout-sec "${DHAN_TIMEOUT_SEC}" \
        --backfill-underlying-history \
        --backfill-rolling-iv || true
  fi
fi

if [[ "${RUN_UPSTOX_15M}" == "1" ]]; then
  run_phase \
    "UPSTOX_PRIMARY_15M_REPAIR" \
    env \
      BACKFILL_DAYS="${LOOKBACK_DAYS}" \
      REPAIR_TAIL_DAYS="${LOOKBACK_DAYS}" \
      DAYS_PER_REQUEST="${UPSTOX_DAYS_PER_REQUEST}" \
      MAX_CONTRACTS_PER_RUN="${UPSTOX_MAX_CONTRACTS_PER_RUN}" \
      CYCLES="${UPSTOX_CYCLES}" \
      MAX_RUNTIME_SEC="${UPSTOX_MAX_RUNTIME_SEC}" \
      UPSTOX_SYMBOLS="${UPSTOX_SYMBOLS}" \
      ADAPTIVE_STOCK_HIGH="${MAX_STRIKES_PER_SIDE}" \
      ADAPTIVE_INDEX_HIGH="${MAX_STRIKES_PER_SIDE}" \
      /bin/bash "${ROOT_DIR}/run_upstox_intraday_sync_180d_speed.sh" "${UPSTOX_PROFILE}" \
      --historical-source-tag "${SAFE_RECENT_UPSTOX_15M_TAG}" || true
fi

if [[ "${RUN_SHADOW_REFRESH}" == "1" ]]; then
  run_phase \
    "SHADOW_DB_REFRESH" \
    env SRC_DB="${PRIMARY_DB}" DST_DB="${SHADOW_DB}" ONCE=1 \
      /bin/bash "${ROOT_DIR}/run_shadow_db_snapshot_refresh.sh" || true
fi

if [[ "${RUN_REPORT}" == "1" && "${DRY_RUN}" != "1" ]]; then
  report_args=(
    "${PY_BIN}" "${ROOT_DIR}/check_recent_multiframe_backfill.py"
    --primary-db "${PRIMARY_DB}"
    --research-1m-db "${RESEARCH_1M_DB}"
    --shadow-db "${SHADOW_DB}"
    --start-date "${START_DATE}"
    --end-date "${END_DATE}"
    --allow-current-day-incomplete
  )
  if [[ "${RUN_DHAN_PRIMARY}" == "1" ]]; then
    report_args+=(
      --primary-15m-source-prefix "${SAFE_RECENT_15M_TAG}"
      --primary-60m-source-prefix "${SAFE_RECENT_60M_TAG}"
    )
  fi
  if [[ "${RUN_DHAN_RESEARCH_1M}" == "1" ]]; then
    report_args+=(
      --research-1m-source-prefix "${SAFE_RECENT_1M_TAG}"
    )
  fi
  run_phase \
    "RECENT_BACKFILL_REPORT" \
    "${report_args[@]}" || true
fi

{
  echo ""
  echo "===================================================="
  echo "SUMMARY"
  echo "===================================================="
  echo "phases_total=${phases_total}"
  echo "phases_failed=${phases_failed}"
  echo "safe_recent_15m_tag=${SAFE_RECENT_15M_TAG}"
  echo "safe_recent_60m_tag=${SAFE_RECENT_60M_TAG}"
  echo "safe_recent_1m_tag=${SAFE_RECENT_1M_TAG}"
  echo "safe_recent_upstox_15m_tag=${SAFE_RECENT_UPSTOX_15M_TAG}"
  echo "range_mode=${RANGE_MODE}"
  echo "stock_profile=${STOCK_PROFILE_LABEL}"
  echo "stock_backfill_enabled=${RUN_DHAN_STOCK_BACKFILL}"
  echo "log=${MASTER_LOG}"
  echo "finished_at=$(date)"
  echo "===================================================="
} | tee -a "${MASTER_LOG}"

if [[ "${phases_failed}" -gt 0 ]]; then
  exit 1
fi
exit 0
