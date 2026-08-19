#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PY_BIN="${ROOT_DIR}/venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  echo "Missing python environment: ${PY_BIN}" >&2
  exit 1
fi

SESSION_DAYS="${SESSION_DAYS:-2}"
START_DATE_OVERRIDE="${START_DATE_OVERRIDE:-}"
END_DATE_OVERRIDE="${END_DATE_OVERRIDE:-}"
RUN_UPSTOX_15M="${RUN_UPSTOX_15M:-0}"
RUN_BUYER_FLOW="${RUN_BUYER_FLOW:-1}"
RUN_FRESH_DESK="${RUN_FRESH_DESK:-1}"
RUN_READINESS="${RUN_READINESS:-1}"
READINESS_SYMBOLS="${READINESS_SYMBOLS:-NIFTY,BANKNIFTY,SENSEX}"
AUTO_STOP_ACTIVE="${AUTO_STOP_ACTIVE:-1}"
FULL_STOCK_PROFILE="${FULL_STOCK_PROFILE:-0}"
STOCK_INCLUDE_MONTHLY="${STOCK_INCLUDE_MONTHLY:-0}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  ./run_recent_fresh_desk_backfill_safe.sh [options]

Safe bounded wrapper for the last 1-2 backfill days:
  - 1d EOD context
  - primary 15m/60m Dhan backfill
  - isolated 1m Dhan backfill into research DB
  - shadow refresh + recent multiframe report
  - buyer-flow archive rebuild
  - Fresh Desk observer artifacts
  - final DuckDB readiness summary

Examples:
  ./run_recent_fresh_desk_backfill_safe.sh --days 1
  ./run_recent_fresh_desk_backfill_safe.sh --days 2 --auto-stop-active
  ./run_recent_fresh_desk_backfill_safe.sh --start-date 2026-05-27 --end-date 2026-05-28
  ./run_recent_fresh_desk_backfill_safe.sh --days 2 --with-upstox --full-stock-profile

Options:
  --days N, --session-days N  Session-day window ending today. Default: 2
  --start-date YYYY-MM-DD     Explicit start date
  --end-date YYYY-MM-DD       Explicit end date
  --with-upstox               Include bounded Upstox 15m repair lane
  --skip-buyer-flow           Skip buyer-flow archive rebuild
  --skip-fresh-desk           Skip Fresh Desk observer refresh
  --skip-readiness            Skip final readiness summary
  --auto-stop-active          Stop live/shadow readers before writer backfill
  --no-auto-stop-active       Fail if live/shadow readers are still active
  --full-stock-profile        Expand stock Dhan scope beyond narrow profile
  --stock-include-monthly     With full stock profile, include monthly expiries
  --dry-run                   Print commands without executing them
  -h, --help                  Show this help

Notes:
  1) 1m stays isolated in the research DB through run_safe_recent_shadow_live_backfill.sh.
  2) Upstox is opt-in because it is the slower selected-contract repair lane, not the default same-session closure lane.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --days|--session-days)
      SESSION_DAYS="${2:?missing value for $1}"
      shift 2
      ;;
    --days=*|--session-days=*)
      SESSION_DAYS="${1#*=}"
      shift
      ;;
    --start-date)
      START_DATE_OVERRIDE="${2:?missing value for --start-date}"
      shift 2
      ;;
    --start-date=*)
      START_DATE_OVERRIDE="${1#*=}"
      shift
      ;;
    --end-date)
      END_DATE_OVERRIDE="${2:?missing value for --end-date}"
      shift 2
      ;;
    --end-date=*)
      END_DATE_OVERRIDE="${1#*=}"
      shift
      ;;
    --with-upstox)
      RUN_UPSTOX_15M=1
      shift
      ;;
    --skip-buyer-flow)
      RUN_BUYER_FLOW=0
      shift
      ;;
    --skip-fresh-desk)
      RUN_FRESH_DESK=0
      shift
      ;;
    --skip-readiness)
      RUN_READINESS=0
      shift
      ;;
    --auto-stop-active)
      AUTO_STOP_ACTIVE=1
      shift
      ;;
    --no-auto-stop-active)
      AUTO_STOP_ACTIVE=0
      shift
      ;;
    --full-stock-profile)
      FULL_STOCK_PROFILE=1
      shift
      ;;
    --stock-include-monthly)
      STOCK_INCLUDE_MONTHLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 64
      ;;
  esac
done

if ! [[ "${SESSION_DAYS}" =~ ^[0-9]+$ ]] || [[ "${SESSION_DAYS}" -lt 1 ]]; then
  echo "Invalid session days '${SESSION_DAYS}'. Use a positive integer." >&2
  exit 64
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"
MASTER_LOG="${LOG_DIR}/recent_fresh_desk_backfill_safe_${STAMP}.log"

compute_range() {
  "${PY_BIN}" - <<'PY' "${SESSION_DAYS}" "${START_DATE_OVERRIDE}" "${END_DATE_OVERRIDE}"
from datetime import date, timedelta
import sys

session_days_raw = str(sys.argv[1] or "").strip()
start_raw = str(sys.argv[2] or "").strip()
end_raw = str(sys.argv[3] or "").strip()

session_days = max(1, int(session_days_raw or "2"))
today = date.today()

if bool(start_raw) != bool(end_raw):
    raise SystemExit("both --start-date and --end-date are required together")

if start_raw and end_raw:
    start_date = date.fromisoformat(start_raw)
    end_date = date.fromisoformat(end_raw)
    if end_date < start_date:
        raise SystemExit("end-date must be >= start-date")
    if end_date > today:
        raise SystemExit(f"end-date cannot be in future ({end_date.isoformat()} > {today.isoformat()})")
    effective_session_days = (end_date - start_date).days + 1
    range_mode = "custom_range"
else:
    lookback = max(1, session_days - 1)
    end_date = today
    start_date = today - timedelta(days=lookback)
    effective_session_days = session_days
    range_mode = "session_days"

print(start_date.isoformat())
print(end_date.isoformat())
print(effective_session_days)
print(range_mode)
PY
}

RANGE_OUTPUT="$(compute_range)"
START_DATE="$(printf '%s\n' "${RANGE_OUTPUT}" | sed -n '1p')"
END_DATE="$(printf '%s\n' "${RANGE_OUTPUT}" | sed -n '2p')"
EFFECTIVE_SESSION_DAYS="$(printf '%s\n' "${RANGE_OUTPUT}" | sed -n '3p')"
RANGE_MODE="$(printf '%s\n' "${RANGE_OUTPUT}" | sed -n '4p')"

run_step() {
  local pretty=""
  printf -v pretty '%q ' "$@"
  printf '\n>>> %s\n' "${pretty% }" | tee -a "${MASTER_LOG}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] %s\n' "${pretty% }" | tee -a "${MASTER_LOG}"
    return 0
  fi
  "$@" 2>&1 | tee -a "${MASTER_LOG}"
  return "${PIPESTATUS[0]}"
}

RECENT_CMD=(/bin/bash "${ROOT_DIR}/run_safe_recent_shadow_live_backfill.sh")
if [[ -n "${START_DATE_OVERRIDE}" && -n "${END_DATE_OVERRIDE}" ]]; then
  RECENT_CMD+=(--start-date "${START_DATE}" --end-date "${END_DATE}")
else
  RECENT_CMD+=(--session-days "${EFFECTIVE_SESSION_DAYS}")
fi
if [[ "${AUTO_STOP_ACTIVE}" == "1" ]]; then
  RECENT_CMD+=(--auto-stop-active)
fi
if [[ "${FULL_STOCK_PROFILE}" == "1" ]]; then
  RECENT_CMD+=(--full-stock-profile)
fi
if [[ "${STOCK_INCLUDE_MONTHLY}" == "1" ]]; then
  RECENT_CMD+=(--stock-include-monthly)
fi
if [[ "${DRY_RUN}" == "1" ]]; then
  RECENT_CMD+=(--dry-run)
fi

cat <<EOF | tee -a "${MASTER_LOG}"
============================================================
RECENT FRESH DESK SAFE BACKFILL
============================================================
range_mode=${RANGE_MODE}
start_date=${START_DATE}
end_date=${END_DATE}
session_days=${EFFECTIVE_SESSION_DAYS}
run_upstox_15m=${RUN_UPSTOX_15M}
run_buyer_flow=${RUN_BUYER_FLOW}
run_fresh_desk=${RUN_FRESH_DESK}
run_readiness=${RUN_READINESS}
auto_stop_active=${AUTO_STOP_ACTIVE}
full_stock_profile=${FULL_STOCK_PROFILE}
stock_include_monthly=${STOCK_INCLUDE_MONTHLY}
readiness_symbols=${READINESS_SYMBOLS}
dry_run=${DRY_RUN}
log=${MASTER_LOG}
============================================================
EOF

run_step env \
  RUN_EOD=1 \
  RUN_DHAN_PRIMARY=1 \
  RUN_DHAN_RESEARCH_1M=1 \
  RUN_UPSTOX_15M="${RUN_UPSTOX_15M}" \
  RUN_SHADOW_REFRESH=1 \
  RUN_REPORT=1 \
  AUTO_STOP_ACTIVE="${AUTO_STOP_ACTIVE}" \
  "${RECENT_CMD[@]}"

if [[ "${RUN_BUYER_FLOW}" == "1" ]]; then
  run_step "${PY_BIN}" "${ROOT_DIR}/backfill_buyer_flow_daily_archives.py"
else
  echo "Skipping buyer-flow archive rebuild." | tee -a "${MASTER_LOG}"
fi

if [[ "${RUN_FRESH_DESK}" == "1" ]]; then
  run_step "${PY_BIN}" "${ROOT_DIR}/stock_regime_observer_v2.py"
  run_step "${PY_BIN}" "${ROOT_DIR}/analyze_live_desk_model_fusion.py"
  run_step "${PY_BIN}" "${ROOT_DIR}/analyze_live_meta_desk_continuity.py"
else
  echo "Skipping Fresh Desk observer refresh." | tee -a "${MASTER_LOG}"
fi

if [[ "${RUN_READINESS}" == "1" ]]; then
  READINESS_DATE="$("${PY_BIN}" "${ROOT_DIR}/auto_backfill_readiness.py" resolve-date --end-date "${END_DATE}")"
  echo "Resolved readiness_date=${READINESS_DATE}" | tee -a "${MASTER_LOG}"
  run_step \
    "${PY_BIN}" "${ROOT_DIR}/check_duckdb_sync_readiness.py" \
    --db-path "${ROOT_DIR}/data/nifty_options_master.duckdb" \
    --session-date "${READINESS_DATE}" \
    --symbols "${READINESS_SYMBOLS}"
else
  echo "Skipping final DuckDB readiness summary." | tee -a "${MASTER_LOG}"
fi

echo "" | tee -a "${MASTER_LOG}"
echo "Done. Recent safe backfill log: ${MASTER_LOG}" | tee -a "${MASTER_LOG}"
