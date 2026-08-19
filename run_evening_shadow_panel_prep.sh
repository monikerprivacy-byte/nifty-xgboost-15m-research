#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PY_BIN="${ROOT_DIR}/venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  echo "Missing Python runtime: ${PY_BIN}" >&2
  exit 1
fi

PROFILE="${1:-fast}"
if [[ "${PROFILE}" != "stable" && "${PROFILE}" != "fast" && "${PROFILE}" != "turbo" ]]; then
  echo "Invalid profile '${PROFILE}'. Use: stable | fast | turbo" >&2
  exit 1
fi

# Tunables (can be overridden via env).
RUN_EOD="${RUN_EOD:-1}"
RUN_DHAN="${RUN_DHAN:-1}"
RUN_UPSTOX="${RUN_UPSTOX:-1}"
RUN_READINESS="${RUN_READINESS:-1}"

EOD_DAYS="${EOD_DAYS:-45}"
INTRADAY_DAYS="${INTRADAY_DAYS:-30}"
SYMBOLS="${SYMBOLS:-NIFTY,BANKNIFTY,RELIANCE,HDFCBANK,BHARTIARTL,ICICIBANK,BAJFINANCE,SBIN,AXISBANK,KOTAKBANK}"

DHAN_MODE="${DHAN_MODE:-fast}"
DHAN_INTERVALS="${DHAN_INTERVALS:-1,15}"

UPSTOX_PROFILE="${UPSTOX_PROFILE:-${PROFILE}}"
READINESS_SYMBOLS="${READINESS_SYMBOLS:-NIFTY,BANKNIFTY}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"
MASTER_LOG="${LOG_DIR}/evening_shadow_panel_prep_${STAMP}.log"

compute_start_date() {
  local days_back="$1"
  "${PY_BIN}" - <<'PY' "${days_back}"
from datetime import date, timedelta
import sys
days = max(0, int(sys.argv[1]))
print((date.today() - timedelta(days=days)).isoformat())
PY
}

EOD_START_DATE="$(compute_start_date "${EOD_DAYS}")"
EOD_END_DATE="$(date +%F)"
SESSION_DATE="${SESSION_DATE:-$(date +%F)}"

{
  echo "==============================================="
  echo "EVENING SHADOW+PANEL PREP"
  echo "==============================================="
  echo "Started: $(date)"
  echo "Profile: ${PROFILE}"
  echo "Symbols: ${SYMBOLS}"
  echo "EOD range: ${EOD_START_DATE} -> ${EOD_END_DATE}"
  echo "Intraday backfill days: ${INTRADAY_DAYS}"
  echo "Dhan intervals: ${DHAN_INTERVALS}"
  echo "Master log: ${MASTER_LOG}"
  echo "==============================================="
} | tee -a "${MASTER_LOG}"

phases_total=0
phases_ok=0
phases_failed=0

run_phase() {
  local label="$1"
  shift
  phases_total=$((phases_total + 1))
  echo "" | tee -a "${MASTER_LOG}"
  echo "----- [${label}] START $(date) -----" | tee -a "${MASTER_LOG}"
  set +e
  "$@" 2>&1 | tee -a "${MASTER_LOG}"
  local rc=$?
  set -e
  if [[ "${rc}" -eq 0 ]]; then
    phases_ok=$((phases_ok + 1))
    echo "----- [${label}] PASS -----" | tee -a "${MASTER_LOG}"
  else
    phases_failed=$((phases_failed + 1))
    echo "----- [${label}] FAIL (rc=${rc}) -----" | tee -a "${MASTER_LOG}"
  fi
  return "${rc}"
}

# 1) EOD (daily/bhavcopy) backfill.
if [[ "${RUN_EOD}" == "1" ]]; then
  run_phase \
    "EOD_BACKFILL" \
    /bin/bash "${ROOT_DIR}/run_eod_bhavcopy_backfill.sh" "${EOD_START_DATE}" "${EOD_END_DATE}" || true
else
  echo "[SKIP] EOD_BACKFILL (RUN_EOD=${RUN_EOD})" | tee -a "${MASTER_LOG}"
fi

# 2) Dhan intraday 1m + 15m backfill.
if [[ "${RUN_DHAN}" == "1" ]]; then
  run_phase \
    "DHAN_1M_15M_BACKFILL" \
    /bin/bash "${ROOT_DIR}/run_dhan_180d_fixed.sh" \
      --mode "${DHAN_MODE}" \
      --backfill-days "${INTRADAY_DAYS}" \
      --intervals "${DHAN_INTERVALS}" \
      --symbols "${SYMBOLS}" || true
else
  echo "[SKIP] DHAN_1M_15M_BACKFILL (RUN_DHAN=${RUN_DHAN})" | tee -a "${MASTER_LOG}"
fi

# 3) Upstox intraday selected-basket refresh (15m side readiness).
if [[ "${RUN_UPSTOX}" == "1" ]]; then
  run_phase \
    "UPSTOX_15M_BACKFILL" \
    env \
      BACKFILL_PROFILE="${UPSTOX_PROFILE}" \
      UPSTOX_SYMBOLS="${SYMBOLS}" \
      /bin/bash "${ROOT_DIR}/run_postmarket_sync.sh" "${UPSTOX_PROFILE}" || true
else
  echo "[SKIP] UPSTOX_15M_BACKFILL (RUN_UPSTOX=${RUN_UPSTOX})" | tee -a "${MASTER_LOG}"
fi

# 4) Readiness check (tomorrow panel sanity).
if [[ "${RUN_READINESS}" == "1" ]]; then
  run_phase \
    "READINESS_CHECK" \
    env \
      SESSION_DATE="${SESSION_DATE}" \
      SYMBOLS="${READINESS_SYMBOLS}" \
      /bin/bash "${ROOT_DIR}/run_duckdb_sync_readiness.sh" || true
else
  echo "[SKIP] READINESS_CHECK (RUN_READINESS=${RUN_READINESS})" | tee -a "${MASTER_LOG}"
fi

{
  echo ""
  echo "==============================================="
  echo "EVENING PREP SUMMARY"
  echo "==============================================="
  echo "phases_total=${phases_total}"
  echo "phases_ok=${phases_ok}"
  echo "phases_failed=${phases_failed}"
  echo "log=${MASTER_LOG}"
  echo "finished_at=$(date)"
  echo "==============================================="
} | tee -a "${MASTER_LOG}"

if [[ "${phases_failed}" -gt 0 ]]; then
  exit 1
fi
exit 0

