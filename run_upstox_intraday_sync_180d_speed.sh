#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

mkdir -p logs data

# Usage:
#   ./run_upstox_intraday_sync_180d_speed.sh [stable|fast|turbo]
# Env overrides supported for all knobs below.
PROFILE="${1:-stable}"
if [[ "${PROFILE}" != "stable" && "${PROFILE}" != "fast" && "${PROFILE}" != "turbo" ]]; then
  echo "Invalid profile '${PROFILE}'. Use: stable | fast | turbo" >&2
  exit 1
fi

# Crash-safe defaults (keep these for Apple Silicon + DuckDB stability).
export BLOCK_STREAMLIT_DURING_SYNC="${BLOCK_STREAMLIT_DURING_SYNC:-1}"
export ALLOW_DB_READERS_DURING_SYNC="${ALLOW_DB_READERS_DURING_SYNC:-0}"
export UPSTOX_DUCKDB_THREADS="${UPSTOX_DUCKDB_THREADS:-1}"
export UPSTOX_SYNC_DUCKDB_UPSERT_MODE="${UPSTOX_SYNC_DUCKDB_UPSERT_MODE:-insert_only}"
export UPSTOX_DISABLE_INTRADAY_COMPACTION="${UPSTOX_DISABLE_INTRADAY_COMPACTION:-1}"
export DISABLE_EMPTY_CHUNK_OPENCHART_FALLBACK="${DISABLE_EMPTY_CHUNK_OPENCHART_FALLBACK:-1}"

# Full-history target.
export BACKFILL_DAYS="${BACKFILL_DAYS:-180}"
export REPAIR_TAIL_DAYS="${REPAIR_TAIL_DAYS:-7}"
export EMPTY_CHUNK_RETRY_PASSES="${EMPTY_CHUNK_RETRY_PASSES:-2}"
export EMPTY_CHUNK_WIDEN_DAYS="${EMPTY_CHUNK_WIDEN_DAYS:-1}"

# Adaptive strike expansion (already used in project DNA).
ADAPTIVE_MOVE_PCT="${ADAPTIVE_MOVE_PCT:-1.0}"
ADAPTIVE_MOVE_WINDOW_SEC="${ADAPTIVE_MOVE_WINDOW_SEC:-900}"
ADAPTIVE_HOLD_SEC="${ADAPTIVE_HOLD_SEC:-900}"
ADAPTIVE_STOCK_HIGH="${ADAPTIVE_STOCK_HIGH:-8}"
ADAPTIVE_INDEX_HIGH="${ADAPTIVE_INDEX_HIGH:-9}"

if [[ "${PROFILE}" == "turbo" ]]; then
  # Highest speed; slightly higher API failure risk on unstable network.
  export UPSTOX_HISTORICAL_TIMEOUT_SEC="${UPSTOX_HISTORICAL_TIMEOUT_SEC:-8.0}"
  export UPSTOX_HISTORICAL_HARD_TIMEOUT_SEC="${UPSTOX_HISTORICAL_HARD_TIMEOUT_SEC:-12.0}"
  export UPSTOX_HISTORICAL_MAX_WAIT_SEC="${UPSTOX_HISTORICAL_MAX_WAIT_SEC:-18.0}"
  export UPSTOX_HISTORICAL_RETRY_SEC="${UPSTOX_HISTORICAL_RETRY_SEC:-0.35}"
  export DAYS_PER_REQUEST="${DAYS_PER_REQUEST:-30}"
  export MAX_RETRIES="${MAX_RETRIES:-2}"
  export PAUSE_BETWEEN_CYCLES="${PAUSE_BETWEEN_CYCLES:-0.2}"
  export MAX_CONTRACTS_PER_RUN="${MAX_CONTRACTS_PER_RUN:-180}"
  export CYCLES="${CYCLES:-24}"
  export MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-3600}"   # 1h per cycle
  export SLEEP_SEC="${SLEEP_SEC:-0.00}"
elif [[ "${PROFILE}" == "stable" ]]; then
  # API-safe profile for long full backfills; lower block/rate-limit risk.
  export UPSTOX_HISTORICAL_TIMEOUT_SEC="${UPSTOX_HISTORICAL_TIMEOUT_SEC:-10.0}"
  export UPSTOX_HISTORICAL_HARD_TIMEOUT_SEC="${UPSTOX_HISTORICAL_HARD_TIMEOUT_SEC:-16.0}"
  export UPSTOX_HISTORICAL_MAX_WAIT_SEC="${UPSTOX_HISTORICAL_MAX_WAIT_SEC:-25.0}"
  export UPSTOX_HISTORICAL_RETRY_SEC="${UPSTOX_HISTORICAL_RETRY_SEC:-0.9}"
  export DAYS_PER_REQUEST="${DAYS_PER_REQUEST:-20}"
  export MAX_RETRIES="${MAX_RETRIES:-3}"
  export MAX_CONTRACTS_PER_RUN="${MAX_CONTRACTS_PER_RUN:-90}"
  export CYCLES="${CYCLES:-160}"
  export MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-0}"      # 0 = no timebox
  export SLEEP_SEC="${SLEEP_SEC:-0.18}"
  export PAUSE_BETWEEN_CYCLES="${PAUSE_BETWEEN_CYCLES:-1.4}"
else
  # Recommended speed/stability balance.
  export UPSTOX_HISTORICAL_TIMEOUT_SEC="${UPSTOX_HISTORICAL_TIMEOUT_SEC:-8.0}"
  export UPSTOX_HISTORICAL_HARD_TIMEOUT_SEC="${UPSTOX_HISTORICAL_HARD_TIMEOUT_SEC:-12.0}"
  export UPSTOX_HISTORICAL_MAX_WAIT_SEC="${UPSTOX_HISTORICAL_MAX_WAIT_SEC:-18.0}"
  export UPSTOX_HISTORICAL_RETRY_SEC="${UPSTOX_HISTORICAL_RETRY_SEC:-0.35}"
  export DAYS_PER_REQUEST="${DAYS_PER_REQUEST:-30}"
  export MAX_RETRIES="${MAX_RETRIES:-2}"
  export PAUSE_BETWEEN_CYCLES="${PAUSE_BETWEEN_CYCLES:-0.2}"
  export MAX_CONTRACTS_PER_RUN="${MAX_CONTRACTS_PER_RUN:-120}"
  export CYCLES="${CYCLES:-20}"
  export MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-2400}"   # 40m per cycle
  export SLEEP_SEC="${SLEEP_SEC:-0.05}"
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_PATH="${ROOT_DIR}/logs/upstox_intraday_sync_180d_${PROFILE}_${STAMP}.out"

echo "==============================================="
echo "UPSTOX 180D SPEED SYNC"
echo "==============================================="
echo "Profile: ${PROFILE}"
echo "Log: ${LOG_PATH}"
echo "BACKFILL_DAYS=${BACKFILL_DAYS} DAYS_PER_REQUEST=${DAYS_PER_REQUEST}"
echo "MAX_CONTRACTS_PER_RUN=${MAX_CONTRACTS_PER_RUN} CYCLES=${CYCLES} MAX_RUNTIME_SEC=${MAX_RUNTIME_SEC}"
echo "SLEEP_SEC=${SLEEP_SEC} MAX_RETRIES=${MAX_RETRIES}"
echo "==============================================="

CMD=(
  /bin/bash "${ROOT_DIR}/run_upstox_intraday_sync.sh"
  --disable-live-contract-filter
  --adaptive-strike-cap-enabled
  --adaptive-strike-cap-move-pct "${ADAPTIVE_MOVE_PCT}"
  --adaptive-strike-cap-move-window-sec "${ADAPTIVE_MOVE_WINDOW_SEC}"
  --adaptive-strike-cap-hold-sec "${ADAPTIVE_HOLD_SEC}"
  --adaptive-strike-cap-stock-high "${ADAPTIVE_STOCK_HIGH}"
  --adaptive-strike-cap-index-high "${ADAPTIVE_INDEX_HIGH}"
  --repair-tail-days "${REPAIR_TAIL_DAYS}"
  --historical-source-tag "upstox_15m_180d_${PROFILE}"
  --no-mirror-main-options
)

# Optional symbol override via env, e.g. UPSTOX_SYMBOLS="NIFTY,BANKNIFTY,FINNIFTY"
if [[ -n "${UPSTOX_SYMBOLS:-}" ]]; then
  CMD+=(--symbols "${UPSTOX_SYMBOLS}")
fi

# Pass through extra CLI args.
if (( $# > 1 )); then
  shift
  CMD+=("$@")
fi

"${CMD[@]}" 2>&1 | tee "${LOG_PATH}"
