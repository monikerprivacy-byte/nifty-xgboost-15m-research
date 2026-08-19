#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

# Usage:
#   ./run_upstox_intraday_sync_90d_split_safe_fast.sh [fast|turbo]
PROFILE="${1:-fast}"
if [[ "${PROFILE}" != "fast" && "${PROFILE}" != "turbo" ]]; then
  echo "Invalid profile '${PROFILE}'. Use: fast | turbo" >&2
  exit 1
fi

INDEX_SYMBOLS="${INDEX_SYMBOLS:-NIFTY,BANKNIFTY,FINNIFTY,MIDCPNIFTY}"
STOCK_SYMBOLS="${STOCK_SYMBOLS:-ADANIENT,AXISBANK,BAJFINANCE,BHARTIARTL,HDFCBANK,HINDALCO,ICICIBANK,INFY,ITC,JSWSTEEL,KOTAKBANK,LT,M&M,ONGC,RELIANCE,SBIN,SUNPHARMA,TATACONSUM,TATASTEEL,TCS}"

export BACKFILL_DAYS="${BACKFILL_DAYS:-90}"

echo "==============================================="
echo "UPSTOX 90D SPLIT SAFE-FAST"
echo "==============================================="
echo "Profile: ${PROFILE}"
echo "BACKFILL_DAYS=${BACKFILL_DAYS}"
echo "Index symbols: ${INDEX_SYMBOLS}"
echo "Stock symbols count: $(awk -F',' '{print NF}' <<< "${STOCK_SYMBOLS}")"
echo "==============================================="

echo
echo "[1/2] INDEX 15m backfill (90d)"
UPSTOX_SYMBOLS="${INDEX_SYMBOLS}" \
MAX_CONTRACTS_PER_RUN="${INDEX_MAX_CONTRACTS_PER_RUN:-80}" \
CYCLES="${INDEX_CYCLES:-8}" \
MAX_RUNTIME_SEC="${INDEX_MAX_RUNTIME_SEC:-1800}" \
./run_upstox_intraday_sync_180d_speed.sh "${PROFILE}" \
  --historical-source-tag "upstox_15m_90d_index_${PROFILE}"

echo
echo "[2/2] STOCKS 15m backfill (90d)"
UPSTOX_SYMBOLS="${STOCK_SYMBOLS}" \
MAX_CONTRACTS_PER_RUN="${STOCK_MAX_CONTRACTS_PER_RUN:-120}" \
CYCLES="${STOCK_CYCLES:-12}" \
MAX_RUNTIME_SEC="${STOCK_MAX_RUNTIME_SEC:-2400}" \
./run_upstox_intraday_sync_180d_speed.sh "${PROFILE}" \
  --historical-source-tag "upstox_15m_90d_stocks_${PROFILE}"

echo
echo "Done: index + stocks 90d sync launched sequentially."
echo "Check heartbeat: data/last_sync_status.json"

