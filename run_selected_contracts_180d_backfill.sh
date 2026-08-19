#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

# Default to a slightly faster profile for the selected 10-symbol basket.
# Override via BACKFILL_PROFILE or first CLI arg: stable | fast | turbo
PROFILE="${BACKFILL_PROFILE:-fast}"
if [[ "${1:-}" == "stable" || "${1:-}" == "fast" || "${1:-}" == "turbo" ]]; then
  PROFILE="${1}"
  shift
fi

# Selected live basket (user-approved).
# Override by exporting UPSTOX_SYMBOLS before run.
export UPSTOX_SYMBOLS="${UPSTOX_SYMBOLS:-NIFTY,BANKNIFTY,RELIANCE,HDFCBANK,BHARTIARTL,ICICIBANK,BAJFINANCE,SBIN,AXISBANK,KOTAKBANK}"

echo "Selected symbols: ${UPSTOX_SYMBOLS}"
echo "Starting 180d backfill (${PROFILE} profile) for selected contracts only..."
echo "Training is NOT triggered by this script."

/bin/bash "${ROOT_DIR}/run_upstox_intraday_sync_180d_speed.sh" "${PROFILE}" "$@"
