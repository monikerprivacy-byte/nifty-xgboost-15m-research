#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PROFILE="${1:-fast}"
if [[ "${PROFILE}" != "stable" && "${PROFILE}" != "fast" && "${PROFILE}" != "turbo" ]]; then
  echo "Invalid profile '${PROFILE}'. Use: stable | fast | turbo" >&2
  exit 1
fi

ps_out="$(ps -ax -o pid=,command= 2>/dev/null || true)"
reader_conflicts="$(printf "%s\n" "${ps_out}" | awk '
  BEGIN {IGNORECASE=1}
  /uvicorn live_gateway:app|run_live_gateway\.sh|streamlit run app\.py/ {print}
')"

if [[ -n "${reader_conflicts}" ]]; then
  echo "Post-market sync blocked: close live gateway/Streamlit first." >&2
  echo "${reader_conflicts}" >&2
  exit 2
fi

echo "==============================================="
echo "POST-MARKET SYNC MODE"
echo "==============================================="
echo "Profile: ${PROFILE}"
echo "Symbols: ${UPSTOX_SYMBOLS:-NIFTY,BANKNIFTY,RELIANCE,HDFCBANK,BHARTIARTL,ICICIBANK,BAJFINANCE,SBIN,AXISBANK,KOTAKBANK}"
echo "Live readers: blocked"
echo "==============================================="

exec /bin/bash "${ROOT_DIR}/run_selected_contracts_180d_backfill.sh" "${PROFILE}"
