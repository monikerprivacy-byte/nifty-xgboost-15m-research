#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PY_BIN="${ROOT_DIR}/venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  echo "Missing Python runtime: ${PY_BIN}" >&2
  exit 1
fi

SESSION_DATE="${SESSION_DATE:-$(date +%F)}"
SYMBOLS="${SYMBOLS:-NIFTY,BANKNIFTY}"
EXPECTED_15M_BARS="${EXPECTED_15M_BARS:-25}"
MIN_MARKET_CLOSE_HHMM="${MIN_MARKET_CLOSE_HHMM:-15:15}"

exec "${PY_BIN}" "${ROOT_DIR}/check_duckdb_sync_readiness.py" \
  --session-date "${SESSION_DATE}" \
  --symbols "${SYMBOLS}" \
  --expected-15m-bars "${EXPECTED_15M_BARS}" \
  --min-market-close-hhmm "${MIN_MARKET_CLOSE_HHMM}" \
  "$@"
