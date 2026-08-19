#!/usr/bin/env zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

# Usage:
#   export TRUEDATA_USER='your_user'
#   export TRUEDATA_PASSWORD='your_pass'
#   ./run_truedata_velocity_backfill.sh
#
# Optional:
#   export TRUEDATA_BROKER_TOKEN='...'
#   BACKFILL_DAYS=90 MAX_CONTRACTS=0 ./run_truedata_velocity_backfill.sh

TRUEDATA_USER="${TRUEDATA_USER:-}"
TRUEDATA_PASSWORD="${TRUEDATA_PASSWORD:-}"
TRUEDATA_BROKER_TOKEN="${TRUEDATA_BROKER_TOKEN:-}"
TRUEDATA_ENABLED="${TRUEDATA_ENABLED:-0}"

if [[ "$TRUEDATA_ENABLED" != "1" ]]; then
  echo "TrueData is disabled for now. Set TRUEDATA_ENABLED=1 to re-enable." >&2
  exit 0
fi

if [[ -z "$TRUEDATA_USER" || -z "$TRUEDATA_PASSWORD" ]]; then
  echo "Missing credentials. Set TRUEDATA_USER and TRUEDATA_PASSWORD." >&2
  exit 2
fi

BACKFILL_DAYS="${BACKFILL_DAYS:-60}"
MAX_CONTRACTS="${MAX_CONTRACTS:-0}"
DISCOVER_LAST_N_DAYS="${DISCOVER_LAST_N_DAYS:-8}"
MAX_WORKERS="${MAX_WORKERS:-0}"
MIN_GAP_SEC="${MIN_GAP_SEC:-0}"

./venv/bin/python truedata_velocity_backfill.py \
  --enable-truedata \
  --username "$TRUEDATA_USER" \
  --password "$TRUEDATA_PASSWORD" \
  --broker-token "$TRUEDATA_BROKER_TOKEN" \
  --backfill-days "$BACKFILL_DAYS" \
  --intervals "1m,15m" \
  --types "CE,PE" \
  --discover-last-n-days "$DISCOVER_LAST_N_DAYS" \
  --max-contracts "$MAX_CONTRACTS" \
  --chunk-days-1m 5 \
  --chunk-days-15m 30 \
  --retries 3 \
  --retry-backoff-sec 0.8 \
  --retry-jitter-sec 0.25 \
  --timeout-sec 30 \
  --max-workers "$MAX_WORKERS" \
  --min-gap-sec "$MIN_GAP_SEC" \
  --stress-test \
  --stress-requests 24 \
  --stress-levels "1,2,4,6,8"
