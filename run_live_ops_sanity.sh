#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
API_BASE="${API_BASE:-http://127.0.0.1:8900}"
MODE="${MODE:-auto}"
LATENCY_SAMPLES="${LATENCY_SAMPLES:-3}"
RUN_REGRESSION="${RUN_REGRESSION:-1}"

cd "$ROOT"

echo "[1/2] Runtime readiness"
./venv/bin/python check_runtime_readiness.py \
  --api-base "$API_BASE" \
  --mode "$MODE" \
  --latency-samples "$LATENCY_SAMPLES"

if [[ "$RUN_REGRESSION" != "1" ]]; then
  exit 0
fi

echo
echo "[2/2] Targeted regression"
./venv/bin/python -m pytest -q \
  tests/test_check_runtime_readiness.py \
  tests/test_live_gateway_panel_meta.py \
  tests/test_live_gateway_runtime_safety.py \
  tests/test_live_gateway_source_holds.py \
  tests/test_shadow_execution_segment_metadata.py \
  tests/test_live_gateway_off_market_guard.py
