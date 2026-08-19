#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

API_BASE="${API_BASE:-http://127.0.0.1:8900}"
MODE="${MODE:-preopen}"
INTERVAL_SEC="${INTERVAL_SEC:-30}"
DURATION_MIN="${DURATION_MIN:-15}"
LATENCY_SAMPLES="${LATENCY_SAMPLES:-2}"
ITERATIONS="${ITERATIONS:-$(( (DURATION_MIN * 60) / (INTERVAL_SEC > 0 ? INTERVAL_SEC : 1) ))}"
STAMP="$(date +"%Y%m%d_%H%M%S")"
LOG_PATH="${ROOT_DIR}/logs/preopen_trace_readonly_${STAMP}.log"

mkdir -p "${ROOT_DIR}/logs"

log() {
  printf '%s\n' "$*" | tee -a "${LOG_PATH}"
}

run_readiness_probe() {
  set +e
  ./venv/bin/python check_runtime_readiness.py \
    --api-base "${API_BASE}" \
    --mode "${MODE}" \
    --latency-samples "${LATENCY_SAMPLES}" \
    2>&1 | tee -a "${LOG_PATH}"
  local rc=${PIPESTATUS[0]}
  set -e
  log "readiness_exit_code=${rc}"
}

dump_capture_meta() {
  ./venv/bin/python - <<'PY' 2>&1 | tee -a "${LOG_PATH}"
import json
from pathlib import Path

targets = [
    ("live_market_dump_latest.json", [
        "start_at", "now", "records_written", "finished", "stop_reason",
    ]),
    ("live_panel_error_capture_latest.json", [
        "start_at", "now", "event_count", "finished", "stop_reason",
    ]),
]

for name, keys in targets:
    path = Path("logs") / name
    print(f"FILE={path}")
    if not path.exists():
      print("status=MISSING")
      continue
    try:
      obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
      print(f"status=PARSE_ERROR err={exc!r}")
      continue
    print("status=OK")
    for key in keys:
      print(f"{key}={obj.get(key)}")
    latest = obj.get("latest") if isinstance(obj.get("latest"), dict) else {}
    latest_live_health = obj.get("latest_live_health") if isinstance(obj.get("latest_live_health"), dict) else {}
    api_health = latest.get("api_health") if isinstance(latest.get("api_health"), dict) else {}
    data_freshness = api_health.get("data_freshness") if isinstance(api_health.get("data_freshness"), dict) else {}
    if latest_live_health:
      for key in ("market_open_now", "intraday_max_ts", "intraday_data_age_sec", "lag_detected", "lagging_symbol_count"):
        print(f"latest_live_health.{key}={latest_live_health.get(key)}")
    if api_health:
      for key in ("market_open_now", "active_symbols", "errors_count", "stale_symbols_count"):
        print(f"api_health.{key}={api_health.get(key)}")
    if data_freshness:
      for key in ("freshness_reference_date", "intraday_max_ts", "intraday_has_today", "eod_max_date"):
        print(f"data_freshness.{key}={data_freshness.get(key)}")
    print("--")
PY
}

log "PREOPEN_TRACE_READONLY"
log "api_base=${API_BASE}"
log "mode=${MODE}"
log "duration_min=${DURATION_MIN}"
log "interval_sec=${INTERVAL_SEC}"
log "iterations=${ITERATIONS}"
log "log_path=${LOG_PATH}"

if [[ "${ITERATIONS}" -le 0 ]]; then
  ITERATIONS=1
fi

for ((i=1; i<=ITERATIONS; i+=1)); do
  log ""
  log "=== sample ${i}/${ITERATIONS} @ $(date +"%F %T %Z") ==="
  run_readiness_probe
  dump_capture_meta
  if [[ "${i}" -lt "${ITERATIONS}" ]]; then
    sleep "${INTERVAL_SEC}"
  fi
done

log ""
log "PREOPEN_TRACE_READONLY_COMPLETE"
