#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PY_BIN="${ROOT_DIR}/venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  echo "Python not found: ${PY_BIN}" >&2
  exit 1
fi

# -----------------------------
# Tunables (env-overridable)
# -----------------------------
MODE="${MODE:-deep}"                        # fast | balanced | deep
BACKFILL_DAYS="${BACKFILL_DAYS:-360}"
INTERVALS="${INTERVALS:-1,15,60}"
API_BASE_URL="${API_BASE_URL:-https://api.dhan.co/v2}"
SYMBOLS="${SYMBOLS:-}"                      # empty => from live config
RUN_IV_PROBE="${RUN_IV_PROBE:-1}"           # 1 => run small IV side-car probe
RUN_READINESS="${RUN_READINESS:-1}"         # 1 => run readiness report at end

ts="$(date +%Y%m%d_%H%M%S)"
master_log="${ROOT_DIR}/logs/complete_backfill_360d_${ts}.log"

echo "=============================================="
echo "COMPLETE BACKFILL 360D (Dhan 1m+15m+60m)"
echo "Started: $(date)"
echo "Mode: ${MODE}"
echo "Backfill days: ${BACKFILL_DAYS}"
echo "Intervals: ${INTERVALS}"
echo "API base: ${API_BASE_URL}"
if [[ -n "${SYMBOLS}" ]]; then
  echo "Symbols: ${SYMBOLS}"
else
  echo "Symbols: <from live config>"
fi
echo "Log: ${master_log}"
echo "=============================================="
echo ""

{
  echo "=== [1/4] Upstox Websocket IV Compatibility Check ==="
  "${PY_BIN}" - <<'PY'
import json
from pathlib import Path

cfg_path = Path("data/live_gateway_config.json")
cfg = {}
if cfg_path.exists():
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        cfg = {}

up = cfg.get("upstox", {}) if isinstance(cfg.get("upstox", {}), dict) else {}
mode = str(up.get("websocket_mode", "ltpc") or "ltpc").strip().lower()
opt_enabled = bool(up.get("websocket_option_quotes_enabled", True))
max_contracts = int(up.get("websocket_option_max_contracts", 24) or 24)

# Parser supports IV extraction from multiple payload paths.
parser_supports_iv = True
iv_ready = opt_enabled and (mode in {"full_d5", "full_d30"})

print(f"websocket_mode={mode}")
print(f"websocket_option_quotes_enabled={opt_enabled}")
print(f"websocket_option_max_contracts={max_contracts}")
print(f"parser_supports_iv={parser_supports_iv}")
print(f"iv_live_ready_now={iv_ready}")
if not iv_ready:
    print("NOTE: For reliable live IV, set upstox.websocket_mode to full_d30 (or full_d5).")
PY
  echo ""

  echo "=== [2/4] Dhan Full Backfill (1m+15m+60m, 360d) ==="
  cmd=( "./run_dhan_180d_fixed.sh"
    "--mode" "${MODE}"
    "--backfill-days" "${BACKFILL_DAYS}"
    "--intervals" "${INTERVALS}"
    "--api-base-url" "${API_BASE_URL}"
    "--include-monthly-expiry"
    "--max-monthly-expiries-per-symbol" "1"
  )
  if [[ -n "${SYMBOLS}" ]]; then
    cmd+=( "--symbols" "${SYMBOLS}" )
  fi
  printf 'RUN: %q ' "${cmd[@]}"; echo
  "${cmd[@]}"
  echo ""

  echo "=== [3/4] Optional IV Side-Car Probe ==="
  if [[ "${RUN_IV_PROBE}" == "1" ]]; then
    probe_tag="dhan_probe_iv_${ts}"
    probe_cmd=( "${PY_BIN}" "dhan_intraday_backfill.py"
      "--backfill-days" "2"
      "--interval" "1"
      "--symbols" "NIFTY"
      "--max-expiries-per-symbol" "1"
      "--no-include-monthly-expiry"
      "--max-strikes-per-side" "1"
      "--max-future-expiry-days" "30"
      "--contract-history-lookback-days" "7"
      "--max-days-per-call" "2"
      "--max-retries" "1"
      "--min-gap-sec" "0.20"
      "--timeout-sec" "20"
      "--source-tag" "${probe_tag}"
      "--backfill-underlying-history"
      "--backfill-rolling-iv"
      "--api-base-url" "${API_BASE_URL}"
    )
    printf 'RUN: %q ' "${probe_cmd[@]}"; echo
    "${probe_cmd[@]}"
  else
    echo "SKIP: RUN_IV_PROBE=${RUN_IV_PROBE}"
  fi
  echo ""

  echo "=== [4/4] Post-run Summary ==="
  "${PY_BIN}" - <<'PY'
import json
import duckdb
from pathlib import Path

latest = Path("logs/dhan_dual_interval_sync_latest.json")
if latest.exists():
    try:
        obj = json.loads(latest.read_text(encoding="utf-8"))
        res = obj.get("result", {}) if isinstance(obj, dict) else {}
        print("dual_sync_overall_ok=", res.get("overall_ok"))
        print("dual_sync_intervals_ok=", res.get("intervals_ok"), "/", res.get("intervals_total"))
        print("dual_sync_rows_upserted_total=", res.get("rows_upserted_total"))
    except Exception as e:
        print("dual_sync_summary_parse_error=", e)
else:
    print("dual_sync_latest_missing")

con = duckdb.connect("data/nifty_options_master.duckdb", read_only=True)
for tbl in ("intraday_options_data", "intraday_options_data_60m"):
    row = con.execute(f"select count(*), min(ts), max(ts) from {tbl}").fetchone()
    print(tbl, row)
con.close()
PY

  if [[ "${RUN_READINESS}" == "1" ]]; then
    echo ""
    echo "--- readiness check ---"
    "${PY_BIN}" check_duckdb_sync_readiness.py --skip-hybrid-progress-check || true
  fi

} 2>&1 | tee "${master_log}"

echo ""
echo "DONE: $(date)"
echo "MASTER_LOG=${master_log}"
