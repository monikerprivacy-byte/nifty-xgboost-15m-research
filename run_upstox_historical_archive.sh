#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BIN="${ROOT_DIR}/venv/bin/python"
SYNC_SCRIPT="${ROOT_DIR}/upstox_intraday_sync.py"

if [[ ! -x "${PY_BIN}" ]]; then
  echo "Missing Python at ${PY_BIN}" >&2
  exit 1
fi

exec "${PY_BIN}" "${SYNC_SCRIPT}" \
  --backfill-days "${BACKFILL_DAYS:-180}" \
  --interval "${INTERVAL:-15minute}" \
  --days-per-request "${DAYS_PER_REQUEST:-30}" \
  --max-contracts-per-run "${MAX_CONTRACTS_PER_RUN:-5000}" \
  --max-future-expiry-days "${MAX_FUTURE_EXPIRY_DAYS:-180}" \
  --sleep-sec "${SLEEP_SEC:-0.10}" \
  --max-retries "${MAX_RETRIES:-2}" \
  --provider "${PROVIDER:-auto}" \
  --repair-tail-days "${REPAIR_TAIL_DAYS:-7}" \
  --empty-chunk-retry-passes "${EMPTY_CHUNK_RETRY_PASSES:-2}" \
  --empty-chunk-widen-days "${EMPTY_CHUNK_WIDEN_DAYS:-3}" \
  --stage-cleanup-hours "${STAGE_CLEANUP_HOURS:-8}" \
  --compact-recent-days "${COMPACT_RECENT_DAYS:-21}" \
  --cycles "${CYCLES:-2}" \
  --pause-between-cycles "${PAUSE_BETWEEN_CYCLES:-1.0}" \
  --status-file "${STATUS_FILE:-${ROOT_DIR}/data/last_sync_status_archive.json}" \
  --disable-live-contract-filter \
  --historical-source-tag "${HISTORICAL_SOURCE_TAG:-upstox_api_15m_archive}" \
  --no-mirror-main-options \
  "$@"
