#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PY_BIN="${ROOT_DIR}/venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  echo "Python not found: ${PY_BIN}" >&2
  exit 1
fi

has_mode=0
has_backfill_days=0
has_intervals=0
has_api_base_url=0
has_include_monthly=0
has_max_monthly=0
has_min_gap=0
has_max_retries=0
has_timeout=0

for arg in "$@"; do
  case "${arg}" in
    --mode|--mode=*)
      has_mode=1
      ;;
    --backfill-days|--backfill-days=*)
      has_backfill_days=1
      ;;
    --intervals|--intervals=*)
      has_intervals=1
      ;;
    --api-base-url|--api-base-url=*)
      has_api_base_url=1
      ;;
    --include-monthly-expiry|--no-include-monthly-expiry)
      has_include_monthly=1
      ;;
    --max-monthly-expiries-per-symbol|--max-monthly-expiries-per-symbol=*)
      has_max_monthly=1
      ;;
    --min-gap-sec|--min-gap-sec=*)
      has_min_gap=1
      ;;
    --max-retries|--max-retries=*)
      has_max_retries=1
      ;;
    --timeout-sec|--timeout-sec=*)
      has_timeout=1
      ;;
  esac
done

ARGS=("$@")

if [[ "${has_mode}" -eq 0 ]]; then
  ARGS+=("--mode" "fast")
fi
if [[ "${has_backfill_days}" -eq 0 ]]; then
  ARGS+=("--backfill-days" "180")
fi
if [[ "${has_intervals}" -eq 0 ]]; then
  ARGS+=("--intervals" "1,15")
fi
if [[ "${has_api_base_url}" -eq 0 ]]; then
  ARGS+=("--api-base-url" "https://api.dhan.co/v2")
fi
if [[ "${has_include_monthly}" -eq 0 ]]; then
  ARGS+=("--include-monthly-expiry")
fi
if [[ "${has_max_monthly}" -eq 0 ]]; then
  ARGS+=("--max-monthly-expiries-per-symbol" "1")
fi
if [[ "${has_min_gap}" -eq 0 ]]; then
  ARGS+=("--min-gap-sec" "0.18")
fi
if [[ "${has_max_retries}" -eq 0 ]]; then
  ARGS+=("--max-retries" "4")
fi
if [[ "${has_timeout}" -eq 0 ]]; then
  ARGS+=("--timeout-sec" "25")
fi

exec "${PY_BIN}" "${ROOT_DIR}/dhan_dual_interval_sync.py" "${ARGS[@]}"
