#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

if [[ ! -x "${ROOT_DIR}/venv/bin/python" ]]; then
  echo "Missing virtualenv python at ${ROOT_DIR}/venv/bin/python" >&2
  exit 1
fi

DEFAULT_ARGS=(
  --glob "data/live_snapshot_parquet/*/date=*.parquet"
  --apply
)

exec "${ROOT_DIR}/venv/bin/python" "${ROOT_DIR}/auto_recalibrate_source_mismatch.py" "${DEFAULT_ARGS[@]}" "$@"
