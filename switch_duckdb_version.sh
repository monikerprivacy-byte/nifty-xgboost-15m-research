#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="${ROOT_DIR}/venv/bin/python"
VENV_PIP="${ROOT_DIR}/venv/bin/pip"
DB_FILE="${ROOT_DIR}/data/nifty_options_master.duckdb"
WAL_FILE="${ROOT_DIR}/data/nifty_options_master.duckdb.wal"
TARGET_VERSION="${1:-1.2.2}"

if [[ ! -x "${VENV_PY}" || ! -x "${VENV_PIP}" ]]; then
  echo "Missing venv python/pip at ${ROOT_DIR}/venv/bin" >&2
  exit 1
fi

if [[ -f "${DB_FILE}" ]]; then
  ts="$(date +%Y%m%d_%H%M%S)"
  cp -v "${DB_FILE}" "${DB_FILE}.bak_${ts}"
  if [[ -f "${WAL_FILE}" ]]; then
    cp -v "${WAL_FILE}" "${WAL_FILE}.bak_${ts}"
  fi
fi

echo "Installing duckdb==${TARGET_VERSION} ..."
"${VENV_PIP}" install --no-input "duckdb==${TARGET_VERSION}"

echo "Verifying runtime version ..."
"${VENV_PY}" - <<'PY'
import duckdb
print("duckdb_runtime_version", duckdb.__version__)
PY

echo "Done."
