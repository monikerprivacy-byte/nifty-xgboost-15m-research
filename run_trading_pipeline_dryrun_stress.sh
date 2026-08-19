#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

"$ROOT/venv/bin/python" "$ROOT/dryrun_trading_pipeline_diagnostics.py" "$@"
