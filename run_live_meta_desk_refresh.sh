#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "[1/3] stock_regime_observer_v2.py"
./venv/bin/python "$ROOT/stock_regime_observer_v2.py"

echo "[2/3] analyze_live_desk_model_fusion.py"
./venv/bin/python "$ROOT/analyze_live_desk_model_fusion.py"

echo "[3/3] analyze_live_meta_desk_continuity.py"
./venv/bin/python "$ROOT/analyze_live_meta_desk_continuity.py"

echo "done: refreshed observer, fusion, and continuity artifacts"
