#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

if [ -f "venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "venv/bin/activate"
fi

mkdir -p logs

exec ./venv/bin/python train_ultra_hybrid_fresh.py >> "logs/weekly_retrain.log" 2>&1
