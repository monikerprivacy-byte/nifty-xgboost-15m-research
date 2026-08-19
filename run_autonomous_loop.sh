#!/bin/bash
# ============================================================
# Hermes Autonomous Research Loop Launcher
# Runs continuously, auto-restarts on crash
# ============================================================
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$PROJECT_DIR/.autonomous_loop.pid"
LOG_FILE="$PROJECT_DIR/research_output/loop_runner.log"
INTERVAL=${1:-30}  # Default 30 min cycle

mkdir -p "$PROJECT_DIR/research_output"
cd "$PROJECT_DIR"

# Check if already running
if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE")
    if kill -0 "$OLD_PID" 2>/dev/null; then
        echo "Loop already running (PID: $OLD_PID)"
        echo "  kill $OLD_PID      # Stop"
        echo "  tail -f $LOG_FILE  # Watch"
        exit 1
    fi
fi

echo "Starting Hermes Autonomous Loop (${INTERVAL}min cycles)..."
echo "PID file: $PID_FILE"
echo "Log file: $LOG_FILE"

# Run with auto-restart wrapper
(
  while true; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting loop instance..."
    python3 hermes_autonomous_loop.py --interval "$INTERVAL"
    EXIT_CODE=$?
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Loop exited (code=$EXIT_CODE). Restarting in 10s..."
    sleep 10
  done
) > "$LOG_FILE" 2>&1 &

PID=$!
echo $PID > "$PID_FILE"
echo "Loop PID: $PID"
echo ""
echo "Commands:"
echo "  tail -f $LOG_FILE                           # Watch live"
echo "  kill $PID                                   # Stop"
echo "  ls $PROJECT_DIR/research_output/digest_*.json  # See digests"
echo "  cat $PROJECT_DIR/research_output/morning_plan.md # Plan"
echo ""
echo "First cycle begins now (~30-60 sec)..."
