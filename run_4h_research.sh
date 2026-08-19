#!/bin/bash
# ============================================================
# Run Hermes 4-Hour Autonomous Research Pipeline
# Launches in background, logs to research_output/
# ============================================================
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$PROJECT_DIR/.research_pipeline.pid"
LOG_FILE="$PROJECT_DIR/research_output/pipeline_runner.log"

mkdir -p "$PROJECT_DIR/research_output"

# Check if already running
if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE")
    if kill -0 "$OLD_PID" 2>/dev/null; then
        echo "Research pipeline already running (PID: $OLD_PID)"
        echo "Run: kill $OLD_PID  # to stop"
        exit 1
    fi
fi

echo "Starting Hermes 4-Hour Research Pipeline..."
echo "Log: $LOG_FILE"

nohup python3 "$PROJECT_DIR/hermes_4h_research.py" > "$LOG_FILE" 2>&1 &
PID=$!
echo $PID > "$PID_FILE"

echo "Pipeline started (PID: $PID)"
echo ""
echo "Commands:"
echo "  tail -f $LOG_FILE                     # Watch progress"
echo "  kill $PID                              # Stop early"
echo "  ls $PROJECT_DIR/research_output/       # See results"
echo "  cat $PROJECT_DIR/research_output/morning_plan.md  # Final plan"
echo ""
echo "Est. completion: $(date -v+4H '+%H:%M')"
