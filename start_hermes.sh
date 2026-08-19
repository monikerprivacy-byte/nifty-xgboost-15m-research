#!/bin/bash
# ============================================================
# Hermes + Ollama Startup Script for SHAKTI Project
# Mac Mini M4, 16GB RAM optimization
# ============================================================
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "🚀 Starting Hermes + Ollama stack..."

# Kill existing processes
pkill -f "ollama serve" 2>/dev/null
pkill -f "hermes_watch" 2>/dev/null
sleep 1

# Start Ollama with 16GB optimization
echo "📦 Starting Ollama (16GB mode)..."
OLLAMA_NUM_PARALLEL=1 \
OLLAMA_MAX_LOADED_MODELS=1 \
OLLAMA_KEEP_ALIVE=5m \
/Applications/Ollama.app/Contents/Resources/ollama serve > "$PROJECT_DIR/logs/ollama.log" 2>&1 &
OLLAMA_PID=$!
echo "   Ollama PID: $OLLAMA_PID"

# Wait for Ollama
sleep 3

# Pre-load model with 32K context (not 128K to save RAM)
echo "🔄 Loading qwen3.5:9b (32K context)..."
curl -s -X POST http://localhost:11434/api/generate \
  -d '{"model":"qwen3.5:9b", "keep_alive": -1, "options": {"num_ctx": 32768}}' \
  > /dev/null 2>&1
echo "   Model loaded."

# Start file watcher
echo "👁️ Starting file watcher..."
python3 "$PROJECT_DIR/hermes_watch.py" --watch > "$PROJECT_DIR/.hermes_watch_output.txt" 2>&1 &
WATCH_PID=$!
echo "   Watcher PID: $WATCH_PID"

echo ""
echo "✅ Hermes stack ready!"
echo "   Run: hermes                          # Start Hermes chat"
echo "   Run: cat .hermes_watch_output.txt    # Check file changes"
echo "   Run: python3 hermes_watch.py         # Manual check"
echo "   Run: pkill -f hermes_watch           # Stop watcher"
echo "   Run: pkill -f ollama serve           # Stop Ollama"
echo ""
echo "📊 Memory: ~13-14GB/16GB expected"

# Save PIDs
echo "{\"ollama\": $OLLAMA_PID, \"watcher\": $WATCH_PID, \"started_at\": \"$(date -Iseconds)\"}" > "$PROJECT_DIR/.hermes_pids.json"
