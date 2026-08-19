#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAMP="$(date '+%Y%m%d_%H%M%S')"
SANITY_LOG="$ROOT/logs/live_sanity_followup_${STAMP}.log"
ISSUE_JSON="$ROOT/logs/live_issue_evidence_20260316_followup_${STAMP}.json"
STATE_JSON="$ROOT/logs/live_state_followup_${STAMP}.json"
NOTE_PATH="$ROOT/brain_details/2026-03-16_followup_monitoring.md"
TMP_DIR="${TMPDIR:-/tmp}"
SANITY_STATUS_TMP="$TMP_DIR/live_followup_sanity_status_${STAMP}.txt"

mkdir -p "$ROOT/logs" "$ROOT/brain_details"

{
  echo
  echo "## Follow-up ${STAMP}"
  echo "- started_at: $(date '+%Y-%m-%d %H:%M:%S %Z')"
} >> "$NOTE_PATH"

if curl -m 20 -s 'http://127.0.0.1:8900/api/state?compact=1' >"$STATE_JSON"; then
  echo "- state_capture: ok" >> "$NOTE_PATH"
else
  echo "- state_capture: failed" >> "$NOTE_PATH"
fi

if RUN_REGRESSION=0 ./run_live_ops_sanity.sh >"$SANITY_LOG" 2>&1; then
  echo "PASS" > "$SANITY_STATUS_TMP"
else
  echo "FAIL" > "$SANITY_STATUS_TMP"
fi

./venv/bin/python analyze_live_issue_evidence.py \
  --date 2026-03-16 \
  --output "$ISSUE_JSON" >/dev/null 2>&1 || true

STATE_JSON="$STATE_JSON" ISSUE_JSON="$ISSUE_JSON" SANITY_LOG="$SANITY_LOG" SANITY_STATUS_TMP="$SANITY_STATUS_TMP" \
./venv/bin/python - <<'PY' >> "$NOTE_PATH"
import json
import os
from pathlib import Path

state_path = Path(os.environ["STATE_JSON"])
issue_path = Path(os.environ["ISSUE_JSON"])
sanity_log = Path(os.environ["SANITY_LOG"])
sanity_status = Path(os.environ["SANITY_STATUS_TMP"]).read_text(encoding="utf-8").strip()

print(f"- sanity_status: {sanity_status}")
print(f"- sanity_log: {sanity_log}")

if state_path.exists():
    try:
        state = json.load(state_path.open())
        market = ((state.get("panel_meta") or {}).get("market") or {})
        shadow = ((state.get("panel_meta") or {}).get("shadow") or {})
        print(
            "- state_summary: "
            f"rows_total={market.get('rows_total')}, "
            f"live_underlying_fresh_rows={market.get('live_underlying_fresh_rows')}, "
            f"live_contract_fresh_rows={market.get('live_contract_fresh_rows')}, "
            f"quote_max_age_sec={market.get('quote_max_age_sec')}, "
            f"signal_max_age_sec={market.get('signal_max_age_sec')}, "
            f"shadow_sample_age_sec={shadow.get('sample_age_sec')}"
        )
    except Exception as exc:
        print(f"- state_summary: parse_failed:{type(exc).__name__}:{exc}")

if issue_path.exists():
    try:
        issue = json.load(issue_path.open())
        print(
            "- issue_summary: "
            f"bias_candidates={len(issue.get('bias_stuck_candidates') or [])}, "
            f"fresh_refresh_stale_anchor_candidates={len(issue.get('fresh_refresh_stale_anchor_candidates') or [])}, "
            f"top_block={((issue.get('global_top_entry_block_reasons') or [{}])[0]).get('key')}, "
            f"top_gate={((issue.get('global_top_auto_gate_reasons') or [{}])[0]).get('key')}"
        )
        print(f"- issue_json: {issue_path}")
    except Exception as exc:
        print(f"- issue_summary: parse_failed:{type(exc).__name__}:{exc}")

print("- completed_at:", __import__("datetime").datetime.now().astimezone().isoformat())
PY
