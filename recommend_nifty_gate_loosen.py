#!/usr/bin/env python3
"""
Generate a NIFTY-specific gate-loosen recommendation when allowed_rows hit zero.

Outputs:
- logs/nifty_gate_loosen_recommendation_<ts>.json
- logs/nifty_gate_loosen_recommendation_<ts>.md
- logs/nifty_gate_loosen_recommendation_latest.json
"""

from __future__ import annotations

import glob
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
CFG_PATH = ROOT / "data" / "live_gateway_config.json"


def now_iso() -> str:
    return datetime.now().isoformat()


def _latest_summary_file() -> Path:
    cands = sorted(glob.glob(str(LOGS_DIR / "live_market_dump_summary_*_latest.json")))
    if not cands:
        cands = sorted(glob.glob(str(LOGS_DIR / "live_market_dump_summary_*.json")))
    if not cands:
        raise FileNotFoundError("No live_market_dump_summary file found in logs/")
    return Path(cands[-1])


def _extract_reason_counts(summary_dt: str) -> Dict[str, int]:
    day = str(summary_dt or "")[:10].replace("-", "")
    patt = str(LOGS_DIR / f"live_panel_error_capture_{day}_*.json")
    files = sorted(glob.glob(patt))
    # Include latest alias once if it belongs to the same date stamp.
    latest_alias = LOGS_DIR / "live_panel_error_capture_latest.json"
    if latest_alias.exists() and str(latest_alias) not in files:
        files.append(str(latest_alias))

    probe_tokens = [
        "side_conflict_delta_lt_4.0",
        "allowed_sync_lost:live_sync_contract_ticks<4",
        "late_session_lt_30m_left",
        "window_too_short",
        "signal_window_expired",
    ]
    counts: Counter[str] = Counter()
    for fp in files:
        text = Path(fp).read_text(encoding="utf-8", errors="ignore")
        for token in probe_tokens:
            c = int(text.count(token))
            if c > 0:
                counts[token] += c
    return dict(counts)


def build_recommendation() -> Dict[str, Any]:
    summary_path = _latest_summary_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))

    full = dict(summary.get("full_session", {}) or {})
    symbol_stats = dict(full.get("symbol_stats", {}) or {})
    nifty_stats = dict(symbol_stats.get("NIFTY", {}) or {})
    allowed_rows = int(full.get("allowed_rows", 0) or 0)
    total_rows = int(full.get("rows", 0) or 0)
    generated_at = str(summary.get("generated_at", "") or "")

    reason_counts = _extract_reason_counts(generated_at)
    side_conflict_hits = int(reason_counts.get("side_conflict_delta_lt_4.0", 0))
    sync_lost_hits = int(reason_counts.get("allowed_sync_lost:live_sync_contract_ticks<4", 0))

    current = {
        "side_conflict_min_delta_pct": float(cfg.get("side_conflict_min_delta_pct", 4.0) or 4.0),
        "side_conflict_ws_min_delta_pct": float(cfg.get("side_conflict_ws_min_delta_pct", 2.0) or 2.0),
        "side_conflict_requires_opposite_allowed": bool(cfg.get("side_conflict_requires_opposite_allowed", True)),
        "live_sync_min_contract_ticks": int(cfg.get("live_sync_min_contract_ticks", 4) or 4),
        "live_sync_window_sec": int(cfg.get("live_sync_window_sec", 25) or 25),
        "live_sync_min_contract_move_pct": float(cfg.get("live_sync_min_contract_move_pct", 0.1) or 0.1),
    }

    # Recommendation is intentionally scoped to NIFTY only.
    recommend = {
        "symbol_overrides": {
            "NIFTY": {
                "side_conflict_ws_min_delta_pct": max(1.0, min(1.5, current["side_conflict_ws_min_delta_pct"] - 0.8)),
                "side_conflict_requires_opposite_allowed": False,
                "live_sync_min_contract_ticks": max(2, current["live_sync_min_contract_ticks"] - 2),
                "live_sync_window_sec": min(45, current["live_sync_window_sec"] + 10),
                "live_sync_min_contract_move_pct": max(0.05, current["live_sync_min_contract_move_pct"] - 0.03),
            }
        },
        "keep_hard_risk_gates_unchanged": [
            "min_gain thresholds",
            "rr_ratio thresholds",
            "max_stop_pct",
            "daily risk kill switch",
        ],
    }

    confidence = "MEDIUM"
    if allowed_rows == 0 and side_conflict_hits >= 8:
        confidence = "HIGH"
    elif allowed_rows == 0:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    verdict = {
        "trigger_met": bool(allowed_rows == 0 and total_rows > 0),
        "confidence": confidence,
        "why": {
            "allowed_rows": allowed_rows,
            "rows_total": total_rows,
            "nifty_allowed_pct": float(nifty_stats.get("allowed_pct", 0.0) or 0.0),
            "reason_hits": reason_counts,
            "dominant_blockers": [
                "side_conflict_delta_lt_4.0" if side_conflict_hits > 0 else "",
                "allowed_sync_lost:live_sync_contract_ticks<4" if sync_lost_hits > 0 else "",
            ],
        },
    }

    return {
        "generated_at": now_iso(),
        "source_summary": str(summary_path),
        "source_config": str(CFG_PATH),
        "verdict": verdict,
        "current_config_snapshot": current,
        "recommendation": recommend,
        "implementation_note": (
            "Current gateway config is mostly global. Apply these values under a new "
            "`symbol_gate_overrides.NIFTY` map and read overrides in side-conflict + live-sync gates."
        ),
        "rollback_guard": {
            "window": "first 30 min after market open for 2 sessions",
            "revert_if": [
                "NIFTY allowed rows stay 0",
                "NIFTY allowed rows jump but realized quality drops (high stop-hit rate)",
            ],
        },
    }


def write_outputs(payload: Dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOGS_DIR / f"nifty_gate_loosen_recommendation_{ts}.json"
    out_md = LOGS_DIR / f"nifty_gate_loosen_recommendation_{ts}.md"
    out_latest = LOGS_DIR / "nifty_gate_loosen_recommendation_latest.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_latest.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    v = payload.get("verdict", {}) or {}
    c = payload.get("current_config_snapshot", {}) or {}
    r = (((payload.get("recommendation", {}) or {}).get("symbol_overrides", {}) or {}).get("NIFTY", {}) or {})
    md_lines: List[str] = [
        "# NIFTY Gate-Loosen Recommendation",
        "",
        f"- generated_at: {payload.get('generated_at')}",
        f"- trigger_met: {bool(v.get('trigger_met', False))}",
        f"- confidence: {v.get('confidence', 'LOW')}",
        f"- source_summary: {payload.get('source_summary')}",
        "",
        "## Current vs Recommended (NIFTY-only)",
        "",
        f"- side_conflict_ws_min_delta_pct: {c.get('side_conflict_ws_min_delta_pct')} -> {r.get('side_conflict_ws_min_delta_pct')}",
        f"- side_conflict_requires_opposite_allowed: {c.get('side_conflict_requires_opposite_allowed')} -> {r.get('side_conflict_requires_opposite_allowed')}",
        f"- live_sync_min_contract_ticks: {c.get('live_sync_min_contract_ticks')} -> {r.get('live_sync_min_contract_ticks')}",
        f"- live_sync_window_sec: {c.get('live_sync_window_sec')} -> {r.get('live_sync_window_sec')}",
        f"- live_sync_min_contract_move_pct: {c.get('live_sync_min_contract_move_pct')} -> {r.get('live_sync_min_contract_move_pct')}",
        "",
        "## Evidence",
        "",
        f"- reason_hits: {json.dumps((v.get('why', {}) or {}).get('reason_hits', {}), ensure_ascii=True)}",
        f"- NIFTY allowed_pct: {(v.get('why', {}) or {}).get('nifty_allowed_pct', 0.0)}",
        "",
    ]
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"NIFTY_GATE_RECO_JSON={out_json}")
    print(f"NIFTY_GATE_RECO_MD={out_md}")
    print(f"NIFTY_GATE_RECO_LATEST={out_latest}")


def main() -> None:
    payload = build_recommendation()
    write_outputs(payload)


if __name__ == "__main__":
    main()
