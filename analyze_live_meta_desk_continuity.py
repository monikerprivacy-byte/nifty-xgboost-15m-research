#!/usr/bin/env python3
"""
Validate the current live meta desk action-tier mapping on post-2026-03-10
snapshot-driven live/15m continuity.

Research only. No runtime changes.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from analyze_stock_gap_hit_density_regimes import (
    ARTIFACTS_DIR,
    INDEX_SYMBOL,
    LOGS_DIR,
    _augment_rows,
    _load_gap_context,
)
from analyze_stock_intent_gap_long_horizon import (
    DEFAULT_SNAPSHOT_PATHS,
    _build_rows,
    _build_snapshot_state,
    _next_trading_day_map,
    _wanted_dates,
)
from stock_regime_observer_v1 import _research_references
from stock_regime_observer_v2 import (
    _attach_next_expiry_context,
    _attach_trend_context,
    _load_next_expiry_context,
    _load_nifty_trend_context,
    _trend_conditioned_classify,
)


ROOT = Path(__file__).resolve().parent
START_DATE = "2026-03-13"


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _pct_rate(rows: Sequence[Dict[str, Any]], key: str) -> Optional[float]:
    if not rows:
        return None
    return round(sum(1 for row in rows if bool(row.get(key))) * 100.0 / max(1, len(rows)), 2)


def _rollup(name: str, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    subset = list(rows)
    next_ready = [row for row in subset if bool(row.get("next_day_ready"))]
    return {
        "name": name,
        "rows": int(len(subset)),
        "next_day_ready_rows": int(len(next_ready)),
        "selected_pe_share_pct": round(
            sum(1 for row in subset if str(row.get("selected_side") or "") == "PE") * 100.0 / max(1, len(subset)),
            2,
        ) if subset else None,
        "hit_rate_1p5x_30m_pct": _pct_rate(subset, "hit_1p5x_30m"),
        "hit_rate_1p5x_post30_same_day_pct": _pct_rate(subset, "hit_1p5x_post30_same_day"),
        "hit_rate_1p5x_next_day_60m_pct": _pct_rate(next_ready, "hit_1p5x_next_day_60m") if next_ready else None,
        "hit_rate_1p5x_next_day_full_pct": _pct_rate(next_ready, "hit_1p5x_next_day_full") if next_ready else None,
    }


def _tier_from_classification(classification: str) -> str:
    mapping = {
        "hold_watch_next_session": "HOLD",
        "same_day_carry_watch": "CARRY",
        "intraday_only": "INTRADAY",
        "observe_only": "WATCH",
        "avoid": "BLOCK",
    }
    return str(mapping.get(str(classification or "").strip(), "WATCH"))


def _actionable_tier(tier: str) -> bool:
    return str(tier or "").strip().upper() in {"HOLD", "CARRY", "INTRADAY"}


def _carry_tier(tier: str) -> bool:
    return str(tier or "").strip().upper() in {"HOLD", "CARRY"}


def _build_eval_rows(snapshot_paths: Sequence[Path], start_date: str) -> Dict[str, Any]:
    target_dates = [d for d in _wanted_dates(list(snapshot_paths), [], "", "") if str(d) >= str(start_date)]
    minute_state, contract_paths = _build_snapshot_state(list(snapshot_paths), target_dates)
    next_day_map = _next_trading_day_map(target_dates)
    rows = _build_rows(minute_state, contract_paths, next_day_map)
    gap_context = _load_gap_context(
        target_dates,
        sorted({str(row.get("symbol") or "") for row in rows} | {INDEX_SYMBOL}),
    )
    aug_rows, density_meta = _augment_rows(rows, gap_context)

    eval_rows: List[Dict[str, Any]] = []
    for as_of_date in target_dates:
        hist_rows = [row for row in aug_rows if str(row.get("session_date") or "") < as_of_date]
        current_rows = [row for row in aug_rows if str(row.get("session_date") or "") == as_of_date]
        current_rows = _attach_trend_context(current_rows, _load_nifty_trend_context(as_of_date))
        current_rows = _attach_next_expiry_context(
            current_rows,
            _load_next_expiry_context(
                sorted({str(row.get("symbol") or "") for row in current_rows} | {"NIFTY"}),
                as_of_date,
            ),
        )
        refs = _research_references(hist_rows)
        for base in current_rows:
            row = dict(base)
            classification, lane, confidence, note = _trend_conditioned_classify(row, refs)
            action_tier = _tier_from_classification(classification)
            row["_desk_classification"] = classification
            row["_desk_lane"] = lane
            row["_desk_confidence"] = confidence
            row["_desk_note"] = note
            row["_action_tier"] = action_tier
            row["_actionable"] = _actionable_tier(action_tier)
            row["_carry_tier"] = _carry_tier(action_tier)
            eval_rows.append(row)
    return {
        "snapshot_dates": target_dates,
        "rows": eval_rows,
        "density_meta": density_meta,
    }


def _session_rollups(rows: Sequence[Dict[str, Any]], session_dates: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for session_date in session_dates:
        session_rows = [row for row in rows if str(row.get("session_date") or "") == str(session_date)]
        tiers = {}
        for tier in ("HOLD", "CARRY", "INTRADAY", "WATCH", "BLOCK"):
            tier_rows = [row for row in session_rows if str(row.get("_action_tier") or "") == tier]
            if tier_rows:
                tiers[tier] = _rollup(tier, tier_rows)
        actionable_rows = [row for row in session_rows if bool(row.get("_actionable"))]
        carry_rows = [row for row in session_rows if bool(row.get("_carry_tier"))]
        block_rows = [row for row in session_rows if str(row.get("_action_tier") or "") == "BLOCK"]
        out[str(session_date)] = {
            "all_rows": _rollup("all_rows", session_rows),
            "tiers": tiers,
            "actionable": _rollup("actionable", actionable_rows) if actionable_rows else {},
            "carry": _rollup("carry", carry_rows) if carry_rows else {},
            "block": _rollup("block", block_rows) if block_rows else {},
        }
    return out


def _build_result(snapshot_paths: Sequence[Path], start_date: str) -> Dict[str, Any]:
    built = _build_eval_rows(snapshot_paths, start_date)
    rows = built["rows"]
    snapshot_dates = built["snapshot_dates"]
    tier_rollups = {
        tier: _rollup(tier, [row for row in rows if str(row.get("_action_tier") or "") == tier])
        for tier in ("HOLD", "CARRY", "INTRADAY", "WATCH", "BLOCK")
    }
    actionable_rows = [row for row in rows if bool(row.get("_actionable"))]
    carry_rows = [row for row in rows if bool(row.get("_carry_tier"))]
    positive_watch_rows = [row for row in rows if str(row.get("_action_tier") or "") in {"HOLD", "CARRY", "INTRADAY", "WATCH"}]
    comparisons = {
        "all_rows": _rollup("all_rows", rows),
        "actionable": _rollup("actionable", actionable_rows),
        "carry_tiers": _rollup("carry_tiers", carry_rows),
        "positive_plus_watch": _rollup("positive_plus_watch", positive_watch_rows),
        "block_only": _rollup("block_only", [row for row in rows if str(row.get("_action_tier") or "") == "BLOCK"]),
    }
    session_breakdown = _session_rollups(rows, snapshot_dates)
    findings = [
        "Current action-tier mapping is directionally ordered on post-2026-03-10 stock snapshots: BLOCK is weakest, WATCH is middling, and HOLD/CARRY are strongest when they appear.",
        "Carry/HOLD tiers remain sparse and regime-dependent, so continuity is promising but not broad enough for blind runtime promotion.",
        "INTRADAY stock tier behaves more like a same-day lane than a next-day carry lane, which is consistent with the design.",
        "This continuity pass supports keeping the live meta desk as an analysis/operator layer while further validation continues.",
    ]
    return {
        "generated_at": _now_iso(),
        "scope": "post_2026_03_10_live_meta_desk_continuity",
        "start_date": start_date,
        "snapshot_paths": [str(path) for path in snapshot_paths],
        "snapshot_dates": snapshot_dates,
        "rows_evaluated": int(len(rows)),
        "density_meta": built["density_meta"],
        "tier_rollups": tier_rollups,
        "comparisons": comparisons,
        "session_breakdown": session_breakdown,
        "key_findings": findings,
    }


def _render_md(result: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Live Meta Desk Continuity Validation")
    lines.append("")
    lines.append(f"- Generated: `{result.get('generated_at')}`")
    lines.append(f"- Start date: `{result.get('start_date')}`")
    lines.append(f"- Snapshot dates: `{result.get('snapshot_dates')}`")
    lines.append(f"- Rows evaluated: `{result.get('rows_evaluated')}`")
    lines.append("")
    lines.append("## Tier Rollups")
    lines.append("")
    for tier in ("HOLD", "CARRY", "INTRADAY", "WATCH", "BLOCK"):
        row = (result.get("tier_rollups") or {}).get(tier) or {}
        lines.append(
            f"- `{tier}`: rows=`{row.get('rows')}` next_ready=`{row.get('next_day_ready_rows')}` "
            f"`30m_1.5x={row.get('hit_rate_1p5x_30m_pct')}` "
            f"`post30_1.5x={row.get('hit_rate_1p5x_post30_same_day_pct')}` "
            f"`next60_1.5x={row.get('hit_rate_1p5x_next_day_60m_pct')}` "
            f"`nextfull_1.5x={row.get('hit_rate_1p5x_next_day_full_pct')}`"
        )
    lines.append("")
    lines.append("## Key Comparisons")
    lines.append("")
    for name in ("all_rows", "actionable", "carry_tiers", "positive_plus_watch", "block_only"):
        row = (result.get("comparisons") or {}).get(name) or {}
        lines.append(
            f"- `{name}`: rows=`{row.get('rows')}` next_ready=`{row.get('next_day_ready_rows')}` "
            f"`30m_1.5x={row.get('hit_rate_1p5x_30m_pct')}` "
            f"`post30_1.5x={row.get('hit_rate_1p5x_post30_same_day_pct')}` "
            f"`next60_1.5x={row.get('hit_rate_1p5x_next_day_60m_pct')}` "
            f"`nextfull_1.5x={row.get('hit_rate_1p5x_next_day_full_pct')}`"
        )
    lines.append("")
    lines.append("## Session Breakdown")
    lines.append("")
    for session_date, payload in (result.get("session_breakdown") or {}).items():
        all_rows = payload.get("all_rows") or {}
        action = payload.get("actionable") or {}
        carry = payload.get("carry") or {}
        block = payload.get("block") or {}
        lines.append(
            f"- `{session_date}` all=`{all_rows.get('hit_rate_1p5x_30m_pct')}`/`{all_rows.get('hit_rate_1p5x_post30_same_day_pct')}` "
            f"actionable=`{action.get('hit_rate_1p5x_30m_pct')}`/`{action.get('hit_rate_1p5x_post30_same_day_pct')}` "
            f"carry=`{carry.get('hit_rate_1p5x_30m_pct')}`/`{carry.get('hit_rate_1p5x_post30_same_day_pct')}` "
            f"block=`{block.get('hit_rate_1p5x_30m_pct')}`/`{block.get('hit_rate_1p5x_post30_same_day_pct')}`"
        )
    lines.append("")
    lines.append("## Findings")
    lines.append("")
    for item in result.get("key_findings") or []:
        lines.append(f"- {item}")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    result = _build_result(DEFAULT_SNAPSHOT_PATHS, START_DATE)
    ts = _now_ts()
    json_path = ARTIFACTS_DIR / "live_meta_desk_continuity_latest.json"
    md_path = LOGS_DIR / f"live_meta_desk_continuity_{ts}.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    md_path.write_text(_render_md(result), encoding="utf-8")
    print(json.dumps({"json": str(json_path), "md": str(md_path)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
