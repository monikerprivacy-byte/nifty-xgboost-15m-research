#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


def _safe_float(raw: Any) -> float | None:
    try:
        if raw is None:
            return None
        return float(raw)
    except Exception:
        return None


def _safe_int(raw: Any) -> int:
    try:
        return int(raw)
    except Exception:
        return 0


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _selection_guard_tags(row: Dict[str, Any]) -> List[str]:
    text = str(row.get("selection_status") or row.get("switch_reason") or "")
    tags = []
    for token, label in [
        ("allowed_sync_lost", "sync_guard"),
        ("index_contract_drift", "drift_guard"),
        ("low_liquidity", "liquidity_guard"),
        ("GUARD_REANCHOR", "guard_reanchor"),
        ("SAME_CONTRACT_REANCHOR", "same_contract_reanchor"),
        ("SAME_CONTRACT_REFRESH", "same_contract_refresh"),
    ]:
        if token in text:
            tags.append(label)
    return tags


def _row_summary(symbol: str, row: Dict[str, Any]) -> Dict[str, Any]:
    ce_sel = _safe_float(row.get("ce_selection_confidence"))
    pe_sel = _safe_float(row.get("pe_selection_confidence"))
    ce_conf = _safe_float(row.get("ce_confidence"))
    pe_conf = _safe_float(row.get("pe_confidence"))
    selected_side = str(row.get("selected_side") or row.get("bias") or "").strip().upper()
    dominant_side = ""
    if ce_sel is not None or pe_sel is not None:
        dominant_side = "CE" if (ce_sel or -1.0) >= (pe_sel or -1.0) else "PE"
    elif ce_conf is not None or pe_conf is not None:
        dominant_side = "CE" if (ce_conf or -1.0) >= (pe_conf or -1.0) else "PE"

    underlying_age_sec = _safe_float(row.get("underlying_age_sec"))
    if underlying_age_sec is None:
        underlying_age_sec = _safe_float(row.get("quote_last_age_sec"))
    contract_age_sec = _safe_float(row.get("contract_age_sec"))
    if contract_age_sec is None:
        contract_age_sec = _safe_float(row.get("contract_tick_flow_age_sec"))
    return {
        "symbol": symbol,
        "selected_side": selected_side,
        "dominant_side": dominant_side,
        "selection_status": str(row.get("selection_status") or row.get("switch_reason") or ""),
        "selection_anchor_reset_reason": str(row.get("selection_anchor_reset_reason") or ""),
        "same_contract_refresh_count": _safe_int(row.get("same_contract_refresh_count")),
        "signal_age_sec": _safe_float(row.get("signal_age_sec")),
        "signal_anchor_age_sec": _safe_float(row.get("signal_anchor_age_sec", row.get("signal_origin_age_sec"))),
        "underlying_updated_at": row.get("underlying_updated_at"),
        "contract_updated_at": row.get("contract_updated_at"),
        "underlying_source": str(row.get("underlying_source") or ""),
        "contract_source": str(row.get("contract_source") or ""),
        "ce_live_quote_age_sec": _safe_float(row.get("ce_live_quote_age_sec")),
        "pe_live_quote_age_sec": _safe_float(row.get("pe_live_quote_age_sec")),
        "underlying_age_sec": underlying_age_sec,
        "contract_age_sec": contract_age_sec,
        "entry_block_reason": str(row.get("entry_block_reason") or ""),
        "trade": str(row.get("trade") or ""),
        "confidence": _safe_float(row.get("confidence")),
        "ce_allowed": bool(row.get("ce_allowed", False)),
        "pe_allowed": bool(row.get("pe_allowed", False)),
        "selected_vs_dominant_conflict": bool(dominant_side and selected_side and dominant_side != selected_side),
        "guard_tags": _selection_guard_tags(row),
    }


def build_report(state_path: Path, health_path: Path, select_path: Path) -> Dict[str, Any]:
    state = _load_json(state_path)
    health = _load_json(health_path)
    select = _load_json(select_path)
    market = state.get("market") or {}
    rows = [_row_summary(symbol, row) for symbol, row in sorted(market.items()) if isinstance(row, dict)]

    fresh_underlying_rows = sum(
        1 for row in rows if row.get("underlying_updated_at") and (_safe_float(row.get("underlying_age_sec")) or 0.0) <= 12.0
    )
    stale_contract_symbols = sorted(
        [row for row in rows if max(_safe_float(row.get("ce_live_quote_age_sec")) or 0.0, _safe_float(row.get("pe_live_quote_age_sec")) or 0.0) > 20.0],
        key=lambda row: -max(_safe_float(row.get("ce_live_quote_age_sec")) or 0.0, _safe_float(row.get("pe_live_quote_age_sec")) or 0.0),
    )
    selection_conflicts = [row for row in rows if row.get("selected_vs_dominant_conflict")]
    guard_counter: Counter[str] = Counter()
    for row in rows:
        for tag in row.get("guard_tags") or []:
            guard_counter[tag] += 1

    ws_summary: Dict[str, Any] = {}
    for name in ("dhan_ws", "upstox_ws"):
        ws = health.get(name) or {}
        latest = ws.get("latest_prices") or {}
        ages = sorted(
            [
                {
                    "instrument": instrument,
                    "age_sec": _safe_float(item.get("age_sec")),
                    "source": item.get("source"),
                }
                for instrument, item in latest.items()
                if isinstance(item, dict) and _safe_float(item.get("age_sec")) is not None
            ],
            key=lambda item: -(item.get("age_sec") or 0.0),
        )
        ws_summary[name] = {
            "connected": bool(ws.get("connected", False)),
            "last_message_at": ws.get("last_message_at"),
            "message_count": ws.get("message_count"),
            "quote_update_count": ws.get("quote_update_count"),
            "top_stale_quotes": ages[:12],
        }

    return {
        "state_path": str(state_path),
        "health_path": str(health_path),
        "select_path": str(select_path),
        "state_ts": state.get("ts"),
        "health_checked_at": health.get("checked_at"),
        "issue_counts_from_select": dict(select.get("issue_counts") or {}),
        "summary": {
            "rows_total": len(rows),
            "fresh_underlying_rows_lte_12s": fresh_underlying_rows,
            "same_contract_refresh_rows": sum(1 for row in rows if "same_contract_refresh" in set(row.get("guard_tags") or [])),
            "same_contract_reanchor_rows": sum(1 for row in rows if "same_contract_reanchor" in set(row.get("guard_tags") or [])),
            "guard_reanchor_rows": sum(1 for row in rows if "guard_reanchor" in set(row.get("guard_tags") or [])),
            "selected_vs_dominant_conflict_rows": len(selection_conflicts),
            "sync_guard_rows": int(guard_counter.get("sync_guard", 0)),
            "drift_guard_rows": int(guard_counter.get("drift_guard", 0)),
            "liquidity_guard_rows": int(guard_counter.get("liquidity_guard", 0)),
        },
        "guard_tag_counts": dict(guard_counter),
        "selected_vs_dominant_conflicts": selection_conflicts,
        "top_stale_contract_side_rows": stale_contract_symbols[:10],
        "rows": rows,
        "websocket_summary": ws_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize a live runtime state/health/select capture for deep scan comparison.")
    parser.add_argument("--state", required=True, help="Path to captured /api/state compact JSON")
    parser.add_argument("--health", required=True, help="Path to captured /api/health JSON")
    parser.add_argument("--select", required=True, help="Path to analyze_select_state_evidence output JSON")
    parser.add_argument("--output", default="", help="Optional output JSON path")
    args = parser.parse_args()

    report = build_report(
        Path(str(args.state)).expanduser().resolve(),
        Path(str(args.health)).expanduser().resolve(),
        Path(str(args.select)).expanduser().resolve(),
    )
    rendered = json.dumps(report, indent=2)
    if args.output:
        out = Path(str(args.output)).expanduser().resolve()
        out.write_text(rendered + "\n", encoding="utf-8")
        print(out)
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
