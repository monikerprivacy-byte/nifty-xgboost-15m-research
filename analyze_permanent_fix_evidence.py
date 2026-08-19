#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent
IST = ZoneInfo("Asia/Kolkata")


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


def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return _load_json(path)


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _winner_rows_by_symbol_timestamp(path: Path, target_date: str) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in _iter_jsonl(path):
        ts_iso = str(row.get("ts_iso") or "").strip()
        if not ts_iso.startswith(f"{target_date}T"):
            continue
        symbol = str(row.get("symbol") or "").strip().upper()
        side = str(row.get("side") or "").strip().upper()
        if not symbol or side not in {"CE", "PE"}:
            continue
        grouped[(symbol, ts_iso)].append(row)

    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for (symbol, ts_iso), rows in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1])):
        best = max(rows, key=lambda row: (_safe_float(row.get("confidence_pct")) or -1.0))
        out[symbol].append(
            {
                "ts_iso": ts_iso,
                "winner_side": str(best.get("side") or "").strip().upper(),
                "winner_confidence_pct": _safe_float(best.get("confidence_pct")),
                "signal_selected_at": str(best.get("signal_selected_at") or ""),
            }
        )
    return out


def _build_transition_summary(path: Path, target_date: str) -> Dict[str, Any]:
    per_symbol_rows = _winner_rows_by_symbol_timestamp(path, target_date)
    summaries: List[Dict[str, Any]] = []
    clash_candidates: List[Dict[str, Any]] = []
    for symbol in sorted(per_symbol_rows):
        rows = per_symbol_rows[symbol]
        winner_counter: Counter[str] = Counter()
        selected_at_unique = set()
        transitions = 0
        prev_side = ""
        for row in rows:
            side = str(row.get("winner_side") or "")
            if side:
                winner_counter[side] += 1
            selected_at = str(row.get("signal_selected_at") or "")
            if selected_at:
                selected_at_unique.add(selected_at)
            if prev_side and side and side != prev_side:
                transitions += 1
            if side:
                prev_side = side
        dominant_side, dominant_count = ("", 0)
        if winner_counter:
            dominant_side, dominant_count = winner_counter.most_common(1)[0]
        dominant_share = round((float(dominant_count) / float(max(1, len(rows)))) * 100.0, 2)
        summary = {
            "symbol": symbol,
            "pair_snapshots": len(rows),
            "winner_transitions": transitions,
            "unique_winner_sides": sorted(winner_counter.keys()),
            "selected_at_unique_count": len(selected_at_unique),
            "first_winner_side": rows[0].get("winner_side") if rows else "",
            "last_winner_side": rows[-1].get("winner_side") if rows else "",
            "dominant_winner_side": dominant_side,
            "dominant_winner_share_pct": dominant_share,
        }
        summaries.append(summary)
        if transitions >= 3 and len(selected_at_unique) <= 1:
            clash_candidates.append(summary)
    return {
        "snapshot_path": str(path),
        "date": target_date,
        "per_symbol": summaries,
        "winner_shift_anchor_static_candidates": clash_candidates,
    }


def _state_focus_rows(path: Path, focus_symbols: List[str]) -> List[Dict[str, Any]]:
    state = _load_json_if_exists(path)
    market = state.get("market") or {}
    rows: List[Dict[str, Any]] = []
    for symbol in focus_symbols:
        row = market.get(symbol) or {}
        rows.append(
            {
                "symbol": symbol,
                "bias": row.get("bias"),
                "switch_reason": row.get("switch_reason"),
                "same_contract_refresh_count": _safe_int(row.get("same_contract_refresh_count")),
                "signal_age_sec": _safe_float(row.get("signal_age_sec")),
                "signal_origin_age_sec": _safe_float(row.get("signal_origin_age_sec")),
                "selected_side": row.get("selected_side"),
                "selection_status": row.get("selection_status"),
                "entry_block_reason": row.get("entry_block_reason"),
                "contract_source": row.get("contract_source"),
                "ce_allowed": row.get("ce_allowed"),
                "pe_allowed": row.get("pe_allowed"),
                "ce_confidence": _safe_float(row.get("ce_confidence")),
                "pe_confidence": _safe_float(row.get("pe_confidence")),
            }
        )
    return rows


def build_report(target_date: str) -> Dict[str, Any]:
    logs_dir = ROOT / "logs"
    data_dir = ROOT / "data"
    state_probe = logs_dir / "state_probe_20260316_current.json"
    live_issue = _load_json_if_exists(logs_dir / "live_issue_evidence_20260316.json")
    select_issue = _load_json_if_exists(logs_dir / "select_issue_evidence_20260316.json")
    shadow_issue = _load_json_if_exists(logs_dir / "shadow_stuck_evidence_20260316.json")
    surface_issue = _load_json_if_exists(logs_dir / "surface_integrity_evidence_20260316.json")
    multiplier_issue = _load_json_if_exists(logs_dir / "nifty_multiplier_ride_20260316.json")
    transitions = _build_transition_summary(data_dir / "live_intraday_snapshots.jsonl", target_date)
    focus_symbols = ["NIFTY", "BANKNIFTY", "RELIANCE", "AXISBANK", "BHARTIARTL", "ICICIBANK"]

    snapshot_missing = (
        ((surface_issue.get("live_snapshot_export") or {}).get("critical_field_missing") or {}).get("selected_side") or {}
    )
    dump_missing = (
        ((surface_issue.get("live_dump_export") or {}).get("critical_field_missing") or {}).get("selected_side") or {}
    )
    top_level_null_fields = ((surface_issue.get("live_health_surface") or {}).get("top_level_null_fields") or [])

    actual_trade_summary = ((multiplier_issue.get("actual_trades") or {}).get("summary") or {})

    issue_rollup = {
        "bias_stuck_symbol_count": len(live_issue.get("bias_stuck_candidates") or []),
        "fresh_refresh_stale_anchor_symbol_count": len(live_issue.get("fresh_refresh_stale_anchor_candidates") or []),
        "select_issue_counts": dict(select_issue.get("issue_counts") or {}),
        "shadow_frozen_slot_count": len(shadow_issue.get("frozen_candidates") or []),
        "snapshot_selected_side_missing_pct": snapshot_missing.get("missing_pct"),
        "dump_selected_side_missing_pct": dump_missing.get("missing_pct"),
        "live_health_top_level_null_field_count": len(top_level_null_fields),
        "winner_shift_anchor_static_symbol_count": len(transitions.get("winner_shift_anchor_static_candidates") or []),
        "nifty_actual_trade_count": actual_trade_summary.get("count"),
        "nifty_actual_trade_1p5x_hits": actual_trade_summary.get("hit_1p5x"),
        "nifty_actual_trade_2p0x_hits": actual_trade_summary.get("hit_2p0x"),
        "nifty_actual_trade_survive_stop_to_1p5x": actual_trade_summary.get("survives_assumed_stop_to_1p5x"),
    }

    evidence_families = [
        {
            "issue_family": "same_contract_anchor_stickiness",
            "conclusion": "High-confidence root cause. Selection cache preserves original anchor across same-contract refreshes for long periods.",
            "evidence": {
                "fresh_refresh_stale_anchor_symbol_count": issue_rollup["fresh_refresh_stale_anchor_symbol_count"],
                "same_contract_refresh_high": (select_issue.get("issue_counts") or {}).get("same_contract_refresh_high"),
                "current_focus_rows": _state_focus_rows(state_probe, focus_symbols),
            },
            "code_refs": [
                {"file": "live_gateway.py", "line": 11892},
                {"file": "live_gateway.py", "line": 11924},
                {"file": "live_gateway.py", "line": 11963},
                {"file": "live_gateway.py", "line": 11968},
            ],
        },
        {
            "issue_family": "winner_shift_but_anchor_static",
            "conclusion": "Market-side winner can flip multiple times while selected anchor stays effectively frozen.",
            "evidence": {
                "winner_shift_anchor_static_candidates": transitions.get("winner_shift_anchor_static_candidates") or [],
            },
            "code_refs": [
                {"file": "live_gateway.py", "line": 11924},
                {"file": "live_gateway.py", "line": 11973},
            ],
        },
        {
            "issue_family": "guard_appends_without_anchor_invalidation",
            "conclusion": "Sync-loss, drift, and liquidity guards attach to the same anchor instead of forcing re-selection.",
            "evidence": {
                "select_rows_with_guard_suffixes": [
                    row
                    for row in _state_focus_rows(state_probe, focus_symbols)
                    if any(token in str(row.get("switch_reason") or "") for token in ("allowed_sync_lost", "index_contract_drift", "low_liquidity"))
                ],
            },
            "code_refs": [
                {"file": "live_gateway.py", "line": 13919},
                {"file": "live_gateway.py", "line": 13957},
                {"file": "live_gateway.py", "line": 8200},
                {"file": "live_gateway.py", "line": 8747},
            ],
        },
        {
            "issue_family": "surface_truth_gap",
            "conclusion": "Exported evidence surfaces are thinner than runtime state, which weakens diagnosis and masks bias-stuck truth.",
            "evidence": {
                "snapshot_selected_side_missing_pct": issue_rollup["snapshot_selected_side_missing_pct"],
                "dump_selected_side_missing_pct": issue_rollup["dump_selected_side_missing_pct"],
                "live_health_top_level_null_fields": top_level_null_fields,
            },
            "code_refs": [
                {"file": "live_gateway.py", "line": 4949},
                {"file": "live_gateway.py", "line": 4969},
                {"file": "live_gateway.py", "line": 5049},
                {"file": "live_gateway.py", "line": 5069},
            ],
        },
        {
            "issue_family": "shadow_freeze_blind_spot",
            "conclusion": "Shadow lane can freeze even while live panel continues, so panel comparison is not trustworthy without shadow freshness evidence.",
            "evidence": {
                "shadow_frozen_slot_count": issue_rollup["shadow_frozen_slot_count"],
                "frozen_candidates": shadow_issue.get("frozen_candidates") or [],
            },
            "code_refs": [
                {"file": "shadow_execution_intraday_index_15m.py", "line": 202},
            ],
        },
    ]

    return {
        "generated_at": datetime.now(tz=IST).isoformat(),
        "date": target_date,
        "sources": {
            "state_probe": str(state_probe),
            "live_issue_report": str(logs_dir / "live_issue_evidence_20260316.json"),
            "select_issue_report": str(logs_dir / "select_issue_evidence_20260316.json"),
            "shadow_issue_report": str(logs_dir / "shadow_stuck_evidence_20260316.json"),
            "surface_issue_report": str(logs_dir / "surface_integrity_evidence_20260316.json"),
            "multiplier_issue_report": str(logs_dir / "nifty_multiplier_ride_20260316.json"),
            "snapshots": str(data_dir / "live_intraday_snapshots.jsonl"),
        },
        "issue_rollup": issue_rollup,
        "current_runtime_focus_rows": _state_focus_rows(state_probe, focus_symbols),
        "transition_evidence": transitions,
        "permanent_fix_evidence": evidence_families,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a consolidated permanent-fix evidence pack for live runtime issues.")
    parser.add_argument("--date", required=True, help="Trading date in YYYY-MM-DD format")
    parser.add_argument("--output", default="", help="Optional output JSON path")
    args = parser.parse_args()

    report = build_report(str(args.date))
    rendered = json.dumps(report, indent=2)
    if args.output:
        output_path = Path(str(args.output)).expanduser().resolve()
        output_path.write_text(rendered + "\n", encoding="utf-8")
        print(output_path)
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
