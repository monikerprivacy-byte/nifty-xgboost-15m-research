#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import analyze_shadow_ultra_past_compare as past_compare
from analyze_session_normal_shadow_performance import _evaluate_model_events, _load_contract_maps_with_fallback, _load_shadow_events
import sandbox_cepe_specialist_dump_router_compare as dump_compare
import sandbox_index_guarded_hybrid_shadow_compare as shadow_compare
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ARTIFACT_DIR = ROOT / "artifacts" / "research"
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
SHADOW_DB_PATH = ROOT / "data" / "shadow_db_runtime" / "nifty_options_master.shadow.duckdb"
SHADOW_COMPARE_ARTIFACT = ARTIFACT_DIR / "index_guarded_hybrid_shadow_compare_latest.json"
DUMP_COMPARE_ARTIFACT = ARTIFACT_DIR / "cepe_specialist_dump_router_compare_latest.json"


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        fv = float(v)
    except Exception:
        return None
    return fv if fv == fv else None


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _resolve_frozen_thresholds() -> Dict[str, Dict[str, Optional[float]]]:
    out: Dict[str, Dict[str, Optional[float]]] = {}
    shadow_obj = _load_json(SHADOW_COMPARE_ARTIFACT) or {}
    for lane_name, lane in (shadow_obj.get("lanes") or {}).items():
        side_thresholds = lane.get("side_thresholds") or {}
        out[str(lane_name)] = {
            "CE": _safe_float(((side_thresholds.get("CE") or {}).get("threshold_conf_pct"))),
            "PE": _safe_float(((side_thresholds.get("PE") or {}).get("threshold_conf_pct"))),
        }
    if out:
        return out
    dump_obj = _load_json(DUMP_COMPARE_ARTIFACT) or {}
    for lane_name, lane in (dump_obj.get("dump_router_compare") or {}).items():
        side_thresholds = lane.get("side_thresholds") or {}
        out[str(lane_name)] = {
            "CE": _safe_float(((side_thresholds.get("CE") or {}).get("threshold_conf_pct"))),
            "PE": _safe_float(((side_thresholds.get("PE") or {}).get("threshold_conf_pct"))),
        }
    return out


def _compare_groups(
    groups: List[Dict[str, Any]],
    *,
    ce_thr: Optional[float],
    pe_thr: Optional[float],
) -> Dict[str, Any]:
    argmax = shadow_compare._argmax_with_meta(groups, ce_thr=ce_thr, pe_thr=pe_thr)
    guarded = shadow_compare._guarded_dual_pass_rescue_with_meta(groups, ce_thr=ce_thr, pe_thr=pe_thr)
    route_diff_count = int(sum(1 for key, side in guarded.route_map.items() if argmax.route_map.get(key) != side))
    return {
        "argmax": argmax,
        "guarded": guarded,
        "route_diff_count": route_diff_count,
        "route_diff_samples": shadow_compare._sample_route_diffs(groups, argmax.route_map, guarded.route_map),
    }


def _session_records(session_date: str, files: Iterable[Path]) -> Dict[str, List[Dict[str, Any]]]:
    try:
        contract_map, by_sem, _db_source = _load_contract_maps_with_fallback(DB_PATH, session_date, SHADOW_DB_PATH)
    except Exception:
        return {"ultra_index_reference": [], "shadow_index_challenger": []}

    ultra_index_events, ultra_index_meta = dump_compare._router_dump_events(files, session_date, mode="index")
    ultra_records: List[Dict[str, Any]] = []
    if ultra_index_events:
        ultra_records = dump_compare._records_with_router_meta(
            past_compare._dump_records_with_time(_evaluate_model_events(contract_map, ultra_index_events.values())),
            ultra_index_meta,
        )

    shadow_records: List[Dict[str, Any]] = []
    shadow_events, _stats = _load_shadow_events(session_date, by_sem)
    if shadow_events.get("challenger"):
        shadow_records = dump_compare._records_with_router_meta(
            past_compare._dump_records_with_time(_evaluate_model_events(contract_map, shadow_events["challenger"].values())),
            {},
        )
    return {
        "ultra_index_reference": ultra_records,
        "shadow_index_challenger": shadow_records,
    }


def _policy_session_summary(
    records: List[Dict[str, Any]],
    *,
    lane_name: str,
    ce_thr: Optional[float],
    pe_thr: Optional[float],
) -> Optional[Dict[str, Any]]:
    if not records:
        return None
    groups = dump_compare._pair_groups(records)
    compare = _compare_groups(groups, ce_thr=ce_thr, pe_thr=pe_thr)
    argmax_summary = shadow_compare._summarize_policy_records(compare["argmax"].selected, lane_name=lane_name)
    guarded_summary = shadow_compare._summarize_policy_records(compare["guarded"].selected, lane_name=lane_name)
    return jsonify(
        {
            "coverage": dump_compare._coverage(groups),
            "argmax_side_thresholds": argmax_summary,
            "ce_dual_pass_rescue": guarded_summary,
            "route_diff_count": compare["route_diff_count"],
            "rescue_count": int(compare["guarded"].rescue_count),
            "route_diff_samples": compare["route_diff_samples"],
        }
    )


def _iter_relevant_sessions(requested_date: Optional[str]) -> Dict[str, List[Path]]:
    grouped = past_compare._iter_dump_files()
    if requested_date:
        return {requested_date: list(grouped.get(requested_date, []))}
    return grouped


def _aggregate_sessions(session_items: List[Dict[str, Any]], lane_name: str) -> Dict[str, Any]:
    valid = [item for item in session_items if isinstance(item.get(lane_name), dict)]
    if not valid:
        return {}
    totals = {
        "sessions": int(len(valid)),
        "sessions_with_route_diff": int(sum(1 for item in valid if int((item.get(lane_name) or {}).get("route_diff_count", 0) or 0) > 0)),
        "total_route_diff_count": int(sum(int((item.get(lane_name) or {}).get("route_diff_count", 0) or 0) for item in valid)),
        "total_rescue_count": int(sum(int((item.get(lane_name) or {}).get("rescue_count", 0) or 0) for item in valid)),
    }
    for policy_name in ("argmax_side_thresholds", "ce_dual_pass_rescue"):
        trades = 0
        hit15 = 0
        hit20 = 0
        allowed = 0
        minutes_15: List[Optional[float]] = []
        mae_vals: List[Optional[float]] = []
        for item in valid:
            overall = (((item.get(lane_name) or {}).get(policy_name) or {}).get("overall") or {})
            trades += int(overall.get("trades", 0) or 0)
            hit15 += int(overall.get("success_1p5x", 0) or 0)
            hit20 += int(overall.get("success_2p0x", 0) or 0)
            allowed += int(overall.get("allowed_trades", 0) or 0)
            minutes_15.append(_safe_float(overall.get("median_minutes_to_1p5x")))
            mae_vals.append(_safe_float(overall.get("median_mae_pct")))
        totals[policy_name] = {
            "trades": trades,
            "allowed_trades": allowed,
            "success_1p5x": hit15,
            "success_2p0x": hit20,
            "success_rate_1p5x": roundish((hit15 / trades) if trades else None),
            "success_rate_2p0x": roundish((hit20 / trades) if trades else None),
            "median_session_minutes_to_1p5x": roundish(shadow_compare._median(minutes_15)),
            "median_session_mae_pct": roundish(shadow_compare._median(mae_vals)),
        }
    return jsonify(totals)


def build_report(*, session_date: Optional[str] = None) -> Dict[str, Any]:
    thresholds = _resolve_frozen_thresholds()
    grouped = _iter_relevant_sessions(session_date)
    sessions: List[Dict[str, Any]] = []
    for date_key, files in sorted(grouped.items()):
        per_lane = _session_records(date_key, files)
        entry: Dict[str, Any] = {"session_date": str(date_key)}
        for lane_name, records in per_lane.items():
            lane_thresholds = thresholds.get(lane_name) or {}
            entry[lane_name] = _policy_session_summary(
                records,
                lane_name=lane_name,
                ce_thr=_safe_float(lane_thresholds.get("CE")),
                pe_thr=_safe_float(lane_thresholds.get("PE")),
            )
        sessions.append(jsonify(entry))
    return jsonify(
        {
            "generated_at": _now_iso(),
            "task": "Prospective-safe observer for guarded CE dual-pass rescue using frozen research thresholds.",
            "frozen_thresholds": thresholds,
            "session_filter": session_date,
            "sessions": sessions,
            "aggregate": {
                "ultra_index_reference": _aggregate_sessions(sessions, "ultra_index_reference"),
                "shadow_index_challenger": _aggregate_sessions(sessions, "shadow_index_challenger"),
            },
        }
    )


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Index Guarded Hybrid Prospective Observer")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Frozen thresholds: `{report.get('frozen_thresholds')}`")
    if report.get("session_filter"):
        lines.append(f"- Session filter: `{report.get('session_filter')}`")
    lines.append("")
    lines.append("## Aggregate")
    for lane_name, lane in (report.get("aggregate") or {}).items():
        lines.append(f"### {lane_name}")
        lines.append(f"- Summary: `{lane}`")
        lines.append("")
    lines.append("## Sessions")
    for item in report.get("sessions") or []:
        lines.append(f"### {item.get('session_date')}")
        for lane_name in ("ultra_index_reference", "shadow_index_challenger"):
            lane = item.get(lane_name) or {}
            if not lane:
                lines.append(f"- `{lane_name}`: no records")
                continue
            argmax = ((lane.get("argmax_side_thresholds") or {}).get("overall") or {})
            guarded = ((lane.get("ce_dual_pass_rescue") or {}).get("overall") or {})
            lines.append(
                f"- `{lane_name}`: route_diff=`{lane.get('route_diff_count')}` rescue=`{lane.get('rescue_count')}` "
                f"argmax_1.5x=`{argmax.get('success_rate_1p5x')}` guarded_1.5x=`{guarded.get('success_rate_1p5x')}` "
                f"argmax_2.0x=`{argmax.get('success_rate_2p0x')}` guarded_2.0x=`{guarded.get('success_rate_2p0x')}`"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Observe guarded hybrid router sessions using frozen thresholds.")
    parser.add_argument("--session-date", default="", help="Optional YYYY-MM-DD session date filter")
    args = parser.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report(session_date=str(args.session_date or "").strip() or None)
    ts = _now_ts()
    suffix = str(args.session_date).replace("-", "") if str(args.session_date).strip() else ts
    out_json = LOGS_DIR / f"observe_index_guarded_hybrid_sessions_{suffix}.json"
    out_md = LOGS_DIR / f"observe_index_guarded_hybrid_sessions_{suffix}.md"
    latest_json = ARTIFACT_DIR / "observe_index_guarded_hybrid_sessions_latest.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
