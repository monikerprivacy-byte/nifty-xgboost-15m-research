#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import analyze_shadow_ultra_past_compare as past_compare
import sandbox_side_adaptive_feature_weight_research as adaptive_research
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ARTIFACT_DIR = ROOT / "artifacts" / "research"
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
SHADOW_DB_PATH = ROOT / "data" / "shadow_db_runtime" / "nifty_options_master.shadow.duckdb"


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _weighted_selected_hit(side_block: Dict[str, Any], tag: str) -> Optional[float]:
    per_side = (side_block or {}).get("per_side") or {}
    numer = 0.0
    denom = 0
    for side in ("CE", "PE"):
        block = per_side.get(side) or {}
        selected = int(block.get("selected", 0) or 0)
        rate = block.get(f"hit_rate_{tag}")
        if selected <= 0 or rate is None:
            continue
        numer += float(rate) * selected
        denom += selected
    if denom <= 0:
        return None
    return float(numer / float(denom))


def _old_scenario_digest(payload: Dict[str, Any]) -> Dict[str, Any]:
    aggregate = payload.get("aggregate") or {}
    pooled = payload.get("pooled_side_metrics") or {}
    return jsonify(
        {
            "balanced_accuracy_mean": aggregate.get("balanced_accuracy_mean"),
            "ce_precision_mean": aggregate.get("ce_precision_mean"),
            "pe_precision_mean": aggregate.get("pe_precision_mean"),
            "chosen_side_hit_1p3x": _weighted_selected_hit(pooled, "1p3x"),
            "chosen_side_hit_1p5x": _weighted_selected_hit(pooled, "1p5x"),
            "chosen_side_hit_2p0x": _weighted_selected_hit(pooled, "2p0x"),
            "per_side": pooled.get("per_side"),
        }
    )


def _pick_old_lane_winner(scenarios: Dict[str, Any], *, primary_tag: str) -> Dict[str, Any]:
    ranked: List[Dict[str, Any]] = []
    for name, payload in scenarios.items():
        digest = _old_scenario_digest(payload)
        ranked.append(
            {
                "scenario": str(name),
                "chosen_primary": float(digest.get(f"chosen_side_hit_{primary_tag}") or -1.0),
                "chosen_2p0x": float(digest.get("chosen_side_hit_2p0x") or -1.0),
                "balanced_accuracy": float(digest.get("balanced_accuracy_mean") or -1.0),
                "digest": digest,
            }
        )
    if not ranked:
        return {}
    ranked.sort(
        key=lambda row: (
            row["chosen_primary"],
            row["chosen_2p0x"],
            row["balanced_accuracy"],
        ),
        reverse=True,
    )
    best = ranked[0]
    return jsonify(
        {
            "winner": best["scenario"],
            "winner_digest": best["digest"],
            "ranking": [
                {
                    "scenario": row["scenario"],
                    "chosen_primary": roundish(row["chosen_primary"]),
                    "chosen_2p0x": roundish(row["chosen_2p0x"]),
                    "balanced_accuracy": roundish(row["balanced_accuracy"]),
                }
                for row in ranked
            ],
        }
    )


def _summarize_selected_dump(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = int(len(records))
    out: Dict[str, Any] = {
        "trades": total,
        "allowed_trades": int(sum(1 for row in records if bool(row.get("is_allowed")))),
        "success_1p5x": int(sum(1 for row in records if bool(row.get("hit_1p5x")))),
        "success_2p0x": int(sum(1 for row in records if bool(row.get("hit_2p0x")))),
    }
    if total > 0:
        out["success_rate_1p5x"] = roundish(out["success_1p5x"] / total)
        out["success_rate_2p0x"] = roundish(out["success_2p0x"] / total)
    per_side: Dict[str, Any] = {}
    for side in ("CE", "PE"):
        sub = [row for row in records if str(row.get("option_type") or "").upper() == side]
        side_out: Dict[str, Any] = {"trades": int(len(sub))}
        if sub:
            side_out["success_1p5x"] = int(sum(1 for row in sub if bool(row.get("hit_1p5x"))))
            side_out["success_2p0x"] = int(sum(1 for row in sub if bool(row.get("hit_2p0x"))))
            side_out["success_rate_1p5x"] = roundish(side_out["success_1p5x"] / len(sub))
            side_out["success_rate_2p0x"] = roundish(side_out["success_2p0x"] / len(sub))
            max_ret = [float(row["max_ret_pct"]) for row in sub if row.get("max_ret_pct") is not None]
            mae = [float(row["mae_pct"]) for row in sub if row.get("mae_pct") is not None]
            conf = [float(row["confidence_pct"]) for row in sub if row.get("confidence_pct") is not None]
            if max_ret:
                side_out["avg_max_ret_pct"] = roundish(sum(max_ret) / len(max_ret))
            if mae:
                mae_sorted = sorted(mae)
                side_out["median_mae_pct"] = roundish(mae_sorted[len(mae_sorted) // 2])
            if conf:
                conf_sorted = sorted(conf)
                side_out["median_confidence_pct"] = roundish(conf_sorted[len(conf_sorted) // 2])
        per_side[side] = side_out
    out["per_side"] = per_side
    return jsonify(out)


def _threshold_rows(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for thr in past_compare.CONF_THRESHOLDS:
        sub = [row for row in records if float(row.get("confidence_pct") or 0.0) >= float(thr)]
        summary = _summarize_selected_dump(sub)
        rows.append(
            {
                "threshold_conf_pct": int(thr),
                "trades": int(summary.get("trades", 0) or 0),
                "allowed_trades": int(summary.get("allowed_trades", 0) or 0),
                "success_1p5x": int(summary.get("success_1p5x", 0) or 0),
                "success_2p0x": int(summary.get("success_2p0x", 0) or 0),
                "success_rate_1p5x": summary.get("success_rate_1p5x"),
                "success_rate_2p0x": summary.get("success_rate_2p0x"),
            }
        )
    return rows


def _best_threshold(rows: List[Dict[str, Any]], *, min_trades: int) -> Dict[str, Any]:
    return past_compare._pick_best_threshold(rows, success_key="success_rate_1p5x", min_trades=min_trades)


def _apply_global_threshold(records: List[Dict[str, Any]], threshold: Optional[float]) -> List[Dict[str, Any]]:
    if threshold is None:
        return []
    return [row for row in records if float(row.get("confidence_pct") or 0.0) >= float(threshold)]


def _side_specific_threshold_plan(records: List[Dict[str, Any]], *, min_trades: int) -> Dict[str, Any]:
    thresholds: Dict[str, Any] = {}
    sweeps: Dict[str, Any] = {}
    selected: List[Dict[str, Any]] = []
    for side in ("CE", "PE"):
        side_rows = [row for row in records if str(row.get("option_type") or "").upper() == side]
        sweep = _threshold_rows(side_rows)
        best = _best_threshold(sweep, min_trades=min_trades)
        sweeps[side] = sweep
        thresholds[side] = best
        thr = best.get("threshold_conf_pct")
        if thr is None:
            continue
        selected.extend([row for row in side_rows if float(row.get("confidence_pct") or 0.0) >= float(thr)])
    return jsonify(
        {
            "side_thresholds": thresholds,
            "side_sweeps": sweeps,
            "selected_summary": _summarize_selected_dump(selected),
        }
    )


def _load_dump_record_sets() -> Dict[str, List[Dict[str, Any]]]:
    grouped = past_compare._iter_dump_files()
    ultra_index_records: List[Dict[str, Any]] = []
    ultra_stock_records: List[Dict[str, Any]] = []
    shadow_index_records: List[Dict[str, Any]] = []

    for session_date, files in grouped.items():
        try:
            contract_map, by_sem, _db_source = past_compare._load_contract_maps_with_fallback(
                DB_PATH,
                session_date,
                SHADOW_DB_PATH,
            )
        except Exception:
            continue

        ultra_index_events = past_compare._load_dump_events(files, session_date, mode="index")
        ultra_stock_events = past_compare._load_dump_events(files, session_date, mode="stocks")
        if ultra_index_events:
            ultra_index_records.extend(
                past_compare._dump_records_with_time(
                    past_compare._evaluate_model_events(contract_map, ultra_index_events.values())
                )
            )
        if ultra_stock_events:
            ultra_stock_records.extend(
                past_compare._dump_records_with_time(
                    past_compare._evaluate_model_events(contract_map, ultra_stock_events.values())
                )
            )
        shadow_events, _stats = past_compare._load_shadow_events(session_date, by_sem)
        if shadow_events.get("challenger"):
            shadow_index_records.extend(
                past_compare._dump_records_with_time(
                    past_compare._evaluate_model_events(contract_map, shadow_events["challenger"].values())
                )
            )
    return {
        "ultra_index": ultra_index_records,
        "ultra_stocks": ultra_stock_records,
        "shadow_index_challenger": shadow_index_records,
    }


def _dump_lane_compare(records: List[Dict[str, Any]], *, min_global_trades: int, min_side_trades: int) -> Dict[str, Any]:
    global_sweep = _threshold_rows(records)
    global_best = _best_threshold(global_sweep, min_trades=min_global_trades)
    global_selected = _apply_global_threshold(records, global_best.get("threshold_conf_pct"))
    side_specific = _side_specific_threshold_plan(records, min_trades=min_side_trades)
    return jsonify(
        {
            "coverage": {
                "records": int(len(records)),
                "ce_records": int(sum(1 for row in records if str(row.get("option_type") or "").upper() == "CE")),
                "pe_records": int(sum(1 for row in records if str(row.get("option_type") or "").upper() == "PE")),
            },
            "global_threshold": {
                "sweep": global_sweep,
                "best": global_best,
                "selected_summary": _summarize_selected_dump(global_selected),
            },
            "side_specific_thresholds": side_specific,
        }
    )


def build_report() -> Dict[str, Any]:
    old_index = adaptive_research.run_nifty_adaptive()
    old_stocks = adaptive_research.run_stocks_adaptive()
    dump_sets = _load_dump_record_sets()

    old_index_compare = old_index.get("scenario_compare") or {}
    old_stock_compare = old_stocks.get("scenario_compare") or {}
    return jsonify(
        {
            "generated_at": _now_iso(),
            "task": "Research-only CE/PE specialist compare on old event data and archived dump replay.",
            "scope_notes": [
                "Old-data path uses historical CE/PE event builders and walk-forward specialist-vs-global comparisons.",
                "Dump-data path cannot retrain because archived dumps store live outputs, not full historical feature tensors; dump replay here evaluates pooled confidence threshold vs side-specific confidence thresholds.",
                "Winner-side row filtering remains forbidden due to leakage.",
            ],
            "old_data": {
                "index_nifty_only": {
                    "coverage": old_index.get("coverage"),
                    "scenarios": {name: _old_scenario_digest(payload) for name, payload in old_index_compare.items()},
                    "recommended_by_1p5x_then_2p0x": _pick_old_lane_winner(old_index_compare, primary_tag="1p5x"),
                },
                "balanced_stocks": {
                    "coverage": old_stocks.get("coverage"),
                    "balanced_symbols": old_stocks.get("balanced_symbols"),
                    "scenarios": {name: _old_scenario_digest(payload) for name, payload in old_stock_compare.items()},
                    "recommended_by_1p3x_then_2p0x": _pick_old_lane_winner(old_stock_compare, primary_tag="1p3x"),
                },
            },
            "dump_data": {
                "ultra_index": _dump_lane_compare(dump_sets["ultra_index"], min_global_trades=15, min_side_trades=8),
                "ultra_stocks": _dump_lane_compare(dump_sets["ultra_stocks"], min_global_trades=15, min_side_trades=8),
                "shadow_index_challenger": _dump_lane_compare(
                    dump_sets["shadow_index_challenger"],
                    min_global_trades=10,
                    min_side_trades=5,
                ),
            },
        }
    )


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# CE PE Specialist Old And Dump Compare")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append("- Goal: test whether CE/PE should be handled as separate specialist heads/gates, using old event data plus archived dump replay.")
    lines.append("")
    lines.append("## Old Data Verdict")
    for lane_key in ("index_nifty_only", "balanced_stocks"):
        lane = ((report.get("old_data") or {}).get(lane_key)) or {}
        lines.append(f"### {lane_key}")
        lines.append(f"- Coverage: `{lane.get('coverage')}`")
        winner = lane.get("recommended_by_1p5x_then_2p0x") or lane.get("recommended_by_1p3x_then_2p0x") or {}
        lines.append(f"- Recommended winner: `{winner.get('winner')}`")
        for row in winner.get("ranking") or []:
            lines.append(
                f"- `{row.get('scenario')}`: primary=`{row.get('chosen_primary')}` "
                f"2.0x=`{row.get('chosen_2p0x')}` bal_acc=`{row.get('balanced_accuracy')}`"
            )
        lines.append("")
    lines.append("## Dump Replay Verdict")
    for lane_key in ("ultra_index", "ultra_stocks", "shadow_index_challenger"):
        lane = ((report.get("dump_data") or {}).get(lane_key)) or {}
        global_block = lane.get("global_threshold") or {}
        global_best = global_block.get("best") or {}
        global_summary = global_block.get("selected_summary") or {}
        side_block = lane.get("side_specific_thresholds") or {}
        side_summary = side_block.get("selected_summary") or {}
        lines.append(f"### {lane_key}")
        lines.append(f"- Coverage: `{lane.get('coverage')}`")
        lines.append(
            f"- Global best threshold `{global_best.get('threshold_conf_pct')}`: "
            f"trades=`{global_summary.get('trades')}` "
            f"1.5x=`{global_summary.get('success_rate_1p5x')}` "
            f"2.0x=`{global_summary.get('success_rate_2p0x')}`"
        )
        lines.append(
            f"- Side thresholds `CE={((side_block.get('side_thresholds') or {}).get('CE') or {}).get('threshold_conf_pct')}` "
            f"`PE={((side_block.get('side_thresholds') or {}).get('PE') or {}).get('threshold_conf_pct')}`: "
            f"trades=`{side_summary.get('trades')}` "
            f"1.5x=`{side_summary.get('success_rate_1p5x')}` "
            f"2.0x=`{side_summary.get('success_rate_2p0x')}`"
        )
        lines.append(
            f"- Per side under side-threshold plan: `{(side_summary.get('per_side') or {})}`"
        )
        lines.append("")
    lines.append("## Recommendation")
    lines.append("- Use separate CE and PE specialist heads or side-gates, but keep opposite-side context features.")
    lines.append("- Do not future-filter rows by best side; that remains leakage.")
    lines.append("- Index lane is the safest first promotion target; stocks remain research-only until broader robustness is proven.")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report()
    ts = _now_ts()
    out_json = LOGS_DIR / f"cepe_specialist_old_dump_compare_{ts}.json"
    out_md = LOGS_DIR / f"cepe_specialist_old_dump_compare_{ts}.md"
    latest_json = ARTIFACT_DIR / "cepe_specialist_old_dump_compare_latest.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
