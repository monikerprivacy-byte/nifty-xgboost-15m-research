#!/usr/bin/env python3
"""
Deep EOD head-optimization research (all heads).

Goal:
- Quantify how to improve each EOD head (direction/spike/gain/stop) using available data.
- Run multi-holdout back-evaluation on EOD_INDEX + EOD_STOCKS.
- Produce strict + relaxed evidence for threshold/calibration recommendations.

Evaluation only. No production overwrite.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import xgboost as xgb

from data_engine import DataEngine
from sandbox_eod_symbolwise_head_tuner import (
    SEG_INDEX,
    SEG_STOCKS,
    TuneParams,
    _build_pair_frame_for_segment,
    _build_pred_cache,
    _evaluate_cache,
    _load_segment_runtime,
    _parse_holdouts,
    _split_by_holdout,
    _tune_on_validation,
)


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
SEGMENTS = (SEG_INDEX, SEG_STOCKS)


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    return str(obj)


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    try:
        fv = float(v)
    except Exception:
        return v
    if not np.isfinite(fv):
        return None
    return round(fv, d)


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _rmse_improve_pct(new_rmse: float, old_rmse: float) -> float:
    if abs(float(old_rmse)) <= 1e-9:
        return 0.0
    return float((float(old_rmse) - float(new_rmse)) / float(old_rmse) * 100.0)


def _head_eval_delta(tuned: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, float]:
    return {
        "class_score_delta": float(_to_float(tuned.get("class_score")) - _to_float(base.get("class_score"))),
        "direction_bal_delta": float(
            _to_float(tuned.get("direction_balanced_accuracy")) - _to_float(base.get("direction_balanced_accuracy"))
        ),
        "spike_bal_delta": float(
            _to_float(tuned.get("spike_balanced_accuracy")) - _to_float(base.get("spike_balanced_accuracy"))
        ),
        "direction_recall_delta": float(
            _to_float(tuned.get("direction_recall")) - _to_float(base.get("direction_recall"))
        ),
        "spike_recall_delta": float(_to_float(tuned.get("spike_recall")) - _to_float(base.get("spike_recall"))),
        "signal_rate_delta": float(_to_float(tuned.get("signal_rate")) - _to_float(base.get("signal_rate"))),
        "big_move_capture_delta": float(
            _to_float(tuned.get("big_move_capture_spike_recall")) - _to_float(base.get("big_move_capture_spike_recall"))
        ),
        "gain_rmse_improve_pct": float(
            _rmse_improve_pct(_to_float(tuned.get("gain_rmse")), _to_float(base.get("gain_rmse")))
        ),
        "stop_rmse_improve_pct": float(
            _rmse_improve_pct(_to_float(tuned.get("stop_rmse")), _to_float(base.get("stop_rmse")))
        ),
        "combined_rmse_improve_pct": float(
            _rmse_improve_pct(_to_float(tuned.get("combined_rmse")), _to_float(base.get("combined_rmse")))
        ),
    }


def _head_mode_params(base: TuneParams, tuned: TuneParams, mode: str) -> TuneParams:
    if mode == "direction":
        return TuneParams(
            direction_thr=float(tuned.direction_thr),
            spike_thr=float(base.spike_thr),
            gain_scale=float(base.gain_scale),
            gain_bias=float(base.gain_bias),
            stop_scale=float(base.stop_scale),
            stop_bias=float(base.stop_bias),
        )
    if mode == "spike":
        return TuneParams(
            direction_thr=float(base.direction_thr),
            spike_thr=float(tuned.spike_thr),
            gain_scale=float(base.gain_scale),
            gain_bias=float(base.gain_bias),
            stop_scale=float(base.stop_scale),
            stop_bias=float(base.stop_bias),
        )
    if mode == "gain":
        return TuneParams(
            direction_thr=float(base.direction_thr),
            spike_thr=float(base.spike_thr),
            gain_scale=float(tuned.gain_scale),
            gain_bias=float(tuned.gain_bias),
            stop_scale=float(base.stop_scale),
            stop_bias=float(base.stop_bias),
        )
    if mode == "stop":
        return TuneParams(
            direction_thr=float(base.direction_thr),
            spike_thr=float(base.spike_thr),
            gain_scale=float(base.gain_scale),
            gain_bias=float(base.gain_bias),
            stop_scale=float(tuned.stop_scale),
            stop_bias=float(tuned.stop_bias),
        )
    if mode == "combined":
        return TuneParams(
            direction_thr=float(tuned.direction_thr),
            spike_thr=float(tuned.spike_thr),
            gain_scale=float(tuned.gain_scale),
            gain_bias=float(tuned.gain_bias),
            stop_scale=float(tuned.stop_scale),
            stop_bias=float(tuned.stop_bias),
        )
    return base


def _top_feature_gain(booster: xgb.Booster, feature_cols: Sequence[str], top_n: int = 15) -> List[Tuple[str, float]]:
    raw = booster.get_score(importance_type="gain") or {}
    mapped: List[Tuple[str, float]] = []
    for k, v in raw.items():
        key = str(k)
        val = float(v)
        if key.startswith("f") and key[1:].isdigit():
            idx = int(key[1:])
            if 0 <= idx < len(feature_cols):
                mapped.append((str(feature_cols[idx]), val))
                continue
        mapped.append((key, val))
    mapped.sort(key=lambda x: x[1], reverse=True)
    return mapped[:top_n]


def _head_feature_importance(runtime: Dict[str, Any], top_n: int = 15) -> Dict[str, List[Tuple[str, float]]]:
    cols = list(runtime.get("feature_cols") or [])
    m = dict(runtime.get("models") or {})
    out: Dict[str, List[Tuple[str, float]]] = {}
    for head in ("direction", "spike", "gain", "stop"):
        model = m.get(head)
        if model is None:
            out[head] = []
            continue
        try:
            out[head] = _top_feature_gain(model.get_booster(), cols, top_n=top_n)
        except Exception:
            out[head] = []
    return out


@dataclass
class GatePolicy:
    windows_min: int
    class_ratio_min: float
    rmse_ratio_min: float
    avg_class_delta_min: float
    avg_combined_rmse_improve_min: float


def _head_aggregate(rows: Sequence[Dict[str, Any]], gate: GatePolicy) -> Dict[str, Any]:
    if not rows:
        return {
            "windows_count": 0,
            "avg": {},
            "non_negative_windows": {},
            "ratios": {},
            "strict_gate_passed": False,
            "relaxed_gate_passed": False,
        }

    keys = [
        "class_score_delta",
        "direction_bal_delta",
        "spike_bal_delta",
        "direction_recall_delta",
        "spike_recall_delta",
        "signal_rate_delta",
        "big_move_capture_delta",
        "gain_rmse_improve_pct",
        "stop_rmse_improve_pct",
        "combined_rmse_improve_pct",
    ]
    avg: Dict[str, float] = {}
    nonneg: Dict[str, int] = {}
    ratios: Dict[str, float] = {}
    n = max(1, len(rows))

    for k in keys:
        vals = [float((r.get("delta") or {}).get(k, 0.0)) for r in rows]
        avg[k] = float(np.mean(vals))
        nonneg[k] = int(sum(1 for x in vals if x >= 0.0))
        ratios[k] = float(nonneg[k] / n)

    strict_pass = (
        len(rows) >= int(gate.windows_min)
        and ratios.get("class_score_delta", 0.0) >= float(gate.class_ratio_min)
        and ratios.get("combined_rmse_improve_pct", 0.0) >= float(gate.rmse_ratio_min)
        and avg.get("class_score_delta", 0.0) >= float(gate.avg_class_delta_min)
        and avg.get("combined_rmse_improve_pct", 0.0) >= float(gate.avg_combined_rmse_improve_min)
    )
    relaxed_pass = (
        len(rows) >= max(2, int(gate.windows_min) - 1)
        and ratios.get("class_score_delta", 0.0) >= max(0.50, float(gate.class_ratio_min) - 0.15)
        and avg.get("class_score_delta", 0.0) >= max(0.0, float(gate.avg_class_delta_min) - 0.003)
        and avg.get("combined_rmse_improve_pct", 0.0) >= max(0.0, float(gate.avg_combined_rmse_improve_min) - 1.0)
    )

    return {
        "windows_count": int(len(rows)),
        "avg": avg,
        "non_negative_windows": nonneg,
        "ratios": ratios,
        "strict_gate_passed": bool(strict_pass),
        "relaxed_gate_passed": bool(relaxed_pass),
    }


def _weighted_recommendation(rows: Sequence[Dict[str, Any]], base_params: TuneParams, mode: str) -> Dict[str, float]:
    if not rows:
        return asdict(base_params)
    w = np.asarray([max(1, int((r.get("rows") or {}).get("test", 1))) for r in rows], dtype=np.float64)
    w = w / float(np.sum(w))

    def _wavg(field: str, default: float) -> float:
        vals = []
        for r in rows:
            p = dict(r.get("tuned_params") or {})
            vals.append(float(p.get(field, default)))
        return float(np.sum(np.asarray(vals, dtype=np.float64) * w))

    tuned = TuneParams(
        direction_thr=_wavg("direction_thr", base_params.direction_thr),
        spike_thr=_wavg("spike_thr", base_params.spike_thr),
        gain_scale=_wavg("gain_scale", 1.0),
        gain_bias=_wavg("gain_bias", 0.0),
        stop_scale=_wavg("stop_scale", 1.0),
        stop_bias=_wavg("stop_bias", 0.0),
    )
    mode_params = _head_mode_params(base=base_params, tuned=tuned, mode=mode)
    return asdict(mode_params)


def _run_segment(
    seg_key: str,
    holdouts: Sequence[int],
    min_train_rows: int,
    min_val_rows: int,
    min_test_rows: int,
    strict_gate: GatePolicy,
) -> Dict[str, Any]:
    de = DataEngine()
    runtime = _load_segment_runtime(seg_key)
    pair = _build_pair_frame_for_segment(runtime, data_engine=de)

    label_overview = {
        "rows_total": int(len(pair)),
        "symbols_count": int(len(set(pair["symbol"].to_list()))),
        "date_start": str(min(pair["_session_date"].to_list())) if len(pair) else "",
        "date_end": str(max(pair["_session_date"].to_list())) if len(pair) else "",
        "y_direction_pos_rate": float(np.mean(pair["y_direction"].to_numpy().astype(np.int32))) if len(pair) else 0.0,
        "y_spike_pos_rate": float(np.mean(pair["y_spike"].to_numpy().astype(np.int32))) if len(pair) else 0.0,
        "y_gain_mean": float(np.mean(pair["y_gain"].to_numpy().astype(np.float32))) if len(pair) else 0.0,
        "y_gain_std": float(np.std(pair["y_gain"].to_numpy().astype(np.float32))) if len(pair) else 0.0,
        "y_stop_mean": float(np.mean(pair["y_stop"].to_numpy().astype(np.float32))) if len(pair) else 0.0,
        "y_stop_std": float(np.std(pair["y_stop"].to_numpy().astype(np.float32))) if len(pair) else 0.0,
    }

    base_params = TuneParams(
        direction_thr=float(runtime["thresholds"]["direction"]),
        spike_thr=float(runtime["thresholds"]["spike"]),
        gain_scale=1.0,
        gain_bias=0.0,
        stop_scale=1.0,
        stop_bias=0.0,
    )

    windows: List[Dict[str, Any]] = []
    per_head_rows: Dict[str, List[Dict[str, Any]]] = {
        "direction": [],
        "spike": [],
        "gain": [],
        "stop": [],
        "combined": [],
    }

    for holdout in holdouts:
        split = _split_by_holdout(pair, int(holdout))
        if (
            len(split["train_df"]) < min_train_rows
            or len(split["val_df"]) < min_val_rows
            or len(split["test_df"]) < min_test_rows
        ):
            continue

        val_cache = _build_pred_cache(split["val_df"], runtime)
        test_cache = _build_pred_cache(split["test_df"], runtime)
        tuned = _tune_on_validation(val_cache=val_cache, base_thresholds=runtime["thresholds"])

        base_eval = _evaluate_cache(test_cache, base_params)
        head_pack: Dict[str, Any] = {}
        for mode in ("direction", "spike", "gain", "stop", "combined"):
            params = _head_mode_params(base=base_params, tuned=tuned, mode=mode)
            eval_m = _evaluate_cache(test_cache, params)
            delta = _head_eval_delta(eval_m, base_eval)
            entry = {
                "mode": mode,
                "holdout_days": int(holdout),
                "holdout_dates": list(split["holdout_dates"]),
                "rows": dict(split["rows"]),
                "base_eval": base_eval,
                "eval": eval_m,
                "delta": delta,
                "tuned_params": asdict(tuned),
                "params_used": asdict(params),
            }
            per_head_rows[mode].append(entry)
            head_pack[mode] = {
                "eval": eval_m,
                "delta": delta,
                "params_used": asdict(params),
            }

        windows.append(
            {
                "holdout_days": int(holdout),
                "holdout_dates": list(split["holdout_dates"]),
                "rows": dict(split["rows"]),
                "base_eval": base_eval,
                "tuned_params": asdict(tuned),
                "heads": head_pack,
            }
        )

    per_head_agg: Dict[str, Any] = {}
    per_head_reco: Dict[str, Any] = {}
    for mode in ("direction", "spike", "gain", "stop", "combined"):
        rows = list(per_head_rows.get(mode) or [])
        per_head_agg[mode] = _head_aggregate(rows, strict_gate)
        per_head_reco[mode] = {
            "recommended_params": _weighted_recommendation(rows, base_params=base_params, mode=mode),
            "strict_gate_passed": bool(per_head_agg[mode]["strict_gate_passed"]),
            "relaxed_gate_passed": bool(per_head_agg[mode]["relaxed_gate_passed"]),
        }

    return {
        "segment": seg_key,
        "base_params": asdict(base_params),
        "label_overview": label_overview,
        "feature_importance_top": _head_feature_importance(runtime, top_n=15),
        "windows": windows,
        "per_head_aggregate": per_head_agg,
        "per_head_recommendation": per_head_reco,
    }


def _build_action_playbook(report: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"segments": {}}
    for seg_key in SEGMENTS:
        seg = (report.get("segments") or {}).get(seg_key) or {}
        head_agg = dict(seg.get("per_head_aggregate") or {})
        reco = dict(seg.get("per_head_recommendation") or {})
        rows: List[Dict[str, Any]] = []
        for head in ("direction", "spike", "gain", "stop", "combined"):
            agg = dict(head_agg.get(head) or {})
            rc = dict(reco.get(head) or {})
            avg = dict(agg.get("avg") or {})
            rows.append(
                {
                    "head": head,
                    "strict_gate": bool(agg.get("strict_gate_passed", False)),
                    "relaxed_gate": bool(agg.get("relaxed_gate_passed", False)),
                    "avg_class_score_delta": float(avg.get("class_score_delta", 0.0)),
                    "avg_signal_rate_delta": float(avg.get("signal_rate_delta", 0.0)),
                    "avg_combined_rmse_improve_pct": float(avg.get("combined_rmse_improve_pct", 0.0)),
                    "avg_gain_rmse_improve_pct": float(avg.get("gain_rmse_improve_pct", 0.0)),
                    "avg_stop_rmse_improve_pct": float(avg.get("stop_rmse_improve_pct", 0.0)),
                    "recommended_params": dict(rc.get("recommended_params") or {}),
                }
            )
        rows.sort(
            key=lambda x: (
                int(bool(x.get("strict_gate"))),
                int(bool(x.get("relaxed_gate"))),
                float(x.get("avg_class_score_delta") or 0.0),
                float(x.get("avg_combined_rmse_improve_pct") or 0.0),
            ),
            reverse=True,
        )
        out["segments"][seg_key] = {"head_priority": rows}
    return out


def run_research(
    holdouts: Sequence[int],
    min_train_rows: int,
    min_val_rows: int,
    min_test_rows: int,
) -> Dict[str, Any]:
    strict_gate = GatePolicy(
        windows_min=3,
        class_ratio_min=0.67,
        rmse_ratio_min=0.67,
        avg_class_delta_min=0.0025,
        avg_combined_rmse_improve_min=1.0,
    )

    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "deep_eod_head_optimization_research",
        "holdouts": [int(h) for h in holdouts],
        "strict_gate": asdict(strict_gate),
        "segments": {},
    }
    for seg in SEGMENTS:
        report["segments"][seg] = _run_segment(
            seg_key=seg,
            holdouts=holdouts,
            min_train_rows=min_train_rows,
            min_val_rows=min_val_rows,
            min_test_rows=min_test_rows,
            strict_gate=strict_gate,
        )
    report["action_playbook"] = _build_action_playbook(report)
    return report


def _build_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Deep EOD Head Optimization Research",
        "",
        f"- Generated: {report.get('generated_at')}",
        f"- Holdouts: {', '.join(str(x) for x in (report.get('holdouts') or []))}",
        "",
    ]
    for seg in SEGMENTS:
        segd = (report.get("segments") or {}).get(seg) or {}
        label = dict(segd.get("label_overview") or {})
        lines.extend(
            [
                f"## {seg}",
                "",
                f"- Rows: {label.get('rows_total')}, Symbols: {label.get('symbols_count')}",
                f"- Date range: {label.get('date_start')} -> {label.get('date_end')}",
                f"- Label rates: direction_pos={_round(label.get('y_direction_pos_rate'))}, spike_pos={_round(label.get('y_spike_pos_rate'))}",
                "",
                "| Head | Strict Gate | Relaxed Gate | Avg Class Delta | Avg Signal Delta | Avg Combined RMSE Improve % |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in ((report.get("action_playbook") or {}).get("segments", {}).get(seg, {}).get("head_priority") or []):
            lines.append(
                "| {head} | {strict_gate} | {relaxed_gate} | {avg_class_score_delta} | {avg_signal_rate_delta} | {avg_combined_rmse_improve_pct} |".format(
                    head=row.get("head"),
                    strict_gate=row.get("strict_gate"),
                    relaxed_gate=row.get("relaxed_gate"),
                    avg_class_score_delta=_round(row.get("avg_class_score_delta")),
                    avg_signal_rate_delta=_round(row.get("avg_signal_rate_delta")),
                    avg_combined_rmse_improve_pct=_round(row.get("avg_combined_rmse_improve_pct")),
                )
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_ts()
    out_json = LOGS_DIR / f"sandbox_eod_head_optimization_research_{stamp}.json"
    out_md = LOGS_DIR / f"sandbox_eod_head_optimization_research_{stamp}.md"
    latest_json = LOGS_DIR / "sandbox_eod_head_optimization_research_latest.json"
    latest_md = LOGS_DIR / "sandbox_eod_head_optimization_research_latest.md"

    txt_json = json.dumps(report, indent=2, default=json_safe)
    out_json.write_text(txt_json, encoding="utf-8")
    latest_json.write_text(txt_json, encoding="utf-8")

    md = _build_markdown(report)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")
    return out_json, out_md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-days-list", type=str, default="5,10,15,20,30,40,60")
    ap.add_argument("--min-train-rows", type=int, default=1200)
    ap.add_argument("--min-val-rows", type=int, default=400)
    ap.add_argument("--min-test-rows", type=int, default=400)
    args = ap.parse_args()

    holdouts = _parse_holdouts(args.holdout_days_list)
    report = run_research(
        holdouts=holdouts,
        min_train_rows=int(args.min_train_rows),
        min_val_rows=int(args.min_val_rows),
        min_test_rows=int(args.min_test_rows),
    )
    out_json, out_md = write_report(report)
    print(out_json)
    print(out_md)


if __name__ == "__main__":
    main()
