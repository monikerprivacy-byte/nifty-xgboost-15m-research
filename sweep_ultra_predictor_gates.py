#!/usr/bin/env python3
"""
Sweep current ultra-hybrid gates against the actual predictor path.

Scope:
- Current deployed ultra-hybrid only
- Exact persisted feature columns per segment
- Base threshold logic only (no stale/source/atm-corr/live sync gates)
- Uses current predictor dynamic thresholds + segment overrides as reference
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import xgboost as xgb

from evaluate_ultra_full_current import _load_segment_dataset
from predictor import PredictionEngine

ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

SEGMENTS = (
    "INTRADAY_INDEX_15M",
    "INTRADAY_STOCKS_15M",
    "EOD_INDEX",
    "EOD_STOCKS",
)

DIRECTION_GRID = [0.52, 0.55, 0.58, 0.60]
SPIKE_GRID_COMMON = [0.32, 0.36, 0.40, 0.45, 0.50, 0.55]
SCORE_GRID = [0.28, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
MIN_GAIN_GRID = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
RR_GRID = [1.5, 2.0, 2.5, 3.0]
MAX_STOP_PCT = 15.0

TARGET_ZONE = {
    "entry_rate_min_pct": 0.5,
    "entry_rate_max_pct": 3.0,
    "avg_predicted_gain_min": 15.0,
    "avg_rr_min": 2.5,
    "spike_score_mean_min": 0.60,
    "direction_agreement_min_pct": 65.0,
}


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return str(obj)


def _current_segment_thresholds(engine: PredictionEngine, seg_key: str) -> Dict[str, float]:
    out = dict(engine._effective_thresholds())
    raw = dict((engine.ultra_hybrid_segments.get(seg_key, {}) or {}).get("thresholds", {}) or {})
    for key in ("direction", "spike", "score", "min_gain", "rr_ratio", "max_stop_pct"):
        if key not in raw:
            continue
        try:
            out[key] = float(raw[key])
        except Exception:
            pass
    if "score" not in out and "direction" in out and "spike" in out:
        out["score"] = float(np.clip(float(out["direction"]) * float(out["spike"]), 0.05, 0.95))
    out["max_stop_pct"] = float(out.get("max_stop_pct", MAX_STOP_PCT) or MAX_STOP_PCT)
    return out


def _load_raw_predictions(seg_dir: Path, feature_cols: List[str], test_df) -> Dict[str, np.ndarray]:
    X = test_df.select(feature_cols).to_numpy().astype(np.float32)
    mdl_gain = xgb.XGBRegressor(); mdl_gain.load_model(str(seg_dir / "gain_model.json"))
    mdl_stop = xgb.XGBRegressor(); mdl_stop.load_model(str(seg_dir / "stop_model.json"))
    mdl_dir = xgb.XGBClassifier(); mdl_dir.load_model(str(seg_dir / "direction_model.json"))
    mdl_spk = xgb.XGBClassifier(); mdl_spk.load_model(str(seg_dir / "spike_model.json"))

    gain = mdl_gain.predict(X).astype(np.float64)
    stop = mdl_stop.predict(X).astype(np.float64)
    direction_prob = mdl_dir.predict_proba(X)[:, 1].astype(np.float64)
    spike_prob = mdl_spk.predict_proba(X)[:, 1].astype(np.float64)
    spike_score = (direction_prob * spike_prob).astype(np.float64)
    rr = np.where(np.abs(stop) > 1e-9, np.abs(gain / stop), 0.0).astype(np.float64)
    y_direction = test_df["y_direction"].to_numpy().astype(np.int32)
    return {
        "gain": gain,
        "stop": stop,
        "direction_prob": direction_prob,
        "spike_prob": spike_prob,
        "spike_score": spike_score,
        "rr": rr,
        "y_direction": y_direction,
    }


def _segment_spike_grid(seg_key: str, current_spike: float) -> List[float]:
    vals = list(SPIKE_GRID_COMMON)
    vals.append(round(float(current_spike), 6))
    uniq = sorted({float(np.clip(v, 0.20, 0.80)) for v in vals})
    return uniq


def _summarize_mask(preds: Dict[str, np.ndarray], mask: np.ndarray, direction_thr: float) -> Dict[str, Any]:
    n = int(mask.size)
    passed = int(mask.sum())
    direction_pred = (preds["direction_prob"] >= float(direction_thr)).astype(np.int32)

    if passed <= 0:
        return {
            "pass_count": 0,
            "entry_rate_pct": 0.0,
            "avg_predicted_gain": 0.0,
            "avg_predicted_stop": 0.0,
            "avg_rr": 0.0,
            "spike_score_mean": 0.0,
            "spike_prob_mean": 0.0,
            "direction_prob_mean": 0.0,
            "direction_agreement_pct": 0.0,
        }

    gain = preds["gain"][mask]
    stop = preds["stop"][mask]
    rr = preds["rr"][mask]
    spike_score = preds["spike_score"][mask]
    spike_prob = preds["spike_prob"][mask]
    direction_prob = preds["direction_prob"][mask]
    direction_match = (direction_pred[mask] == preds["y_direction"][mask])

    return {
        "pass_count": passed,
        "entry_rate_pct": float((passed / n) * 100.0) if n > 0 else 0.0,
        "avg_predicted_gain": float(np.mean(gain)),
        "avg_predicted_stop": float(np.mean(stop)),
        "avg_rr": float(np.mean(rr)),
        "spike_score_mean": float(np.mean(spike_score)),
        "spike_prob_mean": float(np.mean(spike_prob)),
        "direction_prob_mean": float(np.mean(direction_prob)),
        "direction_agreement_pct": float(np.mean(direction_match) * 100.0),
    }


def _target_hits(metrics: Dict[str, Any]) -> int:
    hits = 0
    if TARGET_ZONE["entry_rate_min_pct"] <= float(metrics["entry_rate_pct"]) <= TARGET_ZONE["entry_rate_max_pct"]:
        hits += 1
    if float(metrics["avg_predicted_gain"]) >= TARGET_ZONE["avg_predicted_gain_min"]:
        hits += 1
    if float(metrics["avg_rr"]) >= TARGET_ZONE["avg_rr_min"]:
        hits += 1
    if float(metrics["spike_score_mean"]) >= TARGET_ZONE["spike_score_mean_min"]:
        hits += 1
    if float(metrics["direction_agreement_pct"]) >= TARGET_ZONE["direction_agreement_min_pct"]:
        hits += 1
    return hits


def _rank_key(metrics: Dict[str, Any]) -> tuple:
    target_hits = _target_hits(metrics)
    entry = float(metrics["entry_rate_pct"])
    target_entry_mid = (TARGET_ZONE["entry_rate_min_pct"] + TARGET_ZONE["entry_rate_max_pct"]) / 2.0
    entry_distance = abs(entry - target_entry_mid)
    return (
        target_hits,
        float(metrics["avg_predicted_gain"]),
        float(metrics["avg_rr"]),
        float(metrics["spike_score_mean"]),
        float(metrics["direction_agreement_pct"]),
        -entry_distance,
        float(metrics["pass_count"]),
    )


def _build_mask(preds: Dict[str, np.ndarray], *, direction_thr: float, spike_thr: float, score_thr: float, min_gain: float, rr_thr: float, max_stop_pct: float, disable_spike_gate: bool) -> np.ndarray:
    mask = (
        (preds["direction_prob"] >= float(direction_thr))
        & (preds["gain"] >= float(min_gain))
        & (preds["rr"] >= float(rr_thr))
        & (np.abs(preds["stop"]) <= float(max_stop_pct))
    )
    if not disable_spike_gate:
        mask = mask & (preds["spike_prob"] >= float(spike_thr)) & (preds["spike_score"] >= float(score_thr))
    return mask


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_ts = now_ts()

    engine = PredictionEngine()
    engine.load_models()

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "scope": "current_ultra_actual_predictor_path_base_gate_only",
        "target_zone": dict(TARGET_ZONE),
        "segments": {},
    }

    for seg_key in SEGMENTS:
        ds = _load_segment_dataset(seg_key)
        base_thresholds = _current_segment_thresholds(engine, seg_key)
        preds = _load_raw_predictions(ds["seg_dir"], list(ds["feature_cols"]), ds["test_df"])
        disable_spike_gate = (seg_key == "EOD_INDEX")

        current_mask = _build_mask(
            preds,
            direction_thr=float(base_thresholds["direction"]),
            spike_thr=float(base_thresholds.get("spike", 0.5)),
            score_thr=float(base_thresholds.get("score", 0.5)),
            min_gain=float(base_thresholds["min_gain"]),
            rr_thr=float(base_thresholds["rr_ratio"]),
            max_stop_pct=float(base_thresholds["max_stop_pct"]),
            disable_spike_gate=disable_spike_gate,
        )
        current_metrics = _summarize_mask(preds, current_mask, float(base_thresholds["direction"]))

        candidates: List[Dict[str, Any]] = []
        spike_grid = _segment_spike_grid(seg_key, float(base_thresholds.get("spike", 0.5)))
        for direction_thr in DIRECTION_GRID:
            for spike_thr in spike_grid:
                for score_thr in SCORE_GRID:
                    for min_gain in MIN_GAIN_GRID:
                        for rr_thr in RR_GRID:
                            mask = _build_mask(
                                preds,
                                direction_thr=direction_thr,
                                spike_thr=spike_thr,
                                score_thr=score_thr,
                                min_gain=min_gain,
                                rr_thr=rr_thr,
                                max_stop_pct=float(base_thresholds["max_stop_pct"]),
                                disable_spike_gate=disable_spike_gate,
                            )
                            metrics = _summarize_mask(preds, mask, direction_thr)
                            record = {
                                "direction_threshold": float(direction_thr),
                                "spike_threshold": float(spike_thr),
                                "score_threshold": float(score_thr),
                                "min_gain": float(min_gain),
                                "rr_ratio": float(rr_thr),
                                "max_stop_pct": float(base_thresholds["max_stop_pct"]),
                                "disable_spike_gate": bool(disable_spike_gate),
                                **metrics,
                                "target_hits": int(_target_hits(metrics)),
                            }
                            candidates.append(record)

        candidates.sort(key=_rank_key, reverse=True)
        best = candidates[0] if candidates else {}
        eligible = [row for row in candidates if int(row.get("target_hits", 0)) == 5]

        report["segments"][seg_key] = {
            "rows": {
                "raw": int(len(ds["df_raw"])),
                "features": int(len(ds["df_feat"])),
                "pair": int(len(ds["df_pair"])),
                "test": int(len(ds["test_df"])),
            },
            "feature_count": int(len(ds["feature_cols"])),
            "disable_spike_gate": bool(disable_spike_gate),
            "current_live_like_thresholds": dict(base_thresholds),
            "current_live_like_metrics": current_metrics,
            "best_candidate": best,
            "eligible_target_zone_count": int(len(eligible)),
            "top_candidates": candidates[:25],
        }

    out_json = LOGS_DIR / f"gate_sweep_results_{run_ts}.json"
    latest_json = LOGS_DIR / "gate_sweep_results_latest.json"
    out_md = LOGS_DIR / f"gate_sweep_results_{run_ts}.md"

    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    lines = [
        "# Gate Sweep Results",
        "",
        f"- generated_at: {report['generated_at']}",
        f"- scope: {report['scope']}",
        "",
    ]
    for seg_key, seg in report["segments"].items():
        cur = seg["current_live_like_metrics"]
        best = seg["best_candidate"]
        lines.extend([
            f"## {seg_key}",
            f"- disable_spike_gate: {seg['disable_spike_gate']}",
            f"- current_live_like_thresholds: {seg['current_live_like_thresholds']}",
            f"- current_live_like_entry_rate_pct: {cur['entry_rate_pct']}",
            f"- current_live_like_avg_predicted_gain: {cur['avg_predicted_gain']}",
            f"- current_live_like_avg_rr: {cur['avg_rr']}",
            f"- eligible_target_zone_count: {seg['eligible_target_zone_count']}",
            f"- best_candidate: {best}",
            "",
        ])
    out_md.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"GATE_SWEEP_JSON={out_json}")
    print(f"GATE_SWEEP_LATEST={latest_json}")
    print(f"GATE_SWEEP_MD={out_md}")


if __name__ == "__main__":
    main()
