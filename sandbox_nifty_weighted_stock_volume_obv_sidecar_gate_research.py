#!/usr/bin/env python3
"""
Research-only sidecar gate test for pruned weighted stock-volume OBV features.

Goal:
- keep the core NIFTY model unchanged
- use the pruned stock-weighted CE/PE volume feature subset as a sidecar gate
- test whether it can improve baseline candidate quality as a post-model ranker

This does not mutate production models.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import xgboost as xgb

from evaluate_ultra_full_current import _entry_simulation, _mode_profile
from sandbox_nifty_weighted_stock_volume_obv_pruning_research import (
    LOGS_DIR,
    ROOT,
    _prepare_frames,
    json_safe,
    now_ts,
)
from train_ultra_hybrid_fresh import train_direction, train_regressor, train_spike


SIDE_OUTPUTS = [
    "base_direction_prob",
    "base_spike_prob",
    "base_spike_score",
    "base_gain_pred",
    "base_stop_pred",
    "base_rr_pred",
]
KEEP_FRACTIONS = [0.20, 0.25, 0.33, 0.50, 0.67, 0.75, 1.00]
MIN_KEEP_COUNT = 10
PRUNED_FEATURES_FALLBACK = [
    "stockw_ce_obv_step_z",
    "stockw_pe_obv_step_z",
    "stockw_pe_obv_slope_3",
    "stockw_ce_flow_impulse",
    "stockw_pe_flow_impulse",
    "stockw_pe_breadth",
    "stockw_ce_cov",
    "stockw_ce_active_names",
    "stockw_pe_active_names",
    "stockw_obv_step_spread",
    "stockw_flow_impulse_spread",
    "stockw_breadth_spread",
]


def _load_pruned_features() -> List[str]:
    latest = ROOT / "logs" / "nifty_weighted_stock_volume_obv_pruning_research_latest.json"
    if latest.exists():
        try:
            payload = json.loads(latest.read_text(encoding="utf-8"))
            feats = [str(x) for x in ((payload.get("best_variant") or {}).get("features") or []) if str(x).strip()]
            if feats:
                return feats
        except Exception:
            pass
    return list(PRUNED_FEATURES_FALLBACK)


def _y_arrays(df) -> Dict[str, np.ndarray]:
    return {
        "direction": df["y_direction"].to_numpy().astype(np.int32),
        "gain": df["y_gain"].to_numpy().astype(np.float32),
        "stop": df["y_stop"].to_numpy().astype(np.float32),
        "spike": df["y_spike"].to_numpy().astype(np.int32),
    }


def _build_baseline_predictions(ctx: Dict[str, Any]) -> Dict[str, Any]:
    feature_cols = list(ctx["baseline_feature_cols"])
    params = dict(ctx["params"])

    train_df = ctx["train_base"]
    val_df = ctx["val_base"]
    test_df = ctx["test_base"]

    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(feature_cols).to_numpy().astype(np.float32)

    y_train = _y_arrays(train_df)
    y_val = _y_arrays(val_df)
    y_test = _y_arrays(test_df)

    direction_model, direction_thr, direction_metrics = train_direction(
        params=params,
        X_train=X_train,
        y_train=y_train["direction"],
        X_val=X_val,
        y_val=y_val["direction"],
        X_test=X_test,
        y_test=y_test["direction"],
    )
    gain_model, gain_metrics = train_regressor(
        params=params,
        X_train=X_train,
        y_train=y_train["gain"],
        X_val=X_val,
        y_val=y_val["gain"],
        X_test=X_test,
        y_test=y_test["gain"],
    )
    stop_model, stop_metrics = train_regressor(
        params=params,
        X_train=X_train,
        y_train=y_train["stop"],
        X_val=X_val,
        y_val=y_val["stop"],
        X_test=X_test,
        y_test=y_test["stop"],
    )
    spike_model, spike_thr, spike_metrics = train_spike(
        params=params,
        X_train=X_train,
        y_train=y_train["spike"],
        X_val=X_val,
        y_val=y_val["spike"],
        X_test=X_test,
        y_test=y_test["spike"],
    )

    def _preds(X: np.ndarray) -> Dict[str, np.ndarray]:
        gain_pred = gain_model.predict(X).astype(np.float64)
        stop_pred = stop_model.predict(X).astype(np.float64)
        direction_prob = direction_model.predict_proba(X)[:, 1].astype(np.float64)
        spike_prob = spike_model.predict_proba(X)[:, 1].astype(np.float64)
        rr_pred = np.where(np.abs(stop_pred) > 1e-9, np.abs(gain_pred / stop_pred), 0.0)
        return {
            "gain_pred": gain_pred,
            "stop_pred": stop_pred,
            "direction_prob": direction_prob,
            "spike_prob": spike_prob,
            "spike_score": direction_prob * spike_prob,
            "rr_pred": rr_pred,
        }

    baseline_metrics = {
        "direction_balanced_accuracy": float(direction_metrics["test_balanced_accuracy"]),
        "direction_accuracy": float(direction_metrics["test_accuracy"]),
        "spike_balanced_accuracy": float(spike_metrics["test_balanced_accuracy"]),
        "spike_accuracy": float(spike_metrics["test_accuracy"]),
        "class_score": float(
            0.5
            * (
                (0.7 * float(direction_metrics["test_balanced_accuracy"]) + 0.3 * float(direction_metrics["test_accuracy"]))
                + (0.65 * float(spike_metrics["test_balanced_accuracy"]) + 0.35 * float(spike_metrics["test_accuracy"]))
            )
        ),
        "gain_rmse": float(gain_metrics["rmse"]),
        "stop_rmse": float(stop_metrics["rmse"]),
        "combined_rmse": float(gain_metrics["rmse"] + stop_metrics["rmse"]),
    }

    return {
        "metrics": baseline_metrics,
        "thresholds": {
            "direction": float(direction_thr),
            "spike": float(spike_thr),
        },
        "splits": {
            "train": _preds(X_train),
            "val": _preds(X_val),
            "test": _preds(X_test),
        },
    }


def _candidate_mask(preds: Dict[str, np.ndarray], cfg: Dict[str, Any], gate_thresholds: Dict[str, float]) -> np.ndarray:
    return (
        (preds["direction_prob"] >= float(gate_thresholds["direction"]))
        & (preds["spike_prob"] >= float(gate_thresholds["spike"]))
    )


def _top_fraction_mask(scores: np.ndarray, pool_mask: np.ndarray, keep_fraction: float) -> np.ndarray:
    chosen = np.zeros_like(pool_mask, dtype=bool)
    pool_idx = np.flatnonzero(pool_mask)
    if pool_idx.size == 0:
        return chosen
    keep_n = max(1, int(np.ceil(pool_idx.size * float(keep_fraction))))
    ranked = pool_idx[np.argsort(scores[pool_idx])[::-1]]
    chosen[ranked[:keep_n]] = True
    return chosen


def _selection_stats(mask: np.ndarray, y_gain: np.ndarray, y_spike: np.ndarray, y_direction: np.ndarray) -> Dict[str, Any]:
    count = int(np.sum(mask))
    if count <= 0:
        return {
            "selected_count": 0,
            "selected_rate_pct": 0.0,
            "actual_mean_return_pct": 0.0,
            "actual_median_return_pct": 0.0,
            "actual_positive_rate": 0.0,
            "actual_spike_rate": 0.0,
            "actual_direction_rate": 0.0,
        }
    gains = y_gain[mask].astype(np.float64)
    spikes = y_spike[mask].astype(np.float64)
    dirs = y_direction[mask].astype(np.float64)
    return {
        "selected_count": count,
        "selected_rate_pct": float((count / len(mask)) * 100.0),
        "actual_mean_return_pct": float(np.mean(gains)),
        "actual_median_return_pct": float(np.median(gains)),
        "actual_positive_rate": float(np.mean(gains > 0.0)),
        "actual_spike_rate": float(np.mean(spikes == 1)),
        "actual_direction_rate": float(np.mean(dirs == 1)),
    }


def _choose_fraction(scores: np.ndarray, pool_mask: np.ndarray, y_gain: np.ndarray, y_spike: np.ndarray, y_direction: np.ndarray) -> Dict[str, Any]:
    pool_count = int(np.sum(pool_mask))
    rows: List[Dict[str, Any]] = []
    if pool_count <= 0:
        return {"keep_fraction": 1.0, "selection": _selection_stats(pool_mask, y_gain, y_spike, y_direction), "candidates": rows}
    min_keep = min(pool_count, max(MIN_KEEP_COUNT, int(np.ceil(pool_count * 0.10))))
    for frac in KEEP_FRACTIONS:
        mask = _top_fraction_mask(scores, pool_mask, frac)
        sel = _selection_stats(mask, y_gain, y_spike, y_direction)
        rows.append(
            {
                "keep_fraction": float(frac),
                "selection": sel,
            }
        )
    viable = [r for r in rows if int((r["selection"] or {}).get("selected_count", 0)) >= min_keep]
    if not viable:
        viable = rows
    viable.sort(
        key=lambda r: (
            float((r["selection"] or {}).get("actual_mean_return_pct", 0.0)),
            float((r["selection"] or {}).get("actual_spike_rate", 0.0)),
            float((r["selection"] or {}).get("actual_positive_rate", 0.0)),
        ),
        reverse=True,
    )
    best = viable[0]
    return {
        "keep_fraction": float(best["keep_fraction"]),
        "selection": best["selection"],
        "candidates": rows,
    }


def _same_count_baseline_mask(reference_mask: np.ndarray, baseline_scores: np.ndarray, candidate_pool: np.ndarray) -> np.ndarray:
    target_count = int(np.sum(reference_mask))
    chosen = np.zeros_like(candidate_pool, dtype=bool)
    pool_idx = np.flatnonzero(candidate_pool)
    if target_count <= 0 or pool_idx.size == 0:
        return chosen
    ranked = pool_idx[np.argsort(baseline_scores[pool_idx])[::-1]]
    chosen[ranked[:target_count]] = True
    return chosen


def _build_sidecar_frame(split_df, split_preds: Dict[str, np.ndarray], stock_features: List[str], include_baseline_outputs: bool) -> Tuple[np.ndarray, List[str]]:
    matrices = []
    feature_names: List[str] = []
    if include_baseline_outputs:
        for name in SIDE_OUTPUTS:
            source_name = name.replace("base_", "", 1)
            feature_names.append(name)
            matrices.append(np.asarray(split_preds[source_name], dtype=np.float32).reshape(-1, 1))
    stock_arr = split_df.select(stock_features).to_numpy().astype(np.float32)
    matrices.append(stock_arr)
    feature_names.extend(stock_features)
    return np.hstack(matrices), feature_names


def _train_sidecar(
    ctx: Dict[str, Any],
    baseline_bundle: Dict[str, Any],
    stock_features: List[str],
    include_baseline_outputs: bool,
) -> Dict[str, Any]:
    train_aug = ctx["train_aug"]
    val_aug = ctx["val_aug"]
    test_aug = ctx["test_aug"]

    X_train, feature_names = _build_sidecar_frame(train_aug, baseline_bundle["splits"]["train"], stock_features, include_baseline_outputs)
    X_val, _ = _build_sidecar_frame(val_aug, baseline_bundle["splits"]["val"], stock_features, include_baseline_outputs)
    X_test, _ = _build_sidecar_frame(test_aug, baseline_bundle["splits"]["test"], stock_features, include_baseline_outputs)

    y_train = _y_arrays(ctx["train_base"])
    y_val = _y_arrays(ctx["val_base"])
    y_test = _y_arrays(ctx["test_base"])

    side_params = dict(ctx["params"])
    side_params["n_estimators"] = int(min(int(side_params.get("n_estimators", 500) or 500), 500))
    side_params["max_depth"] = int(min(int(side_params.get("max_depth", 3) or 3), 3))

    model, thr, metrics = train_spike(
        params=side_params,
        X_train=X_train,
        y_train=y_train["spike"],
        X_val=X_val,
        y_val=y_val["spike"],
        X_test=X_test,
        y_test=y_test["spike"],
    )

    val_prob = model.predict_proba(X_val)[:, 1].astype(np.float64)
    test_prob = model.predict_proba(X_test)[:, 1].astype(np.float64)

    cfg = _mode_profile()
    candidate_val = _candidate_mask(baseline_bundle["splits"]["val"], cfg, baseline_bundle["thresholds"])
    candidate_test = _candidate_mask(baseline_bundle["splits"]["test"], cfg, baseline_bundle["thresholds"])

    val_choice = _choose_fraction(val_prob, candidate_val, y_val["gain"], y_val["spike"], y_val["direction"])
    keep_fraction = float(val_choice["keep_fraction"])
    test_mask = _top_fraction_mask(test_prob, candidate_test, keep_fraction)
    baseline_same_count_mask = _same_count_baseline_mask(test_mask, baseline_bundle["splits"]["test"]["spike_score"], candidate_test)

    return {
        "feature_count": int(len(feature_names)),
        "feature_names": feature_names,
        "threshold": float(thr),
        "metrics": metrics,
        "candidate_pool": {
            "val_count": int(np.sum(candidate_val)),
            "test_count": int(np.sum(candidate_test)),
        },
        "validation_keep_choice": val_choice,
        "test_selection": _selection_stats(test_mask, y_test["gain"], y_test["spike"], y_test["direction"]),
        "test_baseline_same_count": _selection_stats(
            baseline_same_count_mask,
            y_test["gain"],
            y_test["spike"],
            y_test["direction"],
        ),
        "test_candidate_pool": _selection_stats(candidate_test, y_test["gain"], y_test["spike"], y_test["direction"]),
        "delta_vs_same_count_baseline": {
            "actual_mean_return_pct": float(
                _selection_stats(test_mask, y_test["gain"], y_test["spike"], y_test["direction"])["actual_mean_return_pct"]
                - _selection_stats(baseline_same_count_mask, y_test["gain"], y_test["spike"], y_test["direction"])["actual_mean_return_pct"]
            ),
            "actual_spike_rate": float(
                _selection_stats(test_mask, y_test["gain"], y_test["spike"], y_test["direction"])["actual_spike_rate"]
                - _selection_stats(baseline_same_count_mask, y_test["gain"], y_test["spike"], y_test["direction"])["actual_spike_rate"]
            ),
            "actual_positive_rate": float(
                _selection_stats(test_mask, y_test["gain"], y_test["spike"], y_test["direction"])["actual_positive_rate"]
                - _selection_stats(baseline_same_count_mask, y_test["gain"], y_test["spike"], y_test["direction"])["actual_positive_rate"]
            ),
        },
    }


def run_research() -> Dict[str, Any]:
    ctx = _prepare_frames()
    stock_features = _load_pruned_features()
    baseline_bundle = _build_baseline_predictions(ctx)

    stock_only = _train_sidecar(ctx, baseline_bundle, stock_features, include_baseline_outputs=False)
    fusion = _train_sidecar(ctx, baseline_bundle, stock_features, include_baseline_outputs=True)

    variants = {
        "stock_only_gate": stock_only,
        "fusion_gate": fusion,
    }
    best_variant_name = max(
        variants.keys(),
        key=lambda name: (
            float((variants[name]["delta_vs_same_count_baseline"] or {}).get("actual_mean_return_pct", 0.0)),
            float((variants[name]["delta_vs_same_count_baseline"] or {}).get("actual_spike_rate", 0.0)),
            float((variants[name]["delta_vs_same_count_baseline"] or {}).get("actual_positive_rate", 0.0)),
        ),
    )
    best_variant = variants[best_variant_name]
    best_delta = best_variant["delta_vs_same_count_baseline"]
    verdict = "no_sidecar_lift"
    if (
        float(best_delta["actual_mean_return_pct"]) > 0.0
        and float(best_delta["actual_spike_rate"]) >= 0.0
    ):
        verdict = "sidecar_lift_found"

    return {
        "generated_at": datetime.now().isoformat(),
        "segment": ctx["seg_meta"].get("segment_key", "INTRADAY_INDEX_15M"),
        "target_symbol": "NIFTY",
        "source_table": ctx["source_table"],
        "source_type": ctx["source_type"],
        "rows": ctx["rows"],
        "overlap": ctx["overlap"],
        "mode_profile": _mode_profile(),
        "baseline": baseline_bundle,
        "pruned_stock_features": stock_features,
        "variants": variants,
        "best_variant": {
            "name": best_variant_name,
            **best_variant,
        },
        "verdict": verdict,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    best = report["best_variant"]
    best_delta = best["delta_vs_same_count_baseline"]
    lines = [
        "# NIFTY Pruned Stock-Volume Sidecar Gate Research",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Segment: `{report['segment']}` | Target symbol: `{report['target_symbol']}`",
        f"- Source table: `{report['source_table']}` | Source type: `{report['source_type']}`",
        f"- Verdict: `{report['verdict']}`",
        f"- Best variant: `{best['name']}`",
        f"- Overlap: `{report['overlap']['date_min']}` -> `{report['overlap']['date_max']}` | days `{report['overlap']['days']}`",
        "",
        "## Best Variant Delta Vs Same-Count Baseline",
        f"- Mean return delta: `{best_delta['actual_mean_return_pct']:.4f}`",
        f"- Spike-rate delta: `{best_delta['actual_spike_rate']:.4f}`",
        f"- Positive-rate delta: `{best_delta['actual_positive_rate']:.4f}`",
        "",
        "## Variants",
    ]
    for name, payload in report["variants"].items():
        d = payload["delta_vs_same_count_baseline"]
        sel = payload["test_selection"]
        cmp_sel = payload["test_baseline_same_count"]
        lines.append(
            f"- `{name}` keep `{payload['validation_keep_choice']['keep_fraction']:.2f}` | "
            f"test count `{sel['selected_count']}` vs baseline `{cmp_sel['selected_count']}` | "
            f"mean return delta `{d['actual_mean_return_pct']:.4f}` | spike-rate delta `{d['actual_spike_rate']:.4f}` | "
            f"positive-rate delta `{d['actual_positive_rate']:.4f}`"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = now_ts()
    report = run_research()
    out_json = LOGS_DIR / f"nifty_weighted_stock_volume_obv_sidecar_gate_research_{run_id}.json"
    out_md = LOGS_DIR / f"nifty_weighted_stock_volume_obv_sidecar_gate_research_{run_id}.md"
    latest_json = LOGS_DIR / "nifty_weighted_stock_volume_obv_sidecar_gate_research_latest.json"
    latest_md = LOGS_DIR / "nifty_weighted_stock_volume_obv_sidecar_gate_research_latest.md"
    text_json = json.dumps(report, indent=2, default=json_safe)
    text_md = render_markdown(report)
    out_json.write_text(text_json, encoding="utf-8")
    out_md.write_text(text_md, encoding="utf-8")
    latest_json.write_text(text_json, encoding="utf-8")
    latest_md.write_text(text_md, encoding="utf-8")
    print(text_json)


if __name__ == "__main__":
    main()
