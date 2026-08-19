#!/usr/bin/env python3
"""
Fixed-parameter ablation for the Gemini-style research feature patch on INTRADAY_INDEX_15M.

What it does:
- Reuses the post-patch research dataset builder.
- Compares three feature families against the deployed baseline:
  - pressure_only
  - relation_only
  - pressure_relation
- Uses one fixed candidate parameter set so the ablation isolates feature-family effect
  instead of re-running a broad hyperparameter search.

Evaluation only: no deployment / overwrite.
"""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

import sandbox_intraday_index_15m_option_buyer_tuner as buyer_tuner
import sandbox_ultra_hybrid_signal_capture_tuner as tuner


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
SEG_KEY = "INTRADAY_INDEX_15M"

PRESSURE_BASES = [
    "signal_range_to_body",
    "signal_directional_pressure",
    "signal_wick_skew",
    "signal_force_efficiency",
]

RELATION_BASES = list(tuner.RELATION_BASE_FEATURES)

VARIANTS: Dict[str, List[str]] = {
    "pressure_only": PRESSURE_BASES,
    "relation_only": RELATION_BASES,
    "pressure_relation": PRESSURE_BASES + RELATION_BASES,
}

FIXED_PARAMS = {
    "n_estimators": 2100,
    "learning_rate": 0.008,
    "max_depth": 2,
    "min_child_weight": 22.0,
    "subsample": 0.9,
    "colsample_bytree": 0.78,
    "reg_alpha": 1.0,
    "reg_lambda": 6.0,
    "gamma": 0.24,
}
FIXED_WEIGHTED = True
FIXED_PRUNE_THRESHOLD = 0.02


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
    if np.isnan(fv):
        return None
    return round(float(fv), d)


def _pair_cols_from_bases(bases: Sequence[str]) -> List[str]:
    out: List[str] = []
    for side in ("ce", "pe"):
        for base in bases:
            col = f"{side}_{str(base).strip()}"
            if col not in out:
                out.append(col)
    return out


def _variant_feature_cols(ds: Dict[str, Any], variant_name: str) -> List[str]:
    old_cols = [str(c) for c in list(ds.get("old_feature_cols") or []) if str(c).strip()]
    extras = _pair_cols_from_bases(VARIANTS[variant_name])
    return list(dict.fromkeys(old_cols + extras))


def _train_variant(
    ds: Dict[str, Any],
    feature_cols: List[str],
    baseline_metrics: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    pruned_cols, prune_info = tuner._probe_prune_features(
        params=FIXED_PARAMS,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        threshold=float(FIXED_PRUNE_THRESHOLD),
    )

    w_dir = tuner._make_sample_weight(ds["train_df"], "y_direction") if FIXED_WEIGHTED else None
    w_spk = tuner._make_sample_weight(ds["train_df"], "y_spike") if FIXED_WEIGHTED else None
    w_gain = tuner._make_sample_weight(ds["train_df"], "y_gain") if FIXED_WEIGHTED else None
    w_stop = tuner._make_sample_weight(ds["train_df"], "y_stop") if FIXED_WEIGHTED else None

    dir_model, dir_thr, dir_train = tuner._train_binary_head(
        params=FIXED_PARAMS,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_direction",
        sample_weight=w_dir,
    )
    spk_model, spk_thr, spk_train = tuner._train_binary_head(
        params=FIXED_PARAMS,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_spike",
        sample_weight=w_spk,
    )
    gain_model, gain_train = buyer_tuner._train_reg_head_robust(
        params=FIXED_PARAMS,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_gain",
        sample_weight=w_gain,
    )
    stop_model, stop_train = buyer_tuner._train_reg_head_robust(
        params=FIXED_PARAMS,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_stop",
        sample_weight=w_stop,
    )

    gain_model_eval, gain_cal = buyer_tuner._maybe_affine_calibrate_reg_head(
        model=gain_model,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        y_col="y_gain",
    )
    stop_model_eval, stop_cal = buyer_tuner._maybe_affine_calibrate_reg_head(
        model=stop_model,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        y_col="y_stop",
    )

    metrics = tuner._evaluate_models(
        test_df=ds["test_df"],
        feature_cols=pruned_cols,
        direction_model=dir_model,
        direction_thr=float(dir_thr),
        spike_model=spk_model,
        spike_thr=float(spk_thr),
        gain_model=gain_model_eval,
        stop_model=stop_model_eval,
    )
    overfit = tuner._overfit_risk(dir_train, spk_train, gain_train, stop_train)
    objective = buyer_tuner._option_buyer_objective(metrics=metrics, overfit=overfit, baseline_metrics=baseline_metrics)

    payload = {
        "params": copy.deepcopy(FIXED_PARAMS),
        "weighted": bool(FIXED_WEIGHTED),
        "feature_count_input": int(len(feature_cols)),
        "feature_count_after_prune": int(len(pruned_cols)),
        "prune_info": {
            "enabled": True,
            "threshold": float(FIXED_PRUNE_THRESHOLD),
            **prune_info,
        },
        "thresholds": {"direction": _round(dir_thr), "spike": _round(spk_thr)},
        "metrics": buyer_tuner._compact_metrics(metrics),
        "overfitting_risk": overfit,
        "regression_mode": {
            "gain_affine_calibration": gain_cal,
            "stop_affine_calibration": stop_cal,
        },
        "option_buyer_objective": _round(objective, 6),
    }
    runtime = {
        "feature_cols": pruned_cols,
        "thresholds": {"direction": float(dir_thr), "spike": float(spk_thr)},
        "models": {
            "direction": dir_model,
            "spike": spk_model,
            "gain": gain_model_eval,
            "stop": stop_model_eval,
        },
        "metrics_raw": metrics,
    }
    return payload, runtime


def _parse_holdout_list(v: str) -> List[int]:
    out: List[int] = []
    for p in str(v or "").split(","):
        t = p.strip()
        if not t:
            continue
        try:
            n = max(1, int(t))
        except Exception:
            continue
        if n not in out:
            out.append(n)
    return out if out else [2, 5, 10, 20]


def run_research(holdout_days_list: Sequence[int]) -> Dict[str, Any]:
    shadow_manifest = tuner._load_shadow_manifest()
    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "segment": SEG_KEY,
        "mode": "gemini_feature_ablation_fixed_param",
        "fixed_candidate_source": "buyer_ultrastable_guard_from_20260322_100958",
        "holdout_days_list": [int(x) for x in holdout_days_list],
        "variants": list(VARIANTS.keys()),
        "windows": [],
        "aggregate": {},
    }

    variant_aggregate: Dict[str, Dict[str, List[float] | int]] = {
        name: {
            "objective": [],
            "class_score": [],
            "signal_rate": [],
            "big_move": [],
            "rmse_improve": [],
            "wins": 0,
            "short_objective": [],
            "long_objective": [],
        }
        for name in VARIANTS
    }

    for h in holdout_days_list:
        ds = tuner._segment_dataset(seg_key=SEG_KEY, holdout_days=int(h))
        baseline_raw = buyer_tuner._evaluate_baseline(ds)
        shadow_raw = buyer_tuner._evaluate_shadow(ds, shadow_manifest=shadow_manifest)
        if not shadow_raw:
            shadow_raw = baseline_raw

        variants_out: Dict[str, Any] = {}
        best_name = ""
        best_obj = -1e12

        for variant_name in VARIANTS:
            cols = _variant_feature_cols(ds, variant_name)
            payload, runtime = _train_variant(ds=ds, feature_cols=cols, baseline_metrics=baseline_raw)
            metrics_raw = runtime["metrics_raw"]
            delta_base = buyer_tuner._delta_summary(metrics_raw, baseline_raw)
            delta_shadow = buyer_tuner._delta_summary(metrics_raw, shadow_raw)
            payload["delta_vs_baseline"] = delta_base
            payload["delta_vs_shadow"] = delta_shadow
            variants_out[variant_name] = payload

            variant_aggregate[variant_name]["objective"].append(float(payload.get("option_buyer_objective", 0.0) or 0.0))
            variant_aggregate[variant_name]["class_score"].append(float(delta_base.get("class_score") or 0.0))
            variant_aggregate[variant_name]["signal_rate"].append(float(delta_base.get("signal_rate") or 0.0))
            variant_aggregate[variant_name]["big_move"].append(float(delta_base.get("big_move_capture_spike_recall") or 0.0))
            variant_aggregate[variant_name]["rmse_improve"].append(float(delta_base.get("combined_rmse_improvement_pct") or 0.0))
            if int(h) <= 5:
                variant_aggregate[variant_name]["short_objective"].append(float(payload.get("option_buyer_objective", 0.0) or 0.0))
            else:
                variant_aggregate[variant_name]["long_objective"].append(float(payload.get("option_buyer_objective", 0.0) or 0.0))

            obj = float(payload.get("option_buyer_objective", -1e12) or -1e12)
            if obj > best_obj:
                best_obj = obj
                best_name = variant_name

        variant_aggregate[best_name]["wins"] = int(variant_aggregate[best_name]["wins"]) + 1
        report["windows"].append(
            {
                "holdout_days": int(h),
                "holdout_dates": list(ds.get("holdout_dates") or []),
                "rows": dict(ds.get("rows") or {}),
                "baseline_metrics": buyer_tuner._compact_metrics(baseline_raw),
                "shadow_metrics": buyer_tuner._compact_metrics(shadow_raw),
                "best_variant": best_name,
                "variants": variants_out,
            }
        )

    agg_variants: Dict[str, Any] = {}
    for name, block in variant_aggregate.items():
        def _mean(key: str) -> float:
            vals = list(block[key])  # type: ignore[index]
            return float(np.mean(vals)) if vals else 0.0

        agg_variants[name] = {
            "wins": int(block["wins"]),  # type: ignore[arg-type]
            "mean_objective": _round(_mean("objective"), 6),
            "mean_delta_vs_baseline": {
                "class_score": _round(_mean("class_score")),
                "signal_rate": _round(_mean("signal_rate")),
                "big_move_capture_spike_recall": _round(_mean("big_move")),
                "combined_rmse_improvement_pct": _round(_mean("rmse_improve")),
            },
            "mean_short_objective": _round(_mean("short_objective"), 6),
            "mean_long_objective": _round(_mean("long_objective"), 6),
        }
    report["aggregate"] = {"variants": agg_variants}
    return report


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_ts()
    out_json = LOGS_DIR / f"sandbox_intraday_index_15m_gemini_ablation_{stamp}.json"
    out_md = LOGS_DIR / f"sandbox_intraday_index_15m_gemini_ablation_{stamp}.md"
    latest_json = LOGS_DIR / "sandbox_intraday_index_15m_gemini_ablation_latest.json"
    latest_md = LOGS_DIR / "sandbox_intraday_index_15m_gemini_ablation_latest.md"

    txt_json = json.dumps(report, indent=2, default=json_safe)
    out_json.write_text(txt_json, encoding="utf-8")
    latest_json.write_text(txt_json, encoding="utf-8")

    lines: List[str] = [
        "# INTRADAY_INDEX_15M Gemini Feature Ablation",
        "",
        f"- Generated: {report.get('generated_at')}",
        f"- Holdout windows: {', '.join(str(x) for x in (report.get('holdout_days_list') or []))}",
        f"- Fixed candidate source: {report.get('fixed_candidate_source')}",
        "",
        "## Aggregate",
        "",
        "| Variant | Wins | Mean Obj | Mean Short Obj | Mean Long Obj | Class Δ | Signal Δ | BigMove Δ | Combined RMSE Improve % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    agg = dict(report.get("aggregate", {}).get("variants") or {})
    for name, row in agg.items():
        delta = dict(row.get("mean_delta_vs_baseline") or {})
        lines.append(
            "| {name} | {wins} | {obj:+.4f} | {sobj:+.4f} | {lobj:+.4f} | {cls:+.4f} | {sig:+.4f} | {big:+.4f} | {rmse:+.2f}% |".format(
                name=name,
                wins=int(row.get("wins", 0) or 0),
                obj=float(row.get("mean_objective", 0.0) or 0.0),
                sobj=float(row.get("mean_short_objective", 0.0) or 0.0),
                lobj=float(row.get("mean_long_objective", 0.0) or 0.0),
                cls=float(delta.get("class_score", 0.0) or 0.0),
                sig=float(delta.get("signal_rate", 0.0) or 0.0),
                big=float(delta.get("big_move_capture_spike_recall", 0.0) or 0.0),
                rmse=float(delta.get("combined_rmse_improvement_pct", 0.0) or 0.0),
            )
        )

    lines.append("")
    out_md.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    latest_md.write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")
    return out_json, out_md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-days-list", type=str, default="2,5,10,20")
    args = ap.parse_args()

    holdouts = _parse_holdout_list(args.holdout_days_list)
    report = run_research(holdout_days_list=holdouts)
    out_json, out_md = write_report(report)
    print(out_json)
    print(out_md)


if __name__ == "__main__":
    main()
