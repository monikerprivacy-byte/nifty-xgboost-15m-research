#!/usr/bin/env python3
"""
Tune INTRADAY_STOCKS_15M with consolidated research features and update tuned pack.

This script:
1) Loads the same base/train/val/test split used by the sandbox tuner.
2) Adds pre-move + EOD-behavior composite features from latest research findings.
3) Trains direction/spike/gain/stop heads.
4) Compares candidate vs current base on test and full.
5) Writes tuned artifacts (with backup) and a run report.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import polars as pl
import xgboost as xgb

import sandbox_ultra_hybrid_signal_capture_tuner as tuner


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
BASE_SEG_DIR = ROOT / "models" / "ultra_hybrid" / "intraday_stocks_15m"
DEFAULT_TUNED_SEG_DIR = ROOT / "models" / "ultra_hybrid_shadow" / "intraday_stocks_15m_signal_capture"


RESEARCH_FEATURES = [
    "research_ce_pressure",
    "research_pe_pressure",
    "research_ce_compression_break",
    "research_pe_compression_break",
    "research_ce_pre_move_energy",
    "research_pe_pre_move_energy",
    "research_ce_eod_behavior",
    "research_pe_eod_behavior",
    "research_ce_eod_voltrend",
    "research_pe_eod_voltrend",
    "research_flow_divergence",
    "research_energy_ratio",
    "research_eod_bias",
    "research_symmetry_break",
    "research_expansion_after_compression",
    "research_pre_move_trigger",
    "research_eod_regime_trigger",
]


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(v: Any, d: int = 4) -> Any:
    try:
        if v is None:
            return None
        f = float(v)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, d)
    except Exception:
        return None


def _f(df: pl.DataFrame, col: str) -> pl.Expr:
    if col in df.columns:
        return pl.col(col).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0)
    return pl.lit(0.0)


def _augment_research_features(df: pl.DataFrame) -> pl.DataFrame:
    ce_close_loc = _f(df, "ce_close_vs_range")
    pe_close_loc = _f(df, "pe_close_vs_range")
    ce_vol_ma = _f(df, "ce_volume_ma_ratio_3")
    pe_vol_ma = _f(df, "pe_volume_ma_ratio_3")
    ce_oi_ma = _f(df, "ce_oi_ma_ratio_3")
    pe_oi_ma = _f(df, "pe_oi_ma_ratio_3")
    ce_vol_oi_corr = _f(df, "ce_volume_oi_correlation_5").abs()
    pe_vol_oi_corr = _f(df, "pe_volume_oi_correlation_5").abs()
    ce_v15 = _f(df, "ce_intraday_volatility_15m").abs()
    pe_v15 = _f(df, "pe_intraday_volatility_15m").abs()
    ce_vwap_gap = _f(df, "ce_close_vwap_gap_15m").abs()
    pe_vwap_gap = _f(df, "pe_close_vwap_gap_15m").abs()
    ce_tr20 = _f(df, "ce_trend_strength_20").abs()
    pe_tr20 = _f(df, "pe_trend_strength_20").abs()
    ce_tr30 = _f(df, "ce_trend_strength_30").abs()
    pe_tr30 = _f(df, "pe_trend_strength_30").abs()
    ce_iv = _f(df, "ce_intraday_volatility").abs()
    pe_iv = _f(df, "pe_intraday_volatility").abs()
    ce_tte = _f(df, "ce_time_to_expiry_norm").abs()
    pe_tte = _f(df, "pe_time_to_expiry_norm").abs()
    ce_u1d = _f(df, "ce_underlying_return_1d").abs()
    pe_u1d = _f(df, "pe_underlying_return_1d").abs()
    align = _f(df, "ce_trend_alignment_15m_daily").abs()

    out = df.with_columns(
        [
            (ce_close_loc * ce_vol_ma * (pl.lit(1.0) + ce_oi_ma)).alias("research_ce_pressure"),
            (pe_close_loc * pe_vol_ma * (pl.lit(1.0) + pe_oi_ma)).alias("research_pe_pressure"),
            (ce_vol_ma / (pl.lit(1.0) + ce_vwap_gap)).alias("research_ce_compression_break"),
            (pe_vol_ma / (pl.lit(1.0) + pe_vwap_gap)).alias("research_pe_compression_break"),
            (ce_v15 * (pl.lit(1.0) + ce_vol_oi_corr)).alias("research_ce_pre_move_energy"),
            (pe_v15 * (pl.lit(1.0) + pe_vol_oi_corr)).alias("research_pe_pre_move_energy"),
            ((pl.lit(1.0) + ce_u1d) * (pl.lit(1.0) + ce_tte) * (pl.lit(1.0) + ce_tr20) * (pl.lit(1.0) + align)).alias(
                "research_ce_eod_behavior"
            ),
            ((pl.lit(1.0) + pe_u1d) * (pl.lit(1.0) + pe_tte) * (pl.lit(1.0) + pe_tr20) * (pl.lit(1.0) + align)).alias(
                "research_pe_eod_behavior"
            ),
            (ce_iv * (pl.lit(1.0) + ce_tr30)).alias("research_ce_eod_voltrend"),
            (pe_iv * (pl.lit(1.0) + pe_tr30)).alias("research_pe_eod_voltrend"),
        ]
    )

    out = out.with_columns(
        [
            (pl.col("research_ce_pressure") - pl.col("research_pe_pressure")).alias("research_flow_divergence"),
            (
                (pl.col("research_ce_pre_move_energy") + pl.lit(1e-6))
                / (pl.col("research_pe_pre_move_energy") + pl.lit(1e-6))
            ).alias("research_energy_ratio"),
            (pl.col("research_ce_eod_behavior") - pl.col("research_pe_eod_behavior")).alias("research_eod_bias"),
            ((ce_close_loc - pe_close_loc).abs() * (ce_vol_ma + pe_vol_ma)).alias("research_symmetry_break"),
            ((ce_v15 + pe_v15) / (pl.lit(1.0) + ce_vwap_gap + pe_vwap_gap)).alias("research_expansion_after_compression"),
        ]
    )

    out = out.with_columns(
        [
            (
                (pl.col("research_symmetry_break") >= 1.2)
                & (
                    (pl.col("research_ce_pressure") >= 1.3)
                    | (pl.col("research_pe_pressure") >= 1.3)
                )
            )
            .cast(pl.Float64)
            .alias("research_pre_move_trigger"),
            (((ce_tte + pe_tte) / 2.0 >= 0.40) & (align >= 0.5)).cast(pl.Float64).alias("research_eod_regime_trigger"),
        ]
    )
    out = out.with_columns(
        [pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0) for c in RESEARCH_FEATURES]
    )
    return out


def _load_base_pack(ds: Dict[str, Any]) -> Dict[str, Any]:
    old_meta = json.loads((BASE_SEG_DIR / "meta.json").read_text(encoding="utf-8"))
    base_dir_model = xgb.XGBClassifier()
    base_dir_model.load_model(str(BASE_SEG_DIR / "direction_model.json"))
    base_spk_model = xgb.XGBClassifier()
    base_spk_model.load_model(str(BASE_SEG_DIR / "spike_model.json"))
    base_gain_model = xgb.XGBRegressor()
    base_gain_model.load_model(str(BASE_SEG_DIR / "gain_model.json"))
    base_stop_model = xgb.XGBRegressor()
    base_stop_model.load_model(str(BASE_SEG_DIR / "stop_model.json"))
    return {
        "meta": old_meta,
        "thresholds": dict(ds["baseline_thresholds"]),
        "feature_cols": list(ds["old_feature_cols"]),
        "models": {
            "direction": base_dir_model,
            "spike": base_spk_model,
            "gain": base_gain_model,
            "stop": base_stop_model,
        },
    }


def _evaluate(frame: pl.DataFrame, feature_cols: List[str], thresholds: Dict[str, float], models: Dict[str, Any]) -> Dict[str, Any]:
    return tuner._evaluate_models(
        test_df=frame,
        feature_cols=feature_cols,
        direction_model=models["direction"],
        direction_thr=float(thresholds["direction"]),
        spike_model=models["spike"],
        spike_thr=float(thresholds["spike"]),
        gain_model=models["gain"],
        stop_model=models["stop"],
    )


def _delta(candidate: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    d = tuner._delta_metrics(candidate, base)
    return {
        "class_score": float(d["class_score"]),
        "direction_balanced_accuracy": float(d["direction_balanced_accuracy"]),
        "spike_balanced_accuracy": float(d["spike_balanced_accuracy"]),
        "signal_rate": float(d["signal_rate"]),
        "big_move_capture_spike_recall": float(d["big_move_capture_spike_recall"]),
        "gain_rmse_delta": float(d["gain_rmse"]),
        "stop_rmse_delta": float(d["stop_rmse"]),
        "combined_rmse_delta": float(d["combined_rmse"]),
        "gain_rmse_improvement_pct": float(tuner._rmse_improve_pct(candidate["gain_rmse"], base["gain_rmse"])),
        "stop_rmse_improvement_pct": float(tuner._rmse_improve_pct(candidate["stop_rmse"], base["stop_rmse"])),
        "combined_rmse_improvement_pct": float(tuner._rmse_improve_pct(candidate["combined_rmse"], base["combined_rmse"])),
    }


def _train_candidate(ds: Dict[str, Any], full_feature_cols: List[str]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    base_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {})
    )
    if not base_params:
        raise RuntimeError("missing base params")
    params = copy.deepcopy(base_params)
    params.pop("early_stopping_rounds", None)
    params.update(
        {
            "learning_rate": min(0.02, float(params.get("learning_rate", 0.02))),
            "n_estimators": max(int(params.get("n_estimators", 1200)), 1400),
            "max_depth": max(3, min(5, int(params.get("max_depth", 4)))),
            "min_child_weight": max(10.0, float(params.get("min_child_weight", 8.0))),
            "reg_lambda": max(3.0, float(params.get("reg_lambda", 1.0))),
            "reg_alpha": max(0.4, float(params.get("reg_alpha", 0.0))),
            "gamma": max(0.10, float(params.get("gamma", 0.0))),
            "subsample": min(0.95, max(0.80, float(params.get("subsample", 0.9)))),
            "colsample_bytree": min(0.90, max(0.70, float(params.get("colsample_bytree", 0.8)))),
        }
    )

    train_df = tuner.ensure_feature_cols(ds["train_df"], full_feature_cols)
    val_df = tuner.ensure_feature_cols(ds["val_df"], full_feature_cols)
    test_df = tuner.ensure_feature_cols(ds["test_df"], full_feature_cols)

    w_dir = tuner._make_sample_weight(train_df, "y_direction")
    w_spk = tuner._make_sample_weight(train_df, "y_spike")
    w_gain = tuner._make_sample_weight(train_df, "y_gain")
    w_stop = tuner._make_sample_weight(train_df, "y_stop")

    dir_model, dir_thr, dir_train = tuner._train_binary_head(
        params=params,
        feature_cols=full_feature_cols,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_direction",
        sample_weight=w_dir,
    )
    spk_model, spk_thr, spk_train = tuner._train_binary_head(
        params=params,
        feature_cols=full_feature_cols,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_spike",
        sample_weight=w_spk,
    )
    gain_model, gain_train = tuner._train_reg_head(
        params=params,
        feature_cols=full_feature_cols,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_gain",
        sample_weight=w_gain,
    )
    stop_model, stop_train = tuner._train_reg_head(
        params=params,
        feature_cols=full_feature_cols,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_stop",
        sample_weight=w_stop,
    )

    models = {"direction": dir_model, "spike": spk_model, "gain": gain_model, "stop": stop_model}
    thresholds = {"direction": float(dir_thr), "spike": float(spk_thr)}
    train_meta = {"direction": dir_train, "spike": spk_train, "gain": gain_train, "stop": stop_train}
    return models, thresholds, train_meta


def _write_models(
    out_dir: Path,
    models: Dict[str, Any],
    feature_cols: List[str],
    thresholds: Dict[str, float],
    base_meta: Dict[str, Any],
    report_stub: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    models["direction"].save_model(str(out_dir / "direction_model.json"))
    models["spike"].save_model(str(out_dir / "spike_model.json"))
    models["gain"].save_model(str(out_dir / "gain_model.json"))
    models["stop"].save_model(str(out_dir / "stop_model.json"))

    joblib.dump(feature_cols, out_dir / "feature_columns.pkl")
    joblib.dump(feature_cols, out_dir / "feature_columns_direction.pkl")
    joblib.dump(feature_cols, out_dir / "feature_columns_spike.pkl")
    joblib.dump(feature_cols, out_dir / "feature_columns_gain.pkl")
    joblib.dump(feature_cols, out_dir / "feature_columns_stop.pkl")

    meta = copy.deepcopy(base_meta)
    meta["feature_kept"] = int(len(feature_cols))
    meta["segment_thresholds"] = {
        "direction": float(thresholds["direction"]),
        "spike": float(thresholds["spike"]),
    }
    meta["model"] = str(out_dir / "direction_model.json")
    meta["heads"] = {
        "direction": str(out_dir / "direction_model.json"),
        "spike": str(out_dir / "spike_model.json"),
        "gain": str(out_dir / "gain_model.json"),
        "stop": str(out_dir / "stop_model.json"),
    }
    meta["feature_columns"] = str(out_dir / "feature_columns.pkl")
    meta["head_feature_columns"] = {
        "direction": str(out_dir / "feature_columns_direction.pkl"),
        "spike": str(out_dir / "feature_columns_spike.pkl"),
        "gain": str(out_dir / "feature_columns_gain.pkl"),
        "stop": str(out_dir / "feature_columns_stop.pkl"),
    }
    tc = dict(meta.get("training_context") or {})
    tc.update(
        {
            "run_id": f"research_all_{_now_ts()}",
            "run_type": "research_all_functions_tuned_update",
            "created_at": _now_iso(),
            "feature_count": int(len(feature_cols)),
            "notes": [
                "includes_pre_move_composites",
                "includes_eod_behavior_composites",
                "includes_gap_calculus_signal_timing_blocks",
            ],
        }
    )
    meta["training_context"] = tc
    meta["research_update_report"] = report_stub
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-days", type=int, default=2)
    ap.add_argument("--out-seg-dir", type=str, default=str(DEFAULT_TUNED_SEG_DIR))
    ap.add_argument("--no-backup", action="store_true")
    args = ap.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    holdout_days = max(1, int(args.holdout_days))
    out_seg_dir = Path(str(args.out_seg_dir)).expanduser()

    ds = tuner._segment_dataset("INTRADAY_STOCKS_15M", holdout_days=holdout_days)
    base_pack = _load_base_pack(ds)

    train_aug = _augment_research_features(ds["train_df"])
    val_aug = _augment_research_features(ds["val_df"])
    test_aug = _augment_research_features(ds["test_df"])
    full_aug = pl.concat([train_aug, val_aug, test_aug], how="vertical_relaxed")
    full_base = pl.concat([ds["train_df"], ds["val_df"], ds["test_df"]], how="vertical_relaxed")

    full_feature_cols = list(dict.fromkeys(
        list(ds["old_feature_cols"])
        + list(tuner.GAP_BASE_FEATURES)
        + list(tuner.CALCULUS_BASE_FEATURES)
        + list(tuner.SIGNAL_CAPTURE_BASES)
        + list(tuner.TIMING_BASE_FEATURES)
        + list(tuner.RELATION_BASE_FEATURES)
        + list(RESEARCH_FEATURES)
    ))
    # Keep only CE/PE paired-style columns + research composites.
    filtered: List[str] = []
    for c in full_feature_cols:
        cc = str(c).strip()
        if not cc:
            continue
        if cc.startswith(("ce_", "pe_", "research_")):
            filtered.append(cc)
    full_feature_cols = list(dict.fromkeys(filtered))

    train_aug = tuner.ensure_feature_cols(train_aug, full_feature_cols)
    val_aug = tuner.ensure_feature_cols(val_aug, full_feature_cols)
    test_aug = tuner.ensure_feature_cols(test_aug, full_feature_cols)
    full_aug = tuner.ensure_feature_cols(full_aug, full_feature_cols)

    models, thresholds, train_meta = _train_candidate(
        ds={"train_df": train_aug, "val_df": val_aug, "test_df": test_aug, "seg_meta": ds["seg_meta"]},
        full_feature_cols=full_feature_cols,
    )

    cand_test = _evaluate(test_aug, full_feature_cols, thresholds, models)
    cand_full = _evaluate(full_aug, full_feature_cols, thresholds, models)
    base_test = _evaluate(ds["test_df"], base_pack["feature_cols"], base_pack["thresholds"], base_pack["models"])
    base_full_metrics = _evaluate(full_base, base_pack["feature_cols"], base_pack["thresholds"], base_pack["models"])

    delta_test = _delta(cand_test, base_test)
    delta_full = _delta(cand_full, base_full_metrics)
    hard_gate = {
        "class_score_non_negative": bool(delta_test["class_score"] >= 0.0),
        "gain_rmse_no_degradation": bool(delta_test["gain_rmse_improvement_pct"] >= 0.0 and delta_full["gain_rmse_improvement_pct"] >= 0.0),
        "stop_rmse_no_degradation": bool(delta_test["stop_rmse_improvement_pct"] >= 0.0 and delta_full["stop_rmse_improvement_pct"] >= 0.0),
        "combined_rmse_no_degradation": bool(delta_test["combined_rmse_improvement_pct"] >= 0.0 and delta_full["combined_rmse_improvement_pct"] >= 0.0),
    }
    hard_gate["all_pass"] = bool(
        hard_gate["class_score_non_negative"]
        and hard_gate["gain_rmse_no_degradation"]
        and hard_gate["stop_rmse_no_degradation"]
        and hard_gate["combined_rmse_no_degradation"]
    )

    backup_dir = None
    if out_seg_dir.exists() and not bool(args.no_backup):
        backup_dir = LOGS_DIR / f"intraday_stocks_15m_tuned_backup_{_now_ts()}"
        shutil.copytree(out_seg_dir, backup_dir)

    report_stub = {
        "updated_at": _now_iso(),
        "holdout_dates": list(ds["holdout_dates"]),
        "rows": ds["rows"],
        "feature_count": int(len(full_feature_cols)),
        "hard_gate": hard_gate,
        "delta_test": delta_test,
        "delta_full": delta_full,
    }
    _write_models(
        out_dir=out_seg_dir,
        models=models,
        feature_cols=full_feature_cols,
        thresholds=thresholds,
        base_meta=base_pack["meta"],
        report_stub=report_stub,
    )

    report = {
        "generated_at": _now_iso(),
        "segment": "INTRADAY_STOCKS_15M",
        "holdout_days": int(holdout_days),
        "holdout_dates": list(ds["holdout_dates"]),
        "rows": ds["rows"],
        "out_seg_dir": str(out_seg_dir),
        "backup_dir": str(backup_dir) if backup_dir else None,
        "feature_count": int(len(full_feature_cols)),
        "research_features": list(RESEARCH_FEATURES),
        "thresholds": thresholds,
        "base_test": {k: _round(v) for k, v in base_test.items()},
        "candidate_test": {k: _round(v) for k, v in cand_test.items()},
        "base_full": {k: _round(v) for k, v in base_full_metrics.items()},
        "candidate_full": {k: _round(v) for k, v in cand_full.items()},
        "delta_test": {k: _round(v) for k, v in delta_test.items()},
        "delta_full": {k: _round(v) for k, v in delta_full.items()},
        "hard_gate": hard_gate,
        "train_meta": train_meta,
    }

    ts = _now_ts()
    out_json = LOGS_DIR / f"tune_intraday_stocks_15m_research_all_{ts}.json"
    out_md = LOGS_DIR / f"tune_intraday_stocks_15m_research_all_{ts}.md"
    latest_json = LOGS_DIR / "tune_intraday_stocks_15m_research_all_latest.json"
    latest_md = LOGS_DIR / "tune_intraday_stocks_15m_research_all_latest.md"

    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    latest_json.write_text(out_json.read_text(encoding="utf-8"), encoding="utf-8")

    lines = [
        "# INTRADAY_STOCKS_15M Research-All Tuning",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Holdout dates: {', '.join(report['holdout_dates'])}",
        f"- Out dir: {report['out_seg_dir']}",
        f"- Backup dir: {report['backup_dir']}",
        f"- Feature count: {report['feature_count']}",
        f"- Thresholds: {report['thresholds']}",
        "",
        "## Test Delta (Candidate - Base)",
        "",
        f"- class_score: {report['delta_test']['class_score']}",
        f"- direction_balanced_accuracy: {report['delta_test']['direction_balanced_accuracy']}",
        f"- spike_balanced_accuracy: {report['delta_test']['spike_balanced_accuracy']}",
        f"- signal_rate: {report['delta_test']['signal_rate']}",
        f"- big_move_capture_spike_recall: {report['delta_test']['big_move_capture_spike_recall']}",
        f"- gain_rmse_improvement_pct: {report['delta_test']['gain_rmse_improvement_pct']}",
        f"- stop_rmse_improvement_pct: {report['delta_test']['stop_rmse_improvement_pct']}",
        f"- combined_rmse_improvement_pct: {report['delta_test']['combined_rmse_improvement_pct']}",
        "",
        f"- Hard gate: {report['hard_gate']}",
        "",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")
    latest_md.write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
