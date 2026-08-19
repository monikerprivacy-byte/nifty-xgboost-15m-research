#!/usr/bin/env python3
"""
Stability Patch v3 for INTRADAY_INDEX_15M.

Design:
- Keep Direction + Spike heads frozen from current production ultra-hybrid segment.
- Retrain Gain + Stop heads using Run5-style setup:
  - session regime features
  - volatility ratio scaling
  - Huber regression
- Build shadow artifacts only (no production promotion).
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)

from micro_alpha_integration_intraday_index import SEG_KEY, _build_dataset
from train_ultra_hybrid_best_mix import eval_head_models
from train_ultra_hybrid_fresh import ensure_feature_cols


ROOT = Path(__file__).resolve().parent
BASE_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid" / "ultra_hybrid_manifest.json"
SHADOW_ROOT = ROOT / "models" / "ultra_hybrid_shadow"
SHADOW_SEG_DIR = SHADOW_ROOT / "intraday_index_15m_stability_v3"
SHADOW_MANIFEST_PATH = SHADOW_ROOT / "ultra_hybrid_manifest_shadow.json"
SHADOW_MANIFEST_V3_PATH = SHADOW_ROOT / "ultra_hybrid_manifest_stability_v3.json"
SHADOW_META_PATH = SHADOW_SEG_DIR / "meta.json"
LOGS_DIR = ROOT / "logs"

REGIME_BASES = [
    "session_regime_open",
    "session_regime_midday",
    "session_regime_close",
    "session_regime_code",
]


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


def _append_unique(base: Sequence[str], extras: Sequence[str]) -> List[str]:
    out = list(base)
    for c in extras:
        s = str(c).strip()
        if s and s not in out:
            out.append(s)
    return out


def _side_cols(bases: Sequence[str]) -> List[str]:
    out: List[str] = []
    for side in ("ce", "pe"):
        for b in bases:
            out.append(f"{side}_{b}")
    return out


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def _class_bundle(y_dir: np.ndarray, pred_dir: np.ndarray, y_spk: np.ndarray, pred_spk: np.ndarray) -> Dict[str, float]:
    d_bal = float(balanced_accuracy_score(y_dir, pred_dir))
    d_f1 = float(f1_score(y_dir, pred_dir, zero_division=0))
    p_bal = float(balanced_accuracy_score(y_spk, pred_spk))
    p_f1 = float(f1_score(y_spk, pred_spk, zero_division=0))
    class_score = 0.5 * ((0.7 * d_bal + 0.3 * d_f1) + (0.65 * p_bal + 0.35 * p_f1))
    return {
        "direction_balanced_accuracy": d_bal,
        "direction_f1": d_f1,
        "spike_balanced_accuracy": p_bal,
        "spike_f1": p_f1,
        "class_score": float(class_score),
    }


def _add_session_regime(df: pl.DataFrame, time_col: str) -> pl.DataFrame:
    if time_col == "ts" and "ts" in df.columns:
        out = df.with_columns((pl.col("ts").dt.hour() * 60 + pl.col("ts").dt.minute()).alias("_minute_of_day"))
        cond_open = (pl.col("_minute_of_day") >= 9 * 60 + 15) & (pl.col("_minute_of_day") < 10 * 60 + 30)
        cond_mid = (pl.col("_minute_of_day") >= 10 * 60 + 30) & (pl.col("_minute_of_day") < 13 * 60 + 30)
        cond_close = (pl.col("_minute_of_day") >= 13 * 60 + 30) & (pl.col("_minute_of_day") <= 15 * 60 + 30)
    else:
        out = df
        cond_open = pl.lit(False)
        cond_mid = pl.lit(True)
        cond_close = pl.lit(False)

    out = out.with_columns(
        [
            pl.when(cond_open).then(pl.lit(1.0)).otherwise(pl.lit(0.0)).alias("session_regime_open"),
            pl.when(cond_mid).then(pl.lit(1.0)).otherwise(pl.lit(0.0)).alias("session_regime_midday"),
            pl.when(cond_close).then(pl.lit(1.0)).otherwise(pl.lit(0.0)).alias("session_regime_close"),
            pl.when(cond_open)
            .then(pl.lit(1.0))
            .when(cond_close)
            .then(pl.lit(-1.0))
            .otherwise(pl.lit(0.0))
            .alias("session_regime_code"),
        ]
    )
    out = out.with_columns(
        [
            pl.col("session_regime_open").alias("ce_session_regime_open"),
            pl.col("session_regime_midday").alias("ce_session_regime_midday"),
            pl.col("session_regime_close").alias("ce_session_regime_close"),
            pl.col("session_regime_code").alias("ce_session_regime_code"),
            pl.col("session_regime_open").alias("pe_session_regime_open"),
            pl.col("session_regime_midday").alias("pe_session_regime_midday"),
            pl.col("session_regime_close").alias("pe_session_regime_close"),
            pl.col("session_regime_code").alias("pe_session_regime_code"),
        ]
    )
    if "_minute_of_day" in out.columns:
        out = out.drop("_minute_of_day")
    return out


def _add_intraday_vol_ratio(df: pl.DataFrame, time_col: str) -> pl.DataFrame:
    required = {"symbol", "date", time_col, "underlying_price"}
    if not required.issubset(set(df.columns)):
        out = df.with_columns(pl.lit(1.0).alias("intraday_volatility_ratio"))
        return out.with_columns(
            [
                pl.col("intraday_volatility_ratio").alias("ce_intraday_volatility_ratio"),
                pl.col("intraday_volatility_ratio").alias("pe_intraday_volatility_ratio"),
            ]
        )

    uniq = (
        df.select(
            [
                pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
                pl.col("date").cast(pl.Date, strict=False).alias("date"),
                pl.col(time_col),
                pl.col("underlying_price").cast(pl.Float64, strict=False).alias("underlying_price"),
            ]
        )
        .drop_nulls(["symbol", "date", time_col, "underlying_price"])
        .unique(subset=["symbol", "date", time_col], keep="last")
        .sort(["symbol", "date", time_col])
    )
    if uniq.is_empty():
        out = df.with_columns(pl.lit(1.0).alias("intraday_volatility_ratio"))
        return out.with_columns(
            [
                pl.col("intraday_volatility_ratio").alias("ce_intraday_volatility_ratio"),
                pl.col("intraday_volatility_ratio").alias("pe_intraday_volatility_ratio"),
            ]
        )

    uniq = uniq.with_columns(
        (
            pl.col("underlying_price") / pl.col("underlying_price").shift(1).over(["symbol", "date"])
        ).log().fill_nan(0.0).fill_null(0.0).alias("_ret_log")
    )
    daily = (
        uniq.group_by(["symbol", "date"])
        .agg(pl.col("_ret_log").std().alias("daily_vol"))
        .sort(["symbol", "date"])
        .with_columns(pl.col("daily_vol").fill_null(0.0).fill_nan(0.0))
        .with_columns(
            pl.col("daily_vol")
            .shift(1)
            .rolling_mean(window_size=20)
            .over("symbol")
            .alias("daily_vol_20")
        )
        .with_columns(
            pl.when(pl.col("daily_vol_20") > 1e-9)
            .then(pl.col("daily_vol") / pl.col("daily_vol_20"))
            .otherwise(pl.lit(1.0))
            .alias("intraday_volatility_ratio")
        )
        .with_columns(pl.col("intraday_volatility_ratio").fill_null(1.0).fill_nan(1.0).clip(0.6, 1.8))
        .select(["symbol", "date", "intraday_volatility_ratio"])
    )

    out = df.with_columns(
        [
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("date").cast(pl.Date, strict=False).alias("date"),
        ]
    ).join(daily, on=["symbol", "date"], how="left")
    out = out.with_columns(pl.col("intraday_volatility_ratio").fill_null(1.0).fill_nan(1.0).clip(0.6, 1.8))
    return out.with_columns(
        [
            pl.col("intraday_volatility_ratio").alias("ce_intraday_volatility_ratio"),
            pl.col("intraday_volatility_ratio").alias("pe_intraday_volatility_ratio"),
        ]
    )


def _enrich_splits(ds: Dict[str, Any]) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    time_col = str(ds["time_col"])
    train_df = ds["train_df"].with_columns(pl.lit("train").alias("_split"))
    val_df = ds["val_df"].with_columns(pl.lit("val").alias("_split"))
    test_df = ds["test_df"].with_columns(pl.lit("test").alias("_split"))
    all_df = pl.concat([train_df, val_df, test_df], how="vertical_relaxed").sort(time_col)
    all_df = _add_session_regime(all_df, time_col=time_col)
    all_df = _add_intraday_vol_ratio(all_df, time_col=time_col)
    tr = all_df.filter(pl.col("_split") == "train").drop("_split")
    va = all_df.filter(pl.col("_split") == "val").drop("_split")
    te = all_df.filter(pl.col("_split") == "test").drop("_split")
    return tr, va, te


def _train_huber_reg(
    feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    y_col: str,
    params: Dict[str, Any],
) -> Tuple[xgb.XGBRegressor, Dict[str, Any]]:
    train_df = ensure_feature_cols(train_df, feature_cols)
    val_df = ensure_feature_cols(val_df, feature_cols)
    test_df = ensure_feature_cols(test_df, feature_cols)

    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(feature_cols).to_numpy().astype(np.float32)
    y_train = train_df[y_col].to_numpy().astype(np.float32)
    y_val = val_df[y_col].to_numpy().astype(np.float32)
    y_test = test_df[y_col].to_numpy().astype(np.float32)

    p = copy.deepcopy(params or {})
    p["objective"] = "reg:pseudohubererror"
    p["eval_metric"] = "rmse"
    p.pop("scale_pos_weight", None)
    p.setdefault("n_jobs", 6)
    p.setdefault("random_state", 42)
    p.setdefault("tree_method", "hist")

    model = xgb.XGBRegressor(**p)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    m_train = _reg_metrics(y_train, model.predict(X_train))
    m_val = _reg_metrics(y_val, model.predict(X_val))
    m_test = _reg_metrics(y_test, model.predict(X_test))
    return model, {
        "params_effective": copy.deepcopy(p),
        "train_rmse": float(m_train["rmse"]),
        "val_rmse": float(m_val["rmse"]),
        "test_rmse": float(m_test["rmse"]),
        "train_mae": float(m_train["mae"]),
        "val_mae": float(m_val["mae"]),
        "test_mae": float(m_test["mae"]),
        "val_minus_train_rmse": float(m_val["rmse"] - m_train["rmse"]),
    }


def _evaluate_partial(
    test_df: pl.DataFrame,
    old_feature_cols: List[str],
    reg_feature_cols: List[str],
    seg_dir: Path,
    direction_thr: float,
    spike_thr: float,
    gain_model: xgb.XGBRegressor,
    stop_model: xgb.XGBRegressor,
    vol_clip_min: float,
    vol_clip_max: float,
) -> Dict[str, Any]:
    old_df = ensure_feature_cols(test_df, old_feature_cols)
    reg_df = ensure_feature_cols(test_df, reg_feature_cols)

    X_old = old_df.select(old_feature_cols).to_numpy().astype(np.float32)
    X_reg = reg_df.select(reg_feature_cols).to_numpy().astype(np.float32)
    y_dir = test_df["y_direction"].to_numpy().astype(np.int32)
    y_spk = test_df["y_spike"].to_numpy().astype(np.int32)
    y_gain = test_df["y_gain"].to_numpy().astype(np.float32)
    y_stop = test_df["y_stop"].to_numpy().astype(np.float32)

    mdl_dir = xgb.XGBClassifier()
    mdl_spk = xgb.XGBClassifier()
    mdl_dir.load_model(str(seg_dir / "direction_model.json"))
    mdl_spk.load_model(str(seg_dir / "spike_model.json"))

    pred_dir = (mdl_dir.predict_proba(X_old)[:, 1] >= float(direction_thr)).astype(np.int32)
    pred_spk = (mdl_spk.predict_proba(X_old)[:, 1] >= float(spike_thr)).astype(np.int32)
    pred_gain = gain_model.predict(X_reg).astype(np.float32)
    pred_stop = stop_model.predict(X_reg).astype(np.float32)

    ratio = np.ones_like(pred_gain, dtype=np.float32)
    if "intraday_volatility_ratio" in reg_df.columns:
        ratio = reg_df["intraday_volatility_ratio"].to_numpy().astype(np.float32)
        ratio = np.clip(ratio, float(vol_clip_min), float(vol_clip_max))
    pred_gain = np.clip(pred_gain * ratio, -100.0, 300.0)
    pred_stop = np.clip(pred_stop * ratio, -15.0, 15.0)

    cls = _class_bundle(y_dir, pred_dir, y_spk, pred_spk)
    g = _reg_metrics(y_gain, pred_gain)
    s = _reg_metrics(y_stop, pred_stop)
    return {
        **cls,
        "gain_rmse": float(g["rmse"]),
        "gain_mae": float(g["mae"]),
        "stop_rmse": float(s["rmse"]),
        "stop_mae": float(s["mae"]),
        "combined_rmse": float(g["rmse"] + s["rmse"]),
        "combined_mae": float(g["mae"] + s["mae"]),
        "vol_ratio_mean": float(np.mean(ratio)) if len(ratio) else 1.0,
        "vol_ratio_min": float(np.min(ratio)) if len(ratio) else 1.0,
        "vol_ratio_max": float(np.max(ratio)) if len(ratio) else 1.0,
    }


def _build_shadow_pack() -> Dict[str, Any]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    SHADOW_ROOT.mkdir(parents=True, exist_ok=True)
    SHADOW_SEG_DIR.mkdir(parents=True, exist_ok=True)

    ds = _build_dataset(holdout_days=2)
    train_df, val_df, test_df = _enrich_splits(ds)

    base_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {}) or {})
    if not base_params:
        raise RuntimeError(f"{SEG_KEY}: missing base params")

    regime_cols = _side_cols(REGIME_BASES)
    reg_cols = _append_unique(ds["reg_feature_cols"], regime_cols)
    reg_params = copy.deepcopy(base_params)
    reg_params.pop("early_stopping_rounds", None)
    reg_params["learning_rate"] = 0.005
    reg_params["n_estimators"] = 2500
    reg_params["max_depth"] = 6
    reg_params["min_child_weight"] = 25
    reg_params["reg_lambda"] = 5.0

    gain_model, gain_train = _train_huber_reg(
        feature_cols=reg_cols,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_gain",
        params=reg_params,
    )
    stop_model, stop_train = _train_huber_reg(
        feature_cols=reg_cols,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_stop",
        params=reg_params,
    )

    baseline_eval = eval_head_models(
        test_df=test_df,
        feature_cols=ds["old_feature_cols"],
        seg_dir=ds["seg_dir"],
        direction_thr=float(ds["baseline_thresholds"]["direction"]),
        spike_thr=float(ds["baseline_thresholds"]["spike"]),
    )
    patch_eval = _evaluate_partial(
        test_df=test_df,
        old_feature_cols=list(ds["old_feature_cols"]),
        reg_feature_cols=list(reg_cols),
        seg_dir=ds["seg_dir"],
        direction_thr=float(ds["baseline_thresholds"]["direction"]),
        spike_thr=float(ds["baseline_thresholds"]["spike"]),
        gain_model=gain_model,
        stop_model=stop_model,
        vol_clip_min=0.6,
        vol_clip_max=1.8,
    )

    delta_vs_baseline = {
        "class_score": float(patch_eval["class_score"] - baseline_eval["class_score"]),
        "direction_balanced_accuracy": float(
            patch_eval["direction_balanced_accuracy"] - baseline_eval["direction_balanced_accuracy"]
        ),
        "spike_balanced_accuracy": float(
            patch_eval["spike_balanced_accuracy"] - baseline_eval["spike_balanced_accuracy"]
        ),
        "gain_rmse": float(patch_eval["gain_rmse"] - baseline_eval["gain_rmse"]),
        "stop_rmse": float(patch_eval["stop_rmse"] - baseline_eval["stop_rmse"]),
        "combined_rmse": float(patch_eval["combined_rmse"] - baseline_eval["combined_rmse"]),
    }
    gain_improve_pct = (
        (float(baseline_eval["gain_rmse"]) - float(patch_eval["gain_rmse"])) / float(baseline_eval["gain_rmse"]) * 100.0
        if float(baseline_eval["gain_rmse"]) > 1e-9
        else 0.0
    )
    stop_improve_pct = (
        (float(baseline_eval["stop_rmse"]) - float(patch_eval["stop_rmse"])) / float(baseline_eval["stop_rmse"]) * 100.0
        if float(baseline_eval["stop_rmse"]) > 1e-9
        else 0.0
    )

    direction_model_path = SHADOW_SEG_DIR / "direction_model.json"
    spike_model_path = SHADOW_SEG_DIR / "spike_model.json"
    gain_model_path = SHADOW_SEG_DIR / "gain_model.json"
    stop_model_path = SHADOW_SEG_DIR / "stop_model.json"
    shared_feature_path = SHADOW_SEG_DIR / "feature_columns.pkl"
    direction_feature_path = SHADOW_SEG_DIR / "feature_columns_direction.pkl"
    spike_feature_path = SHADOW_SEG_DIR / "feature_columns_spike.pkl"
    gain_feature_path = SHADOW_SEG_DIR / "feature_columns_gain.pkl"
    stop_feature_path = SHADOW_SEG_DIR / "feature_columns_stop.pkl"

    direction_src = ds["seg_dir"] / "direction_model.json"
    spike_src = ds["seg_dir"] / "spike_model.json"
    if not direction_src.exists() or not spike_src.exists():
        raise FileNotFoundError("Baseline direction/spike model missing; cannot build stability patch")
    direction_model_path.write_bytes(direction_src.read_bytes())
    spike_model_path.write_bytes(spike_src.read_bytes())
    gain_model.save_model(str(gain_model_path))
    stop_model.save_model(str(stop_model_path))

    joblib.dump(list(ds["old_feature_cols"]), shared_feature_path)
    joblib.dump(list(ds["old_feature_cols"]), direction_feature_path)
    joblib.dump(list(ds["old_feature_cols"]), spike_feature_path)
    joblib.dump(list(reg_cols), gain_feature_path)
    joblib.dump(list(reg_cols), stop_feature_path)

    rel = lambda p: str(p.relative_to(ROOT))
    head_feature_columns = {
        "direction": rel(direction_feature_path),
        "spike": rel(spike_feature_path),
        "gain": rel(gain_feature_path),
        "stop": rel(stop_feature_path),
    }

    seg_meta = copy.deepcopy(ds["seg_meta"])
    seg_meta["source"] = "INTRADAY"
    seg_meta["feature_columns"] = rel(shared_feature_path)
    seg_meta["head_feature_columns"] = copy.deepcopy(head_feature_columns)
    seg_meta["heads"] = {
        "gain": rel(gain_model_path),
        "stop": rel(stop_model_path),
        "spike": rel(spike_model_path),
        "direction": rel(direction_model_path),
    }
    seg_meta["segment_thresholds"] = {
        "direction": float(ds["baseline_thresholds"]["direction"]),
        "spike": float(ds["baseline_thresholds"]["spike"]),
    }
    seg_meta["training_context"] = {
        "schema_version": "v1",
        "run_id": f"stability_patch_v3_{now_ts()}",
        "run_type": "stability_patch_v3_partial_transplant",
        "segment": SEG_KEY,
        "source": "INTRADAY",
        "feature_mode": "baseline_direction_spike + regime_gain_stop",
        "feature_count": int(len(reg_cols)),
        "created_at": now_iso(),
        "flags": {
            "direction_frozen": True,
            "spike_frozen": True,
            "vol_scaling_enabled": True,
        },
        "vol_scaling": {
            "enabled": True,
            "ratio_feature": "intraday_volatility_ratio",
            "clip_min": 0.6,
            "clip_max": 1.8,
        },
        "notes": [
            "shadow_pack_only_no_live_promotion",
            "direction_spike_frozen_from_production",
            "gain_stop_retrained_regime_plus_huber",
            "vol_scaling_applied_post_regression",
        ],
    }
    seg_meta["shadow_report"] = {
        "baseline_eval": baseline_eval,
        "patch_eval": patch_eval,
        "delta_vs_baseline": delta_vs_baseline,
        "improvement_pct": {
            "gain_rmse": float(gain_improve_pct),
            "stop_rmse": float(stop_improve_pct),
        },
        "training": {
            "gain": gain_train,
            "stop": stop_train,
        },
    }
    SHADOW_META_PATH.write_text(json.dumps(seg_meta, indent=2, default=json_safe), encoding="utf-8")

    manifest = json.loads(BASE_MANIFEST_PATH.read_text(encoding="utf-8"))
    segments = manifest.get("segments", {}) or {}
    seg_cfg = copy.deepcopy(segments.get(SEG_KEY, {}) or {})
    seg_cfg["model"] = rel(direction_model_path)
    seg_cfg["meta"] = rel(SHADOW_META_PATH)
    seg_cfg["feature_columns"] = rel(shared_feature_path)
    seg_cfg["head_feature_columns"] = copy.deepcopy(head_feature_columns)
    seg_cfg["heads"] = copy.deepcopy(seg_meta["heads"])
    seg_cfg["segment_thresholds"] = copy.deepcopy(seg_meta["segment_thresholds"])
    seg_cfg["training_context"] = copy.deepcopy(seg_meta["training_context"])
    seg_cfg["shadow_build_at"] = now_iso()
    segments[SEG_KEY] = seg_cfg
    manifest["segments"] = segments
    manifest["shadow_mode"] = True
    manifest["shadow_source"] = "stability_patch_v3"
    manifest["shadow_generated_at"] = now_iso()
    SHADOW_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, default=json_safe), encoding="utf-8")
    SHADOW_MANIFEST_V3_PATH.write_text(json.dumps(manifest, indent=2, default=json_safe), encoding="utf-8")

    report = {
        "generated_at": now_iso(),
        "segment": SEG_KEY,
        "shadow_segment_dir": str(SHADOW_SEG_DIR),
        "shadow_manifest": str(SHADOW_MANIFEST_PATH),
        "shadow_manifest_v3": str(SHADOW_MANIFEST_V3_PATH),
        "shadow_meta": str(SHADOW_META_PATH),
        "feature_counts": {
            "direction_spike": int(len(ds["old_feature_cols"])),
            "gain_stop": int(len(reg_cols)),
        },
        "delta_vs_baseline_holdout": delta_vs_baseline,
        "improvement_pct": {
            "gain_rmse": float(gain_improve_pct),
            "stop_rmse": float(stop_improve_pct),
        },
        "verdict": {
            "class_non_negative": bool(delta_vs_baseline["class_score"] >= 0.0),
            "direction_non_negative": bool(delta_vs_baseline["direction_balanced_accuracy"] >= 0.0),
            "gain_improved": bool(gain_improve_pct > 0.0),
            "stop_improved": bool(stop_improve_pct > 0.0),
        },
    }
    latest_path = LOGS_DIR / "stability_patch_v3_latest.json"
    out_path = LOGS_DIR / f"stability_patch_v3_{now_ts()}.json"
    latest_path.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    out_path.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    report["report_path"] = str(out_path)
    return report


def main() -> None:
    report = _build_shadow_pack()
    print(f"STABILITY_PATCH_V3_REPORT={report.get('report_path')}")
    print(f"SHADOW_MANIFEST={report.get('shadow_manifest')}")
    print(f"SHADOW_META={report.get('shadow_meta')}")


if __name__ == "__main__":
    main()
