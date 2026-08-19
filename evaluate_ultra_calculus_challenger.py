#!/usr/bin/env python3
"""
Evaluate a same-split calculus-only challenger for INTRADAY_INDEX_15M.

Important:
- This is evaluation-only.
- Current ultra architecture uses one shared feature_columns file per segment.
- So a true direction-only deploy with extra columns is not schema-compatible yet.
- This script answers the evidence question first:
  does a calculus-only direction head beat the current segment on the same split
  while keeping spike/gain/stop fixed from the current ultra segment?
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import polars as pl
import xgboost as xgb
import joblib
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error

from data_engine import DataEngine
from train_ultra_hybrid_best_mix import eval_head_models
from train_ultra_hybrid_fresh import (
    THRESH_OBJECTIVE,
    ULTRA_DIR,
    apply_intraday_quality_filter,
    build_pair_frame,
    choose_threshold,
    ensure_feature_cols,
    load_segment_meta,
    load_raw_rows,
    resolve_feature_columns,
    resolve_spike_min_return_pct,
    segment_source,
    split_time_ordered,
)
from tune_direction_spike_sandbox import _augment_with_calculus_features
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
SEG_KEY = "INTRADAY_INDEX_15M"
CALCULUS_BASE_FEATURES = [
    "underlying_velocity_3",
    "underlying_acceleration_3",
    "reversal_impulse_5",
    "sign_flip_count_5",
]


def now_iso() -> str:
    return datetime.now().isoformat()


def json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    return str(obj)


def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def challenger_feature_columns(current_feature_cols: List[str]) -> List[str]:
    out = list(current_feature_cols)
    for side in ("ce", "pe"):
        for base in CALCULUS_BASE_FEATURES:
            col = f"{side}_{base}"
            if col not in out:
                out.append(col)
    return out


def build_segment_data() -> Tuple[Path, Dict[str, Any], pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, List[str], List[str]]:
    seg_dir = ULTRA_DIR / SEG_KEY.lower()
    seg_meta = load_segment_meta(seg_dir)
    src_type = segment_source(SEG_KEY, seg_meta)
    if not src_type.startswith("INTRA"):
        raise RuntimeError(f"{SEG_KEY}: expected intraday source, got {src_type}")

    base_features = list(DataEngine().get_feature_columns())
    feature_path = seg_dir / "feature_columns.pkl"
    if feature_path.exists():
        current_feature_cols = [str(c) for c in list(joblib.load(feature_path)) if str(c).strip()]
    else:
        current_feature_cols = resolve_feature_columns(SEG_KEY, src_type, base_features, feature_path)
    new_feature_cols = challenger_feature_columns(list(current_feature_cols))
    pair_base_features = list(base_features)
    for col in CALCULUS_BASE_FEATURES:
        if col not in pair_base_features:
            pair_base_features.append(col)

    symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
    if not symbols:
        raise RuntimeError(f"{SEG_KEY}: no symbols in meta")

    intraday_table = intraday_research_table()
    df_raw = load_raw_rows(intraday_table, symbols)
    df_raw = apply_intraday_quality_filter(df_raw, SEG_KEY)
    if df_raw.is_empty():
        raise RuntimeError(f"{SEG_KEY}: raw data empty")

    df_raw = _augment_with_calculus_features(df_raw)
    de = DataEngine()
    df_feat = de.engineer_all_features(df_raw)
    if df_feat.is_empty():
        raise RuntimeError(f"{SEG_KEY}: engineered data empty")

    time_col = "ts" if ("ts" in df_feat.columns and bool(df_feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    spike_min_return_pct = resolve_spike_min_return_pct(
        SEG_KEY,
        src_type,
        float((seg_meta.get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 1.5)),
    )
    forward_bars = int(seg_meta.get("forward_bars", 2) or 2)
    df_pair = build_pair_frame(
        df_feat=df_feat,
        base_features=pair_base_features,
        time_col=time_col,
        forward_bars=forward_bars,
        spike_min_return_pct=spike_min_return_pct,
    )
    if df_pair.is_empty():
        raise RuntimeError(f"{SEG_KEY}: pair frame empty")

    df_pair = ensure_feature_cols(df_pair, new_feature_cols)
    train_df, val_df, test_df = split_time_ordered(df_pair, time_col)
    if train_df.is_empty() or val_df.is_empty() or test_df.is_empty():
        raise RuntimeError(f"{SEG_KEY}: invalid split")
    return seg_dir, seg_meta, df_raw, df_pair, train_df, val_df, test_df, current_feature_cols, new_feature_cols


def train_direction_challenger(
    params: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[xgb.XGBClassifier, float, Dict[str, Any]]:
    dparams = copy.deepcopy(params or {})
    dparams.pop("early_stopping_rounds", None)
    dparams["objective"] = "binary:logistic"
    dparams["eval_metric"] = "logloss"
    dparams.setdefault("n_jobs", 4)
    dparams.setdefault("random_state", 42)
    dparams.setdefault("tree_method", "hist")

    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    if pos > 0 and neg > 0:
        dparams["scale_pos_weight"] = float(neg / pos)

    model = xgb.XGBClassifier(**dparams)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    grid = np.arange(0.35, 0.81, 0.01, dtype=np.float32)
    val_proba = model.predict_proba(X_val)[:, 1]
    thr, val_acc, val_bal, val_obj = choose_threshold(
        y_true=y_val,
        proba=val_proba,
        grid=grid,
        objective=THRESH_OBJECTIVE,
    )
    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= thr).astype(np.int32)
    metrics = {
        "threshold": float(thr),
        "val_accuracy": float(val_acc),
        "val_balanced_accuracy": float(val_bal),
        "val_threshold_objective_score": float(val_obj),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "pos_train": float(np.mean(y_train)),
        "pos_test": float(np.mean(y_test)),
    }
    return model, float(thr), metrics


def evaluate_mixed_after(
    seg_dir: Path,
    test_df: pl.DataFrame,
    old_feature_cols: List[str],
    new_feature_cols: List[str],
    direction_model: xgb.XGBClassifier,
    direction_thr: float,
    spike_thr: float,
) -> Dict[str, Any]:
    old_df = ensure_feature_cols(test_df, old_feature_cols)
    new_df = ensure_feature_cols(test_df, new_feature_cols)
    X_old = old_df.select(old_feature_cols).to_numpy().astype(np.float32)
    X_new = new_df.select(new_feature_cols).to_numpy().astype(np.float32)

    y_dir = test_df["y_direction"].to_numpy().astype(np.int32)
    y_spk = test_df["y_spike"].to_numpy().astype(np.int32)
    y_gain = test_df["y_gain"].to_numpy().astype(np.float32)
    y_stop = test_df["y_stop"].to_numpy().astype(np.float32)

    mdl_gain = xgb.XGBRegressor()
    mdl_gain.load_model(str(seg_dir / "gain_model.json"))
    mdl_stop = xgb.XGBRegressor()
    mdl_stop.load_model(str(seg_dir / "stop_model.json"))
    mdl_spk = xgb.XGBClassifier()
    mdl_spk.load_model(str(seg_dir / "spike_model.json"))

    pred_gain = mdl_gain.predict(X_old)
    pred_stop = mdl_stop.predict(X_old)
    proba_spk = mdl_spk.predict_proba(X_old)[:, 1]
    proba_dir = direction_model.predict_proba(X_new)[:, 1]

    pred_dir = (proba_dir >= float(direction_thr)).astype(np.int32)
    pred_spk = (proba_spk >= float(spike_thr)).astype(np.int32)

    g = reg_metrics(y_gain, pred_gain)
    s = reg_metrics(y_stop, pred_stop)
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
        "gain_rmse": float(g["rmse"]),
        "gain_mae": float(g["mae"]),
        "stop_rmse": float(s["rmse"]),
        "stop_mae": float(s["mae"]),
        "combined_rmse": float(g["rmse"] + s["rmse"]),
        "combined_mae": float(g["mae"] + s["mae"]),
    }


def acceptance_gate(before_eval: Dict[str, Any], after_eval: Dict[str, Any]) -> Tuple[bool, str]:
    class_delta = float(after_eval["class_score"] - before_eval["class_score"])
    dir_delta = float(after_eval["direction_balanced_accuracy"] - before_eval["direction_balanced_accuracy"])
    spk_delta = float(after_eval["spike_balanced_accuracy"] - before_eval["spike_balanced_accuracy"])
    if dir_delta >= 0.02 and spk_delta >= -0.03 and class_delta >= 0.0:
        return True, f"class_score {class_delta:+.4f}, dir_bal {dir_delta:+.4f}, spike_bal {spk_delta:+.4f}"
    return False, f"class_score {class_delta:+.4f}, dir_bal {dir_delta:+.4f}, spike_bal {spk_delta:+.4f}"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    seg_dir, seg_meta, df_raw, df_pair, train_df, val_df, test_df, old_feature_cols, new_feature_cols = build_segment_data()

    old_meta = json.loads((seg_dir / "meta.json").read_text(encoding="utf-8"))
    current_params = copy.deepcopy((seg_meta.get("best", {}) or {}).get("params", {}) or {})
    if not current_params:
        raise RuntimeError(f"{SEG_KEY}: missing current direction params")

    old_direction_thr = float((old_meta.get("segment_thresholds", {}) or {}).get("direction", (old_meta.get("best", {}) or {}).get("threshold", 0.5)))
    old_spike_thr = float((old_meta.get("segment_thresholds", {}) or {}).get("spike", (old_meta.get("head_metrics", {}) or {}).get("spike_threshold", 0.5)))

    X_train = train_df.select(new_feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(new_feature_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(new_feature_cols).to_numpy().astype(np.float32)
    y_train = train_df["y_direction"].to_numpy().astype(np.int32)
    y_val = val_df["y_direction"].to_numpy().astype(np.int32)
    y_test = test_df["y_direction"].to_numpy().astype(np.int32)

    direction_model, direction_thr, direction_metrics = train_direction_challenger(
        params=current_params,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )

    before_eval = eval_head_models(
        test_df=test_df,
        feature_cols=old_feature_cols,
        seg_dir=seg_dir,
        direction_thr=old_direction_thr,
        spike_thr=old_spike_thr,
    )
    after_eval = evaluate_mixed_after(
        seg_dir=seg_dir,
        test_df=test_df,
        old_feature_cols=old_feature_cols,
        new_feature_cols=new_feature_cols,
        direction_model=direction_model,
        direction_thr=direction_thr,
        spike_thr=old_spike_thr,
    )
    gate_ok, gate_reason = acceptance_gate(before_eval, after_eval)

    report = {
        "run_started": now_iso(),
        "segment_key": SEG_KEY,
        "mode": "evaluation_only_same_split_calculus_direction_challenger",
        "deploy_blocked_reason": "shared_feature_columns_schema_per_segment_prevents_clean_direction_only_deploy",
        "current_feature_count": int(len(old_feature_cols)),
        "challenger_feature_count": int(len(new_feature_cols)),
        "added_base_features": list(CALCULUS_BASE_FEATURES),
        "added_segment_features": [c for c in new_feature_cols if c not in old_feature_cols],
        "rows": {
            "raw": int(len(df_raw)),
            "pair": int(len(df_pair)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "thresholds": {
            "before_direction": float(old_direction_thr),
            "before_spike": float(old_spike_thr),
            "challenger_direction": float(direction_thr),
            "challenger_spike_kept": float(old_spike_thr),
        },
        "direction_metrics": direction_metrics,
        "before": before_eval,
        "after_mixed": after_eval,
        "gate_ok": bool(gate_ok),
        "gate_reason": str(gate_reason),
        "run_finished": now_iso(),
    }

    out_json = LOGS_DIR / f"ultra_calculus_challenger_report_{run_ts}.json"
    out_md = LOGS_DIR / f"ultra_calculus_challenger_report_{run_ts}.md"
    out_latest = LOGS_DIR / "ultra_calculus_challenger_report_latest.json"
    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    out_latest.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    md_lines = [
        "# Ultra Calculus Challenger Report",
        "",
        f"- started: {report['run_started']}",
        f"- finished: {report['run_finished']}",
        f"- segment_key: {report['segment_key']}",
        f"- mode: {report['mode']}",
        f"- deploy_blocked_reason: {report['deploy_blocked_reason']}",
        f"- gate_ok: {report['gate_ok']}",
        f"- gate_reason: {report['gate_reason']}",
        f"- feature_count: {report['current_feature_count']} -> {report['challenger_feature_count']}",
        "",
        "## Direction challenger",
        f"- threshold: {report['thresholds']['before_direction']:.4f} -> {report['thresholds']['challenger_direction']:.4f}",
        f"- direction_bal: {report['before']['direction_balanced_accuracy']:.4f} -> {report['after_mixed']['direction_balanced_accuracy']:.4f}",
        f"- direction_f1: {report['before']['direction_f1']:.4f} -> {report['after_mixed']['direction_f1']:.4f}",
        "",
        "## Protected heads",
        f"- spike_bal: {report['before']['spike_balanced_accuracy']:.4f} -> {report['after_mixed']['spike_balanced_accuracy']:.4f}",
        f"- spike_f1: {report['before']['spike_f1']:.4f} -> {report['after_mixed']['spike_f1']:.4f}",
        f"- combined_rmse: {report['before']['combined_rmse']:.4f} -> {report['after_mixed']['combined_rmse']:.4f}",
        f"- class_score: {report['before']['class_score']:.4f} -> {report['after_mixed']['class_score']:.4f}",
        "",
    ]
    out_md.write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")

    print(f"ULTRA_CALCULUS_CHALLENGER_JSON={out_json}")
    print(f"ULTRA_CALCULUS_CHALLENGER_MD={out_md}")


if __name__ == "__main__":
    main()
