#!/usr/bin/env python3
"""
Fresh retrain for ultra-hybrid segmented models.

Updates:
- models/ultra_hybrid/<segment>/{direction,gain,stop,spike}_model.json
- models/ultra_hybrid/<segment>/meta.json
- models/ultra_hybrid/ultra_hybrid_manifest.json
"""

from __future__ import annotations

import copy
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error, mean_squared_error

from data_engine import DataEngine
from settings import DB_PATH, DB_TABLE_NAME, XGB_TRAINING_CONFIG
from utils.intraday_table_router import intraday_research_table
from ultra_model_context import (
    attach_manifest_run_log,
    attach_training_context,
    build_training_context,
)
from utils.duckdb_readonly import open_read_connection


ROOT = Path(__file__).resolve().parent
ULTRA_DIR = ROOT / "models" / "ultra_hybrid"
MANIFEST_PATH = ULTRA_DIR / "ultra_hybrid_manifest.json"
THRESH_OBJECTIVE = str(
    (XGB_TRAINING_CONFIG or {}).get("direction_threshold_metric", "balanced_accuracy")
).strip().lower()
if THRESH_OBJECTIVE not in {"balanced_accuracy", "accuracy"}:
    THRESH_OBJECTIVE = "balanced_accuracy"

SEGMENTS = [
    "EOD_INDEX",
    "EOD_STOCKS",
    "INTRADAY_INDEX_15M",
    "INTRADAY_STOCKS_15M",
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


def choose_threshold(
    y_true: np.ndarray,
    proba: np.ndarray,
    grid: np.ndarray,
    objective: str = THRESH_OBJECTIVE,
) -> Tuple[float, float, float, float]:
    best_thr = 0.5
    best_obj = -1.0
    best_acc = 0.0
    best_bal = 0.0
    objective = str(objective or "balanced_accuracy").strip().lower()
    for thr in grid:
        pred = (proba >= thr).astype(np.int32)
        acc = float(accuracy_score(y_true, pred))
        bal = float(balanced_accuracy_score(y_true, pred))
        score = bal if objective == "balanced_accuracy" else acc
        if score > best_obj:
            best_obj = score
            best_thr = float(thr)
            best_acc = acc
            best_bal = bal
    return best_thr, best_acc, best_bal, best_obj


def ensure_feature_cols(df: pl.DataFrame, feature_cols: List[str]) -> pl.DataFrame:
    missing = [c for c in feature_cols if c not in df.columns]
    if not missing:
        return df
    add_exprs = [pl.lit(0.0).cast(pl.Float64).alias(c) for c in missing]
    return df.with_columns(add_exprs)


def load_manifest() -> Dict[str, Any]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Ultra manifest missing: {MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def load_segment_meta(seg_dir: Path) -> Dict[str, Any]:
    meta_path = seg_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Segment meta missing: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def segment_source(segment_key: str, meta: Dict[str, Any]) -> str:
    src = str(meta.get("source") or "").upper().strip()
    if src:
        return src
    return "INTRADAY" if "INTRADAY" in segment_key else "EOD"


def load_raw_rows(table: str, symbols: List[str]) -> pl.DataFrame:
    placeholders = ",".join(["?"] * len(symbols))
    q = f"SELECT * FROM {table} WHERE symbol IN ({placeholders})"
    with open_read_connection(DB_PATH, context=f"ultra_fresh.{table}") as con:
        return pl.from_arrow(con.execute(q, symbols).arrow())


def table_exists(table_name: str) -> bool:
    t = str(table_name or "").strip()
    if not t:
        return False
    with open_read_connection(DB_PATH, context="ultra_fresh.table_exists") as con:
        row = con.execute(
            """
            SELECT COUNT(*)
            FROM information_schema.tables
            WHERE table_name = ?
            """,
            [t],
        ).fetchone()
    return bool(int((row or [0])[0] or 0) > 0)


def resolve_intraday_training_table() -> str:
    env_table = str(os.getenv("INTRADAY_TRAIN_TABLE", "") or "").strip()
    if env_table:
        if table_exists(env_table):
            return env_table
        print(f"[ultra-fresh] warning: INTRADAY_TRAIN_TABLE={env_table} not found; fallback to defaults")
    return intraday_research_table()


def apply_intraday_quality_filter(df: pl.DataFrame, segment_key: str) -> pl.DataFrame:
    if df.is_empty():
        return df
    seg = str(segment_key or "").upper().strip()
    if not seg.startswith("INTRADAY_"):
        return df

    out = df
    cols = set(out.columns)
    is_15m_seg = "15M" in seg
    if is_15m_seg:
        # Strict source gating: keep only rows explicitly tagged as 15m lanes.
        # This blocks 1m/live feed rows from leaking into 15m segment training.
        if "source" in cols:
            src = pl.col("source").cast(pl.Utf8, strict=False).str.to_uppercase().fill_null("")
            out = out.filter(src.str.contains(r"(^|_)15M($|_)"))

        # Strict candle alignment: true 15m bars should align to :00/:15/:30/:45.
        if "ts" in cols:
            ts = pl.col("ts").cast(pl.Datetime, strict=False)
            out = out.filter(
                ts.is_not_null() &
                ((ts.dt.minute() % 15) == 0) &
                (ts.dt.second() == 0)
            )

    premium_floor = 8.0 if seg == "INTRADAY_INDEX_15M" else 5.0
    required = {"close", "vol", "oi"}
    if not required.issubset(set(out.columns)):
        return out

    return out.filter(
        (pl.col("close") >= float(premium_floor)) &
        (pl.col("vol") >= 0) &
        (pl.col("oi") >= 0) &
        ((pl.col("vol") > 0) | (pl.col("oi") > 0))
    )


def resolve_feature_columns(
    segment_key: str,
    source_used: str,
    base_features: List[str],
    feature_path: Path,
) -> List[str]:
    seg = str(segment_key or "").upper().strip()
    src = str(source_used or "").upper().strip()
    if seg.startswith("INTRADAY_") or src.startswith("INTRA"):
        cols: List[str] = []
        for f in base_features:
            cols.append(f"ce_{f}")
            cols.append(f"pe_{f}")
        return cols
    return [str(c) for c in list(joblib.load(feature_path))]


def resolve_spike_min_return_pct(segment_key: str, source_used: str, current_value: float) -> float:
    seg = str(segment_key or "").upper().strip()
    src = str(source_used or "").upper().strip()
    value = float(current_value)
    if seg == "INTRADAY_INDEX_15M" or (src.startswith("INTRA") and "INDEX" in seg):
        return max(value, 1.5)
    if seg == "INTRADAY_STOCKS_15M" or (src.startswith("INTRA") and "STOCK" in seg):
        return max(value, 1.0)
    return value


def build_pair_frame(
    df_feat: pl.DataFrame,
    base_features: List[str],
    time_col: str,
    forward_bars: int,
    spike_min_return_pct: float,
) -> pl.DataFrame:
    key = ["symbol", "strike", "expiry_date", time_col]
    aggs: List[pl.Expr] = [
        pl.col("close").filter(pl.col("option_type") == "CE").last().alias("ce_close"),
        pl.col("close").filter(pl.col("option_type") == "PE").last().alias("pe_close"),
        pl.col("underlying_price").drop_nulls().last().alias("underlying_price"),
    ]
    for f in base_features:
        aggs.append(pl.col(f).filter(pl.col("option_type") == "CE").last().alias(f"ce_{f}"))
        aggs.append(pl.col(f).filter(pl.col("option_type") == "PE").last().alias(f"pe_{f}"))

    df_pair = df_feat.group_by(key).agg(aggs).sort(["symbol", "strike", "expiry_date", time_col])
    part = ["symbol", "strike", "expiry_date"]

    denom = (pl.col("ce_close") + pl.col("pe_close")).clip(1e-9, None)
    fwd = int(max(1, forward_bars))
    df_pair = df_pair.with_columns(
        (((pl.col("ce_close").shift(-fwd).over(part) + pl.col("pe_close").shift(-fwd).over(part)) / denom) - 1.0)
        .mul(100.0)
        .alias("ret_fwd_pct")
    )
    df_pair = df_pair.filter(
        pl.col("ce_close").is_not_null() &
        pl.col("pe_close").is_not_null() &
        pl.col("ret_fwd_pct").is_not_null()
    )
    if df_pair.is_empty():
        return df_pair

    df_pair = df_pair.with_columns(
        [
            pl.col("ret_fwd_pct").cast(pl.Float64),
            (pl.col("ret_fwd_pct") > 0.0).cast(pl.Int8).alias("y_direction"),
            pl.col("ret_fwd_pct").clip(-100.0, 300.0).alias("y_gain"),
            (-pl.col("ret_fwd_pct")).clip(-15.0, 15.0).alias("y_stop"),
            (pl.col("ret_fwd_pct") >= float(spike_min_return_pct)).cast(pl.Int8).alias("y_spike"),
        ]
    )
    return df_pair


def split_time_ordered(df_pair: pl.DataFrame, time_col: str) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    df_pair = df_pair.sort(time_col)
    n = len(df_pair)
    i1 = int(n * 0.60)
    i2 = int(n * 0.80)
    return (
        df_pair.slice(0, i1),
        df_pair.slice(i1, max(0, i2 - i1)),
        df_pair.slice(i2, max(0, n - i2)),
    )


def train_direction(
    params: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[xgb.XGBClassifier, float, Dict[str, Any]]:
    dparams = copy.deepcopy(params or {})
    early = int(dparams.pop("early_stopping_rounds", 80))
    dparams["objective"] = "binary:logistic"
    dparams["eval_metric"] = "logloss"
    dparams.setdefault("n_jobs", 6)
    dparams.setdefault("random_state", 42)
    dparams.setdefault("tree_method", "hist")

    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    if pos > 0 and neg > 0:
        dparams["scale_pos_weight"] = float(neg / pos)

    model = xgb.XGBClassifier(**dparams)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    val_proba = model.predict_proba(X_val)[:, 1]
    thr_grid = np.arange(0.35, 0.81, 0.01, dtype=np.float32)
    best_thr, val_acc, val_bal, val_obj = choose_threshold(y_val, val_proba, thr_grid, objective=THRESH_OBJECTIVE)

    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= best_thr).astype(np.int32)
    metrics = {
        "val_accuracy": float(val_acc),
        "val_balanced_accuracy": float(val_bal),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        "threshold": float(best_thr),
        "threshold_objective": THRESH_OBJECTIVE,
        "threshold_objective_score": float(val_obj),
        "pos_train": float(np.mean(y_train)),
        "pos_test": float(np.mean(y_test)),
    }
    return model, float(best_thr), metrics


def train_regressor(
    params: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[xgb.XGBRegressor, Dict[str, float]]:
    rparams = copy.deepcopy(params or {})
    rparams.pop("early_stopping_rounds", None)
    rparams.pop("scale_pos_weight", None)
    rparams["objective"] = "reg:squarederror"
    rparams["eval_metric"] = "rmse"
    rparams.setdefault("n_jobs", 6)
    rparams.setdefault("random_state", 42)
    rparams.setdefault("tree_method", "hist")

    model = xgb.XGBRegressor(**rparams)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    pred = model.predict(X_test)
    return model, {
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "mae": float(mean_absolute_error(y_test, pred)),
    }


def train_spike(
    params: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[xgb.XGBClassifier, float, Dict[str, Any]]:
    sparams = copy.deepcopy(params or {})
    sparams.pop("early_stopping_rounds", None)
    sparams["objective"] = "binary:logistic"
    sparams["eval_metric"] = "logloss"
    sparams.setdefault("n_jobs", 6)
    sparams.setdefault("random_state", 42)
    sparams.setdefault("tree_method", "hist")

    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    if pos > 0 and neg > 0:
        sparams["scale_pos_weight"] = float(neg / pos)

    model = xgb.XGBClassifier(**sparams)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    val_proba = model.predict_proba(X_val)[:, 1]
    thr_grid = np.arange(0.20, 0.91, 0.01, dtype=np.float32)
    best_thr, val_acc, val_bal, val_obj = choose_threshold(y_val, val_proba, thr_grid, objective=THRESH_OBJECTIVE)

    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= best_thr).astype(np.int32)
    metrics = {
        "val_accuracy": float(val_acc),
        "val_balanced_accuracy": float(val_bal),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        "threshold": float(best_thr),
        "threshold_objective": THRESH_OBJECTIVE,
        "threshold_objective_score": float(val_obj),
        "pos_train": float(np.mean(y_train)),
        "pos_test": float(np.mean(y_test)),
    }
    return model, float(best_thr), metrics


def main() -> None:
    manifest = load_manifest()
    de = DataEngine()
    base_features = list(de.get_feature_columns())
    segments_payload = manifest.get("segments", {}) or {}
    if not isinstance(segments_payload, dict):
        raise RuntimeError("Invalid segments payload in manifest")

    run_started = now_iso()
    run_id = f"fresh_retrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_type = "fresh_retrain"
    segment_contexts: Dict[str, Dict[str, Any]] = {}
    intraday_train_table = resolve_intraday_training_table()
    print(f"[ultra-fresh] started={run_started}")
    print(f"[ultra-fresh] intraday_table={intraday_train_table}")

    for seg_key in SEGMENTS:
        if seg_key not in segments_payload:
            print(f"[ultra-fresh] skip {seg_key}: missing in manifest")
            continue

        seg_dir = ULTRA_DIR / seg_key.lower()
        seg_meta = load_segment_meta(seg_dir)
        seg_cfg = segments_payload[seg_key] or {}

        src = segment_source(seg_key, seg_meta)
        table = intraday_train_table if src.startswith("INTRA") else DB_TABLE_NAME
        symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
        if not symbols:
            raise RuntimeError(f"{seg_key}: symbols not found in meta")

        forward_bars = int(seg_meta.get("forward_bars", 2) or 2)
        spike_min_return_pct = float(
            (seg_meta.get("head_metrics", {}) or {}).get(
                "spike_label_min_return_pct",
                0.6 if src.startswith("INTRA") else 1.2,
            )
        )
        spike_min_return_pct = resolve_spike_min_return_pct(seg_key, src, spike_min_return_pct)

        feature_path = seg_dir / "feature_columns.pkl"
        if not feature_path.exists():
            raise FileNotFoundError(f"{seg_key}: missing {feature_path}")
        feature_cols = resolve_feature_columns(seg_key, src, base_features, feature_path)

        print(f"[ultra-fresh] {seg_key}: loading raw from {table} for {len(symbols)} symbols")
        df_raw = load_raw_rows(table, symbols)
        df_raw = apply_intraday_quality_filter(df_raw, seg_key)
        if df_raw.is_empty():
            raise RuntimeError(f"{seg_key}: raw data empty")
        print(f"[ultra-fresh] {seg_key}: feature engineering on {len(df_raw)} rows")
        df_feat = de.engineer_all_features(df_raw)
        if df_feat.is_empty():
            raise RuntimeError(f"{seg_key}: engineered data empty")

        time_col = "ts" if ("ts" in df_feat.columns and bool(df_feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
        df_pair = build_pair_frame(
            df_feat=df_feat,
            base_features=base_features,
            time_col=time_col,
            forward_bars=forward_bars,
            spike_min_return_pct=spike_min_return_pct,
        )
        if df_pair.is_empty():
            raise RuntimeError(f"{seg_key}: pair frame empty")

        df_pair = ensure_feature_cols(df_pair, feature_cols)
        train_df, val_df, test_df = split_time_ordered(df_pair, time_col)
        if train_df.is_empty() or val_df.is_empty() or test_df.is_empty():
            raise RuntimeError(f"{seg_key}: invalid split sizes")

        X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
        X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
        X_test = test_df.select(feature_cols).to_numpy().astype(np.float32)

        y_train_dir = train_df["y_direction"].to_numpy().astype(np.int32)
        y_val_dir = val_df["y_direction"].to_numpy().astype(np.int32)
        y_test_dir = test_df["y_direction"].to_numpy().astype(np.int32)

        y_train_gain = train_df["y_gain"].to_numpy().astype(np.float32)
        y_val_gain = val_df["y_gain"].to_numpy().astype(np.float32)
        y_test_gain = test_df["y_gain"].to_numpy().astype(np.float32)

        y_train_stop = train_df["y_stop"].to_numpy().astype(np.float32)
        y_val_stop = val_df["y_stop"].to_numpy().astype(np.float32)
        y_test_stop = test_df["y_stop"].to_numpy().astype(np.float32)

        y_train_spike = train_df["y_spike"].to_numpy().astype(np.int32)
        y_val_spike = val_df["y_spike"].to_numpy().astype(np.int32)
        y_test_spike = test_df["y_spike"].to_numpy().astype(np.int32)

        dir_params = (seg_meta.get("best", {}) or {}).get("params", {}) or {}
        if not dir_params:
            dir_params = {
                "n_estimators": 1200,
                "learning_rate": 0.02,
                "max_depth": 3,
                "min_child_weight": 10,
                "subsample": 0.9,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.5,
                "reg_lambda": 3.0,
                "gamma": 0.2,
                "early_stopping_rounds": 80,
            }

        print(f"[ultra-fresh] {seg_key}: training direction")
        direction_model, direction_thr, direction_metrics = train_direction(
            params=dir_params,
            X_train=X_train,
            y_train=y_train_dir,
            X_val=X_val,
            y_val=y_val_dir,
            X_test=X_test,
            y_test=y_test_dir,
        )

        print(f"[ultra-fresh] {seg_key}: training gain")
        gain_model, gain_metrics = train_regressor(
            params=dir_params,
            X_train=X_train,
            y_train=y_train_gain,
            X_val=X_val,
            y_val=y_val_gain,
            X_test=X_test,
            y_test=y_test_gain,
        )

        print(f"[ultra-fresh] {seg_key}: training stop")
        stop_model, stop_metrics = train_regressor(
            params=dir_params,
            X_train=X_train,
            y_train=y_train_stop,
            X_val=X_val,
            y_val=y_val_stop,
            X_test=X_test,
            y_test=y_test_stop,
        )

        print(f"[ultra-fresh] {seg_key}: training spike")
        spike_model, spike_thr, spike_metrics = train_spike(
            params=dir_params,
            X_train=X_train,
            y_train=y_train_spike,
            X_val=X_val,
            y_val=y_val_spike,
            X_test=X_test,
            y_test=y_test_spike,
        )

        direction_path = seg_dir / "direction_model.json"
        gain_path = seg_dir / "gain_model.json"
        stop_path = seg_dir / "stop_model.json"
        spike_path = seg_dir / "spike_model.json"

        direction_model.save_model(str(direction_path))
        gain_model.save_model(str(gain_path))
        stop_model.save_model(str(stop_path))
        spike_model.save_model(str(spike_path))

        if seg_key.startswith("INTRADAY_"):
            joblib.dump(feature_cols, feature_path)
            # Remove stale split-schema artifacts when full retrain reverts to shared schema.
            for head_name in ("direction", "spike", "gain", "stop"):
                stale = seg_dir / f"feature_columns_{head_name}.pkl"
                if stale.exists():
                    stale.unlink()
        shared_feature_rel = str(feature_path.relative_to(ROOT))
        head_feature_paths = {
            "direction": shared_feature_rel,
            "spike": shared_feature_rel,
            "gain": shared_feature_rel,
            "stop": shared_feature_rel,
        }

        seg_meta["source"] = src
        seg_meta["forward_bars"] = int(forward_bars)
        seg_meta["rows"] = {
            "raw": int(len(df_raw)),
            "features": int(len(df_feat)),
            "pair": int(len(df_pair)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        }
        train_ctx = build_training_context(
            run_id=run_id,
            run_type=run_type,
            segment_key=seg_key,
            source=src,
            feature_mode="full",
            feature_count=int(len(feature_cols)),
            time_col=time_col,
            df_raw=df_raw,
            df_pair=df_pair,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            rows=copy.deepcopy(seg_meta["rows"]),
            notes=["full_head_retrain"],
        )
        seg_meta = attach_training_context(seg_meta, train_ctx, keep_history=20)
        segment_contexts[seg_key] = copy.deepcopy(seg_meta.get("training_context", {}))
        seg_meta["best"] = {
            "params": dir_params,
            "threshold": float(direction_thr),
            "val_accuracy": float(direction_metrics["val_accuracy"]),
            "val_threshold_objective_score": float(direction_metrics["threshold_objective_score"]),
            "threshold_objective": str(direction_metrics["threshold_objective"]),
            "test_accuracy": float(direction_metrics["test_accuracy"]),
            "test_balanced_accuracy": float(direction_metrics["test_balanced_accuracy"]),
            "pos_train": float(direction_metrics["pos_train"]),
            "pos_test": float(direction_metrics["pos_test"]),
        }
        seg_meta["heads"] = {
            "gain": str(gain_path.relative_to(ROOT)),
            "stop": str(stop_path.relative_to(ROOT)),
            "spike": str(spike_path.relative_to(ROOT)),
            "direction": str(direction_path.relative_to(ROOT)),
        }
        seg_meta["head_feature_columns"] = copy.deepcopy(head_feature_paths)
        seg_meta["head_metrics"] = {
            "gain_rmse": float(gain_metrics["rmse"]),
            "gain_mae": float(gain_metrics["mae"]),
            "stop_rmse": float(stop_metrics["rmse"]),
            "stop_mae": float(stop_metrics["mae"]),
            "spike_accuracy": float(spike_metrics["test_accuracy"]),
            "spike_balanced_accuracy": float(spike_metrics["test_balanced_accuracy"]),
            "spike_label_min_return_pct": float(spike_min_return_pct),
            "spike_threshold": float(spike_thr),
            "spike_threshold_objective": str(spike_metrics["threshold_objective"]),
            "spike_val_threshold_objective_score": float(spike_metrics["threshold_objective_score"]),
        }
        seg_meta["segment_thresholds"] = {
            "direction": float(direction_thr),
            "spike": float(spike_thr),
        }
        seg_meta["generated_at"] = now_iso()
        seg_meta["updated_at"] = now_iso()
        (seg_dir / "meta.json").write_text(json.dumps(seg_meta, indent=2, default=json_safe), encoding="utf-8")

        seg_cfg["best_val_acc"] = float(direction_metrics["val_accuracy"])
        seg_cfg["best_test_acc"] = float(direction_metrics["test_accuracy"])
        seg_cfg["best_test_bal_acc"] = float(direction_metrics["test_balanced_accuracy"])
        seg_cfg["threshold"] = float(direction_thr)
        seg_cfg["params"] = dir_params
        seg_cfg["feature_kept"] = int(len(feature_cols))
        seg_cfg["model"] = str(direction_path.relative_to(ROOT))
        seg_cfg["meta"] = str((seg_dir / "meta.json").relative_to(ROOT))
        seg_cfg["heads"] = {
            "gain": str(gain_path.relative_to(ROOT)),
            "stop": str(stop_path.relative_to(ROOT)),
            "spike": str(spike_path.relative_to(ROOT)),
            "direction": str(direction_path.relative_to(ROOT)),
        }
        seg_cfg["feature_columns"] = shared_feature_rel
        seg_cfg["head_feature_columns"] = copy.deepcopy(head_feature_paths)
        seg_cfg["segment_thresholds"] = {
            "direction": float(direction_thr),
            "spike": float(spike_thr),
        }
        seg_cfg["head_metrics"] = copy.deepcopy(seg_meta["head_metrics"])
        seg_cfg["training_context"] = copy.deepcopy(seg_meta.get("training_context", {}))
        segments_payload[seg_key] = seg_cfg

        print(
            "[ultra-fresh] done",
            seg_key,
            {
                "test_acc": round(float(direction_metrics["test_accuracy"]), 4),
                "test_bal_acc": round(float(direction_metrics["test_balanced_accuracy"]), 4),
                "dir_thr": round(float(direction_thr), 4),
                "spike_thr": round(float(spike_thr), 4),
                "gain_rmse": round(float(gain_metrics["rmse"]), 4),
                "stop_rmse": round(float(stop_metrics["rmse"]), 4),
            },
        )

    manifest["segments"] = segments_payload
    manifest["updated_at"] = now_iso()
    manifest["fresh_retrain_at"] = run_started
    manifest = attach_manifest_run_log(
        manifest,
        run_id=run_id,
        run_type=run_type,
        segment_contexts=segment_contexts,
        keep_history=40,
    )
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, default=json_safe), encoding="utf-8")
    print(f"[ultra-fresh] manifest updated: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
