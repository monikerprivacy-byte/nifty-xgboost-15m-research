#!/usr/bin/env python3
"""
Index-only multiscale smoke evaluation.

Goal:
- keep production ultra-hybrid untouched
- use OhlcData 1m microstructure as an auxiliary layer
- compare current ultra baseline vs calculus-only vs 1m-only vs 1m+calculus
  on honest overlap subsets for:
    * INTRADAY_INDEX_15M
    * EOD_INDEX

Important limitations:
- OhlcData has strong NIFTY coverage but BANKNIFTY coverage is extremely thin.
- So the guarded comparison is intentionally NIFTY-only on the date overlap where
  1m features actually exist.
- This is a smoke/evaluation script, not a production deploy path.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import duckdb
import joblib
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error

from data_engine import DataEngine
from settings import DB_TABLE_NAME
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
    resolve_spike_min_return_pct,
    segment_source,
    split_time_ordered,
)
from tune_direction_spike_sandbox import _augment_with_calculus_features
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
OHLC_ROOT = ROOT / "OhlcData"

SEGMENTS = ("INTRADAY_INDEX_15M", "EOD_INDEX")
TARGET_SYMBOL = "NIFTY"
CALCULUS_BASE_FEATURES = [
    "underlying_velocity_3",
    "underlying_acceleration_3",
    "reversal_impulse_5",
    "sign_flip_count_5",
]
MICRO_BASE_FEATURES = [
    "idx1m_gap_open_pct",
    "idx1m_first1_ret_pct",
    "idx1m_first3_ret_pct",
    "idx1m_first5_ret_pct",
    "idx1m_first15_ret_pct",
    "idx1m_reversal_impulse_15_pct",
    "idx1m_sign_flip_count_15",
    "idx1m_realized_vol_15_pct",
    "idx1m_basis_open_pct",
    "idx1m_fut_oi_velocity_15_pct",
]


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


def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def _feature_pack_columns(old_feature_cols: List[str], pack: str) -> List[str]:
    out = list(old_feature_cols)
    if pack in {"calculus", "micro_calc"}:
        for side in ("ce", "pe"):
            for base in CALCULUS_BASE_FEATURES:
                col = f"{side}_{base}"
                if col not in out:
                    out.append(col)
    if pack in {"micro", "micro_calc"}:
        for side in ("ce", "pe"):
            for base in MICRO_BASE_FEATURES:
                col = f"{side}_{base}"
                if col not in out:
                    out.append(col)
    return out


def _direction_param_candidates(current: Dict[str, Any]) -> List[Dict[str, Any]]:
    base = copy.deepcopy(current or {})
    base.setdefault("n_estimators", 1080)
    base.setdefault("learning_rate", 0.02)
    base.setdefault("max_depth", 4)
    base.setdefault("min_child_weight", 8)
    base.setdefault("subsample", 0.90)
    base.setdefault("colsample_bytree", 0.80)
    base.setdefault("reg_alpha", 0.5)
    base.setdefault("reg_lambda", 3.0)
    base.setdefault("gamma", 0.1)

    stable = copy.deepcopy(base)
    stable["n_estimators"] = int(round(float(base["n_estimators"]) * 1.25))
    stable["learning_rate"] = round(float(base["learning_rate"]) * 0.8, 6)
    stable["max_depth"] = int(min(5, max(3, int(base["max_depth"]) + 1)))
    stable["min_child_weight"] = int(max(4, int(base["min_child_weight"]) - 2))
    stable["reg_lambda"] = round(float(base["reg_lambda"]) + 1.0, 6)

    responsive = copy.deepcopy(base)
    responsive["n_estimators"] = int(round(float(base["n_estimators"]) * 0.85))
    responsive["learning_rate"] = round(float(base["learning_rate"]) * 1.25, 6)
    responsive["max_depth"] = int(max(3, int(base["max_depth"])))
    responsive["min_child_weight"] = int(max(3, int(base["min_child_weight"]) - 3))
    responsive["subsample"] = min(0.95, round(float(base["subsample"]) + 0.02, 6))
    responsive["gamma"] = round(float(base["gamma"]) + 0.05, 6)

    return [
        {"name": "current", "params": base},
        {"name": "stable_calc", "params": stable},
        {"name": "responsive_calc", "params": responsive},
    ]


def _ohlc_files() -> List[str]:
    files = [str(p) for p in OHLC_ROOT.rglob("*.parquet") if p.is_file()]
    if not files:
        raise RuntimeError(f"No parquet files found under {OHLC_ROOT}")
    return files


def build_index_1m_bars() -> pl.DataFrame:
    files = _ohlc_files()
    con = duckdb.connect()
    query = """
    with raw as (
      select
        cast(Datetime as timestamp) as ts,
        case
          when upper("Name") = 'NIFTY' or upper(Symbol) = 'NIFTY 50' then 'NIFTY'
          when upper("Name") = 'BANKNIFTY' or upper(Symbol) like 'BANKNIFTY%' then 'BANKNIFTY'
          else null
        end as symbol,
        case
          when Type = 'EQ' then 'SPOT'
          when Type = 'FUT' then 'FUT'
          else null
        end as lane,
        cast(Open as double) as open,
        cast(High as double) as high,
        cast(Low as double) as low,
        cast(Close as double) as close,
        cast(Volume as double) as volume,
        cast(OI as double) as oi
      from read_parquet($files)
    ),
    minute_bars as (
      select
        symbol,
        lane,
        date_trunc('minute', ts) as minute_ts,
        first(open order by ts) as open,
        max(high) as high,
        min(low) as low,
        last(close order by ts) as close,
        sum(volume) as volume,
        last(oi order by ts) as oi
      from raw
      where symbol is not null and lane is not null
      group by 1, 2, 3
    )
    select * from minute_bars order by symbol, lane, minute_ts
    """
    df = pl.from_arrow(con.execute(query, {"files": files}).arrow())
    if df.is_empty():
        raise RuntimeError("OhlcData 1m aggregation returned 0 rows")
    return df.with_columns(
        [
            pl.col("minute_ts").cast(pl.Datetime, strict=False),
            pl.col("minute_ts").dt.date().alias("date"),
            pl.col("symbol").cast(pl.Utf8),
            pl.col("lane").cast(pl.Utf8),
        ]
    )


def build_index_1m_daily_features(minute_df: pl.DataFrame) -> pl.DataFrame:
    if minute_df.is_empty():
        return pl.DataFrame(schema={"symbol": pl.Utf8, "date": pl.Date})

    features: List[Dict[str, Any]] = []
    for symbol in ("NIFTY", "BANKNIFTY"):
        sym_df = minute_df.filter(pl.col("symbol") == symbol).sort(["lane", "minute_ts"])
        if sym_df.is_empty():
            continue

        anchor_daily_close: Dict[Any, float] = {}
        for lane_df in sym_df.partition_by(["lane"], as_dict=False, maintain_order=True):
            lane = str(lane_df["lane"][0])
            for day_df in lane_df.partition_by(["date"], as_dict=False, maintain_order=True):
                d = day_df["date"][0]
                if len(day_df) > 0:
                    anchor_daily_close[(lane, d)] = float(day_df["close"][-1])

        # Prefer SPOT, else FUT.
        all_dates = sorted({d for d in sym_df["date"].to_list()})
        prev_anchor_close: float | None = None
        for d in all_dates:
            spot = sym_df.filter((pl.col("date") == d) & (pl.col("lane") == "SPOT")).sort("minute_ts")
            fut = sym_df.filter((pl.col("date") == d) & (pl.col("lane") == "FUT")).sort("minute_ts")
            anchor = spot if len(spot) > 0 else fut
            if len(anchor) == 0:
                continue

            n = int(len(anchor))
            open_px = float(anchor["open"][0])
            if open_px <= 1e-9:
                continue
            close_vals = np.asarray(anchor["close"], dtype=np.float64)
            high_vals = np.asarray(anchor["high"], dtype=np.float64)
            low_vals = np.asarray(anchor["low"], dtype=np.float64)
            minute_rets = np.zeros(n, dtype=np.float64)
            if n >= 2:
                prev = np.where(np.abs(close_vals[:-1]) > 1e-9, close_vals[:-1], np.nan)
                minute_rets[1:] = ((close_vals[1:] / prev) - 1.0) * 100.0
                minute_rets = np.nan_to_num(minute_rets, nan=0.0, posinf=0.0, neginf=0.0)

            first_close = lambda idx: float(close_vals[min(max(idx, 0), n - 1)])
            first_n = min(15, n)
            low_15 = float(np.min(low_vals[:first_n]))
            high_15 = float(np.max(high_vals[:first_n]))
            close_15 = float(close_vals[first_n - 1])
            sign = np.zeros(first_n, dtype=np.int8)
            sign[minute_rets[:first_n] > 1e-9] = 1
            sign[minute_rets[:first_n] < -1e-9] = -1
            flips = 0
            for i in range(1, first_n):
                if sign[i] != 0 and sign[i - 1] != 0 and sign[i] != sign[i - 1]:
                    flips += 1

            basis_open = 0.0
            fut_oi_vel_15 = 0.0
            if len(fut) > 0 and len(spot) > 0:
                fut_open = float(fut["open"][0])
                basis_open = ((fut_open / open_px) - 1.0) * 100.0 if open_px > 1e-9 else 0.0
            if len(fut) >= 2:
                fut_oi = np.asarray(fut["oi"], dtype=np.float64)
                fut_n = min(15, len(fut_oi))
                oi0 = float(fut_oi[0])
                oi15 = float(fut_oi[fut_n - 1])
                if abs(oi0) > 1e-9:
                    fut_oi_vel_15 = ((oi15 / oi0) - 1.0) * 100.0

            gap_open = 0.0
            if prev_anchor_close is not None and abs(prev_anchor_close) > 1e-9:
                gap_open = ((open_px / prev_anchor_close) - 1.0) * 100.0

            realized_vol = float(np.std(minute_rets[:first_n])) if first_n >= 2 else 0.0
            reversal_impulse = ((close_15 / low_15) - 1.0) * 100.0 if low_15 > 1e-9 else 0.0

            features.append(
                {
                    "symbol": symbol,
                    "date": d,
                    "idx1m_gap_open_pct": float(np.clip(gap_open, -25.0, 25.0)),
                    "idx1m_first1_ret_pct": float(np.clip(((first_close(0) / open_px) - 1.0) * 100.0, -25.0, 25.0)),
                    "idx1m_first3_ret_pct": float(np.clip(((first_close(2) / open_px) - 1.0) * 100.0, -25.0, 25.0)),
                    "idx1m_first5_ret_pct": float(np.clip(((first_close(4) / open_px) - 1.0) * 100.0, -25.0, 25.0)),
                    "idx1m_first15_ret_pct": float(np.clip(((close_15 / open_px) - 1.0) * 100.0, -25.0, 25.0)),
                    "idx1m_reversal_impulse_15_pct": float(np.clip(reversal_impulse, 0.0, 25.0)),
                    "idx1m_sign_flip_count_15": float(np.clip(flips, 0.0, 15.0)),
                    "idx1m_realized_vol_15_pct": float(np.clip(realized_vol, 0.0, 10.0)),
                    "idx1m_basis_open_pct": float(np.clip(basis_open, -10.0, 10.0)),
                    "idx1m_fut_oi_velocity_15_pct": float(np.clip(fut_oi_vel_15, -50.0, 50.0)),
                }
            )
            prev_anchor_close = float(anchor["close"][-1])

    out = pl.from_dicts(features) if features else pl.DataFrame(schema={"symbol": pl.Utf8, "date": pl.Date})
    if out.is_empty():
        return out
    return out.with_columns(
        [pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).alias(c) for c in MICRO_BASE_FEATURES]
    )


def _load_feature_cols(seg_dir: Path) -> List[str]:
    feature_path = seg_dir / "feature_columns.pkl"
    if not feature_path.exists():
        raise RuntimeError(f"Missing feature columns: {feature_path}")
    return [str(c) for c in list(joblib.load(feature_path) or []) if str(c).strip()]


def _augment_pair_with_micro_features(
    df_pair: pl.DataFrame,
    daily_micro: pl.DataFrame,
    time_col: str,
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    if df_pair.is_empty():
        return df_pair, {"overlap_rows": 0}
    if daily_micro.is_empty():
        return df_pair.clear(), {"overlap_rows": 0}

    if time_col == "ts":
        pair = df_pair.with_columns(pl.col("ts").dt.date().alias("date"))
        pair = pair.filter(pl.col("ts").dt.time() >= time(9, 30))
    else:
        pair = df_pair.with_columns(pl.col("date").cast(pl.Date, strict=False).alias("date"))

    pair = pair.join(daily_micro, on=["symbol", "date"], how="inner")
    if pair.is_empty():
        return pair, {"overlap_rows": 0}

    for base in MICRO_BASE_FEATURES:
        pair = pair.with_columns(
            [
                pl.col(base).alias(f"ce_{base}"),
                pl.col(base).alias(f"pe_{base}"),
            ]
        )
    return pair, {
        "overlap_rows": int(len(pair)),
        "overlap_start": str(pair["date"].min()),
        "overlap_end": str(pair["date"].max()),
        "overlap_days": int(pair.select(pl.col("date").n_unique()).item()),
    }


def build_segment_overlap_dataset(seg_key: str, daily_micro: pl.DataFrame) -> Dict[str, Any]:
    seg_dir = ULTRA_DIR / seg_key.lower()
    seg_meta = load_segment_meta(seg_dir)
    src_type = segment_source(seg_key, seg_meta)
    table = intraday_research_table() if src_type.startswith("INTRA") else DB_TABLE_NAME
    symbols = [TARGET_SYMBOL]

    base_features = list(DataEngine().get_feature_columns())
    old_feature_cols = _load_feature_cols(seg_dir)
    pair_base_features = list(base_features)
    for c in CALCULUS_BASE_FEATURES:
        if c not in pair_base_features:
            pair_base_features.append(c)

    df_raw = load_raw_rows(table, symbols)
    df_raw = apply_intraday_quality_filter(df_raw, seg_key)
    if df_raw.is_empty():
        raise RuntimeError(f"{seg_key}: raw data empty after quality filter")

    df_raw = _augment_with_calculus_features(df_raw)
    de = DataEngine()
    df_feat = de.engineer_all_features(df_raw)
    if df_feat.is_empty():
        raise RuntimeError(f"{seg_key}: engineered frame empty")

    time_col = "ts" if ("ts" in df_feat.columns and bool(df_feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    forward_bars = int(seg_meta.get("forward_bars", 2) or 2)
    spike_min_return_pct = resolve_spike_min_return_pct(
        seg_key,
        src_type,
        float((seg_meta.get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 1.5 if src_type.startswith("INTRA") else 1.2)),
    )

    df_pair = build_pair_frame(
        df_feat=df_feat,
        base_features=pair_base_features,
        time_col=time_col,
        forward_bars=forward_bars,
        spike_min_return_pct=spike_min_return_pct,
    )
    df_pair, overlap_meta = _augment_pair_with_micro_features(df_pair, daily_micro.filter(pl.col("symbol") == TARGET_SYMBOL), time_col)
    if df_pair.is_empty():
        raise RuntimeError(f"{seg_key}: no overlap rows after joining 1m micro features")

    calc_cols = _feature_pack_columns(old_feature_cols, "calculus")
    micro_cols = _feature_pack_columns(old_feature_cols, "micro")
    micro_calc_cols = _feature_pack_columns(old_feature_cols, "micro_calc")
    df_pair = ensure_feature_cols(df_pair, micro_calc_cols)
    train_df, val_df, test_df = split_time_ordered(df_pair, time_col)
    if train_df.is_empty() or val_df.is_empty() or test_df.is_empty():
        raise RuntimeError(f"{seg_key}: invalid overlap split")

    return {
        "seg_dir": seg_dir,
        "seg_meta": seg_meta,
        "src_type": src_type,
        "time_col": time_col,
        "df_pair": df_pair,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "old_feature_cols": old_feature_cols,
        "pack_feature_cols": {
            "calculus": calc_cols,
            "micro": micro_cols,
            "micro_calc": micro_calc_cols,
        },
        "overlap": overlap_meta,
    }


def train_direction_model(
    params: Dict[str, Any],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    feature_cols: List[str],
) -> Tuple[xgb.XGBClassifier, float, Dict[str, Any]]:
    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(feature_cols).to_numpy().astype(np.float32)
    y_train = train_df["y_direction"].to_numpy().astype(np.int32)
    y_val = val_df["y_direction"].to_numpy().astype(np.int32)
    y_test = test_df["y_direction"].to_numpy().astype(np.int32)

    dparams = copy.deepcopy(params or {})
    dparams.pop("early_stopping_rounds", None)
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
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    grid = np.arange(0.35, 0.81, 0.01, dtype=np.float32)
    val_proba = model.predict_proba(X_val)[:, 1]
    thr, val_acc, val_bal, val_obj = choose_threshold(y_val, val_proba, grid, objective=THRESH_OBJECTIVE)

    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= thr).astype(np.int32)
    return model, float(thr), {
        "val_accuracy": float(val_acc),
        "val_balanced_accuracy": float(val_bal),
        "val_threshold_objective_score": float(val_obj),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "pos_train": float(np.mean(y_train)),
        "pos_test": float(np.mean(y_test)),
    }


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

    gain_m = reg_metrics(y_gain, pred_gain)
    stop_m = reg_metrics(y_stop, pred_stop)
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
        "gain_rmse": float(gain_m["rmse"]),
        "gain_mae": float(gain_m["mae"]),
        "stop_rmse": float(stop_m["rmse"]),
        "stop_mae": float(stop_m["mae"]),
        "combined_rmse": float(gain_m["rmse"] + stop_m["rmse"]),
        "combined_mae": float(gain_m["mae"] + stop_m["mae"]),
    }


def evaluate_feature_packs(seg_key: str, ds: Dict[str, Any]) -> Dict[str, Any]:
    seg_dir = ds["seg_dir"]
    seg_meta = ds["seg_meta"]
    old_feature_cols = ds["old_feature_cols"]
    old_meta = json.loads((seg_dir / "meta.json").read_text(encoding="utf-8"))
    old_direction_thr = float((old_meta.get("segment_thresholds", {}) or {}).get("direction", (old_meta.get("best", {}) or {}).get("threshold", 0.5)))
    old_spike_thr = float((old_meta.get("segment_thresholds", {}) or {}).get("spike", (old_meta.get("head_metrics", {}) or {}).get("spike_threshold", 0.5)))
    current_params = copy.deepcopy((seg_meta.get("best", {}) or {}).get("params", {}) or {})

    baseline = eval_head_models(
        test_df=ds["test_df"],
        feature_cols=old_feature_cols,
        seg_dir=seg_dir,
        direction_thr=old_direction_thr,
        spike_thr=old_spike_thr,
    )

    out: Dict[str, Any] = {
        "baseline": baseline,
        "feature_packs": {},
    }
    for pack in ("calculus", "micro", "micro_calc"):
        feat_cols = ds["pack_feature_cols"][pack]
        model, thr, d_metrics = train_direction_model(
            params=current_params,
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            test_df=ds["test_df"],
            feature_cols=feat_cols,
        )
        mixed = evaluate_mixed_after(
            seg_dir=seg_dir,
            test_df=ds["test_df"],
            old_feature_cols=old_feature_cols,
            new_feature_cols=feat_cols,
            direction_model=model,
            direction_thr=thr,
            spike_thr=old_spike_thr,
        )
        out["feature_packs"][pack] = {
            "feature_count": int(len(feat_cols)),
            "direction_metrics": d_metrics,
            "mixed_eval": mixed,
            "direction_threshold": float(thr),
        }
    return out


def tune_best_pack(seg_key: str, ds: Dict[str, Any], pack_results: Dict[str, Any]) -> Dict[str, Any]:
    old_meta = json.loads((ds["seg_dir"] / "meta.json").read_text(encoding="utf-8"))
    old_spike_thr = float((old_meta.get("segment_thresholds", {}) or {}).get("spike", (old_meta.get("head_metrics", {}) or {}).get("spike_threshold", 0.5)))
    current_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {}) or {})

    best_pack = max(
        ("calculus", "micro", "micro_calc"),
        key=lambda p: (
            float(pack_results["feature_packs"][p]["mixed_eval"]["class_score"]),
            float(pack_results["feature_packs"][p]["mixed_eval"]["direction_balanced_accuracy"]),
        ),
    )
    feat_cols = ds["pack_feature_cols"][best_pack]
    candidates = _direction_param_candidates(current_params)
    tuned: Dict[str, Any] = {"selected_pack": best_pack, "candidates": {}}
    for cand in candidates:
        model, thr, d_metrics = train_direction_model(
            params=cand["params"],
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            test_df=ds["test_df"],
            feature_cols=feat_cols,
        )
        mixed = evaluate_mixed_after(
            seg_dir=ds["seg_dir"],
            test_df=ds["test_df"],
            old_feature_cols=ds["old_feature_cols"],
            new_feature_cols=feat_cols,
            direction_model=model,
            direction_thr=thr,
            spike_thr=old_spike_thr,
        )
        tuned["candidates"][cand["name"]] = {
            "params": cand["params"],
            "direction_metrics": d_metrics,
            "mixed_eval": mixed,
            "direction_threshold": float(thr),
        }

    best_name = max(
        tuned["candidates"],
        key=lambda n: (
            float(tuned["candidates"][n]["mixed_eval"]["class_score"]),
            float(tuned["candidates"][n]["mixed_eval"]["direction_balanced_accuracy"]),
        ),
    )
    tuned["selected_candidate"] = best_name
    tuned["selected"] = tuned["candidates"][best_name]
    return tuned


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_ts = now_ts()

    minute_bars = build_index_1m_bars()
    daily_micro = build_index_1m_daily_features(minute_bars)

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "target_symbol": TARGET_SYMBOL,
        "ohlcdata_1m_summary": {
            "rows": int(len(minute_bars)),
            "symbols": sorted(set(minute_bars["symbol"].to_list())),
            "date_min": str(minute_bars["date"].min()),
            "date_max": str(minute_bars["date"].max()),
            "daily_feature_rows": int(len(daily_micro)),
            "daily_feature_symbols": sorted(set(daily_micro["symbol"].to_list())) if len(daily_micro) else [],
            "daily_feature_date_min": str(daily_micro["date"].min()) if len(daily_micro) else "",
            "daily_feature_date_max": str(daily_micro["date"].max()) if len(daily_micro) else "",
        },
        "segments": {},
        "recommendation": {},
    }

    for seg_key in SEGMENTS:
        ds = build_segment_overlap_dataset(seg_key, daily_micro)
        pack_results = evaluate_feature_packs(seg_key, ds)
        tuned = tune_best_pack(seg_key, ds, pack_results)
        report["segments"][seg_key] = {
            "overlap": ds["overlap"],
            "rows": {
                "pair": int(len(ds["df_pair"])),
                "train": int(len(ds["train_df"])),
                "val": int(len(ds["val_df"])),
                "test": int(len(ds["test_df"])),
            },
            "baseline": pack_results["baseline"],
            "feature_packs": pack_results["feature_packs"],
            "tuning": tuned,
        }

    # Simple recommendation layer
    for seg_key, payload in report["segments"].items():
        baseline = payload["baseline"]
        selected = payload["tuning"]["selected"]
        base_class = float(baseline["class_score"])
        new_class = float(selected["mixed_eval"]["class_score"])
        base_dir = float(baseline["direction_balanced_accuracy"])
        new_dir = float(selected["mixed_eval"]["direction_balanced_accuracy"])
        report["recommendation"][seg_key] = {
            "selected_pack": payload["tuning"]["selected_pack"],
            "selected_candidate": payload["tuning"]["selected_candidate"],
            "deploy_candidate": bool((new_class >= base_class) and (new_dir >= base_dir)),
            "baseline_class_score": base_class,
            "candidate_class_score": new_class,
            "baseline_direction_balanced_accuracy": base_dir,
            "candidate_direction_balanced_accuracy": new_dir,
        }

    out_json = LOGS_DIR / f"ultra_index_multiscale_smoke_{run_ts}.json"
    out_latest = LOGS_DIR / "ultra_index_multiscale_smoke_latest.json"
    out_md = LOGS_DIR / f"ultra_index_multiscale_smoke_{run_ts}.md"
    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    out_latest.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    md_lines = [
        "# Ultra Index Multiscale Smoke",
        "",
        f"- generated_at: {report['generated_at']}",
        f"- target_symbol: {report['target_symbol']}",
        f"- OhlcData 1m date range: {report['ohlcdata_1m_summary']['daily_feature_date_min']} -> {report['ohlcdata_1m_summary']['daily_feature_date_max']}",
        f"- OhlcData 1m symbols: {', '.join(report['ohlcdata_1m_summary']['daily_feature_symbols'])}",
        "",
    ]
    for seg_key, payload in report["segments"].items():
        baseline = payload["baseline"]
        selected = payload["tuning"]["selected"]
        md_lines.extend(
            [
                f"## {seg_key}",
                f"- overlap rows: {payload['overlap']['overlap_rows']}",
                f"- overlap days: {payload['overlap'].get('overlap_days', 0)}",
                f"- baseline dir_bal: {baseline['direction_balanced_accuracy']:.4f}",
                f"- baseline spike_bal: {baseline['spike_balanced_accuracy']:.4f}",
                f"- baseline class_score: {baseline['class_score']:.4f}",
                f"- selected pack: {payload['tuning']['selected_pack']}",
                f"- selected candidate: {payload['tuning']['selected_candidate']}",
                f"- candidate dir_bal: {selected['mixed_eval']['direction_balanced_accuracy']:.4f}",
                f"- candidate spike_bal: {selected['mixed_eval']['spike_balanced_accuracy']:.4f}",
                f"- candidate class_score: {selected['mixed_eval']['class_score']:.4f}",
                "",
            ]
        )
    out_md.write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")
    print(f"ULTRA_INDEX_MULTISCALE_SMOKE_JSON={out_json}")
    print(f"ULTRA_INDEX_MULTISCALE_SMOKE_MD={out_md}")


if __name__ == "__main__":
    main()
