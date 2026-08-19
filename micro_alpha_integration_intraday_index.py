#!/usr/bin/env python3
"""
Micro-Alpha Integration test for INTRADAY_INDEX_15M.

Requested design:
- Use 6-month 1m OHLC data from OhlcData.
- Engineer 1m micro-signals for first 15 minutes:
  1) velocity (dy/dx) in % per minute
  2) cumulative delta (signed volume imbalance, normalized)
- Keep Gain/Stop on Huber setup (from prior +19.46% pass intent).
- Fix Direction with micro-signals and reduced complexity (max_depth=4).

This is an evaluation-only script (no deployment).
"""

from __future__ import annotations

import copy
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import duckdb
import joblib
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)

from data_engine import DataEngine
from train_ultra_hybrid_best_mix import eval_head_models
from train_ultra_hybrid_fresh import (
    THRESH_OBJECTIVE,
    ULTRA_DIR,
    apply_intraday_quality_filter,
    build_pair_frame,
    choose_threshold,
    ensure_feature_cols,
    load_raw_rows,
    load_segment_meta,
    resolve_spike_min_return_pct,
    segment_source,
)
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
OHLC_ROOT = ROOT / "OhlcData"
SEG_KEY = "INTRADAY_INDEX_15M"
TARGET_SYMBOL = "NIFTY"

GAP_BASE_FEATURES = [
    "gap_open_prev_close_pct",
    "gap_open_prev_close_abs_pct",
    "gap_open_prev_close_dir",
]
CALCULUS_BASE_FEATURES = [
    "underlying_velocity_3",
    "underlying_acceleration_3",
    "reversal_impulse_5",
    "sign_flip_count_5",
]
MICRO_BASE_FEATURES = [
    "idx1m_velocity_15_pct_per_min",
    "idx1m_cum_delta_15_norm",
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


def _append_unique(base: List[str], extras: Sequence[str]) -> List[str]:
    out = list(base)
    for c in extras:
        cc = str(c).strip()
        if cc and cc not in out:
            out.append(cc)
    return out


def _augment_gap_features(df_raw: pl.DataFrame) -> pl.DataFrame:
    if not {"symbol", "date", "open", "close"}.issubset(set(df_raw.columns)):
        return df_raw
    df = df_raw.with_columns(
        [
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("date").cast(pl.Date, strict=False).alias("date"),
            pl.col("open").cast(pl.Float64, strict=False).alias("open"),
            pl.col("close").cast(pl.Float64, strict=False).alias("close"),
        ]
    )
    day = (
        df.group_by(["symbol", "date"])
        .agg(
            [
                pl.col("open").first().alias("_day_open"),
                pl.col("close").last().alias("_day_close"),
            ]
        )
        .sort(["symbol", "date"])
        .with_columns(
            (
                (pl.col("_day_open") / pl.col("_day_close").shift(1).over("symbol") - 1.0) * 100.0
            ).alias("gap_open_prev_close_pct")
        )
        .with_columns(
            [
                pl.col("gap_open_prev_close_pct").abs().alias("gap_open_prev_close_abs_pct"),
                pl.when(pl.col("gap_open_prev_close_pct") > 1e-9)
                .then(pl.lit(1.0))
                .when(pl.col("gap_open_prev_close_pct") < -1e-9)
                .then(pl.lit(-1.0))
                .otherwise(pl.lit(0.0))
                .alias("gap_open_prev_close_dir"),
            ]
        )
        .select(
            [
                "symbol",
                "date",
                "gap_open_prev_close_pct",
                "gap_open_prev_close_abs_pct",
                "gap_open_prev_close_dir",
            ]
        )
    )
    out = df.join(day, on=["symbol", "date"], how="left")
    return out.with_columns(
        [
            pl.col("gap_open_prev_close_pct").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("gap_open_prev_close_abs_pct").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("gap_open_prev_close_dir").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
        ]
    )


def _augment_calculus_features(df_raw: pl.DataFrame) -> pl.DataFrame:
    if "symbol" not in df_raw.columns or "underlying_price" not in df_raw.columns:
        return df_raw
    if "ts" not in df_raw.columns and "date" not in df_raw.columns:
        return df_raw

    df_base = df_raw.with_columns(
        [
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("underlying_price").cast(pl.Float64, strict=False).alias("underlying_price"),
        ]
    )
    if "date" in df_base.columns:
        df_base = df_base.with_columns(pl.col("date").cast(pl.Date, strict=False).alias("date"))
    if "ts" in df_base.columns:
        df_base = df_base.with_columns(pl.col("ts").cast(pl.Datetime, strict=False).alias("ts"))

    order_cols = ["symbol"]
    join_cols = ["symbol"]
    if "date" in df_base.columns:
        order_cols.append("date")
        join_cols.append("date")
    if "ts" in df_base.columns:
        order_cols.append("ts")
        join_cols.append("ts")

    part_cols = ["symbol", "date"] if ("date" in df_base.columns and "ts" in df_base.columns) else ["symbol"]

    uniq = (
        df_base.select(join_cols + ["underlying_price"])
        .drop_nulls(["underlying_price"])
        .unique(subset=join_cols, keep="last")
        .sort(order_cols)
    )
    if uniq.is_empty():
        return df_base

    parts: List[pl.DataFrame] = []
    for sub in uniq.partition_by(part_cols, maintain_order=True, as_dict=False):
        px = np.asarray(sub.get_column("underlying_price"), dtype=np.float64)
        n = int(px.shape[0])
        if n <= 0:
            continue

        vel = np.zeros(n, dtype=np.float64)
        if n >= 4:
            prev = np.where(np.abs(px[:-3]) > 1e-9, px[:-3], np.nan)
            vel[3:] = ((px[3:] / prev) - 1.0) * 100.0
            vel = np.nan_to_num(vel, nan=0.0, posinf=0.0, neginf=0.0)

        accel = np.zeros(n, dtype=np.float64)
        if n >= 2:
            accel[1:] = vel[1:] - vel[:-1]

        rolling_low = np.zeros(n, dtype=np.float64)
        for i in range(n):
            rolling_low[i] = float(np.min(px[max(0, i - 4) : i + 1]))
        rolling_low = np.where(np.abs(rolling_low) > 1e-9, rolling_low, np.nan)
        reversal = ((px / rolling_low) - 1.0) * 100.0
        reversal = np.nan_to_num(reversal, nan=0.0, posinf=0.0, neginf=0.0)

        sign = np.zeros(n, dtype=np.int8)
        sign[vel > 1e-9] = 1
        sign[vel < -1e-9] = -1
        flips = np.zeros(n, dtype=np.float64)
        for i in range(1, n):
            if sign[i] != 0 and sign[i - 1] != 0 and sign[i] != sign[i - 1]:
                flips[i] = 1.0
        sign_flip_count = np.zeros(n, dtype=np.float64)
        for i in range(n):
            sign_flip_count[i] = float(np.sum(flips[max(0, i - 4) : i + 1]))

        part_df = sub.select(join_cols).with_columns(
            [
                pl.Series("underlying_velocity_3", np.clip(vel, -25.0, 25.0)),
                pl.Series("underlying_acceleration_3", np.clip(accel, -25.0, 25.0)),
                pl.Series("reversal_impulse_5", np.clip(reversal, 0.0, 25.0)),
                pl.Series("sign_flip_count_5", np.clip(sign_flip_count, 0.0, 5.0)),
            ]
        )
        parts.append(part_df)

    if not parts:
        return df_base.with_columns([pl.lit(0.0).alias(c) for c in CALCULUS_BASE_FEATURES])

    calc = pl.concat(parts, how="vertical_relaxed")
    out = df_base.join(calc, on=join_cols, how="left")
    return out.with_columns(
        [
            pl.col("underlying_velocity_3").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("underlying_acceleration_3").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("reversal_impulse_5").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("sign_flip_count_5").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
        ]
    )


def _load_feature_cols(seg_dir: Path) -> List[str]:
    path = seg_dir / "feature_columns.pkl"
    if not path.exists():
        raise RuntimeError(f"Missing feature columns: {path}")
    cols = [str(c) for c in list(joblib.load(path) or []) if str(c).strip()]
    if not cols:
        raise RuntimeError(f"Empty feature columns: {path}")
    return cols


def _challenge_feature_cols(old_cols: List[str]) -> List[str]:
    out = list(old_cols)
    for side in ("ce", "pe"):
        for base in GAP_BASE_FEATURES + CALCULUS_BASE_FEATURES:
            col = f"{side}_{base}"
            if col not in out:
                out.append(col)
    return out


def _micro_feature_cols(base_cols: List[str]) -> List[str]:
    out = list(base_cols)
    for side in ("ce", "pe"):
        for base in MICRO_BASE_FEATURES:
            col = f"{side}_{base}"
            if col not in out:
                out.append(col)
    return out


def _ohlc_files() -> List[str]:
    files = [str(p) for p in OHLC_ROOT.rglob("*.parquet") if p.is_file()]
    if not files:
        raise RuntimeError(f"No parquet files found under {OHLC_ROOT}")
    return files


def build_1m_micro_features(last_months: int = 6) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    files = _ohlc_files()
    con = duckdb.connect()

    date_q = """
    select max(cast(cast(Datetime as timestamp) as date)) as max_d
    from read_parquet($files)
    where upper(Name)='NIFTY' or upper(Symbol)='NIFTY 50'
    """
    max_date = con.execute(date_q, {"files": files}).fetchone()[0]
    if max_date is None:
        raise RuntimeError("Could not resolve max OHLC date for NIFTY")

    cutoff = max_date - timedelta(days=int(round(last_months * 30.5)))
    query = """
    with raw as (
      select
        cast(Datetime as timestamp) as ts,
        case
          when upper(Name) = 'NIFTY' or upper(Symbol) = 'NIFTY 50' then 'SPOT'
          when upper(Name) = 'NIFTY' and Type = 'FUT' then 'FUT'
          else null
        end as lane,
        cast(Open as double) as open,
        cast(High as double) as high,
        cast(Low as double) as low,
        cast(Close as double) as close,
        cast(Volume as double) as volume,
        cast(OI as double) as oi
      from read_parquet($files)
      where cast(cast(Datetime as timestamp) as date) >= $cutoff
    ),
    minute_bars as (
      select
        date_trunc('minute', ts) as minute_ts,
        lane,
        first(open order by ts) as open,
        max(high) as high,
        min(low) as low,
        last(close order by ts) as close,
        sum(volume) as volume,
        last(oi order by ts) as oi
      from raw
      where lane is not null
      group by 1, 2
    )
    select
      minute_ts,
      cast(minute_ts as date) as date,
      lane,
      open,
      high,
      low,
      close,
      volume,
      oi
    from minute_bars
    order by minute_ts
    """
    minute_df = pl.from_arrow(con.execute(query, {"files": files, "cutoff": cutoff}).arrow())
    if minute_df.is_empty():
        raise RuntimeError("1m micro dataframe is empty after cutoff")

    daily_rows: List[Dict[str, Any]] = []
    for ddf in minute_df.partition_by("date", maintain_order=True, as_dict=False):
        d = ddf["date"][0]
        spot = ddf.filter(pl.col("lane") == "SPOT").sort("minute_ts")
        fut = ddf.filter(pl.col("lane") == "FUT").sort("minute_ts")
        anchor = spot if len(spot) > 0 else fut
        if anchor.is_empty():
            continue

        first_n = min(15, int(len(anchor)))
        anchor15 = anchor.head(first_n)
        if anchor15.is_empty():
            continue

        open0 = float(anchor15["open"][0])
        close_last = float(anchor15["close"][first_n - 1])
        if abs(open0) <= 1e-9:
            continue

        dx = float(max(1, first_n - 1))
        velocity = (((close_last / open0) - 1.0) * 100.0) / dx

        o = np.asarray(anchor15["open"], dtype=np.float64)
        c = np.asarray(anchor15["close"], dtype=np.float64)
        v = np.asarray(anchor15["volume"], dtype=np.float64)
        sign = np.where(c > o + 1e-9, 1.0, np.where(c < o - 1e-9, -1.0, 0.0))
        signed_volume = sign * np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        denom = float(np.sum(np.abs(v)))
        cum_delta_norm = float(np.sum(signed_volume) / denom) if denom > 1e-9 else 0.0

        daily_rows.append(
            {
                "symbol": TARGET_SYMBOL,
                "date": d,
                "idx1m_velocity_15_pct_per_min": float(np.clip(velocity, -5.0, 5.0)),
                "idx1m_cum_delta_15_norm": float(np.clip(cum_delta_norm, -1.0, 1.0)),
            }
        )

    daily = pl.from_dicts(daily_rows) if daily_rows else pl.DataFrame(schema={"symbol": pl.Utf8, "date": pl.Date})
    if not daily.is_empty():
        daily = daily.with_columns(
            [
                pl.col("symbol").cast(pl.Utf8),
                pl.col("date").cast(pl.Date, strict=False),
                pl.col("idx1m_velocity_15_pct_per_min").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
                pl.col("idx1m_cum_delta_15_norm").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            ]
        )

    summary = {
        "ohlc_file_count": int(len(files)),
        "ohlc_date_min": str(minute_df["date"].min()) if len(minute_df) else "",
        "ohlc_date_max": str(minute_df["date"].max()) if len(minute_df) else "",
        "cutoff_date": str(cutoff),
        "minute_rows": int(len(minute_df)),
        "daily_feature_rows": int(len(daily)),
        "daily_feature_date_min": str(daily["date"].min()) if len(daily) else "",
        "daily_feature_date_max": str(daily["date"].max()) if len(daily) else "",
    }
    return daily, summary


def _build_dataset(holdout_days: int = 2) -> Dict[str, Any]:
    seg_dir = ULTRA_DIR / SEG_KEY.lower()
    seg_meta = load_segment_meta(seg_dir)
    src = segment_source(SEG_KEY, seg_meta)
    if not src.startswith("INTRA"):
        raise RuntimeError(f"{SEG_KEY}: expected INTRA source, got {src}")

    scope = str(os.getenv("MICRO_ALPHA_SYMBOL_SCOPE", "segment") or "segment").strip().lower()
    if scope == "nifty_only":
        symbols = [TARGET_SYMBOL]
    else:
        symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
        if not symbols:
            symbols = [TARGET_SYMBOL]
    old_feature_cols = _load_feature_cols(seg_dir)
    reg_feature_cols = _challenge_feature_cols(old_feature_cols)
    dir_feature_cols = _micro_feature_cols(reg_feature_cols)
    old_plus_micro_cols = _micro_feature_cols(old_feature_cols)

    intraday_table = intraday_research_table()
    df_raw = load_raw_rows(intraday_table, symbols)
    df_raw = apply_intraday_quality_filter(df_raw, SEG_KEY)
    if df_raw.is_empty():
        raise RuntimeError(f"{SEG_KEY}: raw frame empty")

    df_raw = _augment_gap_features(df_raw)
    df_raw = _augment_calculus_features(df_raw)

    de = DataEngine()
    df_feat = de.engineer_all_features(df_raw)
    if df_feat.is_empty():
        raise RuntimeError(f"{SEG_KEY}: engineered frame empty")

    time_col = "ts" if ("ts" in df_feat.columns and bool(df_feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    base_features = _append_unique(list(de.get_feature_columns()), GAP_BASE_FEATURES + CALCULUS_BASE_FEATURES)

    spike_min_return_pct = resolve_spike_min_return_pct(
        SEG_KEY,
        src,
        float((seg_meta.get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 1.2)),
    )
    forward_bars = int(seg_meta.get("forward_bars", 2) or 2)

    df_pair = build_pair_frame(
        df_feat=df_feat,
        base_features=base_features,
        time_col=time_col,
        forward_bars=forward_bars,
        spike_min_return_pct=spike_min_return_pct,
    )
    if df_pair.is_empty():
        raise RuntimeError(f"{SEG_KEY}: pair frame empty")

    df_pair = ensure_feature_cols(df_pair, dir_feature_cols)
    if time_col == "ts":
        df_pair = df_pair.with_columns(pl.col("ts").cast(pl.Datetime, strict=False).dt.date().alias("date"))
    else:
        df_pair = df_pair.with_columns(pl.col("date").cast(pl.Date, strict=False).alias("date"))

    daily_micro, micro_summary = build_1m_micro_features(last_months=6)
    if daily_micro.is_empty():
        raise RuntimeError("No daily micro features built from 1m OHLC")

    # Keep full intraday timeline (including dates beyond OHLC coverage) and
    # propagate the latest available micro-signal per symbol forward.
    df_pair = df_pair.join(daily_micro, on=["symbol", "date"], how="left")
    if df_pair.is_empty():
        raise RuntimeError("Pair frame became empty after micro left-join")

    missing_before_fill = {}
    for base in MICRO_BASE_FEATURES:
        miss = df_pair.select(pl.col(base).is_null().cast(pl.Float64).mean()).item()
        missing_before_fill[base] = float(miss or 0.0)

    df_pair = df_pair.sort(["symbol", "date", time_col])
    for base in MICRO_BASE_FEATURES:
        df_pair = df_pair.with_columns(
            pl.col(base)
            .cast(pl.Float64, strict=False)
            .fill_null(strategy="forward")
            .over("symbol")
            .fill_null(0.0)
            .fill_nan(0.0)
            .alias(base)
        )

    for base in MICRO_BASE_FEATURES:
        df_pair = df_pair.with_columns(
            [
                pl.col(base).alias(f"ce_{base}"),
                pl.col(base).alias(f"pe_{base}"),
            ]
        )

    df_pair = ensure_feature_cols(df_pair, dir_feature_cols)
    df_pair = df_pair.sort(time_col)

    unique_dates = sorted(set(df_pair["date"].to_list()))
    if len(unique_dates) < max(holdout_days + 2, 6):
        raise RuntimeError(f"Insufficient overlap dates for split: found={len(unique_dates)}")

    holdout_dates = unique_dates[-int(holdout_days) :]
    holdout_start = holdout_dates[0]

    train_pool = df_pair.filter(pl.col("date") < pl.lit(holdout_start)).sort(time_col)
    test_df = df_pair.filter(pl.col("date").is_in(holdout_dates)).sort(time_col)
    if train_pool.is_empty() or test_df.is_empty():
        raise RuntimeError("Invalid train/test split after overlap")

    n = len(train_pool)
    i = int(n * 0.80)
    train_df = train_pool.slice(0, max(1, i))
    val_df = train_pool.slice(max(1, i), max(1, n - max(1, i)))
    if train_df.is_empty() or val_df.is_empty():
        raise RuntimeError("Invalid train/val split")

    old_meta = json.loads((seg_dir / "meta.json").read_text(encoding="utf-8"))
    baseline_direction_thr = float(
        (old_meta.get("segment_thresholds", {}) or {}).get(
            "direction", (old_meta.get("best", {}) or {}).get("threshold", 0.5)
        )
    )
    baseline_spike_thr = float(
        (old_meta.get("segment_thresholds", {}) or {}).get(
            "spike", (old_meta.get("head_metrics", {}) or {}).get("spike_threshold", 0.5)
        )
    )

    test_missing_after_fill = {
        base: float(
            test_df.select(pl.col(base).is_null().cast(pl.Float64).mean()).item() or 0.0
        )
        for base in MICRO_BASE_FEATURES
    }

    return {
        "seg_dir": seg_dir,
        "seg_meta": seg_meta,
        "symbols": symbols,
        "time_col": time_col,
        "old_feature_cols": old_feature_cols,
        "reg_feature_cols": reg_feature_cols,
        "dir_feature_cols": dir_feature_cols,
        "old_plus_micro_cols": old_plus_micro_cols,
        "micro_summary": {
            **micro_summary,
            "symbol_scope": scope,
            "merge_mode": "left_join_with_symbol_ffill_then_zero",
            "missing_before_fill": missing_before_fill,
            "missing_in_test_after_fill": test_missing_after_fill,
        },
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "holdout_dates": [str(x) for x in holdout_dates],
        "rows": {
            "pair_total": int(len(df_pair)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "baseline_thresholds": {
            "direction": baseline_direction_thr,
            "spike": baseline_spike_thr,
        },
    }


def _train_direction(
    feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    params: Dict[str, Any],
) -> Tuple[xgb.XGBClassifier, float, Dict[str, Any]]:
    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(feature_cols).to_numpy().astype(np.float32)
    y_train = train_df["y_direction"].to_numpy().astype(np.int32)
    y_val = val_df["y_direction"].to_numpy().astype(np.int32)
    y_test = test_df["y_direction"].to_numpy().astype(np.int32)

    p = copy.deepcopy(params or {})
    p["objective"] = "binary:logistic"
    p["eval_metric"] = "logloss"
    p.setdefault("n_jobs", 6)
    p.setdefault("random_state", 42)
    p.setdefault("tree_method", "hist")

    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    if pos > 0 and neg > 0:
        p["scale_pos_weight"] = float(neg / pos)

    model = xgb.XGBClassifier(**p)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    grid = np.arange(0.35, 0.81, 0.01, dtype=np.float32)
    val_proba = model.predict_proba(X_val)[:, 1]
    thr, val_acc, val_bal, val_obj = choose_threshold(
        y_true=y_val,
        proba=val_proba,
        grid=grid,
        objective=THRESH_OBJECTIVE,
    )

    train_pred = (model.predict_proba(X_train)[:, 1] >= thr).astype(np.int32)
    test_pred = (model.predict_proba(X_test)[:, 1] >= thr).astype(np.int32)

    metrics = {
        "threshold": float(thr),
        "params_effective": copy.deepcopy(p),
        "train_accuracy": float(accuracy_score(y_train, train_pred)),
        "train_balanced_accuracy": float(balanced_accuracy_score(y_train, train_pred)),
        "train_f1": float(f1_score(y_train, train_pred, zero_division=0)),
        "val_accuracy": float(val_acc),
        "val_balanced_accuracy": float(val_bal),
        "val_threshold_objective_score": float(val_obj),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "train_minus_val_balanced_accuracy": float(
            balanced_accuracy_score(y_train, train_pred) - val_bal
        ),
    }
    return model, float(thr), metrics


def _train_huber_reg(
    feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    y_col: str,
    params: Dict[str, Any],
) -> Tuple[xgb.XGBRegressor, Dict[str, Any]]:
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


def _evaluate_after(
    ds: Dict[str, Any],
    direction_model: xgb.XGBClassifier,
    direction_thr: float,
    direction_feature_cols: List[str],
    gain_model: xgb.XGBRegressor,
    stop_model: xgb.XGBRegressor,
) -> Dict[str, Any]:
    seg_dir = ds["seg_dir"]
    test_df = ds["test_df"]

    old_df = ensure_feature_cols(test_df, ds["old_feature_cols"])
    dir_df = ensure_feature_cols(test_df, direction_feature_cols)
    reg_df = ensure_feature_cols(test_df, ds["reg_feature_cols"])

    X_old = old_df.select(ds["old_feature_cols"]).to_numpy().astype(np.float32)
    X_dir = dir_df.select(direction_feature_cols).to_numpy().astype(np.float32)
    X_reg = reg_df.select(ds["reg_feature_cols"]).to_numpy().astype(np.float32)

    y_dir = test_df["y_direction"].to_numpy().astype(np.int32)
    y_spk = test_df["y_spike"].to_numpy().astype(np.int32)
    y_gain = test_df["y_gain"].to_numpy().astype(np.float32)
    y_stop = test_df["y_stop"].to_numpy().astype(np.float32)

    mdl_spk = xgb.XGBClassifier()
    mdl_spk.load_model(str(seg_dir / "spike_model.json"))

    pred_gain = gain_model.predict(X_reg)
    pred_stop = stop_model.predict(X_reg)
    pred_dir = (direction_model.predict_proba(X_dir)[:, 1] >= float(direction_thr)).astype(np.int32)
    pred_spk = (mdl_spk.predict_proba(X_old)[:, 1] >= float(ds["baseline_thresholds"]["spike"])).astype(np.int32)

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
    }


def run_micro_alpha_test() -> Dict[str, Any]:
    ds = _build_dataset(holdout_days=2)

    baseline = eval_head_models(
        test_df=ds["test_df"],
        feature_cols=ds["old_feature_cols"],
        seg_dir=ds["seg_dir"],
        direction_thr=float(ds["baseline_thresholds"]["direction"]),
        spike_thr=float(ds["baseline_thresholds"]["spike"]),
    )

    base_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {}) or {})
    if not base_params:
        raise RuntimeError("Missing base params for segment")

    # Direction: micro-signals with lower complexity depth=4.
    direction_params = copy.deepcopy(base_params)
    direction_params.pop("early_stopping_rounds", None)
    direction_params["learning_rate"] = 0.005
    direction_params["n_estimators"] = 2500
    direction_params["max_depth"] = 4
    direction_params["min_child_weight"] = 10
    direction_params["reg_lambda"] = 3.0

    # Gain/Stop: keep Huber setup that passed prior run (+19.46% reference).
    reg_params = copy.deepcopy(base_params)
    reg_params.pop("early_stopping_rounds", None)
    reg_params["learning_rate"] = 0.005
    reg_params["n_estimators"] = 2500
    reg_params["max_depth"] = 6
    reg_params["min_child_weight"] = 25

    direction_feature_mode = str(os.getenv("MICRO_ALPHA_DIR_FEATURE_MODE", "old_plus_micro") or "old_plus_micro")
    if direction_feature_mode == "full_gap_calc_micro":
        direction_feature_cols = ds["dir_feature_cols"]
    else:
        direction_feature_mode = "old_plus_micro"
        direction_feature_cols = ds["old_plus_micro_cols"]

    dir_model, dir_thr, dir_train_metrics = _train_direction(
        feature_cols=direction_feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        params=direction_params,
    )
    gain_model, gain_train_metrics = _train_huber_reg(
        feature_cols=ds["reg_feature_cols"],
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_gain",
        params=reg_params,
    )
    stop_model, stop_train_metrics = _train_huber_reg(
        feature_cols=ds["reg_feature_cols"],
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_stop",
        params=reg_params,
    )

    after = _evaluate_after(
        ds=ds,
        direction_model=dir_model,
        direction_thr=dir_thr,
        direction_feature_cols=direction_feature_cols,
        # Keep regression heads on huber setup.
        gain_model=gain_model,
        stop_model=stop_model,
    )

    delta = {
        "class_score": float(after["class_score"] - baseline["class_score"]),
        "direction_balanced_accuracy": float(after["direction_balanced_accuracy"] - baseline["direction_balanced_accuracy"]),
        "spike_balanced_accuracy": float(after["spike_balanced_accuracy"] - baseline["spike_balanced_accuracy"]),
        "gain_rmse": float(after["gain_rmse"] - baseline["gain_rmse"]),
        "stop_rmse": float(after["stop_rmse"] - baseline["stop_rmse"]),
        "combined_rmse": float(after["combined_rmse"] - baseline["combined_rmse"]),
    }

    gain_improve_pct = (
        (float(baseline["gain_rmse"]) - float(after["gain_rmse"])) / float(baseline["gain_rmse"]) * 100.0
        if float(baseline["gain_rmse"]) > 1e-9
        else 0.0
    )
    stop_improve_pct = (
        (float(baseline["stop_rmse"]) - float(after["stop_rmse"])) / float(baseline["stop_rmse"]) * 100.0
        if float(baseline["stop_rmse"]) > 1e-9
        else 0.0
    )

    verdict = {
        "direction_delta_positive": bool(delta["direction_balanced_accuracy"] > 0.0),
        "gain_improvement_kept_19pct": bool(gain_improve_pct >= 19.0),
        "goal_pass": bool((delta["direction_balanced_accuracy"] > 0.0) and (gain_improve_pct >= 19.0)),
    }

    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "segment": SEG_KEY,
        "target_symbol": TARGET_SYMBOL,
        "mode": "evaluation_only_no_deploy",
        "setup": {
            "direction": "micro-signals + max_depth=4",
            "regression": "huber reg:pseudohubererror (max_depth=6, min_child_weight=25)",
            "micro_features": list(MICRO_BASE_FEATURES),
            "direction_feature_mode": direction_feature_mode,
        },
        "ohlc_summary": ds["micro_summary"],
        "holdout_dates": ds["holdout_dates"],
        "rows": ds["rows"],
        "feature_counts": {
            "baseline_old": int(len(ds["old_feature_cols"])),
            "reg_gap_calculus": int(len(ds["reg_feature_cols"])),
            "direction_gap_calculus_micro": int(len(ds["dir_feature_cols"])),
            "direction_old_plus_micro": int(len(ds["old_plus_micro_cols"])),
        },
        "thresholds": {
            "baseline_direction": float(ds["baseline_thresholds"]["direction"]),
            "baseline_spike": float(ds["baseline_thresholds"]["spike"]),
            "direction_new": float(dir_thr),
        },
        "baseline": baseline,
        "after": after,
        "delta_vs_baseline": delta,
        "improvement_pct": {
            "gain_rmse": float(gain_improve_pct),
            "stop_rmse": float(stop_improve_pct),
        },
        "training": {
            "direction": dir_train_metrics,
            "gain": gain_train_metrics,
            "stop": stop_train_metrics,
        },
        "verdict": verdict,
    }
    return report


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = now_ts()
    out_json = LOGS_DIR / f"micro_alpha_integration_intraday_index_{ts}.json"
    out_md = LOGS_DIR / f"micro_alpha_integration_intraday_index_{ts}.md"
    out_latest = LOGS_DIR / "micro_alpha_integration_intraday_index_latest.json"

    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    out_latest.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    d = report.get("delta_vs_baseline", {}) or {}
    imp = report.get("improvement_pct", {}) or {}
    v = report.get("verdict", {}) or {}

    md = [
        "# Micro-Alpha Integration (INTRADAY_INDEX_15M)",
        "",
        f"- generated_at: {report.get('generated_at')}",
        f"- ohlc_1m_range: {(report.get('ohlc_summary', {}) or {}).get('daily_feature_date_min', '')} -> {(report.get('ohlc_summary', {}) or {}).get('daily_feature_date_max', '')}",
        f"- holdout_dates: {', '.join(report.get('holdout_dates', []))}",
        "",
        "## Result",
        "",
        f"- direction_delta: {float(d.get('direction_balanced_accuracy', 0.0)):+.4f}",
        f"- gain_rmse_improvement_pct: {float(imp.get('gain_rmse', 0.0)):+.2f}%",
        f"- stop_rmse_improvement_pct: {float(imp.get('stop_rmse', 0.0)):+.2f}%",
        f"- direction_delta_positive: {bool(v.get('direction_delta_positive', False))}",
        f"- gain_improvement_kept_19pct: {bool(v.get('gain_improvement_kept_19pct', False))}",
        f"- goal_pass: {bool(v.get('goal_pass', False))}",
        "",
    ]
    out_md.write_text("\n".join(md), encoding="utf-8")
    return out_json, out_md


def main() -> None:
    report = run_micro_alpha_test()
    out_json, out_md = write_report(report)
    print(f"MICRO_ALPHA_JSON={out_json}")
    print(f"MICRO_ALPHA_MD={out_md}")


if __name__ == "__main__":
    main()
