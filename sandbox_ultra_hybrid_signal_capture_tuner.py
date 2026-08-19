#!/usr/bin/env python3
"""
Deep sandbox tuner for ultra-hybrid:
- Goal: reduce no-signal collapse while protecting big-signal capture.
- Compare tuned challengers vs current ULTRA baseline and SHADOW manifest.
- Evaluate all 4 segments and all 4 heads (direction/spike/gain/stop).

This is evaluation-only: no production artifact overwrite.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    precision_score,
    recall_score,
)

from data_engine import DataEngine
from settings import DB_TABLE_NAME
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
SHADOW_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid_shadow" / "ultra_hybrid_manifest_shadow.json"

SEGMENTS = (
    "EOD_INDEX",
    "EOD_STOCKS",
    "INTRADAY_INDEX_15M",
    "INTRADAY_STOCKS_15M",
)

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

# Research-driven signal-capture features (per option side, then paired as ce_/pe_).
SIGNAL_CAPTURE_BASES = [
    "signal_range_pct",
    "signal_body_pct",
    "signal_body_to_range",
    "signal_range_to_body",
    "signal_close_loc",
    "signal_directional_pressure",
    "signal_wick_skew",
    "signal_vol_flow",
    "signal_force_efficiency",
    "signal_vol_flow_z30",
    "signal_vol_flow_cv5",
    "signal_vol_up_count5",
    "signal_range_mean5",
    "signal_rv5",
    "signal_pressure_flag",
    "signal_pressure_with_flow",
    "signal_low_noise_flow",
]

TIMING_BASE_FEATURES = [
    "timing_pre5_cum_flow_log",
    "timing_pre5_flow_z",
    "timing_pre5_flow_up_count",
    "timing_rv5_z",
    "timing_signal_pre5",
    "timing_window_weight",
]

RELATION_BASE_FEATURES = [
    "relation_underlying_ret_1",
    "relation_peer_mean_ret_1",
    "relation_peer_return_spread",
    "relation_peer_abs_return_gap",
    "relation_peer_sign_opp",
    "relation_breadth_consensus",
    "relation_bank_nonbank_divergence",
    "relation_sector_peer_spread",
]

BANK_LINKED_SYMBOLS = {
    "AXISBANK",
    "BANKNIFTY",
    "HDFCBANK",
    "ICICIBANK",
    "KOTAKBANK",
    "SBIN",
}

NONBANK_LINKED_SYMBOLS = {
    "BAJFINANCE",
    "BHARTIARTL",
    "NIFTY",
    "RELIANCE",
    "SENSEX",
}


@dataclass
class CandidateCfg:
    name: str
    params: Dict[str, Any]
    weighted: bool
    noise_prune: bool
    prune_threshold: float = 0.015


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
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return None
        return round(float(v), d)
    return v


def _append_unique(base: List[str], extras: Sequence[str]) -> List[str]:
    out = list(base)
    for c in extras:
        cc = str(c).strip()
        if cc and cc not in out:
            out.append(cc)
    return out


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def _class_score(y_dir: np.ndarray, pred_dir: np.ndarray, y_spk: np.ndarray, pred_spk: np.ndarray) -> float:
    d_bal = float(balanced_accuracy_score(y_dir, pred_dir))
    d_f1 = float(f1_score(y_dir, pred_dir, zero_division=0))
    p_bal = float(balanced_accuracy_score(y_spk, pred_spk))
    p_f1 = float(f1_score(y_spk, pred_spk, zero_division=0))
    return float(0.5 * ((0.7 * d_bal + 0.3 * d_f1) + (0.65 * p_bal + 0.35 * p_f1)))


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
        .with_columns((((pl.col("_day_open") / pl.col("_day_close").shift(1).over("symbol")) - 1.0) * 100.0).alias("gap_open_prev_close_pct"))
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
        .select(["symbol", "date", "gap_open_prev_close_pct", "gap_open_prev_close_abs_pct", "gap_open_prev_close_dir"])
    )
    out = df.join(day, on=["symbol", "date"], how="left")
    return out.with_columns(
        [
            pl.col("gap_open_prev_close_pct").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("gap_open_prev_close_abs_pct").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("gap_open_prev_close_dir").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
        ]
    )


def _augment_calculus_features(df_raw: pl.DataFrame, intraday_mode: bool) -> pl.DataFrame:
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

    part_cols = ["symbol", "date"] if (intraday_mode and "date" in df_base.columns and "ts" in df_base.columns) else ["symbol"]
    uniq = (
        df_base.select(join_cols + ["underlying_price"])
        .drop_nulls(["underlying_price"])
        .unique(subset=join_cols, keep="last")
        .sort(order_cols)
    )
    if uniq.is_empty():
        return df_base.with_columns([pl.lit(0.0).alias(c) for c in CALCULUS_BASE_FEATURES])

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


def _augment_signal_capture_features(df_raw: pl.DataFrame, intraday_mode: bool) -> pl.DataFrame:
    req = {"symbol", "option_type", "open", "high", "low", "close", "vol"}
    if not req.issubset(set(df_raw.columns)):
        return df_raw

    out = df_raw.with_columns(
        [
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("option_type").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("option_type"),
            pl.col("open").cast(pl.Float64, strict=False).alias("open"),
            pl.col("high").cast(pl.Float64, strict=False).alias("high"),
            pl.col("low").cast(pl.Float64, strict=False).alias("low"),
            pl.col("close").cast(pl.Float64, strict=False).alias("close"),
            pl.col("vol").cast(pl.Float64, strict=False).alias("vol"),
        ]
    )

    if "strike" in out.columns:
        out = out.with_columns(pl.col("strike").cast(pl.Float64, strict=False).alias("strike"))
    if "expiry_date" in out.columns:
        out = out.with_columns(pl.col("expiry_date").cast(pl.Date, strict=False).alias("expiry_date"))
    if "date" in out.columns:
        out = out.with_columns(pl.col("date").cast(pl.Date, strict=False).alias("date"))
    if "ts" in out.columns:
        out = out.with_columns(pl.col("ts").cast(pl.Datetime, strict=False).alias("ts"))

    part_cols = ["symbol", "option_type"]
    if "strike" in out.columns:
        part_cols.append("strike")
    if "expiry_date" in out.columns:
        part_cols.append("expiry_date")
    if intraday_mode and "date" in out.columns:
        part_cols.append("date")

    order_cols = list(part_cols)
    if intraday_mode and "ts" in out.columns:
        order_cols.append("ts")
    elif "date" in out.columns:
        order_cols.append("date")

    out = out.sort(order_cols)

    range_px = (pl.col("high") - pl.col("low")).clip(lower_bound=0.0).alias("_signal_range_px")
    body_px = (pl.col("close") - pl.col("open")).alias("_signal_body_px")
    range_pct = (pl.col("_signal_range_px") / pl.col("open").clip(1e-9, None) * 100.0).alias("signal_range_pct")
    body_pct = (pl.col("_signal_body_px").abs() / pl.col("open").clip(1e-9, None) * 100.0).alias("signal_body_pct")
    body_to_range = (pl.col("signal_body_pct") / (pl.col("signal_range_pct") + 1e-9)).alias("signal_body_to_range")
    range_to_body = ((pl.col("signal_range_pct") + 1e-9) / (pl.col("signal_body_pct") + 1e-9)).clip(0.0, 25.0).alias("signal_range_to_body")
    close_loc = ((pl.col("close") - pl.col("low")) / ((pl.col("high") - pl.col("low")) + 1e-9)).alias("signal_close_loc")
    directional_pressure = (pl.col("_signal_body_px") / (pl.col("_signal_range_px") + 1e-9)).clip(-1.0, 1.0).alias("signal_directional_pressure")
    upper_wick = (
        pl.when(pl.col("open") >= pl.col("close"))
        .then(pl.col("high") - pl.col("open"))
        .otherwise(pl.col("high") - pl.col("close"))
        .clip(lower_bound=0.0)
        .alias("_signal_upper_wick")
    )
    lower_wick = (
        pl.when(pl.col("open") <= pl.col("close"))
        .then(pl.col("open") - pl.col("low"))
        .otherwise(pl.col("close") - pl.col("low"))
        .clip(lower_bound=0.0)
        .alias("_signal_lower_wick")
    )

    out = out.with_columns([range_px, body_px])
    out = out.with_columns([range_pct, body_pct])
    out = out.with_columns([body_to_range, range_to_body, close_loc, directional_pressure, upper_wick, lower_wick])
    out = out.with_columns(
        ((pl.col("_signal_lower_wick") - pl.col("_signal_upper_wick")) / (pl.col("_signal_range_px") + 1e-9))
        .clip(-1.0, 1.0)
        .alias("signal_wick_skew")
    )

    vol_flow = (pl.col("vol") - pl.col("vol").shift(1).over(part_cols)).clip(lower_bound=0.0).fill_null(0.0).alias("signal_vol_flow")
    out = out.with_columns(vol_flow)
    out = out.with_columns((pl.col("signal_directional_pressure") * pl.col("signal_vol_flow").clip(lower_bound=0.0).log1p()).clip(-15.0, 15.0).alias("signal_force_efficiency"))

    out = out.with_columns((((pl.col("close") / pl.col("close").shift(1).over(part_cols)) - 1.0) * 100.0).alias("_ret1"))
    out = out.with_columns(
        [
            pl.col("signal_range_pct").rolling_mean(window_size=5, min_periods=3).over(part_cols).alias("signal_range_mean5"),
            pl.col("_ret1").rolling_std(window_size=5, min_periods=3).over(part_cols).alias("signal_rv5"),
            pl.col("signal_vol_flow").rolling_mean(window_size=5, min_periods=3).over(part_cols).alias("_flow_ma5"),
            pl.col("signal_vol_flow").rolling_std(window_size=5, min_periods=3).over(part_cols).alias("_flow_sd5"),
            pl.col("signal_vol_flow").rolling_mean(window_size=30, min_periods=15).over(part_cols).alias("_flow_ma30"),
            pl.col("signal_vol_flow").rolling_std(window_size=30, min_periods=15).over(part_cols).alias("_flow_sd30"),
            pl.col("signal_vol_flow").shift(1).over(part_cols).alias("_flow_prev"),
        ]
    )

    out = out.with_columns(
        [
            (pl.col("_flow_sd5") / (pl.col("_flow_ma5") + 1.0)).alias("signal_vol_flow_cv5"),
            ((pl.col("signal_vol_flow") - pl.col("_flow_ma30")) / (pl.col("_flow_sd30") + 1e-9)).alias("signal_vol_flow_z30"),
            (
                (pl.col("signal_vol_flow") > pl.col("_flow_prev"))
                .cast(pl.Float64)
                .rolling_sum(window_size=5, min_periods=3)
                .over(part_cols)
            ).alias("signal_vol_up_count5"),
            pl.col("signal_rv5").rolling_mean(window_size=20, min_periods=10).over(part_cols).alias("_rv5_ma20"),
        ]
    )

    out = out.with_columns(
        [
            (
                (pl.col("signal_body_to_range") > 0.60)
                & ((pl.col("signal_close_loc") > 0.72) | (pl.col("signal_close_loc") < 0.28))
            )
            .cast(pl.Float64)
            .alias("signal_pressure_flag"),
            (pl.col("signal_vol_flow_cv5") <= 0.35).cast(pl.Float64).alias("signal_low_noise_flow"),
        ]
    )
    out = out.with_columns(
        (
            (pl.col("signal_pressure_flag") > 0.5)
            & (pl.col("signal_vol_up_count5") >= 4.0)
            & (pl.col("signal_rv5") >= pl.col("_rv5_ma20"))
        )
        .cast(pl.Float64)
        .alias("signal_pressure_with_flow")
    )

    out = out.with_columns(
        [
            pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0)
            for c in SIGNAL_CAPTURE_BASES
        ]
    )
    drop_cols = [
        c
        for c in [
            "_flow_ma5",
            "_flow_sd5",
            "_flow_ma30",
            "_flow_sd30",
            "_flow_prev",
            "_rv5_ma20",
            "_ret1",
            "_signal_range_px",
            "_signal_body_px",
            "_signal_upper_wick",
            "_signal_lower_wick",
        ]
        if c in out.columns
    ]
    if drop_cols:
        out = out.drop(drop_cols)
    return out


def _augment_relation_features(df_raw: pl.DataFrame, intraday_mode: bool) -> pl.DataFrame:
    def _zero_fill(df_in: pl.DataFrame) -> pl.DataFrame:
        exprs: List[pl.Expr] = []
        for c in RELATION_BASE_FEATURES:
            if c in df_in.columns:
                exprs.append(pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).alias(c))
            else:
                exprs.append(pl.lit(0.0).alias(c))
        return df_in.with_columns(exprs)

    req = {"symbol", "underlying_price", "date"}
    if not req.issubset(set(df_raw.columns)):
        return _zero_fill(df_raw)
    if intraday_mode and "ts" not in df_raw.columns:
        return _zero_fill(df_raw)

    out = df_raw.with_columns(
        [
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("underlying_price").cast(pl.Float64, strict=False).alias("underlying_price"),
            pl.col("date").cast(pl.Date, strict=False).alias("date"),
        ]
    )
    if intraday_mode:
        out = out.with_columns(pl.col("ts").cast(pl.Datetime, strict=False).alias("ts"))

    time_cols = ["date"] + (["ts"] if intraday_mode else [])
    join_cols = ["symbol"] + time_cols
    px = (
        out.select(join_cols + ["underlying_price"])
        .drop_nulls(["underlying_price"])
        .group_by(join_cols)
        .agg(pl.median("underlying_price").alias("_und_px"))
    )
    if px.is_empty():
        return _zero_fill(out)

    part_cols = ["symbol", "date"] if intraday_mode else ["symbol"]
    order_cols = list(part_cols) + (["ts"] if intraday_mode else [])
    px = px.sort(order_cols).with_columns(
        (((pl.col("_und_px") / pl.col("_und_px").shift(1).over(part_cols)) - 1.0) * 100.0).alias("_ret1_pct")
    )
    px = px.with_columns(
        [
            pl.col("_ret1_pct").fill_null(0.0).fill_nan(0.0).clip(-25.0, 25.0).alias("_ret1_pct"),
            pl.when(pl.col("symbol").is_in(sorted(BANK_LINKED_SYMBOLS))).then(1).otherwise(0).alias("_is_bank_linked"),
            pl.when(pl.col("symbol").is_in(sorted(NONBANK_LINKED_SYMBOLS))).then(1).otherwise(0).alias("_is_nonbank_linked"),
        ]
    )

    agg = (
        px.group_by(time_cols)
        .agg(
            [
                pl.col("_ret1_pct").sum().alias("_ret_sum"),
                pl.col("_ret1_pct").count().alias("_ret_count"),
                (pl.col("_ret1_pct") > 1e-9).cast(pl.Float64).mean().alias("_pos_share"),
                (pl.col("_ret1_pct") < -1e-9).cast(pl.Float64).mean().alias("_neg_share"),
                pl.when(pl.col("_is_bank_linked") == 1).then(pl.col("_ret1_pct")).otherwise(None).mean().alias("_bank_linked_mean"),
                pl.when(pl.col("_is_nonbank_linked") == 1).then(pl.col("_ret1_pct")).otherwise(None).mean().alias("_nonbank_linked_mean"),
            ]
        )
        .with_columns(
            [
                pl.when(pl.col("_pos_share") >= pl.col("_neg_share"))
                .then(pl.col("_pos_share"))
                .otherwise(pl.col("_neg_share"))
                .fill_null(0.0)
                .alias("relation_breadth_consensus"),
                (pl.col("_bank_linked_mean").fill_null(0.0) - pl.col("_nonbank_linked_mean").fill_null(0.0))
                .alias("relation_bank_nonbank_divergence"),
            ]
        )
    )

    px = px.join(agg, on=time_cols, how="left")
    px = px.with_columns(
        [
            pl.col("_ret1_pct").alias("relation_underlying_ret_1"),
            pl.when(pl.col("_ret_count") > 1)
            .then((pl.col("_ret_sum") - pl.col("_ret1_pct")) / (pl.col("_ret_count") - 1))
            .otherwise(0.0)
            .alias("relation_peer_mean_ret_1"),
        ]
    )
    px = px.with_columns(
        [
            (pl.col("relation_underlying_ret_1") - pl.col("relation_peer_mean_ret_1")).alias("relation_peer_return_spread"),
            (pl.col("relation_underlying_ret_1") - pl.col("relation_peer_mean_ret_1")).abs().alias("relation_peer_abs_return_gap"),
            pl.when(pl.col("_is_bank_linked") == 1)
            .then(pl.col("_bank_linked_mean"))
            .when(pl.col("_is_nonbank_linked") == 1)
            .then(pl.col("_nonbank_linked_mean"))
            .otherwise(pl.col("relation_peer_mean_ret_1"))
            .fill_null(0.0)
            .alias("_sector_peer_mean"),
            pl.when(pl.col("relation_underlying_ret_1") > 1e-9)
            .then(1)
            .when(pl.col("relation_underlying_ret_1") < -1e-9)
            .then(-1)
            .otherwise(0)
            .alias("_self_sign"),
            pl.when(pl.col("relation_peer_mean_ret_1") > 1e-9)
            .then(1)
            .when(pl.col("relation_peer_mean_ret_1") < -1e-9)
            .then(-1)
            .otherwise(0)
            .alias("_peer_sign"),
        ]
    )
    px = px.with_columns(
        [
            ((pl.col("_self_sign") != 0) & (pl.col("_peer_sign") != 0) & (pl.col("_self_sign") != pl.col("_peer_sign")))
            .cast(pl.Float64)
            .alias("relation_peer_sign_opp"),
            (pl.col("relation_underlying_ret_1") - pl.col("_sector_peer_mean")).alias("relation_sector_peer_spread"),
        ]
    )

    rel_cols = join_cols + RELATION_BASE_FEATURES
    out = out.join(px.select(rel_cols), on=join_cols, how="left")
    return _zero_fill(out)


def _augment_timing_hint_features(df_raw: pl.DataFrame, intraday_mode: bool) -> pl.DataFrame:
    def _zero_fill(df_in: pl.DataFrame) -> pl.DataFrame:
        exprs: List[pl.Expr] = []
        for c in TIMING_BASE_FEATURES:
            if c in df_in.columns:
                exprs.append(pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).alias(c))
            else:
                exprs.append(pl.lit(0.0).alias(c))
        return df_in.with_columns(exprs)

    if not intraday_mode:
        return _zero_fill(df_raw)

    req = {"symbol", "option_type", "vol", "date", "ts"}
    if not req.issubset(set(df_raw.columns)):
        return _zero_fill(df_raw)

    out = df_raw.with_columns(
        [
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("option_type").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("option_type"),
            pl.col("vol").cast(pl.Float64, strict=False).alias("vol"),
            pl.col("date").cast(pl.Date, strict=False).alias("date"),
            pl.col("ts").cast(pl.Datetime, strict=False).alias("ts"),
        ]
    )
    if "strike" in out.columns:
        out = out.with_columns(pl.col("strike").cast(pl.Float64, strict=False).alias("strike"))
    if "expiry_date" in out.columns:
        out = out.with_columns(pl.col("expiry_date").cast(pl.Date, strict=False).alias("expiry_date"))
    if "underlying_price" in out.columns:
        out = out.with_columns(pl.col("underlying_price").cast(pl.Float64, strict=False).alias("underlying_price"))
    else:
        out = out.with_columns(pl.lit(None).cast(pl.Float64).alias("underlying_price"))

    if out.select(pl.col("ts").is_not_null().any()).item() is False:
        return _zero_fill(df_raw)

    part_cols = ["symbol", "option_type"]
    if "strike" in out.columns:
        part_cols.append("strike")
    if "expiry_date" in out.columns:
        part_cols.append("expiry_date")
    part_cols.append("date")

    out = out.sort(part_cols + ["ts"]).with_columns(
        (pl.col("vol") - pl.col("vol").shift(1).over(part_cols)).alias("_vol_diff")
    )
    out = out.with_columns(
        pl.when(pl.col("_vol_diff") > 0.0)
        .then(pl.col("_vol_diff"))
        .otherwise(0.0)
        .cast(pl.Float64)
        .alias("_vol_diff_pos")
    )

    agg = (
        out.group_by(["symbol", "date", "ts"])
        .agg(
            [
                pl.when(pl.col("option_type") == "CE").then(pl.col("_vol_diff_pos")).otherwise(0.0).sum().alias("_chain_ce_flow"),
                pl.when(pl.col("option_type") == "PE").then(pl.col("_vol_diff_pos")).otherwise(0.0).sum().alias("_chain_pe_flow"),
                pl.median("underlying_price").alias("_und_px_med"),
            ]
        )
        .sort(["symbol", "date", "ts"])
    )
    if agg.is_empty():
        return _zero_fill(df_raw)

    agg = agg.with_columns((pl.col("_chain_ce_flow") + pl.col("_chain_pe_flow")).alias("_chain_total_flow"))
    agg = agg.with_columns(
        [
            (pl.col("_chain_total_flow") - pl.col("_chain_total_flow").shift(1).over(["symbol", "date"])).alias("_flow_delta"),
            (pl.col("ts").dt.hour() * 60 + pl.col("ts").dt.minute()).alias("_minute"),
            (((pl.col("_und_px_med") / pl.col("_und_px_med").shift(1).over(["symbol", "date"])) - 1.0) * 100.0).alias("_u_ret1"),
        ]
    )
    agg = agg.with_columns(
        [
            (pl.col("_flow_delta") > 0.0).cast(pl.Float64).alias("_flow_up"),
            pl.col("_chain_total_flow").rolling_sum(window_size=5, min_periods=3).over(["symbol", "date"]).alias("_pre5_cum"),
            pl.col("_u_ret1").rolling_std(window_size=5, min_periods=3).over(["symbol", "date"]).alias("_rv5"),
        ]
    )
    agg = agg.with_columns(
        [
            pl.col("_flow_up").rolling_sum(window_size=5, min_periods=3).over(["symbol", "date"]).alias("_pre5_up_count"),
            pl.col("_pre5_cum").rolling_mean(window_size=30, min_periods=15).over(["symbol", "date"]).alias("_pre5_ma30"),
            pl.col("_pre5_cum").rolling_std(window_size=30, min_periods=15).over(["symbol", "date"]).alias("_pre5_sd30"),
            pl.col("_rv5").rolling_mean(window_size=30, min_periods=15).over(["symbol", "date"]).alias("_rv5_ma30"),
            pl.col("_rv5").rolling_std(window_size=30, min_periods=15).over(["symbol", "date"]).alias("_rv5_sd30"),
        ]
    )
    agg = agg.with_columns(
        [
            pl.col("_pre5_cum").clip(lower_bound=0.0).log1p().alias("timing_pre5_cum_flow_log"),
            ((pl.col("_pre5_cum") - pl.col("_pre5_ma30")) / (pl.col("_pre5_sd30") + 1e-9)).alias("timing_pre5_flow_z"),
            pl.col("_pre5_up_count").alias("timing_pre5_flow_up_count"),
            ((pl.col("_rv5") - pl.col("_rv5_ma30")) / (pl.col("_rv5_sd30") + 1e-9)).alias("timing_rv5_z"),
            pl.when(pl.col("_minute") < 630)
            .then(1.25)
            .when(pl.col("_minute") < 780)
            .then(0.85)
            .otherwise(1.10)
            .cast(pl.Float64)
            .alias("timing_window_weight"),
        ]
    )
    agg = agg.with_columns(
        (
            (pl.col("timing_pre5_flow_z") >= 1.5)
            & (pl.col("timing_pre5_flow_up_count") >= 4.0)
            & (pl.col("timing_rv5_z") >= 0.5)
        )
        .cast(pl.Float64)
        .alias("timing_signal_pre5")
    )

    timing_cols = ["symbol", "date", "ts"] + TIMING_BASE_FEATURES
    out_join = df_raw.join(agg.select(timing_cols), on=["symbol", "date", "ts"], how="left")
    out_join = out_join.with_columns(
        [
            pl.col("timing_pre5_cum_flow_log").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).clip(lower_bound=0.0),
            pl.col("timing_pre5_flow_z").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).clip(-10.0, 10.0),
            pl.col("timing_pre5_flow_up_count").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).clip(0.0, 5.0),
            pl.col("timing_rv5_z").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).clip(-10.0, 10.0),
            pl.col("timing_signal_pre5").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).clip(0.0, 1.0),
            pl.col("timing_window_weight").cast(pl.Float64, strict=False).fill_null(1.0).fill_nan(1.0),
        ]
    )
    return out_join


def _load_feature_cols(seg_dir: Path) -> List[str]:
    path = seg_dir / "feature_columns.pkl"
    if not path.exists():
        raise RuntimeError(f"Missing feature columns: {path}")
    cols = [str(c) for c in list(joblib.load(path) or []) if str(c).strip()]
    if not cols:
        raise RuntimeError(f"Empty feature columns: {path}")
    return cols


def _challenger_feature_cols(old_cols: List[str]) -> List[str]:
    out = list(old_cols)
    for side in ("ce", "pe"):
        for base in GAP_BASE_FEATURES + CALCULUS_BASE_FEATURES + SIGNAL_CAPTURE_BASES + TIMING_BASE_FEATURES + RELATION_BASE_FEATURES:
            col = f"{side}_{base}"
            if col not in out:
                out.append(col)
    return out


def _normalize_importance(raw_imp: Dict[str, float], feature_cols: List[str]) -> Dict[str, float]:
    out = {f: 0.0 for f in feature_cols}
    if not raw_imp:
        return out
    for k, v in raw_imp.items():
        key = str(k)
        val = float(v)
        if key in out:
            out[key] += val
            continue
        if key.startswith("f") and key[1:].isdigit():
            idx = int(key[1:])
            if 0 <= idx < len(feature_cols):
                out[feature_cols[idx]] += val
    total = float(sum(max(0.0, x) for x in out.values()))
    if total > 1e-12:
        for f in feature_cols:
            out[f] = float(max(0.0, out[f]) / total)
    return out


def _make_recent_weights(n: int) -> np.ndarray:
    if n <= 1:
        return np.ones(n, dtype=np.float32)
    ranks = np.linspace(0.0, 1.0, num=n, dtype=np.float32)
    return np.where(ranks >= 0.80, 1.35, np.where(ranks >= 0.45, 1.08, 0.90)).astype(np.float32)


def _make_sample_weight(train_df: pl.DataFrame, y_col: str) -> np.ndarray:
    n = int(len(train_df))
    w = _make_recent_weights(n)
    if y_col in ("y_direction", "y_spike") and "y_spike" in train_df.columns:
        y_spk = train_df["y_spike"].to_numpy().astype(np.int32)
        w = w * np.where(y_spk == 1, 1.60, 1.0).astype(np.float32)
    if y_col in ("y_gain", "y_stop") and "ret_fwd_pct" in train_df.columns:
        mag = np.abs(train_df["ret_fwd_pct"].to_numpy().astype(np.float32))
        w = w * (1.0 + np.clip(mag / 3.0, 0.0, 1.5)).astype(np.float32)
    return w.astype(np.float32)


def _probe_prune_features(
    params: Dict[str, Any],
    feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    threshold: float,
) -> Tuple[List[str], Dict[str, Any]]:
    train_df = ensure_feature_cols(train_df, feature_cols)
    val_df = ensure_feature_cols(val_df, feature_cols)
    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)

    y_dir_train = train_df["y_direction"].to_numpy().astype(np.int32)
    y_dir_val = val_df["y_direction"].to_numpy().astype(np.int32)
    y_spk_train = train_df["y_spike"].to_numpy().astype(np.int32)
    y_spk_val = val_df["y_spike"].to_numpy().astype(np.int32)
    y_gain_train = train_df["y_gain"].to_numpy().astype(np.float32)
    y_gain_val = val_df["y_gain"].to_numpy().astype(np.float32)
    y_stop_train = train_df["y_stop"].to_numpy().astype(np.float32)
    y_stop_val = val_df["y_stop"].to_numpy().astype(np.float32)

    probe = copy.deepcopy(params or {})
    rounds = int(max(320, min(900, round(float(probe.get("n_estimators", 1200)) * 0.35))))
    probe["n_estimators"] = rounds
    probe.setdefault("n_jobs", 6)
    probe.setdefault("random_state", 42)
    probe.setdefault("tree_method", "hist")

    d_params = copy.deepcopy(probe)
    d_params["objective"] = "binary:logistic"
    d_params["eval_metric"] = "logloss"
    pos = float(np.sum(y_dir_train == 1))
    neg = float(np.sum(y_dir_train == 0))
    if pos > 0 and neg > 0:
        d_params["scale_pos_weight"] = float(neg / pos)
    m_dir = xgb.XGBClassifier(**d_params)
    m_dir.fit(X_train, y_dir_train, eval_set=[(X_val, y_dir_val)], verbose=False)

    s_params = copy.deepcopy(d_params)
    pos = float(np.sum(y_spk_train == 1))
    neg = float(np.sum(y_spk_train == 0))
    if pos > 0 and neg > 0:
        s_params["scale_pos_weight"] = float(neg / pos)
    m_spk = xgb.XGBClassifier(**s_params)
    m_spk.fit(X_train, y_spk_train, eval_set=[(X_val, y_spk_val)], verbose=False)

    r_params = copy.deepcopy(probe)
    r_params["objective"] = "reg:squarederror"
    r_params["eval_metric"] = "rmse"
    r_params.pop("scale_pos_weight", None)
    m_gain = xgb.XGBRegressor(**r_params)
    m_gain.fit(X_train, y_gain_train, eval_set=[(X_val, y_gain_val)], verbose=False)
    m_stop = xgb.XGBRegressor(**r_params)
    m_stop.fit(X_train, y_stop_train, eval_set=[(X_val, y_stop_val)], verbose=False)

    imp_dir = _normalize_importance(m_dir.get_booster().get_score(importance_type="gain"), feature_cols)
    imp_spk = _normalize_importance(m_spk.get_booster().get_score(importance_type="gain"), feature_cols)
    imp_gain = _normalize_importance(m_gain.get_booster().get_score(importance_type="gain"), feature_cols)
    imp_stop = _normalize_importance(m_stop.get_booster().get_score(importance_type="gain"), feature_cols)

    agg_max = {
        f: float(max(imp_dir.get(f, 0.0), imp_spk.get(f, 0.0), imp_gain.get(f, 0.0), imp_stop.get(f, 0.0)))
        for f in feature_cols
    }
    keep = [f for f in feature_cols if float(agg_max.get(f, 0.0)) >= float(threshold)]
    fallback_used = False
    if not keep:
        fallback_used = True
        ranked = sorted([(f, float(agg_max.get(f, 0.0))) for f in feature_cols], key=lambda x: x[1], reverse=True)
        keep = [f for f, _ in ranked[: min(12, len(ranked))]]
    dropped = [f for f in feature_cols if f not in keep]
    top_ranked = sorted([(f, float(agg_max.get(f, 0.0))) for f in feature_cols], key=lambda x: x[1], reverse=True)[:20]
    return keep, {
        "threshold": float(threshold),
        "keep_count": int(len(keep)),
        "drop_count": int(len(dropped)),
        "fallback_used": bool(fallback_used),
        "top_ranked": [(f, _round(v, 6)) for f, v in top_ranked],
    }


def _train_binary_head(
    params: Dict[str, Any],
    feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    y_col: str,
    sample_weight: Optional[np.ndarray] = None,
) -> Tuple[xgb.XGBClassifier, float, Dict[str, Any]]:
    train_df = ensure_feature_cols(train_df, feature_cols)
    val_df = ensure_feature_cols(val_df, feature_cols)
    test_df = ensure_feature_cols(test_df, feature_cols)

    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(feature_cols).to_numpy().astype(np.float32)
    y_train = train_df[y_col].to_numpy().astype(np.int32)
    y_val = val_df[y_col].to_numpy().astype(np.int32)
    y_test = test_df[y_col].to_numpy().astype(np.int32)

    p = copy.deepcopy(params or {})
    p.pop("early_stopping_rounds", None)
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
    fit_kwargs: Dict[str, Any] = {"eval_set": [(X_val, y_val)], "verbose": False}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight
    model.fit(X_train, y_train, **fit_kwargs)

    grid = np.arange(0.35, 0.81, 0.01, dtype=np.float32) if y_col == "y_direction" else np.arange(0.20, 0.91, 0.01, dtype=np.float32)
    val_proba = model.predict_proba(X_val)[:, 1]
    thr, val_acc, val_bal, val_obj = choose_threshold(y_true=y_val, proba=val_proba, grid=grid, objective=THRESH_OBJECTIVE)

    train_pred = (model.predict_proba(X_train)[:, 1] >= thr).astype(np.int32)
    test_pred = (model.predict_proba(X_test)[:, 1] >= thr).astype(np.int32)

    metrics = {
        "threshold": float(thr),
        "params_effective": copy.deepcopy(p),
        "train_accuracy": float(accuracy_score(y_train, train_pred)),
        "train_balanced_accuracy": float(balanced_accuracy_score(y_train, train_pred)),
        "train_f1": float(f1_score(y_train, train_pred, zero_division=0)),
        "train_recall": float(recall_score(y_train, train_pred, zero_division=0)),
        "val_accuracy": float(val_acc),
        "val_balanced_accuracy": float(val_bal),
        "val_threshold_objective_score": float(val_obj),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "train_minus_val_balanced_accuracy": float(
            float(balanced_accuracy_score(y_train, train_pred)) - float(val_bal)
        ),
    }
    return model, float(thr), metrics


def _train_reg_head(
    params: Dict[str, Any],
    feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    y_col: str,
    sample_weight: Optional[np.ndarray] = None,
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
    p.pop("early_stopping_rounds", None)
    p.pop("scale_pos_weight", None)
    p["objective"] = "reg:squarederror"
    p["eval_metric"] = "rmse"
    p.setdefault("n_jobs", 6)
    p.setdefault("random_state", 42)
    p.setdefault("tree_method", "hist")

    model = xgb.XGBRegressor(**p)
    fit_kwargs: Dict[str, Any] = {"eval_set": [(X_val, y_val)], "verbose": False}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight
    model.fit(X_train, y_train, **fit_kwargs)

    m_train = _reg_metrics(y_train, model.predict(X_train))
    m_val = _reg_metrics(y_val, model.predict(X_val))
    m_test = _reg_metrics(y_test, model.predict(X_test))
    metrics = {
        "params_effective": copy.deepcopy(p),
        "train_rmse": float(m_train["rmse"]),
        "val_rmse": float(m_val["rmse"]),
        "test_rmse": float(m_test["rmse"]),
        "train_mae": float(m_train["mae"]),
        "val_mae": float(m_val["mae"]),
        "test_mae": float(m_test["mae"]),
        "val_minus_train_rmse": float(m_val["rmse"] - m_train["rmse"]),
    }
    return model, metrics


def _evaluate_models(
    test_df: pl.DataFrame,
    feature_cols: Any,
    direction_model: Any,
    direction_thr: float,
    spike_model: Any,
    spike_thr: float,
    gain_model: Any,
    stop_model: Any,
) -> Dict[str, Any]:
    if isinstance(feature_cols, dict):
        dir_cols = [str(c) for c in list(feature_cols.get("direction") or []) if str(c).strip()]
        spk_cols = [str(c) for c in list(feature_cols.get("spike") or []) if str(c).strip()]
        gain_cols = [str(c) for c in list(feature_cols.get("gain") or []) if str(c).strip()]
        stop_cols = [str(c) for c in list(feature_cols.get("stop") or []) if str(c).strip()]
        union_cols = list(dict.fromkeys(dir_cols + spk_cols + gain_cols + stop_cols))
        if not union_cols:
            raise RuntimeError("evaluate_models: empty feature columns")
        df = ensure_feature_cols(test_df, union_cols)
        X_dir = df.select(dir_cols).to_numpy().astype(np.float32)
        X_spk = df.select(spk_cols).to_numpy().astype(np.float32)
        X_gain = df.select(gain_cols).to_numpy().astype(np.float32)
        X_stop = df.select(stop_cols).to_numpy().astype(np.float32)
    else:
        cols = [str(c) for c in list(feature_cols or []) if str(c).strip()]
        if not cols:
            raise RuntimeError("evaluate_models: empty feature columns")
        df = ensure_feature_cols(test_df, cols)
        X_dir = df.select(cols).to_numpy().astype(np.float32)
        X_spk = X_dir
        X_gain = X_dir
        X_stop = X_dir

    y_dir = df["y_direction"].to_numpy().astype(np.int32)
    y_spk = df["y_spike"].to_numpy().astype(np.int32)
    y_gain = df["y_gain"].to_numpy().astype(np.float32)
    y_stop = df["y_stop"].to_numpy().astype(np.float32)
    ret_abs = np.abs(df["ret_fwd_pct"].to_numpy().astype(np.float32)) if "ret_fwd_pct" in df.columns else np.abs(y_gain)

    proba_dir = direction_model.predict_proba(X_dir)[:, 1]
    proba_spk = spike_model.predict_proba(X_spk)[:, 1]
    pred_dir = (proba_dir >= float(direction_thr)).astype(np.int32)
    pred_spk = (proba_spk >= float(spike_thr)).astype(np.int32)
    pred_gain = gain_model.predict(X_gain)
    pred_stop = stop_model.predict(X_stop)

    cls_score = _class_score(y_dir, pred_dir, y_spk, pred_spk)
    g = _reg_metrics(y_gain, pred_gain)
    s = _reg_metrics(y_stop, pred_stop)

    big_thr = float(np.quantile(ret_abs, 0.90)) if len(ret_abs) else 0.0
    big_mask = ret_abs >= big_thr
    if int(np.sum(big_mask)) <= 0:
        big_capture = 0.0
        dir_big_hit = 0.0
    else:
        big_capture = float(np.mean(pred_spk[big_mask] == 1))
        y_big_dir = (df["ret_fwd_pct"].to_numpy().astype(np.float32)[big_mask] > 0.0).astype(np.int32)
        dir_big_hit = float(np.mean(pred_dir[big_mask] == y_big_dir))

    signal_mask = (pred_dir == 1) & (pred_spk == 1)
    signal_rate = float(np.mean(signal_mask))
    no_signal_flag = bool(signal_rate < 0.005)

    return {
        "direction_balanced_accuracy": float(balanced_accuracy_score(y_dir, pred_dir)),
        "direction_f1": float(f1_score(y_dir, pred_dir, zero_division=0)),
        "direction_recall": float(recall_score(y_dir, pred_dir, zero_division=0)),
        "direction_precision": float(precision_score(y_dir, pred_dir, zero_division=0)),
        "spike_balanced_accuracy": float(balanced_accuracy_score(y_spk, pred_spk)),
        "spike_f1": float(f1_score(y_spk, pred_spk, zero_division=0)),
        "spike_recall": float(recall_score(y_spk, pred_spk, zero_division=0)),
        "spike_precision": float(precision_score(y_spk, pred_spk, zero_division=0)),
        "class_score": float(cls_score),
        "gain_rmse": float(g["rmse"]),
        "gain_mae": float(g["mae"]),
        "stop_rmse": float(s["rmse"]),
        "stop_mae": float(s["mae"]),
        "combined_rmse": float(g["rmse"] + s["rmse"]),
        "combined_mae": float(g["mae"] + s["mae"]),
        "signal_rate": float(signal_rate),
        "no_signal_flag": bool(no_signal_flag),
        "big_move_threshold_abs_ret_pct": float(big_thr),
        "big_move_capture_spike_recall": float(big_capture),
        "big_move_direction_hit_rate": float(dir_big_hit),
    }


def _overfit_risk(
    direction_metrics: Dict[str, Any],
    spike_metrics: Dict[str, Any],
    gain_metrics: Dict[str, Any],
    stop_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    d_gap = float(direction_metrics.get("train_minus_val_balanced_accuracy", 0.0))
    s_gap = float(spike_metrics.get("train_minus_val_balanced_accuracy", 0.0))
    g_gap = float(gain_metrics.get("val_minus_train_rmse", 0.0))
    st_gap = float(stop_metrics.get("val_minus_train_rmse", 0.0))
    max_cls_gap = max(abs(d_gap), abs(s_gap))
    max_reg_gap = max(g_gap, st_gap)
    if max_cls_gap >= 0.20 or max_reg_gap >= 1.0:
        level = "HIGH"
    elif max_cls_gap >= 0.10 or max_reg_gap >= 0.50:
        level = "MEDIUM"
    else:
        level = "LOW"
    return {
        "level": level,
        "direction_train_minus_val_bal": d_gap,
        "spike_train_minus_val_bal": s_gap,
        "gain_val_minus_train_rmse": g_gap,
        "stop_val_minus_train_rmse": st_gap,
    }


def _candidate_objective(metrics: Dict[str, Any], overfit: Dict[str, Any]) -> float:
    signal_rate = float(metrics.get("signal_rate", 0.0))
    target_rate = 0.08
    presence = max(0.0, 1.0 - (abs(signal_rate - target_rate) / target_rate))
    if signal_rate < 0.005:
        presence = 0.0
    capture = float(metrics.get("big_move_capture_spike_recall", 0.0))
    score = (
        0.40 * float(metrics.get("class_score", 0.0))
        + 0.25 * float(metrics.get("spike_recall", 0.0))
        + 0.15 * float(metrics.get("direction_recall", 0.0))
        + 0.15 * capture
        + 0.05 * presence
    )
    penalty = 0.0
    penalty += max(0.0, abs(float(overfit.get("direction_train_minus_val_bal", 0.0))) - 0.08) * 0.9
    penalty += max(0.0, abs(float(overfit.get("spike_train_minus_val_bal", 0.0))) - 0.08) * 0.9
    penalty += max(0.0, float(overfit.get("gain_val_minus_train_rmse", 0.0)) - 0.30) * 0.10
    penalty += max(0.0, float(overfit.get("stop_val_minus_train_rmse", 0.0)) - 0.30) * 0.10
    if bool(metrics.get("no_signal_flag", False)):
        penalty += 0.25
    return float(score - penalty)


def _delta_metrics(new: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, float]:
    keys = [
        "class_score",
        "direction_balanced_accuracy",
        "direction_recall",
        "spike_balanced_accuracy",
        "spike_recall",
        "signal_rate",
        "big_move_capture_spike_recall",
        "gain_rmse",
        "stop_rmse",
        "combined_rmse",
    ]
    return {k: float(new.get(k, 0.0) - base.get(k, 0.0)) for k in keys}


def _rmse_improve_pct(new_rmse: float, old_rmse: float) -> float:
    if abs(float(old_rmse)) <= 1e-9:
        return 0.0
    return float((float(old_rmse) - float(new_rmse)) / float(old_rmse) * 100.0)


def _load_shadow_manifest() -> Dict[str, Any]:
    if not SHADOW_MANIFEST_PATH.exists():
        return {}
    return json.loads(SHADOW_MANIFEST_PATH.read_text(encoding="utf-8"))


def _load_feature_cols_from_any(path_str: str, fallback: List[str]) -> List[str]:
    if not path_str:
        return list(fallback)
    p = Path(path_str)
    candidates = [p, ROOT / p]
    for c in candidates:
        if c.exists():
            try:
                vals = [str(x) for x in list(joblib.load(c) or []) if str(x).strip()]
                if vals:
                    return vals
            except Exception:
                continue
    return list(fallback)


def _eval_shadow_segment(
    seg_key: str,
    test_df: pl.DataFrame,
    fallback_feature_cols: List[str],
    shadow_manifest: Dict[str, Any],
) -> Dict[str, Any]:
    segs = (shadow_manifest.get("segments", {}) or {})
    seg_cfg = (segs.get(seg_key) or {}) if isinstance(segs, dict) else {}
    if not seg_cfg:
        return {"available": False}

    heads = dict(seg_cfg.get("heads") or {})
    if not heads:
        return {"available": False}

    feature_cols_by_head: Dict[str, List[str]] = {}
    head_map = dict(seg_cfg.get("head_feature_columns") or {})
    shared_fc = str(seg_cfg.get("feature_columns") or "")
    for head in ("direction", "spike", "gain", "stop"):
        p = str(head_map.get(head) or "").strip()
        if p:
            feature_cols_by_head[head] = _load_feature_cols_from_any(p, fallback_feature_cols)
        else:
            feature_cols_by_head[head] = _load_feature_cols_from_any(shared_fc, fallback_feature_cols)

    dir_thr = float((seg_cfg.get("segment_thresholds", {}) or {}).get("direction", seg_cfg.get("threshold", 0.5)))
    spk_thr = float((seg_cfg.get("segment_thresholds", {}) or {}).get("spike", 0.5))

    def _load_clf(path_s: str) -> xgb.XGBClassifier:
        m = xgb.XGBClassifier()
        m.load_model(str(ROOT / path_s))
        return m

    def _load_reg(path_s: str) -> xgb.XGBRegressor:
        m = xgb.XGBRegressor()
        m.load_model(str(ROOT / path_s))
        return m

    dir_model = _load_clf(str(heads.get("direction")))
    spk_model = _load_clf(str(heads.get("spike")))
    gain_model = _load_reg(str(heads.get("gain")))
    stop_model = _load_reg(str(heads.get("stop")))

    cols = list(
        dict.fromkeys(
            feature_cols_by_head["direction"]
            + feature_cols_by_head["spike"]
            + feature_cols_by_head["gain"]
            + feature_cols_by_head["stop"]
        )
    )
    metrics = _evaluate_models(
        test_df=test_df,
        feature_cols=feature_cols_by_head,
        direction_model=dir_model,
        direction_thr=dir_thr,
        spike_model=spk_model,
        spike_thr=spk_thr,
        gain_model=gain_model,
        stop_model=stop_model,
    )
    return {
        "available": True,
        "thresholds": {"direction": float(dir_thr), "spike": float(spk_thr)},
        "feature_count_eval_union": int(len(cols)),
        "metrics": metrics,
    }


def _segment_dataset(seg_key: str, holdout_days: int) -> Dict[str, Any]:
    seg_dir = ULTRA_DIR / seg_key.lower()
    seg_meta = load_segment_meta(seg_dir)
    src = segment_source(seg_key, seg_meta)
    table = intraday_research_table() if src.startswith("INTRA") else DB_TABLE_NAME
    symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
    if not symbols:
        raise RuntimeError(f"{seg_key}: no symbols in meta")

    old_feature_cols = _load_feature_cols(seg_dir)
    challenger_feature_cols = _challenger_feature_cols(old_feature_cols)

    df_raw = load_raw_rows(table, symbols)
    df_raw = apply_intraday_quality_filter(df_raw, seg_key)
    if df_raw.is_empty():
        raise RuntimeError(f"{seg_key}: raw frame empty")

    intraday = bool(src.startswith("INTRA"))
    df_raw = _augment_gap_features(df_raw)
    df_raw = _augment_calculus_features(df_raw, intraday_mode=intraday)
    df_raw = _augment_signal_capture_features(df_raw, intraday_mode=intraday)
    df_raw = _augment_timing_hint_features(df_raw, intraday_mode=intraday)
    df_raw = _augment_relation_features(df_raw, intraday_mode=intraday)

    de = DataEngine()
    df_feat = de.engineer_all_features(df_raw)
    if df_feat.is_empty():
        raise RuntimeError(f"{seg_key}: engineered frame empty")

    time_col = "ts" if ("ts" in df_feat.columns and bool(df_feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    base_features = _append_unique(
        list(de.get_feature_columns()), GAP_BASE_FEATURES + CALCULUS_BASE_FEATURES + SIGNAL_CAPTURE_BASES + TIMING_BASE_FEATURES + RELATION_BASE_FEATURES
    )
    spike_min_return_pct = resolve_spike_min_return_pct(
        seg_key,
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
        raise RuntimeError(f"{seg_key}: pair frame empty")

    df_pair = ensure_feature_cols(df_pair, challenger_feature_cols)
    if time_col == "ts":
        df_pair = df_pair.with_columns(pl.col("ts").cast(pl.Datetime, strict=False).dt.date().alias("_session_date"))
    else:
        df_pair = df_pair.with_columns(pl.col("date").cast(pl.Date, strict=False).alias("_session_date"))
    df_pair = df_pair.sort(time_col)

    unique_dates = sorted(set(df_pair["_session_date"].to_list()))
    if len(unique_dates) < max(holdout_days + 2, 8):
        raise RuntimeError(f"{seg_key}: insufficient unique dates for split. found={len(unique_dates)}")

    holdout_dates = unique_dates[-holdout_days:]
    holdout_start = holdout_dates[0]
    train_pool = df_pair.filter(pl.col("_session_date") < pl.lit(holdout_start)).sort(time_col)
    test_df = df_pair.filter(pl.col("_session_date").is_in(holdout_dates)).sort(time_col)
    if train_pool.is_empty() or test_df.is_empty():
        raise RuntimeError(f"{seg_key}: train/test split invalid")

    n = len(train_pool)
    i = int(n * 0.80)
    train_df = train_pool.slice(0, max(1, i))
    val_df = train_pool.slice(max(1, i), max(1, n - max(1, i)))
    if train_df.is_empty() or val_df.is_empty():
        raise RuntimeError(f"{seg_key}: train/val split invalid")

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

    return {
        "seg_dir": seg_dir,
        "seg_meta": seg_meta,
        "source": src,
        "time_col": time_col,
        "symbols": symbols,
        "old_feature_cols": old_feature_cols,
        "challenger_feature_cols": challenger_feature_cols,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "holdout_dates": [str(x) for x in holdout_dates],
        "baseline_thresholds": {"direction": baseline_direction_thr, "spike": baseline_spike_thr},
        "rows": {
            "raw": int(len(df_raw)),
            "pair_total": int(len(df_pair)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
    }


def _candidate_grid(seg_key: str, base_params: Dict[str, Any]) -> List[CandidateCfg]:
    p = copy.deepcopy(base_params or {})
    p.pop("early_stopping_rounds", None)

    base_depth = int(p.get("max_depth", 4))
    base_child = float(p.get("min_child_weight", 8.0))
    base_lambda = float(p.get("reg_lambda", 1.0))
    base_alpha = float(p.get("reg_alpha", 0.0))
    base_gamma = float(p.get("gamma", 0.0))
    base_sub = float(p.get("subsample", 0.9))
    base_col = float(p.get("colsample_bytree", 0.8))
    base_estimators = int(p.get("n_estimators", 1200))

    idx = seg_key == "INTRADAY_INDEX_15M"
    cands: List[CandidateCfg] = []

    c1 = copy.deepcopy(p)
    c1.update(
        {
            "learning_rate": 0.02,
            "n_estimators": max(base_estimators, 1200),
            "max_depth": min(4, max(2, base_depth)),
            "min_child_weight": max(12.0, base_child + 4.0),
            "reg_lambda": base_lambda + 1.5,
            "reg_alpha": base_alpha + 0.2,
            "gamma": base_gamma + 0.08,
            "subsample": min(0.95, max(0.75, base_sub)),
            "colsample_bytree": min(0.92, max(0.70, base_col)),
        }
    )
    if idx:
        c1["max_depth"] = 4
        c1["min_child_weight"] = max(18.0, c1["min_child_weight"])
    cands.append(CandidateCfg(name="adaptive_noise_midlr", params=c1, weighted=False, noise_prune=True, prune_threshold=0.015))

    c2 = copy.deepcopy(p)
    c2.update(
        {
            "learning_rate": 0.01,
            "n_estimators": 1800,
            "max_depth": 4 if idx else 3,
            "min_child_weight": 20.0 if idx else 16.0,
            "reg_lambda": 5.0 if idx else 4.0,
            "reg_alpha": 0.8,
            "gamma": 0.20,
            "subsample": 0.92,
            "colsample_bytree": 0.82,
        }
    )
    cands.append(CandidateCfg(name="capture_weighted_lowlr", params=c2, weighted=True, noise_prune=True, prune_threshold=0.015))

    c3 = copy.deepcopy(p)
    c3.update(
        {
            "learning_rate": 0.005,
            "n_estimators": 2500,
            "max_depth": 3 if idx else 2,
            "min_child_weight": 26.0 if idx else 20.0,
            "reg_lambda": 6.0 if idx else 4.5,
            "reg_alpha": 1.2,
            "gamma": 0.30,
            "subsample": 0.90,
            "colsample_bytree": 0.75,
        }
    )
    cands.append(CandidateCfg(name="ultrastable_nonoise", params=c3, weighted=True, noise_prune=True, prune_threshold=0.02))

    c4 = copy.deepcopy(p)
    c4.update(
        {
            "learning_rate": 0.015,
            "n_estimators": 1400,
            "max_depth": 5 if idx else 4,
            "min_child_weight": 12.0 if idx else 10.0,
            "reg_lambda": 3.0,
            "reg_alpha": 0.3,
            "gamma": 0.10,
            "subsample": 0.95,
            "colsample_bytree": 0.86,
        }
    )
    cands.append(CandidateCfg(name="signal_presence_balanced", params=c4, weighted=True, noise_prune=False, prune_threshold=0.0))
    return cands


def run_tuner(holdout_days: int = 2) -> Dict[str, Any]:
    shadow_manifest = _load_shadow_manifest()
    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "evaluation_only_no_deploy",
        "goal": "reduce_no_signal_and_preserve_big_signal_capture",
        "holdout_days": int(holdout_days),
        "segments": {},
        "final_verdict_table": [],
    }

    for seg_key in SEGMENTS:
        ds = _segment_dataset(seg_key=seg_key, holdout_days=holdout_days)
        base_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {}) or {})
        if not base_params:
            raise RuntimeError(f"{seg_key}: missing base params")

        # Baseline ultra metrics
        base_dir = xgb.XGBClassifier()
        base_dir.load_model(str(ds["seg_dir"] / "direction_model.json"))
        base_spk = xgb.XGBClassifier()
        base_spk.load_model(str(ds["seg_dir"] / "spike_model.json"))
        base_gain = xgb.XGBRegressor()
        base_gain.load_model(str(ds["seg_dir"] / "gain_model.json"))
        base_stop = xgb.XGBRegressor()
        base_stop.load_model(str(ds["seg_dir"] / "stop_model.json"))
        baseline = _evaluate_models(
            test_df=ds["test_df"],
            feature_cols=ds["old_feature_cols"],
            direction_model=base_dir,
            direction_thr=float(ds["baseline_thresholds"]["direction"]),
            spike_model=base_spk,
            spike_thr=float(ds["baseline_thresholds"]["spike"]),
            gain_model=base_gain,
            stop_model=base_stop,
        )

        # Shadow metrics (manifest-driven)
        shadow_eval = _eval_shadow_segment(
            seg_key=seg_key,
            test_df=ds["test_df"],
            fallback_feature_cols=ds["old_feature_cols"],
            shadow_manifest=shadow_manifest,
        )
        shadow_metrics = (shadow_eval.get("metrics") or baseline) if bool(shadow_eval.get("available", False)) else baseline

        candidates_out: List[Dict[str, Any]] = []
        best_name = ""
        best_obj = -1e9
        best_payload: Dict[str, Any] = {}

        for cand in _candidate_grid(seg_key, base_params):
            feature_cols = list(ds["challenger_feature_cols"])
            prune_info: Dict[str, Any] = {"enabled": bool(cand.noise_prune), "threshold": float(cand.prune_threshold)}
            if cand.noise_prune:
                feature_cols, pinfo = _probe_prune_features(
                    params=cand.params,
                    feature_cols=feature_cols,
                    train_df=ds["train_df"],
                    val_df=ds["val_df"],
                    threshold=float(cand.prune_threshold),
                )
                prune_info.update(pinfo)

            w_dir = _make_sample_weight(ds["train_df"], "y_direction") if cand.weighted else None
            w_spk = _make_sample_weight(ds["train_df"], "y_spike") if cand.weighted else None
            w_gain = _make_sample_weight(ds["train_df"], "y_gain") if cand.weighted else None
            w_stop = _make_sample_weight(ds["train_df"], "y_stop") if cand.weighted else None

            dir_model, dir_thr, dir_train = _train_binary_head(
                params=cand.params,
                feature_cols=feature_cols,
                train_df=ds["train_df"],
                val_df=ds["val_df"],
                test_df=ds["test_df"],
                y_col="y_direction",
                sample_weight=w_dir,
            )
            spk_model, spk_thr, spk_train = _train_binary_head(
                params=cand.params,
                feature_cols=feature_cols,
                train_df=ds["train_df"],
                val_df=ds["val_df"],
                test_df=ds["test_df"],
                y_col="y_spike",
                sample_weight=w_spk,
            )
            gain_model, gain_train = _train_reg_head(
                params=cand.params,
                feature_cols=feature_cols,
                train_df=ds["train_df"],
                val_df=ds["val_df"],
                test_df=ds["test_df"],
                y_col="y_gain",
                sample_weight=w_gain,
            )
            stop_model, stop_train = _train_reg_head(
                params=cand.params,
                feature_cols=feature_cols,
                train_df=ds["train_df"],
                val_df=ds["val_df"],
                test_df=ds["test_df"],
                y_col="y_stop",
                sample_weight=w_stop,
            )

            metrics = _evaluate_models(
                test_df=ds["test_df"],
                feature_cols=feature_cols,
                direction_model=dir_model,
                direction_thr=float(dir_thr),
                spike_model=spk_model,
                spike_thr=float(spk_thr),
                gain_model=gain_model,
                stop_model=stop_model,
            )
            overfit = _overfit_risk(dir_train, spk_train, gain_train, stop_train)
            obj = _candidate_objective(metrics, overfit)

            delta_base = _delta_metrics(metrics, baseline)
            delta_shadow = _delta_metrics(metrics, shadow_metrics)
            rmse_improve_base = {
                "gain": _rmse_improve_pct(metrics["gain_rmse"], baseline["gain_rmse"]),
                "stop": _rmse_improve_pct(metrics["stop_rmse"], baseline["stop_rmse"]),
                "combined": _rmse_improve_pct(metrics["combined_rmse"], baseline["combined_rmse"]),
            }
            rmse_improve_shadow = {
                "gain": _rmse_improve_pct(metrics["gain_rmse"], shadow_metrics["gain_rmse"]),
                "stop": _rmse_improve_pct(metrics["stop_rmse"], shadow_metrics["stop_rmse"]),
                "combined": _rmse_improve_pct(metrics["combined_rmse"], shadow_metrics["combined_rmse"]),
            }

            cand_payload = {
                "name": cand.name,
                "params": copy.deepcopy(cand.params),
                "weighted": bool(cand.weighted),
                "feature_count": int(len(feature_cols)),
                "prune_info": prune_info,
                "thresholds": {"direction": float(dir_thr), "spike": float(spk_thr)},
                "metrics": metrics,
                "overfitting_risk": overfit,
                "objective_score": float(obj),
                "delta_vs_baseline": delta_base,
                "delta_vs_shadow": delta_shadow,
                "rmse_improvement_vs_baseline_pct": rmse_improve_base,
                "rmse_improvement_vs_shadow_pct": rmse_improve_shadow,
                "training": {
                    "direction": dir_train,
                    "spike": spk_train,
                    "gain": gain_train,
                    "stop": stop_train,
                },
            }
            candidates_out.append(cand_payload)
            if obj > best_obj:
                best_obj = float(obj)
                best_name = cand.name
                best_payload = cand_payload

        report["segments"][seg_key] = {
            "source": ds["source"],
            "symbols": ds["symbols"],
            "holdout_dates": ds["holdout_dates"],
            "rows": ds["rows"],
            "feature_count_old": int(len(ds["old_feature_cols"])),
            "feature_count_challenger": int(len(ds["challenger_feature_cols"])),
            "baseline_thresholds": ds["baseline_thresholds"],
            "baseline_ultra": baseline,
            "shadow_eval": shadow_eval,
            "candidates": candidates_out,
            "best_candidate_name": best_name,
            "best_candidate": best_payload,
        }

        best_metrics = best_payload.get("metrics", {})
        final_row = {
            "segment": seg_key,
            "best_candidate": best_name,
            "class_score_delta_vs_ultra": float(best_payload.get("delta_vs_baseline", {}).get("class_score", 0.0)),
            "class_score_delta_vs_shadow": float(best_payload.get("delta_vs_shadow", {}).get("class_score", 0.0)),
            "direction_bal_delta_vs_ultra": float(best_payload.get("delta_vs_baseline", {}).get("direction_balanced_accuracy", 0.0)),
            "direction_recall_delta_vs_ultra": float(best_payload.get("delta_vs_baseline", {}).get("direction_recall", 0.0)),
            "spike_bal_delta_vs_ultra": float(best_payload.get("delta_vs_baseline", {}).get("spike_balanced_accuracy", 0.0)),
            "spike_recall_delta_vs_ultra": float(best_payload.get("delta_vs_baseline", {}).get("spike_recall", 0.0)),
            "signal_rate_delta_vs_ultra": float(best_payload.get("delta_vs_baseline", {}).get("signal_rate", 0.0)),
            "big_move_capture_delta_vs_ultra": float(best_payload.get("delta_vs_baseline", {}).get("big_move_capture_spike_recall", 0.0)),
            "gain_rmse_improve_vs_ultra_pct": float(best_payload.get("rmse_improvement_vs_baseline_pct", {}).get("gain", 0.0)),
            "stop_rmse_improve_vs_ultra_pct": float(best_payload.get("rmse_improvement_vs_baseline_pct", {}).get("stop", 0.0)),
            "combined_rmse_improve_vs_ultra_pct": float(best_payload.get("rmse_improvement_vs_baseline_pct", {}).get("combined", 0.0)),
            "overfit_risk": str((best_payload.get("overfitting_risk", {}) or {}).get("level", "UNKNOWN")),
            "no_signal_flag": bool(best_metrics.get("no_signal_flag", False)),
        }
        report["final_verdict_table"].append(final_row)

    return report


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_ts()
    out_json = LOGS_DIR / f"sandbox_ultra_hybrid_signal_capture_tuner_{stamp}.json"
    out_md = LOGS_DIR / f"sandbox_ultra_hybrid_signal_capture_tuner_{stamp}.md"
    out_latest = LOGS_DIR / "sandbox_ultra_hybrid_signal_capture_tuner_latest.json"
    out_latest_md = LOGS_DIR / "sandbox_ultra_hybrid_signal_capture_tuner_latest.md"

    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    out_latest.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    lines: List[str] = [
        "# Ultra Hybrid Signal-Capture Tuner",
        "",
        f"- generated_at: {report.get('generated_at')}",
        f"- holdout_days: {report.get('holdout_days')}",
        f"- goal: {report.get('goal')}",
        "",
        "## Final Verdict Table",
        "",
        "| Segment | Best Candidate | Class Δ vs Ultra | Class Δ vs Shadow | DirBal Δ | SpikeRecall Δ | SignalRate Δ | BigMoveCapture Δ | Gain RMSE Improve % | Stop RMSE Improve % | Combined RMSE Improve % | Overfit | NoSignal |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in report.get("final_verdict_table", []):
        lines.append(
            "| {segment} | {best_candidate} | {class_score_delta_vs_ultra:+.4f} | {class_score_delta_vs_shadow:+.4f} | {direction_bal_delta_vs_ultra:+.4f} | {spike_recall_delta_vs_ultra:+.4f} | {signal_rate_delta_vs_ultra:+.4f} | {big_move_capture_delta_vs_ultra:+.4f} | {gain_rmse_improve_vs_ultra_pct:+.2f}% | {stop_rmse_improve_vs_ultra_pct:+.2f}% | {combined_rmse_improve_vs_ultra_pct:+.2f}% | {overfit_risk} | {no_signal_flag} |".format(
                **row
            )
        )
    lines.append("")

    for seg_key, seg in (report.get("segments", {}) or {}).items():
        best = seg.get("best_candidate", {}) or {}
        lines.extend(
            [
                f"## {seg_key}",
                f"- holdout_dates: {', '.join(seg.get('holdout_dates', []))}",
                f"- symbols: {', '.join(seg.get('symbols', []))}",
                f"- best_candidate: {seg.get('best_candidate_name')}",
                f"- feature_count_old: {seg.get('feature_count_old')}",
                f"- feature_count_challenger: {seg.get('feature_count_challenger')}",
                f"- best_objective_score: {float(best.get('objective_score', 0.0)):+.4f}",
                f"- best_signal_rate: {float((best.get('metrics', {}) or {}).get('signal_rate', 0.0)):.4f}",
                f"- best_big_move_capture_spike_recall: {float((best.get('metrics', {}) or {}).get('big_move_capture_spike_recall', 0.0)):.4f}",
                "",
            ]
        )

    out_md.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    out_latest_md.write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")
    return out_json, out_md


def main() -> None:
    report = run_tuner(holdout_days=2)
    out_json, out_md = write_report(report)
    print(f"SIGNAL_CAPTURE_TUNER_JSON={out_json}")
    print(f"SIGNAL_CAPTURE_TUNER_MD={out_md}")


if __name__ == "__main__":
    main()
