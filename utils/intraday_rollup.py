"""
utils/intraday_rollup.py
========================
Shared 15m -> daily roll-up utilities used by trainer and predictor.
"""

from __future__ import annotations

from typing import List

import polars as pl

_PARTITION_COLS: List[str] = ["symbol", "strike", "option_type", "expiry_date"]
_DAY_COLS: List[str] = ["date"] + _PARTITION_COLS


def _sign_expr(expr: pl.Expr) -> pl.Expr:
    return (
        pl.when(expr > 0)
        .then(pl.lit(1))
        .when(expr < 0)
        .then(pl.lit(-1))
        .otherwise(pl.lit(0))
    )


def rollup_intraday_to_daily(df: pl.DataFrame, late_window_bars: int = 4) -> pl.DataFrame:
    """
    Collapse intraday bars into one row per (date, symbol, strike, option_type, expiry_date).

    Added roll-up features:
      - late_day_momentum_4
      - intraday_volatility_15m
      - close_vwap_gap_15m
      - trend_alignment_15m_daily
    """
    if df is None or df.is_empty():
        return pl.DataFrame() if df is None else df

    required = {
        "date",
        "symbol",
        "strike",
        "option_type",
        "expiry_date",
        "open",
        "high",
        "low",
        "close",
        "vol",
        "oi",
    }
    if any(c not in df.columns for c in required):
        return df

    out = df.with_columns(
        [
            pl.col("date").cast(pl.Date, strict=False),
            pl.col("symbol").cast(pl.Utf8, strict=False).str.strip_chars().str.to_uppercase(),
            pl.col("strike").cast(pl.Float64, strict=False),
            pl.col("option_type").cast(pl.Utf8, strict=False).str.strip_chars().str.to_uppercase(),
            pl.col("expiry_date").cast(pl.Date, strict=False),
            pl.col("open").cast(pl.Float64, strict=False),
            pl.col("high").cast(pl.Float64, strict=False),
            pl.col("low").cast(pl.Float64, strict=False),
            pl.col("close").cast(pl.Float64, strict=False),
            pl.col("vol").cast(pl.Float64, strict=False),
            pl.col("oi").cast(pl.Float64, strict=False),
        ]
    )
    if "underlying_price" in out.columns:
        out = out.with_columns(pl.col("underlying_price").cast(pl.Float64, strict=False))
    if "ts" in out.columns:
        out = out.with_columns(pl.col("ts").cast(pl.Datetime, strict=False))

    sort_cols = _DAY_COLS.copy()
    if "ts" in out.columns:
        sort_cols.append("ts")
    out = out.sort(sort_cols)

    late_window = max(2, int(late_window_bars))
    out = out.with_columns(
        [
            pl.when(pl.col("close").shift(1).over(_DAY_COLS).abs() > 1e-8)
            .then((pl.col("close") / pl.col("close").shift(1).over(_DAY_COLS)) - 1.0)
            .otherwise(pl.lit(0.0))
            .alias("_ret_15m"),
            (pl.col("close") * pl.col("vol")).alias("_pv"),
        ]
    )

    agg_exprs: List[pl.Expr] = [
        pl.col("open").first().alias("open"),
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").last().alias("close"),
        pl.col("vol").sum().alias("vol"),
        pl.col("oi").last().alias("oi"),
        pl.len().alias("bars_15m"),
        pl.col("close").tail(late_window).first().alias("_late_window_open"),
        pl.col("_ret_15m").std().alias("_intraday_ret_std"),
        pl.col("_pv").sum().alias("_pv_sum"),
    ]
    if "underlying_price" in out.columns:
        agg_exprs.append(pl.col("underlying_price").last().alias("underlying_price"))
    else:
        agg_exprs.append(pl.col("strike").last().alias("underlying_price"))

    if "source" in out.columns:
        agg_exprs.append(pl.col("source").last().alias("source"))
    else:
        agg_exprs.append(pl.lit("intraday_rollup").alias("source"))

    rolled = out.group_by(_DAY_COLS, maintain_order=True).agg(agg_exprs)
    rolled = rolled.with_columns(
        [
            pl.when(pl.col("vol").abs() > 1e-8)
            .then(pl.col("_pv_sum") / pl.col("vol"))
            .otherwise(pl.col("close"))
            .alias("_vwap_15m"),
        ]
    )
    rolled = rolled.with_columns(
        [
            pl.when(pl.col("_late_window_open").abs() > 1e-8)
            .then(((pl.col("close") / pl.col("_late_window_open")) - 1.0) * 100.0)
            .otherwise(pl.lit(0.0))
            .alias("late_day_momentum_4"),
            pl.col("_intraday_ret_std").fill_null(0.0).fill_nan(0.0).alias("intraday_volatility_15m"),
            pl.when(pl.col("_vwap_15m").abs() > 1e-8)
            .then(((pl.col("close") - pl.col("_vwap_15m")) / pl.col("_vwap_15m")) * 100.0)
            .otherwise(pl.lit(0.0))
            .alias("close_vwap_gap_15m"),
        ]
    )

    rolled = rolled.sort(_PARTITION_COLS + ["date"])
    rolled = rolled.with_columns(
        [
            (pl.col("close") - pl.col("open")).alias("_intraday_delta"),
            (pl.col("close") - pl.col("close").shift(1).over(_PARTITION_COLS)).alias("_daily_delta"),
        ]
    )
    rolled = rolled.with_columns(
        [
            _sign_expr(pl.col("_intraday_delta")).alias("_intraday_sign"),
            _sign_expr(pl.col("_daily_delta")).alias("_daily_sign"),
        ]
    )
    rolled = rolled.with_columns(
        [
            pl.when(
                (pl.col("_intraday_sign") != 0)
                & (pl.col("_daily_sign") != 0)
                & (pl.col("_intraday_sign") == pl.col("_daily_sign"))
            )
            .then(pl.lit(1.0))
            .otherwise(pl.lit(0.0))
            .alias("trend_alignment_15m_daily"),
        ]
    )

    rolled = rolled.with_columns(
        [
            pl.col("late_day_momentum_4").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("intraday_volatility_15m").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("close_vwap_gap_15m").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("trend_alignment_15m_daily").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
        ]
    )

    drop_cols = [
        c
        for c in (
            "_pv_sum",
            "_late_window_open",
            "_intraday_ret_std",
            "_vwap_15m",
            "_intraday_delta",
            "_daily_delta",
            "_intraday_sign",
            "_daily_sign",
        )
        if c in rolled.columns
    ]
    if drop_cols:
        rolled = rolled.drop(drop_cols)

    return rolled.sort(["date", "symbol", "expiry_date", "strike", "option_type"])

