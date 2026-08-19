#!/usr/bin/env python3
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit

import sandbox_futures_ma_regime_research as futreg


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOGS_DIR = ROOT / "logs"

STOCK_SYMBOLS = (
    "RELIANCE",
    "HDFCBANK",
    "BHARTIARTL",
    "ICICIBANK",
    "BAJFINANCE",
    "SBIN",
    "AXISBANK",
    "KOTAKBANK",
)

LABEL_TO_ID = {"CE": 0, "PE": 1}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

PAPER_CONTEXT = {
    "title": "Stocks and models: A comparative benchmark of machine learning and deep learning approaches for stock market prediction",
    "doi": "10.1016/j.procs.2025.09.095",
    "url": "https://www.sciencedirect.com/science/article/pii/S1877050925027632",
    "journal": "Procedia Computer Science, Volume 269, 2025, Pages 1532-1545",
    "local_takeaways": [
        "benchmark multiple feature packs instead of assuming more context will help",
        "keep a strong tree-based baseline because speed and inference cost matter for intraday work",
        "adapt OHLCV-style trend indicators to intraday underlying context rather than copying daily settings blindly",
    ],
}

OPTION_FEATURES = [
    "ce_ret_1m",
    "ce_ret_3m",
    "ce_ret_5m",
    "ce_range_3m_pct",
    "ce_vol_ratio_5",
    "ce_oi_chg_5",
    "ce_mny_pct",
    "ce_dte",
    "pe_ret_1m",
    "pe_ret_3m",
    "pe_ret_5m",
    "pe_range_3m_pct",
    "pe_vol_ratio_5",
    "pe_oi_chg_5",
    "pe_mny_pct",
    "pe_dte",
    "ce_pe_px_ratio",
    "ce_pe_vol_ratio",
    "ce_pe_oi_ratio",
    "ce_minus_pe_ret_1m",
    "ce_minus_pe_ret_3m",
    "ce_minus_pe_ret_5m",
]

UNDERLYING_FEATURES = [
    "ul_ret_1",
    "ul_ret_3",
    "ul_ret_6",
    "ul_ret_12",
    "ul_range_pct",
    "ul_range_3_pct",
    "ul_range_6_pct",
    "ul_day_ret_pct",
    "ul_day_range_pct",
    "ul_gap_from_prev_close_pct",
    "ul_rv_5",
    "ul_rv_10",
    "dist_close_ema5_pct",
    "dist_close_ema13_pct",
    "dist_close_ema21_pct",
    "ema5_vs_ema13_pct",
    "ema13_vs_ema21_pct",
    "dist_close_sma5_pct",
    "dist_close_sma13_pct",
    "dist_close_sma21_pct",
    "sma5_vs_sma13_pct",
    "sma13_vs_sma21_pct",
    "ema13_slope_3_pct",
    "ema21_slope_3_pct",
    "rsi14",
    "macd",
    "macd_signal",
    "macd_hist",
    "minutes_from_open",
    "slot_sin",
    "slot_cos",
]


@dataclass(frozen=True)
class FoldResult:
    train_dates: Tuple[str, str]
    test_dates: Tuple[str, str]
    metrics: Dict[str, Any]


def _jsonify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, tuple):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if not np.isfinite(val):
            return None
        return val
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


def _model_factory() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=240,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=4,
        subsample=0.90,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=42,
        eval_metric="logloss",
        tree_method="hist",
    )


def load_stock_options_1m() -> pd.DataFrame:
    rank_expr = futreg._source_rank_expr("source")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    symbols_sql = ", ".join([f"'{s}'" for s in STOCK_SYMBOLS])
    q = f"""
    with ranked as (
      select
        cast(ts as timestamp) as ts,
        cast(date as date) as date,
        symbol,
        option_type,
        cast(strike as double) as strike,
        cast(expiry_date as date) as expiry_date,
        cast(open as double) as open,
        cast(high as double) as high,
        cast(low as double) as low,
        cast(close as double) as close,
        cast(vol as double) as vol,
        cast(oi as double) as oi,
        cast(underlying_price as double) as underlying_price,
        source,
        {rank_expr} as src_rank
      from intraday_options_data
      where symbol in ({symbols_sql})
        and option_type in ('CE', 'PE')
        and lower(source) like '%1m%'
        and strike is not null
        and expiry_date is not null
        and close is not null
        and close > 0
        and high is not null
        and low is not null
        and underlying_price is not null
        and underlying_price > 0
    ),
    dedup as (
      select *
      from (
        select *,
               row_number() over (
                 partition by ts, symbol, option_type, expiry_date, strike
                 order by src_rank asc, source asc
               ) as rn
        from ranked
      )
      where rn = 1
    )
    select *
    from dedup
    order by symbol, ts, option_type, expiry_date, strike
    """
    df = con.execute(q).fetchdf()
    con.close()
    if df.empty:
        raise RuntimeError("No usable 1m stock option rows found in intraday_options_data.")
    df["ts"] = pd.to_datetime(df["ts"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    hm = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    return df.loc[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 29)].copy().reset_index(drop=True)


def load_underlying_15m() -> pd.DataFrame:
    rank_expr = futreg._source_rank_expr("source")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    symbols_sql = ", ".join([f"'{s}'" for s in STOCK_SYMBOLS])
    q = f"""
    with per_source as (
      select
        cast(ts as timestamp) as ts,
        cast(date as date) as date,
        symbol,
        source,
        {rank_expr} as src_rank,
        median(cast(underlying_price as double)) as ul_px
      from intraday_options_data
      where symbol in ({symbols_sql})
        and option_type in ('CE', 'PE')
        and lower(source) like '%1m%'
        and underlying_price is not null
        and underlying_price > 0
      group by 1, 2, 3, 4, 5
    ),
    best as (
      select *
      from (
        select *,
               row_number() over (
                 partition by ts, symbol
                 order by src_rank asc, source asc
               ) as rn
        from per_source
      )
      where rn = 1
    ),
    bars as (
      select
        symbol,
        date_trunc('hour', ts) + cast(floor(date_part('minute', ts) / 15) as bigint) * interval 15 minute as bucket_ts,
        first(ul_px order by ts) as open,
        max(ul_px) as high,
        min(ul_px) as low,
        last(ul_px order by ts) as close
      from best
      group by 1, 2
    )
    select
      symbol,
      cast(bucket_ts as timestamp) as bucket_ts,
      cast(bucket_ts + interval 14 minute as timestamp) as event_ts,
      cast(cast(bucket_ts as timestamp) as date) as date,
      open,
      high,
      low,
      close
    from bars
    order by symbol, bucket_ts
    """
    df = con.execute(q).fetchdf()
    con.close()
    if df.empty:
        raise RuntimeError("No usable stock underlying 15m bars built from intraday_options_data.")
    df["bucket_ts"] = pd.to_datetime(df["bucket_ts"])
    df["event_ts"] = pd.to_datetime(df["event_ts"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    hm = df["event_ts"].dt.hour * 60 + df["event_ts"].dt.minute
    return df.loc[(hm >= 9 * 60 + 44) & (hm <= 14 * 60 + 44)].copy().reset_index(drop=True)


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    diff = close.diff()
    gain = diff.clip(lower=0.0)
    loss = (-diff).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / float(window), adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / float(window), adjust=False, min_periods=window).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def add_underlying_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().sort_values(["symbol", "bucket_ts"]).reset_index(drop=True)
    out["day_open"] = out.groupby(["symbol", "date"])["open"].transform("first")
    out["day_high_so_far"] = out.groupby(["symbol", "date"])["high"].cummax()
    out["day_low_so_far"] = out.groupby(["symbol", "date"])["low"].cummin()
    out["minutes_from_open"] = (
        (out["event_ts"].dt.hour * 60 + out["event_ts"].dt.minute) - (9 * 60 + 15)
    ).astype(float)
    out["slot_angle"] = 2.0 * np.pi * out["minutes_from_open"] / 360.0
    out["slot_sin"] = np.sin(out["slot_angle"])
    out["slot_cos"] = np.cos(out["slot_angle"])
    out["prev_day_close"] = out.groupby("symbol")["close"].shift(1)

    for _, idx in out.groupby("symbol").groups.items():
        part = out.loc[idx].copy()
        close = pd.to_numeric(part["close"], errors="coerce")
        high = pd.to_numeric(part["high"], errors="coerce")
        low = pd.to_numeric(part["low"], errors="coerce")

        out.loc[idx, "ul_ret_1"] = close.pct_change(1) * 100.0
        out.loc[idx, "ul_ret_3"] = close.pct_change(3) * 100.0
        out.loc[idx, "ul_ret_6"] = close.pct_change(6) * 100.0
        out.loc[idx, "ul_ret_12"] = close.pct_change(12) * 100.0
        out.loc[idx, "ul_range_pct"] = ((high - low) / close.replace(0, np.nan)) * 100.0
        out.loc[idx, "ul_range_3_pct"] = (
            (high.rolling(3, min_periods=1).max() - low.rolling(3, min_periods=1).min())
            / close.replace(0, np.nan)
        ) * 100.0
        out.loc[idx, "ul_range_6_pct"] = (
            (high.rolling(6, min_periods=1).max() - low.rolling(6, min_periods=1).min())
            / close.replace(0, np.nan)
        ) * 100.0
        out.loc[idx, "ul_rv_5"] = close.pct_change().rolling(5, min_periods=5).std() * 100.0
        out.loc[idx, "ul_rv_10"] = close.pct_change().rolling(10, min_periods=10).std() * 100.0

        ema5 = close.ewm(span=5, adjust=False, min_periods=5).mean()
        ema13 = close.ewm(span=13, adjust=False, min_periods=13).mean()
        ema21 = close.ewm(span=21, adjust=False, min_periods=21).mean()
        sma5 = close.rolling(5, min_periods=5).mean()
        sma13 = close.rolling(13, min_periods=13).mean()
        sma21 = close.rolling(21, min_periods=21).mean()

        macd_fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
        macd_slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
        macd = macd_fast - macd_slow
        macd_signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
        macd_hist = macd - macd_signal

        out.loc[idx, "dist_close_ema5_pct"] = ((close / ema5) - 1.0) * 100.0
        out.loc[idx, "dist_close_ema13_pct"] = ((close / ema13) - 1.0) * 100.0
        out.loc[idx, "dist_close_ema21_pct"] = ((close / ema21) - 1.0) * 100.0
        out.loc[idx, "ema5_vs_ema13_pct"] = ((ema5 / ema13) - 1.0) * 100.0
        out.loc[idx, "ema13_vs_ema21_pct"] = ((ema13 / ema21) - 1.0) * 100.0
        out.loc[idx, "dist_close_sma5_pct"] = ((close / sma5) - 1.0) * 100.0
        out.loc[idx, "dist_close_sma13_pct"] = ((close / sma13) - 1.0) * 100.0
        out.loc[idx, "dist_close_sma21_pct"] = ((close / sma21) - 1.0) * 100.0
        out.loc[idx, "sma5_vs_sma13_pct"] = ((sma5 / sma13) - 1.0) * 100.0
        out.loc[idx, "sma13_vs_sma21_pct"] = ((sma13 / sma21) - 1.0) * 100.0
        out.loc[idx, "ema13_slope_3_pct"] = ((ema13 / ema13.shift(3)) - 1.0) * 100.0
        out.loc[idx, "ema21_slope_3_pct"] = ((ema21 / ema21.shift(3)) - 1.0) * 100.0
        out.loc[idx, "rsi14"] = _rsi(close, window=14)
        out.loc[idx, "macd"] = macd
        out.loc[idx, "macd_signal"] = macd_signal
        out.loc[idx, "macd_hist"] = macd_hist

    out["ul_day_ret_pct"] = ((pd.to_numeric(out["close"], errors="coerce") / pd.to_numeric(out["day_open"], errors="coerce")) - 1.0) * 100.0
    out["ul_day_range_pct"] = (
        (pd.to_numeric(out["day_high_so_far"], errors="coerce") - pd.to_numeric(out["day_low_so_far"], errors="coerce"))
        / pd.to_numeric(out["day_open"], errors="coerce").replace(0, np.nan)
    ) * 100.0
    out["ul_gap_from_prev_close_pct"] = (
        (pd.to_numeric(out["day_open"], errors="coerce") / pd.to_numeric(out["prev_day_close"], errors="coerce")) - 1.0
    ) * 100.0
    out[UNDERLYING_FEATURES] = out[UNDERLYING_FEATURES].replace([np.inf, -np.inf], np.nan)
    return out


def _path_feature_block(path: pd.DataFrame, row_ts: pd.Timestamp, ul_px: float, strike: float, event_day: date) -> Dict[str, Any]:
    p = path.loc[path["ts"] <= row_ts].sort_values("ts").copy()
    if p.empty:
        return {
            "ret_1m": np.nan,
            "ret_3m": np.nan,
            "ret_5m": np.nan,
            "range_3m_pct": np.nan,
            "vol_ratio_5": np.nan,
            "oi_chg_5": np.nan,
            "mny_pct": np.nan,
            "dte": np.nan,
        }
    close = pd.to_numeric(p["close"], errors="coerce")
    high = pd.to_numeric(p["high"], errors="coerce")
    low = pd.to_numeric(p["low"], errors="coerce")
    vol = pd.to_numeric(p["vol"], errors="coerce").fillna(0.0)
    oi = pd.to_numeric(p["oi"], errors="coerce").ffill().fillna(0.0)

    cur_close = float(close.iloc[-1]) if len(close) else np.nan
    ret_1 = float(close.pct_change(1).iloc[-1] * 100.0) if len(close) >= 2 else np.nan
    ret_3 = float(close.pct_change(3).iloc[-1] * 100.0) if len(close) >= 4 else np.nan
    ret_5 = float(close.pct_change(5).iloc[-1] * 100.0) if len(close) >= 6 else np.nan
    range_3 = np.nan
    if len(close) >= 3 and np.isfinite(cur_close) and abs(cur_close) > 1e-9:
        range_3 = float(((high.iloc[-3:].max() - low.iloc[-3:].min()) / cur_close) * 100.0)
    vol_ratio_5 = np.nan
    if len(vol) >= 6:
        vol_ratio_5 = float(vol.iloc[-1] / (vol.iloc[-6:-1].mean() + 1e-9))
    oi_chg_5 = float(oi.pct_change(5).iloc[-1] * 100.0) if len(oi) >= 6 else np.nan
    mny_pct = float(((float(strike) - float(ul_px)) / (abs(float(ul_px)) + 1e-9)) * 100.0) if np.isfinite(ul_px) else np.nan
    dte = float((pd.Timestamp(path["expiry_date"].iloc[-1]).date() - event_day).days)
    return {
        "ret_1m": ret_1,
        "ret_3m": ret_3,
        "ret_5m": ret_5,
        "range_3m_pct": range_3,
        "vol_ratio_5": vol_ratio_5,
        "oi_chg_5": oi_chg_5,
        "mny_pct": mny_pct,
        "dte": dte,
    }


def build_stock_cepe_events() -> pd.DataFrame:
    under15 = add_underlying_features(load_underlying_15m())
    options = load_stock_options_1m()

    option_groups: Dict[Tuple[str, date, str], pd.DataFrame] = {}
    contract_paths: Dict[Tuple[str, date, str, date, float], pd.DataFrame] = {}
    for key, grp in options.groupby(["symbol", "date", "option_type"], sort=False):
        option_groups[(str(key[0]), key[1], str(key[2]))] = grp.sort_values("ts").reset_index(drop=True)
    for key, grp in options.groupby(["symbol", "date", "option_type", "expiry_date", "strike"], sort=False):
        contract_paths[(str(key[0]), key[1], str(key[2]), key[3], float(key[4]))] = grp.sort_values("ts").reset_index(drop=True)

    rows: List[Dict[str, Any]] = []
    for _, r in under15.iterrows():
        sym = str(r["symbol"])
        day = r["date"]
        event_ts = pd.Timestamp(r["event_ts"])
        ul_px = float(r["close"])
        ce_pool = option_groups.get((sym, day, "CE"))
        pe_pool = option_groups.get((sym, day, "PE"))
        if ce_pool is None or pe_pool is None:
            continue

        ce_row = futreg._nearest_atm_row(ce_pool, event_ts=event_ts, fut_px=ul_px, event_day=day)
        pe_row = futreg._nearest_atm_row(pe_pool, event_ts=event_ts, fut_px=ul_px, event_day=day)
        if ce_row is None or pe_row is None:
            continue

        side_data: Dict[str, Dict[str, Any]] = {}
        for side, opt_row in (("CE", ce_row), ("PE", pe_row)):
            entry_px = float(opt_row["close"]) if float(opt_row["close"]) > 0 else float(opt_row["open"])
            key = (sym, day, side, opt_row["expiry_date"], float(opt_row["strike"]))
            path = contract_paths.get(key)
            if path is None or entry_px <= 0:
                side_data[side] = {}
                continue
            h13, m13, _t13 = futreg._first_touch(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, mult=1.3)
            h15, m15, t15 = futreg._first_touch(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, mult=1.5)
            h20, m20, _t20 = futreg._first_touch(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, mult=2.0)
            path_after = path.loc[path["ts"] >= pd.Timestamp(opt_row["ts"])].copy()
            max_mult = float(path_after["high"].max() / entry_px) if not path_after.empty else 0.0
            mae15 = futreg._mae_before(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, until_ts=t15)
            feat = _path_feature_block(
                path=path,
                row_ts=pd.Timestamp(opt_row["ts"]),
                ul_px=ul_px,
                strike=float(opt_row["strike"]),
                event_day=day,
            )
            side_data[side] = {
                "entry_ts": pd.Timestamp(opt_row["ts"]),
                "entry_px": entry_px,
                "strike": float(opt_row["strike"]),
                "expiry_date": opt_row["expiry_date"],
                "hit_1p3x": int(h13),
                "hit_1p5x": int(h15),
                "hit_2p0x": int(h20),
                "minutes_to_1p3x": m13,
                "minutes_to_1p5x": m15,
                "minutes_to_2p0x": m20,
                "mae_before_1p5x_pct": mae15,
                "max_multiplier": max_mult,
                "features": feat,
                "vol": float(opt_row["vol"]) if pd.notna(opt_row["vol"]) else np.nan,
                "oi": float(opt_row["oi"]) if pd.notna(opt_row["oi"]) else np.nan,
            }
        if not side_data.get("CE") or not side_data.get("PE"):
            continue

        label = futreg._resolve_label(side_data["CE"], side_data["PE"])
        if label not in {"CE", "PE"}:
            continue

        row = {
            "symbol": sym,
            "date": day,
            "event_ts": event_ts,
            "label": label,
            "label_id": LABEL_TO_ID[label],
            "ce_hit_1p3x": int(side_data["CE"]["hit_1p3x"]),
            "pe_hit_1p3x": int(side_data["PE"]["hit_1p3x"]),
            "ce_hit_1p5x": int(side_data["CE"]["hit_1p5x"]),
            "pe_hit_1p5x": int(side_data["PE"]["hit_1p5x"]),
            "ce_hit_2p0x": int(side_data["CE"]["hit_2p0x"]),
            "pe_hit_2p0x": int(side_data["PE"]["hit_2p0x"]),
            "ce_minutes_to_1p3x": side_data["CE"]["minutes_to_1p3x"],
            "pe_minutes_to_1p3x": side_data["PE"]["minutes_to_1p3x"],
            "ce_minutes_to_1p5x": side_data["CE"]["minutes_to_1p5x"],
            "pe_minutes_to_1p5x": side_data["PE"]["minutes_to_1p5x"],
            "ce_mae_before_1p5x_pct": side_data["CE"]["mae_before_1p5x_pct"],
            "pe_mae_before_1p5x_pct": side_data["PE"]["mae_before_1p5x_pct"],
        }
        for pref, data in (("ce", side_data["CE"]), ("pe", side_data["PE"])):
            feat = data["features"]
            row[f"{pref}_ret_1m"] = feat["ret_1m"]
            row[f"{pref}_ret_3m"] = feat["ret_3m"]
            row[f"{pref}_ret_5m"] = feat["ret_5m"]
            row[f"{pref}_range_3m_pct"] = feat["range_3m_pct"]
            row[f"{pref}_vol_ratio_5"] = feat["vol_ratio_5"]
            row[f"{pref}_oi_chg_5"] = feat["oi_chg_5"]
            row[f"{pref}_mny_pct"] = feat["mny_pct"]
            row[f"{pref}_dte"] = feat["dte"]
            row[f"{pref}_entry_px"] = data["entry_px"]
            row[f"{pref}_vol"] = data["vol"]
            row[f"{pref}_oi"] = data["oi"]
        row["ce_pe_px_ratio"] = float(side_data["CE"]["entry_px"] / (side_data["PE"]["entry_px"] + 1e-9))
        row["ce_pe_vol_ratio"] = float((side_data["CE"]["vol"] + 1e-9) / (side_data["PE"]["vol"] + 1e-9))
        row["ce_pe_oi_ratio"] = float((side_data["CE"]["oi"] + 1e-9) / (side_data["PE"]["oi"] + 1e-9))
        row["ce_minus_pe_ret_1m"] = float(row["ce_ret_1m"] - row["pe_ret_1m"]) if pd.notna(row["ce_ret_1m"]) and pd.notna(row["pe_ret_1m"]) else np.nan
        row["ce_minus_pe_ret_3m"] = float(row["ce_ret_3m"] - row["pe_ret_3m"]) if pd.notna(row["ce_ret_3m"]) and pd.notna(row["pe_ret_3m"]) else np.nan
        row["ce_minus_pe_ret_5m"] = float(row["ce_ret_5m"] - row["pe_ret_5m"]) if pd.notna(row["ce_ret_5m"]) and pd.notna(row["pe_ret_5m"]) else np.nan

        for col in UNDERLYING_FEATURES:
            row[col] = r[col]
        rows.append(row)

    if not rows:
        raise RuntimeError("No stock CE/PE event rows were built.")
    df = pd.DataFrame(rows).sort_values(["date", "symbol", "event_ts"]).reset_index(drop=True)
    df[OPTION_FEATURES + UNDERLYING_FEATURES] = df[OPTION_FEATURES + UNDERLYING_FEATURES].replace([np.inf, -np.inf], np.nan)
    return df


def _fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    y = train_df["label_id"].to_numpy(dtype=np.int64)
    classes = np.asarray(sorted(np.unique(y)), dtype=np.int64)
    if len(classes) == 0:
        return np.full(len(test_df), LABEL_TO_ID["PE"], dtype=np.int64)
    if len(classes) == 1:
        return np.full(len(test_df), int(classes[0]), dtype=np.int64)
    model = _model_factory()
    model.fit(train_df[list(feature_cols)].to_numpy(dtype=np.float32), y)
    proba = model.predict_proba(test_df[list(feature_cols)].to_numpy(dtype=np.float32))
    return np.asarray(np.argmax(proba, axis=1), dtype=np.int64)


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    present = sorted(set(np.asarray(y_true, dtype=np.int64).tolist()))
    recalls = []
    for cls in present:
        mask = y_true == cls
        if mask.any():
            recalls.append(float((y_pred[mask] == cls).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


def _evaluate(df: pd.DataFrame, pred_ids: np.ndarray) -> Dict[str, Any]:
    y_true = df["label_id"].to_numpy(dtype=np.int64)
    pred_ids = np.asarray(pred_ids, dtype=np.int64)
    pred_labels = np.asarray([ID_TO_LABEL[int(x)] for x in pred_ids], dtype=object)
    true_labels = np.asarray([ID_TO_LABEL[int(x)] for x in y_true], dtype=object)

    out: Dict[str, Any] = {
        "events": int(len(df)),
        "accuracy": float(accuracy_score(y_true, pred_ids)),
        "balanced_accuracy": _balanced_accuracy(y_true, pred_ids),
        "macro_f1": float(f1_score(y_true, pred_ids, labels=[0, 1], average="macro", zero_division=0)),
        "ce_precision": float(precision_score(y_true, pred_ids, pos_label=LABEL_TO_ID["CE"], zero_division=0)),
        "ce_recall": float(recall_score(y_true, pred_ids, pos_label=LABEL_TO_ID["CE"], zero_division=0)),
        "pe_precision": float(precision_score(y_true, pred_ids, pos_label=LABEL_TO_ID["PE"], zero_division=0)),
        "pe_recall": float(recall_score(y_true, pred_ids, pos_label=LABEL_TO_ID["PE"], zero_division=0)),
        "pred_label_counts": {str(k): int(v) for k, v in pd.Series(pred_labels).value_counts().to_dict().items()},
        "true_label_counts": {str(k): int(v) for k, v in pd.Series(true_labels).value_counts().to_dict().items()},
    }

    hit13: List[int] = []
    hit15: List[int] = []
    hit20: List[int] = []
    t13: List[float] = []
    t15: List[float] = []
    mae15: List[float] = []
    for i, row in df.reset_index(drop=True).iterrows():
        pick = str(pred_labels[i])
        if pick == "CE":
            hit13.append(int(row["ce_hit_1p3x"]))
            hit15.append(int(row["ce_hit_1p5x"]))
            hit20.append(int(row["ce_hit_2p0x"]))
            if pd.notna(row["ce_minutes_to_1p3x"]):
                t13.append(float(row["ce_minutes_to_1p3x"]))
            if pd.notna(row["ce_minutes_to_1p5x"]):
                t15.append(float(row["ce_minutes_to_1p5x"]))
            if pd.notna(row["ce_mae_before_1p5x_pct"]):
                mae15.append(float(row["ce_mae_before_1p5x_pct"]))
        else:
            hit13.append(int(row["pe_hit_1p3x"]))
            hit15.append(int(row["pe_hit_1p5x"]))
            hit20.append(int(row["pe_hit_2p0x"]))
            if pd.notna(row["pe_minutes_to_1p3x"]):
                t13.append(float(row["pe_minutes_to_1p3x"]))
            if pd.notna(row["pe_minutes_to_1p5x"]):
                t15.append(float(row["pe_minutes_to_1p5x"]))
            if pd.notna(row["pe_mae_before_1p5x_pct"]):
                mae15.append(float(row["pe_mae_before_1p5x_pct"]))

    out["chosen_side_hit_rate_1p3x"] = float(np.mean(np.asarray(hit13, dtype=np.float64))) if hit13 else 0.0
    out["chosen_side_hit_rate_1p5x"] = float(np.mean(np.asarray(hit15, dtype=np.float64))) if hit15 else 0.0
    out["chosen_side_hit_rate_2p0x"] = float(np.mean(np.asarray(hit20, dtype=np.float64))) if hit20 else 0.0
    out["chosen_side_median_minutes_to_1p3x"] = float(np.median(np.asarray(t13, dtype=np.float64))) if t13 else None
    out["chosen_side_median_minutes_to_1p5x"] = float(np.median(np.asarray(t15, dtype=np.float64))) if t15 else None
    out["chosen_side_mae_before_1p5x_median_pct"] = float(np.median(np.asarray(mae15, dtype=np.float64))) if mae15 else None
    return out


def _state_mix(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "events": int(len(df)),
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().to_dict().items()},
        "label_counts_by_symbol": _jsonify(
            df.groupby(["symbol", "label"]).size().reset_index(name="count").sort_values(["symbol", "label"]).to_dict(orient="records")
        ),
    }


def _scenario_compare(frame: pd.DataFrame, *, control_features: Sequence[str], dataset_name: str) -> Dict[str, Any]:
    unique_dates = np.asarray(sorted(pd.Series(frame["date"]).drop_duplicates().tolist()))
    if len(unique_dates) < 8:
        return {"dataset": dataset_name, "error": f"Too few unique dates: {len(unique_dates)}"}
    n_splits = 3 if len(unique_dates) < 16 else 4
    tscv = TimeSeriesSplit(n_splits=n_splits)

    scenarios = {
        "option_only": list(control_features) + OPTION_FEATURES,
        "underlying_only_paper_style": list(control_features) + UNDERLYING_FEATURES,
        "option_plus_underlying": list(control_features) + OPTION_FEATURES + UNDERLYING_FEATURES,
    }

    fold_store: Dict[str, List[FoldResult]] = {k: [] for k in scenarios}
    pooled: Dict[str, List[pd.DataFrame]] = {k: [] for k in scenarios}

    for train_idx, test_idx in tscv.split(unique_dates):
        train_dates = set(unique_dates[train_idx].tolist())
        test_dates = set(unique_dates[test_idx].tolist())
        train_df = frame.loc[frame["date"].isin(train_dates)].copy().reset_index(drop=True)
        test_df = frame.loc[frame["date"].isin(test_dates)].copy().reset_index(drop=True)
        if train_df.empty or test_df.empty:
            continue

        for name, feature_cols in scenarios.items():
            pred = _fit_predict(train_df, test_df, feature_cols)
            metrics = _evaluate(test_df, pred)
            fold_store[name].append(
                FoldResult(
                    train_dates=(str(min(train_dates)), str(max(train_dates))),
                    test_dates=(str(min(test_dates)), str(max(test_dates))),
                    metrics=metrics,
                )
            )
            tmp = test_df[["symbol", "date", "event_ts", "label"]].copy()
            tmp["pred_label"] = [ID_TO_LABEL[int(x)] for x in pred]
            pooled[name].append(tmp)

    out: Dict[str, Any] = {}
    for name, folds in fold_store.items():
        if not folds:
            out[name] = {"folds": [], "aggregate": {}, "by_symbol": {}}
            continue
        agg_frame = pd.DataFrame([f.metrics for f in folds])
        agg = {
            "folds": int(len(folds)),
            "accuracy_mean": float(agg_frame["accuracy"].mean()),
            "balanced_accuracy_mean": float(agg_frame["balanced_accuracy"].mean()),
            "macro_f1_mean": float(agg_frame["macro_f1"].mean()),
            "ce_precision_mean": float(agg_frame["ce_precision"].mean()),
            "ce_recall_mean": float(agg_frame["ce_recall"].mean()),
            "pe_precision_mean": float(agg_frame["pe_precision"].mean()),
            "pe_recall_mean": float(agg_frame["pe_recall"].mean()),
            "chosen_side_hit_rate_1p3x_mean": float(agg_frame["chosen_side_hit_rate_1p3x"].mean()),
            "chosen_side_hit_rate_1p5x_mean": float(agg_frame["chosen_side_hit_rate_1p5x"].mean()),
            "chosen_side_hit_rate_2p0x_mean": float(agg_frame["chosen_side_hit_rate_2p0x"].mean()),
            "chosen_side_median_minutes_to_1p3x_median": float(agg_frame["chosen_side_median_minutes_to_1p3x"].dropna().median()) if agg_frame["chosen_side_median_minutes_to_1p3x"].notna().any() else None,
            "chosen_side_median_minutes_to_1p5x_median": float(agg_frame["chosen_side_median_minutes_to_1p5x"].dropna().median()) if agg_frame["chosen_side_median_minutes_to_1p5x"].notna().any() else None,
            "chosen_side_mae_before_1p5x_median_pct_median": float(agg_frame["chosen_side_mae_before_1p5x_median_pct"].dropna().median()) if agg_frame["chosen_side_mae_before_1p5x_median_pct"].notna().any() else None,
        }

        by_symbol: Dict[str, Any] = {}
        if pooled[name]:
            pred_df = pd.concat(pooled[name], ignore_index=True)
            merged = pred_df.merge(
                frame[
                    [
                        "symbol",
                        "date",
                        "event_ts",
                        "label_id",
                        "ce_hit_1p3x",
                        "pe_hit_1p3x",
                        "ce_hit_1p5x",
                        "pe_hit_1p5x",
                        "ce_hit_2p0x",
                        "pe_hit_2p0x",
                        "ce_minutes_to_1p3x",
                        "pe_minutes_to_1p3x",
                        "ce_minutes_to_1p5x",
                        "pe_minutes_to_1p5x",
                        "ce_mae_before_1p5x_pct",
                        "pe_mae_before_1p5x_pct",
                    ]
                ],
                on=["symbol", "date", "event_ts"],
                how="left",
            )
            for sym, grp in merged.groupby("symbol", sort=False):
                pred_ids = np.asarray([LABEL_TO_ID[x] for x in grp["pred_label"].astype(str).tolist()], dtype=np.int64)
                by_symbol[str(sym)] = _evaluate(grp, pred_ids)

        out[name] = {
            "folds": [
                {
                    "train_dates": f.train_dates,
                    "test_dates": f.test_dates,
                    "metrics": f.metrics,
                }
                for f in folds
            ],
            "aggregate": agg,
            "by_symbol": by_symbol,
        }
    return {"dataset": dataset_name, "scenario_compare": out}


def _markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Stocks CE/PE Underlying Include-Exclude Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    paper = report.get("paper_context", {}) or {}
    lines.append(f"- Paper context: [{paper.get('title')}]({paper.get('url')})")
    lines.append(f"- Paper adaptation note: `{report.get('paper_adaptation_note')}`")
    cov = report.get("coverage", {}) or {}
    lines.append(
        f"- Coverage: events=`{cov.get('events')}` | dates=`{cov.get('date_min')} -> {cov.get('date_max')}` | by_symbol=`{cov.get('events_by_symbol')}`"
    )
    lines.append(f"- Honest lane: `{report.get('coverage_note')}`")
    lines.append("")
    for dataset_name in ("all_stocks_cepe", "balanced_ge3_stocks_cepe", "strict_balanced_ge5_stocks_cepe"):
        block = (report.get("datasets") or {}).get(dataset_name) or {}
        if not block:
            continue
        lines.append(f"## {dataset_name}")
        if block.get("error"):
            lines.append(f"- Error: `{block.get('error')}`")
            lines.append("")
            continue
        lines.append(f"- Label mix: `{block.get('state_mix')}`")
        sc = block.get("scenario_compare", {}) or {}
        for scenario in ("option_only", "underlying_only_paper_style", "option_plus_underlying"):
            agg = ((sc.get(scenario) or {}).get("aggregate") or {})
            if not agg:
                continue
            lines.append(
                f"- `{scenario}`: bal_acc={agg.get('balanced_accuracy_mean'):.4f}, macro_f1={agg.get('macro_f1_mean'):.4f}, "
                f"chosen_side_hit_1.3x={agg.get('chosen_side_hit_rate_1p3x_mean'):.4f}, "
                f"chosen_side_hit_1.5x={agg.get('chosen_side_hit_rate_1p5x_mean'):.4f}, "
                f"chosen_side_hit_2.0x={agg.get('chosen_side_hit_rate_2p0x_mean'):.4f}"
            )
        lines.append("")
    concl = report.get("conclusion", {}) or {}
    lines.append("## Conclusion")
    lines.append(f"- Verdict: `{concl.get('verdict')}`")
    lines.append(f"- Primary honest lane: `{concl.get('primary_honest_lane')}`")
    lines.append(f"- Best compare: `{concl.get('best_compare')}`")
    lines.append(f"- Note: `{concl.get('note')}`")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def run() -> Dict[str, Any]:
    frame = build_stock_cepe_events()
    symbol_dummies = pd.get_dummies(frame["symbol"], prefix="sym", dtype=float)
    frame = pd.concat([frame, symbol_dummies], axis=1)
    control_features = list(symbol_dummies.columns)
    use_cols = control_features + OPTION_FEATURES + UNDERLYING_FEATURES
    frame = frame.loc[frame[use_cols].notna().all(axis=1)].copy().reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("Stock CE/PE frame empty after feature filtering.")

    coverage = {
        "events": int(len(frame)),
        "date_min": str(frame["date"].min()),
        "date_max": str(frame["date"].max()),
        "events_by_symbol": {str(k): int(v) for k, v in frame["symbol"].value_counts().to_dict().items()},
        "dates_by_symbol": {str(k): int(v) for k, v in frame.groupby("symbol")["date"].nunique().to_dict().items()},
    }

    label_pivot = (
        frame.groupby(["symbol", "label"]).size().unstack(fill_value=0).reindex(columns=["CE", "PE"], fill_value=0)
    )
    balanced_ge3_symbols = [str(sym) for sym, row in label_pivot.iterrows() if int(row["CE"]) >= 3 and int(row["PE"]) >= 3]
    strict_balanced_ge5_symbols = [str(sym) for sym, row in label_pivot.iterrows() if int(row["CE"]) >= 5 and int(row["PE"]) >= 5]
    balanced_ge3 = frame.loc[frame["symbol"].isin(balanced_ge3_symbols)].copy().reset_index(drop=True)
    strict_balanced_ge5 = frame.loc[frame["symbol"].isin(strict_balanced_ge5_symbols)].copy().reset_index(drop=True)
    coverage_note = (
        f"Primary balanced-honest stock lane keeps symbols with both CE and PE winners present (>=3 each): {balanced_ge3_symbols}; "
        f"strict >=5-each symbols were: {strict_balanced_ge5_symbols}"
    )

    all_block = _scenario_compare(frame, control_features=control_features, dataset_name="all_stocks_cepe")
    all_block["state_mix"] = _state_mix(frame)

    balanced_ge3_block: Dict[str, Any]
    if not balanced_ge3.empty and balanced_ge3["date"].nunique() >= 8:
        balanced_ge3_block = _scenario_compare(
            balanced_ge3, control_features=control_features, dataset_name="balanced_ge3_stocks_cepe"
        )
        balanced_ge3_block["state_mix"] = _state_mix(balanced_ge3)
        primary_lane = "balanced_ge3_stocks_cepe"
        primary_frame = balanced_ge3
    else:
        balanced_ge3_block = {"dataset": "balanced_ge3_stocks_cepe", "error": "No >=3-each balanced stock subset with enough dates."}
        primary_lane = "all_stocks_cepe"
        primary_frame = frame

    if not strict_balanced_ge5.empty and strict_balanced_ge5["date"].nunique() >= 8:
        strict_balanced_ge5_block: Dict[str, Any] = _scenario_compare(
            strict_balanced_ge5, control_features=control_features, dataset_name="strict_balanced_ge5_stocks_cepe"
        )
        strict_balanced_ge5_block["state_mix"] = _state_mix(strict_balanced_ge5)
    else:
        strict_balanced_ge5_block = {
            "dataset": "strict_balanced_ge5_stocks_cepe",
            "error": "No >=5-each balanced stock subset with enough dates.",
        }

    primary_sc = ((balanced_ge3_block if primary_lane == "balanced_ge3_stocks_cepe" else all_block).get("scenario_compare") or {})
    opt_only = ((primary_sc.get("option_only") or {}).get("aggregate") or {})
    ul_only = ((primary_sc.get("underlying_only_paper_style") or {}).get("aggregate") or {})
    both = ((primary_sc.get("option_plus_underlying") or {}).get("aggregate") or {})

    verdict = "NO_CLEAR_EDGE"
    best_compare = "NO_CLEAR_EDGE"
    note = "Need direct metric comparison on the primary lane."
    if opt_only and both and ul_only:
        bal_delta = float(both.get("balanced_accuracy_mean", 0.0) - opt_only.get("balanced_accuracy_mean", 0.0))
        hit13_delta = float(both.get("chosen_side_hit_rate_1p3x_mean", 0.0) - opt_only.get("chosen_side_hit_rate_1p3x_mean", 0.0))
        hit15_delta = float(both.get("chosen_side_hit_rate_1p5x_mean", 0.0) - opt_only.get("chosen_side_hit_rate_1p5x_mean", 0.0))
        if bal_delta >= 0.02 and hit15_delta >= 0.03:
            verdict = "UNDERLYING_HELPS_CLEARLY"
            best_compare = "option_plus_underlying beats option_only on primary stock lane"
            note = "Paper-adapted underlying indicators materially improved both discrimination and buyer-side hit rate."
        elif bal_delta > 0.0 or hit13_delta > 0.0 or hit15_delta > 0.0:
            verdict = "UNDERLYING_HELPS_WEAKLY"
            best_compare = "option_plus_underlying weakly better than option_only on primary stock lane"
            note = "Underlying features help a bit, but the edge is not strong enough to treat as a default production add."
        elif bal_delta < 0.0 and hit13_delta < 0.0 and hit15_delta < 0.0:
            verdict = "UNDERLYING_HURTS"
            best_compare = "option_only better than option_plus_underlying on primary stock lane"
            note = "Paper-adapted underlying indicators reduced both discrimination and buyer-side hit rates versus option-only."
        else:
            verdict = "UNDERLYING_MIXED"
            best_compare = "mixed tradeoff between option_only and option_plus_underlying"
            note = "Underlying context changes some metrics, but does not produce a clean buyer-side win."
        if (
            abs(bal_delta) < 1e-9
            and abs(hit13_delta) < 1e-9
            and abs(hit15_delta) < 1e-9
            and abs(float(both.get("chosen_side_hit_rate_2p0x_mean", 0.0) - opt_only.get("chosen_side_hit_rate_2p0x_mean", 0.0))) < 1e-9
        ):
            verdict = "NO_CLEAR_EDGE"
            best_compare = "option_only, underlying_only, and option_plus_underlying were effectively identical on the primary stock lane"
            note = "On the balanced stock lane, paper-adapted underlying context did not create any measurable buyer-side edge."
        if ul_only:
            ul_bal = float(ul_only.get("balanced_accuracy_mean", 0.0))
            opt_bal = float(opt_only.get("balanced_accuracy_mean", 0.0))
            if ul_bal < opt_bal and verdict.startswith("UNDERLYING_"):
                note += " Underlying-only also stays weaker than option-only, so price-context should remain auxiliary."

    report = {
        "ok": True,
        "generated_at": datetime.now().isoformat(),
        "task": "Stock CE/PE intraday research comparing paper-adapted underlying indicators against option-only features.",
        "paper_context": PAPER_CONTEXT,
        "paper_adaptation_note": (
            "The linked paper is daily OHLCV stock forecasting, not intraday options. Here it is adapted as an intraday "
            "underlying-context benchmark using shorter EMA/SMA/MACD/RSI-style features from 15m underlying bars."
        ),
        "coverage": coverage,
        "coverage_note": coverage_note,
        "balanced_ge3_symbols": balanced_ge3_symbols,
        "strict_balanced_ge5_symbols": strict_balanced_ge5_symbols,
        "datasets": {
            "all_stocks_cepe": all_block,
            "balanced_ge3_stocks_cepe": balanced_ge3_block,
            "strict_balanced_ge5_stocks_cepe": strict_balanced_ge5_block,
        },
        "primary_lane_label_counts": _state_mix(primary_frame),
        "conclusion": {
            "verdict": verdict,
            "primary_honest_lane": primary_lane,
            "best_compare": best_compare,
            "note": note,
        },
    }
    return _jsonify(report)


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report = run()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOGS_DIR / f"stocks_cepe_underlying_include_exclude_research_{ts}.json"
    out_md = LOGS_DIR / f"stocks_cepe_underlying_include_exclude_research_{ts}.md"
    latest_json = LOGS_DIR / "stocks_cepe_underlying_include_exclude_research_latest.json"
    latest_md = LOGS_DIR / "stocks_cepe_underlying_include_exclude_research_latest.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    latest_md.write_text(_markdown(report), encoding="utf-8")
    print(f"REPORT_JSON={out_json}")
    print(f"REPORT_MD={out_md}")
    print(f"LATEST_JSON={latest_json}")
    print(f"LATEST_MD={latest_md}")
    print(f"OK={report.get('ok')}")


if __name__ == "__main__":
    main()
