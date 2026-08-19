#!/usr/bin/env python3
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

TRACKED_SYMBOLS = (
    "NIFTY",
    "BANKNIFTY",
    "SENSEX",
    "RELIANCE",
    "HDFCBANK",
    "BHARTIARTL",
    "ICICIBANK",
    "BAJFINANCE",
    "SBIN",
    "AXISBANK",
    "KOTAKBANK",
)
INDEX_SYMBOLS = ("NIFTY", "BANKNIFTY", "SENSEX")
STOCK_SYMBOLS = tuple(sym for sym in TRACKED_SYMBOLS if sym not in INDEX_SYMBOLS)

LABEL_TO_ID = {"CE": 0, "PE": 1}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

UNDERLYING_FEATURES = [
    "ul15_ret_1",
    "ul15_ret_3",
    "ul15_ret_6",
    "ul15_range_pct",
    "ul15_range_3_pct",
    "ul15_range_6_pct",
    "ul15_day_ret_pct",
    "ul15_day_range_pct",
    "ul15_gap_from_prev_close_pct",
    "ul15_close_loc_pct",
    "ul15_atr14_pct",
    "ul15_body_to_range",
    "ul15_ema8_dist_pct",
    "ul15_ema21_dist_pct",
    "ul15_ema8_vs_ema21_pct",
    "ul60_syn_ret_4",
    "ul60_syn_ret_8",
    "ul60_syn_range_pct",
    "ul60_syn_close_loc_pct",
    "ul60_syn_atr4_pct",
    "eod_ret_1d_pct",
    "eod_ret_5d_pct",
    "eod_ret_21d_pct",
    "eod_ret_63d_pct",
    "eod_range_5d_pct",
    "eod_range_21d_pct",
    "eod_range_63d_pct",
    "eod_atr14_pct",
    "eod_close_vs_sma21_pct",
    "eod_close_vs_sma63_pct",
    "eod_sma21_vs_sma63_pct",
    "minutes_from_open",
    "slot_sin",
    "slot_cos",
]

THIN_OPTION_FEATURES = [
    "ce_ret_1m",
    "ce_ret_3m",
    "ce_range_3m_pct",
    "ce_vol_ratio_5",
    "ce_oi_chg_5",
    "ce_mny_pct",
    "ce_dte",
    "pe_ret_1m",
    "pe_ret_3m",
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
]

ALL_FEATURES = UNDERLYING_FEATURES + THIN_OPTION_FEATURES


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


def _sql_symbols(symbols: Sequence[str]) -> str:
    return ", ".join([f"'{str(s)}'" for s in symbols])


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    diff = close.diff()
    gain = diff.clip(lower=0.0)
    loss = (-diff).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / float(window), adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / float(window), adjust=False, min_periods=window).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def _atr_pct(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(window, min_periods=window).mean()
    return (atr / close.replace(0, np.nan)) * 100.0


def _close_loc_pct(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    return ((close - low) / ((high - low).replace(0, np.nan))) * 100.0


def load_underlying_15m_native(symbols: Sequence[str]) -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    q = f"""
    select
      cast(ts as timestamp) as ts,
      cast(date as date) as date,
      symbol,
      cast(open as double) as open,
      cast(high as double) as high,
      cast(low as double) as low,
      cast(close as double) as close
    from underlying_intraday_data_15m
    where symbol in ({_sql_symbols(symbols)})
      and open is not null
      and high is not null
      and low is not null
      and close is not null
      and close > 0
    order by symbol, ts
    """
    df = con.execute(q).fetchdf()
    con.close()
    if df.empty:
        raise RuntimeError("No native 15m underlying rows found.")
    df["ts"] = pd.to_datetime(df["ts"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    hm = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    return df.loc[(hm >= 9 * 60 + 45) & (hm <= 14 * 60 + 45)].copy().reset_index(drop=True)


def load_underlying_eod_native(symbols: Sequence[str]) -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    q = f"""
    select
      cast(date as date) as date,
      symbol,
      cast(open as double) as open,
      cast(high as double) as high,
      cast(low as double) as low,
      cast(close as double) as close
    from underlying_eod_data
    where symbol in ({_sql_symbols(symbols)})
      and open is not null
      and high is not null
      and low is not null
      and close is not null
      and close > 0
    order by symbol, date
    """
    df = con.execute(q).fetchdf()
    con.close()
    if df.empty:
        raise RuntimeError("No native EOD underlying rows found.")
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def load_options_1m(symbols: Sequence[str]) -> pd.DataFrame:
    rank_expr = futreg._source_rank_expr("source")
    con = duckdb.connect(str(DB_PATH), read_only=True)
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
      where symbol in ({_sql_symbols(symbols)})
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
        raise RuntimeError("No usable 1m option rows found.")
    df["ts"] = pd.to_datetime(df["ts"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    hm = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    return df.loc[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 29)].copy().reset_index(drop=True)


def add_underlying_native_features(under15: pd.DataFrame, eod: pd.DataFrame) -> pd.DataFrame:
    out = under15.copy().sort_values(["symbol", "ts"]).reset_index(drop=True)
    out["event_ts"] = out["ts"]
    out["bucket_ts"] = out["ts"]
    out["day_open"] = out.groupby(["symbol", "date"])["open"].transform("first")
    out["day_high_so_far"] = out.groupby(["symbol", "date"])["high"].cummax()
    out["day_low_so_far"] = out.groupby(["symbol", "date"])["low"].cummin()
    out["prev_day_close"] = out.groupby("symbol")["close"].shift(1)
    out["minutes_from_open"] = ((out["event_ts"].dt.hour * 60 + out["event_ts"].dt.minute) - (9 * 60 + 15)).astype(float)
    out["slot_angle"] = 2.0 * np.pi * out["minutes_from_open"] / 375.0
    out["slot_sin"] = np.sin(out["slot_angle"])
    out["slot_cos"] = np.cos(out["slot_angle"])

    for _, idx in out.groupby("symbol").groups.items():
        part = out.loc[idx].copy()
        close = pd.to_numeric(part["close"], errors="coerce")
        high = pd.to_numeric(part["high"], errors="coerce")
        low = pd.to_numeric(part["low"], errors="coerce")
        open_ = pd.to_numeric(part["open"], errors="coerce")

        ema8 = close.ewm(span=8, adjust=False, min_periods=8).mean()
        ema21 = close.ewm(span=21, adjust=False, min_periods=21).mean()

        out.loc[idx, "ul15_ret_1"] = close.pct_change(1) * 100.0
        out.loc[idx, "ul15_ret_3"] = close.pct_change(3) * 100.0
        out.loc[idx, "ul15_ret_6"] = close.pct_change(6) * 100.0
        out.loc[idx, "ul15_range_pct"] = ((high - low) / close.replace(0, np.nan)) * 100.0
        out.loc[idx, "ul15_range_3_pct"] = (
            (high.rolling(3, min_periods=3).max() - low.rolling(3, min_periods=3).min())
            / close.replace(0, np.nan)
        ) * 100.0
        out.loc[idx, "ul15_range_6_pct"] = (
            (high.rolling(6, min_periods=6).max() - low.rolling(6, min_periods=6).min())
            / close.replace(0, np.nan)
        ) * 100.0
        out.loc[idx, "ul15_close_loc_pct"] = _close_loc_pct(high, low, close)
        out.loc[idx, "ul15_atr14_pct"] = _atr_pct(high, low, close, window=14)
        out.loc[idx, "ul15_body_to_range"] = (close - open_) / ((high - low).replace(0, np.nan))
        out.loc[idx, "ul15_ema8_dist_pct"] = ((close / ema8) - 1.0) * 100.0
        out.loc[idx, "ul15_ema21_dist_pct"] = ((close / ema21) - 1.0) * 100.0
        out.loc[idx, "ul15_ema8_vs_ema21_pct"] = ((ema8 / ema21) - 1.0) * 100.0

        syn_high_4 = high.rolling(4, min_periods=4).max()
        syn_low_4 = low.rolling(4, min_periods=4).min()
        out.loc[idx, "ul60_syn_ret_4"] = close.pct_change(4) * 100.0
        out.loc[idx, "ul60_syn_ret_8"] = close.pct_change(8) * 100.0
        out.loc[idx, "ul60_syn_range_pct"] = ((syn_high_4 - syn_low_4) / close.replace(0, np.nan)) * 100.0
        out.loc[idx, "ul60_syn_close_loc_pct"] = _close_loc_pct(syn_high_4, syn_low_4, close)
        out.loc[idx, "ul60_syn_atr4_pct"] = _atr_pct(syn_high_4, syn_low_4, close, window=4)

    out["ul15_day_ret_pct"] = ((pd.to_numeric(out["close"], errors="coerce") / pd.to_numeric(out["day_open"], errors="coerce")) - 1.0) * 100.0
    out["ul15_day_range_pct"] = (
        (pd.to_numeric(out["day_high_so_far"], errors="coerce") - pd.to_numeric(out["day_low_so_far"], errors="coerce"))
        / pd.to_numeric(out["day_open"], errors="coerce").replace(0, np.nan)
    ) * 100.0
    out["ul15_gap_from_prev_close_pct"] = (
        (pd.to_numeric(out["day_open"], errors="coerce") / pd.to_numeric(out["prev_day_close"], errors="coerce")) - 1.0
    ) * 100.0

    daily = eod.copy().sort_values(["symbol", "date"]).reset_index(drop=True)
    daily_feat_rows: List[pd.DataFrame] = []
    for sym, part in daily.groupby("symbol", sort=False):
        p = part.copy().reset_index(drop=True)
        close = pd.to_numeric(p["close"], errors="coerce")
        high = pd.to_numeric(p["high"], errors="coerce")
        low = pd.to_numeric(p["low"], errors="coerce")
        sma21 = close.rolling(21, min_periods=21).mean()
        sma63 = close.rolling(63, min_periods=63).mean()
        p["eod_ret_1d_pct"] = close.pct_change(1) * 100.0
        p["eod_ret_5d_pct"] = close.pct_change(5) * 100.0
        p["eod_ret_21d_pct"] = close.pct_change(21) * 100.0
        p["eod_ret_63d_pct"] = close.pct_change(63) * 100.0
        p["eod_range_5d_pct"] = ((high.rolling(5, min_periods=5).max() - low.rolling(5, min_periods=5).min()) / close.replace(0, np.nan)) * 100.0
        p["eod_range_21d_pct"] = ((high.rolling(21, min_periods=21).max() - low.rolling(21, min_periods=21).min()) / close.replace(0, np.nan)) * 100.0
        p["eod_range_63d_pct"] = ((high.rolling(63, min_periods=63).max() - low.rolling(63, min_periods=63).min()) / close.replace(0, np.nan)) * 100.0
        p["eod_atr14_pct"] = _atr_pct(high, low, close, window=14)
        p["eod_close_vs_sma21_pct"] = ((close / sma21) - 1.0) * 100.0
        p["eod_close_vs_sma63_pct"] = ((close / sma63) - 1.0) * 100.0
        p["eod_sma21_vs_sma63_pct"] = ((sma21 / sma63) - 1.0) * 100.0
        keep = ["symbol", "date"] + [c for c in UNDERLYING_FEATURES if c.startswith("eod_")]
        p = p[keep].copy()
        p["date"] = pd.to_datetime(p["date"]) + pd.Timedelta(days=1)
        daily_feat_rows.append(p)
    daily_feat = pd.concat(daily_feat_rows, ignore_index=True)
    daily_feat["date"] = pd.to_datetime(daily_feat["date"]).dt.date

    out = out.merge(daily_feat, on=["symbol", "date"], how="left")
    out[UNDERLYING_FEATURES] = out[UNDERLYING_FEATURES].replace([np.inf, -np.inf], np.nan)
    return out


def _path_feature_block(path: pd.DataFrame, row_ts: pd.Timestamp, ul_px: float, strike: float, event_day: date) -> Dict[str, Any]:
    p = path.loc[path["ts"] <= row_ts].sort_values("ts").copy()
    if p.empty:
        return {
            "ret_1m": np.nan,
            "ret_3m": np.nan,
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
        "range_3m_pct": range_3,
        "vol_ratio_5": vol_ratio_5,
        "oi_chg_5": oi_chg_5,
        "mny_pct": mny_pct,
        "dte": dte,
    }


def build_event_frame(symbols: Sequence[str]) -> pd.DataFrame:
    under15 = add_underlying_native_features(load_underlying_15m_native(symbols), load_underlying_eod_native(symbols))
    options = load_options_1m(symbols)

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
            h15, m15, t15 = futreg._first_touch(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, mult=1.5)
            h20, m20, _t20 = futreg._first_touch(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, mult=2.0)
            path_after = path.loc[path["ts"] >= pd.Timestamp(opt_row["ts"])].copy()
            max_mult = float(path_after["high"].max() / entry_px) if not path_after.empty else 0.0
            mae15 = futreg._mae_before(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, until_ts=t15)
            feat = _path_feature_block(path=path, row_ts=pd.Timestamp(opt_row["ts"]), ul_px=ul_px, strike=float(opt_row["strike"]), event_day=day)
            side_data[side] = {
                "entry_px": entry_px,
                "strike": float(opt_row["strike"]),
                "vol": float(opt_row["vol"]) if pd.notna(opt_row["vol"]) else np.nan,
                "oi": float(opt_row["oi"]) if pd.notna(opt_row["oi"]) else np.nan,
                "expiry_date": opt_row["expiry_date"],
                "hit_1p5x": int(h15),
                "hit_2p0x": int(h20),
                "minutes_to_1p5x": m15,
                "minutes_to_2p0x": m20,
                "mae_before_1p5x_pct": mae15,
                "max_multiplier": max_mult,
                "features": feat,
            }
        if not side_data.get("CE") or not side_data.get("PE"):
            continue

        label = futreg._resolve_label(side_data["CE"], side_data["PE"])
        if label not in {"CE", "PE"}:
            continue

        row: Dict[str, Any] = {
            "symbol": sym,
            "date": day,
            "event_ts": event_ts,
            "bucket_ts": pd.Timestamp(r["bucket_ts"]),
            "label": label,
            "label_id": LABEL_TO_ID[label],
            "ce_hit_1p5x": int(side_data["CE"]["hit_1p5x"]),
            "pe_hit_1p5x": int(side_data["PE"]["hit_1p5x"]),
            "ce_hit_2p0x": int(side_data["CE"]["hit_2p0x"]),
            "pe_hit_2p0x": int(side_data["PE"]["hit_2p0x"]),
            "ce_minutes_to_1p5x": side_data["CE"]["minutes_to_1p5x"],
            "pe_minutes_to_1p5x": side_data["PE"]["minutes_to_1p5x"],
            "ce_mae_before_1p5x_pct": side_data["CE"]["mae_before_1p5x_pct"],
            "pe_mae_before_1p5x_pct": side_data["PE"]["mae_before_1p5x_pct"],
        }
        for pref, data in (("ce", side_data["CE"]), ("pe", side_data["PE"])):
            feat = data["features"]
            row[f"{pref}_ret_1m"] = feat["ret_1m"]
            row[f"{pref}_ret_3m"] = feat["ret_3m"]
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
        for col in UNDERLYING_FEATURES:
            row[col] = r[col]
        rows.append(row)

    if not rows:
        raise RuntimeError("No event rows were built from native underlying and option overlap.")
    frame = pd.DataFrame(rows).sort_values(["date", "symbol", "event_ts"]).reset_index(drop=True)
    frame[ALL_FEATURES] = frame[ALL_FEATURES].replace([np.inf, -np.inf], np.nan)
    return frame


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

    hit15: List[int] = []
    hit20: List[int] = []
    t15: List[float] = []
    mae15: List[float] = []
    for i, row in df.reset_index(drop=True).iterrows():
        pick = str(pred_labels[i])
        if pick == "CE":
            hit15.append(int(row["ce_hit_1p5x"]))
            hit20.append(int(row["ce_hit_2p0x"]))
            if pd.notna(row["ce_minutes_to_1p5x"]):
                t15.append(float(row["ce_minutes_to_1p5x"]))
            if pd.notna(row["ce_mae_before_1p5x_pct"]):
                mae15.append(float(row["ce_mae_before_1p5x_pct"]))
        else:
            hit15.append(int(row["pe_hit_1p5x"]))
            hit20.append(int(row["pe_hit_2p0x"]))
            if pd.notna(row["pe_minutes_to_1p5x"]):
                t15.append(float(row["pe_minutes_to_1p5x"]))
            if pd.notna(row["pe_mae_before_1p5x_pct"]):
                mae15.append(float(row["pe_mae_before_1p5x_pct"]))

    out["chosen_side_hit_rate_1p5x"] = float(np.mean(np.asarray(hit15, dtype=np.float64))) if hit15 else 0.0
    out["chosen_side_hit_rate_2p0x"] = float(np.mean(np.asarray(hit20, dtype=np.float64))) if hit20 else 0.0
    out["chosen_side_median_minutes_to_1p5x"] = float(np.median(np.asarray(t15, dtype=np.float64))) if t15 else None
    out["chosen_side_mae_before_1p5x_median_pct"] = float(np.median(np.asarray(mae15, dtype=np.float64))) if mae15 else None
    return out


def _collect_importance(
    frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
) -> List[Dict[str, Any]]:
    y = frame["label_id"].to_numpy(dtype=np.int64)
    classes = np.asarray(sorted(np.unique(y)), dtype=np.int64)
    if len(classes) < 2:
        return []
    model = _model_factory()
    model.fit(frame[list(feature_cols)].to_numpy(dtype=np.float32), y)
    raw = model.get_booster().get_score(importance_type="gain")
    out = []
    for key, gain in raw.items():
        if key.startswith("f") and key[1:].isdigit():
            idx = int(key[1:])
            if 0 <= idx < len(feature_cols):
                out.append({"feature": str(feature_cols[idx]), "gain": float(gain)})
    out.sort(key=lambda x: x["gain"], reverse=True)
    return out[:12]


def _scenario_compare(frame: pd.DataFrame, *, control_features: Sequence[str], dataset_name: str) -> Dict[str, Any]:
    unique_dates = np.asarray(sorted(pd.Series(frame["date"]).drop_duplicates().tolist()))
    if len(unique_dates) < 8:
        return {"dataset": dataset_name, "error": f"Too few unique dates: {len(unique_dates)}"}
    n_splits = 3 if len(unique_dates) < 16 else 4
    tscv = TimeSeriesSplit(n_splits=n_splits)

    scenarios = {
        "underlying_only_native": list(control_features) + UNDERLYING_FEATURES,
        "underlying_plus_thin_option_overlay": list(control_features) + UNDERLYING_FEATURES + THIN_OPTION_FEATURES,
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
            tmp = test_df[
                [
                    "symbol",
                    "date",
                    "event_ts",
                    "label",
                    "label_id",
                    "ce_hit_1p5x",
                    "pe_hit_1p5x",
                    "ce_hit_2p0x",
                    "pe_hit_2p0x",
                    "ce_minutes_to_1p5x",
                    "pe_minutes_to_1p5x",
                    "ce_mae_before_1p5x_pct",
                    "pe_mae_before_1p5x_pct",
                ]
            ].copy()
            tmp["pred_label"] = [ID_TO_LABEL[int(x)] for x in pred]
            pooled[name].append(tmp)

    out: Dict[str, Any] = {}
    for name, folds in fold_store.items():
        if not folds:
            out[name] = {"folds": [], "aggregate": {}, "by_symbol": {}, "top_gain_features": []}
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
            "chosen_side_hit_rate_1p5x_mean": float(agg_frame["chosen_side_hit_rate_1p5x"].mean()),
            "chosen_side_hit_rate_2p0x_mean": float(agg_frame["chosen_side_hit_rate_2p0x"].mean()),
            "chosen_side_median_minutes_to_1p5x_median": float(agg_frame["chosen_side_median_minutes_to_1p5x"].dropna().median()) if agg_frame["chosen_side_median_minutes_to_1p5x"].notna().any() else None,
            "chosen_side_mae_before_1p5x_median_pct_median": float(agg_frame["chosen_side_mae_before_1p5x_median_pct"].dropna().median()) if agg_frame["chosen_side_mae_before_1p5x_median_pct"].notna().any() else None,
        }

        by_symbol: Dict[str, Any] = {}
        if pooled[name]:
            merged = pd.concat(pooled[name], ignore_index=True)
            for sym, grp in merged.groupby("symbol", sort=False):
                pred_ids = np.asarray([LABEL_TO_ID[x] for x in grp["pred_label"].astype(str).tolist()], dtype=np.int64)
                by_symbol[str(sym)] = _evaluate(grp, pred_ids)

        feature_cols = scenarios[name]
        top_feats = _collect_importance(frame, feature_cols=feature_cols)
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
            "top_gain_features": top_feats,
        }
    return {"dataset": dataset_name, "scenario_compare": out}


def _label_mix(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "events": int(len(df)),
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().to_dict().items()},
        "label_counts_by_symbol": _jsonify(
            df.groupby(["symbol", "label"]).size().reset_index(name="count").sort_values(["symbol", "label"]).to_dict(orient="records")
        ),
    }


def _scenario_delta(datasets: Dict[str, Dict[str, Any]], dataset_name: str) -> Dict[str, Any]:
    block = datasets.get(dataset_name) or {}
    sc = block.get("scenario_compare") or {}
    ul = ((sc.get("underlying_only_native") or {}).get("aggregate") or {})
    hy = ((sc.get("underlying_plus_thin_option_overlay") or {}).get("aggregate") or {})
    if not ul or not hy:
        return {"dataset": dataset_name, "available": False}
    return {
        "dataset": dataset_name,
        "available": True,
        "events": int(((block.get("label_mix") or {}).get("events") or 0)),
        "delta_balanced_accuracy": float(hy.get("balanced_accuracy_mean", 0.0) - ul.get("balanced_accuracy_mean", 0.0)),
        "delta_hit_rate_1p5x": float(hy.get("chosen_side_hit_rate_1p5x_mean", 0.0) - ul.get("chosen_side_hit_rate_1p5x_mean", 0.0)),
        "delta_hit_rate_2p0x": float(hy.get("chosen_side_hit_rate_2p0x_mean", 0.0) - ul.get("chosen_side_hit_rate_2p0x_mean", 0.0)),
        "delta_mae_before_1p5x_median_pct": float(
            (hy.get("chosen_side_mae_before_1p5x_median_pct_median") or 0.0)
            - (ul.get("chosen_side_mae_before_1p5x_median_pct_median") or 0.0)
        ),
    }


def _make_conclusion(datasets: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    all_delta = _scenario_delta(datasets, "all_tracked")
    idx_delta = _scenario_delta(datasets, "indices_only")
    stk_delta = _scenario_delta(datasets, "stocks_only")
    bal3_delta = _scenario_delta(datasets, "balanced_ge3_tracked")
    bal5_delta = _scenario_delta(datasets, "balanced_ge5_tracked")

    if not all_delta.get("available"):
        return {
            "verdict": "INSUFFICIENT_COMPARE",
            "best_compare": "No aggregate compare available",
            "primary_lane": "all_tracked",
            "segment_deltas": {
                "all_tracked": all_delta,
                "indices_only": idx_delta,
                "stocks_only": stk_delta,
                "balanced_ge3_tracked": bal3_delta,
                "balanced_ge5_tracked": bal5_delta,
            },
            "note": "No clean aggregate compare was available on all_tracked.",
        }

    bal_delta = float(all_delta["delta_balanced_accuracy"])
    hit15_delta = float(all_delta["delta_hit_rate_1p5x"])
    hit20_delta = float(all_delta["delta_hit_rate_2p0x"])
    idx_bal = float(idx_delta["delta_balanced_accuracy"]) if idx_delta.get("available") else 0.0
    idx_hit15 = float(idx_delta["delta_hit_rate_1p5x"]) if idx_delta.get("available") else 0.0
    stk_bal = float(stk_delta["delta_balanced_accuracy"]) if stk_delta.get("available") else 0.0
    stk_hit15 = float(stk_delta["delta_hit_rate_1p5x"]) if stk_delta.get("available") else 0.0

    if bal_delta >= 0.05 and hit15_delta >= 0.05 and idx_bal >= 0.10 and idx_hit15 >= 0.05 and abs(stk_bal) <= 0.01:
        verdict = "SEGMENTED_KEEP_OVERLAY_FOR_INDICES"
        best_compare = "hybrid is the better default on indices; stocks remain unresolved"
        note = (
            "All-tracked and indices-only clearly improved with thin option overlay, while current stocks-only overlap stayed neutral. "
            "Best practical design is underlying-first with thin overlay retained for index execution."
        )
    elif bal_delta >= 0.02 and hit15_delta >= 0.03:
        verdict = "HYBRID_CLEARLY_BETTER"
        best_compare = "underlying_plus_thin_option_overlay beats underlying_only_native"
        note = "Thin option overlay materially improved side discrimination and buyer expansion metrics on the widest overlap lane."
    elif bal_delta > 0.0 or hit15_delta > 0.0 or hit20_delta > 0.0:
        verdict = "HYBRID_WEAKLY_BETTER"
        best_compare = "underlying_plus_thin_option_overlay weakly beats underlying_only_native"
        note = "Thin option overlay helped on the widest lane, but gains were not broad enough to treat as a universal rule."
    elif bal_delta <= -0.02 and hit15_delta <= -0.03 and hit20_delta <= -0.02:
        verdict = "UNDERLYING_ONLY_CLEARLY_BETTER"
        best_compare = "underlying_only_native beats underlying_plus_thin_option_overlay"
        note = "Option overlay introduced enough noise to reduce both side discrimination and buyer expansion metrics."
    elif bal_delta < 0.0 or hit15_delta < 0.0 or hit20_delta < 0.0:
        verdict = "UNDERLYING_ONLY_WEAKLY_BETTER"
        best_compare = "underlying_only_native weakly beats underlying_plus_thin_option_overlay"
        note = "Native underlying-only stayed cleaner; thin option overlay added more noise than edge."
    else:
        verdict = "MIXED"
        best_compare = "mixed"
        note = "Scenario tradeoff is mixed across pooled, balanced, and segment lanes."

    return {
        "verdict": verdict,
        "best_compare": best_compare,
        "primary_lane": "all_tracked",
        "delta_balanced_accuracy": bal_delta,
        "delta_hit_rate_1p5x": hit15_delta,
        "delta_hit_rate_2p0x": hit20_delta,
        "delta_mae_before_1p5x_median_pct": float(all_delta["delta_mae_before_1p5x_median_pct"]),
        "segment_deltas": {
            "all_tracked": all_delta,
            "indices_only": idx_delta,
            "stocks_only": stk_delta,
            "balanced_ge3_tracked": bal3_delta,
            "balanced_ge5_tracked": bal5_delta,
        },
        "note": note,
    }


def _markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Native Underlying vs Thin Option Overlay Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    cov = report.get("coverage", {}) or {}
    lines.append(
        f"- Coverage: events=`{cov.get('events')}` | dates=`{cov.get('date_min')} -> {cov.get('date_max')}` | symbols=`{cov.get('events_by_symbol')}`"
    )
    lines.append(f"- Primary lane: `{report.get('conclusion', {}).get('primary_lane')}`")
    lines.append("")
    for dataset_name in ("all_tracked", "balanced_ge3_tracked", "balanced_ge5_tracked", "indices_only", "stocks_only"):
        block = (report.get("datasets") or {}).get(dataset_name) or {}
        if not block:
            continue
        lines.append(f"## {dataset_name}")
        if block.get("error"):
            lines.append(f"- Error: `{block.get('error')}`")
            lines.append("")
            continue
        lines.append(f"- Label mix: `{block.get('label_mix')}`")
        sc = block.get("scenario_compare", {}) or {}
        for scenario in ("underlying_only_native", "underlying_plus_thin_option_overlay"):
            agg = ((sc.get(scenario) or {}).get("aggregate") or {})
            if not agg:
                continue
            lines.append(
                f"- `{scenario}`: bal_acc={agg.get('balanced_accuracy_mean'):.4f}, macro_f1={agg.get('macro_f1_mean'):.4f}, "
                f"chosen_side_hit_1.5x={agg.get('chosen_side_hit_rate_1p5x_mean'):.4f}, "
                f"chosen_side_hit_2.0x={agg.get('chosen_side_hit_rate_2p0x_mean'):.4f}, "
                f"ttm_1.5x_med={agg.get('chosen_side_median_minutes_to_1p5x_median')}, "
                f"mae_1.5x_med={agg.get('chosen_side_mae_before_1p5x_median_pct_median')}"
            )
        lines.append("")
    concl = report.get("conclusion", {}) or {}
    lines.append("## Conclusion")
    lines.append(f"- Verdict: `{concl.get('verdict')}`")
    lines.append(f"- Best compare: `{concl.get('best_compare')}`")
    lines.append(
        f"- Deltas: bal_acc={concl.get('delta_balanced_accuracy'):+.4f}, "
        f"hit_1.5x={concl.get('delta_hit_rate_1p5x'):+.4f}, "
        f"hit_2.0x={concl.get('delta_hit_rate_2p0x'):+.4f}"
    )
    seg = concl.get("segment_deltas", {}) or {}
    idx = seg.get("indices_only", {}) or {}
    stk = seg.get("stocks_only", {}) or {}
    if idx.get("available"):
        lines.append(
            f"- Indices delta: bal_acc={float(idx.get('delta_balanced_accuracy', 0.0)):+.4f}, "
            f"hit_1.5x={float(idx.get('delta_hit_rate_1p5x', 0.0)):+.4f}, "
            f"hit_2.0x={float(idx.get('delta_hit_rate_2p0x', 0.0)):+.4f}"
        )
    if stk.get("available"):
        lines.append(
            f"- Stocks delta: bal_acc={float(stk.get('delta_balanced_accuracy', 0.0)):+.4f}, "
            f"hit_1.5x={float(stk.get('delta_hit_rate_1p5x', 0.0)):+.4f}, "
            f"hit_2.0x={float(stk.get('delta_hit_rate_2p0x', 0.0)):+.4f}"
        )
    lines.append(f"- Note: `{concl.get('note')}`")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def run() -> Dict[str, Any]:
    frame = build_event_frame(TRACKED_SYMBOLS)
    symbol_dummies = pd.get_dummies(frame["symbol"], prefix="sym", dtype=float)
    frame = pd.concat([frame, symbol_dummies], axis=1)
    control_features = list(symbol_dummies.columns)
    use_cols = control_features + ALL_FEATURES
    frame = frame.loc[frame[use_cols].notna().all(axis=1)].copy().reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("Frame empty after feature filtering.")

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
    balanced_ge5_symbols = [str(sym) for sym, row in label_pivot.iterrows() if int(row["CE"]) >= 5 and int(row["PE"]) >= 5]

    datasets: Dict[str, Dict[str, Any]] = {}
    splits = {
        "all_tracked": frame,
        "balanced_ge3_tracked": frame.loc[frame["symbol"].isin(balanced_ge3_symbols)].copy().reset_index(drop=True),
        "balanced_ge5_tracked": frame.loc[frame["symbol"].isin(balanced_ge5_symbols)].copy().reset_index(drop=True),
        "indices_only": frame.loc[frame["symbol"].isin(INDEX_SYMBOLS)].copy().reset_index(drop=True),
        "stocks_only": frame.loc[frame["symbol"].isin(STOCK_SYMBOLS)].copy().reset_index(drop=True),
    }

    for name, subset in splits.items():
        if subset.empty:
            datasets[name] = {"dataset": name, "error": "Subset empty after filtering."}
            continue
        if subset["date"].nunique() < 8:
            datasets[name] = {"dataset": name, "error": f"Too few unique dates: {subset['date'].nunique()}"}
            continue
        block = _scenario_compare(subset, control_features=control_features, dataset_name=name)
        block["label_mix"] = _label_mix(subset)
        datasets[name] = block

    conclusion = _make_conclusion(datasets)

    return _jsonify(
        {
            "ok": True,
            "generated_at": datetime.now().isoformat(),
            "task": "Compare native underlying-only features against native underlying plus thin option overlay on the same buyer label universe.",
            "coverage": coverage,
            "balanced_ge3_symbols": balanced_ge3_symbols,
            "balanced_ge5_symbols": balanced_ge5_symbols,
            "datasets": datasets,
            "conclusion": conclusion,
        }
    )


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report = run()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOGS_DIR / f"native_underlying_vs_hybrid_research_{ts}.json"
    out_md = LOGS_DIR / f"native_underlying_vs_hybrid_research_{ts}.md"
    latest_json = LOGS_DIR / "native_underlying_vs_hybrid_research_latest.json"
    latest_md = LOGS_DIR / "native_underlying_vs_hybrid_research_latest.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    latest_md.write_text(_markdown(report), encoding="utf-8")
    print(str(out_json))
    print(str(out_md))


if __name__ == "__main__":
    main()
