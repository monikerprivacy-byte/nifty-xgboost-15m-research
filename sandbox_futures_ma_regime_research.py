#!/usr/bin/env python3
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import TimeSeriesSplit


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOGS_DIR = ROOT / "logs"
OHLC_ROOT = ROOT / "OhlcData"

SYMBOLS = ("NIFTY", "BANKNIFTY")
LABEL_TO_ID = {"CE": 0, "NEUTRAL": 1, "PE": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

OPTION_SOURCE_PRIORITY = {
    "dhan_api_1m_360d": 1,
    "dhan_api_1m_180d": 2,
    "upstox_api_1m_backfill_20260308_v2": 3,
    "upstox_api_1m": 4,
    "shadow_autobackfill_1m_start": 5,
    "HYBRID_UPSTOX_1M": 6,
}

BASE_FEATURES = [
    "fut_ret_1",
    "fut_ret_3",
    "fut_ret_6",
    "fut_ret_12",
    "fut_range_pct",
    "fut_range_3_pct",
    "fut_range_6_pct",
    "fut_vol_ratio_4",
    "fut_vol_ratio_16",
    "fut_oi_chg_1",
    "fut_oi_chg_4",
    "fut_oi_chg_16",
    "fut_day_ret_pct",
    "fut_day_range_pct",
    "minutes_from_open",
    "slot_sin",
    "slot_cos",
]

REGIME_NUMERIC_FEATURES = [
    "dist_close_ema50_pct",
    "dist_close_sma50_pct",
    "dist_close_ema200_pct",
    "dist_close_sma200_pct",
    "ema50_vs_ema200_pct",
    "sma50_vs_sma200_pct",
    "ema50_vs_sma50_pct",
    "ema50_slope_4_pct",
    "ema200_slope_4_pct",
    "sma50_slope_4_pct",
    "sma200_slope_4_pct",
    "regime_score",
]

REGIME_ONEHOT_FEATURES = ["state_bull", "state_bear", "state_neutral"]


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


def _safe_pct(num: float, den: float) -> float:
    if abs(float(den)) <= 1e-9:
        return 0.0
    return (float(num) / float(den)) * 100.0


def _safe_ratio(num: float, den: float) -> float:
    if abs(float(den)) <= 1e-9:
        return 0.0
    return float(num) / float(den)


def _source_rank_expr(column: str = "source") -> str:
    parts = ["CASE"]
    for src, rank in OPTION_SOURCE_PRIORITY.items():
        parts.append(f"WHEN {column} = '{src}' THEN {int(rank)}")
    parts.append("ELSE 99 END")
    return " ".join(parts)


def load_futures_15m() -> pd.DataFrame:
    files = [str(p) for p in OHLC_ROOT.rglob("ohlc_*.parquet") if p.is_file()]
    if not files:
        raise RuntimeError(f"No OhlcData parquet files found under {OHLC_ROOT}")

    con = duckdb.connect()
    q = """
    with raw as (
      select
        cast(Datetime as timestamp) as ts,
        upper(cast(Name as varchar)) as symbol,
        upper(cast(Symbol as varchar)) as contract_symbol,
        cast(Expiry as date) as expiry_date,
        cast(Open as double) as open,
        cast(High as double) as high,
        cast(Low as double) as low,
        cast(Close as double) as close,
        cast(Volume as double) as volume,
        cast(OI as double) as oi,
        filename,
        case
          when filename like '%/velocity_v2/live/1m/%' then 1
          when filename like '%/velocity_v2/live/15m/%' then 2
          else 9
        end as src_rank
      from read_parquet($files, filename=true)
      where upper(cast(Name as varchar)) in ('NIFTY', 'BANKNIFTY')
        and upper(cast(Type as varchar)) = 'FUT'
    ),
    dedup as (
      select *
      from (
        select *,
               row_number() over (
                 partition by symbol, contract_symbol, expiry_date, ts
                 order by src_rank asc, filename asc
               ) as rn
        from raw
      )
      where rn = 1
    ),
    bars as (
      select
        symbol,
        date_trunc('hour', ts) + cast(floor(date_part('minute', ts) / 15) as bigint) * interval 15 minute as bucket_ts,
        first(contract_symbol order by ts desc) as contract_symbol,
        first(expiry_date order by ts desc) as expiry_date,
        first(open order by ts) as open,
        max(high) as high,
        min(low) as low,
        last(close order by ts) as close,
        sum(coalesce(volume, 0.0)) as volume,
        last(oi order by ts) as oi
      from dedup
      group by 1, 2
    )
    select
      symbol,
      contract_symbol,
      expiry_date,
      cast(bucket_ts as timestamp) as bucket_ts,
      cast(bucket_ts + interval 14 minute as timestamp) as event_ts,
      cast(cast(bucket_ts as timestamp) as date) as date,
      open,
      high,
      low,
      close,
      volume,
      oi
    from bars
    order by symbol, bucket_ts
    """
    df = con.execute(q, {"files": files}).fetchdf()
    con.close()
    if df.empty:
        raise RuntimeError("No futures 15m bars built from OhlcData.")

    df["bucket_ts"] = pd.to_datetime(df["bucket_ts"])
    df["event_ts"] = pd.to_datetime(df["event_ts"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    hm = df["event_ts"].dt.hour * 60 + df["event_ts"].dt.minute
    return df.loc[(hm >= 9 * 60 + 44) & (hm <= 14 * 60 + 44)].copy().reset_index(drop=True)


def add_futures_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.sort_values(["symbol", "bucket_ts"]).reset_index(drop=True)
    out["day_open"] = out.groupby(["symbol", "date"])["open"].transform("first")
    out["day_high_so_far"] = out.groupby(["symbol", "date"])["high"].cummax()
    out["day_low_so_far"] = out.groupby(["symbol", "date"])["low"].cummin()
    out["minutes_from_open"] = (
        (out["event_ts"].dt.hour * 60 + out["event_ts"].dt.minute) - (9 * 60 + 15)
    ).astype(float)
    out["slot_angle"] = 2.0 * np.pi * out["minutes_from_open"] / 360.0
    out["slot_sin"] = np.sin(out["slot_angle"])
    out["slot_cos"] = np.cos(out["slot_angle"])

    for sym, idx in out.groupby("symbol").groups.items():
        part = out.loc[idx].copy()
        close = pd.to_numeric(part["close"], errors="coerce")
        high = pd.to_numeric(part["high"], errors="coerce")
        low = pd.to_numeric(part["low"], errors="coerce")
        volume = pd.to_numeric(part["volume"], errors="coerce").fillna(0.0)
        oi = pd.to_numeric(part["oi"], errors="coerce").ffill().fillna(0.0)

        out.loc[idx, "fut_ret_1"] = close.pct_change(1) * 100.0
        out.loc[idx, "fut_ret_3"] = close.pct_change(3) * 100.0
        out.loc[idx, "fut_ret_6"] = close.pct_change(6) * 100.0
        out.loc[idx, "fut_ret_12"] = close.pct_change(12) * 100.0
        out.loc[idx, "fut_range_pct"] = ((high - low) / close.replace(0, np.nan)) * 100.0
        out.loc[idx, "fut_range_3_pct"] = (
            (high.rolling(3, min_periods=1).max() - low.rolling(3, min_periods=1).min())
            / close.replace(0, np.nan)
        ) * 100.0
        out.loc[idx, "fut_range_6_pct"] = (
            (high.rolling(6, min_periods=1).max() - low.rolling(6, min_periods=1).min())
            / close.replace(0, np.nan)
        ) * 100.0
        out.loc[idx, "fut_vol_ratio_4"] = volume / (volume.shift(1).rolling(4, min_periods=2).mean() + 1e-9)
        out.loc[idx, "fut_vol_ratio_16"] = volume / (volume.shift(1).rolling(16, min_periods=4).mean() + 1e-9)
        out.loc[idx, "fut_oi_chg_1"] = oi.pct_change(1) * 100.0
        out.loc[idx, "fut_oi_chg_4"] = oi.pct_change(4) * 100.0
        out.loc[idx, "fut_oi_chg_16"] = oi.pct_change(16) * 100.0
        out.loc[idx, "fut_day_ret_pct"] = ((close / pd.to_numeric(part["day_open"], errors="coerce")) - 1.0) * 100.0
        out.loc[idx, "fut_day_range_pct"] = (
            (pd.to_numeric(part["day_high_so_far"], errors="coerce") - pd.to_numeric(part["day_low_so_far"], errors="coerce"))
            / pd.to_numeric(part["day_open"], errors="coerce").replace(0, np.nan)
        ) * 100.0

        ema50 = close.ewm(span=50, adjust=False, min_periods=50).mean()
        ema200 = close.ewm(span=200, adjust=False, min_periods=200).mean()
        sma50 = close.rolling(50, min_periods=50).mean()
        sma200 = close.rolling(200, min_periods=200).mean()

        out.loc[idx, "ema50"] = ema50
        out.loc[idx, "ema200"] = ema200
        out.loc[idx, "sma50"] = sma50
        out.loc[idx, "sma200"] = sma200
        out.loc[idx, "dist_close_ema50_pct"] = ((close / ema50) - 1.0) * 100.0
        out.loc[idx, "dist_close_sma50_pct"] = ((close / sma50) - 1.0) * 100.0
        out.loc[idx, "dist_close_ema200_pct"] = ((close / ema200) - 1.0) * 100.0
        out.loc[idx, "dist_close_sma200_pct"] = ((close / sma200) - 1.0) * 100.0
        out.loc[idx, "ema50_vs_ema200_pct"] = ((ema50 / ema200) - 1.0) * 100.0
        out.loc[idx, "sma50_vs_sma200_pct"] = ((sma50 / sma200) - 1.0) * 100.0
        out.loc[idx, "ema50_vs_sma50_pct"] = ((ema50 / sma50) - 1.0) * 100.0
        out.loc[idx, "ema50_slope_4_pct"] = ema50.pct_change(4) * 100.0
        out.loc[idx, "ema200_slope_4_pct"] = ema200.pct_change(4) * 100.0
        out.loc[idx, "sma50_slope_4_pct"] = sma50.pct_change(4) * 100.0
        out.loc[idx, "sma200_slope_4_pct"] = sma200.pct_change(4) * 100.0

    bull_score = (
        (out["dist_close_ema50_pct"] > 0).astype(float)
        + (out["dist_close_sma50_pct"] > 0).astype(float)
        + (out["ema50_vs_ema200_pct"] > 0).astype(float)
        + (out["sma50_vs_sma200_pct"] > 0).astype(float)
        + (out["ema50_slope_4_pct"] > 0).astype(float)
    )
    bear_score = (
        (out["dist_close_ema50_pct"] < 0).astype(float)
        + (out["dist_close_sma50_pct"] < 0).astype(float)
        + (out["ema50_vs_ema200_pct"] < 0).astype(float)
        + (out["sma50_vs_sma200_pct"] < 0).astype(float)
        + (out["ema50_slope_4_pct"] < 0).astype(float)
    )
    out["regime_score"] = bull_score - bear_score
    out["market_state"] = np.where(
        bull_score >= 4,
        "BULL",
        np.where(bear_score >= 4, "BEAR", "NEUTRAL"),
    )
    out["state_bull"] = (out["market_state"] == "BULL").astype(float)
    out["state_bear"] = (out["market_state"] == "BEAR").astype(float)
    out["state_neutral"] = (out["market_state"] == "NEUTRAL").astype(float)

    feature_cols = BASE_FEATURES + REGIME_NUMERIC_FEATURES + REGIME_ONEHOT_FEATURES
    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan)
    return out


def load_options_1m() -> pd.DataFrame:
    rank_expr = _source_rank_expr("source")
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
      where symbol in ('NIFTY', 'BANKNIFTY')
        and option_type in ('CE', 'PE')
        and lower(source) like '%1m%'
        and strike is not null
        and expiry_date is not null
        and close is not null
        and close > 0
        and high is not null
        and low is not null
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
        raise RuntimeError("No usable 1m option rows found in intraday_options_data.")
    df["ts"] = pd.to_datetime(df["ts"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    hm = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    return df.loc[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 29)].copy().reset_index(drop=True)


def _nearest_atm_row(
    side_df: pd.DataFrame,
    *,
    event_ts: pd.Timestamp,
    fut_px: float,
    event_day: date,
    max_gap_min: int = 2,
) -> Optional[pd.Series]:
    if side_df.empty:
        return None
    z = side_df.loc[side_df["expiry_date"] >= event_day].copy()
    if z.empty:
        return None
    z["delta_min"] = (z["ts"] - event_ts).abs().dt.total_seconds() / 60.0
    z = z.loc[z["delta_min"] <= float(max_gap_min)].copy()
    if z.empty:
        return None
    z["mny_abs"] = (z["strike"] - fut_px).abs() / (abs(float(fut_px)) + 1e-9)
    z = z.sort_values(
        ["expiry_date", "delta_min", "mny_abs", "vol", "oi"],
        ascending=[True, True, True, False, False],
    ).reset_index(drop=True)
    if z.empty:
        return None
    return z.iloc[0]


def _first_touch(
    path: pd.DataFrame,
    *,
    entry_ts: pd.Timestamp,
    entry_px: float,
    mult: float,
) -> Tuple[bool, Optional[float], Optional[pd.Timestamp]]:
    if path.empty or entry_px <= 0:
        return False, None, None
    p = path.loc[path["ts"] >= entry_ts].sort_values("ts").copy()
    if p.empty:
        return False, None, None
    hit = p.loc[p["high"] >= float(entry_px) * float(mult)]
    if hit.empty:
        return False, None, None
    t = pd.to_datetime(hit.iloc[0]["ts"])
    mins = float((t - entry_ts).total_seconds() / 60.0)
    return True, mins, t


def _mae_before(path: pd.DataFrame, *, entry_ts: pd.Timestamp, entry_px: float, until_ts: Optional[pd.Timestamp]) -> Optional[float]:
    if path.empty or entry_px <= 0:
        return None
    p = path.loc[path["ts"] >= entry_ts].sort_values("ts").copy()
    if p.empty:
        return None
    if until_ts is not None:
        p = p.loc[p["ts"] <= until_ts]
        if p.empty:
            return None
    min_low = float(pd.to_numeric(p["low"], errors="coerce").min())
    if not np.isfinite(min_low):
        return None
    return ((min_low / float(entry_px)) - 1.0) * 100.0


def _resolve_label(ce: Dict[str, Any], pe: Dict[str, Any]) -> str:
    ce_hit = int(ce.get("hit_1p5x", 0))
    pe_hit = int(pe.get("hit_1p5x", 0))
    if ce_hit and not pe_hit:
        return "CE"
    if pe_hit and not ce_hit:
        return "PE"
    if ce_hit and pe_hit:
        ce_t = ce.get("minutes_to_1p5x")
        pe_t = pe.get("minutes_to_1p5x")
        if ce_t is not None and pe_t is not None:
            if float(ce_t) < float(pe_t):
                return "CE"
            if float(pe_t) < float(ce_t):
                return "PE"
        ce_max = float(ce.get("max_multiplier", 0.0) or 0.0)
        pe_max = float(pe.get("max_multiplier", 0.0) or 0.0)
        if ce_max > pe_max:
            return "CE"
        if pe_max > ce_max:
            return "PE"
    return "NEUTRAL"


def build_event_frame(fut15: pd.DataFrame, options: pd.DataFrame) -> pd.DataFrame:
    option_groups: Dict[Tuple[str, date, str], pd.DataFrame] = {}
    contract_paths: Dict[Tuple[str, date, str, date, float], pd.DataFrame] = {}
    for key, grp in options.groupby(["symbol", "date", "option_type"], sort=False):
        option_groups[(str(key[0]), key[1], str(key[2]))] = grp.sort_values("ts").reset_index(drop=True)
    for key, grp in options.groupby(["symbol", "date", "option_type", "expiry_date", "strike"], sort=False):
        contract_paths[(str(key[0]), key[1], str(key[2]), key[3], float(key[4]))] = grp.sort_values("ts").reset_index(drop=True)

    rows: List[Dict[str, Any]] = []
    for _, r in fut15.iterrows():
        sym = str(r["symbol"])
        day = r["date"]
        event_ts = pd.Timestamp(r["event_ts"])
        fut_px = float(r["close"])
        ce_pool = option_groups.get((sym, day, "CE"))
        pe_pool = option_groups.get((sym, day, "PE"))
        if ce_pool is None or pe_pool is None:
            continue

        ce_row = _nearest_atm_row(ce_pool, event_ts=event_ts, fut_px=fut_px, event_day=day)
        pe_row = _nearest_atm_row(pe_pool, event_ts=event_ts, fut_px=fut_px, event_day=day)
        if ce_row is None or pe_row is None:
            continue

        side_payload: Dict[str, Dict[str, Any]] = {}
        for side, opt_row in (("CE", ce_row), ("PE", pe_row)):
            entry_px = float(opt_row["close"]) if float(opt_row["close"]) > 0 else float(opt_row["open"])
            key = (
                sym,
                day,
                side,
                opt_row["expiry_date"],
                float(opt_row["strike"]),
            )
            path = contract_paths.get(key)
            if path is None or entry_px <= 0:
                side_payload[side] = {}
                continue
            h15, m15, t15 = _first_touch(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, mult=1.5)
            h20, m20, t20 = _first_touch(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, mult=2.0)
            path_after = path.loc[path["ts"] >= pd.Timestamp(opt_row["ts"])].copy()
            max_mult = float(path_after["high"].max() / entry_px) if not path_after.empty else 0.0
            mae15 = _mae_before(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, until_ts=t15)
            side_payload[side] = {
                "entry_ts": pd.Timestamp(opt_row["ts"]),
                "entry_px": entry_px,
                "strike": float(opt_row["strike"]),
                "expiry_date": opt_row["expiry_date"],
                "hit_1p5x": int(h15),
                "hit_2p0x": int(h20),
                "minutes_to_1p5x": m15,
                "minutes_to_2p0x": m20,
                "mae_before_1p5x_pct": mae15,
                "max_multiplier": max_mult,
            }
        if not side_payload.get("CE") or not side_payload.get("PE"):
            continue
        label = _resolve_label(side_payload["CE"], side_payload["PE"])
        rows.append(
            {
                "symbol": sym,
                "date": day,
                "event_ts": event_ts,
                "bucket_ts": pd.Timestamp(r["bucket_ts"]),
                "market_state": str(r["market_state"]),
                "label": label,
                "label_id": LABEL_TO_ID[label],
                "ce_hit_1p5x": int(side_payload["CE"]["hit_1p5x"]),
                "pe_hit_1p5x": int(side_payload["PE"]["hit_1p5x"]),
                "ce_hit_2p0x": int(side_payload["CE"]["hit_2p0x"]),
                "pe_hit_2p0x": int(side_payload["PE"]["hit_2p0x"]),
                "ce_minutes_to_1p5x": side_payload["CE"]["minutes_to_1p5x"],
                "pe_minutes_to_1p5x": side_payload["PE"]["minutes_to_1p5x"],
                "ce_mae_before_1p5x_pct": side_payload["CE"]["mae_before_1p5x_pct"],
                "pe_mae_before_1p5x_pct": side_payload["PE"]["mae_before_1p5x_pct"],
                "ce_max_multiplier": side_payload["CE"]["max_multiplier"],
                "pe_max_multiplier": side_payload["PE"]["max_multiplier"],
                "ce_entry_px": side_payload["CE"]["entry_px"],
                "pe_entry_px": side_payload["PE"]["entry_px"],
                "ce_strike": side_payload["CE"]["strike"],
                "pe_strike": side_payload["PE"]["strike"],
                "ce_expiry": side_payload["CE"]["expiry_date"],
                "pe_expiry": side_payload["PE"]["expiry_date"],
            }
        )

    if not rows:
        raise RuntimeError("No event rows could be built from futures and options overlap.")
    event_df = pd.DataFrame(rows)
    fut_cols = ["symbol", "date", "event_ts"] + BASE_FEATURES + REGIME_NUMERIC_FEATURES + REGIME_ONEHOT_FEATURES + [
        "market_state",
        "contract_symbol",
        "expiry_date",
        "close",
    ]
    merged = event_df.merge(
        fut15[fut_cols],
        on=["symbol", "date", "event_ts", "market_state"],
        how="inner",
    )
    merged = merged.sort_values(["date", "symbol", "event_ts"]).reset_index(drop=True)
    feature_cols = BASE_FEATURES + REGIME_NUMERIC_FEATURES + REGIME_ONEHOT_FEATURES
    merged[feature_cols] = merged[feature_cols].replace([np.inf, -np.inf], np.nan)
    merged = merged.dropna(subset=feature_cols).reset_index(drop=True)
    return merged


def _state_mix(events: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sym, grp in events.groupby("symbol", sort=False):
        g = grp.copy()
        out[sym] = {
            "events": int(len(g)),
            "state_counts": {str(k): int(v) for k, v in g["market_state"].value_counts(dropna=False).to_dict().items()},
            "label_counts": {str(k): int(v) for k, v in g["label"].value_counts(dropna=False).to_dict().items()},
        }
    pooled = events.copy()
    out["ALL"] = {
        "events": int(len(pooled)),
        "state_counts": {str(k): int(v) for k, v in pooled["market_state"].value_counts(dropna=False).to_dict().items()},
        "label_counts": {str(k): int(v) for k, v in pooled["label"].value_counts(dropna=False).to_dict().items()},
    }
    state_label = (
        events.groupby(["symbol", "market_state", "label"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["symbol", "market_state", "label"])
    )
    out["state_label_mix"] = _jsonify(state_label.to_dict(orient="records"))
    return out


def _model_factory() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=220,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=6,
        subsample=0.90,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=42,
        eval_metric="mlogloss",
        tree_method="hist",
    )


def _predict_regime_rule(state_series: pd.Series) -> np.ndarray:
    return np.asarray(
        [
            LABEL_TO_ID["CE"] if s == "BULL" else LABEL_TO_ID["PE"] if s == "BEAR" else LABEL_TO_ID["NEUTRAL"]
            for s in state_series.astype(str).tolist()
        ],
        dtype=np.int64,
    )


def _fit_predict_specialists(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> np.ndarray:
    preds = np.full(len(test_df), LABEL_TO_ID["NEUTRAL"], dtype=np.int64)
    global_majority = int(train_df["label_id"].mode().iloc[0])
    for state in ("BULL", "BEAR", "NEUTRAL"):
        tr = train_df.loc[train_df["market_state"] == state].copy()
        te_idx = test_df.index[test_df["market_state"] == state].tolist()
        if not te_idx:
            continue
        if len(tr) < 30 or tr["label_id"].nunique() < 2:
            if len(tr) > 0:
                state_majority = int(tr["label_id"].mode().iloc[0])
            else:
                state_majority = global_majority
            preds[test_df.index.get_indexer(te_idx)] = state_majority
            continue
        model = _model_factory()
        y_raw = tr["label_id"].to_numpy(dtype=np.int64)
        classes = np.asarray(sorted(np.unique(y_raw)), dtype=np.int64)
        if len(classes) < 2:
            preds[test_df.index.get_indexer(te_idx)] = int(classes[0]) if len(classes) else global_majority
            continue
        class_to_local = {int(c): i for i, c in enumerate(classes.tolist())}
        y_local = np.asarray([class_to_local[int(v)] for v in y_raw], dtype=np.int64)
        model.set_params(num_class=int(len(classes)))
        model.fit(tr[list(feature_cols)].to_numpy(dtype=np.float32), y_local)
        proba = model.predict_proba(test_df.loc[te_idx, list(feature_cols)].to_numpy(dtype=np.float32))
        pred_local = np.asarray(np.argmax(proba, axis=1), dtype=np.int64)
        pred = np.asarray([int(classes[int(v)]) for v in pred_local], dtype=np.int64)
        preds[test_df.index.get_indexer(te_idx)] = pred
    return preds


def _fit_predict_global_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> np.ndarray:
    y_raw = train_df["label_id"].to_numpy(dtype=np.int64)
    classes = np.asarray(sorted(np.unique(y_raw)), dtype=np.int64)
    if len(classes) == 0:
        return np.full(len(test_df), LABEL_TO_ID["NEUTRAL"], dtype=np.int64)
    if len(classes) == 1:
        return np.full(len(test_df), int(classes[0]), dtype=np.int64)

    class_to_local = {int(c): i for i, c in enumerate(classes.tolist())}
    y_local = np.asarray([class_to_local[int(v)] for v in y_raw], dtype=np.int64)
    model = _model_factory()
    model.set_params(num_class=int(len(classes)))
    model.fit(
        train_df[list(feature_cols)].to_numpy(dtype=np.float32),
        y_local,
    )
    proba = model.predict_proba(test_df[list(feature_cols)].to_numpy(dtype=np.float32))
    pred_local = np.asarray(np.argmax(proba, axis=1), dtype=np.int64)
    return np.asarray([int(classes[int(v)]) for v in pred_local], dtype=np.int64)


def _evaluate_predictions(df: pd.DataFrame, pred_ids: np.ndarray) -> Dict[str, Any]:
    y_true = df["label_id"].to_numpy(dtype=np.int64)
    pred_ids = np.asarray(pred_ids, dtype=np.int64)
    pred_labels = [ID_TO_LABEL[int(x)] for x in pred_ids]
    true_labels = [ID_TO_LABEL[int(x)] for x in y_true]

    out: Dict[str, Any] = {
        "events": int(len(df)),
        "accuracy": float(accuracy_score(y_true, pred_ids)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred_ids)),
        "macro_f1": float(f1_score(y_true, pred_ids, average="macro")),
        "pred_label_counts": {str(k): int(v) for k, v in pd.Series(pred_labels).value_counts().to_dict().items()},
        "true_label_counts": {str(k): int(v) for k, v in pd.Series(true_labels).value_counts().to_dict().items()},
    }

    non_neutral_truth = df["label"] != "NEUTRAL"
    if bool(non_neutral_truth.any()):
        out["accuracy_on_non_neutral_truth"] = float(
            accuracy_score(
                df.loc[non_neutral_truth, "label_id"].to_numpy(dtype=np.int64),
                pred_ids[non_neutral_truth.to_numpy()],
            )
        )
    else:
        out["accuracy_on_non_neutral_truth"] = None

    trade_mask = np.asarray([lbl in {"CE", "PE"} for lbl in pred_labels], dtype=bool)
    out["trade_rate"] = float(np.mean(trade_mask.astype(np.float64))) if len(trade_mask) else 0.0
    if trade_mask.any():
        trades = df.loc[trade_mask].copy()
        chosen_label = np.asarray(pred_labels, dtype=object)[trade_mask]
        hit15: List[int] = []
        hit20: List[int] = []
        t15: List[float] = []
        mae15: List[float] = []
        for idx, row in trades.iterrows():
            pick = chosen_label[list(trades.index).index(idx)]
            if pick == "CE":
                hit15.append(int(row["ce_hit_1p5x"]))
                hit20.append(int(row["ce_hit_2p0x"]))
                if pd.notna(row["ce_minutes_to_1p5x"]):
                    t15.append(float(row["ce_minutes_to_1p5x"]))
                if pd.notna(row["ce_mae_before_1p5x_pct"]):
                    mae15.append(float(row["ce_mae_before_1p5x_pct"]))
            elif pick == "PE":
                hit15.append(int(row["pe_hit_1p5x"]))
                hit20.append(int(row["pe_hit_2p0x"]))
                if pd.notna(row["pe_minutes_to_1p5x"]):
                    t15.append(float(row["pe_minutes_to_1p5x"]))
                if pd.notna(row["pe_mae_before_1p5x_pct"]):
                    mae15.append(float(row["pe_mae_before_1p5x_pct"]))
        out["trade_hit_rate_1p5x"] = float(np.mean(np.asarray(hit15, dtype=np.float64))) if hit15 else 0.0
        out["trade_hit_rate_2p0x"] = float(np.mean(np.asarray(hit20, dtype=np.float64))) if hit20 else 0.0
        out["trade_median_minutes_to_1p5x"] = float(np.median(np.asarray(t15, dtype=np.float64))) if t15 else None
        out["trade_mae_before_1p5x_median_pct"] = float(np.median(np.asarray(mae15, dtype=np.float64))) if mae15 else None
        out["trade_accuracy"] = float(np.mean((trades["label"].to_numpy(dtype=object) == chosen_label).astype(np.float64)))
    else:
        out["trade_hit_rate_1p5x"] = 0.0
        out["trade_hit_rate_2p0x"] = 0.0
        out["trade_median_minutes_to_1p5x"] = None
        out["trade_mae_before_1p5x_median_pct"] = None
        out["trade_accuracy"] = None
    return out


def run_models(events: pd.DataFrame) -> Dict[str, Any]:
    unique_dates = np.asarray(sorted(pd.Series(events["date"]).drop_duplicates().tolist()))
    if len(unique_dates) < 24:
        raise RuntimeError(f"Not enough dates for time-series evaluation: {len(unique_dates)}")
    tscv = TimeSeriesSplit(n_splits=4)
    scenarios = {
        "baseline_no_regime": {"feature_cols": BASE_FEATURES, "mode": "global_model"},
        "regime_rule_only": {"feature_cols": [], "mode": "rule"},
        "baseline_plus_regime_features": {
            "feature_cols": BASE_FEATURES + REGIME_NUMERIC_FEATURES + REGIME_ONEHOT_FEATURES,
            "mode": "global_model",
        },
        "regime_specialist_models": {"feature_cols": BASE_FEATURES, "mode": "specialists"},
    }

    fold_store: Dict[str, List[FoldResult]] = {k: [] for k in scenarios}
    pooled_predictions: Dict[str, List[pd.DataFrame]] = {k: [] for k in scenarios}

    for fold_id, (train_idx, test_idx) in enumerate(tscv.split(unique_dates), start=1):
        train_dates = set(unique_dates[train_idx].tolist())
        test_dates = set(unique_dates[test_idx].tolist())
        train_df = events.loc[events["date"].isin(train_dates)].copy().reset_index(drop=True)
        test_df = events.loc[events["date"].isin(test_dates)].copy().reset_index(drop=True)
        if train_df.empty or test_df.empty:
            continue

        for name, cfg in scenarios.items():
            mode = str(cfg["mode"])
            if mode == "rule":
                pred = _predict_regime_rule(test_df["market_state"])
            elif mode == "specialists":
                pred = _fit_predict_specialists(train_df, test_df, cfg["feature_cols"])
            else:
                pred = _fit_predict_global_model(train_df, test_df, cfg["feature_cols"])

            metrics = _evaluate_predictions(test_df, pred)
            fold_store[name].append(
                FoldResult(
                    train_dates=(str(min(train_dates)), str(max(train_dates))),
                    test_dates=(str(min(test_dates)), str(max(test_dates))),
                    metrics=metrics,
                )
            )
            pred_df = test_df[["symbol", "date", "event_ts", "market_state", "label"]].copy()
            pred_df["pred_label"] = [ID_TO_LABEL[int(x)] for x in pred]
            pred_df["scenario"] = name
            pooled_predictions[name].append(pred_df)

    summary: Dict[str, Any] = {}
    for name, folds in fold_store.items():
        if not folds:
            summary[name] = {"folds": [], "aggregate": {}}
            continue
        frame = pd.DataFrame([f.metrics for f in folds])
        agg = {
            "folds": int(len(folds)),
            "accuracy_mean": float(frame["accuracy"].mean()),
            "accuracy_std": float(frame["accuracy"].std(ddof=0)),
            "balanced_accuracy_mean": float(frame["balanced_accuracy"].mean()),
            "macro_f1_mean": float(frame["macro_f1"].mean()),
            "trade_rate_mean": float(frame["trade_rate"].mean()),
            "trade_accuracy_mean": float(frame["trade_accuracy"].dropna().mean()) if frame["trade_accuracy"].notna().any() else None,
            "trade_hit_rate_1p5x_mean": float(frame["trade_hit_rate_1p5x"].mean()),
            "trade_hit_rate_2p0x_mean": float(frame["trade_hit_rate_2p0x"].mean()),
            "trade_median_minutes_to_1p5x_median": float(frame["trade_median_minutes_to_1p5x"].dropna().median()) if frame["trade_median_minutes_to_1p5x"].notna().any() else None,
            "trade_mae_before_1p5x_median_pct_median": float(frame["trade_mae_before_1p5x_median_pct"].dropna().median()) if frame["trade_mae_before_1p5x_median_pct"].notna().any() else None,
        }
        by_symbol: Dict[str, Any] = {}
        if pooled_predictions[name]:
            pred_df = pd.concat(pooled_predictions[name], ignore_index=True)
            merged = pred_df.merge(
                events[
                    [
                        "symbol",
                        "date",
                        "event_ts",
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
                ],
                on=["symbol", "date", "event_ts"],
                how="left",
            )
            for sym, grp in merged.groupby("symbol", sort=False):
                pred_ids = np.asarray([LABEL_TO_ID[x] for x in grp["pred_label"].astype(str).tolist()], dtype=np.int64)
                by_symbol[str(sym)] = _evaluate_predictions(grp, pred_ids)
        summary[name] = {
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
    return summary


def _markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Futures MA Regime Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    cov = report.get("coverage", {}) or {}
    lines.append(
        f"- Coverage: events=`{cov.get('events')}` | dates=`{cov.get('date_min')} -> {cov.get('date_max')}` | symbols=`{cov.get('symbols')}`"
    )
    lines.append(
        f"- Futures overlap days: `NIFTY={cov.get('fut_overlap_days', {}).get('NIFTY')}` | "
        f"`BANKNIFTY={cov.get('fut_overlap_days', {}).get('BANKNIFTY')}`"
    )
    lines.append("")
    lines.append("## Regime Mix")
    mix = report.get("state_mix", {}) or {}
    for sym in ("NIFTY", "BANKNIFTY", "ALL"):
        block = mix.get(sym, {}) or {}
        if not block:
            continue
        lines.append(
            f"- `{sym}`: events={block.get('events')} | states={block.get('state_counts')} | labels={block.get('label_counts')}"
        )
    lines.append("")
    lines.append("## Scenario Compare")
    models = report.get("model_compare", {}) or {}
    baseline = ((models.get("baseline_no_regime") or {}).get("aggregate") or {})
    for name in (
        "regime_rule_only",
        "baseline_no_regime",
        "baseline_plus_regime_features",
        "regime_specialist_models",
    ):
        agg = ((models.get(name) or {}).get("aggregate") or {})
        if not agg:
            continue
        delta_bal = None
        delta_hit = None
        if baseline and name != "baseline_no_regime":
            delta_bal = float(agg.get("balanced_accuracy_mean", 0.0) - baseline.get("balanced_accuracy_mean", 0.0))
            delta_hit = float(agg.get("trade_hit_rate_1p5x_mean", 0.0) - baseline.get("trade_hit_rate_1p5x_mean", 0.0))
        lines.append(
            f"- `{name}`: bal_acc={agg.get('balanced_accuracy_mean'):.4f}, macro_f1={agg.get('macro_f1_mean'):.4f}, "
            f"trade_rate={agg.get('trade_rate_mean'):.4f}, trade_hit_1.5x={agg.get('trade_hit_rate_1p5x_mean'):.4f}, "
            f"trade_hit_2.0x={agg.get('trade_hit_rate_2p0x_mean'):.4f}, trade_ttm_1.5x_med={agg.get('trade_median_minutes_to_1p5x_median')}"
            + (
                f", delta_bal_vs_baseline={delta_bal:+.4f}, delta_hit1.5_vs_baseline={delta_hit:+.4f}"
                if delta_bal is not None and delta_hit is not None
                else ""
            )
        )
    lines.append("")
    conc = report.get("conclusion", {}) or {}
    lines.append("## Conclusion")
    lines.append(f"- Verdict: `{conc.get('verdict')}`")
    lines.append(f"- Best scenario by balanced accuracy: `{conc.get('best_balanced_accuracy_scenario')}`")
    lines.append(f"- Best scenario by buyer 1.5x precision: `{conc.get('best_trade_hit_1p5x_scenario')}`")
    lines.append(f"- Note: `{conc.get('note')}`")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def run() -> Dict[str, Any]:
    fut15 = add_futures_features(load_futures_15m())
    options = load_options_1m()
    events = build_event_frame(fut15, options)

    feature_needed = BASE_FEATURES + REGIME_NUMERIC_FEATURES + REGIME_ONEHOT_FEATURES
    warmup = events[feature_needed].notna().all(axis=1)
    events = events.loc[warmup].copy().reset_index(drop=True)
    if events.empty:
        raise RuntimeError("Event frame became empty after feature warmup filtering.")

    coverage = {
        "events": int(len(events)),
        "date_min": str(events["date"].min()),
        "date_max": str(events["date"].max()),
        "symbols": int(events["symbol"].nunique()),
        "events_by_symbol": {str(k): int(v) for k, v in events["symbol"].value_counts().to_dict().items()},
        "fut_overlap_days": {
            str(sym): int(events.loc[events["symbol"] == sym, "date"].nunique()) for sym in SYMBOLS
        },
    }
    state_mix = _state_mix(events)
    model_compare = run_models(events)

    baseline = ((model_compare.get("baseline_no_regime") or {}).get("aggregate") or {})
    best_bal_scenario = None
    best_bal = -1.0
    best_hit_scenario = None
    best_hit = -1.0
    for name, payload in model_compare.items():
        agg = (payload or {}).get("aggregate") or {}
        bal = float(agg.get("balanced_accuracy_mean", -1.0) or -1.0)
        hit = float(agg.get("trade_hit_rate_1p5x_mean", -1.0) or -1.0)
        if bal > best_bal:
            best_bal = bal
            best_bal_scenario = name
        if hit > best_hit:
            best_hit = hit
            best_hit_scenario = name

    verdict = "NO_CLEAR_EDGE"
    note = "Regime-aware idea needs stronger evidence before replacing current non-regime baseline."
    if baseline:
        bal_delta = float(
            ((model_compare.get("baseline_plus_regime_features") or {}).get("aggregate") or {}).get("balanced_accuracy_mean", 0.0)
            - baseline.get("balanced_accuracy_mean", 0.0)
        )
        hit_delta = float(
            ((model_compare.get("baseline_plus_regime_features") or {}).get("aggregate") or {}).get("trade_hit_rate_1p5x_mean", 0.0)
            - baseline.get("trade_hit_rate_1p5x_mean", 0.0)
        )
        spec_bal_delta = float(
            ((model_compare.get("regime_specialist_models") or {}).get("aggregate") or {}).get("balanced_accuracy_mean", 0.0)
            - baseline.get("balanced_accuracy_mean", 0.0)
        )
        spec_hit_delta = float(
            ((model_compare.get("regime_specialist_models") or {}).get("aggregate") or {}).get("trade_hit_rate_1p5x_mean", 0.0)
            - baseline.get("trade_hit_rate_1p5x_mean", 0.0)
        )
        if (bal_delta >= 0.02 and hit_delta >= 0.03) or (spec_bal_delta >= 0.02 and spec_hit_delta >= 0.03):
            verdict = "REGIME_EDGE_PRESENT"
            note = "MA-regime conditioning showed meaningful uplift vs the same baseline feature set."
        elif (bal_delta > 0.0 or spec_bal_delta > 0.0 or hit_delta > 0.0 or spec_hit_delta > 0.0):
            verdict = "REGIME_EDGE_WEAK"
            note = "Some uplift exists, but not strong enough yet to call it a clear production-facing advantage."

    return {
        "ok": True,
        "generated_at": datetime.now().isoformat(),
        "task": "Research whether futures 50/200 EMA/SMA bull-bear-neutral regime improves side-selection accuracy and buyer-side contract outcomes.",
        "coverage": coverage,
        "state_mix": state_mix,
        "model_compare": model_compare,
        "conclusion": {
            "verdict": verdict,
            "best_balanced_accuracy_scenario": best_bal_scenario,
            "best_trade_hit_1p5x_scenario": best_hit_scenario,
            "note": note,
        },
    }


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report = run()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOGS_DIR / f"futures_ma_regime_research_{ts}.json"
    out_md = LOGS_DIR / f"futures_ma_regime_research_{ts}.md"
    latest_json = LOGS_DIR / "futures_ma_regime_research_latest.json"
    latest_md = LOGS_DIR / "futures_ma_regime_research_latest.md"
    blob = json.dumps(_jsonify(report), ensure_ascii=True, indent=2)
    out_json.write_text(blob, encoding="utf-8")
    latest_json.write_text(blob, encoding="utf-8")
    md = _markdown(report)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")
    print(f"REPORT_JSON={out_json}")
    print(f"REPORT_MD={out_md}")
    print(f"LATEST_JSON={latest_json}")
    print(f"LATEST_MD={latest_md}")
    print(f"OK={report.get('ok')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
