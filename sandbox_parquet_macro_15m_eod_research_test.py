#!/usr/bin/env python3
"""
Parquet-first macro research + test:
- Uses only parquet_mirror intraday + eod data.
- Rebuilds strict 15m pair dataset.
- Derives deep findings from 15m microstructure + EOD regime context.
- Runs baseline (15m-only) vs macro-gated (15m+EOD) test.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
INTRADAY_DIR = ROOT / "data" / "parquet_mirror" / "intraday"
EOD_DIR = ROOT / "data" / "parquet_mirror" / "eod"

# 8 stocks + 2 index primary universe lock.
PRIMARY_SYMBOLS = [
    "NIFTY",
    "BANKNIFTY",
    "AXISBANK",
    "ICICIBANK",
    "HDFCBANK",
    "SBIN",
    "RELIANCE",
    "BAJFINANCE",
    "BHARTIARTL",
    "KOTAKBANK",
]

FORWARD_BARS = 2


@dataclass
class CandidateResult:
    name: str
    objective: float
    metrics: Dict[str, float]
    params: Dict[str, Any]


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(x: Any, d: int = 4) -> Any:
    try:
        if x is None:
            return None
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return None
        return round(v, d)
    except Exception:
        return x


def _metrics(signal: np.ndarray, y_spike: np.ndarray) -> Dict[str, float]:
    n = int(len(signal))
    big = int(np.sum(y_spike == 1))
    non_big = int(np.sum(y_spike == 0))
    sig = int(np.sum(signal))
    hit_big = int(np.sum(signal & (y_spike == 1)))
    hit_non_big = int(np.sum(signal & (y_spike == 0)))
    signal_rate = float(sig / n) if n > 0 else 0.0
    big_capture = float(hit_big / big) if big > 0 else 0.0
    noise_rate = float(hit_non_big / non_big) if non_big > 0 else 0.0
    precision = float(hit_big / sig) if sig > 0 else 0.0
    return {
        "rows": float(n),
        "signals": float(sig),
        "signal_rate": signal_rate,
        "big_rows": float(big),
        "non_big_rows": float(non_big),
        "big_capture": big_capture,
        "noise_rate": noise_rate,
        "spike_precision": precision,
    }


def _objective(m: Dict[str, float]) -> float:
    # Capture-first objective with explicit noise penalty.
    return float(m["big_capture"] - (0.70 * m["noise_rate"]))


def _load_intraday_pair_df(symbols: List[str]) -> pd.DataFrame:
    files = sorted(str(p) for p in INTRADAY_DIR.glob("*.parquet"))
    if not files:
        raise RuntimeError(f"No intraday parquet files in {INTRADAY_DIR}")

    con = duckdb.connect()
    sym_sql = ",".join([f"'{str(s).upper().strip()}'" for s in symbols if str(s).strip()])
    q = f"""
    WITH raw AS (
      SELECT
        UPPER(symbol) AS symbol,
        CAST(strike AS DOUBLE) AS strike,
        UPPER(option_type) AS option_type,
        CAST(expiry_date AS DATE) AS expiry_date,
        CAST(date AS DATE) AS trade_date,
        CAST(ts AS TIMESTAMP) AS ts,
        CAST(open AS DOUBLE) AS open,
        CAST(high AS DOUBLE) AS high,
        CAST(low AS DOUBLE) AS low,
        CAST(close AS DOUBLE) AS close,
        CAST(vol AS DOUBLE) AS vol,
        CAST(oi AS DOUBLE) AS oi,
        CAST(underlying_price AS DOUBLE) AS underlying_price
      FROM read_parquet($files)
      WHERE UPPER(symbol) IN ({sym_sql})
        AND UPPER(COALESCE(option_type, '')) IN ('CE', 'PE')
        AND (EXTRACT(hour FROM CAST(ts AS TIMESTAMP))*60 + EXTRACT(minute FROM CAST(ts AS TIMESTAMP))) BETWEEN 555 AND 930
    ),
    bars15 AS (
      SELECT
        symbol,
        strike,
        option_type,
        expiry_date,
        trade_date,
        DATE_TRUNC('hour', ts)
          + CAST(FLOOR(EXTRACT(minute FROM ts)/15) AS INT) * INTERVAL '15 minute' AS ts15,
        ts,
        open, high, low, close, vol, oi, underlying_price
      FROM raw
    ),
    agg15 AS (
      SELECT
        symbol, strike, option_type, expiry_date, trade_date, CAST(ts15 AS TIMESTAMP) AS ts,
        FIRST(open ORDER BY ts) AS open,
        MAX(high) AS high,
        MIN(low) AS low,
        LAST(close ORDER BY ts) AS close,
        SUM(COALESCE(vol, 0.0)) AS vol,
        LAST(oi ORDER BY ts) AS oi,
        LAST(underlying_price ORDER BY ts) AS underlying_price
      FROM bars15
      GROUP BY 1,2,3,4,5,6
    ),
    pair15 AS (
      SELECT
        symbol, trade_date, ts, strike, expiry_date,
        MAX(CASE WHEN option_type='CE' THEN open END) AS ce_open,
        MAX(CASE WHEN option_type='CE' THEN high END) AS ce_high,
        MAX(CASE WHEN option_type='CE' THEN low END) AS ce_low,
        MAX(CASE WHEN option_type='CE' THEN close END) AS ce_close,
        SUM(CASE WHEN option_type='CE' THEN COALESCE(vol, 0.0) ELSE 0.0 END) AS ce_vol,
        MAX(CASE WHEN option_type='PE' THEN open END) AS pe_open,
        MAX(CASE WHEN option_type='PE' THEN high END) AS pe_high,
        MAX(CASE WHEN option_type='PE' THEN low END) AS pe_low,
        MAX(CASE WHEN option_type='PE' THEN close END) AS pe_close,
        SUM(CASE WHEN option_type='PE' THEN COALESCE(vol, 0.0) ELSE 0.0 END) AS pe_vol,
        AVG(underlying_price) AS underlying_price
      FROM agg15
      GROUP BY 1,2,3,4,5
    )
    SELECT *
    FROM pair15
    WHERE ce_close IS NOT NULL
      AND pe_close IS NOT NULL
      AND ce_close > 0
      AND pe_close > 0
      AND ce_open > 0
      AND pe_open > 0
    ORDER BY symbol, trade_date, ts, expiry_date, strike
    """
    df = con.execute(q, {"files": files}).fetchdf()
    if df.empty:
        raise RuntimeError("Intraday pair dataframe is empty")

    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["ts"] = pd.to_datetime(df["ts"])

    # strict 15m alignment gate
    aligned = (df["ts"].dt.minute % 15 == 0) & (df["ts"].dt.second == 0)
    df = df.loc[aligned].copy()
    if df.empty:
        raise RuntimeError("Intraday pair dataframe empty after 15m alignment gate")
    return df


def _load_eod_regime_df(symbols: List[str]) -> pd.DataFrame:
    files = sorted(str(p) for p in EOD_DIR.glob("*.parquet"))
    if not files:
        raise RuntimeError(f"No EOD parquet files in {EOD_DIR}")

    con = duckdb.connect()
    sym_sql = ",".join([f"'{str(s).upper().strip()}'" for s in symbols if str(s).strip()])
    q = f"""
    WITH raw AS (
      SELECT
        CAST(date AS DATE) AS trade_date,
        UPPER(symbol) AS symbol,
        UPPER(option_type) AS option_type,
        CAST(open AS DOUBLE) AS open,
        CAST(high AS DOUBLE) AS high,
        CAST(low AS DOUBLE) AS low,
        CAST(close AS DOUBLE) AS close,
        CAST(vol AS DOUBLE) AS vol
      FROM read_parquet($files)
      WHERE UPPER(symbol) IN ({sym_sql})
        AND UPPER(COALESCE(option_type, '')) IN ('CE', 'PE')
    )
    SELECT
      trade_date,
      symbol,
      SUM(CASE WHEN option_type='CE' THEN COALESCE(vol,0.0) ELSE 0.0 END) AS ce_vol,
      SUM(CASE WHEN option_type='PE' THEN COALESCE(vol,0.0) ELSE 0.0 END) AS pe_vol,
      SUM(COALESCE(vol,0.0)) AS total_vol,
      MEDIAN((high-low)/NULLIF(open,0.0)*100.0) AS chain_range_pct,
      MEDIAN(ABS(close-open)/NULLIF(open,0.0)*100.0) AS chain_body_pct
    FROM raw
    WHERE open > 0
    GROUP BY 1,2
    ORDER BY symbol, trade_date
    """
    eod = con.execute(q, {"files": files}).fetchdf()
    if eod.empty:
        raise RuntimeError("EOD regime dataframe is empty")

    eod["trade_date"] = pd.to_datetime(eod["trade_date"]).dt.date
    eod["flow_imbalance"] = (eod["ce_vol"] - eod["pe_vol"]) / (eod["total_vol"] + 1.0)
    eod["abs_imbalance"] = eod["flow_imbalance"].abs()

    out_parts: List[pd.DataFrame] = []
    for sym, g in eod.groupby("symbol", sort=True):
        g = g.sort_values("trade_date").copy()
        g["prev_range"] = g["chain_range_pct"].shift(1)
        g["prev_body"] = g["chain_body_pct"].shift(1)
        g["prev_vol"] = g["total_vol"].shift(1)
        g["prev_abs_imb"] = g["abs_imbalance"].shift(1)
        g["range_q30"] = g["prev_range"].rolling(30, min_periods=12).quantile(0.30)
        g["body_q30"] = g["prev_body"].rolling(30, min_periods=12).quantile(0.30)
        g["vol_q70"] = g["prev_vol"].rolling(30, min_periods=12).quantile(0.70)
        g["imb_q70"] = g["prev_abs_imb"].rolling(30, min_periods=12).quantile(0.70)
        g["eod_compression_flag"] = (g["prev_range"] <= g["range_q30"]) & (g["prev_body"] <= g["body_q30"])
        g["eod_trend_active_flag"] = (g["prev_vol"] >= g["vol_q70"]) | (g["prev_abs_imb"] >= g["imb_q70"])
        g["eod_regime_flag"] = (g["eod_compression_flag"] | g["eod_trend_active_flag"]).fillna(False)
        g["eod_bias"] = np.sign(g["flow_imbalance"].shift(1)).fillna(0.0)
        out_parts.append(g)
    out = pd.concat(out_parts, ignore_index=True)
    return out[
        [
            "trade_date",
            "symbol",
            "eod_regime_flag",
            "eod_compression_flag",
            "eod_trend_active_flag",
            "eod_bias",
            "abs_imbalance",
        ]
    ].copy()


def _build_feature_panel(pair: pd.DataFrame, eod: pd.DataFrame) -> pd.DataFrame:
    df = pair.copy()
    df["premium"] = df["ce_close"] + df["pe_close"]
    df["ce_range_pct"] = (df["ce_high"] - df["ce_low"]) / (df["ce_open"].abs() + 1e-9) * 100.0
    df["pe_range_pct"] = (df["pe_high"] - df["pe_low"]) / (df["pe_open"].abs() + 1e-9) * 100.0
    df["pair_range_pct"] = (df["ce_range_pct"] + df["pe_range_pct"]) / 2.0

    ce_rng = (df["ce_high"] - df["ce_low"]).abs() + 1e-9
    pe_rng = (df["pe_high"] - df["pe_low"]).abs() + 1e-9
    df["ce_close_loc"] = (df["ce_close"] - df["ce_low"]) / ce_rng
    df["pe_close_loc"] = (df["pe_close"] - df["pe_low"]) / pe_rng
    df["pressure"] = (df["ce_close_loc"] - 0.5).abs() + (df["pe_close_loc"] - 0.5).abs()
    df["pair_vol"] = df["ce_vol"] + df["pe_vol"]

    out_parts: List[pd.DataFrame] = []
    for (sym, day), g in df.groupby(["symbol", "trade_date"], sort=True):
        g = g.sort_values("ts").copy()
        g["premium_ret_1"] = (g["premium"] / g["premium"].shift(1) - 1.0) * 100.0
        g["rv5"] = g["premium_ret_1"].rolling(5, min_periods=3).std()
        g["rv5_ma30"] = g["rv5"].rolling(30, min_periods=10).mean()
        g["rv5_sd30"] = g["rv5"].rolling(30, min_periods=10).std()
        g["rv5_z"] = (g["rv5"] - g["rv5_ma30"]) / (g["rv5_sd30"] + 1e-9)

        g["vol_flow"] = g["pair_vol"] - g["pair_vol"].shift(1)
        g["vol_flow_ma30"] = g["vol_flow"].rolling(30, min_periods=10).mean()
        g["vol_flow_sd30"] = g["vol_flow"].rolling(30, min_periods=10).std()
        g["vol_flow_z30"] = (g["vol_flow"] - g["vol_flow_ma30"]) / (g["vol_flow_sd30"] + 1e-9)
        g["vol_up_count5"] = (g["vol_flow"] > 0).astype(float).rolling(5, min_periods=3).sum()

        g["range_ma5"] = g["pair_range_pct"].rolling(5, min_periods=3).mean()
        g["range_ma20"] = g["pair_range_pct"].rolling(20, min_periods=8).mean()
        g["compression_ratio_5_20"] = g["range_ma5"] / (g["range_ma20"] + 1e-9)
        g["pre_move_energy"] = (
            g["rv5_z"].fillna(0.0)
            + g["vol_flow_z30"].fillna(0.0)
            + (g["vol_up_count5"].fillna(0.0) / 5.0)
        )
        g["symmetry_break"] = (g["ce_close_loc"] - g["pe_close_loc"]).abs() * (
            1.0 + (g["pair_vol"] / (g["pair_vol"].rolling(20, min_periods=8).mean() + 1.0))
        )
        out_parts.append(g)
    out = pd.concat(out_parts, ignore_index=True)

    out = out.merge(eod, on=["symbol", "trade_date"], how="left")
    out["eod_regime_flag"] = out["eod_regime_flag"].fillna(False)
    out["eod_compression_flag"] = out["eod_compression_flag"].fillna(False)
    out["eod_trend_active_flag"] = out["eod_trend_active_flag"].fillna(False)
    out["eod_bias"] = out["eod_bias"].fillna(0.0)
    out["eod_bias_abs"] = out["eod_bias"].abs()
    out["trend_alignment"] = ((np.sign(out["vol_flow"].fillna(0.0)) == np.sign(out["eod_bias"])) & (out["eod_bias"] != 0)).astype(float)

    out = out.sort_values(["symbol", "trade_date", "expiry_date", "strike", "ts"]).copy()
    out["ret_fwd_pct"] = (
        out.groupby(["symbol", "trade_date", "expiry_date", "strike"])["premium"].shift(-FORWARD_BARS) / out["premium"] - 1.0
    ) * 100.0
    out["ret_fwd_abs_pct"] = out["ret_fwd_pct"].abs()

    use_cols = [
        "symbol",
        "trade_date",
        "ts",
        "expiry_date",
        "strike",
        "ret_fwd_pct",
        "ret_fwd_abs_pct",
        "rv5_z",
        "vol_flow_z30",
        "compression_ratio_5_20",
        "pre_move_energy",
        "pressure",
        "symmetry_break",
        "vol_up_count5",
        "eod_regime_flag",
        "eod_compression_flag",
        "eod_trend_active_flag",
        "eod_bias",
        "eod_bias_abs",
        "trend_alignment",
    ]
    out = out[use_cols].replace([np.inf, -np.inf], np.nan).dropna(subset=["ret_fwd_pct", "rv5_z", "vol_flow_z30", "compression_ratio_5_20"])
    return out.reset_index(drop=True)


def _split_dates(df: pd.DataFrame) -> Tuple[List[Any], List[Any], List[Any]]:
    days = sorted(df["trade_date"].unique().tolist())
    if len(days) < 8:
        raise RuntimeError(f"Not enough days for split: {len(days)}")
    i1 = max(1, int(len(days) * 0.70))
    i2 = max(i1 + 1, int(len(days) * 0.85))
    train_days = days[:i1]
    val_days = days[i1:i2]
    test_days = days[i2:]
    return train_days, val_days, test_days


def _apply_labels(train: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    q90_by_sym = train.groupby("symbol")["ret_fwd_abs_pct"].quantile(0.90).to_dict()
    q90_global = float(train["ret_fwd_abs_pct"].quantile(0.90))
    out["spike_thr"] = out["symbol"].map(q90_by_sym).fillna(q90_global)
    out["y_spike"] = (out["ret_fwd_abs_pct"] >= out["spike_thr"]).astype(np.int32)
    return out


def _finding_table(train: pd.DataFrame) -> List[Dict[str, Any]]:
    base_rate = float(np.mean(train["y_spike"] == 1))
    cfg = [
        ("high_rv5_z", "rv5_z", "high", 0.90),
        ("high_vol_flow_z30", "vol_flow_z30", "high", 0.90),
        ("low_compression_ratio", "compression_ratio_5_20", "low", 0.25),
        ("high_pre_move_energy", "pre_move_energy", "high", 0.90),
        ("high_pressure", "pressure", "high", 0.90),
        ("high_symmetry_break", "symmetry_break", "high", 0.90),
        ("high_vol_up_count5", "vol_up_count5", "high", 0.80),
        ("eod_regime_on", "eod_regime_flag", "binary", 0.50),
        ("eod_compression_on", "eod_compression_flag", "binary", 0.50),
        ("eod_trend_on", "eod_trend_active_flag", "binary", 0.50),
        ("trend_alignment_on", "trend_alignment", "binary", 0.50),
    ]
    rows: List[Dict[str, Any]] = []
    for name, col, mode, q in cfg:
        s = train[col]
        if mode == "high":
            thr = float(s.quantile(q))
            mask = s >= thr
        elif mode == "low":
            thr = float(s.quantile(q))
            mask = s <= thr
        else:
            thr = 0.5
            mask = s.astype(float) > 0.5
        cov = float(np.mean(mask))
        if cov <= 0:
            continue
        rate = float(np.mean(train.loc[mask, "y_spike"] == 1))
        rows.append(
            {
                "finding": name,
                "feature": col,
                "mode": mode,
                "threshold": thr,
                "coverage": cov,
                "spike_rate": rate,
                "base_spike_rate": base_rate,
                "lift": float(rate / (base_rate + 1e-9)),
                "edge": float(rate - base_rate),
            }
        )
    rows.sort(key=lambda r: (r["edge"], r["lift"], r["coverage"]), reverse=True)
    return rows


def _search_baseline(train: pd.DataFrame, val: pd.DataFrame) -> CandidateResult:
    tr_q = {
        "rv": train["rv5_z"].quantile,
        "vf": train["vol_flow_z30"].quantile,
        "en": train["pre_move_energy"].quantile,
        "cp": train["compression_ratio_5_20"].quantile,
    }
    best = CandidateResult(name="baseline_intraday", objective=-1e9, metrics={}, params={})
    for q_rv in (0.60, 0.65, 0.70, 0.75):
        for q_vf in (0.60, 0.65, 0.70, 0.75):
            for q_en in (0.60, 0.65, 0.70, 0.75):
                for q_cp in (0.35, 0.45, 0.55):
                    p = {
                        "rv_thr": float(tr_q["rv"](q_rv)),
                        "vf_thr": float(tr_q["vf"](q_vf)),
                        "en_thr": float(tr_q["en"](q_en)),
                        "cp_thr": float(tr_q["cp"](q_cp)),
                    }
                    sig = (
                        (val["rv5_z"] >= p["rv_thr"])
                        & (val["vol_flow_z30"] >= p["vf_thr"])
                        & (val["pre_move_energy"] >= p["en_thr"])
                        & (val["compression_ratio_5_20"] <= p["cp_thr"])
                    ).to_numpy()
                    m = _metrics(sig, val["y_spike"].to_numpy().astype(np.int32))
                    if m["signal_rate"] < 0.01 or m["signal_rate"] > 0.70:
                        continue
                    obj = _objective(m)
                    if obj > best.objective:
                        best = CandidateResult("baseline_intraday", obj, m, p)
    if not best.metrics:
        raise RuntimeError("No feasible baseline candidate found")
    return best


def _search_macro(train: pd.DataFrame, val: pd.DataFrame, base: CandidateResult) -> CandidateResult:
    p_thr_grid = [float(train["pressure"].quantile(q)) for q in (0.60, 0.70, 0.80)]
    best = CandidateResult(name="macro_15m_plus_eod", objective=-1e9, metrics={}, params={})
    base_params = dict(base.params)
    base_signal = (
        (val["rv5_z"] >= base_params["rv_thr"])
        & (val["vol_flow_z30"] >= base_params["vf_thr"])
        & (val["pre_move_energy"] >= base_params["en_thr"])
        & (val["compression_ratio_5_20"] <= base_params["cp_thr"])
    )
    base_big = float(base.metrics.get("big_capture", 0.0))

    for p_thr in p_thr_grid:
        gates = {
            "eod_only": val["eod_regime_flag"].to_numpy(),
            "eod_or_align": (val["eod_regime_flag"] | (val["trend_alignment"] > 0.5)).to_numpy(),
            "eod_or_align_and_pressure": (
                (val["eod_regime_flag"] | (val["trend_alignment"] > 0.5))
                & (val["pressure"] >= p_thr)
            ).to_numpy(),
            "eod_and_pressure": (val["eod_regime_flag"] & (val["pressure"] >= p_thr)).to_numpy(),
        }
        for gate_name, gate in gates.items():
            sig = (base_signal.to_numpy() & gate)
            m = _metrics(sig, val["y_spike"].to_numpy().astype(np.int32))
            if m["signal_rate"] < 0.005 or m["signal_rate"] > 0.70:
                continue
            if m["big_capture"] < (0.60 * base_big):
                continue
            obj = _objective(m)
            if obj > best.objective:
                best = CandidateResult(
                    name=f"macro_15m_plus_eod::{gate_name}",
                    objective=obj,
                    metrics=m,
                    params={"gate": gate_name, "pressure_thr": p_thr, **base_params},
                )
    if not best.metrics:
        # fallback: no macro gate beat feasibility, keep strict eod_or_align gate for explicit test.
        gate = (val["eod_regime_flag"] | (val["trend_alignment"] > 0.5)).to_numpy()
        sig = base_signal.to_numpy() & gate
        m = _metrics(sig, val["y_spike"].to_numpy().astype(np.int32))
        best = CandidateResult(
            name="macro_15m_plus_eod::fallback_eod_or_align",
            objective=_objective(m),
            metrics=m,
            params={"gate": "fallback_eod_or_align", "pressure_thr": None, **base_params},
        )
    return best


def _scaled_feature(train_s: pd.Series, frame_s: pd.Series, invert: bool = False) -> np.ndarray:
    lo = float(train_s.quantile(0.10))
    hi = float(train_s.quantile(0.90))
    den = max(1e-9, hi - lo)
    z = ((frame_s.to_numpy(dtype=np.float64) - lo) / den).clip(0.0, 1.0)
    if invert:
        z = 1.0 - z
    return z.astype(np.float64)


def _build_soft_scores(train: pd.DataFrame, frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    rv_sc = _scaled_feature(train["rv5_z"], frame["rv5_z"], invert=False)
    vf_sc = _scaled_feature(train["vol_flow_z30"], frame["vol_flow_z30"], invert=False)
    en_sc = _scaled_feature(train["pre_move_energy"], frame["pre_move_energy"], invert=False)
    cp_sc = _scaled_feature(train["compression_ratio_5_20"], frame["compression_ratio_5_20"], invert=True)
    pr_sc = _scaled_feature(train["pressure"], frame["pressure"], invert=False)
    sy_sc = _scaled_feature(train["symmetry_break"], frame["symmetry_break"], invert=False)
    eb_sc = _scaled_feature(train["eod_bias_abs"], frame["eod_bias_abs"], invert=False)

    base_score = (0.30 * rv_sc) + (0.30 * vf_sc) + (0.25 * en_sc) + (0.15 * cp_sc)
    macro_score = (
        0.35 * frame["eod_regime_flag"].to_numpy(dtype=np.float64)
        + 0.20 * frame["trend_alignment"].to_numpy(dtype=np.float64)
        + 0.20 * pr_sc
        + 0.15 * sy_sc
        + 0.10 * eb_sc
    )
    return base_score, macro_score


def _search_macro_weighted(train: pd.DataFrame, val: pd.DataFrame, base: CandidateResult) -> CandidateResult:
    base_score, macro_score = _build_soft_scores(train, val)
    base_big = float(base.metrics.get("big_capture", 0.0))
    base_sr = float(base.metrics.get("signal_rate", 0.0))
    base_nr = float(base.metrics.get("noise_rate", 0.0))
    # v2.1 hard caps:
    # - keep weighted model from exploding signal-rate
    # - explicit noise ceiling relative to baseline
    signal_rate_cap = float(min(0.20, max(base_sr * 1.80, base_sr + 0.03)))
    signal_rate_floor = float(max(0.01, min(0.10, base_sr * 0.85)))
    noise_rate_cap = float(min(0.20, base_nr + 0.05))

    best = CandidateResult(name="macro_weighted_v2", objective=-1e9, metrics={}, params={})
    for w_macro in (0.10, 0.20, 0.30, 0.40, 0.50, 0.60):
        w_base = float(1.0 - w_macro)
        combo = (w_base * base_score) + (w_macro * macro_score)
        # Adaptive thresholding around target signal-rates.
        sr_targets = [
            signal_rate_cap,
            max(signal_rate_floor, base_sr + 0.015),
            max(signal_rate_floor, base_sr * 1.40),
            max(signal_rate_floor, signal_rate_cap - 0.02),
        ]
        q_thr_candidates = []
        for srt in sr_targets:
            srt_c = float(min(0.50, max(signal_rate_floor, srt)))
            q_thr_candidates.append(float(1.0 - srt_c))
        for q_thr in sorted(set(q_thr_candidates + [0.75, 0.80, 0.85])):
            thr = float(np.quantile(combo, q_thr))
            for q_floor in (0.30, 0.40, 0.50, 0.60):
                bfloor = float(np.quantile(base_score, q_floor))
                sig = (combo >= thr) & (base_score >= bfloor)
                m = _metrics(sig, val["y_spike"].to_numpy().astype(np.int32))
                if m["signal_rate"] < signal_rate_floor or m["signal_rate"] > signal_rate_cap:
                    continue
                if m["noise_rate"] > noise_rate_cap:
                    continue
                if m["big_capture"] < (0.65 * base_big):
                    continue
                obj = _objective(m)
                if obj > best.objective:
                    best = CandidateResult(
                        name="macro_weighted_v2_1",
                        objective=obj,
                        metrics=m,
                        params={
                            "mode": "weighted_soft_macro_v2_1",
                            "w_base": w_base,
                            "w_macro": float(w_macro),
                            "score_threshold": thr,
                            "base_floor": bfloor,
                            "adaptive_signal_rate_floor": signal_rate_floor,
                            "adaptive_signal_rate_cap": signal_rate_cap,
                            "adaptive_noise_rate_cap": noise_rate_cap,
                            "base_rv_thr": float(base.params["rv_thr"]),
                            "base_vf_thr": float(base.params["vf_thr"]),
                            "base_en_thr": float(base.params["en_thr"]),
                            "base_cp_thr": float(base.params["cp_thr"]),
                        },
                    )
    if not best.metrics:
        # Fallback to a stable soft blend even if no candidate passed feasibility.
        combo = (0.70 * base_score) + (0.30 * macro_score)
        thr = float(np.quantile(combo, 0.80))
        bfloor = float(np.quantile(base_score, 0.40))
        sig = (combo >= thr) & (base_score >= bfloor)
        m = _metrics(sig, val["y_spike"].to_numpy().astype(np.int32))
        best = CandidateResult(
            name="macro_weighted_v2::fallback",
            objective=_objective(m),
            metrics=m,
            params={
                "mode": "weighted_soft_macro_v2_1_fallback",
                "w_base": 0.70,
                "w_macro": 0.30,
                "score_threshold": thr,
                "base_floor": bfloor,
                "adaptive_signal_rate_floor": signal_rate_floor,
                "adaptive_signal_rate_cap": signal_rate_cap,
                "adaptive_noise_rate_cap": noise_rate_cap,
                "base_rv_thr": float(base.params["rv_thr"]),
                "base_vf_thr": float(base.params["vf_thr"]),
                "base_en_thr": float(base.params["en_thr"]),
                "base_cp_thr": float(base.params["cp_thr"]),
            },
        )
    return best


def _apply_signal(frame: pd.DataFrame, params: Dict[str, Any], macro: bool) -> np.ndarray:
    base_sig = (
        (frame["rv5_z"] >= params["rv_thr"])
        & (frame["vol_flow_z30"] >= params["vf_thr"])
        & (frame["pre_move_energy"] >= params["en_thr"])
        & (frame["compression_ratio_5_20"] <= params["cp_thr"])
    ).to_numpy()
    if not macro:
        return base_sig

    gate = str(params.get("gate", "eod_or_align"))
    p_thr = params.get("pressure_thr", None)
    eod = frame["eod_regime_flag"].to_numpy()
    align = (frame["trend_alignment"] > 0.5).to_numpy()
    if gate.endswith("eod_only"):
        macro_gate = eod
    elif gate.endswith("eod_and_pressure"):
        macro_gate = eod & (frame["pressure"].to_numpy() >= float(p_thr))
    elif gate.endswith("eod_or_align_and_pressure"):
        macro_gate = (eod | align) & (frame["pressure"].to_numpy() >= float(p_thr))
    else:
        macro_gate = (eod | align)
    return base_sig & macro_gate


def _apply_signal_weighted(train_ref: pd.DataFrame, frame: pd.DataFrame, params: Dict[str, Any]) -> np.ndarray:
    base_score, macro_score = _build_soft_scores(train_ref, frame)
    w_base = float(params.get("w_base", 0.70))
    w_macro = float(params.get("w_macro", 0.30))
    thr = float(params.get("score_threshold", np.quantile((w_base * base_score) + (w_macro * macro_score), 0.80)))
    bfloor = float(params.get("base_floor", np.quantile(base_score, 0.40)))
    combo = (w_base * base_score) + (w_macro * macro_score)
    return (combo >= thr) & (base_score >= bfloor)


def _coverage_summary(panel: pd.DataFrame) -> Dict[str, Any]:
    days = sorted(panel["trade_date"].unique().tolist())
    by_sym = (
        panel.groupby("symbol")
        .agg(rows=("trade_date", "size"), days=("trade_date", "nunique"))
        .reset_index()
        .sort_values("symbol")
    )
    return {
        "date_min": str(days[0]) if days else None,
        "date_max": str(days[-1]) if days else None,
        "days_total": int(len(days)),
        "rows_total": int(len(panel)),
        "by_symbol": by_sym.to_dict(orient="records"),
    }


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    pair = _load_intraday_pair_df(PRIMARY_SYMBOLS)
    eod = _load_eod_regime_df(PRIMARY_SYMBOLS)
    panel = _build_feature_panel(pair, eod)

    train_days, val_days, test_days = _split_dates(panel)
    train = panel[panel["trade_date"].isin(train_days)].copy()
    val = panel[panel["trade_date"].isin(val_days)].copy()
    test = panel[panel["trade_date"].isin(test_days)].copy()
    full = panel.copy()

    train = _apply_labels(train, train)
    val = _apply_labels(train, val)
    test = _apply_labels(train, test)
    full = _apply_labels(train, full)

    findings = _finding_table(train)
    baseline = _search_baseline(train, val)
    macro_hard = _search_macro(train, val, baseline)
    macro_weighted = _search_macro_weighted(train, val, baseline)

    base_val_sig = _apply_signal(val, baseline.params, macro=False)
    base_test_sig = _apply_signal(test, baseline.params, macro=False)
    base_full_sig = _apply_signal(full, baseline.params, macro=False)
    mac_hard_val_sig = _apply_signal(val, macro_hard.params, macro=True)
    mac_hard_test_sig = _apply_signal(test, macro_hard.params, macro=True)
    mac_hard_full_sig = _apply_signal(full, macro_hard.params, macro=True)
    mac_weight_val_sig = _apply_signal_weighted(train, val, macro_weighted.params)
    mac_weight_test_sig = _apply_signal_weighted(train, test, macro_weighted.params)
    mac_weight_full_sig = _apply_signal_weighted(train, full, macro_weighted.params)

    base_val = _metrics(base_val_sig, val["y_spike"].to_numpy().astype(np.int32))
    base_test = _metrics(base_test_sig, test["y_spike"].to_numpy().astype(np.int32))
    base_full = _metrics(base_full_sig, full["y_spike"].to_numpy().astype(np.int32))

    mac_hard_val = _metrics(mac_hard_val_sig, val["y_spike"].to_numpy().astype(np.int32))
    mac_hard_test = _metrics(mac_hard_test_sig, test["y_spike"].to_numpy().astype(np.int32))
    mac_hard_full = _metrics(mac_hard_full_sig, full["y_spike"].to_numpy().astype(np.int32))
    mac_val = _metrics(mac_weight_val_sig, val["y_spike"].to_numpy().astype(np.int32))
    mac_test = _metrics(mac_weight_test_sig, test["y_spike"].to_numpy().astype(np.int32))
    mac_full = _metrics(mac_weight_full_sig, full["y_spike"].to_numpy().astype(np.int32))

    delta_test = {
        "signal_rate": float(mac_test["signal_rate"] - base_test["signal_rate"]),
        "big_capture": float(mac_test["big_capture"] - base_test["big_capture"]),
        "noise_rate": float(mac_test["noise_rate"] - base_test["noise_rate"]),
        "spike_precision": float(mac_test["spike_precision"] - base_test["spike_precision"]),
        "objective": float(_objective(mac_test) - _objective(base_test)),
    }
    delta_full = {
        "signal_rate": float(mac_full["signal_rate"] - base_full["signal_rate"]),
        "big_capture": float(mac_full["big_capture"] - base_full["big_capture"]),
        "noise_rate": float(mac_full["noise_rate"] - base_full["noise_rate"]),
        "spike_precision": float(mac_full["spike_precision"] - base_full["spike_precision"]),
        "objective": float(_objective(mac_full) - _objective(base_full)),
    }

    hard_gate = {
        "test_big_capture_not_worse_than_70pct_base": bool(mac_test["big_capture"] >= 0.70 * base_test["big_capture"]),
        "test_noise_not_higher_than_base_plus_0.05": bool(mac_test["noise_rate"] <= base_test["noise_rate"] + 0.05),
        "test_objective_non_negative_delta": bool(delta_test["objective"] >= 0.0),
    }
    hard_gate["all_pass"] = bool(all(hard_gate.values()))

    report = {
        "generated_at": _now_iso(),
        "universe": PRIMARY_SYMBOLS,
        "source": {
            "intraday": str(INTRADAY_DIR),
            "eod": str(EOD_DIR),
            "mode": "parquet_only_15m_plus_eod",
        },
        "split_dates": {
            "train": [str(d) for d in train_days],
            "val": [str(d) for d in val_days],
            "test": [str(d) for d in test_days],
        },
        "coverage": _coverage_summary(panel),
        "findings_top": findings[:15],
        "baseline_intraday_only": {
            "selected": {"name": baseline.name, "params": baseline.params},
            "val": base_val,
            "test": base_test,
            "full": base_full,
        },
        "macro_15m_plus_eod_hard": {
            "selected": {"name": macro_hard.name, "params": macro_hard.params},
            "val": mac_hard_val,
            "test": mac_hard_test,
            "full": mac_hard_full,
        },
        "macro_15m_plus_eod": {
            "selected": {"name": macro_weighted.name, "params": macro_weighted.params},
            "val": mac_val,
            "test": mac_test,
            "full": mac_full,
        },
        "delta_macro_minus_baseline": {"test": delta_test, "full": delta_full},
        "hard_gate": hard_gate,
    }

    ts = _now_ts()
    out_json = LOGS_DIR / f"sandbox_parquet_macro_15m_eod_research_test_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_parquet_macro_15m_eod_research_test_{ts}.md"
    latest_json = LOGS_DIR / "sandbox_parquet_macro_15m_eod_research_test_latest.json"
    latest_md = LOGS_DIR / "sandbox_parquet_macro_15m_eod_research_test_latest.md"

    payload = json.dumps(report, indent=2, default=str)
    out_json.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")

    lines = [
        "# Parquet Macro 15m + EOD Research Test",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Date range: {report['coverage']['date_min']} -> {report['coverage']['date_max']}",
        f"- Rows: {report['coverage']['rows_total']}",
        "",
        "## Baseline (15m only)",
        f"- Test: signal_rate={_round(base_test['signal_rate'])}, big_capture={_round(base_test['big_capture'])}, noise_rate={_round(base_test['noise_rate'])}, objective={_round(_objective(base_test))}",
        "",
        "## Macro (15m + EOD)",
        f"- Test: signal_rate={_round(mac_test['signal_rate'])}, big_capture={_round(mac_test['big_capture'])}, noise_rate={_round(mac_test['noise_rate'])}, objective={_round(_objective(mac_test))}",
        "",
        "## Delta Macro - Baseline (Test)",
        f"- signal_rate={_round(delta_test['signal_rate'])}, big_capture={_round(delta_test['big_capture'])}, noise_rate={_round(delta_test['noise_rate'])}, objective={_round(delta_test['objective'])}",
        "",
        f"- Hard gate pass: {hard_gate['all_pass']}",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    latest_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "report_json": str(out_json),
                "report_md": str(out_md),
                "hard_gate_pass": bool(hard_gate["all_pass"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
