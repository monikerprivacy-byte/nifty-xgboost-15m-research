#!/usr/bin/env python3
"""
Pre-production research audit + sandbox comparison.

Coverage:
1) Integrates brain posture files (00..04) into the run context.
2) Builds a new 1m denoise test layer:
   raw 1m signal -> cross-verified by 15m trend + EOD regime gates.
3) Runs segment comparisons requested:
   - INTRADAY_STOCKS_1M (raw vs denoised) and benchmark vs INTRADAY_STOCKS_15M base.
   - INTRADAY_INDEX_15M current base vs shadow stability_v3.
4) Reports:
   - Big-move capture rate
   - Extreme wick resilience
   - RMSE gain/stop improvement (test/full + disparity)
5) Emits hard-gate verdicts:
   - class score delta >= 0
   - no RMSE degradation (gain/stop/combined on test + full)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import duckdb
import joblib
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)

import sandbox_ultra_hybrid_signal_capture_tuner as tuner


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
CURATED_TABLE = "intraday_options_data_curated"

BRAIN_FILES = [
    ROOT / "brain_details" / "00_BRAIN_START.md",
    ROOT / "brain_details" / "01_BRAIN_STATE.md",
    ROOT / "brain_details" / "02_BRAIN_PLAN.md",
    ROOT / "brain_details" / "03_AI_INSTRUCTION_INDEX.md",
    ROOT / "brain_details" / "04_DAILY_OPERATIONS_LOG.md",
]

BASE_ULTRA_DIR = ROOT / "models" / "ultra_hybrid"
SHADOW_STABILITY_V3_DIR = ROOT / "models" / "ultra_hybrid_shadow" / "intraday_index_15m_stability_v3"

ONE_MIN_SOURCES = ("HYBRID_UPSTOX_1M", "HYBRID_MSTOCK_1M", "upstox_api_1m")


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(v: Any, d: int = 4) -> Any:
    try:
        if v is None:
            return None
        f = float(v)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, d)
    except Exception:
        return None


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _safe_bal_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(balanced_accuracy_score(y_true, y_pred))


def _class_score(y_dir: np.ndarray, pred_dir: np.ndarray, y_spk: np.ndarray, pred_spk: np.ndarray) -> float:
    d_bal = _safe_bal_acc(y_dir, pred_dir)
    d_f1 = float(f1_score(y_dir, pred_dir, zero_division=0))
    p_bal = _safe_bal_acc(y_spk, pred_spk)
    p_f1 = float(f1_score(y_spk, pred_spk, zero_division=0))
    return float(0.5 * ((0.7 * d_bal + 0.3 * d_f1) + (0.65 * p_bal + 0.35 * p_f1)))


def _rmse_improve_pct(new_rmse: float, old_rmse: float) -> float:
    if abs(float(old_rmse)) <= 1e-9:
        return 0.0
    return float((float(old_rmse) - float(new_rmse)) / float(old_rmse) * 100.0)


def _brain_context() -> Dict[str, Any]:
    out_rows: List[Dict[str, Any]] = []
    dns_rule_seen = False
    prod_anchor_seen = False
    hard_gate_seen = False
    for p in BRAIN_FILES:
        text = p.read_text(encoding="utf-8") if p.exists() else ""
        lower = text.lower()
        dns_rule_seen = dns_rule_seen or ("dns" in lower and "local pc" in lower)
        prod_anchor_seen = prod_anchor_seen or ("ultra-hybrid" in lower and "replace" in lower)
        hard_gate_seen = hard_gate_seen or ("class" in lower and "rmse" in lower and "gate" in lower)
        out_rows.append(
            {
                "file": str(p),
                "exists": bool(p.exists()),
                "bytes": int(len(text.encode("utf-8"))) if text else 0,
                "mtime": datetime.fromtimestamp(p.stat().st_mtime).isoformat() if p.exists() else None,
            }
        )
    return {
        "files": out_rows,
        "posture_flags": {
            "dns_fail_local_pc_rule_seen": dns_rule_seen,
            "production_ultra_hybrid_anchor_seen": prod_anchor_seen,
            "hard_gate_rule_seen": hard_gate_seen,
        },
    }


def _extract_intraday_symbols(seg_key: str, holdout_days: int) -> List[str]:
    ds = tuner._segment_dataset(seg_key, holdout_days=holdout_days)
    return [str(x).upper() for x in (ds.get("symbols") or []) if str(x).strip()]


def _load_stocks_1m_aggregate(symbols: Sequence[str]) -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    sym_slots = ",".join(["?"] * len(symbols))
    src_slots = ",".join(["?"] * len(ONE_MIN_SOURCES))
    sql = f"""
    WITH base AS (
        SELECT
            CAST(date AS DATE) AS trade_date,
            DATE_TRUNC('minute', ts) AS minute_ts,
            symbol,
            expiry_date,
            option_type,
            strike,
            open,
            high,
            low,
            close,
            vol,
            underlying_price,
            source
        FROM {CURATED_TABLE}
        WHERE symbol IN ({sym_slots})
          AND source IN ({src_slots})
          AND CAST(ts AS TIME) >= TIME '09:15:00'
          AND CAST(ts AS TIME) <= TIME '15:25:00'
    ),
    contract_stats AS (
        SELECT
            trade_date,
            symbol,
            expiry_date,
            option_type,
            strike,
            COUNT(*) AS n_rows,
            SUM(COALESCE(vol, 0.0)) AS sum_vol
        FROM base
        GROUP BY 1,2,3,4,5
    ),
    stable_contracts AS (
        SELECT
            *,
            ROW_NUMBER() OVER (
                PARTITION BY trade_date, symbol
                ORDER BY n_rows DESC, sum_vol DESC, expiry_date ASC
            ) AS rn_symbol
        FROM contract_stats
        WHERE n_rows >= 120
    ),
    picked AS (
        SELECT b.*
        FROM base b
        JOIN stable_contracts s
          ON b.trade_date = s.trade_date
         AND b.symbol = s.symbol
         AND b.expiry_date = s.expiry_date
         AND b.option_type = s.option_type
         AND b.strike = s.strike
        WHERE s.rn_symbol <= 20
    )
    SELECT
        trade_date,
        minute_ts,
        symbol,
        SUM(CASE WHEN option_type='CE' THEN COALESCE(vol, 0.0) ELSE 0.0 END) AS ce_vol,
        SUM(CASE WHEN option_type='PE' THEN COALESCE(vol, 0.0) ELSE 0.0 END) AS pe_vol,
        SUM(COALESCE(vol, 0.0)) AS total_vol,
        AVG(open) AS opt_open_mean,
        AVG(high) AS opt_high_mean,
        AVG(low) AS opt_low_mean,
        AVG(close) AS opt_close_mean,
        CASE
            WHEN ABS(SUM(CASE WHEN COALESCE(vol, 0.0) > 0 THEN vol ELSE 1.0 END)) > 1e-9
            THEN SUM(COALESCE(close, 0.0) * CASE WHEN COALESCE(vol, 0.0) > 0 THEN vol ELSE 1.0 END)
                 / SUM(CASE WHEN COALESCE(vol, 0.0) > 0 THEN vol ELSE 1.0 END)
            ELSE AVG(close)
        END AS option_px_wavg,
        MEDIAN(underlying_price) AS underlying_px,
        COUNT(*) AS contract_rows,
        COUNT(DISTINCT CAST(strike AS VARCHAR) || '_' || option_type || '_' || CAST(expiry_date AS VARCHAR)) AS uniq_contracts
    FROM picked
    GROUP BY 1,2,3
    ORDER BY 1,2,3
    """
    params: List[Any] = list(symbols) + list(ONE_MIN_SOURCES)
    df = con.execute(sql, params).fetchdf()
    if df.empty:
        raise RuntimeError("stocks_1m aggregate query returned no rows")
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["minute_ts"] = pd.to_datetime(df["minute_ts"])
    return df


def _build_1m_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    out: List[pd.DataFrame] = []
    for (_, symbol), g in df.groupby(["trade_date", "symbol"], sort=True):
        g = g.sort_values("minute_ts").copy()
        g["option_ret_1m_pct"] = (g["option_px_wavg"] / g["option_px_wavg"].shift(1) - 1.0) * 100.0
        g["ret_fwd_pct"] = (g["option_px_wavg"].shift(-5) / g["option_px_wavg"] - 1.0) * 100.0
        g["ret_fwd_abs_pct"] = g["ret_fwd_pct"].abs()
        g["range_pct"] = (g["opt_high_mean"] - g["opt_low_mean"]) / (g["opt_open_mean"].abs() + 1e-9) * 100.0
        g["body_pct"] = (g["opt_close_mean"] - g["opt_open_mean"]).abs() / (g["opt_open_mean"].abs() + 1e-9) * 100.0
        g["body_to_range"] = g["body_pct"] / (g["range_pct"] + 1e-9)

        g["pre5_rv"] = g["option_ret_1m_pct"].shift(1).rolling(5, min_periods=5).std()
        g["pre5_mom"] = g["option_ret_1m_pct"].shift(1).rolling(5, min_periods=5).sum()
        g["pre5_vol_up_count"] = (g["total_vol"].diff() > 0).astype(float).shift(1).rolling(5, min_periods=5).sum()

        up = (g["option_ret_1m_pct"] > 0).astype(float).shift(1).rolling(5, min_periods=5).sum()
        dn = (g["option_ret_1m_pct"] < 0).astype(float).shift(1).rolling(5, min_periods=5).sum()
        g["pre5_dir_dominance"] = np.maximum(up, dn) / 5.0

        g["last1_vol"] = g["total_vol"].shift(1)
        g["prev4_vol_mean"] = g["total_vol"].shift(2).rolling(4, min_periods=4).mean()
        g["last1_vol_vs_prev4"] = g["last1_vol"] / (g["prev4_vol_mean"] + 1.0)
        g["last1_range_pct"] = g["range_pct"].shift(1)
        g["prev4_range_mean"] = g["range_pct"].shift(2).rolling(4, min_periods=4).mean()
        g["last1_range_vs_prev4"] = g["last1_range_pct"] / (g["prev4_range_mean"] + 1e-9)

        g["bucket_15"] = g["minute_ts"].dt.floor("15min")
        b15 = (
            g.groupby("bucket_15", as_index=False)["underlying_px"]
            .last()
            .sort_values("bucket_15")
            .reset_index(drop=True)
        )
        b15["trend_15m_ret3"] = (b15["underlying_px"] / b15["underlying_px"].shift(3) - 1.0) * 100.0
        g = g.merge(b15[["bucket_15", "trend_15m_ret3"]], on="bucket_15", how="left")
        g["trend_15m_ret3_abs"] = g["trend_15m_ret3"].abs()
        out.append(g)
    if not out:
        raise RuntimeError("failed to build stocks_1m features")
    x = pd.concat(out, ignore_index=True)

    daily = (
        x.groupby(["symbol", "trade_date"], as_index=False)
        .agg(
            day_open=("underlying_px", "first"),
            day_high=("underlying_px", "max"),
            day_low=("underlying_px", "min"),
            day_close=("underlying_px", "last"),
        )
        .sort_values(["symbol", "trade_date"])
        .reset_index(drop=True)
    )
    daily["day_ret_pct"] = (daily["day_close"] / daily["day_open"] - 1.0) * 100.0
    daily["day_abs_ret_pct"] = daily["day_ret_pct"].abs()
    daily["day_range_pct"] = (daily["day_high"] - daily["day_low"]) / (daily["day_open"].abs() + 1e-9) * 100.0

    def _regime_block(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values("trade_date").copy()
        g["prev1_abs_ret"] = g["day_abs_ret_pct"].shift(1)
        g["prev3_range_mean"] = g["day_range_pct"].shift(1).rolling(3, min_periods=3).mean()
        g["range_q30"] = g["day_range_pct"].shift(1).rolling(20, min_periods=10).quantile(0.30)
        g["ret_q70"] = g["day_abs_ret_pct"].shift(1).rolling(20, min_periods=10).quantile(0.70)
        g["eod_compression_flag"] = g["prev3_range_mean"] <= g["range_q30"]
        g["eod_trend_active_flag"] = g["prev1_abs_ret"] >= g["ret_q70"]
        g["eod_regime_gate"] = (g["eod_compression_flag"] | g["eod_trend_active_flag"]).fillna(False)
        return g

    daily = daily.groupby("symbol", group_keys=False).apply(_regime_block).reset_index(drop=True)
    x = x.merge(
        daily[
            [
                "symbol",
                "trade_date",
                "eod_compression_flag",
                "eod_trend_active_flag",
                "eod_regime_gate",
            ]
        ],
        on=["symbol", "trade_date"],
        how="left",
    )
    # For short-history windows, keep gate permissive if daily regime history is not yet available.
    x["eod_regime_gate"] = x["eod_regime_gate"].fillna(True)

    rng = x["opt_high_mean"] - x["opt_low_mean"]
    den = np.maximum(0.1, np.minimum(np.abs(x["opt_open_mean"]), np.abs(x["opt_close_mean"])))
    body_ratio = np.where(np.abs(rng) > 1e-9, np.abs(x["opt_close_mean"] - x["opt_open_mean"]) / np.abs(rng), 1.0)
    x["extreme_wick_flag"] = ((rng / den) * 100.0 >= 25.0) & (body_ratio <= 0.35)

    need = [
        "trade_date",
        "minute_ts",
        "symbol",
        "ret_fwd_pct",
        "ret_fwd_abs_pct",
        "pre5_rv",
        "pre5_mom",
        "pre5_vol_up_count",
        "pre5_dir_dominance",
        "last1_vol_vs_prev4",
        "last1_range_vs_prev4",
        "trend_15m_ret3",
        "trend_15m_ret3_abs",
        "eod_regime_gate",
        "eod_compression_flag",
        "eod_trend_active_flag",
        "extreme_wick_flag",
    ]
    x = x[need].replace([np.inf, -np.inf], np.nan).dropna(subset=["ret_fwd_pct", "pre5_rv", "trend_15m_ret3_abs"]).copy()
    x = x.sort_values(["trade_date", "minute_ts", "symbol"]).reset_index(drop=True)
    return x


def _fit_signal_reg_lookup(train_df: pd.DataFrame, signal_col: str) -> Dict[str, Any]:
    g = (
        train_df.groupby(["symbol", signal_col], as_index=False)
        .agg(mean_gain=("y_gain", "mean"), mean_stop=("y_stop", "mean"), n=("y_gain", "size"))
    )
    by_key = {
        (str(r.symbol), bool(r[signal_col])): (float(r.mean_gain), float(r.mean_stop))
        for _, r in g.iterrows()
    }
    by_signal = train_df.groupby(signal_col).agg(mean_gain=("y_gain", "mean"), mean_stop=("y_stop", "mean"))
    sig_map = {
        bool(sig): (float(row["mean_gain"]), float(row["mean_stop"]))
        for sig, row in by_signal.to_dict("index").items()
    }
    global_pair = (float(train_df["y_gain"].mean()), float(train_df["y_stop"].mean()))
    return {"by_key": by_key, "by_signal": sig_map, "global": global_pair}


def _apply_signal_reg_lookup(symbols: Sequence[str], signal_mask: np.ndarray, lookup: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    n = len(symbols)
    out_gain = np.zeros(n, dtype=np.float32)
    out_stop = np.zeros(n, dtype=np.float32)
    by_key = dict(lookup.get("by_key") or {})
    by_signal = dict(lookup.get("by_signal") or {})
    g_gain, g_stop = lookup.get("global") or (0.0, 0.0)

    for i, (sym, sig) in enumerate(zip(symbols, signal_mask)):
        key = (str(sym), bool(sig))
        if key in by_key:
            mg, ms = by_key[key]
        elif bool(sig) in by_signal:
            mg, ms = by_signal[bool(sig)]
        else:
            mg, ms = g_gain, g_stop
        out_gain[i] = float(mg)
        out_stop[i] = float(ms)
    return out_gain, out_stop


def _build_metric_block(
    y_dir: np.ndarray,
    pred_dir: np.ndarray,
    y_spk: np.ndarray,
    pred_spk: np.ndarray,
    y_gain: np.ndarray,
    pred_gain: np.ndarray,
    y_stop: np.ndarray,
    pred_stop: np.ndarray,
    ret_fwd_pct: np.ndarray,
    wick_mask: np.ndarray,
) -> Dict[str, Any]:
    cls = _class_score(y_dir, pred_dir, y_spk, pred_spk)
    g_rmse = _rmse(y_gain, pred_gain)
    s_rmse = _rmse(y_stop, pred_stop)
    g_mae = float(mean_absolute_error(y_gain, pred_gain))
    s_mae = float(mean_absolute_error(y_stop, pred_stop))

    signal_mask = (pred_dir == 1) & (pred_spk == 1)
    signal_rate = float(np.mean(signal_mask)) if len(signal_mask) else 0.0
    no_signal = bool(signal_rate < 0.005)

    abs_ret = np.abs(ret_fwd_pct)
    big_thr = float(np.quantile(abs_ret, 0.90)) if len(abs_ret) else 0.0
    big_mask = abs_ret >= big_thr
    big_capture = float(np.mean(pred_spk[big_mask] == 1)) if int(np.sum(big_mask)) > 0 else 0.0

    wick_rows = int(np.sum(wick_mask))
    wick_signal_rows = int(np.sum(signal_mask & wick_mask))
    wick_signal_rate = float(wick_signal_rows / wick_rows) if wick_rows > 0 else 0.0
    wick_resilience = float(1.0 - wick_signal_rate)

    return {
        "rows": int(len(y_dir)),
        "direction_balanced_accuracy": float(_safe_bal_acc(y_dir, pred_dir)),
        "direction_f1": float(f1_score(y_dir, pred_dir, zero_division=0)),
        "direction_recall": float(recall_score(y_dir, pred_dir, zero_division=0)),
        "direction_precision": float(precision_score(y_dir, pred_dir, zero_division=0)),
        "spike_balanced_accuracy": float(_safe_bal_acc(y_spk, pred_spk)),
        "spike_f1": float(f1_score(y_spk, pred_spk, zero_division=0)),
        "spike_recall": float(recall_score(y_spk, pred_spk, zero_division=0)),
        "spike_precision": float(precision_score(y_spk, pred_spk, zero_division=0)),
        "class_score": float(cls),
        "signal_rate": float(signal_rate),
        "no_signal_flag": bool(no_signal),
        "big_move_threshold_abs_ret_pct": float(big_thr),
        "big_move_capture_spike_recall": float(big_capture),
        "gain_rmse": float(g_rmse),
        "gain_mae": float(g_mae),
        "stop_rmse": float(s_rmse),
        "stop_mae": float(s_mae),
        "combined_rmse": float(g_rmse + s_rmse),
        "combined_mae": float(g_mae + s_mae),
        "extreme_wick_rows": wick_rows,
        "extreme_wick_signal_rows": wick_signal_rows,
        "extreme_wick_signal_rate": float(wick_signal_rate),
        "extreme_wick_resilience": float(wick_resilience),
    }


def _evaluate_1m_raw_vs_denoised(df: pd.DataFrame, holdout_days: int) -> Dict[str, Any]:
    days = sorted(df["trade_date"].unique().tolist())
    if len(days) < 3:
        raise RuntimeError(f"insufficient 1m days for audit: {len(days)}")
    holdout_eff = min(int(holdout_days), max(1, len(days) // 3))
    holdout_dates = days[-holdout_eff:]
    holdout_start = holdout_dates[0]

    train_mask = df["trade_date"] < holdout_start
    test_mask = df["trade_date"].isin(holdout_dates)

    train = df[train_mask].copy()
    all_eval = df.copy()
    test = df[test_mask].copy()
    if train.empty or test.empty:
        raise RuntimeError("invalid 1m split for audit")

    spike_q = train.groupby("symbol")["ret_fwd_abs_pct"].quantile(0.90).to_dict()
    spike_q_global = float(train["ret_fwd_abs_pct"].quantile(0.90))
    for part in (train, all_eval, test):
        part["spike_thr_sym"] = part["symbol"].map(spike_q).fillna(spike_q_global)
        part["y_spike"] = (part["ret_fwd_abs_pct"] >= part["spike_thr_sym"]).astype(np.int32)
        part["y_direction"] = (part["ret_fwd_pct"] > 0.0).astype(np.int32)
        part["y_gain"] = np.clip(part["ret_fwd_pct"], 0.0, None).astype(np.float32)
        part["y_stop"] = np.clip(-part["ret_fwd_pct"], 0.0, None).astype(np.float32)
        part["pred_dir"] = (part["pre5_mom"] >= 0.0).astype(np.int32)

    rv_q90 = train.groupby("symbol")["pre5_rv"].quantile(0.90).to_dict()
    rv_q90_global = float(train["pre5_rv"].quantile(0.90))
    trend_q60 = train.groupby("symbol")["trend_15m_ret3_abs"].quantile(0.60).to_dict()
    trend_q60_global = float(train["trend_15m_ret3_abs"].quantile(0.60))

    def _apply_rules(part: pd.DataFrame) -> pd.DataFrame:
        part = part.copy()
        part["rv_q90_sym"] = part["symbol"].map(rv_q90).fillna(rv_q90_global)
        part["trend_q60_sym"] = part["symbol"].map(trend_q60).fillna(trend_q60_global)

        rule_a = part["pre5_rv"] >= part["rv_q90_sym"]
        rule_b = (part["last1_range_vs_prev4"] <= 0.70) & (part["last1_vol_vs_prev4"] >= 1.80)
        rule_c = (part["pre5_vol_up_count"] >= 4.0) & (part["pre5_dir_dominance"] >= 0.60)
        part["raw_rule_score"] = rule_a.astype(np.int32) + rule_b.astype(np.int32) + rule_c.astype(np.int32)
        part["raw_spike"] = part["raw_rule_score"] >= 2

        trend_strength = part["trend_15m_ret3_abs"] >= part["trend_q60_sym"]
        dir_align = (
            (np.sign(part["pre5_mom"]) == np.sign(part["trend_15m_ret3"]))
            & (part["pre5_mom"].abs() > 1e-9)
            & (part["trend_15m_ret3_abs"] > 1e-9)
        )
        part["trend_gate"] = (trend_strength & dir_align).fillna(False)
        part["denoised_spike"] = part["raw_spike"] & part["trend_gate"] & part["eod_regime_gate"].fillna(False)
        return part

    train = _apply_rules(train)
    all_eval = _apply_rules(all_eval)
    test = _apply_rules(test)

    raw_lookup = _fit_signal_reg_lookup(train, "raw_spike")
    den_lookup = _fit_signal_reg_lookup(train, "denoised_spike")

    def _score(part: pd.DataFrame, spike_col: str, lookup: Dict[str, Any]) -> Dict[str, Any]:
        pred_spk = part[spike_col].astype(np.int32).to_numpy()
        pred_dir = part["pred_dir"].astype(np.int32).to_numpy()
        pred_gain, pred_stop = _apply_signal_reg_lookup(
            part["symbol"].astype(str).to_list(),
            (pred_dir == 1) & (pred_spk == 1),
            lookup=lookup,
        )
        return _build_metric_block(
            y_dir=part["y_direction"].to_numpy(dtype=np.int32),
            pred_dir=pred_dir,
            y_spk=part["y_spike"].to_numpy(dtype=np.int32),
            pred_spk=pred_spk,
            y_gain=part["y_gain"].to_numpy(dtype=np.float32),
            pred_gain=pred_gain,
            y_stop=part["y_stop"].to_numpy(dtype=np.float32),
            pred_stop=pred_stop,
            ret_fwd_pct=part["ret_fwd_pct"].to_numpy(dtype=np.float32),
            wick_mask=part["extreme_wick_flag"].fillna(False).to_numpy(dtype=bool),
        )

    raw_test = _score(test, "raw_spike", raw_lookup)
    raw_full = _score(all_eval, "raw_spike", raw_lookup)
    den_test = _score(test, "denoised_spike", den_lookup)
    den_full = _score(all_eval, "denoised_spike", den_lookup)

    delta_test = {
        "class_score": float(den_test["class_score"] - raw_test["class_score"]),
        "big_move_capture_spike_recall": float(den_test["big_move_capture_spike_recall"] - raw_test["big_move_capture_spike_recall"]),
        "extreme_wick_resilience": float(den_test["extreme_wick_resilience"] - raw_test["extreme_wick_resilience"]),
        "signal_rate": float(den_test["signal_rate"] - raw_test["signal_rate"]),
    }
    delta_full = {
        "class_score": float(den_full["class_score"] - raw_full["class_score"]),
        "big_move_capture_spike_recall": float(den_full["big_move_capture_spike_recall"] - raw_full["big_move_capture_spike_recall"]),
        "extreme_wick_resilience": float(den_full["extreme_wick_resilience"] - raw_full["extreme_wick_resilience"]),
        "signal_rate": float(den_full["signal_rate"] - raw_full["signal_rate"]),
    }

    rmse_test = {
        "gain": _rmse_improve_pct(den_test["gain_rmse"], raw_test["gain_rmse"]),
        "stop": _rmse_improve_pct(den_test["stop_rmse"], raw_test["stop_rmse"]),
        "combined": _rmse_improve_pct(den_test["combined_rmse"], raw_test["combined_rmse"]),
    }
    rmse_full = {
        "gain": _rmse_improve_pct(den_full["gain_rmse"], raw_full["gain_rmse"]),
        "stop": _rmse_improve_pct(den_full["stop_rmse"], raw_full["stop_rmse"]),
        "combined": _rmse_improve_pct(den_full["combined_rmse"], raw_full["combined_rmse"]),
    }
    rmse_disparity = {k: abs(float(rmse_test[k]) - float(rmse_full[k])) for k in rmse_test.keys()}

    hard_gate = {
        "class_score_non_negative": bool(delta_test["class_score"] >= 0.0),
        "gain_rmse_no_degradation": bool(rmse_test["gain"] >= 0.0 and rmse_full["gain"] >= 0.0),
        "stop_rmse_no_degradation": bool(rmse_test["stop"] >= 0.0 and rmse_full["stop"] >= 0.0),
        "combined_rmse_no_degradation": bool(rmse_test["combined"] >= 0.0 and rmse_full["combined"] >= 0.0),
    }
    hard_gate["all_pass"] = bool(
        hard_gate["class_score_non_negative"]
        and hard_gate["gain_rmse_no_degradation"]
        and hard_gate["stop_rmse_no_degradation"]
        and hard_gate["combined_rmse_no_degradation"]
    )

    return {
        "holdout_days_requested": int(holdout_days),
        "holdout_days_effective": int(holdout_eff),
        "rows": {"train": int(len(train)), "test": int(len(test)), "full": int(len(all_eval))},
        "days": int(len(days)),
        "holdout_dates": [str(x) for x in holdout_dates],
        "raw_1m": {"test": raw_test, "full": raw_full},
        "denoised_1m": {"test": den_test, "full": den_full},
        "delta_denoised_minus_raw": {"test": delta_test, "full": delta_full},
        "rmse_improvement_pct_denoised_vs_raw": {"test": rmse_test, "full": rmse_full, "disparity_abs_pp": rmse_disparity},
        "hard_gate": hard_gate,
        "gate_logic": {
            "raw_rules": [
                "high_pre5_rv_q90",
                "tiny_range_high_volume",
                "pre5_vol_up_count_with_direction_dominance",
            ],
            "cross_verify_rules": [
                "15m_trend_strength_q60_with_direction_alignment",
                "eod_regime_gate(compression_or_trend_active)",
            ],
        },
    }


def _load_xgb_pack(seg_dir: Path) -> Dict[str, Any]:
    if not seg_dir.exists():
        raise FileNotFoundError(f"missing segment dir: {seg_dir}")
    meta_path = seg_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"missing meta: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    seg_thr = dict(meta.get("segment_thresholds") or {})
    th_dir = float(seg_thr.get("direction", (meta.get("best") or {}).get("threshold", 0.5)))
    th_spk = float(seg_thr.get("spike", (meta.get("head_metrics") or {}).get("spike_threshold", 0.5)))

    feature_map: Dict[str, List[str]] = {}
    head_to_file = {
        "direction": seg_dir / "feature_columns_direction.pkl",
        "spike": seg_dir / "feature_columns_spike.pkl",
        "gain": seg_dir / "feature_columns_gain.pkl",
        "stop": seg_dir / "feature_columns_stop.pkl",
    }
    if all(p.exists() for p in head_to_file.values()):
        for h, p in head_to_file.items():
            feature_map[h] = [str(c) for c in list(joblib.load(p) or []) if str(c).strip()]
    else:
        f = seg_dir / "feature_columns.pkl"
        if not f.exists():
            raise FileNotFoundError(f"missing feature columns: {f}")
        cols = [str(c) for c in list(joblib.load(f) or []) if str(c).strip()]
        feature_map = {h: list(cols) for h in ("direction", "spike", "gain", "stop")}

    model_dir = xgb.XGBClassifier()
    model_dir.load_model(str(seg_dir / "direction_model.json"))
    model_spk = xgb.XGBClassifier()
    model_spk.load_model(str(seg_dir / "spike_model.json"))
    model_gain = xgb.XGBRegressor()
    model_gain.load_model(str(seg_dir / "gain_model.json"))
    model_stop = xgb.XGBRegressor()
    model_stop.load_model(str(seg_dir / "stop_model.json"))

    return {
        "dir": str(seg_dir),
        "thresholds": {"direction": th_dir, "spike": th_spk},
        "feature_columns": feature_map,
        "models": {"direction": model_dir, "spike": model_spk, "gain": model_gain, "stop": model_stop},
    }


def _wick_proxy_from_pair(df: pl.DataFrame) -> np.ndarray:
    if "ce_high_low_range" not in df.columns or "pe_high_low_range" not in df.columns:
        return np.zeros(len(df), dtype=bool)
    ce_rng = df["ce_high_low_range"].to_numpy().astype(np.float64)
    pe_rng = df["pe_high_low_range"].to_numpy().astype(np.float64)
    ce_loc = df["ce_close_vs_range"].to_numpy().astype(np.float64) if "ce_close_vs_range" in df.columns else np.full(len(df), 0.5)
    pe_loc = df["pe_close_vs_range"].to_numpy().astype(np.float64) if "pe_close_vs_range" in df.columns else np.full(len(df), 0.5)
    ce_thr = float(np.nanquantile(np.abs(ce_rng), 0.95)) if len(ce_rng) else 0.0
    pe_thr = float(np.nanquantile(np.abs(pe_rng), 0.95)) if len(pe_rng) else 0.0
    ce_w = (np.abs(ce_rng) >= ce_thr) & (np.abs(ce_loc - 0.5) <= 0.20)
    pe_w = (np.abs(pe_rng) >= pe_thr) & (np.abs(pe_loc - 0.5) <= 0.20)
    return (ce_w | pe_w).astype(bool)


def _evaluate_xgb_pack(frame: pl.DataFrame, pack: Dict[str, Any]) -> Dict[str, Any]:
    fmap = dict(pack["feature_columns"])
    union_cols = list(dict.fromkeys(fmap["direction"] + fmap["spike"] + fmap["gain"] + fmap["stop"]))
    df = tuner.ensure_feature_cols(frame, union_cols)

    X_dir = df.select(fmap["direction"]).to_numpy().astype(np.float32)
    X_spk = df.select(fmap["spike"]).to_numpy().astype(np.float32)
    X_gain = df.select(fmap["gain"]).to_numpy().astype(np.float32)
    X_stop = df.select(fmap["stop"]).to_numpy().astype(np.float32)

    y_dir = df["y_direction"].to_numpy().astype(np.int32)
    y_spk = df["y_spike"].to_numpy().astype(np.int32)
    y_gain = df["y_gain"].to_numpy().astype(np.float32)
    y_stop = df["y_stop"].to_numpy().astype(np.float32)
    ret = df["ret_fwd_pct"].to_numpy().astype(np.float32)

    m = pack["models"]
    th = pack["thresholds"]
    p_dir = m["direction"].predict_proba(X_dir)[:, 1]
    p_spk = m["spike"].predict_proba(X_spk)[:, 1]
    pred_dir = (p_dir >= float(th["direction"])).astype(np.int32)
    pred_spk = (p_spk >= float(th["spike"])).astype(np.int32)
    pred_gain = m["gain"].predict(X_gain)
    pred_stop = m["stop"].predict(X_stop)
    wick_mask = _wick_proxy_from_pair(df)

    return _build_metric_block(
        y_dir=y_dir,
        pred_dir=pred_dir,
        y_spk=y_spk,
        pred_spk=pred_spk,
        y_gain=y_gain,
        pred_gain=pred_gain,
        y_stop=y_stop,
        pred_stop=pred_stop,
        ret_fwd_pct=ret,
        wick_mask=wick_mask,
    )


def _segment_eval_base_vs_candidate(
    seg_key: str,
    candidate_dir: Path,
    holdout_days: int,
) -> Dict[str, Any]:
    ds = tuner._segment_dataset(seg_key, holdout_days=holdout_days)
    test_df = ds["test_df"]
    full_df = pl.concat([ds["train_df"], ds["val_df"], ds["test_df"]], how="vertical_relaxed")

    base_dir = BASE_ULTRA_DIR / seg_key.lower()
    base_pack = _load_xgb_pack(base_dir)
    cand_pack = _load_xgb_pack(candidate_dir)

    base_test = _evaluate_xgb_pack(test_df, base_pack)
    base_full = _evaluate_xgb_pack(full_df, base_pack)
    cand_test = _evaluate_xgb_pack(test_df, cand_pack)
    cand_full = _evaluate_xgb_pack(full_df, cand_pack)

    delta_test = {
        "class_score": float(cand_test["class_score"] - base_test["class_score"]),
        "big_move_capture_spike_recall": float(cand_test["big_move_capture_spike_recall"] - base_test["big_move_capture_spike_recall"]),
        "extreme_wick_resilience": float(cand_test["extreme_wick_resilience"] - base_test["extreme_wick_resilience"]),
        "signal_rate": float(cand_test["signal_rate"] - base_test["signal_rate"]),
    }
    delta_full = {
        "class_score": float(cand_full["class_score"] - base_full["class_score"]),
        "big_move_capture_spike_recall": float(cand_full["big_move_capture_spike_recall"] - base_full["big_move_capture_spike_recall"]),
        "extreme_wick_resilience": float(cand_full["extreme_wick_resilience"] - base_full["extreme_wick_resilience"]),
        "signal_rate": float(cand_full["signal_rate"] - base_full["signal_rate"]),
    }
    rmse_test = {
        "gain": _rmse_improve_pct(cand_test["gain_rmse"], base_test["gain_rmse"]),
        "stop": _rmse_improve_pct(cand_test["stop_rmse"], base_test["stop_rmse"]),
        "combined": _rmse_improve_pct(cand_test["combined_rmse"], base_test["combined_rmse"]),
    }
    rmse_full = {
        "gain": _rmse_improve_pct(cand_full["gain_rmse"], base_full["gain_rmse"]),
        "stop": _rmse_improve_pct(cand_full["stop_rmse"], base_full["stop_rmse"]),
        "combined": _rmse_improve_pct(cand_full["combined_rmse"], base_full["combined_rmse"]),
    }
    rmse_disparity = {k: abs(float(rmse_test[k]) - float(rmse_full[k])) for k in rmse_test.keys()}

    hard_gate = {
        "class_score_non_negative": bool(delta_test["class_score"] >= 0.0),
        "gain_rmse_no_degradation": bool(rmse_test["gain"] >= 0.0 and rmse_full["gain"] >= 0.0),
        "stop_rmse_no_degradation": bool(rmse_test["stop"] >= 0.0 and rmse_full["stop"] >= 0.0),
        "combined_rmse_no_degradation": bool(rmse_test["combined"] >= 0.0 and rmse_full["combined"] >= 0.0),
    }
    hard_gate["all_pass"] = bool(
        hard_gate["class_score_non_negative"]
        and hard_gate["gain_rmse_no_degradation"]
        and hard_gate["stop_rmse_no_degradation"]
        and hard_gate["combined_rmse_no_degradation"]
    )

    return {
        "segment": seg_key,
        "holdout_dates": list(ds.get("holdout_dates") or []),
        "rows": {"test": int(len(test_df)), "full": int(len(full_df))},
        "base_pack": {"dir": str(base_dir), "thresholds": base_pack["thresholds"]},
        "candidate_pack": {"dir": str(candidate_dir), "thresholds": cand_pack["thresholds"]},
        "base": {"test": base_test, "full": base_full},
        "candidate": {"test": cand_test, "full": cand_full},
        "delta_candidate_minus_base": {"test": delta_test, "full": delta_full},
        "rmse_improvement_pct_candidate_vs_base": {"test": rmse_test, "full": rmse_full, "disparity_abs_pp": rmse_disparity},
        "hard_gate": hard_gate,
    }


def _compact(m: Mapping[str, Any]) -> Dict[str, Any]:
    keys = [
        "class_score",
        "big_move_capture_spike_recall",
        "extreme_wick_resilience",
        "signal_rate",
        "gain_rmse",
        "stop_rmse",
        "combined_rmse",
    ]
    return {k: _round(m.get(k)) for k in keys}


def _build_markdown(report: Dict[str, Any]) -> str:
    s1 = report["segments"]["INTRADAY_STOCKS_1M_DENOISE"]
    s15 = report["segments"]["INTRADAY_STOCKS_15M_BASE"]
    idx = report["segments"]["INTRADAY_INDEX_15M_STABILITY_V3"]

    lines: List[str] = [
        "# Pre-Production Research Audit",
        "",
        f"- Generated: {report.get('generated_at')}",
        f"- Holdout days: {report.get('holdout_days')}",
        "",
        "## Brain Context",
        "",
        f"- DNS fail local-PC rule seen: {report['brain_context']['posture_flags']['dns_fail_local_pc_rule_seen']}",
        f"- Ultra-hybrid production anchor seen: {report['brain_context']['posture_flags']['production_ultra_hybrid_anchor_seen']}",
        f"- Hard gate rule seen: {report['brain_context']['posture_flags']['hard_gate_rule_seen']}",
        "",
        "## INTRADAY_STOCKS_1M Denoise",
        "",
        f"- Holdout dates: {', '.join(s1['holdout_dates'])}",
        f"- Rows (train/test/full): {s1['rows']['train']} / {s1['rows']['test']} / {s1['rows']['full']}",
        f"- Raw test metrics: {_compact(s1['raw_1m']['test'])}",
        f"- Denoised test metrics: {_compact(s1['denoised_1m']['test'])}",
        f"- Delta test (denoised-raw): { {k: _round(v) for k, v in s1['delta_denoised_minus_raw']['test'].items()} }",
        f"- RMSE improve % test: { {k: _round(v, 2) for k, v in s1['rmse_improvement_pct_denoised_vs_raw']['test'].items()} }",
        f"- RMSE improve % full: { {k: _round(v, 2) for k, v in s1['rmse_improvement_pct_denoised_vs_raw']['full'].items()} }",
        f"- RMSE disparity abs (pp): { {k: _round(v, 2) for k, v in s1['rmse_improvement_pct_denoised_vs_raw']['disparity_abs_pp'].items()} }",
        f"- Hard gate pass: {s1['hard_gate']['all_pass']}",
        "",
        "## INTRADAY_STOCKS_1M vs INTRADAY_STOCKS_15M (Base)",
        "",
        f"- 1M denoised test: {_compact(s1['denoised_1m']['test'])}",
        f"- 15M base test: {_compact(s15['base']['test'])}",
        f"- 1M minus 15M (big_move_capture): {_round(s1['denoised_1m']['test']['big_move_capture_spike_recall'] - s15['base']['test']['big_move_capture_spike_recall'])}",
        f"- 1M minus 15M (wick_resilience): {_round(s1['denoised_1m']['test']['extreme_wick_resilience'] - s15['base']['test']['extreme_wick_resilience'])}",
        "",
        "## INTRADAY_INDEX_15M Current vs Stability_V3",
        "",
        f"- Holdout dates: {', '.join(idx['holdout_dates'])}",
        f"- Base test metrics: {_compact(idx['base']['test'])}",
        f"- Stability_v3 test metrics: {_compact(idx['candidate']['test'])}",
        f"- Delta test (candidate-base): { {k: _round(v) for k, v in idx['delta_candidate_minus_base']['test'].items()} }",
        f"- RMSE improve % test: { {k: _round(v, 2) for k, v in idx['rmse_improvement_pct_candidate_vs_base']['test'].items()} }",
        f"- RMSE improve % full: { {k: _round(v, 2) for k, v in idx['rmse_improvement_pct_candidate_vs_base']['full'].items()} }",
        f"- RMSE disparity abs (pp): { {k: _round(v, 2) for k, v in idx['rmse_improvement_pct_candidate_vs_base']['disparity_abs_pp'].items()} }",
        f"- Hard gate pass: {idx['hard_gate']['all_pass']}",
        "",
        "## Final Verdict",
        "",
        f"- Production ready: {', '.join(report['final_verdict']['production_ready']) or 'None'}",
        f"- Keep in shadow: {', '.join(report['final_verdict']['shadow_only']) or 'None'}",
        f"- Notes: {', '.join(report['final_verdict']['notes'])}",
        "",
    ]
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    holdout_days = 2

    brain = _brain_context()
    stock_symbols = _extract_intraday_symbols("INTRADAY_STOCKS_15M", holdout_days=holdout_days)

    one_min_raw = _load_stocks_1m_aggregate(stock_symbols)
    one_min_feat = _build_1m_feature_frame(one_min_raw)
    one_min_eval = _evaluate_1m_raw_vs_denoised(one_min_feat, holdout_days=holdout_days)

    stocks_15m_base = _segment_eval_base_vs_candidate(
        seg_key="INTRADAY_STOCKS_15M",
        candidate_dir=BASE_ULTRA_DIR / "intraday_stocks_15m",
        holdout_days=holdout_days,
    )
    index_v3 = _segment_eval_base_vs_candidate(
        seg_key="INTRADAY_INDEX_15M",
        candidate_dir=SHADOW_STABILITY_V3_DIR,
        holdout_days=holdout_days,
    )

    production_ready: List[str] = []
    shadow_only: List[str] = []
    notes: List[str] = []

    if one_min_eval["hard_gate"]["all_pass"]:
        production_ready.append("INTRADAY_STOCKS_1M_DENOISE")
    else:
        shadow_only.append("INTRADAY_STOCKS_1M_DENOISE")
        notes.append("1m_denoise_failed_hard_gate")

    if index_v3["hard_gate"]["all_pass"]:
        production_ready.append("INTRADAY_INDEX_15M_STABILITY_V3")
    else:
        shadow_only.append("INTRADAY_INDEX_15M_STABILITY_V3")
        notes.append("index_stability_v3_failed_hard_gate")

    cap_delta_1m_vs_15m = (
        one_min_eval["denoised_1m"]["test"]["big_move_capture_spike_recall"]
        - stocks_15m_base["base"]["test"]["big_move_capture_spike_recall"]
    )
    wick_delta_1m_vs_15m = (
        one_min_eval["denoised_1m"]["test"]["extreme_wick_resilience"]
        - stocks_15m_base["base"]["test"]["extreme_wick_resilience"]
    )
    notes.append(f"stocks_1m_vs_15m_bigmove_capture_delta_test={_round(cap_delta_1m_vs_15m)}")
    notes.append(f"stocks_1m_vs_15m_wick_resilience_delta_test={_round(wick_delta_1m_vs_15m)}")

    report: Dict[str, Any] = {
        "generated_at": _now_iso(),
        "holdout_days": int(holdout_days),
        "brain_context": brain,
        "segments": {
            "INTRADAY_STOCKS_1M_DENOISE": one_min_eval,
            "INTRADAY_STOCKS_15M_BASE": stocks_15m_base,
            "INTRADAY_INDEX_15M_STABILITY_V3": index_v3,
        },
        "final_verdict": {
            "production_ready": production_ready,
            "shadow_only": shadow_only,
            "notes": notes,
            "hard_gate_rule": {
                "class_score_non_negative": True,
                "no_rmse_degradation_gain_stop_combined": True,
            },
        },
    }

    ts = _now_ts()
    out_json = LOGS_DIR / f"sandbox_preprod_research_audit_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_preprod_research_audit_{ts}.md"
    latest_json = LOGS_DIR / "sandbox_preprod_research_audit_latest.json"
    latest_md = LOGS_DIR / "sandbox_preprod_research_audit_latest.md"

    payload = json.dumps(report, indent=2, default=str)
    out_json.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")
    md = _build_markdown(report)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
