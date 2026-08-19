#!/usr/bin/env python3
"""
Sandbox study for a standalone NIFTY 1m pre-gate model.

Scope:
- Uses only OhlcData NIFTY rows (CE/PE/FUT/EQ), last 3 months from OhlcData max date.
- Builds day-level opening-session (09:15-09:45) features + calculus-style derivatives.
- Applies noise filtering + feature pruning.
- Runs time-ordered 5-fold CV sweep with learning-rate and class-weight tuning.
- Reports compatibility metrics with current ultra-hybrid runtime posture.

Safety:
- Does NOT modify ultra-hybrid production artifacts.
- Does NOT write to DuckDB.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import precision_score, recall_score, f1_score

from settings import DB_PATH, XGB_TRAINING_CONFIG
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
OHLC_ROOT = ROOT / "OhlcData"
LOGS_DIR = ROOT / "logs"


def _ohlc_files() -> List[str]:
    files = [str(p) for p in OHLC_ROOT.rglob("*.parquet") if p.is_file()]
    if not files:
        raise RuntimeError(f"No parquet files found in {OHLC_ROOT}")
    return files


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return default
        return v
    except Exception:
        return default


def _safe_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    uniq = np.unique(y_true)
    if uniq.size < 2:
        return 0.5
    # Balanced accuracy = mean recall over classes.
    vals = []
    for c in uniq:
        mask = (y_true == c)
        if np.sum(mask) == 0:
            continue
        vals.append(float(np.mean((y_pred[mask] == c).astype(np.float64))))
    if not vals:
        return 0.5
    return float(np.mean(vals))


def _calc_obv(close_arr: np.ndarray, vol_arr: np.ndarray) -> np.ndarray:
    n = len(close_arr)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if close_arr[i] > close_arr[i - 1]:
            out[i] = out[i - 1] + vol_arr[i]
        elif close_arr[i] < close_arr[i - 1]:
            out[i] = out[i - 1] - vol_arr[i]
        else:
            out[i] = out[i - 1]
    return out


def load_ultra_snapshot() -> Dict[str, Any]:
    snap: Dict[str, Any] = {
        "trainer_config_snapshot": {
            "direction_threshold_metric": XGB_TRAINING_CONFIG.get("direction_threshold_metric"),
            "early_stopping_rounds": XGB_TRAINING_CONFIG.get("early_stopping_rounds"),
            "direction_early_stopping_rounds": XGB_TRAINING_CONFIG.get("direction_early_stopping_rounds"),
            "xgb_direction_params": XGB_TRAINING_CONFIG.get("xgb_direction_params", {}),
            "xgb_spike_params": XGB_TRAINING_CONFIG.get("xgb_spike_params", {}),
            "direction_scale_pos_weight_alpha": XGB_TRAINING_CONFIG.get("direction_scale_pos_weight_alpha"),
            "direction_scale_pos_weight_cap": XGB_TRAINING_CONFIG.get("direction_scale_pos_weight_cap"),
        },
        "ultra_meta_snapshot": {},
    }
    for seg in ("intraday_index_15m", "eod_index", "intraday_stocks_15m", "eod_stocks"):
        p = ROOT / "models" / "ultra_hybrid" / seg / "meta.json"
        if not p.exists():
            continue
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
            best = (meta.get("best") or {})
            snap["ultra_meta_snapshot"][seg] = {
                "threshold": best.get("threshold"),
                "params": best.get("params", {}),
            }
        except Exception:
            continue
    return snap


def resolve_ohlc_3m_window(files: List[str]) -> Tuple[pd.Timestamp, pd.Timestamp]:
    con = duckdb.connect()
    q = """
    select
      min(cast(cast(Datetime as timestamp) as date)) as dmin,
      max(cast(cast(Datetime as timestamp) as date)) as dmax
    from read_parquet($files)
    where (upper("Name")='NIFTY' or upper(Symbol)='NIFTY 50')
      and upper(Type) in ('CE','PE','FUT','EQ')
    """
    row = con.execute(q, {"files": files}).fetchone()
    if not row or row[1] is None:
        raise RuntimeError("Unable to resolve NIFTY OhlcData date range.")
    dmax = pd.Timestamp(row[1])
    dmin = dmax - pd.Timedelta(days=92)  # ~3 months
    return dmin.normalize(), dmax.normalize()


def load_minute_frames(files: List[str], dmin: pd.Timestamp, dmax: pd.Timestamp) -> Tuple[pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect()
    base_filter = """
      (upper("Name")='NIFTY' or upper(Symbol)='NIFTY 50')
      and upper(Type) in ('CE','PE','FUT','EQ')
      and cast(cast(Datetime as timestamp) as date) between $dmin and $dmax
    """
    under_sql = f"""
    with raw as (
      select
        cast(Datetime as timestamp) as ts,
        cast(cast(Datetime as timestamp) as date) as d,
        upper(Type) as typ,
        cast(Open as double) as open,
        cast(High as double) as high,
        cast(Low as double) as low,
        cast(Close as double) as close,
        cast(Volume as double) as volume
      from read_parquet($files)
      where {base_filter}
    )
    select
      d,
      typ,
      date_trunc('minute', ts) as minute_ts,
      first(open order by ts) as open_m,
      max(high) as high_m,
      min(low) as low_m,
      last(close order by ts) as close_m,
      sum(coalesce(volume,0.0)) as vol_m
    from raw
    where typ in ('FUT','EQ')
    group by 1,2,3
    order by 1,2,3
    """
    opt_sql = f"""
    with raw as (
      select
        cast(Datetime as timestamp) as ts,
        cast(cast(Datetime as timestamp) as date) as d,
        upper(Type) as typ,
        cast(Open as double) as open,
        cast(Close as double) as close,
        cast(Volume as double) as volume,
        cast(OI as double) as oi
      from read_parquet($files)
      where {base_filter}
    )
    select
      d,
      typ,
      date_trunc('minute', ts) as minute_ts,
      first(open order by ts) as open_m,
      case
        when abs(sum(coalesce(volume,0.0))) > 1e-9
        then sum(coalesce(close,0.0) * coalesce(volume,0.0)) / sum(coalesce(volume,0.0))
        else avg(close)
      end as close_m,
      sum(coalesce(volume,0.0)) as vol_m,
      sum(coalesce(oi,0.0)) as oi_m
    from raw
    where typ in ('CE','PE')
    group by 1,2,3
    order by 1,2,3
    """

    under = con.execute(under_sql, {"files": files, "dmin": dmin.date(), "dmax": dmax.date()}).fetchdf()
    opt = con.execute(opt_sql, {"files": files, "dmin": dmin.date(), "dmax": dmax.date()}).fetchdf()
    if under.empty or opt.empty:
        raise RuntimeError("Minute-level frame build failed for under/option lanes.")

    under["minute_ts"] = pd.to_datetime(under["minute_ts"])
    under["d"] = pd.to_datetime(under["d"]).dt.date
    opt["minute_ts"] = pd.to_datetime(opt["minute_ts"])
    opt["d"] = pd.to_datetime(opt["d"]).dt.date
    return under, opt


def _slice_open_window(df: pd.DataFrame) -> pd.DataFrame:
    t = df["minute_ts"].dt.time
    return df[(t >= time(9, 15)) & (t <= time(9, 45))].copy()


def _slice_first_30(df: pd.DataFrame) -> pd.DataFrame:
    t = df["minute_ts"].dt.time
    return df[(t >= time(9, 15)) & (t < time(9, 45))].copy()


def _slice_first_15(df: pd.DataFrame) -> pd.DataFrame:
    t = df["minute_ts"].dt.time
    return df[(t >= time(9, 15)) & (t < time(9, 30))].copy()


def _slice_last_15(df: pd.DataFrame) -> pd.DataFrame:
    t = df["minute_ts"].dt.time
    return df[(t >= time(9, 30)) & (t <= time(9, 45))].copy()


def build_day_feature_frame(under: pd.DataFrame, opt: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    all_days = sorted(set(under["d"].unique().tolist()) & set(opt["d"].unique().tolist()))
    day_last_close: Dict[Any, float] = {}

    for d in all_days:
        u_day = under[under["d"] == d].copy()
        eq = u_day[u_day["typ"] == "EQ"].sort_values("minute_ts")
        fut = u_day[u_day["typ"] == "FUT"].sort_values("minute_ts")
        anchor = eq if len(eq) > 0 else fut
        if len(anchor) == 0:
            continue

        win = _slice_open_window(anchor)
        first30 = _slice_first_30(anchor)
        first15 = _slice_first_15(anchor)
        last15 = _slice_last_15(anchor)
        if win.empty or first30.empty:
            continue

        open_candidates = win[win["minute_ts"].dt.time >= time(9, 15)]
        if open_candidates.empty:
            continue
        open_915 = _safe_float(open_candidates.iloc[0]["open_m"], default=np.nan)
        close_945 = _safe_float(win.iloc[-1]["close_m"], default=np.nan)
        hi_30 = _safe_float(first30["high_m"].max(), default=np.nan)
        lo_30 = _safe_float(first30["low_m"].min(), default=np.nan)
        vol_first_15 = _safe_float(first15["vol_m"].sum(), default=0.0)
        vol_last_15 = _safe_float(last15["vol_m"].sum(), default=0.0)
        day_close = _safe_float(anchor.iloc[-1]["close_m"], default=np.nan)
        if not np.isfinite(open_915) or abs(open_915) < 1e-9:
            continue

        o_day = opt[opt["d"] == d].copy()
        ce = o_day[o_day["typ"] == "CE"].sort_values("minute_ts")
        pe = o_day[o_day["typ"] == "PE"].sort_values("minute_ts")
        if ce.empty or pe.empty:
            continue

        def side_feats(side_df: pd.DataFrame, prefix: str) -> Dict[str, float]:
            side_win = _slice_open_window(side_df)
            side_30 = _slice_first_30(side_df)
            side_15a = _slice_first_15(side_df)
            side_15b = _slice_last_15(side_df)
            if side_win.empty or side_30.empty:
                return {}

            # Use lane close at minute aggregation level.
            c_arr = side_win["close_m"].to_numpy(dtype=np.float64)
            v_arr = side_win["vol_m"].to_numpy(dtype=np.float64)
            oi_arr = side_win["oi_m"].to_numpy(dtype=np.float64)
            obv = _calc_obv(c_arr, v_arr)

            open_px = _safe_float(side_win.iloc[0]["open_m"], default=0.0)
            close_930 = _safe_float(
                side_win[side_win["minute_ts"].dt.time <= time(9, 30)]["close_m"].iloc[-1]
                if len(side_win[side_win["minute_ts"].dt.time <= time(9, 30)]) > 0
                else side_win.iloc[min(len(side_win) - 1, max(0, len(side_win) // 2 - 1))]["close_m"],
                default=0.0,
            )
            close_945 = _safe_float(side_win.iloc[-1]["close_m"], default=0.0)
            price_vel_15 = ((close_930 / open_px) - 1.0) * 100.0 if abs(open_px) > 1e-9 else 0.0
            price_vel_30 = ((close_945 / open_px) - 1.0) * 100.0 if abs(open_px) > 1e-9 else 0.0
            price_acc_30 = price_vel_30 - price_vel_15

            oi_first = _safe_float(oi_arr[0], default=0.0)
            oi_last = _safe_float(oi_arr[-1], default=0.0)
            oi_vel = ((oi_last / oi_first) - 1.0) if abs(oi_first) > 1e-9 else 0.0
            oi_drop = min(0.0, oi_vel)

            vol_oi_corr = 0.0
            if len(side_win) >= 5:
                corr = pd.Series(v_arr).corr(pd.Series(oi_arr))
                vol_oi_corr = _safe_float(corr, default=0.0)

            obv_30 = _safe_float(obv[-1] if len(obv) else 0.0, default=0.0)
            mid_idx = max(0, len(obv) // 2 - 1)
            obv_slope_30 = _safe_float(obv_30 - (obv[mid_idx] if len(obv) else 0.0), default=0.0)
            obv_impulse = obv_slope_30 * price_vel_30

            vol_30 = _safe_float(side_30["vol_m"].sum(), default=0.0)
            oi_30 = _safe_float(side_30["oi_m"].sum(), default=0.0)
            vol_acc = (_safe_float(side_15b["vol_m"].sum(), default=0.0) + 1.0) / (
                _safe_float(side_15a["vol_m"].sum(), default=0.0) + 1.0
            )

            return {
                f"{prefix}_vol_30": float(vol_30),
                f"{prefix}_oi_30": float(oi_30),
                f"{prefix}_price_vel_15": float(price_vel_15),
                f"{prefix}_price_vel_30": float(price_vel_30),
                f"{prefix}_price_acc_30": float(price_acc_30),
                f"{prefix}_oi_vel_30": float(oi_vel),
                f"{prefix}_oi_drop_30": float(oi_drop),
                f"{prefix}_vol_oi_corr_30": float(vol_oi_corr),
                f"{prefix}_obv_30": float(obv_30),
                f"{prefix}_obv_slope_30": float(obv_slope_30),
                f"{prefix}_obv_impulse": float(obv_impulse),
                f"{prefix}_vol_acc_30": float(vol_acc),
            }

        ce_f = side_feats(ce, "ce")
        pe_f = side_feats(pe, "pe")
        if not ce_f or not pe_f:
            continue

        rows.append({
            "date": d,
            "open_915": open_915,
            "close_945": close_945,
            "hi_30": hi_30,
            "lo_30": lo_30,
            "day_last_close": day_close,
            "vol_first_15": vol_first_15,
            "vol_last_15": vol_last_15,
            **ce_f,
            **pe_f,
        })
        day_last_close[d] = day_close

    if not rows:
        raise RuntimeError("No day-level rows built for 3M NIFTY window.")

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df["prev_close"] = df["day_last_close"].shift(1)

    # Base session features.
    df["gap_pct"] = np.where(np.abs(df["prev_close"]) > 1e-9, ((df["open_915"] / df["prev_close"]) - 1.0) * 100.0, np.nan)
    df["open_range_pct"] = np.where(np.abs(df["open_915"]) > 1e-9, ((df["hi_30"] - df["lo_30"]) / df["open_915"]) * 100.0, np.nan)
    df["vol_ratio_cepe"] = (df["ce_vol_30"] + 1.0) / (df["pe_vol_30"] + 1.0)
    df["oi_ratio_cepe"] = (df["ce_oi_30"] + 1.0) / (df["pe_oi_30"] + 1.0)
    df["vol_acceleration"] = (df["vol_last_15"] + 1.0) / (df["vol_first_15"] + 1.0)
    df["follow_through_pct"] = np.where(np.abs(df["open_915"]) > 1e-9, ((df["close_945"] / df["open_915"]) - 1.0) * 100.0, np.nan)
    df["price_range_vs_gap"] = np.where(np.abs(df["gap_pct"]) > 1e-9, df["open_range_pct"] / np.abs(df["gap_pct"]), np.nan)

    # Calculus-style derivatives and interaction terms.
    df["gap_abs"] = np.abs(df["gap_pct"])
    df["gap_sign"] = np.sign(df["gap_pct"])
    df["follow_abs"] = np.abs(df["follow_through_pct"])
    df["follow_sign"] = np.sign(df["follow_through_pct"])
    df["range_x_follow"] = df["open_range_pct"] * df["follow_through_pct"]
    df["range_minus_follow_abs"] = df["open_range_pct"] - df["follow_abs"]
    df["follow_minus_gap"] = df["follow_through_pct"] - df["gap_pct"]
    df["vol_oi_pressure"] = np.log((df["vol_ratio_cepe"] + 1e-6) / (df["oi_ratio_cepe"] + 1e-6))
    df["cepe_price_vel_spread"] = df["ce_price_vel_30"] - df["pe_price_vel_30"]
    df["cepe_price_acc_spread"] = df["ce_price_acc_30"] - df["pe_price_acc_30"]
    df["cepe_obv_slope_spread"] = df["ce_obv_slope_30"] - df["pe_obv_slope_30"]
    df["cepe_oi_drop_spread"] = df["ce_oi_drop_30"] - df["pe_oi_drop_30"]
    df["ce_oi_drop_x_obv"] = df["ce_oi_drop_30"] * df["ce_obv_slope_30"]
    df["pe_oi_drop_x_obv"] = df["pe_oi_drop_30"] * df["pe_obv_slope_30"]

    # Stabilize noisy heavy-tail fields.
    feature_cols = [c for c in df.columns if c not in {"date", "open_915", "close_945", "hi_30", "lo_30", "day_last_close", "prev_close"}]
    for c in feature_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        q1 = s.quantile(0.01)
        q99 = s.quantile(0.99)
        if np.isfinite(q1) and np.isfinite(q99) and q99 > q1:
            df[c] = s.clip(lower=q1, upper=q99)
        else:
            df[c] = s

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def load_label_base(date_min: pd.Timestamp, date_max: pd.Timestamp) -> pd.DataFrame:
    con = duckdb.connect(DB_PATH, read_only=True)
    intraday_table = intraday_research_table()
    sql = f"""
    select
      cast(ts as timestamp) as ts,
      cast(date as date) as date,
      cast(strike as double) as strike,
      upper(option_type) as option_type,
      cast(underlying_price as double) as underlying_price
    from {intraday_table}
    where upper(symbol)='NIFTY'
      and option_type in ('CE','PE')
      and cast(date as date) between ? and ?
      and cast(ts as time) >= time '09:15:00'
      and cast(ts as time) <= time '14:45:00'
      and underlying_price is not null
      and strike is not null
    order by date, ts
    """
    raw = con.execute(sql, [date_min.date(), date_max.date()]).fetchdf()
    if raw.empty:
        return pd.DataFrame(columns=["date", "realized_move_pct"])

    labels: List[Dict[str, Any]] = []
    for d, day in raw.groupby("date", sort=True):
        day = day.sort_values("ts")
        open_ts = day["ts"].min()
        open_slice = day[day["ts"] == open_ts].copy()
        if open_slice.empty:
            continue
        und_open = _safe_float(open_slice["underlying_price"].median(), default=np.nan)
        if not np.isfinite(und_open) or abs(und_open) < 1e-9:
            continue
        open_slice["dist"] = (open_slice["strike"] - und_open).abs()
        atm = _safe_float(open_slice.sort_values(["dist", "strike"]).iloc[0]["strike"], default=np.nan)
        if not np.isfinite(atm):
            continue
        atm_day = day[day["strike"] == atm]
        if atm_day.empty:
            continue
        if not {"CE", "PE"}.issubset(set(atm_day["option_type"].unique().tolist())):
            continue
        und_series = atm_day.sort_values("ts")["underlying_price"].dropna()
        if und_series.empty:
            continue
        und_start = _safe_float(und_series.iloc[0], default=np.nan)
        und_end = _safe_float(und_series.iloc[-1], default=np.nan)
        if not np.isfinite(und_start) or abs(und_start) < 1e-9:
            continue
        move_pct = ((und_end / und_start) - 1.0) * 100.0
        labels.append({
            "date": pd.to_datetime(d).date(),
            "realized_move_pct": float(move_pct),
        })
    return pd.DataFrame(labels)


def prune_features(df: pd.DataFrame, feature_cols: List[str], label_col: str) -> Tuple[List[str], Dict[str, Any]]:
    work = df[feature_cols + [label_col]].copy()
    removed_missing: List[str] = []
    removed_low_var: List[str] = []
    removed_corr: List[str] = []
    removed_zero_imp: List[str] = []

    for c in feature_cols:
        miss = float(work[c].isna().mean())
        if miss > 0.20:
            removed_missing.append(c)

    keep = [c for c in feature_cols if c not in set(removed_missing)]

    # Impute now for variance/correlation checks.
    for c in keep:
        med = _safe_float(work[c].median(skipna=True), default=0.0)
        work[c] = pd.to_numeric(work[c], errors="coerce").fillna(med)

    var = work[keep].var(axis=0).fillna(0.0)
    for c in keep:
        if float(var.get(c, 0.0)) <= 1e-12:
            removed_low_var.append(c)
    keep = [c for c in keep if c not in set(removed_low_var)]

    if len(keep) >= 2:
        corr = work[keep].corr().abs().fillna(0.0)
        for i, c in enumerate(keep):
            if c in removed_corr:
                continue
            for c2 in keep[i + 1:]:
                if c2 in removed_corr:
                    continue
                if float(corr.loc[c, c2]) > 0.95:
                    # Drop lower-variance feature.
                    if float(var.get(c, 0.0)) >= float(var.get(c2, 0.0)):
                        removed_corr.append(c2)
                    else:
                        removed_corr.append(c)
                        break
    keep = [c for c in keep if c not in set(removed_corr)]

    # Mild model-based pruning.
    if len(keep) >= 8:
        n = len(work)
        split = max(20, int(n * 0.8))
        tr = work.iloc[:split]
        x = tr[keep].to_numpy(dtype=np.float32)
        y = tr[label_col].to_numpy(dtype=np.int32)
        pos = float(np.sum(y == 1))
        neg = float(np.sum(y == 0))
        spw = float(neg / pos) if pos > 0 and neg > 0 else 1.0
        pilot = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            max_depth=3,
            learning_rate=0.05,
            n_estimators=120,
            n_jobs=6,
            scale_pos_weight=spw,
        )
        pilot.fit(x, y, verbose=False)
        imp = pilot.feature_importances_
        z = [keep[i] for i, v in enumerate(imp) if float(v) <= 1e-12]
        if len(keep) - len(z) >= 6:
            removed_zero_imp.extend(z)
    keep = [c for c in keep if c not in set(removed_zero_imp)]

    if len(keep) < 6:
        keep = feature_cols[: min(6, len(feature_cols))]

    info = {
        "initial_feature_count": len(feature_cols),
        "final_feature_count": len(keep),
        "removed_missing_gt20pct": removed_missing,
        "removed_low_variance": removed_low_var,
        "removed_high_correlation": removed_corr,
        "removed_zero_importance_pilot": removed_zero_imp,
        "final_features": keep,
    }
    return keep, info


@dataclass
class CandidateResult:
    label_threshold_abs_move_pct: float
    n_estimators: int
    learning_rate: float
    scale_pos_alpha: float
    mean_balanced_accuracy: float
    mean_precision: float
    mean_recall: float
    mean_f1: float
    mean_overfit_gap: float
    allow_rate_oof: float
    directional_capture_oof: float
    directional_precision_oof: float
    score: float
    folds: List[Dict[str, Any]]
    feature_importance_mean: Dict[str, float]


def evaluate_candidate(
    df: pd.DataFrame,
    feature_cols: List[str],
    label_col: str,
    n_estimators: int,
    learning_rate: float,
    scale_pos_alpha: float,
) -> CandidateResult:
    x = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[label_col].to_numpy(dtype=np.int32)
    tscv = TimeSeriesSplit(n_splits=5)

    folds: List[Dict[str, Any]] = []
    all_pred = np.zeros(len(df), dtype=np.int32)
    all_true = y.copy()
    valid_mask = np.zeros(len(df), dtype=bool)
    importances: List[np.ndarray] = []

    for fi, (tr_idx, te_idx) in enumerate(tscv.split(x), start=1):
        x_tr, x_te = x[tr_idx], x[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        pos = float(np.sum(y_tr == 1))
        neg = float(np.sum(y_tr == 0))
        raw_spw = float(neg / pos) if pos > 0 and neg > 0 else 1.0
        eff_spw = 1.0 + max(0.0, (raw_spw - 1.0)) * float(scale_pos_alpha)
        eff_spw = min(6.0, eff_spw)

        model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            max_depth=3,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            subsample=0.90,
            colsample_bytree=0.85,
            min_child_weight=6,
            reg_alpha=0.4,
            reg_lambda=2.5,
            gamma=0.08,
            n_jobs=6,
            scale_pos_weight=eff_spw,
        )
        model.fit(x_tr, y_tr, verbose=False)
        p_te = (model.predict_proba(x_te)[:, 1] >= 0.5).astype(np.int32)
        p_tr = (model.predict_proba(x_tr)[:, 1] >= 0.5).astype(np.int32)

        bal_te = _safe_balanced_accuracy(y_te, p_te)
        bal_tr = _safe_balanced_accuracy(y_tr, p_tr)
        overfit_gap = float(bal_tr - bal_te)
        prec = float(precision_score(y_te, p_te, zero_division=0))
        rec = float(recall_score(y_te, p_te, zero_division=0))
        f1 = float(f1_score(y_te, p_te, zero_division=0))

        folds.append({
            "fold": fi,
            "balanced_accuracy_test": bal_te,
            "precision_test": prec,
            "recall_test": rec,
            "f1_test": f1,
            "balanced_accuracy_train": bal_tr,
            "overfit_gap_train_minus_test": overfit_gap,
            "scale_pos_weight_raw": raw_spw,
            "scale_pos_weight_effective": eff_spw,
        })

        all_pred[te_idx] = p_te
        valid_mask[te_idx] = True
        importances.append(model.feature_importances_)

    mm_bal = float(np.mean([f["balanced_accuracy_test"] for f in folds]))
    mm_prec = float(np.mean([f["precision_test"] for f in folds]))
    mm_rec = float(np.mean([f["recall_test"] for f in folds]))
    mm_f1 = float(np.mean([f["f1_test"] for f in folds]))
    mm_gap = float(np.mean([f["overfit_gap_train_minus_test"] for f in folds]))

    y_oof = all_true[valid_mask]
    p_oof = all_pred[valid_mask]
    allow_rate = float(np.mean(p_oof)) if len(p_oof) else 0.0
    dir_capture = float(recall_score(y_oof, p_oof, zero_division=0)) if len(p_oof) else 0.0
    dir_prec = float(precision_score(y_oof, p_oof, zero_division=0)) if len(p_oof) else 0.0

    # Joint selection score: quality + compatibility - overfit penalty.
    compat = 1.0 - abs(allow_rate - 0.40)
    penalty = max(0.0, mm_gap - 0.12)
    score = (1.00 * mm_bal) + (0.22 * mm_f1) + (0.12 * mm_prec) + (0.10 * compat) - (0.50 * penalty)

    imp_mean = np.mean(np.vstack(importances), axis=0) if importances else np.zeros(len(feature_cols))
    imp = {feature_cols[i]: float(imp_mean[i]) for i in range(len(feature_cols))}

    return CandidateResult(
        label_threshold_abs_move_pct=0.0,  # filled by caller
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        scale_pos_alpha=scale_pos_alpha,
        mean_balanced_accuracy=mm_bal,
        mean_precision=mm_prec,
        mean_recall=mm_rec,
        mean_f1=mm_f1,
        mean_overfit_gap=mm_gap,
        allow_rate_oof=allow_rate,
        directional_capture_oof=dir_capture,
        directional_precision_oof=dir_prec,
        score=float(score),
        folds=folds,
        feature_importance_mean=imp,
    )


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    files = _ohlc_files()
    ultra_snap = load_ultra_snapshot()
    dmin, dmax = resolve_ohlc_3m_window(files)
    under, opt = load_minute_frames(files, dmin=dmin, dmax=dmax)
    feat = build_day_feature_frame(under, opt)
    feat = feat[(pd.to_datetime(feat["date"]) >= dmin) & (pd.to_datetime(feat["date"]) <= dmax)].copy()
    feat["date"] = pd.to_datetime(feat["date"]).dt.date

    label_base = load_label_base(dmin, dmax)
    if label_base.empty:
        raise RuntimeError("No DuckDB label base rows for selected 3-month window.")
    label_base["date"] = pd.to_datetime(label_base["date"]).dt.date

    base_cols = [
        "gap_pct", "open_range_pct", "vol_ratio_cepe", "oi_ratio_cepe", "vol_acceleration",
        "follow_through_pct", "price_range_vs_gap",
    ]
    calc_cols = [
        "gap_abs", "gap_sign", "follow_abs", "follow_sign", "range_x_follow",
        "range_minus_follow_abs", "follow_minus_gap", "vol_oi_pressure",
        "ce_price_vel_15", "ce_price_vel_30", "ce_price_acc_30", "ce_oi_vel_30",
        "ce_oi_drop_30", "ce_vol_oi_corr_30", "ce_obv_30", "ce_obv_slope_30", "ce_obv_impulse", "ce_vol_acc_30",
        "pe_price_vel_15", "pe_price_vel_30", "pe_price_acc_30", "pe_oi_vel_30",
        "pe_oi_drop_30", "pe_vol_oi_corr_30", "pe_obv_30", "pe_obv_slope_30", "pe_obv_impulse", "pe_vol_acc_30",
        "cepe_price_vel_spread", "cepe_price_acc_spread", "cepe_obv_slope_spread", "cepe_oi_drop_spread",
        "ce_oi_drop_x_obv", "pe_oi_drop_x_obv",
    ]
    all_features = [c for c in (base_cols + calc_cols) if c in feat.columns]

    # Build reference labels for pruning (middle threshold 0.40%).
    ref = feat.merge(label_base, on="date", how="inner")
    ref["label_ref"] = (np.abs(ref["realized_move_pct"]) >= 0.40).astype(np.int32)
    # Fill numeric features before pruning.
    for c in all_features:
        med = _safe_float(pd.to_numeric(ref[c], errors="coerce").median(skipna=True), default=0.0)
        ref[c] = pd.to_numeric(ref[c], errors="coerce").fillna(med)
    ref = ref.replace([np.inf, -np.inf], np.nan).dropna(subset=["label_ref"]).sort_values("date").reset_index(drop=True)

    pruned, prune_info = prune_features(ref, all_features, label_col="label_ref")

    label_thresholds = [0.30, 0.35, 0.40, 0.45, 0.50]  # 5 thresholds
    estimator_grid = [80, 120, 180, 240, 320]          # 5 estimators
    lr_grid = [0.03, 0.05, 0.08, 0.10, 0.12]           # 5 learning rates
    alpha_grid = [0.6, 0.8, 1.0]                       # class-weight adjustment

    candidates: List[Dict[str, Any]] = []
    total = len(label_thresholds) * len(estimator_grid) * len(lr_grid) * len(alpha_grid)
    done = 0

    min_days_for_eval = 45
    per_threshold_days: Dict[str, int] = {}
    per_threshold_label_dist: Dict[str, Dict[str, int]] = {}
    per_threshold_warnings: Dict[str, str] = {}

    for thr in label_thresholds:
        ds = feat.merge(label_base, on="date", how="inner").copy()
        ds["label"] = (np.abs(ds["realized_move_pct"]) >= thr).astype(np.int32)
        for c in pruned:
            med = _safe_float(pd.to_numeric(ds[c], errors="coerce").median(skipna=True), default=0.0)
            ds[c] = pd.to_numeric(ds[c], errors="coerce").fillna(med)
        ds = ds.replace([np.inf, -np.inf], np.nan)
        ds = ds.dropna(subset=pruned + ["label"]).sort_values("date").reset_index(drop=True)

        dcnt = int(len(ds))
        per_threshold_days[f"{thr:.2f}"] = dcnt
        l0 = int((ds["label"] == 0).sum())
        l1 = int((ds["label"] == 1).sum())
        per_threshold_label_dist[f"{thr:.2f}"] = {"0": l0, "1": l1}
        if dcnt < min_days_for_eval:
            per_threshold_warnings[f"{thr:.2f}"] = (
                f"insufficient_days_for_cv: {dcnt} < {min_days_for_eval}"
            )
            continue
        if ds["label"].nunique() < 2:
            continue

        for n in estimator_grid:
            for lr in lr_grid:
                for alpha in alpha_grid:
                    done += 1
                    res = evaluate_candidate(
                        df=ds,
                        feature_cols=pruned,
                        label_col="label",
                        n_estimators=n,
                        learning_rate=lr,
                        scale_pos_alpha=alpha,
                    )
                    res.label_threshold_abs_move_pct = float(thr)
                    candidates.append({
                        "label_threshold_abs_move_pct": res.label_threshold_abs_move_pct,
                        "n_estimators": res.n_estimators,
                        "learning_rate": res.learning_rate,
                        "scale_pos_alpha": res.scale_pos_alpha,
                        "mean_balanced_accuracy": res.mean_balanced_accuracy,
                        "mean_precision": res.mean_precision,
                        "mean_recall": res.mean_recall,
                        "mean_f1": res.mean_f1,
                        "mean_overfit_gap": res.mean_overfit_gap,
                        "allow_rate_oof": res.allow_rate_oof,
                        "directional_capture_oof": res.directional_capture_oof,
                        "directional_precision_oof": res.directional_precision_oof,
                        "score": res.score,
                        "folds": res.folds,
                        "feature_importance_mean": res.feature_importance_mean,
                    })
                    if done % 25 == 0 or done == total:
                        print(
                            f"[sandbox-1m] {done}/{total} "
                            f"thr={thr:.2f} n={n} lr={lr:.2f} alpha={alpha:.2f} "
                            f"bal={res.mean_balanced_accuracy:.4f} f1={res.mean_f1:.4f} score={res.score:.4f}",
                            flush=True,
                        )

    if not candidates:
        raise RuntimeError("No valid candidates produced (insufficient day-count/class variance).")

    ranked = sorted(
        candidates,
        key=lambda c: (
            float(c["score"]),
            float(c["mean_balanced_accuracy"]),
            float(c["mean_f1"]),
            float(c["mean_precision"]),
        ),
        reverse=True,
    )
    best = ranked[0]
    top10 = ranked[:10]

    # Compatibility with ultra-hybrid pre-filter expectations.
    compat = {
        "allow_rate_target_band": [0.20, 0.80],
        "best_allow_rate": float(best["allow_rate_oof"]),
        "best_directional_capture_oof": float(best["directional_capture_oof"]),
        "best_directional_precision_oof": float(best["directional_precision_oof"]),
        "compatible_allow_rate": bool(0.20 <= float(best["allow_rate_oof"]) <= 0.80),
        "compatible_capture_min_0_45": bool(float(best["directional_capture_oof"]) >= 0.45),
    }

    nan_check = {
        "raw_feature_nan_counts": {
            c: int(pd.to_numeric(feat[c], errors="coerce").isna().sum()) for c in all_features
        },
        "post_prune_feature_nan_counts_reference": {
            c: int(pd.to_numeric(ref[c], errors="coerce").isna().sum()) for c in pruned
        },
    }

    report = {
        "generated_at": datetime.now().isoformat(),
        "study_name": "sandbox_1m_nifty_best_model_study_3m",
        "window": {
            "ohlc_max_date": str(dmax.date()),
            "ohlc_3m_start_date": str(dmin.date()),
        },
        "trainer_and_model_snapshot": ultra_snap,
        "data_overview": {
            "feature_days_raw": int(len(feat)),
            "label_days_raw": int(len(label_base)),
            "join_days_ref_0_40": int(len(ref)),
            "min_days_for_eval": int(min_days_for_eval),
            "threshold_day_counts": per_threshold_days,
            "threshold_label_distribution": per_threshold_label_dist,
            "threshold_warnings": per_threshold_warnings,
        },
        "grid": {
            "label_threshold_abs_move_pct": label_thresholds,
            "n_estimators": estimator_grid,
            "learning_rate": lr_grid,
            "scale_pos_alpha": alpha_grid,
            "total_expected_runs": total,
            "completed_runs": len(candidates),
            "cv_splits": 5,
            "max_depth": 3,
        },
        "feature_engineering": {
            "base_feature_count": len(base_cols),
            "calculus_feature_count": len(calc_cols),
            "all_feature_count_before_prune": len(all_features),
            "pruning": prune_info,
            "nan_check": nan_check,
        },
        "best_candidate": best,
        "top10_candidates": top10,
        "ultra_hybrid_compatibility": compat,
        "production_statement": "ultra-hybrid production artifacts unchanged",
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOGS_DIR / f"sandbox_1m_nifty_best_model_study_{ts}.json"
    out_latest = LOGS_DIR / "sandbox_1m_nifty_best_model_study_latest.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_latest.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary_lines = [
        "# Sandbox 1m NIFTY Best Model Study",
        "",
        f"- generated_at: {report['generated_at']}",
        f"- 3m window: {report['window']['ohlc_3m_start_date']} -> {report['window']['ohlc_max_date']}",
        f"- completed runs: {report['grid']['completed_runs']}",
        f"- best threshold abs move: {best['label_threshold_abs_move_pct']}",
        f"- best params: n_estimators={best['n_estimators']}, learning_rate={best['learning_rate']}, scale_pos_alpha={best['scale_pos_alpha']}",
        f"- best metrics: bal_acc={best['mean_balanced_accuracy']:.4f}, precision={best['mean_precision']:.4f}, recall={best['mean_recall']:.4f}, f1={best['mean_f1']:.4f}, overfit_gap={best['mean_overfit_gap']:.4f}",
        f"- compatibility: allow_rate={compat['best_allow_rate']:.4f}, capture={compat['best_directional_capture_oof']:.4f}, precision={compat['best_directional_precision_oof']:.4f}",
        f"- production: {report['production_statement']}",
    ]
    out_md = LOGS_DIR / f"sandbox_1m_nifty_best_model_study_{ts}.md"
    out_md.write_text("\n".join(summary_lines).strip() + "\n", encoding="utf-8")

    print(f"BEST_PARAMS n={best['n_estimators']} lr={best['learning_rate']} alpha={best['scale_pos_alpha']} thr={best['label_threshold_abs_move_pct']}")
    print(
        "BEST_METRICS "
        f"bal={best['mean_balanced_accuracy']:.4f} "
        f"prec={best['mean_precision']:.4f} "
        f"rec={best['mean_recall']:.4f} "
        f"f1={best['mean_f1']:.4f} "
        f"gap={best['mean_overfit_gap']:.4f}"
    )
    print(
        "COMPAT "
        f"allow_rate={compat['best_allow_rate']:.4f} "
        f"capture={compat['best_directional_capture_oof']:.4f} "
        f"prec={compat['best_directional_precision_oof']:.4f}"
    )
    print("ultra-hybrid production artifacts unchanged")
    print(f"STUDY_JSON={out_json}")
    print(f"STUDY_MD={out_md}")


if __name__ == "__main__":
    main()
