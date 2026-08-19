#!/usr/bin/env python3
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit

import sandbox_futures_ma_regime_research as futreg


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

LABEL_TO_ID = {"CE": 0, "PE": 1}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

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

FUTURES_FEATURES = futreg.BASE_FEATURES + futreg.REGIME_NUMERIC_FEATURES + futreg.REGIME_ONEHOT_FEATURES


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
        n_estimators=220,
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


def _path_feature_block(path: pd.DataFrame, row_ts: pd.Timestamp, fut_px: float, strike: float, event_day: date) -> Dict[str, Any]:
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
            "signal_directional_pressure": np.nan,
            "signal_force_efficiency": np.nan,
            "signal_range_to_body": np.nan,
            "signal_wick_skew": np.nan,
            "trend_geom_dist_close_ema21_pct": np.nan,
            "trend_geom_close_vs_mid_pct": np.nan,
            "trend_geom_ema21_slope_1_pct": np.nan,
            "trend_geom_slope_accel_3_pct": np.nan,
        }
    close = pd.to_numeric(p["close"], errors="coerce")
    open_ = pd.to_numeric(p["open"], errors="coerce")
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
    mny_pct = float(((float(strike) - float(fut_px)) / (abs(float(fut_px)) + 1e-9)) * 100.0) if np.isfinite(fut_px) else np.nan
    dte = float((pd.Timestamp(path["expiry_date"].iloc[-1]).date() - event_day).days)
    cur_open = float(open_.iloc[-1]) if len(open_) else np.nan
    cur_high = float(high.iloc[-1]) if len(high) else np.nan
    cur_low = float(low.iloc[-1]) if len(low) else np.nan
    cur_vol = float(vol.iloc[-1]) if len(vol) else 0.0
    prev_vol = float(vol.iloc[-2]) if len(vol) >= 2 else 0.0
    range_px = max(cur_high - cur_low, 0.0) if np.isfinite(cur_high) and np.isfinite(cur_low) else np.nan
    body_px = (cur_close - cur_open) if np.isfinite(cur_close) and np.isfinite(cur_open) else np.nan
    range_pct = ((range_px / max(abs(cur_open), 1e-9)) * 100.0) if np.isfinite(range_px) and np.isfinite(cur_open) else np.nan
    body_pct = ((abs(body_px) / max(abs(cur_open), 1e-9)) * 100.0) if np.isfinite(body_px) and np.isfinite(cur_open) else np.nan
    directional_pressure = np.clip((body_px / (range_px + 1e-9)) if np.isfinite(body_px) and np.isfinite(range_px) else np.nan, -1.0, 1.0)
    signal_range_to_body = np.clip(
        ((range_pct + 1e-9) / (body_pct + 1e-9)) if np.isfinite(range_pct) and np.isfinite(body_pct) else np.nan,
        0.0,
        25.0,
    )
    upper_wick = np.nan
    lower_wick = np.nan
    if np.isfinite(cur_open) and np.isfinite(cur_close) and np.isfinite(cur_high) and np.isfinite(cur_low):
        upper_wick = max(cur_high - max(cur_open, cur_close), 0.0)
        lower_wick = max(min(cur_open, cur_close) - cur_low, 0.0)
    signal_wick_skew = np.clip(
        ((lower_wick - upper_wick) / (range_px + 1e-9))
        if np.isfinite(lower_wick) and np.isfinite(upper_wick) and np.isfinite(range_px)
        else np.nan,
        -1.0,
        1.0,
    )
    signal_vol_flow = max(cur_vol - prev_vol, 0.0)
    signal_force_efficiency = (
        np.clip(float(directional_pressure) * np.log1p(max(signal_vol_flow, 0.0)), -15.0, 15.0)
        if np.isfinite(directional_pressure)
        else np.nan
    )
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema21_cur = float(ema21.iloc[-1]) if len(ema21) else np.nan
    ema9_cur = float(ema9.iloc[-1]) if len(ema9) else np.nan
    ema21_prev = float(ema21.iloc[-2]) if len(ema21) >= 2 else np.nan
    ema9_prev = float(ema9.iloc[-2]) if len(ema9) >= 2 else np.nan
    mid = ((ema9_cur + ema21_cur) / 2.0) if np.isfinite(ema9_cur) and np.isfinite(ema21_cur) else np.nan
    dist_close_ema21_pct = ((cur_close / ema21_cur) - 1.0) * 100.0 if np.isfinite(cur_close) and np.isfinite(ema21_cur) and abs(ema21_cur) > 1e-9 else np.nan
    close_vs_mid_pct = ((cur_close / mid) - 1.0) * 100.0 if np.isfinite(cur_close) and np.isfinite(mid) and abs(mid) > 1e-9 else np.nan
    ema21_slope_1_pct = ((ema21_cur / ema21_prev) - 1.0) * 100.0 if np.isfinite(ema21_cur) and np.isfinite(ema21_prev) and abs(ema21_prev) > 1e-9 else np.nan
    ema9_slope_1_pct = ((ema9_cur / ema9_prev) - 1.0) * 100.0 if np.isfinite(ema9_cur) and np.isfinite(ema9_prev) and abs(ema9_prev) > 1e-9 else np.nan
    slope_accel_3_pct = (ema9_slope_1_pct - ema21_slope_1_pct) if np.isfinite(ema9_slope_1_pct) and np.isfinite(ema21_slope_1_pct) else np.nan
    return {
        "ret_1m": ret_1,
        "ret_3m": ret_3,
        "ret_5m": ret_5,
        "range_3m_pct": range_3,
        "vol_ratio_5": vol_ratio_5,
        "oi_chg_5": oi_chg_5,
        "mny_pct": mny_pct,
        "dte": dte,
        "signal_directional_pressure": float(directional_pressure) if np.isfinite(directional_pressure) else np.nan,
        "signal_force_efficiency": float(signal_force_efficiency) if np.isfinite(signal_force_efficiency) else np.nan,
        "signal_range_to_body": float(signal_range_to_body) if np.isfinite(signal_range_to_body) else np.nan,
        "signal_wick_skew": float(signal_wick_skew) if np.isfinite(signal_wick_skew) else np.nan,
        "trend_geom_dist_close_ema21_pct": float(np.clip(dist_close_ema21_pct, -50.0, 50.0)) if np.isfinite(dist_close_ema21_pct) else np.nan,
        "trend_geom_close_vs_mid_pct": float(np.clip(close_vs_mid_pct, -50.0, 50.0)) if np.isfinite(close_vs_mid_pct) else np.nan,
        "trend_geom_ema21_slope_1_pct": float(np.clip(ema21_slope_1_pct, -25.0, 25.0)) if np.isfinite(ema21_slope_1_pct) else np.nan,
        "trend_geom_slope_accel_3_pct": float(np.clip(slope_accel_3_pct, -30.0, 30.0)) if np.isfinite(slope_accel_3_pct) else np.nan,
    }


def build_cepe_only_events() -> pd.DataFrame:
    fut15 = futreg.add_futures_features(futreg.load_futures_15m())
    options = futreg.load_options_1m()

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

        ce_row = futreg._nearest_atm_row(ce_pool, event_ts=event_ts, fut_px=fut_px, event_day=day)
        pe_row = futreg._nearest_atm_row(pe_pool, event_ts=event_ts, fut_px=fut_px, event_day=day)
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
            feat = _path_feature_block(
                path=path,
                row_ts=pd.Timestamp(opt_row["ts"]),
                fut_px=fut_px,
                strike=float(opt_row["strike"]),
                event_day=day,
            )
            side_data[side] = {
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
            "market_state": str(r["market_state"]),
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
            "ce_entry_ts": side_data["CE"]["entry_ts"],
            "pe_entry_ts": side_data["PE"]["entry_ts"],
            "ce_strike": side_data["CE"]["strike"],
            "pe_strike": side_data["PE"]["strike"],
            "ce_expiry": side_data["CE"]["expiry_date"],
            "pe_expiry": side_data["PE"]["expiry_date"],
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
            row[f"{pref}_signal_directional_pressure"] = feat["signal_directional_pressure"]
            row[f"{pref}_signal_force_efficiency"] = feat["signal_force_efficiency"]
            row[f"{pref}_signal_range_to_body"] = feat["signal_range_to_body"]
            row[f"{pref}_signal_wick_skew"] = feat["signal_wick_skew"]
            row[f"{pref}_trend_geom_dist_close_ema21_pct"] = feat["trend_geom_dist_close_ema21_pct"]
            row[f"{pref}_trend_geom_close_vs_mid_pct"] = feat["trend_geom_close_vs_mid_pct"]
            row[f"{pref}_trend_geom_ema21_slope_1_pct"] = feat["trend_geom_ema21_slope_1_pct"]
            row[f"{pref}_trend_geom_slope_accel_3_pct"] = feat["trend_geom_slope_accel_3_pct"]
            row[f"{pref}_entry_px"] = data["entry_px"]
            row[f"{pref}_vol"] = data["vol"]
            row[f"{pref}_oi"] = data["oi"]
        row["ce_pe_px_ratio"] = float(side_data["CE"]["entry_px"] / (side_data["PE"]["entry_px"] + 1e-9))
        row["ce_pe_vol_ratio"] = float((side_data["CE"]["vol"] + 1e-9) / (side_data["PE"]["vol"] + 1e-9))
        row["ce_pe_oi_ratio"] = float((side_data["CE"]["oi"] + 1e-9) / (side_data["PE"]["oi"] + 1e-9))
        row["ce_minus_pe_ret_1m"] = float((row["ce_ret_1m"] or 0.0) - (row["pe_ret_1m"] or 0.0)) if pd.notna(row["ce_ret_1m"]) and pd.notna(row["pe_ret_1m"]) else np.nan
        row["ce_minus_pe_ret_3m"] = float((row["ce_ret_3m"] or 0.0) - (row["pe_ret_3m"] or 0.0)) if pd.notna(row["ce_ret_3m"]) and pd.notna(row["pe_ret_3m"]) else np.nan
        row["ce_minus_pe_ret_5m"] = float((row["ce_ret_5m"] or 0.0) - (row["pe_ret_5m"] or 0.0)) if pd.notna(row["ce_ret_5m"]) and pd.notna(row["pe_ret_5m"]) else np.nan
        row["cepe_geom_slope_gap_1_pct"] = (
            float(row["ce_trend_geom_ema21_slope_1_pct"] - row["pe_trend_geom_ema21_slope_1_pct"])
            if pd.notna(row["ce_trend_geom_ema21_slope_1_pct"]) and pd.notna(row["pe_trend_geom_ema21_slope_1_pct"])
            else np.nan
        )

        for col in FUTURES_FEATURES:
            row[col] = r[col]
        rows.append(row)

    if not rows:
        raise RuntimeError("No CE/PE-only event rows were built.")
    df = pd.DataFrame(rows).sort_values(["date", "symbol", "event_ts"]).reset_index(drop=True)
    use_cols = OPTION_FEATURES + FUTURES_FEATURES + [
        "ce_signal_directional_pressure",
        "pe_signal_directional_pressure",
        "ce_signal_force_efficiency",
        "pe_signal_force_efficiency",
        "ce_signal_range_to_body",
        "pe_signal_range_to_body",
        "ce_signal_wick_skew",
        "pe_signal_wick_skew",
        "ce_trend_geom_dist_close_ema21_pct",
        "pe_trend_geom_dist_close_ema21_pct",
        "ce_trend_geom_close_vs_mid_pct",
        "pe_trend_geom_close_vs_mid_pct",
        "ce_trend_geom_ema21_slope_1_pct",
        "pe_trend_geom_ema21_slope_1_pct",
        "ce_trend_geom_slope_accel_3_pct",
        "pe_trend_geom_slope_accel_3_pct",
        "cepe_geom_slope_gap_1_pct",
    ]
    df[use_cols] = df[use_cols].replace([np.inf, -np.inf], np.nan)
    return df


def _fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    y = train_df["label_id"].to_numpy(dtype=np.int64)
    classes = np.asarray(sorted(np.unique(y)), dtype=np.int64)
    if len(classes) == 0:
        return np.full(len(test_df), LABEL_TO_ID["PE"], dtype=np.int64)
    if len(classes) == 1:
        return np.full(len(test_df), int(classes[0]), dtype=np.int64)

    model = _model_factory()
    model.fit(
        train_df[list(feature_cols)].to_numpy(dtype=np.float32),
        y,
    )
    proba = model.predict_proba(test_df[list(feature_cols)].to_numpy(dtype=np.float32))
    pred = np.asarray(np.argmax(proba, axis=1), dtype=np.int64)
    return pred


def _evaluate(df: pd.DataFrame, pred_ids: np.ndarray) -> Dict[str, Any]:
    y_true = df["label_id"].to_numpy(dtype=np.int64)
    pred_ids = np.asarray(pred_ids, dtype=np.int64)
    pred_labels = np.asarray([ID_TO_LABEL[int(x)] for x in pred_ids], dtype=object)
    true_labels = np.asarray([ID_TO_LABEL[int(x)] for x in y_true], dtype=object)

    out: Dict[str, Any] = {
        "events": int(len(df)),
        "accuracy": float(accuracy_score(y_true, pred_ids)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred_ids)),
        "macro_f1": float(f1_score(y_true, pred_ids, average="macro")),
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


def run_compare(frame: pd.DataFrame, dataset_name: str) -> Dict[str, Any]:
    unique_dates = np.asarray(sorted(pd.Series(frame["date"]).drop_duplicates().tolist()))
    if len(unique_dates) < 8:
        return {"dataset": dataset_name, "error": f"Too few unique dates: {len(unique_dates)}"}
    n_splits = 3 if len(unique_dates) < 16 else 4
    tscv = TimeSeriesSplit(n_splits=n_splits)

    scenarios = {
        "option_only": OPTION_FEATURES,
        "futures_only": FUTURES_FEATURES,
        "option_plus_futures": OPTION_FEATURES + FUTURES_FEATURES,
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
            "chosen_side_hit_rate_1p5x_mean": float(agg_frame["chosen_side_hit_rate_1p5x"].mean()),
            "chosen_side_hit_rate_2p0x_mean": float(agg_frame["chosen_side_hit_rate_2p0x"].mean()),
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


def _state_mix(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "events": int(len(df)),
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().to_dict().items()},
        "state_counts": {str(k): int(v) for k, v in df["market_state"].value_counts().to_dict().items()},
        "state_label_counts": _jsonify(
            df.groupby(["market_state", "label"]).size().reset_index(name="count").sort_values(["market_state", "label"]).to_dict(orient="records")
        ),
    }


def _markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# CE/PE Futures Include-Exclude Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    cov = report.get("coverage", {}) or {}
    lines.append(
        f"- CE/PE-only coverage: events=`{cov.get('events')}` | dates=`{cov.get('date_min')} -> {cov.get('date_max')}` | by_symbol=`{cov.get('events_by_symbol')}`"
    )
    lines.append(f"- Note: `{report.get('coverage_note')}`")
    lines.append("")
    for dataset_name in ("all_cepe", "nifty_only_cepe"):
        block = (report.get("datasets") or {}).get(dataset_name) or {}
        if not block:
            continue
        lines.append(f"## {dataset_name}")
        lines.append(f"- State mix: `{block.get('state_mix')}`")
        sc = block.get("scenario_compare", {}) or {}
        for scenario in ("option_only", "futures_only", "option_plus_futures"):
            agg = ((sc.get(scenario) or {}).get("aggregate") or {})
            if not agg:
                continue
            lines.append(
                f"- `{scenario}`: bal_acc={agg.get('balanced_accuracy_mean'):.4f}, macro_f1={agg.get('macro_f1_mean'):.4f}, "
                f"ce_precision={agg.get('ce_precision_mean'):.4f}, ce_recall={agg.get('ce_recall_mean'):.4f}, "
                f"pe_precision={agg.get('pe_precision_mean'):.4f}, pe_recall={agg.get('pe_recall_mean'):.4f}, "
                f"chosen_side_hit_1.5x={agg.get('chosen_side_hit_rate_1p5x_mean'):.4f}, chosen_side_hit_2.0x={agg.get('chosen_side_hit_rate_2p0x_mean'):.4f}"
            )
        lines.append("")
    concl = report.get("conclusion", {}) or {}
    lines.append("## Conclusion")
    lines.append(f"- Verdict: `{concl.get('verdict')}`")
    lines.append(f"- Primary honest lane: `{concl.get('primary_honest_lane')}`")
    lines.append(f"- Best include/remove compare: `{concl.get('best_compare')}`")
    lines.append(f"- Note: `{concl.get('note')}`")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def run() -> Dict[str, Any]:
    frame = build_cepe_only_events()
    feature_cols = OPTION_FEATURES + FUTURES_FEATURES
    frame = frame.loc[frame[feature_cols].notna().all(axis=1)].copy().reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("CE/PE-only frame empty after feature filtering.")

    coverage = {
        "events": int(len(frame)),
        "date_min": str(frame["date"].min()),
        "date_max": str(frame["date"].max()),
        "events_by_symbol": {str(k): int(v) for k, v in frame["symbol"].value_counts().to_dict().items()},
        "dates_by_symbol": {str(k): int(v) for k, v in frame.groupby("symbol")["date"].nunique().to_dict().items()},
    }
    coverage_note = "BANKNIFTY current CE/PE-only overlap is one-sided toward PE, so NIFTY-only is the primary honest lane for CE-vs-PE learning."

    all_block = run_compare(frame, "all_cepe")
    all_block["state_mix"] = _state_mix(frame)

    nifty = frame.loc[frame["symbol"] == "NIFTY"].copy().reset_index(drop=True)
    nifty_block = run_compare(nifty, "nifty_only_cepe")
    nifty_block["state_mix"] = _state_mix(nifty)

    best_compare = "NO_CLEAR_EDGE"
    note = "Need to inspect NIFTY-only because combined sample is distorted by BANKNIFTY PE-only labels."
    verdict = "NO_CLEAR_EDGE"
    nifty_sc = (nifty_block.get("scenario_compare") or {})
    opt_only = ((nifty_sc.get("option_only") or {}).get("aggregate") or {})
    fut_only = ((nifty_sc.get("futures_only") or {}).get("aggregate") or {})
    both = ((nifty_sc.get("option_plus_futures") or {}).get("aggregate") or {})
    if opt_only and both:
        bal_delta = float(both.get("balanced_accuracy_mean", 0.0) - opt_only.get("balanced_accuracy_mean", 0.0))
        hit_delta = float(both.get("chosen_side_hit_rate_1p5x_mean", 0.0) - opt_only.get("chosen_side_hit_rate_1p5x_mean", 0.0))
        if bal_delta >= 0.02 and hit_delta >= 0.03:
            verdict = "FUTURES_HELP_CLEARLY"
            best_compare = "option_plus_futures beats option_only on NIFTY-only"
            note = "Including futures materially improved both CE/PE classification and buyer-side hit rate."
        elif bal_delta > 0.0 or hit_delta > 0.0:
            verdict = "FUTURES_HELP_WEAKLY"
            best_compare = "option_plus_futures weakly better than option_only on NIFTY-only"
            note = "Including futures helps a bit, but edge is not stable enough yet."
        elif bal_delta < 0.0 and hit_delta < 0.0:
            verdict = "FUTURES_HURT"
            best_compare = "option_only better than option_plus_futures on NIFTY-only"
            note = "Futures features reduced both CE/PE discrimination and buyer-side hit rate in the honest NIFTY-only lane."
        else:
            best_compare = "mixed signals between option_only and option_plus_futures on NIFTY-only"
            note = "One metric improved but the other did not, so no clean include/remove verdict."

    return {
        "ok": True,
        "generated_at": datetime.now().isoformat(),
        "task": "CE/PE-only research comparing include-futures vs remove-futures feature sets.",
        "coverage": coverage,
        "coverage_note": coverage_note,
        "datasets": {
            "all_cepe": all_block,
            "nifty_only_cepe": nifty_block,
        },
        "conclusion": {
            "verdict": verdict,
            "primary_honest_lane": "nifty_only_cepe",
            "best_compare": best_compare,
            "note": note,
        },
    }


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report = run()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOGS_DIR / f"cepe_futures_include_exclude_research_{ts}.json"
    out_md = LOGS_DIR / f"cepe_futures_include_exclude_research_{ts}.md"
    latest_json = LOGS_DIR / "cepe_futures_include_exclude_research_latest.json"
    latest_md = LOGS_DIR / "cepe_futures_include_exclude_research_latest.md"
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
