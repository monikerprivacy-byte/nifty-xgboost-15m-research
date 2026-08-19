#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

import sandbox_cepe_futures_include_exclude_research as cepe_fut
import sandbox_futures_ma_regime_research as futreg
import sandbox_gann_hybrid_option_buyer_research as gann_base
import sandbox_stocks_cepe_underlying_include_exclude_research as stocks_cepe


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

FIB_RATIOS = [0.236, 0.382, 0.5, 0.618, 0.786]
CTRL_RATIOS = [0.2, 0.4, 0.5, 0.6, 0.8]
FIB_INTERVALS = [2, 3, 5, 8]
CTRL_INTERVALS = [2, 4, 6, 10]


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def roundish(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        val = float(v)
        if not np.isfinite(val):
            return None
        return round(val, d)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def jsonify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [jsonify(v) for v in obj]
    if isinstance(obj, tuple):
        return [jsonify(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return roundish(obj, 6)
    if pd.isna(obj):
        return None
    return obj


def safe_mean(values: Iterable[Any]) -> Optional[float]:
    arr = [float(v) for v in values if v is not None and pd.notna(v)]
    if not arr:
        return None
    return float(np.mean(np.asarray(arr, dtype=np.float64)))


def med_or_none(values: Iterable[Any]) -> Optional[float]:
    arr = [float(v) for v in values if v is not None and pd.notna(v)]
    if not arr:
        return None
    return float(np.median(np.asarray(arr, dtype=np.float64)))


def top_bucket_hit_rate(scores: np.ndarray, y_true: np.ndarray, pct: float) -> Optional[float]:
    if len(scores) == 0 or len(y_true) == 0:
        return None
    k = max(1, int(np.ceil(len(scores) * float(pct))))
    idx = np.argsort(-np.asarray(scores, dtype=np.float64))[:k]
    if len(idx) == 0:
        return None
    return float(np.mean(np.asarray(y_true, dtype=np.float64)[idx]))


def balanced_accuracy_local(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    present = sorted(set(np.asarray(y_true, dtype=np.int64).tolist()))
    recalls: List[float] = []
    for cls in present:
        mask = y_true == cls
        if mask.any():
            recalls.append(float((y_pred[mask] == cls).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


def xgb_classifier() -> xgb.XGBClassifier:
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


def xgb_regressor() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=240,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=4,
        subsample=0.90,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=42,
        tree_method="hist",
    )


def _calc_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return num / (den.abs() + 1e-9)


def _calc_log_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return np.log((num.abs() + 1e-6) / (den.abs() + 1e-6))


def _nearest_ratio_gap(position: pd.Series, ratios: Sequence[float]) -> pd.Series:
    parts = [np.abs(position - float(r)) for r in ratios]
    return np.vstack(parts).min(axis=0)


def _add_anchor_interval_context(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw.copy().sort_values(["symbol", "bucket_ts"]).reset_index(drop=True)
    for _, idx in out.groupby("symbol").groups.items():
        part = out.loc[idx].copy()
        close = pd.to_numeric(part["close"], errors="coerce")
        high = pd.to_numeric(part["high"], errors="coerce")
        low = pd.to_numeric(part["low"], errors="coerce")
        for lag in sorted(set(FIB_INTERVALS + CTRL_INTERVALS)):
            out.loc[idx, f"anchor_ret_{lag}"] = close.pct_change(lag) * 100.0
            out.loc[idx, f"anchor_range_{lag}_pct"] = (
                (high.rolling(lag, min_periods=lag).max() - low.rolling(lag, min_periods=lag).min())
                / close.replace(0, np.nan)
            ) * 100.0

    out["fib_ret_ratio_3_2"] = _calc_ratio(out["anchor_ret_3"], out["anchor_ret_2"])
    out["fib_ret_ratio_5_3"] = _calc_ratio(out["anchor_ret_5"], out["anchor_ret_3"])
    out["fib_ret_ratio_8_5"] = _calc_ratio(out["anchor_ret_8"], out["anchor_ret_5"])
    out["fib_range_ratio_5_3"] = _calc_ratio(out["anchor_range_5_pct"], out["anchor_range_3_pct"])
    out["fib_range_ratio_8_5"] = _calc_ratio(out["anchor_range_8_pct"], out["anchor_range_5_pct"])
    out["ctrl_ret_ratio_4_2"] = _calc_ratio(out["anchor_ret_4"], out["anchor_ret_2"])
    out["ctrl_ret_ratio_6_4"] = _calc_ratio(out["anchor_ret_6"], out["anchor_ret_4"])
    out["ctrl_ret_ratio_10_6"] = _calc_ratio(out["anchor_ret_10"], out["anchor_ret_6"])
    out["ctrl_range_ratio_6_4"] = _calc_ratio(out["anchor_range_6_pct"], out["anchor_range_4_pct"])
    out["ctrl_range_ratio_10_6"] = _calc_ratio(out["anchor_range_10_pct"], out["anchor_range_6_pct"])

    fib_votes = []
    ctrl_votes = []
    for lag in FIB_INTERVALS:
        fib_votes.append(np.sign(pd.to_numeric(out[f"anchor_ret_{lag}"], errors="coerce").fillna(0.0)))
    for lag in CTRL_INTERVALS:
        ctrl_votes.append(np.sign(pd.to_numeric(out[f"anchor_ret_{lag}"], errors="coerce").fillna(0.0)))
    out["fib_vote"] = np.sum(np.vstack(fib_votes), axis=0)
    out["ctrl_vote"] = np.sum(np.vstack(ctrl_votes), axis=0)
    return out


def _index_router_dataset() -> pd.DataFrame:
    frame = cepe_fut.build_cepe_only_events()
    raw = futreg.add_futures_features(futreg.load_futures_15m())
    raw = _add_anchor_interval_context(raw)
    ctx_cols = [
        "symbol",
        "date",
        "event_ts",
        "bucket_ts",
        "open",
        "high",
        "low",
        "close",
        "day_open",
        "day_high_so_far",
        "day_low_so_far",
    ] + [c for c in raw.columns if c.startswith("anchor_") or c.startswith("fib_") or c.startswith("ctrl_")]
    out = frame.merge(raw[ctx_cols], on=["symbol", "date", "event_ts"], how="left", validate="many_to_one")
    out = out.loc[out["symbol"] == "NIFTY"].copy().reset_index(drop=True)
    return out


def _stock_router_dataset() -> pd.DataFrame:
    frame = stocks_cepe.build_stock_cepe_events()
    raw = stocks_cepe.add_underlying_features(stocks_cepe.load_underlying_15m())
    raw = _add_anchor_interval_context(raw)
    ctx_cols = [
        "symbol",
        "date",
        "event_ts",
        "bucket_ts",
        "open",
        "high",
        "low",
        "close",
        "day_open",
        "day_high_so_far",
        "day_low_so_far",
    ] + [c for c in raw.columns if c.startswith("anchor_") or c.startswith("fib_") or c.startswith("ctrl_")]
    out = frame.merge(raw[ctx_cols], on=["symbol", "date", "event_ts"], how="left", validate="many_to_one")
    symbol_dummies = pd.get_dummies(out["symbol"], prefix="sym", dtype=float)
    out = pd.concat([out, symbol_dummies], axis=1)
    out.attrs["symbol_dummy_cols"] = list(symbol_dummies.columns)
    return out


def _add_formula_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    out = df.copy()
    under_close = pd.to_numeric(out["close"], errors="coerce")
    ce_px = pd.to_numeric(out["ce_entry_px"], errors="coerce")
    pe_px = pd.to_numeric(out["pe_entry_px"], errors="coerce")
    ce_vol = pd.to_numeric(out["ce_vol"], errors="coerce").fillna(0.0)
    pe_vol = pd.to_numeric(out["pe_vol"], errors="coerce").fillna(0.0)
    ce_oi = pd.to_numeric(out["ce_oi"], errors="coerce").fillna(0.0)
    pe_oi = pd.to_numeric(out["pe_oi"], errors="coerce").fillna(0.0)

    out["ce_strike_est"] = under_close * (1.0 + pd.to_numeric(out["ce_mny_pct"], errors="coerce") / 100.0)
    out["pe_strike_est"] = under_close * (1.0 + pd.to_numeric(out["pe_mny_pct"], errors="coerce") / 100.0)
    out["mid_strike_est"] = (out["ce_strike_est"] + out["pe_strike_est"]) / 2.0

    out["premium_balance"] = (ce_px - pe_px) / (ce_px + pe_px + 1e-9)
    out["premium_abs_gap_pct"] = np.abs(ce_px - pe_px) / (ce_px + pe_px + 1e-9)
    out["premium_log_ratio"] = _calc_log_ratio(ce_px, pe_px)
    out["pcr_premium"] = _calc_ratio(pe_px, ce_px)
    out["mny_gap_pct"] = pd.to_numeric(out["ce_mny_pct"], errors="coerce") - pd.to_numeric(out["pe_mny_pct"], errors="coerce")
    out["strike_gap_pct"] = ((out["ce_strike_est"] - out["pe_strike_est"]) / (under_close.abs() + 1e-9)) * 100.0
    out["parity_residual_pct"] = (
        (ce_px - pe_px - (under_close - out["mid_strike_est"])) / ((ce_px + pe_px) / 2.0 + 1e-9)
    ) * 100.0
    out["ret_diff_1m_abs"] = np.abs(pd.to_numeric(out["ce_minus_pe_ret_1m"], errors="coerce"))
    out["ret_diff_3m_abs"] = np.abs(pd.to_numeric(out["ce_minus_pe_ret_3m"], errors="coerce"))
    out["ret_diff_5m_abs"] = np.abs(pd.to_numeric(out["ce_minus_pe_ret_5m"], errors="coerce"))
    out["ret_skew_short_vs_mid"] = (
        pd.to_numeric(out["ce_minus_pe_ret_1m"], errors="coerce")
        - pd.to_numeric(out["ce_minus_pe_ret_5m"], errors="coerce")
    )
    out["vol_ratio_spread_log"] = _calc_log_ratio(
        pd.to_numeric(out["ce_vol_ratio_5"], errors="coerce"),
        pd.to_numeric(out["pe_vol_ratio_5"], errors="coerce"),
    )
    out["oi_chg_spread"] = pd.to_numeric(out["ce_oi_chg_5"], errors="coerce") - pd.to_numeric(out["pe_oi_chg_5"], errors="coerce")

    out["selected_pcr_volume"] = _calc_ratio(pe_vol, ce_vol)
    out["selected_pcr_oi"] = _calc_ratio(pe_oi, ce_oi)
    out["selected_vol_imbalance"] = (pe_vol - ce_vol) / (pe_vol + ce_vol + 1e-9)
    out["selected_oi_imbalance"] = (pe_oi - ce_oi) / (pe_oi + ce_oi + 1e-9)
    out["selected_total_vol_log"] = np.log1p(ce_vol + pe_vol)
    out["selected_total_oi_log"] = np.log1p(ce_oi + pe_oi)
    out["vol_ratio_5_diff"] = pd.to_numeric(out["pe_vol_ratio_5"], errors="coerce") - pd.to_numeric(out["ce_vol_ratio_5"], errors="coerce")
    out["oi_chg_5_diff"] = pd.to_numeric(out["pe_oi_chg_5"], errors="coerce") - pd.to_numeric(out["ce_oi_chg_5"], errors="coerce")
    out["pe_flow_pressure"] = pd.to_numeric(out["pe_vol_ratio_5"], errors="coerce") * (1.0 + pd.to_numeric(out["pe_oi_chg_5"], errors="coerce") / 100.0)
    out["ce_flow_pressure"] = pd.to_numeric(out["ce_vol_ratio_5"], errors="coerce") * (1.0 + pd.to_numeric(out["ce_oi_chg_5"], errors="coerce") / 100.0)
    out["flow_pressure_diff"] = out["pe_flow_pressure"] - out["ce_flow_pressure"]

    day_range = pd.to_numeric(out["day_high_so_far"], errors="coerce") - pd.to_numeric(out["day_low_so_far"], errors="coerce")
    out["range_pos"] = np.where(day_range.abs() > 1e-9, (under_close - pd.to_numeric(out["day_low_so_far"], errors="coerce")) / (day_range + 1e-9), np.nan)
    fib_gap = _nearest_ratio_gap(pd.Series(out["range_pos"], dtype=float).fillna(0.0), FIB_RATIOS)
    ctrl_gap = _nearest_ratio_gap(pd.Series(out["range_pos"], dtype=float).fillna(0.0), CTRL_RATIOS)
    range_pct = (day_range / (under_close.abs() + 1e-9)) * 100.0
    out["fib_level_gap"] = fib_gap
    out["ctrl_level_gap"] = ctrl_gap
    out["fib_level_dist_pct"] = fib_gap * range_pct
    out["ctrl_level_dist_pct"] = ctrl_gap * range_pct
    out["fib_vs_ctrl_gap_delta"] = out["fib_level_gap"] - out["ctrl_level_gap"]
    out["fib_zone_strength"] = 1.0 / (out["fib_level_gap"] + 1e-3)
    out["ctrl_zone_strength"] = 1.0 / (out["ctrl_level_gap"] + 1e-3)
    out["range_above_618"] = (pd.to_numeric(out["range_pos"], errors="coerce") >= 0.618).astype(float)
    out["range_below_382"] = (pd.to_numeric(out["range_pos"], errors="coerce") <= 0.382).astype(float)

    families = {
        "distance_connection": [
            "premium_balance",
            "premium_abs_gap_pct",
            "premium_log_ratio",
            "pcr_premium",
            "mny_gap_pct",
            "strike_gap_pct",
            "parity_residual_pct",
            "ret_diff_1m_abs",
            "ret_diff_3m_abs",
            "ret_diff_5m_abs",
            "ret_skew_short_vs_mid",
            "vol_ratio_spread_log",
            "oi_chg_spread",
        ],
        "volume_ratio": [
            "selected_pcr_volume",
            "selected_pcr_oi",
            "selected_vol_imbalance",
            "selected_oi_imbalance",
            "selected_total_vol_log",
            "selected_total_oi_log",
            "vol_ratio_5_diff",
            "oi_chg_5_diff",
            "pe_flow_pressure",
            "ce_flow_pressure",
            "flow_pressure_diff",
        ],
        "fibo_levels": [
            "range_pos",
            "fib_level_gap",
            "fib_level_dist_pct",
            "fib_vs_ctrl_gap_delta",
            "fib_zone_strength",
            "range_above_618",
            "range_below_382",
        ],
        "control_levels": [
            "range_pos",
            "ctrl_level_gap",
            "ctrl_level_dist_pct",
            "fib_vs_ctrl_gap_delta",
            "ctrl_zone_strength",
            "range_above_618",
            "range_below_382",
        ],
        "fibo_intervals": [
            "anchor_ret_2",
            "anchor_ret_3",
            "anchor_ret_5",
            "anchor_ret_8",
            "anchor_range_2_pct",
            "anchor_range_3_pct",
            "anchor_range_5_pct",
            "anchor_range_8_pct",
            "fib_ret_ratio_3_2",
            "fib_ret_ratio_5_3",
            "fib_ret_ratio_8_5",
            "fib_range_ratio_5_3",
            "fib_range_ratio_8_5",
            "fib_vote",
        ],
        "control_intervals": [
            "anchor_ret_2",
            "anchor_ret_4",
            "anchor_ret_6",
            "anchor_ret_10",
            "anchor_range_2_pct",
            "anchor_range_4_pct",
            "anchor_range_6_pct",
            "anchor_range_10_pct",
            "ctrl_ret_ratio_4_2",
            "ctrl_ret_ratio_6_4",
            "ctrl_ret_ratio_10_6",
            "ctrl_range_ratio_6_4",
            "ctrl_range_ratio_10_6",
            "ctrl_vote",
        ],
    }
    return out, families


def _clean_complete(df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    out[list(feature_cols)] = out[list(feature_cols)].replace([np.inf, -np.inf], np.nan)
    out = out.loc[out[list(feature_cols)].notna().all(axis=1)].copy().reset_index(drop=True)
    return out


def _date_splits(df: pd.DataFrame, desired_splits: int = 3) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    dates = sorted(pd.Series(df["date"]).drop_duplicates().tolist())
    if len(dates) < 4:
        return []
    n_splits = min(desired_splits, len(dates) - 1)
    splitter = TimeSeriesSplit(n_splits=n_splits)
    out: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
    for train_idx, test_idx in splitter.split(dates):
        train_dates = set(pd.Series(dates).iloc[train_idx].tolist())
        test_dates = set(pd.Series(dates).iloc[test_idx].tolist())
        train_df = df.loc[df["date"].isin(train_dates)].copy().reset_index(drop=True)
        test_df = df.loc[df["date"].isin(test_dates)].copy().reset_index(drop=True)
        if train_df.empty or test_df.empty:
            continue
        out.append((train_df, test_df))
    return out


def _fit_binary(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
) -> np.ndarray:
    y_train = train_df[target_col].to_numpy(dtype=np.int64)
    x_train = train_df[list(feature_cols)].to_numpy(dtype=np.float32)
    x_test = test_df[list(feature_cols)].to_numpy(dtype=np.float32)
    if len(set(y_train.tolist())) <= 1:
        val = float(y_train[0]) if len(y_train) else 0.0
        return np.full(len(test_df), val, dtype=np.float32)
    model = xgb_classifier()
    neg = int(np.sum(y_train == 0))
    pos = int(np.sum(y_train == 1))
    if pos > 0 and neg > 0:
        model.set_params(scale_pos_weight=float(neg / max(1, pos)))
    model.fit(x_train, y_train)
    return model.predict_proba(x_test)[:, 1].astype(np.float32)


def _fit_binary_with_val(
    fit_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
) -> np.ndarray:
    y_fit = fit_df[target_col].to_numpy(dtype=np.int64)
    x_fit = fit_df[list(feature_cols)].to_numpy(dtype=np.float32)
    x_pred = pred_df[list(feature_cols)].to_numpy(dtype=np.float32)
    if len(set(y_fit.tolist())) <= 1:
        val = float(y_fit[0]) if len(y_fit) else 0.0
        return np.full(len(pred_df), val, dtype=np.float32)
    model = xgb_classifier()
    neg = int(np.sum(y_fit == 0))
    pos = int(np.sum(y_fit == 1))
    if pos > 0 and neg > 0:
        model.set_params(scale_pos_weight=float(neg / max(1, pos)))
    model.fit(x_fit, y_fit)
    return model.predict_proba(x_pred)[:, 1].astype(np.float32)


def _fit_binary_gann(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
) -> np.ndarray:
    y_train = train_df[target_col].to_numpy(dtype=np.int64)
    if len(set(y_train.tolist())) <= 1:
        val = float(y_train[0]) if len(y_train) else 0.0
        return np.full(len(test_df), val, dtype=np.float32)
    fit_df, val_df = gann_base._split_train_val_dates(train_df)
    best_gene, _ga_score = gann_base._ga_search_classifier(fit_df, val_df, feature_cols, target_col)
    _pred, proba, _scaler = gann_base._fit_gann_classifier(
        train_df[list(feature_cols)].to_numpy(dtype=np.float32),
        train_df[target_col].to_numpy(dtype=np.int64),
        test_df[list(feature_cols)].to_numpy(dtype=np.float32),
        best_gene,
    )
    return np.asarray(proba, dtype=np.float32)


def _fit_regression(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
) -> np.ndarray:
    y_train = train_df[target_col].to_numpy(dtype=np.float32)
    x_train = train_df[list(feature_cols)].to_numpy(dtype=np.float32)
    x_test = test_df[list(feature_cols)].to_numpy(dtype=np.float32)
    if len(y_train) <= 1:
        val = float(np.nanmean(y_train)) if len(y_train) else 0.0
        return np.full(len(test_df), val, dtype=np.float32)
    model = xgb_regressor()
    model.fit(x_train, y_train)
    return model.predict(x_test).astype(np.float32)


def _router_metrics(test_df: pd.DataFrame, ce_proba: np.ndarray, pe_proba: np.ndarray) -> Dict[str, Any]:
    choose_ce = np.asarray(ce_proba >= pe_proba, dtype=bool)
    pred_side = np.where(choose_ce, "CE", "PE")
    pred_id = np.where(choose_ce, 0, 1).astype(np.int64)
    y_true = test_df["label_id"].to_numpy(dtype=np.int64)

    chosen_hit_15 = np.where(choose_ce, test_df["ce_hit_1p5x"], test_df["pe_hit_1p5x"]).astype(float)
    chosen_hit_20 = np.where(choose_ce, test_df["ce_hit_2p0x"], test_df["pe_hit_2p0x"]).astype(float)
    chosen_min = np.where(choose_ce, test_df["ce_minutes_to_1p5x"], test_df["pe_minutes_to_1p5x"]).astype(float)
    chosen_mae = np.where(choose_ce, test_df["ce_mae_before_1p5x_pct"], test_df["pe_mae_before_1p5x_pct"]).astype(float)
    return {
        "events": int(len(test_df)),
        "balanced_accuracy": balanced_accuracy_local(y_true, pred_id),
        "chosen_side_hit_rate_1p5x": float(np.nanmean(chosen_hit_15)) if len(chosen_hit_15) else None,
        "chosen_side_hit_rate_2p0x": float(np.nanmean(chosen_hit_20)) if len(chosen_hit_20) else None,
        "chosen_side_median_minutes_to_1p5x": med_or_none(chosen_min),
        "chosen_side_mae_before_1p5x_median_pct": med_or_none(chosen_mae),
        "ce_pick_rate": float(np.mean(choose_ce)),
        "pe_pick_rate": float(np.mean(~choose_ce)),
        "pred_label_counts": {
            "CE": int(np.sum(pred_side == "CE")),
            "PE": int(np.sum(pred_side == "PE")),
        },
    }


def run_router_family_suite(
    df: pd.DataFrame,
    feature_sets: Mapping[str, Sequence[str]],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for family_name, feature_cols in feature_sets.items():
        clean = _clean_complete(df, feature_cols)
        splits = _date_splits(clean)
        if len(clean) < 40 or len(splits) < 2:
            out[family_name] = {"supported": False, "rows": int(len(clean)), "dates": int(clean["date"].nunique() if not clean.empty else 0)}
            continue
        fold_metrics: List[Dict[str, Any]] = []
        ce_auc: List[float] = []
        pe_auc: List[float] = []
        for train_df, test_df in splits:
            ce_proba = _fit_binary(train_df, test_df, feature_cols, "ce_hit_1p5x")
            pe_proba = _fit_binary(train_df, test_df, feature_cols, "pe_hit_1p5x")
            y_ce = test_df["ce_hit_1p5x"].to_numpy(dtype=np.int64)
            y_pe = test_df["pe_hit_1p5x"].to_numpy(dtype=np.int64)
            if len(set(y_ce.tolist())) >= 2:
                ce_auc.append(float(roc_auc_score(y_ce, ce_proba)))
            if len(set(y_pe.tolist())) >= 2:
                pe_auc.append(float(roc_auc_score(y_pe, pe_proba)))
            fold_metrics.append(_router_metrics(test_df, ce_proba, pe_proba))
        out[family_name] = jsonify(
            {
                "supported": True,
                "rows": int(len(clean)),
                "dates": int(clean["date"].nunique()),
                "balanced_accuracy_mean": safe_mean(m["balanced_accuracy"] for m in fold_metrics),
                "chosen_side_hit_rate_1p5x_mean": safe_mean(m["chosen_side_hit_rate_1p5x"] for m in fold_metrics),
                "chosen_side_hit_rate_2p0x_mean": safe_mean(m["chosen_side_hit_rate_2p0x"] for m in fold_metrics),
                "chosen_side_median_minutes_to_1p5x_median": med_or_none(m["chosen_side_median_minutes_to_1p5x"] for m in fold_metrics),
                "chosen_side_mae_before_1p5x_median_pct_median": med_or_none(m["chosen_side_mae_before_1p5x_median_pct"] for m in fold_metrics),
                "ce_pick_rate_mean": safe_mean(m["ce_pick_rate"] for m in fold_metrics),
                "pe_pick_rate_mean": safe_mean(m["pe_pick_rate"] for m in fold_metrics),
                "ce_auc_mean": safe_mean(ce_auc),
                "pe_auc_mean": safe_mean(pe_auc),
            }
        )
    return out


def run_router_model_compare(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> Dict[str, Any]:
    clean = _clean_complete(df, feature_cols)
    splits = _date_splits(clean)
    if len(clean) < 40 or len(splits) < 2:
        return {"supported": False, "rows": int(len(clean)), "dates": int(clean["date"].nunique() if not clean.empty else 0)}

    model_folds: Dict[str, List[Dict[str, Any]]] = {"xgb": [], "gann": [], "hybrid": []}
    for train_df, test_df in splits:
        fit_df, val_df = gann_base._split_train_val_dates(train_df)

        xgb_ce_test = _fit_binary(train_df, test_df, feature_cols, "ce_hit_1p5x")
        xgb_pe_test = _fit_binary(train_df, test_df, feature_cols, "pe_hit_1p5x")
        gann_ce_test = _fit_binary_gann(train_df, test_df, feature_cols, "ce_hit_1p5x")
        gann_pe_test = _fit_binary_gann(train_df, test_df, feature_cols, "pe_hit_1p5x")

        xgb_ce_val = _fit_binary_with_val(fit_df, val_df, feature_cols, "ce_hit_1p5x")
        xgb_pe_val = _fit_binary_with_val(fit_df, val_df, feature_cols, "pe_hit_1p5x")
        gann_ce_val = _fit_binary_gann(fit_df, val_df, feature_cols, "ce_hit_1p5x")
        gann_pe_val = _fit_binary_gann(fit_df, val_df, feature_cols, "pe_hit_1p5x")

        w_ce, _ = gann_base._tune_blend_weight(
            val_df["ce_hit_1p5x"].to_numpy(dtype=np.int64),
            xgb_ce_val,
            gann_ce_val,
        )
        w_pe, _ = gann_base._tune_blend_weight(
            val_df["pe_hit_1p5x"].to_numpy(dtype=np.int64),
            xgb_pe_val,
            gann_pe_val,
        )

        hybrid_ce_test = (float(w_ce) * xgb_ce_test) + ((1.0 - float(w_ce)) * gann_ce_test)
        hybrid_pe_test = (float(w_pe) * xgb_pe_test) + ((1.0 - float(w_pe)) * gann_pe_test)

        model_folds["xgb"].append(_router_metrics(test_df, xgb_ce_test, xgb_pe_test))
        model_folds["gann"].append(_router_metrics(test_df, gann_ce_test, gann_pe_test))
        model_folds["hybrid"].append(_router_metrics(test_df, hybrid_ce_test, hybrid_pe_test))

    out: Dict[str, Any] = {"supported": True, "rows": int(len(clean)), "dates": int(clean["date"].nunique()), "models": {}}
    for name, folds in model_folds.items():
        out["models"][name] = jsonify(
            {
                "balanced_accuracy_mean": safe_mean(m["balanced_accuracy"] for m in folds),
                "chosen_side_hit_rate_1p5x_mean": safe_mean(m["chosen_side_hit_rate_1p5x"] for m in folds),
                "chosen_side_hit_rate_2p0x_mean": safe_mean(m["chosen_side_hit_rate_2p0x"] for m in folds),
                "chosen_side_median_minutes_to_1p5x_median": med_or_none(m["chosen_side_median_minutes_to_1p5x"] for m in folds),
                "chosen_side_mae_before_1p5x_median_pct_median": med_or_none(m["chosen_side_mae_before_1p5x_median_pct"] for m in folds),
                "ce_pick_rate_mean": safe_mean(m["ce_pick_rate"] for m in folds),
                "pe_pick_rate_mean": safe_mean(m["pe_pick_rate"] for m in folds),
            }
        )
    return out


def run_side_task(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    mode: str,
) -> Dict[str, Any]:
    base = df.copy()
    if mode == "reg_minutes":
        hit_col = "ce_hit_1p5x" if target_col.startswith("ce_") else "pe_hit_1p5x"
        base = base.loc[pd.to_numeric(base[hit_col], errors="coerce") == 1].copy()
    base = base.loc[pd.to_numeric(base[target_col], errors="coerce").notna()].copy().reset_index(drop=True)
    clean = _clean_complete(base, feature_cols)
    splits = _date_splits(clean)
    if len(clean) < 40 or len(splits) < 2:
        return {"supported": False, "rows": int(len(clean)), "dates": int(clean["date"].nunique() if not clean.empty else 0)}

    fold_scores: List[Dict[str, Any]] = []
    for train_df, test_df in splits:
        if mode == "classification":
            proba = _fit_binary(train_df, test_df, feature_cols, target_col)
            y_true = test_df[target_col].to_numpy(dtype=np.int64)
            block: Dict[str, Any] = {"samples": int(len(y_true))}
            if len(set(y_true.tolist())) >= 2:
                block["roc_auc"] = float(roc_auc_score(y_true, proba))
                block["brier"] = float(brier_score_loss(y_true, proba))
            else:
                block["roc_auc"] = None
                block["brier"] = None
            block["top20_hit_rate"] = top_bucket_hit_rate(proba, y_true, pct=0.2)
            block["top10_hit_rate"] = top_bucket_hit_rate(proba, y_true, pct=0.1)
        else:
            pred = _fit_regression(train_df, test_df, feature_cols, target_col)
            y_true_reg = test_df[target_col].to_numpy(dtype=np.float32)
            abs_err = np.abs(pred - y_true_reg)
            block = {
                "samples": int(len(y_true_reg)),
                "mae": float(mean_absolute_error(y_true_reg, pred)),
                "median_abs_error": float(np.median(abs_err)),
            }
        fold_scores.append(block)

    if mode == "classification":
        return jsonify(
            {
                "supported": True,
                "rows": int(len(clean)),
                "dates": int(clean["date"].nunique()),
                "roc_auc_mean": safe_mean(b.get("roc_auc") for b in fold_scores),
                "brier_mean": safe_mean(b.get("brier") for b in fold_scores),
                "top20_hit_rate_mean": safe_mean(b.get("top20_hit_rate") for b in fold_scores),
                "top10_hit_rate_mean": safe_mean(b.get("top10_hit_rate") for b in fold_scores),
            }
        )
    return jsonify(
        {
            "supported": True,
            "rows": int(len(clean)),
            "dates": int(clean["date"].nunique()),
            "mae_mean": safe_mean(b.get("mae") for b in fold_scores),
            "median_abs_error_median": med_or_none(b.get("median_abs_error") for b in fold_scores),
        }
    )


def _family_leaderboard(block: Mapping[str, Any], key: str, reverse: bool = True) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for family, metrics in block.items():
        if not bool(metrics.get("supported")):
            continue
        rows.append({"family": family, key: metrics.get(key), "rows": metrics.get("rows"), "dates": metrics.get("dates")})
    rows = [r for r in rows if r.get(key) is not None]
    rows.sort(key=lambda r: float(r.get(key) or 0.0), reverse=reverse)
    return jsonify(rows)


def _fit_importance(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    top_n: int = 8,
) -> List[Dict[str, Any]]:
    clean = _clean_complete(df.loc[pd.to_numeric(df[target_col], errors="coerce").notna()].copy(), feature_cols)
    if len(clean) < 30:
        return []
    y = clean[target_col].to_numpy(dtype=np.int64)
    if len(set(y.tolist())) <= 1:
        return []
    model = xgb_classifier()
    neg = int(np.sum(y == 0))
    pos = int(np.sum(y == 1))
    if pos > 0 and neg > 0:
        model.set_params(scale_pos_weight=float(neg / max(1, pos)))
    model.fit(clean[list(feature_cols)].to_numpy(dtype=np.float32), y)
    score_pairs = sorted(
        zip(feature_cols, model.feature_importances_.tolist()),
        key=lambda x: float(x[1]),
        reverse=True,
    )
    out: List[Dict[str, Any]] = []
    for feat, score in score_pairs[:top_n]:
        out.append({"feature": str(feat), "importance": roundish(score, 6)})
    return out


def build_report(summary: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# CE/PE Formula, Fibonacci, and Volume-Ratio Research")
    lines.append("")
    lines.append(f"- Generated: `{summary['generated_at']}`")
    lines.append("- Research framing:")
    for item in summary["sources"]:
        lines.append(f"  - [{item['label']}]({item['url']})")
    lines.append("- Local adaptation rule:")
    lines.append("  - Tested whether CE/PE distance, volume/OI ratios, Fibonacci range levels, and Fibonacci-interval windows improve option-buyer side selection, target capture, timing, or adverse-excursion modeling.")
    lines.append("  - Fibonacci families were compared directly against non-Fibonacci control families to separate real signal from pattern myth.")
    lines.append("")

    lines.append("## Dataset Coverage")
    for name, meta in summary["datasets"].items():
        lines.append(f"- `{name}`: rows={meta['rows']} dates={meta['dates']} label_counts={meta['label_counts']}")
    lines.append("")

    lines.append("## Router Results")
    for seg_name, block in summary["router_results"].items():
        lines.append(f"### {seg_name}")
        best = summary["router_best"].get(seg_name, {})
        if best:
            lines.append(
                f"- Best family by chosen-side `1.5x`: `{best['family']}` -> "
                f"`1.5x={best.get('chosen_side_hit_rate_1p5x_mean')}`, "
                f"`2.0x={best.get('chosen_side_hit_rate_2p0x_mean')}`, "
                f"`bal_acc={best.get('balanced_accuracy_mean')}`"
            )
        fib_comp = summary["fib_vs_control"].get(seg_name, {})
        if fib_comp:
            lines.append(
                f"- Fibo levels vs control levels: `{fib_comp.get('level_verdict')}` "
                f"(fib `{fib_comp.get('fib_level_1p5x')}` vs control `{fib_comp.get('ctrl_level_1p5x')}`)"
            )
            lines.append(
                f"- Fibo intervals vs control intervals: `{fib_comp.get('interval_verdict')}` "
                f"(fib `{fib_comp.get('fib_interval_1p5x')}` vs control `{fib_comp.get('ctrl_interval_1p5x')}`)"
            )
        lines.append("- Router leaderboard by chosen-side `1.5x`:")
        for row in summary["router_leaderboards"][seg_name][:6]:
            lines.append(
                f"  - `{row['family']}`: `1.5x={row.get('chosen_side_hit_rate_1p5x_mean')}`, "
                f"`2.0x={row.get('chosen_side_hit_rate_2p0x_mean')}`, `rows={row.get('rows')}`"
            )
        lines.append("")

    lines.append("## Side-Specific Findings")
    for seg_name, tasks in summary["task_best"].items():
        lines.append(f"### {seg_name}")
        for task_name, block in tasks.items():
            lines.append(f"- `{task_name}` best: `{block['family']}` -> `{block['metric_name']}={block['metric_value']}`")
        lines.append("")

    lines.append("## GANN Compare")
    for seg_name, blocks in summary["gann_compare"].items():
        lines.append(f"### {seg_name}")
        for setup_name, setup in blocks.items():
            if not setup.get("supported"):
                lines.append(f"- `{setup_name}`: unsupported")
                continue
            rows = []
            for model_name, metrics in setup["models"].items():
                rows.append(
                    f"`{model_name}` 1.5x={metrics.get('chosen_side_hit_rate_1p5x_mean')} 2.0x={metrics.get('chosen_side_hit_rate_2p0x_mean')} bal_acc={metrics.get('balanced_accuracy_mean')}"
                )
            lines.append(f"- `{setup_name}`: " + "; ".join(rows))
        lines.append("")

    lines.append("## Feature Importance")
    for seg_name, feat_block in summary["top_features"].items():
        lines.append(f"### {seg_name}")
        for target_name, feats in feat_block.items():
            names = ", ".join([f"{row['feature']} ({row['importance']})" for row in feats[:6]]) if feats else "none"
            lines.append(f"- `{target_name}`: {names}")
        lines.append("")

    lines.append("## Verdict")
    verdict = summary["verdict"]
    for item in verdict:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    generated_at = now_iso()
    ts = now_ts()

    index_router = _index_router_dataset()
    stock_router = _stock_router_dataset()

    index_router, index_formula = _add_formula_features(index_router)
    stock_router, stock_formula = _add_formula_features(stock_router)

    stock_symbol_dummies = list(stock_router.attrs.get("symbol_dummy_cols", []))
    base_index = list(cepe_fut.OPTION_FEATURES)
    base_stock = stock_symbol_dummies + list(stocks_cepe.OPTION_FEATURES) + list(stocks_cepe.UNDERLYING_FEATURES)

    feature_sets_index: Dict[str, List[str]] = {
        "base_option": list(base_index),
        "base_plus_distance": list(base_index) + index_formula["distance_connection"],
        "base_plus_volume": list(base_index) + index_formula["volume_ratio"],
        "base_plus_fibo_levels": list(base_index) + index_formula["fibo_levels"],
        "base_plus_control_levels": list(base_index) + index_formula["control_levels"],
        "base_plus_fibo_intervals": list(base_index) + index_formula["fibo_intervals"],
        "base_plus_control_intervals": list(base_index) + index_formula["control_intervals"],
        "base_plus_all_formula": list(base_index)
        + index_formula["distance_connection"]
        + index_formula["volume_ratio"]
        + index_formula["fibo_levels"]
        + index_formula["fibo_intervals"],
        "formula_only": index_formula["distance_connection"]
        + index_formula["volume_ratio"]
        + index_formula["fibo_levels"]
        + index_formula["fibo_intervals"],
    }
    feature_sets_stock: Dict[str, List[str]] = {
        "base_option_underlying": list(base_stock),
        "base_plus_distance": list(base_stock) + stock_formula["distance_connection"],
        "base_plus_volume": list(base_stock) + stock_formula["volume_ratio"],
        "base_plus_fibo_levels": list(base_stock) + stock_formula["fibo_levels"],
        "base_plus_control_levels": list(base_stock) + stock_formula["control_levels"],
        "base_plus_fibo_intervals": list(base_stock) + stock_formula["fibo_intervals"],
        "base_plus_control_intervals": list(base_stock) + stock_formula["control_intervals"],
        "base_plus_all_formula": list(base_stock)
        + stock_formula["distance_connection"]
        + stock_formula["volume_ratio"]
        + stock_formula["fibo_levels"]
        + stock_formula["fibo_intervals"],
        "formula_only": stock_formula["distance_connection"]
        + stock_formula["volume_ratio"]
        + stock_formula["fibo_levels"]
        + stock_formula["fibo_intervals"],
    }

    index_router_clean = _clean_complete(index_router, base_index)
    stock_router_clean = _clean_complete(stock_router, base_stock)
    label_pivot = (
        stock_router_clean.groupby(["symbol", "label"]).size().unstack(fill_value=0).reindex(columns=["CE", "PE"], fill_value=0)
    )
    balanced_symbols = [str(sym) for sym, row in label_pivot.iterrows() if int(row["CE"]) >= 3 and int(row["PE"]) >= 3]
    stock_router_honest = stock_router_clean.loc[stock_router_clean["symbol"].isin(balanced_symbols)].copy().reset_index(drop=True)

    router_results = {
        "index_nifty_only": run_router_family_suite(index_router_clean, feature_sets_index),
        "stocks_balanced": run_router_family_suite(stock_router_honest, feature_sets_stock),
    }

    router_best: Dict[str, Dict[str, Any]] = {}
    router_leaderboards: Dict[str, List[Dict[str, Any]]] = {}
    fib_vs_control: Dict[str, Dict[str, Any]] = {}
    for seg_name, block in router_results.items():
        rows = []
        for family, metrics in block.items():
            if not bool(metrics.get("supported")):
                continue
            row = {"family": family}
            row.update(metrics)
            rows.append(row)
        rows.sort(key=lambda r: float(r.get("chosen_side_hit_rate_1p5x_mean") or 0.0), reverse=True)
        router_leaderboards[seg_name] = jsonify(rows)
        if rows:
            router_best[seg_name] = jsonify(rows[0])
        fib_vs_control[seg_name] = jsonify(
            {
                "fib_level_1p5x": block.get("base_plus_fibo_levels", {}).get("chosen_side_hit_rate_1p5x_mean"),
                "ctrl_level_1p5x": block.get("base_plus_control_levels", {}).get("chosen_side_hit_rate_1p5x_mean"),
                "fib_interval_1p5x": block.get("base_plus_fibo_intervals", {}).get("chosen_side_hit_rate_1p5x_mean"),
                "ctrl_interval_1p5x": block.get("base_plus_control_intervals", {}).get("chosen_side_hit_rate_1p5x_mean"),
                "level_verdict": (
                    "FIBO_LEVELS_BEAT_CONTROL"
                    if (block.get("base_plus_fibo_levels", {}).get("chosen_side_hit_rate_1p5x_mean") or 0.0)
                    > (block.get("base_plus_control_levels", {}).get("chosen_side_hit_rate_1p5x_mean") or 0.0)
                    else "CONTROL_LEVELS_BEAT_OR_TIE"
                ),
                "interval_verdict": (
                    "FIBO_INTERVALS_BEAT_CONTROL"
                    if (block.get("base_plus_fibo_intervals", {}).get("chosen_side_hit_rate_1p5x_mean") or 0.0)
                    > (block.get("base_plus_control_intervals", {}).get("chosen_side_hit_rate_1p5x_mean") or 0.0)
                    else "CONTROL_INTERVALS_BEAT_OR_TIE"
                ),
            }
        )

    task_config = {
        "ce_hit_1p5x": ("classification", "roc_auc_mean", True),
        "pe_hit_1p5x": ("classification", "roc_auc_mean", True),
        "ce_hit_2p0x": ("classification", "roc_auc_mean", True),
        "pe_hit_2p0x": ("classification", "roc_auc_mean", True),
        "ce_mae_before_1p5x_pct": ("regression", "mae_mean", False),
        "pe_mae_before_1p5x_pct": ("regression", "mae_mean", False),
        "ce_minutes_to_1p5x": ("reg_minutes", "mae_mean", False),
        "pe_minutes_to_1p5x": ("reg_minutes", "mae_mean", False),
    }
    task_results: Dict[str, Dict[str, Dict[str, Any]]] = {
        "index_nifty_only": {},
        "stocks_all_usable": {},
    }
    for task_name, (mode, _metric_key, _reverse) in task_config.items():
        index_task_block: Dict[str, Any] = {}
        for family, cols in feature_sets_index.items():
            index_task_block[family] = run_side_task(index_router_clean, cols, task_name, mode)
        task_results["index_nifty_only"][task_name] = index_task_block

        stock_task_block: Dict[str, Any] = {}
        for family, cols in feature_sets_stock.items():
            stock_task_block[family] = run_side_task(stock_router_clean, cols, task_name, mode)
        task_results["stocks_all_usable"][task_name] = stock_task_block

    task_best: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for seg_name, seg_tasks in task_results.items():
        task_best[seg_name] = {}
        for task_name, block in seg_tasks.items():
            mode, metric_key, reverse = task_config[task_name]
            rows = []
            for family, metrics in block.items():
                if not bool(metrics.get("supported")):
                    continue
                val = metrics.get(metric_key)
                if val is None:
                    continue
                rows.append({"family": family, "metric_value": val})
            if not rows:
                continue
            rows.sort(key=lambda r: float(r["metric_value"]), reverse=reverse)
            task_best[seg_name][task_name] = {
                "family": rows[0]["family"],
                "metric_name": metric_key,
                "metric_value": rows[0]["metric_value"],
                "mode": mode,
            }

    top_features = {
        "index_nifty_only": {
            "ce_hit_1p5x_best_formula": _fit_importance(index_router_clean, feature_sets_index["base_plus_all_formula"], "ce_hit_1p5x"),
            "pe_hit_1p5x_best_formula": _fit_importance(index_router_clean, feature_sets_index["base_plus_all_formula"], "pe_hit_1p5x"),
        },
        "stocks_all_usable": {
            "ce_hit_1p5x_best_formula": _fit_importance(stock_router_clean, feature_sets_stock["base_plus_all_formula"], "ce_hit_1p5x"),
            "pe_hit_1p5x_best_formula": _fit_importance(stock_router_clean, feature_sets_stock["base_plus_all_formula"], "pe_hit_1p5x"),
        },
    }

    gann_compare: Dict[str, Dict[str, Any]] = {"index_nifty_only": {}, "stocks_balanced": {}}
    index_best_family = str(router_best.get("index_nifty_only", {}).get("family") or "base_option")
    stock_best_family = str(router_best.get("stocks_balanced", {}).get("family") or "base_option_underlying")
    for seg_name, seg_df, feature_map, base_name, best_name in (
        ("index_nifty_only", index_router_clean, feature_sets_index, "base_option", index_best_family),
        ("stocks_balanced", stock_router_honest, feature_sets_stock, "base_option_underlying", stock_best_family),
    ):
        gann_compare[seg_name]["base_family"] = run_router_model_compare(seg_df, feature_map[base_name])
        if best_name != base_name and best_name in feature_map:
            gann_compare[seg_name]["best_formula_family"] = run_router_model_compare(seg_df, feature_map[best_name])
        else:
            gann_compare[seg_name]["best_formula_family"] = gann_compare[seg_name]["base_family"]

    datasets = {
        "index_nifty_only": {
            "rows": int(len(index_router_clean)),
            "dates": int(index_router_clean["date"].nunique()),
            "label_counts": {str(k): int(v) for k, v in index_router_clean["label"].value_counts().to_dict().items()},
        },
        "stocks_all_usable": {
            "rows": int(len(stock_router_clean)),
            "dates": int(stock_router_clean["date"].nunique()),
            "label_counts": {str(k): int(v) for k, v in stock_router_clean["label"].value_counts().to_dict().items()},
        },
        "stocks_balanced": {
            "rows": int(len(stock_router_honest)),
            "dates": int(stock_router_honest["date"].nunique()),
            "label_counts": {str(k): int(v) for k, v in stock_router_honest["label"].value_counts().to_dict().items()},
        },
    }

    verdict: List[str] = []
    idx_best = router_best.get("index_nifty_only", {})
    stk_best = router_best.get("stocks_balanced", {})
    if idx_best:
        verdict.append(
            "Index/NIFTY side-routing me CE/PE distance-volume-fibo formulas ka niche value mila, but router uplift only tab meaningful maana jayega jab chosen-side `1.5x` base se materially upar ho."
        )
    if stk_best:
        verdict.append(
            "Stocks me formula families ko broad route replacement nahi maana ja sakta unless balanced-stock result base-option-underlying se upar nikle."
        )
    if (fib_vs_control.get("index_nifty_only", {}).get("level_verdict") == "CONTROL_LEVELS_BEAT_OR_TIE") and (
        fib_vs_control.get("stocks_balanced", {}).get("level_verdict") == "CONTROL_LEVELS_BEAT_OR_TIE"
    ):
        verdict.append("Pure Fibonacci range levels standalone magic nahi lage; generic non-Fibonacci control levels matched or beat them, so local truth leans myth-or-proxy rather than unique edge.")
    else:
        verdict.append("Fibonacci levels me kuch local signal ho sakta hai, but only if they beat matched non-Fibonacci controls; otherwise unhe unique edge mat mano.")
    if (
        fib_vs_control.get("index_nifty_only", {}).get("interval_verdict") == "FIBO_INTERVALS_BEAT_CONTROL"
        or fib_vs_control.get("stocks_balanced", {}).get("interval_verdict") == "FIBO_INTERVALS_BEAT_CONTROL"
    ):
        verdict.append("Fibonacci-style interval windows are more credible than static fib chart levels if they beat matched control windows on side-hit or timing tasks.")
    else:
        verdict.append("Fibonacci interval windows bhi tabhi real maan-ne layak hain jab matched control windows ko consistently beat karein; warna ye bhi structure-proxy hi hain.")
    verdict.append("Volume/OI ratio family useful tab mani jayegi jab PE/CE target-hit ranking improve kare; raw PCR-style heuristics alone ko direct trading truth mat mano.")

    summary = {
        "generated_at": generated_at,
        "sources": [
            {
                "label": "ScienceDirect abstract page",
                "url": "https://www.sciencedirect.com/science/article/abs/pii/S0378426612001082",
            },
            {
                "label": "ScienceDirect search result snippet for S0378426612001082",
                "url": "https://www.sciencedirect.com/science/article/abs/pii/S0378426612001082",
            },
        ],
        "datasets": jsonify(datasets),
        "router_results": jsonify(router_results),
        "router_best": jsonify(router_best),
        "router_leaderboards": jsonify(router_leaderboards),
        "fib_vs_control": jsonify(fib_vs_control),
        "side_task_results": jsonify(task_results),
        "task_best": jsonify(task_best),
        "top_features": jsonify(top_features),
        "gann_compare": jsonify(gann_compare),
        "verdict": verdict,
    }

    md_text = build_report(summary)
    json_path = LOGS_DIR / f"cepe_formula_fibo_volume_research_{ts}.json"
    md_path = LOGS_DIR / f"cepe_formula_fibo_volume_research_{ts}.md"
    latest_json = LOGS_DIR / "cepe_formula_fibo_volume_research_latest.json"
    latest_md = LOGS_DIR / "cepe_formula_fibo_volume_research_latest.md"

    json_path.write_text(json.dumps(jsonify(summary), indent=2), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    latest_json.write_text(json.dumps(jsonify(summary), indent=2), encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
