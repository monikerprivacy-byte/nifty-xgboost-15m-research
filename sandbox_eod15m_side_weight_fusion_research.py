#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit

import sandbox_cepe_futures_include_exclude_research as idx_cepe
import sandbox_futures_ma_regime_research as futreg
import sandbox_mission_loss_ttm_deep_decode as mission
import sandbox_stocks_cepe_underlying_include_exclude_research as stk_cepe
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOGS_DIR = ROOT / "logs"

LABEL_TO_ID = {"CE": 0, "PE": 1}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}
GAP_FLAT_CUTOFF_PCT = 0.15

EOD_PREV_FEATURES = [
    "eod_prev_ret_pct",
    "eod_prev_abs_ret_pct",
    "eod_prev_range_pct",
    "eod_prev_rv_ratio",
    "eod_prev_vol_jump_5",
    "eod_prev_oi_jump_5",
    "eod_prev_flow_imbalance",
    "eod_prev_oi_imbalance",
    "eod_prev_ce_share",
    "eod_prev_pe_share",
    "eod_prev_mte_min_near",
    "eod_prev_mte_min_med",
]

INDEX_INTRADAY_FEATURES = idx_cepe.FUTURES_FEATURES + [
    "gap_pct",
    "gap_up_flag",
    "gap_down_flag",
]

STOCK_INTRADAY_FEATURES = stk_cepe.UNDERLYING_FEATURES + [
    "gap_up_flag",
    "gap_down_flag",
]

WEIGHT_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
THRESHOLD_GRID = [0.45, 0.50, 0.55]
REGIME_BIAS_GRID = [0.0, 0.05, 0.10, 0.15]
AGREE_BONUS_GRID = [0.0, 0.03, 0.06]


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    present = sorted(set(np.asarray(y_true, dtype=np.int64).tolist()))
    recalls = []
    for cls in present:
        mask = y_true == cls
        if mask.any():
            recalls.append(float((y_pred[mask] == cls).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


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


def _gap_flags(gap_pct: Any) -> Tuple[float, float, str]:
    if gap_pct is None or pd.isna(gap_pct):
        return 0.0, 0.0, "unknown"
    gap = float(gap_pct)
    if gap >= GAP_FLAT_CUTOFF_PCT:
        return 1.0, 0.0, "gap_up"
    if gap <= -GAP_FLAT_CUTOFF_PCT:
        return 0.0, 1.0, "gap_down"
    return 0.0, 0.0, "flat_gap"


def _fit_predict_proba(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    y = train_df["label_id"].to_numpy(dtype=np.int64)
    classes = np.asarray(sorted(np.unique(y)), dtype=np.int64)
    if len(classes) == 0:
        return np.full(len(test_df), 0.5, dtype=np.float64)
    if len(classes) == 1:
        return np.full(len(test_df), float(classes[0]), dtype=np.float64)
    model = _model_factory()
    model.fit(train_df[list(feature_cols)].to_numpy(dtype=np.float32), y)
    proba = model.predict_proba(test_df[list(feature_cols)].to_numpy(dtype=np.float32))
    if proba.shape[1] == 1:
        return np.full(len(test_df), 0.5, dtype=np.float64)
    return np.asarray(proba[:, LABEL_TO_ID["PE"]], dtype=np.float64)


def _objective(metrics: Dict[str, Any]) -> float:
    return float(
        0.35 * float(metrics.get("balanced_accuracy", 0.0) or 0.0)
        + 0.25 * float(metrics.get("chosen_side_hit_rate_1p5x", 0.0) or 0.0)
        + 0.15 * float(metrics.get("chosen_side_hit_rate_1p3x", 0.0) or 0.0)
        + 0.10 * float(metrics.get("chosen_side_hit_rate_2p0x", 0.0) or 0.0)
        + 0.15 * float(metrics.get("macro_f1", 0.0) or 0.0)
    )


def _evaluate(df: pd.DataFrame, pred_ids: np.ndarray) -> Dict[str, Any]:
    y_true = df["label_id"].to_numpy(dtype=np.int64)
    pred_ids = np.asarray(pred_ids, dtype=np.int64)
    pred_labels = np.asarray([ID_TO_LABEL[int(x)] for x in pred_ids], dtype=object)
    true_labels = np.asarray([ID_TO_LABEL[int(x)] for x in y_true], dtype=object)

    out: Dict[str, Any] = {
        "events": int(len(df)),
        "accuracy": float(accuracy_score(y_true, pred_ids)),
        "balanced_accuracy": float(_balanced_accuracy(y_true, pred_ids)),
        "macro_f1": float(f1_score(y_true, pred_ids, labels=[0, 1], average="macro", zero_division=0)),
        "ce_precision": float(precision_score(y_true, pred_ids, pos_label=LABEL_TO_ID["CE"], zero_division=0)),
        "ce_recall": float(recall_score(y_true, pred_ids, pos_label=LABEL_TO_ID["CE"], zero_division=0)),
        "pe_precision": float(precision_score(y_true, pred_ids, pos_label=LABEL_TO_ID["PE"], zero_division=0)),
        "pe_recall": float(recall_score(y_true, pred_ids, pos_label=LABEL_TO_ID["PE"], zero_division=0)),
        "pred_label_counts": {str(k): int(v) for k, v in pd.Series(pred_labels).value_counts().to_dict().items()},
        "true_label_counts": {str(k): int(v) for k, v in pd.Series(true_labels).value_counts().to_dict().items()},
        "pred_pe_share": float((pred_ids == LABEL_TO_ID["PE"]).mean()) if len(pred_ids) else 0.0,
        "true_pe_share": float((y_true == LABEL_TO_ID["PE"]).mean()) if len(y_true) else 0.0,
    }

    hit13: List[int] = []
    hit15: List[int] = []
    hit20: List[int] = []
    t15: List[float] = []
    mae15: List[float] = []
    for i, row in df.reset_index(drop=True).iterrows():
        pick = str(pred_labels[i])
        pref = "ce" if pick == "CE" else "pe"
        hit13.append(int(row.get(f"{pref}_hit_1p3x", 0) or 0))
        hit15.append(int(row.get(f"{pref}_hit_1p5x", 0) or 0))
        hit20.append(int(row.get(f"{pref}_hit_2p0x", 0) or 0))
        mins = row.get(f"{pref}_minutes_to_1p5x")
        mae = row.get(f"{pref}_mae_before_1p5x_pct")
        if mins is not None and pd.notna(mins):
            t15.append(float(mins))
        if mae is not None and pd.notna(mae):
            mae15.append(float(mae))

    out["chosen_side_hit_rate_1p3x"] = float(np.mean(np.asarray(hit13, dtype=np.float64))) if hit13 else 0.0
    out["chosen_side_hit_rate_1p5x"] = float(np.mean(np.asarray(hit15, dtype=np.float64))) if hit15 else 0.0
    out["chosen_side_hit_rate_2p0x"] = float(np.mean(np.asarray(hit20, dtype=np.float64))) if hit20 else 0.0
    out["chosen_side_median_minutes_to_1p5x"] = float(np.median(np.asarray(t15, dtype=np.float64))) if t15 else None
    out["chosen_side_mae_before_1p5x_median_pct"] = float(np.median(np.asarray(mae15, dtype=np.float64))) if mae15 else None
    out["objective_score"] = _objective(out)
    return jsonify(out)


def _candidate_pool() -> List[Tuple[float, float, float]]:
    rows: List[Tuple[float, float, float]] = []
    for w_opt in WEIGHT_GRID:
        for w_15 in WEIGHT_GRID:
            w_eod = round(1.0 - float(w_opt) - float(w_15), 10)
            if w_eod < -1e-9 or w_eod > 1.0 + 1e-9:
                continue
            if w_eod < 0:
                continue
            rows.append((round(float(w_opt), 2), round(float(w_15), 2), round(float(w_eod), 2)))
    seen = []
    for row in rows:
        if row not in seen:
            seen.append(row)
    return seen


def _load_prev_eod_context() -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    eod = mission._add_eod_features(mission._load_eod(con))
    con.close()
    if eod.empty:
        return eod
    eod = eod.sort_values(["symbol", "date"]).reset_index(drop=True)
    out = eod[["symbol", "date"]].copy()
    mapping = {
        "ret_pct": "eod_prev_ret_pct",
        "abs_ret_pct": "eod_prev_abs_ret_pct",
        "range_pct": "eod_prev_range_pct",
        "rv_ratio": "eod_prev_rv_ratio",
        "vol_jump_5": "eod_prev_vol_jump_5",
        "oi_jump_5": "eod_prev_oi_jump_5",
        "flow_imbalance": "eod_prev_flow_imbalance",
        "oi_imbalance": "eod_prev_oi_imbalance",
        "ce_share": "eod_prev_ce_share",
        "pe_share": "eod_prev_pe_share",
        "mte_min_near": "eod_prev_mte_min_near",
        "mte_min_med": "eod_prev_mte_min_med",
    }
    for src, dst in mapping.items():
        out[dst] = eod.groupby("symbol")[src].shift(1)
    return out


def _build_index_gap_context() -> pd.DataFrame:
    fut15 = futreg.add_futures_features(futreg.load_futures_15m()).copy()
    if fut15.empty:
        return pd.DataFrame()
    day = (
        fut15.groupby(["symbol", "date"], sort=False)
        .agg(day_open=("day_open", "first"), day_close=("close", "last"))
        .reset_index()
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    day["prev_day_close"] = day.groupby("symbol")["day_close"].shift(1)
    day["gap_pct"] = ((pd.to_numeric(day["day_open"], errors="coerce") / pd.to_numeric(day["prev_day_close"], errors="coerce")) - 1.0) * 100.0
    flags = day["gap_pct"].apply(_gap_flags)
    day["gap_up_flag"] = [float(x[0]) for x in flags]
    day["gap_down_flag"] = [float(x[1]) for x in flags]
    day["gap_regime"] = [str(x[2]) for x in flags]
    return day[["symbol", "date", "gap_pct", "gap_up_flag", "gap_down_flag", "gap_regime"]].copy()


def build_index_events_extended() -> pd.DataFrame:
    fut15 = futreg.add_futures_features(futreg.load_futures_15m())
    options = futreg.load_options_1m()
    gap_ctx = _build_index_gap_context()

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
            h13, m13, _t13 = futreg._first_touch(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, mult=1.3)
            h15, m15, t15 = futreg._first_touch(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, mult=1.5)
            h20, m20, _t20 = futreg._first_touch(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, mult=2.0)
            mae15 = futreg._mae_before(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, until_ts=t15)
            feat = idx_cepe._path_feature_block(
                path=path,
                row_ts=pd.Timestamp(opt_row["ts"]),
                fut_px=fut_px,
                strike=float(opt_row["strike"]),
                event_day=day,
            )
            side_data[side] = {
                "entry_px": entry_px,
                "hit_1p3x": int(h13),
                "hit_1p5x": int(h15),
                "hit_2p0x": int(h20),
                "minutes_to_1p3x": m13,
                "minutes_to_1p5x": m15,
                "minutes_to_2p0x": m20,
                "mae_before_1p5x_pct": mae15,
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
        row["ce_minus_pe_ret_1m"] = float((row["ce_ret_1m"] or 0.0) - (row["pe_ret_1m"] or 0.0)) if pd.notna(row["ce_ret_1m"]) and pd.notna(row["pe_ret_1m"]) else np.nan
        row["ce_minus_pe_ret_3m"] = float((row["ce_ret_3m"] or 0.0) - (row["pe_ret_3m"] or 0.0)) if pd.notna(row["ce_ret_3m"]) and pd.notna(row["pe_ret_3m"]) else np.nan
        row["ce_minus_pe_ret_5m"] = float((row["ce_ret_5m"] or 0.0) - (row["pe_ret_5m"] or 0.0)) if pd.notna(row["ce_ret_5m"]) and pd.notna(row["pe_ret_5m"]) else np.nan
        for col in idx_cepe.FUTURES_FEATURES:
            row[col] = r[col]
        rows.append(row)

    if not rows:
        raise RuntimeError("No index event rows built.")
    out = pd.DataFrame(rows).sort_values(["date", "symbol", "event_ts"]).reset_index(drop=True)
    out = out.merge(gap_ctx, on=["symbol", "date"], how="left")
    for state in ("BULL", "BEAR", "NEUTRAL"):
        out[f"market_state_{state.lower()}"] = (out["market_state"].astype(str) == state).astype(float)
    return out


def _enrich_with_eod(frame: pd.DataFrame, eod_ctx: pd.DataFrame, *, gap_col: str) -> pd.DataFrame:
    out = frame.merge(eod_ctx, on=["symbol", "date"], how="left")
    flags = out[gap_col].apply(_gap_flags)
    out["gap_up_flag"] = [float(x[0]) for x in flags]
    out["gap_down_flag"] = [float(x[1]) for x in flags]
    out["gap_regime"] = [str(x[2]) for x in flags]
    return out


def _summarize_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    return jsonify(
        {
            "events": int(len(df)),
            "date_min": str(df["date"].min()) if not df.empty else None,
            "date_max": str(df["date"].max()) if not df.empty else None,
            "symbols": int(df["symbol"].nunique()) if not df.empty else 0,
            "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().to_dict().items()} if "label" in df.columns else {},
            "gap_regimes": {str(k): int(v) for k, v in df["gap_regime"].value_counts().to_dict().items()} if "gap_regime" in df.columns else {},
        }
    )


def _evaluate_candidate_frames(
    fold_frames: List[pd.DataFrame],
    pred_fn,
) -> Dict[str, Any]:
    fold_metrics: List[Dict[str, Any]] = []
    pooled_frames: List[pd.DataFrame] = []
    pooled_preds: List[np.ndarray] = []
    for test_df in fold_frames:
        pred_ids = np.asarray(pred_fn(test_df), dtype=np.int64)
        fold_metrics.append(_evaluate(test_df, pred_ids))
        pooled_frames.append(test_df)
        pooled_preds.append(pred_ids)
    agg_frame = pd.DataFrame(fold_metrics)
    pooled_df = pd.concat(pooled_frames, ignore_index=True) if pooled_frames else pd.DataFrame()
    pooled_pred = np.concatenate(pooled_preds) if pooled_preds else np.asarray([], dtype=np.int64)
    aggregate = _evaluate(pooled_df, pooled_pred) if not pooled_df.empty else {}
    aggregate["folds"] = int(len(fold_metrics))
    aggregate["fold_mean_objective"] = float(agg_frame["objective_score"].mean()) if not agg_frame.empty else None
    aggregate["fold_mean_balanced_accuracy"] = float(agg_frame["balanced_accuracy"].mean()) if not agg_frame.empty else None
    return {"folds": fold_metrics, "aggregate": jsonify(aggregate)}


def _prepare_folds(
    frame: pd.DataFrame,
    *,
    option_cols: Sequence[str],
    intraday_cols: Sequence[str],
    eod_cols: Sequence[str],
) -> List[pd.DataFrame]:
    unique_dates = np.asarray(sorted(pd.Series(frame["date"]).drop_duplicates().tolist()))
    if len(unique_dates) < 8:
        return []
    n_splits = 3 if len(unique_dates) < 16 else 4
    tscv = TimeSeriesSplit(n_splits=n_splits)

    fold_frames: List[pd.DataFrame] = []
    for train_idx, test_idx in tscv.split(unique_dates):
        train_dates = set(unique_dates[train_idx].tolist())
        test_dates = set(unique_dates[test_idx].tolist())
        train_df = frame.loc[frame["date"].isin(train_dates)].copy().reset_index(drop=True)
        test_df = frame.loc[frame["date"].isin(test_dates)].copy().reset_index(drop=True)
        if train_df.empty or test_df.empty:
            continue
        test_df["proba_option_pe"] = _fit_predict_proba(train_df, test_df, option_cols)
        test_df["proba_intraday_pe"] = _fit_predict_proba(train_df, test_df, intraday_cols)
        test_df["proba_eod_pe"] = _fit_predict_proba(train_df, test_df, eod_cols)
        test_df["proba_concat_pe"] = _fit_predict_proba(train_df, test_df, list(option_cols) + list(intraday_cols) + list(eod_cols))
        fold_frames.append(test_df)
    return fold_frames


def _fixed_pred_fn(
    *,
    w_opt: float,
    w_15: float,
    w_eod: float,
    threshold: float,
):
    def _inner(df: pd.DataFrame) -> np.ndarray:
        p = (
            float(w_opt) * pd.to_numeric(df["proba_option_pe"], errors="coerce").fillna(0.5)
            + float(w_15) * pd.to_numeric(df["proba_intraday_pe"], errors="coerce").fillna(0.5)
            + float(w_eod) * pd.to_numeric(df["proba_eod_pe"], errors="coerce").fillna(0.5)
        )
        return np.where(p >= float(threshold), LABEL_TO_ID["PE"], LABEL_TO_ID["CE"]).astype(np.int64)

    return _inner


def _adaptive_pred_fn(
    *,
    w_opt: float,
    w_15: float,
    w_eod: float,
    threshold: float,
    regime_bias: float,
    agree_bonus: float,
):
    def _inner(df: pd.DataFrame) -> np.ndarray:
        p_opt = pd.to_numeric(df["proba_option_pe"], errors="coerce").fillna(0.5)
        p_15 = pd.to_numeric(df["proba_intraday_pe"], errors="coerce").fillna(0.5)
        p_eod = pd.to_numeric(df["proba_eod_pe"], errors="coerce").fillna(0.5)
        p = float(w_opt) * p_opt + float(w_15) * p_15 + float(w_eod) * p_eod

        gap_regime = df["gap_regime"].astype(str)
        p = np.where(gap_regime.eq("gap_down"), p + float(regime_bias), p)
        p = np.where(gap_regime.eq("gap_up"), p - float(regime_bias), p)

        sign_15 = np.sign(p_15 - 0.5)
        sign_eod = np.sign(p_eod - 0.5)
        sign_opt = np.sign(p_opt - 0.5)
        agree_pe = (sign_15 > 0) & (sign_eod > 0) & (sign_opt > 0)
        agree_ce = (sign_15 < 0) & (sign_eod < 0) & (sign_opt < 0)
        p = np.where(agree_pe, p + float(agree_bonus), p)
        p = np.where(agree_ce, p - float(agree_bonus), p)
        p = np.clip(p, 0.0, 1.0)
        return np.where(p >= float(threshold), LABEL_TO_ID["PE"], LABEL_TO_ID["CE"]).astype(np.int64)

    return _inner


def _search_best_fixed(fold_frames: List[pd.DataFrame]) -> Dict[str, Any]:
    best: Optional[Dict[str, Any]] = None
    for w_opt, w_15, w_eod in _candidate_pool():
        for threshold in THRESHOLD_GRID:
            result = _evaluate_candidate_frames(
                fold_frames,
                _fixed_pred_fn(w_opt=w_opt, w_15=w_15, w_eod=w_eod, threshold=threshold),
            )
            score = float((result.get("aggregate") or {}).get("fold_mean_objective") or 0.0)
            cand = {
                "weights": {"option": w_opt, "intraday_15m": w_15, "eod_prev": w_eod},
                "threshold": float(threshold),
                "result": result,
                "score": score,
            }
            if best is None or score > float(best["score"]):
                best = cand
    return jsonify(best or {})


def _search_best_adaptive(fold_frames: List[pd.DataFrame], fixed_best: Dict[str, Any]) -> Dict[str, Any]:
    if not fixed_best:
        return {}
    weights = dict(fixed_best.get("weights") or {})
    base_threshold = float(fixed_best.get("threshold") or 0.5)
    best: Optional[Dict[str, Any]] = None
    for regime_bias in REGIME_BIAS_GRID:
        for agree_bonus in AGREE_BONUS_GRID:
            result = _evaluate_candidate_frames(
                fold_frames,
                _adaptive_pred_fn(
                    w_opt=float(weights.get("option", 0.0)),
                    w_15=float(weights.get("intraday_15m", 0.0)),
                    w_eod=float(weights.get("eod_prev", 0.0)),
                    threshold=base_threshold,
                    regime_bias=float(regime_bias),
                    agree_bonus=float(agree_bonus),
                ),
            )
            score = float((result.get("aggregate") or {}).get("fold_mean_objective") or 0.0)
            cand = {
                "weights": weights,
                "threshold": base_threshold,
                "regime_bias": float(regime_bias),
                "agree_bonus": float(agree_bonus),
                "result": result,
                "score": score,
            }
            if best is None or score > float(best["score"]):
                best = cand
    return jsonify(best or {})


def _run_dataset(
    frame: pd.DataFrame,
    *,
    name: str,
    option_cols: Sequence[str],
    intraday_cols: Sequence[str],
    eod_cols: Sequence[str],
) -> Dict[str, Any]:
    frame = frame.copy().sort_values(["date", "symbol", "event_ts"]).reset_index(drop=True)
    fold_frames = _prepare_folds(frame, option_cols=option_cols, intraday_cols=intraday_cols, eod_cols=eod_cols)
    if not fold_frames:
        return {"dataset": name, "error": "Too few unique dates after filtering", "coverage": _summarize_dataset(frame)}

    single_option = _evaluate_candidate_frames(
        fold_frames,
        lambda df: np.where(pd.to_numeric(df["proba_option_pe"], errors="coerce").fillna(0.5) >= 0.5, LABEL_TO_ID["PE"], LABEL_TO_ID["CE"]),
    )
    single_intraday = _evaluate_candidate_frames(
        fold_frames,
        lambda df: np.where(pd.to_numeric(df["proba_intraday_pe"], errors="coerce").fillna(0.5) >= 0.5, LABEL_TO_ID["PE"], LABEL_TO_ID["CE"]),
    )
    single_eod = _evaluate_candidate_frames(
        fold_frames,
        lambda df: np.where(pd.to_numeric(df["proba_eod_pe"], errors="coerce").fillna(0.5) >= 0.5, LABEL_TO_ID["PE"], LABEL_TO_ID["CE"]),
    )
    concat_all = _evaluate_candidate_frames(
        fold_frames,
        lambda df: np.where(pd.to_numeric(df["proba_concat_pe"], errors="coerce").fillna(0.5) >= 0.5, LABEL_TO_ID["PE"], LABEL_TO_ID["CE"]),
    )
    best_fixed = _search_best_fixed(fold_frames)
    best_adaptive = _search_best_adaptive(fold_frames, best_fixed)

    return jsonify(
        {
            "dataset": name,
            "coverage": _summarize_dataset(frame),
            "single_models": {
                "option_only": single_option,
                "intraday_15m_only": single_intraday,
                "eod_prev_only": single_eod,
                "concat_option_15m_eod": concat_all,
            },
            "best_fixed_weight_fusion": best_fixed,
            "best_adaptive_fusion": best_adaptive,
        }
    )


def build_report() -> Dict[str, Any]:
    eod_ctx = _load_prev_eod_context()

    index_events = build_index_events_extended()
    index_events = _enrich_with_eod(index_events, eod_ctx, gap_col="gap_pct")
    index_nifty = index_events.loc[index_events["symbol"] == "NIFTY"].copy().reset_index(drop=True)

    stock_events = stk_cepe.build_stock_cepe_events()
    stock_events = _enrich_with_eod(stock_events, eod_ctx, gap_col="ul_gap_from_prev_close_pct")
    balanced_symbols = (
        stock_events.groupby(["symbol", "label"]).size().unstack(fill_value=0).reset_index()
        .loc[lambda x: (x.get("CE", 0) >= 3) & (x.get("PE", 0) >= 3), "symbol"]
        .astype(str)
        .tolist()
    )
    stock_balanced = stock_events.loc[stock_events["symbol"].isin(balanced_symbols)].copy().reset_index(drop=True)

    results = {
        "index_all": _run_dataset(
            index_events,
            name="index_all",
            option_cols=idx_cepe.OPTION_FEATURES,
            intraday_cols=INDEX_INTRADAY_FEATURES,
            eod_cols=EOD_PREV_FEATURES,
        ),
        "index_nifty_only": _run_dataset(
            index_nifty,
            name="index_nifty_only",
            option_cols=idx_cepe.OPTION_FEATURES,
            intraday_cols=INDEX_INTRADAY_FEATURES,
            eod_cols=EOD_PREV_FEATURES,
        ),
        "stocks_all": _run_dataset(
            stock_events,
            name="stocks_all",
            option_cols=stk_cepe.OPTION_FEATURES,
            intraday_cols=STOCK_INTRADAY_FEATURES,
            eod_cols=EOD_PREV_FEATURES,
        ),
        "stocks_balanced_ge3": _run_dataset(
            stock_balanced,
            name="stocks_balanced_ge3",
            option_cols=stk_cepe.OPTION_FEATURES,
            intraday_cols=STOCK_INTRADAY_FEATURES,
            eod_cols=EOD_PREV_FEATURES,
        ),
    }

    return jsonify(
        {
            "generated_at": now_iso(),
            "task": "Research EOD vs 15m vs option-side weighting for CE/PE direction capture with regime-aware adaptive bias.",
            "coverage_notes": {
                "index_primary_honest_lane": "NIFTY-only remains the honest mixed index lane; BANKNIFTY stays PE-heavy.",
                "stocks_primary_honest_lane": "balanced_ge3 symbols require at least 3 CE and 3 PE winners.",
                "eod_context": "Previous-day EOD option-market context is shifted forward and used as next-day side prior.",
                "adaptive_rule": "gap_up biases CE, gap_down biases PE, and EOD-15m-option agreement receives a confidence bonus.",
            },
            "results": results,
        }
    )


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# EOD vs 15m Side Weight Fusion Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Coverage notes: `{report.get('coverage_notes')}`")
    lines.append("")

    for name in ("index_all", "index_nifty_only", "stocks_all", "stocks_balanced_ge3"):
        block = (report.get("results") or {}).get(name) or {}
        lines.append(f"## {name}")
        lines.append(f"- Coverage: `{block.get('coverage')}`")
        if block.get("error"):
            lines.append(f"- Error: `{block.get('error')}`")
            lines.append("")
            continue
        single = block.get("single_models") or {}
        for key in ("option_only", "intraday_15m_only", "eod_prev_only", "concat_option_15m_eod"):
            agg = ((single.get(key) or {}).get("aggregate") or {})
            lines.append(
                f"- {key}: bal_acc=`{agg.get('balanced_accuracy')}` "
                f"1.3x=`{agg.get('chosen_side_hit_rate_1p3x')}` "
                f"1.5x=`{agg.get('chosen_side_hit_rate_1p5x')}` "
                f"2.0x=`{agg.get('chosen_side_hit_rate_2p0x')}` "
                f"pred_pe_share=`{agg.get('pred_pe_share')}`"
            )
        fixed = block.get("best_fixed_weight_fusion") or {}
        fixed_agg = ((fixed.get("result") or {}).get("aggregate") or {})
        lines.append(
            f"- best_fixed_weight_fusion: weights=`{fixed.get('weights')}` threshold=`{fixed.get('threshold')}` "
            f"bal_acc=`{fixed_agg.get('balanced_accuracy')}` "
            f"1.3x=`{fixed_agg.get('chosen_side_hit_rate_1p3x')}` "
            f"1.5x=`{fixed_agg.get('chosen_side_hit_rate_1p5x')}` "
            f"2.0x=`{fixed_agg.get('chosen_side_hit_rate_2p0x')}` "
            f"pred_pe_share=`{fixed_agg.get('pred_pe_share')}`"
        )
        adaptive = block.get("best_adaptive_fusion") or {}
        adaptive_agg = ((adaptive.get("result") or {}).get("aggregate") or {})
        lines.append(
            f"- best_adaptive_fusion: weights=`{adaptive.get('weights')}` threshold=`{adaptive.get('threshold')}` "
            f"regime_bias=`{adaptive.get('regime_bias')}` agree_bonus=`{adaptive.get('agree_bonus')}` "
            f"bal_acc=`{adaptive_agg.get('balanced_accuracy')}` "
            f"1.3x=`{adaptive_agg.get('chosen_side_hit_rate_1p3x')}` "
            f"1.5x=`{adaptive_agg.get('chosen_side_hit_rate_1p5x')}` "
            f"2.0x=`{adaptive_agg.get('chosen_side_hit_rate_2p0x')}` "
            f"pred_pe_share=`{adaptive_agg.get('pred_pe_share')}`"
        )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report()
    ts = now_ts()
    out_json = LOGS_DIR / f"eod15m_side_weight_fusion_research_{ts}.json"
    out_md = LOGS_DIR / f"eod15m_side_weight_fusion_research_{ts}.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
