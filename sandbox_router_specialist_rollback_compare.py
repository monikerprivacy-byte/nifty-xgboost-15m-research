#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

import sandbox_cepe_futures_include_exclude_research as idx_cepe
import sandbox_eod15m_side_weight_fusion_research as fusion
from side_buyer_eval_utils import jsonify, roundish, summarize_predicted_side_trades


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

TAGS = ("1p3x", "1p5x", "2p0x")
CORE_EOD_4 = (
    "eod_prev_ret_pct",
    "eod_prev_abs_ret_pct",
    "eod_prev_range_pct",
    "eod_prev_rv_ratio",
)

INDEX_CURRENT_LIKE = {"option": 0.0, "intraday_15m": 0.75, "eod_prev": 0.25, "threshold": 0.50}
INDEX_RESEARCH_BEST = {"option": 0.1, "intraday_15m": 0.4, "eod_prev": 0.5, "threshold": 0.55}
STOCKS_CURRENT_LIKE = {"option": 0.0, "intraday_15m": 0.75, "eod_prev": 0.25, "threshold": 0.50}
STOCKS_RESEARCH_BEST = {"option": 0.2, "intraday_15m": 0.8, "eod_prev": 0.0, "threshold": 0.55}

DEFAULT_INDEX_ROUTER = {
    "idx_pe_min": 0.60,
    "idx_pe_15_min": 0.55,
    "idx_pe_eod_min": 0.52,
    "idx_gapup_pe_override_min": 0.72,
    "idx_ce_gapup_max": 0.40,
    "idx_ce_gapup_15_max": 0.45,
    "idx_ce_recovery_max": 0.38,
    "idx_ce_recovery_15_max": 0.46,
    "idx_ce_opt_max": 0.45,
    "idx_recovery_ret1_min": 0.02,
    "idx_recovery_ret3_min": 0.05,
}

DEFAULT_STOCK_ROUTER = {
    "stk_pe_min": 0.64,
    "stk_pe_15_min": 0.58,
    "stk_gapup_pe_min": 0.70,
    "stk_gapup_block_eod_ce_max": 0.42,
    "stk_opt_opp_max": 0.45,
}

INDEX_PE_SETS = [
    {"idx_pe_min": 0.58, "idx_pe_15_min": 0.52, "idx_pe_eod_min": 0.50},
    {"idx_pe_min": 0.60, "idx_pe_15_min": 0.55, "idx_pe_eod_min": 0.52},
    {"idx_pe_min": 0.62, "idx_pe_15_min": 0.58, "idx_pe_eod_min": 0.52},
]

INDEX_CE_GAPUP_SETS = [
    {"idx_ce_gapup_max": 0.42, "idx_ce_gapup_15_max": 0.48, "idx_ce_opt_max": 0.48},
    {"idx_ce_gapup_max": 0.40, "idx_ce_gapup_15_max": 0.45, "idx_ce_opt_max": 0.45},
    {"idx_ce_gapup_max": 0.38, "idx_ce_gapup_15_max": 0.45, "idx_ce_opt_max": 0.45},
]

INDEX_RECOVERY_SETS = [
    {"idx_ce_recovery_max": 0.40, "idx_ce_recovery_15_max": 0.48, "idx_recovery_ret1_min": 0.00, "idx_recovery_ret3_min": 0.00},
    {"idx_ce_recovery_max": 0.38, "idx_ce_recovery_15_max": 0.46, "idx_recovery_ret1_min": 0.02, "idx_recovery_ret3_min": 0.05},
    {"idx_ce_recovery_max": 0.38, "idx_ce_recovery_15_max": 0.46, "idx_recovery_ret1_min": 0.05, "idx_recovery_ret3_min": 0.10},
]

INDEX_GAPUP_OVERRIDE_MINS = [0.70, 0.72]

STOCK_PE_SETS = [
    {"stk_pe_min": 0.62, "stk_pe_15_min": 0.55},
    {"stk_pe_min": 0.64, "stk_pe_15_min": 0.58},
    {"stk_pe_min": 0.66, "stk_pe_15_min": 0.60},
    {"stk_pe_min": 0.68, "stk_pe_15_min": 0.60},
]

STOCK_GAPUP_SETS = [
    {"stk_gapup_pe_min": 0.68, "stk_gapup_block_eod_ce_max": 0.40, "stk_opt_opp_max": 0.42},
    {"stk_gapup_pe_min": 0.70, "stk_gapup_block_eod_ce_max": 0.42, "stk_opt_opp_max": 0.45},
    {"stk_gapup_pe_min": 0.72, "stk_gapup_block_eod_ce_max": 0.45, "stk_opt_opp_max": 0.48},
]


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _patch_db_path(db_path: Path) -> None:
    db_path = Path(db_path)
    fusion.DB_PATH = db_path
    fusion.futreg.DB_PATH = db_path
    fusion.stk_cepe.DB_PATH = db_path
    fusion.mission.DB_PATH = db_path
    idx_cepe.futreg.DB_PATH = db_path


def _num(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), float(default), dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce").fillna(float(default)).to_numpy(dtype=np.float64)


def _obj(metrics: Dict[str, Any]) -> float:
    selected = float(metrics.get("selected") or 0.0)
    coverage_factor = min(1.0, selected / 20.0) if selected > 0 else 0.0
    quality = (
        0.45 * float(metrics.get("chosen_side_hit_rate_1p5x") or 0.0)
        + 0.20 * float(metrics.get("chosen_side_hit_rate_2p0x") or 0.0)
        + 0.15 * float(metrics.get("chosen_side_accuracy") or 0.0)
        + 0.10 * float(metrics.get("chosen_side_hit_rate_1p3x") or 0.0)
        + 0.10 * (1.0 - float(metrics.get("signal_rate") or 0.0))
    )
    return float(quality * (0.5 + 0.5 * coverage_factor))


def _weighted_pe(df: pd.DataFrame, weights: Dict[str, float]) -> np.ndarray:
    p_opt = _num(df, "proba_option_pe", 0.5)
    p_15 = _num(df, "proba_intraday_pe", 0.5)
    p_eod = _num(df, "proba_eod_pe", 0.5)
    return (
        float(weights["option"]) * p_opt
        + float(weights["intraday_15m"]) * p_15
        + float(weights["eod_prev"]) * p_eod
    )


def _evaluate_candidate(df: pd.DataFrame, pred: np.ndarray, lane: Optional[np.ndarray] = None) -> Dict[str, Any]:
    pred = np.asarray(pred, dtype=object)
    if lane is None:
        lane = np.where(pred == "CE", "CE_BASELINE", np.where(pred == "PE", "PE_BASELINE", "NO_TRADE")).astype(object)
    lane = np.asarray(lane, dtype=object)

    mask = pred != "NONE"
    out: Dict[str, Any] = {
        "events": int(len(df)),
        "selected": int(mask.sum()),
        "signal_rate": roundish(float(mask.mean())) if len(df) else 0.0,
        "no_trade_rate": roundish(float((~mask).mean())) if len(df) else 0.0,
        "lane_counts_all": {str(k): int(v) for k, v in pd.Series(lane).value_counts().to_dict().items()},
    }
    if not mask.any():
        out["chosen_side_accuracy"] = 0.0
        out["chosen_side_hit_rate_1p3x"] = 0.0
        out["chosen_side_hit_rate_1p5x"] = 0.0
        out["chosen_side_hit_rate_2p0x"] = 0.0
        out["chosen_side_median_minutes_to_1p5x"] = None
        out["chosen_side_mae_before_1p5x_median_pct"] = None
        out["selected_side_counts"] = {}
        out["selected_segment_counts"] = {}
        out["per_side"] = {}
        out["per_segment_hit_rate_1p5x"] = {}
        out["objective_score"] = 0.0
        return jsonify(out)

    sel = df.loc[mask].copy().reset_index(drop=True)
    sel_pred = pred[mask]
    sel_lane = lane[mask]
    summary = summarize_predicted_side_trades(sel, sel_pred, tags=TAGS, minutes_tag="1p5x")

    hits_13: List[float] = []
    hits_15: List[float] = []
    hits_20: List[float] = []
    t15: List[float] = []
    mae15: List[float] = []
    for i, row in sel.iterrows():
        pref = "ce" if str(sel_pred[i]).upper() == "CE" else "pe"
        hits_13.append(float(row.get(f"{pref}_hit_1p3x", 0) or 0))
        hits_15.append(float(row.get(f"{pref}_hit_1p5x", 0) or 0))
        hits_20.append(float(row.get(f"{pref}_hit_2p0x", 0) or 0))
        mins = row.get(f"{pref}_minutes_to_1p5x")
        mae = row.get(f"{pref}_mae_before_1p5x_pct")
        if mins is not None and pd.notna(mins):
            t15.append(float(mins))
        if mae is not None and pd.notna(mae):
            mae15.append(float(mae))

    seg_hit: Dict[str, Any] = {}
    if "segment" in sel.columns:
        for seg, sub in sel.assign(_pred=sel_pred).groupby("segment", sort=False):
            vals: List[float] = []
            for _, row in sub.iterrows():
                pref = "ce" if str(row["_pred"]).upper() == "CE" else "pe"
                vals.append(float(row.get(f"{pref}_hit_1p5x", 0) or 0))
            seg_hit[str(seg)] = roundish(float(np.mean(np.asarray(vals, dtype=np.float64)))) if vals else None

    out["chosen_side_accuracy"] = roundish(summary.get("overall_accuracy"))
    out["chosen_side_hit_rate_1p3x"] = roundish(float(np.mean(np.asarray(hits_13, dtype=np.float64))) if hits_13 else 0.0)
    out["chosen_side_hit_rate_1p5x"] = roundish(float(np.mean(np.asarray(hits_15, dtype=np.float64))) if hits_15 else 0.0)
    out["chosen_side_hit_rate_2p0x"] = roundish(float(np.mean(np.asarray(hits_20, dtype=np.float64))) if hits_20 else 0.0)
    out["chosen_side_median_minutes_to_1p5x"] = roundish(float(np.median(np.asarray(t15, dtype=np.float64)))) if t15 else None
    out["chosen_side_mae_before_1p5x_median_pct"] = roundish(float(np.median(np.asarray(mae15, dtype=np.float64)))) if mae15 else None
    out["selected_side_counts"] = {str(k): int(v) for k, v in pd.Series(sel_pred).value_counts().to_dict().items()}
    out["selected_segment_counts"] = {str(k): int(v) for k, v in sel["segment"].value_counts().to_dict().items()} if "segment" in sel.columns else {}
    out["selected_lane_counts"] = {str(k): int(v) for k, v in pd.Series(sel_lane).value_counts().to_dict().items()}
    out["per_side"] = jsonify(summary.get("per_side") or {})
    out["per_segment_hit_rate_1p5x"] = seg_hit
    out["objective_score"] = roundish(_obj(out))
    return jsonify(out)


def _aggregate_fold_results(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    pooled_df = pd.concat([r["df"] for r in rows], ignore_index=True) if rows else pd.DataFrame()
    pooled_pred = np.concatenate([r["pred"] for r in rows]) if rows else np.asarray([], dtype=object)
    pooled_lane = np.concatenate([r["lane"] for r in rows]) if rows else np.asarray([], dtype=object)
    aggregate = _evaluate_candidate(pooled_df, pooled_pred, pooled_lane) if not pooled_df.empty else {}
    aggregate["folds"] = int(len(rows))
    aggregate["fold_mean_objective"] = roundish(
        float(np.mean([float((r["metrics"] or {}).get("objective_score") or 0.0) for r in rows]))
    ) if rows else None
    aggregate["fold_mean_hit_rate_1p5x"] = roundish(
        float(np.mean([float((r["metrics"] or {}).get("chosen_side_hit_rate_1p5x") or 0.0) for r in rows]))
    ) if rows else None
    aggregate["fold_mean_signal_rate"] = roundish(
        float(np.mean([float((r["metrics"] or {}).get("signal_rate") or 0.0) for r in rows]))
    ) if rows else None
    return jsonify(aggregate)


def _delta_metrics(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "chosen_side_accuracy",
        "chosen_side_hit_rate_1p3x",
        "chosen_side_hit_rate_1p5x",
        "chosen_side_hit_rate_2p0x",
        "signal_rate",
        "no_trade_rate",
        "chosen_side_median_minutes_to_1p5x",
        "chosen_side_mae_before_1p5x_median_pct",
        "objective_score",
        "selected",
    )
    out: Dict[str, Any] = {}
    for key in keys:
        av = a.get(key)
        bv = b.get(key)
        if av is None or bv is None:
            out[key] = None
        else:
            out[key] = roundish(float(av) - float(bv))
    return jsonify(out)


def _segment_pred(df: pd.DataFrame, weights: Dict[str, float]) -> np.ndarray:
    p = _weighted_pe(df, weights)
    thr = float(weights["threshold"])
    return np.where(p >= thr, "PE", "CE").astype(object)


def _predict_index_router(df: pd.DataFrame, params: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
    p = _weighted_pe(df, INDEX_RESEARCH_BEST)
    p_opt = _num(df, "proba_option_pe", 0.5)
    p_15 = _num(df, "proba_intraday_pe", 0.5)
    p_eod = _num(df, "proba_eod_pe", 0.5)
    gap = df["gap_regime"].astype(str).to_numpy(dtype=object)
    symbol = df["symbol"].astype(str).to_numpy(dtype=object)
    state_bear = _num(df, "state_bear", 0.0)
    fut_ret_1 = _num(df, "fut_ret_1", 0.0)
    fut_ret_3 = _num(df, "fut_ret_3", 0.0)

    pred = np.full(len(df), "NONE", dtype=object)
    lane = np.full(len(df), "NO_TRADE", dtype=object)

    ce_gapup = (
        (gap == "gap_up")
        & (symbol == "NIFTY")
        & (p <= float(params["idx_ce_gapup_max"]))
        & (p_15 <= float(params["idx_ce_gapup_15_max"]))
        & (p_opt <= float(params["idx_ce_opt_max"]))
    )
    ce_recovery = (
        (gap == "gap_down")
        & (symbol == "NIFTY")
        & (p <= float(params["idx_ce_recovery_max"]))
        & (p_15 <= float(params["idx_ce_recovery_15_max"]))
        & (p_opt <= float(params["idx_ce_opt_max"]))
        & (fut_ret_1 >= float(params["idx_recovery_ret1_min"]))
        & (fut_ret_3 >= float(params["idx_recovery_ret3_min"]))
    )
    ce_mask = ce_gapup | ce_recovery
    pred[ce_mask] = "CE"
    lane[ce_mask] = "INDEX_CE_SPECIALIST"

    gapup_override = (
        (gap == "gap_up")
        & (p >= float(params["idx_gapup_pe_override_min"]))
        & ((state_bear > 0.5) | (p_eod >= max(0.60, float(params["idx_pe_eod_min"]))))
    )
    pe_mask = (
        (pred == "NONE")
        & (p >= float(params["idx_pe_min"]))
        & (p_15 >= float(params["idx_pe_15_min"]))
        & (p_eod >= float(params["idx_pe_eod_min"]))
        & (((gap == "gap_down") | (gap == "flat_gap")) | gapup_override)
    )
    pred[pe_mask] = "PE"
    lane[pe_mask] = "INDEX_PE_CONTINUATION"
    return pred, lane


def _predict_stocks_router(df: pd.DataFrame, params: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
    p = _weighted_pe(df, STOCKS_RESEARCH_BEST)
    p_opt = _num(df, "proba_option_pe", 0.5)
    p_15 = _num(df, "proba_intraday_pe", 0.5)
    p_eod = _num(df, "proba_eod_pe", 0.5)
    gap = df["gap_regime"].astype(str).to_numpy(dtype=object)

    pred = np.full(len(df), "NONE", dtype=object)
    lane = np.full(len(df), "NO_TRADE", dtype=object)

    blocked_gapup = (
        (gap == "gap_up")
        & (p < float(params["stk_gapup_pe_min"]))
        & (p_eod <= float(params["stk_gapup_block_eod_ce_max"]))
        & (p_opt <= float(params["stk_opt_opp_max"]))
    )
    pe_mask = (
        (p >= float(params["stk_pe_min"]))
        & (p_15 >= float(params["stk_pe_15_min"]))
        & (~blocked_gapup)
    )
    pred[pe_mask] = "PE"
    lane[pe_mask] = "STOCKS_PE_HOLD"
    return pred, lane


def _search_index_params(inner_frames: Sequence[pd.DataFrame]) -> Dict[str, float]:
    if not inner_frames:
        return dict(DEFAULT_INDEX_ROUTER)
    best_params: Optional[Dict[str, float]] = None
    best_score = -1.0
    for pe_set in INDEX_PE_SETS:
        for gapup_override in INDEX_GAPUP_OVERRIDE_MINS:
            for ce_gapup in INDEX_CE_GAPUP_SETS:
                for recovery in INDEX_RECOVERY_SETS:
                    params = {
                        "idx_gapup_pe_override_min": gapup_override,
                        **pe_set,
                        **ce_gapup,
                        **recovery,
                    }
                    fold_rows: List[Dict[str, Any]] = []
                    for inner_df in inner_frames:
                        pred, lane = _predict_index_router(inner_df, params)
                        metrics = _evaluate_candidate(inner_df, pred, lane)
                        fold_rows.append({"df": inner_df, "pred": pred, "lane": lane, "metrics": metrics})
                    agg = _aggregate_fold_results(fold_rows)
                    selected = int(agg.get("selected") or 0)
                    if selected < 10:
                        continue
                    score = float(agg.get("objective_score") or 0.0)
                    if score > best_score:
                        best_score = score
                        best_params = dict(params)
    return best_params or dict(DEFAULT_INDEX_ROUTER)


def _search_stock_params(inner_frames: Sequence[pd.DataFrame]) -> Dict[str, float]:
    if not inner_frames:
        return dict(DEFAULT_STOCK_ROUTER)
    best_params: Optional[Dict[str, float]] = None
    best_score = -1.0
    for pe_set in STOCK_PE_SETS:
        for gapup_set in STOCK_GAPUP_SETS:
            params = {**pe_set, **gapup_set}
            fold_rows: List[Dict[str, Any]] = []
            for inner_df in inner_frames:
                pred, lane = _predict_stocks_router(inner_df, params)
                metrics = _evaluate_candidate(inner_df, pred, lane)
                fold_rows.append({"df": inner_df, "pred": pred, "lane": lane, "metrics": metrics})
            agg = _aggregate_fold_results(fold_rows)
            selected = int(agg.get("selected") or 0)
            if selected < 8:
                continue
            score = float(agg.get("objective_score") or 0.0)
            if score > best_score:
                best_score = score
                best_params = dict(params)
    return best_params or dict(DEFAULT_STOCK_ROUTER)


def _prepare_outer_folds(
    frame: pd.DataFrame,
    *,
    option_cols: Sequence[str],
    intraday_cols: Sequence[str],
    eod_cols: Sequence[str],
) -> List[Dict[str, Any]]:
    unique_dates = np.asarray(sorted(pd.Series(frame["date"]).drop_duplicates().tolist()))
    if len(unique_dates) < 8:
        return []
    n_splits = 3 if len(unique_dates) < 16 else 4
    tscv = TimeSeriesSplit(n_splits=n_splits)
    out: List[Dict[str, Any]] = []
    for train_idx, test_idx in tscv.split(unique_dates):
        train_dates = set(unique_dates[train_idx].tolist())
        test_dates = set(unique_dates[test_idx].tolist())
        train_df = frame.loc[frame["date"].isin(train_dates)].copy().reset_index(drop=True)
        test_df = frame.loc[frame["date"].isin(test_dates)].copy().reset_index(drop=True)
        if train_df.empty or test_df.empty:
            continue
        test_df["proba_option_pe"] = fusion._fit_predict_proba(train_df, test_df, option_cols)
        test_df["proba_intraday_pe"] = fusion._fit_predict_proba(train_df, test_df, intraday_cols)
        test_df["proba_eod_pe"] = fusion._fit_predict_proba(train_df, test_df, eod_cols)
        out.append(
            {
                "train_df": train_df,
                "test_df": test_df,
                "train_dates": [str(min(train_dates)), str(max(train_dates))],
                "test_dates": [str(min(test_dates)), str(max(test_dates))],
            }
        )
    return out


def _evaluate_index_baselines(df: pd.DataFrame) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    current = _segment_pred(df, INDEX_CURRENT_LIKE)
    research = _segment_pred(df, INDEX_RESEARCH_BEST)
    return {
        "baseline_current_like": (current, np.where(current == "CE", "INDEX_CE_BASELINE", "INDEX_PE_BASELINE").astype(object)),
        "shadow_index_upgrade_like": (research, np.where(research == "CE", "INDEX_CE_BROAD", "INDEX_PE_BROAD").astype(object)),
        "research_broad_best": (research, np.where(research == "CE", "INDEX_CE_BROAD", "INDEX_PE_BROAD").astype(object)),
    }


def _evaluate_stocks_baselines(df: pd.DataFrame) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    current = _segment_pred(df, STOCKS_CURRENT_LIKE)
    shadow_like = _segment_pred(df, STOCKS_CURRENT_LIKE)
    research = _segment_pred(df, STOCKS_RESEARCH_BEST)
    return {
        "baseline_current_like": (current, np.where(current == "CE", "STOCKS_CE_BASELINE", "STOCKS_PE_BASELINE").astype(object)),
        "shadow_index_upgrade_like": (shadow_like, np.where(shadow_like == "CE", "STOCKS_CE_BASELINE", "STOCKS_PE_BASELINE").astype(object)),
        "research_broad_best": (research, np.where(research == "CE", "STOCKS_CE_BROAD", "STOCKS_PE_BROAD").astype(object)),
    }


def _run_dataset(
    frame: pd.DataFrame,
    *,
    dataset_name: str,
    segment: str,
    option_cols: Sequence[str],
    intraday_cols: Sequence[str],
    eod_cols: Sequence[str],
) -> Dict[str, Any]:
    frame = frame.copy().sort_values(["date", "symbol", "event_ts"]).reset_index(drop=True)
    frame["segment"] = segment
    outer = _prepare_outer_folds(frame, option_cols=option_cols, intraday_cols=intraday_cols, eod_cols=eod_cols)
    if not outer:
        return {"dataset": dataset_name, "error": "Too few dates"}

    candidate_rows: Dict[str, List[Dict[str, Any]]] = {
        "router_specialist": [],
        "baseline_current_like": [],
        "shadow_index_upgrade_like": [],
        "research_broad_best": [],
    }
    fold_params: List[Dict[str, Any]] = []

    for fold in outer:
        train_df = fold["train_df"]
        test_df = fold["test_df"]
        inner = fusion._prepare_folds(train_df, option_cols=option_cols, intraday_cols=intraday_cols, eod_cols=eod_cols)
        if segment == "index":
            params = _search_index_params(inner)
            pred, lane = _predict_index_router(test_df, params)
            baselines = _evaluate_index_baselines(test_df)
        else:
            params = _search_stock_params(inner)
            pred, lane = _predict_stocks_router(test_df, params)
            baselines = _evaluate_stocks_baselines(test_df)
        metrics = _evaluate_candidate(test_df, pred, lane)
        candidate_rows["router_specialist"].append({"df": test_df, "pred": pred, "lane": lane, "metrics": metrics})
        fold_params.append(
            {
                "train_dates": fold["train_dates"],
                "test_dates": fold["test_dates"],
                "router_params": jsonify(params),
                "router_metrics": metrics,
            }
        )
        for name, (base_pred, base_lane) in baselines.items():
            base_metrics = _evaluate_candidate(test_df, base_pred, base_lane)
            candidate_rows[name].append({"df": test_df, "pred": base_pred, "lane": base_lane, "metrics": base_metrics})

    aggregates = {name: _aggregate_fold_results(rows) for name, rows in candidate_rows.items()}
    return jsonify(
        {
            "dataset": dataset_name,
            "coverage": {
                "events": int(len(frame)),
                "date_min": str(frame["date"].min()) if not frame.empty else None,
                "date_max": str(frame["date"].max()) if not frame.empty else None,
                "symbols": int(frame["symbol"].nunique()) if not frame.empty else 0,
                "label_counts": {str(k): int(v) for k, v in frame["label"].value_counts().to_dict().items()},
                "gap_regimes": {str(k): int(v) for k, v in frame["gap_regime"].value_counts().to_dict().items()},
            },
            "fold_tuning": fold_params,
            "candidates": aggregates,
            "router_vs_current": _delta_metrics(aggregates["router_specialist"], aggregates["baseline_current_like"]),
            "router_vs_shadow_like": _delta_metrics(
                aggregates["router_specialist"], aggregates["shadow_index_upgrade_like"]
            ),
            "router_vs_research_broad": _delta_metrics(
                aggregates["router_specialist"], aggregates["research_broad_best"]
            ),
        }
    )


def _render_dataset(dataset: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    lines.append(f"## {dataset.get('dataset')}")
    if dataset.get("error"):
        lines.append(f"- Error: `{dataset.get('error')}`")
        lines.append("")
        return lines
    lines.append(f"- Coverage: `{dataset.get('coverage')}`")
    for name in ("router_specialist", "baseline_current_like", "shadow_index_upgrade_like", "research_broad_best"):
        row = (dataset.get("candidates") or {}).get(name) or {}
        lines.append(
            f"- {name}: selected=`{row.get('selected')}` signal=`{row.get('signal_rate')}` "
            f"no_trade=`{row.get('no_trade_rate')}` acc=`{row.get('chosen_side_accuracy')}` "
            f"1.3x=`{row.get('chosen_side_hit_rate_1p3x')}` 1.5x=`{row.get('chosen_side_hit_rate_1p5x')}` "
            f"2.0x=`{row.get('chosen_side_hit_rate_2p0x')}` median_mins_1.5x=`{row.get('chosen_side_median_minutes_to_1p5x')}` "
            f"mae1.5=`{row.get('chosen_side_mae_before_1p5x_median_pct')}` objective=`{row.get('objective_score')}`"
        )
        if name == "router_specialist":
            lines.append(
                f"  lanes=`{row.get('selected_lane_counts')}` sides=`{row.get('selected_side_counts')}` "
                f"segments=`{row.get('selected_segment_counts')}` per_segment_1.5x=`{row.get('per_segment_hit_rate_1p5x')}`"
            )
    lines.append(f"- router_vs_current: `{dataset.get('router_vs_current')}`")
    lines.append(f"- router_vs_shadow_like: `{dataset.get('router_vs_shadow_like')}`")
    lines.append(f"- router_vs_research_broad: `{dataset.get('router_vs_research_broad')}`")
    best = dataset.get("fold_tuning") or []
    if best:
        lines.append(f"- fold_tuning_router_params: `{[x.get('router_params') for x in best]}`")
    lines.append("")
    return lines


def build_report(
    *,
    db_path: Optional[Path] = None,
    profile_name: str = "default_full_eod",
    profile_source: Optional[str] = None,
    index_eod_cols: Optional[Sequence[str]] = None,
    stocks_eod_cols: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if db_path is not None:
        _patch_db_path(Path(db_path))
    index_eod_cols = list(index_eod_cols or fusion.EOD_PREV_FEATURES)
    stocks_eod_cols = list(stocks_eod_cols or fusion.EOD_PREV_FEATURES)
    eod_ctx = fusion._load_prev_eod_context()

    index_events = fusion._enrich_with_eod(fusion.build_index_events_extended(), eod_ctx, gap_col="gap_pct")
    index_all = index_events.copy().reset_index(drop=True)
    index_nifty = index_events.loc[index_events["symbol"] == "NIFTY"].copy().reset_index(drop=True)

    stock_events = fusion._enrich_with_eod(
        fusion.stk_cepe.build_stock_cepe_events(),
        eod_ctx,
        gap_col="ul_gap_from_prev_close_pct",
    )
    stocks_all = stock_events.copy().reset_index(drop=True)
    balanced_symbols = (
        stock_events.groupby(["symbol", "label"]).size().unstack(fill_value=0).reset_index()
        .loc[lambda x: (x.get("CE", 0) >= 3) & (x.get("PE", 0) >= 3), "symbol"]
        .astype(str)
        .tolist()
    )
    stocks_balanced = stock_events.loc[stock_events["symbol"].isin(balanced_symbols)].copy().reset_index(drop=True)

    results = {
        "generated_at": now_iso(),
        "design": {
            "router": "rule-based router with nested walk-forward threshold tuning",
            "profile_name": profile_name,
            "profile_source": profile_source,
            "db_path": str(db_path) if db_path is not None else str(fusion.DB_PATH),
            "index_lane_weights": INDEX_RESEARCH_BEST,
            "stocks_lane_weights": STOCKS_RESEARCH_BEST,
            "index_eod_features": list(index_eod_cols),
            "stocks_eod_features": list(stocks_eod_cols),
            "baselines": {
                "baseline_current_like": {
                    "index": INDEX_CURRENT_LIKE,
                    "stocks": STOCKS_CURRENT_LIKE,
                },
                "shadow_index_upgrade_like": {
                    "index": INDEX_RESEARCH_BEST,
                    "stocks": STOCKS_CURRENT_LIKE,
                },
                "research_broad_best": {
                    "index": INDEX_RESEARCH_BEST,
                    "stocks": STOCKS_RESEARCH_BEST,
                },
            },
        },
        "datasets": {
            "index_all": _run_dataset(
                index_all,
                dataset_name="index_all",
                segment="index",
                option_cols=idx_cepe.OPTION_FEATURES,
                intraday_cols=fusion.INDEX_INTRADAY_FEATURES,
                eod_cols=index_eod_cols,
            ),
            "index_nifty_only": _run_dataset(
                index_nifty,
                dataset_name="index_nifty_only",
                segment="index",
                option_cols=idx_cepe.OPTION_FEATURES,
                intraday_cols=fusion.INDEX_INTRADAY_FEATURES,
                eod_cols=index_eod_cols,
            ),
            "stocks_all": _run_dataset(
                stocks_all,
                dataset_name="stocks_all",
                segment="stocks",
                option_cols=fusion.stk_cepe.OPTION_FEATURES,
                intraday_cols=fusion.STOCK_INTRADAY_FEATURES,
                eod_cols=stocks_eod_cols,
            ),
            "stocks_balanced_ge3": _run_dataset(
                stocks_balanced,
                dataset_name="stocks_balanced_ge3",
                segment="stocks",
                option_cols=fusion.stk_cepe.OPTION_FEATURES,
                intraday_cols=fusion.STOCK_INTRADAY_FEATURES,
                eod_cols=stocks_eod_cols,
            ),
        },
    }

    conclusions: List[str] = []
    idx_nifty = (results["datasets"] or {}).get("index_nifty_only") or {}
    if idx_nifty.get("router_vs_shadow_like"):
        delta = idx_nifty["router_vs_shadow_like"]
        conclusions.append(
            "index_nifty_only router delta vs shadow-like: "
            f"1.5x={delta.get('chosen_side_hit_rate_1p5x')} signal={delta.get('signal_rate')} "
            f"no_trade={delta.get('no_trade_rate')} objective={delta.get('objective_score')}"
        )
    stk_bal = (results["datasets"] or {}).get("stocks_balanced_ge3") or {}
    if stk_bal.get("router_vs_research_broad"):
        delta = stk_bal["router_vs_research_broad"]
        conclusions.append(
            "stocks_balanced_ge3 router delta vs research-broad: "
            f"1.5x={delta.get('chosen_side_hit_rate_1p5x')} signal={delta.get('signal_rate')} "
            f"no_trade={delta.get('no_trade_rate')} objective={delta.get('objective_score')}"
        )
    results["conclusions"] = conclusions
    return jsonify(results)


def render_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Router Specialist Rollback Compare")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append("- Purpose: implement the router/specialist blueprint as a research-only prototype and rollback-compare it against broad old/current-like alternatives.")
    lines.append(f"- Design: `{report.get('design')}`")
    lines.append("")
    for key in ("index_all", "index_nifty_only", "stocks_all", "stocks_balanced_ge3"):
        lines.extend(_render_dataset((report.get("datasets") or {}).get(key) or {}))
    lines.append("## Conclusions")
    for row in report.get("conclusions") or []:
        lines.append(f"- {row}")
    lines.append("")
    return "\n".join(lines)


def _load_profile(path: Path) -> Dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    index_eod = list(raw.get("index_eod_features") or fusion.EOD_PREV_FEATURES)
    stocks_eod = list(raw.get("stocks_eod_features") or fusion.EOD_PREV_FEATURES)
    return {
        "profile_name": str(raw.get("profile_name") or path.stem),
        "profile_source": str(path),
        "index_eod_features": index_eod,
        "stocks_eod_features": stocks_eod,
        "raw": raw,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-path", type=str, default="", help="Override DuckDB path for lock-safe research runs.")
    ap.add_argument("--profile-json", type=str, default="", help="Optional research profile JSON.")
    ap.add_argument(
        "--index-eod-profile",
        type=str,
        default="full",
        choices=("full", "core4"),
        help="Convenience override for index EOD feature block.",
    )
    args = ap.parse_args()

    profile_name = "default_full_eod"
    profile_source: Optional[str] = None
    index_eod_cols: Sequence[str] = list(fusion.EOD_PREV_FEATURES)
    stocks_eod_cols: Sequence[str] = list(fusion.EOD_PREV_FEATURES)

    if args.profile_json:
        profile = _load_profile(Path(args.profile_json))
        profile_name = str(profile["profile_name"])
        profile_source = str(profile["profile_source"])
        index_eod_cols = list(profile["index_eod_features"])
        stocks_eod_cols = list(profile["stocks_eod_features"])
    elif args.index_eod_profile == "core4":
        profile_name = "index_core_eod_4"
        index_eod_cols = list(CORE_EOD_4)

    report = build_report(
        db_path=Path(args.db_path) if args.db_path else None,
        profile_name=profile_name,
        profile_source=profile_source,
        index_eod_cols=index_eod_cols,
        stocks_eod_cols=stocks_eod_cols,
    )
    md = render_markdown(report)
    ts = now_ts()
    out_json = LOGS_DIR / f"router_specialist_rollback_compare_{ts}.json"
    out_md = LOGS_DIR / f"router_specialist_rollback_compare_{ts}.md"
    latest_json = LOGS_DIR / "router_specialist_rollback_compare_latest.json"
    latest_md = LOGS_DIR / "router_specialist_rollback_compare_latest.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(md, encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")
    print(str(out_json))
    print(str(out_md))


if __name__ == "__main__":
    main()
