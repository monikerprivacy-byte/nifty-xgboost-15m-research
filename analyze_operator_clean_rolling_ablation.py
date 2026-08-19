#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from analyze_operator_clean_replay_compare import (
    _build_atm_series,
    _build_required_buckets,
    _slice_metrics,
)
from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.feature_contract import FEATURE_COLUMNS, build_feature_frame
from operator_clean.mtf_rvol_mechanics import MTF_RVOL_FEATURE_COLUMNS
from operator_clean.target_ladder import TARGET_LADDER, ensure_ladder_outcome_columns, target_label_col, target_mae_col, target_minutes_col
from train_operator_clean_hybrid import _import_ml_deps, _train_side_model

DEFAULT_BASELINE_MODEL_DIR = "models/operator_clean_hybrid_v3_exact_contract_20260420_idx_30d"
SELECTED_MTF_CORE_FEATURE_COLUMNS = [
    "mtf_confirmed_share",
    "mtf_developing_share",
    "same_time_rvol_15m_norm",
    "volume_clock_15m_norm",
    "power_15m_signed",
    "trap_15m_norm",
    "same_time_rvol_1h_norm",
    "volume_clock_1h_norm",
    "power_1h_signed",
    "trap_1h_norm",
    "same_time_rvol_4h_norm",
    "power_4h_signed",
    "trap_4h_norm",
    "net_power_mtf_signed",
    "net_over_trap_mtf_signed",
    "power_alignment_mtf_norm",
    "power_conflict_flag",
    "high_power_high_trap_flag",
]

COMPACT_PATH_COLUMNS = {
    "ce_minutes_to_1p5x",
    "pe_minutes_to_1p5x",
    "ce_minutes_to_2p0x",
    "pe_minutes_to_2p0x",
    "ce_mae_before_1p5x_pct",
    "pe_mae_before_1p5x_pct",
    "ce_mae_before_2p0x_pct",
    "pe_mae_before_2p0x_pct",
    "ce_option_max_next_n",
    "pe_option_max_next_n",
}


@dataclass(frozen=True)
class FoldSpec:
    fold_id: int
    train_dates: tuple[str, ...]
    val_dates: tuple[str, ...]
    test_dates: tuple[str, ...]


def _normalize_dates(values: Iterable[Any]) -> list[str]:
    out = []
    for value in values:
        ts = pd.to_datetime(value, errors="coerce")
        if pd.isna(ts):
            continue
        out.append(str(ts.date()))
    return out


def _load_baseline_feature_columns(model_dir: str | Path | None) -> list[str]:
    if model_dir:
        manifest_path = Path(model_dir).expanduser().resolve() / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            cols = [str(c) for c in (manifest.get("feature_columns") or []) if str(c)]
            if cols:
                return cols
    mtf_set = {str(c) for c in MTF_RVOL_FEATURE_COLUMNS}
    return [str(c) for c in FEATURE_COLUMNS if str(c) not in mtf_set]


def build_variant_feature_sets(model_dir: str | Path | None = None) -> dict[str, list[str]]:
    base = _load_baseline_feature_columns(model_dir)
    present = set(str(c) for c in FEATURE_COLUMNS)
    mtf_core = [c for c in SELECTED_MTF_CORE_FEATURE_COLUMNS if c in present and c not in set(base)]
    full = [str(c) for c in FEATURE_COLUMNS]
    return {
        "base_62": list(base),
        "base_62_plus_mtf_core": [*base, *mtf_core],
        "full_89": full,
    }


def build_rolling_folds(
    frame: pd.DataFrame,
    *,
    train_sessions: int,
    val_sessions: int,
    test_sessions: int,
    step_sessions: int,
    min_test_decisive_rows: int,
) -> list[FoldSpec]:
    dates = sorted(_normalize_dates(frame.get("session_date", pd.Series(dtype=object)).unique()))
    total = int(train_sessions) + int(val_sessions) + int(test_sessions)
    folds: list[FoldSpec] = []
    fold_id = 1
    for start in range(0, max(0, len(dates) - total + 1), max(1, int(step_sessions))):
        block = dates[start : start + total]
        if len(block) < total:
            continue
        train_dates = tuple(block[:train_sessions])
        val_dates = tuple(block[train_sessions : train_sessions + val_sessions])
        test_dates = tuple(block[train_sessions + val_sessions :])
        test_mask = frame["session_date"].astype(str).isin(test_dates)
        test_rows = frame.loc[test_mask]
        decisive_rows = int((test_rows["y_ce_1p5x"].astype(int) != test_rows["y_pe_1p5x"].astype(int)).sum())
        if decisive_rows < int(min_test_decisive_rows):
            continue
        folds.append(
            FoldSpec(
                fold_id=fold_id,
                train_dates=train_dates,
                val_dates=val_dates,
                test_dates=test_dates,
            )
        )
        fold_id += 1
    return folds


def _subset_by_dates(frame: pd.DataFrame, dates: Sequence[str]) -> pd.DataFrame:
    mask = frame["session_date"].astype(str).isin(list(dates))
    return frame.loc[mask].copy().reset_index(drop=True)


def _fold_split(frame: pd.DataFrame, fold: FoldSpec) -> dict[str, pd.DataFrame]:
    return {
        "train": _subset_by_dates(frame, fold.train_dates),
        "val": _subset_by_dates(frame, fold.val_dates),
        "test": _subset_by_dates(frame, fold.test_dates),
    }


def _label_support(frame: pd.DataFrame) -> dict[str, int]:
    out: dict[str, int] = {}
    frame = ensure_ladder_outcome_columns(frame)
    for tag, _ in TARGET_LADDER:
        for col in (target_label_col("ce", tag), target_label_col("pe", tag)):
            vals = pd.to_numeric(frame.get(col, pd.Series(dtype=float)), errors="coerce").fillna(0)
            out[col] = int(vals.sum())
    for col in ("y_ce_1p5x", "y_pe_1p5x", "y_ce_2p0x", "y_pe_2p0x"):
        vals = pd.to_numeric(frame.get(col, pd.Series(dtype=float)), errors="coerce").fillna(0)
        out[col] = int(vals.sum())
    out["decisive_rows_1p5x"] = int(
        (
            pd.to_numeric(frame.get("y_ce_1p5x", pd.Series(dtype=float)), errors="coerce").fillna(0).astype(int)
            != pd.to_numeric(frame.get("y_pe_1p5x", pd.Series(dtype=float)), errors="coerce").fillna(0).astype(int)
        ).sum()
    )
    return out


def _score_argmax_side(frame: pd.DataFrame) -> np.ndarray:
    ce = pd.to_numeric(frame.get("ce_trade_score_final", 50.0), errors="coerce").fillna(50.0).to_numpy(dtype=float)
    pe = pd.to_numeric(frame.get("pe_trade_score_final", 50.0), errors="coerce").fillna(50.0).to_numpy(dtype=float)
    return np.where(ce >= pe, "CE", "PE")


def _predict_side(
    *,
    feature_columns: list[str],
    test_rows: pd.DataFrame,
    ce_result: dict[str, Any],
    pe_result: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feat = build_feature_frame(test_rows.to_dict("records"))
    for col in feature_columns:
        if col not in feat.columns:
            feat[col] = 0.0
    feat = feat[feature_columns]

    ce_y_train = pd.to_numeric(ce_result.get("_train_labels", pd.Series(dtype=float)), errors="coerce").fillna(0.0)
    pe_y_train = pd.to_numeric(pe_result.get("_train_labels", pd.Series(dtype=float)), errors="coerce").fillna(0.0)
    ce_prior = float(ce_y_train.mean()) if len(ce_y_train) else 0.0
    pe_prior = float(pe_y_train.mean()) if len(pe_y_train) else 0.0

    if ce_result.get("skipped", False):
        ce_prob = np.full(len(feat), ce_prior, dtype=float)
    else:
        ce_prob = ce_result["model"].predict_proba(feat)[:, 1]
    if pe_result.get("skipped", False):
        pe_prob = np.full(len(feat), pe_prior, dtype=float)
    else:
        pe_prob = pe_result["model"].predict_proba(feat)[:, 1]
    side = np.where(ce_prob >= pe_prob, "CE", "PE")
    return side, ce_prob, pe_prob


def _attach_train_labels(result: dict[str, Any], train_rows: pd.DataFrame, target_col: str) -> dict[str, Any]:
    out = dict(result)
    out["_train_labels"] = train_rows.get(target_col, pd.Series(dtype=float)).reset_index(drop=True)
    return out


def _metrics_for_prediction(
    *,
    eval_df: pd.DataFrame,
    pred_side: np.ndarray,
    atm_series: dict[tuple[str, str], pd.DataFrame],
    horizon_bars: int,
) -> dict[str, float | int | None]:
    return _slice_metrics(
        eval_df=eval_df.reset_index(drop=True),
        pred_side=np.asarray(pred_side),
        y_ce_1p5=pd.to_numeric(eval_df["y_ce_1p5x"], errors="coerce").fillna(0).to_numpy(dtype=np.int8),
        y_pe_1p5=pd.to_numeric(eval_df["y_pe_1p5x"], errors="coerce").fillna(0).to_numpy(dtype=np.int8),
        y_ce_2p0=pd.to_numeric(eval_df["y_ce_2p0x"], errors="coerce").fillna(0).to_numpy(dtype=np.int8),
        y_pe_2p0=pd.to_numeric(eval_df["y_pe_2p0x"], errors="coerce").fillna(0).to_numpy(dtype=np.int8),
        atm_series=atm_series,
        horizon_bars=int(horizon_bars),
    )


def _has_compact_path_columns(frame: pd.DataFrame) -> bool:
    return COMPACT_PATH_COLUMNS.issubset(set(frame.columns))


def _median_finite(values: np.ndarray) -> float | None:
    vals = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    return float(np.median(vals)) if len(vals) else None


def _compact_path_metrics(eval_df: pd.DataFrame, pred_side: np.ndarray) -> dict[str, float | int | None]:
    if eval_df.empty:
        return {
            "rows_with_path": 0,
            "median_minutes_to_1p5x_hit": None,
            "median_minutes_to_2p0x_hit": None,
            "median_mae_before_1p5x_hit": None,
            "median_mae_before_2p0x_hit": None,
        }
    side = np.asarray(pred_side)
    ce_mask = side == "CE"
    pe_mask = ~ce_mask

    def _chosen(ce_col: str, pe_col: str) -> np.ndarray:
        ce_vals = pd.to_numeric(eval_df[ce_col], errors="coerce").to_numpy(dtype=float)
        pe_vals = pd.to_numeric(eval_df[pe_col], errors="coerce").to_numpy(dtype=float)
        return np.where(ce_mask, ce_vals, pe_vals)

    chosen_max = _chosen("ce_option_max_next_n", "pe_option_max_next_n")
    rows_with_path = int(np.isfinite(chosen_max).sum())
    out: dict[str, float | int | None] = {
        "rows_with_path": rows_with_path,
        "median_minutes_to_1p5x_hit": _median_finite(_chosen("ce_minutes_to_1p5x", "pe_minutes_to_1p5x")),
        "median_minutes_to_2p0x_hit": _median_finite(_chosen("ce_minutes_to_2p0x", "pe_minutes_to_2p0x")),
        "median_mae_before_1p5x_hit": _median_finite(_chosen("ce_mae_before_1p5x_pct", "pe_mae_before_1p5x_pct")),
        "median_mae_before_2p0x_hit": _median_finite(_chosen("ce_mae_before_2p0x_pct", "pe_mae_before_2p0x_pct")),
    }
    for tag, _ in TARGET_LADDER:
        out[f"median_minutes_to_{tag}_hit"] = _median_finite(_chosen(target_minutes_col("ce", tag), target_minutes_col("pe", tag)))
        out[f"median_mae_before_{tag}_hit"] = _median_finite(_chosen(target_mae_col("ce", tag), target_mae_col("pe", tag)))
    return out


def _compact_slice_metrics(
    *,
    eval_df: pd.DataFrame,
    pred_side: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float | int | None]:
    if mask is None:
        mask = np.ones(len(eval_df), dtype=bool)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return {
            "rows": 0,
            "decisive_rows": 0,
            "actual_ce_rows": 0,
            "actual_pe_rows": 0,
            "balanced_accuracy_side": None,
            "decisive_accuracy": None,
            "wrong_pe_when_actual_ce": None,
            "wrong_ce_when_actual_pe": None,
            "chosen_hit_rate_1p5x": None,
            "chosen_hit_rate_2p0x": None,
            "rows_with_path": 0,
            "median_minutes_to_1p5x_hit": None,
            "median_minutes_to_2p0x_hit": None,
            "median_mae_before_1p5x_hit": None,
            "median_mae_before_2p0x_hit": None,
            "coverage": 0.0,
        }
    from analyze_operator_clean_replay_compare import _chosen_hit_metrics, _side_metrics

    e = ensure_ladder_outcome_columns(eval_df.iloc[idx].reset_index(drop=True))
    s = np.asarray(pred_side)[idx]
    ce15 = pd.to_numeric(e["y_ce_1p5x"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    pe15 = pd.to_numeric(e["y_pe_1p5x"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    ce20 = pd.to_numeric(e["y_ce_2p0x"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    pe20 = pd.to_numeric(e["y_pe_2p0x"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    out: dict[str, float | int | None] = {}
    out.update(_side_metrics(ce15, pe15, s))
    out.update(_chosen_hit_metrics(ce15, pe15, ce20, pe20, s))
    side_ce = s == "CE"
    for tag, _ in TARGET_LADDER:
        ce = pd.to_numeric(e[target_label_col("ce", tag)], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
        pe = pd.to_numeric(e[target_label_col("pe", tag)], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
        chosen = np.where(side_ce, ce, pe)
        out[f"chosen_hit_rate_{tag}"] = float(np.mean(chosen)) if len(chosen) else None
    out.update(_compact_path_metrics(e, s))
    out["coverage"] = float(len(idx) / len(eval_df)) if len(eval_df) else 0.0
    return out


def _metrics_for_prediction_auto(
    *,
    eval_df: pd.DataFrame,
    pred_side: np.ndarray,
    atm_series: dict[tuple[str, str], pd.DataFrame],
    horizon_bars: int,
    metrics_source: str,
) -> dict[str, float | int | None]:
    if metrics_source == "compact":
        return _compact_slice_metrics(eval_df=eval_df.reset_index(drop=True), pred_side=np.asarray(pred_side))
    return _metrics_for_prediction(
        eval_df=eval_df,
        pred_side=pred_side,
        atm_series=atm_series,
        horizon_bars=horizon_bars,
    )


def _delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float | None]:
    keys = [
        "balanced_accuracy_side",
        "decisive_accuracy",
        "wrong_pe_when_actual_ce",
        "wrong_ce_when_actual_pe",
        *[f"chosen_hit_rate_{tag}" for tag, _ in TARGET_LADDER],
        "median_minutes_to_1p5x_hit",
        "median_minutes_to_2p0x_hit",
        "median_mae_before_1p5x_hit",
        "median_mae_before_2p0x_hit",
    ]
    out: dict[str, float | None] = {}
    for key in keys:
        a = baseline.get(key)
        b = candidate.get(key)
        out[key] = None if a is None or b is None else float(b) - float(a)
    return out


def _fit_variant_fold(
    *,
    variant_name: str,
    feature_columns: list[str],
    split_frames: dict[str, pd.DataFrame],
    xgb: Any,
    log_loss: Any,
    roc_auc_score: Any,
    model_params: dict[str, Any],
    early_stopping_rounds: int,
) -> dict[str, Any]:
    ce_result = _train_side_model(
        side="CE",
        target_tag="1p5x",
        split_frames=split_frames,
        feature_columns=feature_columns,
        xgb=xgb,
        log_loss=log_loss,
        roc_auc_score=roc_auc_score,
        model_params=model_params,
        early_stopping_rounds=early_stopping_rounds,
        use_sample_weights=True,
        allow_skip=True,
    )
    pe_result = _train_side_model(
        side="PE",
        target_tag="1p5x",
        split_frames=split_frames,
        feature_columns=feature_columns,
        xgb=xgb,
        log_loss=log_loss,
        roc_auc_score=roc_auc_score,
        model_params=model_params,
        early_stopping_rounds=early_stopping_rounds,
        use_sample_weights=True,
        allow_skip=True,
    )
    ce_result = _attach_train_labels(ce_result, split_frames["train"], "y_ce_1p5x")
    pe_result = _attach_train_labels(pe_result, split_frames["train"], "y_pe_1p5x")
    return {
        "variant": variant_name,
        "feature_columns": list(feature_columns),
        "ce_result": ce_result,
        "pe_result": pe_result,
    }


def _prediction_frame(
    test_rows: pd.DataFrame,
    *,
    fold_id: int,
    variant_name: str,
    pred_side: np.ndarray,
    ce_prob: np.ndarray,
    pe_prob: np.ndarray,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": test_rows["event_id"].astype(str).to_numpy(),
            "fold_id": int(fold_id),
            "variant": str(variant_name),
            "pred_side": np.asarray(pred_side),
            "ce_prob": np.asarray(ce_prob, dtype=float),
            "pe_prob": np.asarray(pe_prob, dtype=float),
        }
    )


def _best_variant_name(aggregate_metrics: dict[str, dict[str, Any]]) -> str | None:
    ranked: list[tuple[float, float, str]] = []
    for name, metrics in aggregate_metrics.items():
        hr15 = float(metrics.get("chosen_hit_rate_1p5x") or 0.0)
        hr20 = float(metrics.get("chosen_hit_rate_2p0x") or 0.0)
        ranked.append((hr15, hr20, name))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    return ranked[0][2]


def main() -> int:
    ap = argparse.ArgumentParser(description="Rolling out-of-time ablation for operator-clean feature variants.")
    ap.add_argument("--compact-replay-parquet", default="artifacts/research/compact_replay/operator_clean_events_latest.parquet")
    ap.add_argument("--db-path", default="data/nifty_options_master.duckdb")
    ap.add_argument("--start-date", default="2026-03-18")
    ap.add_argument("--end-date", default="2026-04-17")
    ap.add_argument("--symbols", default="NIFTY,BANKNIFTY,SENSEX")
    ap.add_argument("--baseline-model-dir", default=DEFAULT_BASELINE_MODEL_DIR)
    ap.add_argument("--horizon-bars", type=int, default=4)
    ap.add_argument(
        "--metrics-source",
        choices=["auto", "compact", "db"],
        default="auto",
        help="Use compact replay path columns or rebuild option path from DuckDB.",
    )
    ap.add_argument("--train-sessions", type=int, default=7)
    ap.add_argument("--val-sessions", type=int, default=2)
    ap.add_argument("--test-sessions", type=int, default=4)
    ap.add_argument("--step-sessions", type=int, default=4)
    ap.add_argument("--min-test-decisive-rows", type=int, default=1)
    ap.add_argument("--learning-rate", type=float, default=0.025)
    ap.add_argument("--n-estimators", type=int, default=1200)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--min-child-weight", type=float, default=12.0)
    ap.add_argument("--gamma", type=float, default=0.35)
    ap.add_argument("--subsample", type=float, default=0.75)
    ap.add_argument("--colsample-bytree", type=float, default=0.70)
    ap.add_argument("--colsample-bylevel", type=float, default=0.90)
    ap.add_argument("--colsample-bynode", type=float, default=0.85)
    ap.add_argument("--reg-alpha", type=float, default=0.60)
    ap.add_argument("--reg-lambda", type=float, default=10.00)
    ap.add_argument("--max-bin", type=int, default=1024)
    ap.add_argument("--max-delta-step", type=float, default=1.0)
    ap.add_argument("--early-stopping-rounds", type=int, default=80)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()

    frame = load_compact_replay_events(
        args.compact_replay_parquet,
        start_date=args.start_date,
        end_date=args.end_date,
        symbols=args.symbols,
        horizon_bars=int(args.horizon_bars),
        ensure_sample_weights_present=True,
    )
    if frame.empty:
        raise RuntimeError("No rows available in compact replay for requested ablation window.")
    frame = ensure_ladder_outcome_columns(frame)

    folds = build_rolling_folds(
        frame,
        train_sessions=int(args.train_sessions),
        val_sessions=int(args.val_sessions),
        test_sessions=int(args.test_sessions),
        step_sessions=int(args.step_sessions),
        min_test_decisive_rows=int(args.min_test_decisive_rows),
    )
    if not folds:
        raise RuntimeError("No valid rolling folds produced for requested settings.")

    variant_sets = build_variant_feature_sets(args.baseline_model_dir)
    xgb, log_loss, roc_auc_score = _import_ml_deps()
    model_params: dict[str, Any] = {
        "n_estimators": int(args.n_estimators),
        "learning_rate": float(args.learning_rate),
        "max_depth": int(args.max_depth),
        "min_child_weight": float(args.min_child_weight),
        "gamma": float(args.gamma),
        "subsample": float(args.subsample),
        "colsample_bytree": float(args.colsample_bytree),
        "colsample_bylevel": float(args.colsample_bylevel),
        "colsample_bynode": float(args.colsample_bynode),
        "reg_alpha": float(args.reg_alpha),
        "reg_lambda": float(args.reg_lambda),
        "max_delta_step": float(args.max_delta_step),
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "max_bin": int(args.max_bin),
        "random_state": 42,
        "n_jobs": int(args.n_jobs),
    }

    used_test_frames: list[pd.DataFrame] = []
    baseline_pred_frames: list[pd.DataFrame] = []
    variant_pred_frames: dict[str, list[pd.DataFrame]] = {name: [] for name in variant_sets}
    fold_reports: list[dict[str, Any]] = []

    for fold in folds:
        split_frames = _fold_split(frame, fold)
        test_rows = split_frames["test"].copy().reset_index(drop=True)
        if test_rows.empty:
            continue
        used_test_frames.append(test_rows.assign(fold_id=int(fold.fold_id)))

        baseline_side = _score_argmax_side(test_rows)
        baseline_pred_frames.append(
            _prediction_frame(
                test_rows,
                fold_id=fold.fold_id,
                variant_name="lane_a_score_argmax",
                pred_side=baseline_side,
                ce_prob=np.full(len(test_rows), np.nan, dtype=float),
                pe_prob=np.full(len(test_rows), np.nan, dtype=float),
            )
        )

        fold_report: dict[str, Any] = {
            "fold_id": int(fold.fold_id),
            "train_dates": list(fold.train_dates),
            "val_dates": list(fold.val_dates),
            "test_dates": list(fold.test_dates),
            "split_rows": {name: int(len(df)) for name, df in split_frames.items()},
            "label_support": {name: _label_support(df) for name, df in split_frames.items()},
            "variants": {},
        }

        for variant_name, feature_columns in variant_sets.items():
            fitted = _fit_variant_fold(
                variant_name=variant_name,
                feature_columns=feature_columns,
                split_frames=split_frames,
                xgb=xgb,
                log_loss=log_loss,
                roc_auc_score=roc_auc_score,
                model_params=model_params,
                early_stopping_rounds=int(args.early_stopping_rounds),
            )
            pred_side, ce_prob, pe_prob = _predict_side(
                feature_columns=feature_columns,
                test_rows=test_rows,
                ce_result=fitted["ce_result"],
                pe_result=fitted["pe_result"],
            )
            variant_pred_frames[variant_name].append(
                _prediction_frame(
                    test_rows,
                    fold_id=fold.fold_id,
                    variant_name=variant_name,
                    pred_side=pred_side,
                    ce_prob=ce_prob,
                    pe_prob=pe_prob,
                )
            )
            fold_report["variants"][variant_name] = {
                "feature_count": int(len(feature_columns)),
                "ce_metrics": fitted["ce_result"].get("metrics"),
                "pe_metrics": fitted["pe_result"].get("metrics"),
                "ce_skipped": bool(fitted["ce_result"].get("skipped", False)),
                "pe_skipped": bool(fitted["pe_result"].get("skipped", False)),
            }
        fold_reports.append(fold_report)

    if not used_test_frames:
        raise RuntimeError("No test rows survived fold construction.")

    union_test = pd.concat(used_test_frames, ignore_index=True)
    union_test = union_test.sort_values(["event_ts", "symbol", "event_id"]).reset_index(drop=True)

    effective_metrics_source = str(args.metrics_source)
    compact_path_available = _has_compact_path_columns(union_test)
    if effective_metrics_source == "auto":
        effective_metrics_source = "compact" if compact_path_available else "db"
    if effective_metrics_source == "compact" and not compact_path_available:
        raise RuntimeError("Compact metrics requested, but compact replay path columns are missing.")

    atm_series: dict[tuple[str, str], pd.DataFrame] = {}
    db_metrics_error: str | None = None
    if effective_metrics_source == "db":
        try:
            required_buckets = _build_required_buckets(union_test, int(args.horizon_bars))
            atm_series = _build_atm_series(
                db_path=Path(str(args.db_path)).expanduser().resolve(),
                start_date=str(args.start_date),
                end_date=str(args.end_date),
                symbols=[s.strip().upper() for s in str(args.symbols).split(",") if s.strip()],
                required_buckets=required_buckets,
            )
        except Exception as exc:
            if not compact_path_available:
                raise
            db_metrics_error = f"{type(exc).__name__}: {exc}"
            effective_metrics_source = "compact"

    baseline_preds = pd.concat(baseline_pred_frames, ignore_index=True)
    baseline_join = union_test.merge(
        baseline_preds[["event_id", "pred_side"]],
        on="event_id",
        how="left",
        validate="one_to_one",
    )
    baseline_metrics = _metrics_for_prediction_auto(
        eval_df=baseline_join,
        pred_side=baseline_join["pred_side"].fillna("CE").to_numpy(),
        atm_series=atm_series,
        horizon_bars=int(args.horizon_bars),
        metrics_source=effective_metrics_source,
    )

    aggregate_metrics: dict[str, dict[str, Any]] = {}
    variant_probability_summary: dict[str, dict[str, float]] = {}
    for variant_name, pred_frames in variant_pred_frames.items():
        preds = pd.concat(pred_frames, ignore_index=True)
        joined = union_test.merge(
            preds[["event_id", "pred_side", "ce_prob", "pe_prob"]],
            on="event_id",
            how="left",
            validate="one_to_one",
        )
        aggregate_metrics[variant_name] = _metrics_for_prediction_auto(
            eval_df=joined,
            pred_side=joined["pred_side"].fillna("CE").to_numpy(),
            atm_series=atm_series,
            horizon_bars=int(args.horizon_bars),
            metrics_source=effective_metrics_source,
        )
        ce_prob = pd.to_numeric(joined["ce_prob"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        pe_prob = pd.to_numeric(joined["pe_prob"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        variant_probability_summary[variant_name] = {
            "ce_prob_mean": float(np.mean(ce_prob)) if len(ce_prob) else 0.0,
            "pe_prob_mean": float(np.mean(pe_prob)) if len(pe_prob) else 0.0,
            "side_prob_mean": float(np.mean(np.maximum(ce_prob, pe_prob))) if len(ce_prob) else 0.0,
            "margin_mean": float(np.mean(np.abs(ce_prob - pe_prob))) if len(ce_prob) else 0.0,
        }

    deltas_vs_baseline = {name: _delta(metrics, baseline_metrics) for name, metrics in aggregate_metrics.items()}
    deltas_vs_base62 = {
        name: _delta(metrics, aggregate_metrics["base_62"])
        for name, metrics in aggregate_metrics.items()
        if name != "base_62"
    }

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {
            "compact_replay_parquet": str(Path(str(args.compact_replay_parquet)).expanduser().resolve()),
            "db_path": str(Path(str(args.db_path)).expanduser().resolve()),
            "start_date": str(args.start_date),
            "end_date": str(args.end_date),
            "symbols": [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()],
            "horizon_bars": int(args.horizon_bars),
            "metrics_source_requested": str(args.metrics_source),
            "metrics_source_effective": str(effective_metrics_source),
            "compact_path_available": bool(compact_path_available),
            "db_metrics_error": db_metrics_error,
            "rolling": {
                "train_sessions": int(args.train_sessions),
                "val_sessions": int(args.val_sessions),
                "test_sessions": int(args.test_sessions),
                "step_sessions": int(args.step_sessions),
                "min_test_decisive_rows": int(args.min_test_decisive_rows),
            },
            "model_params": model_params,
            "fold_count": int(len(fold_reports)),
            "union_test_rows": int(len(union_test)),
            "union_test_decisive_rows": int((union_test["y_ce_1p5x"].astype(int) != union_test["y_pe_1p5x"].astype(int)).sum()),
        },
        "feature_variants": {name: {"feature_count": int(len(cols)), "feature_columns": list(cols)} for name, cols in variant_sets.items()},
        "baseline_lane_a": baseline_metrics,
        "variant_aggregate_metrics": aggregate_metrics,
        "delta_vs_lane_a": deltas_vs_baseline,
        "delta_vs_base_62": deltas_vs_base62,
        "variant_probability_summary": variant_probability_summary,
        "best_variant_by_1p5x": _best_variant_name(aggregate_metrics),
        "folds": fold_reports,
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = Path("logs") / f"operator_clean_rolling_ablation_{ts}.json"
    out_md = Path("logs") / f"operator_clean_rolling_ablation_{ts}.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines: list[str] = []
    lines.append("# Operator-Clean Rolling Ablation")
    lines.append("")
    lines.append(f"- generated_at: `{report['generated_at']}`")
    lines.append(f"- test_union_rows: `{report['scope']['union_test_rows']}`")
    lines.append(f"- test_union_decisive_rows: `{report['scope']['union_test_decisive_rows']}`")
    lines.append(f"- folds: `{report['scope']['fold_count']}`")
    lines.append("")
    lines.append("## Baseline Lane A")
    lines.append(json.dumps(baseline_metrics, indent=2))
    lines.append("")
    lines.append("## Variant Aggregate Metrics")
    lines.append(json.dumps(aggregate_metrics, indent=2))
    lines.append("")
    lines.append("## Delta Vs Lane A")
    lines.append(json.dumps(deltas_vs_baseline, indent=2))
    lines.append("")
    lines.append("## Delta Vs Base 62")
    lines.append(json.dumps(deltas_vs_base62, indent=2))
    lines.append("")
    lines.append("## Fold Detail")
    lines.append(json.dumps(fold_reports, indent=2))
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    latest_json = Path("logs") / "operator_clean_rolling_ablation_latest.json"
    latest_md = Path("logs") / "operator_clean_rolling_ablation_latest.md"
    latest_json.write_text(out_json.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
