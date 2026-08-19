#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

import sandbox_cepe_formula_fibo_volume_research as formula


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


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
        val = float(obj)
        if not np.isfinite(val):
            return None
        return round(val, 6)
    if isinstance(obj, (datetime, pd.Timestamp)):
        return obj.isoformat()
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


PARAM_GRID = {
    "regularized_small": {
        "n_estimators": 160,
        "learning_rate": 0.05,
        "max_depth": 2,
        "min_child_weight": 8,
        "subsample": 0.82,
        "colsample_bytree": 0.72,
        "reg_alpha": 0.2,
        "reg_lambda": 4.0,
    },
    "balanced_mid": {
        "n_estimators": 220,
        "learning_rate": 0.05,
        "max_depth": 3,
        "min_child_weight": 6,
        "subsample": 0.88,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 3.0,
    },
    "stronger_mid": {
        "n_estimators": 260,
        "learning_rate": 0.04,
        "max_depth": 4,
        "min_child_weight": 4,
        "subsample": 0.9,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.1,
        "reg_lambda": 2.0,
    },
}


def _xgb_binary(params: Mapping[str, Any]) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="binary:logistic",
        random_state=42,
        eval_metric="logloss",
        tree_method="hist",
        **params,
    )


def _date_splits(df: pd.DataFrame, desired_splits: int = 3) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    dates = sorted(pd.Series(df["date"]).drop_duplicates().tolist())
    if len(dates) < 4:
        return []
    n_splits = min(desired_splits, len(dates) - 1)
    split_points = np.array_split(np.arange(len(dates)), n_splits + 1)
    out: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
    for i in range(1, len(split_points)):
        train_dates = [dates[j] for chunk in split_points[:i] for j in chunk.tolist()]
        test_dates = [dates[j] for j in split_points[i].tolist()]
        train_df = df.loc[df["date"].isin(train_dates)].copy().reset_index(drop=True)
        test_df = df.loc[df["date"].isin(test_dates)].copy().reset_index(drop=True)
        if not train_df.empty and not test_df.empty:
            out.append((train_df, test_df))
    return out


def _split_train_val_dates(train_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dates = sorted(pd.Series(train_df["date"]).drop_duplicates().tolist())
    if len(dates) < 6:
        return train_df.copy(), train_df.copy()
    val_n = max(2, int(np.ceil(len(dates) * 0.25)))
    val_dates = set(dates[-val_n:])
    fit_dates = set(dates[:-val_n])
    fit_df = train_df.loc[train_df["date"].isin(fit_dates)].copy().reset_index(drop=True)
    val_df = train_df.loc[train_df["date"].isin(val_dates)].copy().reset_index(drop=True)
    if fit_df.empty or val_df.empty:
        return train_df.copy(), train_df.copy()
    return fit_df, val_df


def _feature_rank(
    fit_df: pd.DataFrame,
    pool: Sequence[str],
) -> List[str]:
    scores: Dict[str, float] = defaultdict(float)
    x = fit_df[list(pool)].to_numpy(dtype=np.float32)
    for target_col in ("ce_hit_1p5x", "pe_hit_1p5x"):
        y = fit_df[target_col].to_numpy(dtype=np.int64)
        if len(set(y.tolist())) <= 1:
            continue
        neg = int(np.sum(y == 0))
        pos = int(np.sum(y == 1))
        model = _xgb_binary(PARAM_GRID["balanced_mid"])
        if pos > 0 and neg > 0:
            model.set_params(scale_pos_weight=float(neg / max(1, pos)))
        model.fit(x, y)
        for feat, imp in zip(pool, model.feature_importances_.tolist()):
            scores[str(feat)] += float(imp)
    if not scores:
        return list(pool)
    ranked = sorted(scores.items(), key=lambda x: float(x[1]), reverse=True)
    return [feat for feat, _ in ranked]


def _fit_proba(
    train_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    params: Mapping[str, Any],
) -> np.ndarray:
    y_train = train_df[target_col].to_numpy(dtype=np.int64)
    if len(feature_cols) == 0:
        return np.full(len(pred_df), 0.5, dtype=np.float32)
    if len(set(y_train.tolist())) <= 1:
        return np.full(len(pred_df), float(y_train[0]) if len(y_train) else 0.0, dtype=np.float32)
    x_train = train_df[list(feature_cols)].to_numpy(dtype=np.float32)
    x_pred = pred_df[list(feature_cols)].to_numpy(dtype=np.float32)
    neg = int(np.sum(y_train == 0))
    pos = int(np.sum(y_train == 1))
    model = _xgb_binary(params)
    if pos > 0 and neg > 0:
        model.set_params(scale_pos_weight=float(neg / max(1, pos)))
    model.fit(x_train, y_train)
    return model.predict_proba(x_pred)[:, 1].astype(np.float32)


def _router_metrics(test_df: pd.DataFrame, ce_proba: np.ndarray, pe_proba: np.ndarray) -> Dict[str, Any]:
    choose_ce = np.asarray(ce_proba >= pe_proba, dtype=bool)
    pred_id = np.where(choose_ce, 0, 1).astype(np.int64)
    y_true = test_df["label_id"].to_numpy(dtype=np.int64)
    chosen_hit_15 = np.where(choose_ce, test_df["ce_hit_1p5x"], test_df["pe_hit_1p5x"]).astype(float)
    chosen_hit_20 = np.where(choose_ce, test_df["ce_hit_2p0x"], test_df["pe_hit_2p0x"]).astype(float)
    chosen_min = np.where(choose_ce, test_df["ce_minutes_to_1p5x"], test_df["pe_minutes_to_1p5x"]).astype(float)
    chosen_mae = np.where(choose_ce, test_df["ce_mae_before_1p5x_pct"], test_df["pe_mae_before_1p5x_pct"]).astype(float)
    return {
        "events": int(len(test_df)),
        "balanced_accuracy": formula.balanced_accuracy_local(y_true, pred_id),
        "chosen_side_hit_rate_1p5x": float(np.nanmean(chosen_hit_15)) if len(chosen_hit_15) else None,
        "chosen_side_hit_rate_2p0x": float(np.nanmean(chosen_hit_20)) if len(chosen_hit_20) else None,
        "chosen_side_median_minutes_to_1p5x": med_or_none(chosen_min),
        "chosen_side_mae_before_1p5x_median_pct": med_or_none(chosen_mae),
        "ce_pick_rate": float(np.mean(choose_ce)),
        "pe_pick_rate": float(np.mean(~choose_ce)),
    }


def _score_candidate(train_metrics: Mapping[str, Any], val_metrics: Mapping[str, Any]) -> float:
    train_15 = float(train_metrics.get("chosen_side_hit_rate_1p5x") or 0.0)
    val_15 = float(val_metrics.get("chosen_side_hit_rate_1p5x") or 0.0)
    val_20 = float(val_metrics.get("chosen_side_hit_rate_2p0x") or 0.0)
    val_bal = float(val_metrics.get("balanced_accuracy") or 0.0)
    overfit_gap = max(0.0, train_15 - val_15)
    return val_15 + (0.25 * val_20) + (0.10 * val_bal) - (0.20 * overfit_gap)


def _select_nested_candidate(
    train_df: pd.DataFrame,
    family_pools: Mapping[str, Sequence[str]],
    compact_ks: Sequence[int],
) -> Dict[str, Any]:
    fit_df, val_df = _split_train_val_dates(train_df)
    best: Optional[Dict[str, Any]] = None
    for family_name, pool in family_pools.items():
        ranked = _feature_rank(fit_df, pool)
        k_options = [None] if len(ranked) <= 8 else list(compact_ks) + [None]
        for k in k_options:
            feat_cols = ranked if k is None else ranked[: min(int(k), len(ranked))]
            feat_cols = list(dict.fromkeys(feat_cols))
            if len(feat_cols) == 0:
                continue
            for param_name, params in PARAM_GRID.items():
                fit_ce = _fit_proba(fit_df, fit_df, feat_cols, "ce_hit_1p5x", params)
                fit_pe = _fit_proba(fit_df, fit_df, feat_cols, "pe_hit_1p5x", params)
                val_ce = _fit_proba(fit_df, val_df, feat_cols, "ce_hit_1p5x", params)
                val_pe = _fit_proba(fit_df, val_df, feat_cols, "pe_hit_1p5x", params)
                train_metrics = _router_metrics(fit_df, fit_ce, fit_pe)
                val_metrics = _router_metrics(val_df, val_ce, val_pe)
                score = _score_candidate(train_metrics, val_metrics)
                cand = {
                    "family": family_name,
                    "param_name": param_name,
                    "params": dict(params),
                    "k": k,
                    "feature_cols": feat_cols,
                    "train_metrics": train_metrics,
                    "val_metrics": val_metrics,
                    "selection_score": score,
                }
                if best is None or float(cand["selection_score"]) > float(best["selection_score"]):
                    best = cand
    if best is None:
        raise RuntimeError("No nested candidate selected.")
    return best


def _run_candidate_on_test(train_df: pd.DataFrame, test_df: pd.DataFrame, cand: Mapping[str, Any]) -> Dict[str, Any]:
    feat_cols = list(cand["feature_cols"])
    params = dict(cand["params"])
    train_ce = _fit_proba(train_df, train_df, feat_cols, "ce_hit_1p5x", params)
    train_pe = _fit_proba(train_df, train_df, feat_cols, "pe_hit_1p5x", params)
    test_ce = _fit_proba(train_df, test_df, feat_cols, "ce_hit_1p5x", params)
    test_pe = _fit_proba(train_df, test_df, feat_cols, "pe_hit_1p5x", params)
    train_metrics = _router_metrics(train_df, train_ce, train_pe)
    test_metrics = _router_metrics(test_df, test_ce, test_pe)
    return {
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "overfit_gap_1p5x": (train_metrics.get("chosen_side_hit_rate_1p5x") or 0.0) - (test_metrics.get("chosen_side_hit_rate_1p5x") or 0.0),
        "overfit_gap_bal_acc": (train_metrics.get("balanced_accuracy") or 0.0) - (test_metrics.get("balanced_accuracy") or 0.0),
    }


def _summarize_outer(
    outer_results: Sequence[Mapping[str, Any]],
    *,
    label: str,
) -> Dict[str, Any]:
    selected_counter = Counter()
    family_counter = Counter()
    param_counter = Counter()
    test_rows = []
    overfit_15 = []
    overfit_bal = []
    for row in outer_results:
        sel = row["selected"]
        family_counter[str(sel["family"])] += 1
        param_counter[str(sel["param_name"])] += 1
        for feat in sel["feature_cols"]:
            selected_counter[str(feat)] += 1
        test = row["eval"]["test_metrics"]
        test_rows.append(test)
        overfit_15.append(float(row["eval"]["overfit_gap_1p5x"]))
        overfit_bal.append(float(row["eval"]["overfit_gap_bal_acc"]))
    top_features = [{"feature": feat, "count": int(cnt)} for feat, cnt in selected_counter.most_common(12)]
    return jsonify(
        {
            "label": label,
            "folds": int(len(outer_results)),
            "test_balanced_accuracy_mean": safe_mean(t["balanced_accuracy"] for t in test_rows),
            "test_hit_rate_1p5x_mean": safe_mean(t["chosen_side_hit_rate_1p5x"] for t in test_rows),
            "test_hit_rate_2p0x_mean": safe_mean(t["chosen_side_hit_rate_2p0x"] for t in test_rows),
            "test_minutes_to_1p5x_median": med_or_none(t["chosen_side_median_minutes_to_1p5x"] for t in test_rows),
            "test_mae_before_1p5x_median_pct": med_or_none(t["chosen_side_mae_before_1p5x_median_pct"] for t in test_rows),
            "mean_overfit_gap_1p5x": safe_mean(overfit_15),
            "mean_overfit_gap_bal_acc": safe_mean(overfit_bal),
            "selected_family_counts": dict(family_counter),
            "selected_param_counts": dict(param_counter),
            "top_selected_features": top_features,
        }
    )


def _dataset_setup() -> Dict[str, Any]:
    index_router = formula._index_router_dataset()
    stock_router = formula._stock_router_dataset()
    index_router, _index_formula = formula._add_formula_features(index_router)
    stock_router, _stock_formula = formula._add_formula_features(stock_router)

    stock_symbol_dummies = list(stock_router.attrs.get("symbol_dummy_cols", []))
    index_base = list(formula.cepe_fut.OPTION_FEATURES)
    stock_base = stock_symbol_dummies + list(formula.stocks_cepe.OPTION_FEATURES) + list(formula.stocks_cepe.UNDERLYING_FEATURES)
    stock_base_no_symbol = list(formula.stocks_cepe.OPTION_FEATURES) + list(formula.stocks_cepe.UNDERLYING_FEATURES)

    index_formula_top = [
        "premium_balance",
        "ce_pe_px_ratio",
        "premium_log_ratio",
        "ce_mny_pct",
        "pe_mny_pct",
        "parity_residual_pct",
        "ce_pe_vol_ratio",
        "ce_pe_oi_ratio",
        "selected_total_oi_log",
        "selected_total_vol_log",
        "ce_pe_vol_ratio",
        "ce_range_3m_pct",
    ]
    index_regime_top = [
        "fut_day_ret_pct",
        "fut_day_range_pct",
        "fut_ret_1",
        "fut_ret_3",
        "dist_close_ema50_pct",
        "dist_close_sma50_pct",
        "ema50_vs_ema200_pct",
        "regime_score",
        "state_bull",
        "state_bear",
        "state_neutral",
        "range_pos",
    ]
    index_composites = [
        "cepe_energy_proxy",
        "cepe_balance_x_flow",
        "cepe_quality_proxy",
        "tiny_range_high_vol_proxy",
        "mny_symmetry_abs",
        "flow_pressure_diff",
    ]

    stock_formula_top = [
        "ce_pe_px_ratio",
        "premium_balance",
        "premium_log_ratio",
        "parity_residual_pct",
        "ce_pe_oi_ratio",
        "selected_pcr_oi",
        "selected_oi_imbalance",
        "selected_total_oi_log",
        "selected_total_vol_log",
    ]
    stock_context_top = [
        "macd_signal",
        "macd_hist",
        "sma13_vs_sma21_pct",
        "ema13_vs_ema21_pct",
        "ul_day_ret_pct",
        "ul_gap_from_prev_close_pct",
        "ul_rv_5",
        "ul_rv_10",
        "minutes_from_open",
    ]
    stock_composites = [
        "cepe_energy_proxy",
        "cepe_balance_x_flow",
        "cepe_quality_proxy",
        "tiny_range_high_vol_proxy",
        "mny_symmetry_abs",
        "flow_pressure_diff",
    ]

    # Composite features inspired by old high-RV / tiny-range / price-connection findings.
    for df in (index_router, stock_router):
        df["cepe_energy_proxy"] = (
            pd.to_numeric(df["ce_ret_1m"], errors="coerce").abs()
            + pd.to_numeric(df["pe_ret_1m"], errors="coerce").abs()
            + pd.to_numeric(df["ce_range_3m_pct"], errors="coerce").fillna(0.0)
            + pd.to_numeric(df["pe_range_3m_pct"], errors="coerce").fillna(0.0)
        )
        df["cepe_balance_x_flow"] = pd.to_numeric(df["premium_balance"], errors="coerce") * pd.to_numeric(df["flow_pressure_diff"], errors="coerce")
        df["cepe_quality_proxy"] = (
            pd.to_numeric(df["premium_abs_gap_pct"], errors="coerce").fillna(0.0)
            + pd.to_numeric(df["vol_ratio_spread_log"], errors="coerce").abs().fillna(0.0)
            + pd.to_numeric(df["oi_chg_spread"], errors="coerce").abs().fillna(0.0)
        )
        min_range = np.minimum(
            pd.to_numeric(df["ce_range_3m_pct"], errors="coerce").fillna(np.nan),
            pd.to_numeric(df["pe_range_3m_pct"], errors="coerce").fillna(np.nan),
        )
        max_vol = np.maximum(
            pd.to_numeric(df["ce_vol_ratio_5"], errors="coerce").fillna(np.nan),
            pd.to_numeric(df["pe_vol_ratio_5"], errors="coerce").fillna(np.nan),
        )
        df["tiny_range_high_vol_proxy"] = max_vol / (min_range.abs() + 1e-3)
        df["mny_symmetry_abs"] = (
            pd.to_numeric(df["ce_mny_pct"], errors="coerce").abs()
            + pd.to_numeric(df["pe_mny_pct"], errors="coerce").abs()
        )

    index_pool = list(dict.fromkeys(index_base + index_formula_top + index_regime_top + index_composites))
    stock_pool = list(dict.fromkeys(stock_base + stock_formula_top + stock_context_top + stock_composites))

    index_clean = formula._clean_complete(index_router, index_pool)
    stock_clean = formula._clean_complete(stock_router, stock_pool)
    label_pivot = (
        stock_clean.groupby(["symbol", "label"]).size().unstack(fill_value=0).reindex(columns=["CE", "PE"], fill_value=0)
    )
    balanced_symbols = [str(sym) for sym, row in label_pivot.iterrows() if int(row["CE"]) >= 3 and int(row["PE"]) >= 3]
    stock_bal = stock_clean.loc[stock_clean["symbol"].isin(balanced_symbols)].copy().reset_index(drop=True)

    return {
        "index": {
            "df": index_clean,
            "baseline_features": index_base,
            "families": {
                "base": index_base,
                "base_formula": list(dict.fromkeys(index_base + index_formula_top)),
                "base_regime": list(dict.fromkeys(index_base + index_regime_top)),
                "base_formula_regime": list(dict.fromkeys(index_base + index_formula_top + index_regime_top)),
                "base_formula_compact": list(dict.fromkeys(index_base + index_formula_top + index_composites)),
                "full_pool": index_pool,
            },
        },
        "stocks": {
            "df": stock_bal,
            "baseline_features": stock_base,
            "families": {
                "base": stock_base,
                "base_no_symbol": stock_base_no_symbol,
                "base_formula": list(dict.fromkeys(stock_base + stock_formula_top)),
                "base_formula_no_symbol": list(dict.fromkeys(stock_base_no_symbol + stock_formula_top)),
                "base_context": list(dict.fromkeys(stock_base + stock_context_top)),
                "base_context_no_symbol": list(dict.fromkeys(stock_base_no_symbol + stock_context_top)),
                "base_formula_compact": list(dict.fromkeys(stock_base + stock_formula_top + stock_composites)),
                "base_formula_compact_no_symbol": list(dict.fromkeys(stock_base_no_symbol + stock_formula_top + stock_composites)),
                "full_pool": stock_pool,
            },
        },
    }


def build_report(summary: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Research Synthesis Best Model Train")
    lines.append("")
    lines.append(f"- Generated: `{summary['generated_at']}`")
    lines.append("- Protocol:")
    lines.append("  - strict time-based outer folds")
    lines.append("  - train-only nested feature ranking")
    lines.append("  - train/validation candidate selection")
    lines.append("  - no leakage from future dates into feature selection")
    lines.append("")
    for seg_name, block in summary["segments"].items():
        lines.append(f"## {seg_name}")
        lines.append(f"- Coverage: rows={block['coverage']['rows']} dates={block['coverage']['dates']} labels={block['coverage']['label_counts']}")
        lines.append(f"- Baseline test `1.5x={block['baseline_summary']['test_hit_rate_1p5x_mean']}` `2.0x={block['baseline_summary']['test_hit_rate_2p0x_mean']}` `bal_acc={block['baseline_summary']['test_balanced_accuracy_mean']}`")
        lines.append(f"- Best synthesis `1.5x={block['best_summary']['test_hit_rate_1p5x_mean']}` `2.0x={block['best_summary']['test_hit_rate_2p0x_mean']}` `bal_acc={block['best_summary']['test_balanced_accuracy_mean']}`")
        lines.append(f"- Mean overfit gap `1.5x={block['best_summary']['mean_overfit_gap_1p5x']}` `bal_acc={block['best_summary']['mean_overfit_gap_bal_acc']}`")
        lines.append(f"- Selected families: {block['best_summary']['selected_family_counts']}")
        lines.append(f"- Selected params: {block['best_summary']['selected_param_counts']}")
        top_feats = ", ".join([f"{r['feature']} ({r['count']})" for r in block['best_summary']['top_selected_features'][:10]])
        lines.append(f"- Top selected features: {top_feats}")
        lines.append("")
    lines.append("## Verdict")
    for item in summary["verdict"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    generated_at = now_iso()
    ts = now_ts()
    ds = _dataset_setup()

    segments_summary: Dict[str, Any] = {}
    verdict: List[str] = []

    for seg_name, seg in ds.items():
        df = seg["df"]
        outer = _date_splits(df)
        if len(outer) < 2:
            raise RuntimeError(f"{seg_name}: insufficient outer folds for honest evaluation.")

        baseline_results = []
        best_results = []
        for fold_idx, (train_df, test_df) in enumerate(outer, start=1):
            baseline_cand = {
                "family": "base",
                "param_name": "balanced_mid",
                "params": dict(PARAM_GRID["balanced_mid"]),
                "feature_cols": list(seg["baseline_features"]),
            }
            baseline_eval = _run_candidate_on_test(train_df, test_df, baseline_cand)
            baseline_results.append(
                {
                    "fold": fold_idx,
                    "selected": baseline_cand,
                    "eval": baseline_eval,
                    "test_range": [str(test_df["date"].min()), str(test_df["date"].max())],
                }
            )

            best_cand = _select_nested_candidate(train_df, seg["families"], compact_ks=[8, 12, 18])
            best_eval = _run_candidate_on_test(train_df, test_df, best_cand)
            best_results.append(
                {
                    "fold": fold_idx,
                    "selected": best_cand,
                    "eval": best_eval,
                    "test_range": [str(test_df["date"].min()), str(test_df["date"].max())],
                }
            )

        baseline_summary = _summarize_outer(baseline_results, label=f"{seg_name}_baseline")
        best_summary = _summarize_outer(best_results, label=f"{seg_name}_best")

        segments_summary[seg_name] = {
            "coverage": {
                "rows": int(len(df)),
                "dates": int(df["date"].nunique()),
                "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().to_dict().items()},
            },
            "baseline_summary": baseline_summary,
            "best_summary": best_summary,
            "baseline_folds": jsonify(baseline_results),
            "best_folds": jsonify(best_results),
        }

        verdict.append(
            f"{seg_name}: synthesis best `1.5x` delta = {round((best_summary.get('test_hit_rate_1p5x_mean') or 0.0) - (baseline_summary.get('test_hit_rate_1p5x_mean') or 0.0), 6)} and bal_acc delta = {round((best_summary.get('test_balanced_accuracy_mean') or 0.0) - (baseline_summary.get('test_balanced_accuracy_mean') or 0.0), 6)}."
        )
        if (best_summary.get("mean_overfit_gap_1p5x") or 0.0) > 0.15:
            verdict.append(f"{seg_name}: overfit warning because mean test-vs-train 1.5x gap exceeded 0.15.")
        if (best_summary.get("test_balanced_accuracy_mean") or 0.0) < 0.55:
            verdict.append(f"{seg_name}: underfit warning because mean test balanced accuracy stayed below 0.55.")

    summary = {
        "generated_at": generated_at,
        "segments": jsonify(segments_summary),
        "verdict": verdict,
    }

    md_text = build_report(summary)
    json_path = LOGS_DIR / f"research_synthesis_best_model_train_{ts}.json"
    md_path = LOGS_DIR / f"research_synthesis_best_model_train_{ts}.md"
    latest_json = LOGS_DIR / "research_synthesis_best_model_train_latest.json"
    latest_md = LOGS_DIR / "research_synthesis_best_model_train_latest.md"

    json_path.write_text(json.dumps(jsonify(summary), indent=2), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    latest_json.write_text(json.dumps(jsonify(summary), indent=2), encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
