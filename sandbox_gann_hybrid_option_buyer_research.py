#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import random
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

import sandbox_cepe_futures_include_exclude_research as cepe_fut
import sandbox_stocks_cepe_underlying_include_exclude_research as stocks_cepe


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
RNG = random.Random(42)
NP_RNG = np.random.default_rng(42)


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


def _balanced_accuracy_local(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    present = sorted(set(np.asarray(y_true, dtype=np.int64).tolist()))
    recalls: List[float] = []
    for cls in present:
        mask = y_true == cls
        if mask.any():
            recalls.append(float((y_pred[mask] == cls).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


def _split_train_val_dates(train_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dates = sorted(pd.Series(train_df["date"]).drop_duplicates().tolist())
    if len(dates) < 6:
        return train_df.copy(), train_df.copy()
    val_n = max(2, int(math.ceil(len(dates) * 0.25)))
    val_dates = set(dates[-val_n:])
    fit_dates = set(dates[:-val_n])
    fit_df = train_df.loc[train_df["date"].isin(fit_dates)].copy().reset_index(drop=True)
    val_df = train_df.loc[train_df["date"].isin(val_dates)].copy().reset_index(drop=True)
    if fit_df.empty or val_df.empty:
        return train_df.copy(), train_df.copy()
    return fit_df, val_df


def _xgb_classifier() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=220,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=4,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=42,
        eval_metric="logloss",
        tree_method="hist",
    )


def _xgb_regressor() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=240,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=4,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=42,
        tree_method="hist",
    )


GENE_SPACE = {
    "hidden1": [8, 12, 16, 24, 32],
    "hidden2": [0, 8, 12, 16],
    "alpha": [1e-5, 1e-4, 1e-3, 1e-2],
    "lr": [1e-4, 3e-4, 1e-3],
    "activation": ["relu", "tanh"],
}


def _random_gene() -> Dict[str, Any]:
    return {k: RNG.choice(v) for k, v in GENE_SPACE.items()}


def _mutate_gene(gene: Mapping[str, Any], prob: float = 0.25) -> Dict[str, Any]:
    out = dict(gene)
    for k, vals in GENE_SPACE.items():
        if RNG.random() < prob:
            out[k] = RNG.choice(vals)
    return out


def _crossover_gene(a: Mapping[str, Any], b: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in GENE_SPACE:
        out[k] = a[k] if RNG.random() < 0.5 else b[k]
    return out


def _hidden_layers(gene: Mapping[str, Any]) -> Tuple[int, ...]:
    h1 = int(gene["hidden1"])
    h2 = int(gene["hidden2"])
    return (h1,) if h2 <= 0 else (h1, h2)


def _fit_gann_classifier(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    gene: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    xtr = scaler.fit_transform(train_x)
    xte = scaler.transform(test_x)
    model = MLPClassifier(
        hidden_layer_sizes=_hidden_layers(gene),
        activation=str(gene["activation"]),
        alpha=float(gene["alpha"]),
        learning_rate_init=float(gene["lr"]),
        max_iter=350,
        random_state=42,
        solver="adam",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(xtr, train_y)
    if len(set(np.asarray(train_y, dtype=np.int64).tolist())) == 1:
        proba = np.full(len(test_x), float(train_y[0]), dtype=np.float32)
    else:
        proba = model.predict_proba(xte)[:, 1].astype(np.float32)
    pred = (proba >= 0.5).astype(np.int64)
    return pred, proba, scaler


def _fit_gann_regressor(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    gene: Mapping[str, Any],
) -> np.ndarray:
    scaler = StandardScaler()
    xtr = scaler.fit_transform(train_x)
    xte = scaler.transform(test_x)
    model = MLPRegressor(
        hidden_layer_sizes=_hidden_layers(gene),
        activation=str(gene["activation"]),
        alpha=float(gene["alpha"]),
        learning_rate_init=float(gene["lr"]),
        max_iter=350,
        random_state=42,
        solver="adam",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(xtr, train_y)
    return model.predict(xte).astype(np.float32)


def _ga_search_classifier(
    fit_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: Sequence[str],
    label_col: str,
    *,
    population: int = 6,
    generations: int = 3,
) -> Tuple[Dict[str, Any], float]:
    x_fit = fit_df[list(feature_cols)].to_numpy(dtype=np.float32)
    y_fit = fit_df[label_col].to_numpy(dtype=np.int64)
    x_val = val_df[list(feature_cols)].to_numpy(dtype=np.float32)
    y_val = val_df[label_col].to_numpy(dtype=np.int64)

    pop = [_random_gene() for _ in range(population)]
    best_gene = pop[0]
    best_score = -1.0

    for _ in range(generations):
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for gene in pop:
            try:
                pred, _proba, _ = _fit_gann_classifier(x_fit, y_fit, x_val, gene)
                score = _balanced_accuracy_local(y_val, pred)
            except Exception:
                score = -1.0
            scored.append((float(score), dict(gene)))
            if score > best_score:
                best_score = float(score)
                best_gene = dict(gene)
        scored.sort(key=lambda x: x[0], reverse=True)
        elites = [dict(scored[0][1]), dict(scored[min(1, len(scored) - 1)][1])]
        next_pop: List[Dict[str, Any]] = elites[:]
        while len(next_pop) < population:
            parent_a = RNG.choice(elites)
            parent_b = RNG.choice(scored[: max(2, len(scored) // 2)])[1]
            child = _mutate_gene(_crossover_gene(parent_a, parent_b))
            next_pop.append(child)
        pop = next_pop
    return best_gene, float(best_score)


def _tune_blend_weight(
    y_true: np.ndarray,
    xgb_proba: np.ndarray,
    gann_proba: np.ndarray,
) -> Tuple[float, float]:
    best_w = 0.5
    best_score = -1.0
    for w in (0.0, 0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85, 1.0):
        proba = (w * xgb_proba) + ((1.0 - w) * gann_proba)
        pred = (proba >= 0.5).astype(np.int64)
        score = _balanced_accuracy_local(y_true, pred)
        if score > best_score:
            best_score = float(score)
            best_w = float(w)
    return best_w, best_score


def _side_trade_metrics_index(df: pd.DataFrame, pred_ids: np.ndarray) -> Dict[str, Any]:
    return cepe_fut._evaluate(df, pred_ids)


def _side_trade_metrics_stocks(df: pd.DataFrame, pred_ids: np.ndarray) -> Dict[str, Any]:
    return stocks_cepe._evaluate(df, pred_ids)


def _top_bucket_hit_rate(scores: np.ndarray, hits: np.ndarray, pct: float = 0.2) -> Optional[float]:
    if len(scores) == 0:
        return None
    k = max(1, int(round(len(scores) * float(pct))))
    idx = np.argsort(-scores)[:k]
    return float(np.mean(hits[idx])) if len(idx) else None


def _evaluate_hit_probabilities(y_true: np.ndarray, proba: np.ndarray) -> Dict[str, Any]:
    out: Dict[str, Any] = {"samples": int(len(y_true))}
    if len(y_true) == 0:
        return out
    if len(set(np.asarray(y_true, dtype=np.int64).tolist())) >= 2:
        out["roc_auc"] = float(roc_auc_score(y_true, proba))
        out["brier"] = float(brier_score_loss(y_true, proba))
    else:
        out["roc_auc"] = None
        out["brier"] = None
    out["top20_hit_rate"] = _top_bucket_hit_rate(np.asarray(proba, dtype=np.float64), np.asarray(y_true, dtype=np.float64), pct=0.2)
    out["top10_hit_rate"] = _top_bucket_hit_rate(np.asarray(proba, dtype=np.float64), np.asarray(y_true, dtype=np.float64), pct=0.1)
    return jsonify(out)


def _build_index_dataset() -> Tuple[pd.DataFrame, List[str]]:
    frame = cepe_fut.build_cepe_only_events()
    feature_cols = list(cepe_fut.OPTION_FEATURES)
    frame = frame.loc[frame["symbol"] == "NIFTY"].copy().reset_index(drop=True)
    frame = frame.loc[frame[feature_cols].notna().all(axis=1)].copy().reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("NIFTY index CE/PE dataset empty after filtering.")
    return frame, feature_cols


def _build_stock_dataset() -> Tuple[pd.DataFrame, List[str]]:
    frame = stocks_cepe.build_stock_cepe_events()
    symbol_dummies = pd.get_dummies(frame["symbol"], prefix="sym", dtype=float)
    frame = pd.concat([frame, symbol_dummies], axis=1)
    control_features = list(symbol_dummies.columns)
    feature_cols = control_features + list(stocks_cepe.OPTION_FEATURES) + list(stocks_cepe.UNDERLYING_FEATURES)
    frame = frame.loc[frame[feature_cols].notna().all(axis=1)].copy().reset_index(drop=True)
    label_pivot = (
        frame.groupby(["symbol", "label"]).size().unstack(fill_value=0).reindex(columns=["CE", "PE"], fill_value=0)
    )
    balanced_symbols = [str(sym) for sym, row in label_pivot.iterrows() if int(row["CE"]) >= 3 and int(row["PE"]) >= 3]
    frame = frame.loc[frame["symbol"].isin(balanced_symbols)].copy().reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("Balanced stock CE/PE dataset empty after filtering.")
    return frame, feature_cols


def _train_xgb_side(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    y_train = train_df["label_id"].to_numpy(dtype=np.int64)
    x_train = train_df[list(feature_cols)].to_numpy(dtype=np.float32)
    x_test = test_df[list(feature_cols)].to_numpy(dtype=np.float32)
    if len(set(y_train.tolist())) <= 1:
        proba = np.full(len(test_df), float(y_train[0]) if len(y_train) else 0.0, dtype=np.float32)
        pred = np.asarray(proba >= 0.5, dtype=np.int64)
        return pred, proba
    neg = int(np.sum(y_train == 0))
    pos = int(np.sum(y_train == 1))
    model = _xgb_classifier()
    if pos > 0 and neg > 0:
        model.set_params(scale_pos_weight=float(neg / max(1, pos)))
    model.fit(x_train, y_train)
    proba = model.predict_proba(x_test)[:, 1].astype(np.float32)
    pred = (proba >= 0.5).astype(np.int64)
    return pred, proba


def _outcome_side_rows(frame: pd.DataFrame, side: str) -> pd.DataFrame:
    side = str(side).lower()
    out = frame.copy().reset_index(drop=True)
    out["hit_1p5x"] = pd.to_numeric(out[f"{side}_hit_1p5x"], errors="coerce")
    out["mae_before_1p5x_pct"] = pd.to_numeric(out[f"{side}_mae_before_1p5x_pct"], errors="coerce")
    out["minutes_to_1p5x"] = pd.to_numeric(out[f"{side}_minutes_to_1p5x"], errors="coerce")
    return out


def _run_outcome_task(
    dataset_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    task_name: str,
    target_col: str,
    mode: str,
    gann_gene: Mapping[str, Any],
) -> Dict[str, Any]:
    unique_dates = np.asarray(sorted(pd.Series(dataset_df["date"]).drop_duplicates().tolist()))
    if len(unique_dates) < 8:
        return {"error": f"Too few unique dates for {task_name}: {len(unique_dates)}"}
    tscv = TimeSeriesSplit(n_splits=3 if len(unique_dates) < 16 else 4)
    fold_rows: Dict[str, List[Dict[str, Any]]] = {"xgb": [], "gann": [], "hybrid": []}
    for train_idx, test_idx in tscv.split(unique_dates):
        train_dates = set(unique_dates[train_idx].tolist())
        test_dates = set(unique_dates[test_idx].tolist())
        train_df = dataset_df.loc[dataset_df["date"].isin(train_dates)].copy().reset_index(drop=True)
        test_df = dataset_df.loc[dataset_df["date"].isin(test_dates)].copy().reset_index(drop=True)
        train_df = train_df.loc[pd.notna(train_df[target_col])].copy().reset_index(drop=True)
        test_df = test_df.loc[pd.notna(test_df[target_col])].copy().reset_index(drop=True)
        if train_df.empty or test_df.empty:
            continue
        x_train = train_df[list(feature_cols)].to_numpy(dtype=np.float32)
        x_test = test_df[list(feature_cols)].to_numpy(dtype=np.float32)
        y_train = train_df[target_col].to_numpy(dtype=np.float32)
        y_test = test_df[target_col].to_numpy(dtype=np.float32)

        if mode == "classification":
            y_train_i = y_train.astype(np.int64)
            y_test_i = y_test.astype(np.int64)
            if len(set(y_train_i.tolist())) <= 1:
                xgb_proba = np.full(len(test_df), float(y_train_i[0]), dtype=np.float32)
            else:
                neg = int(np.sum(y_train_i == 0))
                pos = int(np.sum(y_train_i == 1))
                xgb_model = _xgb_classifier()
                if pos > 0 and neg > 0:
                    xgb_model.set_params(scale_pos_weight=float(neg / max(1, pos)))
                xgb_model.fit(x_train, y_train_i)
                xgb_proba = xgb_model.predict_proba(x_test)[:, 1].astype(np.float32)
            _pred, gann_proba, _ = _fit_gann_classifier(x_train, y_train_i, x_test, gann_gene)
            hybrid_proba = ((xgb_proba + gann_proba) / 2.0).astype(np.float32)
            fold_rows["xgb"].append(_evaluate_hit_probabilities(y_test_i, xgb_proba))
            fold_rows["gann"].append(_evaluate_hit_probabilities(y_test_i, gann_proba))
            fold_rows["hybrid"].append(_evaluate_hit_probabilities(y_test_i, hybrid_proba))
        else:
            xgb_model = _xgb_regressor()
            xgb_model.fit(x_train, y_train)
            xgb_pred = xgb_model.predict(x_test).astype(np.float32)
            gann_pred = _fit_gann_regressor(x_train, y_train, x_test, gann_gene)
            hybrid_pred = ((xgb_pred + gann_pred) / 2.0).astype(np.float32)
            for name, pred in (("xgb", xgb_pred), ("gann", gann_pred), ("hybrid", hybrid_pred)):
                fold_rows[name].append(
                    {
                        "samples": int(len(y_test)),
                        "mae": float(mean_absolute_error(y_test, pred)),
                        "median_abs_error": float(np.median(np.abs(y_test - pred))),
                    }
                )

    out: Dict[str, Any] = {}
    for name, rows in fold_rows.items():
        if not rows:
            out[name] = {"error": f"No valid folds for {task_name}"}
            continue
        df = pd.DataFrame(rows)
        agg: Dict[str, Any] = {"folds": int(len(df))}
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                if "error" in str(col) or col == "samples":
                    agg[f"{col}_median"] = float(df[col].median())
                else:
                    agg[f"{col}_mean"] = float(df[col].mean())
        out[name] = jsonify(agg)
    return out


def _run_dataset(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    dataset_name: str,
    side_eval_fn,
) -> Dict[str, Any]:
    unique_dates = np.asarray(sorted(pd.Series(frame["date"]).drop_duplicates().tolist()))
    if len(unique_dates) < 8:
        return {"dataset": dataset_name, "error": f"Too few unique dates: {len(unique_dates)}"}
    tscv = TimeSeriesSplit(n_splits=3 if len(unique_dates) < 16 else 4)
    side_rows: Dict[str, List[Dict[str, Any]]] = {"xgb": [], "gann": [], "hybrid": []}
    gann_genes: List[Dict[str, Any]] = []
    blend_weights: List[float] = []

    for train_idx, test_idx in tscv.split(unique_dates):
        train_dates = set(unique_dates[train_idx].tolist())
        test_dates = set(unique_dates[test_idx].tolist())
        train_df = frame.loc[frame["date"].isin(train_dates)].copy().reset_index(drop=True)
        test_df = frame.loc[frame["date"].isin(test_dates)].copy().reset_index(drop=True)
        if train_df.empty or test_df.empty:
            continue
        fit_df, val_df = _split_train_val_dates(train_df)
        best_gene, ga_score = _ga_search_classifier(fit_df, val_df, feature_cols, "label_id")
        gann_genes.append({**best_gene, "val_bal_acc": roundish(ga_score, 4)})

        x_val_pred, x_val_proba = _train_xgb_side(fit_df, val_df, feature_cols)
        _g_val_pred, g_val_proba, _ = _fit_gann_classifier(
            fit_df[list(feature_cols)].to_numpy(dtype=np.float32),
            fit_df["label_id"].to_numpy(dtype=np.int64),
            val_df[list(feature_cols)].to_numpy(dtype=np.float32),
            best_gene,
        )
        blend_w, _ = _tune_blend_weight(val_df["label_id"].to_numpy(dtype=np.int64), x_val_proba, g_val_proba)
        blend_weights.append(blend_w)

        xgb_pred, xgb_proba = _train_xgb_side(train_df, test_df, feature_cols)
        gann_pred, gann_proba, _ = _fit_gann_classifier(
            train_df[list(feature_cols)].to_numpy(dtype=np.float32),
            train_df["label_id"].to_numpy(dtype=np.int64),
            test_df[list(feature_cols)].to_numpy(dtype=np.float32),
            best_gene,
        )
        hybrid_proba = ((blend_w * xgb_proba) + ((1.0 - blend_w) * gann_proba)).astype(np.float32)
        hybrid_pred = (hybrid_proba >= 0.5).astype(np.int64)

        side_rows["xgb"].append(side_eval_fn(test_df, xgb_pred))
        side_rows["gann"].append(side_eval_fn(test_df, gann_pred))
        side_rows["hybrid"].append(side_eval_fn(test_df, hybrid_pred))

    side_summary: Dict[str, Any] = {}
    for name, rows in side_rows.items():
        df = pd.DataFrame(rows)
        agg: Dict[str, Any] = {"folds": int(len(df))}
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue
            if "minutes" in str(col) or "mae" in str(col):
                agg[f"{col}_median"] = float(df[col].dropna().median()) if df[col].notna().any() else None
            else:
                agg[f"{col}_mean"] = float(df[col].mean())
        side_summary[name] = jsonify(agg)

    outcome_summary: Dict[str, Any] = {}
    representative_gene = gann_genes[-1] if gann_genes else _random_gene()
    for side in ("ce", "pe"):
        side_df = _outcome_side_rows(frame, side)
        outcome_summary[f"{side}_hit_1p5x"] = _run_outcome_task(
            side_df,
            feature_cols,
            task_name=f"{dataset_name}_{side}_hit_1p5x",
            target_col="hit_1p5x",
            mode="classification",
            gann_gene=representative_gene,
        )
        outcome_summary[f"{side}_mae_before_1p5x_pct"] = _run_outcome_task(
            side_df,
            feature_cols,
            task_name=f"{dataset_name}_{side}_mae_before_1p5x_pct",
            target_col="mae_before_1p5x_pct",
            mode="regression",
            gann_gene=representative_gene,
        )
        hit_rows = side_df.loc[side_df["hit_1p5x"] == 1].copy().reset_index(drop=True)
        if len(hit_rows) >= 20 and hit_rows["date"].nunique() >= 8:
            outcome_summary[f"{side}_minutes_to_1p5x"] = _run_outcome_task(
                hit_rows,
                feature_cols,
                task_name=f"{dataset_name}_{side}_minutes_to_1p5x",
                target_col="minutes_to_1p5x",
                mode="regression",
                gann_gene=representative_gene,
            )
        else:
            outcome_summary[f"{side}_minutes_to_1p5x"] = {
                "error": f"Too few hit rows for minutes task: samples={len(hit_rows)} dates={hit_rows['date'].nunique() if not hit_rows.empty else 0}"
            }

    return jsonify(
        {
            "dataset": dataset_name,
            "coverage": {
                "events": int(len(frame)),
                "date_min": str(frame["date"].min()),
                "date_max": str(frame["date"].max()),
                "unique_dates": int(frame["date"].nunique()),
                "label_counts": {str(k): int(v) for k, v in frame["label"].value_counts().to_dict().items()},
                "events_by_symbol": {str(k): int(v) for k, v in frame["symbol"].value_counts().to_dict().items()},
            },
            "feature_count": int(len(feature_cols)),
            "ga_best_genes": gann_genes,
            "blend_weights": blend_weights,
            "side_compare": side_summary,
            "outcome_compare": outcome_summary,
        }
    )


LITERATURE_CONTEXT = {
    "primary_sources": [
        {
            "label": "M-GNA-XGBOOST",
            "url": "https://www.emerald.com/insight/content/doi/10.1108/S1477-4070(2024)0000013037/full/html",
            "takeaway": "Hybrid LSTM-style sequence module plus XGBoost improved short-term sales forecasting in a traffic-and-sales setting, but the task is structured retail forecasting, not intraday options.",
        },
        {
            "label": "GA-LSTM stock market prediction",
            "url": "https://www.mdpi.com/2227-7390/10/19/3531",
            "takeaway": "The GA layer mainly optimizes architecture/hyperparameters such as time windows and hidden units; it is not a magical target/stop formula.",
        },
        {
            "label": "GA-BP neural network optimization review",
            "url": "https://www.mdpi.com/2076-3417/15/6/2984",
            "takeaway": "GA-style NN optimization can improve nonlinear prediction under noisy conditions, but gains depend heavily on data quality and can be unstable on small nonstationary datasets.",
        },
        {
            "label": "XGBoost original objective",
            "url": "https://arxiv.org/abs/1603.02754",
            "takeaway": "XGBoost already has strong regularized second-order optimization for tabular data, so hybrids need clear evidence to beat a strong baseline.",
        },
    ],
    "formula_map": {
        "gann_core": "GA does not replace the ANN forecast formula; it searches network architecture/hyperparameters/weights for a fitness score such as lower validation error or higher balanced accuracy.",
        "xgboost_core": "Objective = training loss + regularization, optimized with a second-order Taylor approximation over new trees.",
        "hybrid_meaning_here": "The practical local analog is XGBoost baseline + GA-optimized MLP + a blend/stack layer; if that blend does not beat XGBoost on honest walk-forward slices, the hybrid is not useful for this repo.",
    },
}


def build_report(summary: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# GANN Hybrid Option Buyer Research")
    lines.append("")
    lines.append(f"- Generated: `{summary['generated_at']}`")
    lines.append("- Goal: test whether GANN-style hybrids meaningfully improve CE/PE side choice, `1.5x/2.0x` capture, stop-like adverse excursion, and time-to-hit in this repo.")
    lines.append("")
    lines.append("## Literature")
    for src in summary["literature"]["primary_sources"]:
        lines.append(f"- [{src['label']}]({src['url']}): {src['takeaway']}")
    lines.append("")
    lines.append("## Local Results")
    for block in summary["datasets"]:
        lines.append(f"### {block['dataset']}")
        lines.append(f"- Coverage: `{block['coverage']}`")
        side = block["side_compare"]
        for name in ("xgb", "gann", "hybrid"):
            item = side.get(name, {})
            lines.append(
                f"- {name}: bal_acc=`{item.get('balanced_accuracy_mean')}` "
                f"chosen_1.5x=`{item.get('chosen_side_hit_rate_1p5x_mean')}` "
                f"chosen_2.0x=`{item.get('chosen_side_hit_rate_2p0x_mean')}` "
                f"mins_1.5x=`{item.get('chosen_side_median_minutes_to_1p5x_median')}` "
                f"mae_1.5=`{item.get('chosen_side_mae_before_1p5x_median_pct_median')}`"
            )
        lines.append(f"- GA genes: `{block['ga_best_genes']}`")
        lines.append(f"- Blend weights: `{block['blend_weights']}`")
        for task_name, task_out in block["outcome_compare"].items():
            lines.append(f"- {task_name}: `{task_out}`")
        lines.append("")
    lines.append("## Verdict")
    lines.extend([f"- {x}" for x in summary["verdict_lines"]])
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def run() -> Dict[str, Any]:
    index_df, index_features = _build_index_dataset()
    stocks_df, stocks_features = _build_stock_dataset()

    datasets = [
        _run_dataset(index_df, index_features, dataset_name="nifty_option_only", side_eval_fn=_side_trade_metrics_index),
        _run_dataset(stocks_df, stocks_features, dataset_name="balanced_stocks_option_plus_underlying", side_eval_fn=_side_trade_metrics_stocks),
    ]

    idx_side = datasets[0]["side_compare"]
    stk_side = datasets[1]["side_compare"]
    verdict_lines = [
        "GANN is not myth in the narrow sense: a GA-tuned MLP can produce valid nonlinear forecasts and can be blended with XGBoost.",
        "For this repo the real question is not theory but honest walk-forward option-buyer performance.",
        (
            f"On NIFTY CE/PE side choice, compare XGB vs GANN vs hybrid chosen-side 1.5x: "
            f"{idx_side['xgb'].get('chosen_side_hit_rate_1p5x_mean')} vs "
            f"{idx_side['gann'].get('chosen_side_hit_rate_1p5x_mean')} vs "
            f"{idx_side['hybrid'].get('chosen_side_hit_rate_1p5x_mean')}."
        ),
        (
            f"On balanced stocks CE/PE side choice, compare XGB vs GANN vs hybrid chosen-side 1.5x: "
            f"{stk_side['xgb'].get('chosen_side_hit_rate_1p5x_mean')} vs "
            f"{stk_side['gann'].get('chosen_side_hit_rate_1p5x_mean')} vs "
            f"{stk_side['hybrid'].get('chosen_side_hit_rate_1p5x_mean')}."
        ),
        "If GANN or hybrid does not beat XGBoost on side choice and does not meaningfully reduce time/MAE error, then for this repo it is mostly research curiosity, not a promotable edge.",
        "Target/SL/time prediction is technically possible with side-specific models, but usefulness depends on held-out error being tight enough for option buyers.",
    ]

    return jsonify(
        {
            "generated_at": now_iso(),
            "literature": LITERATURE_CONTEXT,
            "datasets": datasets,
            "verdict_lines": verdict_lines,
        }
    )


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    summary = run()
    stamp = now_ts()
    json_path = LOGS_DIR / f"gann_hybrid_option_buyer_research_{stamp}.json"
    md_path = LOGS_DIR / f"gann_hybrid_option_buyer_research_{stamp}.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(build_report(summary), encoding="utf-8")
    latest_json = LOGS_DIR / "gann_hybrid_option_buyer_research_latest.json"
    latest_md = LOGS_DIR / "gann_hybrid_option_buyer_research_latest.md"
    latest_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    latest_md.write_text(build_report(summary), encoding="utf-8")
    print(f"JSON={json_path}")
    print(f"MD={md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
