#!/usr/bin/env python3
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from low_conf_manipulated_move_label_pack import ARTIFACT_DIR, LOG_DIR


ROOT = Path(__file__).resolve().parent
DEFAULT_LABEL_PACK_PATH = ARTIFACT_DIR / "low_conf_manipulated_move_label_pack_latest.csv.gz"
DEFAULT_JSON_PATH = LOG_DIR / "low_conf_manipulated_move_xgb_research_latest.json"
DEFAULT_MD_PATH = LOG_DIR / "low_conf_manipulated_move_xgb_research_latest.md"

TARGET_COLS = {
    "capture_1p5x": "low_conf_buyer_capture_1p5x",
    "capture_2p0x": "low_conf_buyer_capture_2p0x",
    "late_no_trade": "late_for_buyer_no_trade",
}
ALLOWED_BANDS = ("30_38", "38_45")
ALLOWED_SIDE = "CE"
WATCHLIST_QUANTILES = (0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97)

NUMERIC_FEATURES = [
    "effective_confidence_pct",
    "confidence_pct",
    "selection_confidence_pct",
    "signal_age_sec",
    "signal_origin_age_sec",
    "tick_volume_delta",
    "tick_oi_delta",
    "underlying",
    "strike",
    "contract_ltp",
    "dup_rows",
    "contract_spread_pct",
    "contract_depth_support_lots",
    "contract_depth_support_qty",
    "iv",
    "oi",
    "delta",
    "theta",
    "gamma",
    "vega",
    "days_to_expiry",
    "minute_of_day",
    "weekday",
    "signal_age_min",
    "signal_origin_age_min",
    "signed_moneyness_pct",
    "abs_moneyness_pct",
    "log_contract_ltp",
]
BOOL_FEATURES = [
    "is_allowed",
    "stock_pressure_dual_pressure_flag",
    "late_signal_flag",
]
CATEGORICAL_FEATURES = [
    "symbol",
    "segment_type",
    "confidence_band",
    "trade",
    "contract_source",
    "underlying_source",
    "contract_reality_grade",
    "contract_mark_mode",
    "entry_block_reason",
    "nifty_absorption_tag",
    "mtf_sync_tag",
    "new_money_bias",
]


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


@dataclass
class _PreparedMatrices:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    feature_cols: List[str]


def load_label_pack_csv(path: Path | str = DEFAULT_LABEL_PACK_PATH) -> pd.DataFrame:
    label_path = Path(path)
    if not label_path.exists():
        raise FileNotFoundError(str(label_path))
    return pd.read_csv(label_path, low_memory=False)


def prepare_training_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["ts_iso"] = pd.to_datetime(df["ts_iso"])
    df = df[(df["selected_side"] == ALLOWED_SIDE) & (df["confidence_band"].isin(ALLOWED_BANDS))].copy()
    if df.empty:
        raise RuntimeError("No rows left after CE + confidence-band filter.")

    expiry_dt = pd.to_datetime(df["expiry"], errors="coerce")
    trade_dt = pd.to_datetime(df["trade_date"], errors="coerce")
    df["days_to_expiry"] = (expiry_dt - trade_dt).dt.days.astype("float64")
    df["minute_of_day"] = (df["ts_iso"].dt.hour * 60 + df["ts_iso"].dt.minute).astype("float64")
    df["weekday"] = df["ts_iso"].dt.weekday.astype("float64")
    df["signal_age_min"] = pd.to_numeric(df["signal_age_sec"], errors="coerce") / 60.0
    df["signal_origin_age_min"] = pd.to_numeric(df["signal_origin_age_sec"], errors="coerce") / 60.0
    underlying = pd.to_numeric(df["underlying"], errors="coerce")
    strike = pd.to_numeric(df["strike"], errors="coerce")
    df["signed_moneyness_pct"] = np.where(
        underlying.abs() > 1e-9,
        ((underlying - strike) / underlying) * 100.0,
        np.nan,
    )
    df["abs_moneyness_pct"] = np.abs(df["signed_moneyness_pct"].astype("float64"))
    contract_ltp = pd.to_numeric(df["contract_ltp"], errors="coerce")
    df["log_contract_ltp"] = np.log1p(np.maximum(contract_ltp.fillna(0.0), 0.0))

    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in BOOL_FEATURES:
        if col not in df.columns:
            df[col] = False
        df[col] = df[col].fillna(False).astype(bool)
    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            df[col] = "NA"
        df[col] = df[col].fillna("NA").astype(str).str.strip().replace("", "NA")
    for col in TARGET_COLS.values():
        if col not in df.columns:
            raise RuntimeError(f"Missing target column: {col}")
        df[col] = df[col].fillna(False).astype(bool)
    return df.sort_values(["trade_date", "ts_iso", "symbol"]).reset_index(drop=True)


def build_rolling_day_folds(df: pd.DataFrame) -> List[Dict[str, Any]]:
    dates = sorted(pd.Series(df["trade_date"]).dropna().astype(str).unique().tolist())
    if len(dates) < 3:
        raise RuntimeError("Need at least 3 trade dates for rolling low-confidence trainer folds.")
    folds: List[Dict[str, Any]] = []
    for test_idx in range(2, len(dates)):
        val_idx = test_idx - 1
        train_dates = dates[:val_idx]
        val_dates = [dates[val_idx]]
        test_dates = [dates[test_idx]]
        if not train_dates:
            continue
        folds.append(
            {
                "fold_id": len(folds) + 1,
                "train_dates": train_dates,
                "val_dates": val_dates,
                "test_dates": test_dates,
            }
        )
    if not folds:
        raise RuntimeError("Could not build any rolling day fold.")
    return folds


def _prepare_matrices(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> _PreparedMatrices:
    train_num = train_df[NUMERIC_FEATURES].copy()
    val_num = val_df[NUMERIC_FEATURES].copy()
    test_num = test_df[NUMERIC_FEATURES].copy()
    numeric_fill = train_num.median(numeric_only=True).fillna(0.0)
    train_num = train_num.fillna(numeric_fill)
    val_num = val_num.fillna(numeric_fill)
    test_num = test_num.fillna(numeric_fill)

    train_bool = train_df[BOOL_FEATURES].astype(np.int8)
    val_bool = val_df[BOOL_FEATURES].astype(np.int8)
    test_bool = test_df[BOOL_FEATURES].astype(np.int8)

    train_cat = pd.get_dummies(train_df[CATEGORICAL_FEATURES], prefix=CATEGORICAL_FEATURES, prefix_sep="=", dummy_na=False)
    val_cat = pd.get_dummies(val_df[CATEGORICAL_FEATURES], prefix=CATEGORICAL_FEATURES, prefix_sep="=", dummy_na=False)
    test_cat = pd.get_dummies(test_df[CATEGORICAL_FEATURES], prefix=CATEGORICAL_FEATURES, prefix_sep="=", dummy_na=False)

    feature_cols = list(train_num.columns) + list(train_bool.columns) + sorted(train_cat.columns.tolist())
    train_cat = train_cat.reindex(columns=sorted(train_cat.columns.tolist()), fill_value=0)
    val_cat = val_cat.reindex(columns=sorted(train_cat.columns.tolist()), fill_value=0)
    test_cat = test_cat.reindex(columns=sorted(train_cat.columns.tolist()), fill_value=0)

    X_train = pd.concat([train_num, train_bool, train_cat], axis=1).astype(np.float32)
    X_val = pd.concat([val_num, val_bool, val_cat], axis=1).astype(np.float32)
    X_test = pd.concat([test_num, test_bool, test_cat], axis=1).astype(np.float32)

    X_train = X_train.reindex(columns=feature_cols, fill_value=0.0)
    X_val = X_val.reindex(columns=feature_cols, fill_value=0.0)
    X_test = X_test.reindex(columns=feature_cols, fill_value=0.0)
    return _PreparedMatrices(X_train=X_train, X_val=X_val, X_test=X_test, feature_cols=feature_cols)


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Optional[float]:
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return None


def _safe_metric(fn: Any, y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    if len(y_true) == 0:
        return None
    try:
        return float(fn(y_true, y_pred))
    except Exception:
        return None


def _safe_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    if len(y_true) == 0:
        return None
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(balanced_accuracy_score(y_true, y_pred))
    except Exception:
        return None


def _extract_top_gain(model: Any, feature_cols: Sequence[str], top_n: int = 12) -> List[Dict[str, Any]]:
    if not hasattr(model, "get_booster"):
        return []
    raw = model.get_booster().get_score(importance_type="gain") or {}
    rows: List[Dict[str, Any]] = []
    for key, value in raw.items():
        if not (isinstance(key, str) and key.startswith("f")):
            continue
        try:
            idx = int(key[1:])
        except Exception:
            continue
        if 0 <= idx < len(feature_cols):
            rows.append({"feature": feature_cols[idx], "gain": round(float(value), 6)})
    rows.sort(key=lambda item: float(item["gain"]), reverse=True)
    return rows[:top_n]


def _threshold_sweep(y_true: np.ndarray, y_prob: np.ndarray, beta: float = 0.5) -> Dict[str, Any]:
    base_rate = float(np.mean(y_true)) if len(y_true) else 0.0
    min_selected = max(10, int(len(y_true) * 0.02)) if len(y_true) else 0
    thresholds = sorted(set([0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]))
    best: Optional[Dict[str, Any]] = None
    for thr in thresholds:
        pred = (y_prob >= float(thr)).astype(np.int32)
        selected = int(pred.sum())
        if selected < min_selected:
            continue
        precision = precision_score(y_true, pred, zero_division=0)
        recall = recall_score(y_true, pred, zero_division=0)
        if precision <= 0.0:
            continue
        beta_sq = float(beta) * float(beta)
        denom = (beta_sq * precision) + recall
        fbeta = ((1.0 + beta_sq) * precision * recall / denom) if denom > 0 else 0.0
        candidate = {
            "threshold": float(thr),
            "selected_count": selected,
            "selected_rate_pct": round((selected / len(y_true)) * 100.0, 2),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "fbeta": round(float(fbeta), 4),
            "lift_vs_base": round(float(precision / base_rate), 4) if base_rate > 0 else None,
        }
        if best is None or float(candidate["fbeta"]) > float(best["fbeta"]):
            best = candidate
    if best is None:
        thr = 0.5
        pred = (y_prob >= thr).astype(np.int32)
        selected = int(pred.sum())
        precision = precision_score(y_true, pred, zero_division=0)
        recall = recall_score(y_true, pred, zero_division=0)
        best = {
            "threshold": float(thr),
            "selected_count": selected,
            "selected_rate_pct": round((selected / len(y_true)) * 100.0, 2) if len(y_true) else 0.0,
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "fbeta": 0.0,
            "lift_vs_base": round(float(precision / base_rate), 4) if base_rate > 0 else None,
        }
    return best


def _constant_probabilities(n: int, positive_rate: float) -> np.ndarray:
    return np.full(n, float(np.clip(positive_rate, 0.0, 1.0)), dtype=np.float32)


def _train_binary_head(
    target_name: str,
    feature_cols: Sequence[str],
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    train_pos = int(np.sum(y_train == 1))
    train_neg = int(np.sum(y_train == 0))
    positive_rate = float(np.mean(y_train)) if len(y_train) else 0.0
    mode = "MODEL"
    model: Any = None
    if len(np.unique(y_train)) < 2:
        mode = "CONSTANT_TRAIN"
        val_prob = _constant_probabilities(len(y_val), positive_rate)
        test_prob = _constant_probabilities(len(y_test), positive_rate)
    else:
        scale_pos_weight = float(train_neg / train_pos) if train_pos > 0 and train_neg > 0 else 1.0
        model = xgb.XGBClassifier(
            n_estimators=320,
            max_depth=3,
            learning_rate=0.05,
            min_child_weight=8,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.25,
            reg_lambda=4.0,
            gamma=0.1,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            early_stopping_rounds=35,
            scale_pos_weight=scale_pos_weight,
        )
        model.fit(
            X_train.to_numpy(dtype=np.float32),
            y_train.astype(np.int32),
            eval_set=[(X_val.to_numpy(dtype=np.float32), y_val.astype(np.int32))],
            verbose=False,
        )
        val_prob = model.predict_proba(X_val.to_numpy(dtype=np.float32))[:, 1].astype(np.float32)
        test_prob = model.predict_proba(X_test.to_numpy(dtype=np.float32))[:, 1].astype(np.float32)

    threshold = _threshold_sweep(y_val.astype(np.int32), val_prob.astype(np.float32))
    thr = float(threshold["threshold"])
    test_pred = (test_prob >= thr).astype(np.int32)

    return {
        "target": target_name,
        "mode": mode,
        "train_rows": int(len(y_train)),
        "train_positive_rate_pct": round(positive_rate * 100.0, 2),
        "val_positive_rate_pct": round(float(np.mean(y_val)) * 100.0, 2) if len(y_val) else 0.0,
        "test_positive_rate_pct": round(float(np.mean(y_test)) * 100.0, 2) if len(y_test) else 0.0,
        "threshold": threshold,
        "metrics": {
            "auc": _safe_auc(y_test.astype(np.int32), test_prob.astype(np.float32)),
            "balanced_accuracy": _safe_balanced_accuracy(y_test.astype(np.int32), test_pred),
            "accuracy": _safe_metric(accuracy_score, y_test.astype(np.int32), test_pred),
            "precision": _safe_metric(lambda a, b: precision_score(a, b, zero_division=0), y_test.astype(np.int32), test_pred),
            "recall": _safe_metric(lambda a, b: recall_score(a, b, zero_division=0), y_test.astype(np.int32), test_pred),
            "f1": _safe_metric(lambda a, b: f1_score(a, b, zero_division=0), y_test.astype(np.int32), test_pred),
        },
        "top_gain_features": _extract_top_gain(model, feature_cols) if mode == "MODEL" else [],
        "test_probabilities": test_prob,
        "val_probabilities": val_prob,
    }


def _pick_watchlist_threshold(
    val_frame: pd.DataFrame,
    score_col: str,
    capture_1_col: str,
    capture_2_col: str,
    late_col: str,
) -> Dict[str, Any]:
    base_1 = float(val_frame[capture_1_col].mean()) if len(val_frame) else 0.0
    base_2 = float(val_frame[capture_2_col].mean()) if len(val_frame) else 0.0
    base_late = float(val_frame[late_col].mean()) if len(val_frame) else 0.0
    min_selected = max(15, int(len(val_frame) * 0.03)) if len(val_frame) else 0
    max_selected = max(min_selected, int(len(val_frame) * 0.35)) if len(val_frame) else 0
    best: Optional[Dict[str, Any]] = None
    score_series = pd.to_numeric(val_frame[score_col], errors="coerce").fillna(0.0)
    score_min = float(score_series.min()) if len(score_series) else 0.0
    score_max = float(score_series.max()) if len(score_series) else 0.0
    if len(score_series) == 0 or abs(score_max - score_min) <= 1e-9:
        return {
            "quantile": None,
            "threshold": None,
            "selected_count": 0,
            "selected_rate_pct": 0.0,
            "capture_1p5x_pct": 0.0,
            "capture_2p0x_pct": 0.0,
            "late_no_trade_pct": 0.0,
            "objective": None,
            "lift_1p5x_vs_base": None,
            "status": "DEGENERATE_SCORE",
        }
    for q in WATCHLIST_QUANTILES:
        thr = float(score_series.quantile(q))
        sel = val_frame.loc[score_series >= thr].copy()
        if len(sel) < min_selected or len(sel) > max_selected:
            continue
        cap1 = float(sel[capture_1_col].mean()) if len(sel) else 0.0
        cap2 = float(sel[capture_2_col].mean()) if len(sel) else 0.0
        late = float(sel[late_col].mean()) if len(sel) else 0.0
        objective = (cap1 - base_1) + (0.6 * (cap2 - base_2)) - (0.5 * late)
        row = {
            "quantile": float(q),
            "threshold": round(thr, 6),
            "selected_count": int(len(sel)),
            "selected_rate_pct": round((len(sel) / len(val_frame)) * 100.0, 2) if len(val_frame) else 0.0,
            "capture_1p5x_pct": round(cap1 * 100.0, 2),
            "capture_2p0x_pct": round(cap2 * 100.0, 2),
            "late_no_trade_pct": round(late * 100.0, 2),
            "objective": round(objective, 6),
            "lift_1p5x_vs_base": round((cap1 / base_1), 4) if base_1 > 0 else None,
            "status": "OK",
        }
        if best is None or float(row["objective"]) > float(best["objective"]):
            best = row
    if best is None:
        fallback_quantile = 0.90
        thr = float(score_series.quantile(fallback_quantile))
        sel = val_frame.loc[score_series > thr].copy()
        best = {
            "quantile": float(fallback_quantile),
            "threshold": round(thr, 6),
            "selected_count": int(len(sel)),
            "selected_rate_pct": round((len(sel) / len(val_frame)) * 100.0, 2) if len(val_frame) else 0.0,
            "capture_1p5x_pct": round(float(sel[capture_1_col].mean()) * 100.0, 2) if len(sel) else 0.0,
            "capture_2p0x_pct": round(float(sel[capture_2_col].mean()) * 100.0, 2) if len(sel) else 0.0,
            "late_no_trade_pct": round(float(sel[late_col].mean()) * 100.0, 2) if len(sel) else 0.0,
            "objective": 0.0,
            "lift_1p5x_vs_base": None,
            "status": "FALLBACK_STRICT",
        }
    return best


def _evaluate_watchlist(test_frame: pd.DataFrame, score_col: str, threshold: Optional[float]) -> Dict[str, Any]:
    score_series = pd.to_numeric(test_frame[score_col], errors="coerce").fillna(0.0)
    if threshold is None:
        sel = test_frame.iloc[0:0].copy()
    else:
        sel = test_frame.loc[score_series > float(threshold)].copy()
    base_1 = float(test_frame[TARGET_COLS["capture_1p5x"]].mean()) if len(test_frame) else 0.0
    base_2 = float(test_frame[TARGET_COLS["capture_2p0x"]].mean()) if len(test_frame) else 0.0
    base_late = float(test_frame[TARGET_COLS["late_no_trade"]].mean()) if len(test_frame) else 0.0
    cap1 = float(sel[TARGET_COLS["capture_1p5x"]].mean()) if len(sel) else 0.0
    cap2 = float(sel[TARGET_COLS["capture_2p0x"]].mean()) if len(sel) else 0.0
    late = float(sel[TARGET_COLS["late_no_trade"]].mean()) if len(sel) else 0.0
    return {
        "selected_count": int(len(sel)),
        "selected_rate_pct": round((len(sel) / len(test_frame)) * 100.0, 2) if len(test_frame) else 0.0,
        "base_capture_1p5x_pct": round(base_1 * 100.0, 2),
        "base_capture_2p0x_pct": round(base_2 * 100.0, 2),
        "base_late_no_trade_pct": round(base_late * 100.0, 2),
        "selected_capture_1p5x_pct": round(cap1 * 100.0, 2),
        "selected_capture_2p0x_pct": round(cap2 * 100.0, 2),
        "selected_late_no_trade_pct": round(late * 100.0, 2),
        "capture_1p5x_lift_vs_base": round((cap1 / base_1), 4) if base_1 > 0 else None,
    }


def _aggregate_fold_metric(folds: Iterable[Dict[str, Any]], path: Sequence[str]) -> Optional[float]:
    values: List[float] = []
    for fold in folds:
        ref: Any = fold
        for key in path:
            ref = ref.get(key) if isinstance(ref, dict) else None
        if ref is None:
            continue
        try:
            values.append(float(ref))
        except Exception:
            continue
    if not values:
        return None
    return round(float(np.mean(values)), 4)


def run_low_conf_regime_research(label_pack_path: Path | str = DEFAULT_LABEL_PACK_PATH) -> Dict[str, Any]:
    raw_df = load_label_pack_csv(label_pack_path)
    df = prepare_training_frame(raw_df)
    folds = build_rolling_day_folds(df)

    fold_results: List[Dict[str, Any]] = []
    aggregate_gain: Dict[str, List[float]] = {}
    used_feature_cols: List[str] = []
    for fold in folds:
        train_df = df[df["trade_date"].astype(str).isin(fold["train_dates"])].copy()
        val_df = df[df["trade_date"].astype(str).isin(fold["val_dates"])].copy()
        test_df = df[df["trade_date"].astype(str).isin(fold["test_dates"])].copy()
        if train_df.empty or val_df.empty or test_df.empty:
            continue
        matrices = _prepare_matrices(train_df, val_df, test_df)
        used_feature_cols = list(matrices.feature_cols)

        head_reports: Dict[str, Any] = {}
        test_scores = pd.DataFrame(index=test_df.index)
        val_scores = pd.DataFrame(index=val_df.index)
        for head_name, target_col in TARGET_COLS.items():
            head = _train_binary_head(
                target_name=head_name,
                feature_cols=matrices.feature_cols,
                X_train=matrices.X_train,
                X_val=matrices.X_val,
                X_test=matrices.X_test,
                y_train=train_df[target_col].astype(np.int32).to_numpy(),
                y_val=val_df[target_col].astype(np.int32).to_numpy(),
                y_test=test_df[target_col].astype(np.int32).to_numpy(),
            )
            head_reports[head_name] = {k: v for k, v in head.items() if k not in {"test_probabilities", "val_probabilities"}}
            test_scores[head_name] = head["test_probabilities"]
            val_scores[head_name] = head["val_probabilities"]
            for row in head_reports[head_name]["top_gain_features"]:
                aggregate_gain.setdefault(str(row["feature"]), []).append(float(row["gain"]))

        val_frame = val_df.reset_index(drop=True).copy()
        test_frame = test_df.reset_index(drop=True).copy()
        val_frame["composite_score"] = (
            pd.to_numeric(val_scores["capture_1p5x"], errors="coerce").fillna(0.0)
            + (0.60 * pd.to_numeric(val_scores["capture_2p0x"], errors="coerce").fillna(0.0))
            - (0.80 * pd.to_numeric(val_scores["late_no_trade"], errors="coerce").fillna(0.0))
        )
        test_frame["composite_score"] = (
            pd.to_numeric(test_scores["capture_1p5x"], errors="coerce").fillna(0.0)
            + (0.60 * pd.to_numeric(test_scores["capture_2p0x"], errors="coerce").fillna(0.0))
            - (0.80 * pd.to_numeric(test_scores["late_no_trade"], errors="coerce").fillna(0.0))
        )
        watchlist = _pick_watchlist_threshold(
            val_frame=val_frame,
            score_col="composite_score",
            capture_1_col=TARGET_COLS["capture_1p5x"],
            capture_2_col=TARGET_COLS["capture_2p0x"],
            late_col=TARGET_COLS["late_no_trade"],
        )
        watchlist_eval = _evaluate_watchlist(
            test_frame=test_frame,
            score_col="composite_score",
            threshold=watchlist["threshold"],
        )

        fold_results.append(
            {
                "fold_id": int(fold["fold_id"]),
                "train_dates": fold["train_dates"],
                "val_dates": fold["val_dates"],
                "test_dates": fold["test_dates"],
                "rows": {
                    "train": int(len(train_df)),
                    "val": int(len(val_df)),
                    "test": int(len(test_df)),
                },
                "base_rates_test_pct": {
                    "capture_1p5x": round(float(test_df[TARGET_COLS["capture_1p5x"]].mean()) * 100.0, 2),
                    "capture_2p0x": round(float(test_df[TARGET_COLS["capture_2p0x"]].mean()) * 100.0, 2),
                    "late_no_trade": round(float(test_df[TARGET_COLS["late_no_trade"]].mean()) * 100.0, 2),
                },
                "heads": head_reports,
                "watchlist": {
                    "selection": watchlist,
                    "test_eval": watchlist_eval,
                },
            }
        )

    if not fold_results:
        raise RuntimeError("No valid folds completed for low-confidence regime trainer.")

    top_gain_rows = [
        {
            "feature": feature,
            "avg_gain": round(float(np.mean(values)), 6),
            "folds_seen": int(len(values)),
        }
        for feature, values in aggregate_gain.items()
    ]
    top_gain_rows.sort(key=lambda row: float(row["avg_gain"]), reverse=True)

    summary = {
        "scope": "low_conf_manipulated_move_r2_xgb_v1",
        "label_pack_path": str(Path(label_pack_path)),
        "filters": {
            "selected_side": ALLOWED_SIDE,
            "confidence_bands": list(ALLOWED_BANDS),
        },
        "dataset": {
            "rows": int(len(df)),
            "trade_dates": [str(x) for x in sorted(df["trade_date"].astype(str).unique().tolist())],
            "symbols": [str(x) for x in sorted(df["symbol"].astype(str).unique().tolist())],
            "target_rates_pct": {
                "capture_1p5x": round(float(df[TARGET_COLS["capture_1p5x"]].mean()) * 100.0, 2),
                "capture_2p0x": round(float(df[TARGET_COLS["capture_2p0x"]].mean()) * 100.0, 2),
                "late_no_trade": round(float(df[TARGET_COLS["late_no_trade"]].mean()) * 100.0, 2),
            },
        },
        "feature_matrix": {
            "numeric_features": list(NUMERIC_FEATURES),
            "bool_features": list(BOOL_FEATURES),
            "categorical_features": list(CATEGORICAL_FEATURES),
            "encoded_feature_count": int(len(used_feature_cols)),
            "encoded_feature_head": used_feature_cols[:50],
        },
        "folds": fold_results,
        "aggregate": {
            "capture_1p5x_auc": _aggregate_fold_metric(fold_results, ("heads", "capture_1p5x", "metrics", "auc")),
            "capture_1p5x_balanced_accuracy": _aggregate_fold_metric(fold_results, ("heads", "capture_1p5x", "metrics", "balanced_accuracy")),
            "capture_2p0x_auc": _aggregate_fold_metric(fold_results, ("heads", "capture_2p0x", "metrics", "auc")),
            "late_no_trade_auc": _aggregate_fold_metric(fold_results, ("heads", "late_no_trade", "metrics", "auc")),
            "watchlist_selected_rate_pct": _aggregate_fold_metric(fold_results, ("watchlist", "test_eval", "selected_rate_pct")),
            "watchlist_capture_1p5x_pct": _aggregate_fold_metric(fold_results, ("watchlist", "test_eval", "selected_capture_1p5x_pct")),
            "watchlist_capture_2p0x_pct": _aggregate_fold_metric(fold_results, ("watchlist", "test_eval", "selected_capture_2p0x_pct")),
            "watchlist_late_no_trade_pct": _aggregate_fold_metric(fold_results, ("watchlist", "test_eval", "selected_late_no_trade_pct")),
            "watchlist_capture_1p5x_lift_vs_base": _aggregate_fold_metric(fold_results, ("watchlist", "test_eval", "capture_1p5x_lift_vs_base")),
        },
        "top_gain_features": top_gain_rows[:15],
        "generated_at": datetime.now().isoformat(),
    }
    return summary


def write_research_outputs(summary: Dict[str, Any], json_path: Path | str = DEFAULT_JSON_PATH, md_path: Path | str = DEFAULT_MD_PATH) -> Tuple[Path, Path]:
    json_p = Path(json_path)
    md_p = Path(md_path)
    json_p.parent.mkdir(parents=True, exist_ok=True)
    md_p.parent.mkdir(parents=True, exist_ok=True)
    json_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=_json_safe), encoding="utf-8")

    dataset = summary.get("dataset", {})
    aggregate = summary.get("aggregate", {})
    md_lines = [
        "# Low-Confidence Manipulated-Move XGBoost Research",
        "",
        "## Summary",
        "",
        f"- scope: `{summary.get('scope')}`",
        f"- filtered rows: `{dataset.get('rows')}`",
        f"- trade dates: `{', '.join(dataset.get('trade_dates', []))}`",
        f"- symbols: `{', '.join(dataset.get('symbols', []))}`",
        "",
        "## Base Rates",
        "",
        f"- `capture_1p5x`: `{dataset.get('target_rates_pct', {}).get('capture_1p5x')}`",
        f"- `capture_2p0x`: `{dataset.get('target_rates_pct', {}).get('capture_2p0x')}`",
        f"- `late_no_trade`: `{dataset.get('target_rates_pct', {}).get('late_no_trade')}`",
        "",
        "## Aggregate Fold Metrics",
        "",
        f"- `capture_1p5x_auc`: `{aggregate.get('capture_1p5x_auc')}`",
        f"- `capture_1p5x_balanced_accuracy`: `{aggregate.get('capture_1p5x_balanced_accuracy')}`",
        f"- `capture_2p0x_auc`: `{aggregate.get('capture_2p0x_auc')}`",
        f"- `late_no_trade_auc`: `{aggregate.get('late_no_trade_auc')}`",
        f"- `watchlist_selected_rate_pct`: `{aggregate.get('watchlist_selected_rate_pct')}`",
        f"- `watchlist_capture_1p5x_pct`: `{aggregate.get('watchlist_capture_1p5x_pct')}`",
        f"- `watchlist_capture_2p0x_pct`: `{aggregate.get('watchlist_capture_2p0x_pct')}`",
        f"- `watchlist_late_no_trade_pct`: `{aggregate.get('watchlist_late_no_trade_pct')}`",
        f"- `watchlist_capture_1p5x_lift_vs_base`: `{aggregate.get('watchlist_capture_1p5x_lift_vs_base')}`",
        "",
        "## Fold Breakdown",
        "",
        "| Fold | Train | Val | Test | Test 1.5x | Test 2.0x | Test Late | Watchlist 1.5x | Watchlist 2.0x | Watchlist Late |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fold in summary.get("folds", []):
        test_base = fold.get("base_rates_test_pct", {})
        watch_eval = (fold.get("watchlist") or {}).get("test_eval", {})
        md_lines.append(
            "| "
            + " | ".join(
                [
                    str(fold.get("fold_id")),
                    ",".join(fold.get("train_dates", [])),
                    ",".join(fold.get("val_dates", [])),
                    ",".join(fold.get("test_dates", [])),
                    str(test_base.get("capture_1p5x")),
                    str(test_base.get("capture_2p0x")),
                    str(test_base.get("late_no_trade")),
                    str(watch_eval.get("selected_capture_1p5x_pct")),
                    str(watch_eval.get("selected_capture_2p0x_pct")),
                    str(watch_eval.get("selected_late_no_trade_pct")),
                ]
            )
            + " |"
        )
    md_lines.extend(
        [
            "",
            "## Top Gain Features",
            "",
            "| Feature | Avg Gain | Folds Seen |",
            "| --- | ---: | ---: |",
        ]
    )
    for row in summary.get("top_gain_features", [])[:15]:
        md_lines.append(f"| `{row.get('feature')}` | {row.get('avg_gain')} | {row.get('folds_seen')} |")
    md_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_p, md_p


__all__ = [
    "ALLOWED_BANDS",
    "ALLOWED_SIDE",
    "BOOL_FEATURES",
    "CATEGORICAL_FEATURES",
    "DEFAULT_JSON_PATH",
    "DEFAULT_LABEL_PACK_PATH",
    "DEFAULT_MD_PATH",
    "NUMERIC_FEATURES",
    "build_rolling_day_folds",
    "load_label_pack_csv",
    "prepare_training_frame",
    "run_low_conf_regime_research",
    "write_research_outputs",
]
