#!/usr/bin/env python3
"""
Train bottom_state_meta_v1 XGBoost research models.

Purpose:
- train a pooled multiclass bottom-state model using the manifest feature contract
- train expiry-split heads on the same manifest feature order
- compare pooled vs routed split-head ensemble on the same test set
- report buyer-first continuation quality, not only generic ML metrics

This is a research-only trainer. It does not touch live runtime.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, precision_recall_fscore_support

from build_bottom_state_meta_v1 import BOTTOM_STATE_LABEL_TO_ID
from build_bottom_state_meta_v1_feature_manifest import DEFAULT_PARQUET


ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts" / "research"
LOGS_DIR = ROOT / "logs"
DEFAULT_MANIFEST_PATH = ARTIFACTS_DIR / "bottom_state_meta_v1_feature_manifest_latest.json"
DEFAULT_MODEL_ROOT = ARTIFACTS_DIR / "bottom_state_meta_v1_models"
CONTINUATION_LABEL_ID = int(BOTTOM_STATE_LABEL_TO_ID["CONTINUATION"])
PROFILE_ROUTE_BUCKETS: Dict[str, Tuple[str, ...]] = {
    "expiry_0dte_1dte": ("0DTE", "1DTE"),
    "expiry_2_3dte": ("2_3DTE",),
    "expiry_4d_plus": ("4D_PLUS",),
}


@dataclass
class TrainedBottomStateModel:
    name: str
    model: xgb.XGBClassifier
    feature_columns: List[str]
    route_buckets: Tuple[str, ...]
    train_rows: int
    val_rows: int
    test_rows: int
    class_counts_train: Dict[str, int]
    metrics_test: Dict[str, Any]
    feature_importance_gain_top: List[Dict[str, Any]]
    shap_top_abs: List[Dict[str, Any]]


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported type: {type(value)}")


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_feature_name(raw_name: Any, feature_cols: Sequence[str]) -> str:
    name = str(raw_name)
    if name.startswith("f") and name[1:].isdigit():
        idx = int(name[1:])
        if 0 <= idx < len(feature_cols):
            return str(feature_cols[idx])
    return name


def _normalized_gain_importance(booster: xgb.Booster, feature_cols: Sequence[str], *, limit: int = 12) -> List[Dict[str, Any]]:
    raw = booster.get_score(importance_type="gain") or {}
    mapped: Dict[str, float] = {}
    for raw_key, raw_val in raw.items():
        feat = _resolve_feature_name(raw_key, feature_cols)
        mapped[feat] = mapped.get(feat, 0.0) + float(raw_val or 0.0)
    total = float(sum(mapped.values()) or 0.0)
    rows: List[Dict[str, Any]] = []
    for feat, value in mapped.items():
        rows.append(
            {
                "feature": str(feat),
                "gain": float(value),
                "share_pct": float(value) * 100.0 / total if total > 0.0 else 0.0,
            }
        )
    rows.sort(key=lambda row: (float(row["gain"]), row["feature"]), reverse=True)
    return rows[: max(1, int(limit))]


def _shap_top_abs(
    booster: xgb.Booster,
    X: np.ndarray,
    feature_cols: Sequence[str],
    *,
    sample_size: int = 512,
    limit: int = 12,
) -> List[Dict[str, Any]]:
    if X.size == 0:
        return []
    use_X = X[: max(1, min(int(sample_size), int(X.shape[0])))]
    dmat = xgb.DMatrix(use_X, feature_names=list(feature_cols))
    try:
        contribs = booster.predict(dmat, pred_contribs=True, strict_shape=True)
    except TypeError:
        contribs = booster.predict(dmat, pred_contribs=True)
    except Exception:
        return []
    arr = np.asarray(contribs)
    if arr.ndim < 2:
        return []
    core = arr[..., : len(feature_cols)]
    axes = tuple(range(core.ndim - 1))
    mean_abs = np.mean(np.abs(core), axis=axes)
    rows: List[Dict[str, Any]] = []
    for idx, value in enumerate(np.asarray(mean_abs).reshape(-1)):
        if idx >= len(feature_cols):
            break
        if float(value) <= 0.0:
            continue
        rows.append({"feature": str(feature_cols[idx]), "mean_abs_contrib": float(value)})
    rows.sort(key=lambda row: (float(row["mean_abs_contrib"]), row["feature"]), reverse=True)
    return rows[: max(1, int(limit))]


def load_bottom_state_frame(parquet_path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(parquet_path)
    if frame.empty:
        raise RuntimeError(f"Empty bottom-state parquet: {parquet_path}")
    frame = frame.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.date
    frame["ts"] = pd.to_datetime(frame["ts"])
    return frame


def prepare_model_frame(frame: pd.DataFrame, manifest: Mapping[str, Any]) -> pd.DataFrame:
    out = frame.copy()
    raw_numeric = [str(col) for col in manifest.get("raw_numeric_features") or []]
    raw_categorical = [str(col) for col in manifest.get("raw_categorical_features") or []]
    categorical_domains = manifest.get("categorical_domains") or {}
    expanded = manifest.get("expanded_categorical_feature_columns") or {}
    training_cols = [str(col) for col in manifest.get("training_feature_columns") or []]

    for col in raw_numeric:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(np.float32)

    for raw_col in raw_categorical:
        values = out[raw_col].astype(str) if raw_col in out.columns else pd.Series("", index=out.index, dtype=object)
        allowed = [str(item) for item in categorical_domains.get(raw_col) or []]
        expanded_cols = [str(col) for col in expanded.get(raw_col) or []]
        for category, feature_name in zip(allowed, expanded_cols):
            out[feature_name] = values.eq(str(category)).astype(np.float32)

    for col in training_cols:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(np.float32)

    target_col = str((manifest.get("target_profiles") or {}).get("primary", {}).get("target_column") or "bottom_state_label_id_v1")
    if target_col not in out.columns:
        raise RuntimeError(f"Missing target column: {target_col}")
    out[target_col] = pd.to_numeric(out[target_col], errors="coerce").fillna(0).astype(int)
    return out


def split_frame_time_ordered(frame: pd.DataFrame, *, minimum_holdout_days: int = 20) -> Dict[str, pd.DataFrame]:
    if frame.empty:
        raise RuntimeError("Cannot split empty frame")
    unique_dates = sorted({str(value) for value in frame["trade_date"]})
    if len(unique_dates) >= 3:
        n_dates = len(unique_dates)
        base_holdout = max(1, int(round(n_dates * 0.2)))
        proposed = (
            max(base_holdout, int(max(1, minimum_holdout_days)))
            if n_dates >= int(max(1, minimum_holdout_days)) * 3
            else base_holdout
        )
        max_feasible = max(1, (n_dates - 1) // 2)
        holdout = min(proposed, max_feasible)
        if holdout >= 1:
            test_dates = set(unique_dates[-holdout:])
            remaining = unique_dates[:-holdout]
            val_holdout = min(holdout, max(1, len(remaining) - 1))
            val_dates = set(remaining[-val_holdout:])
            train_dates = set(remaining[:-val_holdout])
            if train_dates and val_dates and test_dates:
                return {
                    "train": frame.loc[frame["trade_date"].astype(str).isin(train_dates)].copy(),
                    "val": frame.loc[frame["trade_date"].astype(str).isin(val_dates)].copy(),
                    "test": frame.loc[frame["trade_date"].astype(str).isin(test_dates)].copy(),
                }

    n_rows = len(frame)
    i1 = max(1, int(n_rows * 0.6))
    i2 = max(i1 + 1, int(n_rows * 0.8))
    ordered = frame.sort_values(["trade_date", "ts"]).reset_index(drop=True)
    return {
        "train": ordered.iloc[:i1].copy(),
        "val": ordered.iloc[i1:i2].copy(),
        "test": ordered.iloc[i2:].copy(),
    }


def _class_count_map(values: Sequence[int]) -> Dict[str, int]:
    unique, counts = np.unique(np.asarray(values, dtype=np.int32), return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(unique.tolist(), counts.tolist())}


def _sample_weights_for_multiclass(y: np.ndarray) -> np.ndarray:
    arr = np.asarray(y, dtype=np.int32)
    unique, counts = np.unique(arr, return_counts=True)
    total = float(len(arr))
    n_classes = float(max(1, len(unique)))
    weight_map = {int(cls): total / (n_classes * float(cnt)) for cls, cnt in zip(unique.tolist(), counts.tolist())}
    if CONTINUATION_LABEL_ID in weight_map:
        weight_map[CONTINUATION_LABEL_ID] = float(weight_map[CONTINUATION_LABEL_ID]) * 1.25
    return np.asarray([weight_map[int(label)] for label in arr], dtype=np.float32)


def _xgb_params(num_class: int, *, interaction_constraints: Sequence[Sequence[int]], overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "objective": "multi:softprob",
        "num_class": int(num_class),
        "eval_metric": "mlogloss",
        "n_estimators": 240,
        "learning_rate": 0.05,
        "max_depth": 5,
        "min_child_weight": 3,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 2.0,
        "reg_alpha": 0.0,
        "random_state": 42,
        "n_jobs": 4,
        "tree_method": "hist",
        "interaction_constraints": json.dumps([list(group) for group in interaction_constraints]),
        "early_stopping_rounds": 25,
    }
    if overrides:
        params.update(dict(overrides))
    return params


def _extract_xy(frame: pd.DataFrame, feature_columns: Sequence[str], target_column: str) -> Tuple[np.ndarray, np.ndarray]:
    X = frame.loc[:, list(feature_columns)].to_numpy(dtype=np.float32, copy=False)
    y = frame[target_column].to_numpy(dtype=np.int32, copy=False)
    return X, y


def _safe_pct(mask_or_hits: Sequence[bool] | np.ndarray) -> Optional[float]:
    arr = np.asarray(mask_or_hits)
    if arr.size <= 0:
        return None
    return float(np.mean(arr.astype(np.float64)) * 100.0)


def evaluate_bottom_state_predictions(
    frame: pd.DataFrame,
    *,
    probs: np.ndarray,
    preds: np.ndarray,
    target_column: str,
) -> Dict[str, Any]:
    y_true = frame[target_column].to_numpy(dtype=np.int32, copy=False)
    label_ids = [0, 1, 2, 3]
    precision, recall, f1_vals, support = precision_recall_fscore_support(
        y_true,
        preds,
        labels=label_ids,
        zero_division=0,
    )
    continuation_mask = preds == CONTINUATION_LABEL_ID
    continuation_rows = frame.loc[continuation_mask].copy()

    metrics: Dict[str, Any] = {
        "rows": int(len(frame)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "mlogloss": float(log_loss(y_true, probs, labels=label_ids)),
        "predicted_continuation_rows": int(continuation_mask.sum()),
        "predicted_continuation_rate_pct": _safe_pct(continuation_mask),
        "actual_continuation_rows": int(np.sum(y_true == CONTINUATION_LABEL_ID)),
        "actual_continuation_rate_pct": _safe_pct(y_true == CONTINUATION_LABEL_ID),
        "continuation_precision": float(precision[CONTINUATION_LABEL_ID]),
        "continuation_recall": float(recall[CONTINUATION_LABEL_ID]),
        "continuation_f1": float(f1_vals[CONTINUATION_LABEL_ID]),
        "per_class": {},
    }
    for idx, label_id in enumerate(label_ids):
        metrics["per_class"][str(label_id)] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1_vals[idx]),
            "support": int(support[idx]),
        }

    if not continuation_rows.empty:
        metrics["predicted_continuation_hit_1p5x_session_pct"] = _safe_pct(
            continuation_rows["hit_1p5x_session"].astype(bool).to_numpy()
        )
        metrics["predicted_continuation_hit_2p0x_session_pct"] = _safe_pct(
            continuation_rows["hit_2p0x_session"].astype(bool).to_numpy()
        )
        metrics["predicted_continuation_mae_15m_median_pct"] = float(
            pd.to_numeric(continuation_rows["future_min_return_15m_pct"], errors="coerce").median()
        )
        metrics["predicted_continuation_prob_mean"] = float(
            np.mean(probs[continuation_mask, CONTINUATION_LABEL_ID])
        )
    else:
        metrics["predicted_continuation_hit_1p5x_session_pct"] = None
        metrics["predicted_continuation_hit_2p0x_session_pct"] = None
        metrics["predicted_continuation_mae_15m_median_pct"] = None
        metrics["predicted_continuation_prob_mean"] = None
    return metrics


def train_bottom_state_model(
    *,
    name: str,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str,
    interaction_constraints: Sequence[Sequence[int]],
    route_buckets: Sequence[str] = (),
    params_override: Optional[Mapping[str, Any]] = None,
) -> TrainedBottomStateModel:
    X_train, y_train = _extract_xy(train_frame, feature_columns, target_column)
    X_val, y_val = _extract_xy(val_frame, feature_columns, target_column)
    X_test, y_test = _extract_xy(test_frame, feature_columns, target_column)
    if len(np.unique(y_train)) < 2:
        raise RuntimeError(f"{name}: training split has fewer than two classes")

    params = _xgb_params(num_class=4, interaction_constraints=interaction_constraints, overrides=params_override)
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train,
        y_train,
        sample_weight=_sample_weights_for_multiclass(y_train),
        eval_set=[(X_val, y_val)],
        sample_weight_eval_set=[_sample_weights_for_multiclass(y_val)],
        verbose=False,
    )
    probs = model.predict_proba(X_test)
    preds = np.argmax(probs, axis=1).astype(np.int32)
    metrics_test = evaluate_bottom_state_predictions(
        test_frame,
        probs=probs,
        preds=preds,
        target_column=target_column,
    )
    booster = model.get_booster()
    return TrainedBottomStateModel(
        name=str(name),
        model=model,
        feature_columns=[str(col) for col in feature_columns],
        route_buckets=tuple(str(bucket) for bucket in route_buckets),
        train_rows=int(len(train_frame)),
        val_rows=int(len(val_frame)),
        test_rows=int(len(test_frame)),
        class_counts_train=_class_count_map(y_train),
        metrics_test=metrics_test,
        feature_importance_gain_top=_normalized_gain_importance(booster, feature_columns),
        shap_top_abs=_shap_top_abs(booster, X_test, feature_columns),
    )


def route_split_ensemble_predictions(
    test_frame: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    target_column: str,
    split_models: Mapping[str, TrainedBottomStateModel],
) -> Dict[str, Any]:
    if test_frame.empty:
        raise RuntimeError("Cannot route empty test frame")
    model_by_bucket: Dict[str, TrainedBottomStateModel] = {}
    for model in split_models.values():
        for bucket in model.route_buckets:
            model_by_bucket[str(bucket)] = model

    probs = np.zeros((len(test_frame), 4), dtype=np.float32)
    filled = np.zeros(len(test_frame), dtype=bool)
    route_counts: Dict[str, int] = {}
    for bucket, model in model_by_bucket.items():
        mask = test_frame["expiry_bucket"].astype(str).eq(str(bucket)).to_numpy()
        if not np.any(mask):
            continue
        X_bucket, _y_bucket = _extract_xy(test_frame.loc[mask], feature_columns, target_column)
        probs[mask] = model.model.predict_proba(X_bucket)
        filled[mask] = True
        route_counts[str(bucket)] = int(mask.sum())

    unfilled = int(np.sum(~filled))
    if unfilled > 0:
        raise RuntimeError(f"Split ensemble missing routes for {unfilled} test rows")

    preds = np.argmax(probs, axis=1).astype(np.int32)
    metrics = evaluate_bottom_state_predictions(
        test_frame,
        probs=probs,
        preds=preds,
        target_column=target_column,
    )
    metrics["route_counts"] = route_counts
    return {
        "metrics": metrics,
        "probs": probs,
        "preds": preds,
    }


def _strategy_rank_key(metrics: Mapping[str, Any]) -> Tuple[float, float, float, float, float, float]:
    return (
        float(metrics.get("predicted_continuation_hit_1p5x_session_pct") or -1.0),
        float(metrics.get("predicted_continuation_hit_2p0x_session_pct") or -1.0),
        float(metrics.get("continuation_precision") or -1.0),
        float(metrics.get("continuation_recall") or -1.0),
        float(metrics.get("macro_f1") or -1.0),
        float(metrics.get("predicted_continuation_mae_15m_median_pct") or -10_000.0),
    )


def _persist_model_run(
    *,
    run_dir: Path,
    model_bundle: TrainedBottomStateModel,
) -> Dict[str, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "model.json"
    feature_path = run_dir / "feature_columns.json"
    meta_path = run_dir / "meta.json"
    model_bundle.model.save_model(str(model_path))
    feature_path.write_text(json.dumps(model_bundle.feature_columns, indent=2), encoding="utf-8")
    meta_payload = {
        "name": model_bundle.name,
        "generated_at": _now_iso(),
        "route_buckets": list(model_bundle.route_buckets),
        "train_rows": model_bundle.train_rows,
        "val_rows": model_bundle.val_rows,
        "test_rows": model_bundle.test_rows,
        "class_counts_train": model_bundle.class_counts_train,
        "metrics_test": model_bundle.metrics_test,
        "feature_importance_gain_top": model_bundle.feature_importance_gain_top,
        "shap_top_abs": model_bundle.shap_top_abs,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2, default=_json_default), encoding="utf-8")
    return {
        "model": str(model_path.resolve()),
        "feature_columns": str(feature_path.resolve()),
        "meta": str(meta_path.resolve()),
    }


def train_bottom_state_meta_v1(
    *,
    parquet_path: Path,
    manifest_path: Path,
    model_root: Path = DEFAULT_MODEL_ROOT,
    log_dir: Path = LOGS_DIR,
    artifact_dir: Path = ARTIFACTS_DIR,
    params_override: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    manifest = _load_json(manifest_path)
    frame = load_bottom_state_frame(parquet_path)
    prepared = prepare_model_frame(frame, manifest)
    split_cfg = manifest.get("split_recommendation") or {}
    split_frames = split_frame_time_ordered(
        prepared,
        minimum_holdout_days=int(split_cfg.get("minimum_holdout_days") or 20),
    )

    feature_columns = [str(col) for col in manifest.get("training_feature_columns") or []]
    target_column = str((manifest.get("target_profiles") or {}).get("primary", {}).get("target_column") or "bottom_state_label_id_v1")
    interaction_indices = list((manifest.get("interaction_constraints_indices") or {}).values())

    pooled_model = train_bottom_state_model(
        name="pooled_multiclass",
        train_frame=split_frames["train"],
        val_frame=split_frames["val"],
        test_frame=split_frames["test"],
        feature_columns=feature_columns,
        target_column=target_column,
        interaction_constraints=interaction_indices,
        params_override=params_override,
    )

    split_models: Dict[str, TrainedBottomStateModel] = {}
    split_test_metrics: Dict[str, Any] = {}
    for profile_name, buckets in PROFILE_ROUTE_BUCKETS.items():
        train_slice = split_frames["train"].loc[split_frames["train"]["expiry_bucket"].astype(str).isin(buckets)].copy()
        val_slice = split_frames["val"].loc[split_frames["val"]["expiry_bucket"].astype(str).isin(buckets)].copy()
        test_slice = split_frames["test"].loc[split_frames["test"]["expiry_bucket"].astype(str).isin(buckets)].copy()
        if train_slice.empty or val_slice.empty or test_slice.empty:
            continue
        split_model = train_bottom_state_model(
            name=profile_name,
            train_frame=train_slice,
            val_frame=val_slice,
            test_frame=test_slice,
            feature_columns=feature_columns,
            target_column=target_column,
            interaction_constraints=interaction_indices,
            route_buckets=buckets,
            params_override=params_override,
        )
        split_models[profile_name] = split_model
        split_test_metrics[profile_name] = split_model.metrics_test

    split_ensemble = route_split_ensemble_predictions(
        split_frames["test"],
        feature_columns=feature_columns,
        target_column=target_column,
        split_models=split_models,
    )

    strategies = {
        "pooled_multiclass": pooled_model.metrics_test,
        "split_head_ensemble": split_ensemble["metrics"],
    }
    recommended_strategy = max(strategies.items(), key=lambda item: _strategy_rank_key(item[1]))[0]

    tag = _now_tag()
    run_root = model_root / f"run_{tag}"
    pooled_paths = _persist_model_run(run_dir=run_root / "pooled_multiclass", model_bundle=pooled_model)
    split_paths = {
        name: _persist_model_run(run_dir=run_root / name, model_bundle=model)
        for name, model in split_models.items()
    }

    report: Dict[str, Any] = {
        "generated_at": _now_iso(),
        "parquet_path": str(parquet_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "run_root": str(run_root.resolve()),
        "train_rows": int(len(split_frames["train"])),
        "val_rows": int(len(split_frames["val"])),
        "test_rows": int(len(split_frames["test"])),
        "train_dates": sorted({str(x) for x in split_frames["train"]["trade_date"]}),
        "val_dates": sorted({str(x) for x in split_frames["val"]["trade_date"]}),
        "test_dates": sorted({str(x) for x in split_frames["test"]["trade_date"]}),
        "strategy_compare": strategies,
        "recommended_strategy": recommended_strategy,
        "pooled_model": {
            "metrics_test": pooled_model.metrics_test,
            "class_counts_train": pooled_model.class_counts_train,
            "feature_importance_gain_top": pooled_model.feature_importance_gain_top,
            "shap_top_abs": pooled_model.shap_top_abs,
            "artifacts": pooled_paths,
        },
        "split_models": {
            name: {
                "route_buckets": list(model.route_buckets),
                "metrics_test": model.metrics_test,
                "class_counts_train": model.class_counts_train,
                "feature_importance_gain_top": model.feature_importance_gain_top,
                "shap_top_abs": model.shap_top_abs,
                "artifacts": split_paths[name],
            }
            for name, model in split_models.items()
        },
        "split_ensemble": {
            "metrics_test": split_ensemble["metrics"],
            "member_profiles": sorted(split_models),
        },
    }

    log_dir = Path(log_dir).expanduser().resolve()
    artifact_dir = Path(artifact_dir).expanduser().resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    versioned_json = log_dir / f"bottom_state_meta_v1_train_{tag}.json"
    latest_json = log_dir / "bottom_state_meta_v1_train_latest.json"
    versioned_md = log_dir / f"bottom_state_meta_v1_train_{tag}.md"
    latest_md = log_dir / "bottom_state_meta_v1_train_latest.md"
    blob = json.dumps(report, indent=2, default=_json_default)
    versioned_json.write_text(blob, encoding="utf-8")
    latest_json.write_text(blob, encoding="utf-8")

    lines: List[str] = []
    lines.append("# Bottom State Meta V1 Train")
    lines.append("")
    lines.append(f"- Generated: `{report['generated_at']}`")
    lines.append(f"- Parquet: `{report['parquet_path']}`")
    lines.append(f"- Manifest: `{report['manifest_path']}`")
    lines.append(f"- Recommended strategy: `{report['recommended_strategy']}`")
    lines.append("")
    lines.append("## Strategy Compare")
    for name, metrics in report["strategy_compare"].items():
        lines.append(
            f"- `{name}` macro_f1=`{metrics.get('macro_f1')}` "
            f"cont_precision=`{metrics.get('continuation_precision')}` "
            f"cont_recall=`{metrics.get('continuation_recall')}` "
            f"pred_cont_1.5x=`{metrics.get('predicted_continuation_hit_1p5x_session_pct')}` "
            f"pred_cont_2.0x=`{metrics.get('predicted_continuation_hit_2p0x_session_pct')}`"
        )
    lines.append("")
    lines.append("## Split Heads")
    for name, payload in report["split_models"].items():
        metrics = payload["metrics_test"]
        lines.append(
            f"- `{name}` buckets=`{payload.get('route_buckets')}` rows=`{metrics.get('rows')}` "
            f"macro_f1=`{metrics.get('macro_f1')}` cont_1.5x=`{metrics.get('predicted_continuation_hit_1p5x_session_pct')}`"
        )
    md_text = "\n".join(lines)
    versioned_md.write_text(md_text, encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    return {
        "report": report,
        "paths": {
            "report_json_latest": str(latest_json.resolve()),
            "report_json_versioned": str(versioned_json.resolve()),
            "report_md_latest": str(latest_md.resolve()),
            "report_md_versioned": str(versioned_md.resolve()),
        },
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train bottom_state_meta_v1 XGBoost research models.")
    ap.add_argument("--parquet-path", default=str(DEFAULT_PARQUET), help="Input parquet path")
    ap.add_argument("--manifest-path", default=str(DEFAULT_MANIFEST_PATH), help="Feature manifest path")
    ap.add_argument("--model-root", default=str(DEFAULT_MODEL_ROOT), help="Model output root")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    outputs = train_bottom_state_meta_v1(
        parquet_path=Path(str(args.parquet_path)).expanduser().resolve(),
        manifest_path=Path(str(args.manifest_path)).expanduser().resolve(),
        model_root=Path(str(args.model_root)).expanduser().resolve(),
    )
    print(json.dumps(outputs["paths"], ensure_ascii=True))


if __name__ == "__main__":
    main()
