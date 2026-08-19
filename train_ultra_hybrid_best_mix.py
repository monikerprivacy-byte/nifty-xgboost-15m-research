#!/usr/bin/env python3
"""
Train/deploy ultra-hybrid using segment-wise best mix from latest sandbox results.

Design goals:
- Keep deployment safe with full artifact backup.
- Allow per-segment/per-head strategy (train or keep old).
- Preserve predictor compatibility (shared segment schema + optional per-head schema split).
- Emit a compact before-vs-after comparison report.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error

from data_engine import DataEngine
from settings import DB_TABLE_NAME
from train_ultra_hybrid_fresh import (
    THRESH_OBJECTIVE,
    ULTRA_DIR,
    MANIFEST_PATH,
    apply_intraday_quality_filter,
    build_pair_frame,
    choose_threshold,
    ensure_feature_cols,
    load_manifest,
    load_raw_rows,
    load_segment_meta,
    resolve_feature_columns,
    resolve_spike_min_return_pct,
    segment_source,
    split_time_ordered,
)
from ultra_model_context import (
    attach_manifest_run_log,
    attach_training_context,
    build_training_context,
)
from utils.intraday_table_router import intraday_research_table

ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"


@dataclass
class HeadTrainConfig:
    params: Dict[str, Any]
    weighted: bool = False


def now_iso() -> str:
    return datetime.now().isoformat()


def _resolve_segment_filter() -> List[str]:
    """
    Optional env filter to retrain only selected segments.
    Example:
      ULTRA_BESTMIX_SEGMENTS=INTRADAY_INDEX_15M,EOD_INDEX,EOD_STOCKS
    """
    raw = str(os.getenv("ULTRA_BESTMIX_SEGMENTS", "") or "").strip()
    if not raw:
        return []
    out: List[str] = []
    for token in raw.split(","):
        key = str(token).strip().upper()
        if key and key not in out:
            out.append(key)
    return out


def json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    return str(obj)


def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def make_recent_weights(time_values: np.ndarray) -> np.ndarray:
    n = len(time_values)
    if n <= 1:
        return np.ones(n, dtype=np.float32)
    order = np.argsort(time_values)
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, num=n, dtype=np.float32)
    return np.where(ranks >= 0.80, 1.30, np.where(ranks >= 0.40, 1.00, 0.85)).astype(np.float32)


def load_candidate_params(report_path: Path, segment: str, candidate: str) -> Dict[str, Any]:
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    seg = (payload.get("segments", {}) or {}).get(segment, {}) or {}
    rows = list(seg.get("results", []) or [])
    for row in rows:
        if str(row.get("name")) == candidate:
            return dict(row.get("params") or {})
    raise RuntimeError(f"Candidate params not found: report={report_path}, segment={segment}, candidate={candidate}")


def head_gain_vector(model_path: Path, n_features: int) -> np.ndarray:
    vec = np.zeros(n_features, dtype=np.float64)
    if not model_path.exists():
        return vec
    booster = xgb.Booster()
    booster.load_model(str(model_path))
    raw = booster.get_score(importance_type="gain") or {}
    for k, v in raw.items():
        if not (isinstance(k, str) and k.startswith("f")):
            continue
        try:
            idx = int(k[1:])
            if 0 <= idx < n_features:
                vec[idx] = float(v)
        except Exception:
            continue
    return vec


def calc_pruned_features(seg_dir: Path, full_features: List[str], drop_pct: float = 0.12, drop_min: int = 6) -> List[str]:
    n = len(full_features)
    if n <= 8:
        return list(full_features)
    gain_sum = np.zeros(n, dtype=np.float64)
    for h in ("direction", "spike", "gain", "stop"):
        gain_sum += head_gain_vector(seg_dir / f"{h}_model.json", n)
    drop_n = max(int(drop_min), int(round(n * float(drop_pct))))
    drop_n = min(max(1, n - 1), drop_n)
    drop_idx = set(np.argsort(gain_sum)[:drop_n].tolist())
    return [c for i, c in enumerate(full_features) if i not in drop_idx]


def _sanitize_feature_cols(values: Any, fallback: List[str]) -> List[str]:
    out: List[str] = []
    for c in list(values or []):
        cc = str(c).strip()
        if cc and cc not in out:
            out.append(cc)
    return out if out else list(fallback)


def resolve_head_feature_overrides(
    selected_features: List[str],
    head_overrides: Any,
) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {
        "direction": list(selected_features),
        "spike": list(selected_features),
        "gain": list(selected_features),
        "stop": list(selected_features),
    }
    if not isinstance(head_overrides, dict):
        return out
    for head_name in ("direction", "spike", "gain", "stop"):
        if head_name in head_overrides:
            out[head_name] = _sanitize_feature_cols(head_overrides.get(head_name), selected_features)
    return out


def persist_head_feature_columns(
    seg_dir: Path,
    shared_feature_path: Path,
    head_feature_cols: Dict[str, List[str]],
) -> Dict[str, str]:
    shared_cols = [str(c) for c in list(joblib.load(shared_feature_path) or []) if str(c).strip()]
    if not shared_cols:
        shared_cols = [str(c) for c in list(head_feature_cols.get("direction") or []) if str(c).strip()]
        if shared_cols:
            joblib.dump(shared_cols, shared_feature_path)

    shared_rel = str(shared_feature_path.relative_to(ROOT))
    out: Dict[str, str] = {}
    for head_name in ("direction", "spike", "gain", "stop"):
        cols = _sanitize_feature_cols(head_feature_cols.get(head_name), shared_cols)
        if cols == shared_cols:
            out[head_name] = shared_rel
            stale = seg_dir / f"feature_columns_{head_name}.pkl"
            if stale.exists():
                stale.unlink()
            continue
        head_path = seg_dir / f"feature_columns_{head_name}.pkl"
        joblib.dump(cols, head_path)
        out[head_name] = str(head_path.relative_to(ROOT))
    return out


def load_head_feature_columns_for_eval(
    seg_dir: Path,
    meta_payload: Dict[str, Any],
    default_cols: List[str],
) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {
        "direction": list(default_cols),
        "spike": list(default_cols),
        "gain": list(default_cols),
        "stop": list(default_cols),
    }
    mapping = (meta_payload.get("head_feature_columns", {}) or {})
    if not isinstance(mapping, dict):
        return out

    for head_name in ("direction", "spike", "gain", "stop"):
        raw = mapping.get(head_name)
        cols: List[str] = []
        try:
            if isinstance(raw, (list, tuple)):
                cols = _sanitize_feature_cols(raw, default_cols)
            elif raw is not None and str(raw).strip():
                p = Path(str(raw).strip())
                candidates = [
                    p,
                    ROOT / p,
                    seg_dir / p.name,
                    seg_dir / f"feature_columns_{head_name}.pkl",
                ]
                for cand in candidates:
                    if cand.exists():
                        loaded = [str(c) for c in list(joblib.load(cand) or []) if str(c).strip()]
                        if loaded:
                            cols = loaded
                            break
        except Exception:
            cols = []
        if cols:
            out[head_name] = cols
    return out


def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    params: Dict[str, Any],
    threshold_grid: np.ndarray,
    objective: str,
    sample_weight: np.ndarray | None = None,
) -> Tuple[xgb.XGBClassifier, float, Dict[str, Any]]:
    cparams = copy.deepcopy(params or {})
    cparams.pop("early_stopping_rounds", None)
    cparams["objective"] = "binary:logistic"
    cparams["eval_metric"] = "logloss"
    cparams.setdefault("n_jobs", 4)
    cparams.setdefault("random_state", 42)
    cparams.setdefault("tree_method", "hist")
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    if pos > 0 and neg > 0:
        cparams["scale_pos_weight"] = float(neg / pos)

    model = xgb.XGBClassifier(**cparams)
    fit_kwargs: Dict[str, Any] = {"eval_set": [(X_val, y_val)], "verbose": False}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight
    model.fit(X_train, y_train, **fit_kwargs)

    val_proba = model.predict_proba(X_val)[:, 1]
    best_thr, val_acc, val_bal, val_obj = choose_threshold(
        y_true=y_val,
        proba=val_proba,
        grid=threshold_grid,
        objective=objective,
    )
    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= best_thr).astype(np.int32)
    metrics = {
        "val_accuracy": float(val_acc),
        "val_balanced_accuracy": float(val_bal),
        "val_threshold_objective_score": float(val_obj),
        "threshold_objective": str(objective),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "pos_train": float(np.mean(y_train)),
        "pos_test": float(np.mean(y_test)),
    }
    return model, float(best_thr), metrics


def train_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    params: Dict[str, Any],
    sample_weight: np.ndarray | None = None,
) -> Tuple[xgb.XGBRegressor, Dict[str, float]]:
    rparams = copy.deepcopy(params or {})
    rparams.pop("early_stopping_rounds", None)
    rparams.pop("scale_pos_weight", None)
    rparams["objective"] = "reg:squarederror"
    rparams["eval_metric"] = "rmse"
    rparams.setdefault("n_jobs", 4)
    rparams.setdefault("random_state", 42)
    rparams.setdefault("tree_method", "hist")

    model = xgb.XGBRegressor(**rparams)
    fit_kwargs: Dict[str, Any] = {"eval_set": [(X_val, y_val)], "verbose": False}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight
    model.fit(X_train, y_train, **fit_kwargs)
    pred = model.predict(X_test)
    return model, reg_metrics(y_test, pred)


def eval_head_models(
    test_df: pl.DataFrame,
    feature_cols: List[str],
    seg_dir: Path,
    direction_thr: float,
    spike_thr: float,
    head_feature_cols: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    base_cols = [str(c) for c in list(feature_cols or []) if str(c).strip()]
    if not base_cols:
        raise RuntimeError("eval_head_models: empty feature_cols")
    required_heads = ("gain", "stop", "direction", "spike")
    head_cols_map: Dict[str, List[str]] = {}
    for head_name in required_heads:
        cols = []
        if isinstance(head_feature_cols, dict):
            cols = [str(c) for c in list(head_feature_cols.get(head_name) or []) if str(c).strip()]
        if not cols:
            cols = list(base_cols)
        head_cols_map[head_name] = cols

    df = test_df
    seen: set[Tuple[str, ...]] = set()
    for head_name in required_heads:
        cols = tuple(head_cols_map[head_name])
        if cols in seen:
            continue
        seen.add(cols)
        df = ensure_feature_cols(df, list(cols))

    matrix_cache: Dict[Tuple[str, ...], np.ndarray] = {}
    for cols in seen:
        matrix_cache[cols] = df.select(list(cols)).to_numpy().astype(np.float32)

    y_dir = df["y_direction"].to_numpy().astype(np.int32)
    y_spk = df["y_spike"].to_numpy().astype(np.int32)
    y_gain = df["y_gain"].to_numpy().astype(np.float32)
    y_stop = df["y_stop"].to_numpy().astype(np.float32)

    mdl_gain = xgb.XGBRegressor()
    mdl_gain.load_model(str(seg_dir / "gain_model.json"))
    mdl_stop = xgb.XGBRegressor()
    mdl_stop.load_model(str(seg_dir / "stop_model.json"))
    mdl_dir = xgb.XGBClassifier()
    mdl_dir.load_model(str(seg_dir / "direction_model.json"))
    mdl_spk = xgb.XGBClassifier()
    mdl_spk.load_model(str(seg_dir / "spike_model.json"))

    X_gain = matrix_cache[tuple(head_cols_map["gain"])]
    X_stop = matrix_cache[tuple(head_cols_map["stop"])]
    X_dir = matrix_cache[tuple(head_cols_map["direction"])]
    X_spk = matrix_cache[tuple(head_cols_map["spike"])]

    pred_gain = mdl_gain.predict(X_gain)
    pred_stop = mdl_stop.predict(X_stop)
    proba_dir = mdl_dir.predict_proba(X_dir)[:, 1]
    proba_spk = mdl_spk.predict_proba(X_spk)[:, 1]
    pred_dir = (proba_dir >= float(direction_thr)).astype(np.int32)
    pred_spk = (proba_spk >= float(spike_thr)).astype(np.int32)

    g = reg_metrics(y_gain, pred_gain)
    s = reg_metrics(y_stop, pred_stop)
    d_bal = float(balanced_accuracy_score(y_dir, pred_dir))
    d_f1 = float(f1_score(y_dir, pred_dir, zero_division=0))
    p_bal = float(balanced_accuracy_score(y_spk, pred_spk))
    p_f1 = float(f1_score(y_spk, pred_spk, zero_division=0))
    class_score = 0.5 * ((0.7 * d_bal + 0.3 * d_f1) + (0.65 * p_bal + 0.35 * p_f1))
    return {
        "direction_balanced_accuracy": d_bal,
        "direction_f1": d_f1,
        "spike_balanced_accuracy": p_bal,
        "spike_f1": p_f1,
        "class_score": float(class_score),
        "gain_rmse": float(g["rmse"]),
        "gain_mae": float(g["mae"]),
        "stop_rmse": float(s["rmse"]),
        "stop_mae": float(s["mae"]),
        "combined_rmse": float(g["rmse"] + s["rmse"]),
        "combined_mae": float(g["mae"] + s["mae"]),
    }


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"best_mix_{run_ts}"
    run_type = "best_mix_deploy"
    backup_dir = LOGS_DIR / f"ultra_bestmix_backup_{run_ts}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    intraday_smoke = ROOT / "logs" / "ultra_intraday_smoke_compare_latest.json"
    eod_smoke = ROOT / "logs" / "ultra_eod_smoke_compare_latest.json"
    if not intraday_smoke.exists() or not eod_smoke.exists():
        raise RuntimeError("Smoke compare reports missing. Run smoke compares first.")

    # Candidate params from latest smoke reports.
    p_intra_idx_noise = load_candidate_params(intraday_smoke, "INTRADAY_INDEX_15M", "noise_pruned_midlr")
    p_intra_stk_recent = load_candidate_params(intraday_smoke, "INTRADAY_STOCKS_15M", "recent_weighted_lowlr")
    p_eod_idx_noise = load_candidate_params(eod_smoke, "EOD_INDEX", "noise_pruned_midlr")
    p_eod_stk_recent = load_candidate_params(eod_smoke, "EOD_STOCKS", "recent_weighted_lowlr")
    p_eod_stk_baseline = load_candidate_params(eod_smoke, "EOD_STOCKS", "baseline_full")

    # Segment deployment matrix.
    # None => keep current head as-is.
    segment_plan: Dict[str, Dict[str, Any]] = {
        "INTRADAY_INDEX_15M": {
            "feature_mode": "pruned",
            "head_cfg": {
                "direction": HeadTrainConfig(params=p_intra_idx_noise, weighted=False),
                "spike": HeadTrainConfig(params=p_intra_idx_noise, weighted=False),
                "gain": HeadTrainConfig(params=p_intra_idx_noise, weighted=False),
                "stop": HeadTrainConfig(params=p_intra_idx_noise, weighted=False),
            },
        },
        "INTRADAY_STOCKS_15M": {
            "feature_mode": "full",
            "head_cfg": {
                "direction": HeadTrainConfig(params=p_intra_stk_recent, weighted=True),
                "spike": HeadTrainConfig(params=p_intra_stk_recent, weighted=True),
                "gain": None,
                "stop": None,
            },
        },
        "EOD_INDEX": {
            "feature_mode": "pruned",
            "head_cfg": {
                "direction": HeadTrainConfig(params=p_eod_idx_noise, weighted=False),
                "spike": HeadTrainConfig(params=p_eod_idx_noise, weighted=False),
                "gain": HeadTrainConfig(params=p_eod_idx_noise, weighted=False),
                "stop": HeadTrainConfig(params=p_eod_idx_noise, weighted=False),
            },
        },
        "EOD_STOCKS": {
            "feature_mode": "full",
            "head_cfg": {
                "direction": HeadTrainConfig(params=p_eod_stk_recent, weighted=True),
                "spike": None,  # keep old spike to avoid observed spike-bal regression
                "gain": HeadTrainConfig(params=p_eod_stk_baseline, weighted=False),
                "stop": HeadTrainConfig(params=p_eod_stk_baseline, weighted=False),
            },
        },
    }

    seg_filter = _resolve_segment_filter()
    if seg_filter:
        segment_plan = {k: v for k, v in segment_plan.items() if k in set(seg_filter)}
        if not segment_plan:
            raise RuntimeError(
                "ULTRA_BESTMIX_SEGMENTS filter removed all segments. "
                f"Requested={seg_filter}"
            )
        run_type = "best_mix_deploy_partial"
        print(f"[bestmix] segment filter active: {','.join(segment_plan.keys())}")

    manifest = load_manifest()
    segments_payload = manifest.get("segments", {}) or {}
    if not isinstance(segments_payload, dict):
        raise RuntimeError("Invalid ultra-hybrid manifest payload")

    report: Dict[str, Any] = {
        "run_started": now_iso(),
        "backup_dir": str(backup_dir),
        "segments": {},
    }
    segment_contexts: Dict[str, Dict[str, Any]] = {}

    # Global backup.
    shutil.copy2(MANIFEST_PATH, backup_dir / "ultra_hybrid_manifest_before.json")
    for seg_key in segment_plan.keys():
        seg_dir = ULTRA_DIR / seg_key.lower()
        seg_backup = backup_dir / seg_key.lower()
        seg_backup.mkdir(parents=True, exist_ok=True)
        for fn in (
            "direction_model.json",
            "gain_model.json",
            "stop_model.json",
            "spike_model.json",
            "meta.json",
            "feature_columns.pkl",
            "feature_columns_direction.pkl",
            "feature_columns_spike.pkl",
            "feature_columns_gain.pkl",
            "feature_columns_stop.pkl",
        ):
            src = seg_dir / fn
            if src.exists():
                shutil.copy2(src, seg_backup / fn)

    base_features = list(DataEngine().get_feature_columns())

    for seg_key, cfg in segment_plan.items():
        seg_dir = ULTRA_DIR / seg_key.lower()
        seg_meta = load_segment_meta(seg_dir)
        seg_cfg = segments_payload.get(seg_key, {}) or {}
        src_type = segment_source(seg_key, seg_meta)
        table = intraday_research_table() if src_type.startswith("INTRA") else DB_TABLE_NAME
        symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
        if not symbols:
            raise RuntimeError(f"{seg_key}: no symbols in meta")

        feature_path = seg_dir / "feature_columns.pkl"
        full_features = resolve_feature_columns(seg_key, src_type, base_features, feature_path)
        selected_features = list(full_features)
        if str(cfg.get("feature_mode", "full")).lower() == "pruned":
            selected_features = calc_pruned_features(seg_dir, full_features, drop_pct=0.12, drop_min=6)
        head_feature_cols = resolve_head_feature_overrides(
            selected_features=selected_features,
            head_overrides=cfg.get("head_feature_overrides", {}),
        )

        # Data preparation.
        df_raw = load_raw_rows(table, symbols)
        df_raw = apply_intraday_quality_filter(df_raw, seg_key)
        if df_raw.is_empty():
            raise RuntimeError(f"{seg_key}: raw data empty")

        de = DataEngine()
        df_feat = de.engineer_all_features(df_raw)
        if df_feat.is_empty():
            raise RuntimeError(f"{seg_key}: feature engineering empty")

        time_col = "ts" if ("ts" in df_feat.columns and bool(df_feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
        forward_bars = int(seg_meta.get("forward_bars", 2) or 2)
        spike_min_return_pct = resolve_spike_min_return_pct(
            seg_key,
            src_type,
            float((seg_meta.get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 0.6 if src_type.startswith("INTRA") else 1.2)),
        )

        df_pair = build_pair_frame(
            df_feat=df_feat,
            base_features=base_features,
            time_col=time_col,
            forward_bars=forward_bars,
            spike_min_return_pct=spike_min_return_pct,
        )
        if df_pair.is_empty():
            raise RuntimeError(f"{seg_key}: pair frame empty")
        for cols in list(head_feature_cols.values()):
            df_pair = ensure_feature_cols(df_pair, cols)
        df_pair = ensure_feature_cols(df_pair, selected_features)
        train_df, val_df, test_df = split_time_ordered(df_pair, time_col)
        if train_df.is_empty() or val_df.is_empty() or test_df.is_empty():
            raise RuntimeError(f"{seg_key}: split invalid")

        matrix_cache: Dict[Tuple[str, Tuple[str, ...]], np.ndarray] = {}

        def _matrix(split_key: str, cols: List[str]) -> np.ndarray:
            key = (split_key, tuple(cols))
            if key in matrix_cache:
                return matrix_cache[key]
            src_df = train_df if split_key == "train" else val_df if split_key == "val" else test_df
            mat = src_df.select(cols).to_numpy().astype(np.float32)
            matrix_cache[key] = mat
            return mat

        y_train_dir = train_df["y_direction"].to_numpy().astype(np.int32)
        y_val_dir = val_df["y_direction"].to_numpy().astype(np.int32)
        y_test_dir = test_df["y_direction"].to_numpy().astype(np.int32)

        y_train_spk = train_df["y_spike"].to_numpy().astype(np.int32)
        y_val_spk = val_df["y_spike"].to_numpy().astype(np.int32)
        y_test_spk = test_df["y_spike"].to_numpy().astype(np.int32)

        y_train_gain = train_df["y_gain"].to_numpy().astype(np.float32)
        y_val_gain = val_df["y_gain"].to_numpy().astype(np.float32)
        y_test_gain = test_df["y_gain"].to_numpy().astype(np.float32)

        y_train_stop = train_df["y_stop"].to_numpy().astype(np.float32)
        y_val_stop = val_df["y_stop"].to_numpy().astype(np.float32)
        y_test_stop = test_df["y_stop"].to_numpy().astype(np.float32)

        w_recent = make_recent_weights(train_df.select(time_col).to_series().to_numpy())

        old_meta_path = backup_dir / seg_key.lower() / "meta.json"
        old_meta = json.loads(old_meta_path.read_text(encoding="utf-8")) if old_meta_path.exists() else {}
        old_thresholds = dict((old_meta.get("segment_thresholds", {}) or {}))
        if "direction" not in old_thresholds:
            old_thresholds["direction"] = float((old_meta.get("best", {}) or {}).get("threshold", 0.5))
        if "spike" not in old_thresholds:
            old_thresholds["spike"] = float((old_meta.get("head_metrics", {}) or {}).get("spike_threshold", 0.5))

        new_direction_thr = float(
            (seg_meta.get("segment_thresholds", {}) or {}).get(
                "direction",
                (seg_meta.get("best", {}) or {}).get("threshold", 0.5),
            )
        )
        new_spike_thr = float(
            (seg_meta.get("segment_thresholds", {}) or {}).get(
                "spike",
                (seg_meta.get("head_metrics", {}) or {}).get("spike_threshold", 0.5),
            )
        )
        head_metrics = dict(seg_meta.get("head_metrics", {}) or {})
        best_payload = dict(seg_meta.get("best", {}) or {})
        trained_heads: List[str] = []

        head_cfg: Dict[str, HeadTrainConfig | None] = dict(cfg.get("head_cfg", {}) or {})

        # direction
        c = head_cfg.get("direction")
        if c is not None:
            dir_cols = list(head_feature_cols.get("direction") or selected_features)
            mdl, thr, met = train_classifier(
                X_train=_matrix("train", dir_cols),
                y_train=y_train_dir,
                X_val=_matrix("val", dir_cols),
                y_val=y_val_dir,
                X_test=_matrix("test", dir_cols),
                y_test=y_test_dir,
                params=dict(c.params),
                threshold_grid=np.arange(0.35, 0.81, 0.01, dtype=np.float32),
                objective=THRESH_OBJECTIVE,
                sample_weight=w_recent if bool(c.weighted) else None,
            )
            mdl.save_model(str(seg_dir / "direction_model.json"))
            new_direction_thr = float(thr)
            best_payload = {
                "params": dict(c.params),
                "threshold": float(thr),
                "val_accuracy": float(met["val_accuracy"]),
                "val_threshold_objective_score": float(met["val_threshold_objective_score"]),
                "threshold_objective": str(met["threshold_objective"]),
                "test_accuracy": float(met["test_accuracy"]),
                "test_balanced_accuracy": float(met["test_balanced_accuracy"]),
                "pos_train": float(met["pos_train"]),
                "pos_test": float(met["pos_test"]),
            }
            trained_heads.append("direction")

        # spike
        c = head_cfg.get("spike")
        if c is not None:
            spk_cols = list(head_feature_cols.get("spike") or selected_features)
            mdl, thr, met = train_classifier(
                X_train=_matrix("train", spk_cols),
                y_train=y_train_spk,
                X_val=_matrix("val", spk_cols),
                y_val=y_val_spk,
                X_test=_matrix("test", spk_cols),
                y_test=y_test_spk,
                params=dict(c.params),
                threshold_grid=np.arange(0.20, 0.91, 0.01, dtype=np.float32),
                objective=THRESH_OBJECTIVE,
                sample_weight=w_recent if bool(c.weighted) else None,
            )
            mdl.save_model(str(seg_dir / "spike_model.json"))
            new_spike_thr = float(thr)
            head_metrics["spike_accuracy"] = float(met["test_accuracy"])
            head_metrics["spike_balanced_accuracy"] = float(met["test_balanced_accuracy"])
            head_metrics["spike_label_min_return_pct"] = float(spike_min_return_pct)
            head_metrics["spike_threshold"] = float(thr)
            head_metrics["spike_threshold_objective"] = str(met["threshold_objective"])
            head_metrics["spike_val_threshold_objective_score"] = float(met["val_threshold_objective_score"])
            trained_heads.append("spike")

        # gain
        c = head_cfg.get("gain")
        if c is not None:
            gain_cols = list(head_feature_cols.get("gain") or selected_features)
            mdl, met = train_regressor(
                X_train=_matrix("train", gain_cols),
                y_train=y_train_gain,
                X_val=_matrix("val", gain_cols),
                y_val=y_val_gain,
                X_test=_matrix("test", gain_cols),
                y_test=y_test_gain,
                params=dict(c.params),
                sample_weight=w_recent if bool(c.weighted) else None,
            )
            mdl.save_model(str(seg_dir / "gain_model.json"))
            head_metrics["gain_rmse"] = float(met["rmse"])
            head_metrics["gain_mae"] = float(met["mae"])
            trained_heads.append("gain")

        # stop
        c = head_cfg.get("stop")
        if c is not None:
            stop_cols = list(head_feature_cols.get("stop") or selected_features)
            mdl, met = train_regressor(
                X_train=_matrix("train", stop_cols),
                y_train=y_train_stop,
                X_val=_matrix("val", stop_cols),
                y_val=y_val_stop,
                X_test=_matrix("test", stop_cols),
                y_test=y_test_stop,
                params=dict(c.params),
                sample_weight=w_recent if bool(c.weighted) else None,
            )
            mdl.save_model(str(seg_dir / "stop_model.json"))
            head_metrics["stop_rmse"] = float(met["rmse"])
            head_metrics["stop_mae"] = float(met["mae"])
            trained_heads.append("stop")

        # Keep old thresholds when corresponding head is intentionally untouched.
        if head_cfg.get("direction") is None:
            new_direction_thr = float(old_thresholds.get("direction", new_direction_thr))
        if head_cfg.get("spike") is None:
            new_spike_thr = float(old_thresholds.get("spike", new_spike_thr))
            old_hm = dict(old_meta.get("head_metrics", {}) or {})
            for k in ("spike_accuracy", "spike_balanced_accuracy", "spike_label_min_return_pct", "spike_threshold", "spike_threshold_objective", "spike_val_threshold_objective_score"):
                if k in old_hm:
                    head_metrics[k] = old_hm[k]

        # Persist feature columns used by predictor for this segment.
        joblib.dump(list(selected_features), feature_path)
        head_feature_paths = persist_head_feature_columns(
            seg_dir=seg_dir,
            shared_feature_path=feature_path,
            head_feature_cols=head_feature_cols,
        )

        seg_meta["source"] = src_type
        seg_meta["forward_bars"] = int(forward_bars)
        seg_meta["rows"] = {
            "raw": int(len(df_raw)),
            "features": int(len(df_feat)),
            "pair": int(len(df_pair)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        }
        split_enabled = any(list(head_feature_cols.get(h) or []) != list(selected_features) for h in ("direction", "spike", "gain", "stop"))
        ctx_notes = [
            f"trained_heads={','.join(trained_heads) if trained_heads else 'none'}",
            f"feature_schema_mode={'split' if split_enabled else 'shared'}",
        ]
        train_ctx = build_training_context(
            run_id=run_id,
            run_type=run_type,
            segment_key=seg_key,
            source=src_type,
            feature_mode=str(cfg.get("feature_mode", "full")),
            feature_count=int(len(selected_features)),
            time_col=time_col,
            df_raw=df_raw,
            df_pair=df_pair,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            rows=copy.deepcopy(seg_meta["rows"]),
            notes=ctx_notes,
        )
        seg_meta = attach_training_context(seg_meta, train_ctx, keep_history=20)
        segment_contexts[seg_key] = copy.deepcopy(seg_meta.get("training_context", {}))
        seg_meta["best"] = copy.deepcopy(best_payload)
        seg_meta["heads"] = {
            "gain": str((seg_dir / "gain_model.json").relative_to(ROOT)),
            "stop": str((seg_dir / "stop_model.json").relative_to(ROOT)),
            "spike": str((seg_dir / "spike_model.json").relative_to(ROOT)),
            "direction": str((seg_dir / "direction_model.json").relative_to(ROOT)),
        }
        seg_meta["feature_columns"] = str((seg_dir / "feature_columns.pkl").relative_to(ROOT))
        seg_meta["head_feature_columns"] = copy.deepcopy(head_feature_paths)
        seg_meta["head_metrics"] = copy.deepcopy(head_metrics)
        seg_meta["segment_thresholds"] = {
            "direction": float(new_direction_thr),
            "spike": float(new_spike_thr),
        }
        seg_meta["generated_at"] = now_iso()
        seg_meta["updated_at"] = now_iso()
        (seg_dir / "meta.json").write_text(json.dumps(seg_meta, indent=2, default=json_safe), encoding="utf-8")

        seg_cfg["params"] = copy.deepcopy(seg_meta.get("best", {}).get("params", {}))
        seg_cfg["threshold"] = float(seg_meta.get("segment_thresholds", {}).get("direction", 0.5))
        seg_cfg["feature_kept"] = int(len(selected_features))
        seg_cfg["model"] = str((seg_dir / "direction_model.json").relative_to(ROOT))
        seg_cfg["meta"] = str((seg_dir / "meta.json").relative_to(ROOT))
        seg_cfg["feature_columns"] = str((seg_dir / "feature_columns.pkl").relative_to(ROOT))
        seg_cfg["head_feature_columns"] = copy.deepcopy(head_feature_paths)
        seg_cfg["heads"] = copy.deepcopy(seg_meta["heads"])
        seg_cfg["segment_thresholds"] = copy.deepcopy(seg_meta["segment_thresholds"])
        seg_cfg["head_metrics"] = copy.deepcopy(seg_meta["head_metrics"])
        seg_cfg["training_context"] = copy.deepcopy(seg_meta.get("training_context", {}))
        if "val_accuracy" in (seg_meta.get("best", {}) or {}):
            seg_cfg["best_val_acc"] = float(seg_meta["best"]["val_accuracy"])
        if "test_accuracy" in (seg_meta.get("best", {}) or {}):
            seg_cfg["best_test_acc"] = float(seg_meta["best"]["test_accuracy"])
        if "test_balanced_accuracy" in (seg_meta.get("best", {}) or {}):
            seg_cfg["best_test_bal_acc"] = float(seg_meta["best"]["test_balanced_accuracy"])
        segments_payload[seg_key] = seg_cfg

        # Before/after evaluation on same split.
        old_seg_dir = backup_dir / seg_key.lower()
        old_feature_path = old_seg_dir / "feature_columns.pkl"
        old_features = list(joblib.load(old_feature_path)) if old_feature_path.exists() else list(selected_features)
        old_meta_eval = json.loads((old_seg_dir / "meta.json").read_text(encoding="utf-8")) if (old_seg_dir / "meta.json").exists() else {}
        old_head_feature_cols = load_head_feature_columns_for_eval(
            seg_dir=old_seg_dir,
            meta_payload=old_meta_eval,
            default_cols=old_features,
        )
        old_thr = dict((old_meta_eval.get("segment_thresholds", {}) or {}))
        old_thr.setdefault("direction", float((old_meta_eval.get("best", {}) or {}).get("threshold", 0.5)))
        old_thr.setdefault("spike", float((old_meta_eval.get("head_metrics", {}) or {}).get("spike_threshold", 0.5)))

        before_eval = eval_head_models(
            test_df=test_df,
            feature_cols=old_features,
            seg_dir=old_seg_dir,
            direction_thr=float(old_thr["direction"]),
            spike_thr=float(old_thr["spike"]),
            head_feature_cols=old_head_feature_cols,
        )
        after_eval = eval_head_models(
            test_df=test_df,
            feature_cols=selected_features,
            seg_dir=seg_dir,
            direction_thr=float(new_direction_thr),
            spike_thr=float(new_spike_thr),
            head_feature_cols=head_feature_cols,
        )

        report["segments"][seg_key] = {
            "feature_mode": str(cfg.get("feature_mode")),
            "feature_count_old": int(len(old_features)),
            "feature_count_new": int(len(selected_features)),
            "head_feature_count_new": {
                "direction": int(len(head_feature_cols.get("direction") or selected_features)),
                "spike": int(len(head_feature_cols.get("spike") or selected_features)),
                "gain": int(len(head_feature_cols.get("gain") or selected_features)),
                "stop": int(len(head_feature_cols.get("stop") or selected_features)),
            },
            "feature_schema_mode": "split" if split_enabled else "shared",
            "trained_heads": list(trained_heads),
            "rows": copy.deepcopy(seg_meta["rows"]),
            "before": before_eval,
            "after": after_eval,
            "delta_after_minus_before": {
                "class_score": float(after_eval["class_score"] - before_eval["class_score"]),
                "direction_balanced_accuracy": float(after_eval["direction_balanced_accuracy"] - before_eval["direction_balanced_accuracy"]),
                "spike_balanced_accuracy": float(after_eval["spike_balanced_accuracy"] - before_eval["spike_balanced_accuracy"]),
                "gain_rmse": float(after_eval["gain_rmse"] - before_eval["gain_rmse"]),
                "stop_rmse": float(after_eval["stop_rmse"] - before_eval["stop_rmse"]),
                "combined_rmse": float(after_eval["combined_rmse"] - before_eval["combined_rmse"]),
            },
        }

    manifest["segments"] = segments_payload
    manifest["updated_at"] = now_iso()
    manifest["best_mix_deploy_at"] = now_iso()
    manifest["best_mix_backup_dir"] = str(backup_dir)
    manifest = attach_manifest_run_log(
        manifest,
        run_id=run_id,
        run_type=run_type,
        segment_contexts=segment_contexts,
        keep_history=40,
    )
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, default=json_safe), encoding="utf-8")

    report["run_finished"] = now_iso()
    out_json = LOGS_DIR / f"ultra_bestmix_deploy_report_{run_ts}.json"
    out_latest = LOGS_DIR / "ultra_bestmix_deploy_report_latest.json"
    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    out_latest.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    md_lines: List[str] = [
        "# Ultra Best-Mix Deploy Report",
        "",
        f"- started: {report['run_started']}",
        f"- finished: {report['run_finished']}",
        f"- backup_dir: {report['backup_dir']}",
        "",
    ]
    for seg_key in ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M", "EOD_INDEX", "EOD_STOCKS"):
        seg = report["segments"].get(seg_key, {}) or {}
        b = seg.get("before", {}) or {}
        a = seg.get("after", {}) or {}
        d = seg.get("delta_after_minus_before", {}) or {}
        md_lines.extend(
            [
                f"## {seg_key}",
                f"- trained_heads: {', '.join(seg.get('trained_heads', [])) or 'none'}",
                f"- feature_count: {seg.get('feature_count_old')} -> {seg.get('feature_count_new')}",
                f"- class_score: {b.get('class_score', 0.0):.4f} -> {a.get('class_score', 0.0):.4f} (delta {d.get('class_score', 0.0):+.4f})",
                f"- combined_rmse(gain+stop): {b.get('combined_rmse', 0.0):.4f} -> {a.get('combined_rmse', 0.0):.4f} (delta {d.get('combined_rmse', 0.0):+.4f})",
                f"- direction_bal: {b.get('direction_balanced_accuracy', 0.0):.4f} -> {a.get('direction_balanced_accuracy', 0.0):.4f}",
                f"- spike_bal: {b.get('spike_balanced_accuracy', 0.0):.4f} -> {a.get('spike_balanced_accuracy', 0.0):.4f}",
                "",
            ]
        )
    out_md = LOGS_DIR / f"ultra_bestmix_deploy_report_{run_ts}.md"
    out_md.write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")

    print(f"BESTMIX_REPORT_JSON={out_json}")
    print(f"BESTMIX_REPORT_MD={out_md}")
    print(f"BESTMIX_BACKUP_DIR={backup_dir}")


if __name__ == "__main__":
    main()
