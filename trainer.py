"""
trainer.py - SMART PRODUCTION v11.0
====================================
Production-grade XGBoost trainer with:
✅ Early stopping for all models
✅ Time-series k-fold validation
✅ Adaptive spike class rebalancing
✅ Feature importance export
✅ Train/test gap monitoring
✅ Comprehensive logging
✅ Spike threshold computation (volatility-based)
✅ ATOMIC FILE WRITES (prevents corruption)
✅ JSON-SAFE SERIALIZATION (handles numpy types)
"""

import numpy as np
import polars as pl
import argparse
import sys
from pathlib import Path
import joblib
from typing import Dict, Tuple, Optional, List, Any
from loguru import logger
import json
from datetime import datetime, timedelta, date
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='.*pandas.*')

from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import roc_auc_score
import xgboost as xgb

from data_engine import DataEngine
from sequence_builder import build_flat_sequences
from db_manager import DatabaseManager
from utils.duckdb_readonly import open_read_connection
from utils.intraday_rollup import rollup_intraday_to_daily
from utils.intraday_table_router import intraday_research_table
from purged_cv import PurgedKFold, LeakageAudit
from focal_loss import focal_loss_objective
from triple_barrier import compute_triple_barrier_labels, get_dte_bucket
from settings import (
    XGB_TRAINING_CONFIG,
    TRIPLE_BARRIER_CONFIG,
    RANDOM_SEED,
    FLAT_FEATURE_DIM,
    SEQUENCE_FEATURE_DIM,
    SEQ_LEN,
    N_DE_FEATURES,
    MIN_EXPIRY_ROWS,
    ROLLING_WINDOWS,
    TARGET_CLIP,
    XGB_MODEL_PATHS,
    XGB_MODEL_PATHS_EOD,
    XGB_STACK_MODEL_PATHS,
    BEST_MODEL_PATH,
    DB_TABLE_NAME,
    SMART_STRATEGY_CONFIG,
    AUTO_ENTRY_OPTIMIZATION,
    TRAINING_PARTITION_COLS,
    RETRAIN_PROFILES,
    DUAL_SOURCE_MANIFEST_PATH,
    DUAL_SOURCE_ENSEMBLE_CONFIG,
    STACKING_ENSEMBLE_CONFIG,
    HYBRID_INTRADAY_EOD_CONFIG,
)

# Partition keys for partition-safe shifts
_PARTITION = ["symbol", "strike", "option_type", "expiry_date"]


def resolve_retrain_profile(profile_name: str) -> str:
    """
    Resolve a retrain profile name to an exact key in RETRAIN_PROFILES.

    The profile catalog uses verbose keys with parenthetical suffixes
    (e.g. "LAST_180D (Recommended)", "LAST_90D (Aggressive Drift Control)").
    CLI/cron invocations usually pass short names ("LAST_180D"). A naive
    exact lookup falls back to {} and silently disables features like
    dual_source_pipeline, which led to the EOD pass being skipped.

    Resolution order:
      1. Exact match (case-insensitive).
      2. Prefix match: any key that starts with ``profile_name`` (case-insensitive).
      3. Original (possibly None) value if nothing matches, so callers keep
         their existing fallback behaviour.
    """
    if profile_name is None:
        return profile_name
    name = str(profile_name).strip()
    if not name:
        return profile_name
    # 1. Exact match (case-insensitive)
    for key in RETRAIN_PROFILES.keys():
        if str(key).strip().lower() == name.lower():
            return key
    # 2. Prefix match (case-insensitive)
    for key in RETRAIN_PROFILES.keys():
        if str(key).strip().lower().startswith(name.lower()):
            return key
    # 3. No match -> return as-is (caller fallback applies)
    return profile_name


def make_json_safe(obj: Any) -> Any:
    """
    Recursively convert numpy types to native Python types for JSON serialization.
    
    Handles:
    - numpy.float32/float64 → float
    - numpy.int32/int64 → int
    - numpy.ndarray → list
    - numpy.bool_ → bool
    - datetime → isoformat string
    - dict → recursively process values
    - list → recursively process items
    """
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, datetime):
        return obj.isoformat()
    elif isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [make_json_safe(item) for item in obj]
    else:
        return obj


def atomic_json_write(data: Dict, filepath: Path) -> None:
    """
    Write JSON to file atomically to prevent corruption.
    
    Process:
    1. Convert all numpy types to JSON-safe types
    2. Write to temporary file
    3. Atomically replace original file
    
    This ensures that the file is never left in a partially written state,
    which would cause JSONDecodeError when loading.
    """
    # Ensure data is JSON-safe
    safe_data = make_json_safe(data)
    
    # Write to temp file first
    temp_path = filepath.with_suffix('.tmp')
    
    try:
        with open(temp_path, 'w') as f:
            json.dump(safe_data, f, indent=2)
        
        # Atomic replace
        temp_path.replace(filepath)
        logger.info(f"✅ Safely wrote metadata to: {filepath}")
        
    except Exception as e:
        logger.error(f"❌ Failed to write metadata: {e}")
        if temp_path.exists():
            temp_path.unlink()
        raise


class XGBTrainer:
    """
    Production-grade XGBoost trainer with advanced features.
    """
    
    def __init__(
        self,
        seq_len: Optional[int] = None,
        forward_window: Optional[int] = None,
        test_size: Optional[float] = None,
        random_state: Optional[int] = None,
        model_paths: Optional[Dict[str, str]] = None,
    ):
        self.seq_len = seq_len if seq_len is not None else XGB_TRAINING_CONFIG.get('seq_len', SEQ_LEN)
        self.forward_window = forward_window if forward_window is not None else \
            XGB_TRAINING_CONFIG['forward_window']
        self.intraday_rollup_config = dict(XGB_TRAINING_CONFIG.get("intraday_rollup", {}) or {})
        self.effective_forward_window = int(self.forward_window)
        self._intraday_rollup_applied = False
        self.test_size = test_size if test_size is not None else \
            (1.0 - XGB_TRAINING_CONFIG['train_split'])
        self.random_state = random_state if random_state is not None else RANDOM_SEED
        
        self.flat_dim = FLAT_FEATURE_DIM
        self.sequence_feature_dim = SEQUENCE_FEATURE_DIM
        self.n_de_features = N_DE_FEATURES
        
        self.data_engine = DataEngine()
        self.feature_columns = self.data_engine.get_feature_columns()
        self.db = DatabaseManager()
        self.scaler = StandardScaler()
        self.models: Dict = {}
        self.feature_importances: Dict = {}
        self.head_feature_columns: Dict[str, List[str]] = {}
        self.training_diagnostics: Dict[str, Any] = {}
        self.stacking_artifacts: Dict[str, Any] = {}
        self.model_paths: Dict[str, str] = dict(model_paths or XGB_MODEL_PATHS)
        
        logger.info("=" * 80)
        logger.info("XGBTrainer v11.0 - SMART PRODUCTION")
        logger.info("=" * 80)
        logger.info(f"  Sequence length: {self.seq_len}")
        logger.info(f"  Forward window: {self.forward_window}")
        logger.info(f"  Features per day: {self.n_de_features}")
        logger.info(f"  Early stopping: {XGB_TRAINING_CONFIG.get('early_stopping_rounds', 'OFF')}")
        logger.info(f"  Time-series CV: {XGB_TRAINING_CONFIG.get('use_time_series_cv', False)}")
        logger.info("=" * 80)

    @staticmethod
    def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true = np.asarray(y_true).astype(int)
        y_pred = np.asarray(y_pred).astype(int)
        pos_mask = y_true == 1
        neg_mask = y_true == 0
        tpr = float(np.mean(y_pred[pos_mask] == 1)) if np.any(pos_mask) else 0.0
        tnr = float(np.mean(y_pred[neg_mask] == 0)) if np.any(neg_mask) else 0.0
        return (tpr + tnr) / 2.0

    @staticmethod
    def _compute_scale_pos_weight(y: np.ndarray) -> float:
        y = np.asarray(y).astype(int)
        pos = float(np.sum(y == 1))
        neg = float(np.sum(y == 0))
        if pos <= 0:
            return 1.0
        return max(1.0, neg / pos)

    @staticmethod
    def _f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true = np.asarray(y_true).astype(int)
        y_pred = np.asarray(y_pred).astype(int)
        tp = float(np.sum((y_true == 1) & (y_pred == 1)))
        fp = float(np.sum((y_true == 0) & (y_pred == 1)))
        fn = float(np.sum((y_true == 1) & (y_pred == 0)))
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        return (2.0 * precision * recall) / (precision + recall + 1e-9)

    @staticmethod
    def _resolve_ttm_head_config() -> Dict[str, Any]:
        raw = dict(XGB_TRAINING_CONFIG.get("ttm_head", {}) or {})
        soft_raw = dict(raw.get("soft_prune", {}) or {})
        xgb_raw = dict(raw.get("xgb_params", {}) or {})

        cfg: Dict[str, Any] = {
            "enabled": bool(raw.get("enabled", False)),
            "primary_target": str(raw.get("primary_target", "ttm_2")).strip().lower(),
            "secondary_targets": [str(x).strip().lower() for x in (raw.get("secondary_targets", []) or []) if str(x).strip()],
            "objective": str(raw.get("objective", "binary:logistic")).strip(),
            "eval_metric": str(raw.get("eval_metric", XGB_TRAINING_CONFIG.get("classifier_eval_metric", "logloss"))).strip(),
            "head_weight_vs_direction": float(raw.get("head_weight_vs_direction", 0.75)),
            "class_weight": bool(raw.get("class_weight", True)),
            "scale_pos_weight_min_apply": float(raw.get("scale_pos_weight_min_apply", 1.05)),
            "scale_pos_weight_cap": float(raw.get("scale_pos_weight_cap", 6.0)),
            "optimize_threshold": bool(raw.get("optimize_threshold", True)),
            "threshold_metric": str(raw.get("threshold_metric", "balanced_accuracy")).strip().lower(),
            "early_stopping_rounds": int(raw.get("early_stopping_rounds", XGB_TRAINING_CONFIG.get("early_stopping_rounds", 120))),
            "xgb_params": xgb_raw,
            "gating_mode": str(raw.get("gating_mode", "STANDARD")).strip().upper(),
            "sniper_ttm_weight": float(raw.get("sniper_ttm_weight", 0.70)),
            "soft_prune": {
                "enabled": bool(soft_raw.get("enabled", True)),
                "min_features": int(soft_raw.get("min_features", 55)),
                "max_features": int(soft_raw.get("max_features", 70)),
                "target_features": int(soft_raw.get("target_features", 64)),
                "keywords": [str(x).strip().lower() for x in (soft_raw.get("keywords", []) or []) if str(x).strip()],
                "priority_features": [str(x).strip() for x in (soft_raw.get("priority_features", []) or []) if str(x).strip()],
            },
        }

        if cfg["gating_mode"] not in {"STANDARD", "SNIPER"}:
            cfg["gating_mode"] = "STANDARD"
        cfg["head_weight_vs_direction"] = min(2.0, max(0.10, cfg["head_weight_vs_direction"]))
        cfg["sniper_ttm_weight"] = min(2.0, max(0.10, cfg["sniper_ttm_weight"]))
        cfg["scale_pos_weight_min_apply"] = max(1.0, cfg["scale_pos_weight_min_apply"])
        cfg["scale_pos_weight_cap"] = max(1.0, cfg["scale_pos_weight_cap"])
        cfg["threshold_metric"] = cfg["threshold_metric"] if cfg["threshold_metric"] in {"accuracy", "balanced_accuracy", "f1"} else "balanced_accuracy"

        soft_cfg = cfg["soft_prune"]
        soft_cfg["min_features"] = max(1, int(soft_cfg["min_features"]))
        soft_cfg["max_features"] = max(soft_cfg["min_features"], int(soft_cfg["max_features"]))
        soft_cfg["target_features"] = min(soft_cfg["max_features"], max(soft_cfg["min_features"], int(soft_cfg["target_features"])))
        return cfg

    def _extract_feature_importance_named(
        self,
        model: xgb.XGBModel,
        model_name: str,
        feature_names: List[str],
        top_k: int = 20,
    ) -> Dict[str, float]:
        importances = np.asarray(getattr(model, "feature_importances_", []), dtype=np.float32)
        if importances.size <= 0:
            return {}
        top_n = int(max(1, min(top_k, importances.size)))
        top_indices = np.argsort(importances)[-top_n:][::-1]
        out: Dict[str, float] = {}
        for idx in top_indices:
            idx_i = int(idx)
            if idx_i < len(feature_names):
                fname = feature_names[idx_i]
            else:
                fname = f"feature_{idx_i}"
            out[str(fname)] = float(importances[idx_i])
        logger.info(f"📊 {model_name} - Top 5 features:")
        for i, (feat, imp) in enumerate(list(out.items())[:5], 1):
            logger.info(f"  {i}. {feat:30s}: {imp:.4f}")
        return out

    def _build_ttm_feature_view(
        self,
        X_train: np.ndarray,
        X_val: np.ndarray,
        X_test: np.ndarray,
        ttm_cfg: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Build TTM-only feature view using soft prune over flattened sequence space.
        Selection policy:
          1) keep timing-centric base features (energy/compression/volatility/regime keywords),
          2) prioritize newest timesteps first,
          3) enforce target feature-budget bounds.
        """
        soft_cfg = dict(ttm_cfg.get("soft_prune", {}) or {})
        n_flat = int(X_train.shape[1])
        n_base = len(self.feature_columns)
        if n_flat <= 0 or n_base <= 0 or (n_flat % n_base != 0):
            idx = np.arange(n_flat, dtype=np.int32)
            names = [f"flat_{int(i)}" for i in idx]
            return X_train, X_val, X_test, idx, names

        seq_steps = n_flat // n_base
        soft_enabled = bool(soft_cfg.get("enabled", True))
        min_feat = int(max(1, soft_cfg.get("min_features", 55)))
        max_feat = int(max(min_feat, soft_cfg.get("max_features", 70)))
        target_feat = int(min(max_feat, max(min_feat, soft_cfg.get("target_features", 64))))

        keywords = [str(x).strip().lower() for x in (soft_cfg.get("keywords", []) or []) if str(x).strip()]
        priority_features = [str(x).strip().lower() for x in (soft_cfg.get("priority_features", []) or []) if str(x).strip()]

        if not soft_enabled:
            idx = np.arange(n_flat, dtype=np.int32)
            names = []
            for pos in idx:
                step = int(pos) // n_base
                fidx = int(pos) % n_base
                lag = seq_steps - 1 - step
                names.append(f"lag{lag:02d}_{self.feature_columns[fidx]}")
            return X_train, X_val, X_test, idx, names

        feature_cols_l = [str(c).lower() for c in self.feature_columns]
        priority_idx: List[int] = []
        for pf in priority_features:
            try:
                priority_idx.append(feature_cols_l.index(pf))
            except ValueError:
                continue

        candidate_idx: List[int] = []
        for i, f_name in enumerate(feature_cols_l):
            if i in priority_idx:
                candidate_idx.append(i)
                continue
            if any(k in f_name for k in keywords):
                candidate_idx.append(i)

        if not candidate_idx:
            candidate_idx = list(range(n_base))

        ordered_base_idx: List[int] = []
        seen_base = set()
        for i in priority_idx + candidate_idx:
            if i not in seen_base:
                ordered_base_idx.append(i)
                seen_base.add(i)

        flat_idx: List[int] = []
        seen_flat = set()

        # Newest bars first, then older context.
        for step in range(seq_steps - 1, -1, -1):
            for base_i in ordered_base_idx:
                pos = int(step * n_base + base_i)
                if pos in seen_flat:
                    continue
                flat_idx.append(pos)
                seen_flat.add(pos)
                if len(flat_idx) >= target_feat:
                    break
            if len(flat_idx) >= target_feat:
                break

        # Ensure lower bound if keyword-matched pool is too small.
        if len(flat_idx) < min_feat:
            for step in range(seq_steps - 1, -1, -1):
                for base_i in range(n_base):
                    pos = int(step * n_base + base_i)
                    if pos in seen_flat:
                        continue
                    flat_idx.append(pos)
                    seen_flat.add(pos)
                    if len(flat_idx) >= min_feat:
                        break
                if len(flat_idx) >= min_feat:
                    break

        if len(flat_idx) > max_feat:
            flat_idx = flat_idx[:max_feat]

        idx = np.asarray(flat_idx, dtype=np.int32)
        names: List[str] = []
        for pos in idx:
            step = int(pos) // n_base
            fidx = int(pos) % n_base
            lag = seq_steps - 1 - step
            names.append(f"lag{lag:02d}_{self.feature_columns[fidx]}")

        info = {
            "enabled": True,
            "n_base_features": int(n_base),
            "seq_steps": int(seq_steps),
            "selected_flat_features": int(len(idx)),
            "target_flat_features": int(target_feat),
            "min_flat_features": int(min_feat),
            "max_flat_features": int(max_feat),
            "selected_base_features": int(len(set(int(i % n_base) for i in idx.tolist()))),
            "keywords": keywords,
            "priority_features": [str(x) for x in (soft_cfg.get("priority_features", []) or [])],
        }
        self.training_diagnostics["ttm_soft_prune"] = info
        logger.info(
            "TTM soft-prune active: "
            f"flat={info['selected_flat_features']} (target={info['target_flat_features']}), "
            f"base={info['selected_base_features']}, seq_steps={info['seq_steps']}"
        )

        return (
            X_train[:, idx],
            X_val[:, idx],
            X_test[:, idx],
            idx,
            names,
        )

    def _apply_spike_feature_suppression(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        stride: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """
        Apply optional spike-only feature suppression on raw flat sequences.
        Uses train-only quantile bounds, then applies same bounds to test.
        
        Args:
            X_train: Training flat sequences
            X_test: Test flat sequences
            stride: Feature stride (cols per lag). Defaults to len(feature_columns).
        """
        cfg = XGB_TRAINING_CONFIG.get("spike_feature_suppression", {}) or {}
        if not bool(cfg.get("enabled", False)):
            self.training_diagnostics["spike_feature_suppression"] = {"enabled": False}
            return X_train, X_test, False

        mode = str(cfg.get("mode", "quantile_clip")).strip().lower()
        if mode != "quantile_clip":
            logger.warning(f"Unsupported spike_feature_suppression mode={mode}; skipping suppression")
            self.training_diagnostics["spike_feature_suppression"] = {
                "enabled": False,
                "reason": f"unsupported_mode:{mode}",
            }
            return X_train, X_test, False

        lower_q = float(cfg.get("lower_quantile", 1.0))
        upper_q = float(cfg.get("upper_quantile", 99.0))
        lower_q = min(100.0, max(0.0, lower_q))
        upper_q = min(100.0, max(0.0, upper_q))
        if upper_q <= lower_q:
            upper_q = min(100.0, lower_q + 1.0)

        cols = [str(c) for c in (cfg.get("columns", []) or []) if str(c).strip()]
        if not cols:
            self.training_diagnostics["spike_feature_suppression"] = {
                "enabled": False,
                "reason": "no_columns",
            }
            return X_train, X_test, False

        n_features = stride or len(self.feature_columns)
        if n_features <= 0:
            self.training_diagnostics["spike_feature_suppression"] = {
                "enabled": False,
                "reason": "invalid_feature_columns",
            }
            return X_train, X_test, False

        X_train_s = np.array(X_train, copy=True)
        X_test_s = np.array(X_test, copy=True)
        bounds: Dict[str, Dict[str, float]] = {}
        missing_columns: List[str] = []

        for col in cols:
            if col not in self.feature_columns:
                missing_columns.append(col)
                continue

            feat_idx = self.feature_columns.index(col)
            positions = np.arange(feat_idx, X_train_s.shape[1], n_features)
            train_vals = X_train_s[:, positions].reshape(-1)
            train_vals = train_vals[np.isfinite(train_vals)]
            if train_vals.size < 16:
                continue

            low = float(np.percentile(train_vals, lower_q))
            high = float(np.percentile(train_vals, upper_q))
            if not np.isfinite(low) or not np.isfinite(high):
                continue
            if high < low:
                low, high = high, low

            X_train_s[:, positions] = np.clip(X_train_s[:, positions], low, high)
            X_test_s[:, positions] = np.clip(X_test_s[:, positions], low, high)
            bounds[col] = {
                "low": low,
                "high": high,
                "feature_index": int(feat_idx),
            }

        enabled = len(bounds) > 0
        self.training_diagnostics["spike_feature_suppression"] = {
            "enabled": enabled,
            "mode": "quantile_clip",
            "lower_quantile": float(lower_q),
            "upper_quantile": float(upper_q),
            "columns": cols,
            "bounds": bounds,
            "missing_columns": missing_columns,
        }

        if enabled:
            logger.info(f"Applied spike feature suppression to {len(bounds)} columns")
            return X_train_s, X_test_s, True

        return X_train, X_test, False

    def _compute_profile_sample_weights(
        self,
        train_dates: Optional[np.ndarray],
        retrain_profile: str,
    ) -> Optional[np.ndarray]:
        """
        Compute optional sample weights from retrain profile recency bands.
        Returns None when profile has no weighting instructions.
        """
        profile_cfg = RETRAIN_PROFILES.get(resolve_retrain_profile(retrain_profile), {}) or {}
        bands = profile_cfg.get("sample_weight_bands", []) or []
        if train_dates is None or len(train_dates) == 0 or not bands:
            self.training_diagnostics["sample_weighting"] = {"enabled": False}
            return None

        d = np.asarray(train_dates).astype("datetime64[D]")
        ref_date = np.max(d)
        age_days = (ref_date - d).astype("timedelta64[D]").astype(np.int64)
        older_weight = float(profile_cfg.get("sample_weight_older_than_max", 1.0))
        weights = np.full(age_days.shape, older_weight, dtype=np.float32)

        applied_bands: List[Dict[str, Any]] = []
        for band in bands:
            try:
                min_age = int(band.get("min_age_days", 0))
                max_age = int(band.get("max_age_days", 10**9))
                w = float(band.get("weight", 1.0))
            except Exception:
                continue
            if max_age < min_age:
                min_age, max_age = max_age, min_age
            mask = (age_days >= min_age) & (age_days <= max_age)
            weights[mask] = w
            applied_bands.append(
                {
                    "min_age_days": int(min_age),
                    "max_age_days": int(max_age),
                    "weight": float(w),
                    "samples": int(np.sum(mask)),
                }
            )

        uniq_w, uniq_c = np.unique(weights, return_counts=True)
        weight_distribution = {str(float(w)): int(c) for w, c in zip(uniq_w, uniq_c)}
        self.training_diagnostics["sample_weighting"] = {
            "enabled": True,
            "profile": str(retrain_profile),
            "reference_date": str(ref_date),
            "older_than_max_weight": float(older_weight),
            "bands": applied_bands,
            "weight_distribution": weight_distribution,
        }
        logger.info(f"Sample weighting enabled for profile={retrain_profile}: {weight_distribution}")
        return weights

    def _compute_time_decay_weights(
        self,
        train_dates: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        """
        Exponential time-decay sample weights.
        weight(age_days) = decay_per_day ** age_days
        """
        cfg = dict(XGB_TRAINING_CONFIG.get("time_decay_weighting", {}) or {})
        if not bool(cfg.get("enabled", False)):
            self.training_diagnostics["time_decay_weighting"] = {"enabled": False}
            return None
        if train_dates is None or len(train_dates) == 0:
            self.training_diagnostics["time_decay_weighting"] = {
                "enabled": False,
                "reason": "no_train_dates",
            }
            return None

        decay_per_day = float(cfg.get("decay_per_day", 0.95))
        decay_per_day = min(1.0, max(1e-6, decay_per_day))
        min_weight = float(cfg.get("min_weight", 0.0))
        min_weight = min(1.0, max(0.0, min_weight))
        normalize_mean = bool(cfg.get("normalize_mean_to_1", True))

        d = np.asarray(train_dates).astype("datetime64[D]")
        ref_date = np.max(d)
        age_days = (ref_date - d).astype("timedelta64[D]").astype(np.int64)
        weights = np.power(decay_per_day, age_days.astype(np.float64)).astype(np.float32)
        weights = np.clip(weights, min_weight, 1.0).astype(np.float32)
        if normalize_mean and float(np.mean(weights)) > 1e-8:
            weights = (weights / float(np.mean(weights))).astype(np.float32)

        self.training_diagnostics["time_decay_weighting"] = {
            "enabled": True,
            "reference_date": str(ref_date),
            "decay_per_day": float(decay_per_day),
            "min_weight": float(min_weight),
            "normalize_mean_to_1": bool(normalize_mean),
            "min_observed_weight": float(np.min(weights)),
            "max_observed_weight": float(np.max(weights)),
        }
        return weights

    @staticmethod
    def _combine_sample_weights(
        profile_weights: Optional[np.ndarray],
        decay_weights: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        if profile_weights is None and decay_weights is None:
            return None
        if profile_weights is None:
            return np.asarray(decay_weights, dtype=np.float32)
        if decay_weights is None:
            return np.asarray(profile_weights, dtype=np.float32)
        if len(profile_weights) != len(decay_weights):
            return np.asarray(profile_weights, dtype=np.float32)
        merged = np.asarray(profile_weights, dtype=np.float32) * np.asarray(decay_weights, dtype=np.float32)
        mean_w = float(np.mean(merged))
        if mean_w > 1e-8:
            merged = merged / mean_w
        return merged.astype(np.float32)

    def _apply_intraday_rollup_if_enabled(self, df_raw: pl.DataFrame, source_used: str) -> pl.DataFrame:
        self._intraday_rollup_applied = False
        cfg = dict(XGB_TRAINING_CONFIG.get("intraday_rollup", {}) or {})
        if not bool(cfg.get("enabled", False)):
            return df_raw
        src = str(source_used or "").upper().strip()
        is_intraday = src.startswith("INTRADAY")
        is_hybrid = src == "HYBRID" and bool(cfg.get("apply_to_hybrid", True))
        if not (is_intraday or is_hybrid):
            return df_raw
        if df_raw.is_empty():
            return df_raw

        late_window_bars = int(cfg.get("late_window_bars", 4) or 4)
        rolled = rollup_intraday_to_daily(df_raw, late_window_bars=late_window_bars)
        if rolled.is_empty():
            logger.warning(f"Intraday roll-up produced empty frame for source={src}; using raw rows.")
            return df_raw
        self._intraday_rollup_applied = True
        logger.info(
            f"Applied intraday roll-up ({src}): rows {len(df_raw):,} -> {len(rolled):,} "
            f"(late_window_bars={late_window_bars})"
        )
        return rolled

    @staticmethod
    def _normalize_data_source(data_source: Optional[str]) -> str:
        src = str(data_source or "AUTO").strip().upper()
        if src in {"EOD", "INTRADAY", "HYBRID", "AUTO"}:
            return src
        return "AUTO"

    @staticmethod
    def _sequence_time_col(df: pl.DataFrame) -> str:
        if "ts" in df.columns:
            try:
                has_ts = bool(df.select(pl.col("ts").is_not_null().any()).item())
                if has_ts:
                    return "ts"
            except Exception:
                pass
        return "date"

    def _table_exists(self, table_name: str) -> bool:
        try:
            with open_read_connection(self.db.db_path, logger=logger, context=f"trainer.table_exists:{table_name}") as conn:
                row = conn.execute(
                    """
                    SELECT COUNT(*)
                    FROM information_schema.tables
                    WHERE lower(table_schema) = 'main'
                      AND lower(table_name) = lower(?)
                    """,
                    [table_name],
                ).fetchone()
                return bool(row and int(row[0]) > 0)
        except Exception:
            return False

    def _load_eod_raw_frame(
        self,
        min_date: Optional[str] = None,
        max_date: Optional[str] = None,
    ) -> pl.DataFrame:
        clauses: List[str] = []
        params: List[Any] = []
        if min_date:
            clauses.append("date >= CAST(? AS DATE)")
            params.append(min_date)
        if max_date:
            clauses.append("date <= CAST(? AS DATE)")
            params.append(max_date)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM {DB_TABLE_NAME}{where_sql}"
        with open_read_connection(self.db.db_path, logger=logger, context="trainer.eod_frame") as conn:
            pdf = conn.execute(query, params).fetchdf()
            return pl.from_pandas(pdf)

    def _load_intraday_daily_frame(
        self,
        min_date: Optional[str] = None,
        max_date: Optional[str] = None,
    ) -> pl.DataFrame:
        intraday_table = intraday_research_table()
        if not self._table_exists(intraday_table):
            return pl.DataFrame()

        clauses: List[str] = [
            "option_type IN ('CE', 'PE')",
            "symbol IS NOT NULL",
            "close IS NOT NULL",
            # Exclude synthetic live gateway snapshots from model training labels/features.
            "(source IS NULL OR UPPER(TRIM(CAST(source AS VARCHAR))) <> 'LIVE_GATEWAY')",
        ]

        # When intraday rollup is disabled, restrict to 15m-only sources so that
        # the triple barrier / feature windows operate on a uniform bar resolution.
        _rollup_cfg = XGB_TRAINING_CONFIG.get("intraday_rollup", {}) or {}
        if not bool(_rollup_cfg.get("enabled", True)):
            clauses.append("(source IS NOT NULL AND source ILIKE '%15m%')")
        params: List[Any] = []
        if min_date:
            clauses.append("CAST(date AS DATE) >= CAST(? AS DATE)")
            params.append(min_date)
        if max_date:
            clauses.append("CAST(date AS DATE) <= CAST(? AS DATE)")
            params.append(max_date)
        where_sql = " WHERE " + " AND ".join(clauses)

        query = f"""
            SELECT
                CAST(ts AS TIMESTAMP) AS ts,
                CAST(date AS DATE) AS date,
                UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
                CAST(strike AS DOUBLE) AS strike,
                UPPER(TRIM(CAST(option_type AS VARCHAR))) AS option_type,
                CAST(expiry_date AS DATE) AS expiry_date,
                CAST(open AS DOUBLE) AS open,
                CAST(high AS DOUBLE) AS high,
                CAST(low AS DOUBLE) AS low,
                CAST(close AS DOUBLE) AS close,
                CAST(vol AS DOUBLE) AS vol,
                CAST(oi AS DOUBLE) AS oi,
                CAST(underlying_price AS DOUBLE) AS underlying_price,
                CAST(source AS VARCHAR) AS source
            FROM {intraday_table}
            {where_sql}
              AND close > 0
              AND high >= low
              AND ts IS NOT NULL
            ORDER BY ts ASC
        """

        with open_read_connection(self.db.db_path, logger=logger, context="trainer.intraday_15m_frame") as conn:
            pdf = conn.execute(query, params).fetchdf()
            return pl.from_pandas(pdf)

    @staticmethod
    def _normalize_option_frame(df: pl.DataFrame) -> pl.DataFrame:
        if df.is_empty():
            return df
        out = df
        if "ts" in out.columns:
            out = out.with_columns(pl.col("ts").cast(pl.Datetime, strict=False))
        if "date" in out.columns:
            out = out.with_columns(pl.col("date").cast(pl.Date, strict=False))
        if "expiry_date" in out.columns:
            out = out.with_columns(pl.col("expiry_date").cast(pl.Date, strict=False))
        if "symbol" in out.columns:
            out = out.with_columns(
                pl.col("symbol").cast(pl.Utf8, strict=False).str.strip_chars().str.to_uppercase().alias("symbol")
            )
        if "option_type" in out.columns:
            out = out.with_columns(
                pl.col("option_type").cast(pl.Utf8, strict=False).str.strip_chars().str.to_uppercase().alias("option_type")
            )
        for c in ("strike", "open", "high", "low", "close", "vol", "oi", "underlying_price"):
            if c in out.columns:
                out = out.with_columns(pl.col(c).cast(pl.Float64, strict=False))
        return out

    def _load_hybrid_daily_frame(
        self,
        min_date: Optional[str] = None,
        max_date: Optional[str] = None,
    ) -> pl.DataFrame:
        intraday_df = self._normalize_option_frame(
            self._load_intraday_daily_frame(min_date=min_date, max_date=max_date)
        )
        eod_df = self._normalize_option_frame(
            self._load_eod_raw_frame(min_date=min_date, max_date=max_date)
        )

        if intraday_df.is_empty() and eod_df.is_empty():
            return pl.DataFrame()
        if intraday_df.is_empty():
            return eod_df
        if eod_df.is_empty():
            return intraday_df

        cfg = dict(HYBRID_INTRADAY_EOD_CONFIG or {})
        shift_days = int(cfg.get("eod_shift_days", 1) or 1)
        fill_intraday_ohlc = bool(cfg.get("fill_intraday_ohlc_with_eod", False))
        append_missing_eod_rows = bool(cfg.get("append_missing_eod_rows", False))

        key_cols = ["date", "symbol", "strike", "option_type", "expiry_date"]
        eod_pref = eod_df.rename(
            {
                "open": "eod_open",
                "high": "eod_high",
                "low": "eod_low",
                "close": "eod_close",
                "vol": "eod_vol",
                "oi": "eod_oi",
                "underlying_price": "eod_underlying_price",
            }
        ).with_columns(
            [
                pl.col("date").cast(pl.Date, strict=False).alias("eod_feature_date"),
                (pl.col("date").cast(pl.Date, strict=False) + pl.duration(days=shift_days)).alias("feature_for_date"),
            ]
        )
        fused = intraday_df.join(
            eod_pref,
            left_on=key_cols,
            right_on=["feature_for_date", "symbol", "strike", "option_type", "expiry_date"],
            how="left",
        )

        if fill_intraday_ohlc:
            fused = fused.with_columns(
                [
                    pl.coalesce([pl.col("open"), pl.col("eod_open")]).alias("open"),
                    pl.max_horizontal("high", "eod_high").alias("high"),
                    pl.min_horizontal("low", "eod_low").alias("low"),
                    pl.coalesce([pl.col("close"), pl.col("eod_close")]).alias("close"),
                    pl.max_horizontal("vol", "eod_vol").alias("vol"),
                    pl.max_horizontal("oi", "eod_oi").alias("oi"),
                    pl.coalesce([pl.col("underlying_price"), pl.col("eod_underlying_price"), pl.col("strike")]).alias("underlying_price"),
                ]
            )
        else:
            fused = fused.with_columns(
                [
                    pl.coalesce([pl.col("underlying_price"), pl.col("strike")]).alias("underlying_price"),
                ]
            )

        combined = fused
        if append_missing_eod_rows:
            missing_eod = eod_df.join(intraday_df.select(key_cols).unique(), on=key_cols, how="anti")
            if not missing_eod.is_empty():
                if "ts" not in missing_eod.columns:
                    missing_eod = missing_eod.with_columns(pl.col("date").cast(pl.Datetime).alias("ts"))
                if "source" not in missing_eod.columns:
                    missing_eod = missing_eod.with_columns(pl.lit("eod_fill").alias("source"))
                combined = pl.concat([fused, missing_eod], how="diagonal_relaxed")

        drop_cols = [
            c for c in (
                "feature_for_date",
                "eod_feature_date",
                "eod_open",
                "eod_high",
                "eod_low",
                "eod_close",
                "eod_vol",
                "eod_oi",
                "eod_underlying_price",
                "date_right",
            ) if c in combined.columns
        ]
        if drop_cols:
            combined = combined.drop(drop_cols)
        combined = combined.sort(["ts", "symbol", "expiry_date", "strike", "option_type"])
        logger.info(
            f"Loaded hybrid rows: intraday={len(intraday_df):,}, eod={len(eod_df):,}, merged={len(combined):,}"
        )
        return combined
    
    def prepare_data(
        self,
        min_date: Optional[str] = None,
        max_date: Optional[str] = None,
        data_source: str = "AUTO",
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], List[Dict[str, Any]]]:
        """Load and prepare training data."""
        logger.info("=" * 80)
        logger.info("DATA PREPARATION")
        logger.info("=" * 80)
        requested_source = self._normalize_data_source(data_source)
        effective_max_date = max_date
        if (
            effective_max_date is None
            and bool(XGB_TRAINING_CONFIG.get("exclude_current_date_by_default", True))
        ):
            effective_max_date = (datetime.now().date() - timedelta(days=1)).strftime("%Y-%m-%d")
            logger.info(
                f"Training date guardrail active: excluding CURRENT_DATE, effective max_date={effective_max_date}"
            )
        self.training_diagnostics["effective_max_date"] = (
            str(effective_max_date) if effective_max_date is not None else None
        )
        if requested_source == "AUTO":
            if bool((HYBRID_INTRADAY_EOD_CONFIG or {}).get("prefer_intraday_for_auto_source", True)):
                attempts = ["INTRADAY", "HYBRID", "EOD"]
            else:
                attempts = ["HYBRID", "INTRADAY", "EOD"]
        else:
            attempts = [requested_source]
        errors: Dict[str, str] = {}

        for src in attempts:
            try:
                if src == "HYBRID":
                    df_raw = self._load_hybrid_daily_frame(min_date=min_date, max_date=effective_max_date)
                    logger.info(f"Loaded {len(df_raw):,} hybrid rows (intraday+EOD)")
                elif src == "INTRADAY":
                    df_raw = self._load_intraday_daily_frame(min_date=min_date, max_date=effective_max_date)
                    logger.info(f"Loaded {len(df_raw):,} intraday 15m rows")
                else:
                    df_raw = self._load_eod_raw_frame(min_date=min_date, max_date=effective_max_date)
                    logger.info(f"Loaded {len(df_raw):,} EOD rows")

                if len(df_raw) == 0:
                    raise ValueError(f"{src} source returned 0 rows")

                df_raw = self._apply_intraday_rollup_if_enabled(df_raw, source_used=src)
                if len(df_raw) == 0:
                    raise ValueError(f"{src} source returned 0 rows after roll-up")

                df = self.data_engine.engineer_all_features(df_raw)
                logger.info(f"Engineered features ({src}): {len(df):,} rows")

                df = self._calculate_targets(df)
                logger.info(f"After target calculation ({src}): {len(df):,} rows")
                time_col = self._sequence_time_col(df)

                # Use shorter seq_len for intraday rollup (1 row/day/contract)
                _intra_seq_len = int(HYBRID_INTRADAY_EOD_CONFIG.get("intraday_seq_len", self.seq_len))
                _use_seq_len = _intra_seq_len if src in ("INTRADAY", "HYBRID") else self.seq_len
                self._effective_seq_len = _use_seq_len

                # Call build_flat_sequences WITHOUT target_cols parameter (v2.0 signature)
                X, y_dict, metadata = build_flat_sequences(
                    df=df,
                    seq_len=_use_seq_len,
                    feature_cols=self.feature_columns,
                    return_metadata=True,
                    partition_cols=TRAINING_PARTITION_COLS,
                    time_col=time_col,
                )

                # Phase 5: Cache raw DF for spike-extended feature rebuild if configured.
                # For INTRADAY data, always use shared mode (spike extra features are pruned to zero — verified by ablation).
                head_schema = XGB_TRAINING_CONFIG.get("head_feature_schema", {}) or {}
                _use_spike_extended = head_schema.get("mode") not in (None, "shared") and src not in ("INTRADAY", "HYBRID")
                if _use_spike_extended:
                    self._cached_feature_df = df
                    self._cached_feature_time_col = str(time_col)
                    spike_extra = list(head_schema.get("spike_extra_cols", []) or [])
                    if spike_extra:
                        all_in_df = all(c in df.columns for c in spike_extra)
                        if all_in_df:
                            self._cached_spike_extra_cols = spike_extra
                            logger.info(
                                f"Phase 5: Cached DF for spike-extended features "
                                f"({len(spike_extra)} extra cols)"
                            )
                        else:
                            missing_s = [c for c in spike_extra if c not in df.columns]
                            logger.warning(f"Spike extra cols missing from DF: {missing_s}")
                            self._cached_feature_df = None
                else:
                    self._cached_feature_df = None
                    self._cached_spike_extra_cols = None
                    self._cached_feature_time_col = ""

                logger.info(f"Built sequences ({src}): X={X.shape}, targets={len(y_dict)}")
                logger.info(f"Available targets from y_dict: {list(y_dict.keys())}")

                # Classification targets can become fractional when duplicate rows collapse into one sequence point.
                # Keep binary labels stable and avoid 0.5-tie upward bias.
                def _coerce_binary_target(arr: np.ndarray) -> np.ndarray:
                    vals = np.asarray(arr, dtype=np.float32).reshape(-1)
                    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
                    return (vals > 0.5).astype(np.int32)

                for cls_key in list(y_dict.keys()):
                    cls_l = str(cls_key).strip().lower()
                    if cls_l in {"direction", "spike"} or cls_l.startswith("ttm_"):
                        y_dict[cls_key] = _coerce_binary_target(y_dict[cls_key])

                self.training_diagnostics["data_source_requested"] = requested_source
                self.training_diagnostics["data_source_used"] = src
                self.training_diagnostics["sequence_time_col"] = str(time_col)
                return X, y_dict, metadata
            except Exception as e:
                errors[src] = str(e)
                logger.warning(f"Data source {src} failed: {e}")
                continue

        self.training_diagnostics["data_source_requested"] = requested_source
        self.training_diagnostics["data_source_errors"] = errors
        raise RuntimeError(
            f"No usable training data source. Requested={requested_source}, errors={errors}"
        )
    
    def _calculate_targets(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Calculate forward targets with partition-safe shifts.
        Uses triple barrier labeling when configured.
        """
        logger.info("Calculating partition-safe forward targets...")

        use_tb = bool(XGB_TRAINING_CONFIG.get("use_triple_barrier", False))
        if use_tb:
            return self._calculate_targets_triple_barrier(df)

        time_col = "ts" if "ts" in df.columns else "date"
        # Ensure deterministic temporal order before forward shifts.
        df = df.sort(_PARTITION + [time_col])
        # Optional regime hygiene: remove day-after-expiry rows from target-building.
        if AUTO_ENTRY_OPTIMIZATION.get("exclude_day_after_expiry", False):
            exp_col = "final_expiry" if "final_expiry" in df.columns else ("expiry_date" if "expiry_date" in df.columns else None)
            if exp_col:
                before = len(df)
                df = df.filter(
                    (
                        (pl.col("date").cast(pl.Date, strict=False) - pl.col(exp_col).cast(pl.Date, strict=False))
                        .dt.total_days()
                    ) != 1
                )
                removed = before - len(df)
                if removed > 0:
                    logger.info(f"Excluded {removed:,} day-after-expiry rows before target generation")
        
        fw = max(1, int(round(float(self.forward_window))))
        if bool(self._intraday_rollup_applied) and "bars_15m" in df.columns:
            # Keep raw config support for fractional-day horizons (e.g. 0.02 ~ 30m).
            self.forward_window = float(self.intraday_rollup_config.get("forward_window_days", 1))
            raw_fw = float(self.forward_window)
            if raw_fw < 1.0:
                bar_minutes = max(1, int(XGB_TRAINING_CONFIG.get("bar_minutes", 15) or 15))
                fw_cfg = self.intraday_rollup_config.get("forward_window_bars", None)
                fw_minutes_cfg = self.intraday_rollup_config.get("forward_window_minutes", None)
                if fw_cfg is not None:
                    fw = max(1, int(round(float(fw_cfg))))
                elif fw_minutes_cfg is not None:
                    fw = max(1, int(round(float(fw_minutes_cfg) / bar_minutes)))
                else:
                    trading_day_minutes = max(bar_minutes, 375)
                    fw = max(1, int(round((raw_fw * trading_day_minutes) / bar_minutes)))
            else:
                fw = max(1, int(round(raw_fw)))
            # Persist bar-count horizon for downstream split/reporting consistency.
            self.forward_window = float(fw)
            self.training_diagnostics["forward_window_config_raw"] = float(raw_fw)
        else:
            self.forward_window = float(fw)
        self.effective_forward_window = int(fw)
        self.training_diagnostics["effective_forward_window"] = int(fw)
        self.training_diagnostics["forward_window_bars"] = int(fw)
        
        # Partition-safe forward shifts
        df = df.with_columns([
            pl.col("close").shift(-i).over(_PARTITION).alias(f"close_fwd_{i}")
            for i in range(1, fw + 1)
        ])

        df = df.with_columns([
            pl.col("high").shift(-i).over(_PARTITION).alias(f"high_fwd_{i}")
            for i in range(1, fw + 1)
        ])

        df = df.with_columns([
            pl.col("low").shift(-i).over(_PARTITION).alias(f"low_fwd_{i}")
            for i in range(1, fw + 1)
        ])

        # Gain: max future return
        future_highs = [pl.col(f"high_fwd_{i}") for i in range(1, fw + 1)]
        future_max = pl.max_horizontal(*future_highs)
        df = df.with_columns([
            ((future_max / pl.col("close") - 1.0) * 100.0).alias("gain")
        ])
        
        # Stop: max future drawdown
        future_lows = [pl.col(f"low_fwd_{i}") for i in range(1, fw + 1)]
        future_min = pl.min_horizontal(*future_lows)
        df = df.with_columns([
            ((future_min / pl.col("close") - 1.0) * 100.0).alias("stop")
        ])
        
        # Clip targets
        df = df.with_columns([
            pl.col("gain").clip(TARGET_CLIP["gain_min"], TARGET_CLIP["gain_max"]).alias("gain"),
            pl.col("stop").clip(TARGET_CLIP["stop_min"], TARGET_CLIP["stop_max"]).alias("stop"),
        ])

        # Terminal forward-close return (same horizon as forward_window).
        # This avoids trivial high-positive labels from max-future-extremes.
        df = df.with_columns([
            ((pl.col(f"close_fwd_{fw}") / pl.col("close") - 1.0) * 100.0).alias("_forward_close_return_pct")
        ])

        direction_mode = str(
            XGB_TRAINING_CONFIG.get("direction_target_mode", "forward_close_return")
        ).strip().lower()
        direction_min_ret = float(XGB_TRAINING_CONFIG.get("direction_min_return_pct", 0.0))

        if direction_mode == "gain_positive":
            direction_expr = (pl.col("gain") > direction_min_ret).cast(pl.Int32)
            direction_desc = f"gain > {direction_min_ret:.2f}%"
        else:
            direction_expr = (pl.col("_forward_close_return_pct") > direction_min_ret).cast(pl.Int32)
            direction_desc = f"close_fwd_{fw} return > {direction_min_ret:.2f}%"

        spike_mode = str(
            XGB_TRAINING_CONFIG.get("spike_target_mode", "forward_close_return")
        ).strip().lower()
        spike_threshold = float(
            XGB_TRAINING_CONFIG.get(
                "spike_min_return_pct",
                SMART_STRATEGY_CONFIG.get("min_gain_threshold", 8.0),
            )
        )

        if spike_mode == "gain_max":
            spike_expr = (pl.col("gain") >= spike_threshold).cast(pl.Int32)
            spike_desc = f"gain >= {spike_threshold:.2f}%"
        else:
            spike_expr = (pl.col("_forward_close_return_pct") >= spike_threshold).cast(pl.Int32)
            spike_desc = f"close_fwd_{fw} return >= {spike_threshold:.2f}%"

        df = df.with_columns([
            direction_expr.alias("direction"),
            spike_expr.alias("spike"),
        ])
        self.training_diagnostics["direction_target_mode"] = direction_mode
        self.training_diagnostics["direction_min_return_pct"] = float(direction_min_ret)
        self.training_diagnostics["spike_target_mode"] = spike_mode
        self.training_diagnostics["spike_min_return_pct"] = float(spike_threshold)
        
        # Drop boundary rows (any null in forward columns)
        null_check_cols = (
            [f"close_fwd_{i}" for i in range(1, fw + 1)]
            + [f"high_fwd_{i}" for i in range(1, fw + 1)]
            + [f"low_fwd_{i}" for i in range(1, fw + 1)]
        )
        df = df.filter(~pl.any_horizontal([pl.col(c).is_null() for c in null_check_cols]))
        
        logger.info(f"After boundary drop: {len(df):,} rows")
        
        # Log class distributions
        direction_dist = df.select(pl.col("direction")).to_numpy().flatten()
        direction_rate = np.mean(direction_dist) * 100
        logger.info(f"Direction class distribution: {direction_rate:.1f}% positive ({direction_desc})")
        if direction_rate > 85:
            logger.warning(f"⚠️  HIGH DIRECTION RATE: {direction_rate:.1f}% - consider tighter threshold")
        elif direction_rate < 15:
            logger.warning(f"⚠️  LOW DIRECTION RATE: {direction_rate:.1f}% - consider looser threshold")

        spike_dist = df.select(pl.col("spike")).to_numpy().flatten()
        spike_rate = np.mean(spike_dist) * 100
        logger.info(f"Spike class distribution: {spike_rate:.1f}% positive ({spike_desc})")
        
        if spike_rate > 70:
            logger.warning(f"⚠️  HIGH SPIKE RATE: {spike_rate:.1f}% - Consider scale_pos_weight")
        elif spike_rate < 10:
            logger.warning(f"⚠️  LOW SPIKE RATE: {spike_rate:.1f}% - May need threshold adjustment")

        return df.drop(["_forward_close_return_pct"])

    def _calculate_targets_triple_barrier(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Triple barrier labeling with DTE-dependent barriers.

        For each row:
          - Upper barrier = close * (1 + upper_pct/100)
          - Lower barrier = close * (1 - lower_pct/100)
          - Vertical barrier = max bars to scan forward (DTE-dependent)

        Label:
          direction = 1 if upper barrier hit first
          direction = 0 if lower barrier hit first
          direction = -1 if neither hit within vertical barrier (timeout)

        Timeout rows are optionally dropped from direction training.
        """
        logger.info("Calculating triple barrier labels...")
        tc = TRIPLE_BARRIER_CONFIG
        time_col = "ts" if "ts" in df.columns else "date"
        df = df.sort(_PARTITION + [time_col])

        # Optional expiry hygiene
        if AUTO_ENTRY_OPTIMIZATION.get("exclude_day_after_expiry", False):
            exp_col = "final_expiry" if "final_expiry" in df.columns else ("expiry_date" if "expiry_date" in df.columns else None)
            if exp_col:
                before = len(df)
                df = df.filter(
                    ((pl.col("date").cast(pl.Date, strict=False) - pl.col(exp_col).cast(pl.Date, strict=False)).dt.total_days()) != 1
                )
                removed = before - len(df)
                if removed > 0:
                    logger.info(f"Excluded {removed:,} day-after-expiry rows before target generation")

        has_dte = "minutes_to_expiry" in df.columns
        n = len(df)
        direction = np.full(n, -1, dtype=np.int32)
        gain = np.full(n, np.nan, dtype=np.float64)
        stop = np.full(n, np.nan, dtype=np.float64)

        df = df.with_row_index("_tb_idx")
        part_keys = df.select(_PARTITION).unique().iter_rows()
        for pkey in part_keys:
            pkey = tuple(pkey)
            part_df = df.filter(
                (pl.col("symbol") == pkey[0])
                & (pl.col("strike") == pkey[1])
                & (pl.col("option_type") == pkey[2])
                & (pl.col("expiry_date") == pkey[3])
            ).sort(time_col)
            if len(part_df) < 2:
                continue
            idx_arr = part_df.select("_tb_idx").to_numpy().flatten().astype(np.intp)

            close_arr = part_df.select("close").to_numpy().flatten()
            high_arr = part_df.select("high").to_numpy().flatten()
            low_arr = part_df.select("low").to_numpy().flatten()
            mte_arr = part_df.select("minutes_to_expiry").to_numpy().flatten() if has_dte else None

            result = compute_triple_barrier_labels(
                close=close_arr,
                high=high_arr,
                low=low_arr,
                minutes_to_expiry=mte_arr,
                default_vertical_bars=int(tc.get("default_vertical_bars", 6)),
                default_upper_pct=float(tc.get("default_upper_pct", 2.0)),
                default_lower_pct=float(tc.get("default_lower_pct", 1.5)),
            )
            direction[idx_arr] = result["direction"]
            gain[idx_arr] = result["gain"]
            stop[idx_arr] = result["stop"]

        df = df.drop("_tb_idx").with_columns([
            pl.Series("direction", direction).cast(pl.Int32),
            pl.Series("gain", gain).cast(pl.Float64),
            pl.Series("stop", stop).cast(pl.Float64),
        ])

        # Clip targets
        df = df.with_columns([
            pl.col("gain").clip(TARGET_CLIP["gain_min"], TARGET_CLIP["gain_max"]).alias("gain"),
            pl.col("stop").clip(TARGET_CLIP["stop_min"], TARGET_CLIP["stop_max"]).alias("stop"),
        ])

        # Spike = upper barrier hit (direction == 1)
        spike_on_upper = bool(tc.get("spike_on_upper_hit", True))
        if spike_on_upper:
            df = df.with_columns((pl.col("direction") == 1).cast(pl.Int32).alias("spike"))
        else:
            df = df.with_columns(pl.lit(0, dtype=pl.Int32).alias("spike"))

        drop_timeout = bool(tc.get("drop_timeout_direction", True))
        if drop_timeout:
            before = len(df)
            df = df.filter(pl.col("direction") >= 0)
            logger.info(f"Triple barrier: dropped {before - len(df)} timeout rows (no barrier hit)")

        self.training_diagnostics["target_mode"] = "triple_barrier"
        self.training_diagnostics["triple_barrier_config"] = {
            "dte_buckets": len(tc.get("dte_buckets", [])),
            "spike_on_upper_hit": spike_on_upper,
            "drop_timeout_direction": drop_timeout,
        }

        logger.info(f"After triple barrier: {len(df):,} rows")

        # Log class distributions
        direction_dist = df.select(pl.col("direction")).to_numpy().flatten()
        direction_rate = np.mean(direction_dist) * 100
        logger.info(f"Triple barrier direction: {direction_rate:.1f}% upper-hit (direction=1)")

        spike_dist = df.select(pl.col("spike")).to_numpy().flatten()
        spike_rate = np.mean(spike_dist) * 100
        logger.info(f"Triple barrier spike: {spike_rate:.1f}% (upper barrier hit)")

        return df

    def _split_data_chronological(
        self,
        X: np.ndarray,
        y_dict: Dict[str, np.ndarray],
        metadata: List[Dict[str, Any]],
    ) -> Tuple:
        """
        Date-based chronological split with forward-window gap.
        Ensures sample ordering is temporal globally and reduces boundary leakage.
        """
        if not metadata or len(metadata) != len(X):
            # Fallback to index-based split if metadata unavailable
            n = len(X)
            split_idx = int(n * (1 - self.test_size))
            X_train = X[:split_idx]
            X_test = X[split_idx:]
            y_train = {k: v[:split_idx] for k, v in y_dict.items()}
            y_test = {k: v[split_idx:] for k, v in y_dict.items()}
            logger.warning("Metadata missing or mismatched; fallback to index-based split")
            logger.info(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
            train_dates = np.arange(len(X_train), dtype=np.int64)
            test_dates = np.arange(len(X_test), dtype=np.int64)
            train_metadata = [
                {"date": str(train_dates[i]), "symbol": "", "strike": "", "option_type": "", "expiry_date": ""}
                for i in range(len(train_dates))
            ]
            test_metadata = [
                {"date": str(test_dates[i]), "symbol": "", "strike": "", "option_type": "", "expiry_date": ""}
                for i in range(len(test_dates))
            ]
            return X_train, X_test, y_train, y_test, train_dates, test_dates, test_metadata, train_metadata

        dates = np.array([np.datetime64(m["date"]) for m in metadata])
        order = np.argsort(dates)
        metadata_ord = [metadata[int(i)] for i in order]

        X_ord = X[order]
        y_ord = {k: v[order] for k, v in y_dict.items()}
        d_ord = dates[order]

        n = len(X_ord)
        split_idx = int(n * (1 - self.test_size))
        unique_times = np.unique(d_ord)
        if len(unique_times) >= 2:
            split_time_idx = int(len(unique_times) * (1 - self.test_size))
            split_time_idx = min(max(1, split_time_idx), len(unique_times) - 1)
            split_date = unique_times[split_time_idx]
            self.training_diagnostics["split_basis"] = "unique_time"
            self.training_diagnostics["split_unique_points"] = int(len(unique_times))
        else:
            safe_idx = min(max(1, split_idx), n - 1) if n > 1 else 0
            split_date = d_ord[safe_idx]
            self.training_diagnostics["split_basis"] = "sample_index_fallback"
            self.training_diagnostics["split_unique_points"] = int(len(unique_times))
        gap_fw = max(1, int(round(float(getattr(self, "forward_window", self.effective_forward_window)))))
        bar_minutes = max(1, int(XGB_TRAINING_CONFIG.get("bar_minutes", 15) or 15))
        gap_span = int(gap_fw) * bar_minutes
        train_end = split_date - np.timedelta64(gap_span, "m")
        gap_label = f"{gap_fw} bar(s)"
        self.training_diagnostics["split_gap_unit"] = "bar"
        self.training_diagnostics["split_gap_bars"] = int(gap_fw)
        self.training_diagnostics["split_gap_minutes"] = int(gap_span)

        train_mask = d_ord <= train_end
        test_mask = d_ord >= split_date

        X_train = X_ord[train_mask]
        X_test = X_ord[test_mask]
        y_train = {k: v[train_mask] for k, v in y_ord.items()}
        y_test = {k: v[test_mask] for k, v in y_ord.items()}
        train_dates = d_ord[train_mask]
        test_dates = d_ord[test_mask]
        test_metadata = [metadata_ord[i] for i, keep in enumerate(test_mask.tolist()) if bool(keep)]
        train_metadata = [metadata_ord[i] for i, keep in enumerate(train_mask.tolist()) if bool(keep)]

        logger.info(
            f"Train: {len(X_train):,} | Test: {len(X_test):,} | "
            f"Split date: {str(split_date)} | Gap: {gap_label}"
        )
        max_train_date = d_ord[train_mask][-1] if np.any(train_mask) else None
        min_test_date = d_ord[test_mask][0] if np.any(test_mask) else None
        no_leakage = bool(max_train_date < min_test_date) if (max_train_date is not None and min_test_date is not None) else True
        self.training_diagnostics["chronological_no_leakage"] = no_leakage
        self.training_diagnostics["max_train_date"] = str(max_train_date) if max_train_date is not None else None
        self.training_diagnostics["min_test_date"] = str(min_test_date) if min_test_date is not None else None
        if not no_leakage:
            logger.warning("⚠️ Potential leakage detected: train/test date overlap")
        return X_train, X_test, y_train, y_test, train_dates, test_dates, test_metadata, train_metadata

    def _train_with_early_stopping(
        self,
        model: xgb.XGBModel,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        model_name: str,
        sample_weight_train: Optional[np.ndarray] = None,
        sample_weight_val: Optional[np.ndarray] = None,
        warm_start_model: Optional[str] = None,
    ) -> xgb.XGBModel:
        """Train model with early stopping."""
        logger.info(f"\n🔹 Training {model_name} with early stopping...")

        fit_kwargs: Dict[str, Any] = {
            "eval_set": [(X_val, y_val)],
            "verbose": False,
        }
        if sample_weight_train is not None:
            fit_kwargs["sample_weight"] = sample_weight_train
        if sample_weight_val is not None:
            fit_kwargs["sample_weight_eval_set"] = [sample_weight_val]
        model_key = str(model_name).strip().lower()
        warm_start_used = False
        warm_start_error = ""
        if warm_start_model:
            fit_kwargs["xgb_model"] = warm_start_model
            try:
                model.fit(X_train, y_train, **fit_kwargs)
                warm_start_used = True
                logger.info(f"✅ {model_name} warm-started from existing model")
            except Exception as e:
                warm_start_error = str(e)
                fit_kwargs.pop("xgb_model", None)
                logger.warning(
                    f"{model_name} warm-start failed ({e}). Falling back to fresh fit for this run."
                )
                model.fit(X_train, y_train, **fit_kwargs)
        else:
            model.fit(X_train, y_train, **fit_kwargs)
        self.training_diagnostics[f"{model_key}_warm_start_requested"] = bool(warm_start_model)
        self.training_diagnostics[f"{model_key}_warm_start_used"] = bool(warm_start_used)
        if warm_start_error:
            self.training_diagnostics[f"{model_key}_warm_start_error"] = warm_start_error
        
        if hasattr(model, 'best_iteration'):
            logger.info(f"✅ {model_name} - Best iteration: {model.best_iteration}")
            self.training_diagnostics[f"{model_key}_best_iteration"] = int(model.best_iteration)
            if model_key == "direction":
                self.training_diagnostics["direction_effective_best_iteration"] = int(model.best_iteration)

        default_min_best_iter = int(XGB_TRAINING_CONFIG.get("min_best_iteration", 0))
        min_best_iter_by_model = XGB_TRAINING_CONFIG.get("min_best_iteration_by_model", {}) or {}
        min_best_iter = int(min_best_iter_by_model.get(model_key, default_min_best_iter))
        use_retrain_guard = bool(XGB_TRAINING_CONFIG.get("underfit_retrain_on_trainval", False))
        best_iter = getattr(model, "best_iteration", None)
        best_rounds = int(best_iter) + 1 if best_iter is not None else None
        if best_rounds is not None:
            self.training_diagnostics[f"{model_key}_best_rounds"] = int(best_rounds)
            if model_key == "direction":
                self.training_diagnostics["direction_effective_best_rounds"] = int(best_rounds)
        if use_retrain_guard and best_rounds is not None and best_rounds < min_best_iter:
            logger.warning(
                f"⚠️ {model_name} underfit guard triggered: best_iter={best_iter} ({best_rounds} rounds) < min_best_iteration={min_best_iter}. "
                "Retraining on train+val without early stopping."
            )
            if isinstance(model, xgb.XGBClassifier) and bool(XGB_TRAINING_CONFIG.get("underfit_retry_tuned_params", True)):
                tuned = model.get_params().copy()
                tuned["max_depth"] = min(10, int(tuned.get("max_depth", 6)) + 1)
                tuned["min_child_weight"] = max(1, int(tuned.get("min_child_weight", 1)) // 2)
                tuned["learning_rate"] = max(0.015, float(tuned.get("learning_rate", 0.03)) * 0.7)
                tuned["reg_alpha"] = max(0.0, float(tuned.get("reg_alpha", 0.0)) * 0.5)
                tuned["reg_lambda"] = max(0.5, float(tuned.get("reg_lambda", 1.0)) * 0.7)
                tuned["n_estimators"] = max(int(tuned.get("n_estimators", min_best_iter * 8)), int(min_best_iter) * 8)
                model_es_key = f"{model_key}_early_stopping_rounds"
                tuned["early_stopping_rounds"] = int(
                    XGB_TRAINING_CONFIG.get(
                        model_es_key,
                        XGB_TRAINING_CONFIG.get("early_stopping_rounds", 50),
                    )
                )
                retry_model = model.__class__(**tuned)
                retry_fit_kwargs: Dict[str, Any] = {"eval_set": [(X_val, y_val)], "verbose": False}
                if sample_weight_train is not None:
                    retry_fit_kwargs["sample_weight"] = sample_weight_train
                if sample_weight_val is not None:
                    retry_fit_kwargs["sample_weight_eval_set"] = [sample_weight_val]
                retry_model.fit(X_train, y_train, **retry_fit_kwargs)
                retry_best = int(getattr(retry_model, "best_iteration", -1))
                retry_rounds = retry_best + 1 if retry_best >= 0 else 0
                self.training_diagnostics[f"{model_key}_retry_best_iteration"] = retry_best
                self.training_diagnostics[f"{model_key}_retry_best_rounds"] = retry_rounds
                if retry_rounds >= min_best_iter:
                    self.training_diagnostics[f"{model_key}_underfit_recovered"] = True
                    if model_key == "direction":
                        self.training_diagnostics["direction_best_iteration_initial"] = int(best_iter)
                        self.training_diagnostics["direction_best_rounds_initial"] = int(best_rounds)
                        self.training_diagnostics["direction_best_iteration"] = int(retry_best)
                        self.training_diagnostics["direction_best_rounds"] = int(retry_rounds)
                        self.training_diagnostics["direction_effective_best_iteration"] = int(retry_best)
                        self.training_diagnostics["direction_effective_best_rounds"] = int(retry_rounds)
                    logger.info(f"✅ {model_name} underfit recovered via tuned retry (best_iter={retry_best}, rounds={retry_rounds})")
                    return retry_model

            params = model.get_params()
            params.pop("early_stopping_rounds", None)
            params["n_estimators"] = max(int(params.get("n_estimators", min_best_iter)), int(min_best_iter) * 4)
            retrain_model = model.__class__(**params)
            X_full = np.vstack([X_train, X_val])
            y_full = np.concatenate([y_train, y_val])
            sample_weight_full = None
            if sample_weight_train is not None and sample_weight_val is not None:
                sample_weight_full = np.concatenate([sample_weight_train, sample_weight_val])
            elif sample_weight_train is not None:
                sample_weight_full = np.concatenate(
                    [sample_weight_train, np.ones(len(y_val), dtype=np.float32)]
                )
            elif sample_weight_val is not None:
                sample_weight_full = np.concatenate(
                    [np.ones(len(y_train), dtype=np.float32), sample_weight_val]
                )

            retrain_fit_kwargs: Dict[str, Any] = {"verbose": False}
            if sample_weight_full is not None:
                retrain_fit_kwargs["sample_weight"] = sample_weight_full
            retrain_model.fit(X_full, y_full, **retrain_fit_kwargs)
            self.training_diagnostics[f"{model_key}_forced_retrain"] = True
            self.training_diagnostics[f"{model_key}_effective_estimators"] = int(params["n_estimators"])
            return retrain_model
        
        return model

    def _split_train_validation_chronological(
        self,
        X_train: np.ndarray,
        y_train: Dict[str, np.ndarray],
        train_dates: Optional[np.ndarray] = None,
        val_ratio: float = 0.15,
        return_masks: bool = False,
    ) -> Tuple:
        """
        Split train set into train/validation chronologically for early stopping.
        Keeps the test set untouched for final evaluation.
        """
        n = len(X_train)
        if n <= 1:
            raise ValueError("Insufficient train samples for validation split")

        # Prefer strict date-based split to avoid non-chronological index artifacts.
        if train_dates is not None and len(train_dates) == n:
            d = np.asarray(train_dates)
            unique_dates = np.unique(d)
            unique_dates = np.sort(unique_dates)
            val_days = max(1, int(np.ceil(len(unique_dates) * float(val_ratio))))
            if val_days >= len(unique_dates):
                val_days = max(1, len(unique_dates) - 1)
            val_start_date = unique_dates[-val_days]

            train_mask = d < val_start_date
            val_mask = d >= val_start_date

            # Fallback safety if all rows collapse to one side.
            if np.sum(train_mask) > 0 and np.sum(val_mask) > 0:
                X_tr = X_train[train_mask]
                X_val = X_train[val_mask]
                y_tr = {k: v[train_mask] for k, v in y_train.items()}
                y_val = {k: v[val_mask] for k, v in y_train.items()}
                logger.info(
                    f"Train(inner,date): {len(X_tr):,} | Val(inner,date): {len(X_val):,} | "
                    f"Val start: {str(val_start_date)}"
                )
                self.training_diagnostics["inner_val_start_date"] = str(val_start_date)
                self.training_diagnostics["inner_val_split_mode"] = "date_based"
                if return_masks:
                    return X_tr, X_val, y_tr, y_val, train_mask, val_mask
                return X_tr, X_val, y_tr, y_val

        # Last resort index split (already date-ordered in upstream split function).
        val_size = max(1, int(n * val_ratio))
        split_idx = n - val_size
        if split_idx <= 0:
            raise ValueError("Insufficient train samples for validation split")
        X_tr = X_train[:split_idx]
        X_val = X_train[split_idx:]
        y_tr = {k: v[:split_idx] for k, v in y_train.items()}
        y_val = {k: v[split_idx:] for k, v in y_train.items()}
        train_mask = np.zeros(n, dtype=bool)
        train_mask[:split_idx] = True
        val_mask = ~train_mask
        logger.info(f"Train(inner,index): {len(X_tr):,} | Val(inner,index): {len(X_val):,}")
        self.training_diagnostics["inner_val_split_mode"] = "index_fallback"
        if return_masks:
            return X_tr, X_val, y_tr, y_val, train_mask, val_mask
        return X_tr, X_val, y_tr, y_val

    @staticmethod
    def _use_focal_loss(model_key: str) -> bool:
        fl_cfg = XGB_TRAINING_CONFIG.get("focal_loss", {})
        if not bool(fl_cfg.get("enabled", False)):
            return False
        models = fl_cfg.get("models", ["direction", "spike"])
        return str(model_key).strip().lower() in [m.strip().lower() for m in models]

    @staticmethod
    def _get_focal_loss_objective():
        fl_cfg = XGB_TRAINING_CONFIG.get("focal_loss", {})
        return focal_loss_objective(
            alpha=float(fl_cfg.get("alpha", 0.75)),
            gamma=float(fl_cfg.get("gamma", 2.0)),
        )

    def _train_classifier_fold(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        model_key: str,
        params_override: Dict[str, Any],
        sample_weight: Optional[np.ndarray] = None,
    ) -> xgb.XGBClassifier:
        params = XGB_TRAINING_CONFIG["xgb_params"].copy()
        params.update(XGB_TRAINING_CONFIG.get("xgb_classifier_params", {}))
        model_specific = XGB_TRAINING_CONFIG.get(f"xgb_{model_key}_params", {})
        if model_specific:
            params.update(model_specific)
        params.update(params_override)
        if self._use_focal_loss(model_key):
            fl_cfg = XGB_TRAINING_CONFIG.get("focal_loss", {})
            params["objective"] = self._get_focal_loss_objective()
            params.pop("scale_pos_weight", None)
            logger.info(
                f"🔥 {model_key.upper()} fold using Focal Loss "
                f"(α={fl_cfg.get('alpha', 0.75)}, γ={fl_cfg.get('gamma', 2.0)})"
            )
        else:
            params["objective"] = "binary:logistic"
            spw = self._compute_scale_pos_weight(y_train)
            if spw > 1.05:
                params["scale_pos_weight"] = min(spw, 8.0)
        params["eval_metric"] = XGB_TRAINING_CONFIG.get("classifier_eval_metric", "logloss")

        es_rounds = int(
            XGB_TRAINING_CONFIG.get(
                f"{model_key}_early_stopping_rounds",
                XGB_TRAINING_CONFIG.get("early_stopping_rounds", 50),
            )
        )
        model = xgb.XGBClassifier(**params, early_stopping_rounds=es_rounds)
        fit_kwargs: Dict[str, Any] = {
            "eval_set": [(X_val, y_val)],
            "verbose": False,
        }
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        model.fit(X_train, y_train, **fit_kwargs)
        return model

    def _run_purged_cv_audit(
        self,
        X: np.ndarray,
        y_dict: Dict[str, np.ndarray],
        metadata: List[Dict[str, Any]],
        retrain_profile: str,
    ) -> Dict[str, Any]:
        cv_cfg = XGB_TRAINING_CONFIG.get("purged_cv", {})
        n_splits = int(cv_cfg.get("n_splits", 3))
        embargo = int(cv_cfg.get("embargo_minutes", 30))
        fw = int(getattr(self, "forward_window", XGB_TRAINING_CONFIG.get("forward_window", 2)))
        bar_mins = int(cv_cfg.get("bar_minutes", XGB_TRAINING_CONFIG.get("bar_minutes", 15)))

        dates = np.array([np.datetime64(m["date"]) for m in metadata])
        if len(dates) != len(X):
            logger.warning("PurgedCV: metadata length mismatch, skipping audit")
            return {}

        pkcv = PurgedKFold(
            n_splits=n_splits,
            embargo_minutes=embargo,
            purge_label_horizon=fw,
            bar_minutes=bar_mins,
        )
        try:
            folds = pkcv.split(dates)
        except Exception as e:
            logger.warning(f"PurgedCV split failed: {e}")
            return {}

        logger.info("\n" + "=" * 70)
        logger.info(f"PURGED K-FOLD CV AUDIT ({len(folds)} folds)")
        logger.info("=" * 70)

        fold_results: Dict[str, List[float]] = {}
        for i, fold in enumerate(folds):
            logger.info(f"\n--- PurgedCV Fold {i+1}/{len(folds)} ---")
            logger.info(f"  Train: {len(fold.train_idx)} samples (purged: {fold.n_purged})")
            logger.info(f"  Test:  {len(fold.test_idx)} samples")
            logger.info(f"  Range: train {fold.train_start} → {fold.train_end} | test {fold.test_start} → {fold.test_end}")

            X_fold_tr = X[fold.train_idx]
            X_fold_te = X[fold.test_idx]
            y_fold_tr = {k: v[fold.train_idx] for k, v in y_dict.items()}
            y_fold_te = {k: v[fold.test_idx] for k, v in y_dict.items()}

            fold_train_dates = dates[fold.train_idx]
            profile_sw = self._compute_profile_sample_weights(fold_train_dates, retrain_profile)
            decay_sw = self._compute_time_decay_weights(fold_train_dates)
            sw = self._combine_sample_weights(profile_sw, decay_sw)

            fold_scaler = StandardScaler()
            X_fold_tr_s = fold_scaler.fit_transform(X_fold_tr)
            X_fold_te_s = fold_scaler.transform(X_fold_te)

            val_ratio = float(XGB_TRAINING_CONFIG.get("early_stopping_val_split", 0.15))
            val_n = max(1, int(len(X_fold_tr_s) * val_ratio))
            train_n = len(X_fold_tr_s) - val_n
            if train_n < 1 or val_n < 1:
                continue
            X_inner_tr = X_fold_tr_s[:train_n]
            X_inner_val = X_fold_tr_s[train_n:]
            y_inner_tr = {k: v[:train_n] for k, v in y_fold_tr.items()}
            y_inner_val = {k: v[train_n:] for k, v in y_fold_tr.items()}
            sw_inner = sw[:train_n] if sw is not None else None

            profile_override = {}
            profile_cfg = RETRAIN_PROFILES.get(resolve_retrain_profile(retrain_profile), {}) or {}

            for model_key in ["direction", "spike"]:
                if model_key not in y_fold_tr or model_key not in y_fold_te:
                    continue
                model = self._train_classifier_fold(
                    X_inner_tr, y_inner_tr[model_key],
                    X_inner_val, y_inner_val[model_key],
                    model_key, profile_override, sw_inner,
                )
                proba = model.predict_proba(X_fold_te_s)[:, 1]
                pred = (proba >= 0.5).astype(int)
                acc = float(np.mean(pred == y_fold_te[model_key]))
                bal_acc = self._balanced_accuracy(y_fold_te[model_key], pred)
                f1 = self._f1_score(y_fold_te[model_key], pred)
                try:
                    auc = float(roc_auc_score(y_fold_te[model_key], proba))
                except Exception:
                    auc = 0.5

                for metric_key, val in [("accuracy", acc), ("balanced_accuracy", bal_acc), ("f1", f1), ("auc", auc)]:
                    full_key = f"{model_key}_{metric_key}"
                    if full_key not in fold_results:
                        fold_results[full_key] = []
                    fold_results[full_key].append(val)

                logger.info(
                    f"  {model_key.upper()}: acc={acc:.4f} bal_acc={bal_acc:.4f} "
                    f"f1={f1:.4f} auc={auc:.4f}"
                )

            for model_key in ["gain", "stop"]:
                if model_key not in y_fold_tr or model_key not in y_fold_te:
                    continue
                params = XGB_TRAINING_CONFIG["xgb_params"].copy()
                model_specific = XGB_TRAINING_CONFIG.get(f"xgb_{model_key}_params", {})
                if model_specific:
                    params.update(model_specific)
                params["objective"] = "reg:squarederror"
                es = int(
                    XGB_TRAINING_CONFIG.get(
                        f"{model_key}_early_stopping_rounds",
                        XGB_TRAINING_CONFIG.get("early_stopping_rounds", 50),
                    )
                )
                model = xgb.XGBRegressor(**params, early_stopping_rounds=es)
                fit_kwargs: Dict[str, Any] = {"eval_set": [(X_inner_val, y_inner_val[model_key])], "verbose": False}
                if sw_inner is not None:
                    fit_kwargs["sample_weight"] = sw_inner
                model.fit(X_inner_tr, y_inner_tr[model_key], **fit_kwargs)
                pred = model.predict(X_fold_te_s)
                rmse = float(np.sqrt(np.mean((pred - y_fold_te[model_key]) ** 2)))
                mae = float(np.mean(np.abs(pred - y_fold_te[model_key])))

                for metric_key, val in [("rmse", rmse), ("mae", mae)]:
                    full_key = f"{model_key}_{metric_key}"
                    if full_key not in fold_results:
                        fold_results[full_key] = []
                    fold_results[full_key].append(val)

                logger.info(f"  {model_key.upper()}: rmse={rmse:.4f} mae={mae:.4f}")

        if not fold_results:
            logger.warning("PurgedCV: no fold results collected")
            return {}

        cv_metrics = {}
        for key, vals in fold_results.items():
            cv_metrics[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "folds": len(vals),
                "values": [float(v) for v in vals],
            }

        logger.info("\n" + "=" * 70)
        logger.info("PURGED K-FOLD CV — AGGREGATED METRICS")
        logger.info("=" * 70)
        logger.info(f"{'Metric':30s} {'Mean':>8s} {'Std':>8s} {'Min':>8s} {'Max':>8s} {'Folds':>6s}")
        logger.info("-" * 70)
        for key in sorted(cv_metrics.keys()):
            m = cv_metrics[key]
            logger.info(f"{key:30s} {m['mean']:>8.4f} {m['std']:>8.4f} {m['min']:>8.4f} {m['max']:>8.4f} {m['folds']:>6d}")

        self.training_diagnostics["purged_cv"] = make_json_safe(cv_metrics)
        return cv_metrics

    def _extract_feature_importance(
        self,
        model: xgb.XGBModel,
        model_name: str,
        top_k: int = 20,
    ) -> Dict[str, float]:
        """Extract top-k feature importances."""
        importances = model.feature_importances_
        
        # Phase 5: Use per-head feature column names when available.
        head_cols = list(self.head_feature_columns.get(model_name.strip().lower(), []) or [])
        feat_names = head_cols if len(head_cols) == len(importances) else list(self.feature_columns)
        
        # If count mismatch, generate lag-aware names from base feature columns
        if len(feat_names) != len(importances) and len(importances) > 0:
            n_base = len(self.feature_columns)
            if n_base > 0 and len(importances) % n_base == 0:
                seq_steps = len(importances) // n_base
                feat_names = []
                for pos in range(len(importances)):
                    step = pos // n_base
                    fidx = pos % n_base
                    lag = seq_steps - 1 - step
                    feat_names.append(f"lag{lag:02d}_{self.feature_columns[fidx]}")
        
        # Get indices of top-k features
        top_indices = np.argsort(importances)[-top_k:][::-1]
        
        # Build dict with proper feature names
        importance_dict = {}
        for idx in top_indices:
            if idx < len(feat_names):
                feat_name = feat_names[idx]
            else:
                feat_name = f"feature_{idx}"
            importance_dict[feat_name] = float(importances[idx])
        
        logger.info(f"📊 {model_name} - Top 5 features:")
        for i, (feat, imp) in enumerate(list(importance_dict.items())[:5], 1):
            logger.info(f"  {i}. {feat:30s}: {imp:.4f}")
        
        return importance_dict

    def _warm_start_path(self, model_key: str, continue_from_existing: bool) -> Optional[str]:
        if not continue_from_existing:
            return None
        path = Path(str(self.model_paths.get(model_key, "") or ""))
        if not path.exists():
            return None
        return str(path)

    def _apply_profile_params_override(
        self,
        params: Dict[str, Any],
        profile_cfg: Dict[str, Any],
        retrain_profile: str,
        model_key: str,
    ) -> None:
        """
        Apply optional profile-level XGB parameter override for a model.
        Example key: xgb_spike_params_override.
        """
        override_key = f"xgb_{model_key}_params_override"
        override = profile_cfg.get(override_key, {}) or {}
        if not override:
            return
        params.update(override)
        safe_override = make_json_safe(override)
        self.training_diagnostics[f"{model_key}_profile_override"] = safe_override
        if model_key == "stop":
            # Backward-compatible key used by existing dashboards.
            self.training_diagnostics["stop_profile_override"] = safe_override
        logger.info(
            f"Applied {override_key} for profile={retrain_profile}: {override}"
        )

    @staticmethod
    def _stack_sample_key(meta: Dict[str, Any]) -> str:
        raw_date = meta.get("date", "") or ""
        if isinstance(raw_date, datetime):
            date_val = raw_date.strftime("%Y-%m-%d")
        elif isinstance(raw_date, date):
            date_val = raw_date.strftime("%Y-%m-%d")
        elif isinstance(raw_date, str):
            date_val = raw_date[:10] if len(raw_date) >= 10 else raw_date
        else:
            date_val = str(raw_date)[:10]
        symbol = str(meta.get("symbol", "") or "").upper().strip()
        try:
            strike = f"{float(meta.get('strike')):.4f}"
        except Exception:
            strike = str(meta.get("strike", "") or "")
        opt_type = str(meta.get("option_type", "") or "").upper().strip()
        expiry = str(meta.get("expiry_date", "") or "")
        if isinstance(expiry, (datetime, date)):
            expiry = expiry.strftime("%Y-%m-%d")
        else:
            expiry = str(expiry)[:10] if len(str(expiry)) >= 10 else str(expiry)
        return "|".join([date_val, symbol, strike, opt_type, expiry])

    @staticmethod
    def _parse_stack_key(key: str):
        parts = key.split("|")
        date_part = parts[0] if len(parts) > 0 else ""
        contract_part = "|".join(parts[1:]) if len(parts) > 1 else ""
        return date_part, contract_part

    @staticmethod
    def _nearest_secondary_index(
        primary_date: str,
        contract_id: str,
        secondary_map: Dict[str, List[Tuple[str, int]]],
        max_diff_days: int = 5,
    ):
        entries = secondary_map.get(contract_id)
        if not entries:
            return None
        pd_dt = datetime.strptime(primary_date, "%Y-%m-%d") if primary_date else None
        if pd_dt is None:
            return None
        best_idx = None
        best_diff = max_diff_days + 1
        for sec_date, sec_idx in entries:
            sd_dt = datetime.strptime(sec_date, "%Y-%m-%d") if sec_date else None
            if sd_dt is None:
                continue
            diff = abs((pd_dt - sd_dt).days)
            if diff < best_diff:
                best_diff = diff
                best_idx = sec_idx
        return best_idx

    def _build_stacking_artifacts(
        self,
        test_metadata: List[Dict[str, Any]],
        y_test: Dict[str, np.ndarray],
        gain_pred: np.ndarray,
        stop_pred: np.ndarray,
        dir_proba: np.ndarray,
        spike_proba: np.ndarray,
        val_metadata: Optional[List[Dict[str, Any]]] = None,
        y_val: Optional[Dict[str, np.ndarray]] = None,
        gain_pred_val: Optional[np.ndarray] = None,
        stop_pred_val: Optional[np.ndarray] = None,
        dir_val_proba: Optional[np.ndarray] = None,
        spike_val_proba: Optional[np.ndarray] = None,
    ) -> None:
        n = int(len(gain_pred))
        if n <= 0 or len(test_metadata) != n:
            self.stacking_artifacts = {}
            return

        # Merge test + validation predictions if provided
        has_val = all(x is not None for x in [val_metadata, y_val, gain_pred_val, stop_pred_val, dir_val_proba, spike_val_proba])
        if has_val:
            val_n = int(len(gain_pred_val))
            if val_n > 0 and len(val_metadata) == val_n:
                all_metadata = test_metadata + val_metadata
                all_gain = np.concatenate([np.asarray(gain_pred, dtype=np.float32), np.asarray(gain_pred_val, dtype=np.float32)])
                all_stop = np.concatenate([np.asarray(stop_pred, dtype=np.float32), np.asarray(stop_pred_val, dtype=np.float32)])
                all_dir = np.concatenate([np.asarray(dir_proba, dtype=np.float32), np.asarray(dir_val_proba, dtype=np.float32)])
                all_spike = np.concatenate([np.asarray(spike_proba, dtype=np.float32), np.asarray(spike_val_proba, dtype=np.float32)])
                all_y_gain = np.concatenate([
                    np.asarray(y_test.get("gain", np.array([], dtype=np.float32)), dtype=np.float32),
                    np.asarray(y_val.get("gain", np.array([], dtype=np.float32)), dtype=np.float32),
                ])
                all_y_stop = np.concatenate([
                    np.asarray(y_test.get("stop", np.array([], dtype=np.float32)), dtype=np.float32),
                    np.asarray(y_val.get("stop", np.array([], dtype=np.float32)), dtype=np.float32),
                ])
                all_y_dir = np.concatenate([
                    np.asarray(y_test.get("direction", np.array([], dtype=np.float32)), dtype=np.float32),
                    np.asarray(y_val.get("direction", np.array([], dtype=np.float32)), dtype=np.float32),
                ])
                all_y_spike = np.concatenate([
                    np.asarray(y_test.get("spike", np.array([], dtype=np.float32)), dtype=np.float32),
                    np.asarray(y_val.get("spike", np.array([], dtype=np.float32)), dtype=np.float32),
                ])
                keys = [self._stack_sample_key(m) for m in all_metadata]
                dates = [str((m or {}).get("date", "")) for m in all_metadata]
                self.stacking_artifacts = {
                    "keys": keys,
                    "dates": dates,
                    "pred": {
                        "gain": all_gain, "stop": all_stop,
                        "direction": all_dir, "spike": all_spike,
                    },
                    "target": {
                        "gain": all_y_gain, "stop": all_y_stop,
                        "direction": all_y_dir, "spike": all_y_spike,
                    },
                }
                logger.info(
                    f"Stacking artifacts: {len(test_metadata)} test + {val_n} val = {len(all_metadata)} total"
                )
                return

        # Test-only fallback
        keys = [self._stack_sample_key(m) for m in test_metadata]
        dates = [str((m or {}).get("date", "")) for m in test_metadata]
        self.stacking_artifacts = {
            "keys": keys,
            "dates": dates,
            "pred": {
                "gain": np.asarray(gain_pred, dtype=np.float32),
                "stop": np.asarray(stop_pred, dtype=np.float32),
                "direction": np.asarray(dir_proba, dtype=np.float32),
                "spike": np.asarray(spike_proba, dtype=np.float32),
            },
            "target": {
                "gain": np.asarray(y_test.get("gain", np.array([], dtype=np.float32)), dtype=np.float32),
                "stop": np.asarray(y_test.get("stop", np.array([], dtype=np.float32)), dtype=np.float32),
                "direction": np.asarray(y_test.get("direction", np.array([], dtype=np.float32)), dtype=np.float32),
                "spike": np.asarray(y_test.get("spike", np.array([], dtype=np.float32)), dtype=np.float32),
            },
        }

    def _train_stacking_models_from_dual(
        self,
        secondary_trainer: "XGBTrainer",
        retrain_profile: str,
    ) -> Dict[str, Any]:
        cfg = dict(STACKING_ENSEMBLE_CONFIG or {})
        if not bool(cfg.get("enabled", False)):
            return {"enabled": False, "reason": "disabled_in_settings"}

        primary_art = dict(self.stacking_artifacts or {})
        secondary_art = dict((secondary_trainer.stacking_artifacts if secondary_trainer is not None else {}) or {})
        if not primary_art or not secondary_art:
            return {"enabled": False, "reason": "missing_base_artifacts"}

        p_keys = list(primary_art.get("keys", []) or [])
        s_keys = list(secondary_art.get("keys", []) or [])
        if not p_keys or not s_keys:
            return {"enabled": False, "reason": "empty_base_keys"}

        logger.info(
            f"Stacking alignment: {len(p_keys)} primary keys, {len(s_keys)} secondary keys. "
            f"Sample primary keys: {p_keys[:3]}, sample secondary keys: {s_keys[:3]}"
        )
        shared_contracts = len(set(k.split("|", 1)[1] for k in p_keys) & set(k.split("|", 1)[1] for k in s_keys))
        logger.info(f"Stacking contract overlap: {shared_contracts} shared contracts between sources")

        idx_s_exact = {k: i for i, k in enumerate(s_keys)}
        p_pred = primary_art.get("pred", {}) or {}
        s_pred = secondary_art.get("pred", {}) or {}
        p_tgt = primary_art.get("target", {}) or {}
        p_dates = list(primary_art.get("dates", []) or [])

        # Build secondary map by contract identity (for nearest-date matching)
        max_date_diff = int(cfg.get("max_stack_date_diff_days", 5) or 5)
        s_by_contract: Dict[str, List[Tuple[str, int]]] = {}
        for sk_idx, sk in enumerate(s_keys):
            s_date_part, s_contract = self._parse_stack_key(sk)
            if s_contract not in s_by_contract:
                s_by_contract[s_contract] = []
            s_by_contract[s_contract].append((s_date_part, sk_idx))

        include_uncertainty = bool(cfg.get("include_uncertainty_features", False))
        base_feature_order = list(cfg.get("feature_order", []))
        if include_uncertainty:
            uncertainty_cols = [
                "direction_conf_intraday", "direction_conf_eod",
                "spike_conf_intraday", "spike_conf_eod",
                "intraday_eod_direction_delta", "intraday_eod_spike_delta",
            ]
            effective_feature_order = base_feature_order + uncertainty_cols
        else:
            effective_feature_order = list(base_feature_order)

        x_rows: List[List[float]] = []
        y_gain: List[float] = []
        y_stop: List[float] = []
        y_dir: List[int] = []
        y_spike: List[int] = []
        aligned_dates: List[str] = []
        exact_matches = 0
        fuzzy_matches = 0

        for i, key in enumerate(p_keys):
            j = idx_s_exact.get(key)
            match_type = "exact"
            if j is None:
                p_date_part, p_contract = self._parse_stack_key(key)
                if not p_contract:
                    continue
                j = self._nearest_secondary_index(
                    p_date_part, p_contract, s_by_contract,
                    max_diff_days=max_date_diff,
                )
                if j is None:
                    continue
                match_type = "fuzzy"
            try:
                dir_intra = float(np.asarray(p_pred.get("direction"))[i])
                dir_eod = float(np.asarray(s_pred.get("direction"))[j])
                spike_intra = float(np.asarray(p_pred.get("spike"))[i])
                spike_eod = float(np.asarray(s_pred.get("spike"))[j])

                row = [
                    float(np.asarray(p_pred.get("gain"))[i]),
                    float(np.asarray(s_pred.get("gain"))[j]),
                    float(np.asarray(p_pred.get("stop"))[i]),
                    float(np.asarray(s_pred.get("stop"))[j]),
                    dir_intra,
                    dir_eod,
                    spike_intra,
                    spike_eod,
                ]
                if include_uncertainty:
                    row.extend([
                        abs(dir_intra - 0.5) * 2.0,
                        abs(dir_eod - 0.5) * 2.0,
                        abs(spike_intra - 0.5) * 2.0,
                        abs(spike_eod - 0.5) * 2.0,
                        abs(dir_intra - dir_eod),
                        abs(spike_intra - spike_eod),
                    ])
                tgt_gain = float(np.asarray(p_tgt.get("gain"))[i])
                tgt_stop = float(np.asarray(p_tgt.get("stop"))[i])
                tgt_dir = int(float(np.asarray(p_tgt.get("direction"))[i]) >= 0.5)
                tgt_spike = int(float(np.asarray(p_tgt.get("spike"))[i]) >= 0.5)
            except Exception:
                continue
            x_rows.append(row)
            y_gain.append(tgt_gain)
            y_stop.append(tgt_stop)
            y_dir.append(tgt_dir)
            y_spike.append(tgt_spike)
            aligned_dates.append(str(p_dates[i] if i < len(p_dates) else ""))
            if match_type == "exact":
                exact_matches += 1
            else:
                fuzzy_matches += 1

        logger.info(
            f"Stacking alignment: {len(x_rows)} paired "
            f"({exact_matches} exact, {fuzzy_matches} fuzzy nearest-date within {max_date_diff}d)"
        )

        aligned_n = int(len(x_rows))
        min_samples = int(cfg.get("min_aligned_samples", 120) or 120)
        if aligned_n < min_samples:
            logger.info(
                f"Stacking: {aligned_n} aligned samples < {min_samples} minimum, "
                f"skipping meta-model training"
            )
            return {
                "enabled": False,
                "reason": "insufficient_aligned_samples",
                "aligned_samples": aligned_n,
                "min_required": min_samples,
            }

        X_meta = np.asarray(x_rows, dtype=np.float32)
        y_gain_arr = np.asarray(y_gain, dtype=np.float32)
        y_stop_arr = np.asarray(y_stop, dtype=np.float32)
        y_dir_arr = np.asarray(y_dir, dtype=np.int32)
        y_spike_arr = np.asarray(y_spike, dtype=np.int32)
        if np.unique(y_dir_arr).size < 2 or np.unique(y_spike_arr).size < 2:
            return {
                "enabled": False,
                "reason": "single_class_target",
                "direction_unique": int(np.unique(y_dir_arr).size),
                "spike_unique": int(np.unique(y_spike_arr).size),
            }

        try:
            order = np.argsort(np.asarray(aligned_dates).astype("datetime64[D]"))
            X_meta = X_meta[order]
            y_gain_arr = y_gain_arr[order]
            y_stop_arr = y_stop_arr[order]
            y_dir_arr = y_dir_arr[order]
            y_spike_arr = y_spike_arr[order]
            aligned_dates_sorted = [aligned_dates[o] for o in order]
        except Exception:
            aligned_dates_sorted = list(aligned_dates)

        train_split = float(cfg.get("train_split", 0.8))
        train_split = min(0.95, max(0.5, train_split))
        split_idx = int(max(1, min(aligned_n - 1, round(aligned_n * train_split))))
        X_tr, X_val = X_meta[:split_idx], X_meta[split_idx:]
        y_gain_tr, y_gain_val = y_gain_arr[:split_idx], y_gain_arr[split_idx:]
        y_stop_tr, y_stop_val = y_stop_arr[:split_idx], y_stop_arr[split_idx:]
        y_dir_tr, y_dir_val = y_dir_arr[:split_idx], y_dir_arr[split_idx:]
        y_spike_tr, y_spike_val = y_spike_arr[:split_idx], y_spike_arr[split_idx:]

        base_params = dict(cfg.get("meta_model_params", {}))
        base_params.setdefault("n_estimators", 800)
        base_params.setdefault("max_depth", 3)
        base_params.setdefault("learning_rate", 0.05)
        base_params.setdefault("subsample", 0.9)
        base_params.setdefault("colsample_bytree", 0.9)
        base_params.setdefault("min_child_weight", 3)
        base_params.setdefault("reg_alpha", 0.1)
        base_params.setdefault("reg_lambda", 1.2)
        base_params["random_state"] = self.random_state

        params_override = dict(cfg.get("meta_model_params_override", {}) or {})
        es_rounds = int(cfg.get("early_stopping_rounds", 0) or 0)
        if es_rounds > 0:
            base_params["early_stopping_rounds"] = es_rounds
        use_fl = bool(cfg.get("use_focal_loss", False))

        def _resolve_params(target: str) -> dict:
            p = dict(base_params)
            override = dict(params_override.get(target, {}) or {})
            p.update(override)
            return p

        def _fit_model(model, X_train, y_train, X_eval, y_eval):
            fit_kwargs: Dict[str, Any] = {"verbose": False}
            if len(X_eval) > 0:
                fit_kwargs["eval_set"] = [(X_eval, y_eval)]
            model.fit(X_train, y_train, **fit_kwargs)
            return model

        gain_params = _resolve_params("gain")
        stop_params = _resolve_params("stop")
        dir_params = _resolve_params("direction")
        spike_params = _resolve_params("spike")

        gain_meta = xgb.XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **gain_params)
        stop_meta = xgb.XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **stop_params)

        if use_fl:
            dir_meta = xgb.XGBClassifier(
                objective=focal_loss_objective(
                    alpha=float(cfg.get("focal_loss_alpha", 0.75)),
                    gamma=float(cfg.get("focal_loss_gamma", 2.0)),
                ),
                eval_metric="logloss",
                **dir_params,
            )
            spike_meta = xgb.XGBClassifier(
                objective=focal_loss_objective(
                    alpha=float(cfg.get("focal_loss_alpha", 0.75)),
                    gamma=float(cfg.get("focal_loss_gamma", 2.0)),
                ),
                eval_metric="logloss",
                **spike_params,
            )
        else:
            dir_meta = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **dir_params)
            spike_meta = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **spike_params)

        gain_meta = _fit_model(gain_meta, X_tr, y_gain_tr, X_val, y_gain_val)
        stop_meta = _fit_model(stop_meta, X_tr, y_stop_tr, X_val, y_stop_val)
        dir_meta = _fit_model(dir_meta, X_tr, y_dir_tr, X_val, y_dir_val)
        spike_meta = _fit_model(spike_meta, X_tr, y_spike_tr, X_val, y_spike_val)

        model_dir = Path(XGB_STACK_MODEL_PATHS["gain"]).parent
        model_dir.mkdir(parents=True, exist_ok=True)
        gain_meta.save_model(XGB_STACK_MODEL_PATHS["gain"])
        stop_meta.save_model(XGB_STACK_MODEL_PATHS["stop"])
        dir_meta.save_model(XGB_STACK_MODEL_PATHS["direction"])
        spike_meta.save_model(XGB_STACK_MODEL_PATHS["spike"])

        if len(X_val) > 0:
            gain_rmse = float(np.sqrt(np.mean((gain_meta.predict(X_val) - y_gain_val) ** 2)))
            stop_rmse = float(np.sqrt(np.mean((stop_meta.predict(X_val) - y_stop_val) ** 2)))
            dir_acc = float(np.mean((dir_meta.predict_proba(X_val)[:, 1] >= 0.5).astype(np.int32) == y_dir_val))
            spike_acc = float(np.mean((spike_meta.predict_proba(X_val)[:, 1] >= 0.5).astype(np.int32) == y_spike_val))
        else:
            gain_rmse = float(np.sqrt(np.mean((gain_meta.predict(X_tr) - y_gain_tr) ** 2)))
            stop_rmse = float(np.sqrt(np.mean((stop_meta.predict(X_tr) - y_stop_tr) ** 2)))
            dir_acc = float(np.mean((dir_meta.predict_proba(X_tr)[:, 1] >= 0.5).astype(np.int32) == y_dir_tr))
            spike_acc = float(np.mean((spike_meta.predict_proba(X_tr)[:, 1] >= 0.5).astype(np.int32) == y_spike_tr))

        summary = {
            "enabled": True,
            "profile": str(retrain_profile),
            "aligned_samples": int(aligned_n),
            "train_samples": int(len(X_tr)),
            "val_samples": int(len(X_val)),
            "feature_order": list(effective_feature_order),
            "include_uncertainty_features": include_uncertainty,
            "meta_model_params": make_json_safe(base_params),
            "use_focal_loss": use_fl,
            "holdout_metrics": {
                "gain_rmse": gain_rmse,
                "stop_rmse": stop_rmse,
                "direction_accuracy": dir_acc,
                "spike_accuracy": spike_acc,
            },
            "paths": make_json_safe(XGB_STACK_MODEL_PATHS),
            "trained_at": datetime.now().isoformat(),
        }

        # PurgedKFold leakage audit on stacking stage
        if bool(cfg.get("leakage_audit_enabled", False)):
            try:
                audit_dates = []
                for d in aligned_dates_sorted:
                    try:
                        audit_dates.append(np.datetime64(str(d)))
                    except Exception:
                        audit_dates.append(np.datetime64("NaT"))
                audit_dates = np.array(audit_dates)
                if len(X_meta) == len(audit_dates) and len(audit_dates) >= 4:
                    p_cfg = dict(cfg.get("purged_cv", {}))
                    n_splits = max(2, int(p_cfg.get("n_splits", 3)))
                    embargo = int(p_cfg.get("embargo_minutes", 30))
                    purge_horizon = int(p_cfg.get("purge_label_horizon", 2))
                    bar_mins = int(p_cfg.get("bar_minutes", 15))

                    cv = PurgedKFold(
                        n_splits=n_splits,
                        embargo_minutes=embargo,
                        purge_label_horizon=purge_horizon,
                        bar_minutes=bar_mins,
                    )
                    cv_metrics = []
                    for fold_idx, fold in enumerate(cv.split(timestamps=audit_dates)):
                        train_idx = fold.train_idx
                        test_idx = fold.test_idx
                        X_cv_tr = X_meta[train_idx]
                        y_dir_cv_tr = y_dir_arr[train_idx]
                        y_spike_cv_tr = y_spike_arr[train_idx]
                        X_cv_te = X_meta[test_idx]
                        y_dir_cv_te = y_dir_arr[test_idx]
                        y_spike_cv_te = y_spike_arr[test_idx]

                        if np.unique(y_dir_cv_tr).size < 2 or np.unique(y_spike_cv_tr).size < 2:
                            continue

                        cv_dir = _fit_model(
                            xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **dir_params),
                            X_cv_tr, y_dir_cv_tr, X_cv_te, y_dir_cv_te,
                        )
                        cv_spike = _fit_model(
                            xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **spike_params),
                            X_cv_tr, y_spike_cv_tr, X_cv_te, y_spike_cv_te,
                        )
                        dir_cv_acc = float(np.mean(
                            (cv_dir.predict_proba(X_cv_te)[:, 1] >= 0.5).astype(np.int32) == y_dir_cv_te
                        ))
                        spike_cv_acc = float(np.mean(
                            (cv_spike.predict_proba(X_cv_te)[:, 1] >= 0.5).astype(np.int32) == y_spike_cv_te
                        ))
                        cv_metrics.append({
                            "fold": fold_idx + 1,
                            "train_samples": int(len(train_idx)),
                            "test_samples": int(len(test_idx)),
                            "direction_accuracy": dir_cv_acc,
                            "spike_accuracy": spike_cv_acc,
                        })

                    if cv_metrics:
                        dir_cv_accs = [m["direction_accuracy"] for m in cv_metrics]
                        spike_cv_accs = [m["spike_accuracy"] for m in cv_metrics]
                        summary["leakage_audit"] = {
                            "n_splits": len(cv_metrics),
                            "direction_cv_accuracy_mean": float(np.mean(dir_cv_accs)),
                            "direction_cv_accuracy_std": float(np.std(dir_cv_accs)),
                            "spike_cv_accuracy_mean": float(np.mean(spike_cv_accs)),
                            "spike_cv_accuracy_std": float(np.std(spike_cv_accs)),
                            "direction_inflation": float(summary["holdout_metrics"]["direction_accuracy"] - np.mean(dir_cv_accs)),
                            "spike_inflation": float(summary["holdout_metrics"]["spike_accuracy"] - np.mean(spike_cv_accs)),
                            "folds": make_json_safe(cv_metrics),
                        }
                        logger.info(
                            f"Stacking PurgedCV audit: dir_acc={np.mean(dir_cv_accs):.4f}±{np.std(dir_cv_accs):.4f}, "
                            f"spike_acc={np.mean(spike_cv_accs):.4f}±{np.std(spike_cv_accs):.4f}"
                        )
            except Exception as exc:
                logger.warning(f"Stacking PurgedCV audit failed: {exc}")
                summary["leakage_audit"] = {"error": str(exc)}

        atomic_json_write(summary, Path(XGB_STACK_MODEL_PATHS["metadata"]))
        self.training_diagnostics["stacking_meta"] = make_json_safe(summary)
        logger.info(
            "Stacking meta-models trained: "
            f"aligned={aligned_n}, gain_rmse={gain_rmse:.4f}, stop_rmse={stop_rmse:.4f}, "
            f"dir_acc={dir_acc:.4f}, spike_acc={spike_acc:.4f}"
        )
        return summary
    
    def train(
        self,
        min_date: Optional[str] = None,
        max_date: Optional[str] = None,
        retrain_profile: str = "FULL_HISTORY",
        data_source: str = "AUTO",
        adaptive_spike_fallback_pct: Optional[float] = None,
        adaptive_spike_min_samples: Optional[int] = None,
        continue_from_existing: bool = False,
        allow_profile_pipeline: bool = True,
    ) -> Dict[str, float]:
        """
        Train all models with smart production features.
        """
        logger.info("\n" + "=" * 80)
        logger.info("STARTING TRAINING PIPELINE")
        logger.info("=" * 80)
        
        profile_cfg = RETRAIN_PROFILES.get(resolve_retrain_profile(retrain_profile), {}) or {}
        use_dual_pipeline = bool(
            allow_profile_pipeline
            and profile_cfg.get("dual_source_pipeline", False)
        )
        if use_dual_pipeline:
            dual_order = [str(x).upper().strip() for x in (profile_cfg.get("dual_source_order", []) or [])]
            if not dual_order:
                dual_order = ["INTRADAY", "EOD"]

            primary_source = dual_order[0]
            secondary_source = dual_order[1] if len(dual_order) > 1 else None
            logger.info(
                f"Dual-source profile active for {retrain_profile}: "
                f"pass1={primary_source}, pass2={secondary_source or 'SKIP'}"
            )

            try:
                primary_metrics = self.train(
                    min_date=min_date,
                    max_date=max_date,
                    retrain_profile=retrain_profile,
                    data_source=primary_source,
                    adaptive_spike_fallback_pct=adaptive_spike_fallback_pct,
                    adaptive_spike_min_samples=adaptive_spike_min_samples,
                    continue_from_existing=continue_from_existing,
                    allow_profile_pipeline=False,
                )
            except Exception as e:
                logger.warning(f"Dual-source primary pass ({primary_source}) failed: {e}")
                logger.warning("Falling through to secondary pass (EOD)")
                primary_metrics = {}

            secondary_metrics: Dict[str, float] = {}
            secondary_trainer: Optional["XGBTrainer"] = None
            if secondary_source:
                secondary_trainer = XGBTrainer(
                    seq_len=self.seq_len,
                    forward_window=self.forward_window,
                    test_size=self.test_size,
                    random_state=self.random_state,
                    model_paths=XGB_MODEL_PATHS_EOD,
                )
                secondary_metrics = secondary_trainer.train(
                    min_date=min_date,
                    max_date=max_date,
                    retrain_profile=retrain_profile,
                    data_source=secondary_source,
                    adaptive_spike_fallback_pct=adaptive_spike_fallback_pct,
                    adaptive_spike_min_samples=adaptive_spike_min_samples,
                    continue_from_existing=continue_from_existing,
                    allow_profile_pipeline=False,
                )

            stacking_summary = {"enabled": False, "reason": "secondary_source_missing"}
            if secondary_trainer is not None:
                try:
                    stacking_summary = self._train_stacking_models_from_dual(
                        secondary_trainer=secondary_trainer,
                        retrain_profile=retrain_profile,
                    )
                except Exception as e:
                    stacking_summary = {"enabled": False, "reason": f"stacking_train_error:{type(e).__name__}:{e}"}
                    logger.warning(f"Stacking meta training skipped: {e}")

            # Preserve existing stacking state if new training couldn't produce
            # stacking models but old models still exist on disk.
            if not stacking_summary.get("enabled") and Path(XGB_STACK_MODEL_PATHS.get("metadata", "")).exists():
                stacking_summary = {
                    "enabled": True,
                    "reason": "preserved_from_existing_models",
                    "aligned_samples": 0,
                    "min_required": int(STACKING_ENSEMBLE_CONFIG.get("min_aligned_samples", 8)),
                }
                logger.info(
                    "Preserved existing stacking state from disk models "
                    "(insufficient new aligned samples)"
                )

            manifest_payload = {
                "enabled": True,
                "timestamp": datetime.now().isoformat(),
                "profile": str(retrain_profile),
                "dual_source_order": dual_order,
                "ensemble": make_json_safe(DUAL_SOURCE_ENSEMBLE_CONFIG),
                "primary_model_paths": make_json_safe(self.model_paths),
                "secondary_model_paths": make_json_safe(XGB_MODEL_PATHS_EOD if secondary_source else {}),
                "stack_model_paths": make_json_safe(XGB_STACK_MODEL_PATHS if stacking_summary.get("enabled") else {}),
                "primary_metrics": make_json_safe(primary_metrics),
                "secondary_metrics": make_json_safe(secondary_metrics),
                "stacking": make_json_safe(stacking_summary),
            }
            atomic_json_write(manifest_payload, Path(DUAL_SOURCE_MANIFEST_PATH))

            merged_metrics = dict(primary_metrics)
            for k, v in secondary_metrics.items():
                merged_metrics[f"eod_{k}"] = v
            if bool(stacking_summary.get("enabled", False)):
                holdout = stacking_summary.get("holdout_metrics", {}) or {}
                for k, v in holdout.items():
                    merged_metrics[f"stack_{k}"] = float(v)
            return merged_metrics
        elif allow_profile_pipeline:
            # Mark dual manifest disabled for non-dual profiles/runs.
            disable_payload = {
                "enabled": False,
                "timestamp": datetime.now().isoformat(),
                "profile": str(retrain_profile),
                "reason": "single_source_training",
            }
            atomic_json_write(disable_payload, Path(DUAL_SOURCE_MANIFEST_PATH))

        # Prepare data
        X, y_dict, metadata = self.prepare_data(
            min_date=min_date,
            max_date=max_date,
            data_source=data_source,
        )

        # Phase 5: Build spike-extended feature matrix if cached DF exists.
        X_spike = None
        if self._cached_feature_df is not None and self._cached_spike_extra_cols:
            try:
                extra_cols = list(self._cached_spike_extra_cols)
                spike_full_cols = list(self.feature_columns) + extra_cols
                existing = [c for c in spike_full_cols if c in self._cached_feature_df.columns]
                if len(existing) == len(spike_full_cols):
                    X_spike_full, y_dict_spike, meta_spike = build_flat_sequences(
                        df=self._cached_feature_df,
                        seq_len=self.seq_len,
                        feature_cols=spike_full_cols,
                        return_metadata=True,
                        partition_cols=TRAINING_PARTITION_COLS,
                        time_col=self._cached_feature_time_col,
                    )
                    X_spike = X_spike_full
                    # Use main y_dict since targets are identical
                    logger.info(
                        f"Phase 5: Built spike-extended X with {len(extra_cols)} extra features "
                        f"→ {X_spike.shape}"
                    )
                else:
                    missing_x = set(spike_full_cols) - set(existing)
                    logger.warning(f"Spike extra columns missing: {missing_x}")
            except Exception as e:
                logger.warning(f"Phase 5 spike-extended build skipped: {e}")
                X_spike = None
        self._cached_feature_df = None  # Release memory
        self.training_diagnostics["continue_from_existing_requested"] = bool(continue_from_existing)
        self.training_diagnostics["retrain_profile"] = retrain_profile
        self.training_diagnostics["train_min_date"] = min_date
        self.training_diagnostics["train_max_date"] = max_date
        profile_cfg = RETRAIN_PROFILES.get(resolve_retrain_profile(retrain_profile), {}) or {}
        
        # Chronological split
        X_train, X_test, y_train, y_test, train_dates, _test_dates, test_metadata, train_metadata = self._split_data_chronological(
            X, y_dict, metadata
        )

        # Phase 5: Split spike-extended X identically.
        if X_spike is not None:
            X_spike_train, X_spike_test, _, _, _, _, _, _ = self._split_data_chronological(
                X_spike, y_dict, metadata
            )
        else:
            X_spike_train = None
            X_spike_test = None
        profile_sample_weights = self._compute_profile_sample_weights(train_dates, retrain_profile)
        decay_sample_weights = self._compute_time_decay_weights(train_dates)
        train_sample_weights = self._combine_sample_weights(profile_sample_weights, decay_sample_weights)
        self.training_diagnostics["sample_weighting_combined"] = bool(train_sample_weights is not None)

        # Spike-only light suppression (raw domain) before scaling.
        # Gain/Stop/Direction keep raw features unchanged.
        X_train_spike_raw, X_test_spike_raw, spike_suppression_active = self._apply_spike_feature_suppression(
            X_train,
            X_test,
        )

        # Phase 5: Apply suppression to spike-extended X if it exists.
        if X_spike_train is not None and X_spike_test is not None:
            spike_ext_stride = len(self.feature_columns) + len(self._cached_spike_extra_cols) if self._cached_spike_extra_cols else len(self.feature_columns)
            X_sup_train, X_sup_test, _ = self._apply_spike_feature_suppression(
                X_spike_train, X_spike_test, stride=spike_ext_stride
            )
            X_spike_train_suppressed = X_sup_train
            X_spike_test_suppressed = X_sup_test
        else:
            X_spike_train_suppressed = None
            X_spike_test_suppressed = None
        
        # Scale features
        logger.info("\n" + "=" * 60)
        logger.info("SCALING FEATURES")
        logger.info("=" * 60)
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        if spike_suppression_active:
            X_train_spike_scaled = self.scaler.transform(X_train_spike_raw)
            X_test_spike_scaled = self.scaler.transform(X_test_spike_raw)
        else:
            X_train_spike_scaled = X_train_scaled
            X_test_spike_scaled = X_test_scaled

        # Phase 5: Scale spike-extended features with dedicated scaler.
        if X_spike_train_suppressed is not None and X_spike_test_suppressed is not None:
            spike_scaler = RobustScaler(quantile_range=(5.0, 95.0))
            X_train_spike_ext_scaled = spike_scaler.fit_transform(X_spike_train_suppressed)
            X_test_spike_ext_scaled = spike_scaler.transform(X_spike_test_suppressed)
            self._spike_ext_scaler = spike_scaler
            logger.info(f"Phase 5: Scaled spike-extended train={X_train_spike_ext_scaled.shape}")
        else:
            X_train_spike_ext_scaled = None
            X_test_spike_ext_scaled = None
            self._spike_ext_scaler = None
        
        logger.info(f"✅ Scaled train: {X_train_scaled.shape}")
        logger.info(f"✅ Scaled test:  {X_test_scaled.shape}")

        # Inner temporal validation split for early stopping (prevents test leakage).
        val_ratio = float(XGB_TRAINING_CONFIG.get("early_stopping_val_split", 0.15))
        X_tr_scaled, X_val_scaled, y_tr, y_val, inner_train_mask, inner_val_mask = self._split_train_validation_chronological(
            X_train_scaled,
            y_train,
            train_dates=train_dates,
            val_ratio=val_ratio,
            return_masks=True,
        )
        if spike_suppression_active:
            X_tr_spike_scaled = X_train_spike_scaled[inner_train_mask]
            X_val_spike_scaled = X_train_spike_scaled[inner_val_mask]
        else:
            X_tr_spike_scaled = X_tr_scaled
            X_val_spike_scaled = X_val_scaled

        # Phase 5: Inner val split for spike-extended features.
        if X_train_spike_ext_scaled is not None:
            X_tr_spike_ext = X_train_spike_ext_scaled[inner_train_mask]
            X_val_spike_ext = X_train_spike_ext_scaled[inner_val_mask]
        else:
            X_tr_spike_ext = None
            X_val_spike_ext = None

        if train_sample_weights is not None:
            sample_weight_tr = np.asarray(train_sample_weights[inner_train_mask], dtype=np.float32)
            sample_weight_val = np.asarray(train_sample_weights[inner_val_mask], dtype=np.float32)
        else:
            sample_weight_tr = None
            sample_weight_val = None
        
        ttm_cfg = self._resolve_ttm_head_config()
        ttm_target = str(ttm_cfg.get("primary_target", "ttm_2")).strip().lower()
        self.training_diagnostics["ttm_head"] = make_json_safe(ttm_cfg)
        self.training_diagnostics["ttm_target_available"] = bool(ttm_target in y_train)

        # Train all models
        metrics = {}
        gain_warm_start = self._warm_start_path("gain", continue_from_existing)
        stop_warm_start = self._warm_start_path("stop", continue_from_existing)
        direction_warm_start = self._warm_start_path("direction", continue_from_existing)
        spike_warm_start = self._warm_start_path("spike", continue_from_existing)
        ttm_warm_start = self._warm_start_path(ttm_target, continue_from_existing) if bool(ttm_cfg.get("enabled", False)) else None
        self.training_diagnostics["warm_start_paths"] = {
            "gain": gain_warm_start,
            "stop": stop_warm_start,
            "direction": direction_warm_start,
            "spike": spike_warm_start,
            ttm_target: ttm_warm_start,
        }
        
        # =====================================================================
        # MODEL 1: GAIN (Regression)
        # =====================================================================
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING GAIN MODEL")
        logger.info("=" * 60)
        
        gain_params = XGB_TRAINING_CONFIG['xgb_params'].copy()
        gain_params.update(XGB_TRAINING_CONFIG.get("xgb_gain_params", {}))
        self._apply_profile_params_override(gain_params, profile_cfg, retrain_profile, "gain")
        gain_params['objective'] = 'reg:squarederror'
        gain_early_stopping_rounds = int(
            XGB_TRAINING_CONFIG.get(
                "gain_early_stopping_rounds",
                XGB_TRAINING_CONFIG.get('early_stopping_rounds', 50),
            )
        )
        
        gain_model = xgb.XGBRegressor(
            **gain_params,
            early_stopping_rounds=gain_early_stopping_rounds,
        )
        
        gain_model = self._train_with_early_stopping(
            gain_model,
            X_tr_scaled, y_tr['gain'],
            X_val_scaled, y_val['gain'],
            "GAIN",
            sample_weight_train=sample_weight_tr,
            sample_weight_val=sample_weight_val,
            warm_start_model=gain_warm_start,
        )
        
        gain_pred = gain_model.predict(X_test_scaled)
        gain_rmse = np.sqrt(np.mean((gain_pred - y_test['gain']) ** 2))
        gain_mae = np.mean(np.abs(gain_pred - y_test['gain']))
        
        logger.info(f"Test RMSE: {gain_rmse:.3f}")
        logger.info(f"Test MAE:  {gain_mae:.3f}")
        
        metrics['gain_rmse'] = gain_rmse
        metrics['gain_mae'] = gain_mae
        
        self.models['gain'] = gain_model
        self.feature_importances['gain'] = self._extract_feature_importance(gain_model, "GAIN")
        
        # =====================================================================
        # MODEL 2: STOP (Regression)
        # =====================================================================
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING STOP MODEL")
        logger.info("=" * 60)
        
        stop_params = XGB_TRAINING_CONFIG['xgb_params'].copy()
        stop_params.update(XGB_TRAINING_CONFIG.get("xgb_stop_params", {}))
        self._apply_profile_params_override(stop_params, profile_cfg, retrain_profile, "stop")
        stop_params['objective'] = 'reg:squarederror'
        stop_early_stopping_rounds = int(
            XGB_TRAINING_CONFIG.get(
                "stop_early_stopping_rounds",
                XGB_TRAINING_CONFIG.get('early_stopping_rounds', 50),
            )
        )
        
        stop_model = xgb.XGBRegressor(
            **stop_params,
            early_stopping_rounds=stop_early_stopping_rounds,
        )
        
        stop_model = self._train_with_early_stopping(
            stop_model,
            X_tr_scaled, y_tr['stop'],
            X_val_scaled, y_val['stop'],
            "STOP",
            sample_weight_train=sample_weight_tr,
            sample_weight_val=sample_weight_val,
            warm_start_model=stop_warm_start,
        )
        
        stop_pred = stop_model.predict(X_test_scaled)
        stop_rmse = np.sqrt(np.mean((stop_pred - y_test['stop']) ** 2))
        stop_mae = np.mean(np.abs(stop_pred - y_test['stop']))
        
        logger.info(f"Test RMSE: {stop_rmse:.3f}")
        logger.info(f"Test MAE:  {stop_mae:.3f}")
        
        metrics['stop_rmse'] = stop_rmse
        metrics['stop_mae'] = stop_mae
        
        self.models['stop'] = stop_model
        self.feature_importances['stop'] = self._extract_feature_importance(stop_model, "STOP")
        
        # =====================================================================
        # MODEL 3: DIRECTION (Classification)
        # =====================================================================
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING DIRECTION MODEL")
        logger.info("=" * 60)
        
        direction_params = XGB_TRAINING_CONFIG['xgb_params'].copy()
        direction_params.update(XGB_TRAINING_CONFIG.get("xgb_classifier_params", {}))
        direction_params.update(XGB_TRAINING_CONFIG.get("xgb_direction_params", {}))
        self._apply_profile_params_override(direction_params, profile_cfg, retrain_profile, "direction")
        if self._use_focal_loss("direction"):
            fl_cfg = XGB_TRAINING_CONFIG.get("focal_loss", {})
            direction_params["objective"] = self._get_focal_loss_objective()
            direction_params.pop("scale_pos_weight", None)
            logger.info(
                f"🔥 DIRECTION using Focal Loss "
                f"(α={fl_cfg.get('alpha', 0.75)}, γ={fl_cfg.get('gamma', 2.0)})"
            )
        else:
            direction_params['objective'] = 'binary:logistic'
            if bool(XGB_TRAINING_CONFIG.get("direction_class_weight", True)):
                raw_spw = float(self._compute_scale_pos_weight(y_tr['direction']))
                alpha = float(XGB_TRAINING_CONFIG.get("direction_scale_pos_weight_alpha", 1.0))
                cap = float(XGB_TRAINING_CONFIG.get("direction_scale_pos_weight_cap", 10.0))
                min_apply = float(XGB_TRAINING_CONFIG.get("direction_scale_pos_weight_min_apply", 1.2))
                alpha = max(0.0, min(1.0, alpha))
                cap = max(1.0, cap)
                min_apply = max(1.0, min_apply)

                direction_spw = 1.0 + max(0.0, (raw_spw - 1.0)) * alpha
                direction_spw = min(direction_spw, cap)
                self.training_diagnostics["direction_scale_pos_weight_raw"] = float(raw_spw)
                self.training_diagnostics["direction_scale_pos_weight_effective"] = float(direction_spw)
                self.training_diagnostics["direction_scale_pos_weight_alpha"] = float(alpha)
                self.training_diagnostics["direction_scale_pos_weight_cap"] = float(cap)

                if direction_spw >= min_apply:
                    direction_params['scale_pos_weight'] = direction_spw
                    logger.info(
                        f"⚖️  Direction scale_pos_weight applied: raw={raw_spw:.3f} -> effective={direction_spw:.3f} "
                        f"(alpha={alpha:.2f}, cap={cap:.2f})"
                    )
        
        direction_early_stopping_rounds = int(
            XGB_TRAINING_CONFIG.get(
                "direction_early_stopping_rounds",
                XGB_TRAINING_CONFIG.get('early_stopping_rounds', 50),
            )
        )
        direction_model = xgb.XGBClassifier(
            **direction_params,
            early_stopping_rounds=direction_early_stopping_rounds,
        )
        
        direction_model = self._train_with_early_stopping(
            direction_model,
            X_tr_scaled, y_tr['direction'],
            X_val_scaled, y_val['direction'],
            "DIRECTION",
            sample_weight_train=sample_weight_tr,
            sample_weight_val=sample_weight_val,
            warm_start_model=direction_warm_start,
        )
        
        direction_threshold = 0.5
        if bool(XGB_TRAINING_CONFIG.get("optimize_direction_threshold", True)):
            val_proba = direction_model.predict_proba(X_val_scaled)[:, 1]
            best_thr, best_score = 0.5, -1.0
            thr_metric = str(XGB_TRAINING_CONFIG.get("direction_threshold_metric", "accuracy")).lower()
            for thr in np.arange(0.35, 0.66, 0.01):
                pred_val = (val_proba >= thr).astype(int)
                if thr_metric == "balanced_accuracy":
                    score = self._balanced_accuracy(y_val['direction'], pred_val)
                elif thr_metric == "f1":
                    score = self._f1_score(y_val['direction'], pred_val)
                else:
                    score = float(np.mean(pred_val == y_val['direction']))
                if score > best_score:
                    best_score = score
                    best_thr = float(thr)
            direction_threshold = best_thr
            logger.info(f"🎯 Direction threshold tuned on val: {direction_threshold:.2f} ({thr_metric}={best_score:.3f})")
        self.training_diagnostics["direction_threshold"] = float(direction_threshold)
        direction_pred = (direction_model.predict_proba(X_test_scaled)[:, 1] >= direction_threshold).astype(int)
        direction_acc = np.mean(direction_pred == y_test['direction'])
        direction_bal_acc = self._balanced_accuracy(y_test['direction'], direction_pred)
        direction_f1 = self._f1_score(y_test['direction'], direction_pred)
        
        logger.info(f"Test Accuracy:          {direction_acc:.1%}")
        logger.info(f"Test Balanced Accuracy: {direction_bal_acc:.1%}")
        logger.info(f"Test F1 Score:          {direction_f1:.3f}")
        
        metrics['direction_accuracy'] = direction_acc
        metrics['direction_balanced_accuracy'] = direction_bal_acc
        metrics['direction_f1'] = direction_f1
        
        self.models['direction'] = direction_model
        self.feature_importances['direction'] = self._extract_feature_importance(direction_model, "DIRECTION")
        
        # =====================================================================
        # MODEL 4: SPIKE (Classification with rebalancing)
        # =====================================================================
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING SPIKE MODEL")
        logger.info("=" * 60)
        
        # Compute class imbalance
        pos_rate = np.mean(y_tr['spike'])
        neg_rate = 1.0 - pos_rate
        
        spike_params = XGB_TRAINING_CONFIG['xgb_params'].copy()
        spike_params.update(XGB_TRAINING_CONFIG.get("xgb_classifier_params", {}))
        spike_params.update(XGB_TRAINING_CONFIG.get("xgb_spike_params", {}))
        self._apply_profile_params_override(spike_params, profile_cfg, retrain_profile, "spike")
        if self._use_focal_loss("spike"):
            fl_cfg = XGB_TRAINING_CONFIG.get("focal_loss", {})
            spike_params["objective"] = self._get_focal_loss_objective()
            spike_params.pop("scale_pos_weight", None)
            logger.info(
                f"🔥 SPIKE using Focal Loss "
                f"(α={fl_cfg.get('alpha', 0.75)}, γ={fl_cfg.get('gamma', 2.0)})"
            )
        else:
            spike_params['objective'] = 'binary:logistic'
        spike_params['eval_metric'] = XGB_TRAINING_CONFIG.get("classifier_eval_metric", "logloss")
        
        # Apply rebalancing if enabled and needed (skip for focal loss — alpha handles it)
        if not self._use_focal_loss("spike") and bool(XGB_TRAINING_CONFIG.get("spike_class_weight", True)) and pos_rate > 0:
            raw_spw = float(self._compute_scale_pos_weight(y_tr['spike']))
            min_apply = max(1.0, float(XGB_TRAINING_CONFIG.get("spike_scale_pos_weight_min_apply", 1.05)))
            cap = max(1.0, float(XGB_TRAINING_CONFIG.get("spike_scale_pos_weight_cap", 10.0)))
            spike_spw = min(raw_spw, cap)
            self.training_diagnostics["spike_scale_pos_weight_raw"] = float(raw_spw)
            self.training_diagnostics["spike_scale_pos_weight_effective"] = float(spike_spw)
            self.training_diagnostics["spike_scale_pos_weight_cap"] = float(cap)
            if spike_spw >= min_apply:
                spike_params['scale_pos_weight'] = spike_spw
                logger.info(f"⚖️  Spike class imbalance: {pos_rate:.1%} positive")
                logger.info(
                    f"⚖️  Spike scale_pos_weight applied: raw={raw_spw:.3f} -> effective={spike_spw:.3f} "
                    f"(cap={cap:.2f})"
                )
        
        spike_early_stopping_rounds = int(
            XGB_TRAINING_CONFIG.get(
                "spike_early_stopping_rounds",
                XGB_TRAINING_CONFIG.get('early_stopping_rounds', 50),
            )
        )
        spike_model = xgb.XGBClassifier(
            **spike_params,
            early_stopping_rounds=spike_early_stopping_rounds,
        )
        
        spike_model = self._train_with_early_stopping(
            spike_model,
            X_tr_spike_ext if X_tr_spike_ext is not None else X_tr_spike_scaled,
            y_tr['spike'],
            X_val_spike_ext if X_val_spike_ext is not None else X_val_spike_scaled,
            y_val['spike'],
            "SPIKE",
            sample_weight_train=sample_weight_tr,
            sample_weight_val=sample_weight_val,
            warm_start_model=spike_warm_start,
        )
        
        spike_test_X = X_test_spike_ext_scaled if X_test_spike_ext_scaled is not None else X_test_spike_scaled
        spike_pred = spike_model.predict(spike_test_X)
        spike_acc = np.mean(spike_pred == y_test['spike'])
        spike_bal_acc = self._balanced_accuracy(y_test['spike'], spike_pred)
        spike_f1 = self._f1_score(y_test['spike'], spike_pred)
        
        logger.info(f"Test Accuracy:          {spike_acc:.1%}")
        logger.info(f"Test Balanced Accuracy: {spike_bal_acc:.1%}")
        logger.info(f"Test F1 Score:          {spike_f1:.3f}")
        
        metrics['spike_accuracy'] = spike_acc
        metrics['spike_balanced_accuracy'] = spike_bal_acc
        metrics['spike_f1'] = spike_f1
        
        self.models['spike'] = spike_model

        # Phase 5: Register spike-extended feature column names BEFORE extracting importance.
        if X_tr_spike_ext is not None:
            spike_ext_flat_names = [
                f"lag{lag:02d}_{col}"
                for lag in range(1, self.seq_len + 1)
                for col in (list(self.feature_columns) + (self._cached_spike_extra_cols or []))
            ]
            self.head_feature_columns["spike"] = spike_ext_flat_names
            logger.info(f"Phase 5: Registered {len(spike_ext_flat_names)} spike-extended feature columns")
        
        self.feature_importances['spike'] = self._extract_feature_importance(spike_model, "SPIKE")

        # =====================================================================
        # MODEL 5: TTM-2 (Optional Classification)
        # =====================================================================
        ttm_model: Optional[xgb.XGBClassifier] = None
        ttm_test_proba: Optional[np.ndarray] = None
        ttm_val_proba: Optional[np.ndarray] = None
        ttm_threshold = 0.5
        ttm_feature_names: List[str] = []
        if bool(ttm_cfg.get("enabled", False)):
            if ttm_target in y_tr and ttm_target in y_val and ttm_target in y_test:
                logger.info("\n" + "=" * 60)
                logger.info(f"TRAINING {ttm_target.upper()} MODEL")
                logger.info("=" * 60)

                X_tr_ttm, X_val_ttm, X_test_ttm, ttm_flat_idx, ttm_feature_names = self._build_ttm_feature_view(
                    X_tr_scaled,
                    X_val_scaled,
                    X_test_scaled,
                    ttm_cfg=ttm_cfg,
                )
                self.training_diagnostics[f"{ttm_target}_flat_feature_count"] = int(X_tr_ttm.shape[1])
                self.training_diagnostics[f"{ttm_target}_flat_feature_indices"] = [int(x) for x in ttm_flat_idx.tolist()]

                ttm_params = XGB_TRAINING_CONFIG["xgb_params"].copy()
                ttm_params.update(XGB_TRAINING_CONFIG.get("xgb_classifier_params", {}))
                ttm_params.update(ttm_cfg.get("xgb_params", {}) or {})
                self._apply_profile_params_override(ttm_params, profile_cfg, retrain_profile, ttm_target)
                if self._use_focal_loss(ttm_target):
                    fl_cfg = XGB_TRAINING_CONFIG.get("focal_loss", {})
                    ttm_params["objective"] = self._get_focal_loss_objective()
                    ttm_params.pop("scale_pos_weight", None)
                    logger.info(
                        f"🔥 {ttm_target.upper()} using Focal Loss "
                        f"(α={fl_cfg.get('alpha', 0.75)}, γ={fl_cfg.get('gamma', 2.0)})"
                    )
                else:
                    ttm_params["objective"] = str(ttm_cfg.get("objective", "binary:logistic"))
                ttm_params["eval_metric"] = str(ttm_cfg.get("eval_metric", XGB_TRAINING_CONFIG.get("classifier_eval_metric", "logloss")))

                if not self._use_focal_loss(ttm_target) and bool(ttm_cfg.get("class_weight", True)):
                    raw_spw = float(self._compute_scale_pos_weight(y_tr[ttm_target]))
                    min_apply = max(1.0, float(ttm_cfg.get("scale_pos_weight_min_apply", 1.05)))
                    cap = max(1.0, float(ttm_cfg.get("scale_pos_weight_cap", 6.0)))
                    ttm_spw = min(raw_spw, cap)
                    self.training_diagnostics[f"{ttm_target}_scale_pos_weight_raw"] = float(raw_spw)
                    self.training_diagnostics[f"{ttm_target}_scale_pos_weight_effective"] = float(ttm_spw)
                    self.training_diagnostics[f"{ttm_target}_scale_pos_weight_cap"] = float(cap)
                    if ttm_spw >= min_apply:
                        ttm_params["scale_pos_weight"] = ttm_spw
                        logger.info(
                            f"⚖️  {ttm_target.upper()} scale_pos_weight applied: raw={raw_spw:.3f} -> effective={ttm_spw:.3f}"
                        )

                ttm_early_stopping_rounds = int(ttm_cfg.get("early_stopping_rounds", XGB_TRAINING_CONFIG.get("early_stopping_rounds", 120)))
                ttm_model = xgb.XGBClassifier(
                    **ttm_params,
                    early_stopping_rounds=ttm_early_stopping_rounds,
                )

                ttm_head_weight = float(ttm_cfg.get("head_weight_vs_direction", 0.75))
                ttm_sample_weight_tr = None
                ttm_sample_weight_val = None
                if sample_weight_tr is not None:
                    ttm_sample_weight_tr = (np.asarray(sample_weight_tr, dtype=np.float32) * ttm_head_weight).astype(np.float32)
                if sample_weight_val is not None:
                    ttm_sample_weight_val = (np.asarray(sample_weight_val, dtype=np.float32) * ttm_head_weight).astype(np.float32)
                self.training_diagnostics[f"{ttm_target}_head_weight_vs_direction"] = float(ttm_head_weight)

                ttm_model = self._train_with_early_stopping(
                    ttm_model,
                    X_tr_ttm, y_tr[ttm_target],
                    X_val_ttm, y_val[ttm_target],
                    ttm_target.upper(),
                    sample_weight_train=ttm_sample_weight_tr,
                    sample_weight_val=ttm_sample_weight_val,
                    warm_start_model=ttm_warm_start,
                )

                ttm_val_proba = ttm_model.predict_proba(X_val_ttm)[:, 1]
                if bool(ttm_cfg.get("optimize_threshold", True)):
                    best_thr, best_score = 0.5, -1.0
                    thr_metric = str(ttm_cfg.get("threshold_metric", "balanced_accuracy")).lower()
                    for thr in np.arange(0.30, 0.81, 0.01):
                        pred_val = (ttm_val_proba >= thr).astype(int)
                        if thr_metric == "balanced_accuracy":
                            score = self._balanced_accuracy(y_val[ttm_target], pred_val)
                        elif thr_metric == "f1":
                            score = self._f1_score(y_val[ttm_target], pred_val)
                        else:
                            score = float(np.mean(pred_val == y_val[ttm_target]))
                        if score > best_score:
                            best_score = score
                            best_thr = float(thr)
                    ttm_threshold = best_thr
                    logger.info(
                        f"🎯 {ttm_target.upper()} threshold tuned on val: "
                        f"{ttm_threshold:.2f} ({thr_metric}={best_score:.3f})"
                    )
                self.training_diagnostics[f"{ttm_target}_threshold"] = float(ttm_threshold)

                ttm_test_proba = ttm_model.predict_proba(X_test_ttm)[:, 1]
                ttm_pred = (ttm_test_proba >= ttm_threshold).astype(int)
                ttm_acc = float(np.mean(ttm_pred == y_test[ttm_target]))
                ttm_bal_acc = float(self._balanced_accuracy(y_test[ttm_target], ttm_pred))
                ttm_f1 = float(self._f1_score(y_test[ttm_target], ttm_pred))
                metrics[f"{ttm_target}_accuracy"] = ttm_acc
                metrics[f"{ttm_target}_balanced_accuracy"] = ttm_bal_acc
                metrics[f"{ttm_target}_f1"] = ttm_f1

                logger.info(f"{ttm_target.upper()} Test Accuracy:          {ttm_acc:.1%}")
                logger.info(f"{ttm_target.upper()} Test Balanced Accuracy: {ttm_bal_acc:.1%}")
                logger.info(f"{ttm_target.upper()} Test F1 Score:          {ttm_f1:.3f}")

                self.models[ttm_target] = ttm_model
                self.head_feature_columns[ttm_target] = list(ttm_feature_names)
                self.feature_importances[ttm_target] = self._extract_feature_importance_named(
                    ttm_model,
                    ttm_target.upper(),
                    ttm_feature_names,
                )
            else:
                logger.warning(
                    f"TTM head enabled but target '{ttm_target}' missing in split targets. Available={list(y_tr.keys())}"
                )
                self.training_diagnostics[f"{ttm_target}_skipped_reason"] = "target_missing"
        
        # =====================================================================
        # COMPUTE PREDICTIONS FOR METADATA
        # =====================================================================
        dir_proba = direction_model.predict_proba(X_test_scaled)[:, 1]
        spike_proba_X = X_test_spike_ext_scaled if X_test_spike_ext_scaled is not None else X_test_spike_scaled
        spike_proba = spike_model.predict_proba(spike_proba_X)[:, 1]
        # Keep standard score for backward compatibility.
        allow_score_standard = dir_proba * spike_proba
        # Keep risk/reward score for diagnostics only.
        risk_reward_score = gain_pred / np.maximum(np.abs(stop_pred), 0.1)
        self.training_diagnostics["risk_reward_score_metric"] = "gain_absstop_ratio"

        # Validation-only outputs for threshold recommendations and stacking.
        gain_pred_val = gain_model.predict(X_val_scaled)
        stop_pred_val = stop_model.predict(X_val_scaled)
        dir_val_proba = direction_model.predict_proba(X_val_scaled)[:, 1]
        spike_val_X = X_val_spike_ext if X_val_spike_ext is not None else X_val_spike_scaled
        spike_val_proba = spike_model.predict_proba(spike_val_X)[:, 1]
        allow_val_score_standard = dir_val_proba * spike_val_proba
        val_metadata = [train_metadata[i] for i, keep in enumerate(inner_val_mask) if bool(keep)]

        sniper_score = None
        sniper_val_score = None
        gate_mode = str(ttm_cfg.get("gating_mode", "STANDARD")).upper()
        sniper_ttm_weight = float(ttm_cfg.get("sniper_ttm_weight", 0.70))
        if ttm_test_proba is not None:
            ttm_pow_test = np.power(np.clip(ttm_test_proba, 1e-6, 1.0), sniper_ttm_weight)
            sniper_score = allow_score_standard * ttm_pow_test
            if ttm_val_proba is not None:
                ttm_pow_val = np.power(np.clip(ttm_val_proba, 1e-6, 1.0), sniper_ttm_weight)
                sniper_val_score = allow_val_score_standard * ttm_pow_val

        allow_score = allow_score_standard
        allow_val_score = allow_val_score_standard
        score_gate_metric = "direction_x_spike"
        if gate_mode == "SNIPER" and sniper_score is not None:
            score_gate_metric = f"direction_x_spike_x_{ttm_target}_pow_{sniper_ttm_weight:.2f}"
            self.training_diagnostics["sniper_score_available"] = True

        self.training_diagnostics["gate_mode"] = gate_mode
        self.training_diagnostics["score_gate_metric"] = str(score_gate_metric)
        self.training_diagnostics["sniper_ttm_weight"] = float(sniper_ttm_weight)
        self.training_diagnostics["ttm_head_active"] = bool(ttm_test_proba is not None)
        
        # Compute adaptive spike threshold (volatility-based)
        fallback_spike_thr = float(
            adaptive_spike_fallback_pct
            if adaptive_spike_fallback_pct is not None
            else XGB_TRAINING_CONFIG.get("adaptive_spike_fallback_pct", 8.0)
        )
        min_atr_samples = int(
            adaptive_spike_min_samples
            if adaptive_spike_min_samples is not None
            else XGB_TRAINING_CONFIG.get("adaptive_spike_min_samples", 20)
        )
        adaptive_spike_threshold = fallback_spike_thr
        if "atr_normalized" in y_test:
            atr_norm = np.asarray(y_test["atr_normalized"], dtype=np.float64)
            atr_norm = atr_norm[np.isfinite(atr_norm) & (atr_norm > 0)]
            if atr_norm.size >= min_atr_samples:
                k = SMART_STRATEGY_CONFIG.get("volatility_multiplier", 1.5)
                adaptive_spike_threshold = float(np.percentile(k * atr_norm, 50))
        self.training_diagnostics["adaptive_spike_fallback_pct_used"] = float(fallback_spike_thr)
        self.training_diagnostics["adaptive_spike_min_samples_used"] = int(min_atr_samples)
        self.training_diagnostics["adaptive_spike_threshold_source"] = (
            "ATR_VOLATILITY" if adaptive_spike_threshold != fallback_spike_thr else "TRAINED"
        )

        self._build_stacking_artifacts(
            test_metadata=test_metadata,
            y_test=y_test,
            gain_pred=gain_pred,
            stop_pred=stop_pred,
            dir_proba=dir_proba,
            spike_proba=spike_proba,
            val_metadata=val_metadata,
            y_val=y_val,
            gain_pred_val=gain_pred_val,
            stop_pred_val=stop_pred_val,
            dir_val_proba=dir_val_proba,
            spike_val_proba=spike_val_proba,
        )
        
        # Save models and metadata
        self._save_models()
        self._save_metadata(
            X_test_scaled,
            y_test,
            gain_pred,
            stop_pred,
            dir_proba,
            spike_proba,
            allow_score,
            risk_reward_score,
            adaptive_spike_threshold,
            metrics,
            dir_val_proba,
            spike_val_proba,
            allow_val_score,
            gate_mode=gate_mode,
            allow_score_standard=allow_score_standard,
            allow_val_score_standard=allow_val_score_standard,
            ttm_2_proba=ttm_test_proba,
            ttm_2_val_proba=ttm_val_proba,
            sniper_score=sniper_score,
            sniper_val_score=sniper_val_score,
        )
        
        # Purged K-Fold CV audit (diagnostic overlay or model selection)
        if bool(XGB_TRAINING_CONFIG.get("use_purged_cv", False)):
            cv_cfg = XGB_TRAINING_CONFIG.get("purged_cv", {})
            audit_only = bool(cv_cfg.get("audit_only", True))
            if bool(cv_cfg.get("audit_enabled", True)):
                try:
                    cv_metrics = self._run_purged_cv_audit(
                        X, y_dict, metadata, retrain_profile,
                    )
                    if cv_metrics:
                        audit = LeakageAudit.compare(metrics, cv_metrics)
                        audit_report = LeakageAudit.report(audit)
                        for line in audit_report.split("\n"):
                            logger.info(line)
                        self.training_diagnostics["leakage_audit"] = make_json_safe(audit)
                        
                        if not audit_only:
                            # Model selection mode: promote CV-averaged metrics as primary.
                            for k, v in cv_metrics.items():
                                if isinstance(v, dict) and "mean" in v:
                                    cv_key = f"cv_{k}_mean"
                                    cv_std_key = f"cv_{k}_std"
                                    metrics[cv_key] = float(v["mean"])
                                    metrics[cv_std_key] = float(v.get("std", 0.0))
                            self.training_diagnostics["purged_model_selection"] = True
                            logger.info("PurgedKFold model selection active — CV metrics promoted")
                except Exception as e:
                    logger.warning(f"PurgedCV audit skipped: {e}")
                    import traceback
                    logger.debug(traceback.format_exc())
        
        return metrics
    
    def _save_metadata(
        self,
        X_test_scaled,
        y_test,
        gain_pred,
        stop_pred,
        dir_proba,
        spike_proba,
        allow_score,
        risk_reward_score,
        adaptive_spike_threshold,
        metrics,
        dir_thr_source,
        spike_thr_source,
        score_thr_source,
        gate_mode: str = "STANDARD",
        allow_score_standard: Optional[np.ndarray] = None,
        allow_val_score_standard: Optional[np.ndarray] = None,
        ttm_2_proba: Optional[np.ndarray] = None,
        ttm_2_val_proba: Optional[np.ndarray] = None,
        sniper_score: Optional[np.ndarray] = None,
        sniper_val_score: Optional[np.ndarray] = None,
    ):
        """
        Save comprehensive metadata with JSON-safe serialization and atomic writes.
        
        PRODUCTION-SAFE:
        - All numpy types converted to native Python types
        - Atomic file write (temp file → replace)
        - No partial corruption possible
        """
        
        def calculate_percentiles(arr, name):
            """Calculate percentiles and ensure JSON-safe types."""
            percentiles = {
                'p10': float(np.percentile(arr, 10)),
                'p25': float(np.percentile(arr, 25)),
                'p50': float(np.percentile(arr, 50)),
                'p75': float(np.percentile(arr, 75)),
                'p90': float(np.percentile(arr, 90)),
                'min': float(np.min(arr)),
                'max': float(np.max(arr)),
                'mean': float(np.mean(arr)),
                'std': float(np.std(arr)),
            }
            
            logger.info(f"{name} distribution:")
            logger.info(f"  Range: [{percentiles['min']:.3f}, {percentiles['max']:.3f}]")
            logger.info(f"  Mean:  {percentiles['mean']:.3f}")
            logger.info(f"  P50:   {percentiles['p50']:.3f}")
            
            return percentiles
        
        metadata = {
            'model_version': '11.0',
            'training_timestamp': datetime.now().isoformat(),
            'training_complete': True,
            
            # Architecture
            'effective_seq_len': int(getattr(self, '_effective_seq_len', self.seq_len)),
            'effective_feature_dim': int(getattr(self, '_effective_seq_len', self.seq_len) * self.n_de_features),
            'feature_dim': int(self.flat_dim),
            'sequence_dim': int(self.sequence_feature_dim),
            'seq_len': int(self.seq_len),
            'n_de_features': int(self.n_de_features),
            'forward_window': int(self.forward_window),
            'rolling_windows': [int(w) for w in ROLLING_WINDOWS],
            'min_expiry_rows': int(MIN_EXPIRY_ROWS),
            'random_seed': int(self.random_state),
            
            # Training config
            'train_split': float(XGB_TRAINING_CONFIG['train_split']),
            'model_profile_locked': bool(XGB_TRAINING_CONFIG.get('model_profile_locked', False)),
            'xgb_params': make_json_safe(XGB_TRAINING_CONFIG['xgb_params']),
            'xgb_gain_params': make_json_safe(XGB_TRAINING_CONFIG.get('xgb_gain_params', {})),
            'xgb_stop_params': make_json_safe(XGB_TRAINING_CONFIG.get('xgb_stop_params', {})),
            'xgb_direction_params': make_json_safe(XGB_TRAINING_CONFIG.get('xgb_direction_params', {})),
            'xgb_spike_params': make_json_safe(XGB_TRAINING_CONFIG.get('xgb_spike_params', {})),
            'ttm_head': make_json_safe(XGB_TRAINING_CONFIG.get('ttm_head', {})),
            'spike_feature_suppression': make_json_safe(XGB_TRAINING_CONFIG.get('spike_feature_suppression', {})),
            'early_stopping_rounds': int(XGB_TRAINING_CONFIG.get('early_stopping_rounds', 50)),
            'training_diagnostics': make_json_safe(self.training_diagnostics),
            'gate_mode': str(gate_mode).upper(),
            
            # Metrics
            'test_samples': int(len(X_test_scaled)),
            'metrics': make_json_safe(metrics),
            
            # Model outputs
            'model_outputs': {
                'gain': calculate_percentiles(gain_pred, 'Gain'),
                'stop': calculate_percentiles(stop_pred, 'Stop'),
                'direction': calculate_percentiles(dir_proba, 'Direction'),
                'spike': calculate_percentiles(spike_proba, 'Spike'),
                'spike_score': calculate_percentiles(allow_score, 'Spike Score'),
                'risk_reward_score': calculate_percentiles(risk_reward_score, 'Risk Reward Score'),
            },
            
            # Adaptive thresholds
            'adaptive_spike_threshold': float(adaptive_spike_threshold),
            
            # Feature importances (already JSON-safe from _extract_feature_importance)
            'feature_importances': make_json_safe(self.feature_importances),
            
            # Threshold recommendations
            'threshold_recommendations': {
                'SCALPER': {
                    'direction_prob': float(np.percentile(dir_thr_source, 35)),
                    'spike_prob': float(np.percentile(spike_thr_source, 30)),
                    'spike_score': float(np.percentile(score_thr_source, 45)),
                    'min_gain': 3.0,
                    'rr_ratio': 1.2,
                    'max_stop_pct': 15.0,
                },
                'INTRADAY': {
                    'direction_prob': float(np.percentile(dir_thr_source, 52)),
                    'spike_prob': float(np.percentile(spike_thr_source, 50)),
                    'spike_score': float(np.percentile(score_thr_source, 60)),
                    'min_gain': 5.0,
                    'rr_ratio': 1.5,
                    'max_stop_pct': 15.0,
                },
                'SWING': {
                    'direction_prob': float(np.percentile(dir_thr_source, 65)),
                    'spike_prob': float(np.percentile(spike_thr_source, 60)),
                    'spike_score': float(np.percentile(score_thr_source, 75)),
                    'min_gain': 8.0,
                    'rr_ratio': 2.0,
                    'max_stop_pct': 15.0,
                },
            },
        }

        if allow_score_standard is not None and len(np.asarray(allow_score_standard)) > 0:
            metadata["model_outputs"]["score_standard"] = calculate_percentiles(
                allow_score_standard,
                "Score Standard",
            )
        if ttm_2_proba is not None and len(np.asarray(ttm_2_proba)) > 0:
            metadata["model_outputs"]["ttm_2"] = calculate_percentiles(ttm_2_proba, "TTM-2")
        if sniper_score is not None and len(np.asarray(sniper_score)) > 0:
            metadata["model_outputs"]["sniper_score"] = calculate_percentiles(sniper_score, "Sniper Score")

        if gate_mode.upper() == "SNIPER" and allow_val_score_standard is not None and len(np.asarray(allow_val_score_standard)) > 0:
            metadata["threshold_recommendations_standard"] = {
                "SCALPER": {
                    "score_standard": float(np.percentile(allow_val_score_standard, 45)),
                },
                "INTRADAY": {
                    "score_standard": float(np.percentile(allow_val_score_standard, 60)),
                },
                "SWING": {
                    "score_standard": float(np.percentile(allow_val_score_standard, 75)),
                },
            }
        if ttm_2_val_proba is not None and len(np.asarray(ttm_2_val_proba)) > 0:
            metadata["ttm_threshold_recommendations"] = {
                "ttm_2_prob_scalper": float(np.percentile(ttm_2_val_proba, 55)),
                "ttm_2_prob_intraday": float(np.percentile(ttm_2_val_proba, 65)),
                "ttm_2_prob_swing": float(np.percentile(ttm_2_val_proba, 75)),
            }
        if sniper_val_score is not None and len(np.asarray(sniper_val_score)) > 0:
            metadata["threshold_recommendations_sniper"] = {
                "SCALPER": {"sniper_score": float(np.percentile(sniper_val_score, 45))},
                "INTRADAY": {"sniper_score": float(np.percentile(sniper_val_score, 60))},
                "SWING": {"sniper_score": float(np.percentile(sniper_val_score, 75))},
            }
        
        metadata_path = Path(self.model_paths['metadata'])
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Use atomic write to prevent corruption
        atomic_json_write(metadata, metadata_path)
        
        logger.info(f"✅ Adaptive spike threshold: {adaptive_spike_threshold:.2f}%")
    
    def _save_models(self):
        """Save all models and artifacts."""
        logger.info("\n" + "=" * 60)
        logger.info("SAVING MODELS")
        logger.info("=" * 60)
        
        model_dir = Path(self.model_paths['gain']).parent
        model_dir.mkdir(parents=True, exist_ok=True)

        for name, model in self.models.items():
            model_path = self.model_paths.get(name)
            if not model_path:
                logger.warning(f"Skipping save for head '{name}': no model path configured")
                continue
            model.save_model(model_path)
            logger.info(f"✅ Saved {name} model: {model_path}")

        scaler_path = self.model_paths['scaler']
        joblib.dump(self.scaler, scaler_path)
        logger.info(f"✅ Saved scaler: {scaler_path}")

        # Phase 5: Save spike scaler if extended schema was used.
        spike_scaler_path = self.model_paths.get("spike_scaler")
        if getattr(self, '_spike_ext_scaler', None) is not None and spike_scaler_path:
            joblib.dump(self._spike_ext_scaler, spike_scaler_path)
            logger.info(f"✅ Saved spike scaler: {spike_scaler_path}")

        feature_cols_path = self.model_paths['feature_columns']
        joblib.dump(self.feature_columns, feature_cols_path)
        logger.info(f"✅ Saved feature columns: {feature_cols_path}")

        for head_name, head_cols in self.head_feature_columns.items():
            key = f"{head_name}_feature_columns"
            head_path = self.model_paths.get(key)
            if not head_path:
                continue
            joblib.dump(list(head_cols), head_path)
            logger.info(f"✅ Saved {head_name} feature columns: {head_path}")
        
        logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run XGBoost training pipeline.")
    parser.add_argument("--min-date", dest="min_date", type=str, default=None, help="Minimum training date (YYYY-MM-DD).")
    parser.add_argument(
        "--profile",
        dest="profile",
        type=str,
        default="FULL_HISTORY",
        help="Retrain profile key from settings.RETRAIN_PROFILES.",
    )
    parser.add_argument(
        "--source",
        dest="data_source",
        type=str,
        default="AUTO",
        choices=["AUTO", "INTRADAY", "EOD", "HYBRID"],
        help="Training data source.",
    )
    parser.add_argument("--fresh", dest="fresh", action="store_true", help="Start fresh instead of continue-from-existing.")
    parser.add_argument("--yes", dest="yes", action="store_true", help="Skip interactive confirmation prompt.")
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("XGBOOST TRAINER v11.0 - SMART PRODUCTION")
    print("=" * 80)
    print("""
Features:
---------
✅ Early stopping (50 rounds)
✅ Time-series validation
✅ Adaptive spike rebalancing
✅ Feature importance export
✅ Volatility-based thresholds
✅ Comprehensive logging
✅ Zero data leakage
    ✅ Chronological splits only
✅ Atomic file writes (corruption-proof)
✅ JSON-safe serialization
    """)
    print("=" * 80)

    if not args.yes and len(sys.argv) == 1:
        input("\nPress Enter to start training...")
    
    try:
        trainer = XGBTrainer()
        metrics = trainer.train(
            min_date=args.min_date,
            retrain_profile=args.profile,
            data_source=args.data_source,
            continue_from_existing=not bool(args.fresh),
        )
        
        print("\n" + "=" * 80)
        print("✅ TRAINING COMPLETE")
        print("=" * 80)
        print("\nMetrics:")
        for k, v in metrics.items():
            print(f"  {k:25s}: {v:.4f}")
        print("=" * 80)
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)
