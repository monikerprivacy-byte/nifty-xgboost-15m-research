"""
predictor.py - SHAKTI Trading Desk v11.0 - PRODUCTION UNIFIED
============================================================
Complete production-grade prediction engine with:
- Trainer-aligned architecture (seq_len=20, 44 features, flat_dim=880)
- DataEngine integration (uses pre-computed moneyness_bucket)
- sequence_builder functions (exact trainer signatures)
- Cross-expiry aggregation (no expiry_date filter)
- sklearn API (XGBRegressor/XGBClassifier)
- Backward compatibility (predict_auto wrapper)
"""

import logging
import json
import os
import threading
import errno
import gc
import time
import resource
from datetime import date as date_type
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, Any, List, Tuple

from monitoring.timing_tracker import PredictionTimingTracker

import numpy as np
import pickle
import joblib
import polars as pl
import xgboost as xgb
import duckdb

from utils.duckdb_readonly import get_active_read_connection, open_read_connection
from settings import (
    DB_PATH,
    MONITORING_DB_PATH,
    DB_TABLE_NAME,
    INTRADAY_TABLE_NAME,
    MIN_EXPIRY_ROWS,
    INFERENCE_CONFIG,
    XGB_MODEL_PATHS,
    XGB_MODEL_PATHS_EOD,
    XGB_STACK_MODEL_PATHS,
    DUAL_SOURCE_ENSEMBLE_CONFIG,
    STACKING_ENSEMBLE_CONFIG,
    HYBRID_INTRADAY_EOD_CONFIG,
    DUAL_SOURCE_MANIFEST_PATH,
    SEQ_LEN,
    N_DE_FEATURES,
    FLAT_FEATURE_DIM,
    XGB_TRAINING_CONFIG,
    PREDICTION_CONFIG,
    AUTO_ENTRY_OPTIMIZATION,
    ATM_CORRELATION_GATE_CONFIG,
    STRIKE_CONFIG,
    RISK_MANAGEMENT,
    TRAINING_PARTITION_COLS,
    PARQUET_MIRROR_CONFIG,
    PREFER_PARQUET_FOR_INFERENCE,
    INDEX_SYMBOLS,
)
from utils.intraday_rollup import rollup_intraday_to_daily

logger = logging.getLogger(__name__)
LIVE_INTRADAY_GUARD_SEED_TABLE = "live_intraday_guard_seed"
PREDICT_ENGINEERED_CACHE_TTL_SEC = float(os.getenv("PREDICT_ENGINEERED_CACHE_TTL_SEC", "120.0"))
PREDICT_ENGINEERED_CACHE_MAX_ITEMS = max(4, int(os.getenv("PREDICT_ENGINEERED_CACHE_MAX_ITEMS", "48")))
INTRADAY_PAIRING_SOURCE_LABEL = "intraday_15m_compatible"
INTRADAY_PAIRING_SOURCE_FALLBACK_LABEL = f"{INTRADAY_PAIRING_SOURCE_LABEL}_fallback_date"


def _normalized_intraday_source_expr(column_name: str = "source") -> str:
    return f"COALESCE(UPPER(TRIM(CAST({column_name} AS VARCHAR))), '')"


def _intraday_15m_compatible_source_sql(column_name: str = "source") -> str:
    source_expr = _normalized_intraday_source_expr(column_name)
    return f"({source_expr} = 'LIVE_GATEWAY' OR {source_expr} LIKE '%15M%')"


def _is_intraday_15m_compatible_source(source: Any) -> bool:
    source_u = str(source or "").strip().upper()
    return bool(source_u) and (source_u == "LIVE_GATEWAY" or "15M" in source_u)


class PredictionEngine:
    """
    Production prediction engine with trainer-aligned architecture.
    
    Architecture:
    - Uses DataEngine pre-computed moneyness_bucket (integer)
    - Uses sequence_builder functions directly (exact signatures)
    - Cross-expiry aggregation (no expiry_date filter)
    - sklearn API (XGBRegressor/XGBClassifier)
    """
    _ARTIFACT_CACHE: Dict[str, Any] = {}
    _ARTIFACT_CACHE_LOCK = threading.Lock()
    _XGB_BYTES_CACHE: Dict[str, bytes] = {}
    _XGB_BYTES_CACHE_LOCK = threading.Lock()
    _ULTRA_HYBRID_MANIFEST_PATH = Path(__file__).resolve().parent / "models" / "ultra_hybrid" / "ultra_hybrid_manifest.json"
    
    def __init__(self):
        """Initialize prediction engine."""
        self._raise_nofile_soft_limit()
        self.models = {}
        self.secondary_models = {}
        self.scaler = None
        self.secondary_scaler = None
        self.feature_columns = []
        self.secondary_feature_columns = []
        self.dynamic_thresholds: Dict[str, float] = {}
        self.secondary_dynamic_thresholds: Dict[str, float] = {}
        self.spike_feature_suppression: Dict[str, Any] = {"enabled": False, "bounds": {}}
        self.spike_feature_columns: List[str] = []
        self.spike_flat_dim: int = 0
        self.spike_scaler: Any = None
        self.secondary_spike_feature_columns: List[str] = []
        self.secondary_spike_scaler: Any = None
        self.secondary_spike_feature_suppression: Dict[str, Any] = {"enabled": False, "bounds": {}}
        self.intraday_auto_config: Dict[str, float] = {}
        self.dual_blend_config: Dict[str, Any] = dict(DUAL_SOURCE_ENSEMBLE_CONFIG or {})
        self.stack_blend_config: Dict[str, Any] = dict(STACKING_ENSEMBLE_CONFIG or {})
        self.dual_models_loaded: bool = False
        self.stacking_models_loaded: bool = False
        self.stacking_models: Dict[str, xgb.XGBModel] = {}
        self.ttm_models: Dict[str, xgb.XGBModel] = {}
        self.ttm_feature_column_names: List[str] = []
        self.stacking_feature_order: List[str] = list(
            (STACKING_ENSEMBLE_CONFIG or {}).get(
                "feature_order",
                [
                    "gain_intraday", "gain_eod",
                    "stop_intraday", "stop_eod",
                    "direction_intraday", "direction_eod",
                    "spike_intraday", "spike_eod",
                ],
            )
        )
        self._strike_step_cache: Dict[str, float] = {}
        self._last_fetch_source: str = "NONE"
        self._model_load_fail_until_ts: float = 0.0
        self._model_load_fail_reason: str = ""
        self._model_load_lock = threading.Lock()
        self.is_loaded = False
        self.ultra_hybrid_segments: Dict[str, Dict[str, Any]] = {}
        self.ultra_hybrid_manifest: Dict[str, Any] = {}
        self.ultra_hybrid_enabled: bool = False
        self.ultra_symbol_head_overrides: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._index_symbols = {str(x).upper().strip() for x in (INDEX_SYMBOLS or []) if str(x).strip()}
        self._engineered_frame_cache: Dict[str, Dict[str, Any]] = {}
        self._engineered_frame_cache_lock = threading.Lock()
        
        # Configuration
        self.lookback_days = INFERENCE_CONFIG["lookback_days"]
        self.min_days_required = INFERENCE_CONFIG["min_days_required"]
        self.atm_range = max(1, int(INFERENCE_CONFIG.get("atm_range", 10) or 10))
        self.seq_len = SEQ_LEN
        self.n_features = N_DE_FEATURES
        self.flat_dim = FLAT_FEATURE_DIM
        
        self.data_engine = None
        self.timing_tracker = PredictionTimingTracker(MONITORING_DB_PATH)
        self.calibration_tracker = None
        
        logger.info(f"PredictionEngine initialized: seq_len={self.seq_len}, n_features={self.n_features}, flat_dim={self.flat_dim}")

    def _resolve_auto_entry_config(
        self,
        symbol: str,
        *,
        use_optimized_settings: bool = True,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        symbol_u = str(symbol or "").strip().upper()
        auto_cfg = dict(AUTO_ENTRY_OPTIMIZATION or {})
        if use_optimized_settings and self.intraday_auto_config:
            auto_cfg.update(self.intraday_auto_config)
        segment_type = "INDEX" if symbol_u in self._index_symbols else "STOCK"
        segment_overrides = auto_cfg.get("segment_overrides")
        if isinstance(segment_overrides, dict):
            segment_cfg = segment_overrides.get(segment_type)
            if isinstance(segment_cfg, dict):
                for key, value in segment_cfg.items():
                    if value is not None:
                        auto_cfg[key] = value
        if not use_optimized_settings:
            # Important: disabling optimized settings should disable strict auto-entry gates.
            auto_cfg["enabled"] = False
        if isinstance(overrides, dict):
            for key, value in overrides.items():
                if value is not None:
                    auto_cfg[key] = value
        auto_cfg["segment_type"] = segment_type
        return auto_cfg

    @staticmethod
    def _raise_nofile_soft_limit() -> None:
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            target = max(int(soft or 0), 8192)
            if hard > 0:
                target = min(target, int(hard))
            if target > int(soft or 0):
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except Exception:
            logger.warning("_raise_nofile_soft_limit: setrlimit failed")

    @staticmethod
    def _open_fd_count() -> int:
        try:
            return len(os.listdir("/dev/fd"))
        except Exception:
            return -1

    def _ensure_data_engine(self) -> None:
        if self.data_engine is not None:
            return
        from data_engine import DataEngine
        self.data_engine = DataEngine(atm_range=self.atm_range)
        logger.info("DataEngine initialized")

    def _ensure_calibration_tracker(self) -> None:
        if self.calibration_tracker is not None:
            return
        from monitoring.calibration_tracker import PredictionCalibrationTracker
        self.calibration_tracker = PredictionCalibrationTracker(MONITORING_DB_PATH)
        logger.info("PredictionCalibrationTracker initialized")

    def _log_prediction_calibration(self, result: Dict[str, Any]) -> None:
        try:
            self._ensure_calibration_tracker()
            self.calibration_tracker.log_prediction(
                symbol=str(result.get("symbol", "")),
                side=str(result.get("option_type", "CE")),
                result=result,
            )
        except Exception:
            logger.debug("Calibration log skipped (non-critical)")

    def _engineered_frame_cache_key(self, symbol: str, lookback_days: int) -> str:
        sym = str(symbol or "").strip().upper()
        days = max(1, int(lookback_days or self.lookback_days))
        return f"{sym}|{days}"

    def _engineered_frame_cache_get(
        self,
        *,
        symbol: str,
        lookback_days: int,
    ) -> Optional[Tuple[pl.DataFrame, str]]:
        cache_key = self._engineered_frame_cache_key(symbol, lookback_days)
        now_ts = time.time()
        ttl_sec = max(0.5, float(PREDICT_ENGINEERED_CACHE_TTL_SEC))
        with self._engineered_frame_cache_lock:
            for key in list(self._engineered_frame_cache.keys()):
                row = self._engineered_frame_cache.get(key) or {}
                if (now_ts - float(row.get("at", 0.0) or 0.0)) > ttl_sec:
                    self._engineered_frame_cache.pop(key, None)
            row = self._engineered_frame_cache.get(cache_key)
            if not isinstance(row, dict) or not row:
                return None
            df = row.get("df")
            source_used = str(row.get("source_used") or "UNKNOWN").strip() or "UNKNOWN"
            if not isinstance(df, pl.DataFrame) or df.is_empty():
                self._engineered_frame_cache.pop(cache_key, None)
                return None
            row["last_access_at"] = now_ts
            return df.clone(), source_used

    def _engineered_frame_cache_set(
        self,
        *,
        symbol: str,
        lookback_days: int,
        df: pl.DataFrame,
        source_used: str,
    ) -> None:
        if df is None or not isinstance(df, pl.DataFrame) or df.is_empty():
            return
        cache_key = self._engineered_frame_cache_key(symbol, lookback_days)
        now_ts = time.time()
        with self._engineered_frame_cache_lock:
            self._engineered_frame_cache[cache_key] = {
                "at": now_ts,
                "last_access_at": now_ts,
                "source_used": str(source_used or "UNKNOWN").strip() or "UNKNOWN",
                "df": df.clone(),
            }
            if len(self._engineered_frame_cache) > int(PREDICT_ENGINEERED_CACHE_MAX_ITEMS):
                overflow = len(self._engineered_frame_cache) - int(PREDICT_ENGINEERED_CACHE_MAX_ITEMS)
                stale_first = sorted(
                    self._engineered_frame_cache.items(),
                    key=lambda item: (
                        float((item[1] or {}).get("last_access_at", 0.0) or 0.0),
                        str(item[0]),
                    ),
                )
                for key, _row in stale_first[:overflow]:
                    self._engineered_frame_cache.pop(key, None)

    def _prepare_recent_feature_frame(
        self,
        *,
        symbol: str,
        lookback_days: int,
    ) -> Tuple[pl.DataFrame, str, str]:
        cached = self._engineered_frame_cache_get(symbol=symbol, lookback_days=lookback_days)
        if cached is not None:
            cached_df, cached_source = cached
            self._last_fetch_source = str(cached_source or "UNKNOWN")
            logger.info(
                f"Using engineered feature cache for {symbol} "
                f"(lookback: {lookback_days} days, rows={len(cached_df)})"
            )
            return cached_df, str(cached_source or "UNKNOWN"), ""

        start_dt = datetime.now() - timedelta(days=lookback_days)
        logger.info(f"Generating predictions for {symbol} (lookback: {lookback_days} days)")

        def _is_all_rows_cleaned_error(err: Exception) -> bool:
            msg = str(err or "").lower()
            return "strict cleaning removed all rows" in msg

        def _engineer_with_relaxed_cleaning(raw_df: pl.DataFrame, label: str) -> pl.DataFrame:
            if raw_df is None or raw_df.is_empty():
                return pl.DataFrame()
            try:
                df_relaxed = self.data_engine.engineer_all_features(
                    raw_df,
                    min_expiry_rows_override=1,
                )
                if not df_relaxed.is_empty():
                    logger.warning(
                        f"{label}: strict-cleaning fallback used min_expiry_rows_override=1 "
                        f"(rows={len(df_relaxed)})"
                    )
                return df_relaxed
            except Exception as relaxed_err:
                logger.warning(f"{label}: relaxed-cleaning fallback failed ({relaxed_err})")
                return pl.DataFrame()

        df_raw = self._fetch_recent_data(symbol, lookback_days)
        if df_raw.is_empty():
            logger.warning(f"No data found for {symbol}")
            return pl.DataFrame(), str(self._last_fetch_source or "UNKNOWN"), "No data found"

        logger.info(f"Raw data: {len(df_raw)} rows")

        source_used = str(self._last_fetch_source or "UNKNOWN")
        df_raw = self._apply_intraday_rollup_if_enabled(df_raw)
        engineered_ok = False
        try:
            df = self.data_engine.engineer_all_features(df_raw)
            engineered_ok = True
        except Exception as e:
            if _is_all_rows_cleaned_error(e):
                relaxed_df = _engineer_with_relaxed_cleaning(df_raw, f"{symbol}:primary")
                if not relaxed_df.is_empty():
                    df = relaxed_df
                    engineered_ok = True
                else:
                    e = ValueError("Strict cleaning removed ALL rows. Check data quality.")
            if source_used.startswith("INTRADAY") or source_used.startswith("HYBRID"):
                if not engineered_ok:
                    logger.warning(
                        f"{source_used} feature engineering failed for {symbol} ({e}). Falling back to EOD."
                    )
                    df_eod = self._fetch_recent_eod_data(symbol=symbol, start_date=start_dt)
                    if df_eod.is_empty():
                        if _is_all_rows_cleaned_error(e):
                            return pl.DataFrame(), source_used, "Feature engineering failed"
                        raise
                    self._last_fetch_source = "EOD_FALLBACK"
                    source_used = str(self._last_fetch_source or source_used)
                    try:
                        df = self.data_engine.engineer_all_features(df_eod)
                        engineered_ok = True
                    except Exception as e2:
                        if _is_all_rows_cleaned_error(e2):
                            relaxed_eod = _engineer_with_relaxed_cleaning(df_eod, f"{symbol}:eod_fallback")
                            if not relaxed_eod.is_empty():
                                df = relaxed_eod
                                engineered_ok = True
                            else:
                                return pl.DataFrame(), source_used, "Feature engineering failed"
                        else:
                            raise
            else:
                if _is_all_rows_cleaned_error(e):
                    return pl.DataFrame(), source_used, "Feature engineering failed"
                raise

        if df.is_empty():
            if source_used.startswith("INTRADAY") or source_used.startswith("HYBRID"):
                logger.warning(f"{source_used} produced empty features for {symbol}; retrying via EOD fallback.")
                df_eod = self._fetch_recent_eod_data(symbol=symbol, start_date=start_dt)
                if not df_eod.is_empty():
                    self._last_fetch_source = "EOD_FALLBACK"
                    source_used = str(self._last_fetch_source or source_used)
                    try:
                        df = self.data_engine.engineer_all_features(df_eod)
                    except Exception:
                        df = pl.DataFrame()
            if df.is_empty():
                logger.error("Feature engineering failed")
                return pl.DataFrame(), source_used, "Feature engineering failed"

        logger.info(f"After feature engineering: {len(df)} rows")
        time_col = self._sequence_time_col(df)
        df = self._augment_ultra_runtime_context_features(df, time_col=time_col)
        source_used = str(self._last_fetch_source or source_used or "UNKNOWN")
        self._engineered_frame_cache_set(
            symbol=symbol,
            lookback_days=lookback_days,
            df=df,
            source_used=source_used,
        )
        return df, source_used, ""

    @staticmethod
    def _table_exists(table_name: str) -> bool:
        try:
            active_conn = get_active_read_connection(DB_PATH)
            if active_conn is not None:
                conn = active_conn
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
            with open_read_connection(DB_PATH, logger=logger, context=f"predictor.table_exists:{table_name}") as conn:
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

    def _strike_step_for_symbol(self, symbol: str) -> float:
        sym = str(symbol or "").upper().strip()
        if sym in self._strike_step_cache:
            return float(self._strike_step_cache[sym])

        cfg_step = float(STRIKE_CONFIG.get(sym, {}).get("step", 0.0) or 0.0)
        step = cfg_step if cfg_step > 0 else 1.0
        try:
            with open_read_connection(DB_PATH, logger=logger, context=f"predictor.strike_step:{sym}") as conn:
                strike_sets: List[float] = []

                if self._table_exists(DB_TABLE_NAME):
                    rows = conn.execute(
                        f"""
                        SELECT DISTINCT CAST(strike AS DOUBLE) AS strike
                        FROM {DB_TABLE_NAME}
                        WHERE symbol = ?
                          AND option_type IN ('CE', 'PE')
                          AND strike > 0
                        ORDER BY strike
                        """,
                        [sym],
                    ).fetchall()
                    strike_sets.extend([float(r[0]) for r in rows if r and r[0] is not None])

                if self._table_exists(INTRADAY_TABLE_NAME):
                    rows = conn.execute(
                        f"""
                        SELECT DISTINCT CAST(strike AS DOUBLE) AS strike
                        FROM {INTRADAY_TABLE_NAME}
                        WHERE symbol = ?
                          AND option_type IN ('CE', 'PE')
                          AND strike > 0
                        ORDER BY strike
                        """,
                        [sym],
                    ).fetchall()
                    strike_sets.extend([float(r[0]) for r in rows if r and r[0] is not None])

                uniq = sorted({float(x) for x in strike_sets if float(x) > 0})
                if len(uniq) >= 2:
                    diffs = [uniq[i] - uniq[i - 1] for i in range(1, len(uniq)) if (uniq[i] - uniq[i - 1]) > 0]
                    if diffs:
                        med = float(np.median(np.array(diffs, dtype=np.float64)))
                        if med > 0:
                            step = med
        except Exception:
            logger.debug("_strike_step_from_cache: median calculation failed")

        self._strike_step_cache[sym] = float(step)
        return float(step)

    @staticmethod
    def _lot_size_for_symbol(symbol: str) -> int:
        sym = str(symbol or "").upper().strip()
        lot = int(STRIKE_CONFIG.get(sym, {}).get("lot_size", 0) or 0)
        return lot if lot > 0 else 1

    @staticmethod
    def _latest_intraday_contract_overlay(
        conn: duckdb.DuckDBPyConnection,
        *,
        symbol: str,
        option_type: str,
        resolved_expiry: Any,
        adjusted_strike: float,
    ) -> Dict[str, Any]:
        sym_u = str(symbol or "").strip().upper()
        side_u = str(option_type or "").strip().upper()
        expiry_txt = str(resolved_expiry or "").strip()
        strike = float(adjusted_strike or 0.0)
        if not sym_u or side_u not in {"CE", "PE"} or not expiry_txt or strike <= 0.0:
            return {}
        try:
            row = conn.execute(
                f"""
                SELECT
                    CAST(ts AS TIMESTAMP) AS ts,
                    close,
                    vol,
                    oi,
                    underlying_price,
                    COALESCE(CAST(source AS VARCHAR), '') AS source
                FROM {INTRADAY_TABLE_NAME}
                WHERE UPPER(TRIM(CAST(symbol AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                  AND UPPER(TRIM(CAST(option_type AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                  AND CAST(expiry_date AS DATE) = CAST(? AS DATE)
                  AND ABS(CAST(strike AS DOUBLE) - ?) <= 1e-6
                ORDER BY
                    CAST(ts AS TIMESTAMP) DESC,
                    CASE UPPER(TRIM(COALESCE(CAST(source AS VARCHAR), '')))
                        WHEN 'LIVE_GATEWAY' THEN 0
                        WHEN 'UPSTOX_WS_LIVE' THEN 1
                        WHEN 'DHAN_WS_LIVE' THEN 2
                        WHEN 'DHAN_LIVE' THEN 3
                        WHEN 'UPSTOX_API_15M' THEN 4
                        ELSE 5
                    END ASC
                LIMIT 1
                """,
                [sym_u, side_u, expiry_txt, strike],
            ).fetchone()
        except Exception:
            return {}
        if not row:
            return {}
        ts_val, close, vol, oi, underlying_price, source = row
        ts_iso = ""
        if isinstance(ts_val, datetime):
            ts_iso = ts_val.isoformat()
        elif ts_val not in (None, ""):
            ts_iso = str(ts_val)
        out: Dict[str, Any] = {
            "contract_updated_at": ts_iso,
            "underlying_updated_at": ts_iso,
            "contract_quote_source_used": str(source or "").strip(),
            "contract_quote_match_type": "exact_intraday",
            "contract_volume": float(vol or 0.0),
            "contract_oi": float(oi or 0.0),
        }
        if close is not None and float(close) > 0.0:
            out["current_price"] = float(close)
        if underlying_price is not None and float(underlying_price) > 0.0:
            out["underlying_price"] = float(underlying_price)
        return out
    
    def load_models(self) -> bool:
        """
        Load XGBoost models, scaler, and feature columns using sklearn API.
        
        Returns:
            bool: True if successful, False otherwise
        """
        if self.is_loaded:
            return True

        with self._model_load_lock:
            if self.is_loaded:
                return True
            try:
                now_ts = datetime.now().timestamp()
                if now_ts < float(self._model_load_fail_until_ts or 0.0):
                    logger.warning(
                        f"Model load cooldown active for {int(self._model_load_fail_until_ts - now_ts)}s "
                        f"(last_reason={self._model_load_fail_reason or 'unknown'})"
                    )
                    return False
                self.dual_models_loaded = False
                self.stacking_models_loaded = False
                self.secondary_models = {}
                self.secondary_scaler = None
                self.secondary_feature_columns = []
                self.secondary_dynamic_thresholds = {}
                self.secondary_spike_feature_suppression = {"enabled": False, "bounds": {}}
                self.stacking_models = {}

                # Load feature columns first
                feature_columns_path = XGB_MODEL_PATHS["feature_columns"]
                if not Path(feature_columns_path).exists():
                    logger.error(f"Feature columns not found: {feature_columns_path}")
                    return False

                self.feature_columns = self._load_serialized_artifact(feature_columns_path)
                logger.info(f"Loaded {len(self.feature_columns)} feature columns")
                self.n_features = int(len(self.feature_columns))
                self.flat_dim = int(self.seq_len * self.n_features)
                logger.info(f"Runtime feature contract: n_features={self.n_features}, flat_dim={self.flat_dim}")

                # Phase 5: Load per-head feature columns for spike-extended schema.
                spike_feature_cols_path = XGB_MODEL_PATHS.get("spike_feature_columns", "")
                if spike_feature_cols_path and Path(spike_feature_cols_path).exists():
                    self.spike_feature_columns = self._load_serialized_artifact(spike_feature_cols_path)
                    logger.info(f"Phase 5: Loaded {len(self.spike_feature_columns)} spike feature columns")
                    self.spike_flat_dim = int(len(self.spike_feature_columns))
                else:
                    self.spike_feature_columns = []
                    self.spike_flat_dim = 0

                # Phase 5: Load per-head scalers.
                spike_scaler_path = XGB_MODEL_PATHS.get("spike_scaler", "")
                if spike_scaler_path and Path(spike_scaler_path).exists():
                    self.spike_scaler = self._load_serialized_artifact(spike_scaler_path)
                    logger.info("Phase 5: Loaded spike scaler")
                else:
                    self.spike_scaler = None

                # Load scaler
                scaler_path = XGB_MODEL_PATHS["scaler"]
                if not Path(scaler_path).exists():
                    logger.error(f"Scaler not found: {scaler_path}")
                    return False

                self.scaler = self._load_serialized_artifact(scaler_path)
                logger.info(f"Loaded scaler from {scaler_path}")

                # Load models using sklearn API
                gain_path = XGB_MODEL_PATHS["gain"]
                if not Path(gain_path).exists():
                    logger.error(f"Gain model not found: {gain_path}")
                    return False
                self.models["gain"] = xgb.XGBRegressor()
                self._load_xgb_model_bytes_safe(self.models["gain"], gain_path, label="gain")
                self._apply_predict_threads(self.models["gain"])
                logger.info(f"Loaded gain model (Regressor)")

                stop_path = XGB_MODEL_PATHS["stop"]
                if not Path(stop_path).exists():
                    logger.error(f"Stop model not found: {stop_path}")
                    return False
                self.models["stop"] = xgb.XGBRegressor()
                self._load_xgb_model_bytes_safe(self.models["stop"], stop_path, label="stop")
                self._apply_predict_threads(self.models["stop"])
                logger.info(f"Loaded stop model (Regressor)")

                direction_path = XGB_MODEL_PATHS["direction"]
                if not Path(direction_path).exists():
                    logger.error(f"Direction model not found: {direction_path}")
                    return False
                self.models["direction"] = xgb.XGBClassifier()
                self._load_xgb_model_bytes_safe(self.models["direction"], direction_path, label="direction")
                self._apply_predict_threads(self.models["direction"])
                logger.info(f"Loaded direction model (Classifier)")

                spike_path = XGB_MODEL_PATHS["spike"]
                if not Path(spike_path).exists():
                    logger.error(f"Spike model not found: {spike_path}")
                    return False
                self.models["spike"] = xgb.XGBClassifier()
                self._load_xgb_model_bytes_safe(self.models["spike"], spike_path, label="spike")
                self._apply_predict_threads(self.models["spike"])
                logger.info(f"Loaded spike model (Classifier)")

                # Phase B: Load TTM head model (optional, gracefully skip if not available).
                ttm_path = XGB_MODEL_PATHS.get("ttm_2", "")
                ttm_fc_path = XGB_MODEL_PATHS.get("ttm_2_feature_columns", "")
                if ttm_path and Path(ttm_path).exists() and ttm_fc_path and Path(ttm_fc_path).exists():
                    self.ttm_models["ttm_2"] = xgb.XGBClassifier()
                    self._load_xgb_model_bytes_safe(self.ttm_models["ttm_2"], ttm_path, label="ttm_2")
                    self._apply_predict_threads(self.ttm_models["ttm_2"])
                    self.ttm_feature_column_names = list(self._load_serialized_artifact(ttm_fc_path) or [])
                    logger.info(f"Phase B: Loaded TTM-2 model ({len(self.ttm_feature_column_names)} features)")
                else:
                    self.ttm_models = {}
                    self.ttm_feature_column_names = []

                # Validate dimensions from actual model booster
                if "gain" in self.models:
                    actual_feat = self.models["gain"].get_booster().num_features()
                    if actual_feat and actual_feat > 0 and actual_feat != self.flat_dim:
                        self.flat_dim = int(actual_feat)
                        self.seq_len = max(1, int(round(self.flat_dim / max(1, self.n_features))))
                        logger.info(
                            f"Adjusted runtime contract from model booster: "
                            f"flat_dim={self.flat_dim}, seq_len={self.seq_len}, "
                            f"n_features={self.n_features}"
                        )

                self.is_loaded = True
                self._load_dynamic_thresholds()
                self._load_secondary_models_if_available()
                self._load_stacking_models_if_available()
                self._load_ultra_hybrid_models_if_available()
                logger.info("All models loaded successfully")
                self._model_load_fail_until_ts = 0.0
                self._model_load_fail_reason = ""
                return True
            
            except Exception as e:
                logger.error(f"Error loading models: {e}", exc_info=True)
                self._model_load_fail_until_ts = datetime.now().timestamp() + 30.0
                self._model_load_fail_reason = f"{type(e).__name__}:{e}"
                return False

    def _load_secondary_models_if_available(self) -> None:
        """
        Load secondary (EOD) model bundle for dual-source live blending.
        Safe no-op when manifest/config/files are unavailable.
        """
        self.dual_models_loaded = False
        if not bool(self.dual_blend_config.get("enabled", False)):
            return

        manifest_path = Path(DUAL_SOURCE_MANIFEST_PATH)
        if not manifest_path.exists():
            logger.info("Dual-source manifest not found; using primary models only.")
            return

        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f) or {}
            if not bool(manifest.get("enabled", False)):
                logger.info("Dual-source manifest disabled; using primary models only.")
                return
            self._optimize_target_weights_from_manifest(manifest)
        except Exception as e:
            logger.warning(f"Could not read dual-source manifest: {e}")
            return

        required = ["gain", "stop", "direction", "spike", "scaler", "feature_columns"]
        missing = [k for k in required if not Path(XGB_MODEL_PATHS_EOD.get(k, "")).exists()]
        if missing:
            logger.warning(f"Secondary model bundle missing keys: {missing}. Dual blend disabled.")
            return

        try:
            self.secondary_feature_columns = self._load_serialized_artifact(XGB_MODEL_PATHS_EOD["feature_columns"])
            if len(self.secondary_feature_columns) != self.n_features:
                logger.warning(
                    f"Secondary feature count mismatch: {len(self.secondary_feature_columns)} != {self.n_features}. "
                    "Dual blend disabled."
                )
                return
            if [str(x) for x in self.secondary_feature_columns] != [str(x) for x in self.feature_columns]:
                logger.warning("Secondary feature columns differ from primary. Dual blend disabled.")
                return

            self.secondary_scaler = self._load_serialized_artifact(XGB_MODEL_PATHS_EOD["scaler"])

            # Phase 5: Load secondary spike scaler and feature columns.
            secondary_spike_cols_path = XGB_MODEL_PATHS_EOD.get("spike_feature_columns", "")
            if secondary_spike_cols_path and Path(secondary_spike_cols_path).exists():
                self.secondary_spike_feature_columns = self._load_serialized_artifact(secondary_spike_cols_path)
                logger.info(f"Phase 5: Loaded {len(self.secondary_spike_feature_columns)} secondary spike feature columns")
            else:
                self.secondary_spike_feature_columns = []
            secondary_spike_scaler_path = XGB_MODEL_PATHS_EOD.get("spike_scaler", "")
            if secondary_spike_scaler_path and Path(secondary_spike_scaler_path).exists():
                self.secondary_spike_scaler = self._load_serialized_artifact(secondary_spike_scaler_path)
                logger.info("Phase 5: Loaded secondary spike scaler")
            else:
                self.secondary_spike_scaler = None

            self.secondary_models["gain"] = xgb.XGBRegressor()
            self._load_xgb_model_bytes_safe(self.secondary_models["gain"], XGB_MODEL_PATHS_EOD["gain"], label="eod_gain")
            self._apply_predict_threads(self.secondary_models["gain"])

            self.secondary_models["stop"] = xgb.XGBRegressor()
            self._load_xgb_model_bytes_safe(self.secondary_models["stop"], XGB_MODEL_PATHS_EOD["stop"], label="eod_stop")
            self._apply_predict_threads(self.secondary_models["stop"])

            self.secondary_models["direction"] = xgb.XGBClassifier()
            self._load_xgb_model_bytes_safe(self.secondary_models["direction"], XGB_MODEL_PATHS_EOD["direction"], label="eod_direction")
            self._apply_predict_threads(self.secondary_models["direction"])

            self.secondary_models["spike"] = xgb.XGBClassifier()
            self._load_xgb_model_bytes_safe(self.secondary_models["spike"], XGB_MODEL_PATHS_EOD["spike"], label="eod_spike")
            self._apply_predict_threads(self.secondary_models["spike"])

            eod_ttm_path = XGB_MODEL_PATHS_EOD.get("ttm_2", "")
            eod_ttm_fc_path = XGB_MODEL_PATHS_EOD.get("ttm_2_feature_columns", "")
            if eod_ttm_path and Path(eod_ttm_path).exists() and eod_ttm_fc_path and Path(eod_ttm_fc_path).exists():
                self.secondary_models["ttm_2"] = xgb.XGBClassifier()
                self._load_xgb_model_bytes_safe(self.secondary_models["ttm_2"], eod_ttm_path, label="eod_ttm_2")
                self._apply_predict_threads(self.secondary_models["ttm_2"])
                logger.info("Phase B: Loaded EOD TTM-2 model")
            self._load_secondary_dynamic_thresholds()
            self.dual_models_loaded = True
            logger.info("Loaded secondary EOD model bundle for dual-source blending.")
        except Exception as e:
            self.dual_models_loaded = False
            self.secondary_models = {}
            logger.warning(f"Secondary model bundle load failed: {e}")

    def _load_stacking_models_if_available(self) -> None:
        """
        Load stacking meta-model bundle for dual-source predictions.
        """
        self.stacking_models_loaded = False
        self.stacking_models = {}
        if not self.dual_models_loaded:
            return
        if not bool(self.stack_blend_config.get("enabled", False)):
            return
        manifest_path = Path(DUAL_SOURCE_MANIFEST_PATH)
        if manifest_path.exists():
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f) or {}
                stack_cfg = manifest.get("stacking", {}) or {}
                if not bool(stack_cfg.get("enabled", False)):
                    return
            except Exception:
                logger.debug("manifest stacking config: load failed")

        required = ["gain", "stop", "direction", "spike"]
        missing = [k for k in required if not Path(XGB_STACK_MODEL_PATHS.get(k, "")).exists()]
        if missing:
            logger.info(f"Stacking bundle missing keys: {missing}. Falling back to weighted dual blend.")
            return

        try:
            self.stacking_models["gain"] = xgb.XGBRegressor()
            self._load_xgb_model_bytes_safe(self.stacking_models["gain"], XGB_STACK_MODEL_PATHS["gain"], label="stack_gain")
            self._apply_predict_threads(self.stacking_models["gain"])

            self.stacking_models["stop"] = xgb.XGBRegressor()
            self._load_xgb_model_bytes_safe(self.stacking_models["stop"], XGB_STACK_MODEL_PATHS["stop"], label="stack_stop")
            self._apply_predict_threads(self.stacking_models["stop"])

            self.stacking_models["direction"] = xgb.XGBClassifier()
            self._load_xgb_model_bytes_safe(self.stacking_models["direction"], XGB_STACK_MODEL_PATHS["direction"], label="stack_direction")
            self._apply_predict_threads(self.stacking_models["direction"])

            self.stacking_models["spike"] = xgb.XGBClassifier()
            self._load_xgb_model_bytes_safe(self.stacking_models["spike"], XGB_STACK_MODEL_PATHS["spike"], label="stack_spike")
            self._apply_predict_threads(self.stacking_models["spike"])

            meta_path = Path(XGB_STACK_MODEL_PATHS.get("metadata", ""))
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f) or {}
                feature_order = list(meta.get("feature_order", []) or [])
                if feature_order:
                    self.stacking_feature_order = feature_order

            self.stacking_models_loaded = True
            logger.info("Loaded stacking meta-model bundle for dual-source inference.")
        except Exception as e:
            self.stacking_models_loaded = False
            self.stacking_models = {}
            logger.warning(f"Stacking model bundle load failed: {e}")

    @staticmethod
    def _resolve_project_path(path_like: Any) -> Path:
        raw = str(path_like or "").strip()
        if not raw:
            return Path("")
        p = Path(raw)
        if p.is_absolute():
            return p
        return (Path(__file__).resolve().parent / p).resolve()

    @staticmethod
    def _model_cls_for_head(head_name: str):
        return xgb.XGBClassifier if str(head_name).lower() in {"direction", "spike"} else xgb.XGBRegressor

    def _load_ultra_hybrid_models_if_available(self) -> None:
        self.ultra_hybrid_segments = {}
        self.ultra_hybrid_manifest = {}
        self.ultra_hybrid_enabled = False
        self.ultra_symbol_head_overrides = {}

        manifest_path = self._ULTRA_HYBRID_MANIFEST_PATH
        if not manifest_path.exists():
            logger.info("Ultra-hybrid manifest not found; using legacy predictor path.")
            return

        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f) or {}
        except Exception as e:
            logger.warning(f"Could not read ultra-hybrid manifest: {e}")
            return

        segments = manifest.get("segments", {}) or {}
        if not isinstance(segments, dict) or not segments:
            logger.info("Ultra-hybrid manifest has no segments; skipping.")
            return

        loaded = 0
        for segment_key, seg_cfg in segments.items():
            try:
                seg_payload = seg_cfg or {}
                heads = seg_payload.get("heads", {}) or {}
                if not isinstance(heads, dict):
                    logger.warning(f"Ultra-hybrid segment {segment_key}: invalid heads payload")
                    continue

                feature_cols_path = self._resolve_project_path(
                    seg_payload.get("feature_columns") or
                    seg_payload.get("feature_cols") or
                    (heads.get("feature_columns") if isinstance(heads, dict) else None) or
                    str(Path("models") / "ultra_hybrid" / str(segment_key).lower() / "feature_columns.pkl")
                )
                if not feature_cols_path.exists():
                    logger.warning(
                        f"Ultra-hybrid segment {segment_key}: feature_columns missing at {feature_cols_path}"
                    )
                    continue

                feature_columns = list(self._load_serialized_artifact(str(feature_cols_path)) or [])
                feature_columns = [str(c) for c in feature_columns if str(c).strip()]
                if not feature_columns:
                    logger.warning(f"Ultra-hybrid segment {segment_key}: empty feature column list")
                    continue

                required_heads = ("gain", "stop", "direction", "spike")
                seg_models: Dict[str, xgb.XGBModel] = {}
                missing_heads: List[str] = []
                for head_name in required_heads:
                    h_path = self._resolve_project_path(heads.get(head_name))
                    if not h_path.exists():
                        missing_heads.append(head_name)
                        continue
                    model_cls = self._model_cls_for_head(head_name)
                    model = model_cls()
                    self._load_xgb_model_bytes_safe(model, str(h_path), label=f"ultra_{segment_key}_{head_name}")
                    self._apply_predict_threads(model)
                    seg_models[head_name] = model

                if missing_heads:
                    logger.warning(
                        f"Ultra-hybrid segment {segment_key}: missing heads {missing_heads}; segment skipped."
                    )
                    continue

                # Optional head-wise feature schema split (backward-compatible):
                # when absent, each head uses the shared segment feature_columns.
                head_feature_cfg = seg_payload.get("head_feature_columns", {}) or {}
                if not isinstance(head_feature_cfg, dict):
                    head_feature_cfg = {}
                head_feature_columns: Dict[str, List[str]] = {}
                for head_name in required_heads:
                    head_cols: List[str] = []
                    raw_ref = head_feature_cfg.get(head_name)
                    try:
                        if isinstance(raw_ref, (list, tuple)):
                            head_cols = [str(c) for c in list(raw_ref) if str(c).strip()]
                        elif raw_ref is not None and str(raw_ref).strip():
                            ref_path = self._resolve_project_path(raw_ref)
                            if ref_path.exists():
                                loaded_cols = list(self._load_serialized_artifact(str(ref_path)) or [])
                                head_cols = [str(c) for c in loaded_cols if str(c).strip()]
                            else:
                                logger.warning(
                                    f"Ultra-hybrid segment {segment_key}: head feature file missing for "
                                    f"{head_name} at {ref_path}; using shared schema."
                                )
                    except Exception as e:
                        logger.warning(
                            f"Ultra-hybrid segment {segment_key}: failed loading head feature schema "
                            f"for {head_name}: {e}; using shared schema."
                        )
                        head_cols = []
                    if not head_cols:
                        head_cols = list(feature_columns)
                    head_feature_columns[head_name] = head_cols

                thresholds_in = seg_payload.get("segment_thresholds", {}) or {}
                thresholds: Dict[str, float] = {}
                for k in ("direction", "spike", "score", "min_gain", "rr_ratio", "max_stop_pct"):
                    if k not in thresholds_in:
                        continue
                    try:
                        thresholds[k] = float(thresholds_in[k])
                    except Exception:
                        continue

                training_context: Dict[str, Any] = {}
                raw_ctx = seg_payload.get("training_context")
                if isinstance(raw_ctx, dict):
                    training_context = dict(raw_ctx)
                if not training_context:
                    meta_path = self._resolve_project_path(
                        seg_payload.get("meta")
                        or str(Path("models") / "ultra_hybrid" / str(segment_key).lower() / "meta.json")
                    )
                    if meta_path.exists():
                        try:
                            with open(meta_path, "r", encoding="utf-8") as mf:
                                meta_obj = json.load(mf) or {}
                            if isinstance(meta_obj.get("training_context"), dict):
                                training_context = dict(meta_obj.get("training_context") or {})
                        except Exception:
                            training_context = {}

                self.ultra_hybrid_segments[str(segment_key)] = {
                    "models": seg_models,
                    "feature_columns": feature_columns,
                    "head_feature_columns": head_feature_columns,
                    "thresholds": thresholds,
                    "head_metrics": dict(seg_payload.get("head_metrics", {}) or {}),
                    "training_context": training_context,
                }
                loaded += 1
            except Exception as e:
                logger.warning(f"Ultra-hybrid segment {segment_key} load failed: {e}")

        self.ultra_hybrid_manifest = manifest
        # TEMP: Disable ultra-hybrid router until retrained on native 15m schema
        # (current ultra artifacts are July 7 — stale, wrong dimension).
        self.ultra_hybrid_enabled = False
        self.ultra_symbol_head_overrides = self._parse_symbol_head_overrides(
            raw_overrides=manifest.get("symbol_head_overrides"),
        )
        if self.ultra_hybrid_enabled:
            override_count = sum(len(v or {}) for v in self.ultra_symbol_head_overrides.values())
            logger.info(
                f"Loaded ultra-hybrid routing bundle ({loaded} segments): "
                f"{sorted(self.ultra_hybrid_segments.keys())}"
            )
            if override_count > 0:
                logger.info(f"Loaded ultra-hybrid symbol head overrides: {override_count} entries")
        else:
            logger.info("Ultra-hybrid routing bundle unavailable after validation; using legacy models.")

    def _is_index_symbol(self, symbol: str) -> bool:
        sym = str(symbol or "").strip().upper()
        if not sym:
            return False
        if sym in {"SENSEX", "BANKEX", "BSX", "BSESENSEX"}:
            return True
        if sym in self._index_symbols:
            return True
        return sym.startswith("NIFTY") or sym.startswith("BANKNIFTY")

    @staticmethod
    def _sanitize_symbol_head_override_cfg(raw_cfg: Any) -> Dict[str, Any]:
        cfg = raw_cfg if isinstance(raw_cfg, dict) else {}
        out: Dict[str, Any] = {}

        raw_thr = cfg.get("thresholds")
        if isinstance(raw_thr, dict):
            thr: Dict[str, float] = {}
            for k in ("direction", "spike"):
                if k not in raw_thr:
                    continue
                try:
                    thr[k] = float(np.clip(float(raw_thr[k]), 0.05, 0.95))
                except Exception:
                    continue
            if thr:
                out["thresholds"] = thr

        raw_reg = cfg.get("regression_adjustments")
        if isinstance(raw_reg, dict):
            reg_out: Dict[str, Dict[str, float]] = {}
            for head_name in ("gain", "stop"):
                h = raw_reg.get(head_name)
                if not isinstance(h, dict):
                    continue
                try:
                    scale = float(h.get("scale", 1.0))
                    bias = float(h.get("bias", 0.0))
                except Exception:
                    continue
                reg_out[head_name] = {
                    "scale": float(np.clip(scale, 0.25, 4.0)),
                    "bias": float(np.clip(bias, -100.0, 100.0)),
                }
            if reg_out:
                out["regression_adjustments"] = reg_out

        return out

    def _parse_symbol_head_overrides(self, raw_overrides: Any) -> Dict[str, Dict[str, Dict[str, Any]]]:
        out: Dict[str, Dict[str, Dict[str, Any]]] = {}
        if not isinstance(raw_overrides, dict):
            return out

        known_segments = {str(k).upper().strip() for k in self.ultra_hybrid_segments.keys()}
        if not known_segments:
            return out

        for seg_key, seg_payload in raw_overrides.items():
            seg_norm = str(seg_key or "").upper().strip()
            if seg_norm not in known_segments:
                continue
            if not isinstance(seg_payload, dict):
                continue
            seg_map: Dict[str, Dict[str, Any]] = {}
            for symbol, cfg in seg_payload.items():
                sym = str(symbol or "").upper().strip()
                if not sym:
                    continue
                sanitized = self._sanitize_symbol_head_override_cfg(cfg)
                if sanitized:
                    seg_map[sym] = sanitized
            if seg_map:
                out[seg_norm] = seg_map
        return out

    def _resolve_symbol_head_override(self, segment_key: str, symbol: str) -> Dict[str, Any]:
        seg_norm = str(segment_key or "").upper().strip()
        sym_norm = str(symbol or "").upper().strip()
        if not seg_norm or not sym_norm:
            return {}
        by_segment = self.ultra_symbol_head_overrides.get(seg_norm, {})
        if not isinstance(by_segment, dict):
            return {}
        cfg = by_segment.get(sym_norm)
        return dict(cfg) if isinstance(cfg, dict) else {}

    def _resolve_ultra_segment(self, symbol: str, source_used: str) -> Optional[str]:
        if not self.ultra_hybrid_enabled:
            return None
        src = str(source_used or "").upper().strip()
        intraday = src.startswith("INTRADAY") or src.startswith("HYBRID")
        is_index = self._is_index_symbol(symbol)
        sym = str(symbol or "").upper().strip()
        if intraday and is_index:
            # Allow symbol-scoped index shadow packs without disturbing NIFTY/BANKNIFTY routes.
            for alt_key in (
                f"INTRADAY_INDEX_15M_{sym}",
                "INTRADAY_INDEX_15M_BSE" if sym in {"SENSEX", "BANKEX"} else "",
            ):
                if alt_key and alt_key in self.ultra_hybrid_segments:
                    return alt_key
        seg = (
            "INTRADAY_INDEX_15M" if (intraday and is_index)
            else "INTRADAY_STOCKS_15M" if intraday
            else "EOD_INDEX" if is_index
            else "EOD_STOCKS"
        )
        return seg if seg in self.ultra_hybrid_segments else None

    @staticmethod
    def _finite_or_zero(v: Any) -> float:
        try:
            fv = float(v)
        except Exception:
            return 0.0
        return fv if np.isfinite(fv) else 0.0

    def _extract_row_feature_value(
        self,
        row: Optional[Dict[str, Any]],
        preferred_key: str,
        base_key: str,
    ) -> float:
        if not isinstance(row, dict):
            return 0.0
        if preferred_key in row:
            return self._finite_or_zero(row.get(preferred_key))
        if base_key in row:
            return self._finite_or_zero(row.get(base_key))
        return 0.0

    def _build_ultra_bucket_feature_payload(
        self,
        df: pl.DataFrame,
        bucket_df: pl.DataFrame,
        option_type: str,
        feature_columns: List[str],
        time_col: str,
    ) -> Optional[Dict[str, Any]]:
        if bucket_df is None or bucket_df.is_empty():
            return None
        if time_col not in bucket_df.columns:
            return None

        latest_point = bucket_df.select(pl.col(time_col).max()).item()
        latest_df = bucket_df.filter(pl.col(time_col) == latest_point)
        if latest_df.is_empty():
            return None

        sort_cols: List[str] = []
        desc: List[bool] = []
        if "expiry_date" in latest_df.columns:
            sort_cols.append("expiry_date")
            desc.append(True)
        if {"strike", "underlying_price"}.issubset(set(latest_df.columns)):
            latest_df = latest_df.with_columns(
                (pl.col("strike") - pl.col("underlying_price")).abs().alias("_atm_dist")
            )
            sort_cols.append("_atm_dist")
            desc.append(False)
        if "strike" in latest_df.columns:
            sort_cols.append("strike")
            desc.append(False)
        if sort_cols:
            latest_df = latest_df.sort(sort_cols, descending=desc)
        if "_atm_dist" in latest_df.columns:
            latest_df = latest_df.drop("_atm_dist")

        target_row = latest_df.row(0, named=True)
        if not isinstance(target_row, dict):
            return None

        other_side = "PE" if str(option_type).upper() == "CE" else "CE"
        mask = (
            pl.col("option_type").cast(pl.Utf8, strict=False).str.to_uppercase() == other_side
        )
        if "symbol" in df.columns and target_row.get("symbol") is not None:
            mask = mask & (pl.col("symbol") == target_row.get("symbol"))
        if time_col in df.columns and target_row.get(time_col) is not None:
            mask = mask & (pl.col(time_col) == target_row.get(time_col))
        if "expiry_date" in df.columns and target_row.get("expiry_date") is not None:
            mask = mask & (pl.col("expiry_date") == target_row.get("expiry_date"))
        if "strike" in df.columns and target_row.get("strike") is not None:
            mask = mask & (pl.col("strike") == target_row.get("strike"))

        pair_df = df.filter(mask)
        if pair_df.is_empty() and "moneyness_bucket" in df.columns and "moneyness_bucket" in bucket_df.columns:
            pair_mask = (
                (pl.col("option_type").cast(pl.Utf8, strict=False).str.to_uppercase() == other_side)
                & (pl.col(time_col) == target_row.get(time_col))
                & (pl.col("moneyness_bucket") == target_row.get("moneyness_bucket"))
            )
            if "symbol" in df.columns and target_row.get("symbol") is not None:
                pair_mask = pair_mask & (pl.col("symbol") == target_row.get("symbol"))
            if "expiry_date" in df.columns and target_row.get("expiry_date") is not None:
                pair_mask = pair_mask & (pl.col("expiry_date") == target_row.get("expiry_date"))
            pair_df = df.filter(pair_mask)

        pair_row = pair_df.row(0, named=True) if not pair_df.is_empty() else None
        ce_row = target_row if str(option_type).upper() == "CE" else pair_row
        pe_row = target_row if str(option_type).upper() == "PE" else pair_row

        vector_vals: List[float] = []
        for col in feature_columns:
            c = str(col)
            if c.startswith("ce_"):
                base = c[3:]
                vector_vals.append(self._extract_row_feature_value(ce_row, c, base))
            elif c.startswith("pe_"):
                base = c[3:]
                vector_vals.append(self._extract_row_feature_value(pe_row, c, base))
            else:
                vector_vals.append(self._extract_row_feature_value(target_row, c, c))

        points_used = int(bucket_df.select(pl.col(time_col).n_unique()).item())
        intraday_vol_ratio = self._extract_row_feature_value(
            target_row,
            "intraday_volatility_ratio",
            "intraday_volatility_ratio",
        )
        return {
            "vector": np.asarray(vector_vals, dtype=np.float32),
            "latest_point": latest_point,
            "days_used": min(max(points_used, 1), int(self.seq_len)),
            "paired": bool(pair_row),
            "symbol": str(target_row.get("symbol") or ""),
            "intraday_volatility_ratio": float(intraday_vol_ratio or 1.0),
        }

    def _predict_bucket_ultra(
        self,
        segment_key: str,
        df: pl.DataFrame,
        bucket_df: pl.DataFrame,
        option_type: str,
        time_col: str,
    ) -> Optional[Dict[str, Any]]:
        seg = self.ultra_hybrid_segments.get(str(segment_key))
        if not seg:
            return None
        feature_columns = list(seg.get("feature_columns") or [])
        head_feature_columns = seg.get("head_feature_columns") or {}
        models = seg.get("models") or {}
        if not feature_columns or not models:
            return None

        required_heads = ("gain", "stop", "direction", "spike")
        head_cols_map: Dict[str, List[str]] = {}
        for head_name in required_heads:
            cols = head_feature_columns.get(head_name) if isinstance(head_feature_columns, dict) else None
            cols = [str(c) for c in list(cols or []) if str(c).strip()]
            if not cols:
                cols = list(feature_columns)
            head_cols_map[head_name] = cols

        payload_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        first_payload: Optional[Dict[str, Any]] = None
        head_vectors: Dict[str, np.ndarray] = {}
        for head_name in required_heads:
            cols = head_cols_map.get(head_name, [])
            key = tuple(cols)
            payload = payload_cache.get(key)
            if payload is None:
                payload = self._build_ultra_bucket_feature_payload(
                    df=df,
                    bucket_df=bucket_df,
                    option_type=option_type,
                    feature_columns=cols,
                    time_col=time_col,
                )
                if not payload:
                    return None
                payload_cache[key] = payload
            if first_payload is None:
                first_payload = payload

            x = payload["vector"].reshape(1, -1)
            if x.shape[1] != len(cols):
                logger.warning(
                    f"Ultra-hybrid feature width mismatch for {segment_key}/{head_name}: "
                    f"{x.shape[1]} != {len(cols)}"
                )
                return None
            head_vectors[head_name] = x

        if first_payload is None:
            return None

        raw_ctx = dict(seg.get("training_context") or {})
        ctx_flags = dict(raw_ctx.get("flags", {}) or {})
        vol_cfg = dict(raw_ctx.get("vol_scaling", {}) or {})
        vol_scaling_enabled = bool(vol_cfg.get("enabled", False) or ctx_flags.get("vol_scaling_enabled", False))
        vol_ratio = 1.0
        if vol_scaling_enabled:
            try:
                vol_ratio = float(first_payload.get("intraday_volatility_ratio", 1.0) or 1.0)
            except Exception:
                vol_ratio = 1.0
            clip_min = float(vol_cfg.get("clip_min", 0.6) or 0.6)
            clip_max = float(vol_cfg.get("clip_max", 1.8) or 1.8)
            if clip_max < clip_min:
                clip_min, clip_max = clip_max, clip_min
            vol_ratio = float(np.clip(vol_ratio, clip_min, clip_max))

        gain_pred = float(models["gain"].predict(head_vectors["gain"])[0])
        stop_pred = float(models["stop"].predict(head_vectors["stop"])[0])
        symbol_override = self._resolve_symbol_head_override(
            segment_key=str(segment_key),
            symbol=str(first_payload.get("symbol") or ""),
        )
        reg_adj = dict(symbol_override.get("regression_adjustments") or {})
        gain_adj = reg_adj.get("gain") if isinstance(reg_adj.get("gain"), dict) else {}
        stop_adj = reg_adj.get("stop") if isinstance(reg_adj.get("stop"), dict) else {}
        if gain_adj:
            gain_scale = float(gain_adj.get("scale", 1.0))
            gain_bias = float(gain_adj.get("bias", 0.0))
            gain_pred = float((gain_pred * gain_scale) + gain_bias)
        if stop_adj:
            stop_scale = float(stop_adj.get("scale", 1.0))
            stop_bias = float(stop_adj.get("bias", 0.0))
            stop_pred = float((stop_pred * stop_scale) + stop_bias)
        if vol_scaling_enabled:
            gain_pred = float(gain_pred * vol_ratio)
            stop_pred = float(stop_pred * vol_ratio)
        direction_prob = float(models["direction"].predict_proba(head_vectors["direction"])[0][1])
        spike_prob = float(models["spike"].predict_proba(head_vectors["spike"])[0][1])

        gain_pred = float(np.clip(gain_pred, -100.0, 300.0))
        stop_pred = float(np.clip(stop_pred, -PREDICTION_CONFIG["max_stop_pct"], -0.5))
        direction_prob = float(np.clip(direction_prob, 0.0, 1.0))
        spike_prob = float(np.clip(spike_prob, 0.0, 1.0))

        ctx_quality = dict(raw_ctx.get("quality", {}) or {})
        ctx_penalty = dict(raw_ctx.get("penalty_recommendation", {}) or {})
        ctx_split = dict(raw_ctx.get("split_window", {}) or {})
        eff_thresholds = dict(seg.get("thresholds") or {})
        o_thr = dict(symbol_override.get("thresholds") or {})
        for key in ("direction", "spike"):
            if key in o_thr:
                try:
                    eff_thresholds[key] = float(o_thr[key])
                except Exception:
                    continue
        model_context = {
            "schema_version": str(raw_ctx.get("schema_version", "")),
            "run_id": str(raw_ctx.get("run_id", "")),
            "run_type": str(raw_ctx.get("run_type", "")),
            "segment": str(raw_ctx.get("segment", segment_key)),
            "source": str(raw_ctx.get("source", "")),
            "feature_mode": str(raw_ctx.get("feature_mode", "")),
            "created_at": str(raw_ctx.get("created_at", "")),
            "train_end": str(ctx_split.get("train_end", "")),
            "val_end": str(ctx_split.get("val_end", "")),
            "test_end": str(ctx_split.get("test_end", "")),
            "train_data_age_hours": float(ctx_quality.get("train_data_age_hours", 0.0) or 0.0),
            "known_gap_hours": float(ctx_quality.get("known_gap_hours", 0.0) or 0.0),
            "network_issue_flag": bool(ctx_flags.get("net_issue", False)),
            "eod_only_training": bool(ctx_flags.get("eod_only_training", False)),
            "intraday_only_training": bool(ctx_flags.get("intraday_only_training", False)),
            "mode_mismatch": bool(ctx_flags.get("mode_mismatch", False)),
            "stale_train_gap": bool(ctx_flags.get("stale_train_gap", False)),
            "leakage_suspected": bool(ctx_flags.get("leakage_suspected", False)),
            "suggested_penalty_pct": float(ctx_penalty.get("suggested_penalty_pct", 0.0) or 0.0),
            "severity": str(ctx_penalty.get("severity", "none")),
            "vol_scaling_enabled": bool(vol_scaling_enabled),
            "volatility_ratio_applied": float(vol_ratio),
            "notes": list(raw_ctx.get("notes") or [])[:6],
        }
        if bool(symbol_override):
            model_context["symbol_override_applied"] = True
            model_context["symbol_override_scope"] = {
                "thresholds": list(o_thr.keys()),
                "regression_adjustments": list(reg_adj.keys()),
            }

        out = {
            "gain": gain_pred,
            "stop": stop_pred,
            "direction": direction_prob,
            "spike": spike_prob,
            "ensemble_mode": "ultra_hybrid_router",
            "segment_key": str(segment_key),
            "segment_thresholds": eff_thresholds,
            "rr_ratio": abs(gain_pred / stop_pred) if stop_pred != 0 else 0.0,
            "spike_score": direction_prob * spike_prob,
            "days_used": int(first_payload.get("days_used", 1)),
            "was_padded": False,
            "sequences_available": 1,
            "latest_sequence_date": str(first_payload.get("latest_point")),
            "ce_pe_pair_matched": bool(first_payload.get("paired", False)),
            "vol_scaling_enabled": bool(vol_scaling_enabled),
            "volatility_ratio_applied": float(vol_ratio),
            "feature_schema_mode": "split"
            if any(head_cols_map.get(h, []) != feature_columns for h in required_heads)
            else "shared",
            "symbol_override_applied": bool(symbol_override),
            "model_context": model_context,
        }
        return out

    def _global_dual_weights(self) -> Tuple[float, float]:
        w_intraday = float(self.dual_blend_config.get("intraday_weight", 0.75))
        w_eod = float(self.dual_blend_config.get("eod_weight", 0.25))
        w_sum = w_intraday + w_eod
        if w_sum <= 0:
            return 0.75, 0.25
        return float(w_intraday / w_sum), float(w_eod / w_sum)

    def _resolve_dual_weights(self, target_key: str) -> Tuple[float, float]:
        """
        Resolve dual-source blend weights for a specific target.
        Falls back to global weights when no target-specific config exists.
        """
        base_intraday, base_eod = self._global_dual_weights()
        target_weights = (self.dual_blend_config.get("target_weights", {}) or {})
        cfg = target_weights.get(str(target_key), {}) if isinstance(target_weights, dict) else {}
        if not isinstance(cfg, dict) or not cfg:
            return base_intraday, base_eod

        w_intraday = float(cfg.get("intraday", base_intraday))
        w_eod = float(cfg.get("eod", base_eod))
        w_sum = w_intraday + w_eod
        if w_sum <= 0:
            return base_intraday, base_eod
        return float(w_intraday / w_sum), float(w_eod / w_sum)

    def _resolve_spike_feature_cols(self) -> Optional[List[str]]:
        """Resolve non-flat spike feature column names for build_flat_sequences."""
        if not self.spike_feature_columns or not self.feature_columns:
            return None
        # spike_feature_columns are flat (e.g. "lag01_ce_volume_ratio").
        # In the spike-extended train, they are base cols + extra cols.
        # Reconstruct by stripping lag prefix from the first seq_len entries.
        base_flat = set(
            f"lag{lag:02d}_{col}"
            for lag in range(1, self.seq_len + 1)
            for col in self.feature_columns
        )
        extra_flat = [c for c in self.spike_feature_columns if c not in base_flat]
        if not extra_flat:
            return None
        # Deduplicate to non-flat base names.
        extra_nonflat = sorted(set(
            c.split("_", 1)[1] if c.startswith("lag") and "_" in c else c
            for c in extra_flat
        ))
        return list(self.feature_columns) + extra_nonflat

    def _optimize_target_weights_from_manifest(self, manifest: Dict[str, Any]) -> None:
        """
        Auto-derive model-wise target weights from dual-manifest metrics.
        Manual target_weights entries (if provided in settings) override auto values.
        """
        if not bool(self.dual_blend_config.get("auto_optimize_by_manifest", True)):
            return
        primary = (manifest.get("primary_metrics", {}) or {})
        secondary = (manifest.get("secondary_metrics", {}) or {})
        if not primary or not secondary:
            return

        default_intraday, default_eod = self._global_dual_weights()

        bounds_cfg = self.dual_blend_config.get("auto_weight_bounds", {}) or {}
        min_intraday = float(bounds_cfg.get("min_intraday", 0.30))
        max_intraday = float(bounds_cfg.get("max_intraday", 0.85))
        min_intraday = max(0.0, min(1.0, min_intraday))
        max_intraday = max(min_intraday, min(1.0, max_intraday))

        def _safe(v: Any) -> Optional[float]:
            try:
                fv = float(v)
            except Exception:
                return None
            if not np.isfinite(fv):
                return None
            return fv

        def _clamp_intraday(w_intraday: float) -> float:
            return float(min(max_intraday, max(min_intraday, w_intraday)))

        def _weight_lower_better(p_val: Optional[float], s_val: Optional[float]) -> Tuple[float, float]:
            if p_val is None or s_val is None or p_val <= 0 or s_val <= 0:
                return default_intraday, default_eod
            p_inv = 1.0 / p_val
            s_inv = 1.0 / s_val
            denom = p_inv + s_inv
            if denom <= 0:
                return default_intraday, default_eod
            w_intraday = _clamp_intraday(p_inv / denom)
            return w_intraday, float(1.0 - w_intraday)

        def _weight_higher_better(p_val: Optional[float], s_val: Optional[float]) -> Tuple[float, float]:
            if p_val is None or s_val is None:
                return default_intraday, default_eod
            p_pos = max(0.0, p_val)
            s_pos = max(0.0, s_val)
            denom = p_pos + s_pos
            if denom <= 0:
                return default_intraday, default_eod
            w_intraday = _clamp_intraday(p_pos / denom)
            return w_intraday, float(1.0 - w_intraday)

        gain_w = _weight_lower_better(
            _safe(primary.get("gain_rmse")),
            _safe(secondary.get("gain_rmse")),
        )
        stop_w = _weight_lower_better(
            _safe(primary.get("stop_rmse")),
            _safe(secondary.get("stop_rmse")),
        )

        p_dir = _safe(primary.get("direction_balanced_accuracy"))
        s_dir = _safe(secondary.get("direction_balanced_accuracy"))
        if p_dir is None or s_dir is None:
            p_dir = _safe(primary.get("direction_f1"))
            s_dir = _safe(secondary.get("direction_f1"))
        direction_w = _weight_higher_better(p_dir, s_dir)

        p_spike_ba = _safe(primary.get("spike_balanced_accuracy"))
        s_spike_ba = _safe(secondary.get("spike_balanced_accuracy"))
        p_spike_f1 = _safe(primary.get("spike_f1"))
        s_spike_f1 = _safe(secondary.get("spike_f1"))

        def _spike_score(ba: Optional[float], f1: Optional[float]) -> float:
            ba_v = 0.5 if ba is None else max(0.0, ba)
            f1_v = 0.0 if f1 is None else max(0.0, f1)
            return float((0.75 * ba_v) + (0.25 * f1_v))

        spike_w = _weight_higher_better(
            _spike_score(p_spike_ba, p_spike_f1),
            _spike_score(s_spike_ba, s_spike_f1),
        )

        thresholds_intraday = float((direction_w[0] + spike_w[0]) / 2.0)
        thresholds_intraday = _clamp_intraday(thresholds_intraday)
        thresholds_w = (thresholds_intraday, float(1.0 - thresholds_intraday))

        auto_target_weights = {
            "gain": {"intraday": gain_w[0], "eod": gain_w[1]},
            "stop": {"intraday": stop_w[0], "eod": stop_w[1]},
            "direction": {"intraday": direction_w[0], "eod": direction_w[1]},
            "spike": {"intraday": spike_w[0], "eod": spike_w[1]},
            "thresholds": {"intraday": thresholds_w[0], "eod": thresholds_w[1]},
        }

        manual_target_weights = self.dual_blend_config.get("target_weights", {}) or {}
        if isinstance(manual_target_weights, dict):
            for key, value in manual_target_weights.items():
                if isinstance(value, dict) and value:
                    auto_target_weights[key] = value

        self.dual_blend_config["target_weights"] = auto_target_weights
        logger.info(f"Auto-optimized dual target weights: {auto_target_weights}")

    @staticmethod
    def _predict_n_jobs() -> int:
        try:
            return max(1, int(os.getenv("PREDICT_N_JOBS", "1")))
        except Exception:
            return 1

    def _apply_predict_threads(self, model: Any) -> None:
        """
        Cap inference threads to keep live gateway CPU stable.
        Override with env: PREDICT_N_JOBS=<n>
        """
        try:
            n_jobs = self._predict_n_jobs()
            if hasattr(model, "set_params"):
                model.set_params(n_jobs=n_jobs)
        except Exception:
            logger.debug("_apply_model_n_jobs: set_params failed")

    def _load_dynamic_thresholds(self) -> None:
        """
        Load adaptive thresholds from training metadata when available.
        """
        self.dynamic_thresholds = {}
        self.spike_feature_suppression = {"enabled": False, "bounds": {}}
        try:
            meta_path = XGB_MODEL_PATHS.get("metadata")
            if not meta_path or not Path(meta_path).exists():
                return
            dyn, spike_sup = self._read_threshold_payload(meta_path)
            self.dynamic_thresholds = dyn
            self.spike_feature_suppression = spike_sup
            if bool(spike_sup.get("enabled", False)):
                logger.info(f"Loaded spike feature suppression for {len(spike_sup.get('bounds', {}))} columns")
            logger.info(f"Loaded dynamic thresholds: {self.dynamic_thresholds}")
        except Exception as e:
            logger.warning(f"Could not load dynamic thresholds: {e}")
        self._load_intraday_auto_config()

    def _load_secondary_dynamic_thresholds(self) -> None:
        self.secondary_dynamic_thresholds = {}
        self.secondary_spike_feature_suppression = {"enabled": False, "bounds": {}}
        try:
            meta_path = XGB_MODEL_PATHS_EOD.get("metadata")
            if not meta_path or not Path(meta_path).exists():
                return
            dyn, spike_sup = self._read_threshold_payload(meta_path)
            self.secondary_dynamic_thresholds = dyn
            self.secondary_spike_feature_suppression = spike_sup
            logger.info(f"Loaded secondary dynamic thresholds: {self.secondary_dynamic_thresholds}")
        except Exception as e:
            logger.warning(f"Could not load secondary dynamic thresholds: {e}")

    @staticmethod
    def _read_threshold_payload(meta_path: str) -> tuple[Dict[str, float], Dict[str, Any]]:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        intraday = (meta.get("threshold_recommendations") or {}).get("INTRADAY") or {}
        diagnostics = meta.get("training_diagnostics", {}) or {}
        try:
            direction_thr = float(
                diagnostics.get(
                    "direction_threshold",
                    intraday.get("direction_prob", PREDICTION_CONFIG["default_direction_threshold"]),
                )
            )
        except Exception:
            direction_thr = float(PREDICTION_CONFIG["default_direction_threshold"])
        spike_thr = float(intraday.get("spike_prob", PREDICTION_CONFIG["default_spike_threshold"]))
        raw_score_thr = float(intraday.get("spike_score", PREDICTION_CONFIG["default_score_threshold"]))
        score_thr = raw_score_thr
        # Legacy metadata wrote spike_score from gain/stop ratio; convert to a probabilistic band for live gating.
        prod_anchor = max(0.02, float(direction_thr) * float(spike_thr))
        legacy_like = (
            (not np.isfinite(raw_score_thr))
            or (raw_score_thr > 1.0)
            or (raw_score_thr > min(0.95, (prod_anchor * 3.0) + 0.08))
        )
        if legacy_like:
            score_thr = float(np.clip(prod_anchor + 0.02, 0.05, 0.95))
        else:
            score_thr = float(np.clip(raw_score_thr, 0.05, 0.95))
        dynamic_thresholds = {
            "direction": direction_thr,
            "spike": spike_thr,
            "score": score_thr,
            "min_gain": float(intraday.get("min_gain", PREDICTION_CONFIG["default_min_gain_pct"])),
            "rr_ratio": float(intraday.get("rr_ratio", PREDICTION_CONFIG["default_rr_ratio"])),
            "max_stop_pct": float(intraday.get("max_stop_pct", PREDICTION_CONFIG["max_stop_pct"])),
        }
        spike_feature_suppression: Dict[str, Any] = {"enabled": False, "bounds": {}}
        train_diag = meta.get("training_diagnostics", {}) or {}
        spike_sup = train_diag.get("spike_feature_suppression", {}) or {}
        bounds_raw = spike_sup.get("bounds", {}) or {}
        bounds: Dict[str, Dict[str, float]] = {}
        for col, b in bounds_raw.items():
            if not isinstance(b, dict):
                continue
            try:
                low = float(b.get("low"))
                high = float(b.get("high"))
            except Exception:
                continue
            if np.isfinite(low) and np.isfinite(high):
                if high < low:
                    low, high = high, low
                bounds[str(col)] = {"low": low, "high": high}
        if bool(spike_sup.get("enabled", False)) and bounds:
            spike_feature_suppression = {
                "enabled": True,
                "mode": str(spike_sup.get("mode", "quantile_clip")),
                "bounds": bounds,
            }
        return dynamic_thresholds, spike_feature_suppression

    def _apply_spike_feature_suppression_to_flat_with_cfg(
        self,
        flat_sequence: np.ndarray,
        cfg: Dict[str, Any],
        feature_columns: List[str],
    ) -> np.ndarray:
        if not bool(cfg.get("enabled", False)):
            return flat_sequence

        n_features = len(feature_columns)
        if n_features <= 0:
            return flat_sequence

        out = np.asarray(flat_sequence, dtype=np.float32).copy()
        for col, b in (cfg.get("bounds", {}) or {}).items():
            if col not in feature_columns:
                continue
            feat_idx = feature_columns.index(col)
            low = float(b.get("low", -np.inf))
            high = float(b.get("high", np.inf))
            out[feat_idx::n_features] = np.clip(out[feat_idx::n_features], low, high)
        return out

    def _apply_spike_feature_suppression_to_flat(self, flat_sequence: np.ndarray) -> np.ndarray:
        """Apply primary training-time spike suppression bounds to a flat sequence."""
        return self._apply_spike_feature_suppression_to_flat_with_cfg(
            flat_sequence=flat_sequence,
            cfg=self.spike_feature_suppression or {},
            feature_columns=self.feature_columns,
        )

    def _apply_secondary_spike_feature_suppression_to_flat(self, flat_sequence: np.ndarray) -> np.ndarray:
        """Apply secondary (EOD) suppression bounds when dual bundle is active."""
        return self._apply_spike_feature_suppression_to_flat_with_cfg(
            flat_sequence=flat_sequence,
            cfg=self.secondary_spike_feature_suppression or {},
            feature_columns=self.secondary_feature_columns or self.feature_columns,
        )

    def _load_intraday_auto_config(self) -> None:
        """
        Load optimizer-generated intraday entry gates when available.
        """
        self.intraday_auto_config = dict(AUTO_ENTRY_OPTIMIZATION or {})
        try:
            p = Path(__file__).resolve().parent / "models" / "intraday_optimizer_config.json"
            if not p.exists():
                return
            with open(p, "r", encoding="utf-8") as f:
                payload = json.load(f) or {}
            best = payload.get("best_config") or {}
            if isinstance(best, dict) and best:
                merged = dict(self.intraday_auto_config)
                merged.update(best)
                self.intraday_auto_config = merged
                logger.info("Loaded intraday optimizer config from models/intraday_optimizer_config.json")
        except Exception as e:
            logger.warning(f"Could not load intraday optimizer config: {e}")

    def _effective_thresholds(self) -> Dict[str, float]:
        primary = {
            "direction": self.dynamic_thresholds.get("direction", PREDICTION_CONFIG["default_direction_threshold"]),
            "spike": self.dynamic_thresholds.get("spike", PREDICTION_CONFIG["default_spike_threshold"]),
            "score": self.dynamic_thresholds.get("score", PREDICTION_CONFIG["default_score_threshold"]),
            "min_gain": self.dynamic_thresholds.get("min_gain", PREDICTION_CONFIG["default_min_gain_pct"]),
            "rr_ratio": self.dynamic_thresholds.get("rr_ratio", PREDICTION_CONFIG["default_rr_ratio"]),
            "max_stop_pct": self.dynamic_thresholds.get("max_stop_pct", PREDICTION_CONFIG["max_stop_pct"]),
        }
        if not self.dual_models_loaded or not self.secondary_dynamic_thresholds:
            return primary

        w_primary, w_secondary = self._resolve_dual_weights("thresholds")

        blended = dict(primary)
        for key in ("direction", "spike", "score", "min_gain", "rr_ratio", "max_stop_pct"):
            s_val = self.secondary_dynamic_thresholds.get(key, blended[key])
            blended[key] = float((w_primary * blended[key]) + (w_secondary * float(s_val)))
        return blended

    @staticmethod
    def _segment_threshold_overrides(option_preds: Dict[int, Optional[Dict[str, Any]]]) -> Dict[str, float]:
        for pred in (option_preds or {}).values():
            if not isinstance(pred, dict):
                continue
            raw = pred.get("segment_thresholds")
            if not isinstance(raw, dict) or not raw:
                continue
            out: Dict[str, float] = {}
            for key in ("direction", "spike", "score", "min_gain", "rr_ratio", "max_stop_pct"):
                if key not in raw:
                    continue
                try:
                    out[key] = float(raw[key])
                except Exception:
                    continue
            if "score" not in out and "direction" in out and "spike" in out:
                out["score"] = float(np.clip(out["direction"] * out["spike"], 0.05, 0.95))
            return out
        return {}

    @staticmethod
    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        if a.size < 2 or b.size < 2:
            return 0.0
        if float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    @staticmethod
    def _build_obv(close: np.ndarray, vol: np.ndarray) -> np.ndarray:
        if close.size == 0:
            return np.array([], dtype=np.float64)
        obv = np.zeros(close.size, dtype=np.float64)
        for i in range(1, close.size):
            if close[i] > close[i - 1]:
                obv[i] = obv[i - 1] + vol[i]
            elif close[i] < close[i - 1]:
                obv[i] = obv[i - 1] - vol[i]
            else:
                obv[i] = obv[i - 1]
        return obv

    @staticmethod
    def _build_ema(close: np.ndarray, span: int = 9) -> np.ndarray:
        if close.size == 0:
            return np.array([], dtype=np.float64)
        alpha = 2.0 / (span + 1.0)
        ema = np.zeros(close.size, dtype=np.float64)
        ema[0] = close[0]
        for i in range(1, close.size):
            ema[i] = (alpha * close[i]) + ((1.0 - alpha) * ema[i - 1])
        return ema

    def _compute_atm_cepe_corr_snapshot(
        self,
        symbol: str,
        resolved_expiry,
        latest_trade_date,
        strike_step: float,
        window_days: int,
    ) -> Dict[str, float]:
        metrics = {
            "price_corr": 0.0,
            "obv_corr": 0.0,
            "ema_corr": 0.0,
            "observations": 0,
        }
        if not resolved_expiry or not latest_trade_date:
            return metrics
        try:
            start_date = latest_trade_date - timedelta(days=max(10, int(window_days)))
            with open_read_connection(DB_PATH, logger=logger, context=f"predictor.atm_corr:{symbol}") as conn:
                rows = conn.execute(
                    f"""
                    WITH ranked AS (
                        SELECT
                            date,
                            option_type,
                            close,
                            vol,
                            ROW_NUMBER() OVER (
                                PARTITION BY date, option_type
                                ORDER BY ABS(strike - (ROUND(underlying_price / ?) * ?)) ASC
                            ) AS rn
                        FROM {DB_TABLE_NAME}
                        WHERE symbol = ?
                          AND COALESCE(final_expiry, expiry_date) = ?
                          AND date BETWEEN ? AND ?
                          AND option_type IN ('CE', 'PE')
                          AND close > 0
                    )
                    SELECT
                        date,
                        MAX(CASE WHEN option_type = 'CE' THEN close END) AS ce_close,
                        MAX(CASE WHEN option_type = 'PE' THEN close END) AS pe_close,
                        MAX(CASE WHEN option_type = 'CE' THEN vol END) AS ce_vol,
                        MAX(CASE WHEN option_type = 'PE' THEN vol END) AS pe_vol
                    FROM ranked
                    WHERE rn = 1
                    GROUP BY date
                    HAVING ce_close IS NOT NULL AND pe_close IS NOT NULL
                    ORDER BY date ASC
                    """,
                    [strike_step, strike_step, symbol, resolved_expiry, start_date, latest_trade_date],
                ).fetchall()
            if not rows:
                return metrics

            ce_close = np.array([float(r[1]) for r in rows], dtype=np.float64)
            pe_close = np.array([float(r[2]) for r in rows], dtype=np.float64)
            ce_vol = np.array([float(r[3] or 0.0) for r in rows], dtype=np.float64)
            pe_vol = np.array([float(r[4] or 0.0) for r in rows], dtype=np.float64)

            ce_obv = self._build_obv(ce_close, ce_vol)
            pe_obv = self._build_obv(pe_close, pe_vol)
            ce_ema = self._build_ema(ce_close, span=9)
            pe_ema = self._build_ema(pe_close, span=9)

            metrics["price_corr"] = self._safe_corr(ce_close, pe_close)
            metrics["obv_corr"] = self._safe_corr(ce_obv, pe_obv)
            metrics["ema_corr"] = self._safe_corr(ce_ema, pe_ema)
            metrics["observations"] = int(ce_close.size)
            return metrics
        except Exception as e:
            logger.warning(f"ATM correlation snapshot failed: {e}")
            return metrics

    @classmethod
    def _load_serialized_artifact(cls, path: str):
        """
        Load an artifact serialized by either joblib or pickle.
        """
        abs_path = str(Path(path).resolve())
        with cls._ARTIFACT_CACHE_LOCK:
            cached = cls._ARTIFACT_CACHE.get(abs_path)
        if cached is not None:
            return cached

        artifact = None
        try:
            artifact = joblib.load(path)
        except OSError as e:
            if int(getattr(e, "errno", 0) or 0) != int(errno.EMFILE):
                raise
            logger.error(
                f"EMFILE while loading artifact {path}; open_fd={cls._open_fd_count()} "
                "retrying once after gc"
            )
            gc.collect()
            time.sleep(0.25)
            artifact = joblib.load(path)
        except Exception:
            with open(path, "rb") as f:
                artifact = pickle.load(f)

        with cls._ARTIFACT_CACHE_LOCK:
            cls._ARTIFACT_CACHE[abs_path] = artifact
        return artifact

    @classmethod
    def _load_binary_blob(cls, path: str, *, retries: int = 6, sleep_sec: float = 0.35) -> bytes:
        abs_path = str(Path(path).resolve())
        with cls._XGB_BYTES_CACHE_LOCK:
            b = cls._XGB_BYTES_CACHE.get(abs_path)
        if b is not None:
            return b
        last_err: Optional[Exception] = None
        for i in range(max(1, int(retries))):
            try:
                with open(abs_path, "rb") as f:
                    data = f.read()
                if not data:
                    raise ValueError(f"Empty model file: {abs_path}")
                with cls._XGB_BYTES_CACHE_LOCK:
                    cls._XGB_BYTES_CACHE[abs_path] = data
                return data
            except OSError as e:
                last_err = e
                if int(getattr(e, "errno", 0) or 0) != int(errno.EMFILE):
                    raise
                gc.collect()
                time.sleep(max(0.05, float(sleep_sec)) * (1.0 + (0.25 * i)))
        if last_err is not None:
            raise last_err
        raise RuntimeError(f"Could not load model bytes: {abs_path}")

    @classmethod
    def _load_xgb_model_bytes_safe(cls, model: Any, path: str, *, label: str = "xgb_model") -> None:
        # Load via in-memory bytes to avoid repeated C++ file opens under FD pressure.
        data = cls._load_binary_blob(path)
        model.load_model(bytearray(data))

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

    @staticmethod
    def _max_group_depth(df: pl.DataFrame) -> int:
        if df.is_empty():
            return 0
        try:
            depth_df = df.group_by(["symbol", "strike", "option_type", "expiry_date"]).len()
            if depth_df.is_empty() or "len" not in depth_df.columns:
                return 0
            return int(depth_df["len"].max() or 0)
        except Exception:
            return 0

    @staticmethod
    def _option_sides_present(df: pl.DataFrame) -> set[str]:
        if df.is_empty() or "option_type" not in df.columns:
            return set()
        try:
            vals = (
                df.select(pl.col("option_type").cast(pl.Utf8, strict=False).str.to_uppercase().unique())
                .to_series()
                .to_list()
            )
            return {str(v).strip().upper() for v in vals if str(v).strip().upper() in {"CE", "PE"}}
        except Exception:
            return set()

    @staticmethod
    def _sql_string_literal(v: str) -> str:
        return "'" + str(v or "").replace("'", "''") + "'"

    def _parquet_glob(self, kind: str) -> str:
        cfg = dict(PARQUET_MIRROR_CONFIG or {})
        base_dir = str(cfg.get("base_dir", "") or "").strip()
        if not base_dir:
            return ""
        sub = "intraday" if str(kind).lower().startswith("intra") else "eod"
        return str((Path(base_dir) / sub / "date=*.parquet").resolve())

    @staticmethod
    def _prefer_parquet_for_inference() -> bool:
        # Optional runtime override without code changes:
        #   PREFER_PARQUET_FOR_INFERENCE=0 ./run_live_gateway.sh
        raw = str(os.getenv("PREFER_PARQUET_FOR_INFERENCE", "") or "").strip().lower()
        if raw in {"1", "true", "yes", "on"}:
            return True
        if raw in {"0", "false", "no", "off"}:
            return False
        return bool(PREFER_PARQUET_FOR_INFERENCE)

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

    @staticmethod
    def _add_session_regime_features(df: pl.DataFrame, time_col: str) -> pl.DataFrame:
        if df.is_empty():
            return df
        out = df
        if time_col == "ts" and "ts" in out.columns:
            out = out.with_columns((pl.col("ts").dt.hour() * 60 + pl.col("ts").dt.minute()).alias("_minute_of_day"))
            cond_open = (pl.col("_minute_of_day") >= 9 * 60 + 15) & (pl.col("_minute_of_day") < 10 * 60 + 30)
            cond_mid = (pl.col("_minute_of_day") >= 10 * 60 + 30) & (pl.col("_minute_of_day") < 13 * 60 + 30)
            cond_close = (pl.col("_minute_of_day") >= 13 * 60 + 30) & (pl.col("_minute_of_day") <= 15 * 60 + 30)
        else:
            cond_open = pl.lit(False)
            cond_mid = pl.lit(True)
            cond_close = pl.lit(False)

        out = out.with_columns(
            [
                pl.when(cond_open).then(pl.lit(1.0)).otherwise(pl.lit(0.0)).alias("session_regime_open"),
                pl.when(cond_mid).then(pl.lit(1.0)).otherwise(pl.lit(0.0)).alias("session_regime_midday"),
                pl.when(cond_close).then(pl.lit(1.0)).otherwise(pl.lit(0.0)).alias("session_regime_close"),
                pl.when(cond_open)
                .then(pl.lit(1.0))
                .when(cond_close)
                .then(pl.lit(-1.0))
                .otherwise(pl.lit(0.0))
                .alias("session_regime_code"),
            ]
        )
        out = out.with_columns(
            [
                pl.col("session_regime_open").alias("ce_session_regime_open"),
                pl.col("session_regime_midday").alias("ce_session_regime_midday"),
                pl.col("session_regime_close").alias("ce_session_regime_close"),
                pl.col("session_regime_code").alias("ce_session_regime_code"),
                pl.col("session_regime_open").alias("pe_session_regime_open"),
                pl.col("session_regime_midday").alias("pe_session_regime_midday"),
                pl.col("session_regime_close").alias("pe_session_regime_close"),
                pl.col("session_regime_code").alias("pe_session_regime_code"),
            ]
        )
        if "_minute_of_day" in out.columns:
            out = out.drop("_minute_of_day")
        return out

    @staticmethod
    def _add_intraday_volatility_ratio_feature(df: pl.DataFrame, time_col: str) -> pl.DataFrame:
        if df.is_empty():
            return df
        required = {"symbol", "date", time_col, "underlying_price"}
        if not required.issubset(set(df.columns)):
            out = df.with_columns(pl.lit(1.0).alias("intraday_volatility_ratio"))
            return out.with_columns(
                [
                    pl.col("intraday_volatility_ratio").alias("ce_intraday_volatility_ratio"),
                    pl.col("intraday_volatility_ratio").alias("pe_intraday_volatility_ratio"),
                ]
            )

        uniq = (
            df.select(
                [
                    pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
                    pl.col("date").cast(pl.Date, strict=False).alias("date"),
                    pl.col(time_col),
                    pl.col("underlying_price").cast(pl.Float64, strict=False).alias("underlying_price"),
                ]
            )
            .drop_nulls(["symbol", "date", time_col, "underlying_price"])
            .unique(subset=["symbol", "date", time_col], keep="last")
            .sort(["symbol", "date", time_col])
        )
        if uniq.is_empty():
            out = df.with_columns(pl.lit(1.0).alias("intraday_volatility_ratio"))
            return out.with_columns(
                [
                    pl.col("intraday_volatility_ratio").alias("ce_intraday_volatility_ratio"),
                    pl.col("intraday_volatility_ratio").alias("pe_intraday_volatility_ratio"),
                ]
            )

        uniq = uniq.with_columns(
            (
                pl.col("underlying_price") / pl.col("underlying_price").shift(1).over(["symbol", "date"])
            ).log().fill_nan(0.0).fill_null(0.0).alias("_ret_log")
        )
        daily = (
            uniq.group_by(["symbol", "date"])
            .agg(pl.col("_ret_log").std().alias("daily_vol"))
            .sort(["symbol", "date"])
            .with_columns(pl.col("daily_vol").fill_null(0.0).fill_nan(0.0))
            .with_columns(
                pl.col("daily_vol")
                .shift(1)
                .rolling_mean(window_size=20)
                .over("symbol")
                .alias("daily_vol_20")
            )
            .with_columns(
                pl.when(pl.col("daily_vol_20") > 1e-9)
                .then(pl.col("daily_vol") / pl.col("daily_vol_20"))
                .otherwise(pl.lit(1.0))
                .alias("intraday_volatility_ratio")
            )
            .with_columns(pl.col("intraday_volatility_ratio").fill_null(1.0).fill_nan(1.0).clip(0.6, 1.8))
            .select(["symbol", "date", "intraday_volatility_ratio"])
        )

        out = df.with_columns(
            [
                pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("_ratio_symbol"),
                pl.col("date").cast(pl.Date, strict=False).alias("_ratio_date"),
            ]
        )
        out = out.join(
            daily.rename({"symbol": "_ratio_symbol", "date": "_ratio_date"}),
            on=["_ratio_symbol", "_ratio_date"],
            how="left",
        )
        drop_cols = [c for c in ("_ratio_symbol", "_ratio_date") if c in out.columns]
        if drop_cols:
            out = out.drop(drop_cols)
        out = out.with_columns(pl.col("intraday_volatility_ratio").fill_null(1.0).fill_nan(1.0).clip(0.6, 1.8))
        return out.with_columns(
            [
                pl.col("intraday_volatility_ratio").alias("ce_intraday_volatility_ratio"),
                pl.col("intraday_volatility_ratio").alias("pe_intraday_volatility_ratio"),
            ]
        )

    def _augment_ultra_runtime_context_features(self, df: pl.DataFrame, time_col: str) -> pl.DataFrame:
        if df.is_empty():
            return df
        try:
            out = self._add_session_regime_features(df, time_col=time_col)
            out = self._add_intraday_volatility_ratio_feature(out, time_col=time_col)
            return out
        except Exception as e:
            logger.warning(f"Ultra runtime context feature augmentation failed: {e}")
            return df

    def _apply_intraday_rollup_if_enabled(self, df_raw: pl.DataFrame) -> pl.DataFrame:
        cfg = dict(XGB_TRAINING_CONFIG.get("intraday_rollup", {}) or {})
        if not bool(cfg.get("enabled", False)):
            return df_raw
        src = str(self._last_fetch_source or "").upper().strip()
        is_intraday = src.startswith("INTRADAY")
        is_hybrid = src.startswith("HYBRID") and bool(cfg.get("apply_to_hybrid", True))
        if not (is_intraday or is_hybrid):
            return df_raw
        if is_intraday and bool(self.ultra_hybrid_enabled):
            has_intraday_ultra = (
                "INTRADAY_INDEX_15M" in self.ultra_hybrid_segments
                or "INTRADAY_STOCKS_15M" in self.ultra_hybrid_segments
            )
            if has_intraday_ultra:
                logger.info("Skipping inference intraday roll-up to preserve ultra-hybrid train/serve parity.")
                return df_raw
        if df_raw.is_empty():
            return df_raw
        late_window_bars = int(cfg.get("late_window_bars", 4) or 4)
        rolled = rollup_intraday_to_daily(df_raw, late_window_bars=late_window_bars)
        if rolled.is_empty():
            logger.warning(f"Inference intraday roll-up returned empty frame for source={src}; using raw rows.")
            return df_raw
        logger.info(
            f"Inference intraday roll-up applied ({src}): rows {len(df_raw):,} -> {len(rolled):,} "
            f"(late_window_bars={late_window_bars})"
        )
        return rolled

    def _build_hybrid_recent_data(self, intraday_df: pl.DataFrame, eod_df: pl.DataFrame) -> pl.DataFrame:
        intraday_df = self._normalize_option_frame(intraday_df)
        eod_df = self._normalize_option_frame(eod_df)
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
        force_append_missing = (
            len(self._option_sides_present(intraday_df)) < 2
            and len(self._option_sides_present(eod_df)) >= 2
        )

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
        merged = intraday_df.join(
            eod_pref,
            left_on=key_cols,
            right_on=["feature_for_date", "symbol", "strike", "option_type", "expiry_date"],
            how="left",
        )

        if fill_intraday_ohlc:
            merged = merged.with_columns(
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
            merged = merged.with_columns(
                [
                    pl.coalesce([pl.col("underlying_price"), pl.col("strike")]).alias("underlying_price"),
                ]
            )

        if append_missing_eod_rows or force_append_missing:
            missing_eod = eod_df.join(intraday_df.select(key_cols).unique(), on=key_cols, how="anti")
            if not missing_eod.is_empty():
                if "ts" not in missing_eod.columns:
                    missing_eod = missing_eod.with_columns(pl.col("date").cast(pl.Datetime).alias("ts"))
                if "source" not in missing_eod.columns:
                    missing_eod = missing_eod.with_columns(pl.lit("eod_fill").alias("source"))
                merged = pl.concat([merged, missing_eod], how="diagonal_relaxed")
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
            ) if c in merged.columns
        ]
        if drop_cols:
            merged = merged.drop(drop_cols)
        return merged.sort(["ts", "symbol", "expiry_date", "strike", "option_type"])
    
    def _fetch_recent_data(
        self,
        symbol: str,
        lookback_days: int,
        end_date: Optional[datetime] = None
    ) -> pl.DataFrame:
        """
        Fetch recent options data WITHOUT expiry_date filter.
        
        Args:
            symbol: Underlying symbol
            lookback_days: Number of calendar days to look back
            end_date: End date (default: today)
            
        Returns:
            DataFrame with recent data across ALL expiries
        """
        self._last_fetch_source = "NONE"
        try:
            if end_date is None:
                end_date = datetime.now()
            start_date = end_date - timedelta(days=lookback_days)

            intraday_df = self._fetch_recent_intraday_data(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
            )

            eod_df = self._fetch_recent_eod_data(
                symbol=symbol,
                start_date=start_date,
            )

            intraday_sides = self._option_sides_present(intraday_df)
            eod_sides = self._option_sides_present(eod_df)
            intraday_has_both = len(intraday_sides) >= 2
            eod_has_both = len(eod_sides) >= 2

            prefer_intraday = bool((HYBRID_INTRADAY_EOD_CONFIG or {}).get("prefer_intraday_for_auto_source", True))
            if prefer_intraday and not intraday_df.is_empty():
                group_depth = self._max_group_depth(intraday_df)
                if group_depth >= int(MIN_EXPIRY_ROWS) and (intraday_has_both or not eod_has_both):
                    self._last_fetch_source = "INTRADAY"
                    logger.info(
                        f"Fetched {len(intraday_df)} intraday 15m rows for {symbol} "
                        f"from {start_date.date()} (max_contract_rows={group_depth}, preferred_over_hybrid=True)"
                    )
                    return intraday_df
                if group_depth >= int(MIN_EXPIRY_ROWS) and eod_has_both and not intraday_has_both:
                    logger.warning(
                        f"Intraday has one-sided coverage for {symbol} ({sorted(intraday_sides)}), "
                        f"forcing hybrid merge with EOD/Parquet sides {sorted(eod_sides)}."
                    )

            hybrid_df = self._build_hybrid_recent_data(intraday_df=intraday_df, eod_df=eod_df)
            if not hybrid_df.is_empty():
                hybrid_depth = self._max_group_depth(hybrid_df)
                self._last_fetch_source = "HYBRID_INTRADAY_EOD"
                logger.info(
                    f"Fetched {len(hybrid_df)} hybrid rows for {symbol} from {start_date.date()} "
                    f"(intraday={len(intraday_df)}, eod={len(eod_df)}, max_contract_rows={hybrid_depth})"
                )
                return hybrid_df

            if not intraday_df.is_empty():
                group_depth = self._max_group_depth(intraday_df)
                if group_depth >= int(MIN_EXPIRY_ROWS):
                    self._last_fetch_source = "INTRADAY"
                    logger.info(
                        f"Fetched {len(intraday_df)} intraday 15m rows for {symbol} "
                        f"from {start_date.date()} (max_contract_rows={group_depth})"
                    )
                    return intraday_df
                logger.warning(
                    f"Intraday depth too low for {symbol} (max_contract_rows={group_depth} < {int(MIN_EXPIRY_ROWS)}). "
                    "Falling back to EOD."
                )

            if not eod_df.is_empty():
                self._last_fetch_source = "EOD"
                logger.info(f"Fetched {len(eod_df)} EOD rows for {symbol} from {start_date.date()}")
                return eod_df

            if not intraday_df.is_empty():
                self._last_fetch_source = "INTRADAY"
                logger.warning(
                    f"EOD fallback empty for {symbol}; using sparse intraday rows ({len(intraday_df)})."
                )
                return intraday_df
            logger.warning(f"No usable data found for {symbol} in intraday or EOD tables.")
            return pl.DataFrame()

        except Exception as e:
            logger.error(f"Error fetching data: {e}", exc_info=True)
            return pl.DataFrame()

    def _fetch_recent_eod_data(
        self,
        symbol: str,
        start_date: datetime,
    ) -> pl.DataFrame:
        prefer_parquet = self._prefer_parquet_for_inference()
        out_df = pl.DataFrame()
        pq_glob = self._parquet_glob("eod")
        pq_df = pl.DataFrame()
        if pq_glob:
            try:
                q = f"""
                    SELECT *
                    FROM read_parquet({self._sql_string_literal(pq_glob)})
                    WHERE UPPER(TRIM(CAST(symbol AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                      AND CAST(date AS DATE) >= ?
                    ORDER BY date ASC
                """
                conn = duckdb.connect(":memory:")
                try:
                    pdf = conn.execute(q, [symbol, start_date.strftime("%Y-%m-%d")]).fetchdf()
                finally:
                    conn.close()
                if not pdf.empty:
                    pq_df = pl.from_pandas(pdf)
            except Exception:
                pq_df = pl.DataFrame()

        if prefer_parquet and not pq_df.is_empty():
            out_df = pq_df

        db_df = pl.DataFrame()
        if (not prefer_parquet) or out_df.is_empty():
            try:
                if self._table_exists(DB_TABLE_NAME):
                    query = f"""
                        SELECT *
                        FROM {DB_TABLE_NAME}
                        WHERE symbol = ?
                          AND date >= ?
                        ORDER BY date ASC
                    """
                    with open_read_connection(DB_PATH, logger=logger, context=f"predictor.eod:{symbol}") as conn:
                        pdf = conn.execute(
                            query,
                            [symbol, start_date.strftime("%Y-%m-%d")],
                        ).fetchdf()
                    if not pdf.empty:
                        db_df = pl.from_pandas(pdf)
            except Exception:
                db_df = pl.DataFrame()

        if out_df.is_empty() and db_df.is_empty() and pq_df.is_empty():
            return pl.DataFrame()

        if out_df.is_empty():
            # Either parquet-first was disabled or parquet had no rows.
            out_df = db_df if not db_df.is_empty() else pq_df

        # Merge secondary source as non-authoritative supplement.
        secondary_df = db_df if prefer_parquet else pq_df
        if not secondary_df.is_empty():
            key_cols = ["date", "symbol", "strike", "option_type", "expiry_date"]
            if set(key_cols).issubset(set(out_df.columns)) and set(key_cols).issubset(set(secondary_df.columns)):
                try:
                    db_keys = out_df.select(key_cols).unique()
                    sec_only = secondary_df.join(db_keys, on=key_cols, how="anti")
                    if not sec_only.is_empty():
                        out_df = pl.concat([out_df, sec_only], how="diagonal_relaxed")
                except Exception:
                    # Defensive fallback: keep primary source authoritative when deduplicating.
                    out_df = pl.concat([out_df, secondary_df], how="diagonal_relaxed")
                    out_df = out_df.unique(subset=key_cols, keep="first")
            else:
                out_df = pl.concat([out_df, secondary_df], how="diagonal_relaxed")
        out_df = self._normalize_option_frame(out_df)
        if "date" in out_df.columns:
            out_df = out_df.sort("date")
        return out_df

    def _fetch_recent_intraday_data(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
    ) -> pl.DataFrame:
        prefer_parquet = self._prefer_parquet_for_inference()
        out_df = pl.DataFrame()
        pq_glob = self._parquet_glob("intraday")
        pq_df = pl.DataFrame()
        if pq_glob:
            try:
                q = f"""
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
                    FROM read_parquet({self._sql_string_literal(pq_glob)})
                    WHERE UPPER(TRIM(CAST(symbol AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                      AND CAST(date AS DATE) BETWEEN ? AND ?
                      AND option_type IN ('CE', 'PE')
                      AND close IS NOT NULL
                      AND high IS NOT NULL
                      AND low IS NOT NULL
                      AND close > 0
                      AND high >= low
                      AND ts IS NOT NULL
                    ORDER BY ts ASC
                """
                conn = duckdb.connect(":memory:")
                try:
                    pdf = conn.execute(q, [symbol, start_date.date(), end_date.date()]).fetchdf()
                finally:
                    conn.close()
                if not pdf.empty:
                    pq_df = pl.from_pandas(pdf)
            except Exception:
                pq_df = pl.DataFrame()

        if prefer_parquet and not pq_df.is_empty():
            out_df = pq_df

        db_df = pl.DataFrame()
        if (not prefer_parquet) or out_df.is_empty():
            try:
                if self._table_exists(INTRADAY_TABLE_NAME):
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
                        FROM {INTRADAY_TABLE_NAME}
                        WHERE UPPER(TRIM(CAST(symbol AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                          AND CAST(date AS DATE) BETWEEN ? AND ?
                          AND option_type IN ('CE', 'PE')
                          AND close IS NOT NULL
                          AND high IS NOT NULL
                          AND low IS NOT NULL
                          AND close > 0
                          AND high >= low
                          AND ts IS NOT NULL
                        ORDER BY ts ASC
                    """
                    with open_read_connection(DB_PATH, logger=logger, context=f"predictor.intraday:{symbol}") as conn:
                        pdf = conn.execute(
                            query,
                            [symbol, start_date.date(), end_date.date()],
                        ).fetchdf()
                    if not pdf.empty:
                        db_df = pl.from_pandas(pdf)
            except Exception:
                db_df = pl.DataFrame()

        if out_df.is_empty() and db_df.is_empty() and pq_df.is_empty():
            return pl.DataFrame()

        if out_df.is_empty():
            # Either parquet-first was disabled or parquet had no rows.
            out_df = db_df if not db_df.is_empty() else pq_df

        # Merge secondary source as non-authoritative supplement.
        secondary_df = db_df if prefer_parquet else pq_df
        if not secondary_df.is_empty():
            subset_cols = ["ts", "symbol", "strike", "option_type", "expiry_date"]
            if set(subset_cols).issubset(set(out_df.columns)) and set(subset_cols).issubset(set(secondary_df.columns)):
                try:
                    db_keys = out_df.select(subset_cols).unique()
                    sec_only = secondary_df.join(db_keys, on=subset_cols, how="anti")
                    if not sec_only.is_empty():
                        out_df = pl.concat([out_df, sec_only], how="diagonal_relaxed")
                except Exception:
                    # Defensive fallback: keep primary source authoritative when deduplicating.
                    out_df = pl.concat([out_df, secondary_df], how="diagonal_relaxed")
                    out_df = out_df.unique(subset=subset_cols, keep="first")
            else:
                out_df = pl.concat([out_df, secondary_df], how="diagonal_relaxed")
        out_df = self._normalize_option_frame(out_df)
        if "ts" in out_df.columns:
            out_df = out_df.sort("ts")
        return out_df

    def _quick_unique_days(self, symbol: str, lookback_days: int) -> int:
        """
        Fast history-depth check for deciding sparse inference mode in live paths.

        When intraday roll-up is ON, sequence depth is day-based.
        When roll-up is OFF, intraday sequence depth is bar-based (distinct `ts`).
        """
        try:
            days = int(max(1, lookback_days))
            rollup_cfg = dict(XGB_TRAINING_CONFIG.get("intraday_rollup", {}) or {})
            rollup_enabled = bool(rollup_cfg.get("enabled", False))

            if self._prefer_parquet_for_inference():
                intraday_days = 0
                intraday_points = 0
                eod_days = 0
                pq_intraday = self._parquet_glob("intraday")
                pq_eod = self._parquet_glob("eod")
                if pq_intraday or pq_eod:
                    conn = duckdb.connect(":memory:")
                    try:
                        if pq_intraday:
                            row_i = conn.execute(
                                f"""
                                SELECT COUNT(DISTINCT CAST(date AS DATE))
                                FROM read_parquet({self._sql_string_literal(pq_intraday)})
                                WHERE UPPER(TRIM(CAST(symbol AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                                  AND CAST(date AS DATE) >= CURRENT_DATE - INTERVAL '{days} days'
                                """,
                                [symbol],
                            ).fetchone()
                            intraday_days = int(row_i[0]) if row_i and row_i[0] is not None else 0

                            row_ts = conn.execute(
                                f"""
                                SELECT COUNT(DISTINCT CAST(ts AS TIMESTAMP))
                                FROM read_parquet({self._sql_string_literal(pq_intraday)})
                                WHERE UPPER(TRIM(CAST(symbol AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                                  AND CAST(date AS DATE) >= CURRENT_DATE - INTERVAL '{days} days'
                                  AND ts IS NOT NULL
                                """,
                                [symbol],
                            ).fetchone()
                            intraday_points = int(row_ts[0]) if row_ts and row_ts[0] is not None else 0

                        if pq_eod:
                            row_e = conn.execute(
                                f"""
                                SELECT COUNT(DISTINCT CAST(date AS DATE))
                                FROM read_parquet({self._sql_string_literal(pq_eod)})
                                WHERE UPPER(TRIM(CAST(symbol AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                                  AND CAST(date AS DATE) >= CURRENT_DATE - INTERVAL '{days} days'
                                """,
                                [symbol],
                            ).fetchone()
                            eod_days = int(row_e[0]) if row_e and row_e[0] is not None else 0
                    finally:
                        conn.close()
                    if rollup_enabled:
                        return max(intraday_days, eod_days)
                    return max(intraday_points, eod_days)

            with open_read_connection(DB_PATH, logger=logger, context=f"predictor.quick_days:{symbol}") as conn:
                intraday_days = 0
                intraday_points = 0
                if self._table_exists(INTRADAY_TABLE_NAME):
                    row_i = conn.execute(
                        f"""
                        SELECT COUNT(DISTINCT CAST(date AS DATE))
                        FROM {INTRADAY_TABLE_NAME}
                        WHERE UPPER(TRIM(CAST(symbol AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                          AND CAST(date AS DATE) >= CURRENT_DATE - INTERVAL '{days} days'
                        """,
                        [symbol],
                    ).fetchone()
                    intraday_days = int(row_i[0]) if row_i and row_i[0] is not None else 0

                    row_ts = conn.execute(
                        f"""
                        SELECT COUNT(DISTINCT CAST(ts AS TIMESTAMP))
                        FROM {INTRADAY_TABLE_NAME}
                        WHERE UPPER(TRIM(CAST(symbol AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                          AND CAST(date AS DATE) >= CURRENT_DATE - INTERVAL '{days} days'
                          AND ts IS NOT NULL
                        """,
                        [symbol],
                    ).fetchone()
                    intraday_points = int(row_ts[0]) if row_ts and row_ts[0] is not None else 0

                eod_days = 0
                if self._table_exists(DB_TABLE_NAME):
                    row = conn.execute(
                        f"""
                        SELECT COUNT(DISTINCT date)
                        FROM {DB_TABLE_NAME}
                        WHERE symbol = ?
                          AND date >= CURRENT_DATE - INTERVAL '{days} days'
                        """,
                        [symbol],
                    ).fetchone()
                    eod_days = int(row[0]) if row and row[0] is not None else 0

                if rollup_enabled:
                    return max(intraday_days, eod_days)
                return max(intraday_points, eod_days)
        except Exception:
            return 0
    
    def _predict_bucket(
        self,
        flat_sequence: np.ndarray,
        spike_flat_sequence: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Generate predictions for a single bucket using sklearn API.
        
        Args:
            flat_sequence: Flat feature array of shape (flat_dim,)
            spike_flat_sequence: Optional spike-extended flat array (spike_flat_dim,)
            
        Returns:
            Dictionary with predictions
        """
        try:
            # Validate dimensions
            if flat_sequence.shape[0] != self.flat_dim:
                logger.error(f"Dimension mismatch: {flat_sequence.shape[0]} != {self.flat_dim}")
                raise ValueError(f"Expected flat_dim={self.flat_dim}, got {flat_sequence.shape[0]}")
            
            # Reshape for scaler
            X = flat_sequence.reshape(1, -1)
            
            # Scale
            X_scaled = self.scaler.transform(X)
            if bool(self.spike_feature_suppression.get("enabled", False)):
                spike_sequence = self._apply_spike_feature_suppression_to_flat(flat_sequence)
                X_spike_scaled = self.scaler.transform(spike_sequence.reshape(1, -1))
            else:
                X_spike_scaled = X_scaled

            # Phase 5: Handle spike-extended model with separate scaler.
            use_spike_extended = (
                spike_flat_sequence is not None
                and self.spike_scaler is not None
                and self.spike_flat_dim > 0
                and spike_flat_sequence.shape[0] == self.spike_flat_dim
            )
            if use_spike_extended:
                X_spike_scaled = self.spike_scaler.transform(spike_flat_sequence.reshape(1, -1))
            
            # Predict using sklearn API
            gain_pred = float(self.models["gain"].predict(X_scaled)[0])
            stop_pred = float(self.models["stop"].predict(X_scaled)[0])
            direction_prob = float(self.models["direction"].predict_proba(X_scaled)[0][1])
            spike_prob = float(self.models["spike"].predict_proba(X_spike_scaled)[0][1])

            ttm_2_prob = 0.5
            if self.ttm_models.get("ttm_2") is not None and self.ttm_feature_column_names:
                try:
                    n_base = len(self.feature_columns)
                    n_flat = int(self.flat_dim)
                    seq_steps = n_flat // n_base if n_base > 0 else 1
                    if n_base > 0 and len(flat_sequence) == n_flat:
                        name_idx: dict[str, int] = {}
                        for pos in range(n_flat):
                            step = pos // n_base
                            fidx = pos % n_base
                            lag = seq_steps - 1 - step
                            nm = f"lag{lag:02d}_{self.feature_columns[fidx]}"
                            name_idx[nm] = pos
                        ttm_sel = [name_idx[n] for n in self.ttm_feature_column_names if n in name_idx]
                        if len(ttm_sel) == len(self.ttm_feature_column_names):
                            ttm_scaled = X_scaled[:, ttm_sel]
                            ttm_2_prob = float(self.ttm_models["ttm_2"].predict_proba(ttm_scaled)[0][1])
                except Exception:
                    logger.debug("TTM-2 inference skipped")
            ttm_2_prob = float(np.clip(ttm_2_prob, 0.0, 1.0))

            gain_pred_intraday = gain_pred
            stop_pred_intraday = stop_pred
            direction_prob_intraday = direction_prob
            spike_prob_intraday = spike_prob

            gain_pred_eod = None
            stop_pred_eod = None
            direction_prob_eod = None
            spike_prob_eod = None
            ensemble_mode = "primary_only"

            if self.dual_models_loaded and self.secondary_scaler is not None and self.secondary_models:
                X_secondary_scaled = self.secondary_scaler.transform(X)
                if bool(self.secondary_spike_feature_suppression.get("enabled", False)):
                    spike_sequence_secondary = self._apply_secondary_spike_feature_suppression_to_flat(flat_sequence)
                    X_secondary_spike_scaled = self.secondary_scaler.transform(spike_sequence_secondary.reshape(1, -1))
                else:
                    X_secondary_spike_scaled = X_secondary_scaled

                # Phase 5: Override with spike-extended scaler if available.
                secondary_use_spike_ext = (
                    spike_flat_sequence is not None
                    and self.secondary_spike_scaler is not None
                    and self.secondary_spike_feature_columns
                    and spike_flat_sequence.shape[0] == len(self.secondary_spike_feature_columns)
                )
                if secondary_use_spike_ext:
                    X_secondary_spike_scaled = self.secondary_spike_scaler.transform(
                        spike_flat_sequence.reshape(1, -1)
                    )

                gain_pred_eod = float(self.secondary_models["gain"].predict(X_secondary_scaled)[0])
                stop_pred_eod = float(self.secondary_models["stop"].predict(X_secondary_scaled)[0])
                direction_prob_eod = float(self.secondary_models["direction"].predict_proba(X_secondary_scaled)[0][1])
                spike_prob_eod = float(self.secondary_models["spike"].predict_proba(X_secondary_spike_scaled)[0][1])
                if self.stacking_models_loaded and self.stacking_models:
                    try:
                        feature_map = {
                            "gain_intraday": float(gain_pred_intraday),
                            "gain_eod": float(gain_pred_eod),
                            "stop_intraday": float(stop_pred_intraday),
                            "stop_eod": float(stop_pred_eod),
                            "direction_intraday": float(direction_prob_intraday),
                            "direction_eod": float(direction_prob_eod),
                            "spike_intraday": float(spike_prob_intraday),
                            "spike_eod": float(spike_prob_eod),
                        }
                        feature_order = self.stacking_feature_order or list(feature_map.keys())
                        meta_vec = np.array([[float(feature_map.get(k, 0.0)) for k in feature_order]], dtype=np.float32)
                        gain_pred = float(self.stacking_models["gain"].predict(meta_vec)[0])
                        stop_pred = float(self.stacking_models["stop"].predict(meta_vec)[0])
                        direction_prob = float(self.stacking_models["direction"].predict_proba(meta_vec)[0][1])
                        spike_prob = float(self.stacking_models["spike"].predict_proba(meta_vec)[0][1])
                        ensemble_mode = "stacking_meta_xgb"
                    except Exception as e:
                        logger.warning(f"Stacking inference failed, falling back to weighted dual blend: {e}")

                if ensemble_mode != "stacking_meta_xgb":
                    w_gain_i, w_gain_e = self._resolve_dual_weights("gain")
                    w_stop_i, w_stop_e = self._resolve_dual_weights("stop")
                    w_dir_i, w_dir_e = self._resolve_dual_weights("direction")
                    w_spike_i, w_spike_e = self._resolve_dual_weights("spike")

                    gain_pred = float((w_gain_i * gain_pred_intraday) + (w_gain_e * gain_pred_eod))
                    stop_pred = float((w_stop_i * stop_pred_intraday) + (w_stop_e * stop_pred_eod))
                    direction_prob = float((w_dir_i * direction_prob_intraday) + (w_dir_e * direction_prob_eod))
                    spike_prob = float((w_spike_i * spike_prob_intraday) + (w_spike_e * spike_prob_eod))
                    ensemble_mode = "weighted_dual_blend"

            # Live-safe calibration to avoid pathological outputs.
            gain_pred = float(np.clip(gain_pred, -100.0, 300.0))
            stop_pred = float(np.clip(stop_pred, -PREDICTION_CONFIG["max_stop_pct"], -0.5))
            direction_prob = float(np.clip(direction_prob, 0.0, 1.0))
            spike_prob = float(np.clip(spike_prob, 0.0, 1.0))
            
            predictions = {
                "gain": gain_pred,
                "stop": stop_pred,
                "direction": direction_prob,
                "spike": spike_prob,
                "ttm_2": ttm_2_prob,
                "ensemble_mode": ensemble_mode,
            }

            if gain_pred_eod is not None:
                predictions["gain_intraday"] = float(gain_pred_intraday)
                predictions["gain_eod"] = float(gain_pred_eod)
                predictions["stop_intraday"] = float(stop_pred_intraday)
                predictions["stop_eod"] = float(stop_pred_eod)
                predictions["direction_intraday"] = float(direction_prob_intraday)
                predictions["direction_eod"] = float(direction_prob_eod)
                predictions["spike_intraday"] = float(spike_prob_intraday)
                predictions["spike_eod"] = float(spike_prob_eod)
            
            # Derived metrics
            predictions["rr_ratio"] = abs(gain_pred / stop_pred) if stop_pred != 0 else 0.0
            if self.ttm_models.get("ttm_2") is not None:
                ttm_head_cfg = dict(XGB_TRAINING_CONFIG.get("ttm_head", {}) or {})
                gating_mode = str(ttm_head_cfg.get("gating_mode", "STANDARD")).strip().upper()
                if gating_mode == "SNIPER":
                    sniper_weight = float(ttm_head_cfg.get("sniper_ttm_weight", 0.70))
                    predictions["spike_score"] = direction_prob * spike_prob * (ttm_2_prob ** sniper_weight)
                    predictions["ttm_gated"] = True
                else:
                    predictions["spike_score"] = direction_prob * spike_prob
                    predictions["ttm_gated"] = True
            else:
                predictions["spike_score"] = direction_prob * spike_prob
                predictions["ttm_gated"] = False
            
            return predictions
            
        except Exception as e:
            logger.error(f"Error predicting bucket: {e}", exc_info=True)
            return {
                "gain": 0.0,
                "stop": 0.0,
                "direction": 0.5,
                "spike": 0.0,
                "ensemble_mode": "error_fallback",
                "rr_ratio": 0.0,
                "spike_score": 0.0,
                "ttm_2": 0.5,
                "ttm_gated": False,
            }
    
    def predict(
        self,
        symbol: str,
        target_expiry: Optional[str] = None,
        option_type: Optional[str] = None,
        lookback_days: Optional[int] = None,
        allow_sparse: bool = False,
        bucket_abs_cap: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Generate predictions for all buckets using trainer-aligned pipeline.
        
        Args:
            symbol: Underlying symbol
            target_expiry: Optional target expiry (for reporting only)
            option_type: Optional option type filter
            lookback_days: Optional lookback period
            
        Returns:
            Dictionary with predictions by option_type and integer bucket
        """
        _start_ts = time.time()
        if not self.is_loaded and not self.load_models():
            logger.error("Models not loaded and auto-load failed.")
            dur = time.time() - _start_ts
            self.timing_tracker.record(symbol, option_type or "CE", dur, success=False, error_msg="models_not_loaded", lookback_days=lookback_days)
            return self._empty_result(symbol, target_expiry, "Models not loaded")
        
        try:
            # Import sequence_builder functions (same path as trainer)
            from sequence_builder import build_flat_sequences, _build_daily_vectors, build_single_flat_sequence
            self._ensure_data_engine()
            
            if lookback_days is None:
                lookback_days = self.lookback_days
            df, source_used, feature_err = self._prepare_recent_feature_frame(
                symbol=symbol,
                lookback_days=lookback_days,
            )
            if df.is_empty():
                return self._empty_result(symbol, target_expiry, feature_err or "Feature engineering failed")
            time_col = self._sequence_time_col(df)
            
            # Validate moneyness_bucket exists (pre-computed by DataEngine)
            if "moneyness_bucket" not in df.columns:
                logger.error("moneyness_bucket not found in DataEngine output")
                return self._empty_result(symbol, target_expiry, "moneyness_bucket missing")
            
            # Check unique temporal points (dates for EOD, bars for intraday).
            unique_days = int(df.select(pl.col(time_col).n_unique()).item())
            logger.info(f"Unique points ({time_col}): {unique_days}")
            min_points_required = (
                max(int(self.seq_len), int(self.min_days_required))
                if time_col == "ts"
                else int(self.min_days_required)
            )
            
            if unique_days < min_points_required and not allow_sparse:
                logger.warning(f"Insufficient history points: {unique_days} < {min_points_required} ({time_col})")
                return self._empty_result(symbol, target_expiry, f"Insufficient days: {unique_days}")
            if unique_days < min_points_required and allow_sparse:
                # Accuracy guard: do not run padded inference when data is ultra-thin.
                sparse_hard_floor = max(5, int(np.ceil(float(min_points_required) * 0.35)))
                if unique_days < sparse_hard_floor:
                    logger.warning(
                        f"Ultra-sparse mode blocked: unique_points={unique_days} < hard_floor={sparse_hard_floor} "
                        f"(min_required={min_points_required}, {time_col})."
                    )
                    return self._empty_result(
                        symbol,
                        target_expiry,
                        f"Ultra-sparse data blocked: {unique_days}<{sparse_hard_floor}",
                    )
                logger.warning(
                    f"Sparse mode enabled: unique_points={unique_days} < min_required={min_points_required} ({time_col}). "
                    "Proceeding with padded sequences."
                )
            
            # Process each bucket
            predictions = {"CE": {}, "PE": {}}
            ultra_segment = self._resolve_ultra_segment(
                symbol=symbol,
                source_used=str(self._last_fetch_source or source_used),
            )
            if ultra_segment:
                logger.info(f"Ultra-hybrid routing active for {symbol}: segment={ultra_segment}")
            
            option_types = [option_type] if option_type else ["CE", "PE"]
            
            normalized_bucket_abs_cap: Optional[int] = None
            if bucket_abs_cap is not None:
                try:
                    normalized_bucket_abs_cap = max(0, int(bucket_abs_cap))
                except Exception:
                    normalized_bucket_abs_cap = None

            for opt_type in option_types:
                opt_df = df.filter(pl.col("option_type") == opt_type)
                
                if opt_df.is_empty():
                    logger.warning(f"No data for option_type={opt_type}")
                    continue
                
                available_buckets = sorted(opt_df["moneyness_bucket"].unique().to_list())
                if normalized_bucket_abs_cap is not None:
                    available_buckets = [
                        int(bucket)
                        for bucket in available_buckets
                        if abs(int(bucket)) <= int(normalized_bucket_abs_cap)
                    ]
                    if not available_buckets:
                        logger.warning(
                            f"{opt_type} no available buckets within abs cap {int(normalized_bucket_abs_cap)}"
                        )
                        continue
                logger.info(f"{opt_type} available buckets: {available_buckets}")
                
                for bucket in available_buckets:
                    bucket_df = opt_df.filter(pl.col("moneyness_bucket") == bucket)
                    
                    if bucket_df.is_empty():
                        logger.warning(f"{opt_type} bucket {bucket}: no data")
                        predictions[opt_type][bucket] = None
                        continue

                    if ultra_segment:
                        ultra_pred = self._predict_bucket_ultra(
                            segment_key=ultra_segment,
                            df=df,
                            bucket_df=bucket_df,
                            option_type=opt_type,
                            time_col=time_col,
                        )
                        if ultra_pred is not None:
                            predictions[opt_type][bucket] = ultra_pred
                            logger.info(
                                f"{opt_type} bucket {bucket}: "
                                f"gain={ultra_pred['gain']:.2f}%, "
                                f"stop={ultra_pred['stop']:.2f}%, "
                                f"dir={ultra_pred['direction']:.3f}, "
                                f"spike={ultra_pred['spike']:.3f}, "
                                f"segment={ultra_segment}"
                            )
                            continue
                    
                    # Use strict partition-safe sequence path only when not in sparse mode.
                    strict_err: Optional[str] = None
                    spike_flat_sequence: Optional[np.ndarray] = None
                    if not allow_sparse:
                        try:
                            X_bucket, _, bucket_meta = build_flat_sequences(
                                df=bucket_df,
                                seq_len=self.seq_len,
                                feature_cols=self.feature_columns,
                                return_metadata=True,
                                partition_cols=TRAINING_PARTITION_COLS,
                                time_col=time_col,
                            )
                        except Exception as e:
                            strict_err = str(e)
                            X_bucket = None
                            bucket_meta = []
                    else:
                        X_bucket = None
                        bucket_meta = []

                    if X_bucket is not None and X_bucket.shape[0] > 0 and len(bucket_meta) > 0:
                        # Latest sequence across partitions (closest to live context).
                        latest_idx = max(range(len(bucket_meta)), key=lambda i: bucket_meta[i]["date"])
                        flat_sequence = X_bucket[latest_idx]
                        latest_date = bucket_meta[latest_idx]["date"]
                        seq_count = int(X_bucket.shape[0])
                        days_used = self.seq_len
                        was_padded = False

                        # Phase 5: Build spike-extended flat sequence if per-head cols available.
                        if self.spike_flat_dim > 0:
                            spike_cols = self._resolve_spike_feature_cols()
                            if spike_cols:
                                try:
                                    X_spike_bucket, _, _ = build_flat_sequences(
                                        df=bucket_df,
                                        seq_len=self.seq_len,
                                        feature_cols=spike_cols,
                                        return_metadata=True,
                                        partition_cols=TRAINING_PARTITION_COLS,
                                        time_col=time_col,
                                    )
                                    if X_spike_bucket is not None and X_spike_bucket.shape[0] > latest_idx:
                                        spike_flat_sequence = X_spike_bucket[latest_idx]
                                except Exception as e:
                                    logger.warning(f"Phase 5: spike-extended sequence failed: {e}")

                    if X_bucket is not None and X_bucket.shape[0] > 0 and len(bucket_meta) > 0:
                        # Latest sequence across partitions (closest to live context).
                        latest_idx = max(range(len(bucket_meta)), key=lambda i: bucket_meta[i]["date"])
                        flat_sequence = X_bucket[latest_idx]
                        latest_date = bucket_meta[latest_idx]["date"]
                        seq_count = int(X_bucket.shape[0])
                        days_used = self.seq_len
                        was_padded = False
                    else:
                        # Do not silently use sparse approximations unless sparse mode is explicitly enabled.
                        if not allow_sparse:
                            if strict_err:
                                logger.info(
                                    f"{opt_type} bucket {bucket}: strict path unavailable in non-sparse mode "
                                    f"({strict_err}); skipping bucket."
                                )
                            predictions[opt_type][bucket] = None
                            continue
                        # Sparse fallback: build from the single best partition (max history, latest timestamp).
                        try:
                            group_cols = [c for c in TRAINING_PARTITION_COLS if c in bucket_df.columns]
                            best_daily_features: List[np.ndarray] = []
                            best_latest_date: Any = None
                            best_latest_key = ""
                            best_days = 0

                            if group_cols:
                                groups = bucket_df.group_by(group_cols, maintain_order=True)
                                for _group_key, group_df in groups:
                                    daily_features, _, daily_dates, _ = _build_daily_vectors(
                                        group_df=group_df,
                                        feature_cols=self.feature_columns,
                                        target_cols=[],
                                        time_col=time_col,
                                    )
                                    if len(daily_features) == 0:
                                        continue
                                    cand_days = int(len(daily_features))
                                    cand_latest = daily_dates[-1]
                                    cand_latest_key = str(cand_latest)
                                    if (
                                        cand_days > best_days
                                        or (cand_days == best_days and cand_latest_key > best_latest_key)
                                    ):
                                        best_days = cand_days
                                        best_latest_date = cand_latest
                                        best_latest_key = cand_latest_key
                                        best_daily_features = daily_features
                            else:
                                daily_features, _, daily_dates, _ = _build_daily_vectors(
                                    group_df=bucket_df,
                                    feature_cols=self.feature_columns,
                                    target_cols=[],
                                    time_col=time_col,
                                )
                                if len(daily_features) > 0:
                                    best_daily_features = daily_features
                                    best_days = int(len(daily_features))
                                    best_latest_date = daily_dates[-1]
                                    best_latest_key = str(best_latest_date)

                            if best_days <= 0 or len(best_daily_features) == 0:
                                predictions[opt_type][bucket] = None
                                continue
                            flat_sequence = build_single_flat_sequence(
                                best_daily_features,
                                seq_len=self.seq_len
                            )
                            latest_date = best_latest_date
                            seq_count = 1
                            days_used = min(best_days, self.seq_len)
                            was_padded = best_days < self.seq_len
                        except Exception as e:
                            if strict_err:
                                logger.warning(
                                    f"{opt_type} bucket {bucket}: strict+fallback failed "
                                    f"(strict={strict_err}; fallback={e})"
                                )
                            else:
                                logger.warning(f"{opt_type} bucket {bucket}: fallback sequence failed ({e})")
                            predictions[opt_type][bucket] = None
                            continue
                    
                    # Validate dimensions
                    if flat_sequence.shape[0] != self.flat_dim:
                        logger.error(f"{opt_type} bucket {bucket}: dimension mismatch {flat_sequence.shape[0]} != {self.flat_dim}")
                        predictions[opt_type][bucket] = None
                        continue
                    
                    # Predict
                    bucket_pred = self._predict_bucket(
                        flat_sequence,
                        spike_flat_sequence=spike_flat_sequence,
                    )
                    bucket_pred["days_used"] = days_used
                    bucket_pred["was_padded"] = bool(was_padded)
                    bucket_pred["sequences_available"] = seq_count
                    bucket_pred["latest_sequence_date"] = str(latest_date)
                    predictions[opt_type][bucket] = bucket_pred
                    
                    logger.info(
                        f"{opt_type} bucket {bucket}: "
                        f"gain={bucket_pred['gain']:.2f}%, "
                        f"stop={bucket_pred['stop']:.2f}%, "
                        f"dir={bucket_pred['direction']:.3f}, "
                        f"spike={bucket_pred['spike']:.3f}"
                    )
            
            # Find best entry
            best = self.get_best_entry(predictions)
            
            # Count valid predictions
            valid_count = sum(
                1 for opt_type in predictions.values()
                for pred in opt_type.values()
                if pred is not None
            )
            
            logger.info(f"Prediction complete: {valid_count} valid buckets")
            
            # Build result
            result = {
                "symbol": symbol,
                "target_expiry": target_expiry,
                "predictions": predictions,
                "best": best,
                "meta": {
                    "lookback_days": lookback_days,
                    "data_source": self._last_fetch_source,
                    "unique_days": unique_days,
                    "allow_sparse": bool(allow_sparse),
                "total_rows": len(df),
                "seq_len": self.seq_len,
                "n_features": self.n_features,
                "flat_dim": self.flat_dim,
                "valid_buckets": valid_count,
                "bucket_abs_cap": normalized_bucket_abs_cap,
            }
            }
            
            dur = time.time() - _start_ts
            self.timing_tracker.record(symbol, option_type or "CE", dur, success=True, n_features=self.n_features if hasattr(self, 'n_features') else None, lookback_days=lookback_days, n_buckets=valid_count)
            return result
            
        except Exception as e:
            dur = time.time() - _start_ts
            self.timing_tracker.record(symbol, option_type or "CE", dur, success=False, error_msg=str(e)[:200], lookback_days=lookback_days)
            logger.error(f"Error in predict(): {e}", exc_info=True)
            return self._empty_result(symbol, target_expiry, f"Prediction error: {str(e)}")
    
    def predict_auto(
        self,
        symbol: str,
        option_type: str = "CE",
        target_expiry: Optional[str] = None,
        lookback_days: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Trading Desk compatibility wrapper.
        Returns legacy auto-sync structure expected by UI.
        """
        option_type = (option_type or "CE").upper()
        if option_type not in {"CE", "PE"}:
            raise ValueError(f"Invalid option_type: {option_type}. Expected CE or PE.")

        if not self.is_loaded and not self.load_models():
            raise ValueError("Could not load trained model. Please train/load models first.")

        if lookback_days is None:
            lookback_days = self.lookback_days
        normalized_bucket_abs_cap = kwargs.get("bucket_abs_cap")
        if normalized_bucket_abs_cap is not None:
            try:
                normalized_bucket_abs_cap = max(0, int(normalized_bucket_abs_cap))
            except Exception:
                normalized_bucket_abs_cap = None
        unique_days_hint = self._quick_unique_days(symbol, lookback_days)
        rollup_cfg = dict(XGB_TRAINING_CONFIG.get("intraday_rollup", {}) or {})
        rollup_enabled = bool(rollup_cfg.get("enabled", False))
        min_required_hint = (
            int(self.min_days_required)
            if rollup_enabled
            else max(int(self.seq_len), int(self.min_days_required))
        )
        use_sparse_first = unique_days_hint < min_required_hint

        core = self.predict(
            symbol=symbol,
            target_expiry=target_expiry,
            option_type=option_type,
            lookback_days=lookback_days,
            allow_sparse=use_sparse_first,
            bucket_abs_cap=normalized_bucket_abs_cap,
        )

        if "error" in core.get("meta", {}):
            err_msg = str(core["meta"]["error"])
            sparse_retriable = (
                "Insufficient days" in err_msg
                or "No predictions available" in err_msg
                or "No valid buckets available" in err_msg
            )
            if sparse_retriable:
                core = self.predict(
                    symbol=symbol,
                    target_expiry=target_expiry,
                    option_type=option_type,
                    lookback_days=lookback_days,
                    allow_sparse=True,
                    bucket_abs_cap=normalized_bucket_abs_cap,
                )
            if "error" in core.get("meta", {}):
                err2 = str(core["meta"]["error"])
                if "Ultra-sparse data blocked" not in err2:
                    raise ValueError(err2)

        def _retry_wide_lookback(curr_core: Dict[str, Any]) -> Dict[str, Any]:
            wide_days = max(int(lookback_days or self.lookback_days), 365)
            return self.predict(
                symbol=symbol,
                target_expiry=target_expiry,
                option_type=option_type,
                lookback_days=wide_days,
                allow_sparse=True,
                bucket_abs_cap=normalized_bucket_abs_cap,
            )

        def _soft_empty_auto(reason: str, curr_core: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            core_obj = dict(curr_core or core or {})
            meta = dict(core_obj.get("meta") or {})
            meta["error"] = str(reason)
            core_obj["meta"] = meta
            return {
                "symbol": symbol,
                "option_type": option_type,
                "data_source_used": str(meta.get("data_source", "UNKNOWN")),
                "selected_expiry": str(target_expiry or ""),
                "latest_trade_date": None,
                "contract_trade_date_used": "",
                "trade_date_fallback_reason": "",
                "underlying_price": 0.0,
                "current_price": 0.0,
                "atm_strike": 0.0,
                "requested_strike": 0.0,
                "adjusted_strike": 0.0,
                "resolved_strike_steps": 0.0,
                "moneyness_bucket": 0,
                "moneyness_label": "ATM",
                "was_strike_adjusted": False,
                "was_padded": True,
                "actual_days": 0,
                "blast_probability": 0.0,
                "direction_probability": 0.0,
                "spike_probability": 0.0,
                "target_gain_%": 0.0,
                "stoploss_%": 0.0,
                "model_stoploss_%": 0.0,
                "auto_min_sl_pct": 0.0,
                "auto_trail_trigger_pct": 0.0,
                "auto_trail_buffer_pct": 0.0,
                "rr_ratio": 0.0,
                "thresholds_used": self._effective_thresholds(),
                "threshold_pass_breakdown": {
                    "direction": False,
                    "spike": False,
                    "score": False,
                    "min_gain": False,
                    "rr_ratio": False,
                    "max_stop_pct": False,
                },
                "risk_mode": "HIGH_RISK",
                "is_trade_allowed": False,
                "auto_quality_pass": False,
                "auto_gate_reasons": [str(reason)],
                "use_optimized_settings": bool(kwargs.get("use_optimized_settings", True)),
                "atm_corr_profile": str(kwargs.get("atm_corr_profile", "off") or "off"),
                "atm_corr_gate_pass": False,
                "atm_corr_gate_reasons": ["no_valid_prediction"],
                "atm_ce_pe_price_corr": 0.0,
                "atm_ce_pe_obv_corr": 0.0,
                "atm_ce_pe_ema_corr": 0.0,
                "atm_corr_observations": 0,
                "ce_pe_pairing_ratio": 0.0,
                "ce_strike_count": 0,
                "pe_strike_count": 0,
                "paired_strike_count": 0,
                "intraday_distinct_strikes_used": 0,
                "same_day_intraday_contract_rows": 0,
                "dte_days": 0,
                "dte_minutes": 0,
                "moneyness_dist": 0.0,
                "volume_rank": 0.0,
                "oi_rank": 0.0,
                "is_day_after_expiry": False,
                "auto_optimized_settings": dict(AUTO_ENTRY_OPTIMIZATION or {}),
                "lot_size": int(self._lot_size_for_symbol(symbol)),
                "recommended_lots": 0,
                "position_value": 0.0,
                "core_prediction": core_obj,
            }

        if "error" in core.get("meta", {}) and "Ultra-sparse data blocked" in str(core["meta"]["error"]):
            return _soft_empty_auto(str(core["meta"]["error"]), core)

        option_preds = core.get("predictions", {}).get(option_type, {})
        if not option_preds:
            core = _retry_wide_lookback(core)
            if "error" in core.get("meta", {}):
                return _soft_empty_auto(str(core["meta"]["error"]), core)
            option_preds = core.get("predictions", {}).get(option_type, {})
            if not option_preds:
                return _soft_empty_auto(f"No predictions available for option_type={option_type}", core)

        valid_buckets = sorted([b for b, p in option_preds.items() if p is not None], key=lambda x: abs(x))
        # Non-sparse pass can return all-None buckets without setting core.meta["error"].
        # In that case, force one sparse retry before failing so live panel does not stall.
        if not valid_buckets and not use_sparse_first:
            core = self.predict(
                symbol=symbol,
                target_expiry=target_expiry,
                option_type=option_type,
                lookback_days=lookback_days,
                allow_sparse=True,
            )
            if "error" in core.get("meta", {}):
                return _soft_empty_auto(str(core["meta"]["error"]), core)
            option_preds = core.get("predictions", {}).get(option_type, {})
            if not option_preds:
                return _soft_empty_auto(f"No predictions available for option_type={option_type}", core)
            valid_buckets = sorted([b for b, p in option_preds.items() if p is not None], key=lambda x: abs(x))
        if not valid_buckets:
            core = _retry_wide_lookback(core)
            if "error" in core.get("meta", {}):
                return _soft_empty_auto(str(core["meta"]["error"]), core)
            option_preds = core.get("predictions", {}).get(option_type, {})
            valid_buckets = sorted([b for b, p in option_preds.items() if p is not None], key=lambda x: abs(x))
            if not valid_buckets:
                return _soft_empty_auto(f"No valid buckets available for option_type={option_type}", core)

        bucket_abs_cap = kwargs.get("bucket_abs_cap")
        if bucket_abs_cap is not None:
            try:
                bucket_abs_cap = max(0, int(bucket_abs_cap))
            except Exception:
                bucket_abs_cap = None
        if bucket_abs_cap is not None:
            capped_valid_buckets = [b for b in valid_buckets if abs(int(b)) <= int(bucket_abs_cap)]
            if not capped_valid_buckets:
                return _soft_empty_auto(
                    f"No valid buckets within abs cap {int(bucket_abs_cap)} for option_type={option_type}",
                    core,
                )
            valid_buckets = capped_valid_buckets

        selection_thresholds = self._effective_thresholds()
        segment_thresholds = self._segment_threshold_overrides(option_preds)
        if segment_thresholds:
            selection_thresholds.update(segment_thresholds)
        # Optional live-time threshold overrides (keeps final allow/avoid decision in predictor).
        override_map = {
            "direction": "direction_threshold",
            "spike": "spike_threshold",
            "score": "score_threshold",
            "min_gain": "min_gain_pct",
            "rr_ratio": "rr_ratio_min",
            "max_stop_pct": "max_stop_pct",
        }
        for k, kw in override_map.items():
            if kw in kwargs and kwargs.get(kw) is not None:
                try:
                    selection_thresholds[k] = float(kwargs.get(kw))
                except Exception:
                    logger.debug("threshold override: %s failed to parse as float", kw)

        def _passes_base_thresholds(pred: Dict[str, Any]) -> bool:
            try:
                segment_key = str(pred.get("segment_key", "")).upper()
                disable_spike_gate = segment_key == "EOD_INDEX"
                spike_ok = True if disable_spike_gate else (
                    float(pred.get("spike", 0.0)) >= float(selection_thresholds["spike"])
                )
                score_ok = True if disable_spike_gate else (
                    float(pred.get("spike_score", 0.0)) >= float(selection_thresholds["score"])
                )
                return bool(
                    float(pred.get("direction", 0.0)) >= float(selection_thresholds["direction"])
                    and spike_ok
                    and score_ok
                    and float(pred.get("gain", -1e9)) >= float(selection_thresholds["min_gain"])
                    and float(pred.get("rr_ratio", 0.0)) >= float(selection_thresholds["rr_ratio"])
                    and abs(float(pred.get("stop", 0.0))) <= float(selection_thresholds["max_stop_pct"])
                )
            except Exception:
                return False

        # Selection policy for live use:
        # - atm_first (default): ATM preference if threshold pass, then best threshold bucket.
        # - gain_first: choose max gain bucket among threshold-passing (fallback valid buckets).
        # - atm_otm_gain_first: prefer ATM/OTM bucket only, ranked by gain/rr/spike.
        bucket_selection_mode = str(kwargs.get("bucket_selection_mode", "atm_first") or "atm_first").strip().lower()
        threshold_passing_buckets = [
            b for b in valid_buckets
            if _passes_base_thresholds(option_preds.get(b) or {})
        ]

        def _bucket_is_atm_or_otm(bucket: int) -> bool:
            b = int(bucket)
            if b == 0:
                return True
            if option_type == "CE":
                return b > 0
            return b < 0

        def _pick_ranked_bucket(candidates: List[int], gain_first: bool) -> Optional[int]:
            if not candidates:
                return None
            scored: List[Tuple[int, float, float, float, int]] = []
            for b in candidates:
                pred_b = option_preds.get(b) or {}
                gain_v = float(pred_b.get("gain", 0.0))
                rr_v = float(pred_b.get("rr_ratio", 0.0))
                spk_v = float(pred_b.get("spike_score", 0.0))
                atm_otm_bonus = 1 if _bucket_is_atm_or_otm(int(b)) else 0
                scored.append((int(b), gain_v, rr_v, spk_v, atm_otm_bonus))
            if gain_first:
                scored.sort(key=lambda x: (x[1], x[2], x[3], x[4], -abs(int(x[0]))), reverse=True)
            else:
                scored.sort(key=lambda x: (x[3], x[2], x[1], x[4], -abs(int(x[0]))), reverse=True)
            return int(scored[0][0])

        if bucket_selection_mode == "atm_otm_gain_first":
            atm_otm_threshold = [b for b in threshold_passing_buckets if _bucket_is_atm_or_otm(int(b))]
            atm_otm_valid = [b for b in valid_buckets if _bucket_is_atm_or_otm(int(b))]
            selected_bucket = _pick_ranked_bucket(
                atm_otm_threshold if atm_otm_threshold else atm_otm_valid,
                gain_first=True,
            )
            if selected_bucket is None:
                selected_bucket = _pick_ranked_bucket(
                    threshold_passing_buckets if threshold_passing_buckets else valid_buckets,
                    gain_first=True,
                )
            selected_bucket = int(selected_bucket if selected_bucket is not None else valid_buckets[0])
        elif bucket_selection_mode == "gain_first":
            selected_bucket = _pick_ranked_bucket(
                threshold_passing_buckets if threshold_passing_buckets else valid_buckets,
                gain_first=True,
            )
            selected_bucket = int(selected_bucket if selected_bucket is not None else valid_buckets[0])
        else:
            atm_candidate = option_preds.get(0)
            if atm_candidate is not None and _passes_base_thresholds(atm_candidate):
                selected_bucket = 0
            elif threshold_passing_buckets:
                selected_bucket = int(
                    _pick_ranked_bucket(threshold_passing_buckets, gain_first=False) or threshold_passing_buckets[0]
                )
            else:
                selected_bucket = int(_pick_ranked_bucket(valid_buckets, gain_first=False) or valid_buckets[0])

        was_strike_adjusted = selected_bucket != 0
        selected_pred = option_preds[selected_bucket]

        step = float(self._strike_step_for_symbol(symbol))
        lot_size = int(self._lot_size_for_symbol(symbol))
        latest_trade_date = None
        latest_expiry = target_expiry
        resolved_expiry = target_expiry
        underlying_price = 0.0
        current_price = 0.0
        contract_vol = 0.0
        contract_oi = 0.0
        side_total_volume = 0.0
        side_total_oi = 0.0
        vol_rank = 0.0
        oi_rank = 0.0
        atm_strike = 0.0
        adjusted_strike = float(selected_bucket * step) if step > 0 else 0.0
        ce_strike_count = 0
        pe_strike_count = 0
        paired_strike_count = 0
        ce_pe_pairing_ratio = 0.0
        ce_pe_pairing_source = "options_data"
        contract_updated_at = ""
        underlying_updated_at = ""
        contract_quote_source_used = ""
        contract_quote_match_type = ""
        requested_strike = float(adjusted_strike)
        contract_trade_date_used = ""
        trade_date_fallback_reason = ""
        intraday_distinct_strikes_used = 0
        same_day_intraday_contract_rows = 0
        resolved_strike_steps = 0.0

        # Latest market snapshot for UI fields + auto-quality gating context.
        # IMPORTANT: do not fail full prediction when DB is temporarily write-locked.
        try:
            with open_read_connection(DB_PATH, logger=logger, context=f"predictor.market_snapshot:{symbol}:{option_type}") as conn:
                has_main_table = self._table_exists(DB_TABLE_NAME)
                has_intraday_table = self._table_exists(INTRADAY_TABLE_NAME)
                latest_trade_date_main = None
                latest_trade_date_intraday = None
                intraday_contract_trade_date = None

                if has_main_table:
                    latest_trade_date_main = conn.execute(
                        f"SELECT MAX(date) FROM {DB_TABLE_NAME} WHERE symbol = ?",
                        [symbol],
                    ).fetchone()[0]
                if has_intraday_table:
                    latest_trade_date_intraday = conn.execute(
                        f"""
                        SELECT MAX(date)
                        FROM {INTRADAY_TABLE_NAME}
                        WHERE symbol = ?
                          AND option_type = ?
                        """,
                        [symbol, option_type],
                    ).fetchone()[0]
                intraday_snapshot_min_distinct_strikes = max(
                    1,
                    int(kwargs.get("intraday_snapshot_min_distinct_strikes", 4) or 4),
                )

                prefer_intraday_snapshot = False
                if latest_trade_date_intraday is not None and (
                    latest_trade_date_main is None or latest_trade_date_intraday >= latest_trade_date_main
                ):
                    latest_trade_date = latest_trade_date_intraday
                    intraday_contract_trade_date = latest_trade_date_intraday
                    prefer_intraday_snapshot = True
                else:
                    latest_trade_date = latest_trade_date_main
                    intraday_contract_trade_date = latest_trade_date_intraday

                def _to_date_or_none(value: Any) -> Optional[date_type]:
                    if isinstance(value, datetime):
                        return value.date()
                    if isinstance(value, date_type):
                        return value
                    if value in (None, ""):
                        return None
                    try:
                        return datetime.fromisoformat(str(value)).date()
                    except Exception:
                        return None

                def _table_exists_conn(table_name: str) -> bool:
                    row = conn.execute(
                        """
                        SELECT COUNT(*)
                        FROM information_schema.tables
                        WHERE lower(table_schema) = 'main'
                          AND lower(table_name) = lower(?)
                        """,
                        [table_name],
                    ).fetchone()
                    return bool(row and int(row[0] or 0) > 0)

                latest_trade_date_only = _to_date_or_none(latest_trade_date)
                today_date = date_type.today()
                guard_seed_table_exists = bool(has_intraday_table and _table_exists_conn(LIVE_INTRADAY_GUARD_SEED_TABLE))
                intraday_15m_source_predicate_sql = f"AND {_intraday_15m_compatible_source_sql('source')}"
                guard_seed_max_age_sec = max(
                    5.0,
                    float(kwargs.get("intraday_guard_seed_max_age_sec", 45.0) or 45.0),
                )
                guard_seed_cutoff_dt = datetime.now() - timedelta(seconds=guard_seed_max_age_sec)
                # If latest trade-date lags current day (e.g. pre-open/day-after-expiry),
                # force expiry strictly ahead of that stale trade-date to avoid expired lock.
                intraday_expiry_cmp = ">" if (
                    latest_trade_date_only is not None and latest_trade_date_only < today_date
                ) else ">="

                latest = None
                nearest_upcoming_expiry = None

                # Prefer freshest intraday snapshot (LIVE_GATEWAY / WS lanes) when available.
                if prefer_intraday_snapshot and has_intraday_table and latest_trade_date is not None:
                    latest = conn.execute(
                        f"""
                        SELECT
                            date,
                            expiry_date AS selected_expiry,
                            underlying_price,
                            close
                        FROM {INTRADAY_TABLE_NAME}
                        WHERE symbol = ?
                          AND option_type = ?
                          AND date = ?
                        ORDER BY
                            CASE UPPER(TRIM(COALESCE(CAST(source AS VARCHAR), '')))
                                WHEN 'LIVE_GATEWAY' THEN 0
                                WHEN 'UPSTOX_WS_LIVE' THEN 1
                                WHEN 'UPSTOX_API_15M' THEN 2
                                ELSE 3
                            END ASC,
                            CAST(ts AS TIMESTAMP) DESC,
                            ABS(strike - underlying_price) ASC
                        LIMIT 1
                        """,
                        [symbol, option_type, latest_trade_date],
                    ).fetchone()
                    nearest_upcoming_expiry = conn.execute(
                        f"""
                        SELECT expiry_date AS exp, COUNT(*) c
                        FROM {INTRADAY_TABLE_NAME}
                        WHERE symbol = ?
                          AND option_type = ?
                          AND expiry_date {intraday_expiry_cmp} ?
                        GROUP BY 1
                        ORDER BY exp ASC, c DESC
                        LIMIT 1
                        """,
                        [symbol, option_type, latest_trade_date],
                    ).fetchone()
                    if latest is not None and nearest_upcoming_expiry is not None:
                        intraday_expiry = nearest_upcoming_expiry[0]
                        same_day_seed_scope = bool(
                            guard_seed_table_exists
                            and _to_date_or_none(latest_trade_date) == today_date
                        )
                        if same_day_seed_scope:
                            intraday_cov_row = conn.execute(
                                f"""
                                SELECT COUNT(DISTINCT strike)
                                FROM (
                                    SELECT CAST(strike AS DOUBLE) AS strike
                                    FROM {INTRADAY_TABLE_NAME}
                                    WHERE symbol = ?
                                      AND option_type = ?
                                      AND CAST(date AS DATE) = ?
                                      AND CAST(expiry_date AS DATE) = ?
                                    UNION ALL
                                    SELECT CAST(strike AS DOUBLE) AS strike
                                    FROM {LIVE_INTRADAY_GUARD_SEED_TABLE}
                                    WHERE symbol = ?
                                      AND option_type = ?
                                      AND CAST(date AS DATE) = ?
                                      AND CAST(expiry_date AS DATE) = ?
                                      AND CAST(ts AS TIMESTAMP) >= ?
                                ) seed_union
                                """,
                                [
                                    symbol,
                                    option_type,
                                    latest_trade_date,
                                    intraday_expiry,
                                    symbol,
                                    option_type,
                                    latest_trade_date,
                                    intraday_expiry,
                                    guard_seed_cutoff_dt,
                                ],
                            ).fetchone()
                        else:
                            intraday_cov_row = conn.execute(
                                f"""
                                SELECT COUNT(DISTINCT strike)
                                FROM {INTRADAY_TABLE_NAME}
                                WHERE symbol = ?
                                  AND option_type = ?
                                  AND CAST(date AS DATE) = ?
                                  AND CAST(expiry_date AS DATE) = ?
                                """,
                                [symbol, option_type, latest_trade_date, intraday_expiry],
                            ).fetchone()
                        intraday_distinct_strikes = (
                            int(intraday_cov_row[0]) if intraday_cov_row and intraday_cov_row[0] is not None else 0
                        )
                        intraday_distinct_strikes_used = int(max(0, intraday_distinct_strikes))
                        if intraday_distinct_strikes < intraday_snapshot_min_distinct_strikes:
                            # Avoid strike-lock when intraday snapshot has very sparse strike coverage.
                            trade_date_fallback_reason = (
                                f"intraday_distinct_strikes_lt_{int(intraday_snapshot_min_distinct_strikes)}"
                            )
                            latest = None
                            nearest_upcoming_expiry = None
                            latest_trade_date = (
                                latest_trade_date_main if latest_trade_date_main is not None else latest_trade_date
                            )

                # Main-table fallback when intraday snapshot unavailable or older.
                if latest is None and has_main_table:
                    main_ref_date = latest_trade_date_main if latest_trade_date_main is not None else latest_trade_date
                    if main_ref_date is not None:
                        latest = conn.execute(
                            f"""
                            SELECT date, COALESCE(final_expiry, expiry_date) AS selected_expiry, underlying_price, close
                            FROM {DB_TABLE_NAME}
                            WHERE symbol = ? AND option_type = ?
                              AND date = ?
                            ORDER BY COALESCE(final_expiry, expiry_date) DESC, ABS(strike - underlying_price) ASC
                            LIMIT 1
                            """,
                            [symbol, option_type, main_ref_date],
                        ).fetchone()
                        nearest_upcoming_expiry = conn.execute(
                            f"""
                            SELECT COALESCE(final_expiry, expiry_date) AS exp, COUNT(*) c
                            FROM {DB_TABLE_NAME}
                            WHERE symbol = ?
                              AND option_type = ?
                              AND COALESCE(final_expiry, expiry_date) > ?
                            GROUP BY 1
                            ORDER BY exp ASC, c DESC
                            LIMIT 1
                            """,
                            [symbol, option_type, main_ref_date],
                        ).fetchone()

                # Last safety fallback: intraday without date pin if both paths above miss.
                if latest is None and has_intraday_table:
                    latest = conn.execute(
                        f"""
                        SELECT
                            date,
                            expiry_date AS selected_expiry,
                            underlying_price,
                            close
                        FROM {INTRADAY_TABLE_NAME}
                        WHERE symbol = ?
                          AND option_type = ?
                        ORDER BY
                            CAST(date AS DATE) DESC,
                            CASE UPPER(TRIM(COALESCE(CAST(source AS VARCHAR), '')))
                                WHEN 'LIVE_GATEWAY' THEN 0
                                WHEN 'UPSTOX_WS_LIVE' THEN 1
                                WHEN 'UPSTOX_API_15M' THEN 2
                                ELSE 3
                            END ASC,
                            CAST(ts AS TIMESTAMP) DESC
                        LIMIT 1
                        """,
                        [symbol, option_type],
                    ).fetchone()
                    if latest is not None and nearest_upcoming_expiry is None:
                        latest_row_date_only = _to_date_or_none(latest[0])
                        expiry_ref_date = latest_row_date_only or latest_trade_date_only or today_date
                        intraday_fallback_expiry_cmp = ">" if (
                            expiry_ref_date is not None and expiry_ref_date < today_date
                        ) else ">="
                        nearest_upcoming_expiry = conn.execute(
                            f"""
                            SELECT expiry_date AS exp, COUNT(*) c
                            FROM {INTRADAY_TABLE_NAME}
                            WHERE symbol = ?
                              AND option_type = ?
                              AND expiry_date {intraday_fallback_expiry_cmp} ?
                            GROUP BY 1
                            ORDER BY exp ASC, c DESC
                            LIMIT 1
                            """,
                            [symbol, option_type, expiry_ref_date or today_date],
                        ).fetchone()
                if latest is None:
                    raise ValueError(f"No latest market snapshot found for {symbol} {option_type}")

                latest_row_date, latest_expiry, underlying_price, current_price = latest
                if latest_trade_date is None and latest_row_date is not None:
                    latest_trade_date = latest_row_date
                underlying_price = float(underlying_price or 0.0)
                resolved_expiry = nearest_upcoming_expiry[0] if nearest_upcoming_expiry else latest_expiry

                def _resolve_recent_trade_date(
                    table_name: str,
                    expiry_expr: str,
                    source_predicate_sql: str = "",
                    option_type_filter: Optional[str] = None,
                    require_liquidity: bool = False,
                    allow_any_expiry_fallback: bool = False,
                ) -> Optional[Any]:
                    def _run(include_expiry_filter: bool) -> Optional[Any]:
                        where_parts = [
                            "UPPER(TRIM(CAST(symbol AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))"
                        ]
                        params: list[Any] = [symbol]
                        if option_type_filter in {"CE", "PE"}:
                            where_parts.append(
                                "UPPER(TRIM(CAST(option_type AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))"
                            )
                            params.append(option_type_filter)
                        if latest_trade_date is not None:
                            where_parts.append("CAST(date AS DATE) <= ?")
                            params.append(latest_trade_date)
                        if include_expiry_filter and resolved_expiry is not None:
                            where_parts.append(f"CAST({expiry_expr} AS DATE) = ?")
                            params.append(resolved_expiry)
                        if require_liquidity:
                            where_parts.append(
                                "(COALESCE(CAST(vol AS DOUBLE), 0.0) > 0 OR COALESCE(CAST(oi AS DOUBLE), 0.0) > 0)"
                            )
                        row = conn.execute(
                            f"""
                            SELECT MAX(CAST(date AS DATE))
                            FROM {table_name}
                            WHERE {" AND ".join(where_parts)}
                              {source_predicate_sql}
                            """,
                            params,
                        ).fetchone()
                        if not row:
                            return None
                        return row[0]

                    trade_date = _run(include_expiry_filter=True)
                    if (
                        trade_date is None
                        and allow_any_expiry_fallback
                        and resolved_expiry is not None
                    ):
                        trade_date = _run(include_expiry_filter=False)
                    return trade_date

                def _load_pairing_stats(
                    table_name: str,
                    expiry_expr: str,
                    trade_date: Optional[Any],
                    source_predicate_sql: str = "",
                ) -> tuple[int, int, int]:
                    if trade_date is None:
                        return 0, 0, 0
                    row = conn.execute(
                        f"""
                        WITH strike_side AS (
                            SELECT
                                CAST(strike AS DOUBLE) AS strike,
                                MAX(CASE WHEN UPPER(TRIM(CAST(option_type AS VARCHAR))) = 'CE' THEN 1 ELSE 0 END) AS has_ce,
                                MAX(CASE WHEN UPPER(TRIM(CAST(option_type AS VARCHAR))) = 'PE' THEN 1 ELSE 0 END) AS has_pe
                            FROM {table_name}
                            WHERE UPPER(TRIM(CAST(symbol AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                              AND CAST(date AS DATE) = ?
                              AND CAST({expiry_expr} AS DATE) = ?
                              AND UPPER(TRIM(CAST(option_type AS VARCHAR))) IN ('CE', 'PE')
                              AND strike IS NOT NULL
                              {source_predicate_sql}
                            GROUP BY 1
                        )
                        SELECT
                            COALESCE(SUM(has_ce), 0) AS ce_cnt,
                            COALESCE(SUM(has_pe), 0) AS pe_cnt,
                            COALESCE(SUM(CASE WHEN has_ce = 1 AND has_pe = 1 THEN 1 ELSE 0 END), 0) AS paired_cnt
                        FROM strike_side
                        """,
                        [symbol, trade_date, resolved_expiry],
                    ).fetchone()
                    if not row:
                        return 0, 0, 0
                    return (
                        int(row[0] or 0),
                        int(row[1] or 0),
                        int(row[2] or 0),
                    )

                def _pairing_ratio(ce_cnt: int, pe_cnt: int, paired_cnt: int) -> float:
                    pairing_denom = max(int(ce_cnt or 0), int(pe_cnt or 0), 1)
                    return float(int(paired_cnt or 0)) / float(pairing_denom)

                def _load_side_liquidity(
                    table_name: str,
                    expiry_expr: str,
                    trade_date: Optional[Any],
                    source_predicate_sql: str = "",
                ) -> tuple[float, float]:
                    if trade_date is None:
                        return 0.0, 0.0
                    row = conn.execute(
                        f"""
                        SELECT
                            COALESCE(SUM(COALESCE(CAST(vol AS DOUBLE), 0.0)), 0.0) AS side_vol,
                            COALESCE(SUM(COALESCE(CAST(oi AS DOUBLE), 0.0)), 0.0) AS side_oi
                        FROM {table_name}
                        WHERE UPPER(TRIM(CAST(symbol AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                          AND UPPER(TRIM(CAST(option_type AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                          AND CAST(date AS DATE) = ?
                          AND CAST({expiry_expr} AS DATE) = ?
                          {source_predicate_sql}
                        """,
                        [symbol, option_type, trade_date, resolved_expiry],
                    ).fetchone()
                    if not row:
                        return 0.0, 0.0
                    return (
                        float(row[0] or 0.0),
                        float(row[1] or 0.0),
                    )

                main_pairing_date = _resolve_recent_trade_date(
                    DB_TABLE_NAME,
                    "COALESCE(final_expiry, expiry_date)",
                    allow_any_expiry_fallback=True,
                )
                main_side_liq_date = _resolve_recent_trade_date(
                    DB_TABLE_NAME,
                    "COALESCE(final_expiry, expiry_date)",
                    option_type_filter=option_type,
                    require_liquidity=True,
                    allow_any_expiry_fallback=True,
                )
                if main_side_liq_date is None:
                    main_side_liq_date = main_pairing_date
                ce_cnt, pe_cnt, paired_cnt = _load_pairing_stats(
                    DB_TABLE_NAME,
                    "COALESCE(final_expiry, expiry_date)",
                    main_pairing_date,
                )
                intraday_ce_cnt = 0
                intraday_pe_cnt = 0
                intraday_paired_cnt = 0
                main_side_total_volume, main_side_total_oi = _load_side_liquidity(
                    DB_TABLE_NAME,
                    "COALESCE(final_expiry, expiry_date)",
                    main_side_liq_date,
                )
                intraday_side_total_volume = 0.0
                intraday_side_total_oi = 0.0
                if self._table_exists(INTRADAY_TABLE_NAME):
                    intraday_pairing_date = _resolve_recent_trade_date(
                        INTRADAY_TABLE_NAME,
                        "expiry_date",
                        intraday_15m_source_predicate_sql,
                        allow_any_expiry_fallback=True,
                    )
                    intraday_side_liq_date = _resolve_recent_trade_date(
                        INTRADAY_TABLE_NAME,
                        "expiry_date",
                        intraday_15m_source_predicate_sql,
                        option_type_filter=option_type,
                        require_liquidity=True,
                        allow_any_expiry_fallback=True,
                    )
                    if intraday_side_liq_date is None:
                        intraday_side_liq_date = intraday_pairing_date
                    intraday_ce_cnt, intraday_pe_cnt, intraday_paired_cnt = _load_pairing_stats(
                        INTRADAY_TABLE_NAME,
                        "expiry_date",
                        intraday_pairing_date,
                        intraday_15m_source_predicate_sql,
                    )
                    intraday_side_total_volume, intraday_side_total_oi = _load_side_liquidity(
                        INTRADAY_TABLE_NAME,
                        "expiry_date",
                        intraday_side_liq_date,
                        intraday_15m_source_predicate_sql,
                    )
                else:
                    intraday_pairing_date = None
                    intraday_side_liq_date = None
                main_has_data = bool((ce_cnt > 0) or (pe_cnt > 0))
                intraday_has_data = bool((intraday_ce_cnt > 0) or (intraday_pe_cnt > 0))
                main_ratio = _pairing_ratio(ce_cnt, pe_cnt, paired_cnt)
                intraday_ratio = _pairing_ratio(intraday_ce_cnt, intraday_pe_cnt, intraday_paired_cnt)
                side_total_volume = float(main_side_total_volume or 0.0)
                side_total_oi = float(main_side_total_oi or 0.0)
                pairing_ratio_floor = 0.25
                main_pairing_healthy = bool(main_has_data and main_ratio >= pairing_ratio_floor)
                intraday_pairing_weak = bool(intraday_has_data and intraday_ratio < pairing_ratio_floor)
                prefer_main_due_to_weak_intraday = bool(
                    intraday_pairing_weak
                    and main_has_data
                    and (
                        main_pairing_healthy
                        or main_ratio > intraday_ratio
                        or max(ce_cnt, pe_cnt, 0) >= max(intraday_ce_cnt, intraday_pe_cnt, 0)
                    )
                )

                if intraday_has_data and (not prefer_main_due_to_weak_intraday) and (
                    (not main_has_data)
                    or (intraday_ratio > main_ratio)
                    or (
                        intraday_ratio == main_ratio == 0.0
                        and max(intraday_ce_cnt, intraday_pe_cnt, 0) > max(ce_cnt, pe_cnt, 0)
                    )
                ):
                    ce_cnt, pe_cnt, paired_cnt = intraday_ce_cnt, intraday_pe_cnt, intraday_paired_cnt
                    ce_pe_pairing_source = INTRADAY_PAIRING_SOURCE_LABEL
                    side_total_volume = float(intraday_side_total_volume or 0.0)
                    side_total_oi = float(intraday_side_total_oi or 0.0)
                if side_total_volume <= 0.0 and side_total_oi <= 0.0:
                    if (intraday_side_total_volume > 0.0) or (intraday_side_total_oi > 0.0):
                        side_total_volume = float(intraday_side_total_volume or 0.0)
                        side_total_oi = float(intraday_side_total_oi or 0.0)
                        if intraday_has_data:
                            ce_cnt, pe_cnt, paired_cnt = intraday_ce_cnt, intraday_pe_cnt, intraday_paired_cnt
                            ce_pe_pairing_source = INTRADAY_PAIRING_SOURCE_LABEL
                    elif (main_side_total_volume > 0.0) or (main_side_total_oi > 0.0):
                        side_total_volume = float(main_side_total_volume or 0.0)
                        side_total_oi = float(main_side_total_oi or 0.0)
                if (
                    ce_pe_pairing_source == INTRADAY_PAIRING_SOURCE_LABEL
                    and intraday_pairing_date is not None
                    and latest_trade_date is not None
                    and intraday_pairing_date != latest_trade_date
                ):
                    ce_pe_pairing_source = INTRADAY_PAIRING_SOURCE_FALLBACK_LABEL
                if (
                    ce_pe_pairing_source == "options_data"
                    and main_pairing_date is not None
                    and latest_trade_date is not None
                    and main_pairing_date != latest_trade_date
                ):
                    ce_pe_pairing_source = "options_data_fallback_date"
                ce_strike_count = int(ce_cnt)
                pe_strike_count = int(pe_cnt)
                paired_strike_count = int(paired_cnt)
                ce_pe_pairing_ratio = _pairing_ratio(ce_strike_count, pe_strike_count, paired_strike_count)

                atm_strike = round(underlying_price / step) * step if step > 0 else underlying_price
                adjusted_strike = atm_strike + (selected_bucket * step)
                requested_strike = float(adjusted_strike)

                # Contract snapshot nearest to selected strike for latest trade date + resolved expiry.
                # Prefer intraday/live lanes first to avoid stale previous-day marks.
                contract_row = None
                contract_src_tag = ""
                contract_reanchored = False
                contract_lookup_trade_date = None
                contract_row_ts = None
                contract_row_quote_src = ""
                if intraday_contract_trade_date is not None:
                    contract_lookup_trade_date = intraday_contract_trade_date
                elif latest_trade_date is not None:
                    contract_lookup_trade_date = latest_trade_date
                if has_intraday_table:
                    same_day_seed_scope = bool(
                        guard_seed_table_exists
                        and _to_date_or_none(contract_lookup_trade_date) == today_date
                    )
                    if contract_lookup_trade_date is not None and resolved_expiry is not None:
                        if same_day_seed_scope:
                            same_day_intraday_contract_rows = int(
                                (
                                    conn.execute(
                                        f"""
                                        SELECT COUNT(*)
                                        FROM (
                                            SELECT strike
                                            FROM {INTRADAY_TABLE_NAME}
                                            WHERE symbol = ?
                                              AND option_type = ?
                                              AND CAST(date AS DATE) = ?
                                              AND CAST(expiry_date AS DATE) = ?
                                            UNION ALL
                                            SELECT strike
                                            FROM {LIVE_INTRADAY_GUARD_SEED_TABLE}
                                            WHERE symbol = ?
                                              AND option_type = ?
                                              AND CAST(date AS DATE) = ?
                                              AND CAST(expiry_date AS DATE) = ?
                                              AND CAST(ts AS TIMESTAMP) >= ?
                                        ) contract_scope
                                        """,
                                        [
                                            symbol,
                                            option_type,
                                            contract_lookup_trade_date,
                                            resolved_expiry,
                                            symbol,
                                            option_type,
                                            contract_lookup_trade_date,
                                            resolved_expiry,
                                            guard_seed_cutoff_dt,
                                        ],
                                    ).fetchone()[0]
                                )
                                or 0
                            )
                        else:
                            same_day_intraday_contract_rows = int(
                                (
                                    conn.execute(
                                        f"""
                                        SELECT COUNT(*)
                                        FROM {INTRADAY_TABLE_NAME}
                                        WHERE symbol = ?
                                          AND option_type = ?
                                          AND CAST(date AS DATE) = ?
                                          AND CAST(expiry_date AS DATE) = ?
                                        """,
                                        [symbol, option_type, contract_lookup_trade_date, resolved_expiry],
                                    ).fetchone()[0]
                                )
                                or 0
                            )
                    if contract_lookup_trade_date is not None:
                        if same_day_seed_scope:
                            contract_row = conn.execute(
                                f"""
                                SELECT
                                    strike,
                                    close,
                                    vol,
                                    oi,
                                    underlying_price,
                                    source,
                                    ts,
                                    quote_source
                                FROM (
                                    SELECT
                                        CAST(strike AS DOUBLE) AS strike,
                                        CAST(close AS DOUBLE) AS close,
                                        CAST(vol AS DOUBLE) AS vol,
                                        CAST(oi AS DOUBLE) AS oi,
                                        CAST(underlying_price AS DOUBLE) AS underlying_price,
                                        COALESCE(CAST(source AS VARCHAR), '') AS source,
                                        CAST(ts AS TIMESTAMP) AS ts,
                                        '' AS quote_source
                                    FROM {INTRADAY_TABLE_NAME}
                                    WHERE symbol = ?
                                      AND option_type = ?
                                      AND CAST(date AS DATE) = ?
                                      AND CAST(expiry_date AS DATE) = ?
                                    UNION ALL
                                    SELECT
                                        CAST(strike AS DOUBLE) AS strike,
                                        CAST(close AS DOUBLE) AS close,
                                        CAST(vol AS DOUBLE) AS vol,
                                        CAST(oi AS DOUBLE) AS oi,
                                        CAST(underlying_price AS DOUBLE) AS underlying_price,
                                        COALESCE(CAST(source AS VARCHAR), '') AS source,
                                        CAST(ts AS TIMESTAMP) AS ts,
                                        COALESCE(CAST(quote_source AS VARCHAR), '') AS quote_source
                                    FROM {LIVE_INTRADAY_GUARD_SEED_TABLE}
                                    WHERE symbol = ?
                                      AND option_type = ?
                                      AND CAST(date AS DATE) = ?
                                      AND CAST(expiry_date AS DATE) = ?
                                      AND CAST(ts AS TIMESTAMP) >= ?
                                ) contract_scope
                                ORDER BY
                                    ABS(strike - ?) ASC,
                                    CASE UPPER(TRIM(COALESCE(source, '')))
                                        WHEN 'LIVE_GATEWAY' THEN 0
                                        WHEN 'LIVE_GUARD_SEED' THEN 1
                                        WHEN 'UPSTOX_WS_LIVE' THEN 2
                                        WHEN 'DHAN_WS_LIVE' THEN 3
                                        WHEN 'DHAN_LIVE' THEN 4
                                        WHEN 'UPSTOX_API_15M' THEN 5
                                        ELSE 6
                                    END ASC,
                                    CAST(ts AS TIMESTAMP) DESC
                                LIMIT 1
                                """,
                                [
                                    symbol,
                                    option_type,
                                    contract_lookup_trade_date,
                                    resolved_expiry,
                                    symbol,
                                    option_type,
                                    contract_lookup_trade_date,
                                    resolved_expiry,
                                    guard_seed_cutoff_dt,
                                    adjusted_strike,
                                ],
                            ).fetchone()
                        else:
                            contract_row = conn.execute(
                                f"""
                                SELECT strike, close, vol, oi, underlying_price, source, ts, '' AS quote_source
                                FROM {INTRADAY_TABLE_NAME}
                                WHERE symbol = ?
                                  AND option_type = ?
                                  AND date = ?
                                  AND expiry_date = ?
                                ORDER BY
                                    ABS(strike - ?) ASC,
                                    CASE UPPER(TRIM(COALESCE(CAST(source AS VARCHAR), '')))
                                        WHEN 'LIVE_GATEWAY' THEN 0
                                        WHEN 'UPSTOX_WS_LIVE' THEN 1
                                        WHEN 'UPSTOX_API_15M' THEN 2
                                        ELSE 3
                                    END ASC,
                                    CAST(ts AS TIMESTAMP) DESC
                                LIMIT 1
                                """,
                                [symbol, option_type, contract_lookup_trade_date, resolved_expiry, adjusted_strike],
                            ).fetchone()
                if contract_row is None and has_main_table:
                    main_ref_date = latest_trade_date_main if latest_trade_date_main is not None else latest_trade_date
                    if main_ref_date is not None:
                        contract_row = conn.execute(
                            f"""
                            SELECT strike, close, vol, oi, underlying_price, NULL AS source, NULL AS ts, '' AS quote_source
                            FROM {DB_TABLE_NAME}
                            WHERE symbol = ?
                              AND option_type = ?
                              AND date = ?
                              AND COALESCE(final_expiry, expiry_date) = ?
                            ORDER BY ABS(strike - ?) ASC
                            LIMIT 1
                            """,
                            [symbol, option_type, main_ref_date, resolved_expiry, adjusted_strike],
                        ).fetchone()
                        contract_trade_date_used = str(main_ref_date or "")

                if contract_row is not None:
                    (
                        strike_used,
                        px_used,
                        vol_used,
                        oi_used,
                        u_used,
                        contract_src_used,
                        contract_row_ts,
                        contract_row_quote_src,
                    ) = contract_row
                    resolved_strike = float(strike_used or adjusted_strike)
                    contract_reanchored = bool(abs(resolved_strike - float(requested_strike or 0.0)) > 1e-6)
                    adjusted_strike = resolved_strike
                    if step > 0:
                        resolved_strike_steps = float(abs(adjusted_strike - float(requested_strike or 0.0)) / step)
                    current_price = float(px_used or current_price or 0.0)
                    underlying_price = float(u_used or underlying_price or 0.0)
                    contract_vol = float(vol_used or 0.0)
                    contract_oi = float(oi_used or 0.0)
                    contract_src_tag = str(contract_row_quote_src or contract_src_used or "").strip().upper()
                    if isinstance(contract_row_ts, datetime):
                        contract_updated_at = contract_row_ts.isoformat()
                        underlying_updated_at = contract_updated_at
                    if contract_lookup_trade_date is not None and contract_src_tag:
                        contract_trade_date_used = str(contract_lookup_trade_date or "")
                        trade_date_used = _to_date_or_none(contract_lookup_trade_date)
                        latest_trade_date_only = _to_date_or_none(latest_trade_date)
                        if trade_date_used is not None and (
                            latest_trade_date_only is None or trade_date_used >= latest_trade_date_only
                        ):
                            latest_trade_date = trade_date_used
                    if (contract_vol <= 0.0 and contract_oi <= 0.0) and has_intraday_table:
                        liq_params: list[Any] = [symbol, option_type, resolved_expiry]
                        liq_date_sql = ""
                        if contract_lookup_trade_date is not None:
                            liq_date_sql = "AND CAST(date AS DATE) <= ?"
                            liq_params.append(contract_lookup_trade_date)
                        liq_params.append(adjusted_strike)
                        contract_liq_row = conn.execute(
                            f"""
                            SELECT vol, oi
                            FROM {INTRADAY_TABLE_NAME}
                            WHERE symbol = ?
                              AND option_type = ?
                              AND expiry_date = ?
                              {liq_date_sql}
                              AND {_intraday_15m_compatible_source_sql('source')}
                              AND (COALESCE(CAST(vol AS DOUBLE), 0.0) > 0 OR COALESCE(CAST(oi AS DOUBLE), 0.0) > 0)
                            ORDER BY CAST(date AS DATE) DESC, ABS(strike - ?) ASC, CAST(ts AS TIMESTAMP) DESC
                            LIMIT 1
                            """,
                            liq_params,
                        ).fetchone()
                        if contract_liq_row:
                            contract_vol = float(contract_liq_row[0] or 0.0)
                            contract_oi = float(contract_liq_row[1] or 0.0)
                            if contract_src_tag in {"", "LIVE_GATEWAY", "UPSTOX_WS_LIVE"}:
                                contract_src_tag = "INTRADAY_15M_LIQ_FALLBACK"
                else:
                    current_price = float(current_price or 0.0)
                    contract_vol = 0.0
                    contract_oi = 0.0

                if has_intraday_table:
                    live_overlay = self._latest_intraday_contract_overlay(
                        conn,
                        symbol=symbol,
                        option_type=option_type,
                        resolved_expiry=resolved_expiry,
                        adjusted_strike=adjusted_strike,
                    )
                    if live_overlay:
                        overlay_price = live_overlay.get("current_price")
                        if overlay_price is not None and float(overlay_price) > 0.0:
                            current_price = float(overlay_price)
                        overlay_underlying = live_overlay.get("underlying_price")
                        if overlay_underlying is not None and float(overlay_underlying) > 0.0:
                            underlying_price = float(overlay_underlying)
                        overlay_vol = live_overlay.get("contract_volume")
                        if overlay_vol is not None and (float(overlay_vol) > 0.0 or float(contract_vol or 0.0) <= 0.0):
                            contract_vol = float(overlay_vol)
                        overlay_oi = live_overlay.get("contract_oi")
                        if overlay_oi is not None and (float(overlay_oi) > 0.0 or float(contract_oi or 0.0) <= 0.0):
                            contract_oi = float(overlay_oi)
                        contract_updated_at = str(live_overlay.get("contract_updated_at", "") or "")
                        underlying_updated_at = str(
                            live_overlay.get("underlying_updated_at", contract_updated_at) or contract_updated_at or ""
                        )
                        contract_quote_source_used = str(
                            live_overlay.get("contract_quote_source_used", "") or ""
                        ).strip()
                        contract_quote_match_type = str(
                            live_overlay.get("contract_quote_match_type", "") or ""
                        ).strip()
                if not contract_quote_source_used and contract_src_tag:
                    contract_quote_source_used = str(contract_src_tag or "").strip()
                if contract_reanchored and contract_quote_source_used:
                    contract_quote_match_type = "nearest_intraday_reanchor"
                if not contract_trade_date_used and contract_updated_at:
                    contract_trade_date_used = str(contract_updated_at).split("T", 1)[0].strip()

                # Historical percentile ranks (volume/OI) for the chosen symbol + option_type.
                if latest_trade_date is None:
                    latest_trade_date = datetime.now().date()
                rank_lb = int(AUTO_ENTRY_OPTIMIZATION.get("rank_lookback_days", 180))
                hist_start = latest_trade_date - timedelta(days=max(30, rank_lb))
                hist_vals = conn.execute(
                    f"""
                    SELECT vol, oi
                    FROM {DB_TABLE_NAME}
                    WHERE symbol = ?
                      AND option_type = ?
                      AND date >= ?
                      AND vol > 0
                      AND oi > 0
                    """,
                    [symbol, option_type, hist_start],
                ).fetchall()
                if hist_vals:
                    vol_arr = np.array([float(v[0]) for v in hist_vals], dtype=np.float64)
                    oi_arr = np.array([float(v[1]) for v in hist_vals], dtype=np.float64)
                    vol_rank = float(np.mean(vol_arr <= contract_vol)) if contract_vol > 0 else 0.0
                    oi_rank = float(np.mean(oi_arr <= contract_oi)) if contract_oi > 0 else 0.0
                else:
                    if self._table_exists(INTRADAY_TABLE_NAME):
                        hist_vals_i = conn.execute(
                            f"""
                            SELECT vol, oi
                            FROM {INTRADAY_TABLE_NAME}
                            WHERE symbol = ?
                              AND option_type = ?
                              AND date >= ?
                              AND vol > 0
                              AND oi > 0
                            """,
                            [symbol, option_type, hist_start],
                        ).fetchall()
                        if hist_vals_i:
                            vol_arr = np.array([float(v[0]) for v in hist_vals_i], dtype=np.float64)
                            oi_arr = np.array([float(v[1]) for v in hist_vals_i], dtype=np.float64)
                            vol_rank = float(np.mean(vol_arr <= contract_vol)) if contract_vol > 0 else 0.0
                            oi_rank = float(np.mean(oi_arr <= contract_oi)) if contract_oi > 0 else 0.0
                        else:
                            vol_rank = 0.0
                            oi_rank = 0.0
                    else:
                        vol_rank = 0.0
                        oi_rank = 0.0
        except Exception as e:
            logger.warning(f"Market snapshot fallback for {symbol} {option_type}: {e}")
            fb = self._fetch_recent_data(symbol, max(int(lookback_days or self.lookback_days), 90))
            if not fb.is_empty():
                if "final_expiry" in fb.columns:
                    exp_expr = pl.coalesce([pl.col("final_expiry"), pl.col("expiry_date")])
                else:
                    exp_expr = pl.col("expiry_date")
                fb = fb.with_columns(
                    exp_expr.cast(pl.Date, strict=False).alias("_resolved_exp")
                )
                fb_side = fb
                if "option_type" in fb.columns:
                    fb_side = fb.filter(
                        pl.col("option_type").cast(pl.Utf8, strict=False).str.to_uppercase() == option_type
                    )
                if not fb_side.is_empty():
                    latest_trade_date = fb_side.select(pl.col("date").max()).item()
                    day_df = fb_side.filter(pl.col("date") == latest_trade_date)
                    if not day_df.is_empty():
                        day_df = day_df.with_columns(
                            (pl.col("strike") - pl.col("underlying_price")).abs().alias("_atm_dist")
                        ).sort(["_resolved_exp", "_atm_dist"], descending=[True, False])
                        row = day_df.row(0, named=True)
                        latest_expiry = row.get("_resolved_exp") or row.get("expiry_date")
                        resolved_expiry = target_expiry or latest_expiry
                        underlying_price = float(row.get("underlying_price") or 0.0)
                        current_price = float(row.get("close") or 0.0)
                        contract_vol = float(row.get("vol") or 0.0)
                        contract_oi = float(row.get("oi") or 0.0)
                        if {"option_type", "vol", "oi"}.issubset(set(day_df.columns)):
                            liq_df = day_df.filter(pl.col("_resolved_exp") == resolved_expiry)
                            if not liq_df.is_empty():
                                side_total_volume = float(liq_df["vol"].fill_null(0).sum())
                                side_total_oi = float(liq_df["oi"].fill_null(0).sum())
                        atm_strike = round(underlying_price / step) * step if step > 0 else underlying_price
                        adjusted_strike = atm_strike + (selected_bucket * step)

                        if {"strike", "option_type"}.issubset(set(fb.columns)):
                            pair_df = fb.filter(
                                (pl.col("date") == latest_trade_date)
                                & (pl.col("_resolved_exp") == resolved_expiry)
                            )
                            if "source" in pair_df.columns:
                                source_expr = (
                                    pl.col("source")
                                    .cast(pl.Utf8, strict=False)
                                    .fill_null("")
                                    .str.strip_chars()
                                    .str.to_uppercase()
                                )
                                pair_df = pair_df.filter(
                                    (source_expr == "LIVE_GATEWAY")
                                    | source_expr.str.contains("15M", literal=True)
                                )
                            if not pair_df.is_empty():
                                side_map: Dict[float, set[str]] = {}
                                for prow in pair_df.select(["strike", "option_type"]).iter_rows(named=True):
                                    strike_v = prow.get("strike")
                                    side_v = str(prow.get("option_type") or "").strip().upper()
                                    if strike_v is None or side_v not in {"CE", "PE"}:
                                        continue
                                    try:
                                        strike_f = float(strike_v)
                                    except Exception:
                                        continue
                                    if strike_f <= 0:
                                        continue
                                    side_map.setdefault(strike_f, set()).add(side_v)
                                if side_map:
                                    ce_strike_count = int(sum(1 for sides in side_map.values() if "CE" in sides))
                                    pe_strike_count = int(sum(1 for sides in side_map.values() if "PE" in sides))
                                    paired_strike_count = int(
                                        sum(1 for sides in side_map.values() if "CE" in sides and "PE" in sides)
                                    )
                                    pairing_denom = max(ce_strike_count, pe_strike_count, 1)
                                    ce_pe_pairing_ratio = float(paired_strike_count) / float(pairing_denom)
                    hist_df = fb_side.filter((pl.col("vol") > 0) & (pl.col("oi") > 0))
                    if not hist_df.is_empty():
                        vol_arr = hist_df["vol"].to_numpy()
                        oi_arr = hist_df["oi"].to_numpy()
                        vol_rank = float(np.mean(vol_arr <= contract_vol)) if contract_vol > 0 else 0.0
                        oi_rank = float(np.mean(oi_arr <= contract_oi)) if contract_oi > 0 else 0.0

        gain = float(selected_pred["gain"])
        stop = float(selected_pred["stop"])
        direction = float(selected_pred["direction"])
        spike = float(selected_pred["spike"])
        spike_score = float(selected_pred["spike_score"])
        rr_ratio = float(selected_pred["rr_ratio"])
        selected_segment_key = str(selected_pred.get("segment_key", "")).upper()
        disable_spike_gate = selected_segment_key == "EOD_INDEX"
        actual_days = int(selected_pred.get("days_used", 0))
        th = dict(selection_thresholds)
        resolved_expiry_date: Optional[date_type] = None
        if isinstance(resolved_expiry, datetime):
            resolved_expiry_date = resolved_expiry.date()
        elif isinstance(resolved_expiry, date_type):
            resolved_expiry_date = resolved_expiry
        elif resolved_expiry is not None:
            try:
                resolved_expiry_date = datetime.fromisoformat(str(resolved_expiry)).date()
            except Exception:
                resolved_expiry_date = None

        dte_minutes = 0
        if resolved_expiry_date is not None:
            expiry_close_dt = datetime.combine(resolved_expiry_date, datetime.min.time()) + timedelta(hours=15, minutes=30)
            dte_minutes = max(0, int((expiry_close_dt - datetime.now()).total_seconds() // 60))
        dte_days = int(dte_minutes // (24 * 60))
        moneyness_dist = abs(adjusted_strike - underlying_price) / (underlying_price + 1e-9)
        use_optimized_settings = bool(kwargs.get("use_optimized_settings", True))
        auto_cfg = self._resolve_auto_entry_config(
            symbol,
            use_optimized_settings=use_optimized_settings,
            overrides={
                "enabled": bool(kwargs.get("auto_entry_enabled"))
                if "auto_entry_enabled" in kwargs and kwargs.get("auto_entry_enabled") is not None
                else None,
            },
        )
        for k in (
            "dte_min",
            "dte_max",
            "max_moneyness_dist",
            "entry_price_min",
            "entry_price_max",
            "min_vol_rank",
            "min_oi_rank",
            "exclude_day_after_expiry",
        ):
            if k in kwargs and kwargs.get(k) is not None:
                auto_cfg[k] = kwargs.get(k)
        is_day_after_expiry = False
        if latest_trade_date:
            prev_day = latest_trade_date - timedelta(days=1)
            # Calendar-based expiry+1 detector at symbol level.
            try:
                with open_read_connection(DB_PATH, logger=logger, context=f"predictor.day_after_expiry:{symbol}") as conn2:
                    is_day_after_expiry = bool(conn2.execute(
                        f"""
                        SELECT COUNT(*)
                        FROM (
                            SELECT DISTINCT COALESCE(final_expiry, expiry_date) AS exp
                            FROM {DB_TABLE_NAME}
                            WHERE symbol = ?
                        ) t
                        WHERE exp = ?
                        """,
                        [symbol, prev_day],
                    ).fetchone()[0] > 0)
            except Exception:
                is_day_after_expiry = False

        is_trade_allowed = (
            direction >= th["direction"]
            and (disable_spike_gate or spike >= th["spike"])
            and (disable_spike_gate or spike_score >= th["score"])
            and gain >= th["min_gain"]
            and rr_ratio >= th["rr_ratio"]
            and abs(stop) <= th["max_stop_pct"]
        )
        auto_gate_reasons = []
        auto_quality_pass = True
        auto_min_sl_pct = float(auto_cfg.get("auto_min_sl_pct", 0.0) or 0.0)
        auto_trail_trigger_pct = float(auto_cfg.get("auto_trail_trigger_pct", 0.0) or 0.0)
        auto_trail_buffer_pct = float(auto_cfg.get("auto_trail_buffer_pct", 0.0) or 0.0)
        if auto_cfg.get("enabled", False):
            if dte_days < int(auto_cfg.get("dte_min", 0)) or dte_days > int(auto_cfg.get("dte_max", 999)):
                auto_quality_pass = False
                auto_gate_reasons.append("dte_outside_optimal_window")
            if moneyness_dist > float(auto_cfg.get("max_moneyness_dist", 1.0)):
                auto_quality_pass = False
                auto_gate_reasons.append("moneyness_too_far")
            if current_price < float(auto_cfg.get("entry_price_min", 0.0)) or current_price > float(auto_cfg.get("entry_price_max", 1e9)):
                auto_quality_pass = False
                auto_gate_reasons.append("entry_price_outside_optimal_zone")
            if vol_rank < float(auto_cfg.get("min_vol_rank", 0.0)):
                auto_quality_pass = False
                auto_gate_reasons.append("volume_rank_low")
            if oi_rank < float(auto_cfg.get("min_oi_rank", 0.0)):
                auto_quality_pass = False
                auto_gate_reasons.append("oi_rank_low")
            if auto_cfg.get("exclude_day_after_expiry", False) and is_day_after_expiry:
                auto_quality_pass = False
                auto_gate_reasons.append("day_after_expiry_excluded")
        atm_profile = str(kwargs.get("atm_corr_profile", "off") or "off").strip().lower()
        profiles = (ATM_CORRELATION_GATE_CONFIG or {}).get("profiles", {})
        if atm_profile not in profiles:
            atm_profile = "off"
        gate_cfg = profiles.get(atm_profile, profiles.get("off", {"enabled": False}))
        corr_window_days = int((ATM_CORRELATION_GATE_CONFIG or {}).get("window_days", 45))
        corr_snapshot = self._compute_atm_cepe_corr_snapshot(
            symbol=symbol,
            resolved_expiry=resolved_expiry,
            latest_trade_date=latest_trade_date,
            strike_step=step,
            window_days=corr_window_days,
        )
        atm_corr_gate_pass = True
        atm_corr_gate_reasons = []
        if bool(gate_cfg.get("enabled", False)):
            min_obs = int((ATM_CORRELATION_GATE_CONFIG or {}).get("min_obs", 8))
            if int(corr_snapshot["observations"]) < min_obs:
                atm_corr_gate_pass = False
                atm_corr_gate_reasons.append("atm_corr_insufficient_observations")
            if abs(float(corr_snapshot["price_corr"])) < float(gate_cfg.get("min_abs_price_corr", 0.0)):
                atm_corr_gate_pass = False
                atm_corr_gate_reasons.append("atm_price_corr_too_weak")
            if abs(float(corr_snapshot["obv_corr"])) < float(gate_cfg.get("min_abs_obv_corr", 0.0)):
                atm_corr_gate_pass = False
                atm_corr_gate_reasons.append("atm_obv_corr_too_weak")
            if abs(float(corr_snapshot["ema_corr"])) < float(gate_cfg.get("min_abs_ema_corr", 0.0)):
                atm_corr_gate_pass = False
                atm_corr_gate_reasons.append("atm_ema_corr_too_weak")
            if bool(gate_cfg.get("require_inverse_price_corr", False)):
                max_inverse = float(gate_cfg.get("max_price_corr_when_inverse", -0.05))
                if float(corr_snapshot["price_corr"]) > max_inverse:
                    atm_corr_gate_pass = False
                    atm_corr_gate_reasons.append("atm_price_corr_not_inverse")

        is_trade_allowed = bool(is_trade_allowed and auto_quality_pass and atm_corr_gate_pass)
        # Enforce data-derived minimum stop floor if available.
        effective_stop = stop
        if auto_min_sl_pct > 0:
            effective_stop = -max(abs(stop), auto_min_sl_pct)

        if spike_score >= 0.85:
            risk_mode = "LOW_RISK"
        elif spike_score >= 0.70:
            risk_mode = "MEDIUM_RISK"
        else:
            risk_mode = "HIGH_RISK"

        if selected_bucket == 0:
            moneyness_label = "ATM"
        elif option_type == "CE":
            moneyness_label = "OTM" if selected_bucket > 0 else "ITM"
        else:
            moneyness_label = "ITM" if selected_bucket > 0 else "OTM"

        capital = float(RISK_MANAGEMENT.get("capital", 100000.0))
        max_position_pct = float(RISK_MANAGEMENT.get("max_position_pct", 10.0))
        confidence_scale = min(max(spike_score, 0.25), 1.0)
        position_value = capital * (max_position_pct / 100.0) * confidence_scale
        per_lot_cost = max(current_price * lot_size, 1.0)
        recommended_lots = max(1, int(position_value // per_lot_cost))

        self._log_prediction_calibration({
            "symbol": symbol,
            "option_type": option_type,
            "blast_probability": spike_score,
            "direction_probability": float(direction),
            "spike_probability": float(spike),
            "is_trade_allowed": is_trade_allowed,
            "auto_gate_reasons": auto_gate_reasons,
            "target_gain_%": gain,
            "stoploss_%": effective_stop,
            "rr_ratio": rr_ratio,
            "adjusted_strike": float(adjusted_strike),
            "selected_expiry": str(target_expiry or resolved_expiry),
            "underlying_price": underlying_price,
            "current_price": current_price,
            "core_prediction": core,
        })
        return {
                "symbol": symbol,
                "option_type": option_type,
                "data_source_used": str((core.get("meta") or {}).get("data_source", "UNKNOWN")),
                "selected_expiry": str(target_expiry or resolved_expiry),
                "latest_trade_date": str(latest_trade_date),
                "contract_trade_date_used": str(contract_trade_date_used or ""),
                "trade_date_fallback_reason": str(trade_date_fallback_reason or ""),
                "underlying_price": underlying_price,
                "current_price": current_price,
                "contract_updated_at": str(contract_updated_at or ""),
                "underlying_updated_at": str(underlying_updated_at or ""),
                "atm_strike": float(atm_strike),
                "requested_strike": float(requested_strike),
                "adjusted_strike": float(adjusted_strike),
                "resolved_strike_steps": float(resolved_strike_steps),
                "moneyness_bucket": int(selected_bucket),
                "moneyness_label": moneyness_label,
                "was_strike_adjusted": was_strike_adjusted,
                "was_padded": bool(selected_pred.get("was_padded", False)),
                "actual_days": actual_days,
            "blast_probability": spike_score,
            "direction_probability": float(direction),
            "spike_probability": float(spike),
            "target_gain_%": gain,
            "stoploss_%": effective_stop,
            "model_stoploss_%": stop,
            "auto_min_sl_pct": auto_min_sl_pct,
            "auto_trail_trigger_pct": auto_trail_trigger_pct,
            "auto_trail_buffer_pct": auto_trail_buffer_pct,
            "rr_ratio": rr_ratio,
            "thresholds_used": th,
            "threshold_pass_breakdown": {
                "direction": bool(direction >= th["direction"]),
                "spike": bool(disable_spike_gate or spike >= th["spike"]),
                "score": bool(disable_spike_gate or spike_score >= th["score"]),
                "min_gain": bool(gain >= th["min_gain"]),
                "rr_ratio": bool(rr_ratio >= th["rr_ratio"]),
                "max_stop_pct": bool(abs(stop) <= th["max_stop_pct"]),
            },
            "risk_mode": risk_mode,
            "is_trade_allowed": is_trade_allowed,
            "auto_quality_pass": auto_quality_pass,
            "auto_gate_reasons": auto_gate_reasons,
            "use_optimized_settings": bool(use_optimized_settings),
            "atm_corr_profile": atm_profile,
            "atm_corr_gate_pass": bool(atm_corr_gate_pass),
            "atm_corr_gate_reasons": atm_corr_gate_reasons,
            "atm_ce_pe_price_corr": float(corr_snapshot["price_corr"]),
            "atm_ce_pe_obv_corr": float(corr_snapshot["obv_corr"]),
            "atm_ce_pe_ema_corr": float(corr_snapshot["ema_corr"]),
            "atm_corr_observations": int(corr_snapshot["observations"]),
            "ce_pe_pairing_ratio": float(max(0.0, min(1.0, ce_pe_pairing_ratio))),
            "ce_pe_pairing_source": str(ce_pe_pairing_source or "options_data"),
                "ce_strike_count": int(max(0, ce_strike_count)),
                "pe_strike_count": int(max(0, pe_strike_count)),
                "paired_strike_count": int(max(0, paired_strike_count)),
                "intraday_distinct_strikes_used": int(max(0, intraday_distinct_strikes_used)),
                "same_day_intraday_contract_rows": int(max(0, same_day_intraday_contract_rows)),
                "dte_days": int(dte_days),
                "dte_minutes": int(dte_minutes),
                "moneyness_dist": float(moneyness_dist),
                "volume_rank": float(vol_rank),
                "oi_rank": float(oi_rank),
            "contract_volume": float(max(0.0, contract_vol)),
            "contract_oi": float(max(0.0, contract_oi)),
            "contract_quote_source_used": str(contract_quote_source_used or ""),
            "contract_quote_match_type": str(contract_quote_match_type or ""),
            "side_total_volume": float(max(0.0, side_total_volume)),
            "side_total_oi": float(max(0.0, side_total_oi)),
            "is_day_after_expiry": bool(is_day_after_expiry),
            "auto_entry_segment_profile": str(auto_cfg.get("segment_type", "") or ""),
            "auto_optimized_settings": auto_cfg,
            "lot_size": lot_size,
            "recommended_lots": recommended_lots,
            "position_value": position_value,
            "vol_scaling_enabled": bool(selected_pred.get("vol_scaling_enabled", False)),
            "volatility_ratio_applied": float(selected_pred.get("volatility_ratio_applied", 1.0) or 1.0),
            "model_context": dict(selected_pred.get("model_context") or {}),
            "core_prediction": core,
        }
    
    def get_best_entry(
        self,
        predictions: Dict[str, Dict[int, Optional[Dict[str, float]]]]
    ) -> Optional[Dict[str, Any]]:
        """
        Find best entry opportunity from predictions.
        
        Args:
            predictions: Dictionary of predictions by option type and integer bucket
            
        Returns:
            Best entry dictionary or None
        """
        try:
            valid_entries = []
            th = self._effective_thresholds()
            
            for opt_type, buckets in predictions.items():
                for bucket, pred in buckets.items():
                    if pred is None:
                        continue
                    
                    # Apply entry filters
                    if pred["direction"] < th["direction"]:
                        continue
                    
                    if pred["spike"] < th["spike"]:
                        continue
                    
                    if pred["spike_score"] < th["score"]:
                        continue
                    
                    if pred["gain"] < th["min_gain"]:
                        continue
                    
                    if pred["rr_ratio"] < th["rr_ratio"]:
                        continue
                    
                    if abs(pred["stop"]) > th["max_stop_pct"]:
                        continue
                    
                    # Calculate composite score
                    score = (
                        pred["spike_score"] * 0.4 +
                        pred["rr_ratio"] * 0.3 +
                        (pred["gain"] / 10.0) * 0.3
                    )
                    
                    valid_entries.append({
                        "option_type": opt_type,
                        "bucket": bucket,
                        "score": score,
                        **pred
                    })
            
            if not valid_entries:
                return None
            
            valid_entries.sort(key=lambda x: x["score"], reverse=True)
            
            return valid_entries[0]
            
        except Exception as e:
            logger.error(f"Error finding best entry: {e}", exc_info=True)
            return None
    
    def _empty_result(
        self,
        symbol: str,
        target_expiry: Optional[str],
        reason: str
    ) -> Dict[str, Any]:
        """
        Generate empty result structure.
        
        Args:
            symbol: Underlying symbol
            target_expiry: Target expiry
            reason: Reason for empty result
            
        Returns:
            Empty result dictionary
        """
        return {
            "symbol": symbol,
            "target_expiry": target_expiry,
            "predictions": {
                "CE": {},
                "PE": {},
            },
            "best": None,
            "meta": {
                "error": reason,
                "seq_len": self.seq_len,
                "n_features": self.n_features,
                "flat_dim": self.flat_dim,
            }
        }


class UltraHybridPredictor(PredictionEngine):
    """
    Backward-compatible wrapper for legacy validation scripts.

    Supports:
    - modern path: PredictionEngine APIs (predict_auto / predict with symbol)
    - legacy path: predict(feature_frame, segment="INTRADAY_INDEX_15M")
    """

    def __init__(self):
        super().__init__()
        self.load_models()
        legacy_models: Dict[str, Dict[str, Any]] = {}
        for seg_key, payload in self.ultra_hybrid_segments.items():
            shared = list(payload.get("feature_columns") or [])
            head_cols = payload.get("head_feature_columns") or {}
            legacy_models[str(seg_key)] = {
                "features": list(shared),
                "direction_features": list(head_cols.get("direction") or shared),
                "spike_features": list(head_cols.get("spike") or shared),
                "gain_features": list(head_cols.get("gain") or shared),
                "stop_features": list(head_cols.get("stop") or shared),
                "thresholds": dict(payload.get("thresholds") or {}),
            }
        self.models = legacy_models

    @staticmethod
    def _first_row_dict(frame: Any) -> Dict[str, Any]:
        if isinstance(frame, dict):
            return dict(frame)
        if isinstance(frame, pl.DataFrame):
            if frame.is_empty():
                return {}
            row = frame.row(0, named=True)
            return dict(row) if isinstance(row, dict) else {}
        if hasattr(frame, "iloc"):
            try:
                if len(frame.index) <= 0:
                    return {}
                row = frame.iloc[0]
                if hasattr(row, "to_dict"):
                    return dict(row.to_dict())
            except Exception:
                return {}
        if isinstance(frame, list) and frame and isinstance(frame[0], dict):
            return dict(frame[0])
        return {}

    def _legacy_predict_from_features(self, frame: Any, segment: Optional[str] = None) -> Dict[str, Any]:
        if not self.ultra_hybrid_segments:
            raise ValueError("No ultra-hybrid segments loaded")
        seg_key = str(segment or next(iter(self.ultra_hybrid_segments.keys())))
        payload = self.ultra_hybrid_segments.get(seg_key)
        if not payload:
            raise ValueError(f"Unknown segment: {seg_key}")
        row = self._first_row_dict(frame)
        if not row:
            raise ValueError("Feature frame is empty")

        models = payload.get("models") or {}
        head_cols = payload.get("head_feature_columns") or {}
        shared = list(payload.get("feature_columns") or [])
        thresholds = dict(payload.get("thresholds") or {})

        def _vec(cols: List[str]) -> np.ndarray:
            vals: List[float] = []
            for c in cols:
                try:
                    vals.append(float(row.get(c, 0.0) or 0.0))
                except Exception:
                    vals.append(0.0)
            return np.asarray([vals], dtype=np.float32)

        d_cols = list(head_cols.get("direction") or shared)
        s_cols = list(head_cols.get("spike") or shared)
        g_cols = list(head_cols.get("gain") or shared)
        st_cols = list(head_cols.get("stop") or shared)

        direction = float(models["direction"].predict_proba(_vec(d_cols))[0][1])
        spike = float(models["spike"].predict_proba(_vec(s_cols))[0][1])
        gain = float(models["gain"].predict(_vec(g_cols))[0])
        stop = float(models["stop"].predict(_vec(st_cols))[0])
        score = float(direction * spike)
        rr = abs(gain / stop) if abs(stop) > 1e-9 else 0.0

        th_dir = float(thresholds.get("direction", 0.5))
        th_spk = float(thresholds.get("spike", 0.5))
        th_score = float(thresholds.get("score", max(0.05, min(0.95, th_dir * th_spk))))
        is_allowed = bool(direction >= th_dir and spike >= th_spk and score >= th_score)
        return {
            "segment": seg_key,
            "direction_probability": float(np.clip(direction, 0.0, 1.0)),
            "spike_probability": float(np.clip(spike, 0.0, 1.0)),
            "confidence": float(np.clip(score, 0.0, 1.0)),
            "target_gain_%": float(gain),
            "stoploss_%": float(stop),
            "rr_ratio": float(rr),
            "is_trade_allowed": is_allowed,
        }

    def predict(self, *args, **kwargs):  # type: ignore[override]
        # Modern PredictionEngine usage still works.
        if "symbol" in kwargs or (args and isinstance(args[0], str)):
            return super().predict(*args, **kwargs)
        segment = kwargs.get("segment")
        frame = args[0] if args else kwargs.get("frame")
        return self._legacy_predict_from_features(frame=frame, segment=segment)


def main():
    """Test prediction engine."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    engine = PredictionEngine()
    
    print("Loading models...")
    if not engine.load_models():
        logger.error("Failed to load models")
        return
    
    print("\nRunning prediction...")
    result = engine.predict(
        symbol="NIFTY",
        target_expiry="2026-02-18"
    )
    
    print("\n" + "="*60)
    print("PREDICTION RESULT")
    print("="*60)
    print(f"Symbol: {result['symbol']}")
    print(f"Target Expiry: {result['target_expiry']}")
    
    if "error" in result["meta"]:
        print(f"\nError: {result['meta']['error']}")
    else:
        print(f"\nMeta:")
        print(f"  Lookback Days: {result['meta']['lookback_days']}")
        print(f"  Unique Days: {result['meta']['unique_days']}")
        print(f"  Total Rows: {result['meta']['total_rows']}")
        print(f"  Valid Buckets: {result['meta']['valid_buckets']}")
        
        print(f"\nPredictions:")
        for opt_type, buckets in result["predictions"].items():
            if buckets:
                print(f"\n{opt_type}:")
                for bucket, pred in sorted(buckets.items()):
                    if pred:
                        print(
                            f"  Bucket {bucket:+3d}: "
                            f"gain={pred['gain']:6.2f}%, "
                            f"stop={pred['stop']:6.2f}%, "
                            f"dir={pred['direction']:.3f}, "
                            f"spike={pred['spike']:.3f}, "
                            f"score={pred['spike_score']:.3f}"
                        )
        
        if result["best"]:
            best = result["best"]
            print(f"\nBest Entry:")
            print(f"  Type: {best['option_type']}")
            print(f"  Bucket: {best['bucket']:+3d}")
            print(f"  Score: {best['score']:.3f}")
            print(f"  Gain: {best['gain']:.2f}%")
            print(f"  Stop: {best['stop']:.2f}%")
            print(f"  Direction: {best['direction']:.3f}")
            print(f"  Spike: {best['spike']:.3f}")
            print(f"  RR Ratio: {best['rr_ratio']:.2f}")
        else:
            print("\nNo valid entry found")
    
    print("="*60)


if __name__ == "__main__":
    main()
    _ARTIFACT_CACHE: Dict[str, Any] = {}
    _ARTIFACT_CACHE_LOCK = threading.Lock()
