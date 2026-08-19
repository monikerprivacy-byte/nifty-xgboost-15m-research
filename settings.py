"""
settings.py - SHAKTI Trading Desk v11.0 - PRODUCTION UNIFIED
===========================================================
Complete production-grade configuration with:
- Clean single source of truth
- Strike configuration (FIXED)
- Inference configuration (FIXED)
- Risk management (UNIFIED)
- Expiry-specific handling
- No fragmented configs
"""

import os
from pathlib import Path

# =============================================================================
# PROJECT STRUCTURE
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR     = PROJECT_ROOT / "data"
MODELS_DIR   = PROJECT_ROOT / "models"
LOGS_DIR     = PROJECT_ROOT / "logs"
THEMES_DIR   = PROJECT_ROOT / "themes"

for d in [DATA_DIR, MODELS_DIR, LOGS_DIR, THEMES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# =============================================================================
# DATABASE
# =============================================================================

_DB_PATH_OVERRIDE = str(os.getenv("SHAKTI_DB_PATH_OVERRIDE", "") or "").strip()
DB_PATH       = _DB_PATH_OVERRIDE or str(DATA_DIR / "nifty_options_master.duckdb")
MONITORING_DB_PATH = str(DATA_DIR / "monitoring.duckdb")
DB_TABLE_NAME = "options_data"
INTRADAY_TABLE_NAME = "intraday_options_data"
_PARQUET_MIRROR_DIR_OVERRIDE = str(os.getenv("SHAKTI_PARQUET_MIRROR_DIR_OVERRIDE", "") or "").strip()
PARQUET_MIRROR_DIR = (
    Path(_PARQUET_MIRROR_DIR_OVERRIDE).expanduser()
    if _PARQUET_MIRROR_DIR_OVERRIDE
    else DATA_DIR / "parquet_mirror"
)

UPSTOX_INTRADAY_SYNC_CONFIG = {
    "interval": "15minute",
    "backfill_days": 180,
    "days_per_request": 30,       # Upstox historical 1-15m supports ~1 month per request
    # Balanced fast profile (ban-safe if DNS/429 is stable)
    "max_contracts_per_run": 120,
    "max_future_expiry_days": 120,
    "sleep_sec": 0.10,
    "max_retries": 2,
    "data_provider": "upstox",   # upstox | openchart | auto
    "cycles": 2000,
    "pause_between_cycles": 1.0,
    "mirror_to_options_data": False,
    "bootstrap_mirror_to_options_data_on_start": False,
    "repair_tail_days": 7,        # auto-refetch recent window to heal missing rows
    "checkpoint_every_contracts": 0,  # disabled by default; periodic checkpointing has been unstable under live sync load
    "empty_chunk_retry_passes": 2,  # retries when provider returns empty candles
    "empty_chunk_widen_days": 1,  # widen chunk window (+/- days) for recovery
    "empty_chunk_fallback_to_openchart": False,  # keep Upstox-only unless explicitly enabled
    "stage_cleanup_hours": 8,  # clear stale rows from sync staging table
    "compact_recent_days": 21,  # dedupe/compact recent intraday window
    "max_runtime_sec": 900,  # per-cycle runtime ceiling to avoid long hanging runs
    "sync_lock_wait_sec": 2.0,  # wait window before skipping when another sync process holds lock
    # Live contract freshness filter defaults.
    "live_near_expiry_only": True,
    "live_max_expiries_per_symbol": 1,
    "live_max_strikes_per_side": 6,
    # Adaptive strike breadth:
    # - default keeps base tight (6/side)
    # - expands to 8/9 briefly on fast spot move
    # - auto-shrinks after hold window
    "adaptive_strike_cap_enabled": True,
    "adaptive_strike_cap_move_pct": 1.0,
    "adaptive_strike_cap_move_window_sec": 900.0,  # 15m
    "adaptive_strike_cap_hold_sec": 900.0,  # 15m
    "adaptive_strike_cap_index_high": 9,
    "adaptive_strike_cap_stock_high": 8,
    "apply_live_contract_filter": True,
    "historical_source_tag": "",
    # CE/PE post-sync balance diagnostics:
    # Warn only when imbalance is meaningful and sample size is large enough.
    "side_imbalance_threshold": 0.30,
    "side_imbalance_min_total_rows": 40,
}

# Live runtime defaults kept here so gateway/UI fallback behavior stays aligned.
LIVE_RUNTIME_DEFAULTS = {
    "provider_distribution_mode": "ordered",
    "provider_priority": ["dhan", "upstox", "db"],
    "provider_disable_dhan": False,
    "provider_disable_mstock": True,
    "provider_disable_fyers": True,
    "underlying_sync_sec": 4,
    "contract_sync_sec": 6,
    "underlying_quote_batch_size": 2,
    "contract_quote_batch_size": 1,
    "quote_call_timeout_sec": 2.4,
    "quote_bootstrap_timeout_sec": 6.0,
    "provider_global_rate_limit_cooldown_sec": 25.0,
    "provider_global_transport_cooldown_sec": 35.0,
    "provider_rate_limit_relief_sticky_sec": 180.0,
    "provider_rate_limit_relief_underlying_sync_sec": 8,
    "provider_rate_limit_relief_contract_sync_sec": 10,
    "provider_rate_limit_relief_underlying_hold_max_age_sec": 30.0,
    "provider_rate_limit_relief_contract_hold_max_age_sec": 120.0,
    "underlying_live_hold_max_age_sec": 15.0,
    "contract_live_hold_max_age_sec": 45.0,
    "duckdb_enforce_read_only_for_reads": True,
    "auto_intraday_sync_enabled": False,
    "live_intraday_persist_enabled": False,
}

# DuckDB remains the source of truth.
# Parquet mirror is a read/cache/export layer generated from DuckDB snapshots.
PARQUET_MIRROR_CONFIG = {
    "enabled": True,
    "base_dir": str(PARQUET_MIRROR_DIR),
    "compression": "zstd",  # zstd | snappy | gzip | uncompressed
    "state_file": "_mirror_state.json",
    "intraday": {
        "enabled": True,
        "table_name": INTRADAY_TABLE_NAME,
        "date_column": "date",
        "incremental_days": 14,
        "bootstrap_full_export": True,
    },
    "eod": {
        "enabled": True,
        "table_name": DB_TABLE_NAME,
        "date_column": "date",
        "incremental_days": 45,
        "bootstrap_full_export": True,
    },
}

# =============================================================================
# NSE HOLIDAYS
# =============================================================================

NSE_HOLIDAYS = [
    "2026-01-26","2026-03-03","2026-03-26","2026-03-31",
    "2026-04-03","2026-04-14","2026-05-01","2026-05-28",
    "2026-06-26","2026-09-14","2026-10-02","2026-10-20",
    "2026-11-10","2026-11-24","2026-12-25",
]

CURRENT_YEAR = 2026

# =============================================================================
# EXPIRY RULES
# =============================================================================

WEEKLY_EXPIRY  = {"NIFTY": "TUESDAY"}

MONTHLY_EXPIRY = {
    "NIFTY": "TUESDAY",
    "BANKNIFTY": "TUESDAY",
    "FINNIFTY": "TUESDAY",
    "MIDCPNIFTY": "TUESDAY",
    "NIFTYNXT50": "TUESDAY",
    "STOCKS": "TUESDAY",
}

TUESDAY_EXPIRY_SYMBOLS = [
    "NIFTY","BANKNIFTY","FINNIFTY","MIDCPNIFTY","NIFTYNXT50"
]

# =============================================================================
# SYMBOL UNIVERSE
# =============================================================================

# Primary index universe lock (user-approved): keep the live index set explicit.
INDEX_SYMBOLS = ["NIFTY", "BANKNIFTY", "SENSEX"]

# Nifty 50 symbols (derivatives universe) + index options.
# Note: list can be updated when NSE index constituents change.
NIFTY50_SYMBOLS = [
    "ADANIENT",
    "ADANIPORTS",
    "APOLLOHOSP",
    "ASIANPAINT",
    "AXISBANK",
    "BAJAJ-AUTO",
    "BAJFINANCE",
    "BAJAJFINSV",
    "BEL",
    "BHARTIARTL",
    "CIPLA",
    "COALINDIA",
    "DRREDDY",
    "EICHERMOT",
    "ETERNAL",
    "GRASIM",
    "HCLTECH",
    "HDFCBANK",
    "HDFCLIFE",
    "HINDALCO",
    "HINDUNILVR",
    "ICICIBANK",
    "INDIGO",
    "INFY",
    "ITC",
    "JIOFIN",
    "JSWSTEEL",
    "KOTAKBANK",
    "LT",
    "M&M",
    "MARUTI",
    "MAXHEALTH",
    "NESTLEIND",
    "NTPC",
    "ONGC",
    "POWERGRID",
    "RELIANCE",
    "SBILIFE",
    "SHRIRAMFIN",
    "SBIN",
    "SUNPHARMA",
    "TCS",
    "TATACONSUM",
    "TATAMOTORS",
    "TATASTEEL",
    "TECHM",
    "TITAN",
    "TRENT",
    "ULTRACEMCO",
    "WIPRO",
]

# Buyer-focused primary stock universe lock (user-approved): keep only 8 stocks.
LIQUID_STOCK_SYMBOLS = [
    "RELIANCE",
    "HDFCBANK",
    "BHARTIARTL",
    "ICICIBANK",
    "BAJFINANCE",
    "SBIN",
    "AXISBANK",
    "KOTAKBANK",
]

# ALL_FNO: keep every CE/PE symbol from bhavcopy/DB (recommended).
# CUSTOM_LIST: keep only symbols from CUSTOM_SYMBOL_UNIVERSE.
SYMBOL_UNIVERSE_MODE = "CUSTOM_LIST"
PRIMARY_SYMBOL_UNIVERSE = [
    "NIFTY",
    "BANKNIFTY",
    "SENSEX",
    "RELIANCE",
    "HDFCBANK",
    "BHARTIARTL",
    "ICICIBANK",
    "BAJFINANCE",
    "SBIN",
    "AXISBANK",
    "KOTAKBANK",
]
CUSTOM_SYMBOL_UNIVERSE = list(PRIMARY_SYMBOL_UNIVERSE)

# =============================================================================
# STRIKE CONFIGURATION (SINGLE SOURCE OF TRUTH)
# =============================================================================

STRIKE_CONFIG = {
    "NIFTY": {
        "step": 50.0,
        "lot_size": 50,
    },
    "BANKNIFTY": {
        "step": 100.0,
        "lot_size": 15,
    },
    "FINNIFTY": {
        "step": 50.0,
        "lot_size": 25,
    },
    "MIDCPNIFTY": {
        "step": 25.0,
        "lot_size": 75,
    },
}

# Legacy compatibility (deprecated - use STRIKE_CONFIG instead)
STRIKE_STEPS = {k: v["step"] for k, v in STRIKE_CONFIG.items()}

# =============================================================================
# INFERENCE CONFIGURATION (PRODUCTION)
# =============================================================================

INFERENCE_CONFIG = {
    "lookback_days": 60,        # Calendar days to fetch for inference
    "min_days_required": 20,    # Minimum trading days required for valid prediction
    "atm_range": 10,            # ±10 strikes from ATM for live monitoring buckets
}

# Legacy compatibility
INFERENCE_LOOKBACK_DAYS = INFERENCE_CONFIG["lookback_days"]
INFERENCE_MIN_DAYS = INFERENCE_CONFIG["min_days_required"]

# =============================================================================
# ARCHITECTURE CONSTANTS
# =============================================================================

N_DE_FEATURES        = 55          # Daily feature count from DataEngine (matches trained model)
SEQUENCE_FEATURE_DIM = 55          # MUST match N_DE_FEATURES
SEQ_LEN              = 5           # Matches trained model (xgb_meta.json seq_len=5)
FLAT_FEATURE_DIM     = N_DE_FEATURES * SEQ_LEN  # = 275
RANDOM_SEED          = 42

# =============================================================================
# TRADING MODE
# =============================================================================

TRADING_MODE = "INTRADAY"

MODE_CONFIG = {
    "INTRADAY": {
        "rolling_windows": [3, 5],
        "min_expiry_rows": 10,
    },
    "WEEKLY": {
        "rolling_windows": [5, 10],
        "min_expiry_rows": 40,
    },
}

ROLLING_WINDOWS   = MODE_CONFIG[TRADING_MODE]["rolling_windows"]
MIN_EXPIRY_ROWS   = MODE_CONFIG[TRADING_MODE]["min_expiry_rows"]
MAX_ROLLING_WINDOW = max(ROLLING_WINDOWS)

# =============================================================================
# XGBOOST MODEL PATHS
# =============================================================================

XGB_MODEL_PATHS = {
    "gain":      str(MODELS_DIR / "gain_model.json"),
    "stop":      str(MODELS_DIR / "stop_model.json"),
    "direction": str(MODELS_DIR / "direction_model.json"),
    "spike":     str(MODELS_DIR / "spike_model.json"),
    "ttm_2":     str(MODELS_DIR / "ttm_2_model.json"),
    "scaler":    str(MODELS_DIR / "scaler.pkl"),
    "feature_columns": str(MODELS_DIR / "feature_columns.pkl"),
    "spike_feature_columns": str(MODELS_DIR / "spike_feature_columns.pkl"),
    "spike_scaler": str(MODELS_DIR / "spike_scaler.pkl"),
    "ttm_2_feature_columns": str(MODELS_DIR / "ttm_2_feature_columns.pkl"),
    "metadata":  str(MODELS_DIR / "xgb_meta.json"),
}

# Secondary bundle for dual-source training (EOD pass).
XGB_MODEL_PATHS_EOD = {
    "gain":      str(MODELS_DIR / "eod_gain_model.json"),
    "stop":      str(MODELS_DIR / "eod_stop_model.json"),
    "direction": str(MODELS_DIR / "eod_direction_model.json"),
    "spike":     str(MODELS_DIR / "eod_spike_model.json"),
    "ttm_2":     str(MODELS_DIR / "eod_ttm_2_model.json"),
    "scaler":    str(MODELS_DIR / "eod_scaler.pkl"),
    "feature_columns": str(MODELS_DIR / "eod_feature_columns.pkl"),
    "spike_feature_columns": str(MODELS_DIR / "eod_spike_feature_columns.pkl"),
    "spike_scaler": str(MODELS_DIR / "eod_spike_scaler.pkl"),
    "ttm_2_feature_columns": str(MODELS_DIR / "eod_ttm_2_feature_columns.pkl"),
    "metadata":  str(MODELS_DIR / "xgb_meta_eod.json"),
}

XGB_STACK_MODEL_PATHS = {
    "gain":      str(MODELS_DIR / "stack_gain_model.json"),
    "stop":      str(MODELS_DIR / "stack_stop_model.json"),
    "direction": str(MODELS_DIR / "stack_direction_model.json"),
    "spike":     str(MODELS_DIR / "stack_spike_model.json"),
    "metadata":  str(MODELS_DIR / "xgb_stack_meta.json"),
}

STACKING_ENSEMBLE_CONFIG = {
    "enabled": True,
    "min_aligned_samples": 8,
    "max_stack_date_diff_days": 14,
    "train_split": 0.8,
    "early_stopping_rounds": 50,
    "feature_order": [
        "gain_intraday", "gain_eod",
        "stop_intraday", "stop_eod",
        "direction_intraday", "direction_eod",
        "spike_intraday", "spike_eod",
    ],
    # Optional uncertainty/confidence meta-features appended to feature_order:
    #   direction_conf_intraday, direction_conf_eod,
    #   spike_conf_intraday, spike_conf_eod,
    #   intraday_eod_direction_delta, intraday_eod_spike_delta
    "include_uncertainty_features": False,
    # Focal loss for stacking classifiers (direction, spike).
    # When enabled, meta-classifiers use focal_loss_objective instead of binary:logistic.
    "use_focal_loss": True,
    "focal_loss_alpha": 0.75,
    "focal_loss_gamma": 2.0,
    # Meta-model hyperparameters (applied to all 4 meta-models).
    # Can be overridden per-target via meta_model_params_override.
    "meta_model_params": {
        "n_estimators": 800,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 3,
        "reg_alpha": 0.1,
        "reg_lambda": 1.2,
    },
    "meta_model_params_override": {
        # "direction": {"learning_rate": 0.03, "max_depth": 4},
        # "spike": {"learning_rate": 0.04},
    },
    # PurgedKFold leakage audit on stacking stage.
    "leakage_audit_enabled": True,
    "purged_cv": {
        "n_splits": 3,
        "embargo_minutes": 30,
        "purge_label_horizon": 3,
    },
}

DUAL_SOURCE_MANIFEST_PATH = str(MODELS_DIR / "xgb_dual_manifest.json")
DUAL_SOURCE_ENSEMBLE_CONFIG = {
    "enabled": True,
    "intraday_weight": 0.75,
    "eod_weight": 0.25,
    # If enabled, predictor derives model-wise dual blend weights
    # from latest dual-manifest metrics at load time.
    "auto_optimize_by_manifest": True,
    # Safety bounds for auto-derived intraday weight.
    # EOD weight = 1 - intraday weight.
    "auto_weight_bounds": {
        "min_intraday": 0.30,
        "max_intraday": 0.85,
    },
    # Optional manual per-target override (used as-is when provided):
    # {
    #   "gain": {"intraday": 0.80, "eod": 0.20},
    #   "stop": {"intraday": 0.75, "eod": 0.25},
    #   "direction": {"intraday": 0.40, "eod": 0.60},
    #   "spike": {"intraday": 0.45, "eod": 0.55},
    #   "thresholds": {"intraday": 0.45, "eod": 0.55},
    # }
    "target_weights": {},
    # Quality floor: if test F1 for a classification target drops below
    # the gate threshold, that source's blend weight is forced to the
    # minimum bound (min_intraday for primary, max_intraday for secondary).
    "quality_floor": {
        "direction_f1_gate": 0.15,
        "spike_f1_gate": 0.30,
    },
}

# Hybrid intraday+EOD fusion policy.
# For strict next-30m behavior, keep intraday as primary and avoid injecting
# pure EOD rows into intraday sequences by default.
HYBRID_INTRADAY_EOD_CONFIG = {
    "prefer_intraday_for_auto_source": True,
    "eod_shift_days": 1,                 # map previous EOD date -> current intraday date
    "fill_intraday_ohlc_with_eod": False,
    "append_missing_eod_rows": False,
    # Full sequence length for INTRADAY pass - look at last 20 bars of 15m data
    # (5 hours of market data) to learn intraday patterns, predict next 1-3 bars.
    "intraday_seq_len": 20,
}

BEST_MODEL_PATH = XGB_MODEL_PATHS["gain"]
METADATA_PATH   = XGB_MODEL_PATHS["metadata"]

# =============================================================================
# XGBOOST TRAINING CONFIG WITH EARLY STOPPING
# =============================================================================

XGB_TRAINING_CONFIG = {
    # Lock model-wise tuned profiles from comparative experiments.
    "model_profile_locked": True,
    # 45-minute objective on 15m candles => 3 forward bars.
    # Predict next 1-3 bars (15-45 min ahead) from last 20 bars of context.
    "forward_window": 3,
    "bar_minutes": 15,
    "seq_len": SEQ_LEN,
    # Guardrail: when max_date is not explicitly provided, training excludes CURRENT_DATE
    # to avoid partial/incomplete live-ingest bars contaminating model updates.
    "exclude_current_date_by_default": True,
    "train_split": 0.8,
    "random_seed": RANDOM_SEED,
    "adaptive_spike_fallback_pct": 8.0,   # Used when ATR-based threshold is unavailable
    "adaptive_spike_min_samples": 20,     # Minimum ATR samples to trust volatility threshold
    # Target label definitions (kept configurable for quick experiments without code edits).
    # direction_target_mode:
    #   - "forward_close_return": direction from terminal close move over forward_window
    #   - "gain_positive": legacy mode (direction from max-future-high gain)
    "direction_target_mode": "forward_close_return",
    "direction_min_return_pct": 0.0,       # Long label if return > this threshold (%)
    # spike_target_mode:
    #   - "forward_close_return": spike from terminal close move
    #   - "gain_max": legacy mode (spike from max-future-high gain)
    "spike_target_mode": "forward_close_return",
    "spike_min_return_pct": 2.0,           # Spike label threshold (%)
    # Optional time-to-move labels:
    # ttm_2 => any >= move_threshold_pct move in next 2 bars (30m on 15m data)
    # ttm_4 => any >= move_threshold_pct move in next 4 bars (60m on 15m data)
    "ttm_labeling": {
        "enabled": True,
        "horizons_bars": [2, 4],
        "move_threshold_pct": 2.0,
    },
    # TTM classifier hook for "Sniper Timing".
    "ttm_head": {
        "enabled": True,
        "primary_target": "ttm_2",
        "secondary_targets": ["ttm_4"],
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        # Lower influence vs direction head to keep primary trend signal dominant.
        "head_weight_vs_direction": 0.75,
        "class_weight": True,
        "scale_pos_weight_min_apply": 1.05,
        "scale_pos_weight_cap": 6.0,
        "optimize_threshold": True,
        "threshold_metric": "balanced_accuracy",  # accuracy | balanced_accuracy | f1
        "early_stopping_rounds": 140,
        "xgb_params": {
            "n_estimators": 2200,
            "learning_rate": 0.022,
            "max_depth": 4,
            "min_child_weight": 6,
            "subsample": 0.90,
            "colsample_bytree": 0.80,
            "reg_alpha": 0.5,
            "reg_lambda": 3.0,
            "gamma": 0.08,
        },
        # Soft-prune to keep only timing-centric context (energy/compression/volatility regime).
        "soft_prune": {
            "enabled": True,
            "min_features": 60,
            "max_features": 75,
            "target_features": 69,
            "keywords": [
                "energy",
                "compression",
                "volatility",
                "vol_",
                "atr",
                "range",
                "regime",
                "momentum",
                "trend_alignment",
            ],
            "priority_features": [
                "energy_compression_v2",
                "volatility_regime",
                "atr_normalized",
                "high_low_range",
                "intraday_volatility",
                "intraday_volatility_15m",
                "close_vs_range",
                "late_day_momentum_4",
                "trend_alignment_15m_daily",
            ],
        },
        # Gate mode:
        # STANDARD => direction * spike
        # SNIPER   => direction * spike * (ttm_2 ^ sniper_ttm_weight)
        "gating_mode": "SNIPER",
        "sniper_ttm_weight": 0.70,
    },
    # Phase 2: Triple Barrier Labeling
    "use_triple_barrier": True,           # Enable triple barrier labeling instead of fixed forward-window
    # Build one row per day from 15m candles before DataEngine.
     "intraday_rollup": {
        # Enable intraday->daily rollup for regime-aware sequence context.
        "enabled": False,
        "late_window_bars": 4,
        "apply_to_hybrid": True,
        # 30-minute horizon mapped into trading-day fraction (2 x 15m / 375m).
        "forward_window_days": 0.08,
        # Explicit 30-minute target horizon for rolled intraday mode.
        "forward_window_minutes": 30,
        "forward_window_bars": 2,
    },
    # Exponential recency weighting.
    # Example: 0d=1.0, 1d=0.95, 2d=0.9025...
    "time_decay_weighting": {
        "enabled": True,
        "decay_per_day": 0.95,
        "min_weight": 0.35,
        "normalize_mean_to_1": True,
    },
    
    # Early stopping configuration
    "early_stopping_rounds": 120,
    "direction_early_stopping_rounds": 180,  # Direction-only patience (others unchanged)
    "min_best_iteration": 30,          # Underfit guard: min rounds (best_iteration is 0-based)
    "min_best_iteration_by_model": {   # Optional per-model overrides
        "gain": 50,
        "stop": 50,
        # Sandbox finding: classifiers often converge in very few rounds on 15m hybrid data.
        # Keep guard lenient for direction/spike to avoid expensive forced retrain loops.
        "direction": 20,
        "spike": 20,
    },
    "early_stopping_val_split": 0.20,  # Inner validation split from train set
    "underfit_retrain_on_trainval": True,
    "optimize_direction_threshold": True,
    "direction_threshold_metric": "balanced_accuracy",  # accuracy | balanced_accuracy | f1
    "direction_class_weight": True,
    "spike_class_weight": True,
    # Damp class-weight boost for direction in short rolling windows (e.g., LAST_90D).
    # effective_spw = 1 + (raw_spw - 1) * alpha, then capped.
    "direction_scale_pos_weight_alpha": 0.65,
    "direction_scale_pos_weight_cap": 3.50,
    "direction_scale_pos_weight_min_apply": 1.05,
    "spike_scale_pos_weight_min_apply": 1.05,
    "spike_scale_pos_weight_cap": 8.0,
    "eval_metric": "rmse",  # For regressors
    "classifier_eval_metric": "aucpr",
    "underfit_retry_tuned_params": True,
    
    # Purged K-fold cross-validation (Lopez de Prado Ch 7)
    "use_purged_cv": True,
    "purged_cv": {
        "n_splits": 3,
        "embargo_minutes": 30,
        "purge_label_horizon": 3,
        "bar_minutes": 15,
        "audit_enabled": True,
        "audit_only": False,
        "retrain_on_all_data": True,
    },

    # Focal Loss (Lin et al. 2017) — replaces binary:logistic for classification heads
    "focal_loss": {
        "enabled": True,
        "alpha": 0.75,
        "gamma": 2.0,
        "models": ["direction", "spike"],
    },
    
    "xgb_params": {
        "n_estimators":     1200,
        "max_depth":        6,
        "learning_rate":    0.1,
        "subsample":        0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 3,
        "reg_alpha":        0.1,
        "reg_lambda":       1.5,
        "random_state":     RANDOM_SEED,
    },
    # Model-wise fixed profiles (preferred over generic params in trainer).
    "xgb_gain_params": {
        "n_estimators":     2400,
        "learning_rate":    0.05,
        "max_depth":        6,
        "min_child_weight": 3,
        "subsample":        0.85,
        "colsample_bytree": 0.85,
        "reg_alpha":        0.1,
        "reg_lambda":       1.5,
    },
    "xgb_stop_params": {
        "n_estimators":     3000,
        "learning_rate":    0.020,
        "max_depth":        4,
        "min_child_weight": 4,
        "subsample":        0.92,
        "colsample_bytree": 0.80,
        "reg_alpha":        0.5,
        "reg_lambda":       3.0,
        "gamma":            0.03,
        "eval_metric":      "mae",
    },
    # Classifier-specific overrides (direction/spike).
    "xgb_classifier_params": {
        "n_estimators":     1600,
        "max_depth":        7,
        "learning_rate":    0.1,
        "min_child_weight": 1,
        "subsample":        0.9,
        "colsample_bytree": 0.9,
        "reg_alpha":        0.05,
        "reg_lambda":       1.0,
    },
    # Direction-specific overrides (spike/gain/stop remain on existing settings).
    # v2: Relaxed regularization — was too conservative (bal_acc stuck at 0.54-0.67).
    # Changes: min_child_weight 6→4, reg_alpha 0.5→0.2, reg_lambda 5.2→3.0,
    #          gamma 0.34→0.1, max_depth 4→5, lr 0.02→0.03
    "xgb_direction_params": {
        "n_estimators":     3000,
        "learning_rate":    0.030,
        "max_depth":        5,
        "min_child_weight": 4,
        "subsample":        0.86,
        "colsample_bytree": 0.72,
        "reg_alpha":        0.2,
        "reg_lambda":       3.0,
        "gamma":            0.10,
    },
    "xgb_spike_params": {
        "n_estimators":     2600,
        "learning_rate":    0.025,
        "max_depth":        4,
        "min_child_weight": 3,
        "subsample":        0.92,
        "colsample_bytree": 0.80,
        "reg_alpha":        0.3,
        "reg_lambda":       3.8,
        "gamma":            0.10,
    },
    # Best observed practical finding:
    # Keep all features, but suppress heavy outlier tails only for SPIKE path.
    "spike_feature_suppression": {
        "enabled": True,
        "mode": "quantile_clip",
        "lower_quantile": 1.0,
        "upper_quantile": 99.0,
        "columns": [
            "pe_atm_corr_5",
            "ease_of_movement",
        ],
    },

    # Per-head feature schemas (Phase 5: Schema Split).
    # Each head can use a different feature subset for targeted learning.
    # - "shared": all heads use the same base feature set (current default)
    # - "spike_extended": spike head gets additional spike detection features
    # - "direction_focused": direction head uses a curated trend/classification subset
    "head_feature_schema": {
        "mode": "spike_extended",  # "shared" | "spike_extended" | "full"
        "spike_extra_cols": [
            "ce_obv_momentum_5_z",
            "pe_obv_momentum_5_z",
            "ce_oi_change_5_z",
            "pe_oi_change_5_z",
            "ce_volume_ratio",
            "pe_volume_ratio",
            "oi_divergence",
            "obv_divergence",
            "volume_divergence",
            "ce_pe_return_correlation_5",
            "spike_score",
        ],
    },
}

# Training sequence partitioning.
# Keep expiry in partition so different expiries never merge into synthetic sequences.
TRAINING_PARTITION_COLS = ["symbol", "strike", "option_type", "expiry_date"]

# Rolling retrain profiles (concept-drift control)
RETRAIN_PROFILES = {
    "FULL_HISTORY": {"rolling_days": None},
    "FULL_HISTORY_OPTIMIZED_WINDOW (3Y Weighted)": {
        "rolling_days": 1095,
        "sample_weight_bands": [
            {"min_age_days": 0, "max_age_days": 183, "weight": 1.0},     # latest 6 months
            {"min_age_days": 184, "max_age_days": 548, "weight": 0.5},   # 6-18 months
            {"min_age_days": 549, "max_age_days": 1095, "weight": 0.2},  # 18-36 months
        ],
        "sample_weight_older_than_max": 0.2,
    },
    "LAST_365D": {
        "rolling_days": 365,
        "xgb_direction_params_override": {
            "max_depth": 5,
            "learning_rate": 0.015,
            "n_estimators": 2000,
            "min_child_weight": 10,
        },
    },
    "FINAL_HYBRID_FIX": {
        "rolling_days": 365,
        "xgb_direction_params_override": {
            "max_depth": 5,
            "learning_rate": 0.015,
            "n_estimators": 2000,
            "min_child_weight": 10,
        },
    },
    "LAST_180D (Recommended)": {
        "rolling_days": 180,
        # Profile-level dual-source pipeline:
        # pass-1 = intraday model (live microstructure),
        # pass-2 = HYBRID model (same contracts, EOD features merged).
        # HYBRID ensures both passes share contract universe → stacking works.
        "dual_source_pipeline": True,
        "dual_source_order": ["INTRADAY", "HYBRID"],
    },
    "LAST_180D_DEEP_SCAN (Best)": {
        "rolling_days": 180,
        # Deep-scan profile:
        # - Intraday currently spans ~2 months; HYBRID extends regime context.
        # - Uses HYBRID (intraday+EOD merge) for secondary pass so both passes
        #   share the same contract universe → stacking alignment works.
        "dual_source_pipeline": True,
        "dual_source_order": ["INTRADAY", "HYBRID"],
        "sample_weight_bands": [
            {"min_age_days": 0, "max_age_days": 45, "weight": 1.0},
            {"min_age_days": 46, "max_age_days": 120, "weight": 0.8},
            {"min_age_days": 121, "max_age_days": 180, "weight": 0.6},
        ],
        "sample_weight_older_than_max": 0.6,
        "xgb_stop_params_override": {
            "n_estimators": 3400,
            "learning_rate": 0.018,
            "max_depth": 4,
            "min_child_weight": 4,
            "subsample": 0.93,
            "colsample_bytree": 0.80,
            "reg_alpha": 0.6,
            "reg_lambda": 3.0,
            "gamma": 0.03,
            "eval_metric": "mae",
        },
        # Spike underfit usually appears first on short-iteration fits.
        # This override slows learning and widens tree capacity moderately.
        "xgb_spike_params_override": {
            "n_estimators": 3000,
            "learning_rate": 0.022,
            "max_depth": 4,
            "min_child_weight": 5,
            "subsample": 0.93,
            "colsample_bytree": 0.82,
            "reg_alpha": 0.6,
            "reg_lambda": 3.2,
            "gamma": 0.08,
        },
    },
    "LAST_120D": {"rolling_days": 120},
    "LAST_90D (Aggressive Drift Control)": {
        "rolling_days": 90,
        # Stop-only override tuned in sandbox for 90-day aggressive drift control.
        # Applied only when retrain_profile == LAST_90D (Aggressive Drift Control).
        "xgb_stop_params_override": {
            "n_estimators": 3400,
            "learning_rate": 0.018,
            "max_depth": 4,
            "min_child_weight": 5,
            "subsample": 0.94,
            "colsample_bytree": 0.78,
            "reg_alpha": 0.8,
            "reg_lambda": 3.8,
            "gamma": 0.03,
            "eval_metric": "mae",
        },
    },
}

# =============================================================================
# TARGET CLIPPING CONFIG
# =============================================================================

TARGET_CLIP: dict = {
    "gain_min": -100.0,
    "gain_max":  300.0,
    "stop_min": -100.0,
    "stop_max":  100.0,
}

# =============================================================================
# TRIPLE BARRIER CONFIG (Phase 2)
# =============================================================================

TRIPLE_BARRIER_CONFIG: dict = {
    "enabled": True,
    # DTE buckets: (max_minutes, vertical_bars, upper_pct, lower_pct)
    "dte_buckets": [
        ("0dte",    1440,    3,   1.5,  1.0),
        ("1-3dte",  4320,    6,   2.0,  1.5),
        ("4-7dte",  10080,   12,  3.0,  2.0),
        ("8-15dte", 21600,   24,  4.0,  3.0),
        ("16+dte",  999999,  96,  6.0,  4.0),
    ],
    # Fallback barriers when DTE is unavailable
    "default_vertical_bars": 6,
    "default_upper_pct": 2.0,
    "default_lower_pct": 1.5,
    # Spike = upper barrier was hit
    "spike_on_upper_hit": True,
    # Drop timeout rows (no barrier hit) from direction training
    "drop_timeout_direction": True,
    # Timeout rows direction value (only used if not dropping)
    "timeout_direction_value": -1,
}

# =============================================================================
# PREDICTION CONFIG (Used by predictor.py)
# =============================================================================

# Prefer parquet mirror for inference reads to reduce DuckDB lock contention
# with live writers (sync + gateway). Predictor can still fall back to DuckDB
# when parquet is missing or stale.
PREFER_PARQUET_FOR_INFERENCE = True

PREDICTION_CONFIG = {
    "default_direction_threshold": 0.5,
    "default_spike_threshold": 0.8,
    "default_score_threshold": 0.7,
    "default_min_gain_pct": 4.0,
    "default_rr_ratio": 1.5,
    "require_spike_confirmation": True,
    "use_adaptive_thresholds": True,
    "max_stop_pct": 15.0,
    "min_confidence": 0.5,
}

# Data-calibrated auto-entry gates.
# Fast-move profile is tuned for 30-minute option-buying opportunities.
# Note: EOD bhavcopy is only a proxy; true 30m calibration needs intraday candles.
AUTO_ENTRY_OPTIMIZATION = {
    "enabled": True,
    "exclude_day_after_expiry": True,
    "target_move_pct": 30.0,
    "target_horizon_label": "30-minute-fast-move",
    "target_horizon_minutes": 30,
    "aggressive_option_buying_mode": True,
    "aggressive_override_min_blast_prob": 0.86,
    "aggressive_override_min_rr_ratio": 1.20,
    "aggressive_override_min_gain_pct": 12.0,
    "aggressive_override_max_soft_failures": 3,
    "aggressive_bypass_atm_corr_gate": True,
    "aggressive_bypass_atm_corr_min_blast_prob": 0.92,
    "dte_min": 0,
    "dte_max": 6,
    "max_moneyness_dist": 0.03,
    "entry_price_min": 5.0,
    "entry_price_max": 450.0,
    "min_vol_rank": 0.40,
    "min_oi_rank": 0.35,
    "max_range_pct": 45.0,
    "rank_lookback_days": 180,
    "segment_overrides": {
        "INDEX": {
            "max_moneyness_dist": 0.03,
            "entry_price_min": 5.0,
            "entry_price_max": 450.0,
        },
        "STOCK": {
            "max_moneyness_dist": 0.02,
            "entry_price_min": 8.0,
            "entry_price_max": 300.0,
        },
    },
}

# ATM CE/PE correlation gate profiles for live prediction filtering.
ATM_CORRELATION_GATE_CONFIG = {
    "window_days": 45,
    "min_obs": 8,
    "profiles": {
        "off": {
            "enabled": False,
        },
        "balanced": {
            "enabled": True,
            "min_abs_price_corr": 0.20,
            "min_abs_obv_corr": 0.15,
            "min_abs_ema_corr": 0.15,
            "require_inverse_price_corr": False,
            "max_price_corr_when_inverse": -0.05,
        },
        "strict": {
            "enabled": True,
            "min_abs_price_corr": 0.30,
            "min_abs_obv_corr": 0.25,
            "min_abs_ema_corr": 0.25,
            "require_inverse_price_corr": True,
            "max_price_corr_when_inverse": -0.10,
        },
    },
}

# =============================================================================
# RISK MANAGEMENT (UNIFIED - SINGLE SOURCE OF TRUTH)
# =============================================================================

RISK_MANAGEMENT = {
    # Capital configuration
    "capital": 100_000.0,
    
    # Position sizing
    "risk_per_trade_pct": 2.0,
    "max_position_pct": 10.0,
    
    # Daily limits
    "max_daily_risk_pct": 8.0,
    "daily_loss_limit_pct": 8.0,
    "max_daily_trades": 10,
    "max_consecutive_losses": 3,
    
    # Capital rotation
    "capital_rotation_enabled": True,
    "rotate_after_win_streak": 3,
    "rotate_after_loss_streak": 2,
}

# =============================================================================
# SMART STRATEGY CONTROL PANEL
# =============================================================================

SMART_STRATEGY_CONFIG = {
    # Strategy Mode Selection
    "mode": "INTRADAY",  # SCALPER | INTRADAY | SWING
    
    # Dynamic Threshold System
    "threshold_mode": "ADAPTIVE",  # PERCENTILE | ADAPTIVE | FIXED
    "adaptive_spike_method": "VOLATILITY",  # PERCENTILE | VOLATILITY
    "volatility_multiplier": 1.5,  # For adaptive spike threshold
    "use_optimized_settings": True,
    "atm_corr_profile": "balanced",  # off | balanced | strict
    
    # Core Entry Thresholds
    "dynamic_spike_threshold": None,  # Auto-computed if None
    "dynamic_direction_threshold": None,  # Auto-computed if None
    "dynamic_score_threshold": None,  # Auto-computed if None
    
    # Time-Based Controls
    "min_hold_minutes": 5,
    "max_hold_minutes": 30,
    "max_hold_candles": 6,
    
    # Exit Intelligence
    "trailing_stop_enabled": True,
    "trailing_stop_buffer_pct": 8.0,
    "time_decay_exit_enabled": True,
    "early_exit_on_probability_flip": True,
    "probability_flip_threshold": 0.40,
    
    # Position Management
    "adaptive_position_sizing": True,
    "confidence_scaling_enabled": True,
    
    # Partial Profit Booking
    "partial_booking_enabled": True,
    "first_book_at_pct": 50.0,  # Book 50% at 1R
    "second_book_at_pct": 100.0,  # Book 25% at 2R
}

# Mode-Specific Configurations
MODE_STRATEGY_PROFILES = {
    "SCALPER": {
        "min_hold_minutes": 2,
        "max_hold_minutes": 15,
        "max_hold_candles": 3,
        "trailing_stop_buffer_pct": 5.0,
        "min_gain_threshold": 3.0,
        "rr_ratio": 1.2,
    },
    "INTRADAY": {
        "min_hold_minutes": 5,
        "max_hold_minutes": 30,
        "max_hold_candles": 6,
        "trailing_stop_buffer_pct": 8.0,
        "min_gain_threshold": 5.0,
        "rr_ratio": 1.5,
    },
    "SWING": {
        "min_hold_minutes": 60,
        "max_hold_minutes": 300,
        "max_hold_candles": 30,
        "trailing_stop_buffer_pct": 12.0,
        "min_gain_threshold": 8.0,
        "rr_ratio": 2.0,
    },
}

# =============================================================================
# SMART ENTRY CONFIG
# =============================================================================

SMART_ENTRY_CONFIG = {
    "use_direction_filter": True,
    "direction_threshold": 0.52,
    "use_spike_filter": True,
    "spike_threshold": 0.50,
    "use_spike_score": True,
    "min_spike_score": 0.70,
    "min_expected_gain": 5.0,
    "max_expected_stop": 15.0,
    "min_rr_ratio": 1.5,
}

# =============================================================================
# SMART EXIT CONFIG
# =============================================================================

SMART_EXIT_CONFIG = {
    "use_time_decay_exit": True,
    "max_hold_candles": 6,
    "use_probability_flip_exit": True,
    "direction_flip_threshold": 0.40,
    "use_spike_drop_exit": True,
    "spike_drop_threshold": 0.30,
    "use_trailing_stop": True,
    "trailing_stop_buffer_pct": 8.0,
    "partial_profit_enabled": True,
    "first_partial_at_r": 1.0,
    "first_partial_pct": 50.0,
}

# =============================================================================
# SMART CAPITAL CONFIG
# =============================================================================

SMART_CAPITAL_CONFIG = {
    "base_risk_pct": 2.0,
    "use_confidence_scaling": True,
    "max_position_pct": 15.0,
    "min_position_pct": 1.0,
    "scale_by_direction": True,
    "scale_by_spike": True,
}

# =============================================================================
# REGIME CONFIG
# =============================================================================

REGIME_CONFIG = {
    "use_volatility_regime": True,
    "high_volatility_threshold": 1.5,
    "low_volatility_threshold": 0.5,
    "expiry_week_multiplier": 1.2,
    "atr_lookback": 14,
}

# =============================================================================
# FEATURE CONFIG (REQUIRED BY DATA_ENGINE)
# =============================================================================

FEATURE_CONFIG = {
    "rsi_period": 14,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "ichimoku_conversion": 9,
    "ichimoku_base": 26,
    "ichimoku_span_b": 52,
    "sma_windows": [5, 10, 20, 50],
    "ema_windows": [9, 21],
    "bollinger_window": 20,
    "bollinger_std": 2,
    "vol_spike_threshold": 2.0,
    "oi_spike_threshold": 1.5,
    "correlation_window": 20,

    # Order Book Imbalance (OBI) from Dhan FullDepth feed
    "order_book_imbalance": {
        "enabled": True,
        "obi_proxy_window": 5,
    },

    # IVR/PCR (Impled Volatility Rank/Percentile + Put-Call Ratio)
    "ivr_pcr": {
        "enabled": True,
        "iv_percentile_smoothing": 0.5,  # z-score decay factor for percentile
        "pcr_oi_enabled": True,
    },

    # Fractional Differentiation (Lopez de Prado Ch 5)
    # Applies frac-diff to raw columns BEFORE rolling features.
    # NOT applied to Greeks (Delta, Gamma, Theta, Vega).
    "fractional_differentiation": {
        "enabled": True,
        "d": 0.35,
        "window": 20,
        "suffix": "_fd",
        "columns": ["close", "vol", "oi"],
    },
}

# =============================================================================
# COLUMN MAP (REQUIRED BY DB_MANAGER)
# =============================================================================

COLUMN_MAP = {
    "TradDt": "date","BizDt": "date",
    "TckrSymb": "symbol","StrkPric": "strike",
    "OptnTp": "option_type","XpryDt": "expiry_date",
    "FininstrmActlXpryDt": "expiry_date",
    "OpnPric": "open","HghPric": "high",
    "LwPric": "low","ClsPric": "close",
    "TtlTradgVol": "vol","OpnIntrst": "oi",
    "ChngInOpnIntrst": "oi_change",
    "UndrlygPric": "underlying_price",
}

REQUIRED_COLUMNS = [
    "date","symbol","strike","option_type","expiry_date",
    "open","high","low","close","vol","oi",
]

# =============================================================================
# UI CONFIG
# =============================================================================

STREAMLIT_CONFIG = {
    "theme": {
        "primaryColor": "#00D9FF",
        "backgroundColor": "#0A0E27",
        "secondaryBackgroundColor": "#0F1629",
        "textColor": "#E0E0E0",
        "font": "sans serif",
    }
}

COLORS = {
    "primary": "#00D9FF",
    "success": "#00FF00",
    "warning": "#FFAA00",
    "danger": "#FF4D4D",
}

# =============================================================================
# STRICT TRADING / BACKTEST CONFIG (Virtual Money)
# =============================================================================

STRICT_TRADING_CONFIG = {
    "backtest_capital":          200_000.0,
    "backtest_brokerage":        50.0,
    "backtest_slippage_pct":     0.15,
    "backtest_max_position_pct": 25.0,
    "risk_per_trade_pct":        2.0,
    "max_daily_drawdown_pct":    10.0,
    "enable_position_sizing":    True,
    "intraday_mode":             True,
}

# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    # Database
    "DB_PATH","DB_TABLE_NAME","INTRADAY_TABLE_NAME","UPSTOX_INTRADAY_SYNC_CONFIG",
    "PARQUET_MIRROR_DIR","PARQUET_MIRROR_CONFIG",
    
    # Calendar
    "NSE_HOLIDAYS","CURRENT_YEAR",
    "WEEKLY_EXPIRY","MONTHLY_EXPIRY","TUESDAY_EXPIRY_SYMBOLS",
    "INDEX_SYMBOLS","NIFTY50_SYMBOLS","LIQUID_STOCK_SYMBOLS","PRIMARY_SYMBOL_UNIVERSE","SYMBOL_UNIVERSE_MODE","CUSTOM_SYMBOL_UNIVERSE",
    
    # Strike Configuration (NEW)
    "STRIKE_CONFIG","STRIKE_STEPS",
    
    # Inference Configuration (NEW)
    "INFERENCE_CONFIG","INFERENCE_LOOKBACK_DAYS","INFERENCE_MIN_DAYS",
    
    # Architecture
    "N_DE_FEATURES","SEQUENCE_FEATURE_DIM","SEQ_LEN","FLAT_FEATURE_DIM",
    "RANDOM_SEED",
    
    # Trading Mode
    "ROLLING_WINDOWS","MIN_EXPIRY_ROWS","MAX_ROLLING_WINDOW",
    
    # Models
    "XGB_MODEL_PATHS","XGB_MODEL_PATHS_EOD","XGB_STACK_MODEL_PATHS",
    "DUAL_SOURCE_MANIFEST_PATH","DUAL_SOURCE_ENSEMBLE_CONFIG","STACKING_ENSEMBLE_CONFIG","HYBRID_INTRADAY_EOD_CONFIG","BEST_MODEL_PATH","METADATA_PATH",
    "XGB_TRAINING_CONFIG","TRIPLE_BARRIER_CONFIG","RETRAIN_PROFILES","TRAINING_PARTITION_COLS","TARGET_CLIP",
    
    # Prediction & Strategy
    "PREFER_PARQUET_FOR_INFERENCE","PREDICTION_CONFIG","AUTO_ENTRY_OPTIMIZATION",
    "SMART_STRATEGY_CONFIG","MODE_STRATEGY_PROFILES",
    "SMART_ENTRY_CONFIG","SMART_EXIT_CONFIG","SMART_CAPITAL_CONFIG",
    "REGIME_CONFIG",
    
    # Risk Management (UNIFIED)
    "RISK_MANAGEMENT",
    
    # Monitoring
    "MONITORING_DB_PATH",
    
    # Features & Columns
    "FEATURE_CONFIG","COLUMN_MAP","REQUIRED_COLUMNS",
    
    # UI & Trading
    "STREAMLIT_CONFIG","COLORS","STRICT_TRADING_CONFIG",
]
