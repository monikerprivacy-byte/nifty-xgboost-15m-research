"""
data_engine.py — PRODUCTION v24.0 — TRADING MODE ADAPTIVE
====================================================================

CRITICAL ENHANCEMENT v24.0 — INTRADAY/WEEKLY MODE SUPPORT:
──────────────────────────────────────────────────────────────
NEW FEATURE (v24.0):
  - TRADING_MODE switch in settings.py: "INTRADAY" or "WEEKLY"
  - ROLLING_WINDOWS dynamically set based on mode:
    * INTRADAY: [3, 5] - shorter windows for fast-moving patterns
    * WEEKLY: [5, 10] - longer windows for established patterns
  - MIN_EXPIRY_ROWS dynamically set based on mode:
    * INTRADAY: 10 rows (5-10 days of data)
    * WEEKLY: 40 rows (more historical data required)
  - All rolling features use ROLLING_WINDOWS from settings
  - Feature names UNCHANGED (maintains 44 features)
  - No model architecture changes

PRESERVED FROM v21.0:
  1. MAX_ROLLING_WINDOW from settings (prevents depth overflow)
  2. MIN_EXPIRY_ROWS from settings (prevents partition deletion)
  3. Chained rolling depth safe for weekly expiries
  4. Warmup removal preserves viable partitions
  5. NO LEAKAGE: Partition integrity maintained
  6. NO EXPIRY MIXING: Same partition columns
  7. FEATURE COUNT: Still 44 (same features, adaptive windows)

EXPECTED IMPACT:
  - Viable groups: 0 → thousands
  - Weekly expiries: DELETED → PRESERVED
  - Sequences: 0 → hundreds of thousands

EXECUTION ORDER (unchanged):
 1. Ensure types
 2. Strict cleaning (RELAXED MIN_EXPIRY_ROWS)
 3. Sort chronologically
 4. Z-score clipping
 5. Compute ALL 44 features (ADAPTIVE WINDOWS)
 6. Clip features
 7. Remove warmup per partition (ADAPTIVE THRESHOLD)
 8. _compute_returns()
 9. _final_feature_completeness_filter
10. _validate_no_nan_inf
11. Log full df.columns
12. Hard assert "returns" in df.columns
13. Return df

PARTITION COLUMNS: ["symbol", "strike", "option_type", "expiry_date"] (unchanged)
MAX ROLLING WINDOW: max(ROLLING_WINDOWS) - dynamic
MIN_EXPIRY_ROWS: from settings - dynamic
FEATURE COUNT: 44 (returns NOT counted)
"""

import polars as pl
import numpy as np
from loguru import logger
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from settings import (
    CUSTOM_SYMBOL_UNIVERSE,
    FEATURE_CONFIG,
    MIN_EXPIRY_ROWS,
    N_DE_FEATURES,
    ROLLING_WINDOWS,
    SYMBOL_UNIVERSE_MODE,
    STRIKE_STEPS as CONFIGURED_STRIKE_STEPS,
)

from fractional_diff import apply_frac_diff, get_frac_diff_weights
from order_book_imbalance import compute_dhan_obi, compute_obi_volume_proxy


# ── MODULE-LEVEL VERSION — visible immediately if a stale .pyc is loaded ─────
DATA_ENGINE_VERSION: str = "v25.0_INTRADAY_ROLLUP_STACKING"
DATA_ENGINE_FILE: str = str(Path(__file__).resolve())

logger.info(f"[data_engine] MODULE LOADED  version={DATA_ENGINE_VERSION}")
logger.info(f"[data_engine] FILE PATH      {DATA_ENGINE_FILE}")
logger.info(f"[data_engine] HARDENING: Unified MIN_EXPIRY_ROWS from settings.py")

# ── FILTERING CONSTANTS — UNIFIED WITH SETTINGS ───────────────────────────────
MAX_ROLLING_WINDOW = max(ROLLING_WINDOWS)
MAX_OTM_DISTANCE: float = 0.25
MAX_DAYS_TO_EXPIRY: int = 180


# ── MODULE-LEVEL HELPER ───────────────────────────────────────────────────────

def rolling_correlation(x, y, window_size: int, partition_cols: list):
    """
    Rolling Pearson correlation with safe division (zero-std -> 0.0).

    FIX v21.1: Rewritten to avoid nested .over() calls (Polars forbids them).
    Old formula used (x - mean_x).rolling_mean().over() which embedded a
    .over() expr inside another .over() → InvalidOperationError.

    New formula: corr = (E[xy] - E[x]*E[y]) / (std_x * std_y)
    Each .over() is applied exactly once and independently; results are then
    combined with plain arithmetic (no nesting).

    TRADING MODE ADAPTIVE (v24.0): Window size passed as parameter, allowing
    INTRADAY (smaller windows) vs WEEKLY (larger windows) pattern detection.
    """
    x_mean  = x.rolling_mean(window_size=window_size, min_periods=window_size).over(partition_cols)
    y_mean  = y.rolling_mean(window_size=window_size, min_periods=window_size).over(partition_cols)
    xy_mean = (x * y).rolling_mean(window_size=window_size, min_periods=window_size).over(partition_cols)
    std_x   = x.rolling_std(window_size=window_size, min_periods=window_size).over(partition_cols)
    std_y   = y.rolling_std(window_size=window_size, min_periods=window_size).over(partition_cols)
    cov_xy      = xy_mean - x_mean * y_mean
    denominator = std_x * std_y
    return pl.when(denominator.abs() > 1e-8).then(cov_xy / denominator).otherwise(pl.lit(0.0))


def _sign_expr(expr: pl.Expr) -> pl.Expr:
    return (
        pl.when(expr > 0)
        .then(pl.lit(1))
        .when(expr < 0)
        .then(pl.lit(-1))
        .otherwise(pl.lit(0))
    )


# ── MAIN CLASS ────────────────────────────────────────────────────────────────

class DataEngine:
    """
    Production v24.0 — Trading Mode Adaptive
    
    CRITICAL DESIGN:
    - ROLLING_WINDOWS from settings.py: [3,5] INTRADAY or [5,10] WEEKLY
    - MIN_EXPIRY_ROWS from settings.py: 10 INTRADAY or 40 WEEKLY
    - All rolling windows adaptive based on TRADING_MODE
    - Feature names UNCHANGED (maintains 44 features)
    - No model architecture changes
    
    Benefits:
    - INTRADAY mode: Fast-moving patterns, minimal data requirements
    - WEEKLY mode: Established patterns, stricter data quality
    - Seamless switching via settings.TRADING_MODE
    
    Outputs per row:
      44 feature columns  — ZERO null/NaN/Inf, verified by completeness filter
      'returns' column    — next-candle option return (TARGET, not a feature)
                            null on last row of each partition (expected)
    """

    STRIKE_STEPS = dict(CONFIGURED_STRIKE_STEPS)

    def __init__(self, atm_range: int = 10):
        self.config = FEATURE_CONFIG
        self.atm_range = atm_range

        expected_features = int(N_DE_FEATURES)
        actual_features = len(self.get_feature_columns())
        assert actual_features == expected_features, (
            f"Feature count mismatch: expected {expected_features}, got {actual_features}"
        )

        logger.info("=" * 70)
        logger.info(f"✅ DataEngine {DATA_ENGINE_VERSION}")
        logger.info(f"📁 LOADED FROM: {DATA_ENGINE_FILE}")
        logger.info(f"   (If this path looks wrong, a stale __pycache__ is imported)")
        logger.info(f"📊 Feature count: {actual_features} VERIFIED | 'returns' NOT in feature list")
        logger.info(f"🎯 'returns' = next-candle option return (target, added Stage 7)")
        logger.info("=" * 70)
        logger.info("🚀 TRADING MODE ADAPTIVE:")
        logger.info(f"   ROLLING_WINDOWS: {ROLLING_WINDOWS} (from settings.TRADING_MODE)")
        logger.info(f"   MAX_ROLLING_WINDOW: {MAX_ROLLING_WINDOW}")
        logger.info(f"   MIN_EXPIRY_ROWS: {MIN_EXPIRY_ROWS}")
        logger.info(f"   Mode-specific patterns preserved, feature names unchanged")
        logger.info("=" * 70)

    # ================================================================
    # PUBLIC API
    # ================================================================

    def get_feature_columns(self):
        """
        All 55 feature column names — must match trainer.py exactly.
        'returns' is NOT included: it is a target column, not a feature.
        
        Refactored: sma_21/sma_30/trend_strength_30 removed (aliases).
        Added: sma_20, momentum_10, rsi_14, macd_hist, iv_change_1d.
        """
        return [
            # A) TREND CORE (7) - consolidated sma_9/21/30→sma_9, trend_strength_20/30→20
            "sma_9",
            "ema_9", "ema_21",
            "trend_strength_20",
            "momentum_3", "momentum_5",
            "sma_20", "momentum_10",
            
            # J) OSCILLATORS (3)
            "rsi_14", "macd_hist", "iv_change_1d",
            
            # B) VOLATILITY STRUCTURE (7)
            "atr_5", "atr_normalized",
            "rolling_std_5", "high_low_range",
            "close_vs_range", "volatility_regime",
            "intraday_volatility",
            
            # C) OBV LAYER (5)
            "obv_5", "obv_slope_3",
            "force_index", "ease_of_movement",
            "volume_price_trend",
            
            # D) CE/PE INTELLIGENCE (7)
            "iv_rank_ce", "iv_rank_pe",
            "iv_percentile_ce", "iv_percentile_pe",
            "iv_skew", "pcr_volume", "pcr_oi",
            
            # E) ATM/OTM CORRELATION (4)
            "ce_atm_corr_5", "pe_atm_corr_5",
            "ce_otm_divergence", "pe_otm_divergence",
            
            # F) VOLUME/OI MTF (6)
            "volume_ma_ratio_3", "oi_ma_ratio_3",
            "volume_spike", "oi_spike",
            "volume_oi_correlation_5",
            "oi_change_momentum",
            
            # G) UNDERLYING ANCHOR (9)
            "underlying_return_1d", "underlying_volatility_5",
            "underlying_trend_5",
            "option_underlying_beta_5",
            "moneyness", "time_to_expiry_norm",
            "strike_underlying_ratio",
            "implied_leverage", "delta_proxy",

            # H) INTRADAY ROLL-UP (4)
            "late_day_momentum_4",
            "intraday_volatility_15m",
            "close_vwap_gap_15m",
            "trend_alignment_15m_daily",

            # I) ORDER BOOK IMBALANCE (2)
            "obi_dhan", "obi_proxy",
        ]
    
    def get_spike_feature_columns(self):
        """
        SPIKE DETECTION FEATURES (v22.0) - ADDITIONAL features for hybrid spike engine.
        
        These are computed AFTER CE/PE prefixed features and are used for:
        1. Spike score calculation (rule-based component)
        2. Spike model training (ML component)
        3. Trade filtering (high convexity detection)
        
        NOT included in the original 44 features - these are supplementary.
        """
        return [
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
        ]

    def engineer_all_features(
        self,
        df: pl.DataFrame,
        min_expiry_rows_override: int | None = None,
    ) -> pl.DataFrame:
        """
        Main feature engineering pipeline.
        
        TRADING MODE ADAPTIVE (v24.0): Rolling windows from settings.ROLLING_WINDOWS
        - INTRADAY: [3, 5] for fast-moving patterns
        - WEEKLY: [5, 10] for established patterns
        
        Returns DataFrame with:
        - 44 feature columns (ZERO null/NaN/Inf after filtering)
        - 'returns' target column (null on last row per partition)
        """
        logger.info("=" * 70)
        logger.info(f"🚀 DataEngine {DATA_ENGINE_VERSION} — FEATURE ENGINEERING")
        logger.info("=" * 70)

        # ── Stage 1: Type enforcement ─────────────────────────────────────────
        logger.info("🔧 Stage 1: Type enforcement...")
        df = self._ensure_types(df)
        if df is None or len(df) == 0:
            logger.warning("⚠️  Empty after type enforcement")
            return pl.DataFrame()
        df = self._filter_symbol_universe(df)
        if df is None or len(df) == 0:
            logger.warning("⚠️  Empty after symbol-universe filter")
            return pl.DataFrame()

        # ── Stage 2: Strict cleaning ──────────────────────────────────────────
        logger.info("🧹 Stage 2: Strict cleaning (TRADING MODE ADAPTIVE)...")
        effective_min_rows = int(min_expiry_rows_override) if min_expiry_rows_override is not None else int(MIN_EXPIRY_ROWS)
        logger.info(f"   MIN_EXPIRY_ROWS = {effective_min_rows} (effective)")
        df = self._strict_cleaning(df, min_expiry_rows=effective_min_rows)
        if df is None or len(df) == 0:
            logger.warning("⚠️  Empty after strict cleaning")
            return pl.DataFrame()

        # ── Stage 3: Chronological sort ───────────────────────────────────────
        time_col = "ts" if "ts" in df.columns else "date"
        sort_cols = ["symbol", "strike", "option_type", "expiry_date", time_col]
        if time_col != "date" and "date" in df.columns:
            sort_cols.append("date")
        df = df.sort(sort_cols)
        partition_cols = ["symbol", "strike", "option_type", "expiry_date"]
        df = self._apply_zscore_clipping(df, partition_cols)

        # ── Stage 3.5: Fractional Differentiation ──────────────────────────
        df, fracdiff_cols = self._apply_fractional_differentiation(df, partition_cols)

        # ── Stage 3.6: Order Book Imbalance ────────────────────────────────
        df, obi_cols = self._apply_order_book_imbalance(df, partition_cols)

        # ── Stage 4: Compute features (TRADING MODE ADAPTIVE) ───────────────
        logger.info(f"🔧 Stage 4: Computing {len(self.get_feature_columns())} features (ADAPTIVE WINDOWS)...")
        logger.info(f"   ROLLING_WINDOWS = {ROLLING_WINDOWS} (from settings.TRADING_MODE)")
        logger.info(f"   MAX_ROLLING_WINDOW = {MAX_ROLLING_WINDOW}")
        df = self._compute_trend_core(df, partition_cols)
        df = self._compute_volatility_structure(df, partition_cols)
        df = self._compute_obv_layer(df, partition_cols)
        df = self._compute_ce_pe_intelligence(df)
        df = self._compute_atm_otm_correlation(df, time_col=time_col)
        df = self._compute_volume_oi_mtf(df, partition_cols)
        df = self._compute_underlying_anchor(df, partition_cols)
        df = self._compute_intraday_rollup_features(df, partition_cols)
        df = self._compute_oscillators(df, partition_cols)
        logger.info(f"✅ Stage 4 done: {len(df):,} rows | {len(df.columns)} cols | "
                    f"'returns' present: {'returns' in df.columns} (expected False — not yet added)")

        # ── Stage 5: Clip ─────────────────────────────────────────────────────
        df = self._clip_features(df)

        # ── Stage 6: Warmup removal (TRADING MODE ADAPTIVE) ────────────────────────
        logger.info("🧹 Stage 6: Warmup removal (TRADING MODE ADAPTIVE)...")
        logger.info(f"   Warmup threshold = {MAX_ROLLING_WINDOW} rows (from ROLLING_WINDOWS)")
        df = self._remove_warmup_per_partition(df, partition_cols)
        if df is None or len(df) == 0:
            logger.warning("⚠️  Empty after warmup removal")
            return pl.DataFrame()
        logger.info(f"✅ Stage 6 done: {len(df):,} rows | "
                    f"'returns' present: {'returns' in df.columns} (expected False)")

        # ── Stage 7: Compute 'returns' ────────────────────────────────────────
        logger.info("🎯 Stage 7: Computing 'returns' target column...")
        df = self._compute_returns(df, partition_cols)

        # ── CHECKPOINT 1 ──────────────────────────────────────────────────────
        if "returns" not in df.columns:
            raise RuntimeError(
                f"FATAL CHECKPOINT 1: 'returns' missing after _compute_returns(). "
                f"Version={DATA_ENGINE_VERSION} | File={DATA_ENGINE_FILE} | "
                f"Cols={df.columns}"
            )
        logger.info(f"✅ CHECKPOINT 1 PASSED: 'returns' in df after _compute_returns()")

        # ── Stage 8: Feature completeness filter ──────────────────────────────
        logger.info("🔬 Stage 8: Feature completeness filter (features only)...")
        df = self._final_feature_completeness_filter(df)
        if df is None or len(df) == 0:
            logger.warning("⚠️  Empty after completeness filter")
            return pl.DataFrame()

        # ── CHECKPOINT 2 ──────────────────────────────────────────────────────
        if "returns" not in df.columns:
            raise RuntimeError(
                f"FATAL CHECKPOINT 2: 'returns' dropped by completeness filter. "
                f"'returns' must not be in get_feature_columns(). "
                f"Version={DATA_ENGINE_VERSION} | File={DATA_ENGINE_FILE} | "
                f"Cols={df.columns}"
            )
        logger.info(f"✅ CHECKPOINT 2 PASSED: 'returns' survived completeness filter")

        # ── Stage 8.5: Create CE/PE prefixed features ─────────────────────────
        logger.info("🔧 Stage 8.5: Creating CE/PE prefixed feature columns...")
        df = self._create_ce_pe_prefixed_features(df)
        logger.info(f"✅ Stage 8.5 done: CE/PE prefixed columns created")
        
        # ── Stage 8.6: SPIKE DETECTION FEATURES (NEW v22.0) ───────────────────
        logger.info("⚡ Stage 8.6: Computing spike detection features (HYBRID ENGINE)...")
        df = self._compute_spike_features(df, partition_cols)
        logger.info(f"✅ Stage 8.6 done: Spike features computed")

        # ── Stage 9: Validation ───────────────────────────────────────────────
        self._validate_no_nan_inf(df)

        # ── FORENSIC: Log full column inventory before return ─────────────────
        feature_cols = self.get_feature_columns()
        spike_cols = self.get_spike_feature_columns()
        non_feature_cols = [c for c in df.columns if c not in feature_cols and c not in spike_cols]
        logger.info("=" * 70)
        logger.info(f"✅ PIPELINE COMPLETE | DataEngine {DATA_ENGINE_VERSION}")
        logger.info(f"   Rows: {len(df):,} | Total columns: {len(df.columns)}")
        logger.info(f"   Feature columns ({len(feature_cols)}): verified clean")
        logger.info(f"   Spike detection columns ({len(spike_cols)}): {spike_cols}")
        logger.info(f"   Non-feature columns ({len(non_feature_cols)}): {non_feature_cols}")
        logger.info(f"   'returns' present: {'returns' in df.columns} (MUST BE TRUE)")
        logger.info("=" * 70)

        # ── FINAL HARD ASSERT ─────────────────────────────────────────────────
        if "returns" not in df.columns:
            raise RuntimeError(
                f"FATAL FINAL CHECK: 'returns' column missing before return. "
                f"Version={DATA_ENGINE_VERSION} | File={DATA_ENGINE_FILE} | "
                f"Cols={df.columns}"
            )
        
        assert len(self.get_feature_columns()) == int(N_DE_FEATURES), (
            f"FATAL: Feature count changed! Expected {int(N_DE_FEATURES)}, got {len(self.get_feature_columns())}"
        )

        return df

    # ================================================================
    # STAGE 6: WARMUP REMOVAL
    # ================================================================

    def _remove_warmup_per_partition(self, df: pl.DataFrame, partition_cols: list) -> pl.DataFrame:
        """
        Remove warmup rows (first MAX_ROLLING_WINDOW rows per partition).
        
        TRADING MODE ADAPTIVE (v24.0):
          - Uses MAX_ROLLING_WINDOW from settings (max of ROLLING_WINDOWS)
          - INTRADAY: Remove first 5 rows per partition
          - WEEKLY: Remove first 10 rows per partition
        
        CRITICAL: Only removes warmup rows, NOT entire partitions.
        Partitions with <MAX_ROLLING_WINDOW rows are kept but have all rows removed.
        This is expected - they'll be filtered by MIN_EXPIRY_ROWS in cleaning.
        """
        rows_before = len(df)
        partitions_before = df.select(partition_cols).unique().shape[0]

        logger.info(f"   Warmup removal: Threshold = {MAX_ROLLING_WINDOW} rows")
        logger.info(f"   Before: {partitions_before:,} partitions | {rows_before:,} rows")

        df = df.with_columns([
            pl.len().over(partition_cols).alias("_group_size"),
            pl.int_range(0, pl.len()).over(partition_cols).alias("_row_idx"),
        ])

        df = df.filter(
            (pl.col("_row_idx") >= MAX_ROLLING_WINDOW)
        )

        rows_after = len(df)
        partitions_after = df.select(partition_cols).unique().shape[0]
        logger.info(f"   Partitions kept: {partitions_after:,} "
                    f"(excluded {partitions_before - partitions_after:,})")
        logger.info(f"   Rows removed: {rows_before - rows_after:,} | Rows kept: {rows_after:,}")
        logger.info(f"   ✅ Mode-adaptive warmup: INTRADAY (fast) or WEEKLY (stable)")

        return df.drop(["_group_size", "_row_idx"])

    # ================================================================
    # STAGE 7: RETURNS TARGET COLUMN
    # ================================================================

    def _compute_returns(self, df: pl.DataFrame, partition_cols: list) -> pl.DataFrame:
        """
        Add 'returns' column — next-candle option return (TARGET, not a feature).
        
        Formula (partition-safe):
            close_next = close.shift(-1).over(["symbol","strike","option_type","expiry_date"])
            returns    = (close_next / close) - 1
        
        Null cases (both expected):
          - close ~ 0:        returns null (safe division guard)
          - Last row of part: close_next null, propagates naturally
        
        Unchanged from v20.2 (no mode-specific changes needed).
        """
        logger.info(f"   [_compute_returns] ENTRY | rows={len(df):,} | "
                    f"partition_cols={partition_cols}")
        logger.info(f"   [_compute_returns] 'returns' already present: {'returns' in df.columns} "
                    f"(expected False)")

        close_next = pl.col("close").shift(-1).over(partition_cols)
        returns_col = pl.when(pl.col("close").abs() > 1e-8).then(
            (close_next / pl.col("close")) - 1.0
        ).otherwise(pl.lit(None))

        df = df.with_columns(returns_col.alias("returns"))

        logger.info(f"   [_compute_returns] Column added: 'returns' in df.columns = "
                    f"{'returns' in df.columns}")
        null_count = df.select(pl.col("returns").is_null().sum()).item()
        logger.info(f"   [_compute_returns] Null count: {null_count:,} "
                    f"(expected: last row per partition + close~0 cases)")
        logger.info(f"   [_compute_returns] EXIT | rows={len(df):,}")

        assert "returns" in df.columns, (
            f"INTERNAL ASSERT: 'returns' column not added. "
            f"Version={DATA_ENGINE_VERSION} | Cols={df.columns}"
        )
        return df

    # ================================================================
    # STAGE 8: FEATURE COMPLETENESS FILTER
    # ================================================================

    def _final_feature_completeness_filter(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Drop rows where ANY of the 44 features is null/NaN/Inf.
        'returns' is NOT in get_feature_columns(), so it's not filtered.
        
        Unchanged from v20.2 (works correctly with adaptive windows).
        """
        feature_cols = self.get_feature_columns()
        rows_before = len(df)

        condition = pl.lit(True)
        for col in feature_cols:
            if col in df.columns:
                condition = condition & pl.col(col).is_finite()

        df = df.filter(condition)
        rows_after = len(df)

        logger.info(f"   Completeness filter: {rows_before:,} → {rows_after:,} rows "
                    f"({rows_before - rows_after:,} removed)")
        logger.info(f"   'returns' still present: {'returns' in df.columns} (must be True)")

        return df

    # ================================================================
    # STAGE 8.5: CREATE CE/PE PREFIXED FEATURES
    # ================================================================

    def _create_ce_pe_prefixed_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Create ce_* and pe_* prefixed versions of all 44 features.
        
        For each row:
        - If option_type == 'CE': Copy all 44 features to ce_* columns, pe_* = 0
        - If option_type == 'PE': Copy all 44 features to pe_* columns, ce_* = 0
        
        This allows the trainer to extract CE and PE features separately
        for building the 89-dim vector (CE:44 + PE:44 + TTE:1).
        """
        feature_cols = self.get_feature_columns()
        
        for col in feature_cols:
            df = df.with_columns(
                pl.when(pl.col("option_type") == "CE")
                  .then(pl.col(col))
                  .otherwise(pl.lit(0.0))
                  .alias(f"ce_{col}")
            )
        
        for col in feature_cols:
            df = df.with_columns(
                pl.when(pl.col("option_type") == "PE")
                  .then(pl.col(col))
                  .otherwise(pl.lit(0.0))
                  .alias(f"pe_{col}")
            )
        
        logger.info(f"   Created {len(feature_cols)} ce_* columns and {len(feature_cols)} pe_* columns")
        logger.info(f"   Total new columns: {len(feature_cols) * 2}")
        
        return df

    # ================================================================
    # STAGE 8.6: SPIKE DETECTION FEATURES (v22.0 HYBRID ENGINE)
    # ================================================================
    
    def _compute_spike_features(self, df: pl.DataFrame, partition_cols: list) -> pl.DataFrame:
        """
        Compute advanced spike detection features for HYBRID INTELLIGENT SPIKE ENGINE.
        
        CHANGES v24.0:
          - Window sizes from ROLLING_WINDOWS (settings.py)
          - Z-score calculations use adaptive lookback windows
          - Correlation uses adaptive window
        
        This adds SUPPLEMENTARY features beyond the 44 core features:
        
        1. OBV Momentum Strength (Z-scored per partition)
        2. OI Change Strength (Z-scored per partition)
        3. Volume Spike Ratio (vs rolling mean)
        4. CE-PE OI Divergence
        5. CE-PE OBV Divergence
        6. CE-PE Volume Imbalance
        7. CE-PE Return Correlation Shift
        8. Spike Score (rule-based weighted combination)
        
        These features enable:
        - Rule-based spike filtering (spike_score > threshold)
        - ML-based spike probability (spike_model training target)
        - High convexity detection for trade filtering
        
        SAFETY:
        - All computations use partition_cols to prevent cross-contamination
        - Z-scores computed within partitions to maintain temporal integrity
        - No forward-looking data leakage
        - CRITICAL: Materialize ALL intermediate steps to avoid nested .over() errors
        """
        logger.info("   Computing spike detection features...")
        
        win_small = min(ROLLING_WINDOWS)
        win_large = max(ROLLING_WINDOWS)
        win_zscore = min(20, win_large * 4)
        
        # ═══════════════════════════════════════════════════════════════════
        # STEP 1: OBV MOMENTUM STRENGTH (Z-scored)
        # ═══════════════════════════════════════════════════════════════════
        if "obv_5" in df.columns:
            df = df.with_columns(
                pl.col("obv_5").shift(win_large).over(partition_cols).alias("_obv_5_shifted")
            )
            
            df = df.with_columns(
                (pl.col("obv_5") - pl.col("_obv_5_shifted")).alias("_obv_momentum")
            )
            
            df = df.with_columns([
                pl.col("_obv_momentum").rolling_mean(window_size=win_zscore, min_periods=win_small).over(partition_cols).alias("_obv_mean"),
                pl.col("_obv_momentum").rolling_std(window_size=win_zscore, min_periods=win_small).over(partition_cols).alias("_obv_std"),
            ])
            
            df = df.with_columns(
                pl.when(pl.col("_obv_std").abs() > 1e-8).then(
                    (pl.col("_obv_momentum") - pl.col("_obv_mean")) / pl.col("_obv_std")
                ).otherwise(pl.lit(0.0)).alias("_obv_momentum_z")
            )
            
            df = df.with_columns([
                pl.when(pl.col("option_type") == "CE")
                  .then(pl.col("_obv_momentum_z"))
                  .otherwise(pl.lit(0.0))
                  .alias("ce_obv_momentum_5_z"),
                pl.when(pl.col("option_type") == "PE")
                  .then(pl.col("_obv_momentum_z"))
                  .otherwise(pl.lit(0.0))
                  .alias("pe_obv_momentum_5_z"),
            ])
            
            df = df.drop(["_obv_5_shifted", "_obv_momentum", "_obv_mean", "_obv_std", "_obv_momentum_z"])
        else:
            df = df.with_columns([
                pl.lit(0.0).alias("ce_obv_momentum_5_z"),
                pl.lit(0.0).alias("pe_obv_momentum_5_z"),
            ])
        
        # ═══════════════════════════════════════════════════════════════════
        # STEP 2: OI CHANGE STRENGTH (Z-scored)
        # ═══════════════════════════════════════════════════════════════════
        if "oi_change_momentum" in df.columns:
            df = df.with_columns(
                pl.col("oi_change_momentum").shift(win_large).over(partition_cols).alias("_oi_shifted")
            )
            
            df = df.with_columns(
                (pl.col("oi_change_momentum") - pl.col("_oi_shifted")).alias("_oi_change_5")
            )
            
            df = df.with_columns([
                pl.col("_oi_change_5").rolling_mean(window_size=win_zscore, min_periods=win_small).over(partition_cols).alias("_oi_mean"),
                pl.col("_oi_change_5").rolling_std(window_size=win_zscore, min_periods=win_small).over(partition_cols).alias("_oi_std"),
            ])
            
            df = df.with_columns(
                pl.when(pl.col("_oi_std").abs() > 1e-8).then(
                    (pl.col("_oi_change_5") - pl.col("_oi_mean")) / pl.col("_oi_std")
                ).otherwise(pl.lit(0.0)).alias("_oi_change_z")
            )
            
            df = df.with_columns([
                pl.when(pl.col("option_type") == "CE")
                  .then(pl.col("_oi_change_z"))
                  .otherwise(pl.lit(0.0))
                  .alias("ce_oi_change_5_z"),
                pl.when(pl.col("option_type") == "PE")
                  .then(pl.col("_oi_change_z"))
                  .otherwise(pl.lit(0.0))
                  .alias("pe_oi_change_5_z"),
            ])
            
            df = df.drop(["_oi_shifted", "_oi_change_5", "_oi_mean", "_oi_std", "_oi_change_z"])
        else:
            df = df.with_columns([
                pl.lit(0.0).alias("ce_oi_change_5_z"),
                pl.lit(0.0).alias("pe_oi_change_5_z"),
            ])
        
        # ═══════════════════════════════════════════════════════════════════
        # STEP 3: VOLUME SPIKE RATIO
        # ═══════════════════════════════════════════════════════════════════
        df = df.with_columns(
            pl.col("vol").rolling_mean(window_size=win_large, min_periods=win_large).over(partition_cols).alias("_vol_mean")
        )
        
        df = df.with_columns(
            pl.when(pl.col("_vol_mean").abs() > 1e-8).then(
                pl.col("vol") / pl.col("_vol_mean")
            ).otherwise(pl.lit(1.0)).alias("_vol_ratio")
        )
        
        df = df.with_columns([
            pl.when(pl.col("option_type") == "CE")
              .then(pl.col("_vol_ratio"))
              .otherwise(pl.lit(1.0))
              .alias("ce_volume_ratio"),
            pl.when(pl.col("option_type") == "PE")
              .then(pl.col("_vol_ratio"))
              .otherwise(pl.lit(1.0))
              .alias("pe_volume_ratio"),
        ])
        
        df = df.drop(["_vol_mean", "_vol_ratio"])
        
        # ═══════════════════════════════════════════════════════════════════
        # STEP 4: CE-PE DIVERGENCE SCORES
        # ═══════════════════════════════════════════════════════════════════
        df = df.with_columns([
            (pl.col("ce_oi_change_5_z") - pl.col("pe_oi_change_5_z")).alias("oi_divergence"),
            (pl.col("ce_obv_momentum_5_z") - pl.col("pe_obv_momentum_5_z")).alias("obv_divergence"),
            (pl.col("ce_volume_ratio") - pl.col("pe_volume_ratio")).alias("volume_divergence"),
        ])
        
        # ═══════════════════════════════════════════════════════════════════
        # STEP 5: CE-PE RETURN CORRELATION SHIFT
        # ═══════════════════════════════════════════════════════════════════
        # Leakage guard: never use Stage-7 target column `returns` as feature input.
        # Keep schema stable with neutral value.
        df = df.with_columns(pl.lit(0.0).alias("ce_pe_return_correlation_5"))
        
        # ═══════════════════════════════════════════════════════════════════
        # STEP 6: SPIKE SCORE (RULE-BASED WEIGHTED COMBINATION)
        # ═══════════════════════════════════════════════════════════════════
        w1 = 0.30
        w2 = 0.25
        w3 = 0.25
        w4 = 0.20
        
        spike_score = (
            w1 * pl.col("obv_divergence") +
            w2 * pl.col("oi_divergence") +
            w3 * pl.col("volume_divergence") -
            w4 * pl.col("ce_pe_return_correlation_5")
        )
        
        df = df.with_columns(spike_score.alias("spike_score"))
        
        logger.info("   ✅ Spike features computed:")
        logger.info(f"      - OBV momentum Z-scores (CE/PE)")
        logger.info(f"      - OI change Z-scores (CE/PE)")
        logger.info(f"      - Volume ratios (CE/PE)")
        logger.info(f"      - Divergence scores (OI/OBV/Volume)")
        logger.info(f"      - CE-PE correlation")
        logger.info(f"      - Spike score (w1={w1}, w2={w2}, w3={w3}, w4={w4})")
        
        return df


    # ================================================================
    # STAGE 9: VALIDATION
    # ================================================================

    def _validate_no_nan_inf(self, df: pl.DataFrame) -> None:
        """
        Validate that 44 feature columns are clean.
        'returns' is NOT validated (null on last row per partition is expected).
        
        Unchanged from v20.2.
        """
        feature_cols = self.get_feature_columns()
        issues = []

        for col in feature_cols:
            if col not in df.columns:
                issues.append(f"Missing column: {col}")
                continue

            null_count = df.select(pl.col(col).is_null().sum()).item()
            if null_count > 0:
                issues.append(f"{col}: {null_count:,} nulls")

            if df.select(pl.col(col).is_finite().all()).item() is not True:
                issues.append(f"{col}: contains NaN/Inf")

        if issues:
            logger.error("❌ VALIDATION FAILED:")
            for issue in issues:
                logger.error(f"   {issue}")
            raise ValueError(f"Feature validation failed. {len(issues)} issues found.")

        logger.info(f"✅ CHECKPOINT 3: All {len(feature_cols)} features are clean (no null/NaN/Inf)")
        logger.info(f"   'returns' column present: {'returns' in df.columns}")

    # ================================================================
    # HELPER METHODS (Unchanged except window sizes)
    # ================================================================

    def _ensure_types(self, df: pl.DataFrame) -> pl.DataFrame:
        """Type enforcement - unchanged from v20.2"""
        required = [
            "date", "symbol", "strike", "option_type", "expiry_date",
            "open", "high", "low", "close", "vol", "oi"
        ]
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        type_map = {
            "date": pl.Date,
            "symbol": pl.Utf8,
            "strike": pl.Float64,
            "option_type": pl.Utf8,
            "expiry_date": pl.Date,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "vol": pl.Float64,
            "oi": pl.Float64,
        }

        for col, dtype in type_map.items():
            if col in df.columns:
                df = df.with_columns(pl.col(col).cast(dtype, strict=False))

        if "underlying_price" in df.columns:
            df = df.with_columns(pl.col("underlying_price").cast(pl.Float64, strict=False))
        if "ts" in df.columns:
            df = df.with_columns(pl.col("ts").cast(pl.Datetime, strict=False))

        if "expiry_date" in df.columns:
            trade_dt_expr = pl.col("date").cast(pl.Datetime)
            if "ts" in df.columns:
                trade_dt_expr = pl.coalesce(
                    [
                        pl.col("ts").cast(pl.Datetime, strict=False),
                        pl.col("date").cast(pl.Datetime),
                    ]
                )
            df = df.with_columns(
                (
                    (pl.col("expiry_date").cast(pl.Datetime) + pl.duration(hours=15, minutes=30))
                    - trade_dt_expr
                )
                .dt.total_minutes()
                .alias("minutes_to_expiry")
            )

        return df

    def _strict_cleaning(self, df: pl.DataFrame, min_expiry_rows: int | None = None) -> pl.DataFrame:
        """
        Strict cleaning with TRADING MODE ADAPTIVE thresholds.
        
        CRITICAL CHANGE:
          MIN_EXPIRY_ROWS from settings (10 for INTRADAY, 40 for WEEKLY)
        """
        n0 = len(df)

        df = df.filter(
            pl.col("close").is_finite() & (pl.col("close") > 0) &
            pl.col("open").is_finite() & (pl.col("open") > 0) &
            pl.col("high").is_finite() & (pl.col("high") > 0) &
            pl.col("low").is_finite() & (pl.col("low") > 0) &
            pl.col("vol").is_finite() & (pl.col("vol") >= 0) &
            pl.col("oi").is_finite() & (pl.col("oi") >= 0)
        )

        df = self._add_atm_features(df)

        under_ref = pl.col("underlying_price") if "underlying_price" in df.columns else pl.col("strike")

        df = df.filter(
            pl.when(under_ref.abs() > 1e-8)
              .then(((pl.col("strike") - under_ref).abs() / under_ref) <= MAX_OTM_DISTANCE)
              .otherwise(pl.lit(False))
        )

        if "minutes_to_expiry" in df.columns:
            df = df.filter(
                pl.col("minutes_to_expiry").is_null() |
                (pl.col("minutes_to_expiry") <= MAX_DAYS_TO_EXPIRY * 24 * 60)
            )

        effective_min_rows = max(1, int(min_expiry_rows) if min_expiry_rows is not None else int(MIN_EXPIRY_ROWS))

        if "expiry_date" in df.columns:
            expiry_cols = ["symbol", "strike", "option_type", "expiry_date"]
            counts = df.group_by(expiry_cols).agg(pl.len().alias("_rc"))
            unique_cols = list(expiry_cols)
            if "ts" in df.columns:
                unique_cols.append("ts")
            else:
                unique_cols.append("date")
            df = (
                df.join(counts, on=expiry_cols, how="left")
                  .filter(pl.col("_rc") >= effective_min_rows)
                  .drop("_rc")
                  .unique(subset=unique_cols, keep="last")
            )

        n1 = len(df)
        logger.info(f"🧹 Strict cleaning (TRADING MODE ADAPTIVE): {n0:,} → {n1:,} rows ({n0-n1:,} removed)")
        logger.info(f"   MIN_EXPIRY_ROWS = {effective_min_rows} (effective)")
        if n1 == 0:
            raise ValueError("Strict cleaning removed ALL rows. Check data quality.")
        return df

    def _filter_symbol_universe(self, df: pl.DataFrame) -> pl.DataFrame:
        mode = str(SYMBOL_UNIVERSE_MODE or "").strip().upper()
        if mode != "CUSTOM_LIST":
            return df

        universe = {
            str(s).strip().upper()
            for s in (CUSTOM_SYMBOL_UNIVERSE or [])
            if str(s).strip()
        }
        if not universe:
            return df

        before = len(df)
        out = df.filter(pl.col("symbol").is_in(list(universe)))
        removed = before - len(out)
        logger.info(
            f"🎯 Symbol-universe filter (CUSTOM_LIST): {before:,} -> {len(out):,} "
            f"(removed {removed:,})"
        )
        return out

    def _add_atm_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """ATM feature computation - unchanged from v20.2"""
        fallback_step_expr = pl.lit(1.0)
        for sym, step in self.STRIKE_STEPS.items():
            fallback_step_expr = pl.when(pl.col("symbol") == sym).then(pl.lit(float(step))).otherwise(fallback_step_expr)

        step_map = (
            df.select(["symbol", "strike"])
            .drop_nulls()
            .with_columns(pl.col("strike").cast(pl.Float64, strict=False))
            .unique()
            .sort(["symbol", "strike"])
            .with_columns(
                (pl.col("strike") - pl.col("strike").shift(1).over("symbol")).alias("_strike_diff")
            )
            .filter(pl.col("_strike_diff") > 0)
            .group_by("symbol")
            .agg(pl.col("_strike_diff").median().alias("_step_inferred"))
        )

        out = (
            df.join(step_map, on="symbol", how="left")
            .with_columns(
                pl.when(pl.col("_step_inferred").is_not_null() & (pl.col("_step_inferred") > 0))
                .then(pl.col("_step_inferred"))
                .otherwise(fallback_step_expr)
                .alias("strike_step")
            )
            .drop("_step_inferred")
        )

        atm_strike = (pl.col("underlying_price") / pl.col("strike_step")).round(0) * pl.col("strike_step")
        return (
            out.with_columns(atm_strike.alias("atm_strike"))
            .with_columns((pl.col("strike") - pl.col("atm_strike")).alias("moneyness"))
            .with_columns([
                (pl.col("moneyness") / pl.col("strike_step")).round(0).cast(pl.Int32).alias("moneyness_bucket"),
                pl.when(pl.col("atm_strike").abs() > 1e-8)
                .then(pl.col("moneyness") / pl.col("atm_strike") * 100)
                .otherwise(pl.lit(0.0)).alias("atm_distance_pct"),
            ])
            .filter(
                (pl.col("moneyness_bucket") >= -self.atm_range)
                & (pl.col("moneyness_bucket") <= self.atm_range)
            )
        )

    def _apply_zscore_clipping(self, df: pl.DataFrame, partition_cols: list) -> pl.DataFrame:
        """
        Z-score outlier clipping using past-only statistics.

        Data-leakage fix:
        The old version used full-partition mean/std, which lets each row see
        future values from the same contract partition. Here we use cumulative
        (shifted) moments so each row is clipped only with prior history.
        """
        price_cols = ["open", "high", "low", "close"]
        history_min = max(5, int(max(ROLLING_WINDOWS)))
        for col in price_cols:
            if col in df.columns:
                c_prev = f"__{col}_count_prev"
                s_prev = f"__{col}_sum_prev"
                s2_prev = f"__{col}_sum2_prev"
                mean_prev = f"__{col}_mean_prev"
                std_prev = f"__{col}_std_prev"
                z_prev = f"__{col}_z_prev"
                sign_prev = f"__{col}_sign_prev"

                df = df.with_columns([
                    pl.col(col).is_not_null().cast(pl.Float64).cum_sum().shift(1).over(partition_cols).alias(c_prev),
                    pl.col(col).cum_sum().shift(1).over(partition_cols).alias(s_prev),
                    (pl.col(col) * pl.col(col)).cum_sum().shift(1).over(partition_cols).alias(s2_prev),
                ])

                df = df.with_columns([
                    pl.when(pl.col(c_prev) > 0)
                      .then(pl.col(s_prev) / pl.col(c_prev))
                      .otherwise(pl.lit(None))
                      .alias(mean_prev),
                    pl.when(pl.col(c_prev) > 1)
                      .then(
                          (
                              (pl.col(s2_prev) / pl.col(c_prev))
                              - ((pl.col(s_prev) / pl.col(c_prev)) * (pl.col(s_prev) / pl.col(c_prev)))
                          ).clip(lower_bound=0.0).sqrt()
                      )
                      .otherwise(pl.lit(None))
                      .alias(std_prev),
                ])

                df = df.with_columns([
                    (pl.col(col) - pl.col(mean_prev)).alias(sign_prev),
                    pl.when(pl.col(std_prev).abs() > 1e-8)
                      .then((pl.col(col) - pl.col(mean_prev)).abs() / pl.col(std_prev))
                      .otherwise(pl.lit(0.0))
                      .alias(z_prev),
                ])

                clipped = pl.when(
                    (pl.col(c_prev) >= history_min)
                    & (pl.col(std_prev).abs() > 1e-8)
                    & (pl.col(z_prev) > 5.0)
                ).then(
                    pl.col(mean_prev)
                    + 5.0
                    * pl.col(std_prev)
                    * (pl.col(sign_prev) / (pl.col(sign_prev).abs() + 1e-12))
                ).otherwise(pl.col(col))

                df = df.with_columns(clipped.alias(col)).drop([
                    c_prev, s_prev, s2_prev, mean_prev, std_prev, z_prev, sign_prev
                ])
        return df

    def _clip_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Feature clipping - unchanged from v20.2.
        Note: Window sizes in feature computation are changed, but clipping logic is same.
        """
        clip_map = {
            "momentum_3": (-100, 100), "momentum_5": (-100, 100),

            "atr_normalized": (0, 10),
            "rolling_std_5": (0, 1000),
            "close_vs_range": (0, 1),
            "volatility_regime": (0, 10),
            "iv_skew": (-2, 2),
            "pcr_volume": (0, 5),
            "volume_spike": (0, 10), "oi_spike": (0, 10),
            "underlying_volatility_5": (0, 10),
            "implied_leverage": (0, 100),
        }

        for col, (low, high) in clip_map.items():
            if col in df.columns:
                df = df.with_columns(
                    pl.col(col).clip(lower_bound=low, upper_bound=high)
                )
        return df

    # ================================================================
    # STAGE 3.5: FRACTIONAL DIFFERENTIATION
    # ================================================================

    def _apply_fractional_differentiation(
        self,
        df: pl.DataFrame,
        partition_cols: list,
    ):
        fracdiff_cfg = FEATURE_CONFIG.get("fractional_differentiation", {})
        if not bool(fracdiff_cfg.get("enabled", False)):
            return df, []

        columns = [str(c) for c in (fracdiff_cfg.get("columns", []) or []) if str(c).strip()]
        d = float(fracdiff_cfg.get("d", 0.35))
        window = int(fracdiff_cfg.get("window", 20))
        suffix = str(fracdiff_cfg.get("suffix", "_fd"))

        available = [c for c in columns if c in df.columns]
        missing = [c for c in columns if c not in df.columns]
        if missing:
            logger.warning(f"FractionalDiff: columns not found: {missing}")

        if not available:
            return df, []

        logger.info(f"ⅆ Stage 3.5: Fractional Differentiation (d={d}, window={window})")
        logger.info(f"   Columns: {available}")

        time_col = "ts" if "ts" in df.columns else "date"
        weights = get_frac_diff_weights(d, window)
        new_cols = []

        df = df.with_columns(pl.arange(0, len(df), dtype=pl.Int64).alias("__fd_idx"))

        unique_keys = df.select(partition_cols).unique()
        for col in available:
            new_name = f"{col}{suffix}"
            result = np.full(len(df), np.nan, dtype=np.float64)

            for row in unique_keys.iter_rows(named=True):
                mask = None
                for pc in partition_cols:
                    val = row.get(pc)
                    cond = pl.col(pc).is_null() if val is None else (pl.col(pc) == val)
                    mask = cond if mask is None else (mask & cond)
                if mask is None:
                    continue
                group_df = df.filter(mask).sort(time_col)
                g_values = group_df[col].cast(pl.Float64).to_numpy()
                g_idxs = group_df["__fd_idx"].to_numpy()
                n = len(g_values)

                if n < window:
                    continue

                for i in range(window - 1, n):
                    chunk = g_values[i - window + 1 : i + 1]
                    if np.any(np.isnan(chunk)):
                        continue
                    result[int(g_idxs[i])] = float(np.dot(weights[::-1], chunk))

            df = df.with_columns(pl.Series(new_name, result))
            new_cols.append(new_name)
            valid = int(np.sum(~np.isnan(result)))
            logger.info(f"   ⅆ {col} → {new_name}: {valid:,}/{len(result):,} non-nan")

        df = df.drop("__fd_idx")
        return df, new_cols

    # ================================================================
    # STAGE 3.6: ORDER BOOK IMBALANCE
    # ================================================================

    def _apply_order_book_imbalance(self, df: pl.DataFrame, partition_cols: list) -> tuple:
        """
        Stage 3.6: Order Book Imbalance.
        
        Two OBI features:
          obi_dhan   — Dhan total_buy_qty/total_sell_qty imbalance (if columns exist)
          obi_proxy  — Volume-weighted price direction proxy (always computable)
        """
        obi_cfg = FEATURE_CONFIG.get("order_book_imbalance", {})
        if not obi_cfg.get("enabled", True):
            return df, []

        window = int(obi_cfg.get("obi_proxy_window", 5))
        new_cols = []
        n = len(df)

        # ── Dhan OBI: use total_buy_qty / total_sell_qty if columns exist ──
        has_tbq = "total_buy_qty" in df.columns and "total_sell_qty" in df.columns
        if has_tbq:
            buy = df["total_buy_qty"].cast(pl.Float64).to_numpy()
            sell = df["total_sell_qty"].cast(pl.Float64).to_numpy()
            obi_dhan = np.full(n, 0.0, dtype=np.float64)
            denom = buy + sell
            mask = denom > 1e-8
            obi_dhan[mask] = (buy[mask] - sell[mask]) / denom[mask]
            df = df.with_columns(pl.Series("obi_dhan", obi_dhan))
            valid = int(np.sum(mask))
            logger.info(f"   OBI Dhan: {valid:,}/{n:,} non-zero (Dhan depth available)")
        else:
            df = df.with_columns(pl.lit(0.0).alias("obi_dhan"))
            logger.info("   OBI Dhan: depth columns not available, using 0.0")
        new_cols.append("obi_dhan")

        # ── Volume proxy OBI: per-partition rolling computation ──
        time_col = "ts" if "ts" in df.columns else "date"
        df = df.with_columns(pl.arange(0, n, dtype=pl.Int64).alias("__obi_idx"))
        obi_proxy = np.full(n, np.nan, dtype=np.float64)

        unique_keys = df.select(partition_cols).unique()
        for row in unique_keys.iter_rows(named=True):
            mask = None
            for pc in partition_cols:
                val = row.get(pc)
                cond = pl.col(pc).is_null() if val is None else (pl.col(pc) == val)
                mask = cond if mask is None else (mask & cond)
            if mask is None:
                continue
            group_df = df.filter(mask).sort(time_col)
            g_close = group_df["close"].cast(pl.Float64).to_numpy()
            g_vol = group_df["vol"].cast(pl.Float64).to_numpy()
            g_idxs = group_df["__obi_idx"].to_numpy()

            gn = len(g_close)
            if gn < window + 1:
                continue

            price_dir = np.sign(np.diff(g_close))
            weighted = price_dir * g_vol[1:]

            for i in range(window, gn):
                chunk_w = weighted[i - window : i]
                chunk_v = g_vol[i - window + 1 : i + 1]
                total_v = np.sum(chunk_v)
                if total_v > 1e-8:
                    obi_proxy[int(g_idxs[i])] = np.sum(chunk_w) / total_v

        obi_proxy = np.nan_to_num(obi_proxy, nan=0.0)
        df = df.with_columns(pl.Series("obi_proxy", obi_proxy))
        df = df.drop("__obi_idx")
        new_cols.append("obi_proxy")
        return df, new_cols

    # ================================================================
    # FEATURE COMPUTATION - TRADING MODE ADAPTIVE
    # ================================================================

    def _compute_trend_core(self, df: pl.DataFrame, partition_cols: list) -> pl.DataFrame:
        """
        Trend core features - TRADING MODE ADAPTIVE.
        
        CHANGES v24.0:
          - Window sizes from ROLLING_WINDOWS (settings.py)
          - INTRADAY: [3, 5] for fast-moving patterns
          - WEEKLY: [5, 10] for established patterns
          - Feature names UNCHANGED for model compatibility
        
        RATIONALE: Adaptive windows match trading timeframes while
        maintaining feature contract (44 features, same names).
        """
        win_small = min(ROLLING_WINDOWS)
        win_large = max(ROLLING_WINDOWS)

        # Medium-term windows — mode-adaptive to prevent NaN for small partitions
        if MAX_ROLLING_WINDOW >= 10:  # WEEKLY mode
            sma_medium_win = 20
            momentum_medium_period = 10
        else:  # INTRADAY mode — scale to MAX_ROLLING_WINDOW
            sma_medium_win = MAX_ROLLING_WINDOW
            momentum_medium_period = MAX_ROLLING_WINDOW

        for win in [win_large]:
            df = df.with_columns(
                pl.col("close").rolling_mean(window_size=win, min_periods=win)
                  .over(partition_cols).alias(f"sma_{win}")
            )
        
        df = df.with_columns([
            pl.col(f"sma_{win_large}").alias("sma_9"),
        ])
        df = df.drop(f"sma_{win_large}")

        # Medium SMA — adaptive to mode
        df = df.with_columns(
            pl.col("close").rolling_mean(window_size=sma_medium_win, min_periods=sma_medium_win)
              .over(partition_cols).alias("sma_20")
        )

        for span in [win_small, win_large]:
            df = df.with_columns(
                pl.col("close").ewm_mean(span=span, adjust=False)
                  .over(partition_cols).alias(f"ema_{span}")
            )
        
        df = df.rename({f"ema_{win_small}": "ema_9", f"ema_{win_large}": "ema_21"})

        for period in [win_small, win_large]:
            df = df.with_columns(
                ((pl.col("close") / pl.col("close").shift(period).over(partition_cols)) - 1.0)
                .alias(f"momentum_{period}")
            )
        
        df = df.rename({f"momentum_{win_small}": "momentum_3", f"momentum_{win_large}": "momentum_5"})

        # Medium momentum — adaptive to mode
        df = df.with_columns(
            ((pl.col("close") / pl.col("close").shift(momentum_medium_period).over(partition_cols)) - 1.0)
            .alias("momentum_10")
        )

        sma_col = "sma_9"
        if sma_col in df.columns:
            slope_num = pl.col("close") - pl.col(sma_col)
            slope_denom = pl.col(sma_col).abs()
            df = df.with_columns(
                pl.when(slope_denom > 1e-8)
                  .then(slope_num / slope_denom)
                  .otherwise(pl.lit(0.0))
                  .alias(f"trend_strength_{win_large}")
            )
        
        df = df.with_columns(
            pl.col(f"trend_strength_{win_large}").alias("trend_strength_20"),
        )
        df = df.drop(f"trend_strength_{win_large}")

        return df

    def _compute_volatility_structure(self, df: pl.DataFrame, partition_cols: list) -> pl.DataFrame:
        """
        Volatility structure - TRADING MODE ADAPTIVE.
        
        CHANGES v24.0:
          - Window sizes from ROLLING_WINDOWS (settings.py)
          - INTRADAY: smaller windows for fast volatility changes
          - WEEKLY: larger windows for stable volatility patterns
        """
        win = max(ROLLING_WINDOWS)
        
        tr = pl.max_horizontal([
            pl.col("high") - pl.col("low"),
            (pl.col("high") - pl.col("close").shift(1).over(partition_cols)).abs(),
            (pl.col("low") - pl.col("close").shift(1).over(partition_cols)).abs(),
        ])
        df = df.with_columns(tr.alias("_tr"))

        atr = pl.col("_tr").rolling_mean(window_size=win, min_periods=win).over(partition_cols)
        df = df.with_columns([
            atr.alias("atr_5"),
            pl.when(pl.col("close").abs() > 1e-8)
              .then(atr / pl.col("close") * 100)
              .otherwise(pl.lit(0.0))
              .alias("atr_normalized"),
        ])

        df = df.with_columns(
            pl.col("close").rolling_std(window_size=win, min_periods=win)
              .over(partition_cols).alias("rolling_std_5")
        )

        hl_range = pl.col("high") - pl.col("low")
        df = df.with_columns([
            hl_range.alias("high_low_range"),
            pl.when(hl_range.abs() > 1e-8)
              .then((pl.col("close") - pl.col("low")) / hl_range)
              .otherwise(pl.lit(0.5))
              .alias("close_vs_range"),
        ])

        df = df.with_columns(
            (pl.col("rolling_std_5") / pl.col("close").abs()).alias("volatility_regime")
        )

        df = df.with_columns(
            ((pl.col("high") - pl.col("low")) / pl.col("close").abs()).alias("intraday_volatility")
        )

        df = df.drop("_tr")
        return df

    def _compute_obv_layer(self, df: pl.DataFrame, partition_cols: list) -> pl.DataFrame:
        """
        OBV layer - TRADING MODE ADAPTIVE.
        
        CHANGES v24.0:
          - Window sizes from ROLLING_WINDOWS (settings.py)
          - OBV MA: Uses max(ROLLING_WINDOWS)
          - OBV slope: Uses min(ROLLING_WINDOWS)

        FIX v21.1: Materialize _price_change and _pct_change as actual DataFrame
        columns BEFORE using them inside .cum_sum().over(). Polars raises
        "window expression not allowed in aggregation" when a .over() expression
        is embedded inside another .over() call. Materializing breaks the nesting.
        """
        win_small = min(ROLLING_WINDOWS)
        win_large = max(ROLLING_WINDOWS)
        
        df = df.with_columns(
            (pl.col("close") - pl.col("close").shift(1).over(partition_cols))
            .alias("_price_change")
        )

        signed_volume = (
            pl.when(pl.col("_price_change") > 0).then(pl.col("vol"))
              .when(pl.col("_price_change") < 0).then(-pl.col("vol"))
              .otherwise(pl.lit(0.0))
        )

        obv = signed_volume.cum_sum().over(partition_cols)
        df = df.with_columns(obv.alias("_obv_raw"))

        df = df.with_columns(
            pl.col("_obv_raw").rolling_mean(window_size=win_large, min_periods=win_large)
              .over(partition_cols).alias("obv_5")
        )

        obv_prev = pl.col("_obv_raw").shift(win_small).over(partition_cols)
        df = df.with_columns(
            (pl.col("_obv_raw") - obv_prev).alias("obv_slope_3")
        )

        df = df.with_columns(
            (pl.col("_price_change") * pl.col("vol")).alias("force_index")
        )

        distance_moved = (pl.col("high") + pl.col("low")) / 2 - \
                        (pl.col("high").shift(1).over(partition_cols) + pl.col("low").shift(1).over(partition_cols)) / 2
        box_ratio = pl.when(pl.col("vol") > 1e-8).then(
            pl.col("vol") / (pl.col("high") - pl.col("low"))
        ).otherwise(pl.lit(0.0))
        
        df = df.with_columns(
            pl.when(box_ratio.abs() > 1e-8)
              .then(distance_moved / box_ratio)
              .otherwise(pl.lit(0.0))
              .alias("ease_of_movement")
        )

        df = df.with_columns(
            pl.when(pl.col("close").shift(1).over(partition_cols).abs() > 1e-8)
              .then(
                  (pl.col("close") - pl.col("close").shift(1).over(partition_cols)) /
                  pl.col("close").shift(1).over(partition_cols)
              )
              .otherwise(pl.lit(0.0))
              .alias("_pct_change")
        )

        vpt = (pl.col("_pct_change") * pl.col("vol")).cum_sum().over(partition_cols)
        df = df.with_columns(vpt.alias("volume_price_trend"))

        df = df.drop(["_obv_raw", "_price_change", "_pct_change"])
        return df

    def _compute_ce_pe_intelligence(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        CE/PE intelligence - UNCHANGED (no rolling windows).
        
        These features don't use rolling windows, so they're compatible with
        adaptive mode as-is.
        """
        if "iv" in df.columns:
            iv_partition = [
                "symbol",
                "final_expiry" if "final_expiry" in df.columns else "expiry_date",
                "option_type",
            ]
            df = df.with_columns([
                pl.when(pl.col("option_type") == "CE")
                  .then(pl.col("iv"))
                  .otherwise(pl.lit(None))
                  .alias("_iv_ce"),
                pl.when(pl.col("option_type") == "PE")
                  .then(pl.col("iv"))
                  .otherwise(pl.lit(None))
                  .alias("_iv_pe"),
            ])

            # Past-only expanding moments (shifted by 1 row) to prevent look-ahead leakage.
            df = df.with_columns([
                pl.col("_iv_ce").is_not_null().cast(pl.Float64).cum_sum().shift(1).over(iv_partition).alias("__iv_ce_count_prev"),
                pl.col("_iv_ce").cum_sum().shift(1).over(iv_partition).alias("__iv_ce_sum_prev"),
                (pl.col("_iv_ce") * pl.col("_iv_ce")).cum_sum().shift(1).over(iv_partition).alias("__iv_ce_sum2_prev"),
                pl.col("_iv_pe").is_not_null().cast(pl.Float64).cum_sum().shift(1).over(iv_partition).alias("__iv_pe_count_prev"),
                pl.col("_iv_pe").cum_sum().shift(1).over(iv_partition).alias("__iv_pe_sum_prev"),
                (pl.col("_iv_pe") * pl.col("_iv_pe")).cum_sum().shift(1).over(iv_partition).alias("__iv_pe_sum2_prev"),
            ])

            df = df.with_columns([
                pl.when(pl.col("__iv_ce_count_prev") > 0)
                  .then(pl.col("__iv_ce_sum_prev") / pl.col("__iv_ce_count_prev"))
                  .otherwise(pl.lit(None))
                  .alias("__iv_ce_mean_prev"),
                pl.when(pl.col("__iv_ce_count_prev") > 1)
                  .then(
                      (
                          (pl.col("__iv_ce_sum2_prev") / pl.col("__iv_ce_count_prev"))
                          - (
                              (pl.col("__iv_ce_sum_prev") / pl.col("__iv_ce_count_prev"))
                              * (pl.col("__iv_ce_sum_prev") / pl.col("__iv_ce_count_prev"))
                          )
                      ).clip(lower_bound=0.0).sqrt()
                  )
                  .otherwise(pl.lit(None))
                  .alias("__iv_ce_std_prev"),
                pl.when(pl.col("__iv_pe_count_prev") > 0)
                  .then(pl.col("__iv_pe_sum_prev") / pl.col("__iv_pe_count_prev"))
                  .otherwise(pl.lit(None))
                  .alias("__iv_pe_mean_prev"),
                pl.when(pl.col("__iv_pe_count_prev") > 1)
                  .then(
                      (
                          (pl.col("__iv_pe_sum2_prev") / pl.col("__iv_pe_count_prev"))
                          - (
                              (pl.col("__iv_pe_sum_prev") / pl.col("__iv_pe_count_prev"))
                              * (pl.col("__iv_pe_sum_prev") / pl.col("__iv_pe_count_prev"))
                          )
                      ).clip(lower_bound=0.0).sqrt()
                  )
                  .otherwise(pl.lit(None))
                  .alias("__iv_pe_std_prev"),
            ])

            df = df.with_columns([
                pl.when(
                    (pl.col("__iv_ce_count_prev") > 1)
                    & (pl.col("__iv_ce_std_prev").abs() > 1e-8)
                ).then(
                    (pl.col("_iv_ce") - pl.col("__iv_ce_mean_prev")) / pl.col("__iv_ce_std_prev")
                ).otherwise(pl.lit(0.0)).fill_null(0.0).alias("iv_rank_ce"),
                pl.when(
                    (pl.col("__iv_pe_count_prev") > 1)
                    & (pl.col("__iv_pe_std_prev").abs() > 1e-8)
                ).then(
                    (pl.col("_iv_pe") - pl.col("__iv_pe_mean_prev")) / pl.col("__iv_pe_std_prev")
                ).otherwise(pl.lit(0.0)).fill_null(0.0).alias("iv_rank_pe"),
            ])

            # IV Percentile (0-100) from z-score via normal CDF approximation:
            #   percentile = 0.5 * (1 + erf(z / sqrt(2))) * 100
            # Using tanh approximation: erf(x) ≈ tanh(0.9*x), accurate within ~2%
            _z2p = 0.5 * 0.7071 * 0.9  # 0.5 * (1/sqrt(2)) * 0.9
            df = df.with_columns([
                ((0.5 + 0.5 * (pl.col("iv_rank_ce") * _z2p * 2.0).tanh()) * 100.0).alias("iv_percentile_ce"),
                ((0.5 + 0.5 * (pl.col("iv_rank_pe") * _z2p * 2.0).tanh()) * 100.0).alias("iv_percentile_pe"),
            ])
            
            df = df.with_columns(
                (pl.col("_iv_ce") - pl.col("_iv_pe")).alias("iv_skew")
            )
            
            df = df.drop([
                "_iv_ce", "_iv_pe",
                "__iv_ce_count_prev", "__iv_ce_sum_prev", "__iv_ce_sum2_prev",
                "__iv_pe_count_prev", "__iv_pe_sum_prev", "__iv_pe_sum2_prev",
                "__iv_ce_mean_prev", "__iv_ce_std_prev",
                "__iv_pe_mean_prev", "__iv_pe_std_prev",
            ])
        else:
            df = df.with_columns([
                pl.lit(0.0).alias("iv_rank_ce"),
                pl.lit(0.0).alias("iv_rank_pe"),
                pl.lit(0.0).alias("iv_percentile_ce"),
                pl.lit(0.0).alias("iv_percentile_pe"),
                pl.lit(0.0).alias("iv_skew"),
            ])

        pcr_partition = [
            "symbol",
            "final_expiry" if "final_expiry" in df.columns else "expiry_date",
            "date",
        ]
        df = df.with_columns([
            pl.when(pl.col("option_type") == "PE").then(pl.col("vol")).otherwise(pl.lit(0.0)).alias("_pe_vol"),
            pl.when(pl.col("option_type") == "CE").then(pl.col("vol")).otherwise(pl.lit(0.0)).alias("_ce_vol"),
            pl.when(pl.col("option_type") == "PE").then(pl.col("oi")).otherwise(pl.lit(0.0)).alias("_pe_oi"),
            pl.when(pl.col("option_type") == "CE").then(pl.col("oi")).otherwise(pl.lit(0.0)).alias("_ce_oi"),
        ])
        
        pe_vol_sum = pl.col("_pe_vol").sum().over(pcr_partition)
        ce_vol_sum = pl.col("_ce_vol").sum().over(pcr_partition)
        pe_oi_sum = pl.col("_pe_oi").sum().over(pcr_partition)
        ce_oi_sum = pl.col("_ce_oi").sum().over(pcr_partition)
        
        df = df.with_columns([
            pl.when(ce_vol_sum > 1e-8).then(
                pe_vol_sum / ce_vol_sum
            ).otherwise(pl.lit(1.0)).alias("pcr_volume"),
            pl.when(ce_oi_sum > 1e-8).then(
                pe_oi_sum / ce_oi_sum
            ).otherwise(pl.lit(1.0)).alias("pcr_oi"),
        ])
        
        df = df.drop(["_pe_vol", "_ce_vol", "_pe_oi", "_ce_oi"])
        return df

    def _compute_atm_otm_correlation(self, df: pl.DataFrame, time_col: str = "date") -> pl.DataFrame:
        """
        ATM/OTM correlation - TRADING MODE ADAPTIVE.
        
        CHANGES v24.0:
          - Uses max(ROLLING_WINDOWS) for correlation window
        """
        win = max(ROLLING_WINDOWS)
        
        if "atm_strike" not in df.columns:
            df = df.with_columns([
                pl.lit(0.0).alias("ce_atm_corr_5"),
                pl.lit(0.0).alias("pe_atm_corr_5"),
                pl.lit(0.0).alias("ce_otm_divergence"),
                pl.lit(0.0).alias("pe_otm_divergence"),
            ])
            return df

        atm_group_cols = ["symbol", "option_type", "expiry_date", str(time_col)]
        if str(time_col) not in df.columns:
            atm_group_cols = ["symbol", "option_type", "expiry_date", "date"]

        atm_close = (
            pl.when(pl.col("strike") == pl.col("atm_strike"))
            .then(pl.col("close"))
            .otherwise(pl.lit(None))
            .max()
            .over(atm_group_cols)
        )
        df = df.with_columns(atm_close.alias("_atm_close"))

        ce_mask = pl.col("option_type") == "CE"
        pe_mask = pl.col("option_type") == "PE"

        corr_expr = rolling_correlation(
            pl.col("close"),
            pl.col("_atm_close"),
            window_size=win,
            partition_cols=["symbol", "strike", "option_type", "expiry_date"],
        )
        atm_valid = pl.col("_atm_close").is_not_null() & (pl.col("_atm_close").abs() > 1e-8)
        df = df.with_columns([
            pl.when(ce_mask)
              .then(corr_expr)
              .otherwise(pl.lit(0.0))
              .fill_null(0.0)
              .fill_nan(0.0)
              .alias("ce_atm_corr_5"),
            pl.when(pe_mask)
              .then(corr_expr)
              .otherwise(pl.lit(0.0))
              .fill_null(0.0)
              .fill_nan(0.0)
              .alias("pe_atm_corr_5"),
        ])

        df = df.with_columns([
            pl.when((ce_mask) & atm_valid)
              .then((pl.col("close") - pl.col("_atm_close")) / pl.col("_atm_close"))
              .otherwise(pl.lit(0.0))
              .fill_null(0.0)
              .fill_nan(0.0)
              .alias("ce_otm_divergence"),
            pl.when((pe_mask) & atm_valid)
              .then((pl.col("close") - pl.col("_atm_close")) / pl.col("_atm_close"))
              .otherwise(pl.lit(0.0))
              .fill_null(0.0)
              .fill_nan(0.0)
              .alias("pe_otm_divergence"),
        ])

        df = df.drop("_atm_close")
        return df

    def _compute_volume_oi_mtf(self, df: pl.DataFrame, partition_cols: list) -> pl.DataFrame:
        """
        Volume/OI multi-timeframe - TRADING MODE ADAPTIVE.
        
        CHANGES v24.0:
          - Window sizes from ROLLING_WINDOWS (settings.py)
          - Spike detection: Uses min(ROLLING_WINDOWS)
          - Correlation: Uses max(ROLLING_WINDOWS)
        """
        win_small = min(ROLLING_WINDOWS)
        win_large = max(ROLLING_WINDOWS)
        
        vol_ma = pl.col("vol").rolling_mean(window_size=win_small, min_periods=win_small).over(partition_cols)
        df = df.with_columns(
            pl.when(vol_ma.abs() > 1e-8)
              .then(pl.col("vol") / vol_ma)
              .otherwise(pl.lit(1.0))
              .alias("volume_ma_ratio_3")
        )

        oi_ma = pl.col("oi").rolling_mean(window_size=win_small, min_periods=win_small).over(partition_cols)
        df = df.with_columns(
            pl.when(oi_ma.abs() > 1e-8)
              .then(pl.col("oi") / oi_ma)
              .otherwise(pl.lit(1.0))
              .alias("oi_ma_ratio_3")
        )

        vol_std = pl.col("vol").rolling_std(window_size=win_small, min_periods=win_small).over(partition_cols)
        df = df.with_columns(
            pl.when(vol_std.abs() > 1e-8)
              .then((pl.col("vol") - vol_ma) / vol_std)
              .otherwise(pl.lit(0.0))
              .alias("volume_spike")
        )

        oi_std = pl.col("oi").rolling_std(window_size=win_small, min_periods=win_small).over(partition_cols)
        df = df.with_columns(
            pl.when(oi_std.abs() > 1e-8)
              .then((pl.col("oi") - oi_ma) / oi_std)
              .otherwise(pl.lit(0.0))
              .alias("oi_spike")
        )

        vol_oi_corr = rolling_correlation(pl.col("vol"), pl.col("oi"), window_size=win_large, 
                                          partition_cols=partition_cols)
        df = df.with_columns(vol_oi_corr.alias("volume_oi_correlation_5"))

        if "oi_change" in df.columns:
            oi_change_safe_expr = pl.coalesce(
                [
                    pl.col("oi_change"),
                    (pl.col("oi") - pl.col("oi").shift(1).over(partition_cols)),
                    pl.lit(0.0),
                ]
            )
        else:
            oi_change_safe_expr = pl.col("oi") - pl.col("oi").shift(1).over(partition_cols)

        # Some providers leave oi_change sparsely populated for valid contracts.
        # Fallback to OI diff and zero-fill so this feature does not null-out
        # complete partitions in the final completeness filter.
        df = df.with_columns(
            oi_change_safe_expr
            .fill_null(0.0)
            .fill_nan(0.0)
            .alias("_oi_change_safe")
        )
        df = (
            df.with_columns(
                pl.col("_oi_change_safe")
                .rolling_mean(window_size=win_small, min_periods=win_small)
                .over(partition_cols)
                .fill_null(0.0)
                .fill_nan(0.0)
                .alias("oi_change_momentum")
            )
            .drop("_oi_change_safe")
        )

        return df

    def _compute_underlying_anchor(self, df: pl.DataFrame, partition_cols: list) -> pl.DataFrame:
        """
        Underlying anchor features - TRADING MODE ADAPTIVE.
        
        CHANGES v24.0:
          - Window sizes from ROLLING_WINDOWS (settings.py)
          - Uses max(ROLLING_WINDOWS) for volatility, trend, and beta
        """
        win = max(ROLLING_WINDOWS)
        
        if "underlying_price" in df.columns:
            underlying_prev = pl.col("underlying_price").shift(1).over(partition_cols)
            df = df.with_columns(
                pl.when(underlying_prev.abs() > 1e-8)
                  .then((pl.col("underlying_price") - underlying_prev) / underlying_prev)
                  .otherwise(pl.lit(0.0))
                  .alias("underlying_return_1d")
            )
        else:
            df = df.with_columns(pl.lit(0.0).alias("underlying_return_1d"))

        if "underlying_price" in df.columns:
            df = df.with_columns(
                pl.col("underlying_price").rolling_std(window_size=win, min_periods=win)
                  .over(partition_cols).alias("underlying_volatility_5")
            )
        else:
            df = df.with_columns(pl.lit(0.0).alias("underlying_volatility_5"))

        if "underlying_price" in df.columns:
            u_ma = pl.col("underlying_price").rolling_mean(window_size=win, min_periods=win).over(partition_cols)
            df = df.with_columns(
                pl.when(u_ma.abs() > 1e-8)
                  .then((pl.col("underlying_price") - u_ma) / u_ma)
                  .otherwise(pl.lit(0.0))
                  .alias("underlying_trend_5")
            )
        else:
            df = df.with_columns(pl.lit(0.0).alias("underlying_trend_5"))

        if "underlying_price" in df.columns:
            df = df.with_columns([
                (
                    (pl.col("close") - pl.col("close").shift(1).over(partition_cols)) /
                    pl.col("close").shift(1).over(partition_cols).clip(lower_bound=1e-8)
                ).alias("_option_ret"),
                (
                    (pl.col("underlying_price") - pl.col("underlying_price").shift(1).over(partition_cols)) /
                    pl.col("underlying_price").shift(1).over(partition_cols).clip(lower_bound=1e-8)
                ).alias("_underlying_ret"),
            ])
            beta = rolling_correlation(pl.col("_option_ret"), pl.col("_underlying_ret"),
                                       window_size=win, partition_cols=partition_cols)
            df = df.with_columns(beta.alias("option_underlying_beta_5"))
            df = df.drop(["_option_ret", "_underlying_ret"])
        else:
            df = df.with_columns(pl.lit(0.0).alias("option_underlying_beta_5"))

        if "moneyness" not in df.columns:
            if "underlying_price" in df.columns:
                df = df.with_columns(
                    (pl.col("strike") - pl.col("underlying_price")).alias("moneyness")
                )
            else:
                df = df.with_columns(pl.lit(0.0).alias("moneyness"))

        if "minutes_to_expiry" in df.columns:
            df = df.with_columns(
                (pl.col("minutes_to_expiry") / (30 * 24 * 60)).alias("time_to_expiry_norm")
            )
        else:
            df = df.with_columns(pl.lit(0.0).alias("time_to_expiry_norm"))

        if "underlying_price" in df.columns:
            df = df.with_columns(
                pl.when(pl.col("underlying_price").abs() > 1e-8)
                  .then(pl.col("strike") / pl.col("underlying_price"))
                  .otherwise(pl.lit(1.0))
                  .alias("strike_underlying_ratio")
            )
        else:
            df = df.with_columns(pl.lit(1.0).alias("strike_underlying_ratio"))

        if "underlying_price" in df.columns:
            df = df.with_columns(
                pl.when(pl.col("close").abs() > 1e-8)
                  .then(pl.col("underlying_price") / pl.col("close"))
                  .otherwise(pl.lit(1.0))
                  .alias("implied_leverage")
            )
        else:
            df = df.with_columns(pl.lit(1.0).alias("implied_leverage"))

        if "underlying_price" in df.columns:
            option_change = pl.col("close") - pl.col("close").shift(1).over(partition_cols)
            underlying_change = pl.col("underlying_price") - pl.col("underlying_price").shift(1).over(partition_cols)
            
            df = df.with_columns(
                pl.when(underlying_change.abs() > 1e-8)
                  .then(option_change / underlying_change)
                  .otherwise(pl.lit(0.0))
                  .alias("delta_proxy")
            )
        else:
            df = df.with_columns(pl.lit(0.0).alias("delta_proxy"))

        return df

    def _compute_intraday_rollup_features(self, df: pl.DataFrame, partition_cols: list) -> pl.DataFrame:
        """
        Add daily roll-up features; consumes precomputed roll-up columns when present.
        Falls back to deterministic approximations for pure EOD rows.
        Also exposes gap-open diagnostics as auxiliary columns (not part of
        model feature list unless explicitly opted-in by a caller).
        """
        day_partition = partition_cols + ["date"]

        if "late_day_momentum_4" in df.columns:
            late_expr = pl.col("late_day_momentum_4").cast(pl.Float64, strict=False)
        else:
            late_expr = (
                pl.when(pl.col("open").abs() > 1e-8)
                .then(((pl.col("close") / pl.col("open")) - 1.0) * 100.0)
                .otherwise(pl.lit(0.0))
            )

        if "intraday_volatility_15m" in df.columns:
            ivol_expr = pl.col("intraday_volatility_15m").cast(pl.Float64, strict=False)
        else:
            df = df.with_columns(pl.col("close").shift(1).over(day_partition).alias("_prev_close_in_day_rollup"))
            df = df.with_columns(
                pl.when(pl.col("_prev_close_in_day_rollup").abs() > 1e-8)
                .then((pl.col("close") / pl.col("_prev_close_in_day_rollup")) - 1.0)
                .otherwise(pl.lit(0.0))
                .alias("_ret_15m_rollup")
            )
            ivol_expr = pl.col("_ret_15m_rollup").std().over(day_partition)

        if "close_vwap_gap_15m" in df.columns:
            vwap_gap_expr = pl.col("close_vwap_gap_15m").cast(pl.Float64, strict=False)
        else:
            day_vwap = (
                pl.when(pl.col("vol").sum().over(day_partition).abs() > 1e-8)
                .then((pl.col("close") * pl.col("vol")).sum().over(day_partition) / pl.col("vol").sum().over(day_partition))
                .otherwise(pl.col("close").mean().over(day_partition))
            )
            vwap_gap_expr = (
                pl.when(day_vwap.abs() > 1e-8)
                .then(((pl.col("close") - day_vwap) / day_vwap) * 100.0)
                .otherwise(pl.lit(0.0))
            )

        df = df.with_columns(
            [
                pl.col("close").last().over(day_partition).alias("_day_close_for_rollup"),
                pl.col("open").first().over(day_partition).alias("_day_open_for_rollup"),
            ]
        )
        df = df.with_columns(
            pl.col("_day_close_for_rollup").shift(1).over(partition_cols).alias("_prev_day_close_for_rollup")
        )
        default_alignment = (
            pl.when(
                (_sign_expr(pl.col("_day_close_for_rollup") - pl.col("_day_open_for_rollup")) != 0)
                & (_sign_expr(pl.col("_day_close_for_rollup") - pl.col("_prev_day_close_for_rollup")) != 0)
                & (
                    _sign_expr(pl.col("_day_close_for_rollup") - pl.col("_day_open_for_rollup"))
                    == _sign_expr(pl.col("_day_close_for_rollup") - pl.col("_prev_day_close_for_rollup"))
                )
            )
            .then(pl.lit(1.0))
            .otherwise(pl.lit(0.0))
        )
        if "trend_alignment_15m_daily" in df.columns:
            trend_expr = pl.col("trend_alignment_15m_daily").cast(pl.Float64, strict=False)
        else:
            trend_expr = default_alignment

        if "gap_open_prev_close_pct" in df.columns:
            gap_pct_expr = pl.col("gap_open_prev_close_pct").cast(pl.Float64, strict=False)
        else:
            gap_pct_expr = (
                pl.when(pl.col("_prev_day_close_for_rollup").abs() > 1e-8)
                .then(
                    (
                        (pl.col("_day_open_for_rollup") - pl.col("_prev_day_close_for_rollup"))
                        / pl.col("_prev_day_close_for_rollup")
                    )
                    * 100.0
                )
                .otherwise(pl.lit(0.0))
            )
        if "gap_open_prev_close_abs_pct" in df.columns:
            gap_abs_expr = pl.col("gap_open_prev_close_abs_pct").cast(pl.Float64, strict=False)
        else:
            gap_abs_expr = gap_pct_expr.abs()
        if "gap_open_prev_close_dir" in df.columns:
            gap_dir_expr = pl.col("gap_open_prev_close_dir").cast(pl.Float64, strict=False)
        else:
            gap_dir_expr = _sign_expr(gap_pct_expr).cast(pl.Float64)

        df = df.with_columns(
            [
                late_expr.fill_null(0.0).fill_nan(0.0).alias("late_day_momentum_4"),
                ivol_expr.fill_null(0.0).fill_nan(0.0).alias("intraday_volatility_15m"),
                vwap_gap_expr.fill_null(0.0).fill_nan(0.0).alias("close_vwap_gap_15m"),
                trend_expr.fill_null(0.0).fill_nan(0.0).alias("trend_alignment_15m_daily"),
                gap_pct_expr.fill_null(0.0).fill_nan(0.0).alias("gap_open_prev_close_pct"),
                gap_abs_expr.fill_null(0.0).fill_nan(0.0).alias("gap_open_prev_close_abs_pct"),
                gap_dir_expr.fill_null(0.0).fill_nan(0.0).alias("gap_open_prev_close_dir"),
            ]
        )

        drop_cols = [
            c
            for c in (
                "_day_close_for_rollup",
                "_day_open_for_rollup",
                "_prev_day_close_for_rollup",
                "_prev_close_in_day_rollup",
                "_ret_15m_rollup",
            )
            if c in df.columns
        ]
        if drop_cols:
            df = df.drop(drop_cols)
        return df

    def _compute_oscillators(self, df: pl.DataFrame, partition_cols: list) -> pl.DataFrame:
        """
        Oscillator features: RSI_14, MACD histogram, IV change 1d.
        Added at medium windows to capture momentum/reversal signals
        that SMA-based features miss.
        """
        df = df.with_columns(
            (pl.col("close") - pl.col("close").shift(1).over(partition_cols))
            .alias("_rsi_delta")
        )
        df = df.with_columns(
            pl.when(pl.col("_rsi_delta") > 0).then(pl.col("_rsi_delta")).otherwise(0.0).alias("_rsi_gain"),
            pl.when(pl.col("_rsi_delta") < 0).then(-pl.col("_rsi_delta")).otherwise(0.0).alias("_rsi_loss"),
        )
        # RSI period — mode-adaptive: 14 for WEEKLY, MAX_ROLLING_WINDOW+2 for INTRADAY
        rsi_period = 14 if MAX_ROLLING_WINDOW >= 10 else MAX_ROLLING_WINDOW + 2
        df = df.with_columns(
            pl.col("_rsi_gain").rolling_mean(window_size=rsi_period, min_periods=rsi_period).over(partition_cols).alias("_rsi_avg_gain"),
            pl.col("_rsi_loss").rolling_mean(window_size=rsi_period, min_periods=rsi_period).over(partition_cols).alias("_rsi_avg_loss"),
        )
        df = df.with_columns(
            pl.when(pl.col("_rsi_avg_loss") > 1e-8)
            .then(pl.col("_rsi_avg_gain") / pl.col("_rsi_avg_loss"))
            .otherwise(100.0)
            .alias("_rsi_rs")
        )
        df = df.with_columns(
            (100.0 - (100.0 / (1.0 + pl.col("_rsi_rs"))))
            .fill_null(50.0).fill_nan(50.0)
            .alias("rsi_14")
        )
        df = df.drop(["_rsi_delta", "_rsi_gain", "_rsi_loss", "_rsi_avg_gain", "_rsi_avg_loss", "_rsi_rs"])

        # MACD histogram: (12-bar EMA - 26-bar EMA) - 9-bar signal line
        df = df.with_columns(
            pl.col("close").ewm_mean(span=12, adjust=False).over(partition_cols).alias("_ema_12"),
            pl.col("close").ewm_mean(span=26, adjust=False).over(partition_cols).alias("_ema_26"),
        )
        df = df.with_columns(
            (pl.col("_ema_12") - pl.col("_ema_26")).alias("_macd_line")
        )
        df = df.with_columns(
            pl.col("_macd_line").ewm_mean(span=9, adjust=False).over(partition_cols).alias("_macd_signal")
        )
        df = df.with_columns(
            (pl.col("_macd_line") - pl.col("_macd_signal"))
            .fill_null(0.0).fill_nan(0.0)
            .alias("macd_hist")
        )
        df = df.drop(["_ema_12", "_ema_26", "_macd_line", "_macd_signal"])

        # iv_change_1d: 1-day change in IV percentile (liquidity regime changes)
        if "iv_percentile_ce" in df.columns:
            day_partition = partition_cols + ["date"]
            df = df.with_columns(
                (pl.col("iv_percentile_ce") - pl.col("iv_percentile_ce").shift(1).over(day_partition))
                .fill_null(0.0).fill_nan(0.0)
                .alias("iv_change_1d")
            )
        else:
            df = df.with_columns(pl.lit(0.0).alias("iv_change_1d"))

        return df


# ── EXPORTS ───────────────────────────────────────────────────────────────────

__all__ = [
    "DataEngine",
    "DATA_ENGINE_VERSION",
    "MIN_EXPIRY_ROWS",
    "MAX_ROLLING_WINDOW",
    "MAX_OTM_DISTANCE",
    "MAX_DAYS_TO_EXPIRY",
]


if __name__ == "__main__":
    print("=" * 70)
    print(f"DataEngine {DATA_ENGINE_VERSION}")
    print("=" * 70)
    print(f"ROLLING_WINDOWS: {ROLLING_WINDOWS} (from settings.TRADING_MODE)")
    print(f"MAX_ROLLING_WINDOW: {MAX_ROLLING_WINDOW}")
    print(f"MIN_EXPIRY_ROWS: {MIN_EXPIRY_ROWS}")
    print(f"Mode-adaptive feature engineering enabled")
    print("=" * 70)
    print("Expected improvements:")
    print("  - INTRADAY: Fast patterns, [3,5] windows, 10 rows/expiry")
    print("  - WEEKLY: Stable patterns, [5,10] windows, 40 rows/expiry")
    print(f"  - Feature names unchanged ({N_DE_FEATURES} features preserved)")
    print("=" * 70)
