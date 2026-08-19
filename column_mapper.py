"""
column_mapper.py - PRODUCTION FIXED
========================================
CRITICAL FIXES APPLIED:

1. ✅ Options detection via OptnTp (CE/PE) - NOT instrument_type
2. ✅ Symbol-universe filter is configurable (ALL_FNO by default)
3. ✅ Comprehensive logging at every stage
4. ✅ EMF format compatibility (TckrSymb, OptnTp, etc.)
5. ✅ Symbol normalization (strip + uppercase)
"""

import polars as pl
from loguru import logger
import json
from pathlib import Path

from settings import CUSTOM_SYMBOL_UNIVERSE, SYMBOL_UNIVERSE_MODE


def _load_gateway_runtime_symbols() -> list[str]:
    """
    Prefer live gateway's current symbol basket so EOD bhavcopy follows
    the same runtime selection as live/data-center sync.
    """
    cfg_path = Path(__file__).resolve().parent / "data" / "live_gateway_config.json"
    if not cfg_path.exists():
        return []

    try:
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    merged: list[str] = []
    for key in ("symbols", "long_term_seed_symbols"):
        raw = payload.get(key)
        if not isinstance(raw, list):
            continue
        for s in raw:
            sym = str(s).strip().upper()
            if sym:
                merged.append(sym)

    # Stable de-dup preserving order.
    out: list[str] = []
    seen: set[str] = set()
    for sym in merged:
        if sym in seen:
            continue
        seen.add(sym)
        out.append(sym)
    return out


class ColumnMapper:
    """
    Production-grade column mapper for NSE Bhavcopy data
    Supports both OLD and NEW EMF formats
    """

    REQUIRED_COLUMNS = [
        "date",
        "symbol",
        "strike",
        "option_type",
        "open",
        "high",
        "low",
        "close",
        "vol",
        "oi",
        "expiry_date",
        "underlying_price",  # NEW - Required for ATM calculation
    ]

    def __init__(self):
        runtime_symbols = _load_gateway_runtime_symbols()
        mode = str(SYMBOL_UNIVERSE_MODE or "").strip().upper()
        custom = [
            str(s).strip().upper()
            for s in (CUSTOM_SYMBOL_UNIVERSE or [])
            if str(s).strip()
        ]
        if runtime_symbols:
            self.target_symbols = set(runtime_symbols)
            self.symbol_filter_mode = "LIVE_GATEWAY_CONFIG"
        elif mode == "CUSTOM_LIST" and custom:
            self.target_symbols = set(custom)
            self.symbol_filter_mode = "CUSTOM_LIST"
        else:
            self.target_symbols = set()
            self.symbol_filter_mode = "ALL_FNO"

        logger.info("=" * 60)
        logger.info("✅ ColumnMapper INITIALIZED - CE/PE Detection Active")
        logger.info(f"🎯 Symbol mode: {self.symbol_filter_mode}")
        if self.target_symbols:
            logger.info(f"🎯 Custom symbols: {sorted(self.target_symbols)}")
        logger.info("=" * 60)

        # Comprehensive column mapping for both formats
        self.COLUMN_MAP = {
            # ===== NEW EMF FORMAT (2024-2026) =====
            "TradDt": "date",
            "BizDt": "date",
            "TckrSymb": "symbol",
            "StrkPric": "strike",
            "OptnTp": "option_type",           # THIS is how we detect options (CE/PE)
            "OpnPric": "open",
            "HghPric": "high",
            "LwPric": "low",
            "ClsPric": "close",
            "TtlTradgVol": "vol",
            "OpnIntrst": "oi",
            "ChngInOpnIntrst": "oi_change",
            "XpryDt": "expiry_date",
            "FininstrmActlXpryDt": "expiry_date",
            "UndrlygPric": "underlying_price",  # CRITICAL for ATM calculation
            
            # ===== OLD FORMAT (Legacy) =====
            "TIMESTAMP": "date",
            "SYMBOL": "symbol",
            "STRIKE_PR": "strike",
            "OPTION_TYP": "option_type",
            "OPEN": "open",
            "HIGH": "high",
            "LOW": "low",
            "CLOSE": "close",
            "CONTRACTS": "vol",
            "OPEN_INT": "oi",
            "EXPIRY_DT": "expiry_date",
            "UNDERLYING": "underlying_price",
        }

    def map_columns(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Main mapping pipeline with comprehensive logging
        """
        logger.info("🔥 STARTING COLUMN MAPPING")
        logger.info(f"📊 Input shape: {df.shape}")
        logger.info(f"📋 Raw columns: {df.columns}")
        
        # Step 1: Rename columns
        df = self._rename_columns(df)
        
        # Step 2: Normalize symbol column
        df = self._normalize_symbol(df)
        
        # Step 3: Filter options only (CE/PE)
        df = self._filter_options_only(df)
        
        # Step 4: Filter symbol universe (all F&O by default)
        df = self._filter_target_symbols(df)
        
        # Step 5: Add missing columns with defaults
        df = self._add_missing_columns(df)
        
        logger.info("=" * 60)
        logger.info(f"✅ MAPPING COMPLETE - Final shape: {df.shape}")
        logger.info("=" * 60)
        
        return df

    def _rename_columns(self, df: pl.DataFrame) -> pl.DataFrame:
        """Safe column renaming with duplicate handling"""
        logger.info("🔄 Renaming columns...")
        
        rename_map = {}
        seen_targets = set()

        for col in df.columns:
            if col in self.COLUMN_MAP:
                target = self.COLUMN_MAP[col]
                
                # Handle duplicates by appending _dup
                if target in seen_targets:
                    rename_map[col] = target + "_dup"
                else:
                    rename_map[col] = target
                    seen_targets.add(target)

        if rename_map:
            df = df.rename(rename_map)
            logger.info(f"✅ Renamed {len(rename_map)} columns")
        else:
            logger.warning("⚠️ No columns matched mapping dictionary")

        # Remove duplicate columns (keep first occurrence)
        final_cols = []
        seen_base = set()

        for col in df.columns:
            base = col.replace("_dup", "")
            if base not in seen_base:
                final_cols.append(col)
                seen_base.add(base)

        df = df.select(final_cols)
        df = df.rename({c: c.replace("_dup", "") for c in df.columns})

        logger.info(f"📤 Mapped columns: {df.columns}")
        return df

    def _normalize_symbol(self, df: pl.DataFrame) -> pl.DataFrame:
        """Normalize symbol: strip whitespace + uppercase"""
        if "symbol" not in df.columns:
            logger.error("❌ 'symbol' column missing after mapping!")
            raise ValueError("Symbol column not found")

        logger.info("🔧 Normalizing symbols...")
        
        df = df.with_columns(
            pl.col("symbol")
            .cast(pl.Utf8)
            .str.strip_chars()
            .str.to_uppercase()
        )

        # Log unique symbols BEFORE filtering
        unique_symbols = df.select("symbol").unique().sort("symbol")
        logger.info(f"📊 Unique symbols found (before filter): {unique_symbols.height}")
        logger.info(f"📋 Symbol list:\n{unique_symbols}")

        return df

    def _filter_options_only(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        CRITICAL FIX: Detect options using OptnTp column (CE/PE)
        NOT using FinInstrmTp (which is "IDO" for index options)
        """
        if "option_type" not in df.columns:
            logger.error("❌ 'option_type' column missing!")
            raise ValueError("option_type column required for filtering")

        logger.info("🧹 Filtering OPTIONS ONLY (CE/PE)...")
        
        before = len(df)

        # CRITICAL: Only keep CE and PE
        df = df.filter(
            pl.col("option_type")
            .cast(pl.Utf8)
            .str.strip_chars()
            .str.to_uppercase()
            .is_in(["CE", "PE"])
        )

        removed = before - len(df)
        logger.info(f"🗑️ Removed {removed:,} non-option rows")
        logger.info(f"✅ Kept {len(df):,} option rows (CE/PE only)")

        if len(df) == 0:
            logger.error("❌ NO OPTIONS FOUND! Check OptnTp column in source data.")
            raise ValueError("No CE/PE options found in dataset")

        return df

    def _filter_target_symbols(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Filter symbols only when CUSTOM_LIST mode is active.
        ALL_FNO mode keeps every CE/PE symbol.
        """
        if not self.target_symbols:
            logger.info("🎯 Symbol filter mode ALL_FNO — keeping all CE/PE symbols")
            symbol_counts = df.group_by("symbol").agg(pl.count().alias("count"))
            logger.info(f"📊 Symbol distribution:\n{symbol_counts}")
            return df

        logger.info("🎯 Applying CUSTOM_LIST symbol filter...")
        logger.info(f"📋 Target symbols: {sorted(self.target_symbols)}")

        before = len(df)

        df = df.filter(
            pl.col("symbol").is_in(list(self.target_symbols))
        )

        removed = before - len(df)
        logger.info(f"🗑️ Removed {removed:,} rows (non-target symbols)")
        logger.info(f"✅ Kept {len(df):,} rows from target symbols")

        if len(df) == 0:
            logger.error("❌ NO TARGET SYMBOLS FOUND!")
            logger.error(f"Expected: {sorted(self.target_symbols)}")
            raise ValueError("No target symbols in dataset")

        # Log final symbol distribution
        symbol_counts = df.group_by("symbol").agg(pl.count().alias("count"))
        logger.info(f"📊 Final symbol distribution:\n{symbol_counts}")

        return df

    def _add_missing_columns(self, df: pl.DataFrame) -> pl.DataFrame:
        """Add missing required columns with safe defaults"""
        logger.info("🔧 Checking for missing columns...")
        
        # Add oi_change if missing
        if "oi_change" not in df.columns:
            logger.info("➕ Adding 'oi_change' column (default: 0.0)")
            df = df.with_columns(pl.lit(0.0).alias("oi_change"))

        # Add underlying_price if missing using strike fallback for historical files.
        if "underlying_price" not in df.columns:
            logger.warning("⚠️ 'underlying_price' column missing - using strike as fallback")
            if "strike" in df.columns:
                df = df.with_columns(
                    pl.col("strike").cast(pl.Float64, strict=False).alias("underlying_price")
                )
            else:
                df = df.with_columns(pl.lit(None).cast(pl.Float64).alias("underlying_price"))

        return df

    def validate_dataframe(self, df: pl.DataFrame) -> bool:
        """
        Validate that all required columns exist
        """
        logger.info("🔍 Validating final DataFrame...")
        
        missing = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]

        if missing:
            logger.error(f"❌ VALIDATION FAILED - Missing columns: {missing}")
            return False

        logger.info("✅ All required columns present")
        
        # Additional validation checks
        if df.height == 0:
            logger.error("❌ DataFrame is EMPTY after filtering!")
            return False
        
        # Check for null underlying_price (critical for ATM)
        null_underlying = df.filter(
            pl.col("underlying_price").is_null() | 
            (pl.col("underlying_price") == 0.0)
        ).height
        
        if null_underlying > 0:
            logger.warning(f"⚠️ {null_underlying} rows have NULL/ZERO underlying_price - processor will repair where possible")

        logger.info(f"✅ Validation PASSED - {df.height:,} valid rows")
        return True


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("✅ PRODUCTION ColumnMapper - CE/PE Detection + Configurable Universe")
    print("=" * 60)
    
    # Create test DataFrame (EMF format)
    # NOTE: test harness uses plain string dates (safe across Polars versions)
    test_df = pl.DataFrame({
        "TradDt": ["2026-02-10"] * 6,
        "TckrSymb": ["NIFTY", "NIFTY", "BANKNIFTY", "BANKNIFTY", "RELIANCE", "TCS"],
        "StrkPric": [21800.0, 21800.0, 45000.0, 45000.0, 2800.0, 3500.0],
        "OptnTp": ["CE", "PE", "CE", "PE", "CE", "PE"],
        "OpnPric": [100.0] * 6,
        "HghPric": [110.0] * 6,
        "LwPric": [90.0] * 6,
        "ClsPric": [105.0] * 6,
        "TtlTradgVol": [1000.0] * 6,
        "OpnIntrst": [50000.0] * 6,
        "XpryDt": ["2026-02-25"] * 6,
        "UndrlygPric": [21850.0, 21850.0, 45123.0, 45123.0, 2815.0, 3520.0],
    })
    
    mapper = ColumnMapper()
    result = mapper.map_columns(test_df)
    
    print(f"\n✅ Mapping successful!")
    print(f"📊 Output shape: {result.shape}")
    print(f"\n📋 Output columns: {result.columns}")
    print(f"\n📄 Sample data:\n{result}")
    
    # Validate
    is_valid = mapper.validate_dataframe(result)
    print(f"\n🔍 Validation: {'✅ PASSED' if is_valid else '❌ FAILED'}")
