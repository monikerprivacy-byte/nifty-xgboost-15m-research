"""
atm_utils.py - ATM Strike & Moneyness Calculation
==================================================
PRODUCTION-GRADE ATM MODELING

Calculates:
1. ATM strike based on underlying price
2. Strike step for each index
3. Moneyness (strike - ATM)
4. Moneyness bucket (quantized moneyness)

This enables modeling relative to ATM instead of absolute strikes.
"""

import polars as pl
from loguru import logger
from typing import Dict

from settings import STRIKE_STEPS as CONFIGURED_STRIKE_STEPS


class ATMCalculator:
    """
    Calculate ATM strikes and moneyness buckets for options modeling
    """

    # Strike steps per index (official NSE)
    STRIKE_STEPS: Dict[str, float] = dict(CONFIGURED_STRIKE_STEPS)

    def __init__(self, atm_range: int = 5):
        """
        Args:
            atm_range: Number of strikes to keep above/below ATM
                      Default: 5 (keeps ATM ±5 strikes = 11 total strikes)
        """
        self.atm_range = atm_range
        logger.info(f"✅ ATMCalculator initialized - Range: ±{atm_range} strikes from ATM")

    def add_atm_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Add ATM-related features to DataFrame

        Required columns:
            - symbol
            - strike
            - underlying_price

        Added columns:
            - strike_step
            - atm_strike
            - moneyness (strike - atm_strike)
            - moneyness_bucket (quantized moneyness)

        Returns:
            DataFrame with ATM features added
        """
        logger.info("🎯 Calculating ATM features...")

        # Validate required columns
        required = ["symbol", "strike", "underlying_price"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Add strike_step column
        df = self._add_strike_step(df)

        # Calculate ATM strike
        df = self._calculate_atm_strike(df)

        # Calculate moneyness
        df = self._calculate_moneyness(df)

        # Create moneyness buckets
        df = self._create_moneyness_buckets(df)

        # Filter to ATM range
        df = self._filter_atm_range(df)

        logger.info("✅ ATM features calculated successfully")
        return df

    def _add_strike_step(self, df: pl.DataFrame) -> pl.DataFrame:
        """Add strike_step column based on inferred per-symbol strike ladder."""
        fallback_step_expr = pl.lit(1.0)
        for symbol, step in self.STRIKE_STEPS.items():
            fallback_step_expr = pl.when(pl.col("symbol") == symbol).then(float(step)).otherwise(fallback_step_expr)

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

        df = (
            df.join(step_map, on="symbol", how="left")
            .with_columns(
                pl.when(pl.col("_step_inferred").is_not_null() & (pl.col("_step_inferred") > 0))
                .then(pl.col("_step_inferred"))
                .otherwise(fallback_step_expr)
                .alias("strike_step")
            )
            .drop("_step_inferred")
        )

        logger.info(f"✅ Added strike_step column")
        return df

    def _calculate_atm_strike(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Calculate ATM strike using formula:
        ATM = round(underlying_price / strike_step) * strike_step
        """
        
        df = df.with_columns(
            (
                (pl.col("underlying_price") / pl.col("strike_step")).round(0) * 
                pl.col("strike_step")
            ).alias("atm_strike")
        )

        # Log sample ATM calculations
        sample = df.select(["symbol", "underlying_price", "strike_step", "atm_strike"]) \
                   .unique() \
                   .head(10)
        
        logger.info(f"📊 Sample ATM calculations:\n{sample}")

        return df

    def _calculate_moneyness(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Calculate moneyness = strike - atm_strike
        
        Positive = OTM for CE / ITM for PE
        Negative = ITM for CE / OTM for PE
        Zero = ATM
        """
        
        df = df.with_columns(
            (pl.col("strike") - pl.col("atm_strike")).alias("moneyness")
        )

        logger.info("✅ Calculated moneyness (strike - ATM)")
        return df

    def _create_moneyness_buckets(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Create quantized moneyness buckets
        
        bucket = round(moneyness / strike_step)
        
        Examples (NIFTY, step=50):
            strike=21800, ATM=21850 → moneyness=-50 → bucket=-1
            strike=21850, ATM=21850 → moneyness=0   → bucket=0 (ATM)
            strike=21900, ATM=21850 → moneyness=+50 → bucket=+1
        """
        
        df = df.with_columns(
            (pl.col("moneyness") / pl.col("strike_step")).round(0).cast(pl.Int32)
            .alias("moneyness_bucket")
        )

        # Log bucket distribution
        bucket_dist = df.group_by("moneyness_bucket").agg(
            pl.count().alias("count")
        ).sort("moneyness_bucket")

        logger.info(f"📊 Moneyness bucket distribution:\n{bucket_dist}")

        return df

    def _filter_atm_range(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Keep only strikes within ±atm_range buckets from ATM
        
        Example: atm_range=5 → keep buckets -5 to +5 (11 buckets total)
        """
        
        before = len(df)

        df = df.filter(
            (pl.col("moneyness_bucket") >= -self.atm_range) &
            (pl.col("moneyness_bucket") <= self.atm_range)
        )

        removed = before - len(df)

        logger.info(f"🧹 Filtered to ATM ±{self.atm_range} strikes")
        logger.info(f"   Removed: {removed:,} rows")
        logger.info(f"   Kept: {len(df):,} rows")

        return df

    def get_grouping_columns(self) -> list:
        """
        Return columns for grouping in time series modeling
        
        CRITICAL: Group by moneyness_bucket NOT strike
        This allows modeling relative to ATM across time
        """
        return ["symbol", "option_type", "expiry_date", "moneyness_bucket"]


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def validate_atm_features(df: pl.DataFrame) -> bool:
    """
    Validate that ATM features are correctly calculated
    """
    logger.info("🔍 Validating ATM features...")

    required = [
        "strike_step", "atm_strike", "moneyness", "moneyness_bucket"
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.error(f"❌ Missing ATM columns: {missing}")
        return False

    # Check for nulls
    for col in required:
        null_count = df.filter(pl.col(col).is_null()).height
        if null_count > 0:
            logger.error(f"❌ Column '{col}' has {null_count} null values")
            return False

    # Validate moneyness calculation
    invalid = df.filter(
        (pl.col("moneyness") - (pl.col("strike") - pl.col("atm_strike"))).abs() > 0.01
    ).height

    if invalid > 0:
        logger.error(f"❌ {invalid} rows have incorrect moneyness calculation")
        return False

    logger.info("✅ ATM features validation PASSED")
    return True


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("🎯 Testing ATM Calculator")
    print("=" * 60)

    # Create test data
    test_df = pl.DataFrame({
        "symbol": ["NIFTY"] * 11 + ["BANKNIFTY"] * 11,
        "strike": [21700.0, 21750.0, 21800.0, 21850.0, 21900.0, 21950.0, 22000.0,
                   22050.0, 22100.0, 22150.0, 22200.0] + 
                  [44800.0, 44900.0, 45000.0, 45100.0, 45200.0, 45300.0, 45400.0,
                   45500.0, 45600.0, 45700.0, 45800.0],
        "underlying_price": [21875.0] * 11 + [45234.0] * 11,
        "option_type": ["CE"] * 22,
        "expiry_date": ["2026-02-25"] * 22,
    })

    # Apply ATM calculation
    calc = ATMCalculator(atm_range=5)
    result = calc.add_atm_features(test_df)

    print(f"\n✅ ATM calculation complete")
    print(f"📊 Result shape: {result.shape}")
    print(f"\n📋 Columns: {result.columns}")
    print(f"\n📄 Sample data:\n{result.select(['symbol', 'strike', 'underlying_price', 'atm_strike', 'moneyness', 'moneyness_bucket'])}")

    # Validate
    is_valid = validate_atm_features(result)
    print(f"\n🔍 Validation: {'✅ PASSED' if is_valid else '❌ FAILED'}")

    # Show grouping columns
    print(f"\n📋 Grouping columns for modeling: {calc.get_grouping_columns()}")
