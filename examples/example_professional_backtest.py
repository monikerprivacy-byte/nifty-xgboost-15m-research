"""
examples/example_professional_backtest.py - COMPLETE INTEGRATION EXAMPLE
========================================================================
Shows exactly how to integrate ProfessionalExecutionEngine
with your existing XGBoost training pipeline.

RUN THIS SCRIPT AFTER TRAINING YOUR MODELS:
    python examples/example_professional_backtest.py

NO MODIFICATIONS REQUIRED TO:
- trainer.py
- data_engine.py  
- flow_correlation_engine.py
- settings.py (except reading XGB_MODEL_PATHS)
"""

import sys
from pathlib import Path
import numpy as np
import polars as pl
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from professional_backtest_integration import (
    run_professional_backtest,
    run_backtest_from_trainer,
)

# If you have trainer.py available
try:
    from trainer import XGBTrainer
    TRAINER_AVAILABLE = True
except ImportError:
    logger.warning("trainer.py not in path - using mock example")
    TRAINER_AVAILABLE = False


def example_with_existing_trainer():
    """
    Example: Run backtest using existing trainer.
    
    This is the recommended workflow - train first, then backtest.
    """
    logger.info("=" * 80)
    logger.info("EXAMPLE: Professional Backtest with Existing Trainer")
    logger.info("=" * 80)
    
    # Step 1: Train models (or load existing)
    logger.info("\n[Step 1] Training XGBoost models...")
    trainer = XGBTrainer(
        forward_window=5,
        seq_len=20,
        val_split=0.2,
        mode="MTF_FLOW",  # Or your preferred mode
    )
    
    # Train and get metrics
    metrics = trainer.train()
    logger.info(f"Training complete: {metrics}")
    
    # Step 2: Load trained models
    logger.info("\n[Step 2] Loading trained models...")
    import joblib
    from xgboost import XGBRegressor, XGBClassifier
    
    from settings import XGB_MODEL_PATHS
    
    gain_model = XGBRegressor()
    gain_model.load_model(XGB_MODEL_PATHS["gain"])
    
    stop_model = XGBRegressor()
    stop_model.load_model(XGB_MODEL_PATHS["stop"])
    
    dir_model = XGBClassifier()
    dir_model.load_model(XGB_MODEL_PATHS["direction"])
    
    spike_model = XGBClassifier()
    spike_model.load_model(XGB_MODEL_PATHS["spike"])
    
    scaler = joblib.load(XGB_MODEL_PATHS["scaler"])
    
    logger.info("Models loaded successfully")
    
    # Step 3: Prepare validation data
    logger.info("\n[Step 3] Preparing validation data...")
    
    # You need to extract these from your trainer
    # This is a simplified example - adapt to your actual trainer API
    
    # Option A: If trainer exposes validation data
    if hasattr(trainer, 'get_validation_data'):
        val_df, X_val, y_val = trainer.get_validation_data()
        X_val_scaled = scaler.transform(X_val)
    
    # Option B: Re-run data preparation (what trainer.train() does internally)
    else:
        from data_engine import DataEngine
        from db_manager import DatabaseManager
        from settings import DB_TABLE_NAME
        
        db = DatabaseManager()
        data_engine = DataEngine(atm_range=5)
        
        # Load and engineer
        df_raw = db.execute_query(f"SELECT * FROM {DB_TABLE_NAME}")
        df_eng = data_engine.engineer_all_features(df_raw)
        
        # Add ATM features
        df_eng = trainer._add_atm_features(df_eng)
        
        # Prepare sequences (this gives you X, y_gain, y_stop, y_dir, y_spike, dates, etc.)
        X, y_gain, y_stop, y_dir, y_spike, fwd_mat, dates, symbols, types = \
            trainer._prepare_flat_sequences(df_eng)
        
        # Split (matching trainer's split)
        n_val = int(len(X) * 0.2)
        gap = 10
        split = len(X) - n_val - gap
        
        X_val = X[split+gap:]
        X_val_scaled = scaler.transform(X_val)
        
        # Get corresponding rows from df_eng for validation period
        # This requires matching dates - simplified here
        val_dates = dates[split+gap:]
        val_df = df_eng.filter(pl.col("date").is_in(val_dates))
    
    logger.info(f"Validation data: {len(X_val_scaled)} samples")
    
    # Step 4: Generate predictions
    logger.info("\n[Step 4] Generating predictions...")
    gain_pred = gain_model.predict(X_val_scaled)
    stop_pred = np.minimum(stop_model.predict(X_val_scaled), -1.0)
    dir_proba = dir_model.predict_proba(X_val_scaled)[:, 1]
    spike_proba = spike_model.predict_proba(X_val_scaled)[:, 1]
    
    logger.info(f"  Gain: [{gain_pred.min():.1f}, {gain_pred.max():.1f}]%")
    logger.info(f"  Stop: [{stop_pred.min():.1f}, {stop_pred.max():.1f}]%")
    logger.info(f"  Direction: {dir_proba.mean():.3f} avg")
    logger.info(f"  Spike: {spike_proba.mean():.3f} avg")
    
    # Step 5: Run professional backtest
    logger.info("\n[Step 5] Running professional backtest...")
    results = run_professional_backtest(
        val_df=val_df,
        gain_predictions=gain_pred,
        stop_predictions=stop_pred,
        direction_proba=dir_proba,
        spike_proba=spike_proba,
        capital=200_000,
        risk_per_trade_pct=2.0,
        brokerage=50.0,
        slippage_pct=0.15,
        save_results=True,
    )
    
    logger.info("\n[Step 6] Backtest complete!")
    logger.info(f"Total trades: {results.total_trades}")
    logger.info(f"Win rate: {results.win_rate*100:.1f}%")
    logger.info(f"Net P&L: ₹{results.total_net_pnl:,.0f}")
    logger.info(f"Expectancy: {results.expectancy:.2f}R")
    
    return results


def example_with_mock_data():
    """
    Example: Run backtest with mock data.
    
    Use this to understand the data structures without full training.
    """
    logger.info("=" * 80)
    logger.info("EXAMPLE: Professional Backtest with Mock Data")
    logger.info("=" * 80)
    logger.info("(This demonstrates the required data structure)")
    
    # Create mock validation dataframe
    n_samples = 1000
    
    val_df = pl.DataFrame({
        "date": pl.date_range(
            start=pl.date(2025, 1, 1),
            end=pl.date(2025, 1, 1).offset_by("1000d"),
            interval="1d",
            eager=True
        )[:n_samples],
        "symbol": ["NIFTY"] * n_samples,
        "option_type": ["CE" if i % 2 == 0 else "PE" for i in range(n_samples)],
        "strike": [24000.0 + (i % 10) * 50 for i in range(n_samples)],
        "close": [100.0 + np.random.randn() * 10 for i in range(n_samples)],
        
        # Flow features
        "ce_obv_momentum_5_z": np.random.randn(n_samples),
        "pe_obv_momentum_5_z": np.random.randn(n_samples),
        "oi_divergence": np.random.randn(n_samples) * 100,
        "ce_pe_return_correlation_5": np.random.uniform(-1, 1, n_samples),
        
        # Technical features
        "atr_normalized": np.random.uniform(1.0, 3.0, n_samples),
        "structure_distance_pct": np.random.uniform(1.0, 4.0, n_samples),
    })
    
    # Create mock predictions
    gain_predictions = np.random.uniform(-10, 40, n_samples)
    stop_predictions = np.random.uniform(-8, -1, n_samples)
    direction_proba = np.random.uniform(0.3, 0.9, n_samples)
    spike_proba = np.random.uniform(0.2, 0.8, n_samples)
    
    logger.info(f"Mock data created: {n_samples} samples")
    
    # Run backtest
    results = run_professional_backtest(
        val_df=val_df,
        gain_predictions=gain_predictions,
        stop_predictions=stop_predictions,
        direction_proba=direction_proba,
        spike_proba=spike_proba,
        capital=200_000,
        risk_per_trade_pct=2.0,
        brokerage=50.0,
        slippage_pct=0.15,
        save_results=False,
    )
    
    logger.info("\nMock backtest complete!")
    logger.info("(These are random results for demonstration)")
    
    return results


def analyze_entry_criteria():
    """
    Analyze how many signals pass each entry criterion.
    
    Useful for understanding why trades might be rejected.
    """
    logger.info("=" * 80)
    logger.info("ANALYSIS: Entry Criteria Breakdown")
    logger.info("=" * 80)
    
    # This would use real data in production
    n_samples = 10000
    
    # Simulate predictions
    direction_prob = np.random.uniform(0.3, 0.95, n_samples)
    spike_prob = np.random.uniform(0.2, 0.85, n_samples)
    spike_score = np.random.uniform(0.5, 3.0, n_samples)
    ce_pe_correlation = np.random.uniform(-0.8, 0.5, n_samples)
    
    # Flow metrics (CE example)
    ce_obv_momentum_z = np.random.randn(n_samples) * 2
    pe_obv_momentum_z = np.random.randn(n_samples) * 2
    oi_divergence = np.random.randn(n_samples) * 150
    
    # Stop and gain
    predicted_stop = np.random.uniform(-8, -0.5, n_samples)
    predicted_gain = np.random.uniform(-5, 50, n_samples)
    
    # Test each criterion
    pass_direction = direction_prob >= 0.65
    pass_spike_prob = spike_prob >= 0.55
    pass_spike_score = spike_score >= 1.8
    pass_correlation = ce_pe_correlation < -0.4
    pass_flow = (ce_obv_momentum_z > 1.5) & (pe_obv_momentum_z < -1.0) & (oi_divergence > 0)
    pass_stop = predicted_stop < 0
    pass_rr = predicted_gain >= (3 * np.abs(predicted_stop))
    
    pass_all = (pass_direction & pass_spike_prob & pass_spike_score & 
                pass_correlation & pass_flow & pass_stop & pass_rr)
    
    print("\nEntry Criteria Pass Rates:")
    print(f"{'Criterion':<30} {'Pass Rate':>12} {'Samples':>10}")
    print("-" * 54)
    print(f"{'1. Direction prob >= 0.65':<30} {pass_direction.mean()*100:>10.1f}% {pass_direction.sum():>10}")
    print(f"{'2. Spike prob >= 0.55':<30} {pass_spike_prob.mean()*100:>10.1f}% {pass_spike_prob.sum():>10}")
    print(f"{'3. Spike score >= 1.8':<30} {pass_spike_score.mean()*100:>10.1f}% {pass_spike_score.sum():>10}")
    print(f"{'4. Correlation < -0.4':<30} {pass_correlation.mean()*100:>10.1f}% {pass_correlation.sum():>10}")
    print(f"{'5. Flow confirmation':<30} {pass_flow.mean()*100:>10.1f}% {pass_flow.sum():>10}")
    print(f"{'6. Stop < 0':<30} {pass_stop.mean()*100:>10.1f}% {pass_stop.sum():>10}")
    print(f"{'7. 1:3 R:R enforcement':<30} {pass_rr.mean()*100:>10.1f}% {pass_rr.sum():>10}")
    print("-" * 54)
    print(f"{'ALL CRITERIA':<30} {pass_all.mean()*100:>10.1f}% {pass_all.sum():>10}")
    print()
    
    logger.info(f"With these parameters, {pass_all.mean()*100:.1f}% of signals would generate trades")
    logger.info("Adjust thresholds in settings.py if pass rate is too low/high")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main execution."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Professional 1:3 Risk-Reward Backtest Example"
    )
    parser.add_argument(
        "--mode",
        choices=["trainer", "mock", "analysis"],
        default="mock",
        help="Execution mode: trainer (requires trained models), mock (demo), or analysis"
    )
    
    args = parser.parse_args()
    
    if args.mode == "trainer":
        if not TRAINER_AVAILABLE:
            logger.error("trainer.py not available. Use --mode mock instead.")
            sys.exit(1)
        results = example_with_existing_trainer()
        
    elif args.mode == "mock":
        results = example_with_mock_data()
        
    elif args.mode == "analysis":
        analyze_entry_criteria()
        return
    
    # Print final summary
    print("\n" + "=" * 80)
    print("INTEGRATION SUMMARY")
    print("=" * 80)
    print("""
The professional execution engine is now integrated!

KEY FEATURES IMPLEMENTED:
✓ Hybrid flow-based entry (5 conditions + flow confirmation)
✓ Risk-based position sizing (2% capital per trade)
✓ Professional stop calculation (min of 3 methods)
✓ 1:3 risk-reward enforcement
✓ Dynamic exits (correlation flip, OBV reversal, time)
✓ Trailing stop after 1:3 target
✓ Realistic slippage (0.15% both ways) + brokerage (₹50)
✓ Comprehensive backtest statistics

NEXT STEPS:
1. Train your XGBoost models using trainer.py
2. Run this script with --mode trainer
3. Analyze results and adjust thresholds if needed
4. Integrate into your live trading system

FILES CREATED:
- professional_execution_engine.py (core engine)
- professional_backtest_integration.py (integration layer)
- examples/example_professional_backtest.py (this file)

NO CHANGES REQUIRED TO:
- trainer.py
- data_engine.py
- flow_correlation_engine.py
- Existing training pipeline

The system is ready for production testing!
    """)
    print("=" * 80)


if __name__ == "__main__":
    main()
