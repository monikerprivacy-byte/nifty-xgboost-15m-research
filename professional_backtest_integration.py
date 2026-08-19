"""
professional_backtest_integration.py - ARCHITECTURAL FIX v4.0
==============================================================
CRITICAL FIXES:
1. Loads model metadata for dynamic thresholds
2. Provides percentile-based threshold configs
3. Updated interface for new execution engine
4. Model output distribution analysis helpers

This integrates with the fixed execution engine that uses gain as confidence signal.
"""

import numpy as np
import polars as pl
from typing import Dict, Optional
from pathlib import Path
import sys
from loguru import logger
import json

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from professional_execution_engine import (
    ProfessionalExecutionEngine,
    BacktestEngine,
    BacktestResults,
    ThresholdConfig,
)
from settings import METADATA_PATH


def load_model_metadata() -> Optional[Dict]:
    """
    Load model output distribution metadata.
    """
    if not Path(METADATA_PATH).exists():
        logger.warning(f"Metadata not found at {METADATA_PATH}")
        return None
    
    with open(METADATA_PATH, 'r') as f:
        metadata = json.load(f)
    
    logger.info("Model metadata loaded:")
    logger.info(f"  Training timestamp: {metadata.get('timestamp')}")
    logger.info(f"  Forward window: {metadata.get('forward_window')}")
    
    return metadata


def analyze_model_outputs(metadata: Dict):
    """
    Print model output distribution analysis.
    """
    if not metadata:
        return
    
    outputs = metadata.get('model_outputs', {})
    
    print("\n" + "=" * 80)
    print("MODEL OUTPUT DISTRIBUTION ANALYSIS")
    print("=" * 80)
    
    for key, stats in outputs.items():
        print(f"\n{key}:")
        print(f"  Range: [{stats['min']:.3f} → {stats['max']:.3f}]")
        print(f"  Mean:  {stats['mean']:.3f}")
        print(f"  Std:   {stats['std']:.3f}")
        print(f"  P50:   {stats['p50']:.3f}")
    
    print("\n" + "=" * 80)
    
    recs = metadata.get('threshold_recommendations', {})
    
    print("\nRECOMMENDED THRESHOLD MODES:")
    print("=" * 80)
    
    for mode, config in recs.items():
        print(f"\n{mode}:")
        print(f"  Direction Prob: ≥ {config['direction_prob']:.3f}")
        print(f"  Spike Prob:     ≥ {config['spike_prob']:.3f}")
        print(f"  Spike Score:    ≥ {config['spike_score']:.3f}")
        print(f"  Min Gain:       ≥ {config['min_gain']:.1f}%")
        print(f"  RR Ratio:       {config['rr_ratio']:.1f}:1")
    
    print("\n" + "=" * 80 + "\n")


def extract_required_features(df: pl.DataFrame) -> Dict[str, bool]:
    """
    Check which features are available in the dataframe.
    """
    required = {
        'date': 'date' in df.columns,
        'symbol': 'symbol' in df.columns,
        'option_type': 'option_type' in df.columns,
        'strike': 'strike' in df.columns,
        'close': 'close' in df.columns,
        'high': 'high' in df.columns,
        'low': 'low' in df.columns,
    }
    
    missing = [k for k, v in required.items() if not v]
    if missing:
        logger.warning(f"Missing features: {missing}")
    
    return required


def prepare_predictions_dict(
    gain_pred: np.ndarray,
    stop_pred: np.ndarray,
    dir_proba: np.ndarray,
    spike_proba: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Package model predictions into expected format.
    """
    spike_score = gain_pred / np.maximum(np.abs(stop_pred), 0.1)
    
    return {
        'predicted_gain': gain_pred,
        'predicted_stop': stop_pred,
        'direction_prob': dir_proba,
        'spike_prob': spike_proba,
        'spike_score': spike_score,
    }


def run_professional_backtest(
    val_df: pl.DataFrame,
    gain_predictions: np.ndarray,
    stop_predictions: np.ndarray,
    direction_proba: np.ndarray,
    spike_proba: np.ndarray,
    capital: float = 200_000,
    risk_per_trade_pct: float = 2.0,
    brokerage: float = 50.0,
    slippage_pct: float = 0.15,
    save_results: bool = True,
    threshold_mode: str = 'BALANCED',
    custom_threshold_config: Optional[ThresholdConfig] = None,
) -> BacktestResults:
    """
    Run professional backtest with percentile-based thresholds.
    
    Args:
        val_df: Validation dataframe with features
        gain_predictions: Predicted gains from XGBoost model
        stop_predictions: Predicted stops from XGBoost model
        direction_proba: Direction probabilities from XGBoost model
        spike_proba: Spike probabilities from XGBoost model
        capital: Starting capital
        risk_per_trade_pct: Risk per trade as % of capital
        brokerage: Fixed brokerage per trade
        slippage_pct: Slippage percentage (applied both ways)
        save_results: Whether to save results to JSON
        threshold_mode: 'AGGRESSIVE', 'BALANCED', or 'DEFENSIVE'
        custom_threshold_config: Optional custom threshold config
    
    Returns:
        BacktestResults with complete statistics
    """
    logger.info("=" * 80)
    logger.info("PROFESSIONAL BACKTEST INTEGRATION v4.0")
    logger.info("=" * 80)
    
    metadata = load_model_metadata()
    
    if metadata:
        analyze_model_outputs(metadata)
    
    feature_status = extract_required_features(val_df)
    logger.info(f"Feature availability: {sum(feature_status.values())}/{len(feature_status)} present")
    
    predictions = prepare_predictions_dict(
        gain_predictions,
        stop_predictions,
        direction_proba,
        spike_proba,
    )
    logger.info(f"Predictions prepared: {len(predictions['predicted_gain'])} samples")
    
    n_samples = len(val_df)
    for name, arr in predictions.items():
        if len(arr) != n_samples:
            raise ValueError(
                f"Prediction array '{name}' length ({len(arr)}) "
                f"doesn't match dataframe length ({n_samples})"
            )
    
    if custom_threshold_config:
        threshold_config = custom_threshold_config
        logger.info("Using custom threshold config")
    else:
        threshold_config = ThresholdConfig.from_mode(
            threshold_mode,
            metadata_path=METADATA_PATH if metadata else None
        )
        logger.info(f"Using {threshold_mode} threshold mode")
    
    execution = ProfessionalExecutionEngine(
        capital=capital,
        risk_per_trade_pct=risk_per_trade_pct,
        brokerage=brokerage,
        slippage_pct=slippage_pct,
        max_position_pct=25.0,
        threshold_config=threshold_config,
        metadata_path=METADATA_PATH if metadata else None,
    )
    
    backtest = BacktestEngine(execution)
    
    logger.info("Starting backtest simulation...")
    results = backtest.run_backtest(val_df, predictions)
    logger.info("Backtest complete!")
    
    results.print_summary()
    
    if save_results:
        output_dir = PROJECT_ROOT / "backtest_results"
        output_dir.mkdir(exist_ok=True)
        
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = output_dir / f"professional_backtest_{timestamp}.json"
        
        with open(output_file, 'w') as f:
            json.dump(results.to_dict(), f, indent=2)
        
        logger.info(f"Results saved to: {output_file}")
    
    return results


def run_backtest_from_trainer(
    trainer,
    val_df: pl.DataFrame,
    X_val_scaled: np.ndarray,
    gain_model,
    stop_model,
    dir_model,
    spike_model,
    **backtest_kwargs
) -> BacktestResults:
    """
    Convenience function to run backtest directly from trainer objects.
    """
    logger.info("Generating predictions from models...")
    
    gain_pred = gain_model.predict(X_val_scaled)
    stop_pred = np.minimum(stop_model.predict(X_val_scaled), -1.0)
    dir_proba = dir_model.predict_proba(X_val_scaled)[:, 1]
    spike_proba = spike_model.predict_proba(X_val_scaled)[:, 1]
    
    logger.info(f"Predictions generated for {len(gain_pred)} samples")
    logger.info(f"  Gain range: [{gain_pred.min():.2f}, {gain_pred.max():.2f}]%")
    logger.info(f"  Stop range: [{stop_pred.min():.2f}, {stop_pred.max():.2f}]%")
    logger.info(f"  Direction prob mean: {dir_proba.mean():.3f}")
    logger.info(f"  Spike prob mean: {spike_proba.mean():.3f}")
    
    return run_professional_backtest(
        val_df=val_df,
        gain_predictions=gain_pred,
        stop_predictions=stop_pred,
        direction_proba=dir_proba,
        spike_proba=spike_proba,
        **backtest_kwargs
    )


def estimate_pass_rate(
    predictions: Dict[str, np.ndarray],
    threshold_config: ThresholdConfig,
) -> Dict[str, float]:
    """
    Estimate signal pass rate with SEQUENTIAL logic.
    
    This correctly models the execution engine's filter cascade.
    """
    n = len(predictions['predicted_gain'])
    
    gain_pred = predictions['predicted_gain']
    stop_pred = predictions['predicted_stop']
    dir_prob = predictions['direction_prob']
    spike_prob = predictions['spike_prob']
    spike_score = predictions['spike_score']
    
    mask = np.ones(n, dtype=bool)
    
    filter_1 = dir_prob >= threshold_config.direction_prob
    mask &= filter_1
    pass_1 = mask.sum()
    
    filter_2 = spike_prob >= threshold_config.spike_prob
    mask &= filter_2
    pass_2 = mask.sum()
    
    filter_3 = spike_score >= threshold_config.spike_score
    mask &= filter_3
    pass_3 = mask.sum()
    
    filter_4 = gain_pred >= threshold_config.min_gain
    mask &= filter_4
    pass_4 = mask.sum()
    
    filter_5 = np.abs(stop_pred) <= threshold_config.max_stop_pct
    mask &= filter_5
    pass_5 = mask.sum()
    
    return {
        'total_samples': n,
        'after_direction': pass_1,
        'after_spike': pass_2,
        'after_score': pass_3,
        'after_min_gain': pass_4,
        'after_stop': pass_5,
        'final_pass_rate': pass_5 / n * 100,
        'rejection_breakdown': {
            'direction': n - pass_1,
            'spike': pass_1 - pass_2,
            'score': pass_2 - pass_3,
            'min_gain': pass_3 - pass_4,
            'stop': pass_4 - pass_5,
        },
    }


if __name__ == "__main__":
    """
    Example integration with XGBoost trainer.
    """
    
    print("\n" + "=" * 80)
    print("PROFESSIONAL BACKTEST INTEGRATION v4.0")
    print("=" * 80)
    print("""
ARCHITECTURAL FIX SUMMARY:
--------------------------

1. GAIN MODEL NOW PREDICTS FUTURE_MAX_RETURN
   - Forward window configurable (default 5 candles)
   - Realistic magnitude aligned with intraday options
   - No more gain/stop scale mismatch

2. EXECUTION LOGIC REDESIGNED
   - Gain prediction is CONFIDENCE SIGNAL only
   - RR enforcement uses predicted stop, NOT gain
   - No more structural impossibility (gain >= RR × stop)

3. PERCENTILE-BASED THRESHOLDS
   - Loaded from model metadata
   - Dynamic ranges based on actual model output
   - No more hardcoded unrealistic ranges

4. SEQUENTIAL FILTER LOGIC FIXED
   - Pass rate estimator models actual execution
   - Rejection breakdown shows filter cascade
   - No more independence assumption

THRESHOLD MODES:
----------------

AGGRESSIVE:
  - Direction Prob: ≥ 40th percentile
  - Spike Prob:     ≥ 35th percentile
  - Spike Score:    ≥ median
  - Min Gain:       ≥ 3.0%
  - RR Ratio:       1.3:1

BALANCED:
  - Direction Prob: ≥ 55th percentile
  - Spike Prob:     ≥ 50th percentile
  - Spike Score:    ≥ 60th percentile
  - Min Gain:       ≥ 4.0%
  - RR Ratio:       1.5:1

DEFENSIVE:
  - Direction Prob: ≥ 65th percentile
  - Spike Prob:     ≥ 60th percentile
  - Spike Score:    ≥ 75th percentile
  - Min Gain:       ≥ 5.0%
  - RR Ratio:       2.0:1

USAGE:
------

from trainer import XGBTrainer
from professional_backtest_integration import run_backtest_from_trainer

# Train models with new forward_window target
trainer = XGBTrainer(forward_window=5)
metrics = trainer.train()

# Load trained models
import joblib
gain_model = joblib.load("models/gain_model.json")
stop_model = joblib.load("models/stop_model.json")
dir_model = joblib.load("models/direction_model.json")
spike_model = joblib.load("models/spike_model.json")

# Get validation data
val_df = trainer.get_validation_dataframe()
X_val_scaled = trainer.get_validation_features()

# Run backtest with percentile-based thresholds
results = run_backtest_from_trainer(
    trainer=trainer,
    val_df=val_df,
    X_val_scaled=X_val_scaled,
    gain_model=gain_model,
    stop_model=stop_model,
    dir_model=dir_model,
    spike_model=spike_model,
    capital=200_000,
    threshold_mode='BALANCED',  # or 'AGGRESSIVE' or 'DEFENSIVE'
)

# Results automatically printed and saved
    """)
    print("=" * 80 + "\n")


__all__ = [
    'run_professional_backtest',
    'run_backtest_from_trainer',
    'extract_required_features',
    'prepare_predictions_dict',
    'load_model_metadata',
    'analyze_model_outputs',
    'estimate_pass_rate',
]
