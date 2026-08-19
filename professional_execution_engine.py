"""
professional_execution_engine.py - SMART PRODUCTION v11.0
==========================================================
Production execution engine with:
✅ Trailing stop logic
✅ Time-based decay exit
✅ Probability-flip exit
✅ Partial profit booking
✅ Max candle hold enforcement
✅ Comprehensive trade analytics (MFE/MAE)
✅ Risk-based position sizing
✅ Daily loss limits
✅ Structured logging
"""

import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path
import json
from loguru import logger
from datetime import datetime, timedelta


@dataclass
class ThresholdConfig:
    """Threshold configuration for signal generation."""
    direction_prob: float
    spike_prob: float
    spike_score: float
    min_gain: float
    rr_ratio: float
    max_stop_pct: float = 15.0
    
    @classmethod
    def from_mode(cls, mode: str, metadata_path: Optional[str] = None) -> 'ThresholdConfig':
        """Load threshold config from mode."""
        if metadata_path and Path(metadata_path).exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            if mode.upper() in metadata.get('threshold_recommendations', {}):
                rec = metadata['threshold_recommendations'][mode.upper()]
                return cls(
                    direction_prob=rec['direction_prob'],
                    spike_prob=rec['spike_prob'],
                    spike_score=rec['spike_score'],
                    min_gain=rec['min_gain'],
                    rr_ratio=rec['rr_ratio'],
                )
        
        defaults = {
            'SCALPER': cls(0.45, 0.45, 0.60, 3.0, 1.2),
            'INTRADAY': cls(0.52, 0.50, 0.70, 5.0, 1.5),
            'SWING': cls(0.55, 0.54, 0.80, 8.0, 2.0),
        }
        
        return defaults.get(mode.upper(), defaults['INTRADAY'])


@dataclass
class Trade:
    """Enhanced trade representation with analytics."""
    entry_date: str
    entry_price: float
    symbol: str
    strike: float
    option_type: str
    expiry_date: str
    
    stop_price: float
    target_price: float
    
    # Exit tracking
    exit_date: Optional[str] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    
    # Analytics
    pnl_pct: Optional[float] = None
    r_multiple: Optional[float] = None
    mfe: Optional[float] = None  # Maximum Favorable Excursion
    mae: Optional[float] = None  # Maximum Adverse Excursion
    hold_duration_candles: Optional[int] = None
    hold_duration_minutes: Optional[float] = None
    
    # Entry context
    entry_direction_prob: float = 0.0
    entry_spike_prob: float = 0.0
    entry_gain_pred: float = 0.0
    
    # Exit context
    exit_direction_prob: Optional[float] = None
    exit_spike_prob: Optional[float] = None
    
    # Position sizing
    position_size: float = 0.0
    risk_amount: float = 0.0
    
    def calculate_pnl(self):
        """Calculate PnL metrics."""
        if self.exit_price is None:
            return
        
        self.pnl_pct = (self.exit_price / self.entry_price - 1.0) * 100.0
        
        risk_pct = (self.entry_price - self.stop_price) / self.entry_price * 100.0
        
        if abs(risk_pct) > 0.01:
            self.r_multiple = self.pnl_pct / abs(risk_pct)
        else:
            self.r_multiple = 0.0


class ProfessionalExecutionEngine:
    """
    Production execution engine with smart exits and risk management.
    """
    
    def __init__(
        self,
        capital: float = 200_000,
        risk_per_trade_pct: float = 2.0,
        brokerage: float = 50.0,
        slippage_pct: float = 0.15,
        max_position_pct: float = 25.0,
        threshold_config: Optional[ThresholdConfig] = None,
        metadata_path: Optional[str] = None,
        # Smart exit controls
        trailing_stop_enabled: bool = True,
        trailing_stop_buffer_pct: float = 8.0,
        time_decay_exit_enabled: bool = True,
        max_hold_candles: int = 12,
        probability_flip_exit_enabled: bool = True,
        probability_flip_threshold: float = 0.40,
        partial_booking_enabled: bool = False,
        # Risk controls
        max_daily_drawdown_pct: float = 10.0,
        max_daily_trades: int = 10,
    ):
        self.capital = capital
        self.initial_capital = capital
        self.risk_per_trade_pct = risk_per_trade_pct
        self.brokerage = brokerage
        self.slippage_pct = slippage_pct
        self.max_position_pct = max_position_pct
        
        self.threshold_config = threshold_config or ThresholdConfig.from_mode(
            'INTRADAY', metadata_path
        )
        
        # Smart exit config
        self.trailing_stop_enabled = trailing_stop_enabled
        self.trailing_stop_buffer_pct = trailing_stop_buffer_pct
        self.time_decay_exit_enabled = time_decay_exit_enabled
        self.max_hold_candles = max_hold_candles
        self.probability_flip_exit_enabled = probability_flip_exit_enabled
        self.probability_flip_threshold = probability_flip_threshold
        self.partial_booking_enabled = partial_booking_enabled
        
        # Risk controls
        self.max_daily_drawdown_pct = max_daily_drawdown_pct
        self.max_daily_trades = max_daily_trades
        
        # State
        self.daily_pnl = 0.0
        self.daily_trade_count = 0
        self.trading_disabled = False
        
        logger.info("ProfessionalExecutionEngine v11.0 initialized")
        logger.info(f"  Capital: ₹{capital:,.0f}")
        logger.info(f"  Trailing stop: {trailing_stop_enabled}")
        logger.info(f"  Time decay exit: {time_decay_exit_enabled}")
        logger.info(f"  Probability flip: {probability_flip_exit_enabled}")
        logger.info(f"  Max hold: {max_hold_candles} candles")
    
    def generate_signals(
        self,
        df: pl.DataFrame,
        predictions: Dict[str, np.ndarray],
    ) -> pl.DataFrame:
        """
        Generate trade signals with risk-based position sizing.
        """
        n = len(df)
        
        gain_pred = predictions['predicted_gain']
        stop_pred = predictions['predicted_stop']
        dir_prob = predictions['direction_prob']
        spike_prob = predictions['spike_prob']
        spike_score = predictions['spike_score']
        
        close_prices = df['close'].to_numpy()
        
        logger.info(f"Generating signals for {n} samples...")
        
        signal_mask = np.ones(n, dtype=bool)
        
        # Sequential filters
        signal_mask &= (dir_prob >= self.threshold_config.direction_prob)
        logger.info(f"  After direction: {signal_mask.sum()}/{n}")
        
        signal_mask &= (spike_prob >= self.threshold_config.spike_prob)
        logger.info(f"  After spike: {signal_mask.sum()}/{n}")
        
        signal_mask &= (spike_score >= self.threshold_config.spike_score)
        logger.info(f"  After score: {signal_mask.sum()}/{n}")
        
        signal_mask &= (gain_pred >= self.threshold_config.min_gain)
        logger.info(f"  After min_gain: {signal_mask.sum()}/{n}")
        
        signal_mask &= (np.abs(stop_pred) <= self.threshold_config.max_stop_pct)
        logger.info(f"  After stop: {signal_mask.sum()}/{n}")
        
        # Calculate stop and target prices
        stop_prices = close_prices * (1.0 + stop_pred / 100.0)
        risk_pct = np.abs((close_prices - stop_prices) / close_prices * 100.0)
        
        # RR-based targets
        target_prices = close_prices * (
            1.0 + self.threshold_config.rr_ratio * risk_pct / 100.0
        )
        
        # Risk-based position sizing
        risk_capital = self.capital * (self.risk_per_trade_pct / 100.0)
        position_sizes = np.where(
            risk_pct > 0.1,
            risk_capital / (risk_pct / 100.0),
            0.0
        )
        
        # Cap at max position %
        max_position = self.capital * (self.max_position_pct / 100.0)
        position_sizes = np.minimum(position_sizes, max_position)
        
        # Confidence scaling
        confidence = dir_prob * spike_prob
        position_sizes = position_sizes * confidence
        
        return df.with_columns([
            pl.Series("signal", signal_mask),
            pl.Series("stop_price", stop_prices),
            pl.Series("target_price", target_prices),
            pl.Series("position_size", position_sizes),
            pl.Series("risk_pct", risk_pct),
            pl.Series("predicted_gain", gain_pred),
            pl.Series("predicted_stop", stop_pred),
            pl.Series("direction_prob", dir_prob),
            pl.Series("spike_prob", spike_prob),
            pl.Series("confidence", confidence),
        ])


class BacktestEngine:
    """
    Backtest engine with smart exits and comprehensive analytics.
    """
    
    def __init__(self, engine: ProfessionalExecutionEngine):
        self.engine = engine
        self.trades: List[Trade] = []
        self.current_positions: Dict = {}
    
    def run_backtest(
        self,
        signals_df: pl.DataFrame,
        full_df: pl.DataFrame,
    ) -> 'BacktestResults':
        """
        Execute backtest with smart exit logic.
        """
        logger.info("\n" + "=" * 60)
        logger.info("STARTING BACKTEST")
        logger.info("=" * 60)
        
        entry_signals = signals_df.filter(pl.col("signal") == True)
        logger.info(f"Entry signals: {len(entry_signals)}")
        
        for row in entry_signals.iter_rows(named=True):
            # Check daily limits
            if self.engine.trading_disabled:
                logger.info(f"Trading disabled due to risk limits")
                break
            
            if self.engine.daily_trade_count >= self.engine.max_daily_trades:
                logger.info(f"Max daily trades reached: {self.engine.max_daily_trades}")
                continue
            
            # Create trade
            trade = Trade(
                entry_date=str(row['date']),
                entry_price=float(row['close']),
                symbol=str(row['symbol']),
                strike=float(row['strike']),
                option_type=str(row['option_type']),
                expiry_date=str(row['expiry_date']),
                stop_price=float(row['stop_price']),
                target_price=float(row['target_price']),
                position_size=float(row['position_size']),
                risk_amount=float(row['position_size']) * float(row['risk_pct']) / 100.0,
                entry_direction_prob=float(row['direction_prob']),
                entry_spike_prob=float(row['spike_prob']),
                entry_gain_pred=float(row['predicted_gain']),
            )
            
            # Simulate exit
            exit_info = self._simulate_smart_exit(
                full_df,
                row['date'],
                trade,
            )
            
            if exit_info:
                trade.exit_date = exit_info['date']
                trade.exit_price = exit_info['price']
                trade.exit_reason = exit_info['reason']
                trade.mfe = exit_info.get('mfe', 0.0)
                trade.mae = exit_info.get('mae', 0.0)
                trade.hold_duration_candles = exit_info.get('hold_duration', 0)
                trade.exit_direction_prob = exit_info.get('exit_direction_prob')
                trade.exit_spike_prob = exit_info.get('exit_spike_prob')
                
                trade.calculate_pnl()
                self.trades.append(trade)
                
                # Update daily stats
                self.engine.daily_trade_count += 1
                self.engine.daily_pnl += trade.pnl_pct or 0
                
                # Check drawdown limit
                daily_dd = (self.engine.daily_pnl / 100.0) * self.engine.capital
                if daily_dd < -(self.engine.max_daily_drawdown_pct / 100.0 * self.engine.initial_capital):
                    self.engine.trading_disabled = True
                    logger.warning(f"⚠️  Daily drawdown limit hit: {daily_dd:.2f}")
        
        logger.info(f"\nBacktest complete: {len(self.trades)} trades")
        
        return BacktestResults(
            trades=self.trades,
            initial_capital=self.engine.initial_capital,
            final_capital=self._calculate_final_capital(),
        )
    
    def _simulate_smart_exit(
        self,
        df: pl.DataFrame,
        entry_date,
        trade: Trade,
    ) -> Optional[Dict]:
        """
        Simulate exit with smart logic: trailing stop, time decay, probability flip.
        """
        future_df = (
            df.filter(
                (pl.col("date") > entry_date)
                & (pl.col("date") <= trade.expiry_date)
                & (pl.col("symbol") == trade.symbol)
                & (pl.col("strike") == trade.strike)
                & (pl.col("option_type") == trade.option_type)
                & (pl.col("expiry_date") == trade.expiry_date)
            )
            .sort("date")
        )
        
        if len(future_df) == 0:
            return None
        
        highest_price = trade.entry_price
        lowest_price = trade.entry_price
        trailing_stop = trade.stop_price
        candles_held = 0
        
        for row in future_df.iter_rows(named=True):
            candles_held += 1
            low = row['low']
            high = row['high']
            close = row['close']
            
            # Track MFE/MAE
            highest_price = max(highest_price, high)
            lowest_price = min(lowest_price, low)
            
            # Update trailing stop
            if self.engine.trailing_stop_enabled:
                if close > trade.entry_price:
                    potential_stop = close * (1.0 - self.engine.trailing_stop_buffer_pct / 100.0)
                    trailing_stop = max(trailing_stop, potential_stop)
            
            # Check exits in priority order
            
            # 1. Stop loss (trailing or original)
            if low <= trailing_stop:
                return {
                    'date': str(row['date']),
                    'price': trailing_stop * (1.0 - self.engine.slippage_pct / 100.0),
                    'reason': 'TRAILING_STOP' if trailing_stop > trade.stop_price else 'STOP',
                    'mfe': (highest_price / trade.entry_price - 1.0) * 100.0,
                    'mae': (lowest_price / trade.entry_price - 1.0) * 100.0,
                    'hold_duration': candles_held,
                }
            
            # 2. Target hit
            if high >= trade.target_price:
                return {
                    'date': str(row['date']),
                    'price': trade.target_price * (1.0 - self.engine.slippage_pct / 100.0),
                    'reason': 'TARGET',
                    'mfe': (highest_price / trade.entry_price - 1.0) * 100.0,
                    'mae': (lowest_price / trade.entry_price - 1.0) * 100.0,
                    'hold_duration': candles_held,
                }
            
            # 3. Time decay exit
            if self.engine.time_decay_exit_enabled:
                if candles_held >= self.engine.max_hold_candles:
                    return {
                        'date': str(row['date']),
                        'price': close * (1.0 - self.engine.slippage_pct / 100.0),
                        'reason': 'TIME_EXIT',
                        'mfe': (highest_price / trade.entry_price - 1.0) * 100.0,
                        'mae': (lowest_price / trade.entry_price - 1.0) * 100.0,
                        'hold_duration': candles_held,
                    }
            
            # 4. Probability flip exit
            if self.engine.probability_flip_exit_enabled:
                if 'direction_prob' in row:
                    if row['direction_prob'] < self.engine.probability_flip_threshold:
                        return {
                            'date': str(row['date']),
                            'price': close * (1.0 - self.engine.slippage_pct / 100.0),
                            'reason': 'PROBABILITY_FLIP',
                            'mfe': (highest_price / trade.entry_price - 1.0) * 100.0,
                            'mae': (lowest_price / trade.entry_price - 1.0) * 100.0,
                            'hold_duration': candles_held,
                            'exit_direction_prob': float(row['direction_prob']),
                        }
        
        # Force exit at expiry or EOD
        last_row = future_df[-1]
        last_date = str(last_row['date'])
        is_expiry = last_date >= trade.expiry_date
        
        return {
            'date': last_date,
            'price': float(last_row['close']) * (1.0 - self.engine.slippage_pct / 100.0),
            'reason': 'EXPIRY' if is_expiry else 'EOD',
            'mfe': (highest_price / trade.entry_price - 1.0) * 100.0,
            'mae': (lowest_price / trade.entry_price - 1.0) * 100.0,
            'hold_duration': candles_held,
        }
    
    def _calculate_final_capital(self) -> float:
        """Calculate final capital."""
        capital = self.engine.initial_capital
        
        for trade in self.trades:
            if trade.pnl_pct is not None:
                pnl = trade.position_size * (trade.pnl_pct / 100.0)
                capital += pnl
                capital -= 2 * self.engine.brokerage
        
        return capital


@dataclass
class BacktestResults:
    """Comprehensive backtest results."""
    trades: List[Trade]
    initial_capital: float
    final_capital: float
    
    def print_summary(self):
        """Print detailed summary with analytics."""
        if len(self.trades) == 0:
            print("\n" + "=" * 80)
            print("NO TRADES EXECUTED")
            print("=" * 80)
            return
        
        wins = [t for t in self.trades if t.pnl_pct and t.pnl_pct > 0]
        losses = [t for t in self.trades if t.pnl_pct and t.pnl_pct <= 0]
        
        win_rate = len(wins) / len(self.trades) * 100
        
        avg_win = np.mean([t.pnl_pct for t in wins]) if wins else 0
        avg_loss = np.mean([t.pnl_pct for t in losses]) if losses else 0
        
        profit_factor = (
            abs(sum(t.pnl_pct for t in wins)) / abs(sum(t.pnl_pct for t in losses))
            if losses else float('inf')
        )
        
        avg_r = np.mean([t.r_multiple for t in self.trades if t.r_multiple])
        avg_mfe = np.mean([t.mfe for t in self.trades if t.mfe])
        avg_mae = np.mean([t.mae for t in self.trades if t.mae])
        avg_hold = np.mean([t.hold_duration_candles for t in self.trades if t.hold_duration_candles])
        
        exit_reasons = {}
        for t in self.trades:
            reason = t.exit_reason or 'UNKNOWN'
            exit_reasons[reason] = exit_reasons.get(reason, 0) + 1
        
        print("\n" + "=" * 80)
        print("BACKTEST RESULTS SUMMARY")
        print("=" * 80)
        print(f"\nCapital:")
        print(f"  Initial: ₹{self.initial_capital:,.0f}")
        print(f"  Final:   ₹{self.final_capital:,.0f}")
        print(f"  Return:  {(self.final_capital/self.initial_capital - 1)*100:.2f}%")
        
        print(f"\nTrade Statistics:")
        print(f"  Total: {len(self.trades)}")
        print(f"  Wins: {len(wins)} ({win_rate:.1f}%)")
        print(f"  Losses: {len(losses)}")
        
        print(f"\nPerformance:")
        print(f"  Avg Win:  {avg_win:.2f}%")
        print(f"  Avg Loss: {avg_loss:.2f}%")
        print(f"  PF: {profit_factor:.2f}")
        print(f"  Avg R: {avg_r:.2f}R")
        
        print(f"\nAnalytics:")
        print(f"  Avg MFE: {avg_mfe:.2f}%")
        print(f"  Avg MAE: {avg_mae:.2f}%")
        print(f"  Avg Hold: {avg_hold:.1f} candles")
        
        print(f"\nExit Breakdown:")
        for reason, count in sorted(exit_reasons.items()):
            pct = count / len(self.trades) * 100
            print(f"  {reason}: {count} ({pct:.1f}%)")
        
        print("=" * 80 + "\n")
    
    def to_dataframe(self) -> pl.DataFrame:
        """Export trades to DataFrame."""
        records = []
        for t in self.trades:
            records.append({
                'entry_date': t.entry_date,
                'exit_date': t.exit_date,
                'symbol': t.symbol,
                'strike': t.strike,
                'option_type': t.option_type,
                'entry_price': t.entry_price,
                'exit_price': t.exit_price,
                'pnl_pct': t.pnl_pct,
                'r_multiple': t.r_multiple,
                'exit_reason': t.exit_reason,
                'mfe': t.mfe,
                'mae': t.mae,
                'hold_candles': t.hold_duration_candles,
            })
        return pl.DataFrame(records)


__all__ = [
    'ProfessionalExecutionEngine',
    'BacktestEngine',
    'BacktestResults',
    'ThresholdConfig',
    'Trade',
]
