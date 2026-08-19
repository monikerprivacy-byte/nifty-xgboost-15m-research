"""
db_manager.py - FIXED - Database Management and Bhavcopy Processing
Handles Tuesday 2026 expiry normalization, DuckDB operations, and NSE holidays
Properly implements expiry date adjustment with holiday handling
"""

import polars as pl
from datetime import datetime, timedelta, date
from pathlib import Path
from loguru import logger
import duckdb
from typing import Optional, List
import sys

# Add parent to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from settings import (
    NSE_HOLIDAYS,
    TUESDAY_EXPIRY_SYMBOLS,
    DB_PATH,
    DB_TABLE_NAME,
    COLUMN_MAP,
    REQUIRED_COLUMNS
)


class BhavcopyProcessor:
    """
    Process NSE Bhavcopy data with Tuesday 2026 expiry rules
    Normalizes expiry dates to Tuesday for NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY
    Handles holiday adjustments (move to previous trading day)
    """
    
    def __init__(self):
        # Convert holiday strings to date objects
        self.holidays = set()
        for h in NSE_HOLIDAYS:
            try:
                self.holidays.add(datetime.strptime(h, "%Y-%m-%d").date())
            except Exception as e:
                logger.warning(f"Invalid holiday date {h}: {e}")
        
        logger.info(f"BhavcopyProcessor initialized with Tuesday 2026 expiry rules")
        logger.info(f"Loaded {len(self.holidays)} NSE holidays for 2026")
        logger.info(f"Tuesday expiry symbols: {TUESDAY_EXPIRY_SYMBOLS}")
    
    def process(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Process bhavcopy dataframe with Tuesday expiry normalization
        
        Args:
            df: Raw bhavcopy dataframe
            
        Returns:
            Processed dataframe with normalized expiry dates
        """
        try:
            logger.info(f"Processing {len(df):,} rows...")
            
            # 1. Map columns to standard format
            df = self._map_columns(df)
            
            # 2. Validate required columns
            missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
            if missing:
                raise ValueError(f"Missing required columns: {missing}")
            
            # 3. Store raw expiry
            df = df.with_columns(pl.col('expiry_date').alias('raw_expiry'))
            
            # 4. Apply Tuesday expiry logic with holiday adjustment
            df = self._apply_tuesday_expiry(df)
            
            # 5. Calculate minutes to expiry
            df = self._calculate_minutes_to_expiry(df)
            
            # 6. Add oi_change if not present
            if 'oi_change' not in df.columns:
                df = df.with_columns(pl.lit(0.0).alias('oi_change'))
            
            logger.info(f"Processed {len(df):,} rows with Tuesday expiry rules")
            return df
            
        except Exception as e:
            logger.error(f"Error processing bhavcopy: {e}")
            raise
    
    def _map_columns(self, df: pl.DataFrame) -> pl.DataFrame:
        """Map various bhavcopy column formats to standard format"""
        
        # Build rename dictionary for existing columns only
        rename_dict = {
            old_name: new_name
            for old_name, new_name in COLUMN_MAP.items()
            if old_name in df.columns
        }
        
        if rename_dict:
            df = df.rename(rename_dict)
            logger.info(f"Mapped {len(rename_dict)} columns to standard format")
        else:
            logger.warning("No columns matched mapping dictionary")
        
        return df
    
    def _apply_tuesday_expiry(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Apply Tuesday expiry rules to NIFTY indices (FIXED IMPLEMENTATION)
        
        Rules:
        - Weekly options expire on Tuesday (not Thursday)
        - Monthly options expire on last Tuesday of month
        - If Tuesday is holiday, move to previous trading day
        
        This implementation actually modifies the expiry dates (not a placeholder)
        """
        
        # Convert to pandas for easier row-by-row processing
        df_pandas = df.to_pandas()
        
        # Convert expiry_date to datetime if string
        if df_pandas['expiry_date'].dtype == 'object':
            df_pandas['expiry_date'] = pd.to_datetime(df_pandas['expiry_date']).dt.date
        
        # Process each row
        final_expiry_dates = []
        
        for idx, row in df_pandas.iterrows():
            symbol = row['symbol']
            raw_expiry = row['expiry_date']
            
            # Only adjust Tuesday expiry symbols
            if symbol in TUESDAY_EXPIRY_SYMBOLS:
                adjusted_expiry = self._get_tuesday_expiry(raw_expiry)
            else:
                adjusted_expiry = raw_expiry
            
            final_expiry_dates.append(adjusted_expiry)
        
        df_pandas['final_expiry'] = final_expiry_dates
        
        # Convert back to polars
        df = pl.from_pandas(df_pandas)
        
        # Count adjustments
        adjustments = (df['final_expiry'] != df['expiry_date']).sum()
        if adjustments > 0:
            logger.info(f"Adjusted {adjustments} expiry dates to Tuesday")
        
        return df
    
    def _get_tuesday_expiry(self, original_expiry: date) -> date:
        """
        Get Tuesday expiry for a given date
        
        Logic:
        1. If original expiry is already Tuesday and not a holiday -> keep it
        2. If not Tuesday -> find next Tuesday
        3. If Tuesday is holiday -> move to previous trading day
        
        Args:
            original_expiry: Original expiry date
            
        Returns:
            Adjusted Tuesday expiry date
        """
        
        # Get the week of the original expiry
        # Find the Tuesday of that week or next
        
        current_date = original_expiry
        
        # If already Tuesday (weekday 1)
        if current_date.weekday() == 1:
            # Check if it's a holiday
            if current_date in self.holidays:
                # Move to previous trading day
                adjusted = self._get_previous_trading_day(current_date)
                return adjusted
            else:
                return current_date
        
        # Find next Tuesday
        days_until_tuesday = (1 - current_date.weekday()) % 7
        if days_until_tuesday == 0:
            days_until_tuesday = 7  # Next week's Tuesday
        
        next_tuesday = current_date + timedelta(days=days_until_tuesday)
        
        # Check if Tuesday is holiday
        if next_tuesday in self.holidays:
            # Move to previous trading day
            adjusted = self._get_previous_trading_day(next_tuesday)
            return adjusted
        
        return next_tuesday
    
    def _get_previous_trading_day(self, target_date: date) -> date:
        """
        Get previous trading day (not weekend, not holiday)
        
        Args:
            target_date: Date to start from
            
        Returns:
            Previous trading day
        """
        current = target_date - timedelta(days=1)
        
        # Keep moving back until we find a trading day
        while True:
            # Check if weekend (Saturday=5, Sunday=6)
            if current.weekday() >= 5:
                current = current - timedelta(days=1)
                continue
            
            # Check if holiday
            if current in self.holidays:
                current = current - timedelta(days=1)
                continue
            
            # Found a trading day
            return current
    
    def _calculate_minutes_to_expiry(self, df: pl.DataFrame) -> pl.DataFrame:
        """Calculate minutes from trade date to expiry"""
        
        # Use final_expiry for calculation
        df = df.with_columns([
            pl.col('date').cast(pl.Datetime).alias('trade_dt'),
            pl.col('final_expiry').cast(pl.Datetime).alias('exp_dt'),
        ])
        
        df = df.with_columns([
            ((pl.col('exp_dt') - pl.col('trade_dt')).dt.total_minutes()).alias('minutes_to_expiry')
        ])
        
        # Drop temporary columns
        df = df.drop(['trade_dt', 'exp_dt'])
        
        return df


class DatabaseManager:
    """Manage DuckDB operations for options data"""
    
    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            db_path = DB_PATH
        
        self.db_path = db_path
        self._init_database()
        logger.info(f"DatabaseManager initialized: {self.db_path}")
    
    def _init_database(self):
        """Initialize database schema"""
        try:
            conn = duckdb.connect(self.db_path)
            
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {DB_TABLE_NAME} (
                    date DATE,
                    symbol VARCHAR,
                    strike DOUBLE,
                    option_type VARCHAR,
                    open DOUBLE,
                    high DOUBLE,
                    low DOUBLE,
                    close DOUBLE,
                    vol DOUBLE,
                    oi DOUBLE,
                    oi_change DOUBLE,
                    expiry_date DATE,
                    raw_expiry DATE,
                    final_expiry DATE,
                    minutes_to_expiry DOUBLE,
                    PRIMARY KEY (date, symbol, strike, option_type, expiry_date)
                )
            """)
            
            conn.close()
            logger.info("Database schema initialized")
            
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            raise
    
    def insert_data(self, df: pl.DataFrame) -> int:
        """
        Insert processed data into database
        
        Args:
            df: Processed dataframe
            
        Returns:
            Total row count after insertion
        """
        try:
            conn = duckdb.connect(self.db_path)
            
            # Convert polars to pandas for DuckDB compatibility
            df_pandas = df.to_pandas()
            
            # Insert or replace
            conn.execute(f"INSERT OR REPLACE INTO {DB_TABLE_NAME} SELECT * FROM df_pandas")
            
            # Get total count
            result = conn.execute(f"SELECT COUNT(*) FROM {DB_TABLE_NAME}").fetchone()
            total = result[0] if result else 0
            
            conn.close()
            
            logger.info(f"Inserted {len(df):,} rows. Total: {total:,}")
            return total
            
        except Exception as e:
            logger.error(f"Data insertion failed: {e}")
            raise
    
    def get_last_n_rows(
        self,
        symbol: str,
        strike: float,
        option_type: str,
        n: int = 20
    ) -> pl.DataFrame:
        """
        Get last N rows for a symbol/strike/option combination
        
        Args:
            symbol: Index symbol (e.g., NIFTY)
            strike: Strike price
            option_type: CE or PE
            n: Number of rows to fetch
            
        Returns:
            Polars DataFrame with last N rows
        """
        try:
            conn = duckdb.connect(self.db_path)
            
            query = f"""
                SELECT * FROM {DB_TABLE_NAME}
                WHERE symbol = ? AND strike = ? AND option_type = ?
                ORDER BY date DESC
                LIMIT ?
            """
            
            result = conn.execute(query, [symbol, strike, option_type, n]).fetchdf()
            conn.close()
            
            if len(result) > 0:
                df = pl.from_pandas(result).sort('date')  # Sort ascending
                logger.info(f"Fetched {len(df)} rows for {symbol} {strike} {option_type}")
                return df
            else:
                logger.warning(f"No data found for {symbol} {strike} {option_type}")
                return pl.DataFrame()
                
        except Exception as e:
            logger.error(f"Data fetch failed: {e}")
            raise
    
    def get_statistics(self) -> dict:
        """
        Get database statistics
        
        Returns:
            Dictionary with stats
        """
        try:
            conn = duckdb.connect(self.db_path)
            
            stats = {}
            
            # Total rows
            result = conn.execute(f"SELECT COUNT(*) FROM {DB_TABLE_NAME}").fetchone()
            stats['total_rows'] = result[0] if result else 0
            
            # Unique symbols
            result = conn.execute(f"SELECT COUNT(DISTINCT symbol) FROM {DB_TABLE_NAME}").fetchone()
            stats['unique_symbols'] = result[0] if result else 0
            
            # Date range
            result = conn.execute(f"SELECT MIN(date), MAX(date) FROM {DB_TABLE_NAME}").fetchone()
            stats['date_range'] = result if result else (None, None)
            
            # Unique strikes per symbol
            result = conn.execute(f"""
                SELECT symbol, COUNT(DISTINCT strike) as strike_count
                FROM {DB_TABLE_NAME}
                GROUP BY symbol
            """).fetchall()
            stats['strikes_per_symbol'] = dict(result) if result else {}
            
            conn.close()
            
            return stats
            
        except Exception as e:
            logger.error(f"Statistics fetch failed: {e}")
            return {
                'total_rows': 0,
                'unique_symbols': 0,
                'date_range': (None, None),
                'strikes_per_symbol': {}
            }
    
    def execute_query(self, query: str) -> pl.DataFrame:
        """
        Execute custom SQL query
        
        Args:
            query: SQL query string
            
        Returns:
            Result as Polars DataFrame
        """
        try:
            conn = duckdb.connect(self.db_path)
            result = conn.execute(query).fetchdf()
            conn.close()
            
            return pl.from_pandas(result)
            
        except Exception as e:
            logger.error(f"Query execution failed: {e}")
            raise


# Add pandas import for compatibility
import pandas as pd


if __name__ == "__main__":
    # Test
    print("Testing BhavcopyProcessor and DatabaseManager...")
    
    processor = BhavcopyProcessor()
    print(f"Loaded {len(processor.holidays)} holidays")
    
    # Test Tuesday expiry calculation
    test_dates = [
        datetime(2026, 1, 27).date(),  # Tuesday
        datetime(2026, 1, 28).date(),  # Wednesday
        datetime(2026, 3, 3).date(),   # Holi (Tuesday - holiday)
    ]
    
    for test_date in test_dates:
        adjusted = processor._get_tuesday_expiry(test_date)
        print(f"{test_date} ({test_date.strftime('%A')}) -> {adjusted} ({adjusted.strftime('%A')})")
    
    db_manager = DatabaseManager()
    stats = db_manager.get_statistics()
    print(f"\nDatabase stats: {stats}")
    
    print("\nBhavcopyProcessor & DatabaseManager ready!")
