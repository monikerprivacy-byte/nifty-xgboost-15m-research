-- ═══════════════════════════════════════════════════════════════════════════
-- DATABASE SANITIZATION MIGRATION SCRIPT
-- ═══════════════════════════════════════════════════════════════════════════
-- 
-- PURPOSE: One-time cleanup of existing dirty data in DuckDB
-- 
-- USAGE:
--   1. Backup your database first: cp nifty_options_master.duckdb backup.duckdb
--   2. Run this script in DuckDB CLI or via Python
--   3. Verify with health report
-- 
-- IMPACT: Will remove 10-30% of rows (estimated)
-- 
-- ═══════════════════════════════════════════════════════════════════════════

-- Step 1: Count initial rows
SELECT 'Initial row count:' as step, COUNT(*) as count FROM options_data;

-- ═══════════════════════════════════════════════════════════════════════════
-- SECTION 1: REMOVE INVALID PRICES
-- ═══════════════════════════════════════════════════════════════════════════

-- Remove rows with close <= 5 (penny options)
DELETE FROM options_data WHERE close <= 5.0;
SELECT 'After price filter:' as step, COUNT(*) as count FROM options_data;

-- Remove rows with underlying_price <= 0
DELETE FROM options_data WHERE underlying_price <= 0;
SELECT 'After underlying filter:' as step, COUNT(*) as count FROM options_data;

-- ═══════════════════════════════════════════════════════════════════════════
-- SECTION 2: REMOVE INVALID OHLC
-- ═══════════════════════════════════════════════════════════════════════════

-- Remove zero/negative OHLC
DELETE FROM options_data WHERE high <= 0 OR low <= 0 OR open <= 0;
SELECT 'After OHLC zero filter:' as step, COUNT(*) as count FROM options_data;

-- Remove zero-range candles (high <= low)
DELETE FROM options_data WHERE high <= low;
SELECT 'After zero-range filter:' as step, COUNT(*) as count FROM options_data;

-- ═══════════════════════════════════════════════════════════════════════════
-- SECTION 3: REMOVE ZERO VOLUME/OI
-- ═══════════════════════════════════════════════════════════════════════════

DELETE FROM options_data WHERE vol <= 0 OR oi <= 0;
SELECT 'After volume/OI filter:' as step, COUNT(*) as count FROM options_data;

-- ═══════════════════════════════════════════════════════════════════════════
-- SECTION 4: REMOVE DEEP OTM (>25%)
-- ═══════════════════════════════════════════════════════════════════════════

DELETE FROM options_data 
WHERE ABS(strike - underlying_price) / (underlying_price + 0.000001) > 0.25;
SELECT 'After deep OTM filter:' as step, COUNT(*) as count FROM options_data;

-- ═══════════════════════════════════════════════════════════════════════════
-- SECTION 5: REMOVE FAR EXPIRY (>180 days = 259,200 minutes)
-- ═══════════════════════════════════════════════════════════════════════════

DELETE FROM options_data WHERE minutes_to_expiry > 259200;
SELECT 'After far expiry filter:' as step, COUNT(*) as count FROM options_data;

-- ═══════════════════════════════════════════════════════════════════════════
-- SECTION 6: REMOVE DUPLICATES
-- ═══════════════════════════════════════════════════════════════════════════

-- Keep only first occurrence of each (date, symbol, strike, option_type, expiry_date)
DELETE FROM options_data 
WHERE rowid NOT IN (
    SELECT MIN(rowid) 
    FROM options_data 
    GROUP BY date, symbol, strike, option_type, expiry_date
);
SELECT 'After duplicate removal:' as step, COUNT(*) as count FROM options_data;

-- ═══════════════════════════════════════════════════════════════════════════
-- SECTION 7: REMOVE SMALL EXPIRY GROUPS (<80 rows)
-- ═══════════════════════════════════════════════════════════════════════════

DELETE FROM options_data
WHERE (symbol, option_type, expiry_date) IN (
    SELECT symbol, option_type, expiry_date
    FROM options_data
    GROUP BY symbol, option_type, expiry_date
    HAVING COUNT(*) < 80
);
SELECT 'After small group removal:' as step, COUNT(*) as count FROM options_data;

-- ═══════════════════════════════════════════════════════════════════════════
-- SECTION 8: VACUUM & CREATE INDEXES
-- ═══════════════════════════════════════════════════════════════════════════

-- Reclaim disk space
VACUUM;

-- Create performance indexes
CREATE INDEX IF NOT EXISTS idx_contract 
ON options_data (symbol, strike, option_type, expiry_date);

CREATE INDEX IF NOT EXISTS idx_expiry 
ON options_data (symbol, expiry_date);

CREATE INDEX IF NOT EXISTS idx_date 
ON options_data (date);

-- ═══════════════════════════════════════════════════════════════════════════
-- SECTION 9: HEALTH VERIFICATION
-- ═══════════════════════════════════════════════════════════════════════════

-- Final row count
SELECT 'Final row count:' as step, COUNT(*) as count FROM options_data;

-- Verify no zero OHLC rows remain
SELECT 'Zero OHLC rows (should be 0):' as check, 
       COUNT(*) as count 
FROM options_data 
WHERE high <= 0 OR low <= 0 OR high <= low;

-- Verify no duplicates remain
SELECT 'Duplicate rows (should be 0):' as check,
       COUNT(*) - COUNT(DISTINCT (date, symbol, strike, option_type, expiry_date)) as count
FROM options_data;

-- Expiries per symbol
SELECT 'Expiries per symbol:' as check, symbol, COUNT(DISTINCT expiry_date) as expiry_count
FROM options_data
GROUP BY symbol;

-- Average rows per expiry
SELECT 'Avg rows per expiry:' as check, AVG(cnt) as avg_rows
FROM (
    SELECT COUNT(*) as cnt
    FROM options_data
    GROUP BY symbol, option_type, expiry_date
);

-- Max OTM distance
SELECT 'Max OTM distance:' as check,
       MAX(ABS(strike - underlying_price) / (underlying_price + 0.000001)) * 100 as max_otm_pct
FROM options_data;

-- Date range
SELECT 'Date range:' as check, MIN(date) as min_date, MAX(date) as max_date
FROM options_data;

-- ═══════════════════════════════════════════════════════════════════════════
-- MIGRATION COMPLETE
-- ═══════════════════════════════════════════════════════════════════════════

SELECT '✅ Migration complete!' as status;
