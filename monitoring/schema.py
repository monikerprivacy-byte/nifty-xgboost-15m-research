import duckdb
from pathlib import Path
from typing import List

CALIBRATION_TABLE = "prediction_calibration"
TIMING_TABLE = "prediction_timing"
DRIFT_TABLE = "feature_drift_log"

CALIBRATION_DDL = f"""
CREATE TABLE IF NOT EXISTS {CALIBRATION_TABLE} (
    id INTEGER,
    ts TIMESTAMP NOT NULL,
    symbol VARCHAR NOT NULL,
    side VARCHAR(2) NOT NULL,
    option_type VARCHAR(2) NOT NULL,
    selected_strike DOUBLE,
    selected_expiry VARCHAR,
    underlying_price DOUBLE,
    contract_ltp DOUBLE,
    blast_probability DOUBLE,
    direction_probability DOUBLE,
    spike_probability DOUBLE,
    predicted_gain_pct DOUBLE,
    predicted_stop_pct DOUBLE,
    predicted_rr_ratio DOUBLE,
    ensemble_mode VARCHAR,
    bucket_selection_mode VARCHAR,
    is_trade_allowed BOOLEAN,
    entry_block_reason VARCHAR,
    prediction_duration_sec DOUBLE,
    underlying_at_call_time DOUBLE,
    model_version VARCHAR,
    actual_max_gain_pct DOUBLE,
    actual_max_adverse_pct DOUBLE,
    actual_final_gain_pct DOUBLE,
    hit_1_5x BOOLEAN,
    hit_2_0x BOOLEAN,
    hit_stop BOOLEAN,
    matched_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_calibration_ts ON {CALIBRATION_TABLE}(ts);
CREATE INDEX IF NOT EXISTS idx_calibration_symbol ON {CALIBRATION_TABLE}(symbol);
CREATE INDEX IF NOT EXISTS idx_calibration_matched ON {CALIBRATION_TABLE}(matched_at);
"""

TIMING_DDL = f"""
CREATE TABLE IF NOT EXISTS {TIMING_TABLE} (
    id INTEGER,
    ts TIMESTAMP NOT NULL,
    symbol VARCHAR NOT NULL,
    option_type VARCHAR(2) NOT NULL,
    duration_sec DOUBLE NOT NULL,
    success BOOLEAN NOT NULL,
    error_msg VARCHAR,
    n_buckets INTEGER,
    n_features INTEGER,
    lookback_days INTEGER,
    source VARCHAR,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_timing_ts ON {TIMING_TABLE}(ts);
CREATE INDEX IF NOT EXISTS idx_timing_symbol ON {TIMING_TABLE}(symbol);
"""

DRIFT_DDL = f"""
CREATE TABLE IF NOT EXISTS {DRIFT_TABLE} (
    id INTEGER,
    ts TIMESTAMP NOT NULL,
    symbol VARCHAR NOT NULL,
    metric_name VARCHAR NOT NULL,
    reference_mean DOUBLE,
    reference_std DOUBLE,
    current_mean DOUBLE,
    current_std DOUBLE,
    psi_score DOUBLE,
    sample_count INTEGER,
    alert_level VARCHAR,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_drift_ts ON {DRIFT_TABLE}(ts);
CREATE INDEX IF NOT EXISTS idx_drift_symbol ON {DRIFT_TABLE}(symbol);
CREATE INDEX IF NOT EXISTS idx_drift_metric ON {DRIFT_TABLE}(metric_name);
"""

ALL_DDLS = [CALIBRATION_DDL, TIMING_DDL, DRIFT_DDL]


def ensure_monitoring_schema(db_path: str) -> None:
    conn = duckdb.connect(db_path)
    try:
        for ddl in ALL_DDLS:
            conn.execute(ddl)
    finally:
        conn.close()
