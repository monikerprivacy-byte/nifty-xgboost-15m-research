from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import duckdb


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PRIMARY_DB = DATA_DIR / "nifty_options_master.duckdb"
PRIMARY_WAL = DATA_DIR / "nifty_options_master.duckdb.wal"
PARQUET_DIR = DATA_DIR / "parquet_mirror"
INTRADAY_GLOB = str(PARQUET_DIR / "intraday" / "date=*.parquet")
EOD_GLOB = str(PARQUET_DIR / "eod" / "date=*.parquet")
RECOVERY_ROOT = DATA_DIR / "recovery_archives"


def _ensure_intraday_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        CREATE TABLE intraday_options_data (
            ts TIMESTAMP,
            date DATE,
            symbol VARCHAR,
            strike DOUBLE,
            option_type VARCHAR,
            expiry_date DATE,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            vol DOUBLE,
            oi DOUBLE,
            underlying_price DOUBLE,
            source VARCHAR,
            PRIMARY KEY (ts, symbol, strike, option_type, expiry_date)
        )
        """
    )


def _ensure_options_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        CREATE TABLE options_data (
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
            underlying_price DOUBLE,
            PRIMARY KEY (date, symbol, strike, option_type, expiry_date)
        )
        """
    )


def _ensure_state_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        CREATE TABLE upstox_intraday_sync_state (
            instrument_key VARCHAR PRIMARY KEY,
            symbol VARCHAR,
            strike DOUBLE,
            option_type VARCHAR,
            expiry_date DATE,
            trading_symbol VARCHAR,
            last_candle_ts TIMESTAMP,
            last_sync_at TIMESTAMP,
            status VARCHAR,
            error_count INTEGER,
            last_error VARCHAR
        )
        """
    )


def _create_indexes(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        "CREATE INDEX idx_intraday_core ON intraday_options_data (symbol, option_type, expiry_date, ts)"
    )
    conn.execute("CREATE INDEX idx_intraday_date ON intraday_options_data (date)")
    conn.execute("CREATE INDEX idx_contract ON options_data (symbol, strike, option_type, expiry_date)")
    conn.execute("CREATE INDEX idx_expiry ON options_data (symbol, expiry_date)")
    conn.execute("CREATE INDEX idx_date ON options_data (date)")
    conn.execute(
        "CREATE INDEX idx_upstox_sync_symbol ON upstox_intraday_sync_state (symbol, status, last_sync_at)"
    )


def _insert_intraday(conn: duckdb.DuckDBPyConnection) -> int:
    conn.execute(
        f"""
        INSERT INTO intraday_options_data
        WITH raw AS (
            SELECT
                CAST(ts AS TIMESTAMP) AS ts,
                CAST(date AS DATE) AS date,
                UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
                CAST(strike AS DOUBLE) AS strike,
                UPPER(TRIM(CAST(option_type AS VARCHAR))) AS option_type,
                CAST(expiry_date AS DATE) AS expiry_date,
                CAST(open AS DOUBLE) AS open,
                CAST(high AS DOUBLE) AS high,
                CAST(low AS DOUBLE) AS low,
                CAST(close AS DOUBLE) AS close,
                CAST(vol AS DOUBLE) AS vol,
                CAST(oi AS DOUBLE) AS oi,
                CAST(underlying_price AS DOUBLE) AS underlying_price,
                CAST(source AS VARCHAR) AS source
            FROM read_parquet('{INTRADAY_GLOB}', union_by_name=true)
        ),
        ranked AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY ts, symbol, strike, option_type, expiry_date
                    ORDER BY ts DESC
                ) AS rn
            FROM raw
            WHERE ts IS NOT NULL
              AND date IS NOT NULL
              AND symbol IS NOT NULL
              AND symbol <> ''
              AND strike > 0
              AND option_type IN ('CE', 'PE')
              AND expiry_date IS NOT NULL
              AND open IS NOT NULL
              AND high IS NOT NULL
              AND low IS NOT NULL
              AND close IS NOT NULL
              AND close > 0
              AND high >= low
        )
        SELECT
            ts,
            date,
            symbol,
            strike,
            option_type,
            expiry_date,
            open,
            high,
            low,
            close,
            COALESCE(vol, 0.0) AS vol,
            COALESCE(oi, 0.0) AS oi,
            CASE
                WHEN underlying_price IS NOT NULL AND underlying_price > 0 THEN underlying_price
                ELSE strike
            END AS underlying_price,
            COALESCE(NULLIF(TRIM(source), ''), 'parquet_recovery') AS source
        FROM ranked
        WHERE rn = 1
        """
    )
    return int(conn.execute("SELECT COUNT(*) FROM intraday_options_data").fetchone()[0] or 0)


def _insert_eod(conn: duckdb.DuckDBPyConnection) -> int:
    conn.execute(
        f"""
        INSERT INTO options_data
        WITH raw AS (
            SELECT
                CAST(date AS DATE) AS date,
                UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
                CAST(strike AS DOUBLE) AS strike,
                UPPER(TRIM(CAST(option_type AS VARCHAR))) AS option_type,
                CAST(open AS DOUBLE) AS open,
                CAST(high AS DOUBLE) AS high,
                CAST(low AS DOUBLE) AS low,
                CAST(close AS DOUBLE) AS close,
                CAST(vol AS DOUBLE) AS vol,
                CAST(oi AS DOUBLE) AS oi,
                CAST(oi_change AS DOUBLE) AS oi_change,
                CAST(expiry_date AS DATE) AS expiry_date,
                CAST(raw_expiry AS DATE) AS raw_expiry,
                CAST(final_expiry AS DATE) AS final_expiry,
                CAST(minutes_to_expiry AS DOUBLE) AS minutes_to_expiry,
                CAST(underlying_price AS DOUBLE) AS underlying_price
            FROM read_parquet('{EOD_GLOB}', union_by_name=true)
        ),
        ranked AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY date, symbol, strike, option_type, expiry_date
                    ORDER BY date DESC
                ) AS rn
            FROM raw
            WHERE date IS NOT NULL
              AND symbol IS NOT NULL
              AND symbol <> ''
              AND strike > 0
              AND option_type IN ('CE', 'PE')
              AND expiry_date IS NOT NULL
              AND open IS NOT NULL
              AND high IS NOT NULL
              AND low IS NOT NULL
              AND close IS NOT NULL
              AND close > 0
              AND high >= low
        )
        SELECT
            date,
            symbol,
            strike,
            option_type,
            open,
            high,
            low,
            close,
            COALESCE(vol, 0.0) AS vol,
            COALESCE(oi, 0.0) AS oi,
            oi_change,
            expiry_date,
            COALESCE(raw_expiry, expiry_date) AS raw_expiry,
            COALESCE(final_expiry, expiry_date) AS final_expiry,
            minutes_to_expiry,
            underlying_price
        FROM ranked
        WHERE rn = 1
        """
    )
    return int(conn.execute("SELECT COUNT(*) FROM options_data").fetchone()[0] or 0)


def _stats(conn: duckdb.DuckDBPyConnection) -> Dict[str, Any]:
    return {
        "intraday_rows": int(conn.execute("SELECT COUNT(*) FROM intraday_options_data").fetchone()[0] or 0),
        "intraday_max_ts": str(conn.execute("SELECT MAX(ts) FROM intraday_options_data").fetchone()[0] or ""),
        "intraday_min_ts": str(conn.execute("SELECT MIN(ts) FROM intraday_options_data").fetchone()[0] or ""),
        "eod_rows": int(conn.execute("SELECT COUNT(*) FROM options_data").fetchone()[0] or 0),
        "eod_max_date": str(conn.execute("SELECT MAX(date) FROM options_data").fetchone()[0] or ""),
        "eod_min_date": str(conn.execute("SELECT MIN(date) FROM options_data").fetchone()[0] or ""),
        "state_rows": int(conn.execute("SELECT COUNT(*) FROM upstox_intraday_sync_state").fetchone()[0] or 0),
    }


def _install_primary(recovered_db: Path, archive_dir: Path) -> Dict[str, Any]:
    archive_dir.mkdir(parents=True, exist_ok=True)
    archived: Dict[str, Any] = {}
    if PRIMARY_DB.exists():
        broken_copy = archive_dir / "nifty_options_master.broken.duckdb"
        shutil.copy2(PRIMARY_DB, broken_copy)
        archived["broken_db_copy"] = str(broken_copy)
        preserved_db = archive_dir / "nifty_options_master.previous_primary.duckdb"
        PRIMARY_DB.replace(preserved_db)
        archived["previous_primary_db"] = str(preserved_db)
    if PRIMARY_WAL.exists():
        broken_wal_copy = archive_dir / "nifty_options_master.broken.duckdb.wal"
        shutil.copy2(PRIMARY_WAL, broken_wal_copy)
        archived["broken_wal_copy"] = str(broken_wal_copy)
        preserved_wal = archive_dir / "nifty_options_master.previous_primary.duckdb.wal"
        PRIMARY_WAL.replace(preserved_wal)
        archived["previous_primary_wal"] = str(preserved_wal)
    shutil.copy2(recovered_db, PRIMARY_DB)
    archived["installed_primary_db"] = str(PRIMARY_DB)
    return archived


def main() -> int:
    parser = argparse.ArgumentParser(description="Recover primary DuckDB from parquet mirrors.")
    parser.add_argument("--install-primary", action="store_true", help="Replace the primary DB after recovery.")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    recovery_dir = RECOVERY_ROOT / ts
    recovery_dir.mkdir(parents=True, exist_ok=True)
    recovered_db = recovery_dir / "nifty_options_master.recovered.duckdb"
    report_path = recovery_dir / "recovery_report.json"

    if not Path(INTRADAY_GLOB.replace("date=*.parquet", "")).exists():
        raise SystemExit("Intraday parquet mirror directory missing.")
    if not Path(EOD_GLOB.replace("date=*.parquet", "")).exists():
        raise SystemExit("EOD parquet mirror directory missing.")

    if recovered_db.exists():
        recovered_db.unlink()

    con = duckdb.connect(str(recovered_db))
    try:
        _ensure_intraday_table(con)
        _ensure_options_table(con)
        _ensure_state_table(con)
        _insert_intraday(con)
        _insert_eod(con)
        _create_indexes(con)
        con.execute("CHECKPOINT")
        report: Dict[str, Any] = {
            "timestamp": ts,
            "recovered_db": str(recovered_db),
            "installed_primary": False,
            "stats": _stats(con),
        }
    finally:
        con.close()

    if args.install_primary:
        report["installed_primary"] = True
        report["archive"] = _install_primary(recovered_db, recovery_dir)

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
