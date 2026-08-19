#!/usr/bin/env python3
"""
Draft logic for Expired Option Token Archive.

Default mode is dry-run (no DB mutation).
Use --apply to write archive rows, and --purge-source to delete expired rows
from the source sync-state table after archival.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List

import duckdb

from settings import DB_PATH


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"


def now_iso() -> str:
    return datetime.now().isoformat()


def _parse_date(raw: str) -> date:
    txt = str(raw or "").strip()
    if not txt:
        return date.today()
    return datetime.strptime(txt, "%Y-%m-%d").date()


def _ensure_archive_table(conn: duckdb.DuckDBPyConnection, table: str) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table} (
            provider VARCHAR,
            instrument_key VARCHAR,
            symbol VARCHAR,
            strike DOUBLE,
            option_type VARCHAR,
            expiry_date DATE,
            trading_symbol VARCHAR,
            status VARCHAR,
            error_count INTEGER,
            last_error VARCHAR,
            last_candle_ts TIMESTAMP,
            last_sync_at TIMESTAMP,
            archive_reason VARCHAR,
            first_archived_at TIMESTAMP,
            last_archived_at TIMESTAMP,
            PRIMARY KEY (provider, instrument_key)
        )
        """
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{table}_expiry ON {table} (expiry_date, symbol)"
    )


def _candidate_rows(
    conn: duckdb.DuckDBPyConnection,
    source_table: str,
    cutoff: date,
) -> List[tuple]:
    q = f"""
    SELECT
        instrument_key,
        symbol,
        strike,
        option_type,
        expiry_date,
        trading_symbol,
        status,
        error_count,
        last_error,
        last_candle_ts,
        last_sync_at
    FROM {source_table}
    WHERE instrument_key IS NOT NULL
      AND TRIM(instrument_key) <> ''
      AND expiry_date IS NOT NULL
      AND expiry_date < ?
    ORDER BY expiry_date, symbol, strike, option_type
    """
    return list(conn.execute(q, [cutoff]).fetchall() or [])


def run_archive(
    provider: str,
    source_table: str,
    archive_table: str,
    cutoff: date,
    apply_changes: bool,
    purge_source: bool,
) -> Dict[str, Any]:
    conn = duckdb.connect(str(DB_PATH))
    try:
        # Validate source table.
        has_source = bool(
            conn.execute(
                """
                SELECT COUNT(*)
                FROM information_schema.tables
                WHERE lower(table_schema)='main'
                  AND lower(table_name)=lower(?)
                """,
                [source_table],
            ).fetchone()[0]
            or 0
        )
        if not has_source:
            raise RuntimeError(f"Source table not found: {source_table}")

        rows = _candidate_rows(conn, source_table=source_table, cutoff=cutoff)
        by_symbol: Dict[str, int] = {}
        by_expiry: Dict[str, int] = {}
        for row in rows:
            symbol = str(row[1] or "").strip().upper()
            expiry = str(row[4] or "")
            if symbol:
                by_symbol[symbol] = by_symbol.get(symbol, 0) + 1
            if expiry:
                by_expiry[expiry] = by_expiry.get(expiry, 0) + 1

        archived = 0
        purged = 0
        if apply_changes and rows:
            _ensure_archive_table(conn, archive_table)
            keys = [str(r[0]) for r in rows]
            placeholders = ",".join(["?"] * len(keys))
            conn.execute(
                f"""
                DELETE FROM {archive_table}
                WHERE provider = ?
                  AND instrument_key IN ({placeholders})
                """,
                [provider] + keys,
            )
            now_ts = datetime.now()
            payload = []
            for r in rows:
                payload.append(
                    [
                        provider,
                        r[0],  # instrument_key
                        r[1],  # symbol
                        r[2],  # strike
                        r[3],  # option_type
                        r[4],  # expiry_date
                        r[5],  # trading_symbol
                        r[6],  # status
                        int(r[7] or 0),  # error_count
                        str(r[8] or ""),  # last_error
                        r[9],  # last_candle_ts
                        r[10],  # last_sync_at
                        f"expired_before_{cutoff.isoformat()}",
                        now_ts,
                        now_ts,
                    ]
                )
            conn.executemany(
                f"""
                INSERT INTO {archive_table} (
                    provider,
                    instrument_key,
                    symbol,
                    strike,
                    option_type,
                    expiry_date,
                    trading_symbol,
                    status,
                    error_count,
                    last_error,
                    last_candle_ts,
                    last_sync_at,
                    archive_reason,
                    first_archived_at,
                    last_archived_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload,
            )
            archived = int(len(rows))
            if purge_source:
                conn.execute(
                    f"""
                    DELETE FROM {source_table}
                    WHERE instrument_key IS NOT NULL
                      AND TRIM(instrument_key) <> ''
                      AND expiry_date IS NOT NULL
                      AND expiry_date < ?
                    """,
                    [cutoff],
                )
                purged = int(len(rows))
            conn.commit()

        return {
            "generated_at": now_iso(),
            "db_path": str(DB_PATH),
            "provider": provider,
            "source_table": source_table,
            "archive_table": archive_table,
            "cutoff_date": cutoff.isoformat(),
            "dry_run": bool(not apply_changes),
            "purge_source": bool(purge_source),
            "candidate_rows": int(len(rows)),
            "archived_rows": int(archived),
            "purged_rows": int(purged),
            "top_symbols": sorted(by_symbol.items(), key=lambda x: x[1], reverse=True)[:20],
            "top_expiries": sorted(by_expiry.items(), key=lambda x: x[1], reverse=True)[:20],
            "sample_instrument_keys": [str(r[0]) for r in rows[:20]],
        }
    finally:
        conn.close()


def write_report(report: Dict[str, Any]) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = LOGS_DIR / f"expired_option_token_archive_report_{ts}.json"
    out_latest = LOGS_DIR / "expired_option_token_archive_report_latest.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_latest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Draft expired option token archive logic.")
    p.add_argument("--provider", default="upstox", help="Provider tag for archive rows.")
    p.add_argument("--source-table", default="upstox_intraday_sync_state", help="Source sync-state table.")
    p.add_argument("--archive-table", default="option_token_archive", help="Archive table name.")
    p.add_argument(
        "--cutoff-date",
        default="",
        help="Archive rows where expiry_date < cutoff-date (YYYY-MM-DD). Default: today.",
    )
    p.add_argument("--apply", action="store_true", help="Apply archive insert/update.")
    p.add_argument("--purge-source", action="store_true", help="Delete archived rows from source (requires --apply).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if bool(args.purge_source) and not bool(args.apply):
        raise ValueError("--purge-source requires --apply")
    cutoff = _parse_date(str(args.cutoff_date))
    report = run_archive(
        provider=str(args.provider).strip().lower() or "upstox",
        source_table=str(args.source_table).strip(),
        archive_table=str(args.archive_table).strip(),
        cutoff=cutoff,
        apply_changes=bool(args.apply),
        purge_source=bool(args.purge_source),
    )
    out = write_report(report)
    print(f"EXPIRED_TOKEN_ARCHIVE_REPORT={out}")


if __name__ == "__main__":
    main()
