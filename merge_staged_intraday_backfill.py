from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import duckdb

from dhan_intraday_backfill import _ensure_tables

KNOWN_TABLES = (
    "intraday_options_data",
    "intraday_options_data_60m",
    "intraday_option_rolling_data",
)


def _sql_string_literal(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _table_exists(conn: duckdb.DuckDBPyConnection, catalog: str, table_name: str) -> bool:
    row = conn.execute(
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_catalog = ?
          AND table_name = ?
        LIMIT 1
        """,
        [catalog, table_name],
    ).fetchone()
    return bool(row)


def merge_stage_into_primary(
    *,
    primary_db: str | Path,
    stage_db: str | Path,
    cleanup_stage: bool = False,
) -> Dict[str, Any]:
    primary_path = Path(str(primary_db)).expanduser()
    stage_path = Path(str(stage_db)).expanduser()
    summary: Dict[str, Any] = {
        "ok": False,
        "primary_db": str(primary_path),
        "stage_db": str(stage_path),
        "tables": {},
        "cleanup_stage": bool(cleanup_stage),
    }
    if not stage_path.exists():
        summary["ok"] = True
        summary["status"] = "stage_missing"
        return summary

    primary_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(primary_path)) as conn:
        _ensure_tables(conn)
        conn.execute(f"ATTACH {_sql_string_literal(str(stage_path))} AS stage_db")
        try:
            for table_name in KNOWN_TABLES:
                if not _table_exists(conn, "stage_db", table_name):
                    summary["tables"][table_name] = {"present": False, "rows_merged": 0}
                    continue
                rows_row = conn.execute(f"SELECT COUNT(*) FROM stage_db.{table_name}").fetchone()
                rows_merged = int(rows_row[0]) if rows_row and rows_row[0] is not None else 0
                if rows_merged > 0:
                    conn.execute(f"INSERT OR REPLACE INTO {table_name} SELECT * FROM stage_db.{table_name}")
                summary["tables"][table_name] = {"present": True, "rows_merged": rows_merged}
        finally:
            conn.execute("DETACH stage_db")

    summary["ok"] = True
    summary["status"] = "merged"

    if cleanup_stage:
        stage_wal = stage_path.with_suffix(stage_path.suffix + ".wal")
        if stage_path.exists():
            stage_path.unlink()
        if stage_wal.exists():
            stage_wal.unlink()
        summary["stage_cleaned"] = True
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge staged Dhan intraday backfill DB into the primary DuckDB.")
    ap.add_argument("--primary-db", required=True)
    ap.add_argument("--stage-db", required=True)
    ap.add_argument("--cleanup-stage", action="store_true")
    args = ap.parse_args()

    summary = merge_stage_into_primary(
        primary_db=args.primary_db,
        stage_db=args.stage_db,
        cleanup_stage=bool(args.cleanup_stage),
    )
    print(json.dumps(summary, indent=2))
    return 0 if bool(summary.get("ok", False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
