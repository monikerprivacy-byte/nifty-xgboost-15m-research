#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb

from settings import NSE_HOLIDAYS


ROOT = Path(__file__).resolve().parent
PRIMARY_DB = ROOT / "data" / "nifty_options_master.duckdb"
RESEARCH_1M_DB = ROOT / "data" / "backfill_stage" / "nifty_options_master.research_1m.duckdb"
SHADOW_DB = ROOT / "data" / "shadow_db_runtime" / "nifty_options_master.shadow.duckdb"
NSE_HOLIDAY_SET = {str(d).strip() for d in (NSE_HOLIDAYS or []) if str(d).strip()}


def _parse_date(raw: str) -> date:
    text = str(raw).strip()
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError as exc:
        # Common operator typo tolerance: accepts YYYY-MM-0DD (e.g., 2026-04-010 -> 2026-04-10).
        m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{3})", text)
        if m and m.group(3).startswith("0"):
            normalized = f"{m.group(1)}-{m.group(2)}-{m.group(3)[1:]}"
            return datetime.strptime(normalized, "%Y-%m-%d").date()
        raise ValueError(
            f"invalid date '{text}'. expected YYYY-MM-DD (example: 2026-04-10)"
        ) from exc


def _split_csv(raw: str) -> List[str]:
    return [str(x).strip().upper() for x in str(raw or "").split(",") if str(x).strip()]


def _date_range(start_date: date, end_date: date) -> List[date]:
    out: List[date] = []
    cur = start_date
    while cur <= end_date:
        out.append(cur)
        cur += timedelta(days=1)
    return out


def _is_trading_day(target: date) -> bool:
    return target.weekday() < 5 and target.isoformat() not in NSE_HOLIDAY_SET


def _trading_date_range(start_date: date, end_date: date) -> Tuple[List[date], List[date]]:
    expected: List[date] = []
    skipped: List[date] = []
    for target in _date_range(start_date, end_date):
        if _is_trading_day(target):
            expected.append(target)
        else:
            skipped.append(target)
    return expected, skipped


def _show_count_by_date(
    conn: duckdb.DuckDBPyConnection,
    *,
    table: str,
    start_date: date,
    end_date: date,
    ts_col: Optional[str] = None,
) -> List[Tuple[Any, ...]]:
    date_expr = f"cast({ts_col} as date)" if ts_col else "date"
    return conn.execute(
        f"""
        select {date_expr} as d,
               count(*) as c,
               count(distinct symbol) as symbols
        from {table}
        where {date_expr} between ? and ?
        group by 1
        order by 1
        """,
        [start_date, end_date],
    ).fetchall()


def _source_rows(
    conn: duckdb.DuckDBPyConnection,
    *,
    table: str,
    start_date: date,
    end_date: date,
    source_prefix: str,
    ts_col: Optional[str] = None,
) -> List[Tuple[Any, ...]]:
    if not source_prefix:
        return []
    date_expr = f"cast({ts_col} as date)" if ts_col else "date"
    return conn.execute(
        f"""
        select {date_expr} as d, source, count(*) as c
        from {table}
        where {date_expr} between ? and ?
          and source like ?
        group by 1, 2
        order by 1, 3 desc
        """,
        [start_date, end_date, f"{source_prefix}%"],
    ).fetchall()


def _max_value(
    conn: duckdb.DuckDBPyConnection,
    *,
    table: str,
    col: str,
) -> Any:
    return conn.execute(f"select max({col}) from {table}").fetchone()[0]


def _is_lock_error(exc: Exception) -> bool:
    return "Could not set lock on file" in str(exc or "")


def _open_primary_with_optional_shadow_fallback(
    *,
    primary_db: Path,
    shadow_db: Path,
    warnings: List[str],
    allow_primary_lock_fallback: bool,
) -> Tuple[duckdb.DuckDBPyConnection, str]:
    try:
        return duckdb.connect(str(primary_db), read_only=True), "primary"
    except duckdb.IOException as exc:
        if not allow_primary_lock_fallback or not _is_lock_error(exc):
            raise
        if not shadow_db.exists():
            raise
        warnings.append(f"primary_db_locked_using_shadow_snapshot:{shadow_db}")
        warnings.append(f"primary_db_lock_detail:{exc}")
        return duckdb.connect(str(shadow_db), read_only=True), "shadow_snapshot_fallback"


def evaluate(
    *,
    primary_db: Path,
    research_1m_db: Path,
    shadow_db: Path,
    start_date: date,
    end_date: date,
    primary_15m_source_prefix: str,
    primary_60m_source_prefix: str,
    research_1m_source_prefix: str,
    allow_primary_lock_fallback: bool = False,
    allow_current_day_incomplete: bool = False,
    today: Optional[date] = None,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    metrics: List[str] = []

    expected_dates, skipped_non_trading_dates = _trading_date_range(start_date, end_date)
    current_day = today or date.today()
    metrics.append(f"expected_trading_dates={[d.isoformat() for d in expected_dates]}")
    if skipped_non_trading_dates:
        warnings.append(
            f"skipped_non_trading_dates:{[d.isoformat() for d in skipped_non_trading_dates]}"
        )

    if not primary_db.exists():
        return {
            "status": "FAIL",
            "errors": [f"missing_primary_db:{primary_db}"],
            "warnings": [],
            "metrics": [],
        }

    primary_source_mode = "primary"
    con, primary_source_mode = _open_primary_with_optional_shadow_fallback(
        primary_db=primary_db,
        shadow_db=shadow_db,
        warnings=warnings,
        allow_primary_lock_fallback=allow_primary_lock_fallback,
    )
    with con:
        eod_rows = _show_count_by_date(con, table="options_data", start_date=start_date, end_date=end_date)
        primary_15m_rows = _show_count_by_date(
            con,
            table="intraday_options_data",
            start_date=start_date,
            end_date=end_date,
            ts_col="ts",
        )
        primary_60m_rows = _show_count_by_date(
            con,
            table="intraday_options_data_60m",
            start_date=start_date,
            end_date=end_date,
            ts_col="ts",
        )
        primary_15m_run_rows = _source_rows(
            con,
            table="intraday_options_data",
            start_date=start_date,
            end_date=end_date,
            source_prefix=primary_15m_source_prefix,
            ts_col="ts",
        )
        primary_60m_run_rows = _source_rows(
            con,
            table="intraday_options_data_60m",
            start_date=start_date,
            end_date=end_date,
            source_prefix=primary_60m_source_prefix,
            ts_col="ts",
        )
        primary_1m_like_rows = con.execute(
            """
            select cast(ts as date) as d, source, count(*) as c
            from intraday_options_data
            where cast(ts as date) between ? and ?
              and lower(source) like '%1m%'
            group by 1,2
            order by 1,3 desc
            """,
            [start_date, end_date],
        ).fetchall()
        primary_15m_max_ts = _max_value(con, table="intraday_options_data", col="ts")
        primary_60m_max_ts = _max_value(con, table="intraday_options_data_60m", col="ts")
        primary_eod_max_date = _max_value(con, table="options_data", col="date")

    metrics.append(f"primary_db_source={primary_source_mode}")
    metrics.append(f"primary_options_data_dates={eod_rows}")
    metrics.append(f"primary_intraday_15m_dates={primary_15m_rows}")
    metrics.append(f"primary_intraday_60m_dates={primary_60m_rows}")
    metrics.append(f"primary_intraday_15m_max_ts={primary_15m_max_ts}")
    metrics.append(f"primary_intraday_60m_max_ts={primary_60m_max_ts}")
    metrics.append(f"primary_options_data_max_date={primary_eod_max_date}")

    if primary_15m_source_prefix:
        metrics.append(f"current_run_primary_15m_sources={primary_15m_run_rows}")
        if not primary_15m_run_rows:
            errors.append(f"missing_current_run_primary_15m_sources:{primary_15m_source_prefix}")
    if primary_60m_source_prefix:
        metrics.append(f"current_run_primary_60m_sources={primary_60m_run_rows}")
        if not primary_60m_run_rows:
            errors.append(f"missing_current_run_primary_60m_sources:{primary_60m_source_prefix}")

    if primary_1m_like_rows:
        warnings.append(f"primary_intraday_contains_1m_sources:{primary_1m_like_rows[:10]}")

    present_eod_dates = {row[0] for row in eod_rows}
    missing_eod_dates = [d.isoformat() for d in expected_dates if d not in present_eod_dates]
    if allow_current_day_incomplete and current_day.isoformat() in missing_eod_dates:
        missing_eod_dates = [d for d in missing_eod_dates if d != current_day.isoformat()]
        warnings.append(f"current_day_missing_options_data_relaxed:{[current_day.isoformat()]}")
    if missing_eod_dates:
        errors.append(f"missing_options_data_dates:{missing_eod_dates}")

    present_60m_dates = {row[0] for row in primary_60m_rows}
    missing_60m_dates = [d.isoformat() for d in expected_dates if d not in present_60m_dates]
    if allow_current_day_incomplete and current_day.isoformat() in missing_60m_dates:
        missing_60m_dates = [d for d in missing_60m_dates if d != current_day.isoformat()]
        warnings.append(f"current_day_missing_primary_60m_relaxed:{[current_day.isoformat()]}")
    if missing_60m_dates:
        errors.append(f"missing_primary_60m_dates:{missing_60m_dates}")

    if not research_1m_db.exists():
        errors.append(f"missing_research_1m_db:{research_1m_db}")
    else:
        with duckdb.connect(str(research_1m_db), read_only=True) as con:
            research_1m_rows = _show_count_by_date(
                con,
                table="intraday_options_data",
                start_date=start_date,
                end_date=end_date,
                ts_col="ts",
            )
            research_1m_run_rows = _source_rows(
                con,
                table="intraday_options_data",
                start_date=start_date,
                end_date=end_date,
                source_prefix=research_1m_source_prefix,
                ts_col="ts",
            )
            research_1m_max_ts = _max_value(con, table="intraday_options_data", col="ts")
        metrics.append(f"research_1m_dates={research_1m_rows}")
        metrics.append(f"research_1m_max_ts={research_1m_max_ts}")
        if research_1m_source_prefix:
            metrics.append(f"current_run_research_1m_sources={research_1m_run_rows}")
            if not research_1m_run_rows:
                errors.append(f"missing_current_run_research_1m_sources:{research_1m_source_prefix}")

    if shadow_db.exists():
        with duckdb.connect(str(shadow_db), read_only=True) as con:
            shadow_15m_max_ts = _max_value(con, table="intraday_options_data", col="ts")
            shadow_60m_max_ts = _max_value(con, table="intraday_options_data_60m", col="ts")
            shadow_eod_max_date = _max_value(con, table="options_data", col="date")
        metrics.append(f"shadow_intraday_15m_max_ts={shadow_15m_max_ts}")
        metrics.append(f"shadow_intraday_60m_max_ts={shadow_60m_max_ts}")
        metrics.append(f"shadow_options_data_max_date={shadow_eod_max_date}")
        if primary_source_mode != "shadow_snapshot_fallback":
            if primary_15m_max_ts and shadow_15m_max_ts and shadow_15m_max_ts < primary_15m_max_ts:
                warnings.append(f"shadow_15m_snapshot_behind_primary:{shadow_15m_max_ts}<{primary_15m_max_ts}")
            if primary_60m_max_ts and shadow_60m_max_ts and shadow_60m_max_ts < primary_60m_max_ts:
                warnings.append(f"shadow_60m_snapshot_behind_primary:{shadow_60m_max_ts}<{primary_60m_max_ts}")
            if primary_eod_max_date and shadow_eod_max_date and shadow_eod_max_date < primary_eod_max_date:
                warnings.append(f"shadow_eod_snapshot_behind_primary:{shadow_eod_max_date}<{primary_eod_max_date}")
        else:
            warnings.append("shadow_snapshot_used_as_primary_compare_basis")
    else:
        warnings.append(f"missing_shadow_db:{shadow_db}")

    status = "FAIL" if errors else ("PASS_WITH_WARNINGS" if warnings else "PASS")
    return {
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "metrics": metrics,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Check recent multiframe backfill state across primary, research 1m, and shadow DBs.")
    ap.add_argument("--primary-db", default=str(PRIMARY_DB))
    ap.add_argument("--research-1m-db", default=str(RESEARCH_1M_DB))
    ap.add_argument("--shadow-db", default=str(SHADOW_DB))
    ap.add_argument("--start-date", required=True)
    ap.add_argument("--end-date", required=True)
    ap.add_argument("--primary-15m-source-prefix", default="")
    ap.add_argument("--primary-60m-source-prefix", default="")
    ap.add_argument("--research-1m-source-prefix", default="")
    ap.add_argument(
        "--allow-primary-lock-fallback",
        action="store_true",
        help="If primary DuckDB is locked, fall back to the shadow snapshot DB instead of failing.",
    )
    ap.add_argument(
        "--allow-current-day-incomplete",
        action="store_true",
        help="Downgrade same-day missing options_data and 60m rows from errors to warnings.",
    )
    args = ap.parse_args()

    result = evaluate(
        primary_db=Path(args.primary_db).expanduser(),
        research_1m_db=Path(args.research_1m_db).expanduser(),
        shadow_db=Path(args.shadow_db).expanduser(),
        start_date=_parse_date(args.start_date),
        end_date=_parse_date(args.end_date),
        primary_15m_source_prefix=str(args.primary_15m_source_prefix or "").strip(),
        primary_60m_source_prefix=str(args.primary_60m_source_prefix or "").strip(),
        research_1m_source_prefix=str(args.research_1m_source_prefix or "").strip(),
        allow_primary_lock_fallback=bool(args.allow_primary_lock_fallback),
        allow_current_day_incomplete=bool(args.allow_current_day_incomplete),
    )
    print("RECENT_MULTIFRAME_BACKFILL")
    print(f"status: {result['status']}")
    for metric in result["metrics"]:
        print(f"metric: {metric}")
    for warning in result["warnings"]:
        print(f"warn: {warning}")
    for error in result["errors"]:
        print(f"error: {error}")
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
