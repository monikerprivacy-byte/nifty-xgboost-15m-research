#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb


ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
SYNC_STATUS_PATH = ROOT / "data" / "last_sync_status.json"
HYBRID_PROGRESS_PATH = ROOT / "logs" / "hybrid_intraday_sync_progress_latest.json"


def _load_json(path: Path) -> Dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _safe_parse_dt(value: Any) -> Optional[datetime]:
    txt = str(value or "").strip()
    if not txt:
        return None
    txt = txt.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(txt)
    except Exception:
        return None


def _safe_parse_time(value: str) -> time:
    return datetime.strptime(value, "%H:%M").time()


def _in_clause(items: Sequence[str]) -> Tuple[str, List[str]]:
    if not items:
        return "(NULL)", []
    return "(" + ",".join(["?"] * len(items)) + ")", [str(x) for x in items]


def _resolve_default_db_path() -> str:
    try:
        from settings import DB_PATH as SETTINGS_DB_PATH  # type: ignore

        txt = str(SETTINGS_DB_PATH or "").strip()
        if txt:
            return txt
    except Exception:
        pass
    return str(DEFAULT_DB_PATH)


def evaluate(
    db_path: Path,
    session_date: date,
    symbols: Sequence[str],
    expected_15m_bars: int,
    min_market_close_hhmm: str,
    require_hybrid_completed: bool,
) -> Tuple[List[str], List[str], Dict[str, Any]]:
    errs: List[str] = []
    warns: List[str] = []
    details: Dict[str, Any] = {
        "db_path": str(db_path),
        "session_date": str(session_date),
        "next_day": str(session_date + timedelta(days=1)),
        "symbols": list(symbols),
    }

    if not db_path.exists():
        errs.append(f"missing_db:{db_path}")
        return errs, warns, details

    cutoff_time = _safe_parse_time(min_market_close_hhmm)
    db_checks_ok = False
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {str(r[0]) for r in conn.execute("show tables").fetchall()}
        details["tables"] = sorted(tables)
        if "intraday_options_data" not in tables:
            errs.append("missing_table:intraday_options_data")
            return errs, warns, details
        if "intraday_options_data_60m" not in tables:
            errs.append("missing_table:intraday_options_data_60m")
            return errs, warns, details

        max_15m_ts = conn.execute("select max(ts) from intraday_options_data").fetchone()[0]
        details["intraday_15m_max_ts"] = str(max_15m_ts or "")
        if max_15m_ts is None:
            errs.append("intraday_15m_empty")
        else:
            max_15m_date = max_15m_ts.date()
            if max_15m_date < session_date:
                errs.append(f"intraday_15m_stale:max_date={max_15m_date}")
            elif max_15m_date == session_date and max_15m_ts.time() < cutoff_time:
                errs.append(
                    f"intraday_15m_incomplete_close:max_ts={max_15m_ts} cutoff={min_market_close_hhmm}"
                )

        max_60m_ts = conn.execute("select max(ts) from intraday_options_data_60m").fetchone()[0]
        details["intraday_60m_max_ts"] = str(max_60m_ts or "")
        if max_60m_ts is None:
            errs.append("intraday_60m_empty")

        in_clause, in_params = _in_clause([s.upper() for s in symbols])
        symbol_rows = conn.execute(
            f"""
            select symbol, count(*) as row_count, min(ts) as min_ts, max(ts) as max_ts
            from intraday_options_data
            where cast(ts as date) = ? and symbol in {in_clause}
            group by 1
            order by 1
            """,
            [session_date, *in_params],
        ).fetchall()
        details["session_symbol_rows_15m"] = [
            {
                "symbol": str(r[0]),
                "rows": int(r[1]),
                "min_ts": str(r[2]),
                "max_ts": str(r[3]),
            }
            for r in symbol_rows
        ]

        present_symbols = {str(r[0]).upper() for r in symbol_rows}
        missing_symbols = [s for s in [x.upper() for x in symbols] if s not in present_symbols]
        if missing_symbols:
            errs.append(f"missing_session_rows_symbols:{missing_symbols}")

        bars_by_contract = conn.execute(
            f"""
            with per_contract as (
              select symbol, strike, option_type, expiry_date, count(*) as bars
              from intraday_options_data
              where cast(ts as date) = ? and symbol in {in_clause}
              group by 1,2,3,4
            )
            select symbol,
                   count(*) as contracts,
                   min(bars) as min_bars,
                   max(bars) as max_bars,
                   sum(case when bars < ? then 1 else 0 end) as below_expected
            from per_contract
            group by 1
            order by 1
            """,
            [session_date, *in_params, int(expected_15m_bars)],
        ).fetchall()
        details["session_contract_bar_health_15m"] = [
            {
                "symbol": str(r[0]),
                "contracts": int(r[1]),
                "min_bars": int(r[2]),
                "max_bars": int(r[3]),
                "contracts_below_expected": int(r[4]),
            }
            for r in bars_by_contract
        ]
        for r in bars_by_contract:
            if int(r[4]) > 0:
                errs.append(
                    f"bars_below_expected:{r[0]} below={int(r[4])} expected={int(expected_15m_bars)}"
                )

        dup_15m = int(
            conn.execute(
                """
                select count(*) from (
                  select symbol, strike, option_type, expiry_date, ts, count(*) c
                  from intraday_options_data
                  where cast(ts as date) = ?
                  group by 1,2,3,4,5
                  having count(*) > 1
                ) t
                """,
                [session_date],
            ).fetchone()[0]
            or 0
        )
        details["duplicate_groups_15m_session"] = dup_15m
        if dup_15m > 0:
            errs.append(f"duplicate_groups_15m_session:{dup_15m}")

        rows_60m_session, min_60m_session, max_60m_session = conn.execute(
            """
            select count(*) as row_count, min(ts) as min_ts, max(ts) as max_ts
            from intraday_options_data_60m
            where cast(ts as date) = ?
            """,
            [session_date],
        ).fetchone()
        rows_60m_session = int(rows_60m_session or 0)
        details["rows_60m_session"] = rows_60m_session
        details["session_60m_min_ts"] = str(min_60m_session or "")
        details["session_60m_max_ts"] = str(max_60m_session or "")
        if rows_60m_session <= 0:
            errs.append("missing_session_rows_60m")

        dup_60m = int(
            conn.execute(
                """
                select count(*) from (
                  select symbol, strike, option_type, expiry_date, ts, count(*) c
                  from intraday_options_data_60m
                  where cast(ts as date) = ?
                  group by 1,2,3,4,5
                  having count(*) > 1
                ) t
                """,
                [session_date],
            ).fetchone()[0]
            or 0
        )
        details["duplicate_groups_60m_session"] = dup_60m
        if dup_60m > 0:
            errs.append(f"duplicate_groups_60m_session:{dup_60m}")
    finally:
        conn.close()

    db_checks_ok = len(errs) == 0

    if not SYNC_STATUS_PATH.exists():
        errs.append(f"missing_status_file:{SYNC_STATUS_PATH}")
    else:
        try:
            sync_status = _load_json(SYNC_STATUS_PATH)
            details["last_sync_status"] = {
                "sync_completion_status": str(sync_status.get("sync_completion_status", "") or ""),
                "pending_contracts": int(sync_status.get("pending_contracts", 0) or 0),
                "intraday_max_ts": str(sync_status.get("intraday_max_ts", "") or ""),
                "written_at": str(sync_status.get("written_at", "") or ""),
            }
            completion = str(sync_status.get("sync_completion_status", "") or "").strip().upper()
            if completion != "COMPLETE":
                msg = f"last_sync_not_complete:{completion or 'UNKNOWN'}"
                if db_checks_ok:
                    warns.append(f"{msg}:db_is_complete")
                else:
                    errs.append(msg)
            pending_contracts = int(sync_status.get("pending_contracts", 0) or 0)
            if pending_contracts > 0:
                msg = f"last_sync_pending_contracts:{pending_contracts}"
                if db_checks_ok:
                    warns.append(f"{msg}:db_is_complete")
                else:
                    errs.append(msg)
            intraday_max_ts = _safe_parse_dt(sync_status.get("intraday_max_ts"))
            if intraday_max_ts and intraday_max_ts.date() < session_date:
                msg = f"last_sync_intraday_max_stale:{intraday_max_ts.date()}"
                if db_checks_ok:
                    warns.append(f"{msg}:db_is_complete")
                else:
                    errs.append(msg)
            elif intraday_max_ts and intraday_max_ts.date() == session_date and intraday_max_ts.time() < cutoff_time:
                msg = (
                    f"last_sync_intraday_max_incomplete:{intraday_max_ts.time()} "
                    f"cutoff={min_market_close_hhmm}"
                )
                if db_checks_ok:
                    warns.append(f"{msg}:db_is_complete")
                else:
                    errs.append(msg)
        except Exception as exc:
            errs.append(f"last_sync_status_parse_failed:{type(exc).__name__}:{exc}")

    if require_hybrid_completed:
        if not HYBRID_PROGRESS_PATH.exists():
            errs.append(f"missing_hybrid_progress_file:{HYBRID_PROGRESS_PATH}")
        else:
            try:
                hybrid = _load_json(HYBRID_PROGRESS_PATH)
                phase = str(hybrid.get("phase", "") or "").strip().lower()
                finished_at = _safe_parse_dt(hybrid.get("finished_at"))
                rows_upserted_15m = int(
                    ((hybrid.get("hybrid", {}) if isinstance(hybrid.get("hybrid"), dict) else {}).get("rows_upserted_15m", 0) or 0)
                )
                contracts_total = int(
                    ((hybrid.get("hybrid", {}) if isinstance(hybrid.get("hybrid"), dict) else {}).get("contracts_total", 0) or 0)
                )
                contracts_completed = int(
                    ((hybrid.get("hybrid", {}) if isinstance(hybrid.get("hybrid"), dict) else {}).get("contracts_completed", 0) or 0)
                )
                details["hybrid_progress"] = {
                    "phase": phase,
                    "finished_at": str(hybrid.get("finished_at", "") or ""),
                    "rows_upserted_15m": rows_upserted_15m,
                    "contracts_total": contracts_total,
                    "contracts_completed": contracts_completed,
                    "hourly_60m_rows_in_window": int(hybrid.get("hourly_60m_rows_in_window", 0) or 0),
                }

                if phase != "completed":
                    errs.append(f"hybrid_phase_not_completed:{phase or 'unknown'}")
                if contracts_total > 0 and contracts_completed < contracts_total:
                    errs.append(
                        f"hybrid_contracts_incomplete:completed={contracts_completed}/{contracts_total}"
                    )
                if finished_at and finished_at.date() < session_date:
                    warns.append(f"hybrid_progress_old_finished_at:{finished_at.date()}")
                if rows_upserted_15m <= 0:
                    warns.append("hybrid_rows_upserted_15m_zero")
            except Exception as exc:
                errs.append(f"hybrid_progress_parse_failed:{type(exc).__name__}:{exc}")

    return errs, warns, details


def main() -> int:
    parser = argparse.ArgumentParser(
        description="DuckDB sync readiness checker for next-day trading use."
    )
    parser.add_argument(
        "--db-path",
        default=_resolve_default_db_path(),
        help="Path to DuckDB file (default from settings.DB_PATH).",
    )
    parser.add_argument(
        "--session-date",
        default=str(date.today()),
        help="Session date to validate (YYYY-MM-DD). Usually today for tomorrow readiness.",
    )
    parser.add_argument(
        "--symbols",
        default="NIFTY,BANKNIFTY",
        help="Comma-separated symbols requiring complete 15m bars for the session date.",
    )
    parser.add_argument(
        "--expected-15m-bars",
        type=int,
        default=25,
        help="Minimum expected 15m bars per active contract for session date.",
    )
    parser.add_argument(
        "--min-market-close-hhmm",
        default="15:15",
        help="Minimum required last ts time for session completion check (HH:MM).",
    )
    parser.add_argument(
        "--skip-hybrid-progress-check",
        action="store_true",
        help="Skip strict check that hybrid progress latest file is completed.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print compact JSON summary in addition to line output.",
    )
    args = parser.parse_args()

    try:
        session_date = date.fromisoformat(str(args.session_date))
    except ValueError:
        print("DUCKDB_SYNC_READINESS")
        print("status: NOT_READY")
        print(f"error: invalid_session_date:{args.session_date}")
        return 1

    symbols = [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()]
    errs, warns, details = evaluate(
        db_path=Path(str(args.db_path)),
        session_date=session_date,
        symbols=symbols,
        expected_15m_bars=int(args.expected_15m_bars),
        min_market_close_hhmm=str(args.min_market_close_hhmm),
        require_hybrid_completed=not bool(args.skip_hybrid_progress_check),
    )

    next_day = session_date + timedelta(days=1)
    print("DUCKDB_SYNC_READINESS")
    print(f"session_date: {session_date}")
    print(f"next_day: {next_day}")
    print(f"status: {'READY' if not errs else 'NOT_READY'}")
    for e in errs:
        print(f"error: {e}")
    for w in warns:
        print(f"warn: {w}")
    print(f"metric: intraday_15m_max_ts={details.get('intraday_15m_max_ts', '')}")
    print(f"metric: intraday_60m_max_ts={details.get('intraday_60m_max_ts', '')}")
    print(f"metric: duplicate_groups_15m_session={details.get('duplicate_groups_15m_session', '')}")
    print(f"metric: duplicate_groups_60m_session={details.get('duplicate_groups_60m_session', '')}")

    if bool(args.json):
        print("json:")
        print(json.dumps(details, indent=2, default=str))

    return 0 if not errs else 1


if __name__ == "__main__":
    raise SystemExit(main())
