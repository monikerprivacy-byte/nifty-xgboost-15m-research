#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, Sequence

import duckdb

import check_duckdb_sync_readiness as duck_ready
from settings import NSE_HOLIDAYS


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PRIMARY_DB = DATA_DIR / "nifty_options_master.duckdb"
LAST_SYNC_STATUS = DATA_DIR / "last_sync_status.json"
LAST_SYNC_STATUS_LIVE = DATA_DIR / "last_sync_status_live.json"
LOW_BAR_QUARANTINE_TABLE = "intraday_options_data_low_bar_quarantine"
NSE_HOLIDAY_SET = {str(x).strip() for x in (NSE_HOLIDAYS or []) if str(x).strip()}


def _parse_date(raw: str) -> date:
    return datetime.strptime(str(raw).strip(), "%Y-%m-%d").date()


def _is_trading_day(value: date) -> bool:
    return value.weekday() < 5 and value.isoformat() not in NSE_HOLIDAY_SET


def latest_completed_trading_day(
    *,
    end_date: date,
    today: date | None = None,
    now_time: time | None = None,
    market_close: time = time(15, 30),
) -> date:
    current_date = today or date.today()
    current_time = now_time or datetime.now().time().replace(tzinfo=None)
    target = min(end_date, current_date)
    if target == current_date and (not _is_trading_day(target) or current_time < market_close):
        target -= timedelta(days=1)
    while not _is_trading_day(target):
        target -= timedelta(days=1)
    return target


def _connect_readonly(db_path: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(db_path), read_only=True)


def _quote_ident(value: str) -> str:
    return '"' + str(value).replace('"', '""') + '"'


def _db_session_complete(
    *,
    db_path: Path,
    session_date: date,
    symbols: Sequence[str],
    expected_15m_bars: int,
    min_market_close_hhmm: str,
) -> tuple[bool, Dict[str, Any]]:
    errs, warns, details = duck_ready.evaluate(
        db_path=db_path,
        session_date=session_date,
        symbols=symbols,
        expected_15m_bars=expected_15m_bars,
        min_market_close_hhmm=min_market_close_hhmm,
        require_hybrid_completed=False,
    )
    status_errors = tuple(
        e
        for e in errs
        if e.startswith("missing_status_file:")
        or e.startswith("last_sync_not_complete:")
        or e.startswith("last_sync_pending_contracts:")
        or e.startswith("last_sync_intraday_max_stale:")
        or e.startswith("last_sync_intraday_max_incomplete:")
    )
    non_status_errors = [e for e in errs if e not in status_errors]
    details["readiness_errors"] = errs
    details["readiness_warnings"] = warns
    details["status_only_errors"] = list(status_errors)
    details["non_status_errors"] = non_status_errors
    return len(non_status_errors) == 0, details


def _max_intraday_ts(db_path: Path) -> str:
    with _connect_readonly(db_path) as con:
        row = con.execute("select max(ts) from intraday_options_data").fetchone()
    return str((row[0] if row else None) or "")


def normalize_sync_status(
    *,
    db_path: Path,
    session_date: date,
    symbols: Sequence[str],
    expected_15m_bars: int,
    min_market_close_hhmm: str,
    apply: bool,
    mirror_live: bool,
) -> Dict[str, Any]:
    db_ok, details = _db_session_complete(
        db_path=db_path,
        session_date=session_date,
        symbols=symbols,
        expected_15m_bars=expected_15m_bars,
        min_market_close_hhmm=min_market_close_hhmm,
    )
    payload: Dict[str, Any] = {
        "ok": True,
        "sync_completion_status": "COMPLETE",
        "sync_pending_message": (
            f"Auto-normalized after verified primary DB readiness for {session_date.isoformat()}."
        ),
        "rows_inserted": 0,
        "contracts_processed": 0,
        "contracts_discovered": 0,
        "priority_symbols_count": len([s for s in symbols if s]),
        "data_provider_effective": "dhan",
        "intraday_max_ts": _max_intraday_ts(db_path) if db_ok else "",
        "pending_contracts": 0,
        "lock_skipped": False,
        "lock_owner": "",
        "written_at": datetime.now().replace(microsecond=0).isoformat(),
    }
    result = {
        "status": "READY_TO_NORMALIZE" if db_ok else "NOT_SAFE_TO_NORMALIZE",
        "session_date": session_date.isoformat(),
        "db_path": str(db_path),
        "targets": [str(LAST_SYNC_STATUS)]
        + ([str(LAST_SYNC_STATUS_LIVE)] if mirror_live else []),
        "payload": payload,
        "readiness_details": details,
        "applied": False,
    }
    if not db_ok:
        return result
    if apply:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        LAST_SYNC_STATUS.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if mirror_live:
            LAST_SYNC_STATUS_LIVE.write_text(
                json.dumps(payload, indent=2) + "\n",
                encoding="utf-8",
            )
        result["applied"] = True
    return result


def _in_clause(items: Sequence[str]) -> tuple[str, list[str]]:
    if not items:
        return "(NULL)", []
    return "(" + ",".join(["?"] * len(items)) + ")", [str(x) for x in items]


def _parse_ts(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value))
    except Exception:
        return None


def _low_bar_safety_snapshot(
    con: duckdb.DuckDBPyConnection,
    *,
    session_date: date,
    symbols: Sequence[str],
    expected_15m_bars: int,
    min_market_close_hhmm: str,
) -> Dict[str, Any]:
    in_clause, in_params = _in_clause([s.upper() for s in symbols])
    cutoff = datetime.strptime(min_market_close_hhmm, "%H:%M").time()
    max_15m_ts = con.execute("select max(ts) from intraday_options_data").fetchone()[0]
    max_60m_ts = con.execute("select max(ts) from intraday_options_data_60m").fetchone()[0]
    dup_15m = int(
        con.execute(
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
    dup_60m = int(
        con.execute(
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
    symbol_rows = con.execute(
        f"""
        select symbol, count(*) as row_count, min(ts) as min_ts, max(ts) as max_ts
        from intraday_options_data
        where cast(ts as date) = ? and symbol in {in_clause}
        group by 1
        order by 1
        """,
        [session_date, *in_params],
    ).fetchall()
    low_contracts = con.execute(
        f"""
        with per_contract as (
          select symbol, strike, option_type, expiry_date, count(*) as bars, min(ts) as min_ts, max(ts) as max_ts
          from intraday_options_data
          where cast(ts as date) = ? and symbol in {in_clause}
          group by 1,2,3,4
        )
        select symbol, strike, option_type, expiry_date, bars, min_ts, max_ts
        from per_contract
        where bars < ?
        order by symbol, expiry_date, strike, option_type
        """,
        [session_date, *in_params, int(expected_15m_bars)],
    ).fetchall()
    rows_60m_session = int(
        con.execute(
            "select count(*) from intraday_options_data_60m where cast(ts as date) = ?",
            [session_date],
        ).fetchone()[0]
        or 0
    )
    parsed_15m = _parse_ts(max_15m_ts)
    parsed_60m = _parse_ts(max_60m_ts)
    return {
        "session_date": session_date.isoformat(),
        "symbols": [s.upper() for s in symbols],
        "expected_15m_bars": int(expected_15m_bars),
        "min_market_close_hhmm": min_market_close_hhmm,
        "intraday_15m_max_ts": str(max_15m_ts or ""),
        "intraday_60m_max_ts": str(max_60m_ts or ""),
        "intraday_15m_fresh": bool(
            parsed_15m and parsed_15m.date() == session_date and parsed_15m.time() >= cutoff
        ),
        "intraday_60m_present": bool(parsed_60m and parsed_60m.date() >= session_date),
        "duplicate_groups_15m_session": dup_15m,
        "duplicate_groups_60m_session": dup_60m,
        "rows_60m_session": rows_60m_session,
        "session_symbol_rows_15m": [
            {
                "symbol": str(r[0]),
                "rows": int(r[1]),
                "min_ts": str(r[2]),
                "max_ts": str(r[3]),
            }
            for r in symbol_rows
        ],
        "low_contracts": [
            {
                "symbol": str(r[0]),
                "strike": float(r[1]) if r[1] is not None else None,
                "option_type": str(r[2]),
                "expiry_date": str(r[3]),
                "bars": int(r[4]),
                "min_ts": str(r[5]),
                "max_ts": str(r[6]),
            }
            for r in low_contracts
        ],
        "low_contract_count": len(low_contracts),
        "low_row_count": sum(int(r[4]) for r in low_contracts),
    }


def quarantine_low_bar_contracts(
    *,
    db_path: Path,
    session_date: date,
    symbols: Sequence[str],
    expected_15m_bars: int,
    min_market_close_hhmm: str,
    max_low_contracts: int,
    max_low_rows: int,
    audit_dir: Path,
    apply: bool,
) -> Dict[str, Any]:
    db_path = db_path.expanduser()
    audit_dir = audit_dir.expanduser()
    quarantine_id = f"low_bar_{session_date.isoformat()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    result: Dict[str, Any] = {
        "status": "UNKNOWN",
        "applied": False,
        "db_path": str(db_path),
        "session_date": session_date.isoformat(),
        "quarantine_table": LOW_BAR_QUARANTINE_TABLE,
        "quarantine_id": quarantine_id,
        "audit_path": "",
        "safety_errors": [],
    }
    if not db_path.exists():
        result["status"] = "UNSAFE"
        result["safety_errors"].append(f"missing_db:{db_path}")
        return result

    con = duckdb.connect(str(db_path), read_only=False)
    try:
        tables = {str(r[0]) for r in con.execute("show tables").fetchall()}
        if "intraday_options_data" not in tables or "intraday_options_data_60m" not in tables:
            result["status"] = "UNSAFE"
            result["safety_errors"].append("missing_required_intraday_tables")
            return result

        snapshot = _low_bar_safety_snapshot(
            con,
            session_date=session_date,
            symbols=symbols,
            expected_15m_bars=expected_15m_bars,
            min_market_close_hhmm=min_market_close_hhmm,
        )
        result["snapshot"] = snapshot
        low_contracts = snapshot["low_contracts"]
        if not low_contracts:
            result["status"] = "NO_ACTION"
            return result
        if not snapshot["intraday_15m_fresh"]:
            result["safety_errors"].append("intraday_15m_not_fresh_for_session")
        if not snapshot["intraday_60m_present"] or int(snapshot["rows_60m_session"]) <= 0:
            result["safety_errors"].append("intraday_60m_not_present_for_session")
        if int(snapshot["duplicate_groups_15m_session"]) > 0:
            result["safety_errors"].append(
                f"duplicate_groups_15m_session:{snapshot['duplicate_groups_15m_session']}"
            )
        if int(snapshot["duplicate_groups_60m_session"]) > 0:
            result["safety_errors"].append(
                f"duplicate_groups_60m_session:{snapshot['duplicate_groups_60m_session']}"
            )
        if int(snapshot["low_contract_count"]) > int(max_low_contracts):
            result["safety_errors"].append(
                f"too_many_low_contracts:{snapshot['low_contract_count']} max={max_low_contracts}"
            )
        if int(snapshot["low_row_count"]) > int(max_low_rows):
            result["safety_errors"].append(
                f"too_many_low_rows:{snapshot['low_row_count']} max={max_low_rows}"
            )
        if result["safety_errors"]:
            result["status"] = "UNSAFE"
            return result

        audit_dir.mkdir(parents=True, exist_ok=True)
        audit_path = audit_dir / f"{quarantine_id}.json"
        result["audit_path"] = str(audit_path)
        result["status"] = "READY_TO_QUARANTINE"
        audit_path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
        if not apply:
            return result

        con.execute("begin transaction")
        try:
            in_clause, in_params = _in_clause([s.upper() for s in symbols])
            con.execute(
                f"""
                create temp table low_bar_contracts_to_quarantine as
                with per_contract as (
                  select symbol, strike, option_type, expiry_date, count(*) as bars
                  from intraday_options_data
                  where cast(ts as date) = ? and symbol in {in_clause}
                  group by 1,2,3,4
                )
                select symbol, strike, option_type, expiry_date
                from per_contract
                where bars < ?
                """,
                [session_date, *in_params, int(expected_15m_bars)],
            )
            source_cols = [
                str(r[1])
                for r in con.execute("pragma table_info('intraday_options_data')").fetchall()
            ]
            col_defs = ", ".join(f"t.{_quote_ident(c)}" for c in source_cols)
            target_cols = ", ".join(_quote_ident(c) for c in source_cols)
            con.execute(
                f"""
                create table if not exists {_quote_ident(LOW_BAR_QUARANTINE_TABLE)} as
                select *,
                       cast(NULL as varchar) as quarantine_id,
                       cast(NULL as timestamp) as quarantined_at,
                       cast(NULL as varchar) as quarantine_reason,
                       cast(NULL as varchar) as audit_path
                from intraday_options_data
                where 1 = 0
                """
            )
            rows_to_quarantine = int(
                con.execute(
                    """
                    select count(*)
                    from intraday_options_data t
                    where cast(t.ts as date) = ?
                      and exists (
                        select 1
                        from low_bar_contracts_to_quarantine c
                        where t.symbol = c.symbol
                          and t.strike is not distinct from c.strike
                          and t.option_type = c.option_type
                          and t.expiry_date is not distinct from c.expiry_date
                      )
                    """,
                    [session_date],
                ).fetchone()[0]
                or 0
            )
            con.execute(
                f"""
                insert into {_quote_ident(LOW_BAR_QUARANTINE_TABLE)}
                ({target_cols}, quarantine_id, quarantined_at, quarantine_reason, audit_path)
                select {col_defs},
                       ? as quarantine_id,
                       current_timestamp as quarantined_at,
                       ? as quarantine_reason,
                       ? as audit_path
                from intraday_options_data t
                where cast(t.ts as date) = ?
                  and exists (
                    select 1
                    from low_bar_contracts_to_quarantine c
                    where t.symbol = c.symbol
                      and t.strike is not distinct from c.strike
                      and t.option_type = c.option_type
                      and t.expiry_date is not distinct from c.expiry_date
                  )
                """,
                [
                    quarantine_id,
                    f"below_{expected_15m_bars}_15m_bars_after_provider_retry",
                    str(audit_path),
                    session_date,
                ],
            )
            con.execute(
                """
                delete from intraday_options_data as t
                where cast(t.ts as date) = ?
                  and exists (
                    select 1
                    from low_bar_contracts_to_quarantine c
                    where t.symbol = c.symbol
                      and t.strike is not distinct from c.strike
                      and t.option_type = c.option_type
                      and t.expiry_date is not distinct from c.expiry_date
                  )
                """,
                [session_date],
            )
            result["rows_quarantined"] = rows_to_quarantine
            result["rows_deleted"] = rows_to_quarantine
            result["applied"] = True
            result["status"] = "QUARANTINED"
            audit_path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
            con.execute("commit")
        except Exception:
            con.execute("rollback")
            raise
    finally:
        con.close()
    return result


def _symbols(raw: str) -> list[str]:
    return [s.strip().upper() for s in str(raw or "").split(",") if s.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Small helpers for self-healing full backfill readiness.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    date_ap = sub.add_parser("resolve-date", help="Resolve latest completed trading session date.")
    date_ap.add_argument("--end-date", required=True)

    norm_ap = sub.add_parser("normalize-status", help="Normalize last sync status only after DB readiness is clean.")
    norm_ap.add_argument("--db-path", default=str(PRIMARY_DB))
    norm_ap.add_argument("--session-date", required=True)
    norm_ap.add_argument("--symbols", default="NIFTY,BANKNIFTY")
    norm_ap.add_argument("--expected-15m-bars", type=int, default=25)
    norm_ap.add_argument("--min-market-close-hhmm", default="15:15")
    norm_ap.add_argument("--apply", action="store_true")
    norm_ap.add_argument("--mirror-live", action="store_true")

    q_ap = sub.add_parser(
        "quarantine-low-bars",
        help="Move isolated below-floor 15m contracts to an audit table when session health is otherwise clean.",
    )
    q_ap.add_argument("--db-path", default=str(PRIMARY_DB))
    q_ap.add_argument("--session-date", required=True)
    q_ap.add_argument("--symbols", default="NIFTY,BANKNIFTY")
    q_ap.add_argument("--expected-15m-bars", type=int, default=25)
    q_ap.add_argument("--min-market-close-hhmm", default="15:15")
    q_ap.add_argument("--max-low-contracts", type=int, default=10)
    q_ap.add_argument("--max-low-rows", type=int, default=500)
    q_ap.add_argument("--audit-dir", default=str(ROOT / "logs" / "readiness_quarantine"))
    q_ap.add_argument("--apply", action="store_true")

    args = ap.parse_args()
    if args.cmd == "resolve-date":
        print(latest_completed_trading_day(end_date=_parse_date(args.end_date)).isoformat())
        return 0

    if args.cmd == "normalize-status":
        result = normalize_sync_status(
            db_path=Path(str(args.db_path)).expanduser(),
            session_date=_parse_date(args.session_date),
            symbols=_symbols(str(args.symbols)),
            expected_15m_bars=int(args.expected_15m_bars),
            min_market_close_hhmm=str(args.min_market_close_hhmm),
            apply=bool(args.apply),
            mirror_live=bool(args.mirror_live),
        )
        print(json.dumps(result, indent=2, default=str))
        return 0 if result["status"] == "READY_TO_NORMALIZE" else 1

    if args.cmd == "quarantine-low-bars":
        result = quarantine_low_bar_contracts(
            db_path=Path(str(args.db_path)).expanduser(),
            session_date=_parse_date(args.session_date),
            symbols=_symbols(str(args.symbols)),
            expected_15m_bars=int(args.expected_15m_bars),
            min_market_close_hhmm=str(args.min_market_close_hhmm),
            max_low_contracts=int(args.max_low_contracts),
            max_low_rows=int(args.max_low_rows),
            audit_dir=Path(str(args.audit_dir)).expanduser(),
            apply=bool(args.apply),
        )
        print(json.dumps(result, indent=2, default=str))
        return 0 if result["status"] in {"NO_ACTION", "READY_TO_QUARANTINE", "QUARANTINED"} else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
