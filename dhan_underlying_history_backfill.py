#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb
import pandas as pd
import requests

from dhan_intraday_backfill import (
    CFG_PATH,
    DB_PATH,
    IST,
    LOGS_DIR,
    TOK_PATH,
    UnderlyingRef,
    _build_underlying_security_map,
    _candidate_client_ids,
    _candidate_tokens,
    _effective_to_dt,
    _epoch_to_ist_naive,
    _fetch_csv_rows,
    _iter_chunks,
    _parse_symbols,
    _resolve_base_url,
    _safe_json,
    _validate_session,
)


def _ensure_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS underlying_intraday_data_15m (
            ts TIMESTAMP,
            date DATE,
            symbol VARCHAR,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            vol DOUBLE,
            oi DOUBLE,
            source VARCHAR,
            PRIMARY KEY (ts, symbol)
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS underlying_intraday_data_60m (
            ts TIMESTAMP,
            date DATE,
            symbol VARCHAR,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            vol DOUBLE,
            oi DOUBLE,
            source VARCHAR,
            source_row_count INTEGER,
            PRIMARY KEY (ts, symbol)
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS underlying_eod_data (
            date DATE,
            symbol VARCHAR,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            vol DOUBLE,
            oi DOUBLE,
            source VARCHAR,
            source_row_count INTEGER,
            PRIMARY KEY (date, symbol)
        )
        """
    )


def _fetch_underlying_ohlcv_history(
    *,
    session: requests.Session,
    base_url: str,
    token: str,
    client_id: str,
    symbol_to_underlying: Dict[str, UnderlyingRef],
    from_dt: datetime,
    to_dt: datetime,
    interval: str,
    timeout_sec: float,
    max_days_per_call: int,
    max_retries: int,
    min_gap_sec: float,
    next_call_at: List[float],
    source_tag: str,
) -> Tuple[List[Tuple[Any, ...]], Dict[str, Any]]:
    rows: List[Tuple[Any, ...]] = []
    stats: Dict[str, Any] = {
        "calls": 0,
        "ok_calls": 0,
        "rate_limited": 0,
        "errors": 0,
        "symbols_total": int(len(symbol_to_underlying)),
        "symbols_ok": 0,
        "rows_loaded": 0,
    }
    for sym, ref in symbol_to_underlying.items():
        symbol_rows = 0
        for c_from, c_to in _iter_chunks(from_dt, to_dt, max_days=max_days_per_call):
            payload = {
                "securityId": str(int(ref.security_id)),
                "exchangeSegment": str(ref.exchange_segment),
                "instrument": str(ref.instrument),
                "interval": str(interval),
                "oi": True,
                "fromDate": c_from.strftime("%Y-%m-%d %H:%M:%S"),
                "toDate": c_to.strftime("%Y-%m-%d %H:%M:%S"),
            }
            attempt = 0
            while True:
                wait_for = max(0.0, float(next_call_at[0]) - time.time())
                if wait_for > 0:
                    time.sleep(wait_for)
                next_call_at[0] = time.time() + max(0.0, float(min_gap_sec))

                stats["calls"] += 1
                try:
                    resp = session.post(
                        f"{base_url}/charts/intraday",
                        headers={
                            "access-token": token,
                            "client-id": client_id,
                            "Content-Type": "application/json",
                        },
                        json=payload,
                        timeout=timeout_sec,
                    )
                    obj = resp.json() if resp.content else {}
                except Exception:
                    obj = {}
                    resp = None

                status_code = int(getattr(resp, "status_code", 0) or 0)
                err_code = str(obj.get("errorCode") or "") if isinstance(obj, dict) else ""
                is_rate = status_code == 429 or err_code == "DH-904"
                if is_rate and attempt < max(0, int(max_retries)):
                    stats["rate_limited"] += 1
                    attempt += 1
                    backoff = min(8.0, 0.8 * (2 ** (attempt - 1)))
                    time.sleep(backoff)
                    continue

                if status_code != 200 or not isinstance(obj, dict):
                    stats["errors"] += 1
                    break

                ts_arr = obj.get("timestamp")
                if not isinstance(ts_arr, list) or not ts_arr:
                    stats["ok_calls"] += 1
                    break

                open_arr = obj.get("open") if isinstance(obj.get("open"), list) else []
                high_arr = obj.get("high") if isinstance(obj.get("high"), list) else []
                low_arr = obj.get("low") if isinstance(obj.get("low"), list) else []
                close_arr = obj.get("close") if isinstance(obj.get("close"), list) else []
                vol_arr = obj.get("volume") if isinstance(obj.get("volume"), list) else []
                oi_arr = obj.get("open_interest") if isinstance(obj.get("open_interest"), list) else []
                n = min(len(ts_arr), len(open_arr), len(high_arr), len(low_arr), len(close_arr), len(vol_arr))

                for i in range(n):
                    ts = _epoch_to_ist_naive(ts_arr[i])
                    if ts is None or ts.second != 0:
                        continue
                    try:
                        op = float(open_arr[i]) if open_arr[i] is not None else None
                        hi = float(high_arr[i]) if high_arr[i] is not None else None
                        lo = float(low_arr[i]) if low_arr[i] is not None else None
                        cl = float(close_arr[i]) if close_arr[i] is not None else None
                    except Exception:
                        continue
                    if op is None or hi is None or lo is None or cl is None:
                        continue
                    if min(op, hi, lo, cl) <= 0:
                        continue
                    vol = float(vol_arr[i]) if i < len(vol_arr) and vol_arr[i] is not None else 0.0
                    oi = float(oi_arr[i]) if i < len(oi_arr) and oi_arr[i] is not None else None
                    rows.append((ts, ts.date(), sym, op, hi, lo, cl, vol, oi, source_tag))
                    symbol_rows += 1
                stats["ok_calls"] += 1
                break

        if symbol_rows > 0:
            stats["symbols_ok"] += 1
            stats["rows_loaded"] += int(symbol_rows)
    return rows, stats


def _write_15m_rows(con: duckdb.DuckDBPyConnection, rows: Sequence[Tuple[Any, ...]]) -> int:
    if not rows:
        return 0
    con.executemany(
        """
        INSERT INTO underlying_intraday_data_15m (
            ts, date, symbol, open, high, low, close, vol, oi, source
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (ts, symbol) DO UPDATE SET
            open = EXCLUDED.open,
            high = EXCLUDED.high,
            low = EXCLUDED.low,
            close = EXCLUDED.close,
            vol = EXCLUDED.vol,
            oi = EXCLUDED.oi,
            source = EXCLUDED.source
        """,
        list(rows),
    )
    return int(len(rows))


def _refresh_aggregates(con: duckdb.DuckDBPyConnection, symbols: Sequence[str]) -> Dict[str, Any]:
    sym_list = [str(s or "").strip().upper() for s in symbols if str(s or "").strip()]
    if not sym_list:
        return {"rows_60m": 0, "rows_eod": 0}

    quoted = ",".join("'" + s.replace("'", "''") + "'" for s in sym_list)
    df = con.execute(
        f"""
        SELECT ts, date, symbol, open, high, low, close, vol, oi
        FROM underlying_intraday_data_15m
        WHERE symbol IN ({quoted})
        ORDER BY symbol, ts
        """
    ).fetchdf()
    if df.empty:
        return {"rows_60m": 0, "rows_eod": 0}

    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["ts", "date"]).copy()
    if df.empty:
        return {"rows_60m": 0, "rows_eod": 0}

    session_start = df["ts"].dt.normalize() + pd.Timedelta(hours=9, minutes=15)
    minute_offset = ((df["ts"] - session_start).dt.total_seconds() // 60).astype("int64")
    df = df.loc[minute_offset >= 0].copy()
    df["bucket60_index"] = (minute_offset // 60).astype("int64")
    df["bucket_ts"] = session_start.loc[df.index] + pd.to_timedelta(df["bucket60_index"], unit="h")
    df = df.sort_values(["symbol", "ts"], kind="mergesort")

    g60 = (
        df.groupby(["symbol", "bucket_ts"], sort=True)
        .agg(
            date=("date", "first"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            vol=("vol", "sum"),
            oi=("oi", "last"),
            source_row_count=("ts", "size"),
        )
        .reset_index()
        .rename(columns={"bucket_ts": "ts"})
    )
    g60["source"] = "derived_from_underlying_intraday_data_15m"

    geod = (
        df.groupby(["symbol", "date"], sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            vol=("vol", "sum"),
            oi=("oi", "last"),
            source_row_count=("ts", "size"),
        )
        .reset_index()
    )
    geod["source"] = "derived_from_underlying_intraday_data_15m"

    con.execute(f"DELETE FROM underlying_intraday_data_60m WHERE symbol IN ({quoted})")
    if not g60.empty:
        con.register("tmp_underlying_60m_df", g60)
        con.execute(
            """
            INSERT INTO underlying_intraday_data_60m
            SELECT
                CAST(ts AS TIMESTAMP),
                CAST(date AS DATE),
                CAST(symbol AS VARCHAR),
                CAST(open AS DOUBLE),
                CAST(high AS DOUBLE),
                CAST(low AS DOUBLE),
                CAST(close AS DOUBLE),
                CAST(vol AS DOUBLE),
                CAST(oi AS DOUBLE),
                CAST(source AS VARCHAR),
                CAST(source_row_count AS INTEGER)
            FROM tmp_underlying_60m_df
            """
        )
        con.unregister("tmp_underlying_60m_df")

    con.execute(f"DELETE FROM underlying_eod_data WHERE symbol IN ({quoted})")
    if not geod.empty:
        con.register("tmp_underlying_eod_df", geod)
        con.execute(
            """
            INSERT INTO underlying_eod_data
            SELECT
                CAST(date AS DATE),
                CAST(symbol AS VARCHAR),
                CAST(open AS DOUBLE),
                CAST(high AS DOUBLE),
                CAST(low AS DOUBLE),
                CAST(close AS DOUBLE),
                CAST(vol AS DOUBLE),
                CAST(oi AS DOUBLE),
                CAST(source AS VARCHAR),
                CAST(source_row_count AS INTEGER)
            FROM tmp_underlying_eod_df
            """
        )
        con.unregister("tmp_underlying_eod_df")

    return {"rows_60m": int(len(g60)), "rows_eod": int(len(geod))}


def _save_report(payload: Dict[str, Any]) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    out = LOGS_DIR / f"dhan_underlying_history_backfill_{ts}.json"
    blob = json.dumps(payload, indent=2, ensure_ascii=True, default=str)
    out.write_text(blob, encoding="utf-8")
    (LOGS_DIR / "dhan_underlying_history_backfill_latest.json").write_text(blob, encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone Dhan underlying OHLC backfill into DuckDB.")
    ap.add_argument("--backfill-days", type=int, default=400)
    ap.add_argument("--interval", type=str, default="15")
    ap.add_argument("--symbols", type=str, default="")
    ap.add_argument("--source-tag", type=str, default="dhan_underlying_history_15m")
    ap.add_argument("--max-days-per-call", type=int, default=90)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--min-gap-sec", type=float, default=0.25)
    ap.add_argument("--timeout-sec", type=float, default=20.0)
    ap.add_argument("--client-id", type=str, default="")
    ap.add_argument("--access-token", type=str, default="")
    ap.add_argument("--api-base-url", type=str, default="")
    ap.add_argument("--db-path", type=str, default=str(DB_PATH))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = _safe_json(CFG_PATH)
    tok = _safe_json(TOK_PATH)
    base_url = _resolve_base_url(cfg, tok, args.api_base_url)
    token_cands = _candidate_tokens(cfg, tok, args.access_token)
    client_cands = _candidate_client_ids(cfg, tok, args.client_id)
    if not token_cands:
        raise RuntimeError("No Dhan token candidate found.")
    if not client_cands:
        raise RuntimeError("No Dhan client-id candidate found.")

    token, client_id, profile = _validate_session(
        base_url=base_url,
        tokens=token_cands,
        client_ids=client_cands,
        timeout_sec=max(5.0, float(args.timeout_sec)),
    )

    cfg_symbols = [str(s).strip().upper() for s in (cfg.get("symbols") or []) if str(s).strip()]
    symbols = _parse_symbols(args.symbols) if str(args.symbols or "").strip() else cfg_symbols
    if not symbols:
        symbols = [
            "NIFTY",
            "BANKNIFTY",
            "SENSEX",
            "RELIANCE",
            "HDFCBANK",
            "BHARTIARTL",
            "ICICIBANK",
            "BAJFINANCE",
            "SBIN",
            "AXISBANK",
            "KOTAKBANK",
        ]

    session = requests.Session()
    idx_rows = _fetch_csv_rows(
        session=session,
        base_url=base_url,
        token=token,
        client_id=client_id,
        segment="IDX_I",
        timeout_sec=max(10.0, float(args.timeout_sec)),
    )
    eq_rows = _fetch_csv_rows(
        session=session,
        base_url=base_url,
        token=token,
        client_id=client_id,
        segment="NSE_EQ",
        timeout_sec=max(10.0, float(args.timeout_sec)),
    )
    symbol_to_underlying = _build_underlying_security_map(
        idx_rows=idx_rows,
        eq_rows=eq_rows,
        symbols=symbols,
    )
    if not symbol_to_underlying:
        raise RuntimeError("No underlying references resolved for requested symbols.")

    now_ist = datetime.now(IST)
    to_dt = _effective_to_dt(now_ist)
    from_dt = (to_dt - timedelta(days=max(1, int(args.backfill_days)))).replace(
        hour=9, minute=15, second=0, microsecond=0
    )
    if to_dt <= from_dt:
        to_dt = from_dt + timedelta(days=1)

    next_call_at = [0.0]
    rows, stats = _fetch_underlying_ohlcv_history(
        session=session,
        base_url=base_url,
        token=token,
        client_id=client_id,
        symbol_to_underlying=symbol_to_underlying,
        from_dt=from_dt,
        to_dt=to_dt,
        interval=str(args.interval),
        timeout_sec=max(5.0, float(args.timeout_sec)),
        max_days_per_call=max(1, int(args.max_days_per_call)),
        max_retries=max(0, int(args.max_retries)),
        min_gap_sec=max(0.0, float(args.min_gap_sec)),
        next_call_at=next_call_at,
        source_tag=str(args.source_tag or "dhan_underlying_history_15m").strip(),
    )

    inserted = int(len(rows))
    aggregate_stats = {"rows_60m": 0, "rows_eod": 0}
    if not args.dry_run:
        con = duckdb.connect(str(Path(str(args.db_path)).expanduser()))
        try:
            _ensure_tables(con)
            inserted = _write_15m_rows(con, rows)
            aggregate_stats = _refresh_aggregates(con, list(symbol_to_underlying.keys()))
        finally:
            con.close()

    payload = {
        "generated_at": datetime.now(IST).isoformat(),
        "mode": "dhan_underlying_history_backfill",
        "api_base_url_used": base_url,
        "profile": profile,
        "args": {
            "backfill_days": int(args.backfill_days),
            "interval": str(args.interval),
            "symbols": list(symbol_to_underlying.keys()),
            "source_tag": str(args.source_tag),
            "dry_run": bool(args.dry_run),
        },
        "selection": {
            "symbols_requested": int(len(symbols)),
            "symbols_with_underlying_map": int(len(symbol_to_underlying)),
        },
        "result": {
            "rows_upserted_15m": int(inserted),
            "rows_derived_60m": int(aggregate_stats.get("rows_60m", 0)),
            "rows_derived_eod": int(aggregate_stats.get("rows_eod", 0)),
            **stats,
        },
    }
    report_path = _save_report(payload)
    print(
        f"[UNDERLYING] symbols_ok={stats.get('symbols_ok',0)}/{stats.get('symbols_total',0)} "
        f"rows={stats.get('rows_loaded',0)} calls={stats.get('calls',0)} "
        f"rl={stats.get('rate_limited',0)} err={stats.get('errors',0)}"
    )
    print(f"ROWS_UPSERTED_15M={inserted}")
    print(f"ROWS_DERIVED_60M={aggregate_stats.get('rows_60m',0)}")
    print(f"ROWS_DERIVED_EOD={aggregate_stats.get('rows_eod',0)}")
    print(f"REPORT_JSON={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
