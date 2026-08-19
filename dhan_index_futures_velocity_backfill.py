#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import requests

from dhan_intraday_backfill import (
    CFG_PATH,
    IST,
    TOK_PATH,
    SYMBOL_ALIASES,
    _candidate_client_ids,
    _candidate_tokens,
    _effective_to_dt,
    _epoch_to_ist_naive,
    _fetch_csv_rows,
    _iter_chunks,
    _norm,
    _parse_date_str,
    _resolve_base_url,
    _safe_json,
    _validate_session,
)


ROOT = Path(__file__).resolve().parent
OHLC_ROOT = ROOT / "OhlcData"
VELOCITY_ROOT = OHLC_ROOT / "velocity_v2"
LOGS_DIR = ROOT / "logs"

OHLC_COLS = [
    "Symbol",
    "Name",
    "Expiry",
    "Datetime",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "OI",
    "Strike",
    "Type",
]

ALLOWED_INTERVALS = {1, 5, 15, 25, 60}


@dataclass(frozen=True)
class FutureContract:
    name: str
    symbol: str
    expiry: date
    security_id: int
    instrument: str
    exchange_segment: str


def _month_bucket(d: date) -> str:
    return d.strftime("%b%Y")


def _velocity_file_path(interval_min: int, d: date) -> Path:
    return VELOCITY_ROOT / "live" / f"{int(interval_min)}m" / str(d.year) / _month_bucket(d) / f"ohlc_{d.isoformat()}.parquet"


def _save_report(payload: Dict[str, Any]) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    out = LOGS_DIR / f"dhan_index_futures_velocity_backfill_{ts}.json"
    blob = json.dumps(payload, indent=2, ensure_ascii=True, default=str)
    out.write_text(blob, encoding="utf-8")
    (LOGS_DIR / "dhan_index_futures_velocity_backfill_latest.json").write_text(blob, encoding="utf-8")
    return out


def _parse_intervals(raw: str) -> List[int]:
    out: List[int] = []
    seen: set[int] = set()
    for token in str(raw or "").split(","):
        t = str(token or "").strip().lower()
        if not t:
            continue
        if t.endswith("m"):
            t = t[:-1]
        if not t.isdigit():
            continue
        iv = int(t)
        if iv not in ALLOWED_INTERVALS or iv in seen:
            continue
        seen.add(iv)
        out.append(iv)
    return out if out else [1]


def _parse_symbols(raw: str) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for token in str(raw or "").split(","):
        sym = str(token or "").strip().upper()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        out.append(sym)
    return out if out else ["NIFTY", "BANKNIFTY"]


def _match_symbol(row: Dict[str, str], symbols: Sequence[str]) -> str:
    pool = {
        _norm(row.get("UNDERLYING_SYMBOL")),
        _norm(row.get("SYMBOL_NAME")),
        _norm(row.get("DISPLAY_NAME")),
    }
    for sym in symbols:
        aliases = {_norm(sym)}
        for alias in SYMBOL_ALIASES.get(sym, ()):
            aliases.add(_norm(alias))
        if aliases.intersection(pool):
            return sym
    return ""


def _fut_symbol(name: str, expiry: date) -> str:
    return f"{str(name).upper()}{expiry.strftime('%y%b').upper()}FUT"


def _select_active_futures(
    *,
    fno_rows: Sequence[Dict[str, str]],
    symbols: Sequence[str],
    max_contracts_per_symbol: int,
    max_future_expiry_days: int,
) -> List[FutureContract]:
    today = datetime.now(IST).date()
    max_expiry = today + timedelta(days=max(15, int(max_future_expiry_days)))
    per_symbol: Dict[str, List[FutureContract]] = defaultdict(list)
    for row in fno_rows:
        sym = _match_symbol(row, symbols)
        if not sym:
            continue
        instrument = str(row.get("INSTRUMENT") or "").upper().strip()
        if "FUT" not in instrument:
            continue
        expiry = _parse_date_str(row.get("SM_EXPIRY_DATE"))
        if expiry is None or expiry < today or expiry > max_expiry:
            continue
        sid = str(row.get("SECURITY_ID") or "").strip()
        if not sid.isdigit():
            continue
        per_symbol[sym].append(
            FutureContract(
                name=sym,
                symbol=_fut_symbol(sym, expiry),
                expiry=expiry,
                security_id=int(sid),
                instrument=instrument,
                exchange_segment=str(row.get("__exchange_segment__") or "NSE_FNO").upper().strip() or "NSE_FNO",
            )
        )
    out: List[FutureContract] = []
    for sym in symbols:
        contracts = sorted(
            per_symbol.get(sym, []),
            key=lambda c: (c.expiry, c.symbol, c.security_id),
        )
        out.extend(contracts[: max(1, int(max_contracts_per_symbol))])
    return out


def _sanitize_rows(df: pd.DataFrame, interval_min: int) -> pd.DataFrame:
    if df.empty:
        return df
    work = df.copy()
    work["Datetime"] = pd.to_datetime(work["Datetime"], errors="coerce")
    work["Expiry"] = pd.to_datetime(work["Expiry"], errors="coerce").dt.date
    for col in ["Open", "High", "Low", "Close", "Strike"]:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    for col in ["Volume", "OI"]:
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0)
    work = work.dropna(subset=["Symbol", "Name", "Type", "Datetime", "Expiry", "Open", "High", "Low", "Close", "Strike"])
    work = work[(work["Open"] > 0) & (work["High"] > 0) & (work["Low"] > 0) & (work["Close"] > 0)]
    work["Datetime"] = work["Datetime"].dt.floor("min")
    if int(interval_min) > 1:
        work = work[work["Datetime"].dt.minute % int(interval_min) == 0]
    work["High"] = work[["Open", "High", "Low", "Close"]].max(axis=1)
    work["Low"] = work[["Open", "High", "Low", "Close"]].min(axis=1)
    work["Symbol"] = work["Symbol"].astype(str).str.upper().str.strip()
    work["Name"] = work["Name"].astype(str).str.upper().str.strip()
    work["Type"] = work["Type"].astype(str).str.upper().str.strip()
    work["Volume"] = work["Volume"].astype(float).clip(lower=0)
    work["OI"] = work["OI"].astype(float).clip(lower=0)
    work["Strike"] = work["Strike"].astype(float)
    work = work.drop_duplicates(subset=["Symbol", "Datetime", "Expiry", "Strike", "Type"], keep="last")
    work["Datetime"] = work["Datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return work[OHLC_COLS].sort_values(["Datetime", "Symbol"], kind="mergesort").reset_index(drop=True)


def _write_daily_buffer(interval_min: int, d: date, rows: List[Dict[str, Any]]) -> Dict[str, int]:
    out = {"rows_in": int(len(rows)), "rows_clean": 0, "rows_written": 0}
    if not rows:
        return out
    path = _velocity_file_path(interval_min, d)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_rows(pd.DataFrame(rows, columns=OHLC_COLS), interval_min=int(interval_min))
    out["rows_clean"] = int(len(clean))
    if clean.empty:
        return out
    if path.exists():
        try:
            existing = pd.read_parquet(path)
            if set(OHLC_COLS).issubset(existing.columns):
                merged = pd.concat([existing[OHLC_COLS], clean], ignore_index=True)
            else:
                merged = pd.concat([existing, clean], ignore_index=True)
            clean = _sanitize_rows(merged, interval_min=int(interval_min))
        except Exception:
            pass
    clean.to_parquet(path, index=False)
    out["rows_written"] = int(len(clean))
    return out


def _fetch_contract_rows(
    *,
    session: requests.Session,
    base_url: str,
    token: str,
    client_id: str,
    contract: FutureContract,
    from_dt: datetime,
    to_dt: datetime,
    interval_min: int,
    max_days_per_call: int,
    max_retries: int,
    min_gap_sec: float,
    timeout_sec: float,
    next_call_at: List[float],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {
        "calls": 0,
        "ok_calls": 0,
        "rate_limited": 0,
        "errors": 0,
        "invalid_input": 0,
        "first_ts": "",
        "last_ts": "",
    }
    for chunk_from, chunk_to in _iter_chunks(from_dt, to_dt, max_days=max_days_per_call):
        payload = {
            "securityId": str(int(contract.security_id)),
            "exchangeSegment": str(contract.exchange_segment),
            "instrument": str(contract.instrument),
            "interval": str(int(interval_min)),
            "oi": True,
            "fromDate": chunk_from.strftime("%Y-%m-%d %H:%M:%S"),
            "toDate": chunk_to.strftime("%Y-%m-%d %H:%M:%S"),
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
                resp = None
                obj = {}
            status_code = int(getattr(resp, "status_code", 0) or 0)
            err_code = str(obj.get("errorCode") or "") if isinstance(obj, dict) else ""
            is_rate = status_code == 429 or err_code == "DH-904"
            if is_rate and attempt < max(0, int(max_retries)):
                stats["rate_limited"] += 1
                attempt += 1
                time.sleep(min(8.0, 0.8 * (2 ** (attempt - 1))))
                continue
            if status_code != 200 or not isinstance(obj, dict):
                if err_code == "DH-905":
                    stats["invalid_input"] += 1
                else:
                    stats["errors"] += 1
                break
            ts_arr = obj.get("timestamp") if isinstance(obj.get("timestamp"), list) else []
            open_arr = obj.get("open") if isinstance(obj.get("open"), list) else []
            high_arr = obj.get("high") if isinstance(obj.get("high"), list) else []
            low_arr = obj.get("low") if isinstance(obj.get("low"), list) else []
            close_arr = obj.get("close") if isinstance(obj.get("close"), list) else []
            vol_arr = obj.get("volume") if isinstance(obj.get("volume"), list) else []
            oi_arr = obj.get("open_interest") if isinstance(obj.get("open_interest"), list) else []
            n = min(len(ts_arr), len(open_arr), len(high_arr), len(low_arr), len(close_arr), len(vol_arr))
            for idx in range(n):
                ts = _epoch_to_ist_naive(ts_arr[idx])
                if ts is None:
                    continue
                if not stats["first_ts"]:
                    stats["first_ts"] = ts.strftime("%Y-%m-%d %H:%M:%S")
                stats["last_ts"] = ts.strftime("%Y-%m-%d %H:%M:%S")
                rows.append(
                    {
                        "Symbol": contract.symbol,
                        "Name": contract.name,
                        "Expiry": contract.expiry.isoformat(),
                        "Datetime": ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "Open": float(open_arr[idx]) if open_arr[idx] is not None else None,
                        "High": float(high_arr[idx]) if high_arr[idx] is not None else None,
                        "Low": float(low_arr[idx]) if low_arr[idx] is not None else None,
                        "Close": float(close_arr[idx]) if close_arr[idx] is not None else None,
                        "Volume": float(vol_arr[idx]) if vol_arr[idx] is not None else 0.0,
                        "OI": float(oi_arr[idx]) if idx < len(oi_arr) and oi_arr[idx] is not None else 0.0,
                        "Strike": 0.0,
                        "Type": "FUT",
                    }
                )
            stats["ok_calls"] += 1
            break
    return rows, stats


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Backfill active Dhan index futures into OhlcData/velocity_v2/live.")
    ap.add_argument("--symbols", type=str, default="NIFTY,BANKNIFTY")
    ap.add_argument("--intervals", type=str, default="1")
    ap.add_argument("--backfill-days", type=int, default=365)
    ap.add_argument("--max-contracts-per-symbol", type=int, default=3)
    ap.add_argument("--max-future-expiry-days", type=int, default=120)
    ap.add_argument("--max-days-per-call", type=int, default=90)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--min-gap-sec", type=float, default=0.15)
    ap.add_argument("--timeout-sec", type=float, default=25.0)
    ap.add_argument("--client-id", type=str, default="")
    ap.add_argument("--access-token", type=str, default="")
    ap.add_argument("--api-base-url", type=str, default="")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main() -> int:
    args = _build_parser().parse_args()
    cfg = _safe_json(CFG_PATH)
    tok = _safe_json(TOK_PATH)
    base_url = _resolve_base_url(cfg, tok, args.api_base_url)
    token_cands = _candidate_tokens(cfg, tok, args.access_token)
    client_cands = _candidate_client_ids(cfg, tok, args.client_id)
    if not token_cands:
        raise RuntimeError("No Dhan token candidate found. Provide --access-token.")
    if not client_cands:
        raise RuntimeError("No Dhan client-id candidate found. Provide --client-id.")
    token, client_id, profile = _validate_session(
        base_url=base_url,
        tokens=token_cands,
        client_ids=client_cands,
        timeout_sec=max(5.0, float(args.timeout_sec)),
    )

    symbols = _parse_symbols(args.symbols)
    intervals = _parse_intervals(args.intervals)
    session = requests.Session()
    nse_fno_rows = _fetch_csv_rows(
        session=session,
        base_url=base_url,
        token=token,
        client_id=client_id,
        segment="NSE_FNO",
        timeout_sec=max(10.0, float(args.timeout_sec)),
    )
    tagged = [dict(row, __exchange_segment__="NSE_FNO") for row in nse_fno_rows]
    contracts = _select_active_futures(
        fno_rows=tagged,
        symbols=symbols,
        max_contracts_per_symbol=max(1, int(args.max_contracts_per_symbol)),
        max_future_expiry_days=max(15, int(args.max_future_expiry_days)),
    )
    if not contracts:
        raise RuntimeError("No active Dhan futures selected for requested symbols.")

    now_ist = datetime.now(IST)
    to_dt = _effective_to_dt(now_ist)
    from_dt = (to_dt - timedelta(days=max(1, int(args.backfill_days)))).replace(
        hour=9,
        minute=15,
        second=0,
        microsecond=0,
    )
    if to_dt <= from_dt:
        to_dt = from_dt + timedelta(days=1)

    next_call_at = [0.0]
    buffers: Dict[Tuple[int, date], List[Dict[str, Any]]] = defaultdict(list)
    files_touched: set[str] = set()
    results: List[Dict[str, Any]] = []

    for interval_min in intervals:
        for idx, contract in enumerate(contracts, start=1):
            rows, stats = _fetch_contract_rows(
                session=session,
                base_url=base_url,
                token=token,
                client_id=client_id,
                contract=contract,
                from_dt=from_dt,
                to_dt=to_dt,
                interval_min=int(interval_min),
                max_days_per_call=min(90, max(1, int(args.max_days_per_call))),
                max_retries=max(0, int(args.max_retries)),
                min_gap_sec=max(0.0, float(args.min_gap_sec)),
                timeout_sec=max(5.0, float(args.timeout_sec)),
                next_call_at=next_call_at,
            )
            if not args.dry_run:
                for row in rows:
                    day = datetime.strptime(str(row["Datetime"]), "%Y-%m-%d %H:%M:%S").date()
                    buffers[(int(interval_min), day)].append(row)
            results.append(
                {
                    "interval_min": int(interval_min),
                    "contract_index": idx,
                    "contract_total": len(contracts),
                    "name": contract.name,
                    "symbol": contract.symbol,
                    "expiry": str(contract.expiry),
                    "security_id": int(contract.security_id),
                    "rows": int(len(rows)),
                    "calls": int(stats.get("calls", 0)),
                    "ok_calls": int(stats.get("ok_calls", 0)),
                    "rate_limited": int(stats.get("rate_limited", 0)),
                    "errors": int(stats.get("errors", 0)),
                    "invalid_input": int(stats.get("invalid_input", 0)),
                    "first_ts": str(stats.get("first_ts") or ""),
                    "last_ts": str(stats.get("last_ts") or ""),
                }
            )
            print(
                f"[{idx}/{len(contracts)}] interval={interval_min}m {contract.symbol} "
                f"rows={len(rows)} calls={stats.get('calls',0)} rl={stats.get('rate_limited',0)} "
                f"err={stats.get('errors',0)} first={stats.get('first_ts','')} last={stats.get('last_ts','')}"
            )

    if not args.dry_run:
        for (interval_min, day), rows in sorted(buffers.items(), key=lambda item: (item[0][0], item[0][1])):
            meta = _write_daily_buffer(interval_min, day, rows)
            if int(meta.get("rows_written", 0)) > 0:
                files_touched.add(str(_velocity_file_path(interval_min, day)))

    report = {
        "generated_at": datetime.now(IST).isoformat(),
        "mode": "dhan_index_futures_velocity_backfill",
        "api_base_url_used": base_url,
        "profile": {
            "dhanClientId": str(profile.get("dhanClientId") or ""),
            "tokenValidity": str(profile.get("tokenValidity") or ""),
            "dataPlan": str(profile.get("dataPlan") or ""),
        },
        "args": {
            "symbols": symbols,
            "intervals": intervals,
            "backfill_days": int(args.backfill_days),
            "max_contracts_per_symbol": int(args.max_contracts_per_symbol),
            "max_future_expiry_days": int(args.max_future_expiry_days),
            "max_days_per_call": int(args.max_days_per_call),
            "dry_run": bool(args.dry_run),
        },
        "contracts_selected": [
            {
                "name": c.name,
                "symbol": c.symbol,
                "expiry": str(c.expiry),
                "security_id": int(c.security_id),
                "instrument": c.instrument,
                "exchange_segment": c.exchange_segment,
            }
            for c in contracts
        ],
        "results": results,
        "files_touched": sorted(files_touched),
        "files_touched_count": int(len(files_touched)),
    }
    out = _save_report(report)
    total_rows = sum(int(item.get("rows", 0)) for item in results)
    print(f"REPORT={out}")
    print(f"ROWS_TOTAL={total_rows}")
    print(f"FILES_TOUCHED={len(files_touched)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
