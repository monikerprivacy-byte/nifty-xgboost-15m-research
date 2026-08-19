#!/usr/bin/env python3
"""
Hybrid intraday sync (safe additive mode).

What it does:
1) Runs existing Upstox intraday sync as the base backfill (optional).
2) Augments contracts using FYERS + mStock historical APIs.
3) Upserts merged intraday candles into intraday_options_data.
4) Optionally builds/updates 60m candles into intraday_options_data_60m.

Design goal: no breaking changes to existing live/runtime paths.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import duckdb
import requests

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from settings import DB_PATH, UPSTOX_INTRADAY_SYNC_CONFIG  # noqa: E402
from upstox_intraday_sync import (  # noqa: E402
    OptionContract,
    discover_priority_option_contracts,
    sync_upstox_intraday_15m,
)
from utils.live_market import (  # noqa: E402
    fetch_upstox_historical_candles,
    fyers_candidate_matches_requested_expiry,
    fyers_option_symbol_candidates,
    mstock_resolve_exchange_token,
)


IST = timezone(timedelta(hours=5, minutes=30))
FYERS_STRICT_EXPIRY_GUARD = str(os.getenv("FYERS_STRICT_EXPIRY_GUARD", "1")).strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}


@dataclass(frozen=True)
class BrokerCreds:
    upstox_api_key: str
    upstox_access_token: str
    fyers_client_id: str
    fyers_access_token: str
    mstock_api_key: str
    mstock_access_token: str


@dataclass(frozen=True)
class ProviderRuntimePolicy:
    max_parallel: Dict[str, int]
    min_gap_sec: Dict[str, float]
    retry_rate_limit: int
    retry_backoff_sec: float
    retry_jitter_sec: float


class ProviderLimiter:
    """Cross-thread provider limiter: per-provider semaphore + min-gap pacing."""

    def __init__(self, providers: Sequence[str], max_parallel: Dict[str, int], min_gap_sec: Dict[str, float]) -> None:
        self._providers = [str(p).strip().lower() for p in providers if str(p).strip()]
        self._sems: Dict[str, threading.BoundedSemaphore] = {}
        self._locks: Dict[str, threading.Lock] = {}
        self._next_allowed: Dict[str, float] = {}
        self._min_gap_sec: Dict[str, float] = {}
        for p in self._providers:
            self._sems[p] = threading.BoundedSemaphore(max(1, int(max_parallel.get(p, 1) or 1)))
            self._locks[p] = threading.Lock()
            self._next_allowed[p] = 0.0
            self._min_gap_sec[p] = max(0.0, float(min_gap_sec.get(p, 0.0) or 0.0))

    @contextmanager
    def acquire(self, provider: str) -> Iterable[None]:
        p = str(provider or "").strip().lower()
        sem = self._sems.get(p)
        if sem is None:
            yield
            return

        sem.acquire()
        try:
            gap = float(self._min_gap_sec.get(p, 0.0) or 0.0)
            if gap > 0:
                while True:
                    wait_sec = 0.0
                    lk = self._locks[p]
                    with lk:
                        now = time.monotonic()
                        nxt = float(self._next_allowed.get(p, 0.0) or 0.0)
                        if now >= nxt:
                            self._next_allowed[p] = now + gap
                            wait_sec = 0.0
                        else:
                            wait_sec = max(0.0, nxt - now)
                    if wait_sec <= 0.0:
                        break
                    time.sleep(min(wait_sec, 0.25))
            yield
        finally:
            sem.release()


def _iso_now() -> str:
    return datetime.now().isoformat()


def _to_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None


def _parse_date(v: str) -> date:
    return datetime.strptime(str(v).strip(), "%Y-%m-%d").date()


def _normalize_interval(v: str) -> str:
    raw = str(v or "").strip().lower()
    if raw in {"1minute", "1m", "1min"}:
        return "1minute"
    if raw in {"15minute", "15m", "15min"}:
        return "15minute"
    return "15minute"


def _interval_tag(v: str) -> str:
    iv = _normalize_interval(v)
    return "1m" if iv == "1minute" else "15m"


def _fyers_resolution(v: str) -> str:
    iv = _normalize_interval(v)
    return "1" if iv == "1minute" else "15"


def _mstock_interval(v: str) -> str:
    iv = _normalize_interval(v)
    return "ONE_MINUTE" if iv == "1minute" else "FIFTEEN_MINUTE"


def _source_tag(provider: str, interval: str) -> str:
    return f"HYBRID_{str(provider or '').strip().upper()}_{_interval_tag(interval).upper()}"


def _source_interval_minutes(source_tag: str) -> int:
    src = str(source_tag or "").strip().upper()
    if "_1M" in src:
        return 1
    if "_15M" in src:
        return 15
    return 15


def _align_ts_to_interval(ts: datetime, interval_minutes: int, strict: bool = True) -> Optional[datetime]:
    out = ts.replace(second=0, microsecond=0)
    mins = max(1, int(interval_minutes or 1))
    if mins <= 1:
        if strict and ts.second != 0:
            return None
        return out
    rem = out.minute % mins
    if strict and (ts.second != 0 or rem != 0):
        return None
    if rem != 0:
        out = out - timedelta(minutes=rem)
    return out


def _is_rate_limited_error(err: str) -> bool:
    raw = str(err or "").strip().lower()
    if not raw:
        return False
    needles = (
        "request limit reached",
        "rate limit",
        "too many requests",
        "http429",
        "http 429",
        "throttle",
        "quota",
    )
    return any(n in raw for n in needles)


def _parse_provider_int_map(raw: str, defaults: Dict[str, int]) -> Dict[str, int]:
    out = {k: max(1, int(v)) for k, v in defaults.items()}
    txt = str(raw or "").strip()
    if not txt:
        return out
    for token in txt.split(","):
        token = str(token or "").strip()
        if not token or "=" not in token:
            continue
        key, val = token.split("=", 1)
        p = str(key or "").strip().lower()
        if p not in out:
            continue
        try:
            out[p] = max(1, int(str(val or "").strip() or "1"))
        except Exception:
            continue
    return out


def _parse_provider_float_map(raw: str, defaults: Dict[str, float]) -> Dict[str, float]:
    out = {k: max(0.0, float(v)) for k, v in defaults.items()}
    txt = str(raw or "").strip()
    if not txt:
        return out
    for token in txt.split(","):
        token = str(token or "").strip()
        if not token or "=" not in token:
            continue
        key, val = token.split("=", 1)
        p = str(key or "").strip().lower()
        if p not in out:
            continue
        try:
            out[p] = max(0.0, float(str(val or "").strip() or "0"))
        except Exception:
            continue
    return out


def _iter_request_chunks(
    from_dt: datetime,
    to_dt: datetime,
    days_per_chunk: int,
) -> Iterable[Tuple[datetime, datetime]]:
    span_days = max(1, int(days_per_chunk))
    start_date = from_dt.date()
    end_date = to_dt.date()
    cur = start_date
    while cur <= end_date:
        chunk_end_date = min(cur + timedelta(days=span_days - 1), end_date)
        chunk_from = datetime(cur.year, cur.month, cur.day, from_dt.hour, from_dt.minute, from_dt.second)
        chunk_to = datetime(
            chunk_end_date.year,
            chunk_end_date.month,
            chunk_end_date.day,
            to_dt.hour,
            to_dt.minute,
            to_dt.second,
        )
        if chunk_from < from_dt:
            chunk_from = from_dt
        if chunk_to > to_dt:
            chunk_to = to_dt
        if chunk_from <= chunk_to:
            yield chunk_from, chunk_to
        cur = chunk_end_date + timedelta(days=1)


def _parse_any_ts(v: Any) -> Optional[datetime]:
    if isinstance(v, datetime):
        if v.tzinfo is not None:
            return v.astimezone(IST).replace(tzinfo=None)
        return v
    if isinstance(v, (int, float)):
        fv = float(v)
        if fv > 1e12:
            fv = fv / 1000.0
        return datetime.fromtimestamp(fv, tz=timezone.utc).astimezone(IST).replace(tzinfo=None)
    s = str(v or "").strip()
    if not s:
        return None
    if s.isdigit():
        return _parse_any_ts(float(s))
    s2 = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s2)
        if dt.tzinfo is not None:
            return dt.astimezone(IST).replace(tzinfo=None)
        return dt
    except Exception:
        pass
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            continue
    return None


def _load_live_cfg() -> Dict[str, Any]:
    p = ROOT / "data" / "live_gateway_config.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _resolve_symbols(args_symbols: str, cfg: Dict[str, Any]) -> List[str]:
    if args_symbols.strip():
        vals = [x.strip().upper() for x in args_symbols.split(",") if x.strip()]
        return sorted(list(dict.fromkeys(vals)))
    raw = cfg.get("symbols")
    if isinstance(raw, list):
        vals = [str(x).strip().upper() for x in raw if str(x).strip()]
        if vals:
            return sorted(list(dict.fromkeys(vals)))
    return ["NIFTY", "BANKNIFTY"]


def _load_creds(cfg: Dict[str, Any]) -> BrokerCreds:
    up = cfg.get("upstox", {}) if isinstance(cfg.get("upstox", {}), dict) else {}
    fy = cfg.get("fyers", {}) if isinstance(cfg.get("fyers", {}), dict) else {}
    ms = cfg.get("mstock_typea", {}) if isinstance(cfg.get("mstock_typea", {}), dict) else {}
    return BrokerCreds(
        upstox_api_key=str(up.get("api_key", "") or "").strip(),
        upstox_access_token=str(up.get("access_token", "") or "").strip(),
        fyers_client_id=str(fy.get("client_id", "") or "").strip(),
        fyers_access_token=str(fy.get("access_token", "") or "").strip(),
        mstock_api_key=str(ms.get("api_key", "") or "").strip(),
        mstock_access_token=str(ms.get("access_token", "") or "").strip(),
    )


def _latest_spot_map(symbols: Sequence[str]) -> Dict[str, float]:
    syms = [s.strip().upper() for s in symbols if s.strip()]
    if not syms:
        return {}
    placeholders = ",".join(["?"] * len(syms))
    q = f"""
        WITH latest AS (
          SELECT symbol, MAX(date) AS mx
          FROM options_data
          WHERE symbol IN ({placeholders})
          GROUP BY 1
        )
        SELECT o.symbol, AVG(o.underlying_price) AS px
        FROM options_data o
        JOIN latest l
          ON o.symbol = l.symbol
         AND o.date = l.mx
        WHERE o.underlying_price IS NOT NULL
        GROUP BY 1
    """
    out: Dict[str, float] = {}
    try:
        with duckdb.connect(DB_PATH, read_only=True) as conn:
            for sym, px in conn.execute(q, syms).fetchall():
                fpx = _to_float(px)
                if fpx and fpx > 0:
                    out[str(sym).strip().upper()] = float(fpx)
    except Exception:
        return {}
    return out


def _select_contracts(
    contracts: Sequence[OptionContract],
    spot_map: Dict[str, float],
    max_expiries_per_symbol: int,
    max_strikes_per_side: int,
    max_contracts: int,
) -> List[OptionContract]:
    by_symbol: Dict[str, List[OptionContract]] = {}
    for c in contracts:
        by_symbol.setdefault(c.symbol, []).append(c)

    out: List[OptionContract] = []
    for symbol, rows in by_symbol.items():
        expiries = sorted({r.expiry_date for r in rows})
        keep_exp = set(expiries[: max(1, int(max_expiries_per_symbol))])
        rows = [r for r in rows if r.expiry_date in keep_exp]
        spot = _to_float(spot_map.get(symbol))
        for exp in sorted(keep_exp):
            for side in ("CE", "PE"):
                side_rows = [r for r in rows if r.expiry_date == exp and r.option_type == side]
                if not side_rows:
                    continue
                if spot and spot > 0:
                    side_rows.sort(key=lambda x: (abs(float(x.strike) - float(spot)), float(x.strike)))
                else:
                    side_rows.sort(key=lambda x: float(x.strike))
                out.extend(side_rows[: max(1, int(max_strikes_per_side))])

    uniq: Dict[str, OptionContract] = {}
    for c in out:
        uniq[c.instrument_key] = c
    picked = sorted(
        uniq.values(),
        key=lambda x: (x.symbol, x.expiry_date, x.option_type, x.strike),
    )
    if max_contracts > 0:
        picked = picked[: int(max_contracts)]
    return picked


def _parse_contract_from_detail(row: Dict[str, Any]) -> Optional[OptionContract]:
    try:
        key = str(row.get("instrument_key", "") or "").strip()
        symbol = str(row.get("symbol", "") or "").strip().upper()
        side = str(row.get("option_type", "") or "").strip().upper()
        strike = float(row.get("strike"))
        exp_raw = row.get("expiry_date")
        if isinstance(exp_raw, date):
            exp = exp_raw
        else:
            exp = _parse_date(str(exp_raw))
        if not symbol or side not in {"CE", "PE"} or strike <= 0:
            return None
        return OptionContract(
            instrument_key=key,
            symbol=symbol,
            strike=float(strike),
            option_type=side,
            expiry_date=exp,
            trading_symbol=str(row.get("trading_symbol", "") or ""),
        )
    except Exception:
        return None


def _contracts_from_base_summary(summary: Dict[str, Any]) -> List[OptionContract]:
    details = summary.get("details", [])
    if not isinstance(details, list):
        return []
    out: Dict[str, OptionContract] = {}
    for d in details:
        if not isinstance(d, dict):
            continue
        status = str(d.get("status", "") or "").strip().lower()
        candles = int(d.get("candles_fetched", 0) or 0)
        rows_ins = int(d.get("rows_inserted", 0) or 0)
        is_bad = status not in {"ok", "success"} or candles <= 0 or rows_ins <= 0
        if not is_bad:
            continue
        c = _parse_contract_from_detail(d)
        if c is None:
            continue
        key = c.instrument_key or f"{c.symbol}|{c.option_type}|{c.expiry_date}|{int(c.strike)}"
        out[key] = c
    return sorted(out.values(), key=lambda x: (x.symbol, x.expiry_date, x.option_type, x.strike))


def _normalize_rows(
    contract: OptionContract,
    source_tag: str,
    rows: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    interval_minutes = _source_interval_minutes(source_tag)
    for r in rows:
        ts = _parse_any_ts(r.get("ts"))
        if ts is None:
            continue
        ts_aligned = _align_ts_to_interval(ts, interval_minutes=interval_minutes, strict=True)
        if ts_aligned is None:
            continue
        o = _to_float(r.get("open"))
        h = _to_float(r.get("high"))
        l = _to_float(r.get("low"))
        c = _to_float(r.get("close"))
        if o is None or h is None or l is None or c is None:
            continue
        if o <= 0 or h <= 0 or l <= 0 or c <= 0:
            continue
        oc_max = max(o, c)
        oc_min = min(o, c)
        h = max(h, oc_max)
        l = min(l, oc_min)
        if h < l:
            continue
        vol = _to_float(r.get("vol"))
        oi = _to_float(r.get("oi"))
        if vol is not None and vol < 0:
            vol = 0.0
        if oi is not None and oi < 0:
            oi = 0.0
        und = _to_float(r.get("underlying_price"))
        out.append(
            {
                "ts": ts_aligned,
                "symbol": contract.symbol,
                "strike": float(contract.strike),
                "option_type": contract.option_type,
                "expiry_date": contract.expiry_date,
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "vol": vol,
                "oi": oi,
                "underlying_price": und,
                "source": source_tag,
            }
        )
    out.sort(key=lambda x: x["ts"])
    return out


def _fetch_upstox_rows(
    contract: OptionContract,
    creds: BrokerCreds,
    from_dt: datetime,
    to_dt: datetime,
    interval: str,
) -> Tuple[List[Dict[str, Any]], str]:
    if not contract.instrument_key:
        return [], "missing_instrument_key"
    if not creds.upstox_access_token:
        return [], "missing_upstox_access_token"
    iv = _normalize_interval(interval)
    rows, err = fetch_upstox_historical_candles(
        api_key=creds.upstox_api_key,
        access_token=creds.upstox_access_token,
        instrument_key=contract.instrument_key,
        interval=iv,
        from_dt=from_dt,
        to_dt=to_dt,
        max_retries=1,
    )
    if err:
        return [], str(err)
    return _normalize_rows(contract, _source_tag("upstox", iv), rows or []), ""


def _fetch_fyers_rows(
    contract: OptionContract,
    creds: BrokerCreds,
    from_dt: datetime,
    to_dt: datetime,
    interval: str,
) -> Tuple[List[Dict[str, Any]], str]:
    if not creds.fyers_client_id or not creds.fyers_access_token:
        return [], "missing_fyers_credentials"
    try:
        from fyers_apiv3 import fyersModel  # type: ignore
    except Exception as e:
        return [], f"fyers_import_failed:{type(e).__name__}:{e}"

    fyers = fyersModel.FyersModel(
        token=creds.fyers_access_token,
        is_async=False,
        client_id=creds.fyers_client_id,
        log_path="",
    )
    iv = _normalize_interval(interval)
    resolution = _fyers_resolution(iv)

    cands = fyers_option_symbol_candidates(
        symbol=contract.symbol,
        option_type=contract.option_type,
        expiry=contract.expiry_date,
        strike=contract.strike,
    )
    if FYERS_STRICT_EXPIRY_GUARD:
        cands = [s for s in cands if fyers_candidate_matches_requested_expiry(s, contract.expiry_date)]
        if not cands:
            return [], f"fyers_expiry_guard_no_symbol_for_expiry:{contract.expiry_date}"
    last_err = "fyers_no_symbol"
    for sym in cands[:10]:
        try:
            resp = fyers.history(
                data={
                    "symbol": sym,
                    "resolution": resolution,
                    "date_format": "1",
                    "range_from": from_dt.strftime("%Y-%m-%d"),
                    "range_to": to_dt.strftime("%Y-%m-%d"),
                    "cont_flag": "1",
                }
            )
        except Exception as e:
            last_err = f"fyers_history_exc:{type(e).__name__}:{e}"
            continue
        if not isinstance(resp, dict):
            last_err = f"fyers_bad_resp:{type(resp).__name__}"
            continue
        status = str(resp.get("s", "") or "").strip().lower()
        candles = resp.get("candles")
        if status != "ok" or not isinstance(candles, list) or not candles:
            last_err = str(resp.get("message") or resp.get("code") or "fyers_no_data")
            continue
        norm_rows: List[Dict[str, Any]] = []
        for row in candles:
            if not isinstance(row, list) or len(row) < 5:
                continue
            ts = _parse_any_ts(row[0])
            if ts is None:
                continue
            norm_rows.append(
                {
                    "ts": ts,
                    "open": row[1],
                    "high": row[2],
                    "low": row[3],
                    "close": row[4],
                    "vol": row[5] if len(row) > 5 else None,
                    "oi": row[6] if len(row) > 6 else None,
                    "underlying_price": None,
                }
            )
        if norm_rows:
            return _normalize_rows(contract, _source_tag("fyers", iv), norm_rows), ""
        last_err = "fyers_empty_after_parse"
    return [], last_err


def _fetch_mstock_rows(
    contract: OptionContract,
    creds: BrokerCreds,
    from_dt: datetime,
    to_dt: datetime,
    interval: str,
) -> Tuple[List[Dict[str, Any]], str]:
    if not creds.mstock_api_key or not creds.mstock_access_token:
        return [], "missing_mstock_credentials"
    iv = _normalize_interval(interval)
    mstock_iv = _mstock_interval(iv)
    chunk_days = 2 if iv == "1minute" else 30

    tok, terr = mstock_resolve_exchange_token(
        api_key=creds.mstock_api_key,
        access_token=creds.mstock_access_token,
        exchange_segment="NFO",
        symbol=contract.symbol,
        option_type=contract.option_type,
        strike=contract.strike,
        expiry_date=contract.expiry_date,
    )
    if not tok:
        return [], terr or "mstock_token_resolve_failed"

    headers = {
        "X-Mirae-Version": "1",
        "Authorization": f"Bearer {creds.mstock_access_token}",
        "X-PrivateKey": creds.mstock_api_key,
        "Content-Type": "application/json",
    }
    merged_rows: List[Dict[str, Any]] = []
    chunk_errs: List[str] = []
    for chunk_from, chunk_to in _iter_request_chunks(from_dt, to_dt, chunk_days):
        try:
            resp = requests.get(
                "https://api.mstock.trade/openapi/typeb/instruments/historical",
                json={
                    "exchange": "NFO",
                    "symboltoken": str(tok),
                    "interval": mstock_iv,
                    "fromdate": chunk_from.strftime("%Y-%m-%d %H:%M"),
                    "todate": chunk_to.strftime("%Y-%m-%d %H:%M"),
                },
                headers=headers,
                timeout=20,
            )
            payload: Any = resp.json() if resp.content else {}
        except Exception as e:
            chunk_errs.append(f"{chunk_from.date()}:{type(e).__name__}:{e}")
            continue

        candles: List[Any] = []
        if isinstance(payload, dict):
            data = payload.get("data")
            if isinstance(data, dict) and isinstance(data.get("candles"), list):
                candles = data.get("candles") or []
        status_code = int(getattr(resp, "status_code", 0))
        if status_code != 200:
            chunk_errs.append(f"{chunk_from.date()}:HTTP{status_code}:{str(payload)[:120]}")
            continue
        if not candles:
            continue

        for row in candles:
            if isinstance(row, list):
                if len(row) < 5:
                    continue
                ts = _parse_any_ts(row[0])
                if ts is None:
                    continue
                merged_rows.append(
                    {
                        "ts": ts,
                        "open": row[1],
                        "high": row[2],
                        "low": row[3],
                        "close": row[4],
                        "vol": row[5] if len(row) > 5 else None,
                        "oi": row[6] if len(row) > 6 else None,
                        "underlying_price": None,
                    }
                )
            elif isinstance(row, dict):
                ts = _parse_any_ts(row.get("timestamp") or row.get("ts") or row.get("time"))
                if ts is None:
                    continue
                merged_rows.append(
                    {
                        "ts": ts,
                        "open": row.get("open"),
                        "high": row.get("high"),
                        "low": row.get("low"),
                        "close": row.get("close"),
                        "vol": row.get("volume") or row.get("vol"),
                        "oi": row.get("oi"),
                        "underlying_price": row.get("underlying_price"),
                    }
                )

    if not merged_rows:
        if chunk_errs:
            return [], f"mstock_chunks_failed:{';'.join(chunk_errs[:3])}"
        return [], "mstock_no_data"
    normalized = _normalize_rows(contract, _source_tag("mstock", iv), merged_rows)
    dedup: Dict[datetime, Dict[str, Any]] = {}
    for row in normalized:
        ts = row.get("ts")
        if isinstance(ts, datetime):
            dedup[ts] = row
    out = [dedup[k] for k in sorted(dedup.keys())]
    return out, ""


def _fuse_provider_rows(
    rows_by_provider: Dict[str, List[Dict[str, Any]]],
    priority: Sequence[str],
) -> List[Dict[str, Any]]:
    out: Dict[datetime, Dict[str, Any]] = {}
    for provider in priority:
        rows = rows_by_provider.get(provider, [])
        for r in rows:
            ts = r.get("ts")
            if not isinstance(ts, datetime):
                continue
            if ts not in out:
                out[ts] = r
    merged = list(out.values())
    merged.sort(key=lambda x: x["ts"])
    return merged


def _ensure_hourly_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS intraday_options_data_60m (
            ts TIMESTAMP NOT NULL,
            date DATE,
            symbol VARCHAR NOT NULL,
            strike DOUBLE NOT NULL,
            option_type VARCHAR NOT NULL,
            expiry_date DATE NOT NULL,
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


def _upsert_intraday_rows(conn: duckdb.DuckDBPyConnection, rows: Sequence[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    payload: List[Tuple[Any, ...]] = []
    for r in rows:
        ts = r["ts"]
        payload.append(
            (
                ts,
                ts.date(),
                r.get("symbol"),
                r.get("strike"),
                r.get("option_type"),
                r.get("expiry_date"),
                r.get("open"),
                r.get("high"),
                r.get("low"),
                r.get("close"),
                r.get("vol"),
                r.get("oi"),
                r.get("underlying_price"),
                r.get("source"),
            )
        )
    conn.executemany(
        """
        INSERT INTO intraday_options_data (
            ts, date, symbol, strike, option_type, expiry_date,
            open, high, low, close, vol, oi, underlying_price, source
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (ts, symbol, strike, option_type, expiry_date) DO UPDATE SET
            open = EXCLUDED.open,
            high = EXCLUDED.high,
            low = EXCLUDED.low,
            close = EXCLUDED.close,
            vol = EXCLUDED.vol,
            oi = EXCLUDED.oi,
            underlying_price = EXCLUDED.underlying_price,
            source = EXCLUDED.source
        """,
        payload,
    )
    return int(len(payload))


def _upsert_15m_rows(conn: duckdb.DuckDBPyConnection, rows: Sequence[Dict[str, Any]]) -> int:
    # Backward-compatible alias for old helper name.
    return _upsert_intraday_rows(conn, rows)


def _refresh_60m(
    conn: duckdb.DuckDBPyConnection,
    symbols: Sequence[str],
    from_date: date,
    to_date: date,
    source_label: str = "HYBRID_60M_FROM_15M",
) -> int:
    symbols = [s.strip().upper() for s in symbols if s.strip()]
    if not symbols:
        return 0
    _ensure_hourly_table(conn)
    placeholders = ",".join(["?"] * len(symbols))
    params: List[Any] = list(symbols) + [from_date, to_date]
    conn.execute(
        f"""
        INSERT INTO intraday_options_data_60m (
            ts, date, symbol, strike, option_type, expiry_date,
            open, high, low, close, vol, oi, underlying_price, source
        )
        SELECT
            bucket_ts AS ts,
            CAST(bucket_ts AS DATE) AS date,
            symbol,
            strike,
            option_type,
            expiry_date,
            arg_min(open, ts) AS open,
            MAX(high) AS high,
            MIN(low) AS low,
            arg_max(close, ts) AS close,
            SUM(COALESCE(vol, 0.0)) AS vol,
            arg_max(oi, ts) AS oi,
            arg_max(underlying_price, ts) AS underlying_price,
            '{source_label}' AS source
        FROM (
            SELECT
                (date_trunc('hour', ts - INTERVAL 15 MINUTE) + INTERVAL 15 MINUTE) AS bucket_ts,
                ts, symbol, strike, option_type, expiry_date,
                open, high, low, close, vol, oi, underlying_price
            FROM intraday_options_data
            WHERE symbol IN ({placeholders})
              AND date BETWEEN ? AND ?
        ) t
        GROUP BY 1, 2, 3, 4, 5, 6
        ON CONFLICT (ts, symbol, strike, option_type, expiry_date) DO UPDATE SET
            open = EXCLUDED.open,
            high = EXCLUDED.high,
            low = EXCLUDED.low,
            close = EXCLUDED.close,
            vol = EXCLUDED.vol,
            oi = EXCLUDED.oi,
            underlying_price = EXCLUDED.underlying_price,
            source = EXCLUDED.source
        """,
        params,
    )
    cnt = conn.execute(
        f"""
        SELECT COUNT(*)
        FROM intraday_options_data_60m
        WHERE symbol IN ({placeholders})
          AND date BETWEEN ? AND ?
        """,
        params,
    ).fetchone()
    return int(cnt[0] if cnt else 0)


def _run_contract_hybrid(
    contract: OptionContract,
    creds: BrokerCreds,
    providers: Sequence[str],
    from_dt: datetime,
    to_dt: datetime,
    interval: str,
    provider_limiter: Optional[ProviderLimiter] = None,
    runtime_policy: Optional[ProviderRuntimePolicy] = None,
) -> Dict[str, Any]:
    rows_by_provider: Dict[str, List[Dict[str, Any]]] = {"upstox": [], "fyers": [], "mstock": []}
    errs: Dict[str, str] = {}
    provider_latency: Dict[str, float] = {}
    provider_attempts: Dict[str, int] = {}
    iv = _normalize_interval(interval)

    fetchers = {
        "upstox": _fetch_upstox_rows,
        "fyers": _fetch_fyers_rows,
        "mstock": _fetch_mstock_rows,
    }
    active = [p for p in providers if p in fetchers]

    max_retry = max(0, int((runtime_policy.retry_rate_limit if runtime_policy else 0) or 0))
    base_backoff = max(0.0, float((runtime_policy.retry_backoff_sec if runtime_policy else 0.0) or 0.0))
    jitter = max(0.0, float((runtime_policy.retry_jitter_sec if runtime_policy else 0.0) or 0.0))

    def _one(provider: str) -> Tuple[str, List[Dict[str, Any]], str, float, int]:
        attempts = 0
        total_dt = 0.0
        last_err = ""
        last_rows: List[Dict[str, Any]] = []
        while attempts <= max_retry:
            attempts += 1
            t0 = time.perf_counter()
            if provider_limiter is not None:
                with provider_limiter.acquire(provider):
                    rows, err = fetchers[provider](contract, creds, from_dt, to_dt, iv)
            else:
                rows, err = fetchers[provider](contract, creds, from_dt, to_dt, iv)
            total_dt += max(0.0, time.perf_counter() - t0)
            last_rows = rows or []
            last_err = str(err or "")
            if last_rows:
                return provider, last_rows, last_err, total_dt, attempts
            if attempts > max_retry or not _is_rate_limited_error(last_err):
                break
            sleep_for = base_backoff * (2 ** (attempts - 1))
            if jitter > 0.0:
                sleep_for += random.uniform(0.0, jitter)
            if sleep_for > 0:
                time.sleep(sleep_for)
        return provider, last_rows, last_err, total_dt, attempts

    if active:
        with ThreadPoolExecutor(max_workers=max(1, len(active))) as ex:
            futs = {ex.submit(_one, p): p for p in active}
            for fut in as_completed(futs):
                p = futs[fut]
                try:
                    provider, rows, err, dt, attempts = fut.result()
                except Exception as e:
                    errs[p] = f"{type(e).__name__}:{e}"
                    provider_latency[p] = 0.0
                    provider_attempts[p] = 1
                    continue
                rows_by_provider[provider] = rows or []
                errs[provider] = str(err or "")
                provider_latency[provider] = float(dt)
                provider_attempts[provider] = int(max(1, attempts))

    # Fill missing keys for stable schema.
    for p in ("upstox", "fyers", "mstock"):
        errs.setdefault(p, "")
        provider_latency.setdefault(p, 0.0)
        provider_attempts.setdefault(p, 0)

    merged = _fuse_provider_rows(rows_by_provider, priority=list(providers) if providers else ["upstox", "fyers", "mstock"])
    return {
        "contract": {
            "symbol": contract.symbol,
            "option_type": contract.option_type,
            "strike": float(contract.strike),
            "expiry_date": str(contract.expiry_date),
            "instrument_key": contract.instrument_key,
        },
        "provider_rows": {k: int(len(v)) for k, v in rows_by_provider.items()},
        "provider_latency_sec": {k: round(float(v), 4) for k, v in provider_latency.items()},
        "provider_attempts": {k: int(v) for k, v in provider_attempts.items()},
        "provider_errors": errs,
        "merged_rows": int(len(merged)),
        "merged_data": merged,
    }


def _save_report(report: Dict[str, Any]) -> Path:
    logs = ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = logs / f"hybrid_intraday_sync_{ts}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (logs / "hybrid_intraday_sync_latest.json").write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )
    return out


def _save_progress(progress: Dict[str, Any], run_file: Path, latest_file: Path) -> None:
    try:
        run_file.parent.mkdir(parents=True, exist_ok=True)
        blob = json.dumps(progress, indent=2, default=str)
        run_file.write_text(blob, encoding="utf-8")
        latest_file.write_text(blob, encoding="utf-8")
    except Exception:
        # Progress persistence should not break sync.
        pass


def _provider_perf_summary(
    per_contract: Sequence[Dict[str, Any]],
    providers: Sequence[str],
) -> Tuple[Dict[str, Any], List[str]]:
    out: Dict[str, Any] = {}
    for p in providers:
        attempts = 0
        success = 0
        lats: List[float] = []
        rows_ok: List[int] = []
        retries_total = 0
        for row in per_contract:
            pr = row.get("provider_rows", {}) if isinstance(row.get("provider_rows"), dict) else {}
            pl = row.get("provider_latency_sec", {}) if isinstance(row.get("provider_latency_sec"), dict) else {}
            pa = row.get("provider_attempts", {}) if isinstance(row.get("provider_attempts"), dict) else {}
            pv_rows = int(pr.get(p, 0) or 0)
            pv_lat = float(pl.get(p, 0.0) or 0.0)
            pv_attempts = int(pa.get(p, 0) or 0)
            attempts += 1
            if pv_rows > 0:
                success += 1
                rows_ok.append(pv_rows)
            if pv_lat > 0:
                lats.append(pv_lat)
            if pv_attempts > 1:
                retries_total += int(pv_attempts - 1)
        out[p] = {
            "attempts": int(attempts),
            "success": int(success),
            "success_rate": round((success / attempts) if attempts else 0.0, 4),
            "latency_avg_sec": round((sum(lats) / len(lats)) if lats else 0.0, 4),
            "latency_min_sec": round(min(lats), 4) if lats else 0.0,
            "latency_max_sec": round(max(lats), 4) if lats else 0.0,
            "rows_ok_avg": round((sum(rows_ok) / len(rows_ok)) if rows_ok else 0.0, 2),
            "retries_total": int(retries_total),
        }
    fastest = sorted(
        providers,
        key=lambda p: (
            0 if out.get(p, {}).get("success", 0) > 0 else 1,
            float(out.get(p, {}).get("latency_avg_sec", 1e9) or 1e9),
        ),
    )
    return out, fastest


def _recommended_fast_profile(
    *,
    symbols: Sequence[str],
    from_date: date,
    to_date: date,
    fastest_order: Sequence[str],
    interval: str,
) -> Dict[str, Any]:
    iv = _normalize_interval(interval)
    iv_tag = _interval_tag(iv)
    is_1m = iv == "1minute"
    providers_csv = ",".join([p for p in fastest_order if p in {"upstox", "fyers", "mstock"}]) or "fyers,upstox,mstock"
    days_per_request = 1 if is_1m else 1
    base_max_contracts = 180 if is_1m else 320
    max_contracts = 120 if is_1m else 180
    max_workers = 12 if is_1m else 10
    sleep_sec = 0.03 if is_1m else 0.05
    provider_max_parallel = "upstox=2,fyers=1,mstock=4"
    provider_min_gap_sec = "upstox=0.10,fyers=0.45,mstock=0.08"
    extra_60m_flag = "--skip-60m" if is_1m else ""
    cmd = (
        "./run_hybrid_intraday_sync.sh "
        f"--symbols {','.join(symbols)} "
        f"--from-date {from_date} --to-date {to_date} "
        f"--interval {iv} "
        f"--days-per-request {days_per_request} "
        "--base-cycles 1 "
        f"--base-max-contracts {base_max_contracts} "
        f"--max-contracts {max_contracts} "
        "--max-expiries-per-symbol 2 "
        "--max-strikes-per-side 6 "
        "--augment-mode failed_or_empty "
        f"--providers {providers_csv} "
        f"--max-workers {max_workers} "
        f"--sleep-sec {sleep_sec} "
        f"--provider-max-parallel {provider_max_parallel} "
        f"--provider-min-gap-sec {provider_min_gap_sec} "
        "--rate-limit-retries 2 "
        "--rate-limit-backoff-sec 0.70 "
        "--rate-limit-jitter-sec 0.20 "
        f"{extra_60m_flag}"
    )
    return {
        "mode": "FAST_SAFE_BACKFILL",
        "interval": iv,
        "interval_tag": iv_tag,
        "start_immediately": True,
        "providers_priority": providers_csv,
        "days_per_request": days_per_request,
        "base_cycles": 1,
        "base_max_contracts": base_max_contracts,
        "max_contracts": max_contracts,
        "max_expiries_per_symbol": 2,
        "max_strikes_per_side": 6,
        "augment_mode": "failed_or_empty",
        "max_workers": max_workers,
        "sleep_sec": sleep_sec,
        "provider_max_parallel": provider_max_parallel,
        "provider_min_gap_sec": provider_min_gap_sec,
        "rate_limit_retries": 2,
        "rate_limit_backoff_sec": 0.70,
        "rate_limit_jitter_sec": 0.20,
        "skip_60m": bool(is_1m),
        "why": "Base upstox starts immediately; hybrid fills weak contracts quickly using all 3 providers.",
        "run_command": cmd,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hybrid intraday sync: Upstox base + FYERS/mStock augmentation + optional 60m build.")
    p.add_argument("--symbols", type=str, default="", help="CSV symbols. Default from live_gateway_config.json symbols.")
    p.add_argument(
        "--interval",
        type=str,
        default=str(UPSTOX_INTRADAY_SYNC_CONFIG.get("interval", "15minute")),
        help="Intraday interval: 15minute|15m|1minute|1m (default from settings).",
    )
    p.add_argument("--backfill-days", type=int, default=7, help="Date range days for current run.")
    p.add_argument("--from-date", type=str, default="", help="Override start date YYYY-MM-DD.")
    p.add_argument("--to-date", type=str, default="", help="Override end date YYYY-MM-DD.")
    p.add_argument("--max-future-expiry-days", type=int, default=120)
    p.add_argument("--max-expiries-per-symbol", type=int, default=2)
    p.add_argument("--max-strikes-per-side", type=int, default=6)
    p.add_argument("--max-contracts", type=int, default=120, help="Max contracts for hybrid augmentation.")
    p.add_argument("--augment-mode", type=str, default="failed_or_empty", choices=["failed_or_empty", "all"])
    p.add_argument("--skip-base-upstox-sync", action="store_true", help="Skip base Upstox sync.")
    p.add_argument("--providers", type=str, default="upstox,fyers,mstock", help="Providers CSV for augmentation pass.")
    p.add_argument("--max-workers", type=int, default=6, help="Parallel contracts for hybrid augmentation.")
    p.add_argument("--days-per-request", type=int, default=2, help="Base Upstox sync chunk days.")
    p.add_argument("--base-cycles", type=int, default=1, help="Base Upstox sync cycles.")
    p.add_argument("--base-max-contracts", type=int, default=220, help="Base Upstox sync max contracts per run.")
    p.add_argument(
        "--build-60m",
        action="store_true",
        help="Force 60m aggregation build (default on for 15m, off for 1m).",
    )
    p.add_argument(
        "--skip-60m",
        action="store_true",
        help="Skip 60m aggregation build regardless of interval.",
    )
    p.add_argument("--sleep-sec", type=float, default=0.10)
    p.add_argument(
        "--provider-max-parallel",
        type=str,
        default="upstox=2,fyers=1,mstock=4",
        help="Per-provider max parallel calls CSV (e.g. upstox=2,fyers=1,mstock=4).",
    )
    p.add_argument(
        "--provider-min-gap-sec",
        type=str,
        default="upstox=0.10,fyers=0.45,mstock=0.08",
        help="Per-provider minimum gap between call starts CSV in seconds.",
    )
    p.add_argument(
        "--rate-limit-retries",
        type=int,
        default=2,
        help="Retries when provider returns rate-limit style errors.",
    )
    p.add_argument(
        "--rate-limit-backoff-sec",
        type=float,
        default=0.70,
        help="Base backoff seconds for rate-limit retry (exponential).",
    )
    p.add_argument(
        "--rate-limit-jitter-sec",
        type=float,
        default=0.20,
        help="Extra random jitter added to rate-limit retry backoff.",
    )
    return p


def main() -> int:
    args = _build_parser().parse_args()
    interval = _normalize_interval(str(args.interval or "15minute"))
    interval_tag = _interval_tag(interval)
    if bool(args.skip_60m):
        build_60m = False
    elif bool(args.build_60m):
        build_60m = True
    else:
        build_60m = interval == "15minute"
    cfg = _load_live_cfg()
    symbols = _resolve_symbols(args.symbols, cfg)
    creds = _load_creds(cfg)

    to_date = _parse_date(args.to_date) if args.to_date.strip() else datetime.now().date()
    from_date = _parse_date(args.from_date) if args.from_date.strip() else (to_date - timedelta(days=max(1, int(args.backfill_days))))
    if from_date > to_date:
        from_date, to_date = to_date, from_date
    from_dt = datetime(from_date.year, from_date.month, from_date.day, 9, 15, 0)
    to_dt = datetime(to_date.year, to_date.month, to_date.day, 15, 30, 0)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    progress_run = ROOT / "logs" / f"hybrid_intraday_sync_progress_{run_id}.json"
    progress_latest = ROOT / "logs" / "hybrid_intraday_sync_progress_latest.json"
    progress: Dict[str, Any] = {
        "run_id": run_id,
        "started_at": _iso_now(),
        "phase": "init",
        "symbols": symbols,
        "window": {"from_date": str(from_date), "to_date": str(to_date), "interval": interval},
        "build_60m": bool(build_60m),
        "base_upstox": {"started_at": None, "finished_at": None, "ok": None, "rows_inserted": 0},
        "hybrid": {
            "started_at": None,
            "finished_at": None,
            "contracts_total": 0,
            "contracts_completed": 0,
            "contracts_with_merged_rows": 0,
            "rows_merged_before_upsert": 0,
            "last_contract": None,
        },
        "updated_at": _iso_now(),
    }
    _save_progress(progress, progress_run, progress_latest)

    report: Dict[str, Any] = {
        "ts": _iso_now(),
        "run_id": run_id,
        "mode": f"HYBRID_SYNC_SAFE_ADDITIVE_{interval_tag.upper()}",
        "symbols": symbols,
        "window": {"from_date": str(from_date), "to_date": str(to_date), "interval": interval},
        "build_60m": bool(build_60m),
        "base_upstox": {},
        "hybrid": {},
        "hourly_60m": {},
        "tracking": {
            "progress_file": str(progress_run),
            "progress_latest_file": str(progress_latest),
        },
        "tuning": {},
    }

    base_summary: Dict[str, Any] = {}
    if not bool(args.skip_base_upstox_sync):
        progress["phase"] = "base_upstox_sync_running"
        progress["base_upstox"]["started_at"] = _iso_now()
        progress["updated_at"] = _iso_now()
        _save_progress(progress, progress_run, progress_latest)
        try:
            base_cycles = max(1, int(args.base_cycles))
            base_rows_inserted = 0
            base_contracts = 0
            base_status = ""
            cycle_errors: List[str] = []
            for ci in range(base_cycles):
                one = sync_upstox_intraday_15m(
                    symbols=symbols,
                    backfill_days=max(1, int(args.backfill_days)),
                    interval=interval,
                    days_per_request=max(1, int(args.days_per_request)),
                    max_contracts_per_run=max(8, int(args.base_max_contracts)),
                    max_future_expiry_days=max(15, int(args.max_future_expiry_days)),
                    sleep_sec=max(0.0, float(args.sleep_sec)),
                    max_retries=2,
                    data_provider="upstox",
                    live_near_expiry_only=True,
                    live_max_expiries_per_symbol=max(1, int(args.max_expiries_per_symbol)),
                    live_max_strikes_per_side=max(1, int(args.max_strikes_per_side)),
                    min_fetch_dt=from_dt,
                    max_fetch_dt=to_dt,
                )
                base_summary = one or {}
                base_rows_inserted += int(base_summary.get("rows_inserted", 0) or 0)
                base_contracts += int(base_summary.get("contracts_processed", 0) or 0)
                base_status = str(base_summary.get("sync_completion_status", "") or base_status)
                errs = base_summary.get("errors", [])
                if isinstance(errs, list) and errs:
                    cycle_errors.extend([str(x) for x in errs[:3]])
                progress["base_upstox"]["rows_inserted"] = int(base_rows_inserted)
                progress["base_upstox"]["contracts_processed"] = int(base_contracts)
                progress["base_upstox"]["last_cycle_status"] = str(base_summary.get("sync_completion_status", "") or "")
                progress["updated_at"] = _iso_now()
                _save_progress(progress, progress_run, progress_latest)
                if ci < (base_cycles - 1):
                    time.sleep(0.15)
            report["base_upstox"] = {
                "ok": bool(base_summary.get("ok", True)),
                "cycles": int(base_cycles),
                "rows_inserted": int(base_rows_inserted),
                "contracts_processed": int(base_contracts),
                "sync_completion_status": str(base_status or ""),
                "errors": cycle_errors[:5],
            }
            progress["base_upstox"]["ok"] = bool(base_summary.get("ok", True))
        except Exception as e:
            report["base_upstox"] = {"ok": False, "error": f"{type(e).__name__}:{e}"}
            progress["base_upstox"]["ok"] = False
            progress["base_upstox"]["error"] = f"{type(e).__name__}:{e}"
        progress["base_upstox"]["finished_at"] = _iso_now()
        progress["updated_at"] = _iso_now()
        _save_progress(progress, progress_run, progress_latest)

    discovered, derr = discover_priority_option_contracts(
        priority_symbols=symbols,
        backfill_days=max(1, int(args.backfill_days)),
        max_future_expiry_days=max(15, int(args.max_future_expiry_days)),
    )
    if derr:
        report["hybrid"]["discover_error"] = derr
    spot_map = _latest_spot_map(symbols)
    selected_all = _select_contracts(
        contracts=discovered,
        spot_map=spot_map,
        max_expiries_per_symbol=max(1, int(args.max_expiries_per_symbol)),
        max_strikes_per_side=max(1, int(args.max_strikes_per_side)),
        max_contracts=max(1, int(args.max_contracts)),
    )
    failed_contracts = _contracts_from_base_summary(base_summary)
    if args.augment_mode == "all":
        selected = selected_all
    else:
        if failed_contracts:
            selected = failed_contracts
        else:
            selected = selected_all
    report["hybrid"]["contract_selection"] = {
        "discovered": int(len(discovered)),
        "selected_all_filtered": int(len(selected_all)),
        "failed_from_base": int(len(failed_contracts)),
        "selected_final": int(len(selected)),
        "augment_mode": str(args.augment_mode),
    }

    providers = [x.strip().lower() for x in str(args.providers or "").split(",") if x.strip()]
    providers = [x for x in providers if x in {"upstox", "fyers", "mstock"}]
    if not providers:
        providers = ["upstox", "fyers", "mstock"]
    max_parallel = _parse_provider_int_map(
        str(args.provider_max_parallel or ""),
        defaults={"upstox": 2, "fyers": 1, "mstock": 4},
    )
    min_gap_sec = _parse_provider_float_map(
        str(args.provider_min_gap_sec or ""),
        defaults={"upstox": 0.10, "fyers": 0.45, "mstock": 0.08},
    )
    runtime_policy = ProviderRuntimePolicy(
        max_parallel=max_parallel,
        min_gap_sec=min_gap_sec,
        retry_rate_limit=max(0, int(args.rate_limit_retries)),
        retry_backoff_sec=max(0.0, float(args.rate_limit_backoff_sec)),
        retry_jitter_sec=max(0.0, float(args.rate_limit_jitter_sec)),
    )
    provider_limiter = ProviderLimiter(providers=providers, max_parallel=max_parallel, min_gap_sec=min_gap_sec)
    report["hybrid"]["providers"] = providers
    report["hybrid"]["provider_runtime_policy"] = {
        "max_parallel": {k: int(v) for k, v in runtime_policy.max_parallel.items()},
        "min_gap_sec": {k: float(v) for k, v in runtime_policy.min_gap_sec.items()},
        "retry_rate_limit": int(runtime_policy.retry_rate_limit),
        "retry_backoff_sec": float(runtime_policy.retry_backoff_sec),
        "retry_jitter_sec": float(runtime_policy.retry_jitter_sec),
    }

    all_rows: List[Dict[str, Any]] = []
    per_contract_diag: List[Dict[str, Any]] = []
    start_aug = time.time()
    progress["phase"] = "hybrid_augmentation_running"
    progress["hybrid"]["started_at"] = _iso_now()
    progress["hybrid"]["contracts_total"] = int(len(selected))
    progress["updated_at"] = _iso_now()
    _save_progress(progress, progress_run, progress_latest)
    if selected:
        with ThreadPoolExecutor(max_workers=max(1, int(args.max_workers))) as ex:
            futs = {
                ex.submit(
                    _run_contract_hybrid,
                    c,
                    creds,
                    providers,
                    from_dt,
                    to_dt,
                    interval,
                    provider_limiter,
                    runtime_policy,
                ): c
                for c in selected
            }
            for fut in as_completed(futs):
                c = futs[fut]
                try:
                    res = fut.result()
                except Exception as e:
                    per_contract_diag.append(
                        {
                            "contract": {
                                "symbol": c.symbol,
                                "option_type": c.option_type,
                                "strike": float(c.strike),
                                "expiry_date": str(c.expiry_date),
                                "instrument_key": c.instrument_key,
                            },
                            "error": f"{type(e).__name__}:{e}",
                            "merged_rows": 0,
                        }
                    )
                    progress["hybrid"]["contracts_completed"] = int(progress["hybrid"]["contracts_completed"] + 1)
                    progress["hybrid"]["last_contract"] = {
                        "symbol": c.symbol,
                        "option_type": c.option_type,
                        "strike": float(c.strike),
                        "expiry_date": str(c.expiry_date),
                        "status": "error",
                    }
                    progress["updated_at"] = _iso_now()
                    _save_progress(progress, progress_run, progress_latest)
                    continue
                per_contract_diag.append(
                    {
                        "contract": res["contract"],
                        "provider_rows": res["provider_rows"],
                        "provider_latency_sec": res.get("provider_latency_sec", {}),
                        "provider_attempts": res.get("provider_attempts", {}),
                        "provider_errors": res["provider_errors"],
                        "merged_rows": int(res["merged_rows"]),
                    }
                )
                if res["merged_data"]:
                    all_rows.extend(res["merged_data"])
                    progress["hybrid"]["contracts_with_merged_rows"] = int(progress["hybrid"]["contracts_with_merged_rows"] + 1)
                    progress["hybrid"]["rows_merged_before_upsert"] = int(progress["hybrid"]["rows_merged_before_upsert"] + len(res["merged_data"]))
                progress["hybrid"]["contracts_completed"] = int(progress["hybrid"]["contracts_completed"] + 1)
                progress["hybrid"]["last_contract"] = {
                    "symbol": res["contract"]["symbol"],
                    "option_type": res["contract"]["option_type"],
                    "strike": res["contract"]["strike"],
                    "expiry_date": res["contract"]["expiry_date"],
                    "merged_rows": int(res["merged_rows"]),
                }
                progress["updated_at"] = _iso_now()
                _save_progress(progress, progress_run, progress_latest)

    rows_written = 0
    hourly_rows = 0
    hourly_source = "HYBRID_60M_FROM_15M" if interval == "15minute" else "HYBRID_60M_FROM_1M"
    progress["phase"] = "db_upsert_and_hourly_build"
    progress["updated_at"] = _iso_now()
    _save_progress(progress, progress_run, progress_latest)
    with duckdb.connect(DB_PATH, read_only=False) as conn:
        rows_written = _upsert_intraday_rows(conn, all_rows)
        if build_60m:
            hourly_rows = _refresh_60m(
                conn,
                symbols=symbols,
                from_date=from_date,
                to_date=to_date,
                source_label=hourly_source,
            )
        else:
            hourly_rows = 0
        conn.commit()

    aug_sec = time.time() - start_aug
    rows_key = f"rows_upserted_{interval_tag}"
    report["hybrid"].update(
        {
            "interval": interval,
            "duration_sec": round(float(aug_sec), 3),
            "contracts_attempted": int(len(selected)),
            "rows_merged_before_upsert": int(len(all_rows)),
            "rows_upserted_intraday": int(rows_written),
            rows_key: int(rows_written),
            "per_contract": per_contract_diag,
        }
    )
    if interval == "15minute":
        report["hybrid"]["rows_upserted_15m"] = int(rows_written)
    perf, fastest_order = _provider_perf_summary(per_contract_diag, providers)
    perf_key = f"provider_perf_{interval_tag}"
    report["tuning"]["provider_perf"] = perf
    report["tuning"][perf_key] = perf
    if interval == "15minute":
        report["tuning"]["provider_perf_15m"] = perf
    report["tuning"]["fastest_provider_order"] = fastest_order
    report["tuning"]["recommended_fast_profile"] = _recommended_fast_profile(
        symbols=symbols,
        from_date=from_date,
        to_date=to_date,
        fastest_order=fastest_order,
        interval=interval,
    )
    if build_60m:
        report["hourly_60m"] = {
            "table": "intraday_options_data_60m",
            "rows_in_window": int(hourly_rows),
            "source": hourly_source,
            "built": True,
        }
    else:
        report["hourly_60m"] = {
            "table": "intraday_options_data_60m",
            "rows_in_window": 0,
            "source": hourly_source,
            "built": False,
            "reason": "skip_60m_or_interval_default",
        }
    progress["phase"] = "completed"
    progress["hybrid"]["finished_at"] = _iso_now()
    progress["hybrid"]["interval"] = interval
    progress["hybrid"]["rows_upserted_intraday"] = int(rows_written)
    progress["hybrid"][rows_key] = int(rows_written)
    if interval == "15minute":
        progress["hybrid"]["rows_upserted_15m"] = int(rows_written)
    progress["hourly_60m_rows_in_window"] = int(hourly_rows)
    progress["hourly_60m_built"] = bool(build_60m)
    progress["finished_at"] = _iso_now()
    progress["updated_at"] = _iso_now()
    _save_progress(progress, progress_run, progress_latest)
    report["tracking"]["final_progress"] = progress

    out = _save_report(report)
    progress["report_file"] = str(out)
    _save_progress(progress, progress_run, progress_latest)
    print(
        json.dumps(
            {
                "ok": True,
                "report": str(out),
                "summary": report["hybrid"],
                "recommended": report["tuning"].get("recommended_fast_profile", {}),
                "progress": str(progress_latest),
            },
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
