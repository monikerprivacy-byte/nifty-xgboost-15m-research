#!/usr/bin/env python3
"""
TrueData Velocity 2.0 bulk backfill for 1m/15m option OHLC into OhlcData.

Key features:
- API auth + token refresh (auth.truedata.in)
- Historical pull from history.truedata.in with chunking + retries
- Concurrency/rate-limit stress probe to derive a safe worker profile
- Data quality filters (drop/fix invalid OHLC, fill volume/OI nulls with 0)
- Writes interval-separated parquet lanes under:
    OhlcData/velocity_v2/live/{1m|15m}/YYYY/MonYYYY/ohlc_YYYY-MM-DD.parquet
    OhlcData/velocity_v2/mock/{1m|15m}/YYYY/MonYYYY/ohlc_YYYY-MM-DD.parquet

Notes:
- Keeps existing OhlcData legacy lane untouched.
- Uses existing OhlcData symbols as discovery source by default so contract format stays practical.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import os
import random
import struct
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import duckdb
import lz4.block
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
OHLC_ROOT = ROOT / "OhlcData"
VELOCITY_ROOT = OHLC_ROOT / "velocity_v2"
LOGS_DIR = ROOT / "logs"
IST = ZoneInfo("Asia/Kolkata")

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


@dataclass(frozen=True)
class Contract:
    symbol: str
    name: str
    expiry: date
    strike: float
    option_type: str


class RateLimitError(RuntimeError):
    pass


class AuthError(RuntimeError):
    pass


class RateLimiter:
    """Global pacing + parallel guard."""

    def __init__(self, max_parallel: int, min_gap_sec: float) -> None:
        self._sem = threading.BoundedSemaphore(max(1, int(max_parallel)))
        self._min_gap_sec = max(0.0, float(min_gap_sec))
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    @contextmanager
    def acquire(self) -> Iterable[None]:
        self._sem.acquire()
        try:
            if self._min_gap_sec > 0:
                while True:
                    wait_sec = 0.0
                    with self._lock:
                        now = time.monotonic()
                        if now >= self._next_allowed:
                            self._next_allowed = now + self._min_gap_sec
                            wait_sec = 0.0
                        else:
                            wait_sec = max(0.0, self._next_allowed - now)
                    if wait_sec <= 0.0:
                        break
                    time.sleep(min(wait_sec, 0.25))
            yield
        finally:
            self._sem.release()


class TrueDataRESTClient:
    """Thin REST client over TrueData auth/history endpoints."""

    def __init__(
        self,
        *,
        username: str,
        password: str,
        broker_token: str = "",
        auth_url: str = "https://auth.truedata.in/token",
        hist_url: str = "https://history.truedata.in",
        timeout_sec: float = 25.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.username = str(username or "").strip()
        self.password = str(password or "").strip()
        self.broker_token = str(broker_token or "").strip()
        self.auth_url = str(auth_url or "").strip().rstrip("/")
        self.hist_url = str(hist_url or "").strip().rstrip("/")
        self.timeout_sec = max(3.0, float(timeout_sec or 25.0))
        self.session = session or requests.Session()
        self._token_lock = threading.Lock()
        self._access_token = ""
        self._token_expiry_ts = 0.0

    def _refresh_token_locked(self) -> None:
        payload = {
            "username": self.username,
            "password": self.password,
            "grant_type": "password",
        }
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        resp = self.session.post(
            self.auth_url,
            data=payload,
            headers=headers,
            timeout=self.timeout_sec,
        )
        txt = str(resp.text or "").strip()
        if resp.status_code >= 400:
            try:
                obj = resp.json()
                err = str(obj.get("error_description") or obj.get("error") or txt)
            except Exception:
                err = txt or f"HTTP {resp.status_code}"
            raise AuthError(err)
        try:
            obj = resp.json()
        except Exception as exc:
            raise AuthError(f"auth_json_decode_error:{type(exc).__name__}:{exc}") from exc
        tok = str(obj.get("access_token") or "").strip()
        if not tok:
            err = str(obj.get("error_description") or obj.get("error") or "missing_access_token")
            raise AuthError(err)
        expires_in = int(obj.get("expires_in") or 600)
        self._access_token = tok
        self._token_expiry_ts = time.time() + max(60, expires_in - 20)

    def _ensure_token(self) -> str:
        now = time.time()
        if self._access_token and now < self._token_expiry_ts:
            return self._access_token
        with self._token_lock:
            now2 = time.time()
            if self._access_token and now2 < self._token_expiry_ts:
                return self._access_token
            self._refresh_token_locked()
            return self._access_token

    @staticmethod
    def _maybe_decompress(raw: bytes) -> str:
        if not raw:
            return ""
        if len(raw) >= 8:
            try:
                uncom_len = struct.unpack("<I", raw[:4])[0]
                com_len = struct.unpack("<I", raw[4:8])[0]
                if 0 < uncom_len < 200_000_000 and 0 < com_len < 200_000_000:
                    payload = raw[8:]
                    body = lz4.block.decompress(payload, uncom_len) if com_len != uncom_len else payload
                    return body.decode("utf-8", errors="replace")
            except Exception:
                pass
        return raw.decode("utf-8", errors="replace")

    @staticmethod
    def _classify_http_error(resp: requests.Response, body_text: str) -> Exception:
        status = int(resp.status_code or 0)
        txt = str(body_text or "").strip()
        lower = txt.lower()
        if status == 429 or "too many" in lower or "rate" in lower and "limit" in lower:
            try:
                decoded = base64.b64decode(resp.content or b"").decode("utf-8", errors="replace")
                if decoded.strip():
                    txt = decoded.strip()
            except Exception:
                pass
            return RateLimitError(txt or "HTTP 429")
        if status in {401, 403} or "invalid user credentials" in lower or "invalid_grant" in lower:
            return AuthError(txt or f"HTTP {status}")
        return RuntimeError(txt or f"HTTP {status}")

    def _request_history(self, endpoint: str, params: Dict[str, Any], retry_auth_once: bool = True) -> str:
        tok = self._ensure_token()
        headers = {"Authorization": f"Bearer {tok}"}
        url = f"{self.hist_url}/{endpoint.lstrip('/')}"
        resp = self.session.get(url, params=params, headers=headers, timeout=self.timeout_sec)
        if int(resp.status_code or 0) >= 400:
            body_txt = self._maybe_decompress(resp.content or b"")
            err = self._classify_http_error(resp, body_txt)
            if retry_auth_once and isinstance(err, AuthError):
                with self._token_lock:
                    self._access_token = ""
                    self._token_expiry_ts = 0.0
                tok2 = self._ensure_token()
                headers2 = {"Authorization": f"Bearer {tok2}"}
                resp2 = self.session.get(url, params=params, headers=headers2, timeout=self.timeout_sec)
                if int(resp2.status_code or 0) >= 400:
                    body2 = self._maybe_decompress(resp2.content or b"")
                    raise self._classify_http_error(resp2, body2)
                return self._maybe_decompress(resp2.content or b"")
            raise err
        return self._maybe_decompress(resp.content or b"")

    @staticmethod
    def _parse_hist_csv(text: str) -> List[Dict[str, Any]]:
        raw = str(text or "").strip()
        if not raw:
            return []
        low = raw.lower()
        if low.startswith("no data exists for") or low.startswith("symbol does not exist"):
            return []
        lines = [ln.strip() for ln in raw.replace("\r", "\n").split("\n") if ln.strip()]
        if len(lines) <= 1:
            return []

        rows: List[Dict[str, Any]] = []
        rdr = csv.reader(lines)
        _header = next(rdr, None)
        for row in rdr:
            if not row or len(row) < 7:
                continue
            try:
                ts = datetime.strptime(row[0], "%Y-%m-%dT%H:%M:%S")
            except Exception:
                continue
            try:
                rec = {
                    "time": ts,
                    "o": float(row[1]),
                    "h": float(row[2]),
                    "l": float(row[3]),
                    "c": float(row[4]),
                    "v": int(float(row[5] or 0)),
                    "oi": int(float(row[6] or 0)),
                }
            except Exception:
                continue
            rows.append(rec)
        return rows

    @staticmethod
    def _bar_size(interval: str) -> str:
        iv = str(interval or "").strip().lower()
        if iv in {"1m", "1min", "1minute", "1 minute"}:
            return "1 min"
        if iv in {"15m", "15min", "15minute", "15 minute"}:
            return "15 min"
        if iv in {"tick", "ticks"}:
            return "tick"
        raise ValueError(f"unsupported interval: {interval}")

    def get_bars(self, symbol: str, start_dt: datetime, end_dt: datetime, interval: str) -> List[Dict[str, Any]]:
        iv = self._bar_size(interval)
        params: Dict[str, Any] = {
            "symbol": str(symbol),
            "interval": iv,
            "response": "csv",
            "comp": "true",
            "from": start_dt.strftime("%y%m%dT%H:%M:%S"),
            "to": end_dt.strftime("%y%m%dT%H:%M:%S"),
        }
        if self.broker_token:
            params["brokertoken"] = self.broker_token
        text = self._request_history("getbars", params)
        return self._parse_hist_csv(text)

    def get_last_n_bars(self, symbol: str, bars: int, interval: str) -> List[Dict[str, Any]]:
        iv = self._bar_size(interval)
        params: Dict[str, Any] = {
            "symbol": str(symbol),
            "interval": iv,
            "response": "csv",
            "comp": "true",
            "bidask": 0,
            "nbars": max(1, int(bars)),
        }
        if self.broker_token:
            params["brokertoken"] = self.broker_token
        text = self._request_history("getlastnbars", params)
        return self._parse_hist_csv(text)


def _now_iso() -> str:
    return datetime.now(tz=IST).isoformat()


def _parse_date(value: str) -> date:
    return datetime.strptime(str(value).strip(), "%Y-%m-%d").date()


def _sql_quote(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _iter_date_chunks(start_dt: datetime, end_dt: datetime, chunk_days: int) -> Iterable[Tuple[datetime, datetime]]:
    chunk_days = max(1, int(chunk_days))
    cur = start_dt
    while cur <= end_dt:
        nxt = min(cur + timedelta(days=chunk_days) - timedelta(seconds=1), end_dt)
        yield cur, nxt
        cur = nxt + timedelta(seconds=1)


def _is_rate_limit_error(msg: str) -> bool:
    low = str(msg or "").lower()
    return ("429" in low) or ("too many" in low) or ("rate" in low and "limit" in low)


def _classify_error(msg: str) -> str:
    low = str(msg or "").lower()
    if _is_rate_limit_error(low):
        return "rate_limit"
    if "invalid" in low and "credential" in low:
        return "auth"
    if "invalid_grant" in low or "subscription" in low and "expired" in low:
        return "auth"
    if "timeout" in low:
        return "timeout"
    if "no data" in low or "symbol does not exist" in low:
        return "no_data"
    if "connection" in low or "name resolution" in low:
        return "network"
    return "other"


def _month_bucket(d: date) -> str:
    return d.strftime("%b%Y")


def _velocity_file_path(interval: str, d: date, *, is_mock: bool = False) -> Path:
    iv = str(interval).lower().strip()
    lane = "mock" if bool(is_mock) else "live"
    return VELOCITY_ROOT / lane / iv / str(d.year) / _month_bucket(d) / f"ohlc_{d.isoformat()}.parquet"


def _ensure_contract_types(raw_types: str) -> List[str]:
    allowed = {"CE", "PE", "FUT", "EQ"}
    out: List[str] = []
    seen: set[str] = set()
    for token in str(raw_types or "CE,PE").split(","):
        t = str(token or "").strip().upper()
        if not t or t not in allowed:
            continue
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out if out else ["CE", "PE"]


def _load_names_from_settings() -> List[str]:
    try:
        from settings import CUSTOM_SYMBOL_UNIVERSE  # type: ignore

        vals = [str(x).strip().upper() for x in (CUSTOM_SYMBOL_UNIVERSE or []) if str(x).strip()]
        return sorted(list(dict.fromkeys(vals)))
    except Exception:
        return ["NIFTY", "BANKNIFTY"]


def _ohlc_source_files() -> List[Path]:
    files = [p for p in OHLC_ROOT.rglob("ohlc_*.parquet") if p.is_file()]
    out = []
    for p in files:
        parts = {x.lower() for x in p.parts}
        if "velocity_v2" in parts:
            continue
        out.append(p)
    return sorted(out)


def _pick_latest_files(files: Sequence[Path], days: int) -> List[Path]:
    by_date: Dict[date, Path] = {}
    for p in files:
        m = None
        name = p.name
        if name.startswith("ohlc_") and name.endswith(".parquet") and len(name) >= 22:
            s = name[5:15]
            try:
                d = datetime.strptime(s, "%Y-%m-%d").date()
                m = d
            except Exception:
                m = None
        if m is not None:
            by_date[m] = p
    ds = sorted(by_date.keys())
    if not ds:
        return []
    keep = ds[-max(1, int(days)) :]
    return [by_date[d] for d in keep]


def discover_contracts_from_ohlc(
    *,
    names: Sequence[str],
    contract_types: Sequence[str],
    discover_last_n_days: int,
    max_contracts: int,
) -> List[Contract]:
    names_u = {str(x).strip().upper() for x in names if str(x).strip()}
    types_u = {str(x).strip().upper() for x in contract_types if str(x).strip()}
    files = _pick_latest_files(_ohlc_source_files(), discover_last_n_days)
    if not files:
        return []

    file_list_sql = ",".join([_sql_quote(str(p)) for p in files])
    q = f"""
        SELECT DISTINCT
            UPPER(CAST(Symbol AS VARCHAR)) AS symbol,
            UPPER(CAST(Name AS VARCHAR)) AS name,
            CAST(Expiry AS DATE) AS expiry,
            CAST(Strike AS DOUBLE) AS strike,
            UPPER(CAST(Type AS VARCHAR)) AS opt_type
        FROM read_parquet([{file_list_sql}], union_by_name=true)
        WHERE Symbol IS NOT NULL
          AND Name IS NOT NULL
          AND Expiry IS NOT NULL
          AND Strike IS NOT NULL
          AND Type IS NOT NULL
    """
    conn = duckdb.connect(":memory:")
    try:
        df = conn.execute(q).df()
    finally:
        conn.close()

    out: List[Contract] = []
    for row in df.to_dict(orient="records"):
        name = str(row.get("name") or "").strip().upper()
        typ = str(row.get("opt_type") or "").strip().upper()
        symbol = str(row.get("symbol") or "").strip().upper()
        exp = row.get("expiry")
        strike = row.get("strike")
        if not symbol or not name or not typ:
            continue
        if names_u and name not in names_u:
            continue
        if types_u and typ not in types_u:
            continue
        if not isinstance(exp, (datetime, date)):
            continue
        exp_d = exp.date() if isinstance(exp, datetime) else exp
        try:
            k = float(strike)
        except Exception:
            continue
        if not math.isfinite(k):
            continue
        out.append(Contract(symbol=symbol, name=name, expiry=exp_d, strike=float(k), option_type=typ))

    out = sorted(out, key=lambda x: (x.name, x.expiry, x.option_type, x.strike, x.symbol))
    if max_contracts > 0:
        out = out[: int(max_contracts)]
    return out


def _records_from_bars(contract: Contract, bars: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    for b in bars:
        t = b.get("time")
        if isinstance(t, datetime):
            ts = t
        else:
            continue
        if ts.tzinfo is not None:
            ts = ts.astimezone(IST).replace(tzinfo=None)
        try:
            o = float(b.get("o"))
            h = float(b.get("h"))
            l = float(b.get("l"))
            c = float(b.get("c"))
        except Exception:
            continue
        v_raw = b.get("v", 0)
        oi_raw = b.get("oi", 0)
        try:
            v = int(float(v_raw or 0))
        except Exception:
            v = 0
        try:
            oi = int(float(oi_raw or 0))
        except Exception:
            oi = 0
        recs.append(
            {
                "Symbol": contract.symbol,
                "Name": contract.name,
                "Expiry": contract.expiry,
                "Datetime": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "Open": o,
                "High": h,
                "Low": l,
                "Close": c,
                "Volume": max(0, int(v)),
                "OI": max(0, int(oi)),
                "Strike": float(contract.strike),
                "Type": contract.option_type,
            }
        )
    return recs


def _sanitize_rows(df: pd.DataFrame, interval: str) -> Tuple[pd.DataFrame, Dict[str, int]]:
    meta = {
        "input_rows": int(len(df)),
        "drop_missing_core": 0,
        "drop_non_positive_ohlc": 0,
        "drop_datetime_parse": 0,
        "drop_interval_misaligned": 0,
        "drop_duplicates": 0,
        "final_rows": 0,
    }
    if df.empty:
        return df, meta

    work = df.copy()

    for c in ["Symbol", "Name", "Type", "Datetime"]:
        work[c] = work[c].astype(str).str.strip()

    work["Expiry"] = pd.to_datetime(work["Expiry"], errors="coerce").dt.date
    work["Datetime"] = pd.to_datetime(work["Datetime"], errors="coerce")
    bad_dt = int(work["Datetime"].isna().sum())
    meta["drop_datetime_parse"] = bad_dt
    if bad_dt:
        work = work[work["Datetime"].notna()]

    iv = str(interval or "").strip().lower()
    bad_align = pd.Series(False, index=work.index, dtype=bool)
    if iv in {"1m", "1minute", "1min"}:
        bad_align = (work["Datetime"].dt.second != 0)
    elif iv in {"15m", "15minute", "15min"}:
        bad_align = (work["Datetime"].dt.second != 0) | ((work["Datetime"].dt.minute % 15) != 0)
    drop_align = int(bad_align.sum())
    meta["drop_interval_misaligned"] = drop_align
    if drop_align:
        work = work[~bad_align]

    work["Datetime"] = work["Datetime"].dt.floor("min")

    for c in ["Open", "High", "Low", "Close", "Strike"]:
        work[c] = pd.to_numeric(work[c], errors="coerce")

    for c in ["Volume", "OI"]:
        work[c] = pd.to_numeric(work[c], errors="coerce").fillna(0)

    required = ["Symbol", "Name", "Type", "Expiry", "Strike", "Open", "High", "Low", "Close"]
    before = len(work)
    work = work.dropna(subset=required)
    meta["drop_missing_core"] = int(before - len(work))

    for c in ["Open", "High", "Low", "Close", "Strike"]:
        work[c] = work[c].astype(float)

    # Enforce OHLC positivity.
    before2 = len(work)
    work = work[(work["Open"] > 0) & (work["High"] > 0) & (work["Low"] > 0) & (work["Close"] > 0)]
    meta["drop_non_positive_ohlc"] = int(before2 - len(work))

    # Ensure H/L consistency.
    mx = work[["Open", "High", "Low", "Close"]].max(axis=1)
    mn = work[["Open", "High", "Low", "Close"]].min(axis=1)
    work["High"] = pd.concat([work["High"], mx], axis=1).max(axis=1)
    work["Low"] = pd.concat([work["Low"], mn], axis=1).min(axis=1)

    work["Volume"] = work["Volume"].fillna(0).astype(int).clip(lower=0)
    work["OI"] = work["OI"].fillna(0).astype(int).clip(lower=0)

    work["Type"] = work["Type"].astype(str).str.upper().str.strip()
    work["Name"] = work["Name"].astype(str).str.upper().str.strip()
    work["Symbol"] = work["Symbol"].astype(str).str.upper().str.strip()

    before3 = len(work)
    work = work.drop_duplicates(subset=["Symbol", "Datetime", "Expiry", "Strike", "Type"], keep="last")
    meta["drop_duplicates"] = int(before3 - len(work))

    work["Datetime"] = work["Datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    work = work[OHLC_COLS].sort_values(["Datetime", "Symbol"], kind="mergesort").reset_index(drop=True)

    meta["final_rows"] = int(len(work))
    return work, meta


def _write_daily_buffer(interval: str, d: date, rows: List[Dict[str, Any]], *, is_mock: bool = False) -> Dict[str, int]:
    out = {
        "rows_in": int(len(rows)),
        "rows_clean": 0,
        "rows_written": 0,
    }
    if not rows:
        return out

    df = pd.DataFrame(rows, columns=OHLC_COLS)
    clean, _meta = _sanitize_rows(df, interval=interval)
    out["rows_clean"] = int(len(clean))
    if clean.empty:
        return out

    path = _velocity_file_path(interval, d, is_mock=is_mock)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        try:
            existing = pd.read_parquet(path)
            existing = existing[OHLC_COLS] if set(OHLC_COLS).issubset(existing.columns) else existing
            merged = pd.concat([existing, clean], ignore_index=True)
            merged, _ = _sanitize_rows(merged, interval=interval)
            merged.to_parquet(path, index=False)
            out["rows_written"] = int(len(merged))
            return out
        except Exception:
            # Fallback: overwrite with clean if existing file is unreadable.
            pass

    clean.to_parquet(path, index=False)
    out["rows_written"] = int(len(clean))
    return out


def _save_report(report: Dict[str, Any]) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = LOGS_DIR / f"truedata_velocity_backfill_{ts}.json"
    blob = json.dumps(report, indent=2, ensure_ascii=True, default=str)
    out.write_text(blob, encoding="utf-8")
    (LOGS_DIR / "truedata_velocity_backfill_latest.json").write_text(blob, encoding="utf-8")
    return out


def _run_stress_test(
    *,
    username: str,
    password: str,
    broker_token: str,
    symbols: Sequence[str],
    timeout_sec: float,
    requests_per_level: int,
    levels: Sequence[int],
) -> Dict[str, Any]:
    sample_syms = [s for s in symbols if str(s).strip()][:20]
    if not sample_syms:
        return {
            "enabled": True,
            "skipped": True,
            "reason": "no_symbols",
            "results": [],
            "recommended_max_workers": 1,
            "recommended_min_gap_sec": 0.25,
        }

    level_results: List[Dict[str, Any]] = []

    for lvl in levels:
        lvl = max(1, int(lvl))
        limiter = RateLimiter(max_parallel=lvl, min_gap_sec=0.0)
        err_counter: Counter[str] = Counter()
        total = max(lvl, int(requests_per_level))
        latencies: List[float] = []
        ok = 0

        local = threading.local()

        def _client() -> TrueDataRESTClient:
            cli = getattr(local, "cli", None)
            if cli is None:
                cli = TrueDataRESTClient(
                    username=username,
                    password=password,
                    broker_token=broker_token,
                    timeout_sec=timeout_sec,
                )
                local.cli = cli
            return cli

        def _one(i: int) -> Tuple[bool, str, float]:
            sym = sample_syms[i % len(sample_syms)]
            t0 = time.perf_counter()
            try:
                with limiter.acquire():
                    rows = _client().get_last_n_bars(sym, bars=40, interval="1m")
                dt = max(0.0, time.perf_counter() - t0)
                if rows:
                    return True, "", dt
                return False, "no_data", dt
            except Exception as e:
                dt = max(0.0, time.perf_counter() - t0)
                return False, str(e), dt

        with ThreadPoolExecutor(max_workers=lvl) as ex:
            futs = [ex.submit(_one, i) for i in range(total)]
            for fut in as_completed(futs):
                is_ok, err, dt = fut.result()
                latencies.append(dt)
                if is_ok:
                    ok += 1
                else:
                    err_counter[_classify_error(err)] += 1

        rate_err = int(err_counter.get("rate_limit", 0))
        auth_err = int(err_counter.get("auth", 0))
        success_rate = float(ok / total) if total else 0.0
        level_results.append(
            {
                "workers": lvl,
                "requests": total,
                "ok": ok,
                "success_rate": round(success_rate, 4),
                "rate_limit_errors": rate_err,
                "auth_errors": auth_err,
                "error_buckets": dict(err_counter),
                "latency_avg_sec": round(sum(latencies) / len(latencies), 4) if latencies else 0.0,
                "latency_p95_sec": round(sorted(latencies)[int(max(0, len(latencies) * 0.95 - 1))], 4) if latencies else 0.0,
            }
        )

        # Auth broken: no point in testing higher levels.
        if auth_err > 0 and ok == 0:
            break

    recommended_workers = 1
    for row in level_results:
        if row["success_rate"] >= 0.90 and int(row["rate_limit_errors"]) == 0 and int(row["auth_errors"]) == 0:
            recommended_workers = max(recommended_workers, int(row["workers"]))

    rec_gap = 0.30 if recommended_workers <= 1 else 0.15 if recommended_workers <= 2 else 0.08

    return {
        "enabled": True,
        "skipped": False,
        "levels": list(levels),
        "sample_symbols": sample_syms,
        "results": level_results,
        "recommended_max_workers": int(recommended_workers),
        "recommended_min_gap_sec": float(rec_gap),
    }


def _fetch_contract_interval_rows(
    *,
    contract: Contract,
    interval: str,
    start_dt: datetime,
    end_dt: datetime,
    chunk_days: int,
    retries: int,
    retry_backoff_sec: float,
    retry_jitter_sec: float,
    limiter: RateLimiter,
    client_factory,
) -> Dict[str, Any]:
    rows_out: List[Dict[str, Any]] = []
    req_total = 0
    req_ok = 0
    err_buckets: Counter[str] = Counter()
    first_err = ""

    for c_from, c_to in _iter_date_chunks(start_dt, end_dt, chunk_days):
        attempt = 0
        while True:
            attempt += 1
            req_total += 1
            try:
                with limiter.acquire():
                    bars = client_factory().get_bars(contract.symbol, c_from, c_to, interval=interval)
                req_ok += 1
                if bars:
                    rows_out.extend(_records_from_bars(contract, bars))
                break
            except Exception as e:
                err = str(e)
                bucket = _classify_error(err)
                err_buckets[bucket] += 1
                if not first_err:
                    first_err = err
                if attempt > max(0, int(retries)):
                    break
                sleep_for = max(0.05, float(retry_backoff_sec)) * (2 ** (attempt - 1))
                if _is_rate_limit_error(err):
                    sleep_for = max(sleep_for, 0.6)
                if retry_jitter_sec > 0:
                    sleep_for += random.uniform(0.0, float(retry_jitter_sec))
                time.sleep(min(sleep_for, 15.0))

    return {
        "interval": interval,
        "rows": rows_out,
        "requests": int(req_total),
        "requests_ok": int(req_ok),
        "error_buckets": dict(err_buckets),
        "first_error": first_err,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TrueData Velocity 2.0 backfill + stress test into OhlcData/velocity_v2")
    p.add_argument(
        "--enable-truedata",
        action="store_true",
        help="Safety gate: TrueData live mode is disabled by default unless this flag is explicitly set.",
    )
    p.add_argument("--username", type=str, default=os.getenv("TRUEDATA_USER", ""), help="TrueData username (or env TRUEDATA_USER).")
    p.add_argument("--password", type=str, default=os.getenv("TRUEDATA_PASSWORD", ""), help="TrueData password (or env TRUEDATA_PASSWORD).")
    p.add_argument("--broker-token", type=str, default=os.getenv("TRUEDATA_BROKER_TOKEN", ""), help="Optional broker token.")

    p.add_argument("--from-date", type=str, default="", help="Start date YYYY-MM-DD (default: today-30d).")
    p.add_argument("--to-date", type=str, default="", help="End date YYYY-MM-DD (default: today).")
    p.add_argument("--backfill-days", type=int, default=30, help="Used when from-date not provided.")

    p.add_argument("--intervals", type=str, default="1m,15m", help="CSV intervals from {1m,15m}.")
    p.add_argument("--chunk-days-1m", type=int, default=5)
    p.add_argument("--chunk-days-15m", type=int, default=30)

    p.add_argument("--max-workers", type=int, default=0, help="0 => auto from stress result or fallback 2.")
    p.add_argument("--min-gap-sec", type=float, default=0.0, help="0 => auto from stress result or fallback 0.15.")
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--retry-backoff-sec", type=float, default=0.6)
    p.add_argument("--retry-jitter-sec", type=float, default=0.2)
    p.add_argument("--timeout-sec", type=float, default=25.0)

    p.add_argument("--types", type=str, default="CE,PE", help="Contract types CSV from CE,PE,FUT,EQ.")
    p.add_argument("--names", type=str, default="", help="Underlying names CSV (default from settings CUSTOM_SYMBOL_UNIVERSE).")
    p.add_argument("--discover-last-n-days", type=int, default=8, help="Discover contracts from latest N OhlcData day files.")
    p.add_argument("--max-contracts", type=int, default=0, help="0 => no cap.")

    p.add_argument("--stress-test", action="store_true", help="Run rate-limit stress probe before backfill.")
    p.add_argument("--stress-requests", type=int, default=24, help="Requests per stress level.")
    p.add_argument("--stress-levels", type=str, default="1,2,4,6,8", help="Worker levels CSV for stress probe.")

    p.add_argument("--mock", action="store_true", help="Mock mode for local pipeline validation (no network).")
    p.add_argument("--dry-run", action="store_true", help="Discover + stress only, no parquet write.")
    p.add_argument("--flush-rows", type=int, default=20000, help="Flush parquet buffer after this many rows per interval/day.")
    return p


def main() -> int:
    args = _build_parser().parse_args()

    if (not bool(args.mock)) and (not bool(args.enable_truedata)):
        print("DISABLED_BY_POLICY: TrueData live mode is disabled. Use --enable-truedata when you want to re-enable.")
        return 0

    if not args.mock:
        if not str(args.username or "").strip() or not str(args.password or "").strip():
            print("ERROR: missing TrueData credentials (--username/--password or TRUEDATA_USER/TRUEDATA_PASSWORD)")
            return 2

    to_d = _parse_date(args.to_date) if str(args.to_date).strip() else datetime.now(tz=IST).date()
    from_d = _parse_date(args.from_date) if str(args.from_date).strip() else (to_d - timedelta(days=max(1, int(args.backfill_days))))
    if from_d > to_d:
        from_d, to_d = to_d, from_d

    start_dt = datetime(from_d.year, from_d.month, from_d.day, 9, 15, 0)
    end_dt = datetime(to_d.year, to_d.month, to_d.day, 15, 30, 0)

    intervals: List[str] = []
    for token in str(args.intervals or "1m,15m").split(","):
        t = str(token).strip().lower()
        if t in {"1m", "1min", "1minute"}:
            t = "1m"
        elif t in {"15m", "15min", "15minute"}:
            t = "15m"
        else:
            continue
        if t not in intervals:
            intervals.append(t)
    if not intervals:
        intervals = ["1m", "15m"]

    contract_types = _ensure_contract_types(args.types)
    names: List[str]
    if str(args.names or "").strip():
        names = [str(x).strip().upper() for x in str(args.names).split(",") if str(x).strip()]
    else:
        names = _load_names_from_settings()

    contracts = discover_contracts_from_ohlc(
        names=names,
        contract_types=contract_types,
        discover_last_n_days=max(1, int(args.discover_last_n_days)),
        max_contracts=max(0, int(args.max_contracts)),
    )

    report: Dict[str, Any] = {
        "run_at": _now_iso(),
        "mode": "mock" if args.mock else "live",
        "date_range": {"from": str(from_d), "to": str(to_d)},
        "intervals": intervals,
        "types": contract_types,
        "names": names,
        "discover_last_n_days": int(args.discover_last_n_days),
        "contracts_discovered": int(len(contracts)),
        "contracts_sample": [
            {
                "symbol": c.symbol,
                "name": c.name,
                "expiry": str(c.expiry),
                "strike": c.strike,
                "type": c.option_type,
            }
            for c in contracts[:20]
        ],
        "stress_test": {},
        "limits": {},
        "backfill": {
            "requests_total": 0,
            "requests_ok": 0,
            "error_buckets": {},
            "rows_raw": 0,
            "rows_flushed": 0,
            "files_touched": 0,
            "interval_stats": {},
            "first_error": "",
        },
    }

    if not contracts:
        report["backfill"]["note"] = "No contracts discovered from OhlcData source files."
        out = _save_report(report)
        print(f"NO_CONTRACTS report={out}")
        return 0

    # Run stress probe first (or simulated defaults in mock mode).
    stress: Dict[str, Any]
    if args.stress_test and not args.mock:
        levels = []
        for x in str(args.stress_levels or "1,2,4").split(","):
            x = str(x).strip()
            if not x:
                continue
            try:
                levels.append(max(1, int(x)))
            except Exception:
                continue
        if not levels:
            levels = [1, 2, 4]
        stress = _run_stress_test(
            username=str(args.username),
            password=str(args.password),
            broker_token=str(args.broker_token),
            symbols=[c.symbol for c in contracts],
            timeout_sec=float(args.timeout_sec),
            requests_per_level=max(4, int(args.stress_requests)),
            levels=levels,
        )
    else:
        stress = {
            "enabled": bool(args.stress_test),
            "skipped": True,
            "reason": "mock_or_disabled",
            "recommended_max_workers": 2,
            "recommended_min_gap_sec": 0.15,
            "results": [],
        }
    report["stress_test"] = stress

    auto_workers = int(stress.get("recommended_max_workers", 2) or 2)
    auto_gap = float(stress.get("recommended_min_gap_sec", 0.15) or 0.15)
    max_workers = max(1, int(args.max_workers)) if int(args.max_workers) > 0 else max(1, auto_workers)
    min_gap_sec = float(args.min_gap_sec) if float(args.min_gap_sec) > 0 else float(auto_gap)

    report["limits"] = {
        "max_workers_effective": int(max_workers),
        "min_gap_sec_effective": float(min_gap_sec),
        "retries": int(args.retries),
        "retry_backoff_sec": float(args.retry_backoff_sec),
        "retry_jitter_sec": float(args.retry_jitter_sec),
        "timeout_sec": float(args.timeout_sec),
    }

    if args.dry_run:
        out = _save_report(report)
        print(f"DRY_RUN report={out}")
        return 0

    if not args.mock:
        # Preflight auth check once.
        try:
            cli = TrueDataRESTClient(
                username=str(args.username),
                password=str(args.password),
                broker_token=str(args.broker_token),
                timeout_sec=float(args.timeout_sec),
            )
            # Token fetch happens lazily, force now.
            _ = cli._ensure_token()
        except Exception as e:
            report["backfill"]["first_error"] = str(e)
            report["backfill"]["error_buckets"] = {"auth": 1}
            out = _save_report(report)
            print(f"AUTH_FAILED report={out} err={e}")
            return 3

    limiter = RateLimiter(max_parallel=max_workers, min_gap_sec=min_gap_sec)
    local = threading.local()

    def _client_factory() -> TrueDataRESTClient:
        if args.mock:
            # Lightweight mock via deterministic random bars.
            cli = getattr(local, "mock_cli", None)
            if cli is None:
                cli = object()
                local.mock_cli = cli
            class _Mock:
                def get_bars(self, symbol: str, start_dt: datetime, end_dt: datetime, interval: str):
                    out = []
                    step = 1 if interval == "1m" else 15
                    cur = start_dt
                    px = 100.0 + (abs(hash(symbol)) % 50)
                    while cur <= end_dt:
                        jitter = (abs(hash((symbol, cur.minute, cur.hour))) % 20 - 10) * 0.01
                        o = max(1.0, px)
                        c = max(1.0, px * (1.0 + jitter * 0.001))
                        h = max(o, c) * (1.0 + 0.0008)
                        l = min(o, c) * (1.0 - 0.0008)
                        out.append({"time": cur, "o": o, "h": h, "l": l, "c": c, "v": 1000, "oi": 100})
                        px = c
                        cur = cur + timedelta(minutes=step)
                    return out
            return _Mock()  # type: ignore[return-value]

        cli2 = getattr(local, "cli", None)
        if cli2 is None:
            cli2 = TrueDataRESTClient(
                username=str(args.username),
                password=str(args.password),
                broker_token=str(args.broker_token),
                timeout_sec=float(args.timeout_sec),
            )
            local.cli = cli2
        return cli2

    chunk_days_map = {
        "1m": max(1, int(args.chunk_days_1m)),
        "15m": max(1, int(args.chunk_days_15m)),
    }

    buffers: Dict[Tuple[str, date], List[Dict[str, Any]]] = defaultdict(list)
    files_touched: set[str] = set()
    backfill_errs: Counter[str] = Counter()
    rows_raw = 0
    req_total = 0
    req_ok = 0
    first_error = ""
    interval_rows: Counter[str] = Counter()

    def _flush_key(k: Tuple[str, date]) -> None:
        nonlocal files_touched
        iv, d = k
        payload = buffers.get(k, [])
        if not payload:
            return
        _ = _write_daily_buffer(iv, d, payload, is_mock=bool(args.mock))
        files_touched.add(str(_velocity_file_path(iv, d, is_mock=bool(args.mock))))
        buffers[k] = []

    def _flush_all() -> None:
        for k in list(buffers.keys()):
            _flush_key(k)

    futures = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for c in contracts:
            for iv in intervals:
                futures.append(
                    ex.submit(
                        _fetch_contract_interval_rows,
                        contract=c,
                        interval=iv,
                        start_dt=start_dt,
                        end_dt=end_dt,
                        chunk_days=chunk_days_map.get(iv, 5),
                        retries=int(args.retries),
                        retry_backoff_sec=float(args.retry_backoff_sec),
                        retry_jitter_sec=float(args.retry_jitter_sec),
                        limiter=limiter,
                        client_factory=_client_factory,
                    )
                )

        for fut in as_completed(futures):
            res = fut.result()
            iv = str(res.get("interval") or "")
            req_total += int(res.get("requests", 0) or 0)
            req_ok += int(res.get("requests_ok", 0) or 0)

            errs = res.get("error_buckets", {}) if isinstance(res.get("error_buckets"), dict) else {}
            for k, v in errs.items():
                backfill_errs[str(k)] += int(v or 0)

            ferr = str(res.get("first_error") or "").strip()
            if ferr and not first_error:
                first_error = ferr

            rows = res.get("rows", []) if isinstance(res.get("rows"), list) else []
            if not rows:
                continue

            rows_raw += int(len(rows))
            interval_rows[iv] += int(len(rows))
            for r in rows:
                try:
                    d = datetime.strptime(str(r.get("Datetime")), "%Y-%m-%d %H:%M:%S").date()
                except Exception:
                    continue
                key = (iv, d)
                buffers[key].append(r)
                if len(buffers[key]) >= max(1000, int(args.flush_rows)):
                    _flush_key(key)

    _flush_all()

    report["backfill"]["requests_total"] = int(req_total)
    report["backfill"]["requests_ok"] = int(req_ok)
    report["backfill"]["error_buckets"] = dict(backfill_errs)
    report["backfill"]["rows_raw"] = int(rows_raw)
    report["backfill"]["rows_flushed"] = int(sum(interval_rows.values()))
    report["backfill"]["files_touched"] = int(len(files_touched))
    report["backfill"]["interval_stats"] = {k: int(v) for k, v in interval_rows.items()}
    report["backfill"]["first_error"] = first_error

    out = _save_report(report)
    print(
        "DONE "
        f"contracts={len(contracts)} "
        f"requests_ok={req_ok}/{req_total} "
        f"rows={rows_raw} "
        f"files={len(files_touched)} "
        f"report={out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
