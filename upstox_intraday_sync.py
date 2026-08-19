"""
Upstox 15m option-contract sync into DuckDB intraday table.

Features:
- Priority-symbol aware contract discovery from Upstox master
- 6-month backfill + daily incremental sync
- Chunked API pulls with retry/backoff for ban-safe behavior
- State table for rotation/resume (`upstox_intraday_sync_state`)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import re
import socket
import sys
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import duckdb
import pandas as pd
import numpy as np

try:
    import fcntl  # POSIX advisory file lock (macOS/Linux)
except Exception:  # pragma: no cover
    fcntl = None
from settings import (
    CUSTOM_SYMBOL_UNIVERSE,
    DB_PATH,
    DB_TABLE_NAME,
    INDEX_SYMBOLS,
    INTRADAY_TABLE_NAME,
    PARQUET_MIRROR_CONFIG,
    STRIKE_CONFIG,
    SYMBOL_UNIVERSE_MODE,
    UPSTOX_INTRADAY_SYNC_CONFIG,
)
from symbol_universe import resolve_symbol_universe
from utils.duckdb_readonly import open_read_connection
from utils.parquet_mirror import mirror_duckdb_to_parquet
from utils.live_market import (
    UPSTOX_INDEX_ALIASES,
    fetch_openchart_historical_candles,
    fetch_upstox_ltp,
    fetch_upstox_historical_candles,
    upstox_fetch_instruments_master_nse,
    upstox_resolve_underlying_instrument_key,
)

ROOT = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)
GATEWAY_CFG_PATH = ROOT / "data" / "live_gateway_config.json"
TOKEN_CACHE_PATH = ROOT / "data" / "mstock_tokens_cache.json"
SYNC_LOCK_PATH = ROOT / "data" / "upstox_intraday_sync.lock"
LAST_SYNC_STATUS_PATH = ROOT / "data" / "last_sync_status.json"
SYNC_STATE_TABLE = "upstox_intraday_sync_state"
SYNC_STAGE_TABLE = "upstox_intraday_sync_stage"
INTRADAY_TABLE = INTRADAY_TABLE_NAME
OPTIONS_TABLE_COLUMNS = [
    "date",
    "symbol",
    "strike",
    "option_type",
    "open",
    "high",
    "low",
    "close",
    "vol",
    "oi",
    "oi_change",
    "expiry_date",
    "raw_expiry",
    "final_expiry",
    "minutes_to_expiry",
    "underlying_price",
]
# Tracks per-symbol adaptive strike-cap state across sync cycles.
_ADAPTIVE_STRIKE_CAP_STATE: Dict[str, Dict[str, float]] = {}


@dataclass(frozen=True)
class OptionContract:
    instrument_key: str
    symbol: str
    strike: float
    option_type: str
    expiry_date: date
    trading_symbol: str


def _norm(text: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(text or "").upper())


def _enforce_duckdb_runtime_guard() -> None:
    """
    Prevent known-unsafe runtime combo that has repeatedly crashed this workload
    on Apple Silicon (native SIGSEGV inside _duckdb extension).
    """
    allow_unsafe = str(os.getenv("ALLOW_UNSAFE_DUCKDB_RUNTIME", "0")).strip() == "1"
    if allow_unsafe:
        return
    duckdb_ver = str(getattr(duckdb, "__version__", "") or "")
    system_name = str(platform.system() or "").strip().lower()
    machine = str(platform.machine() or "").strip().lower()
    if system_name == "darwin" and machine in {"arm64", "aarch64"} and duckdb_ver.startswith("1.4.4"):
        raise RuntimeError(
            "Blocked unsafe DuckDB runtime: macOS ARM64 + duckdb 1.4.4. "
            "This combo has produced repeated native crashes (SIGSEGV) in sync runs. "
            "Use duckdb 1.2.x/1.1.x or set ALLOW_UNSAFE_DUCKDB_RUNTIME=1 to override."
        )


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return bool(default)
    txt = str(raw).strip().lower()
    if not txt:
        return bool(default)
    return txt in {"1", "true", "yes", "y", "on"}


def _duckdb_upsert_mode() -> str:
    """
    Control intraday PK collision handling during sync writes.

    Modes:
    - delete_insert: legacy behavior (explicit DELETE by PK then INSERT)
    - on_conflict_update: INSERT ... ON CONFLICT DO UPDATE
    - insert_only: INSERT ... ON CONFLICT DO NOTHING

    On Apple Silicon we default to insert_only to avoid DELETE/index maintenance
    crash paths seen in native DuckDB segfault reports.
    """
    explicit = str(os.getenv("UPSTOX_SYNC_DUCKDB_UPSERT_MODE", "") or "").strip().lower()
    if explicit in {"delete_insert", "on_conflict_update", "insert_only"}:
        return explicit
    # Backward-compatible toggle.
    safe_append_toggle = os.getenv("UPSTOX_SYNC_DUCKDB_SAFE_APPEND_ONLY")
    if safe_append_toggle is not None:
        return "insert_only" if _env_flag("UPSTOX_SYNC_DUCKDB_SAFE_APPEND_ONLY", default=False) else "delete_insert"
    system_name = str(platform.system() or "").strip().lower()
    machine = str(platform.machine() or "").strip().lower()
    if system_name == "darwin" and machine in {"arm64", "aarch64"}:
        return "insert_only"
    return "delete_insert"


def _duckdb_writer_threads() -> int:
    """
    Writer-side DuckDB thread count.
    Defaulting to single-thread mode on macOS ARM64 reduces exposure to
    native concurrency crashes seen under heavy write workloads.
    """
    raw = os.getenv("UPSTOX_DUCKDB_THREADS")
    if raw is not None and str(raw).strip():
        try:
            return max(1, min(32, int(str(raw).strip())))
        except Exception:
            pass
    system_name = str(platform.system() or "").strip().lower()
    machine = str(platform.machine() or "").strip().lower()
    if system_name == "darwin" and machine in {"arm64", "aarch64"}:
        return 1
    return 4


def _dedup_symbols(symbols: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for raw in symbols:
        s = str(raw or "").strip().upper()
        if not s:
            continue
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _first_non_empty(row: Dict[str, Any], keys: Tuple[str, ...], default: Any = "") -> Any:
    for key in keys:
        if key in row:
            value = row.get(key)
            if value is None:
                continue
            if isinstance(value, str):
                if value.strip():
                    return value
                continue
            return value
    return default


def _parse_expiry(value: Any) -> Optional[date]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, (int, float)):
        v = float(value)
        if v > 1_000_000_000_000:
            try:
                return datetime.fromtimestamp(v / 1000.0).date()
            except Exception:
                pass
        if v > 1_000_000_000:
            try:
                return datetime.fromtimestamp(v).date()
            except Exception:
                pass
    s = str(value).strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).date()
    except Exception:
        pass
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d%b%Y", "%d%b%y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except Exception:
            continue
    return None


def _option_side(row: Dict[str, Any]) -> str:
    for key in ("option_type", "optionType", "opttype", "opt_type"):
        v = str(row.get(key, "") or "").strip().upper()
        if v in {"CE", "PE"}:
            return v
    inst = str(_first_non_empty(row, ("instrument_type", "instrumentType", "instrumenttype", "type"), "")).upper().strip()
    if inst in {"CE", "PE"}:
        return inst
    tsym = _norm(_first_non_empty(row, ("trading_symbol", "tradingSymbol", "tradingsymbol", "symbol"), ""))
    if tsym.endswith("CE"):
        return "CE"
    if tsym.endswith("PE"):
        return "PE"
    return ""


def _strike_value(row: Dict[str, Any]) -> Optional[float]:
    raw = _first_non_empty(
        row,
        ("strike_price", "strikePrice", "strikeprice", "strike", "exercise_price"),
        None,
    )
    try:
        val = float(raw)
    except Exception:
        return None
    if not (val > 0):
        return None
    return float(val)


def _load_gateway_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_upstox_creds(cfg: Dict[str, Any]) -> Tuple[str, str]:
    def _is_placeholder(value: Any, *, kind: str) -> bool:
        s = str(value or "").strip()
        if not s:
            return True
        u = s.upper()
        if u in {"REALKEY123", "REALSECRET123", "REALTOKEN123"}:
            return True
        if u.startswith("YOUR_") or u.startswith("ENTER_") or u.startswith("PASTE_"):
            return True
        # Upstox access token is JWT-like in practice; reject obvious placeholders.
        if kind == "token" and ("." not in s or len(s) < 40):
            return True
        return False

    up = cfg.get("upstox", {}) if isinstance(cfg.get("upstox"), dict) else {}
    api_key = str(up.get("api_key", "") or "").strip()
    access_token = str(up.get("access_token", "") or "").strip()
    if _is_placeholder(api_key, kind="key"):
        api_key = ""
    if _is_placeholder(access_token, kind="token"):
        access_token = ""
    if api_key and access_token:
        return api_key, access_token
    # Fallback path: shared token cache lets gateway config remain sanitized on disk.
    if TOKEN_CACHE_PATH.exists():
        try:
            token_cache = json.loads(TOKEN_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(token_cache, dict):
                if not api_key:
                    cand_key = str(token_cache.get("upstox_api_key", "") or "").strip()
                    if not _is_placeholder(cand_key, kind="key"):
                        api_key = cand_key
                if not access_token:
                    cand_tok = str(token_cache.get("upstox_access_token", "") or "").strip()
                    if not _is_placeholder(cand_tok, kind="token"):
                        access_token = cand_tok
        except Exception:
            pass
    return api_key, access_token


def _resolve_priority_symbols(cfg: Dict[str, Any], explicit_symbols: Optional[List[str]] = None) -> List[str]:
    if explicit_symbols:
        return _dedup_symbols(explicit_symbols)

    configured = cfg.get("symbols")
    configured_list = _dedup_symbols(configured) if isinstance(configured, list) else []

    seed = cfg.get("long_term_seed_symbols")
    seed_list = _dedup_symbols(seed) if isinstance(seed, list) else []

    # Respect runtime gateway selection first (data-center + live sync should follow this basket).
    merged_primary = _dedup_symbols(configured_list + seed_list)
    if merged_primary:
        return merged_primary

    # Fallback only when gateway config does not provide a symbol basket.
    if str(SYMBOL_UNIVERSE_MODE or "").strip().upper() == "CUSTOM_LIST":
        custom = _dedup_symbols(CUSTOM_SYMBOL_UNIVERSE or [])
        if custom:
            return custom

    return resolve_symbol_universe(
        configured_symbols=[],
        fallback_symbols=[],
        use_db=True,
        min_rows=1,
        limit=500,
    )


def _subtract_trading_days(anchor: datetime, trading_days: int) -> datetime:
    """
    Move backward by N trading days (Mon-Fri), preserving time component.
    """
    n = max(1, int(trading_days))
    cur = anchor
    moved = 0
    while moved < n:
        cur = cur - timedelta(days=1)
        if cur.weekday() < 5:
            moved += 1
    return cur


def _upstox_dns_preflight(host: str = "api.upstox.com") -> Tuple[bool, str]:
    try:
        socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        return True, ""
    except Exception as e:
        return False, f"Upstox DNS resolve failed for {host}: {e}"


def _alias_prefix_match(tsym: str, alias_key: str) -> bool:
    """
    Match alias as a symbol prefix with a sane boundary.
    Prevents collisions like NIFTY matching NIFTYFINSERVICE.
    """
    if not tsym or not alias_key:
        return False
    if not tsym.startswith(alias_key):
        return False
    if len(tsym) == len(alias_key):
        return True
    next_ch = tsym[len(alias_key)]
    # Normal contract strings continue with strike digits/date tokens.
    # If next char is alphabetic, it's likely another symbol family.
    return not next_ch.isalpha()


def _contract_symbol(
    row: Dict[str, Any],
    alias_lookup: Dict[str, str],
    alias_keys_by_len: List[str],
) -> Optional[str]:
    under = _norm(_first_non_empty(row, ("underlying_symbol", "underlyingSymbol", "underlying", "name"), ""))
    tsym = _norm(_first_non_empty(row, ("trading_symbol", "tradingSymbol", "tradingsymbol", "symbol"), ""))

    if under in alias_lookup:
        return alias_lookup[under]

    for alias_key in alias_keys_by_len:
        if _alias_prefix_match(tsym, alias_key):
            return alias_lookup.get(alias_key)
    return None


def discover_priority_option_contracts(
    priority_symbols: List[str],
    backfill_days: int = 180,
    max_future_expiry_days: int = 120,
) -> Tuple[List[OptionContract], str]:
    rows, err = upstox_fetch_instruments_master_nse(force_refresh=False)
    if err or not rows:
        return [], err or "Unable to load Upstox master"

    target_symbols = _dedup_symbols(priority_symbols)
    if not target_symbols:
        return [], "Priority symbols empty"

    alias_lookup: Dict[str, str] = {}
    for sym in target_symbols:
        alias_lookup[_norm(sym)] = sym
        for alias in UPSTOX_INDEX_ALIASES.get(sym, []):
            alias_lookup[_norm(alias)] = sym
    alias_keys_by_len = sorted(alias_lookup.keys(), key=len, reverse=True)

    today = datetime.now().date()
    min_expiry = today - timedelta(days=max(5, int(backfill_days)))
    max_expiry = today + timedelta(days=max(15, int(max_future_expiry_days)))

    by_key: Dict[str, OptionContract] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue

        key = str(_first_non_empty(row, ("instrument_key", "instrumentKey", "token", "instrument_token"), "")).strip()
        if not key:
            continue

        seg = str(_first_non_empty(row, ("segment", "exchange_segment", "exchange", "segment_name"), "")).upper()
        inst = str(_first_non_empty(row, ("instrument_type", "instrumentType", "instrumenttype", "type"), "")).upper()
        if ("NSE_FO" not in seg) and (seg not in {"NFO", "FO"}) and (not key.startswith("NSE_FO|")):
            continue
        if "OPT" not in inst and inst not in {"CE", "PE"}:
            continue

        side = _option_side(row)
        if side not in {"CE", "PE"}:
            continue

        symbol = _contract_symbol(row, alias_lookup=alias_lookup, alias_keys_by_len=alias_keys_by_len)
        if not symbol:
            continue

        expiry = _parse_expiry(_first_non_empty(row, ("expiry", "expiry_date", "expiryDate", "exp_date"), ""))
        if expiry is None:
            continue
        if expiry < min_expiry or expiry > max_expiry:
            continue

        strike = _strike_value(row)
        if strike is None:
            continue

        tsym = str(_first_non_empty(row, ("trading_symbol", "tradingSymbol", "tradingsymbol", "symbol"), "")).strip()
        by_key[key] = OptionContract(
            instrument_key=key,
            symbol=symbol,
            strike=float(strike),
            option_type=side,
            expiry_date=expiry,
            trading_symbol=tsym,
        )

    contracts = sorted(
        by_key.values(),
        key=lambda c: (c.symbol, c.expiry_date, c.strike, c.option_type),
    )
    return contracts, ""


def _interval_step(interval: str) -> timedelta:
    v = str(interval or "").strip().lower()
    if v in {"day", "1d"}:
        return timedelta(days=1)
    if v in {"1minute", "1m", "1min"}:
        return timedelta(minutes=1)
    if v in {"3minute", "3m", "3min"}:
        return timedelta(minutes=3)
    if v in {"5minute", "5m", "5min"}:
        return timedelta(minutes=5)
    if v in {"10minute", "10m", "10min"}:
        return timedelta(minutes=10)
    if v in {"30minute", "30m", "30min"}:
        return timedelta(minutes=30)
    if v in {"60minute", "60m", "60min", "1h"}:
        return timedelta(minutes=60)
    return timedelta(minutes=15)


def _interval_source_suffix(interval: str) -> str:
    v = str(interval or "").strip().lower()
    if v in {"day", "1d"}:
        return "1d"
    if v in {"1minute", "1m", "1min"}:
        return "1m"
    if v in {"3minute", "3m", "3min"}:
        return "3m"
    if v in {"5minute", "5m", "5min"}:
        return "5m"
    if v in {"10minute", "10m", "10min"}:
        return "10m"
    if v in {"30minute", "30m", "30min"}:
        return "30m"
    if v in {"60minute", "60m", "60min", "1h"}:
        return "60m"
    return "15m"


def _effective_api_interval(target_interval: str) -> Tuple[str, int]:
    """
    Prefer native interval from Upstox V3 historical candles.
    If native interval is unavailable, upstream fetch helper falls back.
    Returns:
      (api_interval, aggregate_minutes)
    """
    v = str(target_interval or "").strip().lower()
    if v in {"15minute", "15m", "15min"}:
        return "15minute", 0
    if v in {"30minute", "30m", "30min"}:
        return "30minute", 0
    if v in {"day", "1d"}:
        return "day", 0
    if v in {"1minute", "1m", "1min"}:
        return "1minute", 0
    return "15minute", 0


def _normalize_data_provider(value: Any) -> str:
    raw = str(value or "").strip().lower()
    if raw in {"openchart", "open_chart", "nse", "nse_chart"}:
        return "openchart"
    if raw in {"auto", "fallback"}:
        return "auto"
    return "upstox"


def _openchart_interval(target_interval: str) -> str:
    raw = str(target_interval or "").strip().lower()
    alias = {
        "1minute": "1m",
        "1min": "1m",
        "1m": "1m",
        "3minute": "5m",
        "3min": "5m",
        "3m": "5m",
        "5minute": "5m",
        "5min": "5m",
        "5m": "5m",
        "10minute": "10m",
        "10min": "10m",
        "10m": "10m",
        "15minute": "15m",
        "15min": "15m",
        "15m": "15m",
        "30minute": "30m",
        "30min": "30m",
        "30m": "30m",
        "60minute": "1h",
        "60min": "1h",
        "60m": "1h",
        "1h": "1h",
        "day": "1d",
        "1d": "1d",
    }
    return alias.get(raw, "15m")


def _openchart_symbol_candidates(contract: OptionContract) -> List[str]:
    out: List[str] = []
    exp = contract.expiry_date
    strike_int = int(round(float(contract.strike)))
    sym = str(contract.symbol or "").upper().strip()
    side = str(contract.option_type or "").upper().strip()
    tsym = str(contract.trading_symbol or "").strip()
    if tsym:
        out.append(tsym)
    if sym and strike_int > 0 and side in {"CE", "PE"}:
        out.append(f"{sym} {exp.strftime('%d %b %Y').upper()} {strike_int} {side}")
        out.append(f"{sym}{exp.strftime('%d%b%Y').upper()}{strike_int}{side}")
        out.append(f"{sym}{strike_int}{side}")
    dedup: List[str] = []
    seen: set[str] = set()
    for item in out:
        key = str(item or "").strip().upper()
        if not key or key in seen:
            continue
        seen.add(key)
        dedup.append(str(item).strip())
    return dedup


def _fetch_contract_candles(
    provider: str,
    api_key: str,
    access_token: str,
    contract: OptionContract,
    upstox_interval: str,
    target_interval: str,
    chunk_start: datetime,
    chunk_end: datetime,
    max_retries: int,
    upstox_enabled: bool,
) -> Tuple[Optional[List[Dict[str, Any]]], str, str]:
    mode = _normalize_data_provider(provider)
    openchart_iv = _openchart_interval(target_interval)
    upstox_err = ""

    def _fetch_upstox_once() -> Tuple[Optional[List[Dict[str, Any]]], str]:
        if not upstox_enabled:
            return None, "Upstox credentials unavailable"
        return fetch_upstox_historical_candles(
            api_key=api_key,
            access_token=access_token,
            instrument_key=contract.instrument_key,
            interval=upstox_interval,
            from_dt=chunk_start,
            to_dt=chunk_end,
            max_retries=max_retries,
        )

    def _fetch_openchart_once() -> Tuple[Optional[List[Dict[str, Any]]], str]:
        last = "OpenChart query exhausted"
        for q in _openchart_symbol_candidates(contract):
            rows, err = fetch_openchart_historical_candles(
                symbol=q,
                segment="FO",
                interval=openchart_iv,
                from_dt=chunk_start,
                to_dt=chunk_end,
                max_retries=max_retries,
            )
            if err:
                last = err
                continue
            return rows, ""
        return None, last

    if mode == "upstox":
        rows, err = _fetch_upstox_once()
        return rows, err, "upstox"

    if mode == "openchart":
        rows, err = _fetch_openchart_once()
        return rows, err, "openchart"

    # auto mode
    rows, upstox_err = _fetch_upstox_once()
    if not upstox_err and rows:
        return rows, "", "upstox"

    rows2, err2 = _fetch_openchart_once()
    if not err2 and rows2 is not None:
        if rows2:
            return rows2, "", "openchart"
        # If Upstox returned a clean empty response, keep this as empty (not error).
        if not upstox_err and rows is not None:
            return [], "", "upstox"
        return rows2, "", "openchart"

    # Preserve clean Upstox-empty semantics even if OpenChart fallback fails/no-symbol.
    if not upstox_err and rows is not None:
        return rows, "", "upstox"

    combo = " | ".join([x for x in [upstox_err, err2] if x]).strip()
    return None, combo or "Both Upstox and OpenChart fetch failed", "openchart"


def _filter_candles_to_window(
    candles: List[Dict[str, Any]],
    start_dt: datetime,
    end_dt: datetime,
) -> List[Dict[str, Any]]:
    if not candles:
        return []
    out: List[Dict[str, Any]] = []
    for row in candles:
        ts = row.get("ts")
        if not isinstance(ts, datetime):
            continue
        if ts < start_dt or ts > end_dt:
            continue
        out.append(row)
    return out


def _fetch_chunk_with_recovery(
    provider: str,
    api_key: str,
    access_token: str,
    contract: OptionContract,
    upstox_interval: str,
    target_interval: str,
    chunk_start: datetime,
    chunk_end: datetime,
    max_retries: int,
    upstox_enabled: bool,
    empty_chunk_retry_passes: int = 2,
    empty_chunk_widen_days: int = 1,
    empty_chunk_fallback_to_openchart: bool = True,
) -> Tuple[List[Dict[str, Any]], str, str, Dict[str, Any]]:
    base_provider = _normalize_data_provider(provider)
    provider_attempts: List[str] = [base_provider]
    if bool(empty_chunk_fallback_to_openchart):
        if base_provider == "upstox":
            provider_attempts.extend(["auto", "openchart"])
        elif base_provider == "openchart":
            provider_attempts.extend(["auto"])
    provider_attempts = list(dict.fromkeys([str(p).strip().lower() for p in provider_attempts if str(p).strip()]))
    if not provider_attempts:
        provider_attempts = ["upstox"]

    retry_passes = max(1, int(empty_chunk_retry_passes))
    widen_days = max(0, int(empty_chunk_widen_days))
    widen_options = [0]
    if widen_days > 0:
        widen_options.append(widen_days)

    attempts = 0
    empty_attempts = 0
    error_attempts = 0
    last_error = ""
    last_provider = base_provider
    used_provider_fallback = False
    used_window_widen = False
    max_wait_sec = max(
        5.0,
        float(os.getenv("UPSTOX_SYNC_FETCH_MAX_WAIT_SEC", "30.0") or 30.0),
    )
    deadline = time.monotonic() + max_wait_sec

    for p_idx, provider_try in enumerate(provider_attempts):
        if time.monotonic() >= deadline:
            break
        if p_idx > 0:
            used_provider_fallback = True
        for widen in widen_options:
            if time.monotonic() >= deadline:
                break
            if widen > 0:
                used_window_widen = True
            fetch_start = chunk_start - timedelta(days=widen) if widen > 0 else chunk_start
            fetch_end = chunk_end + timedelta(days=widen) if widen > 0 else chunk_end
            for _ in range(retry_passes):
                if time.monotonic() >= deadline:
                    last_error = f"Chunk recovery max_wait>{max_wait_sec:.0f}s"
                    break
                attempts += 1
                candles, err, fetch_provider = _fetch_contract_candles(
                    provider=provider_try,
                    api_key=api_key,
                    access_token=access_token,
                    contract=contract,
                    upstox_interval=upstox_interval,
                    target_interval=target_interval,
                    chunk_start=fetch_start,
                    chunk_end=fetch_end,
                    max_retries=max_retries,
                    upstox_enabled=upstox_enabled,
                )
                last_provider = str(fetch_provider or provider_try)
                if err:
                    error_attempts += 1
                    last_error = str(err)
                    continue
                if candles is None:
                    empty_attempts += 1
                    continue
                filtered = _filter_candles_to_window(candles, start_dt=chunk_start, end_dt=chunk_end)
                if filtered:
                    diag = {
                        "attempts": int(attempts),
                        "empty_attempts": int(empty_attempts),
                        "error_attempts": int(error_attempts),
                        "used_recovery": bool((p_idx > 0) or (widen > 0) or (attempts > 1)),
                        "used_provider_fallback": bool(used_provider_fallback),
                        "used_window_widen": bool(used_window_widen),
                        "providers_tried": provider_attempts,
                    }
                    return filtered, "", str(last_provider), diag
                empty_attempts += 1
            if time.monotonic() >= deadline:
                break

    diag = {
        "attempts": int(attempts),
        "empty_attempts": int(empty_attempts),
        "error_attempts": int(error_attempts),
        "used_recovery": bool(attempts > 1),
        "used_provider_fallback": bool(used_provider_fallback),
        "used_window_widen": bool(used_window_widen),
        "providers_tried": provider_attempts,
    }
    if time.monotonic() >= deadline and not last_error:
        last_error = f"Chunk recovery max_wait>{max_wait_sec:.0f}s"
    if empty_attempts > 0:
        return [], "", str(last_provider), diag
    return [], str(last_error), str(last_provider), diag


def _aggregate_candles(candles: List[Dict[str, Any]], minutes: int) -> List[Dict[str, Any]]:
    if not candles:
        return []
    if int(minutes) <= 1:
        return list(candles)

    df = pd.DataFrame(candles)
    if df.empty:
        return []
    if "ts" not in df.columns:
        return []
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    df = df.dropna(subset=["ts"]).sort_values("ts")
    if df.empty:
        return []

    for col in ("open", "high", "low", "close", "vol", "oi", "underlying_price"):
        if col not in df.columns:
            df[col] = None
    for col in ("open", "high", "low", "close", "vol", "oi", "underlying_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.set_index("ts")
    rule = f"{int(minutes)}min"
    agg = df.resample(rule, label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "vol": "sum",
            "oi": "last",
            "underlying_price": "last",
        }
    )
    agg = agg.dropna(subset=["open", "high", "low", "close"]).reset_index()
    if agg.empty:
        return []

    out: List[Dict[str, Any]] = []
    for _, row in agg.iterrows():
        ts = row["ts"]
        if pd.isna(ts):
            continue
        out.append(
            {
                "ts": pd.Timestamp(ts).to_pydatetime(),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "vol": float(row["vol"]) if not pd.isna(row["vol"]) else 0.0,
                "oi": float(row["oi"]) if not pd.isna(row["oi"]) else 0.0,
                "underlying_price": float(row["underlying_price"]) if not pd.isna(row["underlying_price"]) else None,
            }
        )
    return out


def _canon_ts(value: datetime) -> datetime:
    return value.replace(second=0, microsecond=0)


def _align_ts_to_step(value: datetime, step: timedelta, strict: bool = True) -> Optional[datetime]:
    ts = _canon_ts(value)
    step_sec = int(step.total_seconds())
    if step_sec <= 60:
        if strict and value.second != 0:
            return None
        return ts
    if step_sec % 60 != 0:
        return ts
    step_min = max(1, step_sec // 60)
    if step_min >= (24 * 60):
        return ts.replace(hour=0, minute=0)
    rem = int(ts.minute) % int(step_min)
    if strict and (value.second != 0 or rem != 0):
        return None
    if rem != 0:
        ts = ts - timedelta(minutes=rem)
    return ts


def _iter_chunks(start_dt: datetime, end_dt: datetime, days_per_request: int, step: timedelta):
    span = max(1, int(days_per_request))
    chunk_len = timedelta(days=span)
    cur = start_dt
    while cur <= end_dt:
        chunk_end = min(cur + chunk_len, end_dt)
        yield cur, chunk_end
        cur = chunk_end + step


def _ensure_intraday_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {INTRADAY_TABLE} (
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
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_intraday_core ON {INTRADAY_TABLE} (symbol, option_type, expiry_date, ts)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_intraday_date ON {INTRADAY_TABLE} (date)"
    )


def _table_columns(conn: duckdb.DuckDBPyConnection, table_name: str) -> List[str]:
    try:
        rows = conn.execute(f"PRAGMA table_info('{table_name}')").fetchall()
    except Exception:
        return []
    out: List[str] = []
    for row in rows:
        if not row or len(row) < 2:
            continue
        name = str(row[1] or "").strip()
        if name:
            out.append(name)
    return out


def _intraday_insert_columns(conn: duckdb.DuckDBPyConnection) -> List[str]:
    preferred = [
        "ts",
        "date",
        "symbol",
        "strike",
        "option_type",
        "expiry_date",
        "open",
        "high",
        "low",
        "close",
        "vol",
        "oi",
        "underlying_price",
        "source",
    ]
    available = set(_table_columns(conn, INTRADAY_TABLE))
    cols = [c for c in preferred if c in available]
    # Safety: never write if PK columns are absent.
    required_pk = {"ts", "symbol", "strike", "option_type", "expiry_date"}
    if not required_pk.issubset(set(cols)):
        return []
    return cols


def _ensure_sync_stage_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {SYNC_STAGE_TABLE} AS
        SELECT * FROM {INTRADAY_TABLE} WHERE 1=0
        """
    )
    stage_cols = {c.lower() for c in _table_columns(conn, SYNC_STAGE_TABLE)}
    intraday_schema = conn.execute(f"PRAGMA table_info('{INTRADAY_TABLE}')").fetchall()
    for row in intraday_schema:
        if not row or len(row) < 3:
            continue
        col_name = str(row[1] or "").strip()
        col_type = str(row[2] or "").strip() or "VARCHAR"
        if not col_name:
            continue
        if col_name.lower() in stage_cols:
            continue
        conn.execute(f"ALTER TABLE {SYNC_STAGE_TABLE} ADD COLUMN {col_name} {col_type}")
        stage_cols.add(col_name.lower())
    if "batch_id" not in stage_cols:
        conn.execute(f"ALTER TABLE {SYNC_STAGE_TABLE} ADD COLUMN batch_id VARCHAR")
    if "created_at" not in stage_cols:
        conn.execute(f"ALTER TABLE {SYNC_STAGE_TABLE} ADD COLUMN created_at TIMESTAMP")


def _cleanup_sync_stage(
    conn: duckdb.DuckDBPyConnection,
    max_age_hours: int = 8,
) -> int:
    hours = max(1, int(max_age_hours))
    cutoff = datetime.now() - timedelta(hours=hours)
    before = int(conn.execute(f"SELECT COUNT(*) FROM {SYNC_STAGE_TABLE}").fetchone()[0] or 0)
    if before <= 0:
        return 0
    conn.execute(
        f"""
        DELETE FROM {SYNC_STAGE_TABLE}
        WHERE created_at IS NULL OR created_at < ?
        """,
        [cutoff],
    )
    after = int(conn.execute(f"SELECT COUNT(*) FROM {SYNC_STAGE_TABLE}").fetchone()[0] or 0)
    return int(max(0, before - after))


def _compact_intraday_recent_duplicates(
    conn: duckdb.DuckDBPyConnection,
    lookback_days: int = 21,
) -> Dict[str, int]:
    if _env_flag("UPSTOX_DISABLE_INTRADAY_COMPACTION", default=False) or _duckdb_upsert_mode() == "insert_only":
        days = max(1, int(lookback_days))
        return {
            "lookback_days": int(days),
            "duplicate_groups": 0,
            "rows_before_window": 0,
            "rows_after_window": 0,
            "rows_removed": 0,
            "status": "skipped_safe_mode",
        }
    days = max(1, int(lookback_days))
    cutoff = datetime.now().date() - timedelta(days=days)
    cols = _intraday_insert_columns(conn)
    if not cols:
        return {
            "lookback_days": int(days),
            "duplicate_groups": 0,
            "rows_before_window": 0,
            "rows_after_window": 0,
            "rows_removed": 0,
            "status": "skipped_missing_columns",
        }

    pk_cols = [c for c in ["ts", "symbol", "strike", "option_type", "expiry_date"] if c in cols]
    col_sql = ", ".join(cols)
    pk_sql = ", ".join(pk_cols)
    dup_groups = int(
        conn.execute(
            f"""
            SELECT COUNT(*) FROM (
                SELECT {pk_sql}, COUNT(*) AS c
                FROM {INTRADAY_TABLE}
                WHERE date >= ?
                GROUP BY {pk_sql}
                HAVING COUNT(*) > 1
            ) t
            """,
            [cutoff],
        ).fetchone()[0]
        or 0
    )
    rows_before = int(
        conn.execute(
            f"SELECT COUNT(*) FROM {INTRADAY_TABLE} WHERE date >= ?",
            [cutoff],
        ).fetchone()[0]
        or 0
    )
    if dup_groups <= 0 or rows_before <= 0:
        return {
            "lookback_days": int(days),
            "duplicate_groups": int(dup_groups),
            "rows_before_window": int(rows_before),
            "rows_after_window": int(rows_before),
            "rows_removed": 0,
            "status": "no_duplicates",
        }

    conn.execute(
        f"""
        CREATE TEMP TABLE _intraday_compact_recent_tmp AS
        SELECT {col_sql}
        FROM (
            SELECT
                {col_sql},
                ROW_NUMBER() OVER (
                    PARTITION BY {pk_sql}
                    ORDER BY ts DESC
                ) AS rn
            FROM {INTRADAY_TABLE}
            WHERE date >= ?
        ) x
        WHERE rn = 1
        """,
        [cutoff],
    )
    try:
        rows_compact = int(conn.execute("SELECT COUNT(*) FROM _intraday_compact_recent_tmp").fetchone()[0] or 0)
        conn.execute(
            f"DELETE FROM {INTRADAY_TABLE} WHERE date >= ?",
            [cutoff],
        )
        conn.execute(
            f"""
            INSERT INTO {INTRADAY_TABLE} ({col_sql})
            SELECT {col_sql}
            FROM _intraday_compact_recent_tmp
            """
        )
    finally:
        conn.execute("DROP TABLE _intraday_compact_recent_tmp")

    rows_after = int(
        conn.execute(
            f"SELECT COUNT(*) FROM {INTRADAY_TABLE} WHERE date >= ?",
            [cutoff],
        ).fetchone()[0]
        or 0
    )
    return {
        "lookback_days": int(days),
        "duplicate_groups": int(dup_groups),
        "rows_before_window": int(rows_before),
        "rows_after_window": int(rows_after),
        "rows_removed": int(max(0, rows_before - rows_after)),
        "status": "compacted",
    }


def _ensure_options_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {DB_TABLE_NAME} (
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
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_contract ON {DB_TABLE_NAME} (symbol, strike, option_type, expiry_date)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_expiry ON {DB_TABLE_NAME} (symbol, expiry_date)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_date ON {DB_TABLE_NAME} (date)"
    )


def _ensure_state_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {SYNC_STATE_TABLE} (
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
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_upstox_sync_symbol ON {SYNC_STATE_TABLE} (symbol, status, last_sync_at)"
    )


def _contracts_from_sync_state(
    conn: duckdb.DuckDBPyConnection,
    priority_symbols: List[str],
    backfill_days: int,
    max_future_expiry_days: int,
) -> List[OptionContract]:
    symbols = _dedup_symbols(priority_symbols)
    if not symbols:
        return []
    min_expiry = datetime.now().date() - timedelta(days=max(5, int(backfill_days)))
    max_expiry = datetime.now().date() + timedelta(days=max(15, int(max_future_expiry_days)))
    placeholders = ",".join(["?"] * len(symbols))
    try:
        rows = conn.execute(
            f"""
            SELECT
                instrument_key,
                symbol,
                strike,
                option_type,
                expiry_date,
                trading_symbol
            FROM {SYNC_STATE_TABLE}
            WHERE instrument_key IS NOT NULL
              AND TRIM(instrument_key) <> ''
              AND UPPER(symbol) IN ({placeholders})
              AND option_type IN ('CE','PE')
              AND expiry_date BETWEEN ? AND ?
            ORDER BY symbol, expiry_date, strike, option_type
            """,
            symbols + [min_expiry, max_expiry],
        ).fetchall()
    except Exception:
        return []

    out: Dict[str, OptionContract] = {}
    for ikey, sym, strike, opt_type, expiry_date, tsym in rows:
        key = str(ikey or "").strip()
        if not key:
            continue
        symbol = str(sym or "").strip().upper()
        if not symbol:
            continue
        side = str(opt_type or "").strip().upper()
        if side not in {"CE", "PE"}:
            continue
        exp = _parse_expiry(expiry_date)
        if exp is None:
            continue
        try:
            strike_f = float(strike)
        except Exception:
            continue
        if strike_f <= 0:
            continue
        out[key] = OptionContract(
            instrument_key=key,
            symbol=symbol,
            strike=strike_f,
            option_type=side,
            expiry_date=exp,
            trading_symbol=str(tsym or "").strip(),
        )
    return sorted(out.values(), key=lambda c: (c.symbol, c.expiry_date, c.strike, c.option_type))


def _select_due_contracts(
    conn: duckdb.DuckDBPyConnection,
    contracts: List[OptionContract],
    max_contracts_per_run: int,
    spot_map: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    if not contracts:
        return pd.DataFrame()

    spot_map = spot_map or {}
    all_df = pd.DataFrame(
        [
            {
                "instrument_key": c.instrument_key,
                "symbol": c.symbol,
                "strike": c.strike,
                "option_type": c.option_type,
                "expiry_date": c.expiry_date,
                "trading_symbol": c.trading_symbol,
                "spot": float(spot_map.get(c.symbol, 0.0) or 0.0),
            }
            for c in contracts
        ]
    )
    all_df["strike_distance"] = all_df.apply(
        lambda r: abs(float(r["strike"]) - float(r["spot"])) if float(r.get("spot", 0.0) or 0.0) > 0 else 1e12,
        axis=1,
    )
    symbol_count = max(1, int(all_df["symbol"].nunique()))
    per_symbol_cap = max(
        2,
        min(
            24,
            int(np.ceil(float(max(1, int(max_contracts_per_run))) / float(symbol_count))) + 1,
        ),
    )
    conn.register("_all_contracts_df", all_df)
    try:
        due = conn.execute(
            f"""
            WITH joined AS (
                SELECT
                    c.instrument_key,
                    c.symbol,
                    c.strike,
                    c.option_type,
                    c.expiry_date,
                    c.trading_symbol,
                    c.spot,
                    c.strike_distance,
                    s.last_candle_ts,
                    s.last_sync_at,
                    COALESCE(s.error_count, 0) AS error_count
                FROM _all_contracts_df c
                LEFT JOIN {SYNC_STATE_TABLE} s USING (instrument_key)
            ),
            ranked AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY symbol, option_type
                        ORDER BY
                            COALESCE(last_sync_at, TIMESTAMP '1970-01-01') ASC,
                            error_count ASC,
                            strike_distance ASC,
                            expiry_date ASC,
                            strike ASC,
                            option_type ASC
                    ) AS side_rank
                FROM joined
            ),
            symbol_limited AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY symbol
                        ORDER BY
                            side_rank ASC,
                            COALESCE(last_sync_at, TIMESTAMP '1970-01-01') ASC,
                            error_count ASC,
                            strike_distance ASC,
                            expiry_date ASC,
                            option_type ASC,
                            strike ASC
                    ) AS symbol_rank
                FROM ranked
            )
            SELECT
                instrument_key,
                symbol,
                strike,
                option_type,
                expiry_date,
                trading_symbol,
                spot,
                strike_distance,
                last_candle_ts,
                last_sync_at,
                error_count
            FROM symbol_limited
            WHERE symbol_rank <= ?
            ORDER BY
                side_rank ASC,
                COALESCE(last_sync_at, TIMESTAMP '1970-01-01') ASC,
                error_count ASC,
                strike_distance ASC,
                expiry_date ASC,
                symbol ASC,
                option_type ASC,
                strike ASC
            LIMIT ?
            """,
            [int(per_symbol_cap), max(1, int(max_contracts_per_run))],
        ).fetchdf()
        return due
    finally:
        conn.unregister("_all_contracts_df")


def _configured_strike_step(symbol: str) -> float:
    try:
        return float((STRIKE_CONFIG or {}).get(str(symbol or "").upper(), {}).get("step", 0.0) or 0.0)
    except Exception:
        return 0.0


def _infer_strike_step_from_rows(rows: List[OptionContract], fallback: float = 0.0) -> float:
    vals = sorted({float(r.strike) for r in rows if float(r.strike) > 0})
    if len(vals) < 2:
        return float(fallback or 0.0)
    diffs = [vals[i] - vals[i - 1] for i in range(1, len(vals)) if (vals[i] - vals[i - 1]) > 0]
    if not diffs:
        return float(fallback or 0.0)
    try:
        med = float(np.median(np.array(diffs, dtype=np.float64)))
    except Exception:
        med = float(diffs[0])
    if med <= 0:
        return float(fallback or 0.0)
    return med


def _select_symmetric_strike_pairs(
    rows: List[OptionContract],
    *,
    spot: float,
    strike_cap: int,
    strike_step: float,
) -> Tuple[List[OptionContract], Dict[str, Any]]:
    """
    Enforce CE/PE symmetry:
    - Same strike list for CE + PE
    - ATM-centered strike ordering
    - Drops orphan strikes where only one side exists
    """
    ce_by_strike: Dict[float, OptionContract] = {}
    pe_by_strike: Dict[float, OptionContract] = {}
    for r in rows:
        k = float(r.strike)
        if r.option_type == "CE":
            ce_by_strike[k] = r
        elif r.option_type == "PE":
            pe_by_strike[k] = r
    paired = sorted(set(ce_by_strike.keys()) & set(pe_by_strike.keys()))
    if not paired:
        return [], {
            "paired_strikes": 0,
            "selected_strikes": 0,
            "atm_strike": None,
            "orphan_ce": int(len(set(ce_by_strike.keys()) - set(pe_by_strike.keys()))),
            "orphan_pe": int(len(set(pe_by_strike.keys()) - set(ce_by_strike.keys()))),
        }

    step = float(strike_step or 0.0)
    if step <= 0:
        step = _infer_strike_step_from_rows(rows, fallback=0.0)
    if step <= 0:
        # Fallback to median distance in paired universe itself.
        p_diffs = [paired[i] - paired[i - 1] for i in range(1, len(paired)) if (paired[i] - paired[i - 1]) > 0]
        step = float(np.median(np.array(p_diffs, dtype=np.float64))) if p_diffs else 1.0
    step = max(0.01, float(step))

    if spot > 0:
        atm = round(float(spot) / step) * step
    else:
        atm = paired[len(paired) // 2]

    ordered = sorted(paired, key=lambda x: (abs(float(x) - float(atm)), float(x)))
    keep_n = max(1, int(strike_cap))
    selected_strikes = sorted(ordered[:keep_n])

    out: List[OptionContract] = []
    for k in selected_strikes:
        out.append(ce_by_strike[k])
        out.append(pe_by_strike[k])
    return out, {
        "paired_strikes": int(len(paired)),
        "selected_strikes": int(len(selected_strikes)),
        "atm_strike": float(atm),
        "orphan_ce": int(len(set(ce_by_strike.keys()) - set(pe_by_strike.keys()))),
        "orphan_pe": int(len(set(pe_by_strike.keys()) - set(ce_by_strike.keys()))),
    }


def _filter_contracts_for_live_freshness(
    contracts: List[OptionContract],
    *,
    spot_map: Optional[Dict[str, float]] = None,
    only_nearest_expiries: bool = True,
    max_expiries_per_symbol: int = 2,
    max_strikes_per_side: int = 6,
    adaptive_strike_cap_enabled: bool = bool(
        UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_enabled", True)
    ),
    adaptive_strike_cap_move_pct: float = float(
        UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_move_pct", 1.0)
    ),
    adaptive_strike_cap_move_window_sec: float = float(
        UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_move_window_sec", 900.0)
    ),
    adaptive_strike_cap_hold_sec: float = float(
        UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_hold_sec", 900.0)
    ),
    adaptive_strike_cap_index_high: int = int(
        UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_index_high", 9)
    ),
    adaptive_strike_cap_stock_high: int = int(
        UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_stock_high", 8)
    ),
) -> List[OptionContract]:
    if not contracts:
        return []
    spot_map = spot_map or {}
    max_exp = max(1, int(max_expiries_per_symbol))
    max_strikes = max(1, int(max_strikes_per_side))
    index_set = {str(s).upper().strip() for s in (INDEX_SYMBOLS or []) if str(s).strip()}
    adaptive_enabled = bool(adaptive_strike_cap_enabled)
    move_trigger_pct = max(0.1, float(adaptive_strike_cap_move_pct or 1.0))
    move_window_sec = max(30.0, float(adaptive_strike_cap_move_window_sec or 900.0))
    hold_sec = max(60.0, float(adaptive_strike_cap_hold_sec or 900.0))
    index_high = max(1, int(adaptive_strike_cap_index_high or 9))
    stock_high = max(1, int(adaptive_strike_cap_stock_high or 8))

    def _adaptive_strike_cap_for_symbol(
        *,
        symbol: str,
        spot: float,
        base_cap: int,
        is_index_symbol: bool,
    ) -> int:
        base_cap_i = max(1, int(base_cap))
        if not adaptive_enabled or spot <= 0:
            return base_cap_i

        now_ts = float(time.time())
        key = str(symbol or "").strip().upper()
        prev = _ADAPTIVE_STRIKE_CAP_STATE.get(key, {})
        prev_spot = float(prev.get("spot", 0.0) or 0.0)
        prev_ts = float(prev.get("ts", 0.0) or 0.0)
        active_until_ts = float(prev.get("active_until_ts", 0.0) or 0.0)

        # Keep adaptive expansion bounded (+3 max) to avoid sudden API pressure spikes.
        requested_high = index_high if is_index_symbol else stock_high
        requested_high = max(base_cap_i, int(requested_high))
        high_cap_i = min(requested_high, base_cap_i + 3)

        if prev_spot > 0 and prev_ts > 0:
            age_sec = max(0.0, now_ts - prev_ts)
            if age_sec <= move_window_sec:
                move_pct = (abs(float(spot) - float(prev_spot)) / (abs(float(prev_spot)) + 1e-9)) * 100.0
                if move_pct >= move_trigger_pct:
                    active_until_ts = max(active_until_ts, now_ts + hold_sec)

        resolved_cap = high_cap_i if now_ts < active_until_ts else base_cap_i
        _ADAPTIVE_STRIKE_CAP_STATE[key] = {
            "spot": float(spot),
            "ts": now_ts,
            "active_until_ts": float(active_until_ts),
            "cap": float(resolved_cap),
        }
        return max(1, int(resolved_cap))

    def _preferred_expiries(sym: str, expiries: List[date], today_ref: date) -> List[date]:
        all_exp = sorted([e for e in expiries if isinstance(e, date)])
        if not all_exp:
            return []
        future_exp = [e for e in all_exp if e >= today_ref]
        if not future_exp:
            future_exp = all_exp

        if sym in index_set:
            near_cutoff = today_ref + timedelta(days=14)
            weekly_like = [e for e in future_exp if e <= near_cutoff]
            chosen = weekly_like if weekly_like else future_exp
            return chosen[:1]

        # Stocks: prefer nearest monthly-like expiries (latest available date inside each month).
        by_month_last: Dict[Tuple[int, int], date] = {}
        for exp in future_exp:
            key = (int(exp.year), int(exp.month))
            cur = by_month_last.get(key)
            if cur is None or exp > cur:
                by_month_last[key] = exp
        monthly_like = sorted(by_month_last.values())
        chosen = monthly_like if monthly_like else future_exp
        return chosen[:max(1, int(max_exp))]

    by_symbol: Dict[str, List[OptionContract]] = {}
    for c in contracts:
        by_symbol.setdefault(str(c.symbol or "").upper(), []).append(c)

    out: List[OptionContract] = []
    today = datetime.now().date()
    for sym, rows in by_symbol.items():
        if not rows:
            continue
        work = list(rows)
        if bool(only_nearest_expiries):
            keep_exp = set(_preferred_expiries(sym, [r.expiry_date for r in work], today))
            work = [r for r in work if r.expiry_date in keep_exp]
        if not work:
            continue

        spot = float(spot_map.get(sym, 0.0) or 0.0)
        is_index_symbol = sym in index_set
        # Base contract breadth: keep default tight (6) and adaptive expansion handles fast moves.
        if is_index_symbol:
            base_strike_cap = min(max_strikes, 7)   # index baseline ~ATM +/-3
        else:
            base_strike_cap = min(max_strikes, 9)   # stock baseline up to +/-4
        adaptive_symbol_cap = _adaptive_strike_cap_for_symbol(
            symbol=sym,
            spot=spot,
            base_cap=max(1, int(base_strike_cap)),
            is_index_symbol=bool(is_index_symbol),
        )
        by_expiry: Dict[date, List[OptionContract]] = {}
        for r in work:
            by_expiry.setdefault(r.expiry_date, []).append(r)

        for expiry, cres in sorted(by_expiry.items(), key=lambda kv: kv[0]):
            if not cres:
                continue
            cfg_step = _configured_strike_step(sym)
            inferred_step = _infer_strike_step_from_rows(cres, fallback=cfg_step)
            strike_step = inferred_step if inferred_step > 0 else max(1.0, cfg_step)
            strike_cap = max(1, int(adaptive_symbol_cap))

            chosen, diag = _select_symmetric_strike_pairs(
                cres,
                spot=spot,
                strike_cap=max(1, int(strike_cap)),
                strike_step=float(strike_step),
            )
            if not chosen:
                # Keep visibility when one side is persistently missing.
                print(
                    f"[sync][pairing] {sym} {expiry} no CE/PE paired strikes "
                    f"(orphan_ce={diag.get('orphan_ce', 0)}, orphan_pe={diag.get('orphan_pe', 0)})"
                )
                continue
            out.extend(chosen)

    dedup: Dict[str, OptionContract] = {}
    for c in out:
        dedup[str(c.instrument_key)] = c
    return sorted(
        dedup.values(),
        key=lambda c: (c.symbol, c.expiry_date, c.option_type, c.strike),
    )


def _latest_contract_ts(
    conn: duckdb.DuckDBPyConnection,
    due_df: pd.DataFrame,
) -> Dict[str, Optional[datetime]]:
    if due_df is None or due_df.empty:
        return {}
    conn.register("_due_df", due_df[["instrument_key", "symbol", "strike", "option_type", "expiry_date"]].copy())
    try:
        q = conn.execute(
            f"""
            SELECT
                d.instrument_key,
                MAX(t.ts) AS last_ts
            FROM _due_df d
            LEFT JOIN {INTRADAY_TABLE} t
              ON t.symbol = d.symbol
             AND t.option_type = d.option_type
             AND t.expiry_date = d.expiry_date
             AND ABS(t.strike - d.strike) < 0.001
            GROUP BY d.instrument_key
            """
        ).fetchall()
    finally:
        conn.unregister("_due_df")
    out: Dict[str, Optional[datetime]] = {}
    for key, ts in q:
        out[str(key)] = pd.Timestamp(ts).to_pydatetime() if ts is not None else None
    return out


def _pending_sync_snapshot(
    conn: duckdb.DuckDBPyConnection,
    contracts: List[OptionContract],
    now_ts: datetime,
    backfill_days: int,
) -> Dict[str, Any]:
    days_target = max(1, int(backfill_days))
    if not contracts:
        return {
            "contracts_discovered": 0,
            "active_contracts": 0,
            "untracked_contracts": 0,
            "pending_contracts": 0,
            "pending_contract_pct": 0.0,
            "pending_symbols": 0,
            "up_to_date_contracts": 0,
            "max_pending_days": 0,
            "avg_pending_days": 0.0,
            "pending_p95_days": 0,
            "pending_error_contracts": 0,
            "critical_missing_contracts": 0,
            "days_target": int(days_target),
            "days_completed_est": None,
            "days_remaining_est": None,
            "days_completed_avg": None,
            "days_remaining_avg": None,
            "days_progress_pct": None,
            "sync_completion_status": "COMPLETE",
            "sync_completion_pct": 100.0,
            "sync_pending_message": "No contracts discovered.",
        }

    all_df = pd.DataFrame(
        [
            {
                "instrument_key": c.instrument_key,
                "symbol": c.symbol,
                "strike": c.strike,
                "option_type": c.option_type,
                "expiry_date": c.expiry_date,
            }
            for c in contracts
        ]
    )
    if all_df.empty:
        return {
            "contracts_discovered": 0,
            "active_contracts": 0,
            "untracked_contracts": 0,
            "pending_contracts": 0,
            "pending_contract_pct": 0.0,
            "pending_symbols": 0,
            "up_to_date_contracts": 0,
            "max_pending_days": 0,
            "avg_pending_days": 0.0,
            "pending_p95_days": 0,
            "pending_error_contracts": 0,
            "critical_missing_contracts": 0,
            "days_target": int(days_target),
            "days_completed_est": None,
            "days_remaining_est": None,
            "days_completed_avg": None,
            "days_remaining_avg": None,
            "days_progress_pct": None,
            "sync_completion_status": "COMPLETE",
            "sync_completion_pct": 100.0,
            "sync_pending_message": "No contracts discovered.",
        }

    active_cutoff = now_ts.date() - timedelta(days=1)
    fill_pending_days = max(1, int(backfill_days))
    pending_day_threshold: int
    raw_threshold = os.getenv("UPSTOX_PENDING_DAY_THRESHOLD")
    if raw_threshold is not None and str(raw_threshold).strip():
        try:
            pending_day_threshold = max(1, int(str(raw_threshold).strip()))
        except Exception:
            pending_day_threshold = 1
    else:
        # Weekend-aware default: Saturday/Sunday should not be treated as hard lag.
        wd = int(now_ts.weekday())  # Monday=0 ... Sunday=6
        if wd == 5:
            pending_day_threshold = 2
        elif wd == 6:
            pending_day_threshold = 3
        else:
            pending_day_threshold = 1
    conn.register("_all_contracts_pending_df", all_df)
    try:
        row = conn.execute(
            f"""
            WITH joined AS (
                SELECT
                    c.instrument_key,
                    c.symbol,
                    c.strike,
                    c.option_type,
                    c.expiry_date,
                    s.last_candle_ts,
                    s.last_sync_at,
                    s.status
                FROM _all_contracts_pending_df c
                LEFT JOIN {SYNC_STATE_TABLE} s USING (instrument_key)
            ),
            scored AS (
                SELECT
                    *,
                    CASE WHEN expiry_date >= ? THEN 1 ELSE 0 END AS is_active,
                    CASE
                        WHEN expiry_date < ? THEN 0
                        WHEN COALESCE(status, '') IN ('synced', 'up_to_date', 'empty_chunk', 'no_data')
                             AND last_sync_at IS NOT NULL
                             AND datediff('day', CAST(last_sync_at AS DATE), CAST(? AS DATE)) <= ? THEN 0
                        WHEN last_candle_ts IS NULL THEN ?
                        ELSE GREATEST(
                            0,
                            datediff('day', CAST(last_candle_ts AS DATE), CAST(? AS DATE))
                        )
                    END AS pending_days
                FROM joined
            )
            SELECT
                COUNT(*) AS contracts_discovered,
                COUNT(*) FILTER (WHERE is_active = 1) AS active_contracts,
                COUNT(*) FILTER (WHERE is_active = 1 AND last_candle_ts IS NULL) AS untracked_contracts,
                COUNT(*) FILTER (WHERE is_active = 1 AND pending_days > ?) AS pending_contracts,
                COUNT(*) FILTER (WHERE is_active = 1 AND pending_days <= ?) AS up_to_date_contracts,
                COUNT(DISTINCT symbol) FILTER (WHERE is_active = 1 AND pending_days > ?) AS pending_symbols,
                COALESCE(MAX(pending_days) FILTER (WHERE is_active = 1), 0) AS max_pending_days,
                COALESCE(AVG(pending_days) FILTER (WHERE is_active = 1), 0.0) AS avg_pending_days
            FROM scored
            """,
            [
                active_cutoff,
                active_cutoff,
                now_ts.date(),
                pending_day_threshold,
                fill_pending_days,
                now_ts.date(),
                pending_day_threshold,
                pending_day_threshold,
                pending_day_threshold,
            ],
        ).fetchone()
        pending_rows = conn.execute(
            f"""
            WITH joined AS (
                SELECT
                    c.instrument_key,
                    c.symbol,
                    c.strike,
                    c.option_type,
                    c.expiry_date,
                    s.last_candle_ts,
                    s.last_sync_at,
                    s.status
                FROM _all_contracts_pending_df c
                LEFT JOIN {SYNC_STATE_TABLE} s USING (instrument_key)
            ),
            scored AS (
                SELECT
                    *,
                    CASE WHEN expiry_date >= ? THEN 1 ELSE 0 END AS is_active,
                    CASE
                        WHEN expiry_date < ? THEN 0
                        WHEN COALESCE(status, '') IN ('synced', 'up_to_date', 'empty_chunk', 'no_data')
                             AND last_sync_at IS NOT NULL
                             AND datediff('day', CAST(last_sync_at AS DATE), CAST(? AS DATE)) <= ? THEN 0
                        WHEN last_candle_ts IS NULL THEN ?
                        ELSE GREATEST(
                            0,
                            datediff('day', CAST(last_candle_ts AS DATE), CAST(? AS DATE))
                        )
                    END AS pending_days
                FROM joined
            )
            SELECT
                instrument_key,
                symbol,
                strike,
                option_type,
                expiry_date,
                last_candle_ts,
                pending_days,
                status,
                last_sync_at
            FROM scored
            WHERE is_active = 1 AND pending_days > ?
            ORDER BY symbol ASC, expiry_date ASC, strike ASC, option_type ASC
            """,
            [
                active_cutoff,
                active_cutoff,
                now_ts.date(),
                pending_day_threshold,
                fill_pending_days,
                now_ts.date(),
                pending_day_threshold,
            ],
        ).fetchall()
    finally:
        conn.unregister("_all_contracts_pending_df")

    pending_contracts_list = [
        {
            "instrument_key": str(r[0] or ""),
            "symbol": str(r[1] or ""),
            "strike": float(r[2] or 0.0),
            "option_type": str(r[3] or ""),
            "expiry_date": str(r[4]) if r[4] else "",
            "last_candle_ts": str(r[5]) if r[5] else None,
            "pending_days": int(r[6] or 0),
            "status": str(r[7] or ""),
            "last_sync_at": str(r[8]) if len(r) > 8 and r[8] else None,
        }
        for r in (pending_rows or [])
    ]
    pending_day_values = sorted(int(r["pending_days"] or 0) for r in pending_contracts_list)
    pending_p95_days = 0
    if pending_day_values:
        p95_idx = max(0, int(np.ceil(len(pending_day_values) * 0.95)) - 1)
        pending_p95_days = int(pending_day_values[min(p95_idx, len(pending_day_values) - 1)])
    pending_error_contracts = sum(
        1 for r in pending_contracts_list if str(r.get("status", "") or "").strip().lower() == "error"
    )
    critical_missing_contracts = sum(
        1
        for r in pending_contracts_list
        if not r.get("last_candle_ts") and int(r.get("pending_days", 0) or 0) >= fill_pending_days
    )

    contracts_discovered = int(row[0] or 0)
    active_contracts = int(row[1] or 0)
    untracked_contracts = int(row[2] or 0)
    pending_contracts = int(row[3] or 0)
    up_to_date_contracts = int(row[4] or 0)
    pending_symbols = int(row[5] or 0)
    max_pending_days = int(row[6] or 0)
    avg_pending_days = float(row[7] or 0.0)
    pending_contract_pct = (
        float((pending_contracts / active_contracts) * 100.0) if active_contracts > 0 else 0.0
    )
    completion_pct = (
        float((up_to_date_contracts / active_contracts) * 100.0)
        if active_contracts > 0
        else 100.0
    )
    days_remaining_est = int(max(0, min(days_target, max_pending_days)))
    days_completed_est = int(max(0, days_target - days_remaining_est))
    days_remaining_avg = float(max(0.0, min(float(days_target), avg_pending_days)))
    days_completed_avg = float(max(0.0, float(days_target) - days_remaining_avg))
    days_progress_pct = (
        float((days_completed_avg / float(days_target)) * 100.0)
        if days_target > 0
        else 100.0
    )
    status = "COMPLETE" if pending_contracts <= 0 else "PENDING"
    if status == "COMPLETE":
        msg = (
            "Upstox intraday sync complete. "
            f"Contract-state 15m days done(avg) ~{days_completed_avg:.1f}/{days_target}, "
            f"pending(avg) ~{days_remaining_avg:.1f}."
        )
    else:
        msg = (
            f"Pending contracts={pending_contracts}/{active_contracts} ({pending_contract_pct:.2f}%) "
            f"across {pending_symbols} symbols "
            f"(max lag {max_pending_days} day(s), p95 pending {pending_p95_days} day(s), "
            f"critical full-gap {critical_missing_contracts}, pending threshold >{pending_day_threshold} day). "
            f"Contract-state 15m days done(avg) ~{days_completed_avg:.1f}/{days_target}, "
            f"pending(avg) ~{days_remaining_avg:.1f}."
        )

    return {
        "contracts_discovered": contracts_discovered,
        "active_contracts": active_contracts,
        "untracked_contracts": untracked_contracts,
        "pending_contracts": pending_contracts,
        "pending_contract_pct": round(pending_contract_pct, 2),
        "pending_contracts_list": pending_contracts_list,
        "pending_symbols": pending_symbols,
        "up_to_date_contracts": up_to_date_contracts,
        "max_pending_days": max_pending_days,
        "avg_pending_days": round(avg_pending_days, 3),
        "pending_p95_days": int(pending_p95_days),
        "pending_error_contracts": int(pending_error_contracts),
        "critical_missing_contracts": int(critical_missing_contracts),
        "days_target": int(days_target),
        "days_completed_est": int(days_completed_est),
        "days_remaining_est": int(days_remaining_est),
        "days_completed_avg": round(days_completed_avg, 3),
        "days_remaining_avg": round(days_remaining_avg, 3),
        "days_progress_pct": round(days_progress_pct, 2),
        "pending_day_threshold": int(pending_day_threshold),
        "sync_completion_status": status,
        "sync_completion_pct": round(completion_pct, 2),
        "sync_pending_message": msg,
    }


def _intraday_table_depth_snapshot(
    conn: duckdb.DuckDBPyConnection,
    *,
    priority_symbols: List[str],
    backfill_days: int,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "db_priority_rows_total": 0,
        "db_symbols_with_data": 0,
        "db_symbols_missing_data": int(len(priority_symbols)),
        "db_symbols_full_span": 0,
        "db_priority_min_ts": None,
        "db_priority_max_ts": None,
        "db_span_days_done_avg": 0.0,
        "db_span_days_pending_avg": float(max(1, int(backfill_days))),
        "db_span_days_min": 0,
        "db_span_days_max": 0,
        "db_span_days_progress_pct": 0.0,
        "db_trading_days_avg": 0.0,
    }
    if not priority_symbols:
        return out

    placeholders = ",".join(["?"] * len(priority_symbols))
    summary = conn.execute(
        f"""
        SELECT
            COUNT(*) AS rows_total,
            COUNT(DISTINCT symbol) AS symbols_with_data,
            MIN(ts) AS min_ts,
            MAX(ts) AS max_ts
        FROM {INTRADAY_TABLE}
        WHERE symbol IN ({placeholders})
        """,
        priority_symbols,
    ).fetchone()
    per_symbol_rows = conn.execute(
        f"""
        SELECT
            symbol,
            COUNT(*) AS rows_total,
            COUNT(DISTINCT CAST(ts AS DATE)) AS trading_days,
            MIN(CAST(ts AS DATE)) AS min_date,
            MAX(CAST(ts AS DATE)) AS max_date
        FROM {INTRADAY_TABLE}
        WHERE symbol IN ({placeholders})
        GROUP BY symbol
        """,
        priority_symbols,
    ).fetchall()

    rows_total = int(summary[0] or 0) if summary else 0
    symbols_with_data = int(summary[1] or 0) if summary else 0
    min_ts = str(summary[2]) if summary and summary[2] else None
    max_ts = str(summary[3]) if summary and summary[3] else None

    per_symbol_map: Dict[str, Tuple[int, Optional[date], Optional[date]]] = {}
    for sym, _rows_total, trading_days, min_date, max_date in (per_symbol_rows or []):
        per_symbol_map[str(sym)] = (
            int(trading_days or 0),
            min_date if isinstance(min_date, date) else None,
            max_date if isinstance(max_date, date) else None,
        )

    days_target = max(1, int(backfill_days))
    span_days_values: List[int] = []
    trading_day_values: List[int] = []
    symbols_full_span = 0
    for sym in priority_symbols:
        trading_days, min_date, max_date = per_symbol_map.get(str(sym), (0, None, None))
        if min_date is not None and max_date is not None and max_date >= min_date:
            span_days = max(0, min(days_target, (max_date - min_date).days + 1))
        else:
            span_days = 0
        if span_days >= days_target:
            symbols_full_span += 1
        span_days_values.append(int(span_days))
        trading_day_values.append(int(trading_days))

    avg_span_days = float(sum(span_days_values) / len(span_days_values)) if span_days_values else 0.0
    avg_trading_days = float(sum(trading_day_values) / len(trading_day_values)) if trading_day_values else 0.0
    avg_pending_days = float(max(0.0, float(days_target) - avg_span_days))
    progress_pct = float((avg_span_days / float(days_target)) * 100.0) if days_target > 0 else 100.0

    out.update(
        {
            "db_priority_rows_total": rows_total,
            "db_symbols_with_data": symbols_with_data,
            "db_symbols_missing_data": max(0, int(len(priority_symbols)) - symbols_with_data),
            "db_symbols_full_span": int(symbols_full_span),
            "db_priority_min_ts": min_ts,
            "db_priority_max_ts": max_ts,
            "db_span_days_done_avg": round(avg_span_days, 3),
            "db_span_days_pending_avg": round(avg_pending_days, 3),
            "db_span_days_min": int(min(span_days_values) if span_days_values else 0),
            "db_span_days_max": int(max(span_days_values) if span_days_values else 0),
            "db_span_days_progress_pct": round(progress_pct, 2),
            "db_trading_days_avg": round(avg_trading_days, 3),
        }
    )
    return out


def get_upstox_intraday_sync_progress(
    backfill_days: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("backfill_days", 180)),
    *,
    symbols: Optional[List[str]] = None,
    max_future_expiry_days: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_future_expiry_days", 120)),
    config_path: Path = GATEWAY_CFG_PATH,
) -> Dict[str, Any]:
    """
    Lock-safe read snapshot for 15m sync progress without starting a sync run.
    """
    cfg = _load_gateway_config(config_path)
    priority_symbols = _resolve_priority_symbols(cfg, explicit_symbols=symbols)
    now = datetime.now().replace(second=0, microsecond=0)
    out: Dict[str, Any] = {
        "ok": True,
        "priority_symbols": priority_symbols,
        "backfill_days": int(max(1, int(backfill_days))),
        "rows_total_intraday": 0,
        "intraday_symbols": 0,
        "intraday_min_ts": None,
        "intraday_max_ts": None,
        "state_last_sync_at": None,
        "contracts_discovered": 0,
        "active_contracts": 0,
        "untracked_contracts": 0,
        "pending_contracts": 0,
        "pending_contract_pct": 0.0,
        "pending_contracts_list": [],
        "pending_symbols": 0,
        "up_to_date_contracts": 0,
        "max_pending_days": 0,
        "avg_pending_days": 0.0,
        "pending_p95_days": 0,
        "pending_error_contracts": 0,
        "critical_missing_contracts": 0,
        "pending_day_threshold": None,
        "days_target": int(max(1, int(backfill_days))),
        "days_completed_est": None,
        "days_remaining_est": None,
        "days_completed_avg": None,
        "days_remaining_avg": None,
        "days_progress_pct": None,
        "db_priority_rows_total": 0,
        "db_symbols_with_data": 0,
        "db_symbols_missing_data": int(len(priority_symbols)),
        "db_symbols_full_span": 0,
        "db_priority_min_ts": None,
        "db_priority_max_ts": None,
        "db_span_days_done_avg": None,
        "db_span_days_pending_avg": None,
        "db_span_days_min": 0,
        "db_span_days_max": 0,
        "db_span_days_progress_pct": None,
        "db_trading_days_avg": None,
        "sync_completion_status": "UNKNOWN",
        "sync_completion_pct": 0.0,
        "sync_pending_message": "Progress snapshot unavailable.",
    }
    if not priority_symbols:
        out["sync_pending_message"] = "No priority symbols resolved."
        return out

    def _has_table(conn: duckdb.DuckDBPyConnection, table_name: str) -> bool:
        row = conn.execute(
            """
            SELECT COUNT(*)
            FROM information_schema.tables
            WHERE lower(table_schema) = 'main'
              AND lower(table_name) = lower(?)
            """,
            [table_name],
        ).fetchone()
        return bool(row and int(row[0] or 0) > 0)

    try:
        with open_read_connection(DB_PATH, context="upstox_intraday_sync.progress_snapshot") as conn:
            if _has_table(conn, INTRADAY_TABLE):
                out["rows_total_intraday"] = int(conn.execute(f"SELECT COUNT(*) FROM {INTRADAY_TABLE}").fetchone()[0] or 0)
                out["intraday_symbols"] = int(
                    conn.execute(f"SELECT COUNT(DISTINCT symbol) FROM {INTRADAY_TABLE}").fetchone()[0] or 0
                )
                minmax = conn.execute(f"SELECT MIN(ts), MAX(ts) FROM {INTRADAY_TABLE}").fetchone()
                out["intraday_min_ts"] = str(minmax[0]) if minmax and minmax[0] else None
                out["intraday_max_ts"] = str(minmax[1]) if minmax and minmax[1] else None
                out.update(
                    _intraday_table_depth_snapshot(
                        conn=conn,
                        priority_symbols=priority_symbols,
                        backfill_days=int(max(1, int(backfill_days))),
                    )
                )

            if _has_table(conn, SYNC_STATE_TABLE):
                state_last = conn.execute(f"SELECT MAX(last_sync_at) FROM {SYNC_STATE_TABLE}").fetchone()
                out["state_last_sync_at"] = str(state_last[0]) if state_last and state_last[0] else None
                contracts = _contracts_from_sync_state(
                    conn=conn,
                    priority_symbols=priority_symbols,
                    backfill_days=int(max(1, int(backfill_days))),
                    max_future_expiry_days=int(max(15, int(max_future_expiry_days))),
                )
                pending = _pending_sync_snapshot(
                    conn=conn,
                    contracts=contracts,
                    now_ts=now,
                    backfill_days=int(max(1, int(backfill_days))),
                )
                out.update(
                    {
                        "contracts_discovered": int(pending.get("contracts_discovered", 0) or 0),
                        "active_contracts": int(pending.get("active_contracts", 0) or 0),
                        "untracked_contracts": int(pending.get("untracked_contracts", 0) or 0),
                        "pending_contracts": int(pending.get("pending_contracts", 0) or 0),
                        "pending_contract_pct": float(pending.get("pending_contract_pct", 0.0) or 0.0),
                        "pending_contracts_list": list(pending.get("pending_contracts_list") or []),
                        "pending_symbols": int(pending.get("pending_symbols", 0) or 0),
                        "up_to_date_contracts": int(pending.get("up_to_date_contracts", 0) or 0),
                        "max_pending_days": int(pending.get("max_pending_days", 0) or 0),
                        "avg_pending_days": float(pending.get("avg_pending_days", 0.0) or 0.0),
                        "pending_p95_days": int(pending.get("pending_p95_days", 0) or 0),
                        "pending_error_contracts": int(pending.get("pending_error_contracts", 0) or 0),
                        "critical_missing_contracts": int(
                            pending.get("critical_missing_contracts", 0) or 0
                        ),
                        "pending_day_threshold": (
                            int(pending.get("pending_day_threshold", 0) or 0)
                            if pending.get("pending_day_threshold") is not None
                            else None
                        ),
                        "days_target": int(pending.get("days_target", out["days_target"]) or out["days_target"]),
                        "days_completed_est": pending.get("days_completed_est"),
                        "days_remaining_est": pending.get("days_remaining_est"),
                        "days_completed_avg": pending.get("days_completed_avg"),
                        "days_remaining_avg": pending.get("days_remaining_avg"),
                        "days_progress_pct": pending.get("days_progress_pct"),
                        "sync_completion_status": str(pending.get("sync_completion_status", "UNKNOWN") or "UNKNOWN"),
                        "sync_completion_pct": float(pending.get("sync_completion_pct", 0.0) or 0.0),
                        "sync_pending_message": str(pending.get("sync_pending_message", "") or ""),
                    }
                )
                db_done = out.get("db_span_days_done_avg")
                db_syms = int(out.get("db_symbols_with_data", 0) or 0)
                if db_done is not None and priority_symbols:
                    state_msg = str(out.get("sync_pending_message", "") or "").strip()
                    out["sync_pending_message"] = (
                        f"{state_msg} "
                        f"Actual DB span(avg) ~{float(db_done):.1f}/{int(max(1, int(backfill_days)))} "
                        f"across {db_syms}/{len(priority_symbols)} symbols."
                    ).strip()
            else:
                out["sync_pending_message"] = "Sync state table not found yet."
    except Exception as e:
        out["ok"] = False
        out["sync_pending_message"] = f"Progress snapshot error: {e}"
        out["error"] = str(e)
    return out


def _insert_intraday_rows(
    conn: Optional[duckdb.DuckDBPyConnection],
    rows: List[Dict[str, Any]],
    batch_id: Optional[str] = None,
) -> Tuple[int, Optional[datetime], Dict[str, Any], str]:
    meta: Dict[str, Any] = {
        "rows_input": int(len(rows or [])),
        "rows_clean": 0,
        "rows_dropped_total": 0,
        "drop_breakdown": {},
    }
    if not rows:
        return 0, None, meta, ""
    raw_df = pd.DataFrame(rows)
    if raw_df.empty:
        return 0, None, meta, ""
    clean_df, clean_meta = _standardize_sync_rows(raw_df)
    meta.update(clean_meta)
    if clean_df.empty:
        return 0, None, meta, ""

    intraday_cols = [
        "ts",
        "date",
        "symbol",
        "strike",
        "option_type",
        "expiry_date",
        "open",
        "high",
        "low",
        "close",
        "vol",
        "oi",
        "underlying_price",
        "source",
    ]
    if not intraday_cols:
        return 0, None, meta, "intraday_insert_columns_missing"
    stage_df = clean_df.copy()
    stage_df = stage_df[intraday_cols]
    staged_count = int(len(stage_df))
    if staged_count <= 0:
        return 0, None, meta, ""
    staged_max_ts = pd.to_datetime(stage_df["ts"], errors="coerce").max()
    if conn is not None:
        try:
            _ensure_intraday_table(conn)
            _insert_rows_with_conn(conn=conn, rows_df=stage_df, table_name=INTRADAY_TABLE)
            ok, insert_error = True, None
        except Exception as e:
            ok, insert_error = False, str(e)
    else:
        ok, insert_error = _safe_insert_with_retry(
            db_path=Path(DB_PATH),
            rows_df=stage_df,
            table_name=INTRADAY_TABLE,
            max_attempts=2,
        )
    if not ok:
        return 0, None, meta, str(insert_error or "intraday_insert_failed")
    max_ts = pd.Timestamp(staged_max_ts).to_pydatetime() if staged_max_ts is not None and not pd.isna(staged_max_ts) else None
    return staged_count, max_ts, meta, ""


def _standardize_sync_rows(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    required = [
        "ts",
        "date",
        "symbol",
        "strike",
        "option_type",
        "expiry_date",
        "open",
        "high",
        "low",
        "close",
        "vol",
        "oi",
        "underlying_price",
        "source",
    ]
    drop_stats: Dict[str, int] = {}
    rows_input = int(len(df) if df is not None else 0)

    def _mark_drop(name: str, before: int, after: int) -> None:
        drop_stats[name] = int(max(0, int(before) - int(after)))

    def _finish(frame: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        rows_clean = int(len(frame))
        return frame, {
            "rows_input": int(rows_input),
            "rows_clean": rows_clean,
            "rows_dropped_total": int(max(0, rows_input - rows_clean)),
            "drop_breakdown": drop_stats,
        }

    if df is None or df.empty:
        return _finish(pd.DataFrame(columns=required))

    work = df.copy()
    for col in required:
        if col not in work.columns:
            work[col] = None

    work["ts"] = pd.to_datetime(work["ts"], errors="coerce")
    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.date
    work["date"] = work["date"].where(work["date"].notna(), work["ts"].dt.date)
    work["expiry_date"] = pd.to_datetime(work["expiry_date"], errors="coerce").dt.date
    work["symbol"] = work["symbol"].astype(str).str.upper().str.strip()
    work["option_type"] = work["option_type"].astype(str).str.upper().str.strip()

    for col in ("strike", "open", "high", "low", "close", "vol", "oi", "underlying_price"):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work["vol"] = work["vol"].fillna(0.0)
    work["oi"] = work["oi"].fillna(0.0)
    work["underlying_price"] = work["underlying_price"].where(work["underlying_price"] > 0, work["strike"])
    work["source"] = work["source"].astype(str).str.strip()
    work["source"] = work["source"].where(work["source"] != "", "upstox_api_intraday")

    before = len(work)
    work = work.dropna(
        subset=["ts", "date", "symbol", "strike", "option_type", "expiry_date", "open", "high", "low", "close"]
    )
    _mark_drop("required_nulls", before, len(work))

    before = len(work)
    work = work[
        (work["symbol"].str.len() > 0)
        & (~work["symbol"].isin(["NAN", "NONE", "NULL"]))
    ]
    _mark_drop("invalid_symbol", before, len(work))

    before = len(work)
    work = work[work["option_type"].isin(["CE", "PE"])]
    _mark_drop("invalid_option_type", before, len(work))

    before = len(work)
    work = work[(work["open"] > 0) & (work["high"] > 0) & (work["low"] > 0) & (work["close"] > 0)]
    _mark_drop("non_positive_ohlc", before, len(work))

    if not work.empty:
        oc_max = work[["open", "close"]].max(axis=1)
        oc_min = work[["open", "close"]].min(axis=1)
        work["high"] = pd.concat([work["high"], oc_max], axis=1).max(axis=1)
        work["low"] = pd.concat([work["low"], oc_min], axis=1).min(axis=1)

    before = len(work)
    work = work[work["high"] >= work["low"]]
    _mark_drop("inverted_hl", before, len(work))

    if not work.empty:
        src_upper = work["source"].astype(str).str.upper()
        is_15m = src_upper.str.contains("15M", regex=False)
        is_1m = src_upper.str.contains("1M", regex=False)
        bad_15m = is_15m & ((work["ts"].dt.second != 0) | ((work["ts"].dt.minute % 15) != 0))
        bad_1m = is_1m & (work["ts"].dt.second != 0)
        before = len(work)
        work = work[~(bad_15m | bad_1m)]
        _mark_drop("interval_misaligned_ts", before, len(work))

    if not work.empty:
        # Protect PK integrity before INSERT OR REPLACE.
        before = len(work)
        work = work.dropna(subset=["ts", "symbol", "strike", "option_type", "expiry_date"])
        _mark_drop("pk_nulls", before, len(work))
        before = len(work)
        work = work.sort_values("ts").drop_duplicates(
            subset=["ts", "symbol", "strike", "option_type", "expiry_date"],
            keep="last",
        )
        _mark_drop("duplicate_pk", before, len(work))

    if work.empty:
        return _finish(pd.DataFrame(columns=required))
    return _finish(work[required])


def _insert_rows_with_conn(
    conn: duckdb.DuckDBPyConnection,
    rows_df: pd.DataFrame,
    table_name: str,
) -> None:
    total_rows = int(len(rows_df))
    chunk_size = int((UPSTOX_INTRADAY_SYNC_CONFIG or {}).get("duckdb_upsert_chunk_size", 40) or 40)
    chunk_size = max(1, min(200, chunk_size))
    insert_cols = [str(c).strip() for c in rows_df.columns if str(c).strip()]
    if not insert_cols:
        raise RuntimeError("rows_tmp_has_no_columns")
    pk_cols = ["ts", "symbol", "strike", "option_type", "expiry_date"]
    if not set(pk_cols).issubset(set(insert_cols)):
        raise RuntimeError("rows_tmp_missing_pk_columns")
    col_sql = ", ".join(insert_cols)
    insert_placeholders = ", ".join(["?"] * len(insert_cols))
    upsert_mode = _duckdb_upsert_mode()
    pk_sql = ", ".join(pk_cols)
    if upsert_mode == "insert_only":
        insert_sql = (
            f"INSERT INTO {table_name} ({col_sql}) VALUES ({insert_placeholders}) "
            f"ON CONFLICT ({pk_sql}) DO NOTHING"
        )
    elif upsert_mode == "on_conflict_update":
        update_cols = [c for c in insert_cols if c not in set(pk_cols)]
        if update_cols:
            update_sql = ", ".join([f"{c} = EXCLUDED.{c}" for c in update_cols])
            insert_sql = (
                f"INSERT INTO {table_name} ({col_sql}) VALUES ({insert_placeholders}) "
                f"ON CONFLICT ({pk_sql}) DO UPDATE SET {update_sql}"
            )
        else:
            insert_sql = (
                f"INSERT INTO {table_name} ({col_sql}) VALUES ({insert_placeholders}) "
                f"ON CONFLICT ({pk_sql}) DO NOTHING"
            )
    else:
        insert_sql = f"INSERT INTO {table_name} ({col_sql}) VALUES ({insert_placeholders})"
    delete_sql = (
        f"DELETE FROM {table_name} "
        "WHERE ts = ? AND symbol = ? AND strike = ? AND option_type = ? AND expiry_date = ?"
    )
    # Avoid DataFrame-register + planner edge-cases by using parameterized
    # delete+insert DML against Python tuples.
    for start in range(0, total_rows, chunk_size):
        chunk_df = rows_df.iloc[start : start + chunk_size].copy()
        if chunk_df.empty:
            continue

        # Keep only one row per PK in the same chunk.
        chunk_df = chunk_df.sort_values("ts").drop_duplicates(
            subset=pk_cols,
            keep="last",
        )
        if chunk_df.empty:
            continue

        delete_payload = [
            (
                row["ts"],
                row["symbol"],
                float(row["strike"]) if row["strike"] is not None else None,
                row["option_type"],
                row["expiry_date"],
            )
            for _, row in chunk_df[pk_cols].iterrows()
        ]
        if upsert_mode == "delete_insert" and delete_payload:
            conn.executemany(delete_sql, delete_payload)

        insert_payload = [tuple(x) for x in chunk_df[insert_cols].itertuples(index=False, name=None)]
        if insert_payload:
            conn.executemany(insert_sql, insert_payload)
        conn.commit()


def _safe_insert_with_retry(
    db_path: Path | str,
    rows_df: pd.DataFrame,
    table_name: str,
    max_attempts: int = 2,
) -> Tuple[bool, Optional[str]]:
    if rows_df is None or rows_df.empty:
        return True, None

    attempts = max(1, int(max_attempts))
    last_error: Optional[str] = None

    for attempt in range(attempts):
        con: Optional[duckdb.DuckDBPyConnection] = None
        try:
            con = _connect_duckdb_rw(
                db_path=Path(db_path),
                max_attempts=1,
                wait_sec=0.25,
            )
            _ensure_intraday_table(con)
            _insert_rows_with_conn(conn=con, rows_df=rows_df, table_name=table_name)
            return True, None
        except Exception as e:
            last_error = str(e)
            if attempt < attempts - 1:
                time.sleep(0.5)
                continue
            return False, last_error
        finally:
            if con is not None:
                with suppress(Exception):
                    con.close()

    return False, last_error


def _build_daily_options_snapshot_df(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=OPTIONS_TABLE_COLUMNS)

    df = pd.DataFrame(rows)
    if df.empty or "ts" not in df.columns:
        return pd.DataFrame(columns=OPTIONS_TABLE_COLUMNS)

    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    df = df.dropna(subset=["ts"])
    if df.empty:
        return pd.DataFrame(columns=OPTIONS_TABLE_COLUMNS)

    if "date" not in df.columns:
        df["date"] = df["ts"].dt.date
    else:
        parsed_date = pd.to_datetime(df["date"], errors="coerce")
        df["date"] = parsed_date.dt.date.where(parsed_date.notna(), df["ts"].dt.date)

    if "expiry_date" not in df.columns:
        return pd.DataFrame(columns=OPTIONS_TABLE_COLUMNS)
    parsed_exp = pd.to_datetime(df["expiry_date"], errors="coerce")
    df = df[parsed_exp.notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=OPTIONS_TABLE_COLUMNS)
    df["expiry_date"] = parsed_exp[parsed_exp.notna()].dt.date

    for col in ("symbol", "option_type"):
        if col not in df.columns:
            return pd.DataFrame(columns=OPTIONS_TABLE_COLUMNS)
        df[col] = df[col].astype(str).str.upper().str.strip()

    for col in ("strike", "open", "high", "low", "close", "vol", "oi", "underlying_price"):
        if col not in df.columns:
            df[col] = None
        df[col] = pd.to_numeric(df[col], errors="coerce")

    key_cols = ["date", "symbol", "strike", "option_type", "expiry_date"]
    df = df.sort_values("ts")
    idx = df.groupby(key_cols, sort=False)["ts"].idxmax()
    snap = df.loc[idx].copy()
    if snap.empty:
        return pd.DataFrame(columns=OPTIONS_TABLE_COLUMNS)

    snap["raw_expiry"] = snap["expiry_date"]
    snap["final_expiry"] = snap["expiry_date"]
    snap["oi_change"] = None

    exp_ts = pd.to_datetime(snap["expiry_date"], errors="coerce") + pd.to_timedelta("15:30:00")
    mins = ((exp_ts - snap["ts"]).dt.total_seconds() / 60.0).clip(lower=0)
    snap["minutes_to_expiry"] = mins.where(mins.notna(), None)

    for col in OPTIONS_TABLE_COLUMNS:
        if col not in snap.columns:
            snap[col] = None
    return snap[OPTIONS_TABLE_COLUMNS]


def _apply_snapshot_df_to_main(
    conn: duckdb.DuckDBPyConnection,
    snap_df: pd.DataFrame,
) -> Dict[str, int]:
    if snap_df is None or snap_df.empty:
        total = int(conn.execute(f"SELECT COUNT(*) FROM {DB_TABLE_NAME}").fetchone()[0] or 0)
        return {
            "rows_prepared": 0,
            "rows_inserted_new": 0,
            "rows_upserted_live": 0,
            "rows_total_main": total,
        }

    work = snap_df.copy()
    for col in OPTIONS_TABLE_COLUMNS:
        if col not in work.columns:
            work[col] = None
    work = work[OPTIONS_TABLE_COLUMNS]

    for dcol in ("date", "expiry_date", "raw_expiry", "final_expiry"):
        work[dcol] = pd.to_datetime(work[dcol], errors="coerce").dt.date
    for ncol in ("strike", "open", "high", "low", "close", "vol", "oi", "oi_change", "minutes_to_expiry", "underlying_price"):
        work[ncol] = pd.to_numeric(work[ncol], errors="coerce")
    work["symbol"] = work["symbol"].astype(str).str.upper().str.strip()
    work["option_type"] = work["option_type"].astype(str).str.upper().str.strip()
    work = work.dropna(subset=["date", "symbol", "strike", "option_type", "expiry_date"])
    if work.empty:
        total = int(conn.execute(f"SELECT COUNT(*) FROM {DB_TABLE_NAME}").fetchone()[0] or 0)
        return {
            "rows_prepared": 0,
            "rows_inserted_new": 0,
            "rows_upserted_live": 0,
            "rows_total_main": total,
        }

    before_total = int(conn.execute(f"SELECT COUNT(*) FROM {DB_TABLE_NAME}").fetchone()[0] or 0)
    today = datetime.now().date()
    live_upserts = int((work["date"] >= today).sum())
    cols_sql = ", ".join(OPTIONS_TABLE_COLUMNS)

    conn.register("_mirror_main_df", work)
    try:
        # Preserve historical Bhavcopy values; only fill historical holes.
        conn.execute(
            f"""
            INSERT INTO {DB_TABLE_NAME} ({cols_sql})
            SELECT {cols_sql}
            FROM _mirror_main_df m
            WHERE m.date < ?
              AND NOT EXISTS (
                    SELECT 1
                    FROM {DB_TABLE_NAME} t
                    WHERE t.date = m.date
                      AND t.symbol = m.symbol
                      AND ABS(t.strike - m.strike) < 0.001
                      AND t.option_type = m.option_type
                      AND t.expiry_date = m.expiry_date
              )
            """,
            [today],
        )
        # Keep current/future day records refreshed with latest intraday candle snapshot.
        conn.execute(
            f"""
            DELETE FROM {DB_TABLE_NAME} t
            USING _mirror_main_df m
            WHERE m.date >= ?
              AND t.date = m.date
              AND t.symbol = m.symbol
              AND ABS(t.strike - m.strike) < 0.001
              AND t.option_type = m.option_type
              AND t.expiry_date = m.expiry_date
            """,
            [today],
        )
        conn.execute(
            f"""
            INSERT INTO {DB_TABLE_NAME} ({cols_sql})
            SELECT {cols_sql}
            FROM _mirror_main_df
            WHERE date >= ?
            """,
            [today],
        )
    finally:
        conn.unregister("_mirror_main_df")

    after_total = int(conn.execute(f"SELECT COUNT(*) FROM {DB_TABLE_NAME}").fetchone()[0] or 0)
    return {
        "rows_prepared": int(len(work)),
        "rows_inserted_new": int(max(0, after_total - before_total)),
        "rows_upserted_live": int(max(0, live_upserts)),
        "rows_total_main": int(after_total),
    }


def _mirror_intraday_rows_to_main_options(
    conn: Optional[duckdb.DuckDBPyConnection],
    rows: List[Dict[str, Any]],
) -> Dict[str, int]:
    snap_df = _build_daily_options_snapshot_df(rows)
    if snap_df is None or snap_df.empty:
        return {
            "rows_prepared": 0,
            "rows_inserted_new": 0,
            "rows_upserted_live": 0,
            "rows_total_main": 0,
        }
    if conn is not None:
        _ensure_options_table(conn)
        return _apply_snapshot_df_to_main(conn=conn, snap_df=snap_df)
    write_conn: Optional[duckdb.DuckDBPyConnection] = None
    try:
        write_conn = _connect_duckdb_rw(
            db_path=Path(DB_PATH),
            max_attempts=1,
            wait_sec=0.25,
        )
        _ensure_options_table(write_conn)
        return _apply_snapshot_df_to_main(conn=write_conn, snap_df=snap_df)
    finally:
        if write_conn is not None:
            with suppress(Exception):
                write_conn.close()


def _mirror_intraday_snapshot_from_table(
    conn: duckdb.DuckDBPyConnection,
    min_date: Optional[date] = None,
    symbols: Optional[List[str]] = None,
) -> Dict[str, int]:
    filters: List[str] = []
    params: List[Any] = []
    if isinstance(min_date, date):
        filters.append("date >= ?")
        params.append(min_date)
    syms = _dedup_symbols(symbols or [])
    if syms:
        placeholders = ",".join(["?"] * len(syms))
        filters.append(f"UPPER(symbol) IN ({placeholders})")
        params.extend(syms)
    where_sql = f"WHERE {' AND '.join(filters)}" if filters else ""

    snap_df = conn.execute(
        f"""
        WITH ranked AS (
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
                CAST(expiry_date AS DATE) AS expiry_date,
                CAST(underlying_price AS DOUBLE) AS underlying_price,
                CAST(ts AS TIMESTAMP) AS ts,
                ROW_NUMBER() OVER (
                    PARTITION BY date, symbol, strike, option_type, expiry_date
                    ORDER BY ts DESC
                ) AS rn
            FROM {INTRADAY_TABLE}
            {where_sql}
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
            vol,
            oi,
            CAST(NULL AS DOUBLE) AS oi_change,
            expiry_date,
            expiry_date AS raw_expiry,
            expiry_date AS final_expiry,
            GREATEST(
                0.0,
                CAST(
                    DATEDIFF(
                        'minute',
                        ts,
                        CAST(expiry_date AS TIMESTAMP) + INTERVAL 15 HOUR + INTERVAL 30 MINUTE
                    ) AS DOUBLE
                )
            ) AS minutes_to_expiry,
            underlying_price
        FROM ranked
        WHERE rn = 1
          AND date IS NOT NULL
          AND symbol IS NOT NULL
          AND strike > 0
          AND option_type IN ('CE', 'PE')
          AND expiry_date IS NOT NULL
        """,
        params,
    ).fetchdf()
    return _apply_snapshot_df_to_main(conn=conn, snap_df=snap_df)


def _save_sync_state(
    conn: Optional[duckdb.DuckDBPyConnection],
    contract: OptionContract,
    last_candle_ts: Optional[datetime],
    status: str,
    error_count: int,
    last_error: str,
) -> None:
    payload = [
        contract.instrument_key,
        contract.symbol,
        float(contract.strike),
        contract.option_type,
        contract.expiry_date,
        contract.trading_symbol,
        last_candle_ts,
        datetime.now(),
        str(status),
        int(max(0, error_count)),
        str(last_error or ""),
    ]
    delete_sql = f"""
        DELETE FROM {SYNC_STATE_TABLE}
        WHERE instrument_key = ?
    """
    insert_sql = f"""
        INSERT INTO {SYNC_STATE_TABLE} (
            instrument_key,
            symbol,
            strike,
            option_type,
            expiry_date,
            trading_symbol,
            last_candle_ts,
            last_sync_at,
            status,
            error_count,
            last_error
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        write_conn: Optional[duckdb.DuckDBPyConnection] = None
        try:
            write_conn = _connect_duckdb_rw(
                db_path=Path(DB_PATH),
                max_attempts=1,
                wait_sec=0.25,
            )
            _ensure_state_table(write_conn)
            write_conn.execute(delete_sql, [contract.instrument_key])
            write_conn.execute(insert_sql, payload)
            write_conn.commit()
            return
        except Exception as e:
            last_exc = e
            if attempt == 0:
                time.sleep(0.25)
                continue
            raise
        finally:
            if write_conn is not None:
                with suppress(Exception):
                    write_conn.close()
    if last_exc is not None:
        raise last_exc


def _resolve_underlying_keys(priority_symbols: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for sym in priority_symbols:
        key, _err = upstox_resolve_underlying_instrument_key(sym)
        if key:
            out[sym] = key
    return out


def _resolve_underlying_future_proxy_keys(
    priority_symbols: List[str],
    master_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    rows = master_rows or []
    if not rows:
        rows, _ = upstox_fetch_instruments_master_nse(force_refresh=False)
        rows = rows or []

    target_symbols = _dedup_symbols(priority_symbols)
    if not target_symbols:
        return {}

    alias_lookup: Dict[str, str] = {}
    for sym in target_symbols:
        alias_lookup[_norm(sym)] = sym
        for alias in UPSTOX_INDEX_ALIASES.get(sym, []):
            alias_lookup[_norm(alias)] = sym

    today = datetime.now().date()
    best: Dict[str, Tuple[date, str]] = {}

    for row in rows:
        if not isinstance(row, dict):
            continue
        key = str(_first_non_empty(row, ("instrument_key", "instrumentKey", "token", "instrument_token"), "")).strip()
        if not key:
            continue
        seg = str(_first_non_empty(row, ("segment", "exchange_segment", "exchange", "segment_name"), "")).upper()
        if ("NSE_FO" not in seg) and (seg not in {"NFO", "FO"}) and (not key.startswith("NSE_FO|")):
            continue
        inst = str(_first_non_empty(row, ("instrument_type", "instrumentType", "instrumenttype", "type"), "")).upper()
        if "FUT" not in inst:
            continue

        under = _norm(_first_non_empty(row, ("underlying_symbol", "underlyingSymbol", "underlying", "name"), ""))
        tsym = _norm(_first_non_empty(row, ("trading_symbol", "tradingSymbol", "tradingsymbol", "symbol"), ""))

        symbol = alias_lookup.get(under)
        if not symbol:
            for alias, mapped in alias_lookup.items():
                if not alias:
                    continue
                if _alias_prefix_match(tsym, alias):
                    symbol = mapped
                    break
        if not symbol:
            continue

        exp = _parse_expiry(_first_non_empty(row, ("expiry", "expiry_date", "expiryDate", "exp_date"), ""))
        if exp is None:
            continue
        if exp < today:
            continue
        cur = best.get(symbol)
        if cur is None or exp < cur[0]:
            best[symbol] = (exp, key)

    return {sym: ikey for sym, (_exp, ikey) in best.items()}


def _merge_underlying_key_maps(
    primary_map: Dict[str, str],
    proxy_map: Dict[str, str],
) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    symbols = sorted(set(primary_map.keys()) | set(proxy_map.keys()))
    for sym in symbols:
        vals: List[str] = []
        first = str(primary_map.get(sym, "") or "").strip()
        second = str(proxy_map.get(sym, "") or "").strip()
        if first:
            vals.append(first)
        if second and second not in vals:
            vals.append(second)
        if vals:
            out[sym] = vals
    return out


def _load_spot_map(
    api_key: str,
    access_token: str,
    underlying_keys: Dict[str, List[str]],
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for sym, keys in (underlying_keys or {}).items():
        for ikey in keys or []:
            if not ikey:
                continue
            ltp, _err = fetch_upstox_ltp(
                api_key=api_key,
                access_token=access_token,
                instrument_key=ikey,
            )
            if ltp is None:
                continue
            try:
                px = float(ltp)
            except Exception:
                continue
            if px > 0:
                out[str(sym).upper()] = px
                break
    return out


def _load_spot_map_with_db_fallback(
    conn: duckdb.DuckDBPyConnection,
    api_key: str,
    access_token: str,
    underlying_keys: Dict[str, List[str]],
    symbols: Optional[List[str]] = None,
) -> Dict[str, float]:
    spot_map = _load_spot_map(
        api_key=api_key,
        access_token=access_token,
        underlying_keys=underlying_keys,
    )
    sym_universe = _dedup_symbols(symbols or list((underlying_keys or {}).keys()))
    missing = [s for s in sym_universe if s not in spot_map]
    if not missing:
        return spot_map

    placeholders = ",".join(["?"] * len(missing))
    try:
        rows = conn.execute(
            f"""
            WITH ranked AS (
                SELECT
                    symbol,
                    underlying_price,
                    ts,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY ts DESC) AS rn
                FROM {INTRADAY_TABLE}
                WHERE symbol IN ({placeholders})
                  AND underlying_price IS NOT NULL
                  AND underlying_price > 0
            )
            SELECT symbol, underlying_price
            FROM ranked
            WHERE rn = 1
            """,
            missing,
        ).fetchall()
    except Exception as e:
        logger.warning("Spot fallback query failed; proceeding without DB fallback: %s", e)
        return spot_map

    recovered = 0
    for sym, px in rows:
        ss = str(sym or "").upper().strip()
        try:
            val = float(px)
        except Exception:
            continue
        if not ss or val <= 0 or ss in spot_map:
            continue
        spot_map[ss] = val
        recovered += 1

    still_missing = [s for s in missing if s not in spot_map]
    if recovered > 0:
        logger.info("Spot fallback recovered %d symbols from %s", recovered, INTRADAY_TABLE)
    if still_missing:
        logger.warning("Spot unresolved after API+DB fallback for symbols: %s", ",".join(still_missing))
    return spot_map


def _load_underlying_map(
    api_key: str,
    access_token: str,
    underlying_keys: List[str],
    interval: str,
    start_dt: datetime,
    end_dt: datetime,
    max_retries: int,
) -> Dict[datetime, float]:
    candles: Optional[List[Dict[str, Any]]] = None
    for underlying_key in underlying_keys or []:
        if not underlying_key:
            continue
        rows, err = fetch_upstox_historical_candles(
            api_key=api_key,
            access_token=access_token,
            instrument_key=underlying_key,
            interval=interval,
            from_dt=start_dt,
            to_dt=end_dt,
            max_retries=max_retries,
        )
        if err or rows is None:
            continue
        candles = rows
        break
    if candles is None:
        return {}
    out: Dict[datetime, float] = {}
    for row in candles:
        ts = row.get("ts")
        close = row.get("close")
        if not isinstance(ts, datetime):
            continue
        if close is None:
            continue
        try:
            px = float(close)
        except Exception:
            continue
        if px <= 0:
            continue
        out[_canon_ts(ts)] = px
    return out


def _lookup_underlying_price(
    umap: Dict[datetime, float],
    ts: datetime,
    fallback: float,
    step: timedelta,
) -> float:
    ts_key = _canon_ts(ts)
    direct = umap.get(ts_key)
    if direct and direct > 0:
        return float(direct)
    for k in (1, 2):
        before = umap.get(ts_key - (step * k))
        if before and before > 0:
            return float(before)
        after = umap.get(ts_key + (step * k))
        if after and after > 0:
            return float(after)
    return float(fallback)


def _build_option_rows(
    contract: OptionContract,
    candles: List[Dict[str, Any]],
    underlying_map: Dict[datetime, float],
    step: timedelta,
    fallback_underlying: float = 0.0,
    source: str = "upstox_api_intraday",
    historical_source: str = "",
    historical_before_date: Optional[date] = None,
) -> List[Dict[str, Any]]:
    def _num(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return float(default)

    out: List[Dict[str, Any]] = []
    for row in candles:
        ts = row.get("ts")
        if not isinstance(ts, datetime):
            continue
        aligned_ts = _align_ts_to_step(ts, step=step, strict=True)
        if aligned_ts is None:
            continue

        try:
            op = float(row.get("open"))
            hi = float(row.get("high"))
            lo = float(row.get("low"))
            cl = float(row.get("close"))
        except Exception:
            continue
        if op <= 0 or hi <= 0 or lo <= 0 or cl <= 0:
            continue
        oc_max = max(op, cl)
        oc_min = min(op, cl)
        hi = max(hi, oc_max)
        lo = min(lo, oc_min)
        if hi < lo:
            continue

        vol_f = _num(row.get("vol"), default=0.0)
        oi_f = _num(row.get("oi"), default=0.0)
        und_api = row.get("underlying_price")
        und = _num(und_api, default=0.0)
        if und <= 0:
            und = _lookup_underlying_price(
                umap=underlying_map,
                ts=aligned_ts,
                fallback=float(fallback_underlying if fallback_underlying > 0 else contract.strike),
                step=step,
            )
        use_hist_source = bool(
            historical_source
            and isinstance(historical_before_date, date)
            and aligned_ts.date() < historical_before_date
        )
        out.append(
            {
                "ts": aligned_ts,
                "date": aligned_ts.date(),
                "symbol": contract.symbol,
                "strike": float(contract.strike),
                "option_type": contract.option_type,
                "expiry_date": contract.expiry_date,
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "vol": vol_f,
                "oi": oi_f,
                "underlying_price": und,
                "source": str(historical_source if use_hist_source else (source or "upstox_api_intraday")),
            }
        )
    return out


def _to_dt(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, datetime):
        return value
    try:
        ts = pd.Timestamp(value)
        if pd.isna(ts):
            return None
        dt = ts.to_pydatetime()
        return dt if isinstance(dt, datetime) else None
    except Exception:
        return None


def _is_duckdb_lock_error(err: Exception) -> bool:
    s = str(err).lower()
    return (
        "could not set lock on file" in s
        or "conflicting lock is held" in s
        or "database is locked" in s
        or "same database file with a different configuration" in s
        or "can't open a connection to same database file" in s
    )


def _connect_duckdb_rw(
    db_path: Path,
    max_attempts: int = 3,
    wait_sec: float = 0.75,
) -> duckdb.DuckDBPyConnection:
    last_err: Optional[Exception] = None
    attempts = max(1, int(max_attempts))
    writer_threads = _duckdb_writer_threads()
    for attempt in range(attempts):
        try:
            # Important: avoid per-connection config mismatch with already-open
            # same-process readers (live gateway), which can throw
            # "same database file with a different configuration".
            conn = duckdb.connect(str(db_path))
            try:
                conn.execute(f"PRAGMA threads={max(1, int(writer_threads))}")
            except Exception:
                # Thread pragma is best-effort; connection itself remains valid.
                pass
            return conn
        except Exception as e:
            if not _is_duckdb_lock_error(e):
                raise
            last_err = e
            if attempt < attempts - 1:
                time.sleep(max(0.1, float(wait_sec)) * float(attempt + 1))
                continue
    raise RuntimeError(
        "DuckDB write lock active. Close other process using the DB "
        "(for example another Streamlit/Gateway/Python session, even read-only UI sessions) and retry. "
        "This is usually a reader/writer configuration mismatch, not a sync logic failure. "
        f"Details: {last_err}"
    )


def _acquire_sync_process_lock(lock_path: Path, wait_sec: float = 2.0):
    """
    Cross-process guard to prevent parallel sync writers from fighting over DuckDB.
    Returns file handle if acquired, else None.
    """
    if fcntl is None:
        return None
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+", encoding="utf-8")
    deadline = time.time() + max(0.0, float(wait_sec))
    while True:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fh.seek(0)
            fh.truncate(0)
            fh.write(f"pid={os.getpid()} acquired_at={datetime.now().isoformat(timespec='seconds')}\n")
            fh.flush()
            return fh
        except BlockingIOError:
            if time.time() >= deadline:
                with suppress(Exception):
                    fh.close()
                return None
            time.sleep(0.20)
        except Exception:
            with suppress(Exception):
                fh.close()
            return None


def _release_sync_process_lock(lock_fh) -> None:
    if lock_fh is None:
        return
    try:
        if fcntl is not None:
            with suppress(Exception):
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    finally:
        with suppress(Exception):
            lock_fh.close()


def _write_sync_status_file(status_path: Path, payload: Dict[str, Any]) -> None:
    status = dict(payload or {})
    status["written_at"] = datetime.now().isoformat(timespec="seconds")
    status_path = Path(status_path)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = status_path.with_suffix(status_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")
    tmp_path.replace(status_path)


def _write_last_sync_status(
    payload: Dict[str, Any],
    status_path: Optional[Path] = None,
    mirror_legacy: bool = False,
) -> None:
    target_path = Path(status_path) if status_path is not None else LAST_SYNC_STATUS_PATH
    try:
        _write_sync_status_file(target_path, payload)
        if bool(mirror_legacy) and target_path != LAST_SYNC_STATUS_PATH:
            _write_sync_status_file(LAST_SYNC_STATUS_PATH, payload)
    except Exception as e:
        logger.warning("Failed to write sync heartbeat file %s: %s", target_path, e)


def _finalize_sync_status(
    summary: Dict[str, Any],
    status_path: Optional[Path] = None,
    mirror_legacy: bool = False,
) -> Dict[str, Any]:
    payload = {
        "ok": bool(summary.get("ok", False)),
        "sync_completion_status": str(summary.get("sync_completion_status", "") or ""),
        "sync_pending_message": str(summary.get("sync_pending_message", "") or ""),
        "rows_inserted": int(summary.get("rows_inserted", 0) or 0),
        "contracts_processed": int(summary.get("contracts_processed", 0) or 0),
        "contracts_discovered": int(summary.get("contracts_discovered", 0) or 0),
        "priority_symbols_count": int(summary.get("priority_symbols_count", 0) or 0),
        "data_provider_effective": str(summary.get("data_provider_effective", "") or ""),
        "intraday_max_ts": summary.get("intraday_max_ts"),
        "pending_contracts": int(summary.get("pending_contracts", 0) or 0),
        "lock_skipped": bool(summary.get("lock_skipped", False)),
        "lock_owner": str(summary.get("lock_owner", "") or ""),
    }
    _write_last_sync_status(payload, status_path=status_path, mirror_legacy=mirror_legacy)
    return summary


def _prune_intraday_non_priority(conn: duckdb.DuckDBPyConnection, priority_symbols: List[str]) -> int:
    symbols = _dedup_symbols(priority_symbols)
    if not symbols:
        return 0
    placeholders = ",".join(["?"] * len(symbols))
    before = conn.execute(f"SELECT COUNT(*) FROM {INTRADAY_TABLE}").fetchone()[0]
    if int(before or 0) <= 0:
        return 0
    keep = conn.execute(
        f"""
        SELECT COUNT(*) FROM {INTRADAY_TABLE}
        WHERE UPPER(symbol) IN ({placeholders})
        """,
        symbols,
    ).fetchone()[0]
    # Safety guard: never allow prune path to wipe the whole intraday table.
    if int(keep or 0) <= 0:
        return 0
    conn.execute(
        f"""
        DELETE FROM {INTRADAY_TABLE}
        WHERE UPPER(symbol) NOT IN ({placeholders})
        """,
        symbols,
    )
    after = conn.execute(f"SELECT COUNT(*) FROM {INTRADAY_TABLE}").fetchone()[0]
    return int(before - after)


def _reset_intraday_sync_data(conn: duckdb.DuckDBPyConnection) -> Tuple[int, int]:
    intraday_before = int(conn.execute(f"SELECT COUNT(*) FROM {INTRADAY_TABLE}").fetchone()[0] or 0)
    state_before = int(conn.execute(f"SELECT COUNT(*) FROM {SYNC_STATE_TABLE}").fetchone()[0] or 0)
    conn.execute(f"DELETE FROM {INTRADAY_TABLE}")
    conn.execute(f"DELETE FROM {SYNC_STATE_TABLE}")
    return intraday_before, state_before


def _wipe_options_data(conn: duckdb.DuckDBPyConnection) -> int:
    try:
        before = conn.execute(f"SELECT COUNT(*) FROM {DB_TABLE_NAME}").fetchone()[0]
    except Exception:
        return 0
    conn.execute(f"DELETE FROM {DB_TABLE_NAME}")
    return int(before or 0)


def _checkpoint_db(conn: Optional[duckdb.DuckDBPyConnection]) -> str:
    try:
        ck = _connect_duckdb_rw(
            db_path=Path(DB_PATH),
            max_attempts=1,
            wait_sec=0.25,
        )
        try:
            ck.execute("CHECKPOINT")
            ck.commit()
        finally:
            with suppress(Exception):
                ck.close()
        return "OK"
    except Exception as e:
        return f"ERROR: {e}"


def _run_parquet_mirror_best_effort(
    conn: duckdb.DuckDBPyConnection,
    *,
    force_full: bool = False,
) -> Dict[str, Any]:
    enabled = bool((PARQUET_MIRROR_CONFIG or {}).get("enabled", False))
    if not enabled:
        return {
            "enabled": False,
            "ok": True,
            "message": "parquet_mirror_disabled",
        }
    try:
        return mirror_duckdb_to_parquet(
            conn=conn,
            config=PARQUET_MIRROR_CONFIG,
            force_full=bool(force_full),
        )
    except Exception as e:
        return {
            "enabled": True,
            "ok": False,
            "errors": [str(e)],
            "message": "parquet_mirror_failed",
        }


def sync_upstox_intraday_15m(
    backfill_days: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("backfill_days", 180)),
    interval: str = str(UPSTOX_INTRADAY_SYNC_CONFIG.get("interval", "15minute")),
    days_per_request: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("days_per_request", 30)),
    max_contracts_per_run: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_contracts_per_run", 120)),
    max_future_expiry_days: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_future_expiry_days", 120)),
    sleep_sec: float = float(UPSTOX_INTRADAY_SYNC_CONFIG.get("sleep_sec", 0.10)),
    max_retries: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_retries", 2)),
    symbols: Optional[List[str]] = None,
    prune_non_priority_intraday: bool = False,
    wipe_options_data: bool = False,
    mirror_to_options_data: bool = bool(UPSTOX_INTRADAY_SYNC_CONFIG.get("mirror_to_options_data", False)),
    repair_tail_days: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("repair_tail_days", 7)),
    checkpoint_every_contracts: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("checkpoint_every_contracts", 0)),
    empty_chunk_retry_passes: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("empty_chunk_retry_passes", 2)),
    empty_chunk_widen_days: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("empty_chunk_widen_days", 1)),
    empty_chunk_fallback_to_openchart: bool = bool(UPSTOX_INTRADAY_SYNC_CONFIG.get("empty_chunk_fallback_to_openchart", True)),
    stage_cleanup_hours: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("stage_cleanup_hours", 8)),
    compact_recent_days: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("compact_recent_days", 21)),
    max_runtime_sec: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_runtime_sec", 900)),
    data_provider: str = str(UPSTOX_INTRADAY_SYNC_CONFIG.get("data_provider", "upstox")),
    live_near_expiry_only: bool = bool(UPSTOX_INTRADAY_SYNC_CONFIG.get("live_near_expiry_only", True)),
    live_max_expiries_per_symbol: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("live_max_expiries_per_symbol", 1)),
    live_max_strikes_per_side: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("live_max_strikes_per_side", 6)),
    adaptive_strike_cap_enabled: bool = bool(
        UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_enabled", True)
    ),
    adaptive_strike_cap_move_pct: float = float(
        UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_move_pct", 1.0)
    ),
    adaptive_strike_cap_move_window_sec: float = float(
        UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_move_window_sec", 900.0)
    ),
    adaptive_strike_cap_hold_sec: float = float(
        UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_hold_sec", 900.0)
    ),
    adaptive_strike_cap_index_high: int = int(
        UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_index_high", 9)
    ),
    adaptive_strike_cap_stock_high: int = int(
        UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_stock_high", 8)
    ),
    apply_live_contract_filter: bool = bool(UPSTOX_INTRADAY_SYNC_CONFIG.get("apply_live_contract_filter", True)),
    historical_source_tag: str = str(UPSTOX_INTRADAY_SYNC_CONFIG.get("historical_source_tag", "") or ""),
    side_imbalance_threshold: float = float(UPSTOX_INTRADAY_SYNC_CONFIG.get("side_imbalance_threshold", 0.30)),
    side_imbalance_min_total_rows: int = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("side_imbalance_min_total_rows", 40)),
    reset_intraday_state: bool = False,
    config_path: Path = GATEWAY_CFG_PATH,
    confirm_destructive_ops: bool = False,
    status_path: Optional[Path] = None,
    mirror_status_to_legacy: bool = False,
    min_fetch_dt: Optional[datetime] = None,
    max_fetch_dt: Optional[datetime] = None,
) -> Dict[str, Any]:
    provider_mode = _normalize_data_provider(data_provider)
    cfg = _load_gateway_config(config_path)
    api_key, access_token = _load_upstox_creds(cfg)
    upstox_enabled = bool(api_key and access_token)
    if provider_mode == "upstox" and not upstox_enabled:
        raise RuntimeError("Upstox credentials missing in data/live_gateway_config.json (upstox.api_key/access_token).")
    if provider_mode in {"upstox", "auto"} and upstox_enabled:
        dns_ok, dns_err = _upstox_dns_preflight("api.upstox.com")
        if not dns_ok:
            raise RuntimeError(dns_err)

    priority_symbols = _resolve_priority_symbols(cfg, explicit_symbols=symbols)
    if not priority_symbols:
        raise RuntimeError("No priority symbols resolved.")

    lock_wait_sec = max(0.0, float((UPSTOX_INTRADAY_SYNC_CONFIG or {}).get("sync_lock_wait_sec", 2.0)))
    lock_fh = _acquire_sync_process_lock(SYNC_LOCK_PATH, wait_sec=lock_wait_sec)
    if fcntl is not None and lock_fh is None:
        lock_owner = ""
        with suppress(Exception):
            if SYNC_LOCK_PATH.exists():
                lock_owner = str(SYNC_LOCK_PATH.read_text(encoding="utf-8")).strip()
        default_effective_provider = (
            "openchart"
            if (provider_mode == "openchart" or (provider_mode == "auto" and not upstox_enabled))
            else "upstox"
        )
        return _finalize_sync_status({
            "ok": False,
            "contract_discovery_source": "not_started_lock_busy",
            "data_provider_requested": provider_mode,
            "data_provider_effective": default_effective_provider,
            "priority_symbols": priority_symbols,
            "contracts_discovered": 0,
            "contracts_processed": 0,
            "rows_inserted": 0,
            "rows_input_raw": 0,
            "rows_clean": 0,
            "rows_dropped_filtered": 0,
            "insert_error_contracts": 0,
            "status_counts": {
                "synced": 0,
                "up_to_date": 0,
                "empty_chunk": 0,
                "filtered": 0,
                "error": 0,
                "no_data": 0,
            },
            "sync_completion_status": "SKIPPED_LOCK_HELD",
            "sync_pending_message": "Skipped because another intraday sync run is active.",
            "details": [],
            "lock_skipped": True,
            "lock_path": str(SYNC_LOCK_PATH),
            "lock_owner": lock_owner,
        }, status_path=status_path, mirror_legacy=mirror_status_to_legacy)

    conn: Optional[duckdb.DuckDBPyConnection] = None
    try:
        conn = _connect_duckdb_rw(
            db_path=Path(DB_PATH),
            max_attempts=3,
            wait_sec=0.75,
        )
        _ensure_intraday_table(conn)
        _ensure_sync_stage_table(conn)
        _ensure_state_table(conn)
        if mirror_to_options_data or wipe_options_data:
            _ensure_options_table(conn)
        stage_cleanup_hours = max(1, int(stage_cleanup_hours))
        stage_rows_cleaned_start = _cleanup_sync_stage(
            conn=conn,
            max_age_hours=stage_cleanup_hours,
        )

        destructive_requested = bool(reset_intraday_state or prune_non_priority_intraday or wipe_options_data)
        if destructive_requested and not bool(confirm_destructive_ops):
            raise RuntimeError(
                "Destructive sync flags requested without confirmation. "
                "Enable confirm_destructive_ops=True to allow reset/prune/wipe."
            )

        contracts, cerr = discover_priority_option_contracts(
            priority_symbols=priority_symbols,
            backfill_days=backfill_days,
            max_future_expiry_days=max_future_expiry_days,
        )
        contract_discovery_source = "upstox_master"
        if cerr or not contracts:
            contracts = _contracts_from_sync_state(
                conn=conn,
                priority_symbols=priority_symbols,
                backfill_days=backfill_days,
                max_future_expiry_days=max_future_expiry_days,
            )
            if contracts:
                contract_discovery_source = "sync_state_fallback"
                cerr = ""
        if cerr:
            raise RuntimeError(f"Contract discovery failed: {cerr}")
        if not contracts:
            raise RuntimeError("No option contracts found for priority symbols (master + state fallback empty).")

        removed_intraday = 0
        removed_eod = 0
        reset_removed_intraday = 0
        reset_removed_state = 0
        if bool(reset_intraday_state):
            reset_removed_intraday, reset_removed_state = _reset_intraday_sync_data(conn)
        if prune_non_priority_intraday:
            removed_intraday = _prune_intraday_non_priority(conn, priority_symbols=priority_symbols)
        if wipe_options_data:
            removed_eod = _wipe_options_data(conn)

        if provider_mode == "openchart" or (provider_mode == "auto" and not upstox_enabled):
            api_interval = _openchart_interval(interval)
            aggregate_minutes = 0
        else:
            api_interval, aggregate_minutes = _effective_api_interval(interval)
        effective_days_per_request = int(days_per_request)
        if api_interval == "1minute":
            # Historical Candle V3 allows up to ~1 month retrieval for 1-15 minute intervals.
            effective_days_per_request = min(max(1, int(days_per_request)), 30)

        underlying_keys: Dict[str, List[str]] = {}
        spot_map: Dict[str, float] = {}
        if upstox_enabled:
            master_rows, _merr = upstox_fetch_instruments_master_nse(force_refresh=False)
            primary_underlying_keys = _resolve_underlying_keys(priority_symbols=priority_symbols)
            proxy_underlying_keys = _resolve_underlying_future_proxy_keys(
                priority_symbols=priority_symbols,
                master_rows=master_rows,
            )
            underlying_keys = _merge_underlying_key_maps(
                primary_map=primary_underlying_keys,
                proxy_map=proxy_underlying_keys,
            )
            spot_map = _load_spot_map_with_db_fallback(
                conn=conn,
                api_key=api_key,
                access_token=access_token,
                underlying_keys=underlying_keys,
                symbols=priority_symbols,
            )

        contracts_raw = list(contracts)
        contracts_before_live_filter = int(len(contracts_raw))
        symbols_with_contracts_raw = sorted({str(c.symbol).upper() for c in contracts_raw if str(c.symbol).strip()})
        symbols_without_contracts_raw = sorted(
            [s for s in _dedup_symbols(priority_symbols) if s not in set(symbols_with_contracts_raw)]
        )
        if symbols_without_contracts_raw:
            logger.warning(
                "No raw option contracts discovered for symbols: "
                + ", ".join(symbols_without_contracts_raw)
            )

        if bool(apply_live_contract_filter):
            contracts = _filter_contracts_for_live_freshness(
                contracts,
                spot_map=spot_map,
                only_nearest_expiries=bool(live_near_expiry_only),
                max_expiries_per_symbol=max(1, int(live_max_expiries_per_symbol)),
                max_strikes_per_side=max(1, int(live_max_strikes_per_side)),
                adaptive_strike_cap_enabled=bool(adaptive_strike_cap_enabled),
                adaptive_strike_cap_move_pct=max(0.1, float(adaptive_strike_cap_move_pct)),
                adaptive_strike_cap_move_window_sec=max(30.0, float(adaptive_strike_cap_move_window_sec)),
                adaptive_strike_cap_hold_sec=max(60.0, float(adaptive_strike_cap_hold_sec)),
                adaptive_strike_cap_index_high=max(1, int(adaptive_strike_cap_index_high)),
                adaptive_strike_cap_stock_high=max(1, int(adaptive_strike_cap_stock_high)),
            )
        symbols_with_contracts_live = sorted({str(c.symbol).upper() for c in contracts if str(c.symbol).strip()})
        symbols_without_contracts_live = sorted(
            [s for s in _dedup_symbols(priority_symbols) if s not in set(symbols_with_contracts_live)]
        )

        now = datetime.now().replace(second=0, microsecond=0)
        if isinstance(min_fetch_dt, datetime):
            min_fetch_dt = min_fetch_dt.replace(second=0, microsecond=0)
        else:
            min_fetch_dt = None
        if isinstance(max_fetch_dt, datetime):
            max_fetch_dt = max_fetch_dt.replace(second=0, microsecond=0)
        else:
            max_fetch_dt = None
        if min_fetch_dt is not None and max_fetch_dt is not None and min_fetch_dt > max_fetch_dt:
            raise RuntimeError("min_fetch_dt cannot be greater than max_fetch_dt.")
        historical_before_date = now.date()
        repair_tail_days = max(0, int(repair_tail_days))
        checkpoint_every_contracts = max(0, int(checkpoint_every_contracts))
        empty_chunk_retry_passes = max(1, int(empty_chunk_retry_passes))
        empty_chunk_widen_days = max(0, int(empty_chunk_widen_days))
        compact_recent_days = max(1, int(compact_recent_days))
        side_imbalance_threshold = max(0.0, min(1.0, float(side_imbalance_threshold)))
        side_imbalance_min_total_rows = max(1, int(side_imbalance_min_total_rows))
        default_effective_provider = (
            "openchart"
            if (provider_mode == "openchart" or (provider_mode == "auto" and not upstox_enabled))
            else "upstox"
        )
        repair_start_floor = now - timedelta(days=repair_tail_days)
        absolute_backfill_floor = _subtract_trading_days(now, max(1, int(backfill_days)))
        if min_fetch_dt is not None:
            repair_start_floor = max(repair_start_floor, min_fetch_dt)
            absolute_backfill_floor = max(absolute_backfill_floor, min_fetch_dt)
        main_bootstrap_meta = {
            "rows_prepared": 0,
            "rows_inserted_new": 0,
            "rows_upserted_live": 0,
            "rows_total_main": int(conn.execute(f"SELECT COUNT(*) FROM {DB_TABLE_NAME}").fetchone()[0] or 0),
        }
        bootstrap_main_options_on_start = bool(
            UPSTOX_INTRADAY_SYNC_CONFIG.get("bootstrap_mirror_to_options_data_on_start", False)
        )
        if bool(mirror_to_options_data) and bool(bootstrap_main_options_on_start):
            bootstrap_from = now.date() - timedelta(days=max(1, int(backfill_days)))
            main_bootstrap_meta = _mirror_intraday_snapshot_from_table(
                conn=conn,
                min_date=bootstrap_from,
                symbols=priority_symbols,
            )

        due_df = _select_due_contracts(
            conn=conn,
            contracts=contracts,
            max_contracts_per_run=max_contracts_per_run,
            spot_map=spot_map,
        )
        if due_df.empty:
            intraday_compaction = _compact_intraday_recent_duplicates(
                conn=conn,
                lookback_days=compact_recent_days,
            )
            stage_rows_cleaned_end = _cleanup_sync_stage(
                conn=conn,
                max_age_hours=stage_cleanup_hours,
            )
            stage_rows_cleaned_total = int(stage_rows_cleaned_start + stage_rows_cleaned_end)
            total_intraday_rows = conn.execute(f"SELECT COUNT(*) FROM {INTRADAY_TABLE}").fetchone()[0]
            total_main_rows = conn.execute(f"SELECT COUNT(*) FROM {DB_TABLE_NAME}").fetchone()[0]
            checkpoint_status = "SKIPPED"
            checkpoint_ok_count = 0
            checkpoint_error_count = 0
            if checkpoint_every_contracts > 0:
                checkpoint_status = _checkpoint_db(conn)
                checkpoint_ok_count = 1 if checkpoint_status == "OK" else 0
                checkpoint_error_count = 0 if checkpoint_status == "OK" else 1
            parquet_mirror = _run_parquet_mirror_best_effort(
                conn=conn,
                force_full=bool(reset_intraday_state),
            )
            pending = _pending_sync_snapshot(
                conn=conn,
                contracts=contracts,
                now_ts=now,
                backfill_days=backfill_days,
            )
            return _finalize_sync_status({
                "ok": True,
                "contract_discovery_source": contract_discovery_source,
                "data_provider_requested": provider_mode,
                "data_provider_effective": default_effective_provider,
                "api_interval_used": api_interval,
                "aggregate_minutes": int(aggregate_minutes),
                "priority_symbols": priority_symbols,
                "priority_symbols_count": int(len(priority_symbols)),
                "contracts_discovered": len(contracts),
                "contracts_discovered_raw": int(contracts_before_live_filter),
                "contracts_live_filtered": int(max(0, contracts_before_live_filter - len(contracts))),
                "live_contract_filter_applied": bool(apply_live_contract_filter),
                "historical_source_tag": str(historical_source_tag or ""),
                "symbols_with_contracts_raw": symbols_with_contracts_raw,
                "symbols_without_contracts_raw": symbols_without_contracts_raw,
                "symbols_without_contracts_count_raw": int(len(symbols_without_contracts_raw)),
                "symbols_with_contracts_live": symbols_with_contracts_live,
                "symbols_without_contracts_live": symbols_without_contracts_live,
                "symbols_without_contracts_count_live": int(len(symbols_without_contracts_live)),
                "contracts_processed": 0,
                "rows_inserted": 0,
                "rows_input_raw": 0,
                "rows_clean": 0,
                "rows_dropped_filtered": 0,
                "insert_error_contracts": 0,
                "rows_total_intraday": int(total_intraday_rows or 0),
                "rows_total_main": int(total_main_rows or 0),
                "mirror_to_options_data": bool(mirror_to_options_data),
                "main_rows_bootstrap_prepared": int(main_bootstrap_meta.get("rows_prepared", 0) or 0),
                "main_rows_bootstrap_new": int(main_bootstrap_meta.get("rows_inserted_new", 0) or 0),
                "main_rows_bootstrap_upserted_live": int(main_bootstrap_meta.get("rows_upserted_live", 0) or 0),
                "main_rows_prepared_from_intraday": int(main_bootstrap_meta.get("rows_prepared", 0) or 0),
                "main_rows_inserted_new": int(main_bootstrap_meta.get("rows_inserted_new", 0) or 0),
                "main_rows_upserted_live": int(main_bootstrap_meta.get("rows_upserted_live", 0) or 0),
                "checkpoint_status": checkpoint_status,
                "checkpoint_ok_count": int(checkpoint_ok_count),
                "checkpoint_error_count": int(checkpoint_error_count),
                "checkpoint_errors": [] if checkpoint_status == "OK" else [str(checkpoint_status)],
                "provider_usage_upstox": 0,
                "provider_usage_openchart": 0,
                "repair_tail_days": int(repair_tail_days),
                "checkpoint_every_contracts": int(checkpoint_every_contracts),
                "empty_chunk_retry_passes": int(empty_chunk_retry_passes),
                "empty_chunk_widen_days": int(empty_chunk_widen_days),
                "empty_chunk_fallback_to_openchart": bool(empty_chunk_fallback_to_openchart),
                "status_counts": {
                    "synced": 0,
                    "up_to_date": 0,
                    "empty_chunk": 0,
                    "filtered": 0,
                    "error": 0,
                    "no_data": 0,
                },
                "empty_chunk_contracts": 0,
                "empty_chunk_recovered_contracts": 0,
                "empty_recovery_attempts_total": 0,
                "empty_recovery_provider_fallback_used": 0,
                "empty_recovery_window_widen_used": 0,
                "staging_cleanup_hours": int(stage_cleanup_hours),
                "staging_cleanup_rows_start": int(stage_rows_cleaned_start),
                "staging_cleanup_rows_end": int(stage_rows_cleaned_end),
                "staging_cleanup_rows_total": int(stage_rows_cleaned_total),
                "intraday_compaction": intraday_compaction,
                "intraday_compact_duplicate_groups": int(intraday_compaction.get("duplicate_groups", 0) or 0),
                "intraday_compact_rows_removed": int(intraday_compaction.get("rows_removed", 0) or 0),
                "reset_intraday_state": bool(reset_intraday_state),
                "confirm_destructive_ops": bool(confirm_destructive_ops),
                "reset_removed_intraday_rows": int(reset_removed_intraday),
                "reset_removed_state_rows": int(reset_removed_state),
                "removed_intraday_rows": int(removed_intraday),
                "removed_eod_rows": int(removed_eod),
                "pending_contracts": int(pending.get("pending_contracts", 0) or 0),
                "pending_symbols": int(pending.get("pending_symbols", 0) or 0),
                "max_pending_days": int(pending.get("max_pending_days", 0) or 0),
                "days_target": pending.get("days_target"),
                "days_completed_est": pending.get("days_completed_est"),
                "days_remaining_est": pending.get("days_remaining_est"),
                "days_completed_avg": pending.get("days_completed_avg"),
                "days_remaining_avg": pending.get("days_remaining_avg"),
                "days_progress_pct": pending.get("days_progress_pct"),
                "active_contracts": int(pending.get("active_contracts", 0) or 0),
                "up_to_date_contracts": int(pending.get("up_to_date_contracts", 0) or 0),
                "sync_completion_pct": float(pending.get("sync_completion_pct", 100.0)),
                "sync_completion_status": str(pending.get("sync_completion_status", "COMPLETE")),
                "sync_pending_message": str(pending.get("sync_pending_message", "")),
                "parquet_mirror": parquet_mirror,
                "parquet_mirror_ok": bool(parquet_mirror.get("ok", False)),
                "details": [],
            }, status_path=status_path, mirror_legacy=mirror_status_to_legacy)

        latest_map = _latest_contract_ts(conn, due_df)
        interval_step = _interval_step(interval if aggregate_minutes <= 1 else f"{aggregate_minutes}minute")
        underlying_cache: Dict[Tuple[str, datetime, datetime], Dict[datetime, float]] = {}

        # Keep the wide contract loop free of a long-lived writer connection.
        # Per-contract inserts/state writes use short-lived dedicated connections.
        with suppress(Exception):
            conn.close()
        conn = None

        total_inserted = 0
        total_main_prepared = int(main_bootstrap_meta.get("rows_prepared", 0) or 0)
        total_main_new = int(main_bootstrap_meta.get("rows_inserted_new", 0) or 0)
        total_main_upserted_live = int(main_bootstrap_meta.get("rows_upserted_live", 0) or 0)
        provider_usage = {"upstox": 0, "openchart": 0}
        total_rows_input = 0
        total_rows_clean = 0
        total_rows_dropped = 0
        total_insert_error_contracts = 0
        checkpoint_ok_count = 0
        checkpoint_error_count = 0
        contracts_since_checkpoint = 0
        checkpoint_errors: List[str] = []
        details: List[Dict[str, Any]] = []
        contracts_processed_count = 0
        run_started_monotonic = time.monotonic()
        max_runtime_sec = max(0, int(max_runtime_sec))
        timebox_stopped = False
        timebox_message = ""
        status_counts: Dict[str, int] = {
            "synced": 0,
            "up_to_date": 0,
            "empty_chunk": 0,
            "filtered": 0,
            "error": 0,
            "no_data": 0,
        }
        empty_chunk_recovered_contracts = 0
        empty_recovery_attempts_total = 0
        empty_recovery_provider_fallback_used = 0
        empty_recovery_window_widen_used = 0

        for _, r in due_df.iterrows():
            if max_runtime_sec > 0 and (time.monotonic() - run_started_monotonic) >= float(max_runtime_sec):
                timebox_stopped = True
                timebox_message = f"Stopped by max_runtime_sec={max_runtime_sec} to keep sync responsive."
                break
            contract = OptionContract(
                instrument_key=str(r["instrument_key"]),
                symbol=str(r["symbol"]).upper(),
                strike=float(r["strike"]),
                option_type=str(r["option_type"]).upper(),
                expiry_date=_parse_expiry(r["expiry_date"]) or now.date(),
                trading_symbol=str(r.get("trading_symbol", "") or ""),
            )
            prev_error_count = int(r.get("error_count", 0) or 0)
            contract_end = min(
                now,
                datetime.combine(contract.expiry_date, dtime(hour=15, minute=30)) + timedelta(days=1),
                max_fetch_dt if max_fetch_dt is not None else now,
            )

            last_state_ts = _to_dt(r.get("last_candle_ts"))
            last_db_ts = latest_map.get(contract.instrument_key)
            # Guard against stale/corrupt future state timestamps that can skip active contracts.
            if isinstance(last_state_ts, datetime):
                if last_state_ts > (now + timedelta(hours=12)):
                    last_state_ts = None
                elif isinstance(last_db_ts, datetime) and last_state_ts > (last_db_ts + timedelta(days=30)):
                    last_state_ts = last_db_ts
            latest_known = max([x for x in [last_state_ts, last_db_ts] if x is not None], default=None)
            if isinstance(latest_known, datetime) and latest_known > contract_end:
                latest_known = contract_end

            if latest_known is None:
                start_dt = absolute_backfill_floor
            else:
                start_dt = _canon_ts(latest_known) + interval_step
                if repair_tail_days > 0:
                    start_dt = min(start_dt, repair_start_floor)
                if start_dt < absolute_backfill_floor:
                    start_dt = absolute_backfill_floor

            if start_dt > contract_end:
                _save_sync_state(
                    conn=conn,
                    contract=contract,
                    last_candle_ts=latest_known,
                    status="up_to_date",
                    error_count=0,
                    last_error="",
                )
                details.append(
                    {
                        "instrument_key": contract.instrument_key,
                        "symbol": contract.symbol,
                        "status": "up_to_date",
                        "rows_inserted": 0,
                    }
                )
                status_counts["up_to_date"] = int(status_counts.get("up_to_date", 0) or 0) + 1
                contracts_since_checkpoint += 1
                if checkpoint_every_contracts > 0 and contracts_since_checkpoint >= checkpoint_every_contracts:
                    ck = _checkpoint_db(conn)
                    if ck == "OK":
                        checkpoint_ok_count += 1
                    else:
                        checkpoint_error_count += 1
                        if len(checkpoint_errors) < 5:
                            checkpoint_errors.append(str(ck))
                    contracts_since_checkpoint = 0
                continue

            contract_rows: List[Dict[str, Any]] = []
            fetch_error = ""
            total_candles = 0
            contract_sources: set[str] = set()
            contract_recovery_attempts = 0
            contract_recovery_used = False
            contract_recovery_provider_fallback = False
            contract_recovery_window_widen = False
            cycle_pending_contracts = int(max(0, len(due_df) - contracts_processed_count))
            _write_last_sync_status(
                {
                    "ok": True,
                    "sync_completion_status": "RUNNING",
                    "sync_pending_message": (
                        f"Running sync batch contract {contracts_processed_count + 1}/{int(len(due_df))}: "
                        f"{contract.symbol} {contract.option_type} {contract.expiry_date} {contract.strike:.0f}"
                    ),
                    "rows_inserted": int(total_inserted),
                    "contracts_processed": int(contracts_processed_count),
                    "contracts_discovered": int(len(contracts)),
                    "contracts_batch_total": int(len(due_df)),
                    "contracts_batch_processed": int(contracts_processed_count),
                    "priority_symbols_count": int(len(priority_symbols)),
                    "data_provider_effective": str(default_effective_provider),
                    "intraday_max_ts": None,
                    # During RUNNING heartbeat this is batch-local pending, not global DB pending.
                    "pending_contracts": int(cycle_pending_contracts),
                    "pending_contracts_cycle": int(cycle_pending_contracts),
                    "pending_contracts_scope": "current_batch",
                    "lock_skipped": False,
                    "lock_owner": "",
                },
                status_path=status_path,
                mirror_legacy=mirror_status_to_legacy,
            )

            for chunk_start, chunk_end in _iter_chunks(
                start_dt=start_dt,
                end_dt=contract_end,
                days_per_request=effective_days_per_request,
                step=interval_step,
            ):
                if max_runtime_sec > 0 and (time.monotonic() - run_started_monotonic) >= float(max_runtime_sec):
                    fetch_error = f"runtime_exceeded_max_runtime_sec={max_runtime_sec}"
                    timebox_stopped = True
                    timebox_message = f"Stopped by max_runtime_sec={max_runtime_sec} to keep sync responsive."
                    break
                candles, err, fetch_provider, recovery_diag = _fetch_chunk_with_recovery(
                    provider=provider_mode,
                    api_key=api_key,
                    access_token=access_token,
                    contract=contract,
                    upstox_interval=api_interval,
                    target_interval=interval,
                    chunk_start=chunk_start,
                    chunk_end=chunk_end,
                    max_retries=max_retries,
                    upstox_enabled=upstox_enabled,
                    empty_chunk_retry_passes=empty_chunk_retry_passes,
                    empty_chunk_widen_days=empty_chunk_widen_days,
                    empty_chunk_fallback_to_openchart=empty_chunk_fallback_to_openchart,
                )
                contract_recovery_attempts += int(recovery_diag.get("attempts", 0) or 0)
                if bool(recovery_diag.get("used_recovery", False)):
                    contract_recovery_used = True
                if bool(recovery_diag.get("used_provider_fallback", False)):
                    contract_recovery_provider_fallback = True
                if bool(recovery_diag.get("used_window_widen", False)):
                    contract_recovery_window_widen = True
                if err and (candles is None or len(candles) <= 0):
                    fetch_error = err or "Unknown provider error"
                    break
                if not candles:
                    continue
                if fetch_provider == "upstox" and aggregate_minutes > 1:
                    candles = _aggregate_candles(candles, minutes=aggregate_minutes)
                provider_usage[fetch_provider] = int(provider_usage.get(fetch_provider, 0) or 0) + 1
                contract_sources.add(str(fetch_provider))
                total_candles += len(candles)

                ukeys = underlying_keys.get(contract.symbol, []) or []
                if ukeys and upstox_enabled:
                    cache_key = (contract.symbol, chunk_start, chunk_end)
                    if cache_key not in underlying_cache:
                        underlying_cache[cache_key] = _load_underlying_map(
                            api_key=api_key,
                            access_token=access_token,
                            underlying_keys=ukeys,
                            interval=api_interval,
                            start_dt=chunk_start,
                            end_dt=chunk_end,
                            max_retries=max_retries,
                        )
                    u_map = underlying_cache.get(cache_key, {})
                else:
                    u_map = {}

                contract_rows.extend(
                    _build_option_rows(
                        contract=contract,
                        candles=candles,
                        underlying_map=u_map,
                        step=interval_step,
                        fallback_underlying=float(spot_map.get(contract.symbol, 0.0) or 0.0),
                        source=f"{fetch_provider}_api_{_interval_source_suffix(interval)}",
                        historical_source=str(historical_source_tag or "").strip(),
                        historical_before_date=historical_before_date,
                    )
                )

                if sleep_sec > 0:
                    time.sleep(float(sleep_sec))

            inserted_for_contract = 0
            last_saved_ts = latest_known
            status = "no_data"
            last_error = ""
            next_error_count = 0
            insert_meta: Dict[str, Any] = {
                "rows_input": int(len(contract_rows)),
                "rows_clean": 0,
                "rows_dropped_total": 0,
                "drop_breakdown": {},
            }
            mirrored_meta = {
                "rows_prepared": 0,
                "rows_inserted_new": 0,
                "rows_upserted_live": 0,
                "rows_total_main": 0,
            }

            if fetch_error:
                status = "error"
                next_error_count = prev_error_count + 1
                last_error = fetch_error
            else:
                inserted_for_contract, inserted_last_ts, insert_meta, insert_error = _insert_intraday_rows(conn, contract_rows)
                total_rows_input += int(insert_meta.get("rows_input", 0) or 0)
                total_rows_clean += int(insert_meta.get("rows_clean", 0) or 0)
                total_rows_dropped += int(insert_meta.get("rows_dropped_total", 0) or 0)
                if insert_error:
                    total_insert_error_contracts += 1
                    status = "error"
                    next_error_count = prev_error_count + 1
                    last_error = f"Insert failed: {insert_error}"
                else:
                    total_inserted += int(inserted_for_contract)
                    if bool(mirror_to_options_data) and contract_rows:
                        mirrored_meta = _mirror_intraday_rows_to_main_options(conn=conn, rows=contract_rows)
                        total_main_prepared += int(mirrored_meta.get("rows_prepared", 0) or 0)
                        total_main_new += int(mirrored_meta.get("rows_inserted_new", 0) or 0)
                        total_main_upserted_live += int(mirrored_meta.get("rows_upserted_live", 0) or 0)
                    if inserted_last_ts is not None:
                        last_saved_ts = inserted_last_ts
                    if inserted_for_contract > 0:
                        status = "synced"
                        next_error_count = 0
                    elif total_candles == 0:
                        status = "empty_chunk"
                        next_error_count = min(prev_error_count + 1, 50)
                        last_error = (
                            f"No candles returned (attempts={int(contract_recovery_attempts)}"
                            f", provider_fallback={bool(contract_recovery_provider_fallback)}"
                            f", window_widen={bool(contract_recovery_window_widen)})"
                        )
                    else:
                        status = "filtered"
                        next_error_count = 0
                        drop_breakdown = insert_meta.get("drop_breakdown", {}) or {}
                        last_error = (
                            f"Filtered rows: {int(insert_meta.get('rows_dropped_total', 0) or 0)}"
                            f"/{int(insert_meta.get('rows_input', 0) or 0)} "
                            f"{json.dumps(drop_breakdown, sort_keys=True)}"
                        )
                if status == "synced" and bool(contract_recovery_used):
                    empty_chunk_recovered_contracts += 1

            _save_sync_state(
                conn=None,
                contract=contract,
                last_candle_ts=last_saved_ts,
                status=status,
                error_count=next_error_count,
                last_error=last_error,
            )
            details.append(
                {
                    "instrument_key": contract.instrument_key,
                    "symbol": contract.symbol,
                    "option_type": contract.option_type,
                    "expiry_date": str(contract.expiry_date),
                    "fetch_provider": ",".join(sorted(contract_sources)) if contract_sources else default_effective_provider,
                    "fetch_start": str(start_dt),
                    "fetch_end": str(contract_end),
                    "repair_tail_days": int(repair_tail_days),
                    "empty_recovery_attempts": int(contract_recovery_attempts),
                    "empty_recovery_used": bool(contract_recovery_used),
                    "empty_recovery_provider_fallback": bool(contract_recovery_provider_fallback),
                    "empty_recovery_window_widen": bool(contract_recovery_window_widen),
                    "status": status,
                    "rows_inserted": int(inserted_for_contract),
                    "main_rows_prepared": int(mirrored_meta.get("rows_prepared", 0) or 0),
                    "main_rows_inserted_new": int(mirrored_meta.get("rows_inserted_new", 0) or 0),
                    "main_rows_upserted_live": int(mirrored_meta.get("rows_upserted_live", 0) or 0),
                    "candles_fetched": int(total_candles),
                    "rows_input_raw": int(insert_meta.get("rows_input", 0) or 0),
                    "rows_clean": int(insert_meta.get("rows_clean", 0) or 0),
                    "rows_dropped_filtered": int(insert_meta.get("rows_dropped_total", 0) or 0),
                    "drop_breakdown": insert_meta.get("drop_breakdown", {}) or {},
                    "error": last_error,
                }
            )
            status_counts[status] = int(status_counts.get(status, 0) or 0) + 1
            contracts_processed_count += 1
            empty_recovery_attempts_total += int(contract_recovery_attempts)
            if bool(contract_recovery_provider_fallback):
                empty_recovery_provider_fallback_used += 1
            if bool(contract_recovery_window_widen):
                empty_recovery_window_widen_used += 1
            contracts_since_checkpoint += 1
            if checkpoint_every_contracts > 0 and contracts_since_checkpoint >= checkpoint_every_contracts:
                ck = _checkpoint_db(conn)
                if ck == "OK":
                    checkpoint_ok_count += 1
                else:
                    checkpoint_error_count += 1
                    if len(checkpoint_errors) < 5:
                        checkpoint_errors.append(str(ck))
                contracts_since_checkpoint = 0

        conn = _connect_duckdb_rw(
            db_path=Path(DB_PATH),
            max_attempts=3,
            wait_sec=0.75,
        )
        _ensure_intraday_table(conn)
        _ensure_sync_stage_table(conn)
        _ensure_state_table(conn)
        if mirror_to_options_data or wipe_options_data:
            _ensure_options_table(conn)
        intraday_compaction = _compact_intraday_recent_duplicates(
            conn=conn,
            lookback_days=compact_recent_days,
        )
        stage_rows_cleaned_end = _cleanup_sync_stage(
            conn=conn,
            max_age_hours=stage_cleanup_hours,
        )
        stage_rows_cleaned_total = int(stage_rows_cleaned_start + stage_rows_cleaned_end)

        total_intraday_rows = conn.execute(f"SELECT COUNT(*) FROM {INTRADAY_TABLE}").fetchone()[0]
        total_main_rows = conn.execute(f"SELECT COUNT(*) FROM {DB_TABLE_NAME}").fetchone()[0]
        minmax = conn.execute(f"SELECT MIN(ts), MAX(ts) FROM {INTRADAY_TABLE}").fetchone()
        checkpoint_status = "SKIPPED"
        if checkpoint_every_contracts > 0:
            checkpoint_status = _checkpoint_db(conn)
            if checkpoint_status == "OK":
                checkpoint_ok_count += 1
            else:
                checkpoint_error_count += 1
                if len(checkpoint_errors) < 5:
                    checkpoint_errors.append(str(checkpoint_status))
        parquet_mirror = _run_parquet_mirror_best_effort(
            conn=conn,
            force_full=bool(reset_intraday_state),
        )
        pending = _pending_sync_snapshot(
            conn=conn,
            contracts=contracts,
            now_ts=now,
            backfill_days=backfill_days,
        )
        processed_symbols = sorted({str(d.get("symbol", "")).upper() for d in details if str(d.get("symbol", "")).strip()})
        # Post-fetch CE/PE balance validation (per symbol+expiry).
        side_balance: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for d in details:
            sym = str(d.get("symbol", "") or "").upper().strip()
            exp = str(d.get("expiry_date", "") or "").strip()
            side = str(d.get("option_type", "") or "").upper().strip()
            if not sym or not exp or side not in {"CE", "PE"}:
                continue
            key = (sym, exp)
            rec = side_balance.get(key)
            if rec is None:
                rec = {
                    "symbol": sym,
                    "expiry_date": exp,
                    "ce_rows": 0,
                    "pe_rows": 0,
                }
                side_balance[key] = rec
            rows_ins = int(d.get("rows_inserted", 0) or 0)
            if side == "CE":
                rec["ce_rows"] = int(rec["ce_rows"]) + rows_ins
            else:
                rec["pe_rows"] = int(rec["pe_rows"]) + rows_ins

        imbalance_threshold = float(side_imbalance_threshold)
        imbalance_min_total_rows = int(side_imbalance_min_total_rows)
        side_imbalance_warnings: List[Dict[str, Any]] = []
        side_imbalance_suppressed_low_rows = 0
        side_imbalance_candidates = 0
        for rec in side_balance.values():
            ce_rows = int(rec.get("ce_rows", 0) or 0)
            pe_rows = int(rec.get("pe_rows", 0) or 0)
            total_rows = ce_rows + pe_rows
            big = max(ce_rows, pe_rows)
            small = min(ce_rows, pe_rows)
            ratio = (float(small) / float(big)) if big > 0 else 0.0
            rec["balance_ratio"] = float(ratio)
            rec["total_rows"] = int(total_rows)
            if big > 0 and ratio < float(imbalance_threshold):
                side_imbalance_candidates += 1
                warn = {
                    "symbol": str(rec.get("symbol", "")),
                    "expiry_date": str(rec.get("expiry_date", "")),
                    "ce_rows": ce_rows,
                    "pe_rows": pe_rows,
                    "total_rows": int(total_rows),
                    "balance_ratio": float(ratio),
                }
                if total_rows < int(imbalance_min_total_rows):
                    side_imbalance_suppressed_low_rows += 1
                    continue
                side_imbalance_warnings.append(warn)
                print(
                    f"[sync][warn] CE/PE imbalance {warn['symbol']} {warn['expiry_date']} "
                    f"ce_rows={ce_rows} pe_rows={pe_rows} total_rows={total_rows} ratio={ratio:.3f}"
                )

        up_count = int(provider_usage.get("upstox", 0) or 0)
        oc_count = int(provider_usage.get("openchart", 0) or 0)
        if up_count > 0 and oc_count > 0:
            effective_provider = "mixed"
        elif oc_count > 0:
            effective_provider = "openchart"
        elif up_count > 0:
            effective_provider = "upstox"
        else:
            effective_provider = default_effective_provider
        return _finalize_sync_status({
            "ok": True,
            "contract_discovery_source": contract_discovery_source,
            "data_provider_requested": provider_mode,
            "data_provider_effective": effective_provider,
            "api_interval_used": api_interval,
            "aggregate_minutes": int(aggregate_minutes),
            "priority_symbols": priority_symbols,
            "priority_symbols_count": int(len(priority_symbols)),
            "contracts_discovered": len(contracts),
            "contracts_discovered_raw": int(contracts_before_live_filter),
            "contracts_live_filtered": int(max(0, contracts_before_live_filter - len(contracts))),
            "live_contract_filter_applied": bool(apply_live_contract_filter),
            "historical_source_tag": str(historical_source_tag or ""),
            "symbols_with_contracts_raw": symbols_with_contracts_raw,
            "symbols_without_contracts_raw": symbols_without_contracts_raw,
            "symbols_without_contracts_count_raw": int(len(symbols_without_contracts_raw)),
            "symbols_with_contracts_live": symbols_with_contracts_live,
            "symbols_without_contracts_live": symbols_without_contracts_live,
            "symbols_without_contracts_count_live": int(len(symbols_without_contracts_live)),
            "contracts_processed": int(contracts_processed_count),
            "symbols_processed": int(len(processed_symbols)),
            "processed_symbols": processed_symbols,
            "rows_inserted": int(total_inserted),
            "rows_input_raw": int(total_rows_input),
            "rows_clean": int(total_rows_clean),
            "rows_dropped_filtered": int(total_rows_dropped),
            "insert_error_contracts": int(total_insert_error_contracts),
            "rows_total_intraday": int(total_intraday_rows or 0),
            "rows_total_main": int(total_main_rows or 0),
            "mirror_to_options_data": bool(mirror_to_options_data),
            "main_rows_bootstrap_prepared": int(main_bootstrap_meta.get("rows_prepared", 0) or 0),
            "main_rows_bootstrap_new": int(main_bootstrap_meta.get("rows_inserted_new", 0) or 0),
            "main_rows_bootstrap_upserted_live": int(main_bootstrap_meta.get("rows_upserted_live", 0) or 0),
            "main_rows_prepared_from_intraday": int(total_main_prepared),
            "main_rows_inserted_new": int(total_main_new),
            "main_rows_upserted_live": int(total_main_upserted_live),
            "checkpoint_status": checkpoint_status,
            "checkpoint_ok_count": int(checkpoint_ok_count),
            "checkpoint_error_count": int(checkpoint_error_count),
            "checkpoint_errors": checkpoint_errors,
            "provider_usage_upstox": up_count,
            "provider_usage_openchart": oc_count,
            "repair_tail_days": int(repair_tail_days),
            "checkpoint_every_contracts": int(checkpoint_every_contracts),
            "empty_chunk_retry_passes": int(empty_chunk_retry_passes),
            "empty_chunk_widen_days": int(empty_chunk_widen_days),
            "empty_chunk_fallback_to_openchart": bool(empty_chunk_fallback_to_openchart),
            "status_counts": status_counts,
            "empty_chunk_contracts": int(status_counts.get("empty_chunk", 0) or 0),
            "empty_chunk_recovered_contracts": int(empty_chunk_recovered_contracts),
            "empty_recovery_attempts_total": int(empty_recovery_attempts_total),
            "empty_recovery_provider_fallback_used": int(empty_recovery_provider_fallback_used),
            "empty_recovery_window_widen_used": int(empty_recovery_window_widen_used),
            "staging_cleanup_hours": int(stage_cleanup_hours),
            "staging_cleanup_rows_start": int(stage_rows_cleaned_start),
            "staging_cleanup_rows_end": int(stage_rows_cleaned_end),
            "staging_cleanup_rows_total": int(stage_rows_cleaned_total),
            "intraday_compaction": intraday_compaction,
            "intraday_compact_duplicate_groups": int(intraday_compaction.get("duplicate_groups", 0) or 0),
            "intraday_compact_rows_removed": int(intraday_compaction.get("rows_removed", 0) or 0),
            "reset_intraday_state": bool(reset_intraday_state),
            "confirm_destructive_ops": bool(confirm_destructive_ops),
            "reset_removed_intraday_rows": int(reset_removed_intraday),
            "reset_removed_state_rows": int(reset_removed_state),
            "intraday_min_ts": str(minmax[0]) if minmax and minmax[0] else None,
            "intraday_max_ts": str(minmax[1]) if minmax and minmax[1] else None,
            "removed_intraday_rows": int(removed_intraday),
            "removed_eod_rows": int(removed_eod),
            "pending_contracts": int(pending.get("pending_contracts", 0) or 0),
            "pending_symbols": int(pending.get("pending_symbols", 0) or 0),
            "max_pending_days": int(pending.get("max_pending_days", 0) or 0),
            "days_target": pending.get("days_target"),
            "days_completed_est": pending.get("days_completed_est"),
            "days_remaining_est": pending.get("days_remaining_est"),
            "days_completed_avg": pending.get("days_completed_avg"),
            "days_remaining_avg": pending.get("days_remaining_avg"),
            "days_progress_pct": pending.get("days_progress_pct"),
            "active_contracts": int(pending.get("active_contracts", 0) or 0),
            "up_to_date_contracts": int(pending.get("up_to_date_contracts", 0) or 0),
            "sync_completion_pct": float(pending.get("sync_completion_pct", 100.0)),
            "sync_completion_status": (
                "PENDING"
                if bool(timebox_stopped)
                else str(pending.get("sync_completion_status", "COMPLETE"))
            ),
            "sync_pending_message": str(pending.get("sync_pending_message", "")),
            "timebox_stopped": bool(timebox_stopped),
            "timebox_message": str(timebox_message),
            "side_balance_pairs_checked": int(len(side_balance)),
            "side_imbalance_threshold": float(imbalance_threshold),
            "side_imbalance_min_total_rows": int(imbalance_min_total_rows),
            "side_imbalance_candidates": int(side_imbalance_candidates),
            "side_imbalance_suppressed_low_rows": int(side_imbalance_suppressed_low_rows),
            "side_imbalance_warning_count": int(len(side_imbalance_warnings)),
            "side_imbalance_warnings": side_imbalance_warnings,
            "parquet_mirror": parquet_mirror,
            "parquet_mirror_ok": bool(parquet_mirror.get("ok", False)),
            "details": details,
        }, status_path=status_path, mirror_legacy=mirror_status_to_legacy)
    except Exception as e:
        _write_last_sync_status({
            "ok": False,
            "sync_completion_status": "ERROR",
            "sync_pending_message": str(e),
            "rows_inserted": 0,
            "contracts_processed": 0,
            "contracts_discovered": 0,
            "priority_symbols_count": int(len(priority_symbols) if isinstance(priority_symbols, list) else 0),
            "data_provider_effective": str(provider_mode or ""),
            "intraday_max_ts": None,
            "pending_contracts": 0,
            "lock_skipped": False,
            "error_type": type(e).__name__,
            "error": str(e),
        }, status_path=status_path, mirror_legacy=mirror_status_to_legacy)
        raise
    finally:
        if conn is not None:
            with suppress(Exception):
                conn.close()
        _release_sync_process_lock(lock_fh)


def _parse_symbols_arg(raw: str) -> List[str]:
    if not raw:
        return []
    return _dedup_symbols([x.strip() for x in str(raw).split(",") if x.strip()])


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Upstox 15m option candles into DuckDB intraday table.")
    parser.add_argument(
        "--backfill-days",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("backfill_days", 180)),
        help=f"Backfill days for new contracts (default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('backfill_days', 180))}).",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default=str(UPSTOX_INTRADAY_SYNC_CONFIG.get("interval", "15minute")),
        help=f"Upstox candle interval (default: {str(UPSTOX_INTRADAY_SYNC_CONFIG.get('interval', '15minute'))}).",
    )
    parser.add_argument(
        "--days-per-request",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("days_per_request", 30)),
        help=f"Date chunk days per API request (default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('days_per_request', 30))}).",
    )
    parser.add_argument(
        "--max-contracts-per-run",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_contracts_per_run", 120)),
        help=f"Max contracts synced per run (default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('max_contracts_per_run', 120))}).",
    )
    parser.add_argument(
        "--max-future-expiry-days",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_future_expiry_days", 120)),
        help=f"Contract expiry horizon to include (default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('max_future_expiry_days', 120))}).",
    )
    parser.add_argument(
        "--sleep-sec",
        type=float,
        default=float(UPSTOX_INTRADAY_SYNC_CONFIG.get("sleep_sec", 0.10)),
        help=f"Sleep between API chunks in seconds (default: {float(UPSTOX_INTRADAY_SYNC_CONFIG.get('sleep_sec', 0.10)):.2f}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_retries", 2)),
        help=f"Retries per chunk call (default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('max_retries', 2))}).",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["upstox", "openchart", "auto"],
        default=str(UPSTOX_INTRADAY_SYNC_CONFIG.get("data_provider", "upstox")),
        help=f"Historical candle provider (default: {str(UPSTOX_INTRADAY_SYNC_CONFIG.get('data_provider', 'upstox'))}).",
    )
    parser.add_argument(
        "--disable-live-contract-filter",
        action="store_true",
        help="Disable live-focused contract filtering (nearest expiry / limited strikes) for broader historical archive runs.",
    )
    parser.add_argument(
        "--adaptive-strike-cap-enabled",
        action=argparse.BooleanOptionalAction,
        default=bool(UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_enabled", True)),
        help="Enable adaptive strike breadth expansion on fast spot moves (default: enabled).",
    )
    parser.add_argument(
        "--adaptive-strike-cap-move-pct",
        type=float,
        default=float(UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_move_pct", 1.0)),
        help=(
            "Spot move %% trigger inside adaptive window to expand strike breadth "
            f"(default: {float(UPSTOX_INTRADAY_SYNC_CONFIG.get('adaptive_strike_cap_move_pct', 1.0)):.2f})."
        ),
    )
    parser.add_argument(
        "--adaptive-strike-cap-move-window-sec",
        type=float,
        default=float(UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_move_window_sec", 900.0)),
        help=(
            "Window in seconds to measure fast move for adaptive strike expansion "
            f"(default: {float(UPSTOX_INTRADAY_SYNC_CONFIG.get('adaptive_strike_cap_move_window_sec', 900.0)):.0f})."
        ),
    )
    parser.add_argument(
        "--adaptive-strike-cap-hold-sec",
        type=float,
        default=float(UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_hold_sec", 900.0)),
        help=(
            "Hold expanded strike breadth for this many seconds after trigger "
            f"(default: {float(UPSTOX_INTRADAY_SYNC_CONFIG.get('adaptive_strike_cap_hold_sec', 900.0)):.0f})."
        ),
    )
    parser.add_argument(
        "--adaptive-strike-cap-index-high",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_index_high", 9)),
        help=(
            "Target high strike count per side for index symbols during fast-move mode "
            f"(default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('adaptive_strike_cap_index_high', 9))})."
        ),
    )
    parser.add_argument(
        "--adaptive-strike-cap-stock-high",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("adaptive_strike_cap_stock_high", 8)),
        help=(
            "Target high strike count per side for stock symbols during fast-move mode "
            f"(default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('adaptive_strike_cap_stock_high', 8))})."
        ),
    )
    parser.add_argument(
        "--historical-source-tag",
        type=str,
        default=str(UPSTOX_INTRADAY_SYNC_CONFIG.get("historical_source_tag", "") or ""),
        help="Optional source tag applied only to rows older than today, for example upstox_api_15m_archive.",
    )
    parser.add_argument(
        "--repair-tail-days",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("repair_tail_days", 7)),
        help=f"Always re-fetch this many recent days per contract to auto-heal missing rows (default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('repair_tail_days', 7))}).",
    )
    parser.add_argument(
        "--checkpoint-every-contracts",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("checkpoint_every_contracts", 0)),
        help=f"Run DuckDB CHECKPOINT after N contracts (0 disables automatic checkpointing; default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('checkpoint_every_contracts', 0))}).",
    )
    parser.add_argument(
        "--empty-chunk-retry-passes",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("empty_chunk_retry_passes", 2)),
        help=f"Extra retry passes for empty/partial chunk responses (default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('empty_chunk_retry_passes', 2))}).",
    )
    parser.add_argument(
        "--empty-chunk-widen-days",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("empty_chunk_widen_days", 1)),
        help=f"On empty chunk, widen fetch window by +/-N days for recovery (default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('empty_chunk_widen_days', 1))}).",
    )
    parser.add_argument(
        "--disable-empty-chunk-openchart-fallback",
        action="store_true",
        help="Disable provider fallback to OpenChart when chunk returns empty.",
    )
    parser.add_argument(
        "--stage-cleanup-hours",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("stage_cleanup_hours", 8)),
        help=f"Delete stale rows from sync staging table older than N hours (default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('stage_cleanup_hours', 8))}).",
    )
    parser.add_argument(
        "--compact-recent-days",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("compact_recent_days", 21)),
        help=f"Compact recent intraday window to remove accidental duplicates (default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('compact_recent_days', 21))}).",
    )
    parser.add_argument(
        "--max-runtime-sec",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_runtime_sec", 900)),
        help=f"Per-cycle runtime ceiling in seconds (default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('max_runtime_sec', 900))}).",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("cycles", 2000)),
        help=f"Number of sync cycles to run sequentially (default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('cycles', 2000))}).",
    )
    parser.add_argument(
        "--pause-between-cycles",
        type=float,
        default=float(UPSTOX_INTRADAY_SYNC_CONFIG.get("pause_between_cycles", 1.0)),
        help=f"Pause seconds between sync cycles (default: {float(UPSTOX_INTRADAY_SYNC_CONFIG.get('pause_between_cycles', 1.0)):.1f}).",
    )
    parser.add_argument(
        "--side-imbalance-threshold",
        type=float,
        default=float(UPSTOX_INTRADAY_SYNC_CONFIG.get("side_imbalance_threshold", 0.30)),
        help=(
            "Warn when CE/PE row balance ratio (min/max) drops below this value "
            f"(default: {float(UPSTOX_INTRADAY_SYNC_CONFIG.get('side_imbalance_threshold', 0.30)):.2f})."
        ),
    )
    parser.add_argument(
        "--side-imbalance-min-total-rows",
        type=int,
        default=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("side_imbalance_min_total_rows", 40)),
        help=(
            "Minimum CE+PE rows for a symbol+expiry before emitting imbalance warning "
            f"(default: {int(UPSTOX_INTRADAY_SYNC_CONFIG.get('side_imbalance_min_total_rows', 40))})."
        ),
    )
    parser.add_argument("--symbols", type=str, default="", help="Comma-separated symbols override (example: NIFTY,BANKNIFTY,RELIANCE).")
    parser.add_argument(
        "--prune-non-priority-intraday",
        action="store_true",
        help="Delete intraday rows for symbols outside current priority list.",
    )
    parser.add_argument(
        "--wipe-options-data",
        action="store_true",
        help="Delete all rows from options_data table (destructive).",
    )
    parser.add_argument(
        "--no-mirror-main-options",
        action="store_true",
        help="Disable intraday daily snapshot mirror into options_data.",
    )
    parser.add_argument(
        "--reset-intraday-state",
        action="store_true",
        help="Start fresh: clears intraday_options_data and upstox_intraday_sync_state before syncing.",
    )
    parser.add_argument(
        "--confirm-destructive",
        action="store_true",
        help="Required for destructive operations (--reset-intraday-state / --prune-non-priority-intraday / --wipe-options-data).",
    )
    parser.add_argument(
        "--status-file",
        type=str,
        default=str(LAST_SYNC_STATUS_PATH),
        help=f"Heartbeat/status JSON path (default: {LAST_SYNC_STATUS_PATH}).",
    )
    parser.add_argument(
        "--mirror-status-to-legacy",
        action="store_true",
        help="Also mirror sync heartbeat into the legacy data/last_sync_status.json path.",
    )
    args = parser.parse_args()

    try:
        _enforce_duckdb_runtime_guard()
        destructive_requested = bool(
            args.reset_intraday_state or args.prune_non_priority_intraday or args.wipe_options_data
        )
        if destructive_requested and not bool(args.confirm_destructive):
            raise RuntimeError(
                "Destructive flags are blocked unless --confirm-destructive is set."
            )

        cycles = max(1, int(args.cycles))
        pause_sec = max(0.0, float(args.pause_between_cycles))
        cycle_summaries: List[Dict[str, Any]] = []
        agg_rows_inserted = 0
        agg_contracts = 0
        final_summary: Dict[str, Any] = {}

        for i in range(cycles):
            summary = sync_upstox_intraday_15m(
                backfill_days=max(1, int(args.backfill_days)),
                interval=str(args.interval),
                days_per_request=max(1, int(args.days_per_request)),
                max_contracts_per_run=max(1, int(args.max_contracts_per_run)),
                max_future_expiry_days=max(15, int(args.max_future_expiry_days)),
                sleep_sec=max(0.0, float(args.sleep_sec)),
                max_retries=max(0, int(args.max_retries)),
                symbols=_parse_symbols_arg(args.symbols),
                prune_non_priority_intraday=bool(args.prune_non_priority_intraday),
                wipe_options_data=bool(args.wipe_options_data) if i == 0 else False,
                mirror_to_options_data=not bool(args.no_mirror_main_options),
                repair_tail_days=max(0, int(args.repair_tail_days)),
                checkpoint_every_contracts=max(0, int(args.checkpoint_every_contracts)),
                empty_chunk_retry_passes=max(1, int(args.empty_chunk_retry_passes)),
                empty_chunk_widen_days=max(0, int(args.empty_chunk_widen_days)),
                empty_chunk_fallback_to_openchart=not bool(args.disable_empty_chunk_openchart_fallback),
                stage_cleanup_hours=max(1, int(args.stage_cleanup_hours)),
                compact_recent_days=max(1, int(args.compact_recent_days)),
                max_runtime_sec=max(0, int(args.max_runtime_sec)),
                data_provider=str(args.provider),
                apply_live_contract_filter=not bool(args.disable_live_contract_filter),
                adaptive_strike_cap_enabled=bool(args.adaptive_strike_cap_enabled),
                adaptive_strike_cap_move_pct=max(0.1, float(args.adaptive_strike_cap_move_pct)),
                adaptive_strike_cap_move_window_sec=max(30.0, float(args.adaptive_strike_cap_move_window_sec)),
                adaptive_strike_cap_hold_sec=max(60.0, float(args.adaptive_strike_cap_hold_sec)),
                adaptive_strike_cap_index_high=max(1, int(args.adaptive_strike_cap_index_high)),
                adaptive_strike_cap_stock_high=max(1, int(args.adaptive_strike_cap_stock_high)),
                historical_source_tag=str(args.historical_source_tag or ""),
                side_imbalance_threshold=max(0.0, min(1.0, float(args.side_imbalance_threshold))),
                side_imbalance_min_total_rows=max(1, int(args.side_imbalance_min_total_rows)),
                reset_intraday_state=bool(args.reset_intraday_state) if i == 0 else False,
                confirm_destructive_ops=bool(args.confirm_destructive),
                status_path=Path(str(args.status_file)).expanduser() if str(args.status_file or "").strip() else None,
                mirror_status_to_legacy=bool(args.mirror_status_to_legacy),
            )
            cycle_summaries.append(summary)
            agg_rows_inserted += int(summary.get("rows_inserted", 0) or 0)
            agg_contracts += int(summary.get("contracts_processed", 0) or 0)
            final_summary = summary

            # Stop early once target window is fully covered.
            completion = str(summary.get("sync_completion_status", "") or "").strip().upper()
            pending_contracts = int(summary.get("pending_contracts", 0) or 0)
            if completion == "COMPLETE" and pending_contracts <= 0:
                break

            if int(summary.get("contracts_processed", 0) or 0) <= 0:
                break
            if i < cycles - 1 and pause_sec > 0:
                time.sleep(pause_sec)

        output = dict(final_summary or {})
        output["cycles_requested"] = cycles
        output["cycles_run"] = len(cycle_summaries)
        output["rows_inserted_total"] = int(agg_rows_inserted)
        output["contracts_processed_total"] = int(agg_contracts)
        if len(cycle_summaries) > 1:
            output["cycle_summaries"] = cycle_summaries
        print(json.dumps(output, indent=2, default=str))
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e)}, indent=2, default=str))
        sys.exit(1)


if __name__ == "__main__":
    main()
