#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import duckdb
import requests


ROOT = Path(__file__).resolve().parent
CFG_PATH = ROOT / "data" / "live_gateway_config.json"
TOK_PATH = ROOT / "data" / "mstock_tokens_cache.json"
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOGS_DIR = ROOT / "logs"
IST = timezone(timedelta(hours=5, minutes=30))
LIVE_BASE_URL = "https://api.dhan.co/v2"


INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX", "BANKEX"}
BSE_INDEX_SYMBOLS = {"SENSEX", "BANKEX"}

SYMBOL_ALIASES: Dict[str, Sequence[str]] = {
    "NIFTY": ("NIFTY", "NIFTY50"),
    "BANKNIFTY": ("BANKNIFTY", "NIFTYBANK"),
    "FINNIFTY": ("FINNIFTY", "NIFTYFINSERVICE"),
    "MIDCPNIFTY": ("MIDCPNIFTY", "NIFTYMIDSELECT"),
    "SENSEX": ("SENSEX", "BSX", "BSESENSEX"),
    "BANKEX": ("BANKEX", "BSEBANKEX"),
}


@dataclass(frozen=True)
class Contract:
    symbol: str
    strike: float
    option_type: str
    expiry_date: date
    expiry_flag: str
    security_id: int
    instrument: str
    exchange_segment: str


@dataclass(frozen=True)
class UnderlyingRef:
    symbol: str
    exchange_segment: str
    security_id: int
    instrument: str


def _norm(v: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(v or "").upper())


def _safe_json(path: Path) -> Dict[str, Any]:
    try:
        if not path.exists():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _decode_jwt_payload(token: str) -> Dict[str, Any]:
    t = str(token or "").strip()
    parts = t.split(".")
    if len(parts) != 3:
        return {}
    payload = parts[1] + ("=" * ((4 - len(parts[1]) % 4) % 4))
    try:
        raw = base64.urlsafe_b64decode(payload.encode("utf-8"))
        obj = json.loads(raw.decode("utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _candidate_tokens(cfg: Dict[str, Any], tok: Dict[str, Any], explicit_token: str) -> List[str]:
    out: List[str] = []
    cands = [
        explicit_token,
        str(((cfg.get("dhan") or {}) if isinstance(cfg.get("dhan"), dict) else {}).get("access_token", "") or ""),
        str(((cfg.get("dhan") or {}) if isinstance(cfg.get("dhan"), dict) else {}).get("postback_url", "") or ""),
        str(tok.get("dhan_access_token", "") or ""),
    ]
    seen: set[str] = set()
    for c in cands:
        t = str(c or "").strip()
        if not t or t in seen:
            continue
        if t.count(".") != 2:
            continue
        seen.add(t)
        out.append(t)
    return out


def _candidate_client_ids(cfg: Dict[str, Any], tok: Dict[str, Any], explicit_client_id: str) -> List[str]:
    out: List[str] = []
    cands = [
        explicit_client_id,
        str(((cfg.get("dhan") or {}) if isinstance(cfg.get("dhan"), dict) else {}).get("client_id", "") or ""),
        str(tok.get("dhan_client_id", "") or ""),
    ]
    seen: set[str] = set()
    for c in cands:
        cid = str(c or "").strip()
        if not cid or cid in seen:
            continue
        seen.add(cid)
        out.append(cid)
    return out


def _resolve_base_url(cfg: Dict[str, Any], tok: Dict[str, Any], explicit_base: str) -> str:
    cands = [
        str(explicit_base or "").strip(),
        str(((cfg.get("dhan") or {}) if isinstance(cfg.get("dhan"), dict) else {}).get("api_base_url", "") or ""),
        str(tok.get("dhan_api_base_url", "") or ""),
    ]
    for c in cands:
        u = str(c or "").strip()
        if u.startswith("http://") or u.startswith("https://"):
            return u.rstrip("/")
    return LIVE_BASE_URL


def _validate_session(
    *,
    base_url: str,
    tokens: Sequence[str],
    client_ids: Sequence[str],
    timeout_sec: float,
) -> Tuple[str, str, Dict[str, Any]]:
    sess = requests.Session()
    for token in tokens:
        payload = _decode_jwt_payload(token)
        cid_from_token = str(payload.get("dhanClientId") or "").strip()
        cids = [cid_from_token] + [c for c in client_ids if c and c != cid_from_token]
        tried: set[str] = set()
        for cid in cids:
            cid = str(cid or "").strip()
            if not cid or cid in tried:
                continue
            tried.add(cid)
            try:
                resp = sess.get(
                    f"{base_url}/profile",
                    headers={"access-token": token, "client-id": cid},
                    timeout=timeout_sec,
                )
            except Exception:
                continue
            if int(resp.status_code) != 200:
                continue
            try:
                obj = resp.json() if resp.content else {}
            except Exception:
                obj = {}
            if not isinstance(obj, dict):
                continue
            server_cid = str(obj.get("dhanClientId") or "").strip()
            if server_cid and server_cid != cid:
                continue
            return token, cid, obj
    raise RuntimeError("No valid Dhan live token/client-id pair found in args/config.")


def _fetch_csv_rows(
    *,
    session: requests.Session,
    base_url: str,
    token: str,
    client_id: str,
    segment: str,
    timeout_sec: float,
) -> List[Dict[str, str]]:
    resp = session.get(
        f"{base_url}/instrument/{segment}",
        headers={"access-token": token, "client-id": client_id},
        timeout=timeout_sec,
        allow_redirects=True,
    )
    if int(resp.status_code) != 200:
        raise RuntimeError(f"instrument/{segment} failed: HTTP {resp.status_code}")
    rd = csv.DictReader(io.StringIO(resp.text))
    out = [dict(r) for r in rd if isinstance(r, dict)]
    if not out:
        raise RuntimeError(f"instrument/{segment} empty")
    return out


def _build_underlying_security_map(
    *,
    idx_rows: Sequence[Dict[str, str]],
    eq_rows: Sequence[Dict[str, str]],
    symbols: Sequence[str],
) -> Dict[str, UnderlyingRef]:
    need = [str(s).upper().strip() for s in symbols if str(s).strip()]
    want = set(need)

    def _scan(rows: Sequence[Dict[str, str]], seg: str) -> Dict[str, UnderlyingRef]:
        out: Dict[str, UnderlyingRef] = {}
        for sym in need:
            aliases = {_norm(sym)}
            for a in SYMBOL_ALIASES.get(sym, ()):
                aliases.add(_norm(a))
            best_ref: Optional[UnderlyingRef] = None
            for r in rows:
                sid = str(r.get("SECURITY_ID") or "").strip()
                if not sid.isdigit():
                    continue
                pool = {
                    _norm(r.get("UNDERLYING_SYMBOL")),
                    _norm(r.get("SYMBOL_NAME")),
                    _norm(r.get("DISPLAY_NAME")),
                }
                if aliases.intersection(pool):
                    inst = str(r.get("INSTRUMENT") or "").upper().strip()
                    if not inst:
                        inst = "INDEX" if seg == "IDX_I" else "EQUITY"
                    best_ref = UnderlyingRef(
                        symbol=sym,
                        exchange_segment=seg,
                        security_id=int(sid),
                        instrument=inst,
                    )
                    break
            if best_ref is not None:
                out[sym] = best_ref
        return out

    idx_map = _scan(idx_rows, "IDX_I")
    eq_map = _scan(eq_rows, "NSE_EQ")
    out: Dict[str, UnderlyingRef] = {}
    for sym in sorted(want):
        if sym in INDEX_SYMBOLS and sym in idx_map:
            out[sym] = idx_map[sym]
        elif sym in eq_map:
            out[sym] = eq_map[sym]
    return out


def _fetch_spot_prices(
    *,
    session: requests.Session,
    base_url: str,
    token: str,
    client_id: str,
    symbol_to_underlying: Dict[str, UnderlyingRef],
    timeout_sec: float,
) -> Dict[str, float]:
    seg_payload: Dict[str, List[int]] = {}
    for _sym, ref in symbol_to_underlying.items():
        seg_payload.setdefault(str(ref.exchange_segment), []).append(int(ref.security_id))
    if not seg_payload:
        return {}
    resp = session.post(
        f"{base_url}/marketfeed/ltp",
        headers={
            "access-token": token,
            "client-id": client_id,
            "Content-Type": "application/json",
        },
        json=seg_payload,
        timeout=timeout_sec,
    )
    if int(resp.status_code) != 200:
        return {}
    try:
        obj = resp.json() if resp.content else {}
    except Exception:
        return {}
    data = obj.get("data") if isinstance(obj, dict) else {}
    if not isinstance(data, dict):
        return {}

    sid_to_sym: Dict[Tuple[str, str], str] = {}
    for sym, ref in symbol_to_underlying.items():
        sid_to_sym[(str(ref.exchange_segment), str(int(ref.security_id)))] = sym

    out: Dict[str, float] = {}
    for seg, seg_obj in data.items():
        if not isinstance(seg_obj, dict):
            continue
        for sid, q in seg_obj.items():
            if not isinstance(q, dict):
                continue
            sym = sid_to_sym.get((str(seg), str(sid)))
            if not sym:
                continue
            try:
                out[sym] = float(q.get("last_price"))
            except Exception:
                continue
    return out


def _lookup_underlying_price(
    *,
    ts: datetime,
    symbol: str,
    underlying_hist: Dict[str, Dict[datetime, float]],
    spot_prices: Dict[str, float],
    step_min: int,
) -> Optional[float]:
    smap = underlying_hist.get(symbol) or {}
    if smap:
        direct = smap.get(ts)
        if direct is not None and direct > 0:
            return float(direct)
        step = timedelta(minutes=max(1, int(step_min)))
        for k in (1, 2):
            before = smap.get(ts - (step * k))
            if before is not None and before > 0:
                return float(before)
            after = smap.get(ts + (step * k))
            if after is not None and after > 0:
                return float(after)
    spot = spot_prices.get(symbol)
    if spot is not None and float(spot) > 0:
        return float(spot)
    return None


def _fetch_underlying_intraday_history(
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
) -> Tuple[Dict[str, Dict[datetime, float]], Dict[str, Any]]:
    out: Dict[str, Dict[datetime, float]] = {}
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
        smap: Dict[datetime, float] = {}
        for c_from, c_to in _iter_chunks(from_dt, to_dt, max_days=max_days_per_call):
            payload = {
                "securityId": str(int(ref.security_id)),
                "exchangeSegment": str(ref.exchange_segment),
                "instrument": str(ref.instrument),
                "interval": str(interval),
                "oi": False,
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
                close_arr = obj.get("close")
                if not isinstance(ts_arr, list) or not isinstance(close_arr, list):
                    stats["ok_calls"] += 1
                    break
                n = min(len(ts_arr), len(close_arr))
                for i in range(n):
                    ts = _epoch_to_ist_naive(ts_arr[i])
                    if ts is None or ts.second != 0:
                        continue
                    try:
                        px = float(close_arr[i])
                    except Exception:
                        continue
                    if px <= 0:
                        continue
                    smap[ts] = px
                stats["ok_calls"] += 1
                break
        if smap:
            out[sym] = smap
            stats["symbols_ok"] += 1
            stats["rows_loaded"] += int(len(smap))
    return out, stats


def _rolling_expiry_flag(flag: str) -> str:
    f = str(flag or "").upper().strip()
    if f.startswith("M") or f.startswith("Q") or f.startswith("H"):
        return "MONTH"
    if f.startswith("W"):
        return "WEEK"
    return "WEEK"


def _rolling_option_type(side: str) -> str:
    s = str(side or "").upper().strip()
    return "CALL" if s == "CE" else "PUT"


def _rolling_instrument_for_symbol(symbol: str) -> str:
    return "OPTIDX" if str(symbol or "").upper().strip() in INDEX_SYMBOLS else "OPTSTK"


def _preferred_contract_exchange_segments(contracts: Sequence[Contract]) -> Dict[str, str]:
    counts: Dict[str, Dict[str, int]] = {}
    for contract in contracts:
        sym = str(contract.symbol or "").upper().strip()
        seg = str(contract.exchange_segment or "").upper().strip()
        if not sym or not seg:
            continue
        seg_counts = counts.setdefault(sym, {})
        seg_counts[seg] = int(seg_counts.get(seg, 0) + 1)
    out: Dict[str, str] = {}
    for sym, seg_counts in counts.items():
        ordered = sorted(seg_counts.items(), key=lambda item: (-int(item[1]), str(item[0])))
        if ordered:
            out[sym] = str(ordered[0][0])
    return out


def _build_rolling_candidates(contracts: Sequence[Contract]) -> Dict[Tuple[str, str], List[Tuple[str, int]]]:
    by_symbol_flag: Dict[str, Dict[str, List[date]]] = {}
    for c in contracts:
        sym = str(c.symbol).upper().strip()
        flag = _rolling_expiry_flag(c.expiry_flag)
        by_symbol_flag.setdefault(sym, {}).setdefault(flag, []).append(c.expiry_date)

    out: Dict[Tuple[str, str], List[Tuple[str, int]]] = {}
    for sym, flag_map in by_symbol_flag.items():
        for side in ("CE", "PE"):
            cand: List[Tuple[str, int]] = []
            for flag, exp_list in flag_map.items():
                uniq = sorted(set(exp_list))
                for idx, _exp in enumerate(uniq):
                    # Dhan rollingoption expects positive expiryCode (1-based).
                    item = (flag, int(idx + 1))
                    if item not in cand:
                        cand.append(item)
            # Fallback probes if selected-contract based list is sparse.
            for item in (("WEEK", 1), ("MONTH", 1), ("WEEK", 2), ("MONTH", 2), ("WEEK", 3), ("MONTH", 3)):
                if item not in cand:
                    cand.append(item)
            out[(sym, side)] = cand
    return out


def _iter_day_chunks(from_dt: datetime, to_dt: datetime, max_days: int) -> Iterable[Tuple[date, date]]:
    start_d = from_dt.date()
    end_d = to_dt.date()
    step_days = max(1, int(max_days))
    cur = start_d
    while cur <= end_d:
        chunk_end = min(cur + timedelta(days=step_days - 1), end_d)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


def _lookup_rolling_point(
    *,
    ts: datetime,
    step_min: int,
    rolling_map: Dict[datetime, Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[int]]:
    if not rolling_map:
        return None, None
    exact = rolling_map.get(ts)
    if isinstance(exact, dict):
        return exact, 0
    step = timedelta(minutes=max(1, int(step_min)))
    for k in (1, 2):
        before = rolling_map.get(ts - (step * k))
        if isinstance(before, dict):
            return before, -k
        after = rolling_map.get(ts + (step * k))
        if isinstance(after, dict):
            return after, k
    return None, None


def _fetch_rollingoption_iv_spot(
    *,
    session: requests.Session,
    base_url: str,
    token: str,
    client_id: str,
    symbol_to_underlying: Dict[str, UnderlyingRef],
    contracts: Sequence[Contract],
    from_dt: datetime,
    to_dt: datetime,
    interval: str,
    timeout_sec: float,
    max_retries: int,
    min_gap_sec: float,
    max_days_per_call: int,
    next_call_at: List[float],
    source_tag: str,
) -> Tuple[Dict[Tuple[str, str], Dict[datetime, Dict[str, Any]]], List[Tuple[Any, ...]], Dict[str, Any]]:
    out: Dict[Tuple[str, str], Dict[datetime, Dict[str, Any]]] = {}
    rows: List[Tuple[Any, ...]] = []
    stats: Dict[str, Any] = {
        "enabled": True,
        "calls": 0,
        "ok_calls": 0,
        "rate_limited": 0,
        "errors": 0,
        "symbols_total": int(len(symbol_to_underlying)),
        "symbol_side_ok": 0,
        "rows_loaded": 0,
    }
    candidates = _build_rolling_candidates(contracts)
    contract_segment_map = _preferred_contract_exchange_segments(contracts)
    src = f"{str(source_tag or '').strip()}_rollingoption_iv"

    for sym, ref in symbol_to_underlying.items():
        for side in ("CE", "PE"):
            key = (str(sym).upper().strip(), side)
            cands = candidates.get(key, [("WEEK", 1), ("MONTH", 1), ("WEEK", 2), ("MONTH", 2)])
            side_map: Dict[datetime, Dict[str, Any]] = {}

            for exp_flag, exp_code in cands:
                # Dhan rollingoption enforces <=90 day range per request.
                day_chunks = list(_iter_day_chunks(from_dt, to_dt, max_days=min(90, max(1, int(max_days_per_call)))))
                candidate_ok = False
                for chunk_from, chunk_to in day_chunks:
                    payload = {
                        "exchangeSegment": str(contract_segment_map.get(str(sym).upper().strip(), "NSE_FNO")),
                        "interval": str(interval),
                        "securityId": int(ref.security_id),
                        "instrument": _rolling_instrument_for_symbol(sym),
                        "expiryFlag": str(exp_flag),
                        "expiryCode": int(exp_code),
                        "strike": "ATM",
                        "drvOptionType": _rolling_option_type(side),
                        "requiredData": ["open", "high", "low", "close", "volume", "iv", "oi", "spot", "strike"],
                        "fromDate": chunk_from.strftime("%Y-%m-%d"),
                        "toDate": chunk_to.strftime("%Y-%m-%d"),
                    }

                    attempt = 0
                    while True:
                        wait_for = max(0.0, float(next_call_at[0]) - time.time())
                        if wait_for > 0:
                            time.sleep(wait_for)
                        # Rolling lane is more sensitive; keep slightly slower cadence.
                        next_call_at[0] = time.time() + max(0.30, float(min_gap_sec))

                        stats["calls"] += 1
                        try:
                            resp = session.post(
                                f"{base_url}/charts/rollingoption",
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
                            backoff = min(20.0, 1.5 * (2 ** (attempt - 1)))
                            time.sleep(backoff)
                            continue
                        if status_code != 200 or not isinstance(obj, dict):
                            # Treat no-data/invalid candidate as non-fatal; try next candidate/chunk.
                            # DH-905 can be raised for unsupported expiryCode or data-window constraints.
                            if status_code == 400 and err_code == "DH-905":
                                break
                            stats["errors"] += 1
                            break

                        data = obj.get("data")
                        leg_key = "ce" if side == "CE" else "pe"
                        leg = (data.get(leg_key) if isinstance(data, dict) else None) if isinstance(data, dict) else None
                        if not isinstance(leg, dict):
                            break
                        ts_arr = leg.get("timestamp")
                        if not isinstance(ts_arr, list) or not ts_arr:
                            stats["ok_calls"] += 1
                            break
                        iv_arr = leg.get("iv") if isinstance(leg.get("iv"), list) else []
                        spot_arr = leg.get("spot") if isinstance(leg.get("spot"), list) else []
                        strike_arr = leg.get("strike") if isinstance(leg.get("strike"), list) else []
                        n = len(ts_arr)
                        for i in range(n):
                            ts = _epoch_to_ist_naive(ts_arr[i])
                            if ts is None or ts.second != 0:
                                continue
                            iv = None
                            spot = None
                            strike = None
                            try:
                                if i < len(iv_arr) and iv_arr[i] is not None:
                                    iv = float(iv_arr[i])
                            except Exception:
                                iv = None
                            try:
                                if i < len(spot_arr) and spot_arr[i] is not None:
                                    spot = float(spot_arr[i])
                            except Exception:
                                spot = None
                            try:
                                if i < len(strike_arr) and strike_arr[i] is not None:
                                    strike = float(strike_arr[i])
                            except Exception:
                                strike = None
                            if (iv is None or iv <= 0) and (spot is None or spot <= 0):
                                continue
                            if ts in side_map:
                                continue
                            side_map[ts] = {
                                "iv": iv,
                                "spot": spot,
                                "strike": strike,
                                "expiry_flag": str(exp_flag),
                                "expiry_code": int(exp_code),
                            }
                        stats["ok_calls"] += 1
                        candidate_ok = True
                        break

                if not candidate_ok:
                    continue

            if side_map:
                out[key] = side_map
                stats["symbol_side_ok"] += 1
                stats["rows_loaded"] += int(len(side_map))
                for ts, item in side_map.items():
                    rows.append(
                        (
                            ts,
                            ts.date(),
                            key[0],
                            key[1],
                            int(interval) if str(interval).isdigit() else 1,
                            str(item.get("expiry_flag") or ""),
                            int(item.get("expiry_code") or 0),
                            float(item.get("strike")) if item.get("strike") is not None else None,
                            float(item.get("iv")) if item.get("iv") is not None else None,
                            float(item.get("spot")) if item.get("spot") is not None else None,
                            src,
                        )
                    )
                break
    return out, rows, stats


def _parse_date_str(v: Any) -> Optional[date]:
    s = str(v or "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except Exception:
            continue
    return None


def _parse_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(str(v).replace(",", ""))
    except Exception:
        return None


def _symbol_from_row(row: Dict[str, str], target_symbols: Sequence[str]) -> str:
    u = _norm(row.get("UNDERLYING_SYMBOL"))
    for sym in target_symbols:
        aliases = {_norm(sym)}
        for a in SYMBOL_ALIASES.get(sym, ()):
            aliases.add(_norm(a))
        if u in aliases:
            return sym
    return ""


def _select_contracts(
    *,
    fno_rows: Sequence[Dict[str, str]],
    symbols: Sequence[str],
    spot_prices: Dict[str, float],
    max_expiries_per_symbol: int,
    include_monthly_expiry: bool,
    max_monthly_expiries_per_symbol: int,
    max_strikes_per_side: int,
    max_future_expiry_days: int,
) -> List[Contract]:
    today = datetime.now(IST).date()
    max_exp = today + timedelta(days=max(15, int(max_future_expiry_days)))

    per_symbol: Dict[str, List[Contract]] = {s: [] for s in symbols}
    for r in fno_rows:
        sym = _symbol_from_row(r, symbols)
        if not sym:
            continue
        opt = str(r.get("OPTION_TYPE") or "").upper().strip()
        if opt not in {"CE", "PE"}:
            continue
        exp_flag = str(r.get("EXPIRY_FLAG") or r.get("SEM_EXPIRY_FLAG") or "").upper().strip()
        exp = _parse_date_str(r.get("SM_EXPIRY_DATE"))
        if exp is None or exp < today or exp > max_exp:
            continue
        sid = str(r.get("SECURITY_ID") or "").strip()
        if not sid.isdigit():
            continue
        strike = _parse_float(r.get("STRIKE_PRICE"))
        if strike is None:
            continue
        ins = str(r.get("INSTRUMENT") or "").upper().strip()
        if not ins.startswith("OPT"):
            continue
        per_symbol[sym].append(
            Contract(
                symbol=sym,
                strike=float(strike),
                option_type=opt,
                expiry_date=exp,
                expiry_flag=exp_flag,
                security_id=int(sid),
                instrument=ins,
                exchange_segment=str(r.get("__exchange_segment__") or "NSE_FNO").upper().strip() or "NSE_FNO",
            )
        )

    out: List[Contract] = []
    for sym in symbols:
        rows = per_symbol.get(sym) or []
        expiries = sorted({r.expiry_date for r in rows})
        front_expiries = expiries[: max(1, int(max_expiries_per_symbol))]
        selected_expiries = list(front_expiries)

        # Dhan instrument list provides EXPIRY_FLAG where M=Monthly, W=Weekly.
        # Keep monthly expiry included even when front-expiry cut selects only weeklies.
        if bool(include_monthly_expiry):
            monthly_exp = sorted(
                {
                    r.expiry_date
                    for r in rows
                    if str(r.expiry_flag or "").upper().strip() == "M"
                }
            )
            add_monthly = [
                e
                for e in monthly_exp
                if e not in selected_expiries
            ][: max(0, int(max_monthly_expiries_per_symbol))]
            selected_expiries.extend(add_monthly)

        spot = spot_prices.get(sym)
        for exp in selected_expiries:
            for side in ("CE", "PE"):
                side_rows = [r for r in rows if r.expiry_date == exp and r.option_type == side]
                if not side_rows:
                    continue
                if spot is None:
                    med = sorted([r.strike for r in side_rows])[len(side_rows) // 2]
                    side_rows.sort(key=lambda r: (abs(r.strike - med), r.strike))
                else:
                    side_rows.sort(key=lambda r: (abs(r.strike - float(spot)), r.strike))
                out.extend(side_rows[: max(1, int(max_strikes_per_side))])
    dedup: Dict[Tuple[int, str], Contract] = {}
    for c in out:
        dedup[(c.security_id, c.option_type)] = c
    return sorted(
        dedup.values(),
        key=lambda c: (c.symbol, c.expiry_date, c.option_type, c.strike, c.security_id),
    )


def _iter_chunks(from_dt: datetime, to_dt: datetime, max_days: int) -> Iterable[Tuple[datetime, datetime]]:
    cur = from_dt
    step = timedelta(days=max(1, int(max_days)))
    while cur <= to_dt:
        end = min(cur + step - timedelta(seconds=1), to_dt)
        yield cur, end
        cur = end + timedelta(seconds=1)


def _effective_to_dt(now_ist: datetime) -> datetime:
    """
    Clamp end timestamp to a tradable session boundary.
    - Weekend runs: use previous Friday 15:30 IST.
    - Weekday runs: use min(now, 15:30 IST).
    """
    now_naive = now_ist.replace(tzinfo=None, microsecond=0)
    if int(now_ist.weekday()) >= 5:
        shift = int(now_ist.weekday()) - 4
        last_friday = (now_ist - timedelta(days=shift)).date()
        return datetime.combine(last_friday, dtime(hour=15, minute=30))
    session_end = now_naive.replace(hour=15, minute=30, second=0, microsecond=0)
    return min(now_naive, session_end)


def _contract_window(
    *,
    contract: Contract,
    global_from_dt: datetime,
    global_to_dt: datetime,
    contract_history_lookback_days: int,
) -> Tuple[datetime, datetime]:
    """
    Limit per-contract query range near expiry to avoid invalid early windows.
    """
    lookback = max(1, int(contract_history_lookback_days))
    # Ensure the selected contract window can still overlap the requested range.
    # Without this, future-dated stock monthly contracts can become artificial
    # `no_window` skips even when the target session is valid for recent repair.
    required_overlap_lookback = max(0, (contract.expiry_date - global_from_dt.date()).days)
    lookback = max(lookback, required_overlap_lookback)
    start_cap = datetime.combine(contract.expiry_date - timedelta(days=lookback), dtime(hour=9, minute=15))
    end_cap = datetime.combine(contract.expiry_date, dtime(hour=15, minute=30))
    return max(global_from_dt, start_cap), min(global_to_dt, end_cap)


def _epoch_to_ist_naive(v: Any) -> Optional[datetime]:
    try:
        fv = float(v)
    except Exception:
        return None
    if fv > 1e12:
        fv = fv / 1000.0
    try:
        dt = datetime.fromtimestamp(fv, tz=timezone.utc).astimezone(IST).replace(tzinfo=None)
    except Exception:
        return None
    return dt


def _ensure_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS intraday_options_data (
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
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS intraday_options_data_60m (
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
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS intraday_option_rolling_data (
            ts TIMESTAMP,
            date DATE,
            symbol VARCHAR,
            option_type VARCHAR,
            interval_min INTEGER,
            expiry_flag VARCHAR,
            expiry_code INTEGER,
            strike DOUBLE,
            iv DOUBLE,
            spot DOUBLE,
            source VARCHAR,
            PRIMARY KEY (ts, symbol, option_type, interval_min, source)
        )
        """
    )


def _write_rows(
    con: duckdb.DuckDBPyConnection,
    rows: Sequence[Tuple[Any, ...]],
    *,
    table_name: str = "intraday_options_data",
) -> int:
    if not rows:
        return 0
    con.executemany(
        f"""
        INSERT INTO {table_name} (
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
        list(rows),
    )
    return int(len(rows))


def _write_rolling_rows(con: duckdb.DuckDBPyConnection, rows: Sequence[Tuple[Any, ...]]) -> int:
    if not rows:
        return 0
    con.executemany(
        """
        INSERT INTO intraday_option_rolling_data (
            ts, date, symbol, option_type, interval_min,
            expiry_flag, expiry_code, strike, iv, spot, source
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (ts, symbol, option_type, interval_min, source) DO UPDATE SET
            expiry_flag = EXCLUDED.expiry_flag,
            expiry_code = EXCLUDED.expiry_code,
            strike = EXCLUDED.strike,
            iv = EXCLUDED.iv,
            spot = EXCLUDED.spot
        """,
        list(rows),
    )
    return int(len(rows))


def _fetch_intraday_rows_for_contract(
    *,
    session: requests.Session,
    base_url: str,
    token: str,
    client_id: str,
    contract: Contract,
    from_dt: datetime,
    to_dt: datetime,
    interval: str,
    source_tag: str,
    timeout_sec: float,
    max_days_per_call: int,
    max_retries: int,
    min_gap_sec: float,
    next_call_at: List[float],
    underlying_hist: Dict[str, Dict[datetime, float]],
    spot_prices: Dict[str, float],
    rolling_map: Dict[datetime, Dict[str, Any]],
) -> Tuple[List[Tuple[Any, ...]], Dict[str, Any]]:
    rows: List[Tuple[Any, ...]] = []
    stats = {
        "calls": 0,
        "ok_calls": 0,
        "rate_limited": 0,
        "errors": 0,
        "invalid_input": 0,
        "underlying_filled_rows": 0,
        "underlying_missing_rows": 0,
        "rolling_exact_hits": 0,
        "rolling_near_hits": 0,
        "rolling_miss": 0,
        "rolling_iv_available_rows": 0,
    }

    for c_from, c_to in _iter_chunks(from_dt, to_dt, max_days=max_days_per_call):
        payload = {
            "securityId": str(int(contract.security_id)),
            "exchangeSegment": str(contract.exchange_segment),
            "instrument": str(contract.instrument),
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
            err_code = ""
            if isinstance(obj, dict):
                err_code = str(obj.get("errorCode") or "")
            is_rate = status_code == 429 or err_code == "DH-904"
            if is_rate and attempt < max(0, int(max_retries)):
                stats["rate_limited"] += 1
                attempt += 1
                backoff = min(8.0, 0.8 * (2 ** (attempt - 1)))
                time.sleep(backoff)
                continue

            if status_code != 200 or not isinstance(obj, dict):
                if err_code == "DH-905":
                    stats["invalid_input"] += 1
                else:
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

            n = min(
                len(ts_arr),
                len(open_arr),
                len(high_arr),
                len(low_arr),
                len(close_arr),
                len(vol_arr),
            )
            for i in range(n):
                ts = _epoch_to_ist_naive(ts_arr[i])
                if ts is None:
                    continue
                if ts.second != 0:
                    continue
                rolling_pt, rolling_lag = _lookup_rolling_point(
                    ts=ts,
                    step_min=int(interval) if str(interval).isdigit() else 1,
                    rolling_map=rolling_map,
                )
                if isinstance(rolling_pt, dict):
                    if int(rolling_lag or 0) == 0:
                        stats["rolling_exact_hits"] += 1
                    else:
                        stats["rolling_near_hits"] += 1
                    try:
                        iv_v = float(rolling_pt.get("iv")) if rolling_pt.get("iv") is not None else None
                    except Exception:
                        iv_v = None
                    if iv_v is not None and iv_v > 0:
                        stats["rolling_iv_available_rows"] += 1
                else:
                    stats["rolling_miss"] += 1

                und_from_rolling: Optional[float] = None
                if isinstance(rolling_pt, dict):
                    try:
                        rv = rolling_pt.get("spot")
                        if rv is not None:
                            und_from_rolling = float(rv)
                    except Exception:
                        und_from_rolling = None
                und = _lookup_underlying_price(
                    ts=ts,
                    symbol=contract.symbol,
                    underlying_hist=underlying_hist,
                    spot_prices=spot_prices,
                    step_min=int(interval) if str(interval).isdigit() else 1,
                )
                if und_from_rolling is not None and und_from_rolling > 0:
                    und = float(und_from_rolling)
                if und is not None and und > 0:
                    stats["underlying_filled_rows"] += 1
                else:
                    stats["underlying_missing_rows"] += 1
                row = (
                    ts,
                    ts.date(),
                    contract.symbol,
                    float(contract.strike),
                    contract.option_type,
                    contract.expiry_date,
                    float(open_arr[i]) if open_arr[i] is not None else None,
                    float(high_arr[i]) if high_arr[i] is not None else None,
                    float(low_arr[i]) if low_arr[i] is not None else None,
                    float(close_arr[i]) if close_arr[i] is not None else None,
                    float(vol_arr[i]) if vol_arr[i] is not None else None,
                    float(oi_arr[i]) if i < len(oi_arr) and oi_arr[i] is not None else None,
                    und,
                    source_tag,
                )
                rows.append(row)
            stats["ok_calls"] += 1
            break
    return rows, stats


def _parse_symbols(raw: str) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for s in str(raw or "").split(","):
        v = str(s or "").strip().upper()
        if not v or v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Dhan 90d intraday backfill into intraday_options_data (15m focus).")
    ap.add_argument("--backfill-days", type=int, default=90)
    ap.add_argument("--interval", type=str, default="15")
    ap.add_argument("--symbols", type=str, default="")
    ap.add_argument("--max-expiries-per-symbol", type=int, default=3)
    ap.add_argument(
        "--include-monthly-expiry",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include monthly expiry contracts in addition to front expiries when available.",
    )
    ap.add_argument("--max-monthly-expiries-per-symbol", type=int, default=1)
    ap.add_argument("--max-strikes-per-side", type=int, default=6)
    ap.add_argument("--max-future-expiry-days", type=int, default=120)
    ap.add_argument("--contract-history-lookback-days", type=int, default=120)
    ap.add_argument("--source-tag", type=str, default="dhan_api_15m_90d")
    ap.add_argument("--max-days-per-call", type=int, default=90)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--min-gap-sec", type=float, default=0.25)
    ap.add_argument("--timeout-sec", type=float, default=20.0)
    ap.add_argument(
        "--backfill-underlying-history",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fetch underlying spot/index intraday candles and store them into underlying_price.",
    )
    ap.add_argument(
        "--backfill-rolling-iv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fetch rollingoption IV/spot lane and store it in intraday_option_rolling_data.",
    )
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
        raise RuntimeError("No Dhan token candidate found. Provide --access-token.")
    if not client_cands:
        raise RuntimeError("No Dhan client-id candidate found. Provide --client-id.")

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
    fno_rows = _fetch_csv_rows(
        session=session,
        base_url=base_url,
        token=token,
        client_id=client_id,
        segment="NSE_FNO",
        timeout_sec=max(10.0, float(args.timeout_sec)),
    )
    tagged_fno_rows: List[Dict[str, str]] = [dict(r, __exchange_segment__="NSE_FNO") for r in fno_rows]
    if any(str(sym).upper().strip() in BSE_INDEX_SYMBOLS for sym in symbols):
        bse_fno_rows = _fetch_csv_rows(
            session=session,
            base_url=base_url,
            token=token,
            client_id=client_id,
            segment="BSE_FNO",
            timeout_sec=max(10.0, float(args.timeout_sec)),
        )
        tagged_fno_rows.extend([dict(r, __exchange_segment__="BSE_FNO") for r in bse_fno_rows])

    symbol_to_underlying = _build_underlying_security_map(
        idx_rows=idx_rows,
        eq_rows=eq_rows,
        symbols=symbols,
    )
    spot_prices = _fetch_spot_prices(
        session=session,
        base_url=base_url,
        token=token,
        client_id=client_id,
        symbol_to_underlying=symbol_to_underlying,
        timeout_sec=max(5.0, float(args.timeout_sec)),
    )

    contracts = _select_contracts(
        fno_rows=tagged_fno_rows,
        symbols=symbols,
        spot_prices=spot_prices,
        max_expiries_per_symbol=max(1, int(args.max_expiries_per_symbol)),
        include_monthly_expiry=bool(args.include_monthly_expiry),
        max_monthly_expiries_per_symbol=max(0, int(args.max_monthly_expiries_per_symbol)),
        max_strikes_per_side=max(1, int(args.max_strikes_per_side)),
        max_future_expiry_days=max(15, int(args.max_future_expiry_days)),
    )
    if not contracts:
        raise RuntimeError("No Dhan option contracts selected for requested symbols.")

    now_ist = datetime.now(IST)
    to_dt = _effective_to_dt(now_ist)
    from_dt = (to_dt - timedelta(days=max(1, int(args.backfill_days)))).replace(
        hour=9, minute=15, second=0, microsecond=0
    )
    if to_dt <= from_dt:
        to_dt = from_dt + timedelta(days=1)

    db_path = Path(str(args.db_path)).expanduser()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    _ensure_tables(con)

    next_call_at = [0.0]
    source_tag = str(args.source_tag or "dhan_api_15m_90d").strip()
    total_calls = 0
    total_rl = 0
    total_err = 0
    total_invalid = 0
    total_rows = 0
    total_under_filled = 0
    total_under_missing = 0
    total_roll_exact = 0
    total_roll_near = 0
    total_roll_miss = 0
    total_roll_iv_rows = 0
    skipped_no_window = 0
    by_symbol: Dict[str, int] = {}
    underlying_history_stats: Dict[str, Any] = {
        "enabled": bool(args.backfill_underlying_history),
        "calls": 0,
        "ok_calls": 0,
        "rate_limited": 0,
        "errors": 0,
        "symbols_total": int(len(symbol_to_underlying)),
        "symbols_ok": 0,
        "rows_loaded": 0,
    }
    underlying_hist: Dict[str, Dict[datetime, float]] = {}
    rolling_map_by_side: Dict[Tuple[str, str], Dict[datetime, Dict[str, Any]]] = {}
    rolling_write_rows = 0
    rolling_stats: Dict[str, Any] = {
        "enabled": bool(args.backfill_rolling_iv),
        "calls": 0,
        "ok_calls": 0,
        "rate_limited": 0,
        "errors": 0,
        "symbols_total": int(len(symbol_to_underlying)),
        "symbol_side_ok": 0,
        "rows_loaded": 0,
        "rows_written": 0,
    }

    if bool(args.backfill_underlying_history) and symbol_to_underlying:
        underlying_hist, hist_stats = _fetch_underlying_intraday_history(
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
        )
        underlying_history_stats.update(hist_stats)
        print(
            f"[UNDERLYING] symbols_ok={hist_stats.get('symbols_ok',0)}/{hist_stats.get('symbols_total',0)} "
            f"rows={hist_stats.get('rows_loaded',0)} calls={hist_stats.get('calls',0)} "
            f"rl={hist_stats.get('rate_limited',0)} err={hist_stats.get('errors',0)}"
        )

    if bool(args.backfill_rolling_iv) and symbol_to_underlying and contracts:
        rolling_map_by_side, rolling_rows, rstats = _fetch_rollingoption_iv_spot(
            session=session,
            base_url=base_url,
            token=token,
            client_id=client_id,
            symbol_to_underlying=symbol_to_underlying,
            contracts=contracts,
            from_dt=from_dt,
            to_dt=to_dt,
            interval=str(args.interval),
            timeout_sec=max(5.0, float(args.timeout_sec)),
            max_retries=max(0, int(args.max_retries)),
            min_gap_sec=max(0.0, float(args.min_gap_sec)),
            max_days_per_call=min(90, max(1, int(args.max_days_per_call))),
            next_call_at=next_call_at,
            source_tag=source_tag,
        )
        rolling_stats.update(rstats)
        if not args.dry_run and rolling_rows:
            rolling_write_rows = _write_rolling_rows(con, rolling_rows)
        else:
            rolling_write_rows = int(len(rolling_rows))
        rolling_stats["rows_written"] = int(rolling_write_rows)
        print(
            f"[ROLLING_IV] side_ok={rolling_stats.get('symbol_side_ok',0)} "
            f"rows_loaded={rolling_stats.get('rows_loaded',0)} rows_written={rolling_write_rows} "
            f"calls={rolling_stats.get('calls',0)} rl={rolling_stats.get('rate_limited',0)} "
            f"err={rolling_stats.get('errors',0)}"
        )

    for i, c in enumerate(contracts, start=1):
        c_from, c_to = _contract_window(
            contract=c,
            global_from_dt=from_dt,
            global_to_dt=to_dt,
            contract_history_lookback_days=max(1, int(args.contract_history_lookback_days)),
        )
        if c_to <= c_from:
            skipped_no_window += 1
            print(
                f"[{i}/{len(contracts)}] {c.symbol} {c.expiry_date} {c.option_type} {c.strike:g} "
                f"rows=0 calls=0 rl=0 err=0 skip=no_window"
            )
            continue

        c_rows, st = _fetch_intraday_rows_for_contract(
            session=session,
            base_url=base_url,
            token=token,
            client_id=client_id,
            contract=c,
            from_dt=c_from,
            to_dt=c_to,
            interval=str(args.interval),
            source_tag=source_tag,
            timeout_sec=max(5.0, float(args.timeout_sec)),
            max_days_per_call=max(1, int(args.max_days_per_call)),
            max_retries=max(0, int(args.max_retries)),
            min_gap_sec=max(0.0, float(args.min_gap_sec)),
            next_call_at=next_call_at,
            underlying_hist=underlying_hist,
            spot_prices=spot_prices,
            rolling_map=rolling_map_by_side.get((str(c.symbol).upper().strip(), str(c.option_type).upper().strip()), {}),
        )
        total_calls += int(st.get("calls", 0))
        total_rl += int(st.get("rate_limited", 0))
        total_err += int(st.get("errors", 0))
        total_invalid += int(st.get("invalid_input", 0))
        total_under_filled += int(st.get("underlying_filled_rows", 0))
        total_under_missing += int(st.get("underlying_missing_rows", 0))
        total_roll_exact += int(st.get("rolling_exact_hits", 0))
        total_roll_near += int(st.get("rolling_near_hits", 0))
        total_roll_miss += int(st.get("rolling_miss", 0))
        total_roll_iv_rows += int(st.get("rolling_iv_available_rows", 0))

        if not args.dry_run and c_rows:
            inserted = _write_rows(con, c_rows, table_name="intraday_options_data")
            if str(args.interval).strip() == "60":
                _write_rows(con, c_rows, table_name="intraday_options_data_60m")
        else:
            inserted = int(len(c_rows))
        total_rows += int(inserted)
        by_symbol[c.symbol] = int(by_symbol.get(c.symbol, 0) + inserted)

        print(
            f"[{i}/{len(contracts)}] {c.symbol} {c.expiry_date} {c.option_type} {c.strike:g} "
            f"rows={len(c_rows)} calls={st.get('calls',0)} rl={st.get('rate_limited',0)} err={st.get('errors',0)}"
        )

    con.close()

    summary = {
        "generated_at": datetime.now().isoformat(),
        "mode": "dhan_intraday_backfill",
        "api_base_url_used": base_url,
        "profile": {
            "dhanClientId": str(profile.get("dhanClientId") or ""),
            "tokenValidity": str(profile.get("tokenValidity") or ""),
            "dataPlan": str(profile.get("dataPlan") or ""),
        },
        "args": {
            "backfill_days": int(args.backfill_days),
            "interval": str(args.interval),
            "symbols": symbols,
            "max_expiries_per_symbol": int(args.max_expiries_per_symbol),
            "include_monthly_expiry": bool(args.include_monthly_expiry),
            "max_monthly_expiries_per_symbol": int(args.max_monthly_expiries_per_symbol),
            "max_strikes_per_side": int(args.max_strikes_per_side),
            "contract_history_lookback_days": int(args.contract_history_lookback_days),
            "source_tag": source_tag,
            "dry_run": bool(args.dry_run),
            "backfill_underlying_history": bool(args.backfill_underlying_history),
            "backfill_rolling_iv": bool(args.backfill_rolling_iv),
        },
        "selection": {
            "symbols_requested": int(len(symbols)),
            "symbols_with_underlying_map": int(len(symbol_to_underlying)),
            "symbols_with_spot_price": int(len(spot_prices)),
            "contracts_selected": int(len(contracts)),
            "contracts_by_symbol": {
                s: int(sum(1 for c in contracts if c.symbol == s)) for s in symbols
            },
            "selected_expiry_flags_by_symbol": {
                s: sorted(
                    {
                        f"{str(c.expiry_date)}:{str(c.expiry_flag or '').upper() or '?'}"
                        for c in contracts
                        if c.symbol == s
                    }
                )
                for s in symbols
            },
        },
        "underlying_history": underlying_history_stats,
        "rollingoption_iv": rolling_stats,
        "result": {
            "rows_upserted": int(total_rows),
            "api_calls": int(total_calls),
            "rate_limited_retries": int(total_rl),
            "error_calls": int(total_err),
            "invalid_input_calls": int(total_invalid),
            "skipped_no_window_contracts": int(skipped_no_window),
            "rows_by_symbol": by_symbol,
            "underlying_filled_rows": int(total_under_filled),
            "underlying_missing_rows": int(total_under_missing),
            "underlying_fill_rate": (
                float(total_under_filled) / float(max(1, (total_under_filled + total_under_missing)))
            ),
            "rolling_exact_hits": int(total_roll_exact),
            "rolling_near_hits": int(total_roll_near),
            "rolling_miss": int(total_roll_miss),
            "rolling_match_rate_exact": (
                float(total_roll_exact) / float(max(1, (total_roll_exact + total_roll_near + total_roll_miss)))
            ),
            "rolling_match_rate_with_near": (
                float(total_roll_exact + total_roll_near)
                / float(max(1, (total_roll_exact + total_roll_near + total_roll_miss)))
            ),
            "rolling_iv_available_rows": int(total_roll_iv_rows),
        },
    }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = LOGS_DIR / f"dhan_intraday_backfill_{ts}.json"
    latest = LOGS_DIR / "dhan_intraday_backfill_latest.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    latest.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"SUMMARY_JSON={out}")
    print(f"LATEST_JSON={latest}")
    print(f"ROWS_UPSERTED={total_rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
