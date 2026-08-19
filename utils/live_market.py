"""
utils/live_market.py
Lightweight broker LTP adapters + virtual trade helpers for Streamlit UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
import base64
import csv
import gzip
import hashlib
import hmac
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import time
import urllib.parse
from zoneinfo import ZoneInfo

import requests
import pandas as pd

try:
    from fyers_apiv3 import fyersModel as _fyers_model
except Exception:  # pragma: no cover - optional dependency
    _fyers_model = None

try:
    from openchart import NSEData as _openchart_nsedata
except Exception:  # pragma: no cover - optional dependency
    _openchart_nsedata = None

LIVE_HTTP_TIMEOUT_SEC = float(os.getenv("LIVE_HTTP_TIMEOUT_SEC", "2.5"))
LIVE_HTTP_TEXT_TIMEOUT_SEC = float(os.getenv("LIVE_HTTP_TEXT_TIMEOUT_SEC", "4.0"))
MSTOCK_MASTER_CACHE_TTL_SEC = float(os.getenv("MSTOCK_MASTER_CACHE_TTL_SEC", "300"))
FYERS_LTP_CACHE_TTL_SEC = float(os.getenv("FYERS_LTP_CACHE_TTL_SEC", "0.9"))
FYERS_LTP_429_COOLDOWN_SEC = float(os.getenv("FYERS_LTP_429_COOLDOWN_SEC", "12.0"))
FYERS_LTP_ERROR_COOLDOWN_SEC = float(os.getenv("FYERS_LTP_ERROR_COOLDOWN_SEC", "2.0"))
SHOONYA_LTP_CACHE_TTL_SEC = float(os.getenv("SHOONYA_LTP_CACHE_TTL_SEC", "0.9"))
UPSTOX_MASTER_CACHE_TTL_SEC = float(os.getenv("UPSTOX_MASTER_CACHE_TTL_SEC", "900"))
UPSTOX_MASTER_DISK_CACHE_TTL_SEC = float(os.getenv("UPSTOX_MASTER_DISK_CACHE_TTL_SEC", "2592000"))
UPSTOX_HISTORICAL_TIMEOUT_SEC = float(os.getenv("UPSTOX_HISTORICAL_TIMEOUT_SEC", "6.0"))
UPSTOX_HISTORICAL_RETRY_SEC = float(os.getenv("UPSTOX_HISTORICAL_RETRY_SEC", "0.8"))
UPSTOX_HISTORICAL_HARD_TIMEOUT_SEC = float(os.getenv("UPSTOX_HISTORICAL_HARD_TIMEOUT_SEC", "10.0"))
UPSTOX_HISTORICAL_MAX_WAIT_SEC = float(os.getenv("UPSTOX_HISTORICAL_MAX_WAIT_SEC", "30.0"))
UPSTOX_LTP_RETRY_SEC = float(os.getenv("UPSTOX_LTP_RETRY_SEC", "0.8"))
UPSTOX_LTP_MAX_RETRIES = int(os.getenv("UPSTOX_LTP_MAX_RETRIES", "2"))
UPSTOX_LTP_TIMEOUT_SEC = float(os.getenv("UPSTOX_LTP_TIMEOUT_SEC", "5.0"))
UPSTOX_LTP_HARD_MAX_ATTEMPTS = int(os.getenv("UPSTOX_LTP_HARD_MAX_ATTEMPTS", "2"))
UPSTOX_LTP_CACHE_TTL_SEC = float(os.getenv("UPSTOX_LTP_CACHE_TTL_SEC", "0.9"))
UPSTOX_LTP_429_COOLDOWN_SEC = float(os.getenv("UPSTOX_LTP_429_COOLDOWN_SEC", "10.0"))
UPSTOX_HISTORY_TIMEZONE = os.getenv("UPSTOX_HISTORY_TIMEZONE", "Asia/Kolkata")
DHAN_API_BASE_URL = os.getenv("DHAN_API_BASE_URL", "https://api.dhan.co/v2")
DHAN_MASTER_CACHE_TTL_SEC = float(os.getenv("DHAN_MASTER_CACHE_TTL_SEC", "900"))
DHAN_LTP_CACHE_TTL_SEC = float(os.getenv("DHAN_LTP_CACHE_TTL_SEC", "0.8"))
DHAN_LTP_429_COOLDOWN_SEC = float(os.getenv("DHAN_LTP_429_COOLDOWN_SEC", "8.0"))
DHAN_OPTION_CHAIN_CACHE_TTL_SEC = float(os.getenv("DHAN_OPTION_CHAIN_CACHE_TTL_SEC", "3.2"))

FYERS_UNDERLYING_SYMBOLS: Dict[str, str] = {
    "NIFTY": "NSE:NIFTY50-INDEX",
    "BANKNIFTY": "NSE:NIFTYBANK-INDEX",
    "FINNIFTY": "NSE:FINNIFTY-INDEX",
    "MIDCPNIFTY": "NSE:MIDCPNIFTY-INDEX",
}
SHOONYA_API_BASE_URL = os.getenv(
    "SHOONYA_API_BASE_URL",
    "https://api.shoonya.com/NorenWClientTP/",
)
SHOONYA_UNDERLYING_SEARCH_TEXTS: Dict[str, List[str]] = {
    "NIFTY": ["NIFTY INDEX", "NIFTY 50", "NIFTY"],
    "BANKNIFTY": ["NIFTY BANK", "BANKNIFTY"],
    "FINNIFTY": ["NIFTY FIN SERVICE", "FINNIFTY"],
    "MIDCPNIFTY": ["NIFTY MID SELECT", "MIDCPNIFTY"],
}

ZERODHA_UNDERLYING_INSTRUMENTS: Dict[str, str] = {
    "NIFTY": "NSE:NIFTY 50",
    "BANKNIFTY": "NSE:NIFTY BANK",
    "FINNIFTY": "NSE:NIFTY FIN SERVICE",
    "MIDCPNIFTY": "NSE:NIFTY MID SELECT",
}

UPSTOX_INDEX_ALIASES: Dict[str, List[str]] = {
    "NIFTY": ["NIFTY 50", "NIFTY50", "NIFTY"],
    "BANKNIFTY": ["NIFTY BANK", "NIFTYBANK", "BANKNIFTY"],
    "FINNIFTY": ["NIFTY FIN SERVICE", "FINNIFTY", "NIFTYFINSERVICE"],
    "MIDCPNIFTY": ["NIFTY MID SELECT", "MIDCPNIFTY", "NIFTYMIDSELECT"],
    "SENSEX": ["SENSEX", "BSX", "BSESENSEX", "SPBSESENSEX"],
    "BANKEX": ["BANKEX", "BSEBANKEX", "SPBSEBANKEX"],
}
DHAN_INDEX_ALIASES: Dict[str, List[str]] = {
    "NIFTY": ["NIFTY", "NIFTY50", "NIFTY 50"],
    "BANKNIFTY": ["BANKNIFTY", "NIFTYBANK", "NIFTY BANK"],
    "FINNIFTY": ["FINNIFTY", "NIFTYFINSERVICE", "NIFTY FIN SERVICE"],
    "MIDCPNIFTY": ["MIDCPNIFTY", "NIFTYMIDSELECT", "NIFTY MID SELECT"],
    "SENSEX": ["SENSEX", "BSX", "BSESENSEX", "SPBSESENSEX"],
    "BANKEX": ["BANKEX", "BSEBANKEX", "SPBSEBANKEX"],
}
UPSTOX_NSE_INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
UPSTOX_BSE_INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/BSE.json.gz"

OPTION_SYMBOL_ROOTS: Dict[str, str] = {
    "NIFTY": "NIFTY",
    "BANKNIFTY": "BANKNIFTY",
    "FINNIFTY": "FINNIFTY",
    "MIDCPNIFTY": "MIDCPNIFTY",
}

_MSTOCK_MASTER_CACHE: Dict[str, Dict[str, Any]] = {}
_FYERS_LTP_CACHE: Dict[str, Dict[str, Any]] = {}
_FYERS_LTP_RATE_LIMIT_UNTIL: Dict[str, float] = {}
_FYERS_LTP_ERROR_UNTIL: Dict[str, float] = {}
_SHOONYA_LTP_CACHE: Dict[str, Dict[str, Any]] = {}
_SHOONYA_SEARCH_CACHE: Dict[str, Dict[str, Any]] = {}
_UPSTOX_INSTRUMENTS_CACHE: Dict[str, Dict[str, Any]] = {
    "NSE": {"ts": 0.0, "rows": []},
    "BSE": {"ts": 0.0, "rows": []},
}
_UPSTOX_LTP_CACHE: Dict[str, Dict[str, Any]] = {}
_UPSTOX_LTP_RATE_LIMIT_UNTIL: Dict[str, float] = {}
_DHAN_MASTER_CACHE: Dict[str, Dict[str, Any]] = {}
_DHAN_LTP_CACHE: Dict[str, Dict[str, Any]] = {}
_DHAN_LTP_RATE_LIMIT_UNTIL: Dict[str, float] = {}
_DHAN_OPTION_CHAIN_CACHE: Dict[str, Dict[str, Any]] = {}
_DHAN_OPTION_CHAIN_RATE_LIMIT_UNTIL: Dict[str, float] = {}
_UPSTOX_MASTER_DISK_CACHE_NSE_PATH = Path(
    os.getenv(
        "UPSTOX_MASTER_DISK_CACHE_PATH",
        str(Path(__file__).resolve().parents[1] / "data" / "upstox_nse_master_cache.json.gz"),
    )
).expanduser()
_UPSTOX_MASTER_DISK_CACHE_BSE_PATH = Path(
    os.getenv(
        "UPSTOX_MASTER_DISK_CACHE_BSE_PATH",
        str(Path(__file__).resolve().parents[1] / "data" / "upstox_bse_master_cache.json.gz"),
    )
).expanduser()
try:
    _UPSTOX_HIST_TZ = ZoneInfo(UPSTOX_HISTORY_TIMEZONE)
except Exception:
    _UPSTOX_HIST_TZ = ZoneInfo("Asia/Kolkata")


def _ensure_valid_tls_ca_bundle() -> None:
    """
    Auto-heal stale CA bundle env paths (common after moving/renaming project folders).
    """
    env_keys = ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE")
    bad_keys: List[str] = []
    for key in env_keys:
        raw = str(os.getenv(key, "") or "").strip()
        if raw and not Path(raw).expanduser().exists():
            bad_keys.append(key)

    if not bad_keys:
        return

    fallback_bundle = ""
    try:
        import certifi  # optional hard dependency via requests stack

        bundle = str(certifi.where() or "").strip()
        if bundle and Path(bundle).expanduser().exists():
            fallback_bundle = bundle
    except Exception:
        fallback_bundle = ""

    for key in bad_keys:
        if fallback_bundle:
            os.environ[key] = fallback_bundle
        else:
            os.environ.pop(key, None)


# Ensure HTTPS requests don't fail due to invalid inherited CA env paths.
_ensure_valid_tls_ca_bundle()


def _extract_first_float(obj: Any) -> Optional[float]:
    """Recursively find first plausible float in a nested payload."""
    if isinstance(obj, (int, float)):
        return float(obj)
    if isinstance(obj, str):
        try:
            return float(obj)
        except Exception:
            return None
    if isinstance(obj, dict):
        preferred = [
            "last_price",
            "ltp",
            "lp",
            "lastTradedPrice",
            "last_traded_price",
            "close",
            "price",
        ]
        for k in preferred:
            if k in obj:
                out = _extract_first_float(obj[k])
                if out is not None:
                    return out
        for v in obj.values():
            out = _extract_first_float(v)
            if out is not None:
                return out
    if isinstance(obj, list):
        for item in obj:
            out = _extract_first_float(item)
            if out is not None:
                return out
    return None


def _request_json(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    method: str = "GET",
    json_body: Optional[Dict[str, Any]] = None,
    params: Optional[Dict[str, Any]] = None,
    data_body: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        resp = requests.request(
            method=method.upper(),
            url=url,
            headers=headers or {},
            json=json_body,
            params=params,
            data=data_body,
            timeout=LIVE_HTTP_TIMEOUT_SEC,
        )
        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"
        return resp.json(), None
    except Exception as e:
        return None, str(e)


def _request_text(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    method: str = "GET",
) -> Tuple[Optional[str], Optional[str]]:
    try:
        resp = requests.request(
            method=method.upper(),
            url=url,
            headers=headers or {},
            timeout=LIVE_HTTP_TEXT_TIMEOUT_SEC,
        )
        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"
        return resp.text, None
    except Exception as e:
        return None, str(e)


def _mstock_cache_key(mode: str, api_key: str, access_token: str) -> str:
    # Keep cache key stable but avoid storing full token as key.
    tok_prefix = (access_token or "")[:24]
    return f"{mode}:{api_key}:{tok_prefix}"


def _mstock_cache_get(mode: str, api_key: str, access_token: str) -> Optional[List[Dict[str, Any]]]:
    key = _mstock_cache_key(mode, api_key, access_token)
    row = _MSTOCK_MASTER_CACHE.get(key)
    if not row:
        return None
    ts = float(row.get("ts", 0.0) or 0.0)
    if (datetime.now().timestamp() - ts) > MSTOCK_MASTER_CACHE_TTL_SEC:
        return None
    rows = row.get("rows")
    if isinstance(rows, list) and rows:
        return rows
    return None


def _mstock_cache_set(mode: str, api_key: str, access_token: str, rows: Optional[List[Dict[str, Any]]]) -> None:
    key = _mstock_cache_key(mode, api_key, access_token)
    _MSTOCK_MASTER_CACHE[key] = {
        "ts": datetime.now().timestamp(),
        "rows": rows or [],
    }


def fetch_zerodha_ltp(api_key: str, access_token: str, instrument: str) -> Tuple[Optional[float], str]:
    """Zerodha Kite quote endpoint."""
    if not api_key or not access_token:
        return None, "Missing api_key/access_token"
    url = f"https://api.kite.trade/quote?i={instrument}"
    headers = {"Authorization": f"token {api_key}:{access_token}"}
    payload, err = _request_json(url, headers=headers)
    if err:
        return None, err
    data = (payload or {}).get("data", {})
    if instrument in data and isinstance(data[instrument], dict):
        if "last_price" in data[instrument]:
            return float(data[instrument]["last_price"]), ""
    out = _extract_first_float(payload)
    return (out, "") if out is not None else (None, "LTP not found in response")


def fyers_sdk_available() -> bool:
    return _fyers_model is not None


def _strip_auth_value(raw: Any) -> str:
    s = str(raw or "").strip().strip('"').strip("'")
    if not s:
        return ""
    s = re.sub(r"^authorization\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    low = s.lower()
    if low.startswith("bearer "):
        s = s[7:].strip()
    low = s.lower()
    if low.startswith("token "):
        s = s[6:].strip()
    return s


def _split_credential_pair(raw: str) -> Optional[Tuple[str, str]]:
    if ":" not in str(raw or ""):
        return None
    left, right = str(raw).split(":", 1)
    left = _strip_auth_value(left)
    right = _strip_auth_value(right)
    if not left or not right:
        return None
    return left, right


def normalize_mstock_typea_credentials(api_key: str, access_token: str) -> Tuple[str, str]:
    """
    Accepts:
      - api_key + access_token
      - combined "<api_key>:<access_token>" in either field
      - wrapped values like "Bearer <token>" or "token <api_key>:<access_token>"
    """
    key = _strip_auth_value(api_key)
    tok = _strip_auth_value(access_token)

    pair_from_key = _split_credential_pair(key)
    if pair_from_key:
        key = pair_from_key[0]
        if not tok:
            tok = pair_from_key[1]

    pair_from_token = _split_credential_pair(tok)
    if pair_from_token:
        key, tok = pair_from_token

    return _strip_auth_value(key), _strip_auth_value(tok)


def normalize_fyers_credentials(client_id: str, access_token: str) -> Tuple[str, str]:
    """
    Accepts:
      - client_id + access_token
      - combined "<client_id>:<access_token>" in either field
    """
    cid = str(client_id or "").strip()
    tok = str(access_token or "").strip()

    if ":" in cid and not tok:
        left, right = cid.split(":", 1)
        cid = left.strip()
        tok = right.strip()

    if ":" in tok:
        left, right = tok.split(":", 1)
        left = left.strip()
        right = right.strip()
        if right:
            # Common noob input: paste "client_id:token" into access token field.
            if not cid and left:
                cid = left
                tok = right
            elif left == cid:
                tok = right

    return cid, tok


def _extract_fyers_ltp(payload: Any, symbol: str = "") -> Optional[float]:
    """
    Parse FYERS quote payload safely.
    Avoid treating metadata fields like `code: 200` as price.
    """
    sym = str(symbol or "").strip().upper()

    def _pick_price(row_obj: Any) -> Optional[float]:
        if not isinstance(row_obj, dict):
            return None
        # v contains the actual quote block in FYERS responses.
        cand_blocks: List[Any] = [row_obj.get("v")]
        cand_blocks.append(row_obj)
        for blk in cand_blocks:
            if not isinstance(blk, dict):
                continue
            for key in (
                "lp",
                "ltp",
                "last_price",
                "lastTradedPrice",
                "last_traded_price",
                "close",
                "price",
                ):
                if key in blk:
                    v = _extract_first_float(blk.get(key))
                    if v is not None and float(v) > 0:
                        return float(v)
            bid = _extract_first_float(blk.get("bid")) if "bid" in blk else None
            ask = _extract_first_float(blk.get("ask")) if "ask" in blk else None
            if bid is not None and ask is not None and bid > 0 and ask > 0:
                return float((float(bid) + float(ask)) / 2.0)
        return None

    if isinstance(payload, dict):
        d = payload.get("d")
        rows: List[dict] = []
        if isinstance(d, list):
            rows = [r for r in d if isinstance(r, dict)]
        elif isinstance(d, dict):
            rows = [d]

        # Try exact symbol match first.
        if rows and sym:
            for row in rows:
                n = str(row.get("n", row.get("symbol", "")) or "").strip().upper()
                if n and n != sym:
                    continue
                out = _pick_price(row)
                if out is not None:
                    return out

        # Any row with a valid quote.
        for row in rows:
            out = _pick_price(row)
            if out is not None:
                return out

        # Some responses may place lp fields at top-level.
        out = _pick_price(payload)
        if out is not None:
            return out

        return None

    if isinstance(payload, list):
        for row in payload:
            out = _pick_price(row)
            if out is not None:
                return out
    return None


def _fetch_fyers_ltp_http(client_id: str, access_token: str, symbol: str) -> Tuple[Optional[float], str]:
    """
    Fyers quote endpoint (best-effort parsing).
    Supports common v3 auth styles seen across apps:
      - Authorization: <client_id>:<access_token>
      - Authorization: Bearer <access_token>
      - Authorization: <client_id>-<app_id_hash>:<access_token>  (when client_id already contains -100)
    """
    if not client_id or not access_token:
        return None, "Missing client_id/access_token"
    if not symbol:
        return None, "Missing fyers symbol"

    cid = str(client_id).strip()
    tok = str(access_token).strip()
    urls = [
        "https://api-t1.fyers.in/data/quotes",
        "https://api.fyers.in/data/quotes",
    ]
    candidate_headers: List[Dict[str, str]] = [
        {"Authorization": f"{cid}:{tok}"},
        {"Authorization": f"Bearer {tok}"},
    ]
    if "-" in cid:
        app_id, app_hash = cid.split("-", 1)
        if app_id and app_hash:
            candidate_headers.append({"Authorization": f"{app_id}-{app_hash}:{tok}"})

    # Keep unique header variants in order.
    dedup: List[Dict[str, str]] = []
    seen: set[str] = set()
    for h in candidate_headers:
        key = h.get("Authorization", "")
        if key and key not in seen:
            seen.add(key)
            dedup.append(h)

    last_err = "Request failed"
    for url in urls:
        for headers in dedup:
            payload, err = _request_json(url, headers=headers, method="GET", params={"symbols": symbol})
            if err:
                last_err = err
                continue
            if isinstance(payload, dict) and str(payload.get("s", "")).lower() == "error":
                code = payload.get("code", "")
                msg = payload.get("message", "request rejected")
                last_err = f"FYERS {code}: {msg}".strip(": ")
                continue
            out = _extract_fyers_ltp(payload, symbol=symbol)
            if out is not None:
                return out, ""
            last_err = "LTP not found in response"
    return None, last_err


def _fetch_fyers_ltp_sdk(client_id: str, access_token: str, symbol: str) -> Tuple[Optional[float], str]:
    if _fyers_model is None:
        return None, "fyers-apiv3 not installed"
    if not client_id or not access_token:
        return None, "Missing client_id/access_token"
    if not symbol:
        return None, "Missing fyers symbol"
    try:
        fyers = _fyers_model.FyersModel(
            client_id=str(client_id).strip(),
            token=str(access_token).strip(),
            is_async=False,
            log_path="",
        )
        payload = fyers.quotes(data={"symbols": str(symbol).strip()})
    except Exception as e:
        return None, f"FYERS SDK error: {e}"

    if isinstance(payload, dict) and str(payload.get("s", "")).lower() == "error":
        code = payload.get("code", "")
        msg = payload.get("message", "request rejected")
        return None, f"FYERS {code}: {msg}".strip(": ")

    out = _extract_fyers_ltp(payload, symbol=symbol)
    if out is None:
        return None, "LTP not found in FYERS SDK response"
    return float(out), ""


def fetch_fyers_ltp(
    client_id: str,
    access_token: str,
    symbol: str,
    mode: str = "auto",
) -> Tuple[Optional[float], str]:
    """
    mode:
      - auto (default): fyers-apiv3 SDK first, then HTTP fallback
      - sdk: use only fyers-apiv3 SDK
      - http: use only HTTP quote endpoint
    """
    cid, tok = normalize_fyers_credentials(client_id, access_token)
    m = str(mode or "auto").strip().lower()
    if m not in {"auto", "sdk", "http"}:
        m = "auto"
    sym = str(symbol or "").strip().upper()
    rate_key = f"{cid}:{sym}"
    now_ts = time.time()

    cached = _FYERS_LTP_CACHE.get(rate_key)
    if cached:
        cached_ts = float(cached.get("ts", 0.0) or 0.0)
        cached_ltp = cached.get("ltp")
        if (now_ts - cached_ts) <= max(0.1, float(FYERS_LTP_CACHE_TTL_SEC)):
            try:
                cpx = float(cached_ltp)
                if cpx > 0:
                    return cpx, ""
            except Exception:
                pass

    wait_rl = float(_FYERS_LTP_RATE_LIMIT_UNTIL.get(rate_key, 0.0) or 0.0) - now_ts
    if wait_rl > 0:
        return None, f"FYERS rate limited (HTTP 429). Retry after {wait_rl:.1f}s."

    wait_err = float(_FYERS_LTP_ERROR_UNTIL.get(rate_key, 0.0) or 0.0) - now_ts
    if wait_err > 0:
        return None, f"FYERS quote cooldown active. Retry after {wait_err:.1f}s."

    def _is_rate_limited(err_msg: str) -> bool:
        e = str(err_msg or "").lower()
        return ("429" in e) or ("too many" in e) or ("rate limit" in e)

    def _mark_rate_limited() -> str:
        cooldown = max(1.0, float(FYERS_LTP_429_COOLDOWN_SEC))
        _FYERS_LTP_RATE_LIMIT_UNTIL[rate_key] = time.time() + cooldown
        return f"FYERS rate limited (HTTP 429). Cooldown {int(cooldown)}s."

    def _mark_error_cooldown() -> None:
        cooldown = max(0.0, float(FYERS_LTP_ERROR_COOLDOWN_SEC))
        if cooldown > 0:
            _FYERS_LTP_ERROR_UNTIL[rate_key] = time.time() + cooldown

    if m in {"auto", "sdk"}:
        ltp, err = _fetch_fyers_ltp_sdk(cid, tok, symbol)
        if not err and ltp is not None:
            _FYERS_LTP_CACHE[rate_key] = {"ts": time.time(), "ltp": float(ltp)}
            _FYERS_LTP_RATE_LIMIT_UNTIL.pop(rate_key, None)
            _FYERS_LTP_ERROR_UNTIL.pop(rate_key, None)
            return ltp, ""
        if err and _is_rate_limited(err):
            return None, _mark_rate_limited()
        if m == "sdk":
            _mark_error_cooldown()
            return None, err or "FYERS SDK quote failed"
        sdk_err = err or "FYERS SDK quote failed"
    else:
        sdk_err = ""

    ltp, err = _fetch_fyers_ltp_http(cid, tok, symbol)
    if not err and ltp is not None:
        _FYERS_LTP_CACHE[rate_key] = {"ts": time.time(), "ltp": float(ltp)}
        _FYERS_LTP_RATE_LIMIT_UNTIL.pop(rate_key, None)
        _FYERS_LTP_ERROR_UNTIL.pop(rate_key, None)
        return ltp, ""
    if sdk_err:
        final_err = f"{sdk_err} | HTTP fallback: {err or 'failed'}"
    else:
        final_err = err or "FYERS HTTP quote failed"
    if _is_rate_limited(final_err):
        return None, _mark_rate_limited()
    _mark_error_cooldown()
    return None, final_err


def fyers_generate_authcode_url(
    client_id: str,
    redirect_uri: str,
    state: str = "state",
    scope: str = "",
    nonce: str = "",
    response_type: str = "code",
    grant_type: str = "authorization_code",
    secret_key: str = "",
) -> Tuple[Optional[str], str]:
    if _fyers_model is None:
        return None, "fyers-apiv3 not installed"

    cid, _ = normalize_fyers_credentials(client_id, "")
    redir = str(redirect_uri or "").strip()
    if not cid:
        return None, "Missing client_id"
    if not redir:
        return None, "Missing redirect_uri"

    try:
        kwargs: Dict[str, Any] = {
            "client_id": cid,
            "redirect_uri": redir,
            "response_type": str(response_type or "code"),
            "state": str(state or "state"),
            "grant_type": str(grant_type or "authorization_code"),
        }
        sk = str(secret_key or "").strip()
        if sk:
            kwargs["secret_key"] = sk
        sc = str(scope or "").strip()
        if sc:
            kwargs["scope"] = sc
        nn = str(nonce or "").strip()
        if nn:
            kwargs["nonce"] = nn
        session = _fyers_model.SessionModel(**kwargs)
        url = session.generate_authcode()
        if not isinstance(url, str) or not url.strip():
            return None, "FYERS auth URL generation failed"
        return url.strip(), ""
    except Exception as e:
        return None, f"FYERS auth URL error: {e}"


def fyers_extract_auth_code(auth_input: str) -> str:
    raw = str(auth_input or "").strip()
    if not raw:
        return ""

    # Common paste case: "<jwt_auth_code>&state=...".
    if "&" in raw and "://" not in raw and not raw.startswith("?"):
        first = str(raw.split("&", 1)[0] or "").strip()
        if first:
            raw = first

    # Full callback URL case.
    if "://" in raw:
        try:
            parsed = urllib.parse.urlparse(raw)
            for src in (parsed.query, parsed.fragment):
                qs = urllib.parse.parse_qs(src)
                for key in ("auth_code", "code", "authCode"):
                    vals = qs.get(key) or []
                    if vals and str(vals[0]).strip():
                        return str(vals[0]).strip()
        except Exception:
            pass

    # Query-only case.
    if raw.startswith("?"):
        try:
            qs = urllib.parse.parse_qs(raw[1:])
            for key in ("auth_code", "code", "authCode"):
                vals = qs.get(key) or []
                if vals and str(vals[0]).strip():
                    return str(vals[0]).strip()
        except Exception:
            pass

    # Loose text case: "...auth_code=XYZ..." or "...code=XYZ..."
    m = re.search(r"(?:auth_code|code)\s*=\s*([^&\s]+)", raw)
    if m:
        return urllib.parse.unquote_plus(str(m.group(1)).strip())

    # "auth_code=XYZ" (without URL) typed directly.
    if raw.lower().startswith("auth_code="):
        return str(raw.split("=", 1)[1] or "").strip()
    if raw.lower().startswith("code="):
        return str(raw.split("=", 1)[1] or "").strip()

    # Already a plain code.
    return raw


def fyers_exchange_auth_code_for_token(
    client_id: str,
    secret_key: str,
    redirect_uri: str,
    auth_input: str,
    state: str = "state",
    scope: str = "",
    nonce: str = "",
    response_type: str = "code",
    grant_type: str = "authorization_code",
) -> Tuple[Optional[str], Dict[str, Any], str]:
    if _fyers_model is None:
        return None, {}, "fyers-apiv3 not installed"

    cid, _ = normalize_fyers_credentials(client_id, "")
    redir = str(redirect_uri or "").strip()
    sk = str(secret_key or "").strip()
    auth_code = fyers_extract_auth_code(auth_input)

    if not cid:
        return None, {}, "Missing client_id"
    if not sk:
        return None, {}, "Missing secret_key"
    if not redir:
        return None, {}, "Missing redirect_uri"
    if not auth_code:
        return None, {}, "Missing auth_code"

    try:
        kwargs: Dict[str, Any] = {
            "client_id": cid,
            "secret_key": sk,
            "redirect_uri": redir,
            "response_type": str(response_type or "code"),
            "state": str(state or "state"),
            "grant_type": str(grant_type or "authorization_code"),
        }
        sc = str(scope or "").strip()
        if sc:
            kwargs["scope"] = sc
        nn = str(nonce or "").strip()
        if nn:
            kwargs["nonce"] = nn

        session = _fyers_model.SessionModel(**kwargs)
        session.set_token(auth_code)
        payload = session.generate_token()
    except Exception as e:
        return None, {}, f"FYERS token exchange error: {e}"

    data = payload if isinstance(payload, dict) else {"raw": payload}
    if isinstance(payload, dict) and str(payload.get("s", "")).lower() == "error":
        msg = payload.get("message", "request rejected")
        code = payload.get("code", "")
        return None, data, f"FYERS {code}: {msg}".strip(": ")

    token = ""
    if isinstance(payload, dict):
        for k in ("access_token", "accessToken", "token"):
            v = payload.get(k)
            if isinstance(v, str) and v.strip():
                token = v.strip()
                break
        if not token and isinstance(payload.get("data"), dict):
            for k in ("access_token", "accessToken", "token"):
                v = payload["data"].get(k)
                if isinstance(v, str) and v.strip():
                    token = v.strip()
                    break

    if not token:
        return None, data, "Access token not found in FYERS response"
    return token, data, ""


def upstox_generate_auth_url(
    api_key: str,
    redirect_uri: str,
    state: str = "shakti_upstox",
    response_type: str = "code",
) -> Tuple[Optional[str], str]:
    key = str(api_key or "").strip()
    redir = str(redirect_uri or "").strip()
    if not key:
        return None, "Missing api_key"
    if not redir:
        return None, "Missing redirect_uri"
    q = urllib.parse.urlencode(
        {
            "client_id": key,
            "redirect_uri": redir,
            "response_type": str(response_type or "code"),
            "state": str(state or "shakti_upstox"),
        }
    )
    return f"https://api.upstox.com/v2/login/authorization/dialog?{q}", ""


def upstox_extract_auth_code(auth_input: str) -> str:
    raw = str(auth_input or "").strip()
    if not raw:
        return ""
    if "&" in raw and "://" not in raw and not raw.startswith("?"):
        first = str(raw.split("&", 1)[0] or "").strip()
        if first:
            raw = first

    if "://" in raw:
        try:
            parsed = urllib.parse.urlparse(raw)
            for src in (parsed.query, parsed.fragment):
                qs = urllib.parse.parse_qs(src)
                vals = qs.get("code") or []
                if vals and str(vals[0]).strip():
                    return str(vals[0]).strip()
        except Exception:
            pass

    if raw.startswith("?"):
        try:
            qs = urllib.parse.parse_qs(raw[1:])
            vals = qs.get("code") or []
            if vals and str(vals[0]).strip():
                return str(vals[0]).strip()
        except Exception:
            pass

    m = re.search(r"(?:^|[?&\\s])code\\s*=\\s*([^&\\s]+)", raw)
    if m:
        return urllib.parse.unquote_plus(str(m.group(1)).strip())
    if raw.lower().startswith("code="):
        return str(raw.split("=", 1)[1] or "").strip()
    return raw


def upstox_exchange_auth_code_for_token(
    api_key: str,
    api_secret: str,
    redirect_uri: str,
    auth_input: str,
    grant_type: str = "authorization_code",
) -> Tuple[Optional[str], Dict[str, Any], str]:
    key = str(api_key or "").strip()
    sec = str(api_secret or "").strip()
    redir = str(redirect_uri or "").strip()
    code = upstox_extract_auth_code(auth_input)
    if not key:
        return None, {}, "Missing api_key"
    if not sec:
        return None, {}, "Missing api_secret"
    if not redir:
        return None, {}, "Missing redirect_uri"
    if not code:
        return None, {}, "Missing auth_code"
    url = "https://api.upstox.com/v2/login/authorization/token"
    headers = {
        "accept": "application/json",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    body = {
        "code": code,
        "client_id": key,
        "client_secret": sec,
        "redirect_uri": redir,
        "grant_type": str(grant_type or "authorization_code"),
    }
    try:
        resp = requests.post(url, headers=headers, data=body, timeout=max(3.0, LIVE_HTTP_TIMEOUT_SEC))
        payload = resp.json() if resp.content else {}
    except Exception as e:
        return None, {}, f"Upstox token exchange error: {e}"

    if resp.status_code != 200:
        msg = ""
        if isinstance(payload, dict):
            msg = str(payload.get("errors") or payload.get("message") or payload.get("status") or "").strip()
        return None, payload if isinstance(payload, dict) else {}, f"Upstox token HTTP {resp.status_code}: {msg}".strip(": ")

    data = payload.get("data") if isinstance(payload, dict) and isinstance(payload.get("data"), dict) else {}
    token = str(data.get("access_token", "") or "").strip()
    if not token and isinstance(payload, dict):
        token = str(payload.get("access_token", "") or "").strip()
    if not token:
        return None, payload if isinstance(payload, dict) else {}, "Access token not found in Upstox response"
    return token, payload if isinstance(payload, dict) else {}, ""


def _extract_upstox_ltp(payload: Any, instrument_key: str = "") -> Optional[float]:
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    ikey = str(instrument_key or "").strip()

    def _from_row(row: Any) -> Optional[float]:
        if not isinstance(row, dict):
            return None
        for k in ("last_price", "ltp", "lp", "close", "price"):
            if k in row:
                v = _extract_first_float(row.get(k))
                if v is not None and float(v) > 0:
                    return float(v)
        return None

    if ikey and ikey in data:
        out = _from_row(data.get(ikey))
        if out is not None:
            return out

    for row in data.values():
        out = _from_row(row)
        if out is not None:
            return out
    return None


def _upstox_rate_bucket(access_token: str) -> str:
    tok = str(access_token or "").strip()
    if not tok:
        return "anon"
    return hashlib.sha1(tok.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _upstox_ltp_cache_key(access_token: str, instrument_key: str) -> str:
    return f"{_upstox_rate_bucket(access_token)}:{str(instrument_key or '').strip()}"


def _upstox_ltp_cache_get(cache_key: str) -> Optional[float]:
    row = _UPSTOX_LTP_CACHE.get(cache_key)
    if not row:
        return None
    ts = float(row.get("ts", 0.0) or 0.0)
    if (time.time() - ts) > max(0.0, float(UPSTOX_LTP_CACHE_TTL_SEC)):
        return None
    val = row.get("ltp")
    try:
        out = float(val)
    except Exception:
        return None
    return out if out > 0 else None


def _upstox_ltp_cache_set(cache_key: str, ltp: float) -> None:
    try:
        out = float(ltp)
    except Exception:
        return
    if out <= 0:
        return
    _UPSTOX_LTP_CACHE[cache_key] = {"ts": time.time(), "ltp": out}


def fetch_upstox_ltp(api_key: str, access_token: str, instrument_key: str) -> Tuple[Optional[float], str]:
    if not access_token:
        return None, "Missing upstox access_token"
    if not instrument_key:
        return None, "Missing upstox instrument_key"
    tok = str(access_token).strip()
    ikey = str(instrument_key).strip()
    headers = {
        "accept": "application/json",
        "Api-Version": "2.0",
        "Authorization": tok if tok.lower().startswith("bearer ") else f"Bearer {tok}",
    }
    key = str(api_key or "").strip()
    if key:
        headers["client_id"] = key

    rate_key = _upstox_rate_bucket(tok)
    now_ts = time.time()
    cool_until = float(_UPSTOX_LTP_RATE_LIMIT_UNTIL.get(rate_key, 0.0) or 0.0)
    if now_ts < cool_until:
        wait_s = max(0.1, cool_until - now_ts)
        return None, f"Upstox rate limited (HTTP 429). Retry after {wait_s:.1f}s."

    cache_key = _upstox_ltp_cache_key(tok, ikey)
    cached_ltp = _upstox_ltp_cache_get(cache_key)
    if cached_ltp is not None:
        return float(cached_ltp), ""

    urls = [
        "https://api.upstox.com/v3/market-quote/ltp",
        "https://api.upstox.com/v2/market-quote/ltp",
    ]
    last_err = "Upstox quote failed"
    configured_attempts = max(1, int(UPSTOX_LTP_MAX_RETRIES) + 1)
    hard_attempt_cap = max(1, int(UPSTOX_LTP_HARD_MAX_ATTEMPTS))
    max_attempts = min(configured_attempts, hard_attempt_cap)
    rate_limited = False

    def _request_ltp_json(url: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        try:
            resp = requests.get(
                url=url,
                headers=headers,
                params={"instrument_key": ikey},
                timeout=max(5.0, float(UPSTOX_LTP_TIMEOUT_SEC)),
            )
        except Exception as e:
            return None, str(e)
        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"
        try:
            return resp.json(), None
        except Exception as e:
            return None, f"Invalid JSON: {e}"

    for attempt in range(max_attempts):
        url = urls[min(attempt, len(urls) - 1)]
        payload, err = _request_ltp_json(url)
        if err:
            err_l = str(err).lower()
            if "429" in err_l:
                rate_limited = True
                _UPSTOX_LTP_RATE_LIMIT_UNTIL[rate_key] = time.time() + max(1.0, float(UPSTOX_LTP_429_COOLDOWN_SEC))
                last_err = f"Upstox rate limited (HTTP 429). Cooldown {int(max(1.0, float(UPSTOX_LTP_429_COOLDOWN_SEC)))}s."
            else:
                last_err = str(err)
            if attempt < (max_attempts - 1):
                time.sleep(max(0.25, float(UPSTOX_LTP_RETRY_SEC) * (attempt + 1)))
            continue

        if isinstance(payload, dict):
            status = str(payload.get("status", "") or "").lower()
            if status == "error":
                msg = str(payload.get("message", "request rejected") or "request rejected")
                if "too many" in msg.lower() or "429" in msg:
                    rate_limited = True
                    _UPSTOX_LTP_RATE_LIMIT_UNTIL[rate_key] = time.time() + max(1.0, float(UPSTOX_LTP_429_COOLDOWN_SEC))
                    last_err = f"Upstox rate limited (HTTP 429). Cooldown {int(max(1.0, float(UPSTOX_LTP_429_COOLDOWN_SEC)))}s."
                else:
                    last_err = msg
                if attempt < (max_attempts - 1):
                    time.sleep(max(0.25, float(UPSTOX_LTP_RETRY_SEC) * (attempt + 1)))
                continue

        out = _extract_upstox_ltp(payload, instrument_key=ikey)
        if out is not None:
            _UPSTOX_LTP_RATE_LIMIT_UNTIL.pop(rate_key, None)
            _upstox_ltp_cache_set(cache_key, float(out))
            return float(out), ""
        last_err = "LTP not found in Upstox response"
        if attempt < (max_attempts - 1):
            time.sleep(max(0.25, float(UPSTOX_LTP_RETRY_SEC) * (attempt + 1)))

    return None, last_err


def _upstox_auth_headers(api_key: str, access_token: str, api_version: str = "2.0") -> Dict[str, str]:
    tok = str(access_token or "").strip()
    headers = {
        "accept": "application/json",
        "Api-Version": str(api_version or "2.0"),
        "Authorization": tok if tok.lower().startswith("bearer ") else f"Bearer {tok}",
    }
    key = str(api_key or "").strip()
    if key:
        headers["client_id"] = key
    return headers


def _upstox_interval(interval: str) -> str:
    raw = str(interval or "").strip().lower()
    alias = {
        "1m": "1minute",
        "1min": "1minute",
        "1minute": "1minute",
        "3m": "3minute",
        "3min": "3minute",
        "3minute": "3minute",
        "5m": "5minute",
        "5min": "5minute",
        "5minute": "5minute",
        "10m": "10minute",
        "10min": "10minute",
        "10minute": "10minute",
        "15m": "15minute",
        "15min": "15minute",
        "15minute": "15minute",
        "30m": "30minute",
        "30min": "30minute",
        "30minute": "30minute",
        "60m": "60minute",
        "60min": "60minute",
        "1h": "60minute",
        "60minute": "60minute",
        "day": "day",
        "1d": "day",
    }
    return alias.get(raw, "15minute")


def _upstox_interval_v3_parts(interval: str) -> tuple[str, str]:
    iv = _upstox_interval(interval)
    if iv == "day":
        return "days", "1"
    if iv.endswith("minute"):
        n = iv.replace("minute", "").strip()
        if not n:
            n = "1"
        return "minutes", n
    return "minutes", "15"


def _upstox_history_ts(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is not None:
            try:
                return dt.astimezone(_UPSTOX_HIST_TZ).replace(tzinfo=None)
            except Exception:
                return dt.replace(tzinfo=None)
        return dt
    if isinstance(value, (int, float)):
        v = float(value)
        if v > 1_000_000_000_000:
            v = v / 1000.0
        try:
            dt = datetime.fromtimestamp(v, tz=_UPSTOX_HIST_TZ)
            return dt.replace(tzinfo=None)
        except Exception:
            return None
    s = str(value).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone(_UPSTOX_HIST_TZ).replace(tzinfo=None)
        return dt
    except Exception:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d-%m-%Y %H:%M:%S", "%d-%m-%Y"):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            continue
    return None


def openchart_sdk_available() -> bool:
    return _openchart_nsedata is not None


def _openchart_interval(interval: str) -> str:
    raw = str(interval or "").strip().lower()
    alias = {
        "1m": "1m",
        "1min": "1m",
        "1minute": "1m",
        "3m": "5m",        # openchart has no 3m
        "3min": "5m",
        "3minute": "5m",
        "5m": "5m",
        "5min": "5m",
        "5minute": "5m",
        "10m": "10m",
        "10min": "10m",
        "10minute": "10m",
        "15m": "15m",
        "15min": "15m",
        "15minute": "15m",
        "30m": "30m",
        "30min": "30m",
        "30minute": "30m",
        "60m": "1h",
        "60min": "1h",
        "1h": "1h",
        "60minute": "1h",
        "day": "1d",
        "1d": "1d",
    }
    return alias.get(raw, "15m")


def _openchart_norm(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def _openchart_pick_symbol_row(search_df: pd.DataFrame, query: str) -> Optional[Dict[str, str]]:
    if search_df is None or search_df.empty:
        return None
    required = {"symbol", "scripcode", "description", "type"}
    for col in required:
        if col not in search_df.columns:
            search_df[col] = ""

    qnorm = _openchart_norm(query)
    best_score = -10**9
    best_row: Optional[Dict[str, str]] = None

    for _, row in search_df.iterrows():
        sym = str(row.get("symbol", "") or "").strip()
        tok = str(row.get("scripcode", "") or "").strip()
        typ = str(row.get("type", "") or "").strip()
        desc = str(row.get("description", "") or "").strip()
        if not sym or not tok:
            continue
        sym_norm = _openchart_norm(sym)
        desc_norm = _openchart_norm(desc)
        score = 0
        if qnorm and sym_norm == qnorm:
            score += 1200
        if qnorm and sym_norm.startswith(qnorm):
            score += 500
        if qnorm and qnorm in sym_norm:
            score += 350
        if qnorm and qnorm in desc_norm:
            score += 220
        if "OPTION" in str(typ).upper():
            score += 60
        if str(sym).upper().endswith("-EQ"):
            score -= 50
        if score > best_score:
            best_score = score
            best_row = {
                "symbol": sym,
                "scripcode": tok,
                "type": typ,
                "description": desc,
            }

    if best_row and best_score > 0:
        return best_row
    return None


def _openchart_to_rows(df: pd.DataFrame, from_use: datetime, to_use: datetime) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []

    cols = {str(c).strip().lower(): c for c in df.columns}
    open_col = cols.get("open")
    high_col = cols.get("high")
    low_col = cols.get("low")
    close_col = cols.get("close")
    vol_col = cols.get("volume") or cols.get("vol")

    if open_col is None or high_col is None or low_col is None or close_col is None:
        return []

    hours: List[int] = []
    for idx in df.index:
        ts_raw = _upstox_history_ts(idx)
        if isinstance(ts_raw, datetime):
            hours.append(int(ts_raw.hour))
    # openchart package currently drops UTC tz info; detect + shift to IST for intraday bars.
    utc_shift = bool(hours) and (max(hours) <= 11)

    out: List[Dict[str, Any]] = []
    seen: set[datetime] = set()
    for idx, row in df.iterrows():
        ts = _upstox_history_ts(idx)
        if not isinstance(ts, datetime):
            continue
        if utc_shift:
            try:
                ts = ts.replace(tzinfo=ZoneInfo("UTC")).astimezone(_UPSTOX_HIST_TZ).replace(tzinfo=None)
            except Exception:
                ts = ts + timedelta(hours=5, minutes=30)
        if ts < from_use or ts > to_use:
            continue
        ts = ts.replace(second=0, microsecond=0)
        if ts in seen:
            continue
        seen.add(ts)
        out.append(
            {
                "ts": ts,
                "open": _extract_first_float(row.get(open_col)),
                "high": _extract_first_float(row.get(high_col)),
                "low": _extract_first_float(row.get(low_col)),
                "close": _extract_first_float(row.get(close_col)),
                "vol": _extract_first_float(row.get(vol_col)) if vol_col is not None else 0.0,
                "oi": None,
                "underlying_price": None,
            }
        )
    out.sort(key=lambda x: x["ts"])
    return out


def fetch_openchart_historical_candles(
    symbol: str,
    segment: str = "EQ",
    interval: str = "15m",
    from_dt: Optional[datetime] = None,
    to_dt: Optional[datetime] = None,
    max_retries: int = 1,
    token: str = "",
    symbol_type: str = "",
) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    """
    Fetch historical candles from OpenChart (NSE charting endpoints).
    Returns normalized rows with keys:
      ts, open, high, low, close, vol, oi, underlying_price
    """
    if _openchart_nsedata is None:
        return None, "openchart package not installed"

    seg = str(segment or "EQ").upper().strip()
    if seg not in {"IDX", "EQ", "FO"}:
        seg = "EQ"
    iv = _openchart_interval(interval)

    to_use = to_dt or datetime.now()
    from_use = from_dt or (to_use - timedelta(days=7))
    if from_use > to_use:
        from_use, to_use = to_use, from_use

    raw_symbol = str(symbol or "").strip()
    raw_token = str(token or "").strip()
    raw_type = str(symbol_type or "").strip()
    max_attempts = max(1, int(max_retries) + 1)
    last_err = "OpenChart historical request failed"

    for attempt in range(max_attempts):
        try:
            client = _openchart_nsedata()
            use_symbol = raw_symbol
            use_token = raw_token
            use_type = raw_type

            if not use_token or not use_type:
                if not use_symbol:
                    return None, "Missing OpenChart symbol/token"
                search_df = client.search(use_symbol, segment=seg)
                if not isinstance(search_df, pd.DataFrame) or search_df.empty:
                    last_err = f"OpenChart search returned no symbols for '{use_symbol}' [{seg}]"
                    if attempt < (max_attempts - 1):
                        time.sleep(0.8 * (attempt + 1))
                    continue
                picked = _openchart_pick_symbol_row(search_df, query=use_symbol)
                if not picked:
                    last_err = f"OpenChart search parse failed for '{use_symbol}' [{seg}]"
                    if attempt < (max_attempts - 1):
                        time.sleep(0.8 * (attempt + 1))
                    continue
                use_symbol = str(picked.get("symbol", "") or "").strip() or use_symbol
                use_token = str(picked.get("scripcode", "") or "").strip()
                use_type = str(picked.get("type", "") or "").strip()

            if not use_symbol or not use_token or not use_type:
                last_err = "OpenChart symbol resolution incomplete"
                if attempt < (max_attempts - 1):
                    time.sleep(0.8 * (attempt + 1))
                continue

            df = client.historical_direct(
                token=use_token,
                symbol=use_symbol,
                symbol_type=use_type,
                start=from_use,
                end=to_use,
                interval=iv,
            )
            if not isinstance(df, pd.DataFrame) or df.empty:
                return [], ""
            return _openchart_to_rows(df=df, from_use=from_use, to_use=to_use), ""
        except Exception as e:
            last_err = f"OpenChart request failed: {e}"
            if attempt < (max_attempts - 1):
                time.sleep(0.8 * (attempt + 1))

    return None, last_err


def _extract_upstox_candle_rows(payload: Any) -> List[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    data = payload.get("data")
    raw_rows: List[Any] = []
    if isinstance(data, dict):
        for key in ("candles", "candle", "rows"):
            v = data.get(key)
            if isinstance(v, list):
                raw_rows = v
                break
        if not raw_rows and isinstance(data.get("data"), list):
            raw_rows = data.get("data") or []
    elif isinstance(data, list):
        raw_rows = data
    elif isinstance(payload.get("candles"), list):
        raw_rows = payload.get("candles") or []

    out: List[Dict[str, Any]] = []
    seen_ts: set[datetime] = set()
    for row in raw_rows:
        ts_val: Any = None
        op = hi = lo = cl = vol = oi = und = None

        if isinstance(row, list) and len(row) >= 5:
            ts_val = row[0]
            op = row[1] if len(row) > 1 else None
            hi = row[2] if len(row) > 2 else None
            lo = row[3] if len(row) > 3 else None
            cl = row[4] if len(row) > 4 else None
            vol = row[5] if len(row) > 5 else None
            oi = row[6] if len(row) > 6 else None
            und = row[7] if len(row) > 7 else None
        elif isinstance(row, dict):
            ts_val = row.get("timestamp", row.get("ts", row.get("time", row.get("datetime"))))
            op = row.get("open")
            hi = row.get("high")
            lo = row.get("low")
            cl = row.get("close")
            vol = row.get("volume", row.get("vol"))
            oi = row.get("oi", row.get("open_interest"))
            und = row.get("underlying_price", row.get("underlying"))
        else:
            continue

        ts = _upstox_history_ts(ts_val)
        if ts is None or ts in seen_ts:
            continue
        seen_ts.add(ts)
        out.append(
            {
                "ts": ts,
                "open": _extract_first_float(op),
                "high": _extract_first_float(hi),
                "low": _extract_first_float(lo),
                "close": _extract_first_float(cl),
                "vol": _extract_first_float(vol),
                "oi": _extract_first_float(oi),
                "underlying_price": _extract_first_float(und),
            }
        )
    out.sort(key=lambda x: x["ts"])
    return out


def _upstox_interval_minutes(interval: str) -> int:
    iv = _upstox_interval(interval)
    if iv == "day":
        return 24 * 60
    if iv.endswith("minute"):
        try:
            return max(1, int(iv.replace("minute", "").strip() or "1"))
        except Exception:
            return 15
    return 15


def _aggregate_upstox_rows(
    rows: List[Dict[str, Any]],
    minutes: int,
    from_use: Optional[datetime] = None,
    to_use: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    if not rows:
        return []
    bucket = max(1, int(minutes))
    if bucket <= 1:
        out = list(rows)
        if from_use is None and to_use is None:
            return out
        filtered: List[Dict[str, Any]] = []
        for row in out:
            ts = row.get("ts")
            if not isinstance(ts, datetime):
                continue
            if from_use is not None and ts < from_use:
                continue
            if to_use is not None and ts > to_use:
                continue
            filtered.append(row)
        return filtered

    df = pd.DataFrame(rows)
    if df.empty or "ts" not in df.columns:
        return []
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    df = df.dropna(subset=["ts"]).sort_values("ts")
    if df.empty:
        return []
    for col in ("open", "high", "low", "close", "vol", "oi", "underlying_price"):
        if col not in df.columns:
            df[col] = None
        df[col] = pd.to_numeric(df[col], errors="coerce")
    agg = (
        df.set_index("ts")
        .resample(f"{bucket}min", label="left", closed="left")
        .agg(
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
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    if agg.empty:
        return []
    out: List[Dict[str, Any]] = []
    for _, row in agg.iterrows():
        ts = row["ts"]
        if pd.isna(ts):
            continue
        dt = pd.Timestamp(ts).to_pydatetime()
        if from_use is not None and dt < from_use:
            continue
        if to_use is not None and dt > to_use:
            continue
        out.append(
            {
                "ts": dt,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "vol": float(row["vol"]) if not pd.isna(row["vol"]) else 0.0,
                "oi": float(row["oi"]) if not pd.isna(row["oi"]) else 0.0,
                "underlying_price": (
                    float(row["underlying_price"]) if not pd.isna(row["underlying_price"]) else None
                ),
            }
        )
    out.sort(key=lambda x: x["ts"])
    return out


def fetch_upstox_historical_candles(
    api_key: str,
    access_token: str,
    instrument_key: str,
    interval: str = "15minute",
    from_dt: Optional[datetime] = None,
    to_dt: Optional[datetime] = None,
    max_retries: int = 2,
    _allow_minute_fallback: bool = True,
) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    """
    Fetch historical candles from Upstox with robust endpoint fallback.
    Returns normalized rows with keys:
      ts, open, high, low, close, vol, oi, underlying_price
    """
    tok = str(access_token or "").strip()
    ikey = str(instrument_key or "").strip()
    if not tok:
        return None, "Missing upstox access_token"
    if not ikey:
        return None, "Missing upstox instrument_key"

    iv = _upstox_interval(interval)
    unit_v3, interval_v3 = _upstox_interval_v3_parts(interval)
    to_use = to_dt or datetime.now()
    from_use = from_dt or (to_use - timedelta(days=7))
    if from_use > to_use:
        from_use, to_use = to_use, from_use

    from_date = from_use.strftime("%Y-%m-%d")
    to_date = to_use.strftime("%Y-%m-%d")
    # Use RFC path encoding for instrument keys; quote_plus turns spaces into '+',
    # which Upstox rejects for index keys like "NSE_INDEX|Nifty 50".
    q_ikey = urllib.parse.quote(ikey, safe="")
    # Prefer V3 endpoints; keep minimal legacy fallback only where it can help.
    candidates: List[Tuple[str, Optional[Dict[str, Any]], str]] = [
        (
            f"https://api.upstox.com/v3/historical-candle/{q_ikey}/{unit_v3}/{interval_v3}/{to_date}/{from_date}",
            None,
            "3.0",
        ),
        (
            f"https://api.upstox.com/v3/historical-candle/{q_ikey}/{unit_v3}/{interval_v3}",
            {"from_date": from_date, "to_date": to_date},
            "3.0",
        ),
    ]
    if iv.endswith("minute") or iv == "day":
        candidates.extend(
            [
                (
                    f"https://api.upstox.com/v2/historical-candle/{q_ikey}/{iv}/{to_date}/{from_date}",
                    None,
                    "2.0",
                ),
                (
                    f"https://api.upstox.com/v2/historical-candle/{q_ikey}/{iv}",
                    {"from_date": from_date, "to_date": to_date},
                    "2.0",
                ),
            ]
        )
    if iv.endswith("minute"):
        # Same-day intraday endpoint can carry latest bars when range endpoints lag.
        candidates.append(
            (
                f"https://api.upstox.com/v2/historical-candle/intraday/{q_ikey}/{iv}",
                None,
                "2.0",
            )
        )

    last_err = "Upstox historical-candle request failed"
    saw_empty_success = False
    saw_out_of_window_success = False
    max_attempts = max(0, int(max_retries)) + 1
    hard_timeout_sec = max(1.0, float(UPSTOX_HISTORICAL_HARD_TIMEOUT_SEC))
    max_wait_sec = max(hard_timeout_sec, float(UPSTOX_HISTORICAL_MAX_WAIT_SEC))
    deadline = time.monotonic() + max_wait_sec

    for url, params, api_ver in candidates:
        headers = _upstox_auth_headers(api_key=api_key, access_token=tok, api_version=api_ver)
        for attempt in range(max_attempts):
            if time.monotonic() >= deadline:
                return None, f"Upstox historical fetch max_wait>{max_wait_sec:.0f}s"
            try:
                resp = requests.get(
                    url=url,
                    headers=headers,
                    params=params,
                    timeout=min(
                        10.0,
                        max(hard_timeout_sec, UPSTOX_HISTORICAL_TIMEOUT_SEC, LIVE_HTTP_TIMEOUT_SEC),
                    ),
                )
            except Exception as e:
                last_err = str(e)
                if attempt < (max_attempts - 1):
                    sleep_s = min(
                        UPSTOX_HISTORICAL_RETRY_SEC * (attempt + 1),
                        max(0.0, deadline - time.monotonic()),
                    )
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                continue

            payload: Any = {}
            if resp.content:
                try:
                    payload = resp.json()
                except Exception:
                    payload = {}

            if resp.status_code == 429:
                last_err = "Upstox rate limited (HTTP 429)"
                if attempt < (max_attempts - 1):
                    sleep_s = min(
                        max(1.0, UPSTOX_HISTORICAL_RETRY_SEC * (attempt + 1)),
                        max(0.0, deadline - time.monotonic()),
                    )
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                    continue
            if resp.status_code >= 500:
                last_err = f"Upstox HTTP {resp.status_code}"
                if attempt < (max_attempts - 1):
                    sleep_s = min(
                        UPSTOX_HISTORICAL_RETRY_SEC * (attempt + 1),
                        max(0.0, deadline - time.monotonic()),
                    )
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                    continue
            if resp.status_code != 200:
                msg = ""
                if isinstance(payload, dict):
                    msg = str(payload.get("message") or payload.get("status") or payload.get("errors") or "").strip()
                last_err = f"Upstox HTTP {resp.status_code}: {msg}".strip(": ")
                break

            if isinstance(payload, dict) and str(payload.get("status", "")).lower() == "error":
                last_err = str(payload.get("message", "request rejected") or "request rejected")
                break

            candles = _extract_upstox_candle_rows(payload)
            if not candles:
                saw_empty_success = True
                break

            out: List[Dict[str, Any]] = []
            for row in candles:
                ts = row.get("ts")
                if not isinstance(ts, datetime):
                    continue
                if ts < from_use or ts > to_use:
                    continue
                out.append(row)
            if out:
                return out, ""
            # Some endpoints return stale bars outside requested intraday window.
            # Keep trying fallback candidates (notably v2 intraday) before declaring empty.
            saw_out_of_window_success = True
            break

    if saw_empty_success or saw_out_of_window_success:
        # Upstox often returns same-day 1m candles while 15m endpoint stays empty.
        # Recover by downshifting to 1m and aggregating locally.
        minute_bucket = _upstox_interval_minutes(interval)
        if (
            bool(_allow_minute_fallback)
            and minute_bucket > 1
            and iv.endswith("minute")
        ):
            one_rows, one_err = fetch_upstox_historical_candles(
                api_key=api_key,
                access_token=tok,
                instrument_key=ikey,
                interval="1minute",
                from_dt=from_use,
                to_dt=to_use,
                max_retries=max_retries,
                _allow_minute_fallback=False,
            )
            if not one_err and one_rows:
                agg_rows = _aggregate_upstox_rows(
                    one_rows,
                    minutes=minute_bucket,
                    from_use=from_use,
                    to_use=to_use,
                )
                if agg_rows:
                    return agg_rows, ""
        return [], ""
    return None, last_err


def _upstox_master_exchange(symbol: str) -> str:
    sym = str(symbol or "").upper().strip()
    if sym in {"SENSEX", "BANKEX"}:
        return "BSE"
    return "NSE"


def _upstox_master_url(exchange: str) -> str:
    ex = "BSE" if str(exchange or "").upper().strip() == "BSE" else "NSE"
    return UPSTOX_BSE_INSTRUMENTS_URL if ex == "BSE" else UPSTOX_NSE_INSTRUMENTS_URL


def _upstox_master_disk_cache_path(exchange: str) -> Path:
    ex = "BSE" if str(exchange or "").upper().strip() == "BSE" else "NSE"
    return _UPSTOX_MASTER_DISK_CACHE_BSE_PATH if ex == "BSE" else _UPSTOX_MASTER_DISK_CACHE_NSE_PATH


def _upstox_cache_bucket(exchange: str) -> Tuple[str, Dict[str, Any]]:
    ex = "BSE" if str(exchange or "").upper().strip() == "BSE" else "NSE"
    row = _UPSTOX_INSTRUMENTS_CACHE.get(ex)
    if not isinstance(row, dict):
        row = {"ts": 0.0, "rows": []}
        _UPSTOX_INSTRUMENTS_CACHE[ex] = row
    return ex, row


def _upstox_cache_get(exchange: str = "NSE") -> Optional[List[Dict[str, Any]]]:
    ex, row = _upstox_cache_bucket(exchange)
    rows = row.get("rows")
    ts = float(row.get("ts", 0.0) or 0.0)
    if not isinstance(rows, list) or not rows:
        return _upstox_disk_cache_get(ex)
    if (time.time() - ts) <= UPSTOX_MASTER_CACHE_TTL_SEC:
        return rows
    disk_rows = _upstox_disk_cache_get(ex)
    if disk_rows:
        return disk_rows
    return rows


def _upstox_disk_cache_get(exchange: str = "NSE") -> Optional[List[Dict[str, Any]]]:
    ex = "BSE" if str(exchange or "").upper().strip() == "BSE" else "NSE"
    path = _upstox_master_disk_cache_path(ex)
    try:
        if not path.exists():
            return None
        ttl = max(60.0, float(UPSTOX_MASTER_DISK_CACHE_TTL_SEC))
        age_sec = time.time() - float(path.stat().st_mtime)
        if age_sec > ttl:
            return None
        raw = path.read_bytes()
        if not raw:
            return None
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
        rows = parsed.get("rows") if isinstance(parsed, dict) else parsed
        if not isinstance(rows, list) or not rows:
            return None
        out = [r for r in rows if isinstance(r, dict)]
        if not out:
            return None
        _, bucket = _upstox_cache_bucket(ex)
        bucket["ts"] = time.time()
        bucket["rows"] = out
        return out
    except Exception:
        return None


def _upstox_disk_cache_set(rows: List[Dict[str, Any]], exchange: str = "NSE") -> None:
    try:
        payload = {"saved_at": int(time.time()), "rows": [r for r in (rows or []) if isinstance(r, dict)]}
        if not payload["rows"]:
            return
        path = _upstox_master_disk_cache_path(exchange)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        comp = gzip.compress(raw)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(comp)
        tmp.replace(path)
    except Exception:
        return


def _upstox_cache_set(rows: List[Dict[str, Any]], exchange: str = "NSE") -> None:
    out = [r for r in (rows or []) if isinstance(r, dict)]
    _, bucket = _upstox_cache_bucket(exchange)
    bucket["ts"] = time.time()
    bucket["rows"] = out
    _upstox_disk_cache_set(out, exchange=exchange)


def upstox_fetch_instruments_master(exchange: str = "NSE", force_refresh: bool = False) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    ex = "BSE" if str(exchange or "").upper().strip() == "BSE" else "NSE"
    if not force_refresh:
        cached = _upstox_cache_get(ex)
        if cached is not None:
            return cached, ""
    try:
        resp = requests.get(_upstox_master_url(ex), timeout=max(8.0, LIVE_HTTP_TEXT_TIMEOUT_SEC))
        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"
        raw = resp.content or b""
        if not raw:
            return None, "Empty Upstox instruments payload"
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        text = raw.decode("utf-8", errors="replace")
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            return None, "Invalid Upstox instruments format"
        rows = [r for r in parsed if isinstance(r, dict)]
        if not rows:
            fallback = _upstox_cache_get(ex)
            if fallback:
                return fallback, ""
            return None, f"No instruments in Upstox {ex} master"
        _upstox_cache_set(rows, exchange=ex)
        return rows, ""
    except Exception as e:
        fallback = _upstox_cache_get(ex)
        if fallback:
            return fallback, ""
        return None, f"Upstox {ex} instruments fetch failed: {e}"


def upstox_fetch_instruments_master_nse(force_refresh: bool = False) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    return upstox_fetch_instruments_master(exchange="NSE", force_refresh=force_refresh)


def upstox_fetch_instruments_master_bse(force_refresh: bool = False) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    return upstox_fetch_instruments_master(exchange="BSE", force_refresh=force_refresh)


def _upstox_norm(s: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s or "").upper())


def _first_non_empty(row: Dict[str, Any], keys: tuple[str, ...], default: Any = "") -> Any:
    for key in keys:
        if key in row:
            val = row.get(key)
            if val is None:
                continue
            if isinstance(val, str):
                if val.strip():
                    return val
                continue
            return val
    return default


def _upstox_parse_expiry(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        if v > 1_000_000_000_000:
            try:
                return datetime.fromtimestamp(v / 1000.0)
            except Exception:
                pass
        if v > 1_000_000_000:
            try:
                return datetime.fromtimestamp(v)
            except Exception:
                pass
    s = str(value).strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        pass
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d%b%Y", "%d%b%y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            continue
    return None


def _upstox_option_side(row: Dict[str, Any]) -> str:
    for key in ("option_type", "optionType", "opttype", "opt_type"):
        raw = str(row.get(key, "") or "").upper().strip()
        if raw in {"CE", "PE"}:
            return raw
    inst = str(_first_non_empty(row, ("instrument_type", "instrumentType", "instrumenttype", "type"), "") or "").upper().strip()
    if inst in {"CE", "PE"}:
        return inst
    tsym = _upstox_norm(_first_non_empty(row, ("trading_symbol", "tradingSymbol", "tradingsymbol", "symbol"), ""))
    if tsym.endswith("CE"):
        return "CE"
    if tsym.endswith("PE"):
        return "PE"
    return ""


def _upstox_strike_distance(row_strike: float, target: float) -> float:
    vals = [float(row_strike)]
    for scale in (10.0, 100.0, 1000.0, 10000.0):
        vals.append(float(row_strike) / scale)
        vals.append(float(row_strike) * scale)
    return min(abs(v - float(target)) for v in vals)


def upstox_resolve_underlying_instrument_key(symbol: str) -> Tuple[Optional[str], str]:
    sym = str(symbol or "").upper().strip()
    if not sym:
        return None, "Missing symbol"
    exchange = _upstox_master_exchange(sym)
    rows, err = upstox_fetch_instruments_master(exchange=exchange, force_refresh=False)
    if err or not rows:
        return None, err or "Unable to load Upstox instruments"

    aliases = {_upstox_norm(sym)}
    for a in UPSTOX_INDEX_ALIASES.get(sym, []):
        aliases.add(_upstox_norm(a))

    candidates: List[Tuple[int, str]] = []
    for r in rows:
        key = str(_first_non_empty(r, ("instrument_key", "instrumentKey", "token", "instrument_token"), "") or "").strip()
        if not key:
            continue
        segment = str(_first_non_empty(r, ("segment", "exchange_segment", "exchange", "segment_name"), "") or "").upper()
        inst = str(_first_non_empty(r, ("instrument_type", "instrumentType", "instrumenttype", "type"), "") or "").upper()
        tsym = _upstox_norm(_first_non_empty(r, ("trading_symbol", "tradingSymbol", "tradingsymbol", "symbol"), ""))
        underlying = _upstox_norm(_first_non_empty(r, ("underlying_symbol", "underlyingSymbol", "underlying", "name"), ""))

        score = 0
        if (
            (exchange == "NSE" and ("NSE_INDEX" in segment or segment == "INDEX"))
            or (exchange == "BSE" and ("BSE_INDEX" in segment or segment == "INDEX"))
        ):
            if tsym in aliases:
                score += 100
            elif underlying in aliases:
                score += 70
            if inst == "INDEX":
                score += 10
        elif (
            (exchange == "NSE" and ("NSE_EQ" in segment or segment in {"NSE", "EQ"}))
            or (exchange == "BSE" and ("BSE_EQ" in segment or segment in {"BSE", "EQ"}))
        ):
            if tsym in aliases:
                score += 90
            if inst in {"EQ", "BE"}:
                score += 5
        if score > 0:
            candidates.append((score, key))

    if not candidates:
        return None, "No matching Upstox underlying instrument key"
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1], ""


def upstox_resolve_option_instrument_key(
    symbol: str,
    option_type: str,
    expiry: Any,
    strike: Any,
) -> Tuple[Optional[str], str]:
    sym = str(symbol or "").upper().strip()
    side = str(option_type or "").upper().strip()
    if side not in {"CE", "PE"}:
        return None, "Invalid option_type"
    try:
        strike_val = float(strike)
    except Exception:
        return None, "Invalid strike"
    exp_dt = _upstox_parse_expiry(expiry)
    if exp_dt is None:
        return None, "Invalid expiry"

    exchange = _upstox_master_exchange(sym)
    rows, err = upstox_fetch_instruments_master(exchange=exchange, force_refresh=False)
    if err or not rows:
        return None, err or "Unable to load Upstox instruments"

    aliases = {_upstox_norm(sym)}
    for a in UPSTOX_INDEX_ALIASES.get(sym, []):
        aliases.add(_upstox_norm(a))

    def _resolve(rows_in: List[Dict[str, Any]]) -> Optional[str]:
        best: List[Tuple[int, str]] = []
        for r in rows_in:
            segment = str(_first_non_empty(r, ("segment", "exchange_segment", "exchange", "segment_name"), "") or "").upper()
            if exchange == "BSE":
                if "BSE_FO" not in segment and segment not in {"BFO", "FO"} and not segment.startswith("BFO"):
                    continue
            else:
                if "NSE_FO" not in segment and segment not in {"NFO", "FO"} and not segment.startswith("NFO"):
                    continue
            if exchange == "BSE" and "NSE" in segment:
                continue
            if exchange == "NSE" and "BSE" in segment:
                continue
            key = str(_first_non_empty(r, ("instrument_key", "instrumentKey", "token", "instrument_token"), "") or "").strip()
            if not key:
                continue
            row_under = _upstox_norm(_first_non_empty(r, ("underlying_symbol", "underlyingSymbol", "underlying", "name"), ""))
            row_tsym = _upstox_norm(_first_non_empty(r, ("trading_symbol", "tradingSymbol", "tradingsymbol", "symbol"), ""))
            if row_under not in aliases and not any(a and a in row_tsym for a in aliases):
                continue

            row_side = _upstox_option_side(r)
            inst = str(_first_non_empty(r, ("instrument_type", "instrumentType", "instrumenttype", "type"), "") or "").upper().strip()
            if row_side and row_side != side:
                continue
            if not row_side and inst in {"FUT", "FUTIDX", "FUTSTK"}:
                continue

            row_exp = _upstox_parse_expiry(_first_non_empty(r, ("expiry", "expiry_date", "expiryDate", "exp_date"), ""))
            if row_exp is None or row_exp.date() != exp_dt.date():
                continue

            try:
                row_strike = float(
                    _first_non_empty(
                        r,
                        ("strike_price", "strikePrice", "strikeprice", "strike", "exercise_price"),
                        0.0,
                    )
                    or 0.0
                )
            except Exception:
                continue
            if _upstox_strike_distance(row_strike, strike_val) > 0.5:
                continue

            score = 100
            if row_under in aliases:
                score += 20
            if row_side == side:
                score += 15
            if abs(row_strike - strike_val) <= 0.01:
                score += 10
            if row_tsym.endswith(side):
                score += 5
            best.append((score, key))

        if not best:
            return None
        best.sort(key=lambda x: x[0], reverse=True)
        return best[0][1]

    resolved = _resolve(rows)
    if resolved:
        return resolved, ""

    # Retry once with force refresh (new series/listings can lag the cached master).
    rows2, err2 = upstox_fetch_instruments_master(exchange=exchange, force_refresh=True)
    if not err2 and rows2:
        resolved2 = _resolve(rows2)
        if resolved2:
            return resolved2, ""

    return None, "No matching Upstox option instrument key"


def _dhan_base_url(api_base_url: str) -> str:
    base = str(api_base_url or "").strip()
    if not base:
        base = DHAN_API_BASE_URL
    if not base.startswith(("http://", "https://")):
        base = DHAN_API_BASE_URL
    return base.rstrip("/")


def _dhan_auth_headers(client_id: str, access_token: str) -> Dict[str, str]:
    return {
        "access-token": str(access_token or "").strip(),
        "client-id": str(client_id or "").strip(),
    }


def _dhan_norm(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def _dhan_cache_key(client_id: str, access_token: str, api_base_url: str, segment: str) -> str:
    tok_prefix = str(access_token or "")[:20]
    return f"{_dhan_base_url(api_base_url)}|{str(client_id or '').strip()}|{tok_prefix}|{str(segment or '').upper()}"


def _dhan_cache_get(client_id: str, access_token: str, api_base_url: str, segment: str) -> Optional[List[Dict[str, Any]]]:
    row = _DHAN_MASTER_CACHE.get(_dhan_cache_key(client_id, access_token, api_base_url, segment))
    if not row:
        return None
    ts = float(row.get("ts", 0.0) or 0.0)
    if (time.time() - ts) > DHAN_MASTER_CACHE_TTL_SEC:
        return None
    rows = row.get("rows")
    return rows if isinstance(rows, list) else None


def _dhan_cache_set(
    client_id: str,
    access_token: str,
    api_base_url: str,
    segment: str,
    rows: Optional[List[Dict[str, Any]]],
) -> None:
    _DHAN_MASTER_CACHE[_dhan_cache_key(client_id, access_token, api_base_url, segment)] = {
        "ts": time.time(),
        "rows": [r for r in (rows or []) if isinstance(r, dict)],
    }


def dhan_fetch_instruments_master(
    *,
    client_id: str,
    access_token: str,
    segment: str,
    api_base_url: str = "",
    force_refresh: bool = False,
) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    cid = str(client_id or "").strip()
    tok = str(access_token or "").strip()
    seg = str(segment or "").strip().upper()
    if seg not in {"IDX_I", "NSE_EQ", "NSE_FNO", "BSE_FNO"}:
        return None, "Invalid Dhan segment"
    if not cid or not tok:
        return None, "Missing client_id/access_token"
    if not force_refresh:
        cached = _dhan_cache_get(cid, tok, api_base_url, seg)
        if cached is not None:
            return cached, ""
    url = f"{_dhan_base_url(api_base_url)}/instrument/{seg}"
    try:
        resp = requests.get(
            url,
            headers=_dhan_auth_headers(cid, tok),
            timeout=max(8.0, LIVE_HTTP_TEXT_TIMEOUT_SEC),
            allow_redirects=True,
        )
        if int(resp.status_code) != 200:
            return None, f"HTTP {resp.status_code}"
        rows = [dict(r) for r in csv.DictReader(io.StringIO(resp.text or "")) if isinstance(r, dict)]
        if not rows:
            return None, f"Dhan instrument/{seg} empty"
        _dhan_cache_set(cid, tok, api_base_url, seg, rows)
        return rows, ""
    except Exception as e:
        fallback = _dhan_cache_get(cid, tok, api_base_url, seg)
        if fallback is not None:
            return fallback, ""
        return None, f"Dhan instrument fetch failed: {e}"


def _dhan_aliases(symbol: str) -> set[str]:
    sym = str(symbol or "").upper().strip()
    out = {_dhan_norm(sym)}
    for alias in DHAN_INDEX_ALIASES.get(sym, []):
        out.add(_dhan_norm(alias))
    return {x for x in out if x}


def _dhan_underlying_pool(row: Dict[str, Any]) -> set[str]:
    keys = (
        "UNDERLYING_SYMBOL",
        "SYMBOL_NAME",
        "DISPLAY_NAME",
        "SEM_CUSTOM_SYMBOL",
        "SEM_SMST_SECURITY_ID",
        "SEM_TRADING_SYMBOL",
    )
    return {_dhan_norm(row.get(k)) for k in keys if _dhan_norm(row.get(k))}


def _dhan_option_segments(symbol: str) -> List[str]:
    sym = str(symbol or "").upper().strip()
    if sym in {"SENSEX", "BANKEX"}:
        return ["BSE_FNO", "NSE_FNO"]
    return ["NSE_FNO"]


def _dhan_security_id(row: Dict[str, Any]) -> str:
    raw = str(
        row.get("SECURITY_ID")
        or row.get("securityId")
        or row.get("security_id")
        or ""
    ).strip()
    return raw if raw.isdigit() else ""


def _dhan_option_side(row: Dict[str, Any]) -> str:
    for key in ("OPT_TYPE", "OPTION_TYPE", "optType", "option_type"):
        val = str(row.get(key, "") or "").strip().upper()
        if val == "CALL":
            val = "CE"
        elif val == "PUT":
            val = "PE"
        if val in {"CE", "PE"}:
            return val
    tsym = _dhan_norm(row.get("SEM_TRADING_SYMBOL") or row.get("SYMBOL_NAME"))
    if tsym.endswith("CE"):
        return "CE"
    if tsym.endswith("PE"):
        return "PE"
    return ""


def _dhan_option_expiry(row: Dict[str, Any]) -> Optional[datetime]:
    for key in ("SM_EXPIRY_DATE", "EXPIRY_DATE", "expiryDate", "expiry_date"):
        dt = _upstox_parse_expiry(row.get(key))
        if dt is not None:
            return dt
    return None


def _dhan_option_strike(row: Dict[str, Any]) -> Optional[float]:
    for key in ("STRIKE_PRICE", "strikePrice", "strike", "STRIKE"):
        try:
            val = float(row.get(key))
            return val
        except Exception:
            continue
    return None


def dhan_resolve_underlying_security_id(
    *,
    client_id: str,
    access_token: str,
    symbol: str,
    api_base_url: str = "",
    force_refresh: bool = False,
) -> Tuple[Optional[str], Optional[str], str]:
    sym = str(symbol or "").upper().strip()
    if not sym:
        return None, None, "Missing symbol"
    aliases = _dhan_aliases(sym)
    idx_rows, idx_err = dhan_fetch_instruments_master(
        client_id=client_id,
        access_token=access_token,
        segment="IDX_I",
        api_base_url=api_base_url,
        force_refresh=force_refresh,
    )
    eq_rows, eq_err = dhan_fetch_instruments_master(
        client_id=client_id,
        access_token=access_token,
        segment="NSE_EQ",
        api_base_url=api_base_url,
        force_refresh=force_refresh,
    )
    if not idx_rows and not eq_rows:
        err = idx_err or eq_err or "Unable to load Dhan masters"
        return None, None, err

    def _pick(rows: List[Dict[str, Any]], segment: str) -> tuple[int, str]:
        best_score = -1
        best_sid = ""
        for row in rows:
            sid = _dhan_security_id(row)
            if not sid:
                continue
            pool = _dhan_underlying_pool(row)
            tsym = _dhan_norm(row.get("SEM_TRADING_SYMBOL") or row.get("SYMBOL_NAME"))
            score = 0
            if pool.intersection(aliases):
                score += 120
            if any(a in tsym for a in aliases):
                score += 80
            if segment == "IDX_I":
                score += 20
            if score > best_score:
                best_score = score
                best_sid = sid
        return best_score, best_sid

    idx_score, idx_sid = _pick(idx_rows or [], "IDX_I")
    eq_score, eq_sid = _pick(eq_rows or [], "NSE_EQ")
    if idx_score <= 0 and eq_score <= 0:
        return None, None, "No matching Dhan underlying security id"

    is_index = sym in DHAN_INDEX_ALIASES
    if is_index and idx_sid:
        return idx_sid, "IDX_I", ""
    if (not is_index) and eq_sid:
        return eq_sid, "NSE_EQ", ""
    if idx_score >= eq_score and idx_sid:
        return idx_sid, "IDX_I", ""
    if eq_sid:
        return eq_sid, "NSE_EQ", ""
    return None, None, "No matching Dhan underlying security id"


def dhan_resolve_option_security_id(
    *,
    client_id: str,
    access_token: str,
    symbol: str,
    option_type: str,
    expiry: Any,
    strike: Any,
    api_base_url: str = "",
    force_refresh: bool = False,
) -> Tuple[Optional[str], Optional[str], str]:
    sym = str(symbol or "").upper().strip()
    side = str(option_type or "").upper().strip()
    if side not in {"CE", "PE"}:
        return None, None, "Invalid option_type"
    exp_dt = _upstox_parse_expiry(expiry)
    if exp_dt is None:
        return None, None, "Invalid expiry"
    try:
        strike_val = float(strike)
    except Exception:
        return None, None, "Invalid strike"

    segments = _dhan_option_segments(sym)
    preferred_segment = segments[0] if segments else "NSE_FNO"
    segment_rows: List[Tuple[str, Dict[str, Any]]] = []
    load_errors: List[str] = []
    for segment in segments:
        rows, err = dhan_fetch_instruments_master(
            client_id=client_id,
            access_token=access_token,
            segment=segment,
            api_base_url=api_base_url,
            force_refresh=force_refresh,
        )
        if rows:
            segment_rows.extend((segment, row) for row in rows if isinstance(row, dict))
        elif err:
            load_errors.append(f"{segment}:{err}")
    if not segment_rows:
        err_text = " | ".join(load_errors).strip()
        return None, None, err_text or "Unable to load Dhan FNO master"

    aliases = _dhan_aliases(sym)
    best: List[Tuple[int, str, str]] = []
    for segment, row in segment_rows:
        sid = _dhan_security_id(row)
        if not sid:
            continue
        row_side = _dhan_option_side(row)
        if row_side != side:
            continue
        row_exp = _dhan_option_expiry(row)
        if row_exp is None or row_exp.date() != exp_dt.date():
            continue
        row_strike = _dhan_option_strike(row)
        if row_strike is None or _upstox_strike_distance(row_strike, strike_val) > 0.5:
            continue
        pool = _dhan_underlying_pool(row)
        tsym = _dhan_norm(row.get("SEM_TRADING_SYMBOL") or row.get("SYMBOL_NAME"))
        if not pool.intersection(aliases) and not any(a in tsym for a in aliases):
            continue
        score = 100
        if pool.intersection(aliases):
            score += 20
        if abs(float(row_strike) - float(strike_val)) <= 0.01:
            score += 10
        if tsym.endswith(side):
            score += 5
        if segment == preferred_segment:
            score += 15
        best.append((score, segment, sid))

    if best:
        best.sort(key=lambda x: x[0], reverse=True)
        return best[0][2], best[0][1], ""

    if not force_refresh:
        return dhan_resolve_option_security_id(
            client_id=client_id,
            access_token=access_token,
            symbol=sym,
            option_type=side,
            expiry=exp_dt,
            strike=strike_val,
            api_base_url=api_base_url,
            force_refresh=True,
        )
    return None, None, "No matching Dhan option security id"


def _dhan_ltp_cache_key(client_id: str, api_base_url: str, exchange_segment: str, security_id: str) -> str:
    return (
        f"{str(client_id or '').strip()}|{_dhan_base_url(api_base_url)}|"
        f"{str(exchange_segment or '').upper().strip()}|{str(security_id or '').strip()}"
    )


def _dhan_ltp_cache_get(key: str) -> Optional[float]:
    row = _DHAN_LTP_CACHE.get(key)
    if not row:
        return None
    ts = float(row.get("ts", 0.0) or 0.0)
    if (time.time() - ts) > DHAN_LTP_CACHE_TTL_SEC:
        return None
    try:
        val = float(row.get("ltp"))
    except Exception:
        return None
    return val if val > 0 else None


def _dhan_ltp_cache_set(key: str, ltp: float) -> None:
    _DHAN_LTP_CACHE[key] = {"ts": time.time(), "ltp": float(ltp)}


def fetch_dhan_ltp(
    *,
    client_id: str,
    access_token: str,
    exchange_segment: str,
    security_id: str,
    api_base_url: str = "",
) -> Tuple[Optional[float], str]:
    cid = str(client_id or "").strip()
    tok = str(access_token or "").strip()
    seg = str(exchange_segment or "").strip().upper()
    sid_raw = str(security_id or "").strip()
    if not cid or not tok:
        return None, "Missing client_id/access_token"
    if seg not in {"IDX_I", "NSE_EQ", "NSE_FNO", "BSE_FNO"}:
        return None, "Invalid exchange_segment"
    if not sid_raw:
        return None, "Missing security_id"
    try:
        sid_int = int(float(sid_raw))
    except Exception:
        return None, "Invalid security_id"

    key = _dhan_ltp_cache_key(cid, api_base_url, seg, str(sid_int))
    now_ts = time.time()
    if now_ts < float(_DHAN_LTP_RATE_LIMIT_UNTIL.get(key, 0.0)):
        return None, "DHAN_RATE_LIMIT_COOLDOWN"
    cached = _dhan_ltp_cache_get(key)
    if cached is not None:
        return cached, ""

    try:
        resp = requests.post(
            f"{_dhan_base_url(api_base_url)}/marketfeed/ltp",
            headers={
                **_dhan_auth_headers(cid, tok),
                "Content-Type": "application/json",
            },
            json={seg: [sid_int]},
            timeout=max(4.0, LIVE_HTTP_TIMEOUT_SEC),
        )
    except Exception as e:
        return None, str(e)

    if int(resp.status_code) == 429:
        _DHAN_LTP_RATE_LIMIT_UNTIL[key] = now_ts + DHAN_LTP_429_COOLDOWN_SEC
        return None, "HTTP 429"
    if int(resp.status_code) != 200:
        return None, f"HTTP {resp.status_code}"

    try:
        payload = resp.json() if resp.content else {}
    except Exception:
        payload = {}
    data = payload.get("data") if isinstance(payload, dict) else {}
    if not isinstance(data, dict):
        return None, "Invalid Dhan LTP payload"
    seg_obj = data.get(seg)
    if not isinstance(seg_obj, dict) and data:
        first = next(iter(data.values()))
        if isinstance(first, dict):
            seg_obj = first
    if not isinstance(seg_obj, dict):
        return None, "Dhan LTP segment missing"

    quote = seg_obj.get(str(sid_int)) or seg_obj.get(sid_raw)
    ltp = _extract_first_float((quote or {}).get("last_price")) if isinstance(quote, dict) else None
    if ltp is None:
        ltp = _extract_first_float(quote)
    if ltp is None or float(ltp) <= 0:
        return None, "Dhan LTP missing"
    _dhan_ltp_cache_set(key, float(ltp))
    return float(ltp), ""


def _dhan_option_chain_cache_key(
    client_id: str,
    api_base_url: str,
    underlying_seg: str,
    underlying_scrip: str,
    expiry: str,
) -> str:
    return (
        f"{str(client_id or '').strip()}|{_dhan_base_url(api_base_url)}|"
        f"{str(underlying_seg or '').upper().strip()}|{str(underlying_scrip or '').strip()}|{str(expiry or '').strip()}"
    )


def _dhan_option_chain_cache_get(key: str) -> Optional[Dict[str, Any]]:
    row = _DHAN_OPTION_CHAIN_CACHE.get(key)
    if not row:
        return None
    ts = float(row.get("ts", 0.0) or 0.0)
    if (time.time() - ts) > DHAN_OPTION_CHAIN_CACHE_TTL_SEC:
        return None
    payload = row.get("payload")
    return dict(payload) if isinstance(payload, dict) else None


def _dhan_option_chain_cache_set(key: str, payload: Dict[str, Any]) -> None:
    _DHAN_OPTION_CHAIN_CACHE[key] = {
        "ts": time.time(),
        "payload": dict(payload or {}),
    }


def fetch_dhan_option_chain(
    *,
    client_id: str,
    access_token: str,
    underlying_scrip: Any,
    underlying_seg: str,
    expiry: Any,
    api_base_url: str = "",
) -> Tuple[Optional[Dict[str, Any]], str]:
    cid = str(client_id or "").strip()
    tok = str(access_token or "").strip()
    seg = str(underlying_seg or "").strip().upper()
    if seg not in {"IDX_I", "NSE_EQ"}:
        return None, "Invalid underlying_seg"
    if not cid or not tok:
        return None, "Missing client_id/access_token"
    try:
        sid_int = int(float(underlying_scrip))
    except Exception:
        return None, "Invalid underlying_scrip"
    exp_dt = _upstox_parse_expiry(expiry)
    if exp_dt is None:
        return None, "Invalid expiry"
    expiry_iso = str(exp_dt.date())
    key = _dhan_option_chain_cache_key(cid, api_base_url, seg, str(sid_int), expiry_iso)
    now_ts = time.time()
    if now_ts < float(_DHAN_OPTION_CHAIN_RATE_LIMIT_UNTIL.get(key, 0.0)):
        cached = _dhan_option_chain_cache_get(key)
        if cached is not None:
            return cached, ""
        return None, "DHAN_OPTION_CHAIN_RATE_LIMIT_COOLDOWN"
    cached = _dhan_option_chain_cache_get(key)
    if cached is not None:
        return cached, ""

    try:
        resp = requests.post(
            f"{_dhan_base_url(api_base_url)}/optionchain",
            headers={
                **_dhan_auth_headers(cid, tok),
                "Content-Type": "application/json",
            },
            json={
                "UnderlyingScrip": int(sid_int),
                "UnderlyingSeg": seg,
                "Expiry": expiry_iso,
            },
            timeout=max(4.0, LIVE_HTTP_TIMEOUT_SEC),
        )
    except Exception as e:
        return None, str(e)

    if int(resp.status_code) == 429:
        _DHAN_OPTION_CHAIN_RATE_LIMIT_UNTIL[key] = now_ts + DHAN_LTP_429_COOLDOWN_SEC
        cached = _dhan_option_chain_cache_get(key)
        if cached is not None:
            return cached, ""
        return None, "HTTP 429"
    if int(resp.status_code) != 200:
        return None, f"HTTP {resp.status_code}"

    try:
        payload = resp.json() if resp.content else {}
    except Exception:
        payload = {}
    data = payload.get("data") if isinstance(payload, dict) else {}
    if not isinstance(data, dict):
        return None, "Invalid Dhan option chain payload"
    oc = data.get("oc")
    if not isinstance(oc, dict):
        return None, "Dhan option chain missing oc"
    _dhan_option_chain_cache_set(key, data)
    return dict(data), ""


def fetch_dhan_option_chain_contract_quote(
    *,
    client_id: str,
    access_token: str,
    symbol: str,
    option_type: str,
    expiry: Any,
    strike: Any,
    api_base_url: str = "",
) -> Tuple[Optional[Dict[str, Any]], str]:
    side = str(option_type or "").strip().upper()
    if side not in {"CE", "PE"}:
        return None, "Invalid option_type"
    try:
        strike_val = float(strike)
    except Exception:
        return None, "Invalid strike"
    underlying_scrip, underlying_seg, err = dhan_resolve_underlying_security_id(
        client_id=client_id,
        access_token=access_token,
        symbol=str(symbol or ""),
        api_base_url=api_base_url,
    )
    if err or not underlying_scrip or not underlying_seg:
        return None, err or "Missing Dhan underlying security id"
    data, chain_err = fetch_dhan_option_chain(
        client_id=client_id,
        access_token=access_token,
        underlying_scrip=underlying_scrip,
        underlying_seg=underlying_seg,
        expiry=expiry,
        api_base_url=api_base_url,
    )
    if chain_err or not isinstance(data, dict):
        return None, chain_err or "Dhan option chain unavailable"
    oc = data.get("oc")
    if not isinstance(oc, dict):
        return None, "Dhan option chain missing oc"

    best_leg: Optional[Dict[str, Any]] = None
    best_dist: Optional[float] = None
    for strike_key, strike_row in oc.items():
        if not isinstance(strike_row, dict):
            continue
        try:
            row_strike = float(strike_key)
        except Exception:
            continue
        dist = abs(float(row_strike) - float(strike_val))
        if best_dist is None or dist < best_dist:
            best_dist = dist
            leg = strike_row.get(side.lower())
            best_leg = leg if isinstance(leg, dict) else None
    if best_leg is None or best_dist is None or best_dist > 0.5:
        return None, "Dhan option chain strike missing"

    def _finite_float(value: Any, *, non_negative: bool = False) -> Optional[float]:
        try:
            out = float(value)
        except Exception:
            return None
        if not math.isfinite(out):
            return None
        if non_negative and out < 0:
            return None
        return float(out)

    def _non_negative_int(value: Any) -> Optional[int]:
        try:
            out = int(float(value))
        except Exception:
            return None
        return out if out >= 0 else None

    greeks = best_leg.get("greeks") if isinstance(best_leg.get("greeks"), dict) else {}
    quote: Dict[str, Any] = {}
    mapping = {
        "last_price": ("price", True),
        "volume": ("volume", True),
        "oi": ("oi", True),
        "implied_volatility": ("iv", True),
        "top_bid_price": ("bid", True),
        "top_ask_price": ("ask", True),
        "average_price": ("atp", True),
        "previous_close_price": ("prev_close", True),
    }
    for src_key, (dst_key, non_negative) in mapping.items():
        val = _finite_float(best_leg.get(src_key), non_negative=non_negative)
        if val is not None:
            quote[dst_key] = val
    for src_key, dst_key in {
        "top_bid_quantity": "bid_qty",
        "top_ask_quantity": "ask_qty",
        "security_id": "security_id",
        "previous_oi": "previous_oi",
        "previous_volume": "previous_volume",
    }.items():
        val = _non_negative_int(best_leg.get(src_key))
        if val is not None:
            quote[dst_key] = val
    for src_key, dst_key in {
        "delta": "delta",
        "theta": "theta",
        "gamma": "gamma",
        "vega": "vega",
        "rho": "rho",
    }.items():
        val = _finite_float(greeks.get(src_key), non_negative=False)
        if val is not None:
            quote[dst_key] = val
    underlying_last = _finite_float(data.get("last_price"), non_negative=True)
    if underlying_last is not None:
        quote["underlying_price"] = underlying_last
    if not quote:
        return None, "Dhan option chain quote missing"
    return quote, ""


def fyers_default_symbol(index_symbol: str) -> str:
    sym = str(index_symbol or "").upper().strip()
    if sym in FYERS_UNDERLYING_SYMBOLS:
        return FYERS_UNDERLYING_SYMBOLS[sym]
    return f"NSE:{sym}-EQ" if sym else "NSE:NIFTY50-INDEX"


def zerodha_default_instrument(index_symbol: str) -> str:
    sym = str(index_symbol or "").upper().strip()
    if sym in ZERODHA_UNDERLYING_INSTRUMENTS:
        return ZERODHA_UNDERLYING_INSTRUMENTS[sym]
    return f"NSE:{sym}" if sym else "NSE:NIFTY 50"


def build_contract_key(symbol: str, option_type: str, expiry: Any, strike: Any) -> str:
    s = str(symbol or "").upper().strip()
    o = str(option_type or "").upper().strip()
    e = str(expiry or "").strip()
    try:
        k = int(float(strike or 0))
    except Exception:
        k = 0
    return f"{s}|{o}|{e}|{k}"


def normalize_provider_priority(raw: Any) -> List[str]:
    if isinstance(raw, str):
        items = [x.strip().lower() for x in raw.split(",") if x.strip()]
    elif isinstance(raw, list):
        items = [str(x).strip().lower() for x in raw if str(x).strip()]
    else:
        items = []
    allowed = {"mstock", "mstock_typea", "fyers", "shoonya", "zerodha", "upstox", "dhan", "db"}
    out: List[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in allowed:
            continue
        if item in {"mstock_typea"}:
            item = "mstock"
        if item not in seen:
            seen.add(item)
            out.append(item)
    if "db" not in seen:
        out.append("db")
    if not out:
        return ["dhan", "upstox", "mstock", "fyers", "db"]
    return out


def _parse_expiry_for_symbol(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    for fmt in (
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d%b%Y",
        "%d%B%Y",
        "%d%b%y",
        "%d/%m/%Y",
        "%Y/%m/%d",
    ):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            continue
    return None


def _option_symbol_bases(symbol: str, option_type: str, expiry: Any, strike: Any) -> List[str]:
    root = OPTION_SYMBOL_ROOTS.get(str(symbol or "").upper().strip(), str(symbol or "").upper().strip())
    side = str(option_type or "").upper().strip()
    exp = _parse_expiry_for_symbol(expiry)
    try:
        k = int(round(float(strike)))
    except Exception:
        k = 0
    if not root or side not in {"CE", "PE"} or exp is None or k <= 0:
        return []

    yy = exp.strftime("%y")
    mon = exp.strftime("%b").upper()
    mm = exp.strftime("%m")
    dd = exp.strftime("%d")
    d = str(int(dd))
    mon_num = int(mm)
    if mon_num <= 9:
        week_mon_code = str(mon_num)
    elif mon_num == 10:
        week_mon_code = "O"
    elif mon_num == 11:
        week_mon_code = "N"
    else:
        week_mon_code = "D"

    # Keep several common patterns used by brokers for weekly/monthly contracts.
    bases = [
        f"{root}{yy}{week_mon_code}{dd}{k}{side}",
        f"{root}{yy}{week_mon_code}{d}{k}{side}",
        f"{root}{yy}{mon}{k}{side}",
        f"{root}{yy}{dd}{mon}{k}{side}",
        f"{root}{yy}{d}{mon}{k}{side}",
        f"{root}{yy}{mon}{dd}{k}{side}",
        f"{root}{yy}{mm}{dd}{k}{side}",
        f"{root}{yy}{mm}{d}{k}{side}",
    ]
    out: List[str] = []
    seen: set[str] = set()
    for b in bases:
        if b and b not in seen:
            seen.add(b)
            out.append(b)
    return out


def fyers_option_symbol_candidates(symbol: str, option_type: str, expiry: Any, strike: Any) -> List[str]:
    out: List[str] = []
    for base in _option_symbol_bases(symbol, option_type, expiry, strike):
        out.append(f"NSE:{base}")
        out.append(f"NFO:{base}")
    seen: set[str] = set()
    dedup: List[str] = []
    for x in out:
        if x not in seen:
            seen.add(x)
            dedup.append(x)
    return dedup


def fyers_candidate_matches_requested_expiry(candidate: str, expiry: Any) -> bool:
    """
    Strict expiry matcher for FYERS option symbols.
    Returns True only when symbol string embeds requested day/month/year tokens.
    """
    exp = _parse_expiry_for_symbol(expiry)
    if exp is None:
        return False
    raw = str(candidate or "").strip().upper()
    if not raw:
        return False
    sym = raw.split(":", 1)[1] if ":" in raw else raw

    yy = exp.strftime("%y")
    mon = exp.strftime("%b").upper()
    mm = exp.strftime("%m")
    dd = exp.strftime("%d")
    d = str(int(dd))
    mon_num = int(mm)
    if mon_num <= 9:
        week_mon_code = str(mon_num)
    elif mon_num == 10:
        week_mon_code = "O"
    elif mon_num == 11:
        week_mon_code = "N"
    else:
        week_mon_code = "D"

    expiry_tokens = (
        f"{yy}{week_mon_code}{dd}",
        f"{yy}{week_mon_code}{d}",
        f"{yy}{dd}{mon}",
        f"{yy}{d}{mon}",
        f"{yy}{mon}{dd}",
        f"{yy}{mon}{d}",
        f"{yy}{mm}{dd}",
        f"{yy}{mm}{d}",
        f"{dd}{mon}{yy}",
        f"{d}{mon}{yy}",
        f"{dd}{mm}{yy}",
        f"{d}{mm}{yy}",
    )
    return any(tok in sym for tok in expiry_tokens)


def fyers_option_symbol_candidates_strict(symbol: str, option_type: str, expiry: Any, strike: Any) -> List[str]:
    """
    FYERS candidates that explicitly encode requested expiry day.
    Used by strict expiry guard to block wrong-series fallback.
    """
    all_cands = fyers_option_symbol_candidates(symbol=symbol, option_type=option_type, expiry=expiry, strike=strike)
    return [c for c in all_cands if fyers_candidate_matches_requested_expiry(c, expiry)]


def zerodha_option_instrument_candidates(symbol: str, option_type: str, expiry: Any, strike: Any) -> List[str]:
    out = [f"NFO:{base}" for base in _option_symbol_bases(symbol, option_type, expiry, strike)]
    seen: set[str] = set()
    dedup: List[str] = []
    for x in out:
        if x not in seen:
            seen.add(x)
            dedup.append(x)
    return dedup


def fyers_app_id_hash(client_id: str, secret_key: str) -> str:
    """
    FYERS auth-code validation uses appIdHash = sha256(app_id + app_secret).
    If client_id is in `<app_id>-100` format, hash uses only `<app_id>`.
    """
    cid = str(client_id or "").strip()
    app_id = cid.split("-", 1)[0] if "-" in cid else cid
    raw = f"{app_id}{str(secret_key or '').strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _shoonya_sha256(value: str) -> str:
    return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()


def _shoonya_totp(secret: str) -> str:
    raw = str(secret or "").strip().replace(" ", "").upper()
    if not raw:
        return ""
    pad = "=" * ((8 - (len(raw) % 8)) % 8)
    key = base64.b32decode(raw + pad, casefold=True)
    counter = int(time.time() // 30)
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    off = digest[-1] & 0x0F
    code = struct.unpack(">I", digest[off:off + 4])[0] & 0x7FFFFFFF
    return f"{code % 1000000:06d}"


def shoonya_factor2_value(factor2: str = "", totp_secret: str = "") -> str:
    manual = str(factor2 or "").strip()
    if manual:
        return manual
    return _shoonya_totp(totp_secret)


def _shoonya_post(endpoint: str, payload: Dict[str, Any], susertoken: str = "") -> Tuple[Optional[Dict[str, Any]], str]:
    url = urllib.parse.urljoin(str(SHOONYA_API_BASE_URL).rstrip("/") + "/", str(endpoint or "").lstrip("/"))
    form: Dict[str, str] = {
        "jData": json.dumps(payload, separators=(",", ":")),
    }
    token = str(susertoken or "").strip()
    if token:
        form["jKey"] = token
    try:
        resp = requests.post(url, data=form, timeout=max(2.5, float(LIVE_HTTP_TIMEOUT_SEC)))
        resp.raise_for_status()
    except Exception as e:
        return None, str(e)
    try:
        return resp.json(), ""
    except Exception:
        txt = str(resp.text or "").strip()
        if txt.startswith("{") and txt.endswith("}"):
            try:
                return json.loads(txt), ""
            except Exception:
                pass
        return None, f"Invalid Shoonya JSON response: {txt[:200]}"


def shoonya_login(
    user_id: str,
    password: str,
    factor2: str = "",
    totp_secret: str = "",
    vendor_code: str = "",
    api_key: str = "",
    imei: str = "abc1234",
) -> Tuple[Optional[str], Dict[str, Any], str]:
    uid = str(user_id or "").strip()
    pwd = str(password or "").strip()
    vc = str(vendor_code or "").strip()
    app_key = str(api_key or "").strip()
    device = str(imei or "abc1234").strip() or "abc1234"
    fac = shoonya_factor2_value(factor2=factor2, totp_secret=totp_secret)
    if not uid or not pwd or not fac or not vc or not app_key:
        return None, {}, "Missing userid/password/factor2/vendor_code/api_key"

    attempts: List[Tuple[str, str]] = []
    for pwd_val, app_val in (
        (_shoonya_sha256(pwd), _shoonya_sha256(f"{uid}|{app_key}")),
        (pwd, app_key),
        (_shoonya_sha256(pwd), app_key),
        (pwd, _shoonya_sha256(f"{uid}|{app_key}")),
    ):
        pair = (str(pwd_val), str(app_val))
        if pair not in attempts:
            attempts.append(pair)

    last_raw: Dict[str, Any] = {}
    last_err = "Shoonya login failed"
    for pwd_val, app_val in attempts:
        payload = {
            "apkversion": "1.0.0",
            "uid": uid,
            "pwd": pwd_val,
            "factor2": fac,
            "vc": vc,
            "appkey": app_val,
            "imei": device,
            "source": "API",
        }
        raw, err = _shoonya_post("QuickAuth", payload)
        if err:
            last_err = err
            continue
        if isinstance(raw, dict):
            last_raw = raw
            stat = str(raw.get("stat", "") or "").strip().upper()
            token = str(raw.get("susertoken", "") or "").strip()
            if stat == "OK" and token:
                return token, raw, ""
            emsg = str(raw.get("emsg", "") or raw.get("message", "") or "").strip()
            if emsg:
                last_err = emsg
    return None, last_raw, last_err


def _shoonya_search_rows(user_id: str, susertoken: str, exchange: str, search_text: str) -> Tuple[List[Dict[str, Any]], str]:
    uid = str(user_id or "").strip()
    token = str(susertoken or "").strip()
    exch = str(exchange or "").strip().upper()
    text = str(search_text or "").strip().upper()
    if not uid or not token or not exch or not text:
        return [], "Missing Shoonya search credentials or text"
    cache_key = f"{uid}|{exch}|{text}"
    now_ts = time.time()
    cached = _SHOONYA_SEARCH_CACHE.get(cache_key, {})
    if cached and (now_ts - float(cached.get("ts", 0.0) or 0.0)) <= 300.0:
        return list(cached.get("rows", []) or []), ""
    payload = {
        "uid": uid,
        "exch": exch,
        "stext": text,
    }
    raw, err = _shoonya_post("SearchScrip", payload, susertoken=token)
    if err:
        return [], err
    rows = []
    if isinstance(raw, dict):
        vals = raw.get("values", [])
        if isinstance(vals, list):
            rows = [row for row in vals if isinstance(row, dict)]
        elif str(raw.get("stat", "") or "").strip().upper() == "OK":
            rows = [raw]
        else:
            emsg = str(raw.get("emsg", "") or raw.get("message", "") or "").strip()
            return [], emsg or "Shoonya search failed"
    _SHOONYA_SEARCH_CACHE[cache_key] = {"ts": now_ts, "rows": rows}
    return rows, ""


def _match_expiry_tokens(expiry: Any) -> set[str]:
    dt = _parse_expiry_for_symbol(expiry)
    if dt is None:
        return set()
    dd = dt.strftime("%d")
    d = str(int(dd))
    mon = dt.strftime("%b").upper()
    yy = dt.strftime("%y")
    yyyy = dt.strftime("%Y")
    return {
        f"{dd}{mon}{yy}",
        f"{d}{mon}{yy}",
        f"{dd}{mon}{yyyy}",
        f"{d}{mon}{yyyy}",
        f"{dd} {mon} {yy}",
        f"{dd} {mon} {yyyy}",
        f"{mon}{yy}",
        f"{mon}{yyyy}",
        f"{mon} {yy}",
        f"{mon} {yyyy}",
    }


def _row_search_blob(row: Dict[str, Any]) -> str:
    parts = []
    for key in ("tsym", "dname", "cname", "instname", "symbol", "symname"):
        val = str(row.get(key, "") or "").strip()
        if val:
            parts.append(val)
    return " ".join(parts).upper()


def shoonya_resolve_underlying_token(user_id: str, susertoken: str, symbol: str) -> Tuple[Optional[str], Dict[str, Any], str]:
    sym = str(symbol or "").strip().upper()
    aliases = SHOONYA_UNDERLYING_SEARCH_TEXTS.get(sym, [sym])
    best_row: Dict[str, Any] = {}
    best_score = -1
    for alias in aliases:
        rows, err = _shoonya_search_rows(user_id, susertoken, "NSE", alias)
        if err and not rows:
            continue
        for row in rows:
            text = _row_search_blob(row)
            score = 0
            if alias.upper() in text:
                score += 3
            if sym in text:
                score += 2
            if "INDEX" in text:
                score += 1
            token = str(row.get("token", "") or "").strip()
            if token and score > best_score:
                best_score = score
                best_row = row
    token = str(best_row.get("token", "") or "").strip()
    if token:
        return token, best_row, ""
    return None, {}, f"Shoonya underlying token not found for {sym}"


def shoonya_resolve_option_token(
    user_id: str,
    susertoken: str,
    symbol: str,
    option_type: str,
    expiry: Any,
    strike: Any,
) -> Tuple[Optional[str], Dict[str, Any], str]:
    root = OPTION_SYMBOL_ROOTS.get(str(symbol or "").upper().strip(), str(symbol or "").upper().strip())
    side = str(option_type or "").upper().strip()
    try:
        strike_int = int(round(float(strike)))
    except Exception:
        strike_int = 0
    if not root or side not in {"CE", "PE"} or strike_int <= 0:
        return None, {}, "Missing Shoonya option search params"
    rows, err = _shoonya_search_rows(user_id, susertoken, "NFO", root)
    if err and not rows:
        return None, {}, err

    expiry_tokens = _match_expiry_tokens(expiry)
    strike_re = re.compile(rf"(?<!\\d){strike_int}(?:\\.0+)?(?!\\d)")
    best_row: Dict[str, Any] = {}
    best_score = -1
    for row in rows:
        token = str(row.get("token", "") or "").strip()
        if not token:
            continue
        text = _row_search_blob(row)
        if root not in text or side not in text:
            continue
        if not strike_re.search(text):
            continue
        score = 5
        if expiry_tokens and any(tok in text for tok in expiry_tokens):
            score += 5
        tsym = str(row.get("tsym", "") or "").strip().upper()
        if tsym.endswith(side):
            score += 1
        if score > best_score:
            best_score = score
            best_row = row

    token = str(best_row.get("token", "") or "").strip()
    if token:
        return token, best_row, ""
    return None, {}, f"Shoonya option token not found for {root} {side} {strike_int}"


def fetch_shoonya_ltp(
    user_id: str,
    susertoken: str,
    exchange: str,
    token: str,
) -> Tuple[Optional[float], str]:
    uid = str(user_id or "").strip()
    jkey = str(susertoken or "").strip()
    exch = str(exchange or "").strip().upper()
    tok = str(token or "").strip()
    if not uid or not jkey or not exch or not tok:
        return None, "Missing Shoonya quote credentials or token"
    cache_key = f"{uid}|{exch}|{tok}"
    now_ts = time.time()
    cached = _SHOONYA_LTP_CACHE.get(cache_key, {})
    if cached and (now_ts - float(cached.get("ts", 0.0) or 0.0)) <= max(0.1, float(SHOONYA_LTP_CACHE_TTL_SEC)):
        return float(cached.get("ltp", 0.0)), ""
    payload = {
        "uid": uid,
        "exch": exch,
        "token": tok,
    }
    raw, err = _shoonya_post("GetQuotes", payload, susertoken=jkey)
    if err:
        return None, err
    if isinstance(raw, dict):
        if str(raw.get("stat", "") or "").strip().upper() == "NOT_OK":
            emsg = str(raw.get("emsg", "") or raw.get("message", "") or "").strip()
            return None, emsg or "Shoonya quote failed"
        for key in ("lp", "ltp", "lpv"):
            try:
                val = float(str(raw.get(key, "") or "").strip())
                if val > 0:
                    _SHOONYA_LTP_CACHE[cache_key] = {"ts": now_ts, "ltp": val}
                    return val, ""
            except Exception:
                continue
    return None, "LTP not found in Shoonya quote response"


def fetch_mstock_ltp(quote_url: str, auth_header: str = "", token: str = "") -> Tuple[Optional[float], str]:
    """
    mStock endpoint differs across setups.
    User provides a quote URL (and optional auth header/token).
    """
    if not quote_url:
        return None, "Missing mStock quote URL"
    headers: Dict[str, str] = {}
    if auth_header and token:
        headers[auth_header] = token
    payload, err = _request_json(quote_url, headers=headers)
    if err:
        return None, err
    out = _extract_first_float(payload)
    return (out, "") if out is not None else (None, "LTP not found in response")


def fetch_mstock_ltp_typea(
    api_key: str,
    access_token: str,
    exchange_token: str,
    exchange_segment: str = "NSE",
) -> Tuple[Optional[float], str]:
    """
    mStock Type A quote helper.
    Docs:
      - GET /openapi/typea/instruments/quote/ltp
      - Header: Authorization: token api_key:access_token
      - Query: i=<EXCHANGE>:<TRADINGSYMBOL>
    """
    api_key, access_token = normalize_mstock_typea_credentials(api_key, access_token)
    if not api_key or not access_token:
        return None, "Missing mStock Type A api_key/access_token"
    if not exchange_token:
        return None, "Missing exchange token (instrument id)"
    seg = str(exchange_segment or "").upper()
    token = str(exchange_token).strip()
    headers = {
        "Authorization": f"token {api_key}:{access_token}",
        "X-Mirae-Version": "1",
    }

    # Fast path first: many setups accept token/tradingsymbol directly.
    i_value = f"{seg}:{token}"
    url = "https://api.mstock.trade/openapi/typea/instruments/quote/ltp"
    payload, err = _request_json(url, headers=headers, method="GET", params={"i": i_value})
    if not err:
        out = _extract_first_float(payload)
        if out is not None:
            return out, ""

    # Slower fallback: resolve tradingsymbol from Type-A scriptmaster.
    trading_symbol = ""
    rows, err_master = mstock_fetch_scrip_master_typea(api_key, access_token)
    if not err_master and rows:
        for r in rows:
            exch = str(r.get("exchange", r.get("segment", ""))).upper()
            ex_tok = str(r.get("exchange_token", r.get("exchangeToken", ""))).strip()
            if exch == seg and ex_tok == token:
                trading_symbol = str(r.get("tradingsymbol", r.get("symbol", ""))).strip()
                if trading_symbol:
                    break
    if trading_symbol:
        payload_ts, err_ts = _request_json(url, headers=headers, method="GET", params={"i": f"{seg}:{trading_symbol}"})
        if not err_ts:
            out_ts = _extract_first_float(payload_ts)
            if out_ts is not None:
                return out_ts, ""

    # Fallback legacy route (some deployments expose this).
    legacy_url = "https://api.mstock.trade/openapi/typea/marketData/getQuotes"
    legacy_headers = {
        "Authorization": access_token if access_token.lower().startswith("bearer ") else f"Bearer {access_token}",
        "X-Mirae-Version": "1",
        "Content-Type": "application/json",
    }
    legacy_body = {
        "exchangeTokens": {seg: [token]},
        "xtsMessageCode": 1512,
        "publishFormat": "JSON",
    }
    payload2, err2 = _request_json(legacy_url, headers=legacy_headers, method="POST", json_body=legacy_body)
    if not err2:
        out2 = _extract_first_float(payload2)
        if out2 is not None:
            return out2, ""

    final_err = err or err2 or "LTP not found in mStock Type A response"
    if "401" in str(final_err):
        return None, f"{final_err} (Type-A auth rejected: refresh access_token and use plain api_key + access_token)"
    return None, final_err


def fetch_mstock_ltp_typeb(
    api_key: str,
    jwt_token: str,
    exchange_instrument_id: str,
    exchange_segment: str = "NSE",
    source_id: str = "WEBAPI",
) -> Tuple[Optional[float], str]:
    """
    mStock Type B quote helper.
    Docs:
      - GET /openapi/typeb/instruments/quote
      - Headers: x-privatekey, authorization Bearer, x-sourceID
    """
    if not api_key or not jwt_token:
        return None, "Missing mStock Type B api_key/jwt_token"
    if not exchange_instrument_id:
        return None, "Missing exchange instrument id"

    url = "https://api.mstock.trade/openapi/typeb/instruments/quote"
    headers = {
        "x-privatekey": api_key,
        "authorization": jwt_token if jwt_token.lower().startswith("bearer ") else f"Bearer {jwt_token}",
        "x-sourceID": source_id,
        "Content-Type": "application/json",
    }
    params = {
        "exchangeSegment": exchange_segment,
        "exchangeInstrumentID": str(exchange_instrument_id),
    }
    payload, err = _request_json(url, headers=headers, method="GET", params=params)
    if err:
        return None, err
    out = _extract_first_float(payload)
    return (out, "") if out is not None else (None, "LTP not found in mStock Type B response")


def _parse_mstock_master_payload(raw_text: str) -> List[Dict[str, Any]]:
    raw_text = (raw_text or "").strip()
    if not raw_text:
        return []
    # JSON list preferred
    try:
        import json
        parsed = json.loads(raw_text)
        if isinstance(parsed, list):
            return [row for row in parsed if isinstance(row, dict)]
        if isinstance(parsed, dict):
            data = parsed.get("data")
            if isinstance(data, list):
                return [row for row in data if isinstance(row, dict)]
    except Exception:
        pass
    # CSV fallback
    try:
        rdr = csv.DictReader(io.StringIO(raw_text))
        rows = [dict(r) for r in rdr if isinstance(r, dict)]
        return rows
    except Exception:
        return []


def mstock_fetch_scrip_master(api_key: str, access_token: str) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    if not api_key or not access_token:
        return None, "Missing api_key/access_token"
    cached = _mstock_cache_get("typeb", api_key, access_token)
    if cached is not None:
        return cached, ""
    url = "https://api.mstock.trade/openapi/typeb/instruments/OpenAPIScripMaster"
    headers = {
        "X-Mirae-Version": "1",
        "Authorization": access_token if str(access_token).lower().startswith("bearer ") else f"Bearer {access_token}",
        "X-PrivateKey": api_key,
    }
    raw, err = _request_text(url, headers=headers, method="GET")
    if err:
        return None, err
    rows = _parse_mstock_master_payload(raw or "")
    if not rows:
        return None, "Unable to parse OpenAPIScripMaster payload"
    _mstock_cache_set("typeb", api_key, access_token, rows)
    return rows, ""


def mstock_fetch_scrip_master_typea(api_key: str, access_token: str) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    api_key, access_token = normalize_mstock_typea_credentials(api_key, access_token)
    if not api_key or not access_token:
        return None, "Missing api_key/access_token"
    cached = _mstock_cache_get("typea", api_key, access_token)
    if cached is not None:
        return cached, ""
    url = "https://api.mstock.trade/openapi/typea/instruments/scriptmaster"
    headers = {
        "X-Mirae-Version": "1",
        "Authorization": f"token {api_key}:{access_token}",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    raw, err = _request_text(url, headers=headers, method="GET")
    if err:
        if "401" in str(err):
            return None, f"{err} (Type-A scriptmaster auth failed)"
        return None, err
    rows = _parse_mstock_master_payload(raw or "")
    if not rows:
        return None, "Unable to parse Type-A scriptmaster payload"
    _mstock_cache_set("typea", api_key, access_token, rows)
    return rows, ""


def _parse_expiry_date(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d%b%Y", "%d%B%Y", "%d%b%y", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            continue
    return None


def mstock_resolve_exchange_token(
    api_key: str,
    access_token: str,
    exchange_segment: str,
    symbol: str,
    option_type: str = "",
    strike: Optional[float] = None,
    expiry_date: Any = None,
    prefer_spot: bool = False,
) -> Tuple[Optional[str], str]:
    # Try both script master variants:
    # - Type B OpenAPIScripMaster
    # - Type A scriptmaster
    # This makes token auto-resolution work even if the account is only Type A enabled.
    rows: List[Dict[str, Any]] = []
    errs: List[str] = []

    rows_b, err_b = mstock_fetch_scrip_master(api_key, access_token)
    if err_b:
        errs.append(f"typeb:{err_b}")
    elif rows_b:
        rows.extend(rows_b)

    rows_a, err_a = mstock_fetch_scrip_master_typea(api_key, access_token)
    if err_a:
        errs.append(f"typea:{err_a}")
    elif rows_a:
        rows.extend(rows_a)

    if not rows:
        return None, "Script master fetch failed (" + "; ".join(errs[:2]) + ")"

    seg = str(exchange_segment or "").upper()
    sym = str(symbol or "").upper()
    opt = str(option_type or "").upper()
    exp_dt = _parse_expiry_date(expiry_date)
    strike_val = float(strike) if strike is not None else None

    aliases = {
        "NIFTY": {"NIFTY", "NIFTY50", "NIFTY 50"},
        "BANKNIFTY": {"BANKNIFTY", "NIFTYBANK", "NIFTY BANK", "BANK NIFTY"},
        "FINNIFTY": {"FINNIFTY", "NIFTYFINSERVICE", "NIFTY FIN SERVICE"},
        "MIDCPNIFTY": {"MIDCPNIFTY", "NIFTYMIDSELECT", "NIFTY MID SELECT"},
    }
    sym_aliases_raw = set(aliases.get(sym, {sym}))

    def _norm(v: Any) -> str:
        return re.sub(r"[^A-Z0-9]", "", str(v or "").upper())

    def _pick(row: Dict[str, Any], keys: tuple[str, ...], default: Any = "") -> Any:
        for k in keys:
            if k in row:
                v = row.get(k)
                if v is None:
                    continue
                if isinstance(v, str):
                    if v.strip():
                        return v
                    continue
                return v
        return default

    sym_aliases = {_norm(a) for a in sym_aliases_raw if _norm(a)}

    def _matches_symbol(pool_vals: set[str], aliases_norm: set[str]) -> bool:
        for token in pool_vals:
            if not token:
                continue
            for a in aliases_norm:
                if not a:
                    continue
                if token == a or token.startswith(a):
                    return True
                # Some masters include broker prefixes around root symbol.
                if len(a) >= 5 and a in token:
                    return True
        return False

    def _is_spot_row(r: Dict[str, Any]) -> bool:
        if str(_pick(r, ("optiontype", "option_type", "optionType"), "")).strip():
            return False
        strike_raw = str(_pick(r, ("strike", "strike_price", "strikePrice"), "")).strip()
        if strike_raw and strike_raw not in {"0", "0.0"}:
            return False
        if str(_pick(r, ("expiry", "expiry_date", "expiryDate"), "")).strip():
            return False
        inst = _norm(_pick(r, ("instrumenttype", "instrument_type", "instrumentType"), ""))
        if inst and any(x in inst for x in ["OPT", "FUT", "DERIV"]):
            return False
        return True

    candidates: List[Tuple[int, str]] = []
    for r in rows:
        exch = str(_pick(r, ("exch_seg", "exchange", "segment", "segment_name"), "")).upper()
        if seg and exch and seg not in exch and exch not in seg:
            continue

        row_symbol = _norm(_pick(r, ("symbol", "underlying", "underlying_symbol"), ""))
        row_tsym = _norm(_pick(r, ("tradingsymbol", "tradingSymbol", "trading_symbol", "symbol"), ""))
        row_name = _norm(_pick(r, ("name", "display_name"), ""))
        pool = {row_symbol, row_tsym, row_name}
        if sym and not _matches_symbol(pool, sym_aliases):
            continue

        if opt:
            row_opt = _norm(_pick(r, ("optiontype", "option_type", "optionType"), ""))
            if not (row_opt == opt or row_name.endswith(opt) or row_tsym.endswith(opt)):
                continue
        elif prefer_spot and not _is_spot_row(r):
            continue

        if strike_val is not None:
            row_strike = _pick(r, ("strike", "strike_price", "strikePrice"), "")
            try:
                row_strike_f = float(str(row_strike).replace(",", ""))
            except Exception:
                row_strike_f = None
            if row_strike_f is not None and abs(row_strike_f - strike_val) > 0.01:
                continue

        if exp_dt is not None:
            row_exp = _parse_expiry_date(_pick(r, ("expiry", "expiry_date", "expiryDate"), ""))
            if row_exp is None or row_exp.date() != exp_dt.date():
                continue

        token = _pick(r, ("token", "symbolToken", "exchange_token", "exchangeToken"), "")
        if token:
            score = 0
            if row_symbol in sym_aliases:
                score += 50
            if row_tsym in sym_aliases:
                score += 40
            if row_name in sym_aliases:
                score += 30
            if prefer_spot and _is_spot_row(r):
                score += 20
            candidates.append((score, str(token)))

    if not candidates:
        return None, "No matching token found in script master"
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1], ""


def _find_key_recursive(obj: Any, keys: set[str]) -> Optional[Any]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in keys:
                return v
        for v in obj.values():
            found = _find_key_recursive(v, keys)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_key_recursive(item, keys)
            if found is not None:
                return found
    return None


def _extract_token_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    d = payload.get("data") if isinstance(payload, dict) else {}
    if not isinstance(d, dict):
        d = {}
    if isinstance(payload, dict):
        for key in ("result", "body", "response", "payload"):
            cand = payload.get(key)
            if isinstance(cand, dict):
                d = {**cand, **d}

    access_token = (
        d.get("access_token")
        or d.get("accessToken")
        or d.get("enctoken")
        or _find_key_recursive(payload, {"access_token", "accessToken", "jwtToken", "jwt_token", "enctoken"})
    )
    jwt_token = (
        d.get("jwtToken")
        or d.get("jwt_token")
        or d.get("access_token")
        or d.get("enctoken")
        or _find_key_recursive(payload, {"jwtToken", "jwt_token", "access_token", "accessToken", "enctoken"})
    )
    refresh_token = (
        d.get("refresh_token")
        or d.get("refreshToken")
        or _find_key_recursive(payload, {"refresh_token", "refreshToken"})
    )
    request_token = (
        d.get("request_token")
        or d.get("requestToken")
        or d.get("requestKey")
        or d.get("request_key")
        or d.get("otpToken")
        or _find_key_recursive(payload, {"request_token", "requestToken", "requestKey", "request_key", "otpToken", "otp_token"})
    )

    return {
        "access_token": access_token,
        "jwt_token": jwt_token,
        "refresh_token": refresh_token,
        "request_token": request_token,
        "enctoken": d.get("enctoken"),
        "raw": payload,
    }


def mstock_typea_login(username: str, password: str, api_key: str = "") -> Tuple[Optional[Dict[str, Any]], str]:
    if not username or not password:
        return None, "Missing username/password"
    url = "https://api.mstock.trade/openapi/typea/connect/login"
    headers = {
        "X-Mirae-Version": "1",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    body = {"username": username, "password": password}
    if api_key:
        body["api_key"] = api_key
    payload, err = _request_json(
        url,
        headers=headers,
        method="POST",
        data_body=body,
    )
    if not err:
        out = _extract_token_fields(payload or {})
        if out.get("request_token") or out.get("access_token") or out.get("jwt_token"):
            return out, ""

    # Fallback variant: some Type-A deployments accept json + x-privatekey.
    headers2 = {
        "X-Mirae-Version": "1",
        "X-PrivateKey": api_key,
        "Content-Type": "application/json",
    }
    body2 = {"username": username, "password": password}
    if api_key:
        body2["api_key"] = api_key
    payload2, err2 = _request_json(
        url,
        headers=headers2,
        method="POST",
        json_body=body2,
    )
    if err2:
        return _extract_token_fields(payload or {}) if payload else None, (err or err2)
    return _extract_token_fields(payload2), ""


def mstock_typea_session_token(api_key: str, request_token: str, checksum: str) -> Tuple[Optional[Dict[str, Any]], str]:
    if not api_key or not request_token or not checksum:
        return None, "Missing api_key/request_token/checksum"
    url = "https://api.mstock.trade/openapi/typea/session/token"
    headers = {
        "X-Mirae-Version": "1",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    payload, err = _request_json(
        url,
        headers=headers,
        method="POST",
        data_body={
            "api_key": api_key,
            "request_token": request_token,
            "checksum": checksum,
        },
    )
    if err:
        return None, err
    return _extract_token_fields(payload), ""


def mstock_typea_verify_totp(api_key: str, totp: str, request_token: str = "") -> Tuple[Optional[Dict[str, Any]], str]:
    if not api_key or not totp:
        return None, "Missing api_key/totp"
    url = "https://api.mstock.trade/openapi/typea/session/verifytotp"
    headers = {
        "X-Mirae-Version": "1",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    body = {
        "api_key": api_key,
        "totp": totp,
    }
    if request_token:
        body["request_token"] = request_token
    payload, err = _request_json(
        url,
        headers=headers,
        method="POST",
        data_body=body,
    )
    if err:
        return None, err
    return _extract_token_fields(payload), ""


def mstock_typeb_login(username: str, password: str, api_key: str) -> Tuple[Optional[Dict[str, Any]], str]:
    if not username or not password or not api_key:
        return None, "Missing username/password/api_key"
    url = "https://api.mstock.trade/openapi/typeb/connect/login"
    headers = {
        "X-Mirae-Version": "1",
        "X-PrivateKey": api_key,
        "Content-Type": "application/x-www-form-urlencoded",
    }
    payload, err = _request_json(
        url,
        headers=headers,
        method="POST",
        data_body={"username": username, "password": password},
    )
    if err:
        return None, err
    return _extract_token_fields(payload), ""


def mstock_typeb_session_token(api_key: str, refresh_token: str, otp: str) -> Tuple[Optional[Dict[str, Any]], str]:
    if not api_key or not refresh_token or not otp:
        return None, "Missing api_key/refresh_token/otp"
    url = "https://api.mstock.trade/openapi/typeb/session/token"
    headers = {
        "X-Mirae-Version": "1",
        "X-PrivateKey": api_key,
        "Content-Type": "application/json",
    }
    payload, err = _request_json(
        url,
        headers=headers,
        method="POST",
        json_body={"refreshToken": refresh_token, "otp": otp},
    )
    if err:
        return None, err
    return _extract_token_fields(payload), ""


def mstock_typeb_verify_totp(api_key: str, refresh_token: str, totp: str) -> Tuple[Optional[Dict[str, Any]], str]:
    if not api_key or not refresh_token or not totp:
        return None, "Missing api_key/refresh_token/totp"
    url = "https://api.mstock.trade/openapi/typeb/session/verifytotp"
    headers = {
        "X-Mirae-Version": "1",
        "X-PrivateKey": api_key,
        "Content-Type": "application/json",
    }
    payload, err = _request_json(
        url,
        headers=headers,
        method="POST",
        json_body={"refreshToken": refresh_token, "totp": totp},
    )
    if err:
        return None, err
    return _extract_token_fields(payload), ""


@dataclass
class VirtualTrade:
    symbol: str
    option_type: str
    strike: float
    lots: int
    lot_size: int
    qty: int
    entry_price: float
    target_price: float
    stop_price: float
    created_at: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "option_type": self.option_type,
            "strike": self.strike,
            "lots": self.lots,
            "lot_size": self.lot_size,
            "qty": self.qty,
            "entry_price": self.entry_price,
            "target_price": self.target_price,
            "stop_price": self.stop_price,
            "created_at": self.created_at,
        }


def build_virtual_trade_from_prediction(pred: Dict[str, Any], entry_price: float) -> VirtualTrade:
    """Create paper-trade order using predictor output."""
    gain_pct = float(pred.get("target_gain_%", 0.0))
    stop_pct = float(pred.get("stoploss_%", -5.0))
    lot_size = int(pred.get("lot_size", 1))
    lots = int(pred.get("recommended_lots", 1))
    qty = max(1, lot_size * max(1, lots))

    target_price = entry_price * (1.0 + gain_pct / 100.0)
    stop_price = entry_price * (1.0 + stop_pct / 100.0)

    return VirtualTrade(
        symbol=str(pred.get("symbol", "")),
        option_type=str(pred.get("option_type", "")),
        strike=float(pred.get("adjusted_strike", 0.0)),
        lots=max(1, lots),
        lot_size=max(1, lot_size),
        qty=qty,
        entry_price=float(entry_price),
        target_price=float(target_price),
        stop_price=float(stop_price),
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
