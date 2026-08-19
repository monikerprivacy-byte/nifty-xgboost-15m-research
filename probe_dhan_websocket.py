#!/usr/bin/env python3
"""
Lightweight Dhan websocket smoke probe.

Flow:
1) Load session from data/live_gateway_config.json and fallback token cache.
2) Validate one working (access_token, client_id) pair using /profile.
3) Resolve IDX_I instrument IDs for NIFTY/BANKNIFTY from /instrument/IDX_I.
4) Connect to Dhan websocket v2 endpoint and subscribe to live feed.
5) Emit probe summary JSON to stdout.
"""

from __future__ import annotations

import asyncio
import base64
import csv
import json
import re
import ssl
import struct
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import certifi
import requests
import websockets


WSS_URL = "wss://api-feed.dhan.co"
INDEX_ALIASES = {
    "NIFTY": ("NIFTY", "NIFTY50", "NIFTY 50"),
    "BANKNIFTY": ("BANKNIFTY", "NIFTYBANK", "NIFTY BANK"),
}
DHA_SEG_IDX = "IDX_I"
DEFAULT_BASE_URL = "https://api.dhan.co/v2"


def _load_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _safe_prefix(v: str, left: int = 8, right: int = 6) -> str:
    s = str(v or "").strip()
    if not s:
        return ""
    if len(s) <= left + right + 3:
        return s
    return f"{s[:left]}...{s[-right:]}"


def _norm_symbol(v: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(v or "").upper())


def _decode_jwt_token(token: str) -> dict[str, Any]:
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


def _collect_candidate_tokens(cfg: dict[str, Any], token_cache: dict[str, Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    cfg_dhan = cfg.get("dhan", {}) if isinstance(cfg.get("dhan", {}), dict) else {}
    raw = [
        str(cfg_dhan.get("access_token", "") or "").strip(),
        str(token_cache.get("dhan_access_token", "") or "").strip(),
        str(cfg_dhan.get("postback_url", "") or "").strip(),
        str(token_cache.get("dhan_access_token", "") or "").strip(),
    ]
    for token in raw:
        t = str(token or "").strip()
        if not t or t in seen:
            continue
        if t.count(".") != 2:
            continue
        seen.add(t)
        out.append(t)
    return out


def _collect_candidate_clients(cfg: dict[str, Any], token_cache: dict[str, Any], cfg_client: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    cfg_dhan = cfg.get("dhan", {}) if isinstance(cfg.get("dhan", {}), dict) else {}
    for c in (
        cfg_client,
        str(cfg_dhan.get("client_id", "") or "").strip(),
        str(token_cache.get("dhan_client_id", "") or "").strip(),
    ):
        cc = str(c or "").strip()
        if cc and cc not in seen:
            seen.add(cc)
            out.append(cc)

    # Prefer matching client id extracted from JWT payload for each candidate token.
    for t in _collect_candidate_tokens(cfg, token_cache):
        cid = str(_decode_jwt_token(t).get("dhanClientId") or "").strip()
        if cid and cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def _validate_session(
    *,
    base_url: str,
    token: str,
    client: str,
    timeout: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tries: list[dict[str, Any]] = []
    if not (token and client):
        return {}, tries

    tr: dict[str, Any] = {
        "token_prefix": _safe_prefix(token),
        "client_id": str(client),
        "url": f"{base_url}/profile",
    }
    tries.append(tr)

    try:
        resp = requests.get(
            f"{base_url}/profile",
            headers={"access-token": token, "client-id": client},
            timeout=timeout,
        )
    except Exception as exc:
        tr["error"] = f"{type(exc).__name__}:{exc}"
        return {}, tries

    tr["status"] = int(resp.status_code)
    if int(resp.status_code) != 200:
        tr["error"] = f"HTTP {int(resp.status_code)}"
        return {}, tries

    try:
        payload = resp.json() if resp.content else {}
        if isinstance(payload, list) and len(payload) == 1 and isinstance(payload[0], dict):
            payload = payload[0]
        if not isinstance(payload, dict):
            tr["error"] = "invalid_profile_payload"
            return {}, tries
    except Exception as exc:
        tr["json_error"] = f"{type(exc).__name__}:{exc}"
        return {}, tries

    tr["success"] = True
    return payload, tries


def _fetch_csv_rows(
    *,
    base_url: str,
    token: str,
    client_id: str,
    segment: str,
    timeout: float,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    try:
        resp = requests.get(
            f"{base_url}/instrument/{segment}",
            headers={"access-token": token, "client-id": client_id},
            timeout=timeout,
            allow_redirects=True,
        )
    except Exception as exc:
        return [], {"error": f"{type(exc).__name__}:{exc}", "url": f"{base_url}/instrument/{segment}"}

    if int(resp.status_code) != 200:
        return [], {
            "status": int(resp.status_code),
            "url": f"{base_url}/instrument/{segment}",
            "sample": str(resp.text[:220]),
        }
    try:
        rows = [dict(r) for r in csv.DictReader(str(resp.text).splitlines()) if isinstance(r, dict)]
    except Exception as exc:
        return [], {"error": f"{type(exc).__name__}:{exc}", "url": f"{base_url}/instrument/{segment}"}
    if not rows:
        return [], {"status": int(resp.status_code), "error": "empty_instrument_rows", "url": f"{base_url}/instrument/{segment}"}
    return rows, {}


def _find_instrument_id(rows: list[dict[str, str]], symbol: str) -> str:
    aliases = {_norm_symbol(symbol)}
    for a in INDEX_ALIASES.get(str(symbol).upper(), ()):
        aliases.add(_norm_symbol(a))
    for row in rows:
        sid = str(row.get("SECURITY_ID") or row.get("security_id") or "").strip()
        if not sid:
            continue
        pool = {
            _norm_symbol(row.get("UNDERLYING_SYMBOL")),
            _norm_symbol(row.get("SYMBOL_NAME")),
            _norm_symbol(row.get("DISPLAY_NAME")),
            _norm_symbol(row.get("INSTRUMENT_NAME")),
            _norm_symbol(row.get("TRADING_SYMBOL")),
            _norm_symbol(row.get("SYMBOL")),
        }
        if aliases.intersection(pool):
            return sid
    return ""


def _resolve_instruments(
    *,
    base_url: str,
    token: str,
    client_id: str,
    symbols: list[str],
    timeout: float,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    out: list[dict[str, str]] = []
    errors: list[dict[str, Any]] = []
    rows, err = _fetch_csv_rows(
        base_url=base_url,
        token=token,
        client_id=client_id,
        segment=DHA_SEG_IDX,
        timeout=timeout,
    )
    if err:
        errors.append({"segment": DHA_SEG_IDX, **err})
        return [], errors

    for symbol in symbols:
        sid = _find_instrument_id(rows, symbol)
        if sid:
            out.append({
                "ExchangeSegment": DHA_SEG_IDX,
                "SecurityId": str(sid),
                "Symbol": str(symbol).upper(),
            })
        else:
            errors.append({"symbol": symbol, "segment": DHA_SEG_IDX, "error": "security_id_not_found"})
    return out, errors


def _compose_subscribe_payload(instruments: list[dict[str, str]], request_code: int = 15) -> str:
    return json.dumps(
        {
            "RequestCode": int(request_code),
            "InstrumentCount": int(len(instruments)),
            "InstrumentList": [
                {"ExchangeSegment": item["ExchangeSegment"], "SecurityId": str(item["SecurityId"])}
                for item in instruments
            ],
        },
        default=str,
    )


def _parse_message(raw: bytes, by_sid: dict[str, str]) -> tuple[dict[str, Any], dict[str, float]]:
    out: dict[str, Any] = {
        "response_code": int(raw[0]) if len(raw) >= 1 else None,
        "exchange_segment": int(raw[3]) if len(raw) >= 4 else None,
        "security_id": int(struct.unpack_from("<I", raw, 4)[0]) if len(raw) >= 8 else None,
    }
    ltp_updates: dict[str, float] = {}
    sid = str(out.get("security_id") or "")
    symbol = by_sid.get(sid, sid)

    code = out.get("response_code")
    try:
        # Dhan v2 frames in current feed appear to pack LTP as little-endian float starting at byte 8
        # (after response header), with security id at bytes 4..7.
        if code == 2 and len(raw) >= 16:
            ltp = float(struct.unpack_from("<f", raw, 8)[0])
            if ltp > 0:
                ltp_updates[symbol] = ltp
            out["ltp"] = ltp
            out["ltt"] = int(struct.unpack_from("<i", raw, 12)[0]) if len(raw) >= 16 else None
        elif code == 4 and len(raw) >= 51:
            ltp = float(struct.unpack_from("<f", raw, 8)[0])
            if ltp > 0:
                ltp_updates[symbol] = ltp
            out["ltp"] = ltp
            out["ltq"] = int(struct.unpack_from("<h", raw, 12)[0]) if len(raw) >= 14 else None
            out["ltt"] = int(struct.unpack_from("<i", raw, 14)[0]) if len(raw) >= 18 else None
            out["volume"] = int(struct.unpack_from("<i", raw, 22)[0]) if len(raw) >= 26 else None
        elif code == 5 and len(raw) >= 12:
            out["oi"] = int(struct.unpack_from("<i", raw, 8)[0]) if len(raw) >= 12 else None
        elif code == 50 and len(raw) >= 10:
            out["disconnect_code"] = int(struct.unpack_from("<h", raw, 8)[0])
    except Exception as exc:
        out["decode_error"] = f"{type(exc).__name__}:{exc}"
    return out, ltp_updates


async def _probe_ws(ws_url: str, instruments: list[dict[str, str]], duration_sec: float = 20.0) -> dict[str, Any]:
    out: dict[str, Any] = {
        "connected": False,
        "messages": 0,
        "binary_messages": 0,
        "text_messages": 0,
        "first_binary_len": None,
        "first_text": None,
        "events": [],
        "decode_errors": 0,
        "message_types": {},
        "decoded_packets": 0,
        "decoded_ltps": {},
    }
    out["subscribed_count"] = int(len(instruments))
    by_sid = {str(item["SecurityId"]): str(item["Symbol"]) for item in instruments}
    if not ws_url or not instruments:
        out["events"].append("missing_ws_url_or_instruments")
        out["ok"] = False
        return out

    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    started = time.perf_counter()
    try:
        async with websockets.connect(
            ws_url,
            ssl=ssl_ctx,
            open_timeout=12,
            ping_interval=15,
            ping_timeout=10,
            max_size=4_000_000,
        ) as ws:
            out["connected"] = True
            out["events"].append(f"ws_opened:{ws_url}")
            try:
                await ws.send(json.dumps({"RequestCode": 11}))
                out["events"].append("send_connect_packet")
            except Exception:
                out["events"].append("connect_packet_failed")

            await ws.send(_compose_subscribe_payload(instruments, request_code=15))
            out["events"].append(f"send_subscribe_15:{len(instruments)}")

            deadline = time.time() + float(duration_sec)
            while time.time() < deadline:
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=2.5)
                except asyncio.TimeoutError:
                    out["events"].append("recv_timeout")
                    continue
                out["messages"] = int(out["messages"]) + 1
                if isinstance(msg, (bytes, bytearray)):
                    out["binary_messages"] = int(out["binary_messages"]) + 1
                    if out["first_binary_len"] is None:
                        out["first_binary_len"] = len(msg)
                    raw = bytes(msg)
                    try:
                        parsed, ltp_updates = _parse_message(raw=raw, by_sid=by_sid)
                        out["decoded_packets"] = int(out["decoded_packets"]) + 1
                        code = parsed.get("response_code")
                        if code is not None:
                            key = str(code)
                            out["message_types"][key] = int(out["message_types"].get(key, 0)) + 1
                        if ltp_updates:
                            out["decoded_ltps"].update(ltp_updates)
                    except Exception as exc:
                        out["decode_errors"] = int(out["decode_errors"]) + 1
                        out["events"].append(f"decode_err:{type(exc).__name__}:{exc}")
                else:
                    out["text_messages"] = int(out["text_messages"]) + 1
                    if out["first_text"] is None:
                        out["first_text"] = str(msg)[:500]

                if out["messages"] >= 40:
                    break
            out["probe_elapsed_sec"] = round(time.perf_counter() - started, 3)
    except Exception as exc:
        out["events"].append(f"connect_err:{type(exc).__name__}:{exc}")

    out["ok"] = bool(out["connected"] and int(out["decoded_packets"]) > 0)
    out["message_rate_per_sec"] = (
        round(int(out["messages"]) / max(0.001, float(out.get("probe_elapsed_sec") or 1.0)), 3)
        if out["messages"]
        else 0.0
    )
    return out


def main() -> int:
    cfg = _load_json(Path("data/live_gateway_config.json"))
    tok = _load_json(Path("data/mstock_tokens_cache.json"))

    dhan_cfg = cfg.get("dhan", {}) if isinstance(cfg.get("dhan", {}), dict) else {}
    base_url = str(dhan_cfg.get("api_base_url", "") or "").strip()
    if not base_url.startswith("http"):
        base_url = str(tok.get("dhan_api_base_url", "") or "").strip()
    if not base_url.startswith("http"):
        base_url = DEFAULT_BASE_URL
    base_url = base_url.rstrip("/")

    cfg_client = str(dhan_cfg.get("client_id", "") or "").strip()
    out: dict[str, Any] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "provider": "dhan",
        "base_url": base_url,
    }

    candidates = _collect_candidate_tokens(cfg, tok)
    candidate_clients = _collect_candidate_clients(cfg, tok, cfg_client)
    out["token_candidates"] = [_safe_prefix(x) for x in candidates]
    out["client_id_candidates"] = [str(x) for x in candidate_clients]
    out["creds_present"] = {
        "cfg_access_token": bool(str(dhan_cfg.get("access_token", "") or "").strip()),
        "cfg_client_id": bool(cfg_client),
        "cache_token": bool(str(tok.get("dhan_access_token", "") or "").strip()),
        "cache_client_id": bool(str(tok.get("dhan_client_id", "") or "").strip()),
    }

    active_token = ""
    active_client = ""
    session_tries: list[dict[str, Any]] = []
    for token in candidates:
        for client in candidate_clients:
            profile, tries = _validate_session(base_url=base_url, token=token, client=client, timeout=6.0)
            for t in tries:
                t["token_prefix"] = _safe_prefix(token)
                t["client_id"] = str(client)
            session_tries.extend(tries)
            if profile:
                active_token = token
                active_client = client
                out["session_profile"] = profile
                break
        if active_token:
            break

    out["validate_attempts"] = session_tries[:20]
    out["active_client"] = active_client
    out["active_token"] = _safe_prefix(active_token)

    if not active_token or not active_client:
        out["ok"] = False
        out["error"] = "missing_or_invalid_dhan_session"
        out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        print(json.dumps(out, default=str))
        return 0

    symbols = ["NIFTY", "BANKNIFTY"]
    instruments, instrument_errors = _resolve_instruments(
        base_url=base_url,
        token=active_token,
        client_id=active_client,
        symbols=symbols,
        timeout=8.0,
    )
    out["instrument_errors"] = instrument_errors
    out["resolved_instruments"] = instruments
    if not instruments:
        out["ok"] = False
        out["error"] = "instrument_resolution_failed"
        out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        print(json.dumps(out, default=str))
        return 0

    ws_url = (
        f"{WSS_URL}?version=2&token={quote_plus(active_token)}"
        f"&clientId={quote_plus(active_client)}&authType=2"
    )
    out["ws_url_prefix"] = ws_url[:140]

    probe = asyncio.run(_probe_ws(ws_url, instruments, duration_sec=20.0))
    out["probe"] = probe
    out["ws_url"] = ws_url
    out["ok"] = bool(probe.get("ok", False))
    out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    print(json.dumps(out, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
