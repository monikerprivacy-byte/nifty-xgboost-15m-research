#!/usr/bin/env python3
import asyncio
import json
import ssl
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import certifi
import requests
import websockets

from utils.upstox_market_data_pb2 import FeedResponse
from utils.live_market import upstox_resolve_underlying_instrument_key


def _auth_headers(api_key: str, access_token: str) -> dict[str, str]:
    headers = {
        "accept": "application/json",
        "Api-Version": "2.0",
        "Authorization": access_token
        if str(access_token).lower().startswith("bearer ")
        else f"Bearer {access_token}",
    }
    if api_key:
        headers["client_id"] = api_key
    return headers


def _authorize_ws_url(api_key: str, access_token: str) -> tuple[str, list[dict[str, Any]]]:
    urls = [
        "https://api.upstox.com/v3/feed/market-data-feed/authorize",
        "https://api.upstox.com/v2/feed/market-data-feed/authorize",
    ]
    tries: list[dict[str, Any]] = []
    for url in urls:
        row: dict[str, Any] = {"url": url}
        try:
            resp = requests.get(url, headers=_auth_headers(api_key, access_token), timeout=10)
            row["code"] = int(resp.status_code)
            try:
                payload = resp.json()
            except Exception as exc:
                row["json_error"] = f"{type(exc).__name__}:{exc}"
                tries.append(row)
                continue
            if isinstance(payload, dict):
                row["status"] = payload.get("status")
                row["message"] = payload.get("message")
                data = payload.get("data", {}) if isinstance(payload.get("data", {}), dict) else {}
                ws_url = (
                    data.get("authorized_redirect_uri")
                    or data.get("authorizedRedirectUri")
                    or data.get("redirect_uri")
                    or data.get("redirectUri")
                    or ""
                )
                row["has_ws_url"] = bool(ws_url)
                tries.append(row)
                if ws_url:
                    return str(ws_url), tries
                continue
            row["payload_type"] = type(payload).__name__
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}:{exc}"
        tries.append(row)
    return "", tries


async def _probe_ws(ws_url: str, instrument_keys: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "connected": False,
        "messages": 0,
        "first_text": None,
        "first_binary_len": None,
        "decoded_ltps": {},
        "decode_errors": 0,
        "parsed_frames": [],
        "events": [],
    }
    if not ws_url or not instrument_keys:
        out["events"].append("missing_ws_url_or_instrument_keys")
        out["ok"] = False
        return out
    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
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
            guid = str(uuid.uuid4())
            payload = {"guid": guid, "method": "sub", "data": {"mode": "ltpc", "instrumentKeys": instrument_keys}}
            try:
                await ws.send(json.dumps(payload).encode("utf-8"))
                out["events"].append(f"sent:sub:ltpc:{len(instrument_keys)}")
            except Exception as exc:
                out["events"].append(f"send_err:{type(exc).__name__}:{exc}")
            deadline = time.time() + 15.0
            while time.time() < deadline:
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=2.5)
                except asyncio.TimeoutError:
                    out["events"].append("recv_timeout")
                    continue
                out["messages"] = int(out["messages"]) + 1
                if isinstance(msg, (bytes, bytearray)):
                    if out["first_binary_len"] is None:
                        out["first_binary_len"] = len(msg)
                    try:
                        feed = FeedResponse()
                        feed.ParseFromString(bytes(msg))
                        parsed_row = {
                            "type": int(feed.type),
                            "currentTs": int(feed.currentTs or 0),
                            "feeds_count": int(len(feed.feeds or {})),
                            "feed_keys": [str(k) for k in list(feed.feeds.keys())[:5]],
                        }
                        if len(out["parsed_frames"]) < 5:
                            out["parsed_frames"].append(parsed_row)
                        rows: dict[str, float] = {}
                        for ikey, frow in feed.feeds.items():
                            ltp = None
                            if frow.HasField("ltpc"):
                                ltp = frow.ltpc.ltp
                            elif frow.HasField("ff") and frow.ff.HasField("ltpc"):
                                ltp = frow.ff.ltpc.ltp
                            elif frow.HasField("fullFeed") and frow.fullFeed.HasField("ltpc"):
                                ltp = frow.fullFeed.ltpc.ltp
                            if ltp and float(ltp) > 0:
                                rows[str(ikey)] = float(ltp)
                        if rows:
                            out["decoded_ltps"] = rows
                    except Exception as exc:
                        out["decode_errors"] = int(out.get("decode_errors", 0) or 0) + 1
                        out["events"].append(f"decode_err:{type(exc).__name__}:{exc}")
                else:
                    if out["first_text"] is None:
                        out["first_text"] = str(msg)[:500]
                if int(out["messages"]) >= 4:
                    break
    except Exception as exc:
        out["events"].append(f"connect_err:{type(exc).__name__}:{exc}")
    out["ok"] = bool(out.get("connected") and int(out.get("messages") or 0) > 0)
    return out


def main() -> int:
    cfg = json.loads(Path("data/live_gateway_config.json").read_text(encoding="utf-8"))
    up_cfg = cfg.get("upstox", {}) if isinstance(cfg.get("upstox", {}), dict) else {}
    api_key = str(up_cfg.get("api_key", "") or "").strip()
    access_token = str(up_cfg.get("access_token", "") or "").strip()
    out: dict[str, Any] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "has_upstox_creds": bool(access_token),
    }
    if not access_token:
        out["ok"] = False
        out["error"] = "missing_upstox_access_token"
        print(json.dumps(out))
        return 0

    ws_url, tries = _authorize_ws_url(api_key, access_token)
    out["authorize_tries"] = tries
    out["ws_url_obtained"] = bool(ws_url)
    if ws_url:
        out["ws_url_prefix"] = ws_url[:120]

    instrument_keys: list[str] = []
    key_to_symbol: dict[str, str] = {}
    for symbol in ("NIFTY", "BANKNIFTY"):
        key, _err = upstox_resolve_underlying_instrument_key(symbol)
        if key:
            sk = str(key)
            instrument_keys.append(sk)
            key_to_symbol[sk] = symbol
    instrument_keys = list(dict.fromkeys(instrument_keys))
    out["instrument_keys"] = instrument_keys

    probe = asyncio.run(_probe_ws(ws_url, instrument_keys))
    decoded = probe.get("decoded_ltps", {})
    if isinstance(decoded, dict):
        by_symbol: dict[str, float] = {}
        for ikey, ltp in decoded.items():
            sym = key_to_symbol.get(str(ikey), str(ikey))
            try:
                by_symbol[str(sym)] = float(ltp)
            except Exception:
                continue
        probe["decoded_ltps_by_symbol"] = by_symbol
    out["probe"] = probe
    out["ok"] = bool(probe.get("ok", False))
    out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    print(json.dumps(out, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
