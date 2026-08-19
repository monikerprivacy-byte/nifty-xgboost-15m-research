from __future__ import annotations

import asyncio
import json
import ssl
import struct
import threading
import time
from typing import Any, Dict, Optional, Tuple
from urllib.parse import quote_plus

import certifi

try:
    import websockets
except Exception:  # pragma: no cover - optional runtime dependency
    websockets = None  # type: ignore


def _safe_float(v: Any) -> Optional[float]:
    try:
        out = float(v)
    except Exception:
        return None
    if out != out:
        return None
    if out in (float("inf"), float("-inf")):
        return None
    return out


def _safe_positive_float(v: Any) -> Optional[float]:
    out = _safe_float(v)
    return out if out is not None and out > 0 else None


def _safe_non_negative_float(v: Any) -> Optional[float]:
    out = _safe_float(v)
    return out if out is not None and out >= 0 else None


def _safe_non_negative_int(v: Any) -> Optional[int]:
    try:
        out = int(v)
    except Exception:
        return None
    return out if out >= 0 else None


_DHAN_WS_MODES = {"ticker", "quote", "full"}
_DHAN_REQUEST_CODE_BY_MODE = {
    "ticker": 15,
    "quote": 17,
    "full": 21,
}
_DHAN_ALLOWED_SEGMENTS = {"IDX_I", "NSE_EQ", "NSE_FNO", "BSE_FNO"}


def normalize_dhan_websocket_mode(mode: Any) -> str:
    raw = str(mode or "").strip().lower()
    if not raw:
        return "full"
    raw = raw.replace(" ", "_").replace("-", "_")
    alias = {
        "ltpc": "ticker",
        "ltp": "ticker",
        "ticker_mode": "ticker",
        "quote_mode": "quote",
        "market_quote": "quote",
        "full_mode": "full",
        "depth": "full",
    }
    if raw in alias:
        raw = alias[raw]
    return raw if raw in _DHAN_WS_MODES else "full"


class DhanWebsocketFeed:
    def __init__(
        self,
        *,
        client_id: str,
        access_token: str,
        lookup_to_instrument: Dict[str, Any],
        mode: str = "full",
        enforce_full_mode: bool = True,
        max_age_sec: float = 4.0,
        reconnect_sec: float = 3.0,
        open_timeout_sec: float = 10.0,
        recv_timeout_sec: float = 4.0,
        max_msg_size: int = 4_000_000,
    ) -> None:
        self._client_id = str(client_id or "").strip()
        self._access_token = str(access_token or "").strip()
        self._enforce_full_mode = bool(enforce_full_mode)
        self._mode = normalize_dhan_websocket_mode(mode)
        if self._enforce_full_mode and self._mode != "full":
            self._mode = "full"

        self._max_age_sec = max(0.2, float(max_age_sec or 4.0))
        self._reconnect_sec = max(0.5, float(reconnect_sec or 3.0))
        self._open_timeout_sec = max(2.0, float(open_timeout_sec or 10.0))
        self._recv_timeout_sec = max(0.5, float(recv_timeout_sec or 4.0))
        self._max_msg_size = max(64_000, int(max_msg_size or 4_000_000))

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._resubscribe_requested = False

        self._lookup_to_instrument: Dict[str, Dict[str, str]] = {}
        self._instrument_to_lookup: Dict[str, list[str]] = {}
        self._security_id_to_instruments: Dict[str, list[str]] = {}
        self.update_instruments(lookup_to_instrument)

        self._latest: Dict[str, Tuple[float, float, str]] = {}
        self._latest_quote: Dict[str, Dict[str, Any]] = {}

        self._connected = False
        self._ws_url = ""
        self._last_connect_attempt_ts = 0.0
        self._last_connected_ts = 0.0
        self._last_message_ts = 0.0
        self._message_count = 0
        self._decode_errors = 0
        self._reconnect_count = 0
        self._quote_update_count = 0
        self._last_error = ""

    @staticmethod
    def _should_reconnect_for_idle(
        *,
        now_ts: float,
        connected_at_ts: float,
        last_msg_ts: float,
        stale_reconnect_sec: float,
    ) -> bool:
        # Do not tear down a freshly opened socket just because the provider has
        # not emitted the first market frame yet. Pre-open / quiet windows can
        # legitimately stay silent for a while, and reconnect loops trigger 429s.
        if float(last_msg_ts or 0.0) <= 0.0:
            return False
        ref_ts = float(last_msg_ts)
        return ref_ts > 0.0 and (float(now_ts) - ref_ts) >= float(stale_reconnect_sec)

    @staticmethod
    def _connect_retry_delay_sec(error_text: Any, reconnect_sec: float) -> float:
        base = max(0.5, float(reconnect_sec or 3.0))
        err = str(error_text or "").strip().upper()
        if not err:
            return base
        if "HTTP 429" in err or "STATUS 429" in err or "TOO MANY REQUEST" in err:
            return max(300.0, base * 60.0)
        if "HTTP 401" in err or "STATUS 401" in err or "HTTP 403" in err or "STATUS 403" in err:
            return max(20.0, base * 8.0)
        return base

    def request_resubscribe(self) -> None:
        with self._lock:
            self._resubscribe_requested = True

    def update_credentials(self, *, client_id: str, access_token: str) -> None:
        with self._lock:
            self._client_id = str(client_id or "").strip()
            self._access_token = str(access_token or "").strip()

    def update_mode(self, mode: str) -> None:
        m = normalize_dhan_websocket_mode(mode)
        with self._lock:
            if self._enforce_full_mode and m != "full":
                m = "full"
            if m != self._mode:
                self._mode = m
                self._resubscribe_requested = True

    def update_enforce_full_mode(self, enforce_full_mode: bool) -> None:
        enforce = bool(enforce_full_mode)
        with self._lock:
            changed = enforce != self._enforce_full_mode
            self._enforce_full_mode = enforce
            if self._enforce_full_mode and self._mode != "full":
                self._mode = "full"
                self._resubscribe_requested = True
                changed = True
            if changed and self._enforce_full_mode:
                self._last_error = ""

    def update_max_age(self, max_age_sec: float) -> None:
        with self._lock:
            self._max_age_sec = max(0.2, float(max_age_sec or 4.0))

    def update_instruments(self, lookup_to_instrument: Dict[str, Any]) -> None:
        clean_lookup: Dict[str, Dict[str, str]] = {}
        clean_inst_to_lookup: Dict[str, list[str]] = {}
        clean_sid_to_instruments: Dict[str, list[str]] = {}
        for lookup_key, raw in (lookup_to_instrument or {}).items():
            lookup = str(lookup_key or "").strip().upper()
            if not lookup:
                continue
            seg = ""
            sid = ""
            if isinstance(raw, dict):
                seg = str(raw.get("exchange_segment", "") or "").strip().upper()
                sid = str(raw.get("security_id", "") or "").strip()
            else:
                txt = str(raw or "").strip()
                if ":" in txt:
                    seg_raw, sid_raw = txt.split(":", 1)
                    seg = str(seg_raw or "").strip().upper()
                    sid = str(sid_raw or "").strip()
            if seg not in _DHAN_ALLOWED_SEGMENTS:
                continue
            try:
                sid = str(int(float(sid)))
            except Exception:
                continue
            inst = f"{seg}:{sid}"
            clean_lookup[lookup] = {
                "exchange_segment": seg,
                "security_id": sid,
                "instrument_id": inst,
            }
            clean_inst_to_lookup.setdefault(inst, []).append(lookup)
            clean_sid_to_instruments.setdefault(sid, []).append(inst)
        with self._lock:
            same_lookup = clean_lookup == self._lookup_to_instrument
            same_inst_map = clean_inst_to_lookup == self._instrument_to_lookup
            active_keys = set(clean_lookup.keys())
            latest = getattr(self, "_latest", {})
            latest_quote = getattr(self, "_latest_quote", {})
            if active_keys:
                self._latest = {k: v for k, v in latest.items() if k in active_keys}
                self._latest_quote = {k: v for k, v in latest_quote.items() if k in active_keys}
            else:
                latest.clear()
                latest_quote.clear()
            if same_lookup and same_inst_map:
                return
            self._lookup_to_instrument = clean_lookup
            self._instrument_to_lookup = clean_inst_to_lookup
            self._security_id_to_instruments = clean_sid_to_instruments
            self._resubscribe_requested = True

    def start(self) -> None:
        if websockets is None:
            with self._lock:
                self._last_error = "websockets_module_unavailable"
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._thread_main, name="dhan-ws-feed", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()

    def get_price(self, lookup_key: str, *, max_age_sec: Optional[float] = None) -> Tuple[Optional[float], str, Optional[float]]:
        quote, src, age = self.get_quote(lookup_key, max_age_sec=max_age_sec)
        if not quote:
            return None, src, age
        px = _safe_positive_float(quote.get("price"))
        if px is None:
            return None, src, age
        return float(px), str(src or "DHAN_WS_LIVE"), age

    def has_lookup(self, lookup_key: str) -> bool:
        lookup = str(lookup_key or "").strip().upper()
        if not lookup:
            return False
        with self._lock:
            return lookup in self._lookup_to_instrument

    def get_quote(self, lookup_key: str, *, max_age_sec: Optional[float] = None) -> Tuple[Optional[Dict[str, Any]], str, Optional[float]]:
        lookup = str(lookup_key or "").strip().upper()
        if not lookup:
            return None, "DHAN_WS_EMPTY_KEY", None
        now = time.time()
        with self._lock:
            row = self._latest_quote.get(lookup)
            if not row:
                px_row = self._latest.get(lookup)
                if px_row:
                    px, ts, src = px_row
                    row = {
                        "price": float(px),
                        "ts": float(ts),
                        "source": str(src or "DHAN_WS_LIVE"),
                    }
            ttl = float(max_age_sec) if max_age_sec is not None else float(self._max_age_sec)
        if not row:
            return None, "DHAN_WS_MISS", None
        ts = _safe_non_negative_float(row.get("ts"))
        if ts is None:
            return None, "DHAN_WS_MISS", None
        age = max(0.0, now - float(ts))
        if age > max(0.05, float(ttl)):
            return None, "DHAN_WS_STALE", age
        out: Dict[str, Any] = {
            "source": str(row.get("source", "DHAN_WS_LIVE") or "DHAN_WS_LIVE"),
            "ts": float(ts),
        }
        px = _safe_positive_float(row.get("price"))
        if px is not None:
            out["price"] = float(px)
        for fld in ("bid", "ask"):
            fv = _safe_positive_float(row.get(fld))
            if fv is not None:
                out[fld] = float(fv)
        for fld in (
            "volume",
            "oi",
            "atp",
            "open",
            "high",
            "low",
            "close",
            "prev_close",
            "high_oi",
            "low_oi",
        ):
            fv = _safe_non_negative_float(row.get(fld))
            if fv is not None:
                out[fld] = float(fv)
        for fld in ("ltq", "ltt", "total_buy_qty", "total_sell_qty"):
            iv = _safe_non_negative_int(row.get(fld))
            if iv is not None:
                out[fld] = int(iv)
        for fld in ("bid_qty", "ask_qty"):
            iv = _safe_non_negative_int(row.get(fld))
            if iv is not None:
                out[fld] = int(iv)
        total_buy_qty = _safe_non_negative_int(row.get("total_buy_qty"))
        total_sell_qty = _safe_non_negative_int(row.get("total_sell_qty"))
        if total_buy_qty is not None:
            out["tbq"] = float(total_buy_qty)
        if total_sell_qty is not None:
            out["tsq"] = float(total_sell_qty)
        return out, str(out.get("source", "DHAN_WS_LIVE")), age

    def snapshot(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            active_keys = set(self._lookup_to_instrument.keys())
            latest = {
                key: {
                    "price": float(px),
                    "age_sec": round(max(0.0, now - ts), 3),
                    "source": str(src or "DHAN_WS_LIVE"),
                }
                for key, (px, ts, src) in self._latest.items()
                if key in active_keys
            }
            return {
                "enabled": True,
                "connected": bool(self._connected),
                "mode": str(self._mode or "full"),
                "enforce_full_mode": bool(self._enforce_full_mode),
                "symbols_subscribed": sorted(self._lookup_to_instrument.keys()),
                "instruments_subscribed": sorted(self._instrument_to_lookup.keys()),
                "ws_url_present": bool(self._ws_url),
                "last_connect_attempt_at": self._iso(self._last_connect_attempt_ts),
                "last_connected_at": self._iso(self._last_connected_ts),
                "last_message_at": self._iso(self._last_message_ts),
                "message_count": int(self._message_count),
                "decode_errors": int(self._decode_errors),
                "reconnect_count": int(self._reconnect_count),
                "quote_update_count": int(self._quote_update_count),
                "last_error": str(self._last_error or ""),
                "latest_prices": latest,
            }

    @staticmethod
    def _iso(ts: float) -> str:
        if not ts:
            return ""
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts))

    def _build_ws_url(self) -> str:
        with self._lock:
            client_id = str(self._client_id or "").strip()
            token = str(self._access_token or "").strip()
        if not client_id or not token:
            return ""
        return (
            "wss://api-feed.dhan.co"
            f"?version=2&token={quote_plus(token)}&clientId={quote_plus(client_id)}&authType=2"
        )

    def _subscription_packets(self) -> list[str]:
        with self._lock:
            instruments = list(self._lookup_to_instrument.values())
        if not instruments:
            return []
        buckets: Dict[int, list[Dict[str, str]]] = {}
        for item in instruments:
            seg = str(item.get("exchange_segment") or "").strip().upper()
            request_code = _DHAN_REQUEST_CODE_BY_MODE.get(self._mode, 17)
            # Evidence-backed runtime safety: Dhan index underlyings have been
            # observed to stay silent on full-depth subscriptions while option
            # contracts keep streaming. Keep the socket in `full` mode overall,
            # but subscribe IDX_I underlyings on quote packets so live
            # underlying truth does not collapse to DB fallback.
            if request_code == _DHAN_REQUEST_CODE_BY_MODE["full"] and seg == "IDX_I":
                request_code = _DHAN_REQUEST_CODE_BY_MODE["quote"]
            buckets.setdefault(int(request_code), []).append(item)
        packets: list[str] = []
        chunk_size = 100
        for request_code, bucket in buckets.items():
            for start in range(0, len(bucket), chunk_size):
                chunk = bucket[start:start + chunk_size]
                packets.append(
                    json.dumps(
                        {
                            "RequestCode": int(request_code),
                            "InstrumentCount": int(len(chunk)),
                            "InstrumentList": [
                                {
                                    "ExchangeSegment": str(item.get("exchange_segment") or ""),
                                    "SecurityId": str(item.get("security_id") or ""),
                                }
                                for item in chunk
                            ],
                        },
                        separators=(",", ":"),
                    )
                )
        return packets

    async def _send_connect(self, ws: Any) -> None:
        await ws.send(json.dumps({"RequestCode": 11}, separators=(",", ":")))

    async def _send_subscribe(self, ws: Any) -> None:
        for payload in self._subscription_packets():
            await ws.send(payload)

    def _apply_fields(self, security_id: str, parsed: Dict[str, Any], source: str) -> int:
        if not parsed:
            return 0
        instrument_ids = list(self._security_id_to_instruments.get(str(security_id or "").strip(), []))
        if not instrument_ids:
            return 0
        now = time.time()
        updates = 0
        with self._lock:
            for inst in instrument_ids:
                lookup_keys = self._instrument_to_lookup.get(inst, [])
                for lookup in lookup_keys:
                    row = dict(self._latest_quote.get(lookup) or {})
                    row["source"] = str(source or "DHAN_WS_LIVE")
                    row["ts"] = float(now)
                    px = _safe_positive_float(parsed.get("price"))
                    if px is not None:
                        row["price"] = float(px)
                        self._latest[lookup] = (float(px), now, str(source or "DHAN_WS_LIVE"))
                    for fld in ("volume", "oi", "atp", "open", "high", "low", "close", "prev_close", "high_oi", "low_oi"):
                        fv = _safe_non_negative_float(parsed.get(fld))
                        if fv is not None:
                            row[fld] = float(fv)
                    for fld in ("bid", "ask"):
                        fv = _safe_positive_float(parsed.get(fld))
                        if fv is not None:
                            row[fld] = float(fv)
                    for fld in ("ltq", "ltt", "total_buy_qty", "total_sell_qty"):
                        iv = _safe_non_negative_int(parsed.get(fld))
                        if iv is not None:
                            row[fld] = int(iv)
                    for fld in ("bid_qty", "ask_qty"):
                        iv = _safe_non_negative_int(parsed.get(fld))
                        if iv is not None:
                            row[fld] = int(iv)
                    self._latest_quote[lookup] = row
                    updates += 1
            if updates > 0:
                self._quote_update_count += int(updates)
        return updates

    @staticmethod
    def _parse_binary(raw: bytes) -> Tuple[str, Dict[str, Any]]:
        if len(raw) < 8:
            return "", {}
        code = int(raw[0])
        security_id = str(struct.unpack_from("<I", raw, 4)[0])
        parsed: Dict[str, Any] = {}
        if code == 2 and len(raw) >= 16:
            parsed["price"] = struct.unpack_from("<f", raw, 8)[0]
            parsed["ltt"] = struct.unpack_from("<i", raw, 12)[0]
        elif code == 3 and len(raw) >= 112:
            parsed["price"] = struct.unpack_from("<f", raw, 8)[0]
            depth_offset = 12
            depth_packet_size = 20
            top_bid_qty: Optional[int] = None
            top_ask_qty: Optional[int] = None
            top_bid: Optional[float] = None
            top_ask: Optional[float] = None
            for level_idx in range(5):
                level_offset = depth_offset + (level_idx * depth_packet_size)
                bid_qty = _safe_non_negative_int(struct.unpack_from("<I", raw, level_offset)[0])
                ask_qty = _safe_non_negative_int(struct.unpack_from("<I", raw, level_offset + 4)[0])
                bid_price = _safe_positive_float(struct.unpack_from("<f", raw, level_offset + 12)[0])
                ask_price = _safe_positive_float(struct.unpack_from("<f", raw, level_offset + 16)[0])
                if top_bid is None and bid_price is not None:
                    top_bid = float(bid_price)
                    top_bid_qty = int(bid_qty or 0)
                if top_ask is None and ask_price is not None:
                    top_ask = float(ask_price)
                    top_ask_qty = int(ask_qty or 0)
                if top_bid is not None and top_ask is not None:
                    break
            if top_bid is not None:
                parsed["bid"] = float(top_bid)
            if top_ask is not None:
                parsed["ask"] = float(top_ask)
            if top_bid_qty is not None:
                parsed["bid_qty"] = int(top_bid_qty)
            if top_ask_qty is not None:
                parsed["ask_qty"] = int(top_ask_qty)
        elif code == 4 and len(raw) >= 50:
            parsed["price"] = struct.unpack_from("<f", raw, 8)[0]
            parsed["ltq"] = struct.unpack_from("<H", raw, 12)[0]
            parsed["ltt"] = struct.unpack_from("<i", raw, 14)[0]
            parsed["atp"] = struct.unpack_from("<f", raw, 18)[0]
            parsed["volume"] = struct.unpack_from("<I", raw, 22)[0]
            parsed["total_sell_qty"] = struct.unpack_from("<I", raw, 26)[0]
            parsed["total_buy_qty"] = struct.unpack_from("<I", raw, 30)[0]
            parsed["open"] = struct.unpack_from("<f", raw, 34)[0]
            parsed["close"] = struct.unpack_from("<f", raw, 38)[0]
            parsed["high"] = struct.unpack_from("<f", raw, 42)[0]
            parsed["low"] = struct.unpack_from("<f", raw, 46)[0]
        elif code == 5 and len(raw) >= 12:
            parsed["oi"] = struct.unpack_from("<I", raw, 8)[0]
        elif code == 6 and len(raw) >= 12:
            parsed["prev_close"] = struct.unpack_from("<f", raw, 8)[0]
            if len(raw) >= 16:
                parsed["oi"] = struct.unpack_from("<I", raw, 12)[0]
        elif code == 8 and len(raw) >= 62:
            parsed["price"] = struct.unpack_from("<f", raw, 8)[0]
            parsed["ltq"] = struct.unpack_from("<H", raw, 12)[0]
            parsed["ltt"] = struct.unpack_from("<i", raw, 14)[0]
            parsed["atp"] = struct.unpack_from("<f", raw, 18)[0]
            parsed["volume"] = struct.unpack_from("<I", raw, 22)[0]
            parsed["total_sell_qty"] = struct.unpack_from("<I", raw, 26)[0]
            parsed["total_buy_qty"] = struct.unpack_from("<I", raw, 30)[0]
            parsed["oi"] = struct.unpack_from("<I", raw, 34)[0]
            parsed["high_oi"] = struct.unpack_from("<I", raw, 38)[0]
            parsed["low_oi"] = struct.unpack_from("<I", raw, 42)[0]
            parsed["open"] = struct.unpack_from("<f", raw, 46)[0]
            parsed["close"] = struct.unpack_from("<f", raw, 50)[0]
            parsed["high"] = struct.unpack_from("<f", raw, 54)[0]
            parsed["low"] = struct.unpack_from("<f", raw, 58)[0]
            # Dhan full packets append 5 market-depth levels after the 62-byte base payload.
            depth_offset = 62
            depth_packet_size = 20
            depth_levels = int((len(raw) - depth_offset) // depth_packet_size)
            top_bid_qty: Optional[int] = None
            top_ask_qty: Optional[int] = None
            top_bid: Optional[float] = None
            top_ask: Optional[float] = None
            for level_idx in range(max(0, min(5, depth_levels))):
                level_offset = depth_offset + (level_idx * depth_packet_size)
                bid_qty = _safe_non_negative_int(struct.unpack_from("<I", raw, level_offset)[0])
                ask_qty = _safe_non_negative_int(struct.unpack_from("<I", raw, level_offset + 4)[0])
                bid_price = _safe_positive_float(struct.unpack_from("<f", raw, level_offset + 12)[0])
                ask_price = _safe_positive_float(struct.unpack_from("<f", raw, level_offset + 16)[0])
                if top_bid is None and bid_price is not None:
                    top_bid = float(bid_price)
                    top_bid_qty = int(bid_qty or 0)
                if top_ask is None and ask_price is not None:
                    top_ask = float(ask_price)
                    top_ask_qty = int(ask_qty or 0)
                if top_bid is not None and top_ask is not None:
                    break
            if top_bid is not None:
                parsed["bid"] = float(top_bid)
            if top_ask is not None:
                parsed["ask"] = float(top_ask)
            if top_bid_qty is not None:
                parsed["bid_qty"] = int(top_bid_qty)
            if top_ask_qty is not None:
                parsed["ask_qty"] = int(top_ask_qty)
        return security_id, parsed

    def _thread_main(self) -> None:
        asyncio.run(self._run_forever())

    async def _run_forever(self) -> None:
        if websockets is None:
            with self._lock:
                self._last_error = "websockets_module_unavailable"
            return
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())

        while not self._stop_evt.is_set():
            self._last_connect_attempt_ts = time.time()
            ws_url = self._build_ws_url()
            if not ws_url:
                with self._lock:
                    self._connected = False
                    self._last_error = "DHAN_WS_MISSING_CREDS"
                await asyncio.sleep(self._reconnect_sec)
                continue

            with self._lock:
                self._ws_url = str(ws_url)

            try:
                async with websockets.connect(
                    ws_url,
                    ssl=ssl_ctx,
                    open_timeout=self._open_timeout_sec,
                    ping_interval=15,
                    ping_timeout=10,
                    max_size=self._max_msg_size,
                ) as ws:
                    with self._lock:
                        self._connected = True
                        self._last_connected_ts = time.time()
                        self._last_error = ""
                    await self._send_connect(ws)
                    await self._send_subscribe(ws)
                    stale_reconnect_sec = max(20.0, float(self._recv_timeout_sec) * 6.0)

                    while not self._stop_evt.is_set():
                        need_sub = False
                        with self._lock:
                            if self._resubscribe_requested:
                                self._resubscribe_requested = False
                                need_sub = True
                        if need_sub:
                            await self._send_subscribe(ws)
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=self._recv_timeout_sec)
                        except asyncio.TimeoutError:
                            now_ts = time.time()
                            with self._lock:
                                last_msg_ts = float(self._last_message_ts or 0.0)
                                connected_at_ts = float(self._last_connected_ts or 0.0)
                            if self._should_reconnect_for_idle(
                                now_ts=now_ts,
                                connected_at_ts=connected_at_ts,
                                last_msg_ts=last_msg_ts,
                                stale_reconnect_sec=stale_reconnect_sec,
                            ):
                                with self._lock:
                                    self._last_error = (
                                        f"DHAN_WS_STALE_RECONNECT:{round(now_ts - last_msg_ts, 1)}s_no_messages"
                                    )
                                break
                            if connected_at_ts > 0 and last_msg_ts <= 0 and (now_ts - connected_at_ts) >= stale_reconnect_sec:
                                with self._lock:
                                    self._last_error = (
                                        f"DHAN_WS_WAITING_FIRST_MESSAGE:{round(now_ts - connected_at_ts, 1)}s"
                                    )
                                continue
                            continue

                        with self._lock:
                            self._message_count += 1
                            self._last_message_ts = time.time()

                        if not isinstance(msg, (bytes, bytearray)):
                            continue
                        try:
                            security_id, parsed = self._parse_binary(bytes(msg))
                            self._apply_fields(security_id, parsed, source="DHAN_WS_LIVE")
                        except Exception as exc:
                            with self._lock:
                                self._decode_errors += 1
                                self._last_error = f"DHAN_WS_DECODE_ERR:{type(exc).__name__}:{exc}"
            except Exception as exc:
                err_text = f"DHAN_WS_CONNECT_ERR:{type(exc).__name__}:{exc}"
                sleep_sec = self._connect_retry_delay_sec(err_text, self._reconnect_sec)
                with self._lock:
                    self._connected = False
                    self._reconnect_count += 1
                    self._last_error = err_text
                await asyncio.sleep(sleep_sec)
                continue

            with self._lock:
                self._connected = False
            await asyncio.sleep(self._reconnect_sec)
