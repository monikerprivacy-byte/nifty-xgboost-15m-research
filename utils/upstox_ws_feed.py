from __future__ import annotations

import asyncio
import contextlib
import json
import ssl
import threading
import time
import uuid
from typing import Any, Dict, Iterable, Optional, Tuple

import certifi
import requests

try:
    import websockets
except Exception:  # pragma: no cover - optional runtime dependency
    websockets = None  # type: ignore

from utils.upstox_market_data_pb2 import FeedResponse


def _safe_float(v: Any) -> Optional[float]:
    try:
        out = float(v)
    except Exception:
        return None
    return out if out > 0 else None


def _safe_non_negative_float(v: Any) -> Optional[float]:
    try:
        out = float(v)
    except Exception:
        return None
    if out != out:  # NaN
        return None
    if out in (float("inf"), float("-inf")):
        return None
    return out if out >= 0 else None


def _safe_finite_float(v: Any) -> Optional[float]:
    try:
        out = float(v)
    except Exception:
        return None
    if out != out:  # NaN
        return None
    if out in (float("inf"), float("-inf")):
        return None
    return out


_UPSTOX_WS_MODES = {"ltpc", "full", "full_d30", "option_greeks"}


def normalize_upstox_websocket_mode(mode: Any) -> str:
    raw = str(mode or "").strip().lower()
    if not raw:
        return "full"
    raw = raw.replace(" ", "_").replace("-", "_")
    alias = {
        # Upstox has legacy and v3 docs naming variants. In production we
        # normalize all depth-5 aliases to `full` because some accounts return
        # heartbeat-only frames when `full_d5` is sent directly.
        "full_d5": "full",
        "full5": "full",
        "full_d_5": "full",
        "d5": "full",
        "full30": "full_d30",
        "full_d_30": "full_d30",
        "d30": "full_d30",
        "optiongreeks": "option_greeks",
        "option_greeks_mode": "option_greeks",
        "option_chain": "option_greeks",
    }
    if raw in alias:
        raw = alias[raw]
    return raw if raw in _UPSTOX_WS_MODES else "full"


class UpstoxWebsocketFeed:
    """
    Background websocket feed for Upstox underlying prices.
    Safe-by-default: if websocket is unavailable, callers still use HTTP fallback.
    """

    def __init__(
        self,
        *,
        api_key: str,
        access_token: str,
        symbol_to_instrument: Dict[str, str],
        mode: str = "full",
        enforce_full_mode: bool = True,
        max_age_sec: float = 3.0,
        reconnect_sec: float = 3.0,
        open_timeout_sec: float = 10.0,
        recv_timeout_sec: float = 4.0,
        max_msg_size: int = 4_000_000,
    ) -> None:
        self._api_key = str(api_key or "").strip()
        self._access_token = str(access_token or "").strip()
        self._enforce_full_mode = bool(enforce_full_mode)
        self._mode = normalize_upstox_websocket_mode(mode)
        if self._enforce_full_mode and self._mode != "full":
            self._mode = "full"

        self._max_age_sec = max(0.2, float(max_age_sec or 3.0))
        self._reconnect_sec = max(0.5, float(reconnect_sec or 3.0))
        self._open_timeout_sec = max(2.0, float(open_timeout_sec or 10.0))
        self._recv_timeout_sec = max(0.5, float(recv_timeout_sec or 4.0))
        self._max_msg_size = max(64_000, int(max_msg_size or 4_000_000))

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._resubscribe_requested = False

        self._symbol_to_instrument: Dict[str, str] = {}
        self._instrument_to_symbol: Dict[str, str] = {}
        self.update_instruments(symbol_to_instrument)

        # symbol -> (ltp, ts, source)
        self._latest: Dict[str, Tuple[float, float, str]] = {}
        # symbol -> {"price": float, "volume": float|None, "oi": float|None, "iv": float|None, "ts": float, "source": str}
        self._latest_quote: Dict[str, Dict[str, Any]] = {}

        self._connected = False
        self._ws_url = ""
        self._last_connect_attempt_ts = 0.0
        self._last_connected_ts = 0.0
        self._last_message_ts = 0.0
        self._message_count = 0
        self._decode_errors = 0
        self._reconnect_count = 0
        self._last_error = ""
        self._quote_update_count = 0

    def request_resubscribe(self) -> None:
        with self._lock:
            self._resubscribe_requested = True

    def update_credentials(self, *, api_key: str, access_token: str) -> None:
        with self._lock:
            self._api_key = str(api_key or "").strip()
            self._access_token = str(access_token or "").strip()

    def update_mode(self, mode: str) -> None:
        m = normalize_upstox_websocket_mode(mode)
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
            self._max_age_sec = max(0.2, float(max_age_sec or 3.0))

    def has_symbol(self, symbol: str) -> bool:
        sym = str(symbol or "").strip().upper()
        if not sym:
            return False
        with self._lock:
            return sym in self._symbol_to_instrument

    def update_instruments(self, symbol_to_instrument: Dict[str, str]) -> None:
        clean_sym_to_inst: Dict[str, str] = {}
        clean_inst_to_sym: Dict[str, str] = {}
        for sym, inst in (symbol_to_instrument or {}).items():
            s = str(sym or "").strip().upper()
            k = str(inst or "").strip()
            if not s or not k:
                continue
            clean_sym_to_inst[s] = k
            clean_inst_to_sym[k] = s
        with self._lock:
            active_symbols = set(clean_sym_to_inst.keys())
            latest = getattr(self, "_latest", {})
            latest_quote = getattr(self, "_latest_quote", {})
            if active_symbols:
                self._latest = {k: v for k, v in latest.items() if k in active_symbols}
                self._latest_quote = {k: v for k, v in latest_quote.items() if k in active_symbols}
            else:
                latest.clear()
                latest_quote.clear()
            # Avoid forced resubscribe churn when the subscription set is unchanged.
            if clean_sym_to_inst == self._symbol_to_instrument:
                return
            self._symbol_to_instrument = clean_sym_to_inst
            self._instrument_to_symbol = clean_inst_to_sym
            self._resubscribe_requested = True

    def start(self) -> None:
        if websockets is None:
            with self._lock:
                self._last_error = "websockets_module_unavailable"
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._thread_main, name="upstox-ws-feed", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()

    def get_price(self, symbol: str, *, max_age_sec: Optional[float] = None) -> Tuple[Optional[float], str, Optional[float]]:
        quote, src, age = self.get_quote(symbol, max_age_sec=max_age_sec)
        if not quote:
            return None, src, age
        px = _safe_float(quote.get("price"))
        if px is None:
            return None, src, age
        return float(px), str(src or "UPSTOX_WS_LIVE"), age

    def get_quote(self, symbol: str, *, max_age_sec: Optional[float] = None) -> Tuple[Optional[Dict[str, Any]], str, Optional[float]]:
        sym = str(symbol or "").strip().upper()
        if not sym:
            return None, "UPSTOX_WS_EMPTY_SYMBOL", None
        now = time.time()
        with self._lock:
            row = self._latest_quote.get(sym)
            if not row:
                px_row = self._latest.get(sym)
                if px_row:
                    px, ts, src = px_row
                    row = {
                        "price": float(px),
                        "ts": float(ts),
                        "source": str(src or "UPSTOX_WS_LIVE"),
                    }
            ttl = float(max_age_sec) if max_age_sec is not None else float(self._max_age_sec)
        if not row:
            return None, "UPSTOX_WS_MISS", None
        ts = _safe_non_negative_float(row.get("ts"))
        if ts is None:
            return None, "UPSTOX_WS_MISS", None
        age = max(0.0, now - float(ts))
        if age > max(0.05, float(ttl)):
            return None, "UPSTOX_WS_STALE", age
        out: Dict[str, Any] = {
            "price": _safe_float(row.get("price")),
            "source": str(row.get("source", "UPSTOX_WS_LIVE") or "UPSTOX_WS_LIVE"),
            "ts": float(ts),
        }
        for fld in ("volume", "oi", "iv"):
            fv = _safe_non_negative_float(row.get(fld))
            if fv is not None:
                out[fld] = float(fv)
        for fld in ("bid", "ask", "tbq", "tsq"):
            fv = _safe_non_negative_float(row.get(fld))
            if fv is not None:
                out[fld] = float(fv)
        for fld in ("bid_qty", "ask_qty"):
            iv = _safe_non_negative_float(row.get(fld))
            if iv is not None:
                out[fld] = float(iv)
        for fld in ("delta", "theta", "gamma", "vega", "rho", "change_oi"):
            fv = _safe_finite_float(row.get(fld))
            if fv is not None:
                out[fld] = float(fv)
        return out, str(out.get("source", "UPSTOX_WS_LIVE")), age

    def snapshot(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            active_symbols = set(self._symbol_to_instrument.keys())
            latest = {
                s: {
                    "price": float(px),
                    "age_sec": round(max(0.0, now - ts), 3),
                    "source": str(src or "UPSTOX_WS_LIVE"),
                }
                for s, (px, ts, src) in self._latest.items()
                if s in active_symbols
            }
            for s, qrow in self._latest_quote.items():
                if s not in latest:
                    continue
                for fld in ("volume", "oi", "iv"):
                    fv = _safe_non_negative_float(qrow.get(fld))
                    if fv is not None:
                        latest[s][fld] = float(fv)
            return {
                "enabled": True,
                "connected": bool(self._connected),
                "symbols_subscribed": sorted(self._symbol_to_instrument.keys()),
                "instruments_subscribed": sorted(self._instrument_to_symbol.keys()),
                "ws_url_present": bool(self._ws_url),
                "last_connect_attempt_at": self._iso(self._last_connect_attempt_ts),
                "last_connected_at": self._iso(self._last_connected_ts),
                "last_message_at": self._iso(self._last_message_ts),
                "message_count": int(self._message_count),
                "decode_errors": int(self._decode_errors),
                "reconnect_count": int(self._reconnect_count),
                "last_error": str(self._last_error or ""),
                "mode": str(self._mode or "full"),
                "enforce_full_mode": bool(self._enforce_full_mode),
                "force_ltpc_mode": False,
                "quote_update_count": int(self._quote_update_count),
                "latest_prices": latest,
            }

    @staticmethod
    def _iso(ts: float) -> str:
        if not ts:
            return ""
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts))

    def _auth_headers(self) -> Dict[str, str]:
        with self._lock:
            api_key = str(self._api_key or "").strip()
            token = str(self._access_token or "").strip()
        hdrs = {
            "accept": "application/json",
            "Api-Version": "2.0",
            "Authorization": token if token.lower().startswith("bearer ") else f"Bearer {token}",
        }
        if api_key:
            hdrs["client_id"] = api_key
        return hdrs

    def _authorize_ws_url(self) -> Tuple[str, str]:
        urls = [
            "https://api.upstox.com/v3/feed/market-data-feed/authorize",
            "https://api.upstox.com/v2/feed/market-data-feed/authorize",
        ]
        headers = self._auth_headers()
        last_err = "UPSTOX_WS_AUTHORIZE_FAILED"
        for url in urls:
            try:
                resp = requests.get(url, headers=headers, timeout=10)
            except Exception as exc:
                last_err = f"UPSTOX_WS_AUTHORIZE_ERR:{type(exc).__name__}:{exc}"
                continue
            if int(resp.status_code) != 200:
                last_err = f"UPSTOX_WS_AUTHORIZE_HTTP:{int(resp.status_code)}"
                continue
            try:
                payload = resp.json()
            except Exception as exc:
                last_err = f"UPSTOX_WS_AUTHORIZE_JSON_ERR:{type(exc).__name__}:{exc}"
                continue
            data = payload.get("data", {}) if isinstance(payload, dict) else {}
            if not isinstance(data, dict):
                data = {}
            ws_url = (
                data.get("authorized_redirect_uri")
                or data.get("authorizedRedirectUri")
                or data.get("redirect_uri")
                or data.get("redirectUri")
                or ""
            )
            if ws_url:
                return str(ws_url), ""
            last_err = "UPSTOX_WS_AUTHORIZE_EMPTY_URL"
        return "", last_err

    async def _send_subscribe(self, ws: Any) -> None:
        with self._lock:
            keys = list(self._instrument_to_symbol.keys())
            mode = self._mode
        if not keys:
            return
        payload = {
            "guid": str(uuid.uuid4()),
            "method": "sub",
            "data": {"mode": mode, "instrumentKeys": keys},
        }
        payload_txt = json.dumps(payload, separators=(",", ":"))
        # Upstox v3 market-data feed expects binary subscribe payload.
        # Sending an additional text subscribe frame can lead to heartbeat-only
        # streams (market_info packets without live feeds) in some environments.
        try:
            await ws.send(payload_txt.encode("utf-8"))
        except TypeError:
            # Fallback for websocket clients that reject bytes payloads.
            await ws.send(payload_txt)

    def _extract_quote_from_feed(self, feed: Any) -> Optional[Dict[str, float]]:
        ltp: Optional[float] = None
        volume: Optional[float] = None
        oi: Optional[float] = None
        iv: Optional[float] = None
        bid: Optional[float] = None
        ask: Optional[float] = None
        bid_qty: Optional[float] = None
        ask_qty: Optional[float] = None
        tbq: Optional[float] = None
        tsq: Optional[float] = None
        change_oi: Optional[float] = None
        delta: Optional[float] = None
        theta: Optional[float] = None
        gamma: Optional[float] = None
        vega: Optional[float] = None
        rho: Optional[float] = None

        # New schema feed variants.
        with contextlib.suppress(Exception):
            if feed.HasField("ltpc"):
                ltp = _safe_float(feed.ltpc.ltp)
        with contextlib.suppress(Exception):
            if feed.HasField("ff") and feed.ff.HasField("ltpc"):
                ltp = _safe_float(feed.ff.ltpc.ltp)
            if feed.HasField("ff") and feed.ff.HasField("eFeedDetails"):
                volume = _safe_non_negative_float(feed.ff.eFeedDetails.vtt)
                oi = _safe_non_negative_float(feed.ff.eFeedDetails.oi)
                tbq = _safe_non_negative_float(feed.ff.eFeedDetails.tbq)
                tsq = _safe_non_negative_float(feed.ff.eFeedDetails.tsq)
                change_oi = _safe_finite_float(feed.ff.eFeedDetails.changeOi)
            if feed.HasField("ff") and feed.ff.HasField("optionGreeks"):
                iv = _safe_non_negative_float(feed.ff.optionGreeks.iv)
                delta = _safe_finite_float(feed.ff.optionGreeks.delta)
                theta = _safe_finite_float(feed.ff.optionGreeks.theta)
                gamma = _safe_finite_float(feed.ff.optionGreeks.gamma)
                vega = _safe_finite_float(feed.ff.optionGreeks.vega)
                rho = _safe_finite_float(feed.ff.optionGreeks.rho)
        with contextlib.suppress(Exception):
            if feed.HasField("fullFeed") and feed.fullFeed.HasField("ltpc"):
                ltp = _safe_float(feed.fullFeed.ltpc.ltp)
            if feed.HasField("fullFeed") and feed.fullFeed.HasField("eFeedDetails"):
                volume = _safe_non_negative_float(feed.fullFeed.eFeedDetails.vtt)
                oi = _safe_non_negative_float(feed.fullFeed.eFeedDetails.oi)
                tbq = _safe_non_negative_float(feed.fullFeed.eFeedDetails.tbq)
                tsq = _safe_non_negative_float(feed.fullFeed.eFeedDetails.tsq)
                change_oi = _safe_finite_float(feed.fullFeed.eFeedDetails.changeOi)
            if feed.HasField("fullFeed") and feed.fullFeed.HasField("optionGreeks"):
                iv = _safe_non_negative_float(feed.fullFeed.optionGreeks.iv)
                delta = _safe_finite_float(feed.fullFeed.optionGreeks.delta)
                theta = _safe_finite_float(feed.fullFeed.optionGreeks.theta)
                gamma = _safe_finite_float(feed.fullFeed.optionGreeks.gamma)
                vega = _safe_finite_float(feed.fullFeed.optionGreeks.vega)
                rho = _safe_finite_float(feed.fullFeed.optionGreeks.rho)
            if feed.HasField("fullFeed") and feed.fullFeed.HasField("marketLevel"):
                if len(feed.fullFeed.marketLevel.bids) > 0:
                    best_bid = feed.fullFeed.marketLevel.bids[0]
                    bid = _safe_float(best_bid.bidP)
                    bid_qty = _safe_non_negative_float(best_bid.bidQ)
                if len(feed.fullFeed.marketLevel.asks) > 0:
                    best_ask = feed.fullFeed.marketLevel.asks[0]
                    ask = _safe_float(best_ask.askP)
                    ask_qty = _safe_non_negative_float(best_ask.askQ)

        if ltp is None:
            return None
        out: Dict[str, float] = {"price": float(ltp)}
        if volume is not None:
            out["volume"] = float(volume)
        if oi is not None:
            out["oi"] = float(oi)
        if iv is not None:
            out["iv"] = float(iv)
        if bid is not None:
            out["bid"] = float(bid)
        if ask is not None:
            out["ask"] = float(ask)
        if bid_qty is not None:
            out["bid_qty"] = float(bid_qty)
        if ask_qty is not None:
            out["ask_qty"] = float(ask_qty)
        if tbq is not None:
            out["tbq"] = float(tbq)
        if tsq is not None:
            out["tsq"] = float(tsq)
        if change_oi is not None:
            out["change_oi"] = float(change_oi)
        for key, value in {
            "delta": delta,
            "theta": theta,
            "gamma": gamma,
            "vega": vega,
            "rho": rho,
        }.items():
            if value is not None:
                out[key] = float(value)
        return out

    @staticmethod
    def _dict_path_get(payload: Any, path: Tuple[str, ...]) -> Any:
        cur: Any = payload
        for key in path:
            if isinstance(key, int):
                if not isinstance(cur, (list, tuple)) or key < 0 or key >= len(cur):
                    return None
                cur = cur[key]
                continue
            if not isinstance(cur, dict) or key not in cur:
                return None
            cur = cur.get(key)
        return cur

    def _extract_quote_from_json_row(self, row: Any) -> Optional[Dict[str, float]]:
        if not isinstance(row, dict):
            return None
        ltp_paths = (
            ("ltpc", "ltp"),
            ("ff", "ltpc", "ltp"),
            ("fullFeed", "ltpc", "ltp"),
            ("ff", "marketFF", "ltpc", "ltp"),
            ("marketFF", "ltpc", "ltp"),
            ("firstLevelWithGreeks", "ltpc", "ltp"),
            ("indexFF", "ltpc", "ltp"),
        )
        vol_paths = (
            ("ff", "eFeedDetails", "vtt"),
            ("fullFeed", "eFeedDetails", "vtt"),
            ("ff", "marketFF", "eFeedDetails", "vtt"),
            ("marketFF", "eFeedDetails", "vtt"),
            ("firstLevelWithGreeks", "eFeedDetails", "vtt"),
            ("eFeedDetails", "vtt"),
            ("vtt",),
        )
        oi_paths = (
            ("ff", "eFeedDetails", "oi"),
            ("fullFeed", "eFeedDetails", "oi"),
            ("ff", "marketFF", "eFeedDetails", "oi"),
            ("marketFF", "eFeedDetails", "oi"),
            ("firstLevelWithGreeks", "eFeedDetails", "oi"),
            ("eFeedDetails", "oi"),
            ("oi",),
        )
        iv_paths = (
            ("ff", "optionGreeks", "iv"),
            ("fullFeed", "optionGreeks", "iv"),
            ("ff", "marketFF", "optionGreeks", "iv"),
            ("marketFF", "optionGreeks", "iv"),
            ("firstLevelWithGreeks", "optionGreeks", "iv"),
            ("optionGreeks", "iv"),
            ("iv",),
        )
        def _path_float(paths: Tuple[Tuple[str, ...], ...], *, signed: bool = False) -> Optional[float]:
            for p in paths:
                cand = (
                    _safe_finite_float(self._dict_path_get(row, p))
                    if signed
                    else _safe_non_negative_float(self._dict_path_get(row, p))
                )
                if cand is not None:
                    return cand
            return None
        bid_paths = (
            ("fullFeed", "marketLevel", "bids", 0, "bidP"),
            ("marketFF", "marketLevel", "bids", 0, "bidP"),
            ("bidP",),
            ("bid",),
        )
        ask_paths = (
            ("fullFeed", "marketLevel", "asks", 0, "askP"),
            ("marketFF", "marketLevel", "asks", 0, "askP"),
            ("askP",),
            ("ask",),
        )
        bid_qty_paths = (
            ("fullFeed", "marketLevel", "bids", 0, "bidQ"),
            ("marketFF", "marketLevel", "bids", 0, "bidQ"),
            ("bidQ",),
            ("bid_qty",),
        )
        ask_qty_paths = (
            ("fullFeed", "marketLevel", "asks", 0, "askQ"),
            ("marketFF", "marketLevel", "asks", 0, "askQ"),
            ("askQ",),
            ("ask_qty",),
        )
        tbq_paths = (
            ("ff", "eFeedDetails", "tbq"),
            ("fullFeed", "eFeedDetails", "tbq"),
            ("ff", "marketFF", "eFeedDetails", "tbq"),
            ("marketFF", "eFeedDetails", "tbq"),
            ("firstLevelWithGreeks", "eFeedDetails", "tbq"),
            ("eFeedDetails", "tbq"),
            ("tbq",),
        )
        tsq_paths = (
            ("ff", "eFeedDetails", "tsq"),
            ("fullFeed", "eFeedDetails", "tsq"),
            ("ff", "marketFF", "eFeedDetails", "tsq"),
            ("marketFF", "eFeedDetails", "tsq"),
            ("firstLevelWithGreeks", "eFeedDetails", "tsq"),
            ("eFeedDetails", "tsq"),
            ("tsq",),
        )
        change_oi_paths = (
            ("ff", "eFeedDetails", "changeOi"),
            ("fullFeed", "eFeedDetails", "changeOi"),
            ("ff", "marketFF", "eFeedDetails", "changeOi"),
            ("marketFF", "eFeedDetails", "changeOi"),
            ("firstLevelWithGreeks", "eFeedDetails", "changeOi"),
            ("eFeedDetails", "changeOi"),
            ("changeOi",),
            ("change_oi",),
        )
        greek_paths = {
            "delta": (
                ("ff", "optionGreeks", "delta"),
                ("fullFeed", "optionGreeks", "delta"),
                ("ff", "marketFF", "optionGreeks", "delta"),
                ("marketFF", "optionGreeks", "delta"),
                ("firstLevelWithGreeks", "optionGreeks", "delta"),
                ("optionGreeks", "delta"),
                ("delta",),
            ),
            "theta": (
                ("ff", "optionGreeks", "theta"),
                ("fullFeed", "optionGreeks", "theta"),
                ("ff", "marketFF", "optionGreeks", "theta"),
                ("marketFF", "optionGreeks", "theta"),
                ("firstLevelWithGreeks", "optionGreeks", "theta"),
                ("optionGreeks", "theta"),
                ("theta",),
            ),
            "gamma": (
                ("ff", "optionGreeks", "gamma"),
                ("fullFeed", "optionGreeks", "gamma"),
                ("ff", "marketFF", "optionGreeks", "gamma"),
                ("marketFF", "optionGreeks", "gamma"),
                ("firstLevelWithGreeks", "optionGreeks", "gamma"),
                ("optionGreeks", "gamma"),
                ("gamma",),
            ),
            "vega": (
                ("ff", "optionGreeks", "vega"),
                ("fullFeed", "optionGreeks", "vega"),
                ("ff", "marketFF", "optionGreeks", "vega"),
                ("marketFF", "optionGreeks", "vega"),
                ("firstLevelWithGreeks", "optionGreeks", "vega"),
                ("optionGreeks", "vega"),
                ("vega",),
            ),
            "rho": (
                ("ff", "optionGreeks", "rho"),
                ("fullFeed", "optionGreeks", "rho"),
                ("ff", "marketFF", "optionGreeks", "rho"),
                ("marketFF", "optionGreeks", "rho"),
                ("firstLevelWithGreeks", "optionGreeks", "rho"),
                ("optionGreeks", "rho"),
                ("rho",),
            ),
        }

        ltp: Optional[float] = None
        for p in ltp_paths:
            cand = _safe_float(self._dict_path_get(row, p))
            if cand is not None:
                ltp = cand
                break
        if ltp is None:
            return None

        volume: Optional[float] = None
        for p in vol_paths:
            cand = _safe_non_negative_float(self._dict_path_get(row, p))
            if cand is not None:
                volume = cand
                break

        oi: Optional[float] = None
        for p in oi_paths:
            cand = _safe_non_negative_float(self._dict_path_get(row, p))
            if cand is not None:
                oi = cand
                break

        iv: Optional[float] = None
        for p in iv_paths:
            cand = _safe_non_negative_float(self._dict_path_get(row, p))
            if cand is not None:
                iv = cand
                break
        bid = _path_float(bid_paths, signed=False)
        ask = _path_float(ask_paths, signed=False)
        bid_qty = _path_float(bid_qty_paths, signed=False)
        ask_qty = _path_float(ask_qty_paths, signed=False)
        tbq = _path_float(tbq_paths, signed=False)
        tsq = _path_float(tsq_paths, signed=False)
        change_oi = _path_float(change_oi_paths, signed=True)
        greeks = {
            key: _path_float(paths, signed=True)
            for key, paths in greek_paths.items()
        }

        out: Dict[str, float] = {"price": float(ltp)}
        if volume is not None:
            out["volume"] = float(volume)
        if oi is not None:
            out["oi"] = float(oi)
        if iv is not None:
            out["iv"] = float(iv)
        if bid is not None:
            out["bid"] = float(bid)
        if ask is not None:
            out["ask"] = float(ask)
        if bid_qty is not None:
            out["bid_qty"] = float(bid_qty)
        if ask_qty is not None:
            out["ask_qty"] = float(ask_qty)
        if tbq is not None:
            out["tbq"] = float(tbq)
        if tsq is not None:
            out["tsq"] = float(tsq)
        if change_oi is not None:
            out["change_oi"] = float(change_oi)
        for key, value in greeks.items():
            if value is not None:
                out[key] = float(value)
        return out

    def _extract_quotes_from_json(self, payload: Any) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        if not isinstance(payload, dict):
            return out
        feeds = payload.get("feeds", {})
        if not isinstance(feeds, dict):
            return out
        for ikey, row in feeds.items():
            quote = self._extract_quote_from_json_row(row)
            if quote:
                out[str(ikey)] = quote
        return out

    def _apply_quotes(self, quotes_by_instrument: Dict[str, Dict[str, float]], source: str) -> int:
        if not quotes_by_instrument:
            return 0
        now = time.time()
        updates = 0
        with self._lock:
            for ikey, quote in quotes_by_instrument.items():
                sym = self._instrument_to_symbol.get(str(ikey))
                if not sym:
                    continue
                px = _safe_float((quote or {}).get("price"))
                if px is None:
                    continue
                src = str(source or "UPSTOX_WS_LIVE")
                self._latest[sym] = (float(px), now, src)
                qrow: Dict[str, Any] = {
                    "price": float(px),
                    "ts": float(now),
                    "source": src,
                }
                for fld in ("volume", "oi", "iv", "bid", "ask", "tbq", "tsq"):
                    fv = _safe_non_negative_float((quote or {}).get(fld))
                    if fv is not None:
                        qrow[fld] = float(fv)
                for fld in ("delta", "theta", "gamma", "vega", "rho", "change_oi"):
                    fv = _safe_finite_float((quote or {}).get(fld))
                    if fv is not None:
                        qrow[fld] = float(fv)
                for fld in ("bid_qty", "ask_qty"):
                    iv = _safe_non_negative_float((quote or {}).get(fld))
                    if iv is not None:
                        qrow[fld] = int(iv)
                self._latest_quote[sym] = qrow
                updates += 1
            if updates > 0:
                self._quote_update_count += int(updates)
        return updates

    def _apply_prices(self, prices_by_instrument: Dict[str, float], source: str) -> int:
        if not prices_by_instrument:
            return 0
        quotes = {str(k): {"price": float(v)} for k, v in prices_by_instrument.items()}
        return self._apply_quotes(quotes, source=source)

    def _decode_binary(self, msg: bytes) -> int:
        feed = FeedResponse()
        feed.ParseFromString(bytes(msg))
        rows: Dict[str, Dict[str, float]] = {}
        for ikey, frow in feed.feeds.items():
            quote = self._extract_quote_from_feed(frow)
            if not quote:
                continue
            rows[str(ikey)] = quote
        return self._apply_quotes(rows, source="UPSTOX_WS_LIVE")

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
            ws_url, err = self._authorize_ws_url()
            if not ws_url:
                with self._lock:
                    self._connected = False
                    self._last_error = str(err or "UPSTOX_WS_AUTHORIZE_FAILED")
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
                        self._quote_update_count = 0

                    await self._send_subscribe(ws)
                    stale_reconnect_sec = max(20.0, float(self._recv_timeout_sec) * 6.0)
                    mode_fallback_grace_sec = max(8.0, float(self._recv_timeout_sec) * 2.0)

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
                                mode = str(self._mode or "ltpc")
                                quote_updates = int(self._quote_update_count or 0)
                                msg_count = int(self._message_count or 0)
                            # Some accounts/segments can acknowledge non-LTPC
                            # subscriptions but still emit no valid quote rows.
                            # Auto-downgrade once to LTPC to keep pipeline alive.
                            if (
                                mode != "ltpc"
                                and msg_count > 0
                                and quote_updates <= 0
                                and connected_at_ts > 0
                                and (now_ts - connected_at_ts) >= mode_fallback_grace_sec
                            ):
                                with self._lock:
                                    if self._enforce_full_mode:
                                        self._last_error = "UPSTOX_WS_FULL_ENFORCED_NO_VALID_QUOTES"
                                    elif self._mode != "ltpc":
                                        prev_mode = str(self._mode or mode)
                                        self._mode = "ltpc"
                                        self._resubscribe_requested = True
                                        self._last_error = (
                                            f"UPSTOX_WS_MODE_FALLBACK:{prev_mode}->ltpc:no_valid_quotes"
                                        )
                                        continue
                            ref_ts = last_msg_ts if last_msg_ts > 0 else connected_at_ts
                            if ref_ts > 0 and (now_ts - ref_ts) >= stale_reconnect_sec:
                                with self._lock:
                                    self._last_error = (
                                        f"UPSTOX_WS_STALE_RECONNECT:{round(now_ts - ref_ts, 1)}s_no_messages"
                                    )
                                break
                            continue

                        with self._lock:
                            self._message_count += 1
                            self._last_message_ts = time.time()

                        try:
                            updates = 0
                            if isinstance(msg, (bytes, bytearray)):
                                updates = int(self._decode_binary(bytes(msg)) or 0)
                            elif isinstance(msg, str):
                                parsed = json.loads(msg)
                                rows = self._extract_quotes_from_json(parsed)
                                updates = int(self._apply_quotes(rows, source="UPSTOX_WS_LIVE") or 0)
                            if updates <= 0:
                                now_ts = time.time()
                                with self._lock:
                                    mode = str(self._mode or "ltpc")
                                    quote_updates = int(self._quote_update_count or 0)
                                    connected_at_ts = float(self._last_connected_ts or 0.0)
                                if (
                                    mode != "ltpc"
                                    and quote_updates <= 0
                                    and connected_at_ts > 0
                                    and (now_ts - connected_at_ts) >= mode_fallback_grace_sec
                                ):
                                    with self._lock:
                                        if self._enforce_full_mode:
                                            self._last_error = "UPSTOX_WS_FULL_ENFORCED_NO_VALID_QUOTES"
                                        elif self._mode != "ltpc":
                                            prev_mode = str(self._mode or mode)
                                            self._mode = "ltpc"
                                            self._resubscribe_requested = True
                                            self._last_error = (
                                                f"UPSTOX_WS_MODE_FALLBACK:{prev_mode}->ltpc:no_valid_quotes"
                                            )
                        except Exception as exc:
                            with self._lock:
                                self._decode_errors += 1
                                self._last_error = f"UPSTOX_WS_DECODE_ERR:{type(exc).__name__}:{exc}"
            except Exception as exc:
                with self._lock:
                    self._connected = False
                    self._reconnect_count += 1
                    self._last_error = f"UPSTOX_WS_CONNECT_ERR:{type(exc).__name__}:{exc}"
                await asyncio.sleep(self._reconnect_sec)
                continue

            with self._lock:
                self._connected = False
            await asyncio.sleep(self._reconnect_sec)
