#!/usr/bin/env python3
import json
import pathlib
import threading
import time
from typing import Any

from fyers_apiv3.FyersWebsocket import data_ws

from utils.live_market import fyers_default_symbol


def main() -> int:
    cfg = json.loads(pathlib.Path("data/live_gateway_config.json").read_text())
    fy_cfg = cfg.get("fyers", {}) or {}
    client_id = str(fy_cfg.get("client_id", "") or "").strip()
    access_token = str(fy_cfg.get("access_token", "") or "").strip()
    if not client_id or not access_token:
        print(json.dumps({"ok": False, "error": "missing_fyers_creds"}))
        return 0

    ws_token = access_token if ":" in access_token else f"{client_id}:{access_token}"
    symbols = [fyers_default_symbol("NIFTY"), fyers_default_symbol("BANKNIFTY")]
    events: list[dict[str, Any]] = []
    messages: list[Any] = []
    done = threading.Event()
    started = time.time()

    def on_message(msg: Any) -> None:
        messages.append(msg)
        if len(messages) >= 4:
            done.set()

    def on_error(msg: Any) -> None:
        events.append({"type": "error", "msg": msg})
        done.set()

    def on_close(msg: Any = None) -> None:
        events.append({"type": "close", "msg": msg})
        done.set()

    def on_connect() -> None:
        events.append({"type": "open"})
        try:
            socket.subscribe(symbols=symbols, data_type="SymbolUpdate")
            socket.keep_running()
        except Exception as exc:
            events.append({"type": "subscribe_exc", "msg": repr(exc)})
            done.set()

    socket = data_ws.FyersDataSocket(
        access_token=ws_token,
        litemode=False,
        reconnect=False,
        write_to_file=False,
        on_connect=on_connect,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close,
    )
    thread = threading.Thread(target=socket.connect, daemon=True)
    thread.start()
    done.wait(20)
    try:
        socket.close_connection()
    except Exception:
        pass
    time.sleep(1)

    out = {
        "ok": bool(messages),
        "symbols": symbols,
        "events": events[:5],
        "message_count": len(messages),
        "elapsed_sec": round(time.time() - started, 3),
    }
    if messages and isinstance(messages[0], dict):
        first = messages[0]
        out["first_message_keys"] = sorted(first.keys())
        out["first_message_sample"] = {
            k: first.get(k)
            for k in ("symbol", "ltp", "type", "ch", "chp", "bid_price", "ask_price", "exch_feed_time")
            if k in first
        }
    print(json.dumps(out, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
