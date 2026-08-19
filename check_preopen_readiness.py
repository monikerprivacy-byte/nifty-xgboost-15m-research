#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
import socket
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.error import URLError
from urllib.request import urlopen
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent
CFG_PATH = ROOT / "data" / "live_gateway_config.json"
HEALTH_PATH = ROOT / "logs" / "live_health.json"
API_STATE_CLIENT_TIMEOUT_SEC = 5.0


def _load_json(path: Path) -> Dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _fetch_state(api_base: str) -> Dict[str, Any]:
    url = f"{api_base.rstrip('/')}/api/state"
    # Keep the client timeout above the server's full API budget so readiness
    # checks can receive a failsafe payload instead of misreporting unreachable.
    with urlopen(url, timeout=API_STATE_CLIENT_TIMEOUT_SEC) as resp:  # nosec B310
        raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        return raw if isinstance(raw, dict) else {}


def _normalize_symbols(raw: Any) -> List[str]:
    return [str(s).strip().upper() for s in (raw or []) if str(s).strip()]


def _provider_priority(cfg: Dict[str, Any]) -> List[str]:
    return [
        str(p).strip().lower()
        for p in (cfg.get("provider_priority", []) or [])
        if str(p).strip()
    ]


def _check_ws_provider(
    *,
    provider: str,
    ws: Dict[str, Any],
    expected_symbols: List[str],
    errs: List[str],
    warns: List[str],
) -> None:
    prefix = f"{provider}_ws"
    if not bool(ws.get("enabled", False)):
        errs.append(f"{prefix}_disabled")
        return
    if not bool(ws.get("connected", False)):
        errs.append(f"{prefix}_not_connected")
    if int(ws.get("decode_errors", 0) or 0) > 0:
        errs.append(f"{prefix}_decode_errors:{int(ws.get('decode_errors', 0) or 0)}")
    if int(ws.get("reconnect_count", 0) or 0) > 3:
        warns.append(f"{prefix}_reconnect_count_high:{int(ws.get('reconnect_count', 0) or 0)}")

    subscribed = _normalize_symbols(ws.get("symbols_subscribed", []))
    subscribed_set = set(subscribed)
    expected_set = set(expected_symbols)
    if expected_set and (expected_set - subscribed_set):
        errs.append(f"{prefix}_missing_symbols:{sorted(expected_set - subscribed_set)}")

    latest_prices = ws.get("latest_prices", {}) if isinstance(ws.get("latest_prices", {}), dict) else {}
    if expected_set:
        missing_prices = sorted([s for s in expected_set if s not in latest_prices])
        if missing_prices:
            warns.append(f"{prefix}_missing_latest_prices:{missing_prices}")


def evaluate(api_base: str) -> Tuple[List[str], List[str]]:
    errs: List[str] = []
    warns: List[str] = []

    if not CFG_PATH.exists():
        errs.append(f"missing_config:{CFG_PATH}")
        return errs, warns
    if not HEALTH_PATH.exists():
        errs.append(f"missing_health:{HEALTH_PATH}")
        return errs, warns

    cfg = _load_json(CFG_PATH)
    provider_priority = _provider_priority(cfg)
    expected_symbols = _normalize_symbols(cfg.get("symbols", []))
    if not expected_symbols:
        up_cfg = cfg.get("upstox", {}) if isinstance(cfg.get("upstox", {}), dict) else {}
        expected_symbols = _normalize_symbols(up_cfg.get("websocket_symbols", []))

    health = _load_json(HEALTH_PATH)
    checked_at = str(health.get("checked_at") or "").strip()
    if checked_at:
        try:
            age_sec = (datetime.now() - datetime.fromisoformat(checked_at)).total_seconds()
            if age_sec > 180:
                errs.append(f"health_stale:{int(age_sec)}s")
        except Exception:
            warns.append("health_checked_at_parse_failed")
    else:
        errs.append("health_checked_at_missing")

    require_dhan = ("dhan" in provider_priority) or bool(cfg.get("dhan", {}).get("websocket_enabled", False))
    require_upstox = ("upstox" in provider_priority) or bool(cfg.get("upstox", {}).get("websocket_enabled", False))

    if require_dhan:
        dhan_ws = health.get("dhan_ws", {}) if isinstance(health.get("dhan_ws", {}), dict) else {}
        _check_ws_provider(
            provider="dhan",
            ws=dhan_ws,
            expected_symbols=expected_symbols,
            errs=errs,
            warns=warns,
        )
    if require_upstox:
        upstox_ws = health.get("upstox_ws", {}) if isinstance(health.get("upstox_ws", {}), dict) else {}
        _check_ws_provider(
            provider="upstox",
            ws=upstox_ws,
            expected_symbols=expected_symbols,
            errs=errs,
            warns=warns,
        )

    dns_hosts: List[str] = []
    if require_upstox:
        dns_hosts.extend(["api.upstox.com", "wsfeeder-api.upstox.com"])
    if require_dhan:
        dhan_cfg = cfg.get("dhan", {}) if isinstance(cfg.get("dhan", {}), dict) else {}
        dhan_api_base = str(dhan_cfg.get("api_base_url", "https://api.dhan.co/v2") or "").strip()
        host = urlparse(dhan_api_base).hostname or "api.dhan.co"
        dns_hosts.append(host)

    for host in dns_hosts:
        try:
            socket.getaddrinfo(host, 443)
        except Exception as exc:
            errs.append(f"dns_resolve_failed:{host}:{type(exc).__name__}:{exc}")

    # Optional API validation: if server is up, check current board sources.
    try:
        state = _fetch_state(api_base=api_base)
        market = state.get("market", {}) if isinstance(state.get("market", {}), dict) else {}
        if market:
            def _is_live_source(src: Any) -> bool:
                tag = str(src or "").strip().upper()
                if not tag:
                    return False
                if "FALLBACK" in tag or tag.startswith("DB"):
                    return False
                return ("LIVE" in tag) or ("WS" in tag)

            non_ws = sorted(
                [
                    sym
                    for sym, row in market.items()
                    if isinstance(row, dict)
                    and not _is_live_source(row.get("underlying_source", ""))
                ]
            )
            if non_ws:
                warns.append(f"underlying_not_ws:{non_ws}")
    except (URLError, TimeoutError, OSError):
        warns.append("api_state_unreachable")
    except Exception as exc:
        warns.append(f"api_state_check_error:{type(exc).__name__}:{exc}")

    return errs, warns


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-open readiness checks for websocket-based live mode.")
    parser.add_argument("--api-base", default="http://127.0.0.1:8900", help="Live gateway API base URL")
    args = parser.parse_args()

    errs, warns = evaluate(api_base=str(args.api_base))

    print("PREOPEN_READINESS")
    if errs:
        print("status: FAIL")
        for e in errs:
            print(f"error: {e}")
    else:
        print("status: PASS")

    for w in warns:
        print(f"warn: {w}")

    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
