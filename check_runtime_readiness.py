#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import socket
import statistics
import time
from datetime import datetime, time as dt_time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
CFG_PATH = ROOT / "data" / "live_gateway_config.json"
HEALTH_PATH = ROOT / "logs" / "live_health.json"
DEFAULT_API_BASE = "http://127.0.0.1:8900"
SAFE_PROVIDER_PRIORITY = ["dhan", "upstox", "db"]
LIVE_FRESHNESS_CONFIRM_SAMPLES = 3
LIVE_FRESHNESS_CONFIRM_SLEEP_SEC = 2.0
API_STATE_FETCH_RETRIES = 3
API_STATE_FETCH_RETRY_SLEEP_SEC = 0.75
API_STATE_CLIENT_TIMEOUT_SEC = 6.0


def _load_json(path: Path) -> Dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _auth_header() -> str:
    user = str(os.getenv("LIVE_PANEL_AUTH_USER", "") or "").strip()
    password = str(os.getenv("LIVE_PANEL_AUTH_PASSWORD", "") or "").strip()
    if not user or not password:
        return ""
    token = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
    return f"Basic {token}"


def _fetch_state(api_base: str) -> Dict[str, Any]:
    url = f"{api_base.rstrip('/')}/api/state?compact=1"
    headers = {}
    auth = _auth_header()
    if auth:
        headers["Authorization"] = auth
    req = Request(url, headers=headers)
    # Keep the client timeout above the server's compact API budget so the
    # checker receives the failsafe payload instead of timing out early.
    with urlopen(req, timeout=API_STATE_CLIENT_TIMEOUT_SEC) as resp:  # nosec B310
        raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        return raw if isinstance(raw, dict) else {}


def _probe_latency(api_base: str, samples: int) -> Dict[str, float]:
    if samples <= 0:
        return {}
    timings: List[float] = []
    last_exc: Optional[Exception] = None
    for _ in range(samples):
        started = time.perf_counter()
        try:
            _fetch_state(api_base)
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_exc = exc
            continue
        timings.append((time.perf_counter() - started) * 1000.0)
    if not timings:
        if last_exc is not None:
            raise last_exc
        return {}
    quantiles = statistics.quantiles(timings, n=20) if len(timings) >= 2 else timings
    p95 = quantiles[18] if len(timings) >= 2 else timings[0]
    return {
        "p50_ms": round(float(statistics.median(timings)), 2),
        "p95_ms": round(float(p95), 2),
        "max_ms": round(float(max(timings)), 2),
    }


def _normalize_symbols(raw: Any) -> List[str]:
    return [str(s).strip().upper() for s in (raw or []) if str(s).strip()]


def _provider_priority(cfg: Dict[str, Any]) -> List[str]:
    return [
        str(p).strip().lower()
        for p in (cfg.get("provider_priority", []) or [])
        if str(p).strip()
    ]


def _provider_cfg(cfg: Dict[str, Any], provider: str) -> Dict[str, Any]:
    raw = cfg.get(str(provider or "").strip().lower(), {})
    return raw if isinstance(raw, dict) else {}


def _provider_disabled(cfg: Dict[str, Any], provider: str) -> bool:
    provider_key = str(provider or "").strip().lower()
    if provider_key == "dhan":
        return bool(cfg.get("provider_disable_dhan", False))
    if provider_key == "mstock":
        return bool(cfg.get("provider_disable_mstock", True))
    if provider_key == "fyers":
        return bool(cfg.get("provider_disable_fyers", True))
    return False


def _provider_ws_enabled(cfg: Dict[str, Any], provider: str) -> bool:
    provider_cfg = _provider_cfg(cfg, provider)
    return bool(provider_cfg.get("websocket_enabled", True))


def _primary_required_ws_provider(cfg: Dict[str, Any]) -> str:
    candidates = ("dhan", "upstox")
    priority = _provider_priority(cfg)
    for provider in priority:
        provider_key = str(provider or "").strip().lower()
        if provider_key not in candidates:
            continue
        if _provider_disabled(cfg, provider_key):
            continue
        if not _provider_ws_enabled(cfg, provider_key):
            continue
        return provider_key
    for provider_key in candidates:
        if _provider_disabled(cfg, provider_key):
            continue
        if not _provider_ws_enabled(cfg, provider_key):
            continue
        return provider_key
    return ""


def _parse_iso_ts(raw: Any) -> Optional[datetime]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except Exception:
        return None


def _ts_age_sec(raw: Any, *, now_dt: datetime) -> Optional[float]:
    parsed = _parse_iso_ts(raw)
    if parsed is None:
        return None
    try:
        if parsed.tzinfo is None and now_dt.tzinfo is not None:
            parsed = parsed.replace(tzinfo=now_dt.tzinfo)
        elif parsed.tzinfo is not None and now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=parsed.tzinfo)
        return max(0.0, (now_dt - parsed).total_seconds())
    except Exception:
        return None


def _safe_int(raw: Any, default: int = 0) -> int:
    try:
        return int(raw)
    except Exception:
        return default


def _safe_float(raw: Any) -> Optional[float]:
    try:
        if raw is None:
            return None
        val = float(raw)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    except Exception:
        return None


def _expected_symbols(cfg: Dict[str, Any]) -> List[str]:
    symbols = _normalize_symbols(cfg.get("symbols", []))
    if symbols:
        return symbols
    up_cfg = cfg.get("upstox", {}) if isinstance(cfg.get("upstox", {}), dict) else {}
    return _normalize_symbols(up_cfg.get("websocket_symbols", []))


def _expected_ws_symbols(cfg: Dict[str, Any], provider: str) -> List[str]:
    base_symbols = _expected_symbols(cfg)
    provider_cfg = cfg.get(str(provider or "").strip().lower(), {})
    provider_cfg = provider_cfg if isinstance(provider_cfg, dict) else {}
    provider_symbols = _normalize_symbols(provider_cfg.get("websocket_symbols", []))
    return provider_symbols or base_symbols


def _panel_market_probe(state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    panel_meta = state.get("panel_meta", {}) if isinstance(state, dict) else {}
    panel_market = panel_meta.get("market", {}) if isinstance(panel_meta.get("market", {}), dict) else {}
    panel_sync = panel_meta.get("sync", {}) if isinstance(panel_meta.get("sync", {}), dict) else {}
    panel_shadow = panel_meta.get("shadow", {}) if isinstance(panel_meta.get("shadow", {}), dict) else {}
    return {
        "rows_total": _safe_int(panel_market.get("rows_total", 0)),
        "live_underlying_fresh_rows": _safe_int(panel_market.get("live_underlying_fresh_rows", 0)),
        "live_contract_fresh_rows": _safe_int(panel_market.get("live_contract_fresh_rows", 0)),
        "signal_rows": _safe_int(panel_market.get("signal_rows", 0)),
        "quote_max_age_sec": _safe_float(panel_market.get("quote_max_age_sec")),
        "signal_max_age_sec": _safe_float(panel_market.get("signal_max_age_sec")),
        "quote_capture_live": bool(panel_sync.get("quote_capture_live", False)),
        "shadow_sample_age_sec": _safe_float(panel_shadow.get("sample_age_sec")),
    }


def _format_probe_summary(probe: Dict[str, Any]) -> str:
    quote_age = probe.get("quote_max_age_sec")
    signal_age = probe.get("signal_max_age_sec")
    shadow_age = probe.get("shadow_sample_age_sec")
    return (
        f"rows={probe.get('rows_total', 0)}"
        f",u={probe.get('live_underlying_fresh_rows', 0)}"
        f",c={probe.get('live_contract_fresh_rows', 0)}"
        f",signal_rows={probe.get('signal_rows', 0)}"
        f",quote_age={round(float(quote_age), 3) if quote_age is not None else 'na'}"
        f",signal_age={round(float(signal_age), 3) if signal_age is not None else 'na'}"
        f",shadow_age={round(float(shadow_age), 3) if shadow_age is not None else 'na'}"
        f",capture_live={int(bool(probe.get('quote_capture_live', False)))}"
    )


def _is_recoverable_live_freshness_issue(snapshot: Dict[str, Any], probe: Dict[str, Any]) -> bool:
    if str(snapshot.get("resolved_mode") or "") != "live":
        return False
    if not bool(probe.get("quote_capture_live", False)):
        return False
    if int(probe.get("rows_total", 0)) <= 0:
        return False
    if int(probe.get("signal_rows", 0)) <= 0:
        return False
    errors = list(snapshot.get("errors", []) or [])
    warnings = list(snapshot.get("warnings", []) or [])
    return (
        "live_underlying_fresh_rows_zero" in errors
        or "live_contract_fresh_rows_zero" in warnings
        or any(str(item).startswith("quote_max_age_high:") for item in warnings)
    )


def _probe_is_live_fresh(probe: Dict[str, Any]) -> bool:
    quote_age = probe.get("quote_max_age_sec")
    return (
        bool(probe.get("quote_capture_live", False))
        and int(probe.get("rows_total", 0)) > 0
        and int(probe.get("signal_rows", 0)) > 0
        and int(probe.get("live_underlying_fresh_rows", 0)) > 0
        and int(probe.get("live_contract_fresh_rows", 0)) > 0
        and (quote_age is None or float(quote_age) <= 45.0)
    )


def _is_weekday(now_dt: datetime) -> bool:
    return now_dt.weekday() < 5


def _parse_hhmm(value: Any, default_h: int, default_m: int) -> dt_time:
    raw = str(value or "").strip()
    if ":" not in raw:
        return dt_time(default_h, default_m)
    hh_s, mm_s = raw.split(":", 1)
    try:
        hh = min(23, max(0, int(hh_s)))
        mm = min(59, max(0, int(mm_s)))
        return dt_time(hh, mm)
    except Exception:
        return dt_time(default_h, default_m)


def _is_preopen_window(now_dt: datetime, cfg: Optional[Dict[str, Any]] = None) -> bool:
    if not _is_weekday(now_dt):
        return False
    cfg = cfg if isinstance(cfg, dict) else {}
    now_t = now_dt.time()
    preopen_t = _parse_hhmm(cfg.get("market_preopen_hhmm", "09:00"), 9, 0)
    open_t = _parse_hhmm(cfg.get("market_open_hhmm", "09:15"), 9, 15)
    return preopen_t <= now_t < open_t


def _is_market_window(now_dt: datetime, cfg: Optional[Dict[str, Any]] = None) -> bool:
    if not _is_weekday(now_dt):
        return False
    cfg = cfg if isinstance(cfg, dict) else {}
    now_t = now_dt.time()
    open_t = _parse_hhmm(cfg.get("market_open_hhmm", "09:15"), 9, 15)
    close_t = _parse_hhmm(cfg.get("market_close_hhmm", "15:30"), 15, 30)
    return open_t <= now_t <= close_t


def _resolve_mode(requested_mode: str, *, state: Optional[Dict[str, Any]], now_dt: datetime) -> str:
    cfg = state.get("config", {}) if isinstance(state, dict) and isinstance(state.get("config", {}), dict) else {}
    if requested_mode != "auto":
        return requested_mode
    if isinstance(state, dict) and "market_open_now" in state:
        if bool(state.get("market_open_now")):
            return "live"
        return "preopen" if _is_preopen_window(now_dt, cfg=cfg) else "offmarket"
    if _is_market_window(now_dt, cfg=cfg):
        return "live"
    if _is_preopen_window(now_dt, cfg=cfg):
        return "preopen"
    return "offmarket"


def _check_ws_provider(
    *,
    provider: str,
    ws: Dict[str, Any],
    expected_symbols: List[str],
    errors: List[str],
    warnings: List[str],
    require_connection: bool,
) -> None:
    prefix = f"{provider}_ws"
    if not bool(ws.get("enabled", False)):
        errors.append(f"{prefix}_disabled")
        return
    if require_connection and not bool(ws.get("connected", False)):
        errors.append(f"{prefix}_not_connected")
    elif not bool(ws.get("connected", False)):
        warnings.append(f"{prefix}_not_connected")
    decode_errors = _safe_int(ws.get("decode_errors", 0))
    if decode_errors > 0:
        errors.append(f"{prefix}_decode_errors:{decode_errors}")
    reconnect_count = _safe_int(ws.get("reconnect_count", 0))
    if reconnect_count > 3:
        warnings.append(f"{prefix}_reconnect_count_high:{reconnect_count}")

    subscribed = _normalize_symbols(ws.get("symbols_subscribed", []))
    expected_set = set(expected_symbols)
    missing_symbols = sorted(expected_set - set(subscribed))
    if expected_set and missing_symbols:
        msg = f"{prefix}_missing_symbols:{missing_symbols}"
        if require_connection:
            errors.append(msg)
        else:
            warnings.append(msg)

    latest_prices = ws.get("latest_prices", {}) if isinstance(ws.get("latest_prices", {}), dict) else {}
    if expected_set:
        missing_prices = sorted([sym for sym in expected_set if sym not in latest_prices])
        if missing_prices:
            warnings.append(f"{prefix}_missing_latest_prices:{missing_prices}")


def evaluate_snapshot(
    *,
    cfg: Dict[str, Any],
    health: Dict[str, Any],
    state: Optional[Dict[str, Any]],
    requested_mode: str,
    now_dt: Optional[datetime] = None,
) -> Dict[str, Any]:
    now_dt = now_dt or datetime.now().astimezone()
    resolved_mode = _resolve_mode(requested_mode, state=state, now_dt=now_dt)
    errors: List[str] = []
    warnings: List[str] = []
    info: List[str] = []
    deferred: List[str] = []

    effective_cfg = state.get("config", {}) if isinstance(state, dict) and isinstance(state.get("config", {}), dict) else cfg
    learning = state.get("learning", {}) if isinstance(state, dict) and isinstance(state.get("learning", {}), dict) else {}
    panel_meta = state.get("panel_meta", {}) if isinstance(state, dict) and isinstance(state.get("panel_meta", {}), dict) else {}
    panel_market = panel_meta.get("market", {}) if isinstance(panel_meta.get("market", {}), dict) else {}
    panel_sync = panel_meta.get("sync", {}) if isinstance(panel_meta.get("sync", {}), dict) else {}
    panel_shadow = panel_meta.get("shadow", {}) if isinstance(panel_meta.get("shadow", {}), dict) else {}

    provider_priority = _provider_priority(effective_cfg)
    expected_symbols = _expected_symbols(effective_cfg)
    primary_ws_provider = _primary_required_ws_provider(effective_cfg)
    info.append(f"effective_provider_priority={provider_priority or ['<missing>']}")
    info.append(f"expected_symbol_count={len(expected_symbols)}")
    if primary_ws_provider:
        info.append(f"primary_ws_provider={primary_ws_provider}")

    issue_auto_backfill_enabled = bool(effective_cfg.get("issue_auto_backfill_enabled", False))
    issue_auto_backfill_market_open_only = bool(effective_cfg.get("issue_auto_backfill_market_open_only", True))
    if issue_auto_backfill_enabled:
        if issue_auto_backfill_market_open_only:
            if resolved_mode == "preopen":
                info.append("issue_auto_backfill_preopen_safe_profile_enabled")
            elif resolved_mode == "live":
                info.append("issue_auto_backfill_live_phase_gated_profile_enabled")
            else:
                info.append("issue_auto_backfill_phase_gated_profile_enabled")
        else:
            errors.append("issue_auto_backfill_enabled_without_market_phase_gate")
    if bool(effective_cfg.get("auto_intraday_sync_enabled", False)):
        warnings.append("auto_intraday_sync_enabled_true_manual_safe_lane_is_false")
    if provider_priority and provider_priority != SAFE_PROVIDER_PRIORITY:
        warnings.append(
            "provider_priority_differs_from_safe_lane:"
            + ",".join(provider_priority)
        )

    checked_at = str(health.get("checked_at") or "").strip()
    if checked_at:
        age_sec = _ts_age_sec(checked_at, now_dt=now_dt)
        if age_sec is None:
            warnings.append("health_checked_at_parse_failed")
        else:
            info.append(f"health_age_sec={round(age_sec, 1)}")
            if age_sec > 180:
                if resolved_mode in {"preopen", "live"}:
                    errors.append(f"health_stale:{int(age_sec)}s")
                else:
                    warnings.append(f"health_stale:{int(age_sec)}s")
    else:
        errors.append("health_checked_at_missing")

    require_dhan = (
        not _provider_disabled(effective_cfg, "dhan")
        and (("dhan" in provider_priority) or _provider_ws_enabled(effective_cfg, "dhan"))
    )
    require_upstox = (
        not _provider_disabled(effective_cfg, "upstox")
        and (("upstox" in provider_priority) or _provider_ws_enabled(effective_cfg, "upstox"))
    )
    require_ws_connection = resolved_mode in {"preopen", "live"}
    if require_dhan:
        dhan_ws = health.get("dhan_ws", {}) if isinstance(health.get("dhan_ws", {}), dict) else {}
        _check_ws_provider(
            provider="dhan",
            ws=dhan_ws,
            expected_symbols=_expected_ws_symbols(effective_cfg, "dhan"),
            errors=errors,
            warnings=warnings,
            require_connection=require_ws_connection and primary_ws_provider == "dhan",
        )
    if require_upstox:
        upstox_ws = health.get("upstox_ws", {}) if isinstance(health.get("upstox_ws", {}), dict) else {}
        _check_ws_provider(
            provider="upstox",
            ws=upstox_ws,
            expected_symbols=_expected_ws_symbols(effective_cfg, "upstox"),
            errors=errors,
            warnings=warnings,
            require_connection=require_ws_connection and primary_ws_provider == "upstox",
        )

    if resolved_mode in {"preopen", "live"}:
        dns_hosts: List[str] = []
        if require_upstox:
            dns_hosts.extend(["api.upstox.com", "wsfeeder-api.upstox.com"])
        if require_dhan:
            dhan_cfg = effective_cfg.get("dhan", {}) if isinstance(effective_cfg.get("dhan", {}), dict) else {}
            host = urlparse(str(dhan_cfg.get("api_base_url", "https://api.dhan.co/v2"))).hostname or "api.dhan.co"
            dns_hosts.append(host)
        for host in dns_hosts:
            try:
                socket.getaddrinfo(host, 443)
            except Exception as exc:
                errors.append(f"dns_resolve_failed:{host}:{type(exc).__name__}:{exc}")

    if state is None:
        if resolved_mode in {"preopen", "live"}:
            errors.append("api_state_unreachable")
        else:
            warnings.append("api_state_unreachable")
    else:
        info.append(f"market_open_now={bool(state.get('market_open_now'))}")
        if not panel_meta:
            errors.append("panel_meta_missing")
        if resolved_mode == "live" and not bool(state.get("market_open_now")):
            errors.append("market_closed_but_live_mode_requested")
        if resolved_mode == "offmarket" and bool(state.get("market_open_now")):
            errors.append("market_open_but_offmarket_mode_requested")
        if resolved_mode == "preopen" and bool(state.get("market_open_now")):
            warnings.append("market_open_now_true_switch_to_live_mode")

    if resolved_mode == "offmarket":
        if state is not None:
            if not bool(learning.get("off_market_state_frozen", False)):
                errors.append("off_market_state_frozen_expected_true")
            if str(panel_sync.get("heartbeat_relevance") or "").strip().lower() not in {"", "secondary", "waiting_market"}:
                warnings.append(
                    "sync_heartbeat_relevance_unexpected_offmarket:"
                    + str(panel_sync.get("heartbeat_relevance"))
                )
        deferred.extend(
            [
                "live_quote_capture_freshness",
                "live_contract_fallback_share",
                "prediction_signal_churn",
                "api_latency_under_load",
            ]
        )

    if resolved_mode == "preopen":
        if state is not None and panel_meta:
            if not bool(panel_sync.get("quote_capture_live", False)):
                warnings.append("quote_capture_live_false_preopen")
            rows_total = _safe_int(panel_market.get("rows_total", 0))
            if rows_total <= 0:
                warnings.append("market_rows_empty_preopen")
        deferred.extend(["live_signal_churn_after_open", "live_contract_fallback_share_after_open"])

    if resolved_mode == "live" and state is not None:
        rows_total = _safe_int(panel_market.get("rows_total", 0))
        expected_count = len(expected_symbols)
        if rows_total <= 0:
            errors.append("panel_market_rows_empty")
        if expected_count > 0 and rows_total < expected_count:
            warnings.append(f"panel_market_rows_below_expected:{rows_total}/{expected_count}")
        if not bool(panel_sync.get("quote_capture_live", False)):
            errors.append("quote_capture_live_false")

        live_underlying_fresh_rows = _safe_int(panel_market.get("live_underlying_fresh_rows", 0))
        live_contract_fresh_rows = _safe_int(panel_market.get("live_contract_fresh_rows", 0))
        signal_rows = _safe_int(panel_market.get("signal_rows", 0))
        fallback_contract_rows = _safe_int(panel_market.get("fallback_contract_rows", 0))
        blank_contract_rows = _safe_int(panel_market.get("blank_contract_rows", 0))
        quote_max_age_sec = _safe_float(panel_market.get("quote_max_age_sec"))
        signal_max_age_sec = _safe_float(panel_market.get("signal_max_age_sec"))
        shadow_sample_age_sec = _safe_float(panel_shadow.get("sample_age_sec"))

        if live_underlying_fresh_rows <= 0:
            errors.append("live_underlying_fresh_rows_zero")
        elif rows_total > 0 and live_underlying_fresh_rows < rows_total:
            warnings.append(f"live_underlying_fresh_rows_partial:{live_underlying_fresh_rows}/{rows_total}")

        if live_contract_fresh_rows <= 0:
            warnings.append("live_contract_fresh_rows_zero")
        if signal_rows <= 0:
            errors.append("signal_rows_zero")
        if rows_total > 0 and fallback_contract_rows >= rows_total:
            errors.append(f"all_contract_rows_fallback:{fallback_contract_rows}/{rows_total}")
        elif fallback_contract_rows > 0:
            warnings.append(f"fallback_contract_rows_present:{fallback_contract_rows}/{rows_total}")
        if rows_total > 0 and blank_contract_rows >= rows_total:
            errors.append(f"all_contract_rows_blank:{blank_contract_rows}/{rows_total}")
        elif blank_contract_rows > 0:
            warnings.append(f"blank_contract_rows_present:{blank_contract_rows}/{rows_total}")

        if quote_max_age_sec is not None:
            info.append(f"quote_max_age_sec={round(quote_max_age_sec, 3)}")
            if quote_max_age_sec > 45.0:
                warnings.append(f"quote_max_age_high:{round(quote_max_age_sec, 1)}")
        if signal_max_age_sec is not None:
            info.append(f"signal_max_age_sec={round(signal_max_age_sec, 3)}")
            if signal_max_age_sec > 1800.0:
                errors.append(f"signal_max_age_too_high:{round(signal_max_age_sec, 1)}")
            elif signal_max_age_sec > 900.0:
                warnings.append(f"signal_max_age_high:{round(signal_max_age_sec, 1)}")
        if shadow_sample_age_sec is not None:
            info.append(f"shadow_sample_age_sec={round(shadow_sample_age_sec, 3)}")
            if shadow_sample_age_sec > 300.0:
                warnings.append(f"shadow_sample_age_high:{round(shadow_sample_age_sec, 1)}")

    return {
        "requested_mode": requested_mode,
        "resolved_mode": resolved_mode,
        "errors": errors,
        "warnings": warnings,
        "info": info,
        "deferred": deferred,
    }


def evaluate(
    *,
    api_base: str,
    requested_mode: str,
    latency_samples: int,
    live_confirm_samples: int = LIVE_FRESHNESS_CONFIRM_SAMPLES,
    live_confirm_sleep_sec: float = LIVE_FRESHNESS_CONFIRM_SLEEP_SEC,
    now_dt: Optional[datetime] = None,
) -> Dict[str, Any]:
    cfg = _load_json(CFG_PATH) if CFG_PATH.exists() else {}
    health = _load_json(HEALTH_PATH) if HEALTH_PATH.exists() else {}
    errors: List[str] = []
    warnings: List[str] = []
    info: List[str] = []
    deferred: List[str] = []

    if not CFG_PATH.exists():
        errors.append(f"missing_config:{CFG_PATH}")
    if not HEALTH_PATH.exists():
        errors.append(f"missing_health:{HEALTH_PATH}")

    state: Optional[Dict[str, Any]] = None
    latency: Dict[str, float] = {}
    if not errors:
        state_fetch_error: Optional[Exception] = None
        state_fetch_attempts = 0
        max_attempts = max(1, int(API_STATE_FETCH_RETRIES))
        retry_sleep_sec = max(0.0, float(API_STATE_FETCH_RETRY_SLEEP_SEC))
        for attempt_idx in range(max_attempts):
            state_fetch_attempts = attempt_idx + 1
            try:
                state = _fetch_state(api_base)
                break
            except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                state_fetch_error = exc
                if state_fetch_attempts < max_attempts and retry_sleep_sec > 0:
                    time.sleep(retry_sleep_sec)
        if state is not None and state_fetch_attempts > 1:
            warnings.append(f"api_state_recovered_after_retry:{state_fetch_attempts}")
        elif state is None and state_fetch_error is not None:
            info.append(
                "api_state_fetch_attempts="
                f"{state_fetch_attempts}:{type(state_fetch_error).__name__}"
            )
        try:
            if state is not None and latency_samples > 0:
                latency = _probe_latency(api_base, latency_samples)
        except (URLError, TimeoutError, OSError, json.JSONDecodeError):
            warnings.append("api_latency_probe_failed")
        except Exception as exc:
            warnings.append(f"api_state_check_error:{type(exc).__name__}:{exc}")

    snapshot = evaluate_snapshot(
        cfg=cfg,
        health=health,
        state=state,
        requested_mode=requested_mode,
        now_dt=now_dt,
    )
    errors.extend(snapshot["errors"])
    warnings.extend(snapshot["warnings"])
    info.extend(snapshot["info"])
    deferred.extend(snapshot["deferred"])
    if latency:
        info.append(
            "api_latency_ms="
            + ",".join(f"{key}:{value}" for key, value in latency.items())
        )

    initial_probe = _panel_market_probe(state)
    if _is_recoverable_live_freshness_issue(snapshot, initial_probe):
        probe_summaries = [_format_probe_summary(initial_probe)]
        recovered_probe: Optional[Dict[str, Any]] = None
        for _ in range(max(0, int(live_confirm_samples)) - 1):
            if live_confirm_sleep_sec > 0:
                time.sleep(float(live_confirm_sleep_sec))
            try:
                confirm_state = _fetch_state(api_base)
            except (URLError, TimeoutError, OSError, json.JSONDecodeError):
                probe_summaries.append("reprobe=api_state_unreachable")
                continue
            confirm_snapshot = evaluate_snapshot(
                cfg=cfg,
                health=health,
                state=confirm_state,
                requested_mode=requested_mode,
                now_dt=datetime.now().astimezone(),
            )
            confirm_probe = _panel_market_probe(confirm_state)
            probe_summaries.append(_format_probe_summary(confirm_probe))
            if _probe_is_live_fresh(confirm_probe):
                recovered_probe = confirm_probe
                break

        info.append("live_freshness_probe_series=" + " | ".join(probe_summaries))
        if recovered_probe is not None:
            errors = [item for item in errors if item != "live_underlying_fresh_rows_zero"]
            warnings = [
                item
                for item in warnings
                if item != "live_contract_fresh_rows_zero"
                and not str(item).startswith("quote_max_age_high:")
            ]
            warnings.append(
                "live_freshness_recovered_after_reprobe:"
                + _format_probe_summary(recovered_probe)
            )

    status = "FAIL" if errors else "PASS"
    if not errors and warnings:
        status = "PASS_WITH_WARNINGS"
    return {
        "status": status,
        "requested_mode": snapshot["requested_mode"],
        "resolved_mode": snapshot["resolved_mode"],
        "errors": errors,
        "warnings": warnings,
        "info": info,
        "deferred": deferred,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unified runtime readiness check for off-market, preopen, and live-market validation."
    )
    parser.add_argument(
        "--api-base",
        default=DEFAULT_API_BASE,
        help="Live gateway API base URL",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "offmarket", "preopen", "live"],
        default="auto",
        help="Validation mode. 'auto' resolves from market state/time.",
    )
    parser.add_argument(
        "--latency-samples",
        type=int,
        default=3,
        help="If API is reachable, probe /api/state?compact=1 this many times for local latency stats.",
    )
    parser.add_argument(
        "--live-confirm-samples",
        type=int,
        default=LIVE_FRESHNESS_CONFIRM_SAMPLES,
        help="When live freshness looks transiently stale, re-probe /api/state this many total times before keeping a hard fail.",
    )
    parser.add_argument(
        "--live-confirm-sleep-sec",
        type=float,
        default=LIVE_FRESHNESS_CONFIRM_SLEEP_SEC,
        help="Sleep between transient live freshness confirmation probes.",
    )
    args = parser.parse_args()

    result = evaluate(
        api_base=str(args.api_base),
        requested_mode=str(args.mode),
        latency_samples=max(0, int(args.latency_samples)),
        live_confirm_samples=max(1, int(args.live_confirm_samples)),
        live_confirm_sleep_sec=max(0.0, float(args.live_confirm_sleep_sec)),
    )
    print("RUNTIME_READINESS")
    print(f"requested_mode: {result['requested_mode']}")
    print(f"resolved_mode: {result['resolved_mode']}")
    print(f"status: {result['status']}")
    for line in result["info"]:
        print(f"info: {line}")
    for line in result["warnings"]:
        print(f"warn: {line}")
    for line in result["deferred"]:
        print(f"deferred: {line}")
    for line in result["errors"]:
        print(f"error: {line}")
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
