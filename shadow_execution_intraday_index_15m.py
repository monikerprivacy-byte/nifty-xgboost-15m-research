#!/usr/bin/env python3
"""
Shadow execution harness for INTRADAY_INDEX_15M.

What it does:
- Builds a Micro-Alpha challenger artifact pack in a shadow folder.
- Keeps baseline artifacts untouched.
- Runs baseline vs challenger in paper/shadow mode and logs prediction deltas.
- Tracks up to N live sessions (default: 2) in Asia/Kolkata market hours.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import threading
import time
from datetime import datetime, time as dt_time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import joblib
import xgboost as xgb

import micro_alpha_integration_intraday_index as micro
import sandbox_ultra_hybrid_signal_capture_tuner as capture_tuner
from predictor import PredictionEngine
from settings import NSE_HOLIDAYS
from train_ultra_hybrid_best_mix import eval_head_models
from utils.shadow_runtime import build_shadow_heartbeat_payload, write_shadow_heartbeat


ROOT = Path(__file__).resolve().parent
BASE_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid" / "ultra_hybrid_manifest.json"
SHADOW_ROOT = ROOT / "models" / "ultra_hybrid_shadow"
SHADOW_SEG_DIR = SHADOW_ROOT / "intraday_index_15m_micro_alpha"
SHADOW_MANIFEST_PATH = SHADOW_ROOT / "ultra_hybrid_manifest_shadow.json"
SHADOW_META_PATH = SHADOW_SEG_DIR / "meta.json"
SHADOW_STOCKS_SEG_DIR = SHADOW_ROOT / "intraday_stocks_15m_signal_capture"
SHADOW_STOCKS_META_PATH = SHADOW_STOCKS_SEG_DIR / "meta.json"
LOGS_DIR = ROOT / "logs"
SHADOW_PRED_LOG = LOGS_DIR / "shadow_intraday_index_15m_predictions.jsonl"
SHADOW_STATE_PATH = LOGS_DIR / "shadow_intraday_index_15m_state.json"
SHADOW_HEARTBEAT_PATH = LOGS_DIR / "shadow_intraday_index_15m_heartbeat.json"
SHADOW_SUMMARY_LATEST = LOGS_DIR / "shadow_intraday_index_15m_summary_latest.json"
SHADOW_BUILD_REPORT_LATEST = LOGS_DIR / "shadow_intraday_index_15m_build_latest.json"
SHADOW_TRADES_LOG = LOGS_DIR / "shadow_intraday_index_15m_trades.jsonl"
SHADOW_TRADES_SUMMARY_LATEST = LOGS_DIR / "shadow_intraday_index_15m_trades_summary_latest.json"
SHADOW_RUNTIME_V21_CONFIG = ROOT / "data" / "shadow_runtime_v21.json"
LIVE_ADAPTIVE_MODEL_PATH = ROOT / "data" / "live_adaptive_model.json"
SHADOW_FROZEN_SLOT_CYCLES = max(2, int(os.getenv("SHADOW_FROZEN_SLOT_CYCLES", "3") or 3))
SHADOW_FROZEN_SLOT_MIN_INPUT_AGE_SEC = max(
    30.0,
    float(os.getenv("SHADOW_FROZEN_SLOT_MIN_INPUT_AGE_SEC", "120") or 120.0),
)
IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN = dt_time(hour=9, minute=15)
MARKET_CLOSE = dt_time(hour=15, minute=30)
SHADOW_INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "SENSEX", "FINNIFTY", "MIDCPNIFTY"}
SHADOW_NSE_HOLIDAYS = {str(d).strip() for d in (NSE_HOLIDAYS or []) if str(d).strip()}


def now_ist() -> datetime:
    return datetime.now(tz=IST)


def now_iso() -> str:
    return now_ist().isoformat()


def json_safe(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    return str(obj)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, default=json_safe), encoding="utf-8")
    tmp_path.replace(path)


def _read_json(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if not path.exists():
        return copy.deepcopy(default)
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass
    return copy.deepcopy(default)


def _parse_iso_dt(value: Any) -> Optional[datetime]:
    txt = str(value or "").strip()
    if not txt:
        return None
    try:
        return datetime.fromisoformat(txt)
    except Exception:
        return None


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=json_safe) + "\n")


def _refresh_empty_shadow_latest_artifacts_if_needed() -> None:
    pred_has_rows = bool(SHADOW_PRED_LOG.exists() and SHADOW_PRED_LOG.stat().st_size > 0)
    if (not pred_has_rows) or (not SHADOW_SUMMARY_LATEST.exists()):
        _write_json(SHADOW_SUMMARY_LATEST, _summarize_from_log(session_dates=[]))
    if (not pred_has_rows) or (not SHADOW_TRADES_SUMMARY_LATEST.exists()):
        _write_json(SHADOW_TRADES_SUMMARY_LATEST, _summarize_trades_from_log(session_dates=[]))


def _ensure_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.touch()


def _start_runtime_heartbeat_loop(
    *,
    heartbeat_path: Path,
    runtime_state: Dict[str, Any],
    runtime_lock: threading.Lock,
    stop_event: threading.Event,
    refresh_sec: float,
) -> threading.Thread:
    refresh = max(5.0, float(refresh_sec or 0.0))

    def _loop() -> None:
        while not stop_event.wait(refresh):
            with runtime_lock:
                payload = build_shadow_heartbeat_payload(
                    daemon_pid=runtime_state.get("daemon_pid"),
                    daemon_started_at=str(runtime_state.get("daemon_started_at", "") or ""),
                    status=str(runtime_state.get("status", "") or ""),
                    status_reason=str(runtime_state.get("status_reason", "") or ""),
                    market_session_active=bool(runtime_state.get("market_session_active", False)),
                    last_cycle_at=str(runtime_state.get("last_cycle_at", "") or ""),
                    last_input_ts=str(runtime_state.get("last_input_ts", "") or ""),
                    last_prediction_ts=str(runtime_state.get("last_prediction_ts", "") or ""),
                    last_write_ts=now_iso(),
                    frozen_slot_count=int(runtime_state.get("frozen_slot_count", 0) or 0),
                    auto_reset_pending_count=int(runtime_state.get("auto_reset_pending_count", 0) or 0),
                    watchdog=runtime_state.get("watchdog") if isinstance(runtime_state.get("watchdog"), dict) else None,
                )
            write_shadow_heartbeat(heartbeat_path, payload)

    thread = threading.Thread(target=_loop, name="shadow-runtime-heartbeat", daemon=True)
    thread.start()
    return thread


def _normalize_watchdog_state(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raw = {}
    slots_raw = raw.get("slots") if isinstance(raw.get("slots"), dict) else {}
    slots: Dict[str, Dict[str, Any]] = {}
    for key, value in slots_raw.items():
        if not isinstance(value, dict):
            continue
        slot = dict(value)
        slot["same_signature_count"] = int(_to_float(slot.get("same_signature_count"), 0))
        slot["last_input_age_sec"] = _finite_or_none(slot.get("last_input_age_sec"))
        slot["status"] = str(slot.get("status", "LIVE") or "LIVE").strip().upper() or "LIVE"
        slot["status_reason"] = str(slot.get("status_reason", "") or "").strip()
        slot["last_signature"] = str(slot.get("last_signature", "") or "")
        slot["last_input_signature"] = str(slot.get("last_input_signature", "") or "")
        slot["last_change_at"] = str(slot.get("last_change_at", "") or "")
        slot["last_seen_at"] = str(slot.get("last_seen_at", "") or "")
        slot["last_input_ts"] = str(slot.get("last_input_ts", "") or "")
        slots[str(key)] = slot
    return {
        "freeze_cycles": max(2, int(_to_float(raw.get("freeze_cycles"), SHADOW_FROZEN_SLOT_CYCLES))),
        "slots": slots,
    }


def _shadow_watchdog_signature(row: Dict[str, Any]) -> str:
    chal = row.get("challenger") if isinstance(row.get("challenger"), dict) else {}
    payload = {
        "symbol": str(row.get("symbol", "") or "").strip().upper(),
        "option_type": str(row.get("option_type", "") or "").strip().upper(),
        "current_price": _finite_or_none(chal.get("current_price")),
        "confidence_pct": _finite_or_none(chal.get("confidence_pct")),
        "target_gain_pct": _finite_or_none(chal.get("target_gain_pct")),
        "stoploss_pct": _finite_or_none(chal.get("stoploss_pct")),
        "is_trade_allowed": bool(chal.get("is_trade_allowed", False)),
        "strike": _finite_or_none(chal.get("strike")),
        "selected_expiry": str(chal.get("selected_expiry", "") or ""),
        "data_source_used": str(chal.get("data_source_used", "") or ""),
        "segment_key": str(chal.get("segment_key", "") or ""),
        "run_type": str(chal.get("run_type", "") or ""),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _shadow_watchdog_input_signature(row: Dict[str, Any]) -> str:
    chal = row.get("challenger") if isinstance(row.get("challenger"), dict) else {}
    payload = {
        "contract_updated_at": str(chal.get("contract_updated_at", "") or ""),
        "underlying_updated_at": str(chal.get("underlying_updated_at", "") or ""),
        "ce_live_quote_age_sec": _finite_or_none(chal.get("ce_live_quote_age_sec")),
        "pe_live_quote_age_sec": _finite_or_none(chal.get("pe_live_quote_age_sec")),
        "contract_quote_source_used": str(chal.get("contract_quote_source_used", "") or ""),
        "contract_quote_match_type": str(chal.get("contract_quote_match_type", "") or ""),
    }
    if not any(value not in ("", None) for value in payload.values()):
        return ""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _shadow_watchdog_input_age_sec(row: Dict[str, Any]) -> Optional[float]:
    chal = row.get("challenger") if isinstance(row.get("challenger"), dict) else {}
    sample_dt = _parse_iso_dt(row.get("ts"))
    ages: List[float] = []
    if sample_dt is not None:
        for key in ("contract_updated_at", "underlying_updated_at"):
            source_dt = _parse_iso_dt(chal.get(key))
            if source_dt is None:
                continue
            if source_dt.tzinfo is None and sample_dt.tzinfo is not None:
                source_dt = source_dt.replace(tzinfo=sample_dt.tzinfo)
            try:
                age_sec = max(0.0, float((sample_dt - source_dt).total_seconds()))
            except Exception:
                continue
            ages.append(age_sec)
    for key in ("ce_live_quote_age_sec", "pe_live_quote_age_sec"):
        age_sec = _finite_or_none(chal.get(key))
        if age_sec is None or age_sec < 0.0:
            continue
        ages.append(float(age_sec))
    if not ages:
        return None
    return float(max(ages))


def _shadow_watchdog_slot_key(row: Dict[str, Any]) -> str:
    symbol = str(row.get("symbol", "") or "").strip().upper()
    side = str(row.get("option_type", "") or "").strip().upper()
    return f"{symbol}|{side}" if symbol and side else ""


def _update_shadow_watchdog_state(
    watchdog_state: Dict[str, Any],
    row: Dict[str, Any],
    *,
    freeze_cycles: int,
) -> Dict[str, Any]:
    slots = watchdog_state.setdefault("slots", {})
    slot_key = _shadow_watchdog_slot_key(row)
    if not slot_key:
        return {}
    ts_iso = str(row.get("ts", "") or now_iso())
    signature = _shadow_watchdog_signature(row)
    input_signature = _shadow_watchdog_input_signature(row)
    slot = dict(slots.get(slot_key) or {})
    prev_signature = str(slot.get("last_signature", "") or "")
    prev_input_signature = str(slot.get("last_input_signature", "") or "")
    prev_status = str(slot.get("status", "LIVE") or "LIVE").strip().upper() or "LIVE"
    input_age_sec = _shadow_watchdog_input_age_sec(row)
    signature_static = bool(signature and signature == prev_signature)
    input_static = bool(input_signature and input_signature == prev_input_signature)
    input_missing = not input_signature and not prev_input_signature
    if signature_static and (input_static or input_missing):
        same_count = int(_to_float(slot.get("same_signature_count"), 0)) + 1
    else:
        same_count = 1 if signature else 0
    status = "LIVE"
    status_reason = ""
    last_change_at = str(slot.get("last_change_at", "") or "")
    if signature != prev_signature or (signature_static and input_signature and input_signature != prev_input_signature):
        last_change_at = ts_iso
        if prev_status == "STALE_FROZEN":
            status = "AUTO_RESET_PENDING"
            status_reason = "fresh_signature_after_frozen"
    elif (
        signature
        and same_count >= max(2, int(freeze_cycles))
        and (input_age_sec is None or input_age_sec >= SHADOW_FROZEN_SLOT_MIN_INPUT_AGE_SEC)
    ):
        status = "STALE_FROZEN"
        status_reason = f"same_signature_{same_count}"
    slot.update(
        {
            "slot_key": slot_key,
            "symbol": str(row.get("symbol", "") or "").strip().upper(),
            "option_type": str(row.get("option_type", "") or "").strip().upper(),
            "last_signature": signature,
            "last_input_signature": input_signature,
            "same_signature_count": int(same_count),
            "last_input_age_sec": _finite_or_none(input_age_sec),
            "status": status,
            "status_reason": status_reason,
            "last_seen_at": ts_iso,
            "last_input_ts": ts_iso,
            "last_change_at": last_change_at or ts_iso,
        }
    )
    slots[slot_key] = slot
    return slot


def _shadow_watchdog_summary(watchdog_state: Dict[str, Any]) -> Dict[str, Any]:
    slots = watchdog_state.get("slots") if isinstance(watchdog_state.get("slots"), dict) else {}
    frozen = 0
    reset_pending = 0
    cleaned: Dict[str, Any] = {}
    for key, value in slots.items():
        if not isinstance(value, dict):
            continue
        status = str(value.get("status", "") or "").strip().upper()
        if status == "STALE_FROZEN":
            frozen += 1
        elif status == "AUTO_RESET_PENDING":
            reset_pending += 1
        cleaned[str(key)] = dict(value)
    return {
        "freeze_cycles": int(watchdog_state.get("freeze_cycles", SHADOW_FROZEN_SLOT_CYCLES) or SHADOW_FROZEN_SLOT_CYCLES),
        "frozen_slot_count": int(frozen),
        "auto_reset_pending_count": int(reset_pending),
        "slots": cleaned,
    }


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        out = float(v)
    except Exception:
        return float(default)
    return out


def _normalize_symbols(raw: str) -> List[str]:
    parts = [str(x).strip().upper() for x in str(raw or "").split(",")]
    cleaned: List[str] = []
    for p in parts:
        if not p:
            continue
        if p not in cleaned:
            cleaned.append(p)
    return cleaned


def _clean_segment_label(raw: Any) -> str:
    txt = str(raw or "").strip().upper()
    if txt in {"", "NA", "NONE", "NULL", "UNKNOWN"}:
        return ""
    return txt


def _clean_run_type_label(raw: Any) -> str:
    txt = str(raw or "").strip().lower()
    if txt in {"", "na", "none", "null", "unknown"}:
        return ""
    return txt


def _default_shadow_segment(symbol: Any, data_source_used: Any = "") -> str:
    sym = str(symbol or "").strip().upper()
    src = str(data_source_used or "").strip().upper()
    if src.startswith("EOD"):
        return "EOD_INDEX" if sym in SHADOW_INDEX_SYMBOLS else "EOD_STOCKS"
    return "INTRADAY_INDEX_15M" if sym in SHADOW_INDEX_SYMBOLS else "INTRADAY_STOCKS_15M"


def _resolve_prediction_segment_key(pred: Dict[str, Any], symbol: Any) -> str:
    ctx = pred.get("model_context") if isinstance(pred.get("model_context"), dict) else {}
    for candidate in (
        pred.get("segment_key"),
        pred.get("model_context_segment"),
        ctx.get("segment"),
        pred.get("segment"),
    ):
        seg = _clean_segment_label(candidate)
        if seg:
            return seg
    return _default_shadow_segment(symbol=symbol, data_source_used=pred.get("data_source_used"))


def _resolve_prediction_run_type(pred: Dict[str, Any], segment_key: str) -> str:
    ctx = pred.get("model_context") if isinstance(pred.get("model_context"), dict) else {}
    for candidate in (
        pred.get("run_type"),
        pred.get("model_context_run_type"),
        ctx.get("run_type"),
    ):
        run_type = _clean_run_type_label(candidate)
        if run_type:
            return run_type
    return "eod_router" if str(segment_key or "").startswith("EOD_") else "shadow_intraday"


def _resolve_shadow_row_labels(row: Dict[str, Any], symbol: Any) -> Tuple[str, str]:
    base = row.get("baseline") if isinstance(row.get("baseline"), dict) else {}
    chal = row.get("challenger") if isinstance(row.get("challenger"), dict) else {}
    for signal in (chal, base, row):
        segment = _clean_segment_label(
            signal.get("segment_key")
            or signal.get("segment")
            or signal.get("model_context_segment")
        )
        if segment:
            break
    else:
        segment = _default_shadow_segment(symbol=symbol)
    for signal in (chal, base, row):
        run_type = _clean_run_type_label(
            signal.get("run_type")
            or signal.get("model_context_run_type")
        )
        if run_type:
            break
    else:
        run_type = "eod_router" if segment.startswith("EOD_") else "shadow_intraday"
    return segment, run_type


def _finite_or_none(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except Exception:
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return float(out)


def _shadow_side_meta_from_row(row: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    side = str(row.get("option_type", "") or "").strip().upper()
    if side not in {"CE", "PE"}:
        return "", {}
    chal = row.get("challenger") if isinstance(row.get("challenger"), dict) else {}
    base = row.get("baseline") if isinstance(row.get("baseline"), dict) else {}
    signal = chal if chal else base
    strike = _finite_or_none(signal.get("strike"))
    if strike is None or strike <= 0:
        strike = _finite_or_none(row.get("strike"))
    price = _finite_or_none(signal.get("current_price"))
    conf = _finite_or_none(signal.get("confidence_pct"))
    expiry = str(signal.get("selected_expiry", "") or signal.get("expiry", "") or "").strip()
    return side, {
        "strike": strike if strike is not None and strike > 0 else None,
        "expiry": expiry,
        "current_price": price if price is not None and price > 0 else None,
        "confidence_pct": conf,
        "trade_allowed": bool(signal.get("is_trade_allowed", False)),
        "ts": str(row.get("ts", "") or "").strip(),
    }


def _shadow_slot_capture_side_meta(slot: Dict[str, Any], row: Dict[str, Any], cmp_ts: float) -> None:
    side, meta = _shadow_side_meta_from_row(row)
    if side not in {"CE", "PE"}:
        return
    latest = slot.get("side_latest") if isinstance(slot.get("side_latest"), dict) else {}
    prev = latest.get(side) if isinstance(latest.get(side), dict) else {}
    prev_cmp = _finite_or_none(prev.get("_cmp_ts"))
    if prev_cmp is not None and prev_cmp > float(cmp_ts):
        return
    stamped = dict(meta)
    stamped["_cmp_ts"] = float(cmp_ts)
    latest[side] = stamped
    slot["side_latest"] = latest


def _shadow_slot_emit_side_meta(payload: Dict[str, Any], slot: Dict[str, Any]) -> None:
    latest = slot.get("side_latest") if isinstance(slot.get("side_latest"), dict) else {}
    for side in ("CE", "PE"):
        side_meta = latest.get(side) if isinstance(latest.get(side), dict) else {}
        prefix = side.lower()
        payload[f"{prefix}_shadow_strike"] = side_meta.get("strike")
        payload[f"{prefix}_shadow_expiry"] = str(side_meta.get("expiry", "") or "")
        payload[f"{prefix}_shadow_current_price"] = side_meta.get("current_price")
        payload[f"{prefix}_shadow_confidence_pct"] = side_meta.get("confidence_pct")
        payload[f"{prefix}_shadow_trade_allowed"] = bool(side_meta.get("trade_allowed", False))
        payload[f"{prefix}_shadow_ts"] = str(side_meta.get("ts", "") or "")


def _runtime_v21_default() -> Dict[str, Any]:
    return {
        "version": "v2.1",
        "enabled": False,
        "mode": "weighted_soft_macro_v2_1",
        "universe": [],
        "predictor_overrides": {},
        "target_policy": {
            "enabled": False,
            "mode": "balanced_dynamic_gain_clip_v1",
            "apply_to": "challenger",
            "alpha": 0.8,
            "floor_pct": 2.5,
            "cap_pct": 12.0,
            "stop_mult": 0.9,
            "stop_floor_pct": 0.75,
            "stop_cap_pct": 15.0,
        },
        "paper_trade_policy": {
            "enabled": False,
            "tgt1_book_frac": 0.5,
            "be_buffer_pct": 0.2,
            "tgt2_use_model_gain": False,
            "tgt2_risk_cap_mult": 2.2,
            "trail_gap_mult": 0.5,
        },
        "adaptive_score_threshold": {
            "enabled": False,
            "signal_rate_floor": 0.06,
            "signal_rate_cap": 0.13,
            "warmup_rows": 24,
            "score_step_up": 0.015,
            "score_step_down": 0.01,
            "max_upshift": 0.12,
            "max_downshift": 0.06,
        },
        "hard_signal_cap": {
            "enabled": False,
            "warmup_rows": 40,
            "signal_rate_cap": 0.13,
            "allow_if_blast_probability_gte": 0.92,
            "allow_if_direction_probability_gte": 0.82,
        },
        "live_adaptive_overlay": {
            "enabled": True,
            "apply_to": "challenger",
            "model_path": str(LIVE_ADAPTIVE_MODEL_PATH),
            "allow_override": True,
            "allow_min_conf_pct": 92.0,
            "min_symbol_samples": 12,
            "min_side_balance_ratio": 0.35,
            "stale_decay_per_day": 0.10,
            "stale_decay_cap": 0.35,
        },
    }


def _load_runtime_v21_config(path: Optional[Path], force_enabled: Optional[bool] = None) -> Dict[str, Any]:
    cfg = _runtime_v21_default()
    if path is not None and path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                merged = dict(cfg)
                merged.update(loaded)
                cfg = merged
        except Exception:
            pass
    if force_enabled is not None:
        cfg["enabled"] = bool(force_enabled)
    cfg["enabled"] = bool(cfg.get("enabled", False))
    cfg["universe"] = _normalize_symbols(",".join([str(x) for x in list(cfg.get("universe") or [])]))
    cfg["predictor_overrides"] = dict(cfg.get("predictor_overrides") or {})
    cfg["target_policy"] = dict(cfg.get("target_policy") or {})
    cfg["paper_trade_policy"] = dict(cfg.get("paper_trade_policy") or {})
    cfg["adaptive_score_threshold"] = dict(cfg.get("adaptive_score_threshold") or {})
    cfg["hard_signal_cap"] = dict(cfg.get("hard_signal_cap") or {})
    cfg["live_adaptive_overlay"] = dict(cfg.get("live_adaptive_overlay") or {})
    if not str(cfg["live_adaptive_overlay"].get("model_path", "") or "").strip():
        cfg["live_adaptive_overlay"]["model_path"] = str(LIVE_ADAPTIVE_MODEL_PATH)
    cfg["config_path"] = str(path) if path is not None else ""
    return cfg


def _runtime_symbol_enabled(cfg: Dict[str, Any], symbol: str) -> bool:
    universe = set(_normalize_symbols(",".join([str(x) for x in list(cfg.get("universe") or [])])))
    if not universe:
        return True
    return str(symbol).upper().strip() in universe


def _runtime_signal_slot_key(symbol: str, option_type: str) -> str:
    return f"{str(symbol).upper().strip()}|{str(option_type).upper().strip()}"


def _runtime_score_threshold(
    cfg: Dict[str, Any],
    slot: Dict[str, Any],
    base_score_threshold: float,
) -> float:
    out = float(_clamp(base_score_threshold, 0.05, 0.95))
    a = dict(cfg.get("adaptive_score_threshold") or {})
    if not bool(a.get("enabled", False)):
        return out
    rows = int(slot.get("rows", 0) or 0)
    warmup = max(1, int(a.get("warmup_rows", 24) or 24))
    if rows < warmup:
        return out
    allowed = int(slot.get("allowed", 0) or 0)
    observed_rate = float(allowed / max(1, rows))
    floor = float(a.get("signal_rate_floor", 0.06) or 0.06)
    cap = float(a.get("signal_rate_cap", 0.13) or 0.13)
    step_up = float(a.get("score_step_up", 0.015) or 0.015)
    step_down = float(a.get("score_step_down", 0.01) or 0.01)
    max_up = float(a.get("max_upshift", 0.12) or 0.12)
    max_down = float(a.get("max_downshift", 0.06) or 0.06)
    if observed_rate > cap:
        pressure = (observed_rate - cap) / max(1e-6, cap)
        out = float(out + min(max_up, step_up * max(1.0, pressure * 10.0)))
    elif observed_rate < floor:
        slack = (floor - observed_rate) / max(1e-6, floor)
        out = float(out - min(max_down, step_down * max(1.0, slack * 10.0)))
    return float(_clamp(out, 0.05, 0.95))


def _runtime_post_gate(
    pred: Dict[str, Any],
    cfg: Dict[str, Any],
    slot: Dict[str, Any],
    score_threshold_used: Optional[float],
) -> Dict[str, Any]:
    out = dict(pred or {})
    rows = int(slot.get("rows", 0) or 0)
    allowed = int(slot.get("allowed", 0) or 0)
    observed_rate = float(allowed / max(1, rows)) if rows > 0 else 0.0
    blocked = False
    cap_cfg = dict(cfg.get("hard_signal_cap") or {})
    if bool(cap_cfg.get("enabled", False)):
        warmup = max(1, int(cap_cfg.get("warmup_rows", 40) or 40))
        cap = float(cap_cfg.get("signal_rate_cap", 0.13) or 0.13)
        strong_blast = float(cap_cfg.get("allow_if_blast_probability_gte", 0.92) or 0.92)
        strong_dir = float(cap_cfg.get("allow_if_direction_probability_gte", 0.82) or 0.82)
        if rows >= warmup and observed_rate > cap and bool(out.get("is_trade_allowed", False)):
            blast = float(_to_float(out.get("blast_probability"), 0.0))
            direction = float(_to_float(out.get("direction_probability"), 0.0))
            if blast < strong_blast and direction < strong_dir:
                out["is_trade_allowed"] = False
                reasons = list(out.get("auto_gate_reasons") or [])
                reasons.append("runtime_v21_signal_rate_cap")
                out["auto_gate_reasons"] = reasons
                blocked = True
    out["runtime_v21_enabled"] = bool(cfg.get("enabled", False))
    out["runtime_v21_mode"] = str(cfg.get("mode", "") or "")
    out["runtime_v21_score_threshold"] = float(score_threshold_used) if score_threshold_used is not None else None
    out["runtime_v21_signal_rate"] = float(observed_rate)
    out["runtime_v21_blocked"] = bool(blocked)
    return out


def _runtime_apply_target_policy(pred: Dict[str, Any], cfg: Dict[str, Any], runtime_enabled: bool) -> Dict[str, Any]:
    out = dict(pred or {})
    tcfg = dict(cfg.get("target_policy") or {})
    mode = str(tcfg.get("mode", "") or "").strip()
    out["shadow_target_policy_enabled"] = False
    out["shadow_target_policy_mode"] = mode
    if not runtime_enabled or not bool(tcfg.get("enabled", False)):
        return out

    apply_to = str(tcfg.get("apply_to", "challenger") or "challenger").strip().lower()
    if apply_to not in {"challenger", "all"}:
        return out

    gain_raw = _to_float(out.get("target_gain_%"), 0.0)
    stop_model_raw_signed = _to_float(out.get("model_stoploss_%", out.get("stoploss_%")), 0.0)
    stop_model_raw_abs = abs(stop_model_raw_signed)
    if gain_raw <= 0.0 and stop_model_raw_abs <= 0.0:
        return out

    alpha = _to_float(tcfg.get("alpha"), 0.8)
    floor_pct = _to_float(tcfg.get("floor_pct"), 2.5)
    cap_pct = _to_float(tcfg.get("cap_pct"), 12.0)
    stop_mult = _to_float(tcfg.get("stop_mult"), 0.9)
    stop_floor_pct = _to_float(tcfg.get("stop_floor_pct"), 0.75)
    stop_cap_pct = _to_float(tcfg.get("stop_cap_pct"), 15.0)
    regime_profile: Dict[str, Any] = {}
    if mode == "nifty_dte_moneyness_ladder_v1":
        regime_profile = _nifty_dte_moneyness_target_profile(out)
        if bool(regime_profile.get("enabled", False)):
            regime_target_pct = max(0.1, float(regime_profile.get("entry_target_pct") or floor_pct))
            gain_applied = _clamp(regime_target_pct, regime_target_pct, regime_target_pct)
        else:
            gain_mult = _to_float(tcfg.get("gain_mult"), max(1.0, alpha))
            gain_applied = _clamp(
                max(0.0, gain_raw) * max(1.0, gain_mult),
                max(0.1, floor_pct),
                max(floor_pct, cap_pct),
            )
    elif mode == "max_target_dynamic_gain_clip_v1":
        gain_mult = _to_float(tcfg.get("gain_mult"), max(1.0, alpha))
        gain_applied = _clamp(
            max(0.0, gain_raw) * max(1.0, gain_mult),
            max(0.1, floor_pct),
            max(floor_pct, cap_pct),
        )
    else:
        gain_applied = _clamp(alpha * max(0.0, gain_raw), max(0.1, floor_pct), max(floor_pct, cap_pct))
    stop_applied_abs = _clamp(max(0.0, stop_model_raw_abs) * max(0.1, stop_mult), max(0.1, stop_floor_pct), max(stop_floor_pct, stop_cap_pct))
    rr_applied = float(gain_applied / max(1e-9, stop_applied_abs))

    out["shadow_target_policy_enabled"] = True
    out["shadow_target_policy_mode"] = mode
    out["target_gain_model_raw_%"] = float(gain_raw)
    out["model_stoploss_model_raw_%"] = float(-stop_model_raw_abs if stop_model_raw_signed <= 0 else stop_model_raw_abs)
    out["target_gain_%"] = float(gain_applied)
    out["stoploss_%"] = float(-stop_applied_abs if stop_model_raw_signed <= 0 else stop_applied_abs)
    out["model_stoploss_%"] = float(-stop_applied_abs if stop_model_raw_signed <= 0 else stop_applied_abs)
    out["rr_ratio"] = float(rr_applied)
    if bool(regime_profile.get("enabled", False)):
        out["shadow_target_regime_key"] = str(regime_profile.get("regime_key") or "")
        out["shadow_target_regime_dte_bucket"] = str(regime_profile.get("dte_bucket") or "")
        out["shadow_target_regime_moneyness_label"] = str(regime_profile.get("moneyness_label") or "")
        out["shadow_target_primary_target_pct"] = float(regime_profile.get("primary_target_pct") or gain_applied)
        out["shadow_target_secondary_target_pct"] = float(
            regime_profile.get("secondary_target_pct") or gain_applied
        )
        out["shadow_target_regime_note"] = str(regime_profile.get("note") or "")
    return out


def _extract_signal(pred: Dict[str, Any], symbol: Any) -> Dict[str, Any]:
    segment_key = _resolve_prediction_segment_key(pred=pred, symbol=symbol)
    run_type = _resolve_prediction_run_type(pred=pred, segment_key=segment_key)
    return {
        "direction_probability": _to_float(pred.get("direction_probability"), 0.0),
        "spike_probability": _to_float(pred.get("spike_probability"), 0.0),
        "current_price": _to_float(pred.get("current_price"), 0.0),
        "target_gain_pct": _to_float(pred.get("target_gain_%"), 0.0),
        "stoploss_pct": _to_float(pred.get("stoploss_%"), 0.0),
        "model_stoploss_pct": _to_float(pred.get("model_stoploss_%", pred.get("stoploss_%")), 0.0),
        "rr_ratio": _to_float(pred.get("rr_ratio"), 0.0),
        "is_trade_allowed": bool(pred.get("is_trade_allowed", False)),
        "bucket": int(_to_float(pred.get("moneyness_bucket"), 0)),
        "confidence_pct": _to_float(pred.get("blast_probability"), 0.0),
        "selected_expiry": str(pred.get("selected_expiry", "") or ""),
        "strike": _to_float(pred.get("adjusted_strike", pred.get("strike")), 0.0),
        "contract_updated_at": str(pred.get("contract_updated_at", "") or ""),
        "underlying_updated_at": str(pred.get("underlying_updated_at", "") or ""),
        "contract_quote_source_used": str(pred.get("contract_quote_source_used", "") or ""),
        "contract_quote_match_type": str(pred.get("contract_quote_match_type", "") or ""),
        "ce_live_quote_age_sec": _to_float(pred.get("ce_live_quote_age_sec"), 0.0),
        "pe_live_quote_age_sec": _to_float(pred.get("pe_live_quote_age_sec"), 0.0),
        "auto_gate_reasons": list(pred.get("auto_gate_reasons") or []),
        "data_source_used": str(pred.get("data_source_used", "") or ""),
        "segment_key": str(segment_key or ""),
        "run_type": str(run_type or ""),
        "feature_schema_mode": str(pred.get("feature_schema_mode", "") or ""),
        "runtime_v21_enabled": bool(pred.get("runtime_v21_enabled", False)),
        "runtime_v21_mode": str(pred.get("runtime_v21_mode", "") or ""),
        "runtime_v21_score_threshold": _to_float(pred.get("runtime_v21_score_threshold"), 0.0),
        "runtime_v21_signal_rate": _to_float(pred.get("runtime_v21_signal_rate"), 0.0),
        "runtime_v21_blocked": bool(pred.get("runtime_v21_blocked", False)),
        "shadow_live_adaptive_applied": bool(pred.get("shadow_live_adaptive_applied", False)),
        "shadow_live_adaptive_source": str(pred.get("shadow_live_adaptive_source", "") or ""),
        "shadow_live_adaptive_conf_delta_pct": _to_float(pred.get("shadow_live_adaptive_conf_delta_pct"), 0.0),
        "shadow_live_adaptive_samples": int(_to_float(pred.get("shadow_live_adaptive_samples"), 0)),
        "shadow_live_adaptive_score": _to_float(pred.get("shadow_live_adaptive_score"), 0.0),
        "shadow_live_adaptive_model_at": str(pred.get("shadow_live_adaptive_model_at", "") or ""),
        "shadow_live_adaptive_allow_override": bool(pred.get("shadow_live_adaptive_allow_override", False)),
        "shadow_target_policy_enabled": bool(pred.get("shadow_target_policy_enabled", False)),
        "shadow_target_policy_mode": str(pred.get("shadow_target_policy_mode", "") or ""),
        "target_gain_model_raw_pct": _to_float(pred.get("target_gain_model_raw_%", pred.get("target_gain_%")), 0.0),
        "stoploss_model_raw_pct": _to_float(
            pred.get("model_stoploss_model_raw_%", pred.get("model_stoploss_%", pred.get("stoploss_%"))),
            0.0,
        ),
    }


def _is_live_session(now_dt: datetime) -> bool:
    if now_dt.weekday() >= 5:
        return False
    if str(now_dt.astimezone(IST).date()) in SHADOW_NSE_HOLIDAYS:
        return False
    t = now_dt.time()
    return MARKET_OPEN <= t <= MARKET_CLOSE


def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def _parse_iso_dt(value: Any) -> Optional[datetime]:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except Exception:
        return None


def _normalize_moneyness_label(raw: Any) -> str:
    label = str(raw or "").strip().upper()
    if label in {"OTM", "ATM", "ITM"}:
        return label
    if label.endswith("_OTM"):
        return "OTM"
    if label.endswith("_ATM"):
        return "ATM"
    if label.endswith("_ITM"):
        return "ITM"
    return ""


def _signal_target_reference_dt(signal: Dict[str, Any]) -> Optional[datetime]:
    if not isinstance(signal, dict) or not signal:
        return None
    for key in (
        "signal_updated_at",
        "signal_selected_at",
        "contract_updated_at",
        "underlying_updated_at",
        "tick_updated_at",
        "ts_iso",
        "ts",
    ):
        dt = _parse_iso_dt(signal.get(key))
        if dt is not None:
            return dt
    return None


def _signal_target_dte_days(signal: Dict[str, Any]) -> Optional[int]:
    if not isinstance(signal, dict) or not signal:
        return None
    expiry_raw = signal.get("selected_expiry") or signal.get("expiry") or signal.get("expiry_date")
    expiry_dt = _parse_iso_dt(expiry_raw)
    if expiry_dt is None:
        return None
    ref_dt = _signal_target_reference_dt(signal)
    if ref_dt is None:
        return None
    return int((expiry_dt.date() - ref_dt.date()).days)


def _signal_target_dte_bucket(signal: Dict[str, Any]) -> str:
    dte_days = _signal_target_dte_days(signal)
    if dte_days is None:
        return "UNKNOWN"
    if dte_days <= 0:
        return "0DTE"
    if dte_days == 1:
        return "1DTE"
    if dte_days <= 3:
        return "2-3DTE"
    if dte_days <= 7:
        return "4-7DTE"
    return "8DTE+"


def _derive_moneyness_label(signal: Dict[str, Any]) -> str:
    direct = _normalize_moneyness_label(signal.get("moneyness_label"))
    if direct:
        return direct
    side = str(signal.get("option_type", "") or "").strip().upper()
    if side not in {"CE", "PE"}:
        return ""
    strike = _finite_or_none(signal.get("adjusted_strike"))
    if strike is None:
        strike = _finite_or_none(signal.get("strike"))
    underlying = _finite_or_none(signal.get("underlying_price"))
    if underlying is None:
        underlying = _finite_or_none(signal.get("underlying"))
    signed_steps = _finite_or_none(signal.get("signed_steps_from_atm"))
    if signed_steps is None:
        signed_steps = _finite_or_none(signal.get("moneyness_bucket"))
    if signed_steps is not None and abs(float(signed_steps)) < 1e-9:
        return "ATM"
    if strike is None or underlying is None or underlying <= 0:
        return ""
    if abs(float(strike) - float(underlying)) < 1e-9:
        return "ATM"
    if side == "CE":
        return "OTM" if float(strike) > float(underlying) else "ITM"
    return "OTM" if float(strike) < float(underlying) else "ITM"


def _nifty_dte_moneyness_target_profile(signal: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "enabled": False,
        "regime_key": "",
        "dte_days": None,
        "dte_bucket": "UNKNOWN",
        "moneyness_label": "",
        "entry_target_pct": None,
        "primary_target_pct": None,
        "secondary_target_pct": None,
        "note": "",
    }
    if not isinstance(signal, dict) or not signal:
        return out
    symbol = str(signal.get("symbol", "") or "").strip().upper()
    side = str(signal.get("option_type", "") or "").strip().upper()
    if symbol != "NIFTY" or side not in {"CE", "PE"}:
        return out
    dte_days = _signal_target_dte_days(signal)
    if dte_days is None or dte_days < 0:
        return out
    dte_bucket = _signal_target_dte_bucket(signal)
    moneyness_label = _derive_moneyness_label(signal)
    if moneyness_label not in {"OTM", "ATM", "ITM"}:
        return out

    short_dte = dte_bucket in {"0DTE", "1DTE"}
    mid_otm = dte_bucket == "2-3DTE" and moneyness_label == "OTM"
    if short_dte and moneyness_label == "OTM":
        primary_target_pct = 50.0
        secondary_target_pct = 100.0
        regime_key = "SHORT_DTE_OTM_1P5X_TO_2P0X"
        note = "Short-DTE OTM NIFTY can still justify 1.5x primary and 2.0x runner."
    elif short_dte or mid_otm:
        primary_target_pct = 30.0
        secondary_target_pct = 50.0
        regime_key = "SHORT_DTE_OR_MID_OTM_1P3X_TO_1P5X"
        note = "Use 1.3x primary with 1.5x stretch when NIFTY still has short-DTE or OTM continuation edge."
    else:
        primary_target_pct = 20.0
        secondary_target_pct = 30.0
        regime_key = "BASE_1P2X_TO_1P3X"
        note = "Default NIFTY buyer lane outside short-DTE OTM should harvest 1.2x/1.3x first."

    out.update(
        {
            "enabled": True,
            "regime_key": regime_key,
            "dte_days": int(dte_days),
            "dte_bucket": str(dte_bucket),
            "moneyness_label": str(moneyness_label),
            "entry_target_pct": float(primary_target_pct),
            "primary_target_pct": float(primary_target_pct),
            "secondary_target_pct": float(secondary_target_pct),
            "note": str(note),
        }
    )
    return out


def _load_live_adaptive_model(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(loaded, dict):
        return {}
    if not isinstance(loaded.get("symbol_side"), dict):
        loaded["symbol_side"] = {}
    if not isinstance(loaded.get("side_defaults"), dict):
        loaded["side_defaults"] = {}
    if not isinstance(loaded.get("summary"), dict):
        loaded["summary"] = {}
    return loaded


def _resolve_live_adaptive_adjustment(model: Dict[str, Any], symbol: str, side: str) -> Optional[Dict[str, Any]]:
    if not isinstance(model, dict) or not model:
        return None
    sym = str(symbol or "").strip().upper()
    opt = str(side or "").strip().upper()
    if not sym or opt not in {"CE", "PE"}:
        return None
    sym_map = model.get("symbol_side", {})
    if isinstance(sym_map, dict):
        raw = ((sym_map.get(sym) or {}) if isinstance(sym_map.get(sym), dict) else {}).get(opt)
        if isinstance(raw, dict):
            out = dict(raw)
            out.setdefault("source", "SYMBOL_SIDE")
            out.setdefault("model_generated_at", model.get("generated_at"))
            return out
    side_defaults = model.get("side_defaults", {})
    if isinstance(side_defaults, dict):
        raw = side_defaults.get(opt)
        if isinstance(raw, dict):
            out = dict(raw)
            out.setdefault("source", "SIDE_DEFAULT")
            out.setdefault("model_generated_at", model.get("generated_at"))
            return out
    return None


def _apply_live_adaptive_overlay(
    pred: Dict[str, Any],
    symbol: str,
    side: str,
    model: Dict[str, Any],
    overlay_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    out = dict(pred or {})
    if not isinstance(model, dict) or not model:
        return out
    if not bool(overlay_cfg.get("enabled", False)):
        return out
    adj = _resolve_live_adaptive_adjustment(model=model, symbol=symbol, side=side)
    if not isinstance(adj, dict):
        return out

    base_prob = _clamp(_to_float(out.get("blast_probability"), 0.0), 0.0, 1.0)
    stale_days = 0
    latest_trade_dt = _parse_iso_dt(out.get("latest_trade_date"))
    if latest_trade_dt is not None:
        try:
            stale_days = max(0, int((now_ist().date() - latest_trade_dt.date()).days))
        except Exception:
            stale_days = 0
    stale_decay_per_day = _clamp(_to_float(overlay_cfg.get("stale_decay_per_day"), 0.10), 0.0, 0.5)
    stale_decay_cap = _clamp(_to_float(overlay_cfg.get("stale_decay_cap"), 0.35), 0.0, 0.75)
    if stale_days > 0 and stale_decay_per_day > 0:
        decay = min(float(stale_decay_cap), float(stale_days) * float(stale_decay_per_day))
        base_prob = 0.5 + ((base_prob - 0.5) * (1.0 - decay))
        out["shadow_live_adaptive_stale_days"] = int(stale_days)
        out["shadow_live_adaptive_stale_decay"] = round(float(decay), 4)

    conf_delta_pct = _to_float(adj.get("conf_delta_pct"), _to_float(adj.get("confidence_delta_pct"), 0.0))
    conf_delta_pct = _clamp(float(conf_delta_pct), -100.0, 100.0)

    summary = model.get("summary", {}) if isinstance(model.get("summary"), dict) else {}
    dominant_side = str(summary.get("dominant_side", "") or "").upper().strip()
    balance_ratio = _to_float(summary.get("side_balance_ratio"), 1.0)
    min_balance = _clamp(_to_float(overlay_cfg.get("min_side_balance_ratio"), 0.35), 0.05, 1.0)
    if balance_ratio < min_balance and str(side).upper().strip() == dominant_side and abs(conf_delta_pct) > 0.0:
        damp = _clamp(float(balance_ratio) / max(0.01, float(min_balance)), 0.2, 1.0)
        conf_delta_pct = conf_delta_pct * damp
        out["shadow_live_adaptive_balance_damp"] = round(float(damp), 4)
        out["shadow_live_adaptive_balance_ratio"] = round(float(balance_ratio), 4)

    if conf_delta_pct > 0:
        up_headroom = max(0.0, (1.0 - base_prob) * 100.0)
        conf_delta_pct = min(conf_delta_pct, max(0.75, up_headroom * 0.85))
    elif conf_delta_pct < 0:
        dn_headroom = max(0.0, base_prob * 100.0)
        conf_delta_pct = max(conf_delta_pct, -max(0.75, dn_headroom * 0.85))

    new_prob = _clamp(base_prob + (conf_delta_pct / 100.0), 0.0, 1.0)
    out["blast_probability"] = float(round(new_prob, 6))
    out["shadow_live_adaptive_applied"] = True
    out["shadow_live_adaptive_conf_delta_pct"] = round(float(conf_delta_pct), 3)
    out["shadow_live_adaptive_source"] = str(adj.get("source", "UNKNOWN") or "UNKNOWN")
    out["shadow_live_adaptive_samples"] = int(_to_float(adj.get("samples"), 0))
    out["shadow_live_adaptive_score"] = float(_to_float(adj.get("score"), 0.0))
    out["shadow_live_adaptive_win_rate_pct"] = float(_to_float(adj.get("win_rate_pct"), 0.0))
    out["shadow_live_adaptive_model_at"] = str(adj.get("model_generated_at", "") or "")

    if bool(overlay_cfg.get("allow_override", True)) and not bool(out.get("is_trade_allowed", False)):
        allow_min_conf = _clamp(_to_float(overlay_cfg.get("allow_min_conf_pct"), 92.0), 0.0, 100.0)
        min_symbol_samples = max(1, int(_to_float(overlay_cfg.get("min_symbol_samples"), 12)))
        has_samples = int(out.get("shadow_live_adaptive_samples", 0) or 0) >= min_symbol_samples
        positive_edge = float(out.get("shadow_live_adaptive_score", 0.0) or 0.0) > 0.05
        if has_samples and positive_edge and (new_prob * 100.0) >= allow_min_conf:
            out["is_trade_allowed"] = True
            out["shadow_live_adaptive_allow_override"] = True
            reasons = list(out.get("auto_gate_reasons") or [])
            reasons.append("shadow_live_adaptive_override")
            out["auto_gate_reasons"] = reasons
    return out


def _trade_key(model_name: str, symbol: str, option_type: str) -> str:
    return f"{str(model_name).upper()}|{str(symbol).upper()}|{str(option_type).upper()}"


def _normalize_paper_positions(raw: Any) -> Dict[str, Dict[str, Any]]:
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in raw.items():
        if not isinstance(v, dict):
            continue
        if str(v.get("status", "")).upper() == "OPEN":
            out[str(k)] = dict(v)
    return out


def _entry_from_signal(
    *,
    ts_iso: str,
    session_date: str,
    model_name: str,
    symbol: str,
    option_type: str,
    signal: Dict[str, Any],
    tgt1_book_frac: float,
    be_buffer_pct: float,
    tgt2_use_model_gain: bool,
    tgt2_risk_cap_mult: float,
    trail_gap_mult: float,
) -> Optional[Dict[str, Any]]:
    if not bool(signal.get("is_trade_allowed", False)):
        return None
    entry_price = _to_float(signal.get("current_price"), 0.0)
    if entry_price <= 0.0:
        return None
    strike = _finite_or_none(signal.get("strike"))
    expiry = str(signal.get("selected_expiry", "") or signal.get("expiry", "") or "").strip()
    contract_key = ""
    if strike is not None and strike > 0 and expiry:
        contract_key = (
            f"{str(symbol).upper()}|{str(option_type).upper()}|{expiry}|{float(strike):g}"
        )

    model_stop = abs(_to_float(signal.get("model_stoploss_pct", signal.get("stoploss_pct")), 0.0))
    if model_stop <= 0.0:
        model_stop = max(1.0, abs(_to_float(signal.get("stoploss_pct"), 0.0)))
    if model_stop <= 0.0:
        model_stop = 1.0

    sl_buffer_pct = _clamp(model_stop * 0.20, 0.8, 2.5)
    risk_pct = model_stop + sl_buffer_pct
    stop_price = float(entry_price * (1.0 - risk_pct / 100.0))
    tgt1_pct = risk_pct
    tgt1_price = float(entry_price * (1.0 + tgt1_pct / 100.0))
    model_gain_pct = max(0.0, _to_float(signal.get("target_gain_pct"), 0.0))
    if bool(tgt2_use_model_gain):
        tgt2_pct = max(tgt1_pct, model_gain_pct)
    else:
        tgt2_cap = max(1.0, float(tgt2_risk_cap_mult)) * risk_pct
        tgt2_pct = max(tgt1_pct, min(tgt2_cap, max(model_gain_pct, tgt1_pct)))
    tgt2_price = float(entry_price * (1.0 + tgt2_pct / 100.0))
    be_price = float(entry_price * (1.0 + max(0.0, float(be_buffer_pct)) / 100.0))
    trail_gap_pct = _clamp(risk_pct * max(0.1, float(trail_gap_mult)), 0.6, 4.0)
    qty = 1.0

    return {
        "id": f"{model_name.lower()}_{symbol}_{option_type}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        "status": "OPEN",
        "model": str(model_name).upper(),
        "symbol": str(symbol).upper(),
        "option_type": str(option_type).upper(),
        "strike": float(strike) if strike is not None and strike > 0 else None,
        "expiry": expiry,
        "contract_key": contract_key,
        "session_date": str(session_date),
        "entry_ts": str(ts_iso),
        "entry_price": float(entry_price),
        "qty": float(qty),
        "remaining_qty": float(qty),
        "realized_pnl_points": 0.0,
        "tgt1_book_frac": _clamp(float(tgt1_book_frac), 0.1, 0.9),
        "be_buffer_pct": float(max(0.0, be_buffer_pct)),
        "risk_pct_model": float(model_stop),
        "sl_buffer_pct": float(sl_buffer_pct),
        "risk_pct_effective": float(risk_pct),
        "target_gain_pct_model": float(model_gain_pct),
        "initial_stop_price": float(stop_price),
        "stop_price": float(stop_price),
        "tgt1_price": float(tgt1_price),
        "tgt2_price": float(tgt2_price),
        "tgt1_hit": False,
        "tgt1_hit_ts": "",
        "be_price": float(be_price),
        "trail_gap_pct": float(trail_gap_pct),
        "peak_price": float(entry_price),
        "exit_ts": "",
        "exit_price": 0.0,
        "exit_reason": "",
        "final_pnl_points": 0.0,
    }


def _trade_event(
    *,
    ts_iso: str,
    event: str,
    trade: Dict[str, Any],
    mark_price: float,
    booked_qty: float = 0.0,
) -> Dict[str, Any]:
    return {
        "ts": str(ts_iso),
        "event": str(event).upper(),
        "trade_id": str(trade.get("id", "")),
        "model": str(trade.get("model", "")),
        "symbol": str(trade.get("symbol", "")),
        "option_type": str(trade.get("option_type", "")),
        "entry_price": float(_to_float(trade.get("entry_price"), 0.0)),
        "mark_price": float(mark_price),
        "remaining_qty": float(_to_float(trade.get("remaining_qty"), 0.0)),
        "booked_qty": float(booked_qty),
        "stop_price": float(_to_float(trade.get("stop_price"), 0.0)),
        "tgt1_price": float(_to_float(trade.get("tgt1_price"), 0.0)),
        "tgt2_price": float(_to_float(trade.get("tgt2_price"), 0.0)),
        "tgt1_hit": bool(trade.get("tgt1_hit", False)),
        "realized_pnl_points": float(_to_float(trade.get("realized_pnl_points"), 0.0)),
        "unrealized_pnl_points": float(
            (float(mark_price) - float(_to_float(trade.get("entry_price"), 0.0)))
            * float(_to_float(trade.get("remaining_qty"), 0.0))
        ),
    }


def _update_open_trade(
    *,
    ts_iso: str,
    trade: Dict[str, Any],
    mark_price: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], bool]:
    out = dict(trade)
    events: List[Dict[str, Any]] = []
    closed = False
    if mark_price <= 0:
        return out, events, closed

    entry = float(_to_float(out.get("entry_price"), 0.0))
    rem_qty = float(_to_float(out.get("remaining_qty"), 0.0))
    if rem_qty <= 0 or entry <= 0:
        return out, events, closed

    peak = max(float(_to_float(out.get("peak_price"), entry)), float(mark_price))
    out["peak_price"] = float(peak)

    if bool(out.get("tgt1_hit", False)):
        trail_gap_pct = max(0.1, float(_to_float(out.get("trail_gap_pct"), 1.0)))
        be_price = float(_to_float(out.get("be_price"), entry))
        trail_stop = float(peak * (1.0 - trail_gap_pct / 100.0))
        out["stop_price"] = float(max(float(_to_float(out.get("stop_price"), 0.0)), be_price, trail_stop))

    if (not bool(out.get("tgt1_hit", False))) and mark_price >= float(_to_float(out.get("tgt1_price"), 1e18)):
        frac = _clamp(float(_to_float(out.get("tgt1_book_frac"), 0.5)), 0.1, 0.9)
        book_qty = max(0.0, min(rem_qty, rem_qty * frac))
        out["remaining_qty"] = float(max(0.0, rem_qty - book_qty))
        out["realized_pnl_points"] = float(
            float(_to_float(out.get("realized_pnl_points"), 0.0)) + (mark_price - entry) * book_qty
        )
        out["tgt1_hit"] = True
        out["tgt1_hit_ts"] = str(ts_iso)
        out["stop_price"] = float(max(float(_to_float(out.get("stop_price"), 0.0)), float(_to_float(out.get("be_price"), entry))))
        events.append(_trade_event(ts_iso=ts_iso, event="PARTIAL_TGT1", trade=out, mark_price=mark_price, booked_qty=book_qty))

    stop_price = float(_to_float(out.get("stop_price"), 0.0))
    tgt2_price = float(_to_float(out.get("tgt2_price"), 1e18))
    rem_qty = float(_to_float(out.get("remaining_qty"), 0.0))

    exit_reason = ""
    if rem_qty > 0 and mark_price <= stop_price:
        exit_reason = "TRAIL_STOP_HIT" if bool(out.get("tgt1_hit", False)) else "STOP_HIT"
    elif rem_qty > 0 and mark_price >= tgt2_price:
        exit_reason = "TGT2_HIT"

    if exit_reason and rem_qty > 0:
        out["realized_pnl_points"] = float(
            float(_to_float(out.get("realized_pnl_points"), 0.0)) + (mark_price - entry) * rem_qty
        )
        out["remaining_qty"] = 0.0
        out["status"] = "CLOSED"
        out["exit_ts"] = str(ts_iso)
        out["exit_price"] = float(mark_price)
        out["exit_reason"] = str(exit_reason)
        out["final_pnl_points"] = float(_to_float(out.get("realized_pnl_points"), 0.0))
        closed = True
        events.append(_trade_event(ts_iso=ts_iso, event=exit_reason, trade=out, mark_price=mark_price, booked_qty=rem_qty))

    return out, events, closed


def _summarize_trades_from_log(session_dates: List[str]) -> Dict[str, Any]:
    if not SHADOW_TRADES_LOG.exists():
        return {"overall": {"closed_trades": 0, "total_pnl_points": 0.0}, "by_model": {}, "by_symbol": {}}

    allowed_dates = set(session_dates) if session_dates else None
    trades: Dict[str, Dict[str, Any]] = {}
    with SHADOW_TRADES_LOG.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            if allowed_dates is not None:
                sd = str(row.get("session_date", "") or "")
                if sd not in allowed_dates:
                    continue
            tid = str(row.get("trade_id", "") or "")
            if not tid:
                continue
            trades[tid] = row

    closed_rows = [r for r in trades.values() if str(r.get("status", "")).upper() == "CLOSED"]
    total_pnl = float(sum(_to_float(r.get("final_pnl_points"), 0.0) for r in closed_rows))
    wins = int(sum(1 for r in closed_rows if _to_float(r.get("final_pnl_points"), 0.0) > 0.0))
    losses = int(sum(1 for r in closed_rows if _to_float(r.get("final_pnl_points"), 0.0) < 0.0))
    avg_pnl = float(total_pnl / max(1, len(closed_rows)))

    by_model: Dict[str, Dict[str, Any]] = {}
    by_symbol: Dict[str, Dict[str, Any]] = {}
    for r in closed_rows:
        model = str(r.get("model", "UNKNOWN") or "UNKNOWN")
        symbol = str(r.get("symbol", "UNKNOWN") or "UNKNOWN")
        pnl = float(_to_float(r.get("final_pnl_points"), 0.0))
        m = by_model.setdefault(model, {"closed_trades": 0, "total_pnl_points": 0.0, "wins": 0, "losses": 0})
        m["closed_trades"] += 1
        m["total_pnl_points"] += pnl
        if pnl > 0:
            m["wins"] += 1
        elif pnl < 0:
            m["losses"] += 1
        s = by_symbol.setdefault(symbol, {"closed_trades": 0, "total_pnl_points": 0.0, "wins": 0, "losses": 0})
        s["closed_trades"] += 1
        s["total_pnl_points"] += pnl
        if pnl > 0:
            s["wins"] += 1
        elif pnl < 0:
            s["losses"] += 1

    for payload in list(by_model.values()) + list(by_symbol.values()):
        ct = int(payload.get("closed_trades", 0) or 0)
        payload["avg_pnl_points"] = float(float(payload.get("total_pnl_points", 0.0)) / max(1, ct))
        payload["win_rate"] = float((float(payload.get("wins", 0)) / max(1, ct)) * 100.0)

    return {
        "generated_at": now_iso(),
        "overall": {
            "closed_trades": int(len(closed_rows)),
            "total_pnl_points": float(total_pnl),
            "avg_pnl_points": float(avg_pnl),
            "wins": int(wins),
            "losses": int(losses),
            "win_rate": float((wins / max(1, len(closed_rows))) * 100.0),
        },
        "by_model": by_model,
        "by_symbol": by_symbol,
    }


def _build_stocks_shadow_segment(candidate_name: str = "capture_weighted_lowlr", holdout_days: int = 2) -> Dict[str, Any]:
    seg_key = "INTRADAY_STOCKS_15M"
    ds = capture_tuner._segment_dataset(seg_key=seg_key, holdout_days=max(1, int(holdout_days)))
    base_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {}) or {})
    if not base_params:
        raise RuntimeError("Missing base params for INTRADAY_STOCKS_15M")

    cand_grid = list(capture_tuner._candidate_grid(seg_key, base_params))
    if not cand_grid:
        raise RuntimeError("No candidate grid for INTRADAY_STOCKS_15M")
    cand = next((c for c in cand_grid if str(c.name) == str(candidate_name)), cand_grid[0])

    feature_cols = list(ds["challenger_feature_cols"])
    prune_info: Dict[str, Any] = {"enabled": bool(cand.noise_prune), "threshold": float(cand.prune_threshold)}
    if cand.noise_prune:
        feature_cols, pinfo = capture_tuner._probe_prune_features(
            params=cand.params,
            feature_cols=feature_cols,
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            threshold=float(cand.prune_threshold),
        )
        prune_info.update(pinfo)

    w_dir = capture_tuner._make_sample_weight(ds["train_df"], "y_direction") if cand.weighted else None
    w_spk = capture_tuner._make_sample_weight(ds["train_df"], "y_spike") if cand.weighted else None
    w_gain = capture_tuner._make_sample_weight(ds["train_df"], "y_gain") if cand.weighted else None
    w_stop = capture_tuner._make_sample_weight(ds["train_df"], "y_stop") if cand.weighted else None

    direction_model, direction_thr, direction_train = capture_tuner._train_binary_head(
        params=cand.params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_direction",
        sample_weight=w_dir,
    )
    spike_model, spike_thr, spike_train = capture_tuner._train_binary_head(
        params=cand.params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_spike",
        sample_weight=w_spk,
    )
    gain_model, gain_train = capture_tuner._train_reg_head(
        params=cand.params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_gain",
        sample_weight=w_gain,
    )
    stop_model, stop_train = capture_tuner._train_reg_head(
        params=cand.params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_stop",
        sample_weight=w_stop,
    )

    challenger_metrics = capture_tuner._evaluate_models(
        test_df=ds["test_df"],
        feature_cols=feature_cols,
        direction_model=direction_model,
        direction_thr=float(direction_thr),
        spike_model=spike_model,
        spike_thr=float(spike_thr),
        gain_model=gain_model,
        stop_model=stop_model,
    )
    overfit = capture_tuner._overfit_risk(direction_train, spike_train, gain_train, stop_train)

    base_dir = xgb.XGBClassifier()
    base_dir.load_model(str(ds["seg_dir"] / "direction_model.json"))
    base_spk = xgb.XGBClassifier()
    base_spk.load_model(str(ds["seg_dir"] / "spike_model.json"))
    base_gain = xgb.XGBRegressor()
    base_gain.load_model(str(ds["seg_dir"] / "gain_model.json"))
    base_stop = xgb.XGBRegressor()
    base_stop.load_model(str(ds["seg_dir"] / "stop_model.json"))
    baseline_metrics = capture_tuner._evaluate_models(
        test_df=ds["test_df"],
        feature_cols=ds["old_feature_cols"],
        direction_model=base_dir,
        direction_thr=float(ds["baseline_thresholds"]["direction"]),
        spike_model=base_spk,
        spike_thr=float(ds["baseline_thresholds"]["spike"]),
        gain_model=base_gain,
        stop_model=base_stop,
    )

    delta_vs_baseline = capture_tuner._delta_metrics(challenger_metrics, baseline_metrics)
    rmse_improve_vs_baseline = {
        "gain": capture_tuner._rmse_improve_pct(challenger_metrics["gain_rmse"], baseline_metrics["gain_rmse"]),
        "stop": capture_tuner._rmse_improve_pct(challenger_metrics["stop_rmse"], baseline_metrics["stop_rmse"]),
        "combined": capture_tuner._rmse_improve_pct(
            challenger_metrics["combined_rmse"], baseline_metrics["combined_rmse"]
        ),
    }

    SHADOW_STOCKS_SEG_DIR.mkdir(parents=True, exist_ok=True)
    direction_model_path = SHADOW_STOCKS_SEG_DIR / "direction_model.json"
    spike_model_path = SHADOW_STOCKS_SEG_DIR / "spike_model.json"
    gain_model_path = SHADOW_STOCKS_SEG_DIR / "gain_model.json"
    stop_model_path = SHADOW_STOCKS_SEG_DIR / "stop_model.json"
    shared_feature_path = SHADOW_STOCKS_SEG_DIR / "feature_columns.pkl"
    direction_feature_path = SHADOW_STOCKS_SEG_DIR / "feature_columns_direction.pkl"
    spike_feature_path = SHADOW_STOCKS_SEG_DIR / "feature_columns_spike.pkl"
    gain_feature_path = SHADOW_STOCKS_SEG_DIR / "feature_columns_gain.pkl"
    stop_feature_path = SHADOW_STOCKS_SEG_DIR / "feature_columns_stop.pkl"

    direction_model.save_model(str(direction_model_path))
    spike_model.save_model(str(spike_model_path))
    gain_model.save_model(str(gain_model_path))
    stop_model.save_model(str(stop_model_path))
    joblib.dump(list(feature_cols), shared_feature_path)
    joblib.dump(list(feature_cols), direction_feature_path)
    joblib.dump(list(feature_cols), spike_feature_path)
    joblib.dump(list(feature_cols), gain_feature_path)
    joblib.dump(list(feature_cols), stop_feature_path)

    rel = lambda p: str(p.relative_to(ROOT))
    head_feature_columns = {
        "direction": rel(direction_feature_path),
        "spike": rel(spike_feature_path),
        "gain": rel(gain_feature_path),
        "stop": rel(stop_feature_path),
    }
    heads = {
        "direction": rel(direction_model_path),
        "spike": rel(spike_model_path),
        "gain": rel(gain_model_path),
        "stop": rel(stop_model_path),
    }

    seg_meta = copy.deepcopy(ds["seg_meta"])
    seg_meta["source"] = "INTRADAY"
    seg_meta["feature_columns"] = rel(shared_feature_path)
    seg_meta["head_feature_columns"] = copy.deepcopy(head_feature_columns)
    seg_meta["heads"] = copy.deepcopy(heads)
    seg_meta["segment_thresholds"] = {"direction": float(direction_thr), "spike": float(spike_thr)}
    seg_meta["training_context"] = {
        "schema_version": "v1",
        "run_id": f"shadow_stocks_capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "run_type": "shadow_signal_capture_stocks",
        "segment": seg_key,
        "source": "INTRADAY",
        "candidate_name": str(cand.name),
        "weighted": bool(cand.weighted),
        "feature_count": int(len(feature_cols)),
        "created_at": now_iso(),
        "notes": [
            "shadow_pack_only_no_live_promotion",
            "signal_capture_gap_calculus_timing_features",
            "stocks_candidate_from_tuner_grid",
        ],
    }
    seg_meta["shadow_report"] = {
        "baseline_metrics": baseline_metrics,
        "challenger_metrics": challenger_metrics,
        "delta_vs_baseline": delta_vs_baseline,
        "rmse_improvement_vs_baseline_pct": rmse_improve_vs_baseline,
        "overfitting_risk": overfit,
        "training": {
            "direction": direction_train,
            "spike": spike_train,
            "gain": gain_train,
            "stop": stop_train,
        },
        "candidate": {
            "name": str(cand.name),
            "params": copy.deepcopy(cand.params),
            "weighted": bool(cand.weighted),
            "prune_info": prune_info,
        },
    }
    SHADOW_STOCKS_META_PATH.write_text(json.dumps(seg_meta, indent=2, default=json_safe), encoding="utf-8")

    return {
        "segment_key": seg_key,
        "candidate_name": str(cand.name),
        "feature_count": int(len(feature_cols)),
        "feature_count_old": int(len(ds["old_feature_cols"])),
        "rows": copy.deepcopy(ds["rows"]),
        "holdout_dates": list(ds["holdout_dates"]),
        "symbols": list(ds["symbols"]),
        "thresholds_shadow": {"direction": float(direction_thr), "spike": float(spike_thr)},
        "delta_vs_baseline_holdout": delta_vs_baseline,
        "rmse_improvement_vs_baseline_pct": rmse_improve_vs_baseline,
        "overfitting_risk": overfit,
        "segment_payload": {
            "model": rel(direction_model_path),
            "meta": rel(SHADOW_STOCKS_META_PATH),
            "feature_columns": rel(shared_feature_path),
            "head_feature_columns": copy.deepcopy(head_feature_columns),
            "heads": copy.deepcopy(heads),
            "segment_thresholds": {"direction": float(direction_thr), "spike": float(spike_thr)},
            "shadow_build_at": now_iso(),
            "training_context": copy.deepcopy(seg_meta.get("training_context", {})),
        },
    }


def _build_challenger_assets(
    include_stocks_challenger: bool = True,
    stocks_candidate_name: str = "capture_weighted_lowlr",
    stocks_holdout_days: int = 2,
) -> Dict[str, Any]:
    SHADOW_ROOT.mkdir(parents=True, exist_ok=True)
    SHADOW_SEG_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    ds = micro._build_dataset(holdout_days=2)
    baseline_eval = eval_head_models(
        test_df=ds["test_df"],
        feature_cols=ds["old_feature_cols"],
        seg_dir=ds["seg_dir"],
        direction_thr=float(ds["baseline_thresholds"]["direction"]),
        spike_thr=float(ds["baseline_thresholds"]["spike"]),
    )
    base_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {}) or {})
    if not base_params:
        raise RuntimeError("Missing base params for INTRADAY_INDEX_15M")

    direction_params = copy.deepcopy(base_params)
    direction_params.pop("early_stopping_rounds", None)
    direction_params["learning_rate"] = 0.005
    direction_params["n_estimators"] = 2500
    direction_params["max_depth"] = 4
    direction_params["min_child_weight"] = 10
    direction_params["reg_lambda"] = 3.0

    reg_params = copy.deepcopy(base_params)
    reg_params.pop("early_stopping_rounds", None)
    reg_params["learning_rate"] = 0.005
    reg_params["n_estimators"] = 2500
    reg_params["max_depth"] = 6
    reg_params["min_child_weight"] = 25

    direction_feature_cols = list(ds["old_plus_micro_cols"])
    direction_feature_mode = "old_plus_micro"
    if str((os.getenv("MICRO_ALPHA_DIR_FEATURE_MODE", "old_plus_micro") or "")).strip().lower() == "full_gap_calc_micro":
        direction_feature_cols = list(ds["dir_feature_cols"])
        direction_feature_mode = "full_gap_calc_micro"

    direction_model, direction_thr, direction_train = micro._train_direction(
        feature_cols=direction_feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        params=direction_params,
    )
    gain_model, gain_train = micro._train_huber_reg(
        feature_cols=ds["reg_feature_cols"],
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_gain",
        params=reg_params,
    )
    stop_model, stop_train = micro._train_huber_reg(
        feature_cols=ds["reg_feature_cols"],
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_stop",
        params=reg_params,
    )
    challenger_eval = micro._evaluate_after(
        ds=ds,
        direction_model=direction_model,
        direction_thr=float(direction_thr),
        direction_feature_cols=direction_feature_cols,
        gain_model=gain_model,
        stop_model=stop_model,
    )
    delta_vs_baseline = {
        "class_score": float(challenger_eval["class_score"] - baseline_eval["class_score"]),
        "direction_balanced_accuracy": float(
            challenger_eval["direction_balanced_accuracy"] - baseline_eval["direction_balanced_accuracy"]
        ),
        "spike_balanced_accuracy": float(
            challenger_eval["spike_balanced_accuracy"] - baseline_eval["spike_balanced_accuracy"]
        ),
        "gain_rmse": float(challenger_eval["gain_rmse"] - baseline_eval["gain_rmse"]),
        "stop_rmse": float(challenger_eval["stop_rmse"] - baseline_eval["stop_rmse"]),
        "combined_rmse": float(challenger_eval["combined_rmse"] - baseline_eval["combined_rmse"]),
    }

    direction_model_path = SHADOW_SEG_DIR / "direction_model.json"
    gain_model_path = SHADOW_SEG_DIR / "gain_model.json"
    stop_model_path = SHADOW_SEG_DIR / "stop_model.json"
    spike_model_path = SHADOW_SEG_DIR / "spike_model.json"
    shared_feature_path = SHADOW_SEG_DIR / "feature_columns.pkl"
    direction_feature_path = SHADOW_SEG_DIR / "feature_columns_direction.pkl"
    gain_feature_path = SHADOW_SEG_DIR / "feature_columns_gain.pkl"
    stop_feature_path = SHADOW_SEG_DIR / "feature_columns_stop.pkl"

    direction_model.save_model(str(direction_model_path))
    gain_model.save_model(str(gain_model_path))
    stop_model.save_model(str(stop_model_path))
    # Spike stays baseline for this integration phase.
    spike_src = ds["seg_dir"] / "spike_model.json"
    if not spike_src.exists():
        raise FileNotFoundError(f"Missing baseline spike model at {spike_src}")
    SHADOW_SEG_DIR.mkdir(parents=True, exist_ok=True)
    spike_model_path.write_bytes(spike_src.read_bytes())

    joblib.dump(list(ds["old_feature_cols"]), shared_feature_path)
    joblib.dump(list(direction_feature_cols), direction_feature_path)
    joblib.dump(list(ds["reg_feature_cols"]), gain_feature_path)
    joblib.dump(list(ds["reg_feature_cols"]), stop_feature_path)

    rel = lambda p: str(p.relative_to(ROOT))
    head_feature_columns = {
        "direction": rel(direction_feature_path),
        "spike": rel(shared_feature_path),
        "gain": rel(gain_feature_path),
        "stop": rel(stop_feature_path),
    }

    seg_meta = copy.deepcopy(ds["seg_meta"])
    seg_meta["source"] = "INTRADAY"
    seg_meta["head_feature_columns"] = copy.deepcopy(head_feature_columns)
    seg_meta["feature_columns"] = rel(shared_feature_path)
    seg_meta["heads"] = {
        "gain": rel(gain_model_path),
        "stop": rel(stop_model_path),
        "spike": rel(spike_model_path),
        "direction": rel(direction_model_path),
    }
    seg_meta["segment_thresholds"] = {
        "direction": float(direction_thr),
        "spike": float(ds["baseline_thresholds"]["spike"]),
    }
    seg_meta["training_context"] = {
        "schema_version": "v1",
        "run_id": f"shadow_micro_alpha_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "run_type": "shadow_micro_alpha_pack",
        "segment": micro.SEG_KEY,
        "source": "INTRADAY",
        "feature_mode": direction_feature_mode,
        "feature_count": int(len(direction_feature_cols)),
        "created_at": now_iso(),
        "notes": [
            "shadow_pack_only_no_live_promotion",
            "spike_head_kept_baseline",
            "direction_head_micro_alpha",
            "regression_heads_huber",
        ],
    }
    seg_meta["shadow_report"] = {
        "baseline_eval": baseline_eval,
        "challenger_eval": challenger_eval,
        "delta_vs_baseline": delta_vs_baseline,
        "training": {
            "direction": direction_train,
            "gain": gain_train,
            "stop": stop_train,
        },
    }
    SHADOW_META_PATH.write_text(json.dumps(seg_meta, indent=2, default=json_safe), encoding="utf-8")

    manifest = json.loads(BASE_MANIFEST_PATH.read_text(encoding="utf-8"))
    segments = manifest.get("segments", {}) or {}
    seg_cfg = copy.deepcopy(segments.get(micro.SEG_KEY, {}) or {})
    seg_cfg["model"] = rel(direction_model_path)
    seg_cfg["meta"] = rel(SHADOW_META_PATH)
    seg_cfg["feature_columns"] = rel(shared_feature_path)
    seg_cfg["head_feature_columns"] = copy.deepcopy(head_feature_columns)
    seg_cfg["heads"] = copy.deepcopy(seg_meta["heads"])
    seg_cfg["segment_thresholds"] = copy.deepcopy(seg_meta["segment_thresholds"])
    seg_cfg["shadow_build_at"] = now_iso()
    seg_cfg["shadow_direction_feature_mode"] = direction_feature_mode
    seg_cfg["training_context"] = copy.deepcopy(seg_meta.get("training_context", {}))
    segments[micro.SEG_KEY] = seg_cfg

    stocks_report: Dict[str, Any] = {"enabled": bool(include_stocks_challenger), "built": False}
    if bool(include_stocks_challenger):
        stocks_report = _build_stocks_shadow_segment(
            candidate_name=str(stocks_candidate_name or "capture_weighted_lowlr"),
            holdout_days=max(1, int(stocks_holdout_days)),
        )
        stocks_key = str(stocks_report.get("segment_key") or "INTRADAY_STOCKS_15M")
        stocks_seg_cfg = copy.deepcopy(segments.get(stocks_key, {}) or {})
        stocks_payload = copy.deepcopy(stocks_report.get("segment_payload", {}) or {})
        if not stocks_seg_cfg:
            stocks_seg_cfg = {}
        stocks_seg_cfg.update(stocks_payload)
        segments[stocks_key] = stocks_seg_cfg

    manifest["segments"] = segments
    manifest["shadow_mode"] = True
    manifest["shadow_source"] = (
        "micro_alpha_index_plus_stocks_signal_capture"
        if bool(include_stocks_challenger)
        else "micro_alpha_integration_intraday_index"
    )
    manifest["shadow_generated_at"] = now_iso()
    SHADOW_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, default=json_safe), encoding="utf-8")

    report = {
        "generated_at": now_iso(),
        "segment": micro.SEG_KEY,
        "direction_threshold_shadow": float(direction_thr),
        "spike_threshold_shadow": float(ds["baseline_thresholds"]["spike"]),
        "direction_feature_mode": direction_feature_mode,
        "feature_counts": {
            "shared_baseline": int(len(ds["old_feature_cols"])),
            "direction": int(len(direction_feature_cols)),
            "gain_stop": int(len(ds["reg_feature_cols"])),
        },
        "delta_vs_baseline_holdout": delta_vs_baseline,
        "shadow_manifest": str(SHADOW_MANIFEST_PATH),
        "shadow_meta": str(SHADOW_META_PATH),
        "head_feature_columns": copy.deepcopy(head_feature_columns),
        "stocks_challenger": stocks_report,
    }
    _write_json(SHADOW_BUILD_REPORT_LATEST, report)
    return report


def _load_engine(manifest_path: Optional[Path]) -> PredictionEngine:
    eng = PredictionEngine()
    if manifest_path is not None:
        eng._ULTRA_HYBRID_MANIFEST_PATH = manifest_path
    ok = bool(eng.load_models())
    if not ok:
        raise RuntimeError(f"Could not load models with manifest={manifest_path or BASE_MANIFEST_PATH}")
    return eng


def _shadow_cycle_sleep_sec(*, elapsed_sec: float, poll_sec: float) -> float:
    target_sec = max(5.0, float(poll_sec))
    elapsed = max(0.0, float(elapsed_sec))
    return float(max(0.0, target_sec - elapsed))


def _snapshot_pair(
    baseline_engine: PredictionEngine,
    challenger_engine: PredictionEngine,
    symbol: str,
    runtime_v21_cfg: Optional[Dict[str, Any]] = None,
    runtime_v21_state: Optional[Dict[str, Dict[str, Any]]] = None,
    live_adaptive_model: Optional[Dict[str, Any]] = None,
    baseline_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    baseline_refresh_sec: float = 90.0,
) -> List[Dict[str, Any]]:
    ts = now_iso()
    session_date = str(now_ist().date())
    rows: List[Dict[str, Any]] = []
    runtime_cfg = dict(runtime_v21_cfg or {})
    runtime_enabled_global = bool(runtime_cfg.get("enabled", False))
    adaptive_cfg = dict(runtime_cfg.get("live_adaptive_overlay") or {})
    adaptive_enabled = bool(runtime_enabled_global and adaptive_cfg.get("enabled", False))
    adaptive_apply_to = str(adaptive_cfg.get("apply_to", "challenger") or "challenger").strip().lower()
    if adaptive_apply_to not in {"baseline", "challenger", "all"}:
        adaptive_apply_to = "challenger"
    runtime_state = runtime_v21_state if isinstance(runtime_v21_state, dict) else {}
    adaptive_model = live_adaptive_model if isinstance(live_adaptive_model, dict) else {}
    for side in ("CE", "PE"):
        cache_key = _runtime_signal_slot_key(symbol=symbol, option_type=side)
        refresh_window_sec = max(0.0, float(baseline_refresh_sec or 0.0))
        base_pred: Optional[Dict[str, Any]] = None
        if refresh_window_sec > 0.0 and isinstance(baseline_cache, dict):
            cached = baseline_cache.get(cache_key)
            if isinstance(cached, dict) and isinstance(cached.get("pred"), dict):
                cached_at = _to_float(cached.get("ts_monotonic"), -1.0)
                if cached_at > 0.0:
                    cache_age_sec = max(0.0, float(time.monotonic()) - cached_at)
                    if cache_age_sec <= refresh_window_sec:
                        base_pred = copy.deepcopy(cached["pred"])
        if not isinstance(base_pred, dict):
            base_pred = baseline_engine.predict_auto(symbol=symbol, option_type=side, use_optimized_settings=True)
            if adaptive_enabled and adaptive_apply_to in {"baseline", "all"}:
                base_pred = _apply_live_adaptive_overlay(
                    pred=base_pred,
                    symbol=symbol,
                    side=side,
                    model=adaptive_model,
                    overlay_cfg=adaptive_cfg,
                )
            if refresh_window_sec > 0.0 and isinstance(baseline_cache, dict):
                baseline_cache[cache_key] = {
                    "pred": copy.deepcopy(base_pred),
                    "ts_monotonic": float(time.monotonic()),
                }
        chal_kwargs: Dict[str, Any] = {"use_optimized_settings": True}
        score_threshold_used: Optional[float] = None
        runtime_key = cache_key
        runtime_slot = runtime_state.setdefault(
            runtime_key,
            {"rows": 0, "allowed": 0, "blocked_by_cap": 0, "last_score_threshold": None},
        )
        runtime_enabled = bool(runtime_enabled_global and _runtime_symbol_enabled(runtime_cfg, symbol))
        if runtime_enabled:
            raw_overrides = dict(runtime_cfg.get("predictor_overrides") or {})
            for key in (
                "direction_threshold",
                "spike_threshold",
                "min_gain_pct",
                "rr_ratio_min",
                "max_stop_pct",
            ):
                if key not in raw_overrides:
                    continue
                try:
                    chal_kwargs[key] = float(raw_overrides.get(key))
                except Exception:
                    continue
            if "score_threshold" in raw_overrides:
                try:
                    base_score_threshold = float(raw_overrides.get("score_threshold"))
                except Exception:
                    base_score_threshold = 0.5
                score_threshold_used = _runtime_score_threshold(
                    cfg=runtime_cfg,
                    slot=runtime_slot,
                    base_score_threshold=base_score_threshold,
                )
                chal_kwargs["score_threshold"] = float(score_threshold_used)
            for key in ("bucket_selection_mode", "atm_corr_profile"):
                if key not in raw_overrides or raw_overrides.get(key) is None:
                    continue
                chal_kwargs[key] = raw_overrides.get(key)
        chal_pred = challenger_engine.predict_auto(symbol=symbol, option_type=side, **chal_kwargs)
        if adaptive_enabled and adaptive_apply_to in {"challenger", "all"}:
            chal_pred = _apply_live_adaptive_overlay(
                pred=chal_pred,
                symbol=symbol,
                side=side,
                model=adaptive_model,
                overlay_cfg=adaptive_cfg,
            )
        if runtime_enabled:
            chal_pred = _runtime_post_gate(
                pred=chal_pred,
                cfg=runtime_cfg,
                slot=runtime_slot,
                score_threshold_used=score_threshold_used,
            )
            if bool(chal_pred.get("runtime_v21_blocked", False)):
                runtime_slot["blocked_by_cap"] = int(runtime_slot.get("blocked_by_cap", 0) or 0) + 1
            chal_pred = _runtime_apply_target_policy(chal_pred, cfg=runtime_cfg, runtime_enabled=runtime_enabled)
        runtime_slot["rows"] = int(runtime_slot.get("rows", 0) or 0) + 1
        if bool(chal_pred.get("is_trade_allowed", False)):
            runtime_slot["allowed"] = int(runtime_slot.get("allowed", 0) or 0) + 1
        runtime_slot["last_score_threshold"] = score_threshold_used
        base = _extract_signal(base_pred, symbol=symbol)
        chal = _extract_signal(chal_pred, symbol=symbol)
        delta = {
            "direction_probability": float(chal["direction_probability"] - base["direction_probability"]),
            "spike_probability": float(chal["spike_probability"] - base["spike_probability"]),
            "target_gain_pct": float(chal["target_gain_pct"] - base["target_gain_pct"]),
            "stoploss_pct": float(chal["stoploss_pct"] - base["stoploss_pct"]),
            "rr_ratio": float(chal["rr_ratio"] - base["rr_ratio"]),
            "confidence_pct": float(chal["confidence_pct"] - base["confidence_pct"]),
            "trade_allowed_flip": int(chal["is_trade_allowed"]) - int(base["is_trade_allowed"]),
            "runtime_v21_signal_rate": float(chal.get("runtime_v21_signal_rate", 0.0)),
            "runtime_v21_blocked": int(bool(chal.get("runtime_v21_blocked", False))),
        }
        rows.append(
            {
                "ts": ts,
                "session_date": session_date,
                "symbol": symbol,
                "option_type": side,
                "baseline": base,
                "challenger": chal,
                "delta": delta,
                "runtime_v21": {
                    "enabled": bool(runtime_enabled),
                    "mode": str(runtime_cfg.get("mode", "") if runtime_enabled else ""),
                    "slot_key": runtime_key,
                    "slot_rows": int(runtime_slot.get("rows", 0) or 0),
                    "slot_allowed": int(runtime_slot.get("allowed", 0) or 0),
                    "slot_signal_rate": float(
                        (int(runtime_slot.get("allowed", 0) or 0) / max(1, int(runtime_slot.get("rows", 0) or 0)))
                    ),
                    "score_threshold_used": score_threshold_used,
                },
            }
        )
    return rows


def _summarize_from_log(session_dates: List[str]) -> Dict[str, Any]:
    if not SHADOW_PRED_LOG.exists():
        return {"sessions": {}, "overall": {"rows": 0}}

    def _new_slot() -> Dict[str, Any]:
        return {
            "rows": 0,
            "direction_delta_sum": 0.0,
            "spike_delta_sum": 0.0,
            "gain_delta_sum": 0.0,
            "stop_delta_sum": 0.0,
            "allowed_flip_pos": 0,
            "allowed_flip_neg": 0,
            "segment_counts": {},
            "run_type_counts": {},
            "side_latest": {},
        }

    def _add_row(slot: Dict[str, Any], row: Dict[str, Any], d: Dict[str, Any], symbol: str, cmp_ts: float) -> None:
        slot["rows"] += 1
        slot["direction_delta_sum"] += _to_float(d.get("direction_probability"), 0.0)
        slot["spike_delta_sum"] += _to_float(d.get("spike_probability"), 0.0)
        slot["gain_delta_sum"] += _to_float(d.get("target_gain_pct"), 0.0)
        slot["stop_delta_sum"] += _to_float(d.get("stoploss_pct"), 0.0)
        flip = int(_to_float(d.get("trade_allowed_flip"), 0))
        if flip > 0:
            slot["allowed_flip_pos"] += 1
        if flip < 0:
            slot["allowed_flip_neg"] += 1
        segment_key, run_type = _resolve_shadow_row_labels(row=row, symbol=symbol)
        if segment_key:
            counts = slot.get("segment_counts") if isinstance(slot.get("segment_counts"), dict) else {}
            counts[segment_key] = int(counts.get(segment_key, 0) or 0) + 1
            slot["segment_counts"] = counts
        if run_type:
            counts = slot.get("run_type_counts") if isinstance(slot.get("run_type_counts"), dict) else {}
            counts[run_type] = int(counts.get(run_type, 0) or 0) + 1
            slot["run_type_counts"] = counts
        _shadow_slot_capture_side_meta(slot, row, cmp_ts)

    def _pick_label(counts: Dict[str, Any]) -> str:
        best_key = ""
        best_count = -1
        for key, value in (counts or {}).items():
            label = str(key or "").strip()
            try:
                count = int(value)
            except Exception:
                count = 0
            if not label:
                continue
            if count > best_count:
                best_key = label
                best_count = count
        return best_key

    def _finalize_slot(slot: Dict[str, Any], symbol: str = "") -> Dict[str, Any]:
        n = max(1, int(slot.get("rows", 0)))
        payload = {
            "rows": int(slot.get("rows", 0)),
            "avg_direction_delta": float(_to_float(slot.get("direction_delta_sum"), 0.0) / n),
            "avg_spike_delta": float(_to_float(slot.get("spike_delta_sum"), 0.0) / n),
            "avg_gain_delta_pct": float(_to_float(slot.get("gain_delta_sum"), 0.0) / n),
            "avg_stop_delta_pct": float(_to_float(slot.get("stop_delta_sum"), 0.0) / n),
            "allowed_flip_pos": int(slot.get("allowed_flip_pos", 0) or 0),
            "allowed_flip_neg": int(slot.get("allowed_flip_neg", 0) or 0),
        }
        payload["segment_key"] = _pick_label(slot.get("segment_counts") or {})
        payload["run_type"] = _pick_label(slot.get("run_type_counts") or {})
        if symbol:
            if not payload["segment_key"]:
                payload["segment_key"] = _default_shadow_segment(symbol=symbol)
            if not payload["run_type"]:
                payload["run_type"] = "eod_router" if str(payload["segment_key"]).startswith("EOD_") else "shadow_intraday"
        _shadow_slot_emit_side_meta(payload, slot)
        return payload

    out_rows: List[Dict[str, Any]] = []
    allowed_dates = set(session_dates) if session_dates else None
    with SHADOW_PRED_LOG.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if allowed_dates is not None and str(row.get("session_date", "")) not in allowed_dates:
                continue
            if isinstance(row, dict):
                out_rows.append(row)

    by_session: Dict[str, Dict[str, Any]] = {}
    by_session_symbol: Dict[str, Dict[str, Dict[str, Any]]] = {}
    overall_by_symbol: Dict[str, Dict[str, Any]] = {}
    for idx, row in enumerate(out_rows, start=1):
        sd = str(row.get("session_date", "") or "")
        if not sd:
            continue
        sym = str(row.get("symbol", "") or "").upper().strip() or "UNKNOWN"
        slot = by_session.setdefault(sd, _new_slot())
        d = row.get("delta", {}) if isinstance(row.get("delta"), dict) else {}
        row_ts = _parse_iso_dt(row.get("ts"))
        cmp_ts = float(row_ts.timestamp()) if row_ts is not None else float(idx)
        _add_row(slot, row, d, sym, cmp_ts)
        sym_bucket = by_session_symbol.setdefault(sd, {})
        _add_row(sym_bucket.setdefault(sym, _new_slot()), row, d, sym, cmp_ts)
        _add_row(overall_by_symbol.setdefault(sym, _new_slot()), row, d, sym, cmp_ts)

    sessions_payload: Dict[str, Any] = {}
    for sd, slot in by_session.items():
        sessions_payload[sd] = _finalize_slot(slot)

    sessions_by_symbol_payload: Dict[str, Any] = {}
    for sd, sym_map in by_session_symbol.items():
        sessions_by_symbol_payload[sd] = {
            sym: _finalize_slot(sym_slot, symbol=sym) for sym, sym_slot in sorted(sym_map.items(), key=lambda kv: kv[0])
        }

    return {
        "generated_at": now_iso(),
        "session_dates": sorted(sessions_payload.keys()),
        "sessions": sessions_payload,
        "sessions_by_symbol": sessions_by_symbol_payload,
        "overall": {
            "rows": int(len(out_rows)),
            "by_symbol": {
                sym: _finalize_slot(sym_slot, symbol=sym)
                for sym, sym_slot in sorted(overall_by_symbol.items(), key=lambda kv: kv[0])
            },
        },
    }


def run_shadow_loop(
    symbols: List[str],
    max_sessions: int,
    poll_sec: float,
    paper_autotrade: bool,
    tgt1_book_frac: float,
    be_buffer_pct: float,
    runtime_config_path: Optional[Path] = None,
    runtime_v21_enabled: Optional[bool] = None,
    baseline_refresh_sec: float = 90.0,
    once: bool = False,
) -> Dict[str, Any]:
    daemon_pid = os.getpid()
    daemon_started_at = now_iso()
    runtime_heartbeat_state: Dict[str, Any] = {
        "daemon_pid": daemon_pid,
        "daemon_started_at": daemon_started_at,
        "status": "STARTING",
        "status_reason": "shadow_loop_bootstrap",
        "market_session_active": False,
        "last_cycle_at": "",
        "last_input_ts": "",
        "last_prediction_ts": "",
        "frozen_slot_count": 0,
        "auto_reset_pending_count": 0,
        "watchdog": {},
    }
    runtime_heartbeat_lock = threading.Lock()
    target_sessions = max(0, int(max_sessions))
    unlimited_sessions = target_sessions <= 0
    summary_refresh_interval_sec = max(15.0, float(poll_sec) * 3.0)
    last_summary_refresh_ts = 0.0
    baseline_engine = _load_engine(manifest_path=None)
    challenger_engine = _load_engine(manifest_path=SHADOW_MANIFEST_PATH)
    baseline_cache: Dict[str, Dict[str, Any]] = {}
    _ensure_file(SHADOW_PRED_LOG)
    _ensure_file(SHADOW_TRADES_LOG)
    runtime_v21_cfg = _load_runtime_v21_config(path=runtime_config_path, force_enabled=runtime_v21_enabled)
    paper_cfg = dict(runtime_v21_cfg.get("paper_trade_policy") or {})
    paper_policy_enabled = bool(runtime_v21_cfg.get("enabled", False) and paper_cfg.get("enabled", False))
    live_adaptive_cfg = dict(runtime_v21_cfg.get("live_adaptive_overlay") or {})
    live_adaptive_enabled = bool(runtime_v21_cfg.get("enabled", False) and live_adaptive_cfg.get("enabled", False))
    live_adaptive_path_raw = str(live_adaptive_cfg.get("model_path", "") or "").strip()
    live_adaptive_model_path = (
        Path(live_adaptive_path_raw).expanduser() if live_adaptive_path_raw else LIVE_ADAPTIVE_MODEL_PATH
    )
    live_adaptive_model: Dict[str, Any] = {}
    live_adaptive_model_mtime: float = -1.0

    def _refresh_live_adaptive_model(force: bool = False) -> None:
        nonlocal live_adaptive_model, live_adaptive_model_mtime
        if not live_adaptive_enabled:
            live_adaptive_model = {}
            live_adaptive_model_mtime = -1.0
            return
        path = live_adaptive_model_path
        if path is None:
            live_adaptive_model = {}
            live_adaptive_model_mtime = -1.0
            return
        try:
            mtime = float(path.stat().st_mtime)
        except Exception:
            mtime = -1.0
        if (not force) and mtime > 0 and mtime == live_adaptive_model_mtime:
            return
        live_adaptive_model = _load_live_adaptive_model(path)
        live_adaptive_model_mtime = mtime

    _refresh_live_adaptive_model(force=True)
    _refresh_empty_shadow_latest_artifacts_if_needed()

    if paper_policy_enabled:
        tgt1_book_frac = float(_to_float(paper_cfg.get("tgt1_book_frac"), tgt1_book_frac))
        be_buffer_pct = float(_to_float(paper_cfg.get("be_buffer_pct"), be_buffer_pct))
    paper_tgt2_use_model_gain = bool(paper_cfg.get("tgt2_use_model_gain", False)) if paper_policy_enabled else False
    paper_tgt2_risk_cap_mult = float(_to_float(paper_cfg.get("tgt2_risk_cap_mult"), 2.2 if not paper_policy_enabled else 3.5))
    paper_trail_gap_mult = float(_to_float(paper_cfg.get("trail_gap_mult"), 0.5 if not paper_policy_enabled else 0.6))

    state = _read_json(
        SHADOW_STATE_PATH,
        {
            "created_at": now_iso(),
            "symbols": list(symbols),
            "target_sessions": int(target_sessions),
            "completed_sessions": [],
            "active_session_date": "",
            "last_sample_at": "",
            "paper_positions": {},
            "runtime_v21_state": {},
            "runtime_status": "",
            "runtime_status_reason": "",
            "runtime_last_cycle_at": "",
            "runtime_last_input_ts": "",
            "runtime_last_prediction_ts": "",
            "watchdog": {"freeze_cycles": SHADOW_FROZEN_SLOT_CYCLES, "slots": {}},
        },
    )
    completed = [str(x) for x in list(state.get("completed_sessions") or []) if str(x).strip()]
    state["target_sessions"] = int(target_sessions)
    state["symbols"] = list(symbols)
    state["paper_autotrade"] = bool(paper_autotrade)
    state["baseline_refresh_sec"] = float(max(0.0, baseline_refresh_sec))
    state["paper_tgt1_book_frac"] = float(_clamp(float(tgt1_book_frac), 0.1, 0.9))
    state["paper_be_buffer_pct"] = float(max(0.0, be_buffer_pct))
    state["paper_tgt2_use_model_gain"] = bool(paper_tgt2_use_model_gain)
    state["paper_tgt2_risk_cap_mult"] = float(max(1.0, paper_tgt2_risk_cap_mult))
    state["paper_trail_gap_mult"] = float(max(0.1, paper_trail_gap_mult))
    state["daemon_pid"] = int(daemon_pid)
    paper_positions = _normalize_paper_positions(state.get("paper_positions", {}))
    watchdog_state = _normalize_watchdog_state(state.get("watchdog"))
    watchdog_state["freeze_cycles"] = max(2, int(watchdog_state.get("freeze_cycles", SHADOW_FROZEN_SLOT_CYCLES) or SHADOW_FROZEN_SLOT_CYCLES))
    runtime_v21_state: Dict[str, Dict[str, Any]] = {}
    raw_runtime_state = state.get("runtime_v21_state")
    if isinstance(raw_runtime_state, dict):
        for key, value in raw_runtime_state.items():
            if not isinstance(value, dict):
                continue
            runtime_v21_state[str(key)] = {
                "rows": int(_to_float(value.get("rows"), 0)),
                "allowed": int(_to_float(value.get("allowed"), 0)),
                "blocked_by_cap": int(_to_float(value.get("blocked_by_cap"), 0)),
                "last_score_threshold": (
                    float(_to_float(value.get("last_score_threshold"), 0.0))
                    if value.get("last_score_threshold") is not None
                    else None
                ),
            }
    state["runtime_v21"] = {
        "enabled": bool(runtime_v21_cfg.get("enabled", False)),
        "mode": str(runtime_v21_cfg.get("mode", "") or ""),
        "config_path": str(runtime_v21_cfg.get("config_path", "") or ""),
        "live_adaptive_overlay": {
            "enabled": bool(live_adaptive_enabled),
            "model_path": str(live_adaptive_model_path),
            "model_loaded": bool(live_adaptive_model),
            "model_mtime": float(live_adaptive_model_mtime) if live_adaptive_model_mtime > 0 else None,
        },
    }

    def _persist_runtime(
        *,
        status: str,
        status_reason: str = "",
        market_session_active: bool,
        update_last_sample: bool = False,
        last_input_ts: str = "",
        last_prediction_ts: str = "",
    ) -> None:
        state["runtime_status"] = str(status or "").strip().upper()
        state["runtime_status_reason"] = str(status_reason or "").strip()
        state["runtime_last_cycle_at"] = now_iso()
        if update_last_sample:
            state["last_sample_at"] = str(state["runtime_last_cycle_at"] or "")
        if last_input_ts:
            state["runtime_last_input_ts"] = str(last_input_ts)
        if last_prediction_ts:
            state["runtime_last_prediction_ts"] = str(last_prediction_ts)
        state["paper_positions"] = paper_positions
        state["runtime_v21_state"] = runtime_v21_state
        state["watchdog"] = _shadow_watchdog_summary(watchdog_state)
        _write_json(SHADOW_STATE_PATH, state)
        heartbeat_payload = build_shadow_heartbeat_payload(
            daemon_pid=daemon_pid,
            daemon_started_at=daemon_started_at,
            status=state["runtime_status"],
            status_reason=state["runtime_status_reason"],
            market_session_active=bool(market_session_active),
            last_cycle_at=str(state.get("runtime_last_cycle_at", "") or ""),
            last_input_ts=str(state.get("runtime_last_input_ts", "") or ""),
            last_prediction_ts=str(state.get("runtime_last_prediction_ts", "") or ""),
            last_write_ts=now_iso(),
            frozen_slot_count=int((state.get("watchdog") or {}).get("frozen_slot_count", 0) or 0),
            auto_reset_pending_count=int((state.get("watchdog") or {}).get("auto_reset_pending_count", 0) or 0),
            watchdog=state.get("watchdog") if isinstance(state.get("watchdog"), dict) else None,
        )
        with runtime_heartbeat_lock:
            runtime_heartbeat_state.update(
                {
                    "status": state["runtime_status"],
                    "status_reason": state["runtime_status_reason"],
                    "market_session_active": bool(market_session_active),
                    "last_cycle_at": str(state.get("runtime_last_cycle_at", "") or ""),
                    "last_input_ts": str(state.get("runtime_last_input_ts", "") or ""),
                    "last_prediction_ts": str(state.get("runtime_last_prediction_ts", "") or ""),
                    "frozen_slot_count": int((state.get("watchdog") or {}).get("frozen_slot_count", 0) or 0),
                    "auto_reset_pending_count": int((state.get("watchdog") or {}).get("auto_reset_pending_count", 0) or 0),
                    "watchdog": state.get("watchdog") if isinstance(state.get("watchdog"), dict) else {},
                }
            )
        write_shadow_heartbeat(SHADOW_HEARTBEAT_PATH, heartbeat_payload)

    _persist_runtime(status="STARTING", status_reason="shadow_loop_bootstrap", market_session_active=False)
    heartbeat_stop_event = threading.Event()
    heartbeat_thread = _start_runtime_heartbeat_loop(
        heartbeat_path=SHADOW_HEARTBEAT_PATH,
        runtime_state=runtime_heartbeat_state,
        runtime_lock=runtime_heartbeat_lock,
        stop_event=heartbeat_stop_event,
        refresh_sec=float(os.getenv("SHADOW_HEARTBEAT_REFRESH_SEC", "10") or 10.0),
    )

    def _mark_complete(date_key: str) -> None:
        if date_key and date_key not in completed:
            completed.append(date_key)

    def _window_dates(include_active_date: str = "") -> List[str]:
        dates = list(completed) if unlimited_sessions else completed[-max(1, target_sessions):]
        active_date = str(include_active_date or "").strip()
        if active_date and active_date not in dates:
            dates.append(active_date)
        return dates

    def _refresh_latest_summaries(include_active_date: str = "", force: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        nonlocal last_summary_refresh_ts
        now_ts = time.time()
        if (not force) and (now_ts - last_summary_refresh_ts) < summary_refresh_interval_sec:
            # Avoid heavy log scans every poll; refresh at a controlled cadence.
            return {}, {}
        window_dates = _window_dates(include_active_date=include_active_date)
        summary = _summarize_from_log(session_dates=window_dates)
        trade_summary = _summarize_trades_from_log(session_dates=window_dates)
        _write_json(SHADOW_SUMMARY_LATEST, summary)
        _write_json(SHADOW_TRADES_SUMMARY_LATEST, trade_summary)
        last_summary_refresh_ts = now_ts
        return summary, trade_summary

    def _row_runtime_input_ts(row: Dict[str, Any]) -> str:
        challenger = row.get("challenger") if isinstance(row.get("challenger"), dict) else {}
        return str(
            challenger.get("contract_updated_at")
            or challenger.get("underlying_updated_at")
            or row.get("ts")
            or ""
        ).strip()

    def _process_paper_trades(snapshot_row: Dict[str, Any]) -> None:
        session_date = str(snapshot_row.get("session_date", "") or "")
        ts_iso = str(snapshot_row.get("ts", "") or now_iso())
        symbol = str(snapshot_row.get("symbol", "") or "").upper().strip()
        side = str(snapshot_row.get("option_type", "") or "").upper().strip()
        if not symbol or side not in {"CE", "PE"}:
            return

        for model_name in ("baseline", "challenger"):
            sig = snapshot_row.get(model_name) if isinstance(snapshot_row.get(model_name), dict) else {}
            if not isinstance(sig, dict):
                continue
            key = _trade_key(model_name=model_name, symbol=symbol, option_type=side)
            open_trade = paper_positions.get(key)
            mark_price = _to_float(sig.get("current_price"), 0.0)

            if open_trade and mark_price > 0.0:
                updated, events, closed = _update_open_trade(
                    ts_iso=ts_iso,
                    trade=open_trade,
                    mark_price=float(mark_price),
                )
                if closed:
                    paper_positions.pop(key, None)
                else:
                    paper_positions[key] = updated
                for ev in events:
                    ev["session_date"] = session_date
                    ev["status"] = str(updated.get("status", "OPEN"))
                    ev["exit_reason"] = str(updated.get("exit_reason", ""))
                    ev["final_pnl_points"] = float(_to_float(updated.get("final_pnl_points"), 0.0))
                    _append_jsonl(SHADOW_TRADES_LOG, ev)

            if (key not in paper_positions) and bool(paper_autotrade):
                new_trade = _entry_from_signal(
                    ts_iso=ts_iso,
                    session_date=session_date,
                    model_name=model_name,
                    symbol=symbol,
                    option_type=side,
                    signal=sig,
                    tgt1_book_frac=float(tgt1_book_frac),
                    be_buffer_pct=float(be_buffer_pct),
                    tgt2_use_model_gain=bool(paper_tgt2_use_model_gain),
                    tgt2_risk_cap_mult=float(paper_tgt2_risk_cap_mult),
                    trail_gap_mult=float(paper_trail_gap_mult),
                )
                if new_trade:
                    paper_positions[key] = new_trade
                    ev = _trade_event(
                        ts_iso=ts_iso,
                        event="ENTRY",
                        trade=new_trade,
                        mark_price=float(_to_float(new_trade.get("entry_price"), 0.0)),
                    )
                    ev["session_date"] = session_date
                    ev["status"] = "OPEN"
                    ev["trade_plan"] = {
                        "risk_pct_effective": float(_to_float(new_trade.get("risk_pct_effective"), 0.0)),
                        "sl_buffer_pct": float(_to_float(new_trade.get("sl_buffer_pct"), 0.0)),
                        "tgt1_price": float(_to_float(new_trade.get("tgt1_price"), 0.0)),
                        "tgt2_price": float(_to_float(new_trade.get("tgt2_price"), 0.0)),
                        "trail_gap_pct": float(_to_float(new_trade.get("trail_gap_pct"), 0.0)),
                    }
                    _append_jsonl(SHADOW_TRADES_LOG, ev)

    result: Dict[str, Any]
    try:
        if once:
            once_last_input_ts = ""
            once_last_prediction_ts = ""
            for symbol in symbols:
                for row in _snapshot_pair(
                    baseline_engine,
                    challenger_engine,
                    symbol=symbol,
                    runtime_v21_cfg=runtime_v21_cfg,
                    runtime_v21_state=runtime_v21_state,
                    live_adaptive_model=live_adaptive_model,
                    baseline_cache=baseline_cache,
                    baseline_refresh_sec=baseline_refresh_sec,
                ):
                    watchdog_slot = _update_shadow_watchdog_state(
                        watchdog_state,
                        row,
                        freeze_cycles=int(watchdog_state.get("freeze_cycles", SHADOW_FROZEN_SLOT_CYCLES) or SHADOW_FROZEN_SLOT_CYCLES),
                    )
                    if watchdog_slot:
                        challenger = row.get("challenger") if isinstance(row.get("challenger"), dict) else {}
                        challenger = dict(challenger)
                        challenger["watchdog_status"] = str(watchdog_slot.get("status", "") or "")
                        challenger["watchdog_reason"] = str(watchdog_slot.get("status_reason", "") or "")
                        challenger["watchdog_same_signature_count"] = int(watchdog_slot.get("same_signature_count", 0) or 0)
                        row["challenger"] = challenger
                    _append_jsonl(SHADOW_PRED_LOG, row)
                    _process_paper_trades(row)
                    once_last_input_ts = _row_runtime_input_ts(row) or once_last_input_ts
                    once_last_prediction_ts = str(row.get("ts", "") or once_last_prediction_ts)
            _mark_complete(str(now_ist().date()))
            state["completed_sessions"] = completed
            _persist_runtime(
                status="ONCE_COMPLETE",
                status_reason="once_snapshot_complete",
                market_session_active=False,
                update_last_sample=True,
                last_input_ts=once_last_input_ts or str(state.get("runtime_last_input_ts", "") or ""),
                last_prediction_ts=once_last_prediction_ts or str(state.get("runtime_last_prediction_ts", "") or ""),
            )
            summary, trade_summary = _refresh_latest_summaries(include_active_date=str(now_ist().date()), force=True)
            result = {
                "mode": "once",
                "state": state,
                "summary": summary,
                "trades_summary": trade_summary,
                "runtime_v21": state.get("runtime_v21", {}),
            }
        else:
            try:
                while True:
                    cycle_started_at = time.monotonic()
                    now_dt = now_ist()
                    date_key = str(now_dt.date())
                    active = _is_live_session(now_dt)
                    cycle_last_input_ts = ""
                    cycle_last_prediction_ts = ""

                    if active:
                        _refresh_live_adaptive_model(force=False)
                        state["active_session_date"] = date_key
                        state["runtime_v21"] = {
                            "enabled": bool(runtime_v21_cfg.get("enabled", False)),
                            "mode": str(runtime_v21_cfg.get("mode", "") or ""),
                            "config_path": str(runtime_v21_cfg.get("config_path", "") or ""),
                            "live_adaptive_overlay": {
                                "enabled": bool(live_adaptive_enabled),
                                "model_path": str(live_adaptive_model_path),
                                "model_loaded": bool(live_adaptive_model),
                                "model_mtime": float(live_adaptive_model_mtime) if live_adaptive_model_mtime > 0 else None,
                            },
                        }
                        for symbol in symbols:
                            for row in _snapshot_pair(
                                baseline_engine,
                                challenger_engine,
                                symbol=symbol,
                                runtime_v21_cfg=runtime_v21_cfg,
                                runtime_v21_state=runtime_v21_state,
                                live_adaptive_model=live_adaptive_model,
                                baseline_cache=baseline_cache,
                                baseline_refresh_sec=baseline_refresh_sec,
                            ):
                                watchdog_slot = _update_shadow_watchdog_state(
                                    watchdog_state,
                                    row,
                                    freeze_cycles=int(watchdog_state.get("freeze_cycles", SHADOW_FROZEN_SLOT_CYCLES) or SHADOW_FROZEN_SLOT_CYCLES),
                                )
                                if watchdog_slot:
                                    challenger = row.get("challenger") if isinstance(row.get("challenger"), dict) else {}
                                    challenger = dict(challenger)
                                    challenger["watchdog_status"] = str(watchdog_slot.get("status", "") or "")
                                    challenger["watchdog_reason"] = str(watchdog_slot.get("status_reason", "") or "")
                                    challenger["watchdog_same_signature_count"] = int(
                                        watchdog_slot.get("same_signature_count", 0) or 0
                                    )
                                    row["challenger"] = challenger
                                _append_jsonl(SHADOW_PRED_LOG, row)
                                _process_paper_trades(row)
                                cycle_last_input_ts = _row_runtime_input_ts(row) or cycle_last_input_ts
                                cycle_last_prediction_ts = str(row.get("ts", "") or cycle_last_prediction_ts)
                            _persist_runtime(
                                status="LIVE_CYCLE",
                                status_reason="market_session_active",
                                market_session_active=True,
                                update_last_sample=True,
                                last_input_ts=cycle_last_input_ts,
                                last_prediction_ts=cycle_last_prediction_ts,
                            )
                        _persist_runtime(
                            status="LIVE_CYCLE",
                            status_reason="market_session_active",
                            market_session_active=True,
                            update_last_sample=True,
                            last_input_ts=cycle_last_input_ts,
                            last_prediction_ts=cycle_last_prediction_ts,
                        )
                        _refresh_latest_summaries(include_active_date=date_key, force=False)
                    else:
                        active_date = str(state.get("active_session_date", "") or "")
                        if active_date:
                            _mark_complete(active_date)
                            state["active_session_date"] = ""
                            state["completed_sessions"] = completed
                            _refresh_latest_summaries(force=True)
                        _persist_runtime(
                            status="OFFMARKET_IDLE",
                            status_reason="market_closed_idle",
                            market_session_active=False,
                            update_last_sample=False,
                        )

                    if (not unlimited_sessions) and len(completed) >= max(1, target_sessions) and not active:
                        break
                    sleep_sec = _shadow_cycle_sleep_sec(
                        elapsed_sec=(time.monotonic() - cycle_started_at),
                        poll_sec=poll_sec,
                    )
                    if sleep_sec > 0.0:
                        time.sleep(sleep_sec)
            except KeyboardInterrupt:
                _persist_runtime(
                    status="STOPPING",
                    status_reason="keyboard_interrupt",
                    market_session_active=False,
                    update_last_sample=False,
                )
                _refresh_latest_summaries(include_active_date=str(state.get("active_session_date", "") or ""), force=True)

            summary, trade_summary = _refresh_latest_summaries(force=True)
            _persist_runtime(
                status="STOPPED",
                status_reason="shadow_loop_exit",
                market_session_active=False,
                update_last_sample=False,
            )
            result = {
                "mode": "loop",
                "completed_sessions": _window_dates(),
                "summary": summary,
                "trades_summary": trade_summary,
                "runtime_v21": state.get("runtime_v21", {}),
            }
    finally:
        heartbeat_stop_event.set()
        heartbeat_thread.join(timeout=1.0)
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Shadow execution test for INTRADAY_INDEX_15M (baseline vs Micro-Alpha).")
    p.add_argument(
        "--symbols",
        type=str,
        default="NIFTY,BANKNIFTY",
        help="Comma-separated symbols for shadow comparison (example: NIFTY,BANKNIFTY).",
    )
    p.add_argument(
        "--symbol",
        type=str,
        default="",
        help="Legacy single-symbol override. If set, this wins over --symbols.",
    )
    p.add_argument(
        "--max-sessions",
        type=int,
        default=2,
        help="Number of live sessions to capture (0 = keep running continuously).",
    )
    p.add_argument("--poll-sec", type=float, default=10.0, help="Polling interval during market session.")
    p.add_argument(
        "--baseline-refresh-sec",
        type=float,
        default=90.0,
        help="Refresh baseline comparison every N seconds while challenger continues each cycle.",
    )
    p.add_argument(
        "--paper-autotrade",
        dest="paper_autotrade",
        action="store_true",
        help="Enable paper auto-trade in shadow mode (default: enabled).",
    )
    p.add_argument(
        "--no-paper-autotrade",
        dest="paper_autotrade",
        action="store_false",
        help="Disable paper auto-trade in shadow mode.",
    )
    p.set_defaults(paper_autotrade=True)
    p.add_argument(
        "--tgt1-book-frac",
        type=float,
        default=0.5,
        help="Fraction to book at TGT1 (0.1 to 0.9).",
    )
    p.add_argument(
        "--be-buffer-pct",
        type=float,
        default=0.2,
        help="Breakeven buffer percent after TGT1 hit.",
    )
    p.add_argument("--once", action="store_true", help="Run one snapshot immediately (smoke).")
    p.add_argument("--build-only", action="store_true", help="Only build challenger artifacts and shadow manifest.")
    p.add_argument("--skip-build", action="store_true", help="Skip challenger build and use existing shadow manifest.")
    p.add_argument(
        "--with-stocks-challenger",
        dest="with_stocks_challenger",
        action="store_true",
        help="Also build + route INTRADAY_STOCKS_15M challenger into shadow manifest (default: enabled).",
    )
    p.add_argument(
        "--no-stocks-challenger",
        dest="with_stocks_challenger",
        action="store_false",
        help="Keep INTRADAY_STOCKS_15M on baseline while building index challenger.",
    )
    p.set_defaults(with_stocks_challenger=True)
    p.add_argument(
        "--stocks-candidate",
        type=str,
        default="capture_weighted_lowlr",
        help="Stocks challenger candidate name from tuner grid.",
    )
    p.add_argument(
        "--stocks-holdout-days",
        type=int,
        default=2,
        help="Holdout days for stocks challenger dataset split.",
    )
    p.add_argument(
        "--runtime-config",
        type=str,
        default=str(SHADOW_RUNTIME_V21_CONFIG),
        help="Path to shadow runtime v2.1 config JSON.",
    )
    p.add_argument(
        "--runtime-v21",
        dest="runtime_v21_enabled",
        action="store_true",
        help="Force-enable runtime v2.1 overrides for challenger.",
    )
    p.add_argument(
        "--no-runtime-v21",
        dest="runtime_v21_enabled",
        action="store_false",
        help="Force-disable runtime v2.1 overrides.",
    )
    p.set_defaults(runtime_v21_enabled=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    build_report: Dict[str, Any] = {}
    if not bool(args.skip_build):
        build_report = _build_challenger_assets(
            include_stocks_challenger=bool(args.with_stocks_challenger),
            stocks_candidate_name=str(args.stocks_candidate or "capture_weighted_lowlr"),
            stocks_holdout_days=max(1, int(args.stocks_holdout_days)),
        )
    if bool(args.build_only):
        print(f"SHADOW_BUILD_REPORT={SHADOW_BUILD_REPORT_LATEST}")
        print(f"SHADOW_MANIFEST={SHADOW_MANIFEST_PATH}")
        return
    if not SHADOW_MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Shadow manifest not found at {SHADOW_MANIFEST_PATH}. Run without --skip-build first."
        )
    symbols_raw = str(args.symbol).strip() if str(args.symbol).strip() else str(args.symbols)
    symbols = _normalize_symbols(symbols_raw)
    if not symbols:
        raise ValueError("No valid symbols provided. Use --symbols NIFTY,BANKNIFTY")
    runtime_config_path = Path(str(args.runtime_config)).expanduser() if str(args.runtime_config).strip() else None
    run_report = run_shadow_loop(
        symbols=symbols,
        max_sessions=int(args.max_sessions),
        poll_sec=max(5.0, float(args.poll_sec)),
        paper_autotrade=bool(args.paper_autotrade),
        tgt1_book_frac=float(args.tgt1_book_frac),
        be_buffer_pct=float(args.be_buffer_pct),
        runtime_config_path=runtime_config_path,
        runtime_v21_enabled=args.runtime_v21_enabled,
        baseline_refresh_sec=max(0.0, float(args.baseline_refresh_sec)),
        once=bool(args.once),
    )
    final_report = {
        "generated_at": now_iso(),
        "build_report": build_report,
        "run_report": run_report,
        "runtime_v21_config_path": str(runtime_config_path) if runtime_config_path is not None else "",
        "runtime_v21_forced_enabled": (
            None if args.runtime_v21_enabled is None else bool(args.runtime_v21_enabled)
        ),
        "shadow_manifest": str(SHADOW_MANIFEST_PATH),
        "shadow_state": str(SHADOW_STATE_PATH),
        "shadow_prediction_log": str(SHADOW_PRED_LOG),
        "shadow_summary_latest": str(SHADOW_SUMMARY_LATEST),
        "shadow_trades_log": str(SHADOW_TRADES_LOG),
        "shadow_trades_summary_latest": str(SHADOW_TRADES_SUMMARY_LATEST),
    }
    out = LOGS_DIR / f"shadow_intraday_index_15m_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    _write_json(out, final_report)
    _write_json(SHADOW_SUMMARY_LATEST, _summarize_from_log(session_dates=[]))
    _write_json(SHADOW_TRADES_SUMMARY_LATEST, _summarize_trades_from_log(session_dates=[]))
    print(f"SHADOW_RUN_REPORT={out}")
    print(f"SHADOW_BUILD_REPORT={SHADOW_BUILD_REPORT_LATEST}")
    print(f"SHADOW_STATE={SHADOW_STATE_PATH}")
    print(f"SHADOW_PREDICTIONS={SHADOW_PRED_LOG}")
    print(f"SHADOW_SUMMARY={SHADOW_SUMMARY_LATEST}")
    print(f"SHADOW_TRADES={SHADOW_TRADES_LOG}")
    print(f"SHADOW_TRADES_SUMMARY={SHADOW_TRADES_SUMMARY_LATEST}")


if __name__ == "__main__":
    main()
