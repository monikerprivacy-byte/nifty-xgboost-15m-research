#!/usr/bin/env python3
"""
Observer/paper overlay for the accepted live-index core gate.

What it does:
- reads selected-side live snapshot rows from data/live_intraday_snapshots.jsonl
- applies frozen observer branches without firing any live order
- records pending intents, fills, target hits, and session exits
- simulates entry/exit slippage on paper fills

Default research branches:
- core_instant
- core_micro_confirm_15s
- core_pullback_3pct_120s
- core_pullback_5pct_120s
- tight_instant
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
LOGS_DIR = ROOT / "logs"
SNAPSHOT_LOG_PATH = DATA_DIR / "live_intraday_snapshots.jsonl"
CONFIG_PATH = DATA_DIR / "live_index_observer_overlay_config.json"
STATE_PATH = LOGS_DIR / "live_index_observer_overlay_state.json"
EVENTS_LOG_PATH = LOGS_DIR / "live_index_observer_overlay_events.jsonl"
SUMMARY_JSON_PATH = LOGS_DIR / "live_index_observer_overlay_summary_latest.json"
SUMMARY_MD_PATH = LOGS_DIR / "live_index_observer_overlay_summary_latest.md"

IST = ZoneInfo("Asia/Kolkata")


def _now_ist() -> datetime:
    return datetime.now(tz=IST)


def _now_iso() -> str:
    return _now_ist().isoformat()


def _safe_float(v: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if v is None:
            return default
        fv = float(v)
    except Exception:
        return default
    if fv != fv:
        return default
    return float(fv)


def _safe_int(v: Any, default: int = 0) -> int:
    fv = _safe_float(v)
    return int(default if fv is None else fv)


def _to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, (int, float)):
        return bool(v)
    txt = str(v or "").strip().lower()
    return txt in {"1", "true", "yes", "y", "on"}


def _parse_iso_dt(value: Any) -> Optional[datetime]:
    txt = str(value or "").strip()
    if not txt:
        return None
    try:
        dt = datetime.fromisoformat(txt)
    except Exception:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    return str(obj)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=_json_safe), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=_json_safe) + "\n")


def _read_json(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if not path.exists():
        return json.loads(json.dumps(default))
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return json.loads(json.dumps(default))
    return loaded if isinstance(loaded, dict) else json.loads(json.dumps(default))


def _median(values: Iterable[Optional[float]]) -> Optional[float]:
    nums = sorted(float(v) for v in values if v is not None)
    if not nums:
        return None
    return float(nums[len(nums) // 2])


def _session_time_ok(dt: datetime, start_txt: str, end_txt: str) -> bool:
    s_hour, s_min = [int(x) for x in str(start_txt).split(":", 1)]
    e_hour, e_min = [int(x) for x in str(end_txt).split(":", 1)]
    cur = dt.timetz().replace(tzinfo=None)
    start = dt_time(hour=s_hour, minute=s_min)
    end = dt_time(hour=e_hour, minute=e_min)
    return start <= cur <= end


def _default_config() -> Dict[str, Any]:
    return {
        "version": "v1",
        "symbols": ["NIFTY"],
        "max_filled_trades_per_branch_symbol_day": 1,
        "entry_fill": {
            "slippage_pct": 0.15,
            "spread_half_pct": 0.05,
        },
        "exit_fill": {
            "slippage_pct": 0.15,
            "spread_half_pct": 0.05,
        },
        "paper_policy": {
            "tgt1_book_frac": 0.50,
        },
        "gate_profiles": {
            "core": {
                "min_confidence_pct": 35.0,
                "window_start": "09:15",
                "window_end": "12:00",
                "max_signal_refresh_age_sec": 0.0,
                "max_same_contract_refresh_count": 0,
                "require_auto_quality_pass": True,
            },
            "tight": {
                "min_confidence_pct": 40.0,
                "window_start": "09:15",
                "window_end": "10:30",
                "max_signal_refresh_age_sec": None,
                "max_same_contract_refresh_count": 1,
                "require_auto_quality_pass": True,
            },
        },
        "branches": [
            {
                "name": "core_instant",
                "gate_profile": "core",
                "entry_mode": "instant",
            },
            {
                "name": "core_micro_confirm_15s",
                "gate_profile": "core",
                "entry_mode": "micro_confirm",
                "confirm_sec": 15,
            },
            {
                "name": "core_pullback_3pct_120s",
                "gate_profile": "core",
                "entry_mode": "pullback",
                "pullback_pct": 3.0,
                "ttl_sec": 120,
            },
            {
                "name": "core_pullback_5pct_120s",
                "gate_profile": "core",
                "entry_mode": "pullback",
                "pullback_pct": 5.0,
                "ttl_sec": 120,
            },
            {
                "name": "tight_instant",
                "gate_profile": "tight",
                "entry_mode": "instant",
            },
        ],
    }


def _load_config(path: Path) -> Dict[str, Any]:
    cfg = _default_config()
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                merged = dict(cfg)
                merged.update(loaded)
                cfg = merged
        except Exception:
            pass
    cfg["symbols"] = [str(x).upper().strip() for x in list(cfg.get("symbols") or []) if str(x).strip()]
    cfg["gate_profiles"] = dict(cfg.get("gate_profiles") or {})
    cfg["branches"] = [dict(x) for x in list(cfg.get("branches") or []) if isinstance(x, dict)]
    return cfg


def _default_state() -> Dict[str, Any]:
    return {
        "version": "v1",
        "snapshot_path": str(SNAPSHOT_LOG_PATH),
        "snapshot_inode": 0,
        "snapshot_offset": 0,
        "last_processed_ts": "",
        "current_session_date": "",
        "pending_intents": {},
        "open_positions": {},
        "closed_trades": [],
        "intent_history": [],
        "branch_day_fill_counts": {},
    }


def _contract_key(row: Dict[str, Any]) -> str:
    txt = str(row.get("selected_contract_key") or "").strip()
    if txt:
        return txt
    symbol = str(row.get("symbol") or "").upper().strip()
    side = str(row.get("option_type") or row.get("side") or "").upper().strip()
    expiry = str(row.get("expiry_date") or "").strip()
    strike = _safe_float(row.get("strike"))
    if symbol and side and expiry and strike is not None:
        return f"{symbol}|{side}|{expiry}|{float(strike):g}"
    return ""


def _gate_match(row: Dict[str, Any], gate: Dict[str, Any], symbols: List[str]) -> bool:
    dt = _parse_iso_dt(row.get("ts_iso"))
    if dt is None:
        return False
    symbol = str(row.get("symbol") or "").upper().strip()
    option_type = str(row.get("option_type") or row.get("side") or "").upper().strip()
    selected_side = str(row.get("selected_side") or "").upper().strip()
    if symbol not in set(symbols):
        return False
    if option_type not in {"CE", "PE"}:
        return False
    if selected_side and option_type != selected_side:
        return False
    if not _session_time_ok(dt, str(gate.get("window_start") or "09:15"), str(gate.get("window_end") or "12:00")):
        return False
    conf = _safe_float(row.get("confidence_pct"), 0.0) or 0.0
    if conf < float(_safe_float(gate.get("min_confidence_pct"), 0.0) or 0.0):
        return False
    max_refresh = _safe_float(gate.get("max_signal_refresh_age_sec"))
    if max_refresh is not None:
        refresh = _safe_float(row.get("signal_refresh_age_sec"))
        if refresh is None or refresh > float(max_refresh):
            return False
    max_same = gate.get("max_same_contract_refresh_count")
    if max_same is not None:
        same_cnt = _safe_int(row.get("same_contract_refresh_count"), 10**6)
        if same_cnt > int(max_same):
            return False
    if _to_bool(gate.get("require_auto_quality_pass")) and not _to_bool(row.get("auto_quality_pass")):
        return False
    if _safe_float(row.get("current_price"), 0.0) is None or (_safe_float(row.get("current_price"), 0.0) or 0.0) <= 0.0:
        return False
    return True


def _buy_exec_price(row: Dict[str, Any], fill_cfg: Dict[str, Any]) -> Optional[float]:
    slippage_pct = float(_safe_float(fill_cfg.get("slippage_pct"), 0.15) or 0.15)
    spread_half_pct = float(_safe_float(fill_cfg.get("spread_half_pct"), 0.05) or 0.05)
    ask = _safe_float(row.get("contract_ask_price"))
    quote = _safe_float(row.get("current_price"))
    if ask is not None and ask > 0:
        return round(float(ask) * (1.0 + slippage_pct / 100.0), 4)
    if quote is not None and quote > 0:
        return round(float(quote) * (1.0 + (slippage_pct + spread_half_pct) / 100.0), 4)
    return None


def _sell_exec_price(row: Dict[str, Any], fill_cfg: Dict[str, Any]) -> Optional[float]:
    slippage_pct = float(_safe_float(fill_cfg.get("slippage_pct"), 0.15) or 0.15)
    spread_half_pct = float(_safe_float(fill_cfg.get("spread_half_pct"), 0.05) or 0.05)
    bid = _safe_float(row.get("contract_bid_price"))
    quote = _safe_float(row.get("current_price"))
    if bid is not None and bid > 0:
        return round(max(0.01, float(bid) * (1.0 - slippage_pct / 100.0)), 4)
    if quote is not None and quote > 0:
        return round(max(0.01, float(quote) * (1.0 - (slippage_pct + spread_half_pct) / 100.0)), 4)
    return None


def _branch_day_key(branch_name: str, symbol: str, session_date: str) -> str:
    return f"{session_date}|{branch_name}|{symbol}"


def _event_base(now_dt: datetime, event: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    row = {
        "ts": now_dt.isoformat(),
        "session_date": str(payload.get("session_date") or now_dt.date().isoformat()),
        "event": str(event).upper(),
        "branch_name": str(payload.get("branch_name") or ""),
        "gate_profile": str(payload.get("gate_profile") or ""),
        "symbol": str(payload.get("symbol") or ""),
        "option_type": str(payload.get("option_type") or ""),
        "contract_key": str(payload.get("contract_key") or ""),
    }
    row.update(payload)
    return row


def _new_intent(now_dt: datetime, row: Dict[str, Any], branch: Dict[str, Any], gate_profile: str) -> Dict[str, Any]:
    quote = float(_safe_float(row.get("current_price"), 0.0) or 0.0)
    ttl_sec = _safe_float(branch.get("ttl_sec"))
    confirm_sec = _safe_float(branch.get("confirm_sec"))
    expiry_sec = ttl_sec if ttl_sec is not None else confirm_sec
    if expiry_sec is None:
        expiry_sec = 15.0
    contract_key = _contract_key(row)
    return {
        "id": f"{branch['name']}|{row.get('symbol')}|{row.get('option_type')}|{now_dt.strftime('%Y%m%d_%H%M%S_%f')}",
        "status": "PENDING",
        "created_at": now_dt.isoformat(),
        "expires_at": (now_dt + timedelta(seconds=float(expiry_sec))).isoformat(),
        "session_date": str(now_dt.date().isoformat()),
        "branch_name": str(branch["name"]),
        "gate_profile": str(gate_profile),
        "entry_mode": str(branch.get("entry_mode") or ""),
        "symbol": str(row.get("symbol") or "").upper().strip(),
        "option_type": str(row.get("option_type") or "").upper().strip(),
        "strike": _safe_float(row.get("strike")),
        "expiry_date": str(row.get("expiry_date") or "").strip(),
        "contract_key": contract_key,
        "reference_quote": float(quote),
        "min_quote_seen": float(quote),
        "max_quote_seen": float(quote),
        "pullback_pct": _safe_float(branch.get("pullback_pct")),
        "pullback_trigger_quote": round(float(quote) * (1.0 - float(_safe_float(branch.get("pullback_pct"), 0.0) or 0.0) / 100.0), 4)
        if _safe_float(branch.get("pullback_pct")) is not None
        else None,
        "signal_refresh_age_sec": _safe_float(row.get("signal_refresh_age_sec")),
        "same_contract_refresh_count": _safe_int(row.get("same_contract_refresh_count"), 0),
        "confidence_pct": _safe_float(row.get("confidence_pct")),
    }


def _open_position(
    now_dt: datetime,
    row: Dict[str, Any],
    branch: Dict[str, Any],
    gate_profile: str,
    cfg: Dict[str, Any],
    *,
    intent: Optional[Dict[str, Any]],
    fill_reason: str,
) -> Optional[Dict[str, Any]]:
    entry_quote = _safe_float(row.get("current_price"))
    entry_exec = _buy_exec_price(row, dict(cfg.get("entry_fill") or {}))
    if entry_quote is None or entry_quote <= 0 or entry_exec is None or entry_exec <= 0:
        return None
    contract_key = _contract_key(row)
    tgt1_book_frac = float(_safe_float(((cfg.get("paper_policy") or {}).get("tgt1_book_frac")), 0.5) or 0.5)
    slippage_cost = max(0.0, float(entry_exec) - float(entry_quote))
    pos = {
        "id": f"{branch['name']}|{row.get('symbol')}|{row.get('option_type')}|{now_dt.strftime('%Y%m%d_%H%M%S_%f')}",
        "status": "OPEN",
        "session_date": str(now_dt.date().isoformat()),
        "branch_name": str(branch["name"]),
        "gate_profile": str(gate_profile),
        "entry_mode": str(branch.get("entry_mode") or ""),
        "fill_reason": str(fill_reason),
        "intent_id": str((intent or {}).get("id") or ""),
        "symbol": str(row.get("symbol") or "").upper().strip(),
        "option_type": str(row.get("option_type") or "").upper().strip(),
        "strike": _safe_float(row.get("strike")),
        "expiry_date": str(row.get("expiry_date") or "").strip(),
        "contract_key": contract_key,
        "entry_ts": now_dt.isoformat(),
        "entry_quote": float(entry_quote),
        "entry_exec": float(entry_exec),
        "entry_confidence_pct": _safe_float(row.get("confidence_pct")),
        "entry_signal_refresh_age_sec": _safe_float(row.get("signal_refresh_age_sec")),
        "entry_same_contract_refresh_count": _safe_int(row.get("same_contract_refresh_count"), 0),
        "contract_reality_grade": str(row.get("contract_reality_grade") or ""),
        "contract_source": str(row.get("contract_source") or ""),
        "entry_slippage_spread_cost_points": round(float(slippage_cost), 4),
        "remaining_qty_frac": 1.0,
        "tgt1_book_frac": float(max(0.1, min(0.9, tgt1_book_frac))),
        "realized_pnl_points_net": 0.0,
        "high_quote": float(entry_quote),
        "low_quote": float(entry_quote),
        "last_quote": float(entry_quote),
        "last_exit_exec": float(_sell_exec_price(row, dict(cfg.get("exit_fill") or {})) or entry_quote),
        "last_ts": now_dt.isoformat(),
        "hit_1p5x_raw": False,
        "hit_2p0x_raw": False,
        "hit_1p5x_ts": "",
        "hit_2p0x_ts": "",
        "minutes_to_fill": round((now_dt - _parse_iso_dt((intent or {}).get("created_at") or now_dt.isoformat())).total_seconds() / 60.0, 4)
        if intent
        else 0.0,
        "minutes_to_1p5x_raw": None,
        "minutes_to_2p0x_raw": None,
        "mae_before_1p5x_raw_pct": None,
        "max_ret_raw_pct": 0.0,
        "close_reason": "",
        "closed_at": "",
        "exit_quote": None,
        "exit_exec": None,
        "final_pnl_points_net": None,
    }
    return pos


def _close_position(
    now_dt: datetime,
    pos: Dict[str, Any],
    row: Optional[Dict[str, Any]],
    cfg: Dict[str, Any],
    *,
    reason: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    out = dict(pos)
    quote = _safe_float((row or {}).get("current_price"), _safe_float(out.get("last_quote"), 0.0) or 0.0) or 0.0
    if row is not None:
        exit_exec = _sell_exec_price(row, dict(cfg.get("exit_fill") or {}))
    else:
        spread_half_pct = float(_safe_float(((cfg.get("exit_fill") or {}).get("spread_half_pct")), 0.05) or 0.05)
        slippage_pct = float(_safe_float(((cfg.get("exit_fill") or {}).get("slippage_pct")), 0.15) or 0.15)
        exit_exec = round(max(0.01, float(quote) * (1.0 - (spread_half_pct + slippage_pct) / 100.0)), 4) if quote > 0 else None
    if exit_exec is None or exit_exec <= 0:
        exit_exec = max(0.01, float(_safe_float(out.get("last_exit_exec"), 0.01) or 0.01))
    rem = float(_safe_float(out.get("remaining_qty_frac"), 0.0) or 0.0)
    entry_exec = float(_safe_float(out.get("entry_exec"), 0.0) or 0.0)
    realized = float(_safe_float(out.get("realized_pnl_points_net"), 0.0) or 0.0)
    if rem > 0 and entry_exec > 0:
        realized += (float(exit_exec) - entry_exec) * rem
    out["remaining_qty_frac"] = 0.0
    out["status"] = "CLOSED"
    out["closed_at"] = now_dt.isoformat()
    out["close_reason"] = str(reason)
    out["exit_quote"] = float(quote)
    out["exit_exec"] = float(exit_exec)
    out["final_pnl_points_net"] = round(float(realized), 4)
    event = _event_base(
        now_dt,
        "EXIT",
        {
            "trade_id": out.get("id"),
            "branch_name": out.get("branch_name"),
            "gate_profile": out.get("gate_profile"),
            "symbol": out.get("symbol"),
            "option_type": out.get("option_type"),
            "contract_key": out.get("contract_key"),
            "session_date": out.get("session_date"),
            "reason": str(reason),
            "entry_quote": out.get("entry_quote"),
            "entry_exec": out.get("entry_exec"),
            "exit_quote": out.get("exit_quote"),
            "exit_exec": out.get("exit_exec"),
            "hit_1p5x_raw": bool(out.get("hit_1p5x_raw", False)),
            "hit_2p0x_raw": bool(out.get("hit_2p0x_raw", False)),
            "minutes_to_1p5x_raw": out.get("minutes_to_1p5x_raw"),
            "mae_before_1p5x_raw_pct": out.get("mae_before_1p5x_raw_pct"),
            "final_pnl_points_net": out.get("final_pnl_points_net"),
        },
    )
    return out, event


def _update_position(now_dt: datetime, pos: Dict[str, Any], row: Dict[str, Any], cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]], bool]:
    out = dict(pos)
    events: List[Dict[str, Any]] = []
    quote = _safe_float(row.get("current_price"))
    if quote is None or quote <= 0:
        return out, events, False
    out["last_quote"] = float(quote)
    out["last_exit_exec"] = float(_sell_exec_price(row, dict(cfg.get("exit_fill") or {})) or quote)
    out["last_ts"] = now_dt.isoformat()
    out["high_quote"] = max(float(_safe_float(out.get("high_quote"), quote) or quote), float(quote))
    out["low_quote"] = min(float(_safe_float(out.get("low_quote"), quote) or quote), float(quote))
    entry_quote = float(_safe_float(out.get("entry_quote"), 0.0) or 0.0)
    if entry_quote > 0:
        out["max_ret_raw_pct"] = round(((float(out["high_quote"]) / entry_quote) - 1.0) * 100.0, 4)
    if not bool(out.get("hit_1p5x_raw", False)):
        min_quote = float(_safe_float(out.get("low_quote"), quote) or quote)
        if entry_quote > 0:
            out["mae_before_1p5x_raw_pct"] = round(((min_quote / entry_quote) - 1.0) * 100.0, 4)
    if entry_quote > 0 and (not bool(out.get("hit_1p5x_raw", False))) and float(quote) >= (entry_quote * 1.5):
        out["hit_1p5x_raw"] = True
        out["hit_1p5x_ts"] = now_dt.isoformat()
        out["minutes_to_1p5x_raw"] = round(
            (now_dt - (_parse_iso_dt(out.get("entry_ts")) or now_dt)).total_seconds() / 60.0,
            4,
        )
        book_frac = float(_safe_float(out.get("tgt1_book_frac"), 0.5) or 0.5)
        rem = float(_safe_float(out.get("remaining_qty_frac"), 0.0) or 0.0)
        exit_exec = _sell_exec_price(row, dict(cfg.get("exit_fill") or {}))
        if exit_exec is not None and exit_exec > 0 and rem > 0:
            book_qty = max(0.0, min(rem, rem * book_frac))
            out["remaining_qty_frac"] = round(max(0.0, rem - book_qty), 6)
            out["realized_pnl_points_net"] = round(
                float(_safe_float(out.get("realized_pnl_points_net"), 0.0) or 0.0)
                + (float(exit_exec) - float(_safe_float(out.get("entry_exec"), 0.0) or 0.0)) * book_qty,
                4,
            )
        events.append(
            _event_base(
                now_dt,
                "TARGET1_HIT",
                {
                    "trade_id": out.get("id"),
                    "branch_name": out.get("branch_name"),
                    "gate_profile": out.get("gate_profile"),
                    "symbol": out.get("symbol"),
                    "option_type": out.get("option_type"),
                    "contract_key": out.get("contract_key"),
                    "session_date": out.get("session_date"),
                    "entry_quote": out.get("entry_quote"),
                    "mark_quote": float(quote),
                    "minutes_to_1p5x_raw": out.get("minutes_to_1p5x_raw"),
                    "mae_before_1p5x_raw_pct": out.get("mae_before_1p5x_raw_pct"),
                    "remaining_qty_frac": out.get("remaining_qty_frac"),
                },
            )
        )
    if entry_quote > 0 and (not bool(out.get("hit_2p0x_raw", False))) and float(quote) >= (entry_quote * 2.0):
        out["hit_2p0x_raw"] = True
        out["hit_2p0x_ts"] = now_dt.isoformat()
        out["minutes_to_2p0x_raw"] = round(
            (now_dt - (_parse_iso_dt(out.get("entry_ts")) or now_dt)).total_seconds() / 60.0,
            4,
        )
        closed_pos, exit_event = _close_position(now_dt, out, row, cfg, reason="TARGET2_HIT")
        events.append(
            _event_base(
                now_dt,
                "TARGET2_HIT",
                {
                    "trade_id": closed_pos.get("id"),
                    "branch_name": closed_pos.get("branch_name"),
                    "gate_profile": closed_pos.get("gate_profile"),
                    "symbol": closed_pos.get("symbol"),
                    "option_type": closed_pos.get("option_type"),
                    "contract_key": closed_pos.get("contract_key"),
                    "session_date": closed_pos.get("session_date"),
                    "entry_quote": closed_pos.get("entry_quote"),
                    "mark_quote": float(quote),
                    "minutes_to_2p0x_raw": closed_pos.get("minutes_to_2p0x_raw"),
                },
            )
        )
        events.append(exit_event)
        return closed_pos, events, True
    return out, events, False


def _expire_intent(now_dt: datetime, intent: Dict[str, Any], *, reason: str) -> Dict[str, Any]:
    out = dict(intent)
    out["status"] = "EXPIRED" if str(reason).upper().startswith("EXPIRE") else "CANCELLED"
    out["closed_at"] = now_dt.isoformat()
    out["close_reason"] = str(reason)
    ref = float(_safe_float(out.get("reference_quote"), 0.0) or 0.0)
    max_seen = float(_safe_float(out.get("max_quote_seen"), 0.0) or 0.0)
    out["missed_fast_winner"] = bool(ref > 0 and max_seen >= (ref * 1.5))
    return out


def _process_pending_intents(
    now_dt: datetime,
    row: Dict[str, Any],
    state: Dict[str, Any],
    cfg: Dict[str, Any],
    gate_profiles: Dict[str, Dict[str, Any]],
    branches_by_name: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    symbol = str(row.get("symbol") or "").upper().strip()
    option_type = str(row.get("option_type") or "").upper().strip()
    contract_key = _contract_key(row)
    emitted: List[Dict[str, Any]] = []
    pending = dict(state.get("pending_intents") or {})
    for intent_id, intent in list(pending.items()):
        if str(intent.get("symbol") or "") != symbol:
            continue
        branch_name = str(intent.get("branch_name") or "")
        branch = branches_by_name.get(branch_name) or {}
        gate_profile_name = str(intent.get("gate_profile") or "")
        gate_profile = gate_profiles.get(gate_profile_name) or {}
        expires_at = _parse_iso_dt(intent.get("expires_at"))
        same_contract = str(intent.get("contract_key") or "") == contract_key and str(intent.get("option_type") or "") == option_type
        if same_contract:
            quote = float(_safe_float(row.get("current_price"), 0.0) or 0.0)
            if quote > 0:
                intent["min_quote_seen"] = min(float(_safe_float(intent.get("min_quote_seen"), quote) or quote), quote)
                intent["max_quote_seen"] = max(float(_safe_float(intent.get("max_quote_seen"), quote) or quote), quote)
        if expires_at is not None and now_dt > expires_at:
            closed = _expire_intent(now_dt, intent, reason="EXPIRE_TIMEOUT")
            state["pending_intents"].pop(intent_id, None)
            state["intent_history"].append(closed)
            emitted.append(_event_base(now_dt, "INTENT_EXPIRE", closed))
            if bool(closed.get("missed_fast_winner")):
                emitted.append(_event_base(now_dt, "MISSED_FAST_WINNER", closed))
            continue
        if str(intent.get("session_date") or "") != str(now_dt.date().isoformat()):
            closed = _expire_intent(now_dt, intent, reason="CANCEL_SESSION_SHIFT")
            state["pending_intents"].pop(intent_id, None)
            state["intent_history"].append(closed)
            emitted.append(_event_base(now_dt, "INTENT_CANCEL", closed))
            if bool(closed.get("missed_fast_winner")):
                emitted.append(_event_base(now_dt, "MISSED_FAST_WINNER", closed))
            continue
        if not same_contract:
            closed = _expire_intent(now_dt, intent, reason="CANCEL_CONTRACT_SHIFT")
            state["pending_intents"].pop(intent_id, None)
            state["intent_history"].append(closed)
            emitted.append(_event_base(now_dt, "INTENT_CANCEL", closed))
            if bool(closed.get("missed_fast_winner")):
                emitted.append(_event_base(now_dt, "MISSED_FAST_WINNER", closed))
            continue
        if not _gate_match(row, gate_profile, list(cfg.get("symbols") or [])):
            continue
        entry_mode = str(branch.get("entry_mode") or "")
        should_fill = False
        if entry_mode == "micro_confirm":
            created_at = _parse_iso_dt(intent.get("created_at"))
            should_fill = created_at is not None and now_dt > created_at
        elif entry_mode == "pullback":
            trigger_quote = float(_safe_float(intent.get("pullback_trigger_quote"), 0.0) or 0.0)
            quote = float(_safe_float(row.get("current_price"), 0.0) or 0.0)
            should_fill = trigger_quote > 0 and quote > 0 and quote <= trigger_quote
        else:
            should_fill = False
        if not should_fill:
            continue
        max_fill_markup_pct = _safe_float(branch.get("max_fill_markup_pct"))
        if max_fill_markup_pct is not None:
            current_quote = float(_safe_float(row.get("current_price"), 0.0) or 0.0)
            reference_quote = float(_safe_float(intent.get("reference_quote"), 0.0) or 0.0)
            if (
                current_quote > 0.0
                and reference_quote > 0.0
                and current_quote > (reference_quote * (1.0 + float(max_fill_markup_pct) / 100.0))
            ):
                continue
        pos = _open_position(now_dt, row, branch, gate_profile_name, cfg, intent=intent, fill_reason="INTENT_FILLED")
        if pos is None:
            continue
        state["pending_intents"].pop(intent_id, None)
        intent["status"] = "FILLED"
        intent["filled_at"] = now_dt.isoformat()
        intent["filled_trade_id"] = str(pos.get("id") or "")
        state["intent_history"].append(intent)
        pos_key = str(pos["id"])
        state["open_positions"][pos_key] = pos
        fill_day_key = _branch_day_key(branch_name, symbol, str(now_dt.date().isoformat()))
        state["branch_day_fill_counts"][fill_day_key] = int(state["branch_day_fill_counts"].get(fill_day_key, 0) or 0) + 1
        emitted.append(_event_base(now_dt, "INTENT_FILL", {**intent, "trade_id": pos.get("id")}))
        emitted.append(
            _event_base(
                now_dt,
                "ENTRY",
                {
                    "trade_id": pos.get("id"),
                    "branch_name": pos.get("branch_name"),
                    "gate_profile": pos.get("gate_profile"),
                    "symbol": pos.get("symbol"),
                    "option_type": pos.get("option_type"),
                    "contract_key": pos.get("contract_key"),
                    "session_date": pos.get("session_date"),
                    "entry_quote": pos.get("entry_quote"),
                    "entry_exec": pos.get("entry_exec"),
                    "minutes_to_fill": pos.get("minutes_to_fill"),
                    "fill_reason": pos.get("fill_reason"),
                },
            )
        )
    return emitted


def _process_open_positions(
    now_dt: datetime,
    row: Dict[str, Any],
    state: Dict[str, Any],
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    symbol = str(row.get("symbol") or "").upper().strip()
    option_type = str(row.get("option_type") or "").upper().strip()
    contract_key = _contract_key(row)
    emitted: List[Dict[str, Any]] = []
    for pos_id, pos in list((state.get("open_positions") or {}).items()):
        if str(pos.get("symbol") or "") != symbol:
            continue
        if str(pos.get("session_date") or "") != str(now_dt.date().isoformat()):
            continue
        same_contract = str(pos.get("contract_key") or "") == contract_key and str(pos.get("option_type") or "") == option_type
        if same_contract:
            updated, events, closed = _update_position(now_dt, pos, row, cfg)
            if closed:
                state["open_positions"].pop(pos_id, None)
                state["closed_trades"].append(updated)
            else:
                state["open_positions"][pos_id] = updated
            emitted.extend(events)
            continue
        closed_pos, exit_event = _close_position(now_dt, pos, None, cfg, reason="CONTRACT_SHIFT_UNTRACKED")
        state["open_positions"].pop(pos_id, None)
        state["closed_trades"].append(closed_pos)
        emitted.append(exit_event)
    return emitted


def _maybe_create_branch_entry(
    now_dt: datetime,
    row: Dict[str, Any],
    state: Dict[str, Any],
    cfg: Dict[str, Any],
    branch: Dict[str, Any],
    gate_profile_name: str,
    gate_profile: Dict[str, Any],
) -> List[Dict[str, Any]]:
    symbol = str(row.get("symbol") or "").upper().strip()
    session_date = str(now_dt.date().isoformat())
    branch_name = str(branch.get("name") or "")
    branch_day_key = _branch_day_key(branch_name, symbol, session_date)
    max_fills = int(_safe_int(cfg.get("max_filled_trades_per_branch_symbol_day"), 1))
    if int(state["branch_day_fill_counts"].get(branch_day_key, 0) or 0) >= max_fills:
        return []
    for pos in (state.get("open_positions") or {}).values():
        if str(pos.get("branch_name") or "") == branch_name and str(pos.get("symbol") or "") == symbol and str(pos.get("session_date") or "") == session_date:
            return []
    for intent in (state.get("pending_intents") or {}).values():
        if str(intent.get("branch_name") or "") == branch_name and str(intent.get("symbol") or "") == symbol and str(intent.get("session_date") or "") == session_date:
            return []
    if not _gate_match(row, gate_profile, list(cfg.get("symbols") or [])):
        return []
    emitted: List[Dict[str, Any]] = []
    mode = str(branch.get("entry_mode") or "")
    if mode == "instant":
        pos = _open_position(now_dt, row, branch, gate_profile_name, cfg, intent=None, fill_reason="INSTANT")
        if pos is None:
            return []
        state["open_positions"][str(pos["id"])] = pos
        state["branch_day_fill_counts"][branch_day_key] = int(state["branch_day_fill_counts"].get(branch_day_key, 0) or 0) + 1
        emitted.append(
            _event_base(
                now_dt,
                "ENTRY",
                {
                    "trade_id": pos.get("id"),
                    "branch_name": pos.get("branch_name"),
                    "gate_profile": pos.get("gate_profile"),
                    "symbol": pos.get("symbol"),
                    "option_type": pos.get("option_type"),
                    "contract_key": pos.get("contract_key"),
                    "session_date": pos.get("session_date"),
                    "entry_quote": pos.get("entry_quote"),
                    "entry_exec": pos.get("entry_exec"),
                    "minutes_to_fill": 0.0,
                    "fill_reason": pos.get("fill_reason"),
                },
            )
        )
        return emitted
    intent = _new_intent(now_dt, row, branch, gate_profile_name)
    state["pending_intents"][str(intent["id"])] = intent
    emitted.append(_event_base(now_dt, "INTENT_CREATE", intent))
    return emitted


def _close_all_open_positions(
    now_dt: datetime,
    state: Dict[str, Any],
    cfg: Dict[str, Any],
    *,
    reason: str,
) -> List[Dict[str, Any]]:
    emitted: List[Dict[str, Any]] = []
    for pos_id, pos in list((state.get("open_positions") or {}).items()):
        closed_pos, exit_event = _close_position(now_dt, pos, None, cfg, reason=reason)
        state["open_positions"].pop(pos_id, None)
        state["closed_trades"].append(closed_pos)
        emitted.append(exit_event)
    return emitted


def _expire_all_pending(
    now_dt: datetime,
    state: Dict[str, Any],
    *,
    reason: str,
) -> List[Dict[str, Any]]:
    emitted: List[Dict[str, Any]] = []
    for intent_id, intent in list((state.get("pending_intents") or {}).items()):
        closed = _expire_intent(now_dt, intent, reason=reason)
        state["pending_intents"].pop(intent_id, None)
        state["intent_history"].append(closed)
        emitted.append(_event_base(now_dt, "INTENT_CANCEL", closed))
        if bool(closed.get("missed_fast_winner")):
            emitted.append(_event_base(now_dt, "MISSED_FAST_WINNER", closed))
    return emitted


def _summarize_branch(
    branch_name: str,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    intents = [x for x in list(state.get("intent_history") or []) if str(x.get("branch_name") or "") == branch_name]
    open_positions = [x for x in list((state.get("open_positions") or {}).values()) if str(x.get("branch_name") or "") == branch_name]
    closed = [x for x in list(state.get("closed_trades") or []) if str(x.get("branch_name") or "") == branch_name]
    executed = closed + open_positions
    hit15 = sum(1 for x in executed if bool(x.get("hit_1p5x_raw", False)))
    hit20 = sum(1 for x in executed if bool(x.get("hit_2p0x_raw", False)))
    fill_minutes = [_safe_float(x.get("minutes_to_fill")) for x in executed]
    t1_minutes = [_safe_float(x.get("minutes_to_1p5x_raw")) for x in executed]
    mae15 = [_safe_float(x.get("mae_before_1p5x_raw_pct")) for x in executed]
    final_pnl = [_safe_float(x.get("final_pnl_points_net")) for x in closed]
    out = {
        "intents_created": int(len(intents)),
        "intents_filled": int(sum(1 for x in intents if str(x.get("status") or "") == "FILLED")),
        "intents_expired_or_cancelled": int(sum(1 for x in intents if str(x.get("status") or "") in {"EXPIRED", "CANCELLED"})),
        "missed_fast_winner_count": int(sum(1 for x in intents if bool(x.get("missed_fast_winner", False)))),
        "executed_trades": int(len(executed)),
        "closed_trades": int(len(closed)),
        "open_trades": int(len(open_positions)),
        "hit_1p5x_trades": int(hit15),
        "hit_2p0x_trades": int(hit20),
        "hit_rate_1p5x": round(hit15 / max(1, len(executed)), 4) if executed else None,
        "hit_rate_2p0x": round(hit20 / max(1, len(executed)), 4) if executed else None,
        "median_minutes_to_fill": _median(fill_minutes),
        "median_minutes_to_1p5x_raw": _median(t1_minutes),
        "mae_before_1p5x_raw_median_pct": _median(mae15),
        "total_final_pnl_points_net": round(sum(float(x) for x in final_pnl if x is not None), 4) if final_pnl else 0.0,
        "avg_final_pnl_points_net": round(sum(float(x) for x in final_pnl if x is not None) / max(1, len(final_pnl)), 4) if final_pnl else None,
    }
    return out


def _summary_payload(cfg: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    branches = [str(x.get("name") or "") for x in list(cfg.get("branches") or []) if str(x.get("name") or "")]
    return {
        "generated_at": _now_iso(),
        "task": "Observer/paper overlay summary for the accepted live-index core gate branches.",
        "config_path": str(CONFIG_PATH),
        "snapshot_log": str(SNAPSHOT_LOG_PATH),
        "last_processed_ts": str(state.get("last_processed_ts") or ""),
        "current_session_date": str(state.get("current_session_date") or ""),
        "branch_summaries": {name: _summarize_branch(name, state) for name in branches},
    }


def _summary_markdown(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Live Index Observer Overlay Summary")
    lines.append("")
    lines.append(f"- Generated: `{summary.get('generated_at')}`")
    lines.append(f"- Last Processed TS: `{summary.get('last_processed_ts')}`")
    lines.append(f"- Current Session Date: `{summary.get('current_session_date')}`")
    lines.append("")
    for branch_name, payload in (summary.get("branch_summaries") or {}).items():
        lines.append(f"## {branch_name}")
        lines.append(
            f"- intents=`{payload.get('intents_created')}` filled=`{payload.get('intents_filled')}` "
            f"expired_or_cancelled=`{payload.get('intents_expired_or_cancelled')}` "
            f"missed_fast_winner=`{payload.get('missed_fast_winner_count')}`"
        )
        lines.append(
            f"- executed=`{payload.get('executed_trades')}` closed=`{payload.get('closed_trades')}` "
            f"open=`{payload.get('open_trades')}` 1.5x=`{payload.get('hit_rate_1p5x')}` "
            f"2.0x=`{payload.get('hit_rate_2p0x')}`"
        )
        lines.append(
            f"- med_fill_min=`{payload.get('median_minutes_to_fill')}` "
            f"med_1.5x_min=`{payload.get('median_minutes_to_1p5x_raw')}` "
            f"med_mae_before_1.5x=`{payload.get('mae_before_1p5x_raw_median_pct')}` "
            f"net_pnl_pts=`{payload.get('total_final_pnl_points_net')}`"
        )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _flush_summary(cfg: Dict[str, Any], state: Dict[str, Any]) -> None:
    summary = _summary_payload(cfg, state)
    _write_json(SUMMARY_JSON_PATH, summary)
    SUMMARY_MD_PATH.write_text(_summary_markdown(summary), encoding="utf-8")


def _handle_row(
    now_dt: datetime,
    row: Dict[str, Any],
    state: Dict[str, Any],
    cfg: Dict[str, Any],
    gate_profiles: Dict[str, Dict[str, Any]],
    branches_by_name: Dict[str, Dict[str, Any]],
) -> None:
    session_date = str(now_dt.date().isoformat())
    prev_session = str(state.get("current_session_date") or "")
    if prev_session and prev_session != session_date:
        for ev in _close_all_open_positions(now_dt, state, cfg, reason="SESSION_END_CLOSE"):
            _append_jsonl(EVENTS_LOG_PATH, ev)
        for ev in _expire_all_pending(now_dt, state, reason="CANCEL_SESSION_END"):
            _append_jsonl(EVENTS_LOG_PATH, ev)
    state["current_session_date"] = session_date
    for ev in _process_pending_intents(now_dt, row, state, cfg, gate_profiles, branches_by_name):
        _append_jsonl(EVENTS_LOG_PATH, ev)
    for ev in _process_open_positions(now_dt, row, state, cfg):
        _append_jsonl(EVENTS_LOG_PATH, ev)
    for branch in list(cfg.get("branches") or []):
        branch_name = str(branch.get("name") or "")
        gate_profile_name = str(branch.get("gate_profile") or "")
        gate_profile = gate_profiles.get(gate_profile_name) or {}
        for ev in _maybe_create_branch_entry(now_dt, row, state, cfg, branch, gate_profile_name, gate_profile):
            _append_jsonl(EVENTS_LOG_PATH, ev)
    state["last_processed_ts"] = now_dt.isoformat()


def _iter_jsonl(
    path: Path,
    *,
    follow: bool,
    from_start: bool,
    session_date_filter: str,
    reset_state: bool,
) -> Iterable[Tuple[int, Dict[str, Any], int, int]]:
    state = _default_state() if reset_state else _read_json(STATE_PATH, _default_state())
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.touch()
    inode = int(os.stat(path).st_ino)
    start_offset = 0
    if not from_start and not reset_state:
        prev_inode = int(state.get("snapshot_inode", 0) or 0)
        prev_offset = int(state.get("snapshot_offset", 0) or 0)
        if prev_inode == inode:
            try:
                size_now = int(path.stat().st_size)
                if 0 <= prev_offset <= size_now:
                    start_offset = prev_offset
            except Exception:
                start_offset = 0
    elif follow and not from_start:
        try:
            start_offset = int(path.stat().st_size)
        except Exception:
            start_offset = 0

    with path.open("r", encoding="utf-8") as fh:
        fh.seek(start_offset)
        while True:
            offset_before = int(fh.tell())
            line = fh.readline()
            if not line:
                if not follow:
                    break
                time.sleep(1.0)
                continue
            offset_after = int(fh.tell())
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            dt = _parse_iso_dt(row.get("ts_iso"))
            if dt is None:
                continue
            if session_date_filter and str(dt.date().isoformat()) != str(session_date_filter):
                continue
            yield inode, row, offset_after, offset_before


def run(*, follow: bool, from_start: bool, session_date_filter: str, reset_state: bool, max_rows: int) -> Dict[str, Any]:
    cfg = _load_config(CONFIG_PATH)
    gate_profiles = dict(cfg.get("gate_profiles") or {})
    branches_by_name = {
        str(x.get("name") or ""): dict(x)
        for x in list(cfg.get("branches") or [])
        if str(x.get("name") or "")
    }
    state = _default_state() if reset_state else _read_json(STATE_PATH, _default_state())
    if reset_state:
        for path in (EVENTS_LOG_PATH, SUMMARY_JSON_PATH, SUMMARY_MD_PATH):
            try:
                if path.exists():
                    path.unlink()
            except Exception:
                pass
    processed = 0
    for inode, row, offset_after, _offset_before in _iter_jsonl(
        SNAPSHOT_LOG_PATH,
        follow=follow,
        from_start=from_start,
        session_date_filter=session_date_filter,
        reset_state=reset_state,
    ):
        now_dt = _parse_iso_dt(row.get("ts_iso"))
        if now_dt is None:
            continue
        if str(row.get("symbol") or "").upper().strip() not in set(cfg.get("symbols") or []):
            state["snapshot_inode"] = int(inode)
            state["snapshot_offset"] = int(offset_after)
            continue
        _handle_row(now_dt, row, state, cfg, gate_profiles, branches_by_name)
        state["snapshot_inode"] = int(inode)
        state["snapshot_offset"] = int(offset_after)
        processed += 1
        if max_rows > 0 and processed >= max_rows:
            break
    if not follow:
        close_dt = _parse_iso_dt(state.get("last_processed_ts")) or _now_ist()
        for ev in _close_all_open_positions(close_dt, state, cfg, reason="EOF_SESSION_CLOSE"):
            _append_jsonl(EVENTS_LOG_PATH, ev)
        for ev in _expire_all_pending(close_dt, state, reason="CANCEL_EOF"):
            _append_jsonl(EVENTS_LOG_PATH, ev)
    _write_json(STATE_PATH, state)
    _flush_summary(cfg, state)
    return {
        "processed_rows": int(processed),
        "state_path": str(STATE_PATH),
        "events_log": str(EVENTS_LOG_PATH),
        "summary_json": str(SUMMARY_JSON_PATH),
        "summary_md": str(SUMMARY_MD_PATH),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Observer/paper overlay for the accepted live-index core gate.")
    parser.add_argument("--follow", action="store_true", help="Follow the live snapshot log for new rows.")
    parser.add_argument("--from-start", action="store_true", help="Replay from the beginning of the snapshot log.")
    parser.add_argument("--session-date", default="", help="Optional YYYY-MM-DD filter for replay.")
    parser.add_argument("--reset-state", action="store_true", help="Reset observer state before running.")
    parser.add_argument("--max-rows", type=int, default=0, help="Optional processing cap for smoke runs.")
    args = parser.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    result = run(
        follow=bool(args.follow),
        from_start=bool(args.from_start),
        session_date_filter=str(args.session_date or "").strip(),
        reset_state=bool(args.reset_state),
        max_rows=max(0, int(args.max_rows or 0)),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
