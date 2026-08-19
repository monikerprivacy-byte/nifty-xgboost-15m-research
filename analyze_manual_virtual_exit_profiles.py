#!/usr/bin/env python3
"""
Research-only replay for buyer-first manual virtual exit concepts.

Goal:
- compare the current manual virtual exit profile against multiplier-aware exits
- use exact contract paths from DuckDB shadow snapshot fallback when needed
- keep the lens buyer-first: 1.5x first, 2.0x second, MAE as risk context

No runtime state is changed.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from analyze_session_normal_shadow_performance import (
    INDEX_SYMBOLS,
    _in_session,
    _load_contract_maps_with_fallback,
    _parse_ist_dt,
)
from utils.live_dump_reader import discover_session_dates, load_session_rows


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ARTIFACT_DIR = ROOT / "artifacts" / "research"
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
SHADOW_DB_PATH = ROOT / "data" / "shadow_db_runtime" / "nifty_options_master.shadow.duckdb"
CONFIG_PATH = ROOT / "data" / "live_gateway_config.json"


@dataclass(frozen=True)
class CandidateEvent:
    session_date: str
    symbol: str
    segment_type: str
    option_type: str
    expiry_date: str
    strike: float
    entry_dt: datetime
    entry_price: float
    contract_key: str
    selection_confidence_pct: float
    auto_quality_pass: bool
    contract_source: str


@dataclass(frozen=True)
class ExitProfile:
    name: str
    manual_target_floor_pct: float
    manual_stop_floor_pct: float
    manual_target_rr_min: float
    breakeven_trigger_pct: float
    breakeven_buffer_pct: float
    profit_lock_trigger_pct: float
    profit_lock_capture_ratio: float
    profit_lock_max_pct: float
    trail_trigger_pct: float
    trail_gap_pct: float
    trail_tighten_at_pct: float
    trail_tight_gap_pct: float
    trail_ultra_at_pct: float
    trail_ultra_gap_pct: float
    target_extend_trigger_pct: float
    target_extend_gap_pct: float
    multiplier_mode: bool = False
    primary_target_pct: float = 50.0
    secondary_target_pct: float = 100.0
    primary_book_pct: float = 50.0
    primary_lock_pct: float = 20.0
    post_primary_trail_gap_pct_ce: float = 15.0
    post_primary_trail_gap_pct_pe: float = 20.0
    single_lot_runner: bool = False


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(value: Any, digits: int = 4) -> Any:
    try:
        num = float(value)
    except Exception:
        return value
    if not math.isfinite(num):
        return None
    return round(num, digits)


def _median(values: Sequence[float]) -> Optional[float]:
    nums = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not nums:
        return None
    return float(nums[len(nums) // 2])


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Replay buyer-first manual virtual exit profiles on live dump events.")
    ap.add_argument("--min-date", default="2026-03-17", help="Minimum session date in YYYY-MM-DD.")
    ap.add_argument(
        "--symbols",
        default="NIFTY,BANKNIFTY,SENSEX,RELIANCE,HDFCBANK,BHARTIARTL,ICICIBANK,BAJFINANCE,SBIN,AXISBANK,KOTAKBANK",
        help="Comma-separated symbols to include.",
    )
    ap.add_argument("--db", default=str(DB_PATH), help="Primary DuckDB path.")
    ap.add_argument("--shadow-db", default=str(SHADOW_DB_PATH), help="Shadow DuckDB path.")
    ap.add_argument("--json-out", default="", help="Optional JSON output path.")
    return ap.parse_args()


def _load_pm_cfg() -> Dict[str, Any]:
    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    pm = raw.get("ai_position_manager") if isinstance(raw.get("ai_position_manager"), dict) else {}
    return dict(pm or {})


def _discover_session_sources(min_date: str) -> List[Tuple[str, List[dict[str, Any]]]]:
    session_sources: List[Tuple[str, List[dict[str, Any]]]] = []
    for session_date in discover_session_dates(root=ROOT, min_date=str(min_date)):
        _source, rows = load_session_rows(session_date, root=ROOT)
        if rows:
            session_sources.append((session_date, rows))
    return session_sources


def _parse_contract_key(raw: Any) -> Tuple[str, str, float]:
    txt = str(raw or "").strip()
    parts = txt.split("|")
    if len(parts) != 4:
        return "", "", 0.0
    return str(parts[2]).strip(), str(parts[1]).strip().upper(), float(parts[3])


def _candidate_key(event: CandidateEvent) -> Tuple[str, str, str, int, int]:
    return (
        str(event.session_date),
        str(event.symbol),
        str(event.contract_key),
        int(event.entry_dt.hour),
        int(event.entry_dt.minute // 5),
    )


def _iter_candidate_events(
    session_sources: Iterable[Tuple[str, List[dict[str, Any]]]],
    symbols: set[str],
) -> List[CandidateEvent]:
    dedupe: Dict[Tuple[str, str, str, int, int], CandidateEvent] = {}
    for _session_date, rows in session_sources:
        for row in rows:
            if not isinstance(row, dict) or row.get("record_type") == "runtime_event":
                continue
            symbol = str(row.get("symbol") or "").strip().upper()
            if symbol not in symbols:
                continue
            dt = _parse_ist_dt(row.get("ts_iso"))
            if not _in_session(dt, dt.date().isoformat() if dt is not None else ""):
                continue
            option_type = str(row.get("option_type") or row.get("side") or "").strip().upper()
            selected_side = str(row.get("selected_side") or "").strip().upper()
            if option_type not in {"CE", "PE"} or selected_side != option_type:
                continue
            contract_key = str(row.get("selected_contract_key") or "").strip()
            expiry_date, key_side, strike = _parse_contract_key(contract_key)
            if not contract_key or expiry_date == "" or key_side != option_type or strike <= 0:
                continue
            price = row.get("contract_ltp")
            try:
                entry_price = float(price)
            except Exception:
                continue
            if not math.isfinite(entry_price) or entry_price <= 0:
                continue
            contract_source = str(row.get("contract_source") or "").strip().upper()
            if "LIVE" not in contract_source:
                continue
            conf = float(row.get("selection_confidence_pct") or 0.0)
            event = CandidateEvent(
                session_date=dt.date().isoformat(),
                symbol=symbol,
                segment_type="INDEX" if symbol in INDEX_SYMBOLS else "STOCK",
                option_type=option_type,
                expiry_date=expiry_date,
                strike=float(strike),
                entry_dt=dt,
                entry_price=float(entry_price),
                contract_key=contract_key,
                selection_confidence_pct=float(conf),
                auto_quality_pass=bool(row.get("auto_quality_pass", False)),
                contract_source=contract_source,
            )
            key = _candidate_key(event)
            if key in dedupe:
                prev = dedupe[key]
                if float(event.selection_confidence_pct) <= float(prev.selection_confidence_pct):
                    continue
            dedupe[key] = event
    return list(dedupe.values())


def _initial_target_stop(entry_price: float, profile: ExitProfile) -> Tuple[float, float]:
    stop_pct = max(float(profile.manual_stop_floor_pct), 0.5)
    target_pct = max(
        float(profile.manual_target_floor_pct),
        float(profile.manual_stop_floor_pct) * float(profile.manual_target_rr_min),
    )
    if profile.multiplier_mode:
        target_pct = max(target_pct, float(profile.primary_target_pct))
    target_price = float(entry_price) * (1.0 + target_pct / 100.0)
    stop_price = float(entry_price) * (1.0 - stop_pct / 100.0)
    return target_price, stop_price


def _simulate_event(
    pts: Sequence[Tuple[datetime, float, float, float]],
    event: CandidateEvent,
    profile: ExitProfile,
) -> Optional[Dict[str, Any]]:
    if not pts or event.entry_price <= 0:
        return None
    entry_naive = event.entry_dt.replace(tzinfo=None)
    future = [pt for pt in pts if pt[0] >= entry_naive]
    if not future:
        return None

    entry = float(event.entry_price)
    target_price, stop_price = _initial_target_stop(entry, profile)
    peak_price = float(entry)
    last_close = float(entry)
    qty_remaining = 1.0
    realized_return_pct = 0.0
    primary_done = False
    primary_booked = False
    primary_hit_at: Optional[datetime] = None
    exit_reason = "SESSION_CLOSE"
    exit_dt = future[-1][0]
    post_primary_gap = (
        float(profile.post_primary_trail_gap_pct_ce)
        if str(event.option_type).upper() == "CE"
        else float(profile.post_primary_trail_gap_pct_pe)
    )

    for ts, high, low, close in future:
        high_v = float(high or close or 0.0)
        low_v = float(low or close or 0.0)
        close_v = float(close or high or low or 0.0)
        if close_v <= 0:
            continue
        last_close = close_v
        peak_price = max(float(peak_price), high_v, close_v)
        gain_live_pct = ((close_v / entry) - 1.0) * 100.0
        peak_gain_pct = ((peak_price / entry) - 1.0) * 100.0

        if not primary_done:
            if gain_live_pct >= float(profile.breakeven_trigger_pct):
                be_stop = float(entry * (1.0 + float(profile.breakeven_buffer_pct) / 100.0))
                stop_price = max(stop_price, be_stop)
            if not profile.multiplier_mode and peak_gain_pct >= float(profile.profit_lock_trigger_pct):
                lock_pct = min(
                    float(profile.profit_lock_max_pct),
                    max(
                        float(profile.breakeven_buffer_pct),
                        peak_gain_pct * float(profile.profit_lock_capture_ratio),
                    ),
                )
                stop_price = max(stop_price, float(entry * (1.0 + lock_pct / 100.0)))
            if not profile.multiplier_mode and peak_gain_pct >= float(profile.trail_trigger_pct):
                live_gap = float(profile.trail_gap_pct)
                if peak_gain_pct >= float(profile.trail_ultra_at_pct):
                    live_gap = min(live_gap, float(profile.trail_ultra_gap_pct))
                elif peak_gain_pct >= float(profile.trail_tighten_at_pct):
                    live_gap = min(live_gap, float(profile.trail_tight_gap_pct))
                stop_price = max(stop_price, float(peak_price * (1.0 - live_gap / 100.0)))
            if not profile.multiplier_mode and peak_gain_pct >= float(profile.target_extend_trigger_pct):
                target_price = max(
                    target_price,
                    float(peak_price * (1.0 + float(profile.target_extend_gap_pct) / 100.0)),
                )

        if profile.multiplier_mode and (not primary_done) and peak_gain_pct >= float(profile.primary_target_pct):
            primary_done = True
            primary_hit_at = ts
            target_price = max(target_price, float(entry * (1.0 + float(profile.secondary_target_pct) / 100.0)))
            stop_price = max(stop_price, float(entry * (1.0 + float(profile.primary_lock_pct) / 100.0)))
            if not bool(profile.single_lot_runner):
                book_frac = max(0.0, min(1.0, float(profile.primary_book_pct) / 100.0))
                if book_frac > 0.0 and qty_remaining > book_frac:
                    realized_return_pct += book_frac * float(profile.primary_target_pct)
                    qty_remaining -= book_frac
                    primary_booked = True

        if primary_done:
            stop_price = max(stop_price, float(peak_price * (1.0 - post_primary_gap / 100.0)))

        if close_v <= stop_price:
            realized_return_pct += qty_remaining * (((stop_price / entry) - 1.0) * 100.0)
            qty_remaining = 0.0
            exit_reason = "STOP_HIT"
            exit_dt = ts
            break
        if close_v >= target_price:
            realized_return_pct += qty_remaining * (((target_price / entry) - 1.0) * 100.0)
            qty_remaining = 0.0
            exit_reason = "TARGET_HIT"
            exit_dt = ts
            break

    if qty_remaining > 0.0:
        realized_return_pct += qty_remaining * (((last_close / entry) - 1.0) * 100.0)
        exit_reason = "SESSION_CLOSE"
        exit_dt = future[-1][0]

    max_high = max(float(row[1]) for row in future)
    min_low = min(float(row[2]) for row in future)
    return {
        "session_date": str(event.session_date),
        "symbol": str(event.symbol),
        "segment_type": str(event.segment_type),
        "option_type": str(event.option_type),
        "entry_price": float(entry),
        "entry_dt": event.entry_dt.isoformat(),
        "selection_confidence_pct": float(event.selection_confidence_pct),
        "auto_quality_pass": bool(event.auto_quality_pass),
        "profile": str(profile.name),
        "realized_return_pct": _round(realized_return_pct, 4),
        "exit_reason": str(exit_reason),
        "exit_dt": exit_dt.isoformat(sep=" "),
        "raw_hit_1p5x": bool(max_high >= entry * 1.5),
        "raw_hit_2p0x": bool(max_high >= entry * 2.0),
        "raw_max_ret_pct": _round(((max_high / entry) - 1.0) * 100.0, 4),
        "raw_close_ret_pct": _round(((last_close / entry) - 1.0) * 100.0, 4),
        "raw_mae_pct": _round(((min_low / entry) - 1.0) * 100.0, 4),
        "primary_triggered": bool(primary_done),
        "primary_booked": bool(primary_booked),
        "primary_hit_at": primary_hit_at.isoformat(sep=" ") if primary_hit_at else None,
    }


def _summarize_policy(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    vals = [float(row["realized_return_pct"]) for row in rows if row.get("realized_return_pct") is not None]
    exit_reasons = Counter(str(row.get("exit_reason") or "") for row in rows if str(row.get("exit_reason") or "").strip())
    return {
        "rows": int(len(rows)),
        "avg_realized_return_pct": _round(sum(vals) / len(vals), 4) if vals else None,
        "median_realized_return_pct": _round(_median(vals), 4) if vals else None,
        "win_rate_pct": _round((100.0 * sum(1 for v in vals if v > 0.0)) / len(vals), 2) if vals else None,
        "positive_25pct_share": _round((100.0 * sum(1 for v in vals if v >= 25.0)) / len(vals), 2) if vals else None,
        "positive_50pct_share": _round((100.0 * sum(1 for v in vals if v >= 50.0)) / len(vals), 2) if vals else None,
        "primary_trigger_share_pct": _round(
            (100.0 * sum(1 for row in rows if bool(row.get("primary_triggered")))) / len(rows),
            2,
        ) if rows else None,
        "primary_book_share_pct": _round(
            (100.0 * sum(1 for row in rows if bool(row.get("primary_booked")))) / len(rows),
            2,
        ) if rows else None,
        "exit_reason_mix": dict(exit_reasons.most_common(5)),
    }


def _summarize_raw_paths(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    max_rets = [float(row["raw_max_ret_pct"]) for row in rows if row.get("raw_max_ret_pct") is not None]
    maes = [float(row["raw_mae_pct"]) for row in rows if row.get("raw_mae_pct") is not None]
    return {
        "rows": int(len(rows)),
        "hit_rate_1p5x_pct": _round(
            (100.0 * sum(1 for row in rows if bool(row.get("raw_hit_1p5x")))) / len(rows),
            2,
        ) if rows else None,
        "hit_rate_2p0x_pct": _round(
            (100.0 * sum(1 for row in rows if bool(row.get("raw_hit_2p0x")))) / len(rows),
            2,
        ) if rows else None,
        "median_raw_max_ret_pct": _round(_median(max_rets), 4),
        "median_raw_mae_pct": _round(_median(maes), 4),
    }


def _group_key(event: CandidateEvent) -> Tuple[str, bool]:
    return str(event.segment_type), bool(event.auto_quality_pass)


def _profile_pack(pm: Dict[str, Any]) -> List[ExitProfile]:
    current = ExitProfile(
        name="current_manual_v1",
        manual_target_floor_pct=float(pm.get("manual_virtual_target_floor_pct", 12.0) or 12.0),
        manual_stop_floor_pct=float(pm.get("manual_virtual_stop_floor_pct", 6.0) or 6.0),
        manual_target_rr_min=float(pm.get("manual_virtual_target_rr_min", 1.8) or 1.8),
        breakeven_trigger_pct=float(pm.get("manual_virtual_breakeven_trigger_pct", 10.0) or 10.0),
        breakeven_buffer_pct=float(pm.get("manual_virtual_breakeven_buffer_pct", 0.35) or 0.35),
        profit_lock_trigger_pct=float(pm.get("manual_virtual_profit_lock_trigger_pct", 18.0) or 18.0),
        profit_lock_capture_ratio=float(pm.get("manual_virtual_profit_lock_capture_ratio", 0.40) or 0.40),
        profit_lock_max_pct=float(pm.get("manual_virtual_profit_lock_max_pct", 24.0) or 24.0),
        trail_trigger_pct=float(pm.get("manual_virtual_trail_trigger_pct", 24.0) or 24.0),
        trail_gap_pct=float(pm.get("manual_virtual_trail_gap_pct", 10.0) or 10.0),
        trail_tighten_at_pct=float(pm.get("manual_virtual_trail_tighten_at_pct", 40.0) or 40.0),
        trail_tight_gap_pct=float(pm.get("manual_virtual_trail_tight_gap_pct", 7.0) or 7.0),
        trail_ultra_at_pct=float(pm.get("manual_virtual_trail_ultra_at_pct", 60.0) or 60.0),
        trail_ultra_gap_pct=float(pm.get("manual_virtual_trail_ultra_gap_pct", 5.0) or 5.0),
        target_extend_trigger_pct=float(pm.get("manual_virtual_target_extend_trigger_pct", 35.0) or 35.0),
        target_extend_gap_pct=float(pm.get("manual_virtual_target_extend_gap_pct", 14.0) or 14.0),
    )
    multiplier_multi = ExitProfile(
        name="buyer_multiplier_v2_multi_lot",
        manual_target_floor_pct=float(pm.get("manual_virtual_target_floor_pct", 12.0) or 12.0),
        manual_stop_floor_pct=float(pm.get("manual_virtual_stop_floor_pct", 6.0) or 6.0),
        manual_target_rr_min=float(pm.get("manual_virtual_target_rr_min", 1.8) or 1.8),
        breakeven_trigger_pct=float(pm.get("manual_virtual_breakeven_trigger_pct", 10.0) or 10.0),
        breakeven_buffer_pct=float(pm.get("manual_virtual_breakeven_buffer_pct", 0.35) or 0.35),
        profit_lock_trigger_pct=999.0,
        profit_lock_capture_ratio=0.0,
        profit_lock_max_pct=0.0,
        trail_trigger_pct=999.0,
        trail_gap_pct=999.0,
        trail_tighten_at_pct=999.0,
        trail_tight_gap_pct=999.0,
        trail_ultra_at_pct=999.0,
        trail_ultra_gap_pct=999.0,
        target_extend_trigger_pct=999.0,
        target_extend_gap_pct=0.0,
        multiplier_mode=True,
        primary_target_pct=float(pm.get("manual_virtual_primary_target_pct", 50.0) or 50.0),
        secondary_target_pct=float(pm.get("manual_virtual_secondary_target_pct", 100.0) or 100.0),
        primary_book_pct=float(pm.get("manual_virtual_primary_book_pct", 50.0) or 50.0),
        primary_lock_pct=float(pm.get("manual_virtual_primary_lock_pct", 20.0) or 20.0),
        post_primary_trail_gap_pct_ce=float(pm.get("manual_virtual_post_primary_trail_gap_pct_ce", 15.0) or 15.0),
        post_primary_trail_gap_pct_pe=float(pm.get("manual_virtual_post_primary_trail_gap_pct_pe", 20.0) or 20.0),
        single_lot_runner=False,
    )
    multiplier_single = ExitProfile(
        **{
            **multiplier_multi.__dict__,
            "name": "buyer_multiplier_v2_single_lot",
            "single_lot_runner": True,
        }
    )
    return [current, multiplier_single, multiplier_multi]


def _render_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Manual Virtual Exit Profile Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Scope: `{report.get('scope')}`")
    lines.append(f"- Dump files scanned: `{report.get('dump_files_scanned')}`")
    lines.append(f"- Candidate events: `{report.get('candidate_events')}`")
    lines.append(f"- Sessions: `{', '.join(report.get('session_dates') or [])}`")
    lines.append("")
    raw = report.get("raw_path_summary") if isinstance(report.get("raw_path_summary"), dict) else {}
    lines.append("## Raw Path Truth")
    lines.append(
        f"- All candidates raw `1.5x={raw.get('hit_rate_1p5x_pct')}%` `2.0x={raw.get('hit_rate_2p0x_pct')}%` "
        f"`median_max_ret={raw.get('median_raw_max_ret_pct')}%` `median_mae={raw.get('median_raw_mae_pct')}%`"
    )
    lines.append("")
    lines.append("## Profile Compare")
    policies = report.get("policy_summary") if isinstance(report.get("policy_summary"), dict) else {}
    for name, summary in policies.items():
        lines.append(
            f"- `{name}`: rows=`{summary.get('rows')}` avg_ret=`{summary.get('avg_realized_return_pct')}%` "
            f"median_ret=`{summary.get('median_realized_return_pct')}%` win=`{summary.get('win_rate_pct')}%` "
            f">=25=`{summary.get('positive_25pct_share')}%` >=50=`{summary.get('positive_50pct_share')}%` "
            f"primary=`{summary.get('primary_trigger_share_pct')}%` book=`{summary.get('primary_book_share_pct')}%` "
            f"exit_mix=`{summary.get('exit_reason_mix')}`"
        )
    lines.append("")
    lines.append("## Segment Split")
    segment = report.get("segment_split") if isinstance(report.get("segment_split"), dict) else {}
    for key, payload in segment.items():
        raw_seg = payload.get("raw_path_summary") if isinstance(payload.get("raw_path_summary"), dict) else {}
        lines.append(
            f"- `{key}` raw: rows=`{raw_seg.get('rows')}` `1.5x={raw_seg.get('hit_rate_1p5x_pct')}%` "
            f"`2.0x={raw_seg.get('hit_rate_2p0x_pct')}%` `median_mae={raw_seg.get('median_raw_mae_pct')}%`"
        )
        best = payload.get("best_policy") if isinstance(payload.get("best_policy"), dict) else {}
        lines.append(
            f"  best=`{best.get('name')}` avg_ret=`{best.get('avg_realized_return_pct')}%` "
            f"win=`{best.get('win_rate_pct')}%` >=50=`{best.get('positive_50pct_share')}%`"
        )
    lines.append("")
    verdict = report.get("verdict") if isinstance(report.get("verdict"), dict) else {}
    lines.append("## Verdict")
    lines.append(f"- Recommended live-manual exit: `{verdict.get('recommended_profile')}`")
    lines.append(f"- Why: {verdict.get('note')}")
    lines.append(f"- Single-lot note: {verdict.get('single_lot_note')}")
    lines.append(f"- Ranking note: {verdict.get('ranking_note')}")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = _parse_args()
    pm = _load_pm_cfg()
    profiles = _profile_pack(pm)
    symbols = {item.strip().upper() for item in str(args.symbols or "").split(",") if item.strip()}
    session_sources = _discover_session_sources(str(args.min_date))
    events = _iter_candidate_events(session_sources, symbols)
    events.sort(key=lambda item: (item.session_date, item.symbol, item.entry_dt))

    by_session: Dict[str, List[CandidateEvent]] = defaultdict(list)
    for event in events:
        by_session[event.session_date].append(event)

    session_contract_maps: Dict[str, Dict[Any, Any]] = {}
    for session_date in sorted(by_session):
        contract_map, _by_sem, source = _load_contract_maps_with_fallback(
            Path(args.db),
            session_date,
            Path(args.shadow_db),
        )
        session_contract_maps[session_date] = {
            "contract_map": contract_map,
            "source": source,
        }

    policy_rows: Dict[str, List[Dict[str, Any]]] = {profile.name: [] for profile in profiles}
    segment_policy_rows: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    raw_basis_rows: List[Dict[str, Any]] = []

    for event in events:
        contract_map = session_contract_maps.get(event.session_date, {}).get("contract_map") or {}
        pts = contract_map.get((event.symbol, event.option_type, event.expiry_date, event.strike))
        if not pts:
            continue
        baseline = _simulate_event(pts, event, profiles[0])
        if baseline is not None:
            raw_basis_rows.append(dict(baseline))
        for profile in profiles:
            out = _simulate_event(pts, event, profile)
            if out is None:
                continue
            policy_rows[profile.name].append(out)
            segment_key = f"{event.segment_type}_{'quality_pass' if event.auto_quality_pass else 'quality_fail'}"
            segment_policy_rows[segment_key][profile.name].append(out)

    policy_summary = {name: _summarize_policy(rows) for name, rows in policy_rows.items()}
    raw_path_summary = _summarize_raw_paths(raw_basis_rows)
    segment_split: Dict[str, Any] = {}
    for segment_key, payload in segment_policy_rows.items():
        raw_rows = payload.get(profiles[0].name, [])
        ranked = sorted(
            (
                {
                    "name": name,
                    **_summarize_policy(rows),
                }
                for name, rows in payload.items()
            ),
            key=lambda item: (
                float(item.get("positive_25pct_share") or -1e9),
                float(item.get("positive_50pct_share") or -1e9),
                float(item.get("primary_trigger_share_pct") or -1e9),
                float(item.get("win_rate_pct") or -1e9),
                float(item.get("avg_realized_return_pct") or -1e9),
            ),
            reverse=True,
        )
        segment_split[segment_key] = {
            "raw_path_summary": _summarize_raw_paths(raw_rows),
            "best_policy": ranked[0] if ranked else {},
        }

    ranked_policy = sorted(
        (
            {
                "name": name,
                **summary,
            }
            for name, summary in policy_summary.items()
        ),
        key=lambda item: (
            float(item.get("positive_25pct_share") or -1e9),
            float(item.get("positive_50pct_share") or -1e9),
            float(item.get("primary_trigger_share_pct") or -1e9),
            float(item.get("win_rate_pct") or -1e9),
            float(item.get("avg_realized_return_pct") or -1e9),
        ),
        reverse=True,
    )
    best_name = ranked_policy[0]["name"] if ranked_policy else ""
    best_note = (
        "Current manual exit is too close to a 12% first target. Multiplier-aware exits keep buyer objective aligned with 1.5x/2.0x."
    )
    if best_name == "buyer_multiplier_v2_multi_lot":
        best_note = (
            "Multi-lot buyer multiplier was the strongest realized-return profile while preserving a direct 1.5x -> 2.0x ladder."
        )
    elif best_name == "buyer_multiplier_v2_single_lot":
        best_note = (
            "Single-lot runner beat the current manual profile by avoiding the early 12% take-profit clamp."
        )

    report = {
        "generated_at": datetime.now().isoformat(),
        "scope": "manual_virtual_exit_replay_v1",
        "dump_files_scanned": int(len(session_sources)),
        "source_inputs_scanned": int(len(session_sources)),
        "candidate_events": int(len(events)),
        "session_dates": sorted(by_session.keys()),
        "symbols": sorted(symbols),
        "db_sources": {
            session_date: payload.get("source")
            for session_date, payload in session_contract_maps.items()
        },
        "raw_path_summary": raw_path_summary,
        "policy_summary": policy_summary,
        "segment_split": segment_split,
        "verdict": {
            "recommended_profile": best_name,
            "note": best_note,
            "single_lot_note": (
                "If the operator opens only one lot, partial booking is lot-locked. Best behavior is lock at 1.5x and run the full lot toward 2.0x."
            ),
            "ranking_note": (
                "Buyer-first ranking prioritizes >=25% realized capture, >=50% realized capture, and primary-trigger share before mean return, because rare outlier runners can distort average-return ranking."
            ),
        },
    }

    ts = _now_ts()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.json_out) if str(args.json_out or "").strip() else LOGS_DIR / f"manual_virtual_exit_profiles_{ts}.json"
    out_md = LOGS_DIR / f"manual_virtual_exit_profiles_{ts}.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(_render_md(report), encoding="utf-8")
    latest_json = ARTIFACT_DIR / "manual_virtual_exit_profiles_latest.json"
    latest_md = LOGS_DIR / "manual_virtual_exit_profiles_latest.md"
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    latest_md.write_text(_render_md(report), encoding="utf-8")
    print(json.dumps({"json": str(out_json), "md": str(out_md), "best": report["verdict"]["recommended_profile"]}, indent=2))


if __name__ == "__main__":
    main()
