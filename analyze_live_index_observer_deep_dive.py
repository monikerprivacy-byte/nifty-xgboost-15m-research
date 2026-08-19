#!/usr/bin/env python3
"""
Deep-dive research for the live-index observer overlay and stock CE/PE confidence relations.

Outputs:
- pullback grid replay across recent snapshot sessions
- missed-fast-winner micro-confirm post-mortem
- stock CE/PE raw-vs-weighted confidence and distance analysis
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

import analyze_live_index_observer_overlay_replays as compare
import observe_live_index_core_gate_overlay as overlay


ROOT = Path(__file__).resolve().parent
DEFAULT_SNAPSHOT_PATH = ROOT / "data" / "live_intraday_snapshots.jsonl"
DEFAULT_CONFIG_PATH = ROOT / "data" / "live_index_observer_overlay_config.json"
LOGS_DIR = ROOT / "logs"
ARTIFACTS_DIR = ROOT / "artifacts" / "research"
IST = ZoneInfo("Asia/Kolkata")


def _now_ist() -> datetime:
    return datetime.now(tz=IST)


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        fv = float(v)
    except Exception:
        return None
    if fv != fv:
        return None
    return float(fv)


def _to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, (int, float)):
        return bool(v)
    return str(v or "").strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_dt(value: Any) -> Optional[datetime]:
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


def _median(values: Iterable[Optional[float]]) -> Optional[float]:
    nums = sorted(float(v) for v in values if v is not None)
    if not nums:
        return None
    return float(nums[len(nums) // 2])


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    nums = [float(v) for v in values if v is not None]
    if not nums:
        return None
    return float(sum(nums) / len(nums))


def _corr(xs: List[Optional[float]], ys: List[Optional[float]]) -> Optional[float]:
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pts) < 2:
        return None
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    num = sum((x - mx) * (y - my) for x, y in pts)
    denx = math.sqrt(sum((x - mx) ** 2 for x, _ in pts))
    deny = math.sqrt(sum((y - my) ** 2 for _, y in pts))
    if denx <= 0.0 or deny <= 0.0:
        return None
    return float(num / (denx * deny))


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _slug_pct(pct: float) -> str:
    return f"{pct:.1f}".replace(".", "p")


def _grid_config(base_cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    core = copy.deepcopy(dict(cfg.get("gate_profiles") or {}).get("core") or {})
    tight = copy.deepcopy(dict(cfg.get("gate_profiles") or {}).get("tight") or {})
    core_noq = copy.deepcopy(core)
    core_noq["require_auto_quality_pass"] = False
    cfg["gate_profiles"] = {
        "core_q": core,
        "core_noq": core_noq,
        "tight": tight,
    }
    branches: List[Dict[str, Any]] = [
        {
            "name": "core_instant_q",
            "gate_profile": "core_q",
            "entry_mode": "instant",
        },
        {
            "name": "core_micro_confirm_15s_q",
            "gate_profile": "core_q",
            "entry_mode": "micro_confirm",
            "confirm_sec": 15,
            "max_fill_markup_pct": 5.0,
        },
        {
            "name": "tight_instant",
            "gate_profile": "tight",
            "entry_mode": "instant",
        },
    ]
    for pct in (2.0, 2.5, 3.0, 3.5, 4.0):
        branches.append(
            {
                "name": f"core_pullback_{_slug_pct(pct)}pct_120s_q",
                "gate_profile": "core_q",
                "entry_mode": "pullback",
                "pullback_pct": pct,
                "ttl_sec": 120,
            }
        )
    branches.append(
        {
            "name": "core_pullback_3p0pct_120s_noq",
            "gate_profile": "core_noq",
            "entry_mode": "pullback",
            "pullback_pct": 3.0,
            "ttl_sec": 120,
        }
    )
    cfg["branches"] = branches
    return cfg


def _deep_dive_dates(snapshot_paths: List[Path], include_dates: List[str], min_date: str, max_date: str) -> List[str]:
    dates: List[str] = []
    seen = set()
    for path in snapshot_paths:
        all_dates = compare._discover_session_dates(path)
        for date_txt in compare._filter_dates(all_dates, include_dates, min_date, max_date):
            if date_txt in seen:
                continue
            seen.add(date_txt)
            dates.append(date_txt)
    return sorted(dates)


def _iter_rows(snapshot_paths: List[Path], target_dates: List[str]) -> Iterable[Tuple[Path, Dict[str, Any]]]:
    wanted = set(target_dates)
    for path in snapshot_paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                ts = str(row.get("ts_iso") or row.get("timestamp") or row.get("ts") or "")
                if ts[:10] not in wanted:
                    continue
                yield path, row


def _path_rows_for_intent(
    snapshot_path: Path,
    *,
    session_date: str,
    symbol: str,
    option_type: str,
    strike: float,
    expiry_date: str,
    start_dt: datetime,
    end_dt: datetime,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not snapshot_path.exists():
        return out
    with snapshot_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            ts = _parse_dt(row.get("ts_iso"))
            if ts is None or str(ts.date().isoformat()) != session_date:
                continue
            if not (start_dt <= ts <= end_dt):
                continue
            if str(row.get("symbol") or "").upper().strip() != symbol:
                continue
            if str(row.get("option_type") or row.get("side") or "").upper().strip() != option_type:
                continue
            row_strike = _safe_float(row.get("strike"))
            if row_strike is None or float(row_strike) != float(strike):
                continue
            if str(row.get("expiry_date") or "").strip() != expiry_date:
                continue
            out.append(row)
    out.sort(key=lambda x: str(x.get("ts_iso") or ""))
    return out


def _postmortem_missed_fast_winners(base_payload: Dict[str, Any]) -> Dict[str, Any]:
    cases: List[Dict[str, Any]] = []
    for session_result in list(base_payload.get("session_results") or []):
        snapshot_path = Path(str(session_result.get("snapshot_path") or ""))
        state = dict(session_result.get("state") or {})
        for intent in list(state.get("intent_history") or []):
            if str(intent.get("branch_name") or "") != "core_micro_confirm_15s":
                continue
            if not bool(intent.get("missed_fast_winner", False)):
                continue
            start_dt = _parse_dt(intent.get("created_at"))
            expiry_dt = _parse_dt(intent.get("expires_at"))
            close_dt = _parse_dt(intent.get("closed_at")) or expiry_dt
            if start_dt is None:
                continue
            if close_dt is None:
                close_dt = start_dt + timedelta(seconds=15)
            path_rows = _path_rows_for_intent(
                snapshot_path,
                session_date=str(intent.get("session_date") or ""),
                symbol=str(intent.get("symbol") or "").upper().strip(),
                option_type=str(intent.get("option_type") or "").upper().strip(),
                strike=float(_safe_float(intent.get("strike")) or 0.0),
                expiry_date=str(intent.get("expiry_date") or "").strip(),
                start_dt=start_dt,
                end_dt=close_dt,
            )
            ref = float(_safe_float(intent.get("reference_quote")) or 0.0)
            confirm_dt = start_dt + timedelta(seconds=15)
            prices = [float(_safe_float(r.get("current_price")) or 0.0) for r in path_rows if _safe_float(r.get("current_price")) is not None]
            confirm_price: Optional[float] = None
            confirm_ts = ""
            for row in path_rows:
                row_dt = _parse_dt(row.get("ts_iso"))
                row_px = _safe_float(row.get("current_price"))
                if row_dt is not None and row_px is not None and row_dt >= confirm_dt:
                    confirm_price = float(row_px)
                    confirm_ts = row_dt.isoformat()
                    break
            no_revisit_ref = bool(ref > 0 and all(px > ref for px in prices[1:]))
            no_revisit_5pct = bool(ref > 0 and all(px > (ref * 1.05) for px in prices[1:]))
            jump_to_confirm = None
            if ref > 0 and confirm_price is not None:
                jump_to_confirm = round(((confirm_price / ref) - 1.0) * 100.0, 4)
            cases.append(
                {
                    "session_date": str(intent.get("session_date") or ""),
                    "snapshot_path": str(snapshot_path),
                    "symbol": str(intent.get("symbol") or ""),
                    "option_type": str(intent.get("option_type") or ""),
                    "strike": _safe_float(intent.get("strike")),
                    "expiry_date": str(intent.get("expiry_date") or ""),
                    "created_at": str(intent.get("created_at") or ""),
                    "expires_at": str(intent.get("expires_at") or ""),
                    "closed_at": str(intent.get("closed_at") or ""),
                    "reference_quote": _safe_float(intent.get("reference_quote")),
                    "min_quote_seen": _safe_float(intent.get("min_quote_seen")),
                    "max_quote_seen": _safe_float(intent.get("max_quote_seen")),
                    "path_observation_count": int(len(path_rows)),
                    "path_min_quote": min(prices) if prices else None,
                    "path_max_quote": max(prices) if prices else None,
                    "confirm_ts": confirm_ts,
                    "confirm_price": confirm_price,
                    "jump_to_confirm_pct": jump_to_confirm,
                    "no_revisit_to_reference": no_revisit_ref,
                    "no_revisit_within_5pct_cap": no_revisit_5pct,
                    "feed_quality_grades": sorted({str(r.get("feed_quality_grade") or "") for r in path_rows if str(r.get("feed_quality_grade") or "")}),
                    "auto_quality_all_true": all(_to_bool(r.get("auto_quality_pass")) for r in path_rows) if path_rows else False,
                }
            )
    return {
        "case_count": int(len(cases)),
        "cases": cases,
    }


def _distance_bucket(abs_steps: Optional[float]) -> str:
    step = float(abs_steps or 0.0)
    if step <= 0.0:
        return "ATM_0"
    if step <= 1.0:
        return "STEP_1"
    if step <= 3.0:
        return "STEP_2_3"
    return "STEP_4_PLUS"


def _stock_pair_analysis(snapshot_paths: List[Path], target_dates: List[str]) -> Dict[str, Any]:
    pair_map: Dict[Tuple[str, str, str], Dict[str, Any]] = defaultdict(dict)
    for snapshot_path, row in _iter_rows(snapshot_paths, target_dates):
        if str(row.get("segment_type") or "").upper().strip() != "STOCK":
            continue
        symbol = str(row.get("symbol") or "").upper().strip()
        option_type = str(row.get("option_type") or row.get("side") or "").upper().strip()
        ts_iso = str(row.get("ts_iso") or "")
        if not symbol or option_type not in {"CE", "PE"} or not ts_iso:
            continue
        pair_map[(str(snapshot_path.resolve()), ts_iso, symbol)][option_type] = row

    pairs: List[Dict[str, Any]] = []
    weighted_spread_by_ts: Dict[Tuple[str, str], set] = defaultdict(set)
    for (snapshot_path_txt, ts_iso, symbol), pair in pair_map.items():
        if "CE" not in pair or "PE" not in pair:
            continue
        ce = pair["CE"]
        pe = pair["PE"]
        selected_side = str(ce.get("selected_side") or pe.get("selected_side") or "").upper().strip()
        ce_conf = _safe_float(ce.get("confidence_pct"))
        pe_conf = _safe_float(pe.get("confidence_pct"))
        if ce_conf is None or pe_conf is None or selected_side not in {"CE", "PE"}:
            continue
        raw_spread = float(ce_conf) - float(pe_conf)
        selected_conf = float(ce_conf) if selected_side == "CE" else float(pe_conf)
        selected_raw_edge = raw_spread if selected_side == "CE" else -raw_spread
        abs_steps = _safe_float(ce.get("abs_steps_from_atm"))
        if abs_steps is None:
            abs_steps = _safe_float(pe.get("abs_steps_from_atm"))
        weighted_ce = _safe_float(ce.get("stock_pressure_ce_weighted_confidence_pct"))
        weighted_pe = _safe_float(ce.get("stock_pressure_pe_weighted_confidence_pct"))
        weighted_spread = None
        selected_weighted_edge = None
        if weighted_ce is not None and weighted_pe is not None:
            weighted_spread = float(weighted_ce) - float(weighted_pe)
            selected_weighted_edge = weighted_spread if selected_side == "CE" else -weighted_spread
            weighted_spread_by_ts[(snapshot_path_txt, ts_iso)].add(round(weighted_spread, 4))
        pairs.append(
            {
                "snapshot_path": snapshot_path_txt,
                "ts_iso": ts_iso,
                "symbol": symbol,
                "selected_side": selected_side,
                "ce_confidence_pct": float(ce_conf),
                "pe_confidence_pct": float(pe_conf),
                "selected_confidence_pct": selected_conf,
                "raw_confidence_spread_ce_minus_pe": raw_spread,
                "selected_raw_edge_pct": selected_raw_edge,
                "abs_steps_from_atm": abs_steps,
                "distance_bucket": _distance_bucket(abs_steps),
                "auto_quality_pass": _to_bool(ce.get("auto_quality_pass")),
                "feed_quality_grade": str(ce.get("feed_quality_grade") or ""),
                "weighted_ce_confidence_pct": weighted_ce,
                "weighted_pe_confidence_pct": weighted_pe,
                "weighted_confidence_spread_ce_minus_pe": weighted_spread,
                "selected_weighted_edge_pct": selected_weighted_edge,
                "weighted_spread_pct": _safe_float(ce.get("stock_pressure_weighted_spread_pct")),
            }
        )

    def _pair_rollup(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        ce_share = sum(1 for x in rows if x["selected_side"] == "CE") / max(1, n)
        pe_share = sum(1 for x in rows if x["selected_side"] == "PE") / max(1, n)
        q_rate = sum(1 for x in rows if bool(x["auto_quality_pass"])) / max(1, n)
        raw_align = sum(1 for x in rows if float(x["selected_raw_edge_pct"]) > 0) / max(1, n)
        weighted_rows = [x for x in rows if x.get("selected_weighted_edge_pct") is not None]
        weighted_align = (
            sum(1 for x in weighted_rows if float(x["selected_weighted_edge_pct"]) > 0) / max(1, len(weighted_rows))
            if weighted_rows
            else None
        )
        return {
            "pair_count": int(n),
            "selected_ce_share": round(ce_share, 4),
            "selected_pe_share": round(pe_share, 4),
            "auto_quality_pass_rate": round(q_rate, 4),
            "avg_selected_confidence_pct": round(_mean(x["selected_confidence_pct"] for x in rows) or 0.0, 4),
            "median_selected_confidence_pct": _median(x["selected_confidence_pct"] for x in rows),
            "avg_abs_steps_from_atm": round(_mean(x["abs_steps_from_atm"] for x in rows) or 0.0, 4),
            "avg_selected_raw_edge_pct": round(_mean(x["selected_raw_edge_pct"] for x in rows) or 0.0, 4),
            "avg_abs_raw_spread_pct": round(_mean(abs(float(x["raw_confidence_spread_ce_minus_pe"])) for x in rows) or 0.0, 4),
            "selected_side_matches_raw_spread_rate": round(raw_align, 4),
            "avg_selected_weighted_edge_pct": round(_mean(x.get("selected_weighted_edge_pct") for x in rows) or 0.0, 4)
            if weighted_rows
            else None,
            "selected_side_matches_weighted_spread_rate": round(weighted_align, 4) if weighted_align is not None else None,
            "avg_weighted_spread_pct": round(_mean(x.get("weighted_spread_pct") for x in rows) or 0.0, 4),
        }

    by_bucket: Dict[str, Dict[str, Any]] = {}
    for bucket in ("ATM_0", "STEP_1", "STEP_2_3", "STEP_4_PLUS"):
        rows = [x for x in pairs if x["distance_bucket"] == bucket]
        if rows:
            by_bucket[bucket] = _pair_rollup(rows)

    by_symbol: Dict[str, Dict[str, Any]] = {}
    symbols = sorted({str(x["symbol"]) for x in pairs})
    for symbol in symbols:
        rows = [x for x in pairs if x["symbol"] == symbol]
        if rows:
            by_symbol[symbol] = _pair_rollup(rows)

    uniform_ts_rate = None
    if weighted_spread_by_ts:
        uniform_ts_rate = round(
            sum(1 for s in weighted_spread_by_ts.values() if len(s) == 1) / len(weighted_spread_by_ts),
            4,
        )

    quality_true_rows = [x for x in pairs if bool(x["auto_quality_pass"])]
    quality_false_rows = [x for x in pairs if not bool(x["auto_quality_pass"])]
    quality_compare = {
        "quality_true": _pair_rollup(quality_true_rows) if quality_true_rows else {},
        "quality_false": _pair_rollup(quality_false_rows) if quality_false_rows else {},
    }

    corr_block = {
        "abs_steps_vs_selected_confidence_pct": _corr(
            [x.get("abs_steps_from_atm") for x in pairs],
            [x.get("selected_confidence_pct") for x in pairs],
        ),
        "abs_steps_vs_selected_raw_edge_pct": _corr(
            [x.get("abs_steps_from_atm") for x in pairs],
            [x.get("selected_raw_edge_pct") for x in pairs],
        ),
        "abs_steps_vs_auto_quality_pass": _corr(
            [x.get("abs_steps_from_atm") for x in pairs],
            [1.0 if bool(x.get("auto_quality_pass")) else 0.0 for x in pairs],
        ),
    }

    return {
        "pair_count": int(len(pairs)),
        "session_dates": sorted({str(x["ts_iso"])[:10] for x in pairs}),
        "symbols": symbols,
        "selected_side_counts": dict(Counter(str(x["selected_side"]) for x in pairs)),
        "overall": _pair_rollup(pairs) if pairs else {},
        "distance_buckets": by_bucket,
        "by_symbol": by_symbol,
        "quality_compare": quality_compare,
        "weighted_spread_uniform_by_timestamp_rate": uniform_ts_rate,
        "correlations": corr_block,
    }


def _rank_grid_pullbacks(grid_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    ranking = []
    for row in list(grid_payload.get("branch_ranking") or []):
        name = str(row.get("branch_name") or "")
        if "pullback" not in name or name.endswith("_noq"):
            continue
        ranking.append(row)
    return ranking


def _markdown(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Live Index Observer Deep Dive")
    lines.append("")
    lines.append(f"- Generated: `{payload.get('generated_at')}`")
    lines.append(f"- Session Dates: `{', '.join(payload.get('session_dates') or [])}`")
    lines.append("")

    grid = dict(payload.get("pullback_grid") or {})
    lines.append("## Pullback Grid")
    lines.append("")
    for idx, row in enumerate(list(grid.get("pullback_ranking") or []), start=1):
        lines.append(
            f"{idx}. `{row.get('branch_name')}`: trades=`{row.get('executed_trades')}` "
            f"1.5x=`{row.get('hit_rate_1p5x')}` 2.0x=`{row.get('hit_rate_2p0x')}` "
            f"net_pnl_pts=`{row.get('total_final_pnl_points_net')}` "
            f"med_mae_before_1.5x=`{row.get('median_mae_before_1p5x_raw_pct')}`"
        )
    quality_ab = dict(grid.get("quality_ab_compare") or {})
    if quality_ab:
        lines.append("")
        lines.append("### Quality A/B")
        for key, row in quality_ab.items():
            lines.append(
                f"- `{key}`: trades=`{row.get('executed_trades')}` "
                f"1.5x=`{row.get('hit_rate_1p5x')}` 2.0x=`{row.get('hit_rate_2p0x')}` "
                f"net_pnl_pts=`{row.get('total_final_pnl_points_net')}`"
            )

    lines.append("")
    lines.append("## Missed Fast Winners")
    lines.append("")
    post = dict(payload.get("missed_fast_winner_postmortem") or {})
    lines.append(f"- case_count=`{post.get('case_count')}`")
    for case in list(post.get("cases") or []):
        lines.append(
            f"- `{case.get('session_date')} {case.get('symbol')} {case.get('option_type')} {case.get('strike')}`: "
            f"ref=`{case.get('reference_quote')}` confirm=`{case.get('confirm_price')}` "
            f"jump_to_confirm_pct=`{case.get('jump_to_confirm_pct')}` "
            f"no_revisit_ref=`{case.get('no_revisit_to_reference')}` "
            f"no_revisit_5pct=`{case.get('no_revisit_within_5pct_cap')}` "
            f"feed_quality=`{','.join(case.get('feed_quality_grades') or [])}`"
        )

    stocks = dict(payload.get("stock_cepe_distance") or {})
    lines.append("")
    lines.append("## Stocks CE/PE Distance")
    lines.append("")
    overall = dict(stocks.get("overall") or {})
    lines.append(
        f"- pairs=`{stocks.get('pair_count')}` ce_share=`{overall.get('selected_ce_share')}` "
        f"pe_share=`{overall.get('selected_pe_share')}` auto_quality_pass_rate=`{overall.get('auto_quality_pass_rate')}`"
    )
    lines.append(
        f"- avg_selected_confidence=`{overall.get('avg_selected_confidence_pct')}` "
        f"avg_selected_raw_edge=`{overall.get('avg_selected_raw_edge_pct')}` "
        f"weighted_uniform_by_ts=`{stocks.get('weighted_spread_uniform_by_timestamp_rate')}`"
    )
    lines.append("")
    lines.append("### Distance Buckets")
    for bucket, row in list((stocks.get("distance_buckets") or {}).items()):
        lines.append(
            f"- `{bucket}`: pairs=`{row.get('pair_count')}` qrate=`{row.get('auto_quality_pass_rate')}` "
            f"ce_share=`{row.get('selected_ce_share')}` avg_steps=`{row.get('avg_abs_steps_from_atm')}` "
            f"avg_sel_raw_edge=`{row.get('avg_selected_raw_edge_pct')}` "
            f"avg_sel_weighted_edge=`{row.get('avg_selected_weighted_edge_pct')}`"
        )
    lines.append("")
    lines.append("### Symbol Highlights")
    for symbol, row in list((stocks.get("by_symbol") or {}).items()):
        lines.append(
            f"- `{symbol}`: pairs=`{row.get('pair_count')}` qrate=`{row.get('auto_quality_pass_rate')}` "
            f"ce_share=`{row.get('selected_ce_share')}` avg_steps=`{row.get('avg_abs_steps_from_atm')}` "
            f"avg_sel_raw_edge=`{row.get('avg_selected_raw_edge_pct')}`"
        )
    return "\n".join(lines).strip() + "\n"


def run_deep_dive(snapshot_paths: List[Path], include_dates: List[str], min_date: str, max_date: str) -> Dict[str, Any]:
    base_cfg = overlay._load_config(DEFAULT_CONFIG_PATH)
    session_dates = _deep_dive_dates(snapshot_paths, include_dates, min_date, max_date)

    temp_dir = ARTIFACTS_DIR / f"observer_deep_dive_{_now_ist().strftime('%Y%m%d_%H%M%S')}"
    temp_dir.mkdir(parents=True, exist_ok=True)
    grid_cfg_path = temp_dir / "observer_pullback_grid_config.json"
    _write_json(grid_cfg_path, _grid_config(base_cfg))

    grid_payload = compare.run_analysis(
        snapshot_paths=snapshot_paths,
        config_path=grid_cfg_path,
        include_dates=session_dates,
        min_date=min_date,
        max_date=max_date,
    )
    base_payload = compare.run_analysis(
        snapshot_paths=snapshot_paths,
        config_path=DEFAULT_CONFIG_PATH,
        include_dates=session_dates,
        min_date=min_date,
        max_date=max_date,
    )

    grid_ranking = _rank_grid_pullbacks(grid_payload)
    branch_agg = dict(grid_payload.get("branch_aggregate") or {})
    quality_ab_compare = {
        "pullback_3p0_q": branch_agg.get("core_pullback_3p0pct_120s_q"),
        "pullback_3p0_noq": branch_agg.get("core_pullback_3p0pct_120s_noq"),
    }

    postmortem = _postmortem_missed_fast_winners(base_payload)
    stock_analysis = _stock_pair_analysis(snapshot_paths, session_dates)

    return {
        "generated_at": _now_ist().isoformat(),
        "task": "Deep-dive on pullback grid, missed fast winners, and stock CE/PE confidence-distance relations.",
        "session_dates": session_dates,
        "snapshot_paths": [str(p.resolve()) for p in snapshot_paths],
        "pullback_grid": {
            "config_path": str(grid_cfg_path.resolve()),
            "session_count": grid_payload.get("session_count"),
            "pullback_ranking": grid_ranking,
            "quality_ab_compare": quality_ab_compare,
            "full_grid_branch_aggregate": grid_payload.get("branch_aggregate"),
            "full_grid_branch_ranking": grid_payload.get("branch_ranking"),
        },
        "missed_fast_winner_postmortem": postmortem,
        "stock_cepe_distance": stock_analysis,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep-dive research for observer pullbacks and stock CE/PE confidence relations.")
    parser.add_argument("--snapshot-path", action="append", default=[], help="Optional snapshot JSONL path. Repeatable.")
    parser.add_argument("--session-date", action="append", default=[], help="Optional YYYY-MM-DD session date filter. Repeatable.")
    parser.add_argument("--min-date", default="2026-03-17", help="Minimum date for session auto-discovery.")
    parser.add_argument("--max-date", default="", help="Maximum date for session auto-discovery.")
    args = parser.parse_args()

    snapshot_paths = [Path(x).expanduser() for x in list(args.snapshot_path or [])] or [DEFAULT_SNAPSHOT_PATH]
    payload = run_deep_dive(
        snapshot_paths=snapshot_paths,
        include_dates=[str(x).strip() for x in list(args.session_date or []) if str(x).strip()],
        min_date=str(args.min_date or "").strip(),
        max_date=str(args.max_date or "").strip(),
    )
    stamp = _now_ist().strftime("%Y%m%d_%H%M%S")
    json_path = LOGS_DIR / f"live_index_observer_deep_dive_{stamp}.json"
    md_path = LOGS_DIR / f"live_index_observer_deep_dive_{stamp}.md"
    latest_path = ARTIFACTS_DIR / "live_index_observer_deep_dive_latest.json"
    _write_json(json_path, payload)
    md_path.write_text(_markdown(payload), encoding="utf-8")
    _write_json(latest_path, payload)
    print(
        json.dumps(
            {
                "json_report": str(json_path),
                "md_report": str(md_path),
                "latest_artifact": str(latest_path),
                "session_dates": payload.get("session_dates"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
