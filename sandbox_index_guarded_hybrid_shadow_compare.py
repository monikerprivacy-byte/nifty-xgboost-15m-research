#!/usr/bin/env python3
"""
Research-only shadow/offline candidate compare for the guarded hybrid CE/PE router.

Purpose:
- compare current argmax routing against the guarded `ce_dual_pass_rescue`
  candidate on archived index dump/shadow lanes
- enrich the compare with buyer metrics:
  - 1.5x / 2.0x
  - time-to-hit
  - adverse excursion
  - route-diff count / rescue count

No deployment / manifest overwrite / live runtime changes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from analyze_session_normal_shadow_performance import (
    ContractEvent,
    _floor_15m,
    _load_contract_maps_with_fallback,
    _parse_ist_dt,
)
import sandbox_cepe_specialist_dump_router_compare as dump_compare
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ARTIFACT_DIR = ROOT / "artifacts" / "research"
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
SHADOW_DB_PATH = ROOT / "data" / "shadow_db_runtime" / "nifty_options_master.shadow.duckdb"


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        fv = float(v)
    except Exception:
        return None
    return fv if fv == fv else None


def _median(values: Iterable[Optional[float]]) -> Optional[float]:
    arr = sorted(float(v) for v in values if v is not None)
    if not arr:
        return None
    return arr[len(arr) // 2]


def _session_date_from_row(row: Dict[str, Any]) -> Optional[str]:
    txt = str(row.get("entry_dt") or "").strip()
    dt = _parse_ist_dt(txt)
    if dt is None:
        return None
    return dt.date().isoformat()


def _bucket_key(group: Dict[str, Any]) -> Tuple[str, str]:
    return (str(group.get("symbol") or ""), str(group.get("bucket_ts") or ""))


def _row_key(row: Dict[str, Any]) -> Tuple[str, str, str, float, str]:
    dt = _parse_ist_dt(row.get("entry_dt"))
    bucket = _floor_15m(dt).isoformat() if dt is not None else ""
    return (
        str(row.get("symbol") or "").upper().strip(),
        str(row.get("option_type") or "").upper().strip(),
        str(row.get("expiry_date") or "").strip(),
        float(row.get("strike") or 0.0),
        bucket,
    )


def _rebuild_event(row: Dict[str, Any]) -> Optional[ContractEvent]:
    dt = _parse_ist_dt(row.get("entry_dt"))
    strike = _safe_float(row.get("strike"))
    entry_price = _safe_float(row.get("entry_price"))
    confidence = _safe_float(row.get("router_confidence_pct"))
    if dt is None or strike is None or entry_price is None or entry_price <= 0 or confidence is None:
        return None
    return ContractEvent(
        symbol=str(row.get("symbol") or "").upper().strip(),
        option_type=str(row.get("option_type") or "").upper().strip(),
        expiry_date=str(row.get("expiry_date") or "").strip(),
        strike=float(strike),
        entry_dt=dt,
        entry_price=float(entry_price),
        confidence_pct=float(confidence),
        is_allowed=bool(row.get("is_allowed", False)),
    )


def _evaluate_event_with_timing(
    contract_map: Dict[Tuple[str, str, str, float], List[Tuple[datetime, float, float, float]]],
    event: ContractEvent,
) -> Optional[Dict[str, Any]]:
    pts = contract_map.get((event.symbol, event.option_type, event.expiry_date, event.strike))
    if not pts or event.entry_price <= 0:
        return None
    entry_naive = event.entry_dt.replace(tzinfo=None)
    future = [pt for pt in pts if pt[0] >= entry_naive]
    if not future:
        return None

    target_15 = event.entry_price * 1.5
    target_20 = event.entry_price * 2.0
    max_high = max(pt[1] for pt in future)
    min_low = min(pt[2] for pt in future)
    last_close = future[-1][3]
    hit15_dt = next((pt[0] for pt in future if pt[1] >= target_15), None)
    hit20_dt = next((pt[0] for pt in future if pt[1] >= target_20), None)

    return {
        "hit_1p5x": bool(max_high >= target_15),
        "hit_2p0x": bool(max_high >= target_20),
        "minutes_to_1p5x": ((hit15_dt - entry_naive).total_seconds() / 60.0) if hit15_dt is not None else None,
        "minutes_to_2p0x": ((hit20_dt - entry_naive).total_seconds() / 60.0) if hit20_dt is not None else None,
        "max_ret_pct": (max_high / event.entry_price - 1.0) * 100.0,
        "close_ret_pct": (last_close / event.entry_price - 1.0) * 100.0,
        "mae_pct": (min_low / event.entry_price - 1.0) * 100.0,
    }


@dataclass(frozen=True)
class PolicyResult:
    selected: List[Dict[str, Any]]
    route_map: Dict[Tuple[str, str], str]
    rescue_count: int


def _argmax_with_meta(groups: List[Dict[str, Any]], *, ce_thr: Optional[float], pe_thr: Optional[float]) -> PolicyResult:
    selected: List[Dict[str, Any]] = []
    route_map: Dict[Tuple[str, str], str] = {}
    for group in groups:
        ce = group.get("CE")
        pe = group.get("PE")
        chosen = None
        if ce is None and pe is None:
            continue
        if ce is None:
            chosen = pe
        elif pe is None:
            chosen = ce
        else:
            ce_conf = float(ce.get("router_confidence_pct") or 0.0)
            pe_conf = float(pe.get("router_confidence_pct") or 0.0)
            chosen = ce if ce_conf >= pe_conf else pe
        if chosen is None:
            continue
        side = str(chosen.get("option_type") or "").upper()
        thr = ce_thr if side == "CE" else pe_thr
        conf = float(chosen.get("router_confidence_pct") or 0.0)
        if thr is None or conf < float(thr):
            continue
        selected.append(chosen)
        route_map[_bucket_key(group)] = side
    return PolicyResult(selected=selected, route_map=route_map, rescue_count=0)


def _guarded_dual_pass_rescue_with_meta(
    groups: List[Dict[str, Any]],
    *,
    ce_thr: Optional[float],
    pe_thr: Optional[float],
) -> PolicyResult:
    selected: List[Dict[str, Any]] = []
    route_map: Dict[Tuple[str, str], str] = {}
    rescue_count = 0
    for group in groups:
        ce = group.get("CE")
        pe = group.get("PE")
        if ce is None and pe is None:
            continue
        if ce is None or pe is None:
            chosen = ce if pe is None else pe
            side = str(chosen.get("option_type") or "").upper()
            thr = ce_thr if side == "CE" else pe_thr
            conf = float(chosen.get("router_confidence_pct") or 0.0)
            if thr is None or conf < float(thr):
                continue
            selected.append(chosen)
            route_map[_bucket_key(group)] = side
            continue

        ce_conf = float(ce.get("router_confidence_pct") or 0.0)
        pe_conf = float(pe.get("router_confidence_pct") or 0.0)
        ce_pass = ce_thr is not None and ce_conf >= float(ce_thr)
        pe_pass = pe_thr is not None and pe_conf >= float(pe_thr)
        if ce_pass and pe_pass:
            selected.append(ce)
            route_map[_bucket_key(group)] = "CE"
            if pe_conf > ce_conf:
                rescue_count += 1
            continue

        chosen = ce if ce_conf >= pe_conf else pe
        side = str(chosen.get("option_type") or "").upper()
        thr = ce_thr if side == "CE" else pe_thr
        conf = float(chosen.get("router_confidence_pct") or 0.0)
        if thr is None or conf < float(thr):
            continue
        selected.append(chosen)
        route_map[_bucket_key(group)] = side
    return PolicyResult(selected=selected, route_map=route_map, rescue_count=rescue_count)


def _summarize_policy_records(
    selected: List[Dict[str, Any]],
    *,
    lane_name: str,
) -> Dict[str, Any]:
    cache: Dict[str, Dict[Tuple[str, str, str, float], List[Tuple[datetime, float, float, float]]]] = {}
    enriched: List[Dict[str, Any]] = []
    for row in selected:
        session_date = _session_date_from_row(row)
        event = _rebuild_event(row)
        if session_date is None or event is None:
            continue
        if session_date not in cache:
            try:
                contract_map, _by_sem, _src = _load_contract_maps_with_fallback(DB_PATH, session_date, SHADOW_DB_PATH)
            except Exception:
                cache[session_date] = {}
            else:
                cache[session_date] = contract_map
        metrics = _evaluate_event_with_timing(cache.get(session_date) or {}, event)
        if metrics is None:
            continue
        item = dict(row)
        item.update(metrics)
        enriched.append(item)

    overall = {
        "trades": int(len(enriched)),
        "allowed_trades": int(sum(1 for row in enriched if bool(row.get("is_allowed")))),
        "success_1p5x": int(sum(1 for row in enriched if bool(row.get("hit_1p5x")))),
        "success_2p0x": int(sum(1 for row in enriched if bool(row.get("hit_2p0x")))),
    }
    if enriched:
        overall["success_rate_1p5x"] = roundish(overall["success_1p5x"] / len(enriched))
        overall["success_rate_2p0x"] = roundish(overall["success_2p0x"] / len(enriched))
        overall["median_minutes_to_1p5x"] = roundish(_median(row.get("minutes_to_1p5x") for row in enriched if bool(row.get("hit_1p5x"))))
        overall["median_minutes_to_2p0x"] = roundish(_median(row.get("minutes_to_2p0x") for row in enriched if bool(row.get("hit_2p0x"))))
        overall["median_mae_pct"] = roundish(_median(row.get("mae_pct") for row in enriched))
        overall["median_max_ret_pct"] = roundish(_median(row.get("max_ret_pct") for row in enriched))
        overall["median_close_ret_pct"] = roundish(_median(row.get("close_ret_pct") for row in enriched))

    per_side: Dict[str, Any] = {}
    for side in ("CE", "PE"):
        sub = [row for row in enriched if str(row.get("option_type") or "").upper() == side]
        block = {"trades": int(len(sub))}
        if sub:
            hit15 = int(sum(1 for row in sub if bool(row.get("hit_1p5x"))))
            hit20 = int(sum(1 for row in sub if bool(row.get("hit_2p0x"))))
            block.update(
                {
                    "success_1p5x": hit15,
                    "success_2p0x": hit20,
                    "success_rate_1p5x": roundish(hit15 / len(sub)),
                    "success_rate_2p0x": roundish(hit20 / len(sub)),
                    "median_minutes_to_1p5x": roundish(_median(row.get("minutes_to_1p5x") for row in sub if bool(row.get("hit_1p5x")))),
                    "median_minutes_to_2p0x": roundish(_median(row.get("minutes_to_2p0x") for row in sub if bool(row.get("hit_2p0x")))),
                    "median_mae_pct": roundish(_median(row.get("mae_pct") for row in sub)),
                    "median_max_ret_pct": roundish(_median(row.get("max_ret_pct") for row in sub)),
                }
            )
        per_side[side] = block

    time_regime: Dict[str, Any] = {}
    for row in enriched:
        bucket = str(row.get("time_bucket") or "UNKNOWN")
        block = time_regime.setdefault(bucket, {"trades": 0, "success_1p5x": 0, "success_2p0x": 0})
        block["trades"] += 1
        block["success_1p5x"] += int(bool(row.get("hit_1p5x")))
        block["success_2p0x"] += int(bool(row.get("hit_2p0x")))
    for bucket, block in time_regime.items():
        trades = int(block["trades"])
        block["success_rate_1p5x"] = roundish((block["success_1p5x"] / trades) if trades else None)
        block["success_rate_2p0x"] = roundish((block["success_2p0x"] / trades) if trades else None)

    return jsonify(
        {
            "lane": str(lane_name),
            "records_with_contract_path": int(len(enriched)),
            "overall": overall,
            "per_side": per_side,
            "time_regime": time_regime,
        }
    )


def _sample_route_diffs(
    groups: List[Dict[str, Any]],
    argmax_map: Dict[Tuple[str, str], str],
    guarded_map: Dict[Tuple[str, str], str],
    *,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    index = {_bucket_key(g): g for g in groups}
    for key, guarded_side in guarded_map.items():
        argmax_side = argmax_map.get(key)
        if argmax_side == guarded_side:
            continue
        group = index.get(key) or {}
        ce = group.get("CE") or {}
        pe = group.get("PE") or {}
        out.append(
            {
                "symbol": key[0],
                "bucket_ts": key[1],
                "argmax_side": argmax_side,
                "guarded_side": guarded_side,
                "ce_router_confidence_pct": _safe_float((ce or {}).get("router_confidence_pct")),
                "pe_router_confidence_pct": _safe_float((pe or {}).get("router_confidence_pct")),
            }
        )
    return jsonify(out[: int(limit)])


def _lane_compare(records: List[Dict[str, Any]], *, lane_name: str, min_side_trades: int) -> Dict[str, Any]:
    payload = dump_compare._lane_compare(records, min_side_trades=min_side_trades)
    groups = dump_compare._pair_groups(records)
    ce_thr = ((payload.get("side_thresholds") or {}).get("CE") or {}).get("threshold_conf_pct")
    pe_thr = ((payload.get("side_thresholds") or {}).get("PE") or {}).get("threshold_conf_pct")

    argmax = _argmax_with_meta(groups, ce_thr=ce_thr, pe_thr=pe_thr)
    guarded = _guarded_dual_pass_rescue_with_meta(groups, ce_thr=ce_thr, pe_thr=pe_thr)

    argmax_summary = _summarize_policy_records(argmax.selected, lane_name=lane_name)
    guarded_summary = _summarize_policy_records(guarded.selected, lane_name=lane_name)

    return jsonify(
        {
            "coverage": payload.get("coverage"),
            "side_thresholds": payload.get("side_thresholds"),
            "argmax_side_thresholds": argmax_summary,
            "ce_dual_pass_rescue": guarded_summary,
            "route_diff_count": int(sum(1 for key, side in guarded.route_map.items() if argmax.route_map.get(key) != side)),
            "rescue_count": int(guarded.rescue_count),
            "route_diff_samples": _sample_route_diffs(groups, argmax.route_map, guarded.route_map),
        }
    )


def build_report() -> Dict[str, Any]:
    dump_sets = dump_compare._load_dump_record_sets()
    return jsonify(
        {
            "generated_at": _now_iso(),
            "task": "Research-only shadow/offline compare for current argmax versus guarded CE dual-pass rescue router.",
            "lanes": {
                "shadow_index_challenger": _lane_compare(
                    dump_sets["shadow_index_challenger"],
                    lane_name="shadow_index_challenger",
                    min_side_trades=5,
                ),
                "ultra_index_reference": _lane_compare(
                    dump_sets["ultra_index"],
                    lane_name="ultra_index_reference",
                    min_side_trades=8,
                ),
            },
        }
    )


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Index Guarded Hybrid Shadow Compare")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Task: `{report.get('task')}`")
    lines.append("")
    for lane_name, lane in (report.get("lanes") or {}).items():
        lines.append(f"## {lane_name}")
        lines.append(f"- Coverage: `{lane.get('coverage')}`")
        lines.append(f"- Side thresholds: `{lane.get('side_thresholds')}`")
        lines.append(f"- Route diff count: `{lane.get('route_diff_count')}`")
        lines.append(f"- Rescue count: `{lane.get('rescue_count')}`")
        for policy_name in ("argmax_side_thresholds", "ce_dual_pass_rescue"):
            item = lane.get(policy_name) or {}
            overall = item.get("overall") or {}
            lines.append(
                f"- `{policy_name}`: trades=`{overall.get('trades')}` "
                f"1.5x=`{overall.get('success_rate_1p5x')}` "
                f"2.0x=`{overall.get('success_rate_2p0x')}` "
                f"minutes_to_1.5x=`{overall.get('median_minutes_to_1p5x')}` "
                f"mae=`{overall.get('median_mae_pct')}`"
            )
        lines.append(f"- Route diff samples: `{lane.get('route_diff_samples')}`")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report()
    ts = _now_ts()
    out_json = LOGS_DIR / f"sandbox_index_guarded_hybrid_shadow_compare_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_index_guarded_hybrid_shadow_compare_{ts}.md"
    latest_json = ARTIFACT_DIR / "index_guarded_hybrid_shadow_compare_latest.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
