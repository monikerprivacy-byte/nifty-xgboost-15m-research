#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import analyze_shadow_ultra_past_compare as past_compare
from analyze_session_normal_shadow_performance import (
    ContractEvent,
    INDEX_SYMBOLS,
    _evaluate_model_events,
    _floor_15m,
    _in_session,
    _load_contract_maps_with_fallback,
    _parse_ist_dt,
    _safe_float,
)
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


def _record_key(
    symbol: str,
    option_type: str,
    strike: float,
    expiry_date: str,
    entry_dt: datetime,
) -> Tuple[str, str, float, str, str]:
    return (
        str(symbol).upper().strip(),
        str(option_type).upper().strip(),
        float(strike),
        str(expiry_date).strip(),
        _floor_15m(entry_dt).isoformat(),
    )


def _router_dump_events(
    files: Iterable[Path],
    session_date: str,
    *,
    mode: str,
) -> Tuple[Dict[Any, ContractEvent], Dict[Any, Dict[str, Any]]]:
    events: Dict[Any, ContractEvent] = {}
    meta: Dict[Any, Dict[str, Any]] = {}
    for path in files:
        with path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                dt = _parse_ist_dt(row.get("ts_iso"))
                if not _in_session(dt, session_date):
                    continue
                symbol = str(row.get("symbol") or "").upper().strip()
                if not symbol:
                    continue
                if mode == "index" and symbol not in INDEX_SYMBOLS:
                    continue
                if mode == "stocks" and symbol in INDEX_SYMBOLS:
                    continue
                option_type = str(row.get("option_type") or row.get("side") or "").upper().strip()
                expiry_date = str(row.get("expiry_date") or "").strip()
                strike = _safe_float(row.get("strike"))
                price = _safe_float(row.get("contract_ltp") or row.get("current_price"))
                final_conf = _safe_float(row.get("confidence_pct"))
                router_conf = _safe_float(row.get("selection_confidence_pct"))
                if router_conf is None:
                    router_conf = final_conf
                if not option_type or not expiry_date or strike is None or price is None or price <= 0 or router_conf is None:
                    continue
                dedupe_key = (symbol, option_type, float(strike), expiry_date, _floor_15m(dt))
                if dedupe_key in events:
                    continue
                events[dedupe_key] = ContractEvent(
                    symbol=symbol,
                    option_type=option_type,
                    expiry_date=expiry_date,
                    strike=float(strike),
                    entry_dt=dt,
                    entry_price=float(price),
                    confidence_pct=float(router_conf),
                    is_allowed=bool(row.get("is_allowed", False)),
                )
                meta[dedupe_key] = {
                    "router_confidence_pct": float(router_conf),
                    "final_confidence_pct": float(final_conf) if final_conf is not None else None,
                    "selection_status": row.get("selection_status"),
                    "selected_side": row.get("selected_side"),
                    "trade": row.get("trade"),
                    "is_allowed": bool(row.get("is_allowed", False)),
                    "ts_iso": row.get("ts_iso"),
                }
    return events, meta


def _records_with_router_meta(
    records: List[Dict[str, Any]],
    meta: Dict[Any, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in records:
        entry_dt = _parse_ist_dt(row.get("entry_dt"))
        if entry_dt is None:
            continue
        strike = _safe_float(row.get("strike"))
        if strike is None:
            continue
        key = _record_key(
            str(row.get("symbol") or ""),
            str(row.get("option_type") or ""),
            float(strike),
            str(row.get("expiry_date") or ""),
            entry_dt,
        )
        extra = meta.get(key) or {}
        item = dict(row)
        item["router_confidence_pct"] = extra.get("router_confidence_pct", row.get("confidence_pct"))
        item["final_confidence_pct"] = extra.get("final_confidence_pct", row.get("confidence_pct"))
        item["selection_status"] = extra.get("selection_status")
        item["selected_side"] = extra.get("selected_side")
        item["trade"] = extra.get("trade")
        item["ts_iso"] = extra.get("ts_iso")
        out.append(item)
    return out


def _load_dump_record_sets() -> Dict[str, List[Dict[str, Any]]]:
    grouped = past_compare._iter_dump_files()
    ultra_index_records: List[Dict[str, Any]] = []
    ultra_stock_records: List[Dict[str, Any]] = []
    shadow_index_records: List[Dict[str, Any]] = []

    for session_date, files in grouped.items():
        try:
            contract_map, by_sem, _db_source = _load_contract_maps_with_fallback(
                DB_PATH,
                session_date,
                SHADOW_DB_PATH,
            )
        except Exception:
            continue

        ultra_index_events, ultra_index_meta = _router_dump_events(files, session_date, mode="index")
        ultra_stock_events, ultra_stock_meta = _router_dump_events(files, session_date, mode="stocks")
        if ultra_index_events:
            ultra_index_records.extend(
                _records_with_router_meta(
                    past_compare._dump_records_with_time(_evaluate_model_events(contract_map, ultra_index_events.values())),
                    ultra_index_meta,
                )
            )
        if ultra_stock_events:
            ultra_stock_records.extend(
                _records_with_router_meta(
                    past_compare._dump_records_with_time(_evaluate_model_events(contract_map, ultra_stock_events.values())),
                    ultra_stock_meta,
                )
            )

        shadow_events, _stats = past_compare._load_shadow_events(session_date, by_sem)
        if shadow_events.get("challenger"):
            challenger_records = past_compare._dump_records_with_time(
                _evaluate_model_events(contract_map, shadow_events["challenger"].values())
            )
            shadow_index_records.extend(_records_with_router_meta(challenger_records, {}))

    return {
        "ultra_index": ultra_index_records,
        "ultra_stocks": ultra_stock_records,
        "shadow_index_challenger": shadow_index_records,
    }


def _pair_bucket_key(row: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    dt = _parse_ist_dt(row.get("entry_dt"))
    symbol = str(row.get("symbol") or "").upper().strip()
    if dt is None or not symbol:
        return None
    return (symbol, _floor_15m(dt).isoformat())


def _pair_groups(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in records:
        key = _pair_bucket_key(row)
        if key is None:
            continue
        side = str(row.get("option_type") or "").upper().strip()
        if side not in {"CE", "PE"}:
            continue
        block = groups.setdefault(
            key,
            {
                "symbol": key[0],
                "bucket_ts": key[1],
                "CE": None,
                "PE": None,
            },
        )
        current = block.get(side)
        conf = _safe_float(row.get("router_confidence_pct"))
        curr_conf = _safe_float((current or {}).get("router_confidence_pct")) if isinstance(current, dict) else None
        if current is None or (conf is not None and (curr_conf is None or conf > curr_conf)):
            block[side] = row
    return list(groups.values())


def _summarize_selected(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = int(len(records))
    out: Dict[str, Any] = {
        "trades": total,
        "allowed_trades": int(sum(1 for row in records if bool(row.get("is_allowed")))),
        "success_1p5x": int(sum(1 for row in records if bool(row.get("hit_1p5x")))),
        "success_2p0x": int(sum(1 for row in records if bool(row.get("hit_2p0x")))),
    }
    if total > 0:
        out["success_rate_1p5x"] = roundish(out["success_1p5x"] / total)
        out["success_rate_2p0x"] = roundish(out["success_2p0x"] / total)
    per_side: Dict[str, Any] = {}
    for side in ("CE", "PE"):
        sub = [row for row in records if str(row.get("option_type") or "").upper() == side]
        block: Dict[str, Any] = {"trades": int(len(sub))}
        if sub:
            block["success_1p5x"] = int(sum(1 for row in sub if bool(row.get("hit_1p5x"))))
            block["success_2p0x"] = int(sum(1 for row in sub if bool(row.get("hit_2p0x"))))
            block["success_rate_1p5x"] = roundish(block["success_1p5x"] / len(sub))
            block["success_rate_2p0x"] = roundish(block["success_2p0x"] / len(sub))
            router_conf = sorted(float(row["router_confidence_pct"]) for row in sub if row.get("router_confidence_pct") is not None)
            final_conf = sorted(float(row["final_confidence_pct"]) for row in sub if row.get("final_confidence_pct") is not None)
            if router_conf:
                block["median_router_confidence_pct"] = roundish(router_conf[len(router_conf) // 2])
            if final_conf:
                block["median_final_confidence_pct"] = roundish(final_conf[len(final_conf) // 2])
        per_side[side] = block
    out["per_side"] = per_side
    return jsonify(out)


def _side_threshold_rows(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for thr in past_compare.CONF_THRESHOLDS:
        sub = [row for row in records if float(row.get("router_confidence_pct") or 0.0) >= float(thr)]
        summary = _summarize_selected(sub)
        rows.append(
            {
                "threshold_conf_pct": int(thr),
                "trades": int(summary.get("trades", 0) or 0),
                "success_1p5x": int(summary.get("success_1p5x", 0) or 0),
                "success_2p0x": int(summary.get("success_2p0x", 0) or 0),
                "success_rate_1p5x": summary.get("success_rate_1p5x"),
                "success_rate_2p0x": summary.get("success_rate_2p0x"),
            }
        )
    return rows


def _best_threshold(rows: List[Dict[str, Any]], *, min_trades: int) -> Dict[str, Any]:
    return past_compare._pick_best_threshold(rows, success_key="success_rate_1p5x", min_trades=min_trades)


def _policy_argmax(groups: List[Dict[str, Any]], *, ce_thr: Optional[float], pe_thr: Optional[float]) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    for group in groups:
        ce = group.get("CE")
        pe = group.get("PE")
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
        conf = float(chosen.get("router_confidence_pct") or 0.0)
        thr = ce_thr if side == "CE" else pe_thr
        if thr is None or conf < float(thr):
            continue
        selected.append(chosen)
    return selected


def _policy_ce_priority(groups: List[Dict[str, Any]], *, ce_thr: Optional[float], pe_thr: Optional[float]) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    for group in groups:
        ce = group.get("CE")
        pe = group.get("PE")
        if ce is not None and ce_thr is not None and float(ce.get("router_confidence_pct") or 0.0) >= float(ce_thr):
            selected.append(ce)
            continue
        if pe is not None and pe_thr is not None and float(pe.get("router_confidence_pct") or 0.0) >= float(pe_thr):
            selected.append(pe)
    return selected


def _coverage(groups: List[Dict[str, Any]]) -> Dict[str, Any]:
    both = sum(1 for g in groups if g.get("CE") is not None and g.get("PE") is not None)
    ce_only = sum(1 for g in groups if g.get("CE") is not None and g.get("PE") is None)
    pe_only = sum(1 for g in groups if g.get("CE") is None and g.get("PE") is not None)
    return {
        "groups": int(len(groups)),
        "both_side_groups": int(both),
        "ce_only_groups": int(ce_only),
        "pe_only_groups": int(pe_only),
    }


def _policy_score(summary: Dict[str, Any]) -> float:
    hit15 = float(summary.get("success_rate_1p5x") or 0.0)
    hit20 = float(summary.get("success_rate_2p0x") or 0.0)
    trades = int(summary.get("trades") or 0)
    counts = summary.get("per_side") or {}
    balanced = 1.0 if int((counts.get("CE") or {}).get("trades", 0) or 0) > 0 and int((counts.get("PE") or {}).get("trades", 0) or 0) > 0 else 0.0
    return (hit15 * 100.0) + (hit20 * 20.0) + min(trades, 100) * 0.05 + balanced * 3.0


def _lane_compare(records: List[Dict[str, Any]], *, min_side_trades: int) -> Dict[str, Any]:
    groups = _pair_groups(records)
    ce_rows = [g["CE"] for g in groups if g.get("CE") is not None]
    pe_rows = [g["PE"] for g in groups if g.get("PE") is not None]
    ce_sweep = _side_threshold_rows(ce_rows)
    pe_sweep = _side_threshold_rows(pe_rows)
    ce_best = _best_threshold(ce_sweep, min_trades=min_side_trades)
    pe_best = _best_threshold(pe_sweep, min_trades=min_side_trades)

    argmax_selected = _policy_argmax(
        groups,
        ce_thr=ce_best.get("threshold_conf_pct"),
        pe_thr=pe_best.get("threshold_conf_pct"),
    )
    ce_priority_selected = _policy_ce_priority(
        groups,
        ce_thr=ce_best.get("threshold_conf_pct"),
        pe_thr=pe_best.get("threshold_conf_pct"),
    )

    argmax_summary = _summarize_selected(argmax_selected)
    ce_priority_summary = _summarize_selected(ce_priority_selected)

    return jsonify(
        {
            "coverage": _coverage(groups),
            "side_thresholds": {
                "CE": ce_best,
                "PE": pe_best,
            },
            "side_sweeps": {
                "CE": ce_sweep,
                "PE": pe_sweep,
            },
            "policies": {
                "argmax_side_thresholds": argmax_summary,
                "ce_priority_thresholds": ce_priority_summary,
            },
            "policy_scores": {
                "argmax_side_thresholds": roundish(_policy_score(argmax_summary)),
                "ce_priority_thresholds": roundish(_policy_score(ce_priority_summary)),
            },
        }
    )


def build_report() -> Dict[str, Any]:
    dump_sets = _load_dump_record_sets()
    return jsonify(
        {
            "generated_at": _now_iso(),
            "task": "Research-only dump replay compare for specialist router policies using archived side-level confidence rows.",
            "scope_notes": [
                "This runner uses archived dump-side confidence as the router score proxy.",
                "When available, it prefers `selection_confidence_pct`; otherwise it falls back to `confidence_pct`.",
                "Representative side candidates are selected per symbol and floored 15m bucket by highest router confidence within that side.",
                "This is a dump replay gate/router study, not a retrain proof.",
            ],
            "dump_router_compare": {
                "ultra_index": _lane_compare(dump_sets["ultra_index"], min_side_trades=8),
                "ultra_stocks": _lane_compare(dump_sets["ultra_stocks"], min_side_trades=8),
                "shadow_index_challenger": _lane_compare(dump_sets["shadow_index_challenger"], min_side_trades=5),
            },
        }
    )


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# CE/PE Specialist Dump Router Compare")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append("- Goal: compare `argmax_side_thresholds` vs `ce_priority_thresholds` on archived dump replay using side-level dump confidence.")
    lines.append("")
    for lane_key in ("ultra_index", "ultra_stocks", "shadow_index_challenger"):
        lane = ((report.get("dump_router_compare") or {}).get(lane_key)) or {}
        lines.append(f"## {lane_key}")
        lines.append(f"- Coverage: `{lane.get('coverage')}`")
        lines.append(f"- Side thresholds: `{lane.get('side_thresholds')}`")
        scores = lane.get("policy_scores") or {}
        for name in ("argmax_side_thresholds", "ce_priority_thresholds"):
            summary = (lane.get("policies") or {}).get(name) or {}
            counts = summary.get("per_side") or {}
            lines.append(
                f"- `{name}`: trades=`{summary.get('trades')}` "
                f"1.5x=`{summary.get('success_rate_1p5x')}` "
                f"2.0x=`{summary.get('success_rate_2p0x')}` "
                f"sides=`CE {((counts.get('CE') or {}).get('trades'))} / PE {((counts.get('PE') or {}).get('trades'))}` "
                f"score=`{scores.get(name)}`"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report()
    ts = _now_ts()
    out_json = LOGS_DIR / f"cepe_specialist_dump_router_compare_{ts}.json"
    out_md = LOGS_DIR / f"cepe_specialist_dump_router_compare_{ts}.md"
    latest_json = ARTIFACT_DIR / "cepe_specialist_dump_router_compare_latest.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
