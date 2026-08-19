from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from analyze_session_normal_shadow_performance import (
    DEFAULT_DB,
    DEFAULT_SHADOW_DB,
    INDEX_SYMBOLS,
    IST,
    _evaluate_event,
    _floor_15m,
    _in_session,
    _load_contract_maps_with_fallback,
    _parse_ist_dt,
    _safe_float,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_SNAPSHOTS = ROOT / "data" / "live_intraday_snapshots.jsonl"


@dataclass(frozen=True)
class GateEvent:
    symbol: str
    option_type: str
    expiry_date: str
    strike: float
    entry_dt: datetime
    entry_price: float
    confidence_pct: float
    auto_quality_pass: bool
    atm_corr_gate_reasons: tuple[str, ...]
    threshold_pass_breakdown: dict[str, bool]
    entry_block_reason: str
    is_allowed: bool = False

    @property
    def segment(self) -> str:
        return "INDEX" if self.symbol in INDEX_SYMBOLS else "STOCKS"


def _load_gate_events(path: Path, session_date: str) -> dict[tuple[str, str, float, str, datetime], GateEvent]:
    events: dict[tuple[str, str, float, str, datetime], GateEvent] = {}
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            dt = _parse_ist_dt(row.get("ts_iso"))
            if not _in_session(dt, session_date):
                continue
            symbol = str(row.get("symbol") or "").upper().strip()
            option_type = str(row.get("option_type") or row.get("side") or "").upper().strip()
            expiry_date = str(row.get("expiry_date") or "").strip()
            strike = _safe_float(row.get("strike"))
            price = _safe_float(row.get("contract_ltp"))
            confidence_pct = _safe_float(row.get("confidence_pct"))
            if not symbol or not option_type or not expiry_date or strike is None or price is None or price <= 0 or confidence_pct is None:
                continue
            breakdown = row.get("threshold_pass_breakdown") or {}
            if not isinstance(breakdown, dict):
                breakdown = {}
            dedupe_key = (symbol, option_type, float(strike), expiry_date, _floor_15m(dt))
            events.setdefault(
                dedupe_key,
                GateEvent(
                    symbol=symbol,
                    option_type=option_type,
                    expiry_date=expiry_date,
                    strike=float(strike),
                    entry_dt=dt,
                    entry_price=float(price),
                    confidence_pct=float(confidence_pct),
                    auto_quality_pass=bool(row.get("auto_quality_pass", False)),
                    atm_corr_gate_reasons=tuple(str(x) for x in (row.get("atm_corr_gate_reasons") or []) if str(x)),
                    threshold_pass_breakdown={str(k): bool(v) for k, v in breakdown.items()},
                    entry_block_reason=str(row.get("entry_block_reason") or "").strip(),
                    is_allowed=bool(row.get("is_allowed", False)),
                ),
            )
    return events


def _policy_pass(ev: GateEvent, *, min_conf: float, relax_min_gain: bool, relax_rr: bool) -> bool:
    if ev.confidence_pct < float(min_conf):
        return False
    if not ev.auto_quality_pass:
        return False
    if ev.atm_corr_gate_reasons:
        return False
    if ev.entry_block_reason in {"prediction_pending", "prediction_timeout", "entry_quote_not_live_or_stale"}:
        return False
    checks = dict(ev.threshold_pass_breakdown or {})
    for key in ("direction", "spike", "score", "max_stop_pct"):
        if key in checks and not bool(checks[key]):
            return False
    if not relax_min_gain and ("min_gain" in checks) and (not bool(checks["min_gain"])):
        return False
    if not relax_rr and ("rr_ratio" in checks) and (not bool(checks["rr_ratio"])):
        return False
    return True


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    count = len(rows)
    hit_1p5x = sum(1 for r in rows if bool(r.get("hit_1p5x")))
    hit_2p0x = sum(1 for r in rows if bool(r.get("hit_2p0x")))
    return {
        "count": int(count),
        "hit_rate_1p5x": round((100.0 * hit_1p5x) / count, 2),
        "hit_rate_2p0x": round((100.0 * hit_2p0x) / count, 2),
        "avg_confidence_pct": round(sum(float(r["confidence_pct"]) for r in rows) / count, 2),
        "avg_max_ret_pct": round(sum(float(r["max_ret_pct"]) for r in rows) / count, 2),
        "avg_close_ret_pct": round(sum(float(r["close_ret_pct"]) for r in rows) / count, 2),
    }


def _candidate_score(summary: dict[str, Any], min_count: int) -> float:
    count = int(summary.get("count", 0) or 0)
    if count < min_count:
        return -1e9 + count
    return (
        float(summary.get("hit_rate_1p5x", 0.0) or 0.0)
        + 0.35 * float(summary.get("hit_rate_2p0x", 0.0) or 0.0)
        + min(count, min_count * 2) / max(1.0, float(min_count * 2))
    )


def analyze(
    snapshots: Path,
    *,
    session_dates: list[str],
    db_path: Path,
    shadow_db_path: Path,
) -> dict[str, Any]:
    all_events: list[GateEvent] = []
    contract_map: dict[tuple[str, str, str, float], list[tuple[datetime, float, float, float]]] = {}
    db_sources: dict[str, str] = {}
    for session_date in session_dates:
        c_map, _, db_source = _load_contract_maps_with_fallback(db_path, session_date, shadow_db_path)
        contract_map.update(c_map)
        db_sources[session_date] = db_source
        all_events.extend(_load_gate_events(snapshots, session_date).values())

    evaluated: dict[str, list[dict[str, Any]]] = {"INDEX": [], "STOCKS": []}
    for ev in all_events:
        out = _evaluate_event(contract_map, ev)
        if not out:
            continue
        out["confidence_pct"] = ev.confidence_pct
        out["segment"] = ev.segment
        out["entry_block_reason"] = ev.entry_block_reason
        out["threshold_pass_breakdown"] = ev.threshold_pass_breakdown
        out["auto_quality_pass"] = ev.auto_quality_pass
        out["atm_corr_gate_reasons"] = list(ev.atm_corr_gate_reasons)
        evaluated[ev.segment].append({"event": ev, "eval": out})

    confidence_grid = [35.0, 40.0, 45.0, 50.0, 55.0]
    policy_grid = [
        {"relax_min_gain": False, "relax_rr": False, "label": "strict"},
        {"relax_min_gain": True, "relax_rr": False, "label": "relax_gain_only"},
        {"relax_min_gain": False, "relax_rr": True, "label": "relax_rr_only"},
        {"relax_min_gain": True, "relax_rr": True, "label": "relax_gain_rr"},
    ]
    min_count_by_segment = {"INDEX": 8, "STOCKS": 20}

    report: dict[str, Any] = {
        "session_dates": session_dates,
        "db_sources": db_sources,
        "segments": {},
        "recommended_config": {},
    }
    for segment, rows in evaluated.items():
        candidates: list[dict[str, Any]] = []
        for min_conf in confidence_grid:
            for policy in policy_grid:
                allowed_rows: list[dict[str, Any]] = []
                for row in rows:
                    ev: GateEvent = row["event"]
                    if _policy_pass(
                        ev,
                        min_conf=min_conf,
                        relax_min_gain=bool(policy["relax_min_gain"]),
                        relax_rr=bool(policy["relax_rr"]),
                    ):
                        allowed_rows.append(row["eval"])
                summary = _summarize(allowed_rows)
                candidate = {
                    "segment": segment,
                    "min_confidence_pct": float(min_conf),
                    "relax_min_gain": bool(policy["relax_min_gain"]),
                    "relax_rr_ratio": bool(policy["relax_rr"]),
                    "policy_label": str(policy["label"]),
                    **summary,
                }
                candidate["_score"] = _candidate_score(summary, min_count_by_segment[segment])
                candidates.append(candidate)
        candidates.sort(key=lambda r: (-float(r["_score"]), -int(r.get("count", 0)), float(r["min_confidence_pct"])))
        best = candidates[0] if candidates else {}
        report["segments"][segment] = {
            "rows_evaluated": int(len(rows)),
            "top_candidates": [{k: v for k, v in cand.items() if not k.startswith("_")} for cand in candidates[:10]],
            "recommended": {k: v for k, v in best.items() if not k.startswith("_")},
        }
        if best:
            seg_key = "index" if segment == "INDEX" else "stocks"
            rec_cfg = {
                f"min_signal_confidence_pct_{seg_key}": float(best["min_confidence_pct"]),
            }
            # Lower min_gain / rr only when the winning profile required the relaxation.
            if bool(best.get("relax_min_gain")):
                rec_cfg[f"live_predictor_min_gain_pct_{seg_key}"] = 3.0 if segment == "INDEX" else 2.5
            if bool(best.get("relax_rr_ratio")):
                rec_cfg[f"live_predictor_rr_ratio_min_{seg_key}"] = 1.1 if segment == "INDEX" else 1.0
            report["recommended_config"].update(rec_cfg)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Research best per-segment live gate profile from real session evidence.")
    ap.add_argument("--snapshots", default=str(DEFAULT_SNAPSHOTS))
    ap.add_argument("--dates", required=True, help="Comma-separated session dates YYYY-MM-DD")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--shadow-db", default=str(DEFAULT_SHADOW_DB))
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    report = analyze(
        Path(args.snapshots).expanduser().resolve(),
        session_dates=[x.strip() for x in str(args.dates).split(",") if x.strip()],
        db_path=Path(args.db).expanduser().resolve(),
        shadow_db_path=Path(args.shadow_db).expanduser().resolve(),
    )
    payload = json.dumps(report, indent=2)
    print(payload)
    if args.json_out:
        out = Path(args.json_out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
