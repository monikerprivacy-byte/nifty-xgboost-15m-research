from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from utils.live_dump_reader import load_session_rows


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "data" / "live_intraday_snapshots.jsonl"


def _safe_float(raw: Any) -> float | None:
    try:
        return float(raw)
    except Exception:
        return None


def _pct_move(start: float, end: float) -> float:
    if not start:
        return 0.0
    return ((float(end) - float(start)) / float(start)) * 100.0


@dataclass
class PairEvent:
    ts: float
    ts_iso: str
    signal_seq: int
    underlying: float
    ce_conf: float
    pe_conf: float
    ce_strike: float
    pe_strike: float

    @property
    def selected_side(self) -> str:
        if self.ce_conf > self.pe_conf:
            return "CE"
        if self.pe_conf > self.ce_conf:
            return "PE"
        return "HOLD"

    @property
    def selected_conf(self) -> float:
        if self.selected_side == "CE":
            return self.ce_conf
        if self.selected_side == "PE":
            return self.pe_conf
        return max(self.ce_conf, self.pe_conf)


def _load_pair_events(rows: list[dict[str, Any]], session_date: str) -> dict[str, list[PairEvent]]:
    grouped: dict[str, dict[tuple[int, str], dict[str, dict[str, Any]]]] = defaultdict(dict)
    for row in rows:
        ts_iso = str(row.get("ts_iso", "") or "")
        if not ts_iso.startswith(session_date):
            continue
        symbol = str(row.get("symbol", "") or "").strip().upper()
        side = str(row.get("side") or row.get("option_type") or "").strip().upper()
        seq = row.get("signal_seq")
        ts = _safe_float(row.get("ts"))
        underlying = _safe_float(row.get("underlying"))
        conf = _safe_float(row.get("confidence_pct"))
        strike = _safe_float(row.get("strike"))
        if not symbol or side not in {"CE", "PE"} or seq is None or ts is None or underlying is None or conf is None or strike is None:
            continue
        key = (int(seq), str(ts_iso))
        pair = grouped[symbol].setdefault(key, {})
        pair[side] = row

    out: dict[str, list[PairEvent]] = {}
    for symbol, seq_map in grouped.items():
        events: list[PairEvent] = []
        for _, pair in sorted(seq_map.items(), key=lambda item: (_safe_float(item[1].get("CE", {}).get("ts")) or _safe_float(item[1].get("PE", {}).get("ts")) or 0.0, item[0][0])):
            if "CE" not in pair or "PE" not in pair:
                continue
            ce = pair["CE"]
            pe = pair["PE"]
            ts = _safe_float(ce.get("ts"))
            if ts is None:
                continue
            events.append(
                PairEvent(
                    ts=float(ts),
                    ts_iso=str(ce.get("ts_iso") or pe.get("ts_iso") or ""),
                    signal_seq=int(ce.get("signal_seq") or pe.get("signal_seq") or 0),
                    underlying=float(_safe_float(ce.get("underlying")) or _safe_float(pe.get("underlying")) or 0.0),
                    ce_conf=float(_safe_float(ce.get("confidence_pct")) or 0.0),
                    pe_conf=float(_safe_float(pe.get("confidence_pct")) or 0.0),
                    ce_strike=float(_safe_float(ce.get("strike")) or 0.0),
                    pe_strike=float(_safe_float(pe.get("strike")) or 0.0),
                )
            )
        out[symbol] = events
    return out


def analyze(path: Path | None, session_date: str, sticky_move_threshold_pct: float) -> dict[str, Any]:
    source, session_rows = load_session_rows(session_date, explicit_input=path, root=ROOT)
    data = _load_pair_events(session_rows, session_date)
    result: dict[str, Any] = {
        "session_date": session_date,
        "input_path": source.path,
        "input_kind": source.kind,
        "input_auto_resolved": bool(source.auto_resolved),
        "sticky_move_threshold_pct": float(sticky_move_threshold_pct),
        "symbols": {},
        "key_findings": [],
    }
    sticky_symbols: list[str] = []
    for symbol, events in sorted(data.items()):
        if len(events) < 2:
            continue
        exact_conf_repeats = 0
        side_repeats = 0
        side_flips = 0
        seq_changes = 0
        max_same_side_run_events = 1
        max_same_side_run_minutes = 0.0
        max_underlying_move_while_side_unchanged_pct = 0.0
        max_underlying_move_while_exact_conf_unchanged_pct = 0.0
        sticky_runs = 0
        run_start_idx = 0

        for idx in range(1, len(events)):
            prev = events[idx - 1]
            cur = events[idx]
            if cur.signal_seq != prev.signal_seq:
                seq_changes += 1
            if cur.selected_side == prev.selected_side:
                side_repeats += 1
            else:
                side_flips += 1
            if abs(cur.ce_conf - prev.ce_conf) < 1e-9 and abs(cur.pe_conf - prev.pe_conf) < 1e-9:
                exact_conf_repeats += 1

            if cur.selected_side != events[run_start_idx].selected_side:
                start = events[run_start_idx]
                move_pct = abs(_pct_move(start.underlying, prev.underlying))
                duration_min = max(0.0, (prev.ts - start.ts) / 60.0)
                max_same_side_run_events = max(max_same_side_run_events, idx - run_start_idx)
                max_same_side_run_minutes = max(max_same_side_run_minutes, duration_min)
                max_underlying_move_while_side_unchanged_pct = max(max_underlying_move_while_side_unchanged_pct, move_pct)
                if move_pct >= float(sticky_move_threshold_pct):
                    sticky_runs += 1
                run_start_idx = idx

            exact_anchor = prev
            move_same_conf = abs(_pct_move(exact_anchor.underlying, cur.underlying))
            if abs(cur.ce_conf - prev.ce_conf) < 1e-9 and abs(cur.pe_conf - prev.pe_conf) < 1e-9:
                max_underlying_move_while_exact_conf_unchanged_pct = max(
                    max_underlying_move_while_exact_conf_unchanged_pct,
                    move_same_conf,
                )

        start = events[run_start_idx]
        end = events[-1]
        move_pct = abs(_pct_move(start.underlying, end.underlying))
        duration_min = max(0.0, (end.ts - start.ts) / 60.0)
        max_same_side_run_events = max(max_same_side_run_events, len(events) - run_start_idx)
        max_same_side_run_minutes = max(max_same_side_run_minutes, duration_min)
        max_underlying_move_while_side_unchanged_pct = max(max_underlying_move_while_side_unchanged_pct, move_pct)
        if move_pct >= float(sticky_move_threshold_pct):
            sticky_runs += 1

        summary = {
            "events": len(events),
            "seq_changes": int(seq_changes),
            "side_flips": int(side_flips),
            "side_repeat_rate_pct": round((100.0 * side_repeats) / max(1, len(events) - 1), 2),
            "exact_conf_repeat_rate_pct": round((100.0 * exact_conf_repeats) / max(1, len(events) - 1), 2),
            "max_same_side_run_events": int(max_same_side_run_events),
            "max_same_side_run_minutes": round(max_same_side_run_minutes, 2),
            "max_underlying_move_while_side_unchanged_pct": round(max_underlying_move_while_side_unchanged_pct, 3),
            "max_underlying_move_while_exact_conf_unchanged_pct": round(max_underlying_move_while_exact_conf_unchanged_pct, 3),
            "sticky_runs_over_threshold": int(sticky_runs),
            "first_selected_side": events[0].selected_side,
            "last_selected_side": events[-1].selected_side,
        }
        result["symbols"][symbol] = summary
        if sticky_runs > 0:
            sticky_symbols.append(symbol)

    if sticky_symbols:
        result["key_findings"].append(f"sticky_symbols={','.join(sorted(sticky_symbols))}")
    else:
        result["key_findings"].append("no_sticky_symbols_over_threshold")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit signal stickiness vs underlying movement from live snapshot/dump rows.")
    ap.add_argument("--input", default="", help="Optional snapshot/dump/parquet path. Empty auto-resolves by session date.")
    ap.add_argument("--date", required=True, help="Session date YYYY-MM-DD")
    ap.add_argument("--sticky-move-threshold-pct", type=float, default=0.6)
    ap.add_argument("--json-out", default="", help="Optional output json path.")
    args = ap.parse_args()

    result = analyze(
        Path(args.input).expanduser().resolve() if str(args.input or "").strip() else None,
        args.date,
        sticky_move_threshold_pct=float(args.sticky_move_threshold_pct),
    )
    text = json.dumps(result, indent=2)
    print(text)
    if args.json_out:
        out = Path(args.json_out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
