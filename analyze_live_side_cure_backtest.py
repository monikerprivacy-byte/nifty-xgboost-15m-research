from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_SNAPSHOTS = ROOT / "data" / "live_intraday_snapshots.jsonl"


def _pct_move(start: float, end: float) -> float:
    if not start:
        return 0.0
    return ((float(end) - float(start)) / float(start)) * 100.0


def _side_correct(side: str, future_move_pct: float, move_eps_pct: float) -> bool | None:
    if abs(float(future_move_pct)) < float(move_eps_pct):
        return None
    side_u = str(side or "").strip().upper()
    if side_u == "CE":
        return bool(future_move_pct > 0)
    if side_u == "PE":
        return bool(future_move_pct < 0)
    return None


def _load_pairs(path: Path, session_date: str, symbols: list[str]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, dict[int, dict[str, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    with path.open() as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except Exception:
                continue
            if str(row.get("ts_iso", "") or "")[:10] != session_date:
                continue
            symbol = str(row.get("symbol", "") or "").strip().upper()
            side = str(row.get("side", "") or "").strip().upper()
            seq = row.get("signal_seq")
            if symbol not in symbols or side not in {"CE", "PE"} or seq is None:
                continue
            grouped[symbol][int(seq)][side] = row

    out: dict[str, list[dict[str, Any]]] = {}
    for symbol in symbols:
        seq_rows: list[dict[str, Any]] = []
        for seq in sorted(grouped[symbol]):
            pair = grouped[symbol][seq]
            if "CE" not in pair or "PE" not in pair:
                continue
            ce = pair["CE"]
            pe = pair["PE"]
            ts = ce.get("ts") or pe.get("ts")
            underlying = ce.get("underlying") or pe.get("underlying")
            if ts is None or underlying is None:
                continue
            seq_rows.append(
                {
                    "seq": int(seq),
                    "ts": float(ts),
                    "ts_iso": ce.get("ts_iso") or pe.get("ts_iso"),
                    "underlying": float(underlying),
                    "ce_conf": float(ce.get("confidence_pct") or 0.0),
                    "pe_conf": float(pe.get("confidence_pct") or 0.0),
                    "ce_strike": ce.get("strike"),
                    "pe_strike": pe.get("strike"),
                }
            )
        out[symbol] = seq_rows
    return out


def _dominant_side(ce_conf: float, pe_conf: float) -> str:
    if float(ce_conf) > float(pe_conf):
        return "CE"
    if float(pe_conf) > float(ce_conf):
        return "PE"
    return "HOLD"


def evaluate_session(
    snapshots: Path,
    *,
    session_date: str,
    symbols: list[str],
    future_steps: int,
    move_eps_pct: float,
    anchor_min_age_sec: float,
    anchor_ignore_pct: float,
    anchor_penalty_per_pct: float,
    anchor_penalty_cap_pct: float,
    switch_delta_pct: float,
) -> dict[str, Any]:
    data = _load_pairs(snapshots, session_date, symbols)
    per_symbol: dict[str, Any] = {}
    overall = {
        "baseline_n": 0,
        "baseline_ok": 0,
        "cure_n": 0,
        "cure_ok": 0,
        "flips": 0,
    }

    for symbol, rows in data.items():
        baseline_n = baseline_ok = 0
        cure_n = cure_ok = 0
        flips = 0
        selected_side: str | None = None
        anchor_underlying: float | None = None
        anchor_ts: float | None = None

        for i, row in enumerate(rows):
            if i + future_steps >= len(rows):
                break
            future_move_pct = _pct_move(row["underlying"], rows[i + future_steps]["underlying"])
            raw_side = _dominant_side(row["ce_conf"], row["pe_conf"])

            base_res = _side_correct(raw_side, future_move_pct, move_eps_pct)
            if base_res is not None:
                baseline_n += 1
                baseline_ok += int(bool(base_res))

            if selected_side is None:
                selected_side = raw_side if raw_side != "HOLD" else "CE"
                anchor_underlying = float(row["underlying"])
                anchor_ts = float(row["ts"])

            ce_adj = float(row["ce_conf"])
            pe_adj = float(row["pe_conf"])
            age_sec = max(0.0, float(row["ts"]) - float(anchor_ts or row["ts"]))
            if (
                anchor_underlying is not None
                and anchor_underlying > 0
                and age_sec >= float(anchor_min_age_sec)
            ):
                move_from_anchor_pct = _pct_move(float(anchor_underlying), float(row["underlying"]))
                penalty_pct = 0.0
                if selected_side == "CE" and move_from_anchor_pct < -float(anchor_ignore_pct):
                    penalty_pct = min(
                        float(anchor_penalty_cap_pct),
                        max(0.0, abs(float(move_from_anchor_pct)) - float(anchor_ignore_pct))
                        * float(anchor_penalty_per_pct),
                    )
                    ce_adj = ce_adj * max(0.0, 1.0 - (penalty_pct / 100.0))
                elif selected_side == "PE" and move_from_anchor_pct > float(anchor_ignore_pct):
                    penalty_pct = min(
                        float(anchor_penalty_cap_pct),
                        max(0.0, abs(float(move_from_anchor_pct)) - float(anchor_ignore_pct))
                        * float(anchor_penalty_per_pct),
                    )
                    pe_adj = pe_adj * max(0.0, 1.0 - (penalty_pct / 100.0))

            candidate_side = _dominant_side(ce_adj, pe_adj)
            if candidate_side == "HOLD":
                candidate_side = selected_side
            current_conf = ce_adj if selected_side == "CE" else pe_adj
            candidate_conf = ce_adj if candidate_side == "CE" else pe_adj
            if (
                candidate_side != selected_side
                and float(candidate_conf) >= float(current_conf) + float(switch_delta_pct)
            ):
                selected_side = candidate_side
                anchor_underlying = float(row["underlying"])
                anchor_ts = float(row["ts"])
                flips += 1

            cure_res = _side_correct(selected_side, future_move_pct, move_eps_pct)
            if cure_res is not None:
                cure_n += 1
                cure_ok += int(bool(cure_res))

        per_symbol[symbol] = {
            "rows": len(rows),
            "baseline_n": baseline_n,
            "baseline_ok": baseline_ok,
            "baseline_acc_pct": round((baseline_ok / baseline_n) * 100.0, 2) if baseline_n else None,
            "cure_n": cure_n,
            "cure_ok": cure_ok,
            "cure_acc_pct": round((cure_ok / cure_n) * 100.0, 2) if cure_n else None,
            "delta_acc_pct": (
                round(((cure_ok / cure_n) - (baseline_ok / baseline_n)) * 100.0, 2)
                if baseline_n and cure_n
                else None
            ),
            "flips": flips,
        }
        overall["baseline_n"] += baseline_n
        overall["baseline_ok"] += baseline_ok
        overall["cure_n"] += cure_n
        overall["cure_ok"] += cure_ok
        overall["flips"] += flips

    baseline_acc = (overall["baseline_ok"] / overall["baseline_n"] * 100.0) if overall["baseline_n"] else None
    cure_acc = (overall["cure_ok"] / overall["cure_n"] * 100.0) if overall["cure_n"] else None
    return {
        "session_date": session_date,
        "future_steps": int(future_steps),
        "move_eps_pct": float(move_eps_pct),
        "params": {
            "anchor_min_age_sec": float(anchor_min_age_sec),
            "anchor_ignore_pct": float(anchor_ignore_pct),
            "anchor_penalty_per_pct": float(anchor_penalty_per_pct),
            "anchor_penalty_cap_pct": float(anchor_penalty_cap_pct),
            "switch_delta_pct": float(switch_delta_pct),
        },
        "overall": {
            **overall,
            "baseline_acc_pct": round(baseline_acc, 2) if baseline_acc is not None else None,
            "cure_acc_pct": round(cure_acc, 2) if cure_acc is not None else None,
            "delta_acc_pct": round(cure_acc - baseline_acc, 2) if (baseline_acc is not None and cure_acc is not None) else None,
        },
        "symbols": per_symbol,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Rolling backtest for live side cure on snapshot session data.")
    ap.add_argument("--snapshots", default=str(DEFAULT_SNAPSHOTS))
    ap.add_argument("--date", required=True, help="Session date YYYY-MM-DD")
    ap.add_argument("--symbols", default="RELIANCE,SBIN,BHARTIARTL,ICICIBANK,NIFTY,BANKNIFTY")
    ap.add_argument("--future-steps", type=int, default=3)
    ap.add_argument("--move-eps-pct", type=float, default=0.05)
    ap.add_argument("--anchor-min-age-sec", type=float, default=120.0)
    ap.add_argument("--anchor-ignore-pct", type=float, default=0.15)
    ap.add_argument("--anchor-penalty-per-pct", type=float, default=18.0)
    ap.add_argument("--anchor-penalty-cap-pct", type=float, default=45.0)
    ap.add_argument("--switch-delta-pct", type=float, default=0.6)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    result = evaluate_session(
        Path(args.snapshots).expanduser().resolve(),
        session_date=args.date,
        symbols=[s.strip().upper() for s in str(args.symbols).split(",") if s.strip()],
        future_steps=int(args.future_steps),
        move_eps_pct=float(args.move_eps_pct),
        anchor_min_age_sec=float(args.anchor_min_age_sec),
        anchor_ignore_pct=float(args.anchor_ignore_pct),
        anchor_penalty_per_pct=float(args.anchor_penalty_per_pct),
        anchor_penalty_cap_pct=float(args.anchor_penalty_cap_pct),
        switch_delta_pct=float(args.switch_delta_pct),
    )

    print(json.dumps(result, indent=2))
    if args.json_out:
        out = Path(args.json_out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
