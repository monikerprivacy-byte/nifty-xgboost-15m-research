#!/usr/bin/env python3
from __future__ import annotations

import json
import argparse
from collections import defaultdict
from datetime import datetime, time
from pathlib import Path
from statistics import mean, median
from typing import Any

from utils.live_dump_reader import discover_session_dates, load_session_rows


ROOT = Path(__file__).resolve().parent
MIN_DATE = "2026-03-01"
MAX_DATE = "2026-03-31"
SYMBOL = "NIFTY"
LOCAL_OFFSET = "+05:30"


def parse_ts(raw: Any) -> datetime | None:
    text = str(raw or "")
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    if "T" in text and ("+" not in text[10:] and "-" not in text[10:]):
        text = text + LOCAL_OFFSET
    return datetime.fromisoformat(text)


def confidence_of(row: dict[str, Any]) -> float | None:
    for key in (
        "confidence_pct",
        "selection_confidence_pct",
        "candidate_prob_pct",
        "composite_confidence_pct",
    ):
        value = row.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except Exception:
            continue
    return None


def load_rows(root: Path, min_date: str, max_date: str) -> dict[str, list[dict[str, Any]]]:
    rows_by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for session_date in discover_session_dates(root=root, min_date=min_date):
        if session_date > max_date:
            continue
        _source, rows = load_session_rows(session_date, root=root)
        for raw in rows:
            if raw.get("record_type"):
                continue
            if raw.get("symbol") != SYMBOL or raw.get("option_type") not in ("CE", "PE"):
                continue
            ts = parse_ts(raw.get("ts_iso"))
            if ts is None:
                continue
            row = dict(raw)
            row["_ts"] = ts
            row["_day"] = ts.date().isoformat()
            rows_by_day[row["_day"]].append(row)

    deduped: dict[str, list[dict[str, Any]]] = {}
    for day, rows in rows_by_day.items():
        unique: dict[tuple[Any, ...], dict[str, Any]] = {}
        for row in rows:
            key = (
                row["_ts"],
                row.get("option_type"),
                float(row.get("strike") or 0.0),
                str(row.get("expiry_date") or ""),
                float(row.get("contract_ltp") or -1.0),
            )
            unique[key] = row
        deduped[day] = sorted(
            unique.values(),
            key=lambda r: (r["_ts"], r.get("option_type"), float(r.get("strike") or 0.0)),
        )
    return deduped


def pick_trade(
    day_rows: list[dict[str, Any]],
    *,
    cutoff_sec: int,
    min_conf: float | None,
    delta_floor: float = 0.25,
) -> dict[str, Any] | None:
    obs = [
        row
        for row in day_rows
        if time(9, 15, 1) <= row["_ts"].timetz().replace(tzinfo=None) <= time(9, 15, cutoff_sec)
    ]
    if not obs:
        return None

    per_side: dict[str, dict[str, Any]] = {}
    for side in ("CE", "PE"):
        side_rows = [
            row
            for row in obs
            if row.get("option_type") == side
            and confidence_of(row) is not None
            and row.get("contract_ltp") is not None
            and row.get("underlying") is not None
        ]
        if not side_rows:
            continue
        side_rows = sorted(side_rows, key=lambda row: row["_ts"])
        first = side_rows[0]
        last = side_rows[-1]
        per_side[side] = {
            "first": first,
            "last": last,
            "first_conf": confidence_of(first),
            "last_conf": confidence_of(last),
            "delta": confidence_of(last) - confidence_of(first),
        }

    if set(per_side) != {"CE", "PE"}:
        return None

    ce = per_side["CE"]
    pe = per_side["PE"]
    if abs(ce["delta"] - pe["delta"]) >= delta_floor:
        chosen = "CE" if ce["delta"] > pe["delta"] else "PE"
        basis = "delta"
    else:
        chosen = "CE" if ce["last_conf"] >= pe["last_conf"] else "PE"
        basis = "last_conf"

    entry = per_side[chosen]["last"]
    entry_conf = per_side[chosen]["last_conf"]
    if min_conf is not None and entry_conf < min_conf:
        return None

    path = [
        row
        for row in day_rows
        if row.get("option_type") == chosen
        and str(row.get("expiry_date") or "") == str(entry.get("expiry_date") or "")
        and float(row.get("strike") or 0.0) == float(entry.get("strike") or 0.0)
        and row["_ts"] >= entry["_ts"]
        and row.get("contract_ltp") is not None
        and row.get("underlying") is not None
    ]
    path = sorted(path, key=lambda row: row["_ts"])
    if not path:
        return None

    minute_rows = [row for row in day_rows if row.get("underlying") is not None]
    minute_stats: dict[str, dict[str, float]] = {}
    for hhmm in (
        "09:15",
        "09:16",
        "09:17",
        "09:18",
        "09:19",
        "09:20",
        "09:21",
        "09:22",
        "09:23",
        "09:24",
        "09:25",
        "09:26",
        "09:27",
        "09:28",
        "09:29",
        "09:30",
    ):
        bucket = [float(row["underlying"]) for row in minute_rows if row["_ts"].strftime("%H:%M") == hhmm]
        if bucket:
            minute_stats[hhmm] = {"low": min(bucket), "high": max(bucket)}
    if "09:15" not in minute_stats:
        return None

    stop_ref = minute_stats["09:15"]["low"] if chosen == "CE" else minute_stats["09:15"]["high"]
    return {
        "day": entry["_day"],
        "chosen_side": chosen,
        "basis": basis,
        "entry": entry,
        "entry_conf": entry_conf,
        "ce_last_conf": ce["last_conf"],
        "pe_last_conf": pe["last_conf"],
        "ce_delta": ce["delta"],
        "pe_delta": pe["delta"],
        "path": path,
        "minute_stats": minute_stats,
        "stop_ref": stop_ref,
    }


def summarize_trade(trade: dict[str, Any], exit_row: dict[str, Any], reason: str) -> dict[str, Any]:
    entry_px = float(trade["entry"]["contract_ltp"])
    exit_px = float(exit_row["contract_ltp"])
    returns = [(float(row["contract_ltp"]) / entry_px - 1.0) * 100.0 for row in trade["path"]]
    hit_1p5x = any(float(row["contract_ltp"]) >= entry_px * 1.5 for row in trade["path"])
    hit_2p0x = any(float(row["contract_ltp"]) >= entry_px * 2.0 for row in trade["path"])

    path_until = []
    if hit_1p5x:
        for row in trade["path"]:
            path_until.append(row)
            if float(row["contract_ltp"]) >= entry_px * 1.5:
                break
    else:
        path_until = trade["path"]

    mae_before_1p5 = min(
        (float(row["contract_ltp"]) / entry_px - 1.0) * 100.0 for row in path_until
    )
    return {
        "day": trade["day"],
        "side": trade["chosen_side"],
        "entry_ts": trade["entry"]["_ts"].isoformat(),
        "entry_px": entry_px,
        "exit_ts": exit_row["_ts"].isoformat(),
        "exit_px": exit_px,
        "ret_pct": (exit_px / entry_px - 1.0) * 100.0,
        "max_ret_pct": max(returns),
        "min_ret_pct": min(returns),
        "hit_1p5x": hit_1p5x,
        "hit_2p0x": hit_2p0x,
        "mae_before_1p5_pct": mae_before_1p5,
        "reason": reason,
        "entry_conf": trade["entry_conf"],
        "strike": trade["entry"]["strike"],
        "expiry": trade["entry"]["expiry_date"],
        "stop_ref": trade["stop_ref"],
    }


def simulate_fixed(trade: dict[str, Any], exit_hhmm: str) -> dict[str, Any]:
    stop_ref = trade["stop_ref"]
    side = trade["chosen_side"]
    for row in trade["path"][1:]:
        hhmm = row["_ts"].strftime("%H:%M")
        underlying = float(row["underlying"])
        if (side == "CE" and underlying <= stop_ref) or (side == "PE" and underlying >= stop_ref):
            return summarize_trade(trade, row, "UNDERLYING_STOP")
        if hhmm >= exit_hhmm:
            return summarize_trade(trade, row, f"FIXED_{exit_hhmm}")
    return summarize_trade(trade, trade["path"][-1], f"LAST_{exit_hhmm}")


def simulate_minute_trail(trade: dict[str, Any], *, start_hhmm: str) -> dict[str, Any]:
    side = trade["chosen_side"]
    trail = trade["stop_ref"]
    for row in trade["path"][1:]:
        hhmm = row["_ts"].strftime("%H:%M")
        if hhmm >= start_hhmm:
            completed = [m for m in trade["minute_stats"] if "09:16" <= m < hhmm]
            if completed:
                if side == "CE":
                    trail = max(trail, max(trade["minute_stats"][m]["low"] for m in completed))
                else:
                    trail = min(trail, min(trade["minute_stats"][m]["high"] for m in completed))
        underlying = float(row["underlying"])
        if (side == "CE" and underlying <= trail) or (side == "PE" and underlying >= trail):
            return summarize_trade(trade, row, f"MINUTE_TRAIL_{start_hhmm}")
    return summarize_trade(trade, trade["path"][-1], f"LAST_MINUTE_TRAIL_{start_hhmm}")


def simulate_profit_trail(
    trade: dict[str, Any],
    *,
    arm_pct: float,
    gap_pct: float,
    trail_start_hhmm: str = "09:16",
    hard_target_pct: float | None = None,
) -> dict[str, Any]:
    entry_px = float(trade["entry"]["contract_ltp"])
    side = trade["chosen_side"]
    stop_ref = trade["stop_ref"]
    max_ret = float("-inf")
    armed = False
    for row in trade["path"][1:]:
        underlying = float(row["underlying"])
        ret = (float(row["contract_ltp"]) / entry_px - 1.0) * 100.0
        if (side == "CE" and underlying <= stop_ref) or (side == "PE" and underlying >= stop_ref):
            return summarize_trade(trade, row, "UNDERLYING_STOP")
        if hard_target_pct is not None and ret >= hard_target_pct:
            return summarize_trade(trade, row, f"TARGET_{hard_target_pct:g}")
        if row["_ts"].strftime("%H:%M") >= trail_start_hhmm:
            max_ret = max(max_ret, ret)
            if max_ret >= arm_pct:
                armed = True
            if armed and ret <= (max_ret - gap_pct):
                return summarize_trade(trade, row, f"PROFIT_TRAIL_A{arm_pct:g}_G{gap_pct:g}")
    return summarize_trade(
        trade,
        trade["path"][-1],
        f"LAST_PROFIT_TRAIL_A{arm_pct:g}_G{gap_pct:g}",
    )


def aggregate(trades: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not trades:
        return None
    returns = [trade["ret_pct"] for trade in trades]
    return {
        "n": len(trades),
        "avg_ret_pct": round(mean(returns), 2),
        "median_ret_pct": round(median(returns), 2),
        "win_rate_pct": round(100 * sum(ret > 0 for ret in returns) / len(returns), 1),
        "hit_1p5x_rate_pct": round(100 * sum(trade["hit_1p5x"] for trade in trades) / len(trades), 1),
        "hit_2p0x_rate_pct": round(100 * sum(trade["hit_2p0x"] for trade in trades) / len(trades), 1),
        "avg_mae_before_1p5_pct": round(mean(trade["mae_before_1p5_pct"] for trade in trades), 2),
        "stop_rate_pct": round(
            100 * sum(trade["reason"] == "UNDERLYING_STOP" for trade in trades) / len(trades),
            1,
        ),
        "ce_count": sum(trade["side"] == "CE" for trade in trades),
        "pe_count": sum(trade["side"] == "PE" for trade in trades),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", default=str(ROOT / "logs"))
    parser.add_argument("--log-glob", default="")
    parser.add_argument("--min-date", default=MIN_DATE)
    parser.add_argument("--max-date", default=MAX_DATE)
    args = parser.parse_args()

    if str(args.log_glob or "").strip():
        rows_by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for path in sorted(Path(args.log_dir).glob(str(args.log_glob))):
            with path.open() as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if row.get("record_type"):
                        continue
                    if row.get("symbol") != SYMBOL or row.get("option_type") not in ("CE", "PE"):
                        continue
                    ts = parse_ts(row.get("ts_iso"))
                    if ts is None:
                        continue
                    row["_ts"] = ts
                    row["_day"] = ts.date().isoformat()
                    rows_by_day[row["_day"]].append(row)
        rows_by_day = {
            day: sorted(
                {
                    (
                        row["_ts"],
                        row.get("option_type"),
                        float(row.get("strike") or 0.0),
                        str(row.get("expiry_date") or ""),
                        float(row.get("contract_ltp") or -1.0),
                    ): row
                    for row in rows
                }.values(),
                key=lambda r: (r["_ts"], r.get("option_type"), float(r.get("strike") or 0.0)),
            )
            for day, rows in rows_by_day.items()
        }
    else:
        rows_by_day = load_rows(ROOT, str(args.min_date), str(args.max_date))
    candidates = []
    for cutoff in (15, 20):
        for min_conf in (None, 45, 50, 55):
            trades = []
            selected = []
            for day, rows in sorted(rows_by_day.items()):
                trade = pick_trade(rows, cutoff_sec=cutoff, min_conf=min_conf)
                if trade is None:
                    continue
                trades.append(trade)
                selected.append(
                    {
                        "day": day,
                        "side": trade["chosen_side"],
                        "entry_conf": round(trade["entry_conf"], 2),
                        "basis": trade["basis"],
                        "entry_ts": trade["entry"]["_ts"].isoformat(),
                        "strike": trade["entry"]["strike"],
                        "expiry": trade["entry"]["expiry_date"],
                        "stop_ref": round(trade["stop_ref"], 2),
                        "entry_px": round(float(trade["entry"]["contract_ltp"]), 2),
                    }
                )
            if not trades:
                continue
            variants = {
                "fixed_0916": [simulate_fixed(trade, "09:16") for trade in trades],
                "fixed_0917": [simulate_fixed(trade, "09:17") for trade in trades],
                "minute_trail_0917": [
                    simulate_minute_trail(trade, start_hhmm="09:17") for trade in trades
                ],
                "minute_trail_0918": [
                    simulate_minute_trail(trade, start_hhmm="09:18") for trade in trades
                ],
                "profit_trail_a20_g12": [
                    simulate_profit_trail(trade, arm_pct=20, gap_pct=12) for trade in trades
                ],
                "profit_trail_a25_g15": [
                    simulate_profit_trail(trade, arm_pct=25, gap_pct=15) for trade in trades
                ],
                "profit_trail_a30_g15": [
                    simulate_profit_trail(trade, arm_pct=30, gap_pct=15) for trade in trades
                ],
                "profit_trail_a20_g12_t50": [
                    simulate_profit_trail(trade, arm_pct=20, gap_pct=12, hard_target_pct=50)
                    for trade in trades
                ],
                "profit_trail_a25_g15_t50": [
                    simulate_profit_trail(trade, arm_pct=25, gap_pct=15, hard_target_pct=50)
                    for trade in trades
                ],
            }
            candidates.append(
                {
                    "cutoff": cutoff,
                    "min_conf": min_conf,
                    "selected": selected,
                    "summary": {name: aggregate(items) for name, items in variants.items()},
                    "details": variants,
                }
            )

    print("usable_configs", len(candidates))
    for candidate in candidates:
        print()
        print("CONFIG", "cutoff", candidate["cutoff"], "min_conf", candidate["min_conf"])
        print("days", [f"{item['day']}:{item['side']}" for item in candidate["selected"]])
        for name, summary in candidate["summary"].items():
            print(name, summary)

    best = []
    for candidate in candidates:
        for name, summary in candidate["summary"].items():
            if summary and summary["n"] >= 3:
                best.append(
                    (
                        summary["avg_ret_pct"],
                        summary["median_ret_pct"],
                        candidate["cutoff"],
                        candidate["min_conf"],
                        name,
                        summary,
                    )
                )
    best.sort(reverse=True)
    print()
    print("TOP5")
    for item in best[:5]:
        print(item)

    out_path = Path("/tmp/nifty_open_dump_lowhigh_stop_research.json")
    out_path.write_text(json.dumps(candidates, default=str, indent=2))
    print()
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
