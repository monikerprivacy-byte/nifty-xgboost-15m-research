from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def _iter_market_rows(paths: list[Path], symbols: set[str]) -> dict[str, list[dict]]:
    rows_by_symbol: dict[str, list[dict]] = defaultdict(list)
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = (line or "").strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                if row.get("record_type") == "runtime_event":
                    continue
                symbol = str(row.get("symbol") or "").strip().upper()
                if symbol not in symbols:
                    continue
                side = str(row.get("side") or row.get("option_type") or "").strip().upper()
                selected_side = str(row.get("selected_side") or "").strip().upper()
                ts_iso = str(row.get("ts_iso") or "").strip()
                if side not in {"CE", "PE"} or selected_side not in {"CE", "PE"} or not ts_iso:
                    continue
                rows_by_symbol[symbol].append(row)
    return rows_by_symbol


def _build_snapshots(rows_by_symbol: dict[str, list[dict]]) -> dict[str, list[dict]]:
    snapshots: dict[str, list[dict]] = defaultdict(list)
    for symbol, rows in rows_by_symbol.items():
        by_ts: dict[str, dict[str, dict]] = defaultdict(dict)
        for row in rows:
            by_ts[str(row["ts_iso"])][str(row.get("side")).upper()] = row
        ordered: list[dict] = []
        for ts_iso in sorted(by_ts):
            pair = by_ts[ts_iso]
            selected_side = ""
            for probe_side in ("CE", "PE"):
                probe = pair.get(probe_side)
                if isinstance(probe, dict):
                    cand = str(probe.get("selected_side") or "").strip().upper()
                    if cand in {"CE", "PE"}:
                        selected_side = cand
                        break
            if selected_side not in {"CE", "PE"}:
                continue
            selected_row = pair.get(selected_side)
            if not isinstance(selected_row, dict):
                continue
            ordered.append(
                {
                    "ts_iso": ts_iso,
                    "selected_side": selected_side,
                    "pair": pair,
                    "selected_row": selected_row,
                }
            )
        snapshots[symbol] = ordered
    return snapshots


def _pct(hit_count: int, total: int) -> float:
    return round((100.0 * hit_count / total), 2) if total else 0.0


def _segment_runs(snapshots: dict[str, list[dict]], metric: str, min_conf: float) -> list[dict]:
    selected: list[dict] = []
    for symbol, rows in snapshots.items():
        current: dict | None = None
        for snap in rows:
            selected_side = snap["selected_side"]
            if current is None or current["side"] != selected_side:
                if current is not None:
                    selected.append(current)
                selected_row = snap["selected_row"]
                entry = float(selected_row.get("contract_ltp") or selected_row.get("current_price") or 0.0)
                if entry <= 0:
                    current = None
                    continue
                current = {
                    "symbol": symbol,
                    "side": selected_side,
                    "start": snap["ts_iso"],
                    "end": snap["ts_iso"],
                    "entry": entry,
                    "metric": float(selected_row.get(metric) or 0.0),
                    "contract_key": str(selected_row.get("selected_contract_key") or ""),
                    "max_price": entry,
                    "min_price": entry,
                    "samples": 1,
                }
                continue
            same_side_row = snap["pair"].get(current["side"])
            if isinstance(same_side_row, dict) and str(same_side_row.get("selected_contract_key") or "") == current["contract_key"]:
                price = float(same_side_row.get("contract_ltp") or same_side_row.get("current_price") or 0.0)
                if price > 0:
                    current["max_price"] = max(current["max_price"], price)
                    current["min_price"] = min(current["min_price"], price)
            current["samples"] += 1
            current["end"] = snap["ts_iso"]
        if current is not None:
            selected.append(current)

    chosen = [row for row in selected if row["metric"] >= min_conf]
    for row in chosen:
        row["hit_1p5x"] = row["max_price"] >= row["entry"] * 1.5
        row["hit_2p0x"] = row["max_price"] >= row["entry"] * 2.0
        row["mfe_pct"] = ((row["max_price"] - row["entry"]) / row["entry"]) * 100.0 if row["entry"] else 0.0
        row["mae_pct"] = ((row["min_price"] - row["entry"]) / row["entry"]) * 100.0 if row["entry"] else 0.0
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Market dump JSONL files")
    parser.add_argument("--symbols", default="NIFTY,BANKNIFTY")
    parser.add_argument("--min-conf", type=float, default=60.0)
    args = parser.parse_args()

    paths = [Path(p) for p in args.paths]
    symbols = {x.strip().upper() for x in str(args.symbols or "").split(",") if x.strip()}
    rows = _iter_market_rows(paths, symbols)
    snaps = _build_snapshots(rows)

    for metric in ("selection_confidence_pct", "confidence_pct", "composite_confidence_pct"):
        print(f"\nMETRIC {metric}")
        overall = _segment_runs(snaps, metric=metric, min_conf=float(args.min_conf))
        by_symbol: dict[str, list[dict]] = defaultdict(list)
        for row in overall:
            by_symbol[row["symbol"]].append(row)
        for symbol in sorted(symbols):
            chosen = by_symbol.get(symbol, [])
            if not chosen:
                print(f"{symbol} n=0")
                continue
            print(
                symbol,
                "n=",
                len(chosen),
                "1.5x=",
                _pct(sum(1 for x in chosen if x["hit_1p5x"]), len(chosen)),
                "2.0x=",
                _pct(sum(1 for x in chosen if x["hit_2p0x"]), len(chosen)),
                "median_mfe=",
                round(median(x["mfe_pct"] for x in chosen), 2),
                "median_mae=",
                round(median(x["mae_pct"] for x in chosen), 2),
            )
            for row in sorted(chosen, key=lambda item: item["metric"], reverse=True)[:3]:
                print(
                    " ",
                    row["start"],
                    row["symbol"],
                    row["side"],
                    "metric",
                    round(row["metric"], 2),
                    "entry",
                    round(row["entry"], 2),
                    "mfe",
                    round(row["mfe_pct"], 2),
                    "mae",
                    round(row["mae_pct"], 2),
                    "contract",
                    row["contract_key"],
                )
        if overall:
            print(
                "OVERALL",
                "n=",
                len(overall),
                "1.5x=",
                _pct(sum(1 for x in overall if x["hit_1p5x"]), len(overall)),
                "2.0x=",
                _pct(sum(1 for x in overall if x["hit_2p0x"]), len(overall)),
                "median_mfe=",
                round(median(x["mfe_pct"] for x in overall), 2),
                "median_mae=",
                round(median(x["mae_pct"] for x in overall), 2),
            )
        else:
            print("OVERALL n=0")


if __name__ == "__main__":
    main()
