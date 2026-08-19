from __future__ import annotations

import argparse
import glob
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_PATH = ROOT / "data" / "live_intraday_snapshots.jsonl"
OUT_BASE = ROOT / "data" / "live_snapshot_parquet"
SUPPORTED_INTERVALS = {"1m": "1min", "15m": "15min"}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Roll live snapshot JSONL into 1m/15m parquet views.")
    p.add_argument("--input", default=str(SNAPSHOT_PATH), help="Path to live_intraday_snapshots.jsonl")
    p.add_argument(
        "--inputs",
        default="",
        help="Optional comma-separated list of input paths or globs. Overrides single --input when provided.",
    )
    p.add_argument("--output-dir", default=str(OUT_BASE), help="Output base directory for parquet partitions")
    p.add_argument("--intervals", default="1m,15m", help="Comma-separated intervals: 1m,15m")
    p.add_argument("--watch-sec", type=float, default=0.0, help="If > 0, rerun continuously every N seconds")
    p.add_argument("--compression", default="zstd", help="Parquet compression codec for DuckDB COPY")
    return p.parse_args()


def _resolve_input_paths(single_input: Any, multi_inputs: Any) -> List[Path]:
    raw_specs: List[str] = []
    if str(multi_inputs or "").strip():
        raw_specs.extend([part.strip() for part in str(multi_inputs).split(",") if part.strip()])
    elif str(single_input or "").strip():
        raw_specs.append(str(single_input).strip())
    else:
        raw_specs.append(str(SNAPSHOT_PATH))

    out: List[Path] = []
    seen: set[str] = set()
    for spec in raw_specs:
        path_spec = Path(spec).expanduser()
        matches: List[Path] = []
        if any(ch in spec for ch in "*?[]"):
            matches = [Path(p) for p in sorted(glob.glob(str(path_spec)))]
        elif path_spec.is_dir():
            matches = sorted(path_spec.glob("*.jsonl"))
        else:
            matches = [path_spec]
        for match in matches:
            key = str(match.resolve()) if match.exists() else str(match)
            if key in seen:
                continue
            seen.add(key)
            out.append(match)
    return out


def _load_rows(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    continue
                if isinstance(rec, dict):
                    rows.append(rec)
    return rows


def _input_signatures(paths: Sequence[Path]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            out[str(path)] = {"exists": False, "size": 0, "mtime_ns": 0}
            continue
        stat = path.stat()
        out[str(path)] = {
            "exists": True,
            "size": int(stat.st_size),
            "mtime_ns": int(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9))),
        }
    return out


def _load_rollup_state(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _normalize(rows: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        return frame
    if "expiry_date" not in frame.columns and "expiry" in frame.columns:
        frame["expiry_date"] = frame["expiry"]
    if "option_type" not in frame.columns and "selected_side" in frame.columns:
        frame["option_type"] = frame["selected_side"]
    if "side" not in frame.columns and "selected_side" in frame.columns:
        frame["side"] = frame["selected_side"]
    for col in (
        "symbol",
        "side",
        "option_type",
        "expiry_date",
        "underlying_source",
        "contract_source",
        "ts_iso",
        "contract_reality_grade",
        "contract_mark_mode",
        "contract_buyer_cost_tone",
        "contract_buyer_cost_note",
        "entry_block_reason",
        "trade",
        "new_money_bias",
        "nifty_absorption_tag",
        "mtf_sync_tag",
    ):
        if col not in frame.columns:
            frame[col] = None
    for col in (
        "strike",
        "underlying",
        "confidence_pct",
        "selection_confidence_pct",
        "contract_ltp",
        "signal_seq",
        "signal_age_sec",
        "signal_origin_age_sec",
        "tick_volume_delta",
        "tick_oi_delta",
        "contract_volume",
        "contract_oi",
        "contract_total_buy_qty",
        "contract_total_sell_qty",
        "contract_bid_price",
        "contract_ask_price",
        "contract_bid_qty",
        "contract_ask_qty",
        "contract_tbq",
        "contract_tsq",
        "contract_spread_pct",
        "contract_depth_support_qty",
        "contract_depth_support_lots",
        "contract_iv",
        "contract_delta",
        "contract_theta",
        "contract_gamma",
        "contract_vega",
        "contract_rho",
    ):
        if col not in frame.columns:
            frame[col] = None
    if "is_allowed" not in frame.columns:
        frame["is_allowed"] = False
    for col in ("contract_wide_spread", "contract_thin_depth", "stock_pressure_dual_pressure_flag"):
        if col not in frame.columns:
            frame[col] = False
    frame["symbol"] = frame["symbol"].astype(str).str.upper().str.strip()
    frame["option_type"] = frame["option_type"].astype(str).str.upper().str.strip()
    frame["side"] = frame["side"].astype(str).str.upper().str.strip()
    frame["expiry_date"] = frame["expiry_date"].astype(str).str.strip()
    frame["underlying_source"] = frame["underlying_source"].astype(str).str.strip()
    frame["contract_source"] = frame["contract_source"].astype(str).str.strip()
    for col in (
        "strike",
        "underlying",
        "confidence_pct",
        "selection_confidence_pct",
        "contract_ltp",
        "signal_age_sec",
        "signal_origin_age_sec",
        "tick_volume_delta",
        "tick_oi_delta",
        "contract_volume",
        "contract_oi",
        "contract_total_buy_qty",
        "contract_total_sell_qty",
        "contract_bid_price",
        "contract_ask_price",
        "contract_bid_qty",
        "contract_ask_qty",
        "contract_tbq",
        "contract_tsq",
        "contract_spread_pct",
        "contract_depth_support_qty",
        "contract_depth_support_lots",
        "contract_iv",
        "contract_delta",
        "contract_theta",
        "contract_gamma",
        "contract_vega",
        "contract_rho",
    ):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["signal_seq"] = pd.to_numeric(frame["signal_seq"], errors="coerce").fillna(0).astype(int)
    frame["is_allowed"] = frame["is_allowed"].astype("boolean").fillna(False).astype(bool)
    frame["contract_wide_spread"] = frame["contract_wide_spread"].astype("boolean").fillna(False).astype(bool)
    frame["contract_thin_depth"] = frame["contract_thin_depth"].astype("boolean").fillna(False).astype(bool)
    frame["stock_pressure_dual_pressure_flag"] = frame["stock_pressure_dual_pressure_flag"].astype("boolean").fillna(False).astype(bool)
    ts_dt = pd.to_datetime(frame["ts_iso"], errors="coerce")
    if "ts" in frame.columns:
        fallback_ts = pd.to_datetime(pd.to_numeric(frame["ts"], errors="coerce"), unit="s", errors="coerce")
        ts_dt = ts_dt.where(ts_dt.notna(), fallback_ts)
    frame["ts_dt"] = ts_dt
    frame = frame.dropna(subset=["ts_dt", "symbol"])
    frame = frame.drop_duplicates(
        subset=["ts_dt", "symbol", "option_type", "strike", "expiry_date", "contract_ltp", "side"],
        keep="last",
    )
    frame = frame.sort_values(["ts_dt", "symbol"]).reset_index(drop=True)
    return frame


def _aggregate_interval(frame: pd.DataFrame, interval: str) -> pd.DataFrame:
    floor_freq = SUPPORTED_INTERVALS[interval]
    work = frame.copy()
    work["bucket_ts"] = work["ts_dt"].dt.floor(floor_freq)
    work["bucket_date"] = work["bucket_ts"].dt.date.astype(str)

    def _last_valid(series: pd.Series):
        s = series.dropna()
        if s.empty:
            return None
        return s.iloc[-1]

    group_cols = ["bucket_ts", "bucket_date", "symbol", "option_type", "strike", "expiry_date"]
    grouped = (
        work.groupby(group_cols, dropna=False)
        .agg(
            ts_last=("ts_dt", "max"),
            side_last=("side", _last_valid),
            underlying_last=("underlying", _last_valid),
            underlying_mean=("underlying", "mean"),
            contract_ltp_last=("contract_ltp", _last_valid),
            contract_ltp_mean=("contract_ltp", "mean"),
            confidence_last=("confidence_pct", _last_valid),
            confidence_mean=("confidence_pct", "mean"),
            signal_seq_last=("signal_seq", "max"),
            any_allowed=("is_allowed", "max"),
            samples=("symbol", "size"),
            underlying_source_last=("underlying_source", _last_valid),
            contract_source_last=("contract_source", _last_valid),
            selection_confidence_pct=("selection_confidence_pct", _last_valid),
            signal_age_sec=("signal_age_sec", _last_valid),
            signal_origin_age_sec=("signal_origin_age_sec", _last_valid),
            tick_volume_delta=("tick_volume_delta", "sum"),
            tick_oi_delta=("tick_oi_delta", "sum"),
            entry_block_reason=("entry_block_reason", _last_valid),
            trade=("trade", _last_valid),
            stock_pressure_dual_pressure_flag=("stock_pressure_dual_pressure_flag", "max"),
            contract_volume=("contract_volume", _last_valid),
            contract_oi=("contract_oi", _last_valid),
            contract_total_buy_qty=("contract_total_buy_qty", _last_valid),
            contract_total_sell_qty=("contract_total_sell_qty", _last_valid),
            contract_bid_price=("contract_bid_price", _last_valid),
            contract_ask_price=("contract_ask_price", _last_valid),
            contract_bid_qty=("contract_bid_qty", _last_valid),
            contract_ask_qty=("contract_ask_qty", _last_valid),
            contract_tbq=("contract_tbq", _last_valid),
            contract_tsq=("contract_tsq", _last_valid),
            contract_spread_pct=("contract_spread_pct", _last_valid),
            contract_depth_support_qty=("contract_depth_support_qty", _last_valid),
            contract_depth_support_lots=("contract_depth_support_lots", _last_valid),
            contract_iv=("contract_iv", _last_valid),
            contract_delta=("contract_delta", _last_valid),
            contract_theta=("contract_theta", _last_valid),
            contract_gamma=("contract_gamma", _last_valid),
            contract_vega=("contract_vega", _last_valid),
            contract_rho=("contract_rho", _last_valid),
            contract_reality_grade=("contract_reality_grade", _last_valid),
            contract_mark_mode=("contract_mark_mode", _last_valid),
            contract_buyer_cost_tone=("contract_buyer_cost_tone", _last_valid),
            contract_buyer_cost_note=("contract_buyer_cost_note", _last_valid),
            contract_wide_spread=("contract_wide_spread", "max"),
            contract_thin_depth=("contract_thin_depth", "max"),
            nifty_absorption_tag=("nifty_absorption_tag", _last_valid),
            mtf_sync_tag=("mtf_sync_tag", _last_valid),
            new_money_bias=("new_money_bias", _last_valid),
        )
        .reset_index()
        .sort_values(["bucket_ts", "symbol", "option_type", "strike"])
    )
    grouped["interval"] = interval
    grouped["refreshed_at"] = datetime.now().isoformat(timespec="seconds")
    return grouped


def _write_partition(df: pd.DataFrame, out_file: Path, compression: str) -> int:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_name(f".tmp_{out_file.name}")
    if tmp.exists():
        tmp.unlink()
    con = duckdb.connect(":memory:")
    try:
        con.register("rollup_df", df)
        tmp_sql = str(tmp).replace("'", "''")
        con.execute(
            f"""
            COPY (SELECT * FROM rollup_df)
            TO '{tmp_sql}'
            (FORMAT PARQUET, COMPRESSION {compression.upper()})
            """
        )
    finally:
        con.close()
    if out_file.exists():
        out_file.unlink()
    tmp.replace(out_file)
    return int(len(df))


def run_once(input_paths: Sequence[Path], output_dir: Path, intervals: List[str], compression: str) -> Dict[str, Any]:
    state_path = output_dir / "_rollup_state.json"
    prev_state = _load_rollup_state(state_path)
    input_signatures = _input_signatures(input_paths)
    if prev_state.get("input_signatures") == input_signatures and prev_state.get("intervals"):
        prev_state["checked_at"] = datetime.now().isoformat(timespec="seconds")
        prev_state["skipped_no_change"] = True
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(prev_state, indent=2), encoding="utf-8")
        return prev_state

    rows = _load_rows(input_paths)
    frame = _normalize(rows)
    summary: Dict[str, Any] = {
        "ok": True,
        "input_path": str(input_paths[0]) if input_paths else "",
        "input_paths": [str(p) for p in input_paths],
        "input_signatures": input_signatures,
        "rows_input": int(len(rows)),
        "rows_clean": int(len(frame)),
        "intervals": {},
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "skipped_no_change": False,
    }
    if frame.empty:
        return summary

    for interval in intervals:
        agg = _aggregate_interval(frame, interval)
        interval_summary = {
            "rows": int(len(agg)),
            "dates": 0,
            "files": [],
        }
        if agg.empty:
            summary["intervals"][interval] = interval_summary
            continue
        for bucket_date in sorted(agg["bucket_date"].dropna().unique().tolist()):
            day_df = agg[agg["bucket_date"] == bucket_date].copy()
            out_file = output_dir / interval / f"date={bucket_date}.parquet"
            _write_partition(day_df, out_file=out_file, compression=compression)
            interval_summary["dates"] += 1
            interval_summary["files"].append(str(out_file))
        summary["intervals"][interval] = interval_summary

    output_dir.mkdir(parents=True, exist_ok=True)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    args = _parse_args()
    input_paths = _resolve_input_paths(args.input, args.inputs)
    output_dir = Path(args.output_dir).expanduser()
    intervals = [x.strip().lower() for x in str(args.intervals).split(",") if x.strip()]
    intervals = [x for x in intervals if x in SUPPORTED_INTERVALS]
    if not intervals:
        raise SystemExit("No valid intervals requested. Use 1m,15m.")

    while True:
        summary = run_once(
            input_paths=input_paths,
            output_dir=output_dir,
            intervals=intervals,
            compression=str(args.compression or "zstd").strip() or "zstd",
        )
        print(json.dumps(summary, indent=2))
        if float(args.watch_sec or 0.0) <= 0:
            return 0
        time.sleep(max(5.0, float(args.watch_sec)))


if __name__ == "__main__":
    raise SystemExit(main())
