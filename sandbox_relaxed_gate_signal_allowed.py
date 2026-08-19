#!/usr/bin/env python3
"""
Relaxed-gate research + feed/data quality merge for best-signal-allowed shortlist.

Inputs:
- Symbol-wise tuner report (default: latest extended run).
- Live snapshot feed lane.
- DuckDB historical option data quality.

Output:
- Ranked symbols with relaxed-gate score.
- Active-live allowed shortlist (signal + feed + data gates).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from settings import DB_PATH, DB_TABLE_NAME
from utils.duckdb_readonly import open_read_connection


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
DEFAULT_TUNER_REPORT = LOGS_DIR / "sandbox_eod_symbolwise_head_tuner_20260307_055520.json"
DEFAULT_SNAPSHOTS = ROOT / "data" / "live_intraday_snapshots.jsonl"
DEFAULT_GATEWAY_CFG = ROOT / "data" / "live_gateway_config.json"


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def json_safe(obj: Any) -> Any:
    return str(obj)


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _mean(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    return float(sum(vals) / max(1, len(vals)))


def _infer_latest_session_date(snapshot_path: Path) -> str:
    latest = ""
    if not snapshot_path.exists():
        return latest
    with snapshot_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            ts_iso = str(obj.get("ts_iso", "") or "")
            if len(ts_iso) >= 10:
                d = ts_iso[:10]
                if d > latest:
                    latest = d
    return latest


def _feed_quality_by_symbol(snapshot_path: Path, session_date: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "rows": 0,
        "avg_confidence_pct": 0.0,
        "is_allowed_rate": 0.0,
        "underlying_live_ratio": 0.0,
        "contract_live_ratio": 0.0,
        "contract_hold_ratio": 0.0,
        "db_fallback_ratio": 0.0,
        "last_ts_iso": "",
    })
    if not snapshot_path.exists() or not session_date:
        return {}

    rows_cnt: Dict[str, int] = defaultdict(int)
    conf_sum: Dict[str, float] = defaultdict(float)
    allow_sum: Dict[str, float] = defaultdict(float)
    und_live_sum: Dict[str, float] = defaultdict(float)
    con_live_sum: Dict[str, float] = defaultdict(float)
    con_hold_sum: Dict[str, float] = defaultdict(float)
    db_sum: Dict[str, float] = defaultdict(float)
    last_ts: Dict[str, str] = {}

    with snapshot_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            ts_iso = str(obj.get("ts_iso", "") or "")
            if not ts_iso.startswith(session_date):
                continue
            sym = str(obj.get("symbol", "") or "").upper().strip()
            if not sym:
                continue

            und_src = str(obj.get("underlying_source", "") or "").upper()
            con_src = str(obj.get("contract_source", "") or "").upper()
            conf = _to_float(obj.get("confidence_pct"), 0.0)
            is_allowed = bool(obj.get("is_allowed", False))

            rows_cnt[sym] += 1
            conf_sum[sym] += conf
            allow_sum[sym] += 1.0 if is_allowed else 0.0
            und_live_sum[sym] += 1.0 if "LIVE" in und_src else 0.0
            con_live_sum[sym] += 1.0 if "LIVE" in con_src else 0.0
            con_hold_sum[sym] += 1.0 if "HOLD" in con_src else 0.0
            db_sum[sym] += 1.0 if ("DB" in und_src or "DB" in con_src) else 0.0
            if ts_iso and ts_iso > last_ts.get(sym, ""):
                last_ts[sym] = ts_iso

    for sym, n in rows_cnt.items():
        if n <= 0:
            continue
        out[sym] = {
            "rows": int(n),
            "avg_confidence_pct": float(conf_sum[sym] / n),
            "is_allowed_rate": float(allow_sum[sym] / n),
            "underlying_live_ratio": float(und_live_sum[sym] / n),
            "contract_live_ratio": float(con_live_sum[sym] / n),
            "contract_hold_ratio": float(con_hold_sum[sym] / n),
            "db_fallback_ratio": float(db_sum[sym] / n),
            "last_ts_iso": str(last_ts.get(sym, "")),
        }
    return dict(out)


def _active_symbols_from_config(cfg_path: Path) -> List[str]:
    cfg = _load_json(cfg_path)
    return [str(s).upper().strip() for s in list(cfg.get("symbols") or []) if str(s).strip()]


def _db_quality_by_symbol(symbols: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    syms = sorted(set(str(s).upper().strip() for s in symbols if str(s).strip()))
    if not syms:
        return {}

    placeholders = ",".join(["?"] * len(syms))
    q = f"""
    WITH base AS (
      SELECT
        upper(symbol) AS symbol,
        CAST(date AS DATE) AS d,
        upper(option_type) AS ot
      FROM {DB_TABLE_NAME}
      WHERE upper(symbol) IN ({placeholders})
        AND CAST(date AS DATE) >= (current_date - INTERVAL 180 DAY)
    )
    SELECT
      symbol,
      COUNT(*) AS rows_180d,
      COUNT(DISTINCT d) AS unique_dates_180d,
      MAX(d) AS latest_date,
      SUM(CASE WHEN d >= (current_date - INTERVAL 60 DAY) THEN 1 ELSE 0 END) AS rows_60d,
      COUNT(DISTINCT CASE WHEN d >= (current_date - INTERVAL 60 DAY) THEN d ELSE NULL END) AS unique_dates_60d,
      SUM(CASE WHEN ot='CE' THEN 1 ELSE 0 END) AS ce_rows_180d,
      SUM(CASE WHEN ot='PE' THEN 1 ELSE 0 END) AS pe_rows_180d
    FROM base
    GROUP BY 1
    """

    out: Dict[str, Dict[str, Any]] = {}
    with open_read_connection(DB_PATH, context="relaxed_gate.db_quality") as con:
        rows = con.execute(q, syms).fetchall()
    for r in rows:
        sym = str(r[0]).upper()
        ce = int(r[6] or 0)
        pe = int(r[7] or 0)
        total = max(1, ce + pe)
        out[sym] = {
            "rows_180d": int(r[1] or 0),
            "unique_dates_180d": int(r[2] or 0),
            "latest_date": str(r[3]) if r[3] is not None else "",
            "rows_60d": int(r[4] or 0),
            "unique_dates_60d": int(r[5] or 0),
            "ce_rows_180d": ce,
            "pe_rows_180d": pe,
            "ce_pe_imbalance": float(abs(ce - pe) / total),
        }
    return out


def _symbol_relaxed_rows(
    tuner_report: Dict[str, Any],
    seg_key: str,
) -> List[Dict[str, Any]]:
    seg = (tuner_report.get("segments") or {}).get(seg_key) or {}
    out: List[Dict[str, Any]] = []
    for symbol, payload in (seg.get("symbols") or {}).items():
        agg = dict(payload.get("aggregate") or {})
        wins = list(payload.get("windows") or [])
        signal_deltas: List[float] = []
        capture_deltas: List[float] = []
        dir_recall_deltas: List[float] = []
        spk_recall_deltas: List[float] = []
        for w in wins:
            d = dict(w.get("delta_tuned_minus_baseline") or {})
            signal_deltas.append(_to_float(d.get("signal_rate"), 0.0))
            capture_deltas.append(_to_float(d.get("big_move_capture_spike_recall"), 0.0))
            dir_recall_deltas.append(_to_float(d.get("direction_recall"), 0.0))
            spk_recall_deltas.append(_to_float(d.get("spike_recall"), 0.0))

        avg_class = _to_float(agg.get("avg_class_score_delta"), 0.0)
        avg_rmse = _to_float(agg.get("avg_combined_rmse_improve_pct"), 0.0)
        avg_signal = _mean(signal_deltas)
        avg_capture = _mean(capture_deltas)
        avg_dir_recall = _mean(dir_recall_deltas)
        avg_spk_recall = _mean(spk_recall_deltas)

        # Signal-prioritized relaxed score.
        score = (
            1.00 * avg_class
            + 0.35 * avg_signal
            + 0.30 * avg_capture
            + 0.15 * avg_dir_recall
            + 0.20 * avg_spk_recall
            + 0.10 * max(0.0, avg_rmse / 100.0)
        )
        out.append(
            {
                "symbol": str(symbol).upper(),
                "windows_count": int(agg.get("windows_count", 0)),
                "test_rows_total": int(agg.get("test_rows_total", 0)),
                "class_ratio": _to_float((agg.get("ratios") or {}).get("class_score"), 0.0),
                "rmse_ratio": _to_float((agg.get("ratios") or {}).get("combined_rmse_improve_pct"), 0.0),
                "avg_class_score_delta": avg_class,
                "avg_combined_rmse_improve_pct": avg_rmse,
                "avg_signal_rate_delta": avg_signal,
                "avg_big_move_capture_delta": avg_capture,
                "avg_direction_recall_delta": avg_dir_recall,
                "avg_spike_recall_delta": avg_spk_recall,
                "relaxed_signal_score": float(score),
                "recommended_params_weighted": dict(payload.get("recommended_params_weighted") or {}),
            }
        )
    return out


def _mark_relaxed_gate(
    rows: List[Dict[str, Any]],
    windows_min: int,
    test_rows_min: int,
    class_ratio_min: float,
    rmse_ratio_min: float,
    avg_class_delta_min: float,
    avg_rmse_improve_min: float,
    avg_signal_delta_min: float,
) -> None:
    for r in rows:
        passed = (
            int(r.get("windows_count", 0)) >= int(windows_min)
            and int(r.get("test_rows_total", 0)) >= int(test_rows_min)
            and _to_float(r.get("class_ratio"), 0.0) >= float(class_ratio_min)
            and _to_float(r.get("rmse_ratio"), 0.0) >= float(rmse_ratio_min)
            and _to_float(r.get("avg_class_score_delta"), 0.0) >= float(avg_class_delta_min)
            and _to_float(r.get("avg_combined_rmse_improve_pct"), 0.0) >= float(avg_rmse_improve_min)
            and _to_float(r.get("avg_signal_rate_delta"), 0.0) >= float(avg_signal_delta_min)
        )
        r["relaxed_gate_passed"] = bool(passed)


def _mark_feed_data_gates(
    rows: List[Dict[str, Any]],
    feed_map: Dict[str, Dict[str, Any]],
    db_map: Dict[str, Dict[str, Any]],
    active_symbols: Sequence[str],
) -> None:
    active = set(str(s).upper().strip() for s in active_symbols)
    for r in rows:
        sym = str(r.get("symbol", "")).upper()
        feed = dict(feed_map.get(sym) or {})
        db = dict(db_map.get(sym) or {})
        r["active_live_symbol"] = bool(sym in active)
        r["feed_quality"] = feed
        r["data_quality"] = db

        feed_gate = (
            int(feed.get("rows", 0)) >= 80
            and _to_float(feed.get("contract_live_ratio"), 0.0) >= 0.80
            and _to_float(feed.get("db_fallback_ratio"), 0.0) <= 0.15
            and _to_float(feed.get("avg_confidence_pct"), 0.0) >= 50.0
        )
        data_gate = (
            int(db.get("rows_60d", 0)) >= 300
            and int(db.get("unique_dates_60d", 0)) >= 25
            and _to_float(db.get("ce_pe_imbalance"), 1.0) <= 0.40
        )
        r["feed_gate_passed"] = bool(feed_gate)
        r["data_gate_passed"] = bool(data_gate)
        r["best_signal_allowed"] = bool(
            r.get("relaxed_gate_passed", False)
            and r.get("active_live_symbol", False)
            and r.get("feed_gate_passed", False)
            and r.get("data_gate_passed", False)
        )


def run(
    tuner_report_path: Path,
    snapshot_path: Path,
    gateway_config_path: Path,
    windows_min: int,
    test_rows_min: int,
    class_ratio_min: float,
    rmse_ratio_min: float,
    avg_class_delta_min: float,
    avg_rmse_improve_min: float,
    avg_signal_delta_min: float,
) -> Dict[str, Any]:
    tuner = _load_json(tuner_report_path)
    if not tuner:
        raise RuntimeError(f"Tuner report missing/invalid: {tuner_report_path}")

    rows_stocks = _symbol_relaxed_rows(tuner, "EOD_STOCKS")
    rows_index = _symbol_relaxed_rows(tuner, "EOD_INDEX")
    all_rows = rows_stocks + rows_index
    all_symbols = [str(r.get("symbol", "")) for r in all_rows]

    latest_session = _infer_latest_session_date(snapshot_path)
    feed_map = _feed_quality_by_symbol(snapshot_path, latest_session)
    db_map = _db_quality_by_symbol(all_symbols)
    active_symbols = _active_symbols_from_config(gateway_config_path)

    _mark_relaxed_gate(
        rows=all_rows,
        windows_min=windows_min,
        test_rows_min=test_rows_min,
        class_ratio_min=class_ratio_min,
        rmse_ratio_min=rmse_ratio_min,
        avg_class_delta_min=avg_class_delta_min,
        avg_rmse_improve_min=avg_rmse_improve_min,
        avg_signal_delta_min=avg_signal_delta_min,
    )
    _mark_feed_data_gates(all_rows, feed_map=feed_map, db_map=db_map, active_symbols=active_symbols)

    stocks_sorted = sorted(
        rows_stocks,
        key=lambda x: (
            int(bool(x.get("best_signal_allowed", False))),
            int(bool(x.get("relaxed_gate_passed", False))),
            _to_float(x.get("relaxed_signal_score"), 0.0),
        ),
        reverse=True,
    )
    index_sorted = sorted(
        rows_index,
        key=lambda x: (
            int(bool(x.get("best_signal_allowed", False))),
            int(bool(x.get("relaxed_gate_passed", False))),
            _to_float(x.get("relaxed_signal_score"), 0.0),
        ),
        reverse=True,
    )

    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "relaxed_gate_signal_allowed",
        "input_tuner_report": str(tuner_report_path),
        "input_holdouts": list(tuner.get("holdouts") or []),
        "feed_snapshot_path": str(snapshot_path),
        "feed_session_date_used": str(latest_session),
        "active_symbols": list(active_symbols),
        "relaxed_gate_policy": {
            "windows_min": int(windows_min),
            "test_rows_min": int(test_rows_min),
            "class_ratio_min": float(class_ratio_min),
            "rmse_ratio_min": float(rmse_ratio_min),
            "avg_class_delta_min": float(avg_class_delta_min),
            "avg_rmse_improve_min_pct": float(avg_rmse_improve_min),
            "avg_signal_delta_min": float(avg_signal_delta_min),
        },
        "segments": {
            "EOD_STOCKS": {"rows": stocks_sorted},
            "EOD_INDEX": {"rows": index_sorted},
        },
    }

    best_allowed = [r for r in all_rows if bool(r.get("best_signal_allowed", False))]
    relaxed_only = [r for r in all_rows if bool(r.get("relaxed_gate_passed", False))]
    report["final"] = {
        "relaxed_gate_pass_symbols": sorted([str(r.get("symbol")) for r in relaxed_only]),
        "best_signal_allowed_symbols": sorted([str(r.get("symbol")) for r in best_allowed]),
        "counts": {
            "relaxed_gate_pass": int(len(relaxed_only)),
            "best_signal_allowed": int(len(best_allowed)),
        },
    }
    return report


def _row_md(r: Dict[str, Any]) -> str:
    fq = dict(r.get("feed_quality") or {})
    dq = dict(r.get("data_quality") or {})
    return (
        f"| {r.get('symbol')} | {r.get('relaxed_gate_passed')} | {r.get('best_signal_allowed')} | "
        f"{round(_to_float(r.get('relaxed_signal_score')),4)} | "
        f"{round(_to_float(r.get('avg_class_score_delta')),4)} | "
        f"{round(_to_float(r.get('avg_signal_rate_delta')),4)} | "
        f"{round(_to_float(r.get('avg_big_move_capture_delta')),4)} | "
        f"{round(_to_float(r.get('avg_combined_rmse_improve_pct')),3)} | "
        f"{int(fq.get('rows',0))} | {round(_to_float(fq.get('contract_live_ratio')),3)} | "
        f"{round(_to_float(fq.get('db_fallback_ratio')),3)} | {round(_to_float(fq.get('avg_confidence_pct')),2)} | "
        f"{int(dq.get('rows_60d',0))} | {int(dq.get('unique_dates_60d',0))} | "
        f"{round(_to_float(dq.get('ce_pe_imbalance')),3)} |"
    )


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_ts()
    out_json = LOGS_DIR / f"sandbox_relaxed_gate_signal_allowed_{stamp}.json"
    out_md = LOGS_DIR / f"sandbox_relaxed_gate_signal_allowed_{stamp}.md"
    latest_json = LOGS_DIR / "sandbox_relaxed_gate_signal_allowed_latest.json"
    latest_md = LOGS_DIR / "sandbox_relaxed_gate_signal_allowed_latest.md"

    txt_json = json.dumps(report, indent=2, default=json_safe)
    out_json.write_text(txt_json, encoding="utf-8")
    latest_json.write_text(txt_json, encoding="utf-8")

    lines: List[str] = [
        "# Relaxed Gate Signal Allowed",
        "",
        f"- Generated: {report.get('generated_at')}",
        f"- Input tuner report: {report.get('input_tuner_report')}",
        f"- Holdouts: {', '.join(str(x) for x in (report.get('input_holdouts') or []))}",
        f"- Feed session date used: {report.get('feed_session_date_used')}",
        f"- Active symbols: {', '.join(report.get('active_symbols') or [])}",
        "",
        "## Final",
        "",
        f"- Relaxed-gate pass symbols: {report.get('final',{}).get('relaxed_gate_pass_symbols')}",
        f"- Best signal allowed symbols: {report.get('final',{}).get('best_signal_allowed_symbols')}",
        "",
    ]

    for seg in ("EOD_STOCKS", "EOD_INDEX"):
        rows = list(((report.get("segments") or {}).get(seg) or {}).get("rows") or [])
        lines.extend(
            [
                f"## {seg}",
                "",
                "| Symbol | Relaxed Gate | Best Allowed | Score | Class Δ | Signal Δ | BigMoveCap Δ | RMSE Improve % | Feed Rows | Feed Live Ratio | Feed DB Ratio | Avg Conf | Rows 60d | Dates 60d | CE/PE Imbalance |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in rows:
            lines.append(_row_md(r))
        lines.append("")

    md = "\n".join(lines).strip() + "\n"
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")
    return out_json, out_md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tuner-report", type=str, default=str(DEFAULT_TUNER_REPORT))
    ap.add_argument("--snapshot-path", type=str, default=str(DEFAULT_SNAPSHOTS))
    ap.add_argument("--gateway-config", type=str, default=str(DEFAULT_GATEWAY_CFG))

    ap.add_argument("--gate-windows-min", type=int, default=3)
    ap.add_argument("--gate-test-rows-min", type=int, default=500)
    ap.add_argument("--gate-class-ratio-min", type=float, default=0.57)
    ap.add_argument("--gate-rmse-ratio-min", type=float, default=0.50)
    ap.add_argument("--gate-avg-class-delta-min", type=float, default=0.0)
    ap.add_argument("--gate-avg-rmse-improve-min", type=float, default=0.0)
    ap.add_argument("--gate-avg-signal-delta-min", type=float, default=0.0)
    args = ap.parse_args()

    report = run(
        tuner_report_path=Path(str(args.tuner_report)),
        snapshot_path=Path(str(args.snapshot_path)),
        gateway_config_path=Path(str(args.gateway_config)),
        windows_min=int(args.gate_windows_min),
        test_rows_min=int(args.gate_test_rows_min),
        class_ratio_min=float(args.gate_class_ratio_min),
        rmse_ratio_min=float(args.gate_rmse_ratio_min),
        avg_class_delta_min=float(args.gate_avg_class_delta_min),
        avg_rmse_improve_min=float(args.gate_avg_rmse_improve_min),
        avg_signal_delta_min=float(args.gate_avg_signal_delta_min),
    )
    out_json, out_md = write_report(report)
    print(out_json)
    print(out_md)


if __name__ == "__main__":
    main()
