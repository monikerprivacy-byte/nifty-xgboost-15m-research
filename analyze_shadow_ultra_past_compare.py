#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import polars as pl

import sandbox_ultra_hybrid_signal_capture_tuner as tuner
from analyze_session_normal_shadow_performance import (
    ContractEvent,
    INDEX_SYMBOLS,
    _evaluate_model_events,
    _floor_15m,
    _in_session,
    _load_contract_maps_with_fallback,
    _load_shadow_events,
    _parse_ist_dt,
    _safe_float,
)
from sandbox_shadow_head_mix_rolling_compare import _load_pack
from train_ultra_hybrid_fresh import ensure_feature_cols
from utils.live_dump_reader import discover_session_dates, load_session_rows


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ARTIFACT_DIR = ROOT / "artifacts" / "research"
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
SHADOW_DB_PATH = ROOT / "data" / "shadow_db_runtime" / "nifty_options_master.shadow.duckdb"

DUCK_SEGMENTS = ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M")
TIME_BUCKETS = (
    ("09:15-10:30", time(9, 15), time(10, 29, 59)),
    ("10:30-12:00", time(10, 30), time(11, 59, 59)),
    ("12:00-13:30", time(12, 0), time(13, 29, 59)),
    ("13:30-15:30", time(13, 30), time(15, 30, 0)),
)
CONF_THRESHOLDS = [35, 40, 45, 50, 55, 60, 65, 70, 75, 80]


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    try:
        fv = float(v)
    except Exception:
        return v
    if not math.isfinite(fv):
        return None
    return round(fv, d)


def _time_bucket_label(dt: Optional[datetime]) -> str:
    if dt is None:
        return "UNKNOWN"
    t = dt.timetz().replace(tzinfo=None)
    for label, start_t, end_t in TIME_BUCKETS:
        if start_t <= t <= end_t:
            return label
    return "OTHER"


@dataclass
class DuckPackPredictions:
    signal_mask: np.ndarray
    conf_pct: np.ndarray
    y_spike: np.ndarray
    y_direction: np.ndarray
    rows_count: int
    time_values: List[Optional[datetime]]
    date_values: List[str]


def _load_duck_pack(seg_key: str, family: str):
    if family == "ultra":
        if seg_key == "INTRADAY_INDEX_15M":
            return _load_pack("base", seg_key, ROOT / "models" / "ultra_hybrid" / "intraday_index_15m")
        return _load_pack("base", seg_key, ROOT / "models" / "ultra_hybrid" / "intraday_stocks_15m")
    if family == "shadow":
        if seg_key == "INTRADAY_INDEX_15M":
            return _load_pack(
                "intraday_index_15m_micro_alpha",
                seg_key,
                ROOT / "models" / "ultra_hybrid_shadow" / "intraday_index_15m_micro_alpha",
            )
        return _load_pack(
            "intraday_stocks_15m_signal_capture",
            seg_key,
            ROOT / "models" / "ultra_hybrid_shadow" / "intraday_stocks_15m_signal_capture",
        )
    raise RuntimeError(f"Unsupported family: {family}")


def _predict_duck_pack(df: pl.DataFrame, pack, time_col: str) -> DuckPackPredictions:
    dir_cols = list(pack.feature_cols["direction"])
    spk_cols = list(pack.feature_cols["spike"])
    union_cols = list(dict.fromkeys(dir_cols + spk_cols))
    df = ensure_feature_cols(df, union_cols)
    X_dir = df.select(dir_cols).to_numpy().astype(np.float32)
    X_spk = df.select(spk_cols).to_numpy().astype(np.float32)
    proba_dir = pack.models["direction"].predict_proba(X_dir)[:, 1].astype(np.float64)
    proba_spk = pack.models["spike"].predict_proba(X_spk)[:, 1].astype(np.float64)
    pred_dir = (proba_dir >= float(pack.thresholds["direction"])).astype(np.int32)
    pred_spk = (proba_spk >= float(pack.thresholds["spike"])).astype(np.int32)
    score = np.clip(proba_dir * proba_spk, 0.0, 1.0)
    signal_mask = (pred_dir == 1) & (pred_spk == 1)
    time_vals: List[Optional[datetime]] = []
    if time_col in df.columns:
        raw_vals = df[time_col].to_list()
        for raw in raw_vals:
            if isinstance(raw, datetime):
                time_vals.append(raw)
            else:
                time_vals.append(None)
    else:
        time_vals = [None] * len(df)
    if "_session_date" in df.columns:
        date_vals = [str(x) for x in df["_session_date"].to_list()]
    elif "date" in df.columns:
        date_vals = [str(x) for x in df["date"].to_list()]
    else:
        date_vals = [""] * len(df)
    return DuckPackPredictions(
        signal_mask=signal_mask,
        conf_pct=(score * 100.0).astype(np.float64),
        y_spike=df["y_spike"].to_numpy().astype(np.int32),
        y_direction=df["y_direction"].to_numpy().astype(np.int32),
        rows_count=int(len(df)),
        time_values=time_vals,
        date_values=date_vals,
    )


def _pick_best_threshold(
    rows: List[Dict[str, Any]],
    *,
    success_key: str,
    min_trades: int,
) -> Dict[str, Any]:
    valid = [row for row in rows if int(row.get("trades", 0) or 0) >= int(min_trades)]
    if not valid:
        valid = [row for row in rows if int(row.get("trades", 0) or 0) > 0]
    if not valid:
        return {"threshold_conf_pct": None}
    best = max(
        valid,
        key=lambda row: (
            float(row.get(success_key) or -1.0),
            int(row.get("trades", 0) or 0),
            -float(row.get("threshold_conf_pct", 0.0) or 0.0),
        ),
    )
    return dict(best)


def _summarize_duck_thresholds(preds: DuckPackPredictions, *, min_trades: int) -> Dict[str, Any]:
    sweep: List[Dict[str, Any]] = []
    for thr in CONF_THRESHOLDS:
        mask = preds.signal_mask & (preds.conf_pct >= float(thr))
        trades = int(np.sum(mask))
        spike_success = int(np.sum(preds.y_spike[mask] == 1)) if trades else 0
        dir_success = int(np.sum(preds.y_direction[mask] == 1)) if trades else 0
        sweep.append(
            {
                "threshold_conf_pct": int(thr),
                "trades": trades,
                "spike_success": spike_success,
                "direction_success": dir_success,
                "spike_success_rate": _round((spike_success / trades) if trades else None),
                "direction_success_rate": _round((dir_success / trades) if trades else None),
            }
        )
    best = _pick_best_threshold(sweep, success_key="spike_success_rate", min_trades=min_trades)
    return {"sweep": sweep, "best": best}


def _duck_time_regime(preds: DuckPackPredictions, threshold_conf_pct: Optional[float]) -> Dict[str, Any]:
    if threshold_conf_pct is None:
        return {}
    mask = preds.signal_mask & (preds.conf_pct >= float(threshold_conf_pct))
    out: Dict[str, Dict[str, Any]] = {}
    for idx, keep in enumerate(mask.tolist()):
        if not keep:
            continue
        bucket = _time_bucket_label(preds.time_values[idx])
        block = out.setdefault(bucket, {"trades": 0, "spike_success": 0, "direction_success": 0})
        block["trades"] += 1
        block["spike_success"] += int(preds.y_spike[idx] == 1)
        block["direction_success"] += int(preds.y_direction[idx] == 1)
    for bucket, block in out.items():
        trades = int(block["trades"])
        block["spike_success_rate"] = _round((block["spike_success"] / trades) if trades else None)
        block["direction_success_rate"] = _round((block["direction_success"] / trades) if trades else None)
    return out


def _run_duckdb_compare() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for seg_key in DUCK_SEGMENTS:
        ds = tuner._segment_dataset(seg_key, holdout_days=10)
        time_col = str(ds["time_col"])
        base_df = pl.concat([ds["train_df"], ds["val_df"], ds["test_df"]], how="vertical_relaxed")
        test_df = ds["test_df"]

        seg_out: Dict[str, Any] = {
            "rows": {
                "pair_total": int(len(base_df)),
                "test": int(len(test_df)),
            },
            "note": "DuckDB path is pair-level historical replay. Success here means actual next-30m spike-label hit on predicted signal rows, not direct single-contract 1.5x.",
            "families": {},
        }
        for family in ("ultra", "shadow"):
            pack = _load_duck_pack(seg_key, family)
            test_preds = _predict_duck_pack(test_df, pack, time_col=time_col)
            full_preds = _predict_duck_pack(base_df, pack, time_col=time_col)

            threshold_eval = _summarize_duck_thresholds(test_preds, min_trades=25)
            best_thr = threshold_eval["best"].get("threshold_conf_pct")
            full_mask = full_preds.signal_mask & (full_preds.conf_pct >= float(best_thr)) if best_thr is not None else np.zeros(full_preds.rows_count, dtype=bool)
            full_trades = int(np.sum(full_mask))
            full_spike_success = int(np.sum(full_preds.y_spike[full_mask] == 1)) if full_trades else 0
            full_dir_success = int(np.sum(full_preds.y_direction[full_mask] == 1)) if full_trades else 0

            seg_out["families"][family] = {
                "pack_name": str(pack.name),
                "threshold_selection_scope": "official_test_window",
                "best_confidence_from_test": threshold_eval["best"],
                "test_threshold_sweep": threshold_eval["sweep"],
                "all_history_replay_at_best_threshold": {
                    "threshold_conf_pct": best_thr,
                    "trades": full_trades,
                    "spike_success": full_spike_success,
                    "direction_success": full_dir_success,
                    "spike_success_rate": _round((full_spike_success / full_trades) if full_trades else None),
                    "direction_success_rate": _round((full_dir_success / full_trades) if full_trades else None),
                },
                "time_regime_at_best_threshold": _duck_time_regime(full_preds, best_thr),
            }
        out[seg_key] = seg_out
    return out


def _load_dump_events(
    rows: Iterable[Dict[str, Any]],
    session_date: str,
    *,
    mode: str,
) -> Dict[Any, ContractEvent]:
    events: Dict[Any, ContractEvent] = {}
    for row in rows:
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
        confidence_pct = _safe_float(row.get("confidence_pct"))
        if not option_type or not expiry_date or strike is None or price is None or price <= 0 or confidence_pct is None:
            continue
        dedupe_key = (symbol, option_type, float(strike), expiry_date, _floor_15m(dt))
        events.setdefault(
            dedupe_key,
            ContractEvent(
                symbol=symbol,
                option_type=option_type,
                expiry_date=expiry_date,
                strike=float(strike),
                entry_dt=dt,
                entry_price=float(price),
                confidence_pct=float(confidence_pct),
                is_allowed=bool(row.get("is_allowed", False)),
            ),
        )
    return events


def _dump_records_with_time(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in records:
        entry_txt = str(row.get("entry_dt") or "").strip()
        dt = _parse_ist_dt(entry_txt)
        item = dict(row)
        item["time_bucket"] = _time_bucket_label(dt)
        out.append(item)
    return out


def _summarize_dump_thresholds(
    records: List[Dict[str, Any]],
    *,
    min_trades: int,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for thr in CONF_THRESHOLDS:
        sub = [row for row in records if float(row.get("confidence_pct") or 0.0) >= float(thr)]
        trades = len(sub)
        hit15 = sum(1 for row in sub if bool(row.get("hit_1p5x")))
        hit20 = sum(1 for row in sub if bool(row.get("hit_2p0x")))
        allowed = sum(1 for row in sub if bool(row.get("is_allowed")))
        rows.append(
            {
                "threshold_conf_pct": int(thr),
                "trades": int(trades),
                "allowed_trades": int(allowed),
                "success_1p5x": int(hit15),
                "success_2p0x": int(hit20),
                "success_rate_1p5x": _round((hit15 / trades) if trades else None),
                "success_rate_2p0x": _round((hit20 / trades) if trades else None),
            }
        )
    best = _pick_best_threshold(rows, success_key="success_rate_1p5x", min_trades=min_trades)
    return {"sweep": rows, "best": best}


def _dump_time_regime(records: List[Dict[str, Any]], threshold_conf_pct: Optional[float]) -> Dict[str, Any]:
    if threshold_conf_pct is None:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for row in records:
        if float(row.get("confidence_pct") or 0.0) < float(threshold_conf_pct):
            continue
        bucket = str(row.get("time_bucket") or "UNKNOWN")
        block = out.setdefault(bucket, {"trades": 0, "success_1p5x": 0, "success_2p0x": 0, "allowed_trades": 0})
        block["trades"] += 1
        block["success_1p5x"] += int(bool(row.get("hit_1p5x")))
        block["success_2p0x"] += int(bool(row.get("hit_2p0x")))
        block["allowed_trades"] += int(bool(row.get("is_allowed")))
    for bucket, block in out.items():
        trades = int(block["trades"])
        block["success_rate_1p5x"] = _round((block["success_1p5x"] / trades) if trades else None)
        block["success_rate_2p0x"] = _round((block["success_2p0x"] / trades) if trades else None)
    return out


def _run_dump_compare() -> Dict[str, Any]:
    session_dates = discover_session_dates(root=ROOT)
    ultra_index_records: List[Dict[str, Any]] = []
    ultra_stock_records: List[Dict[str, Any]] = []
    shadow_index_records: List[Dict[str, Any]] = []
    dates_with_ultra = set()
    dates_with_shadow = set()
    source_kinds_by_date: Dict[str, str] = {}

    for session_date in session_dates:
        source, rows = load_session_rows(session_date, root=ROOT)
        if not rows:
            continue
        source_kinds_by_date[session_date] = str(source.kind)
        try:
            contract_map, by_sem, _db_source = _load_contract_maps_with_fallback(DB_PATH, session_date, SHADOW_DB_PATH)
        except Exception:
            continue

        ultra_index_events = _load_dump_events(rows, session_date, mode="index")
        ultra_stock_events = _load_dump_events(rows, session_date, mode="stocks")
        if ultra_index_events:
            dates_with_ultra.add(session_date)
            ultra_index_records.extend(_dump_records_with_time(_evaluate_model_events(contract_map, ultra_index_events.values())))
        if ultra_stock_events:
            dates_with_ultra.add(session_date)
            ultra_stock_records.extend(_dump_records_with_time(_evaluate_model_events(contract_map, ultra_stock_events.values())))

        shadow_events, _stats = _load_shadow_events(session_date, by_sem)
        if shadow_events.get("challenger"):
            dates_with_shadow.add(session_date)
            shadow_index_records.extend(_dump_records_with_time(_evaluate_model_events(contract_map, shadow_events["challenger"].values())))

    ultra_index_eval = _summarize_dump_thresholds(ultra_index_records, min_trades=15)
    ultra_stock_eval = _summarize_dump_thresholds(ultra_stock_records, min_trades=15)
    shadow_eval = _summarize_dump_thresholds(shadow_index_records, min_trades=10)

    return {
        "coverage": {
            "dump_session_dates_with_ultra_rows": sorted(dates_with_ultra),
            "dump_session_dates_with_shadow_rows": sorted(dates_with_shadow),
            "source_kind_by_date": source_kinds_by_date,
            "notes": [
                "Archived market-dump rows provide ultra-hybrid live-output replay for index and stocks.",
                "Persisted shadow prediction archive is index-only in current repo, so dump-data shadow stocks are not available.",
            ],
        },
        "ultra_index": {
            "records": int(len(ultra_index_records)),
            "threshold_sweep": ultra_index_eval["sweep"],
            "best_confidence": ultra_index_eval["best"],
            "time_regime_at_best_threshold": _dump_time_regime(ultra_index_records, ultra_index_eval["best"].get("threshold_conf_pct")),
        },
        "ultra_stocks": {
            "records": int(len(ultra_stock_records)),
            "threshold_sweep": ultra_stock_eval["sweep"],
            "best_confidence": ultra_stock_eval["best"],
            "time_regime_at_best_threshold": _dump_time_regime(ultra_stock_records, ultra_stock_eval["best"].get("threshold_conf_pct")),
        },
        "shadow_index_challenger": {
            "records": int(len(shadow_index_records)),
            "threshold_sweep": shadow_eval["sweep"],
            "best_confidence": shadow_eval["best"],
            "time_regime_at_best_threshold": _dump_time_regime(shadow_index_records, shadow_eval["best"].get("threshold_conf_pct")),
        },
    }


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": _now_iso(),
        "scope": {
            "duckdb": "pair-level historical replay on intraday ultra/shadow packs with threshold selected from official test window and applied to all-history replay",
            "dump_data": "archived live-market-dump replay with actual contract 1.5x/2.0x outcomes from DuckDB intraday option paths",
        },
        "duckdb_compare": _run_duckdb_compare(),
        "dump_compare": _run_dump_compare(),
    }
    ts = _now_ts()
    out_path = ARTIFACT_DIR / f"shadow_ultra_past_compare_{ts}.json"
    latest_path = ARTIFACT_DIR / "shadow_ultra_past_compare_latest.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    latest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(str(out_path))


if __name__ == "__main__":
    main()
