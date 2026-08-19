#!/usr/bin/env python3
"""
Evaluate a custom symbol against the current deployed ultra-hybrid segment
without changing production models or symbol universe.
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import polars as pl

import data_engine as data_engine_module
import settings as settings_module
from data_engine import DataEngine
from evaluate_ultra_full_current import _predict_current, json_safe
from predictor import PredictionEngine
from settings import DB_PATH, DB_TABLE_NAME, INTRADAY_TABLE_NAME
from train_ultra_hybrid_best_mix import eval_head_models
from train_ultra_hybrid_fresh import (
    apply_intraday_quality_filter,
    build_pair_frame,
    ensure_feature_cols,
    load_segment_meta,
    resolve_spike_min_return_pct,
    segment_source,
    split_time_ordered,
)
from utils.intraday_table_router import intraday_research_table
from utils.duckdb_readonly import open_read_connection


ROOT = Path(__file__).resolve().parent
ULTRA_DIR = ROOT / "models" / "ultra_hybrid"
LOGS_DIR = ROOT / "logs"


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@contextmanager
def _temporary_symbol_universe(symbol: str):
    """Extend the research symbol universe in-memory for isolated eval only."""
    sym = str(symbol or "").upper().strip()
    targets = []
    for module in (settings_module, data_engine_module):
        universe = getattr(module, "CUSTOM_SYMBOL_UNIVERSE", None)
        if isinstance(universe, list):
            original = list(universe)
            normalized = {str(s).upper().strip() for s in universe if str(s).strip()}
            if sym and sym not in normalized:
                universe.append(sym)
            targets.append((universe, original))
    try:
        yield
    finally:
        for universe, original in reversed(targets):
            universe[:] = original


def _load_raw_rows_from_db(db_path: Path, table: str, symbols: List[str]) -> pl.DataFrame:
    placeholders = ",".join(["?"] * len(symbols))
    query = f"SELECT * FROM {table} WHERE symbol IN ({placeholders})"
    with open_read_connection(str(db_path), context=f"symbol_ultra_eval.{table}") as con:
        return pl.from_arrow(con.execute(query, symbols).arrow())


def _table_exists_in_db(db_path: Path, table: str) -> bool:
    name = str(table or "").strip()
    if not name:
        return False
    with open_read_connection(str(db_path), context=f"symbol_ultra_eval.table_exists.{name}") as con:
        row = con.execute(
            """
            SELECT COUNT(*)
            FROM information_schema.tables
            WHERE table_name = ?
            """,
            [name],
        ).fetchone()
    return bool(int((row or [0])[0] or 0) > 0)


def _resolve_source_table(segment_source_type: str, db_path: Path) -> str:
    if not str(segment_source_type or "").upper().startswith("INTRA"):
        return DB_TABLE_NAME
    preferred = str(intraday_research_table() or "").strip()
    if preferred and _table_exists_in_db(db_path, preferred):
        return preferred
    fallback = str(INTRADAY_TABLE_NAME or "").strip()
    if fallback and _table_exists_in_db(db_path, fallback):
        return fallback
    raise RuntimeError(
        f"No intraday source table found in {db_path}. Tried: {preferred or '-'}, {fallback or '-'}"
    )


def _load_custom_dataset(symbol: str, segment_key: str, db_path: Path, lookback_days: int = 0) -> Dict[str, Any]:
    seg_dir = ULTRA_DIR / str(segment_key).lower()
    seg_meta = load_segment_meta(seg_dir)
    src_type = segment_source(segment_key, seg_meta)
    table = _resolve_source_table(src_type, db_path)
    base_features = list(DataEngine().get_feature_columns())
    feature_path = seg_dir / "feature_columns.pkl"
    feature_cols = [str(c) for c in list(__import__("joblib").load(feature_path) or []) if str(c).strip()]

    df_raw = _load_raw_rows_from_db(db_path=db_path, table=table, symbols=[symbol])
    if lookback_days > 0 and not df_raw.is_empty():
        time_col_raw = "ts" if "ts" in df_raw.columns else "date"
        if time_col_raw in df_raw.columns:
            cutoff = pl.lit(datetime.now()).cast(pl.Datetime) - pl.duration(days=int(lookback_days))
            df_raw = df_raw.filter(pl.col(time_col_raw).cast(pl.Datetime, strict=False) >= cutoff)
    df_raw = apply_intraday_quality_filter(df_raw, segment_key)

    with _temporary_symbol_universe(symbol):
        de = DataEngine()
        df_feat = de.engineer_all_features(df_raw)
    time_col = "ts" if ("ts" in df_feat.columns and bool(df_feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    forward_bars = int(seg_meta.get("forward_bars", 2) or 2)
    spike_min_return_pct = resolve_spike_min_return_pct(
        segment_key,
        src_type,
        float((seg_meta.get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 0.6 if src_type.startswith("INTRA") else 1.2)),
    )
    df_pair = build_pair_frame(
        df_feat=df_feat,
        base_features=base_features,
        time_col=time_col,
        forward_bars=forward_bars,
        spike_min_return_pct=spike_min_return_pct,
    )
    df_pair = ensure_feature_cols(df_pair, feature_cols)
    train_df, val_df, test_df = split_time_ordered(df_pair, time_col)
    return {
        "seg_meta": seg_meta,
        "seg_dir": seg_dir,
        "src_type": src_type,
        "feature_cols": feature_cols,
        "time_col": time_col,
        "df_raw": df_raw,
        "df_feat": df_feat,
        "df_pair": df_pair,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
    }


def _current_segment_thresholds(engine: PredictionEngine, seg_key: str) -> Dict[str, float]:
    out = dict(engine._effective_thresholds())
    raw = dict((engine.ultra_hybrid_segments.get(seg_key, {}) or {}).get("thresholds", {}) or {})
    for key in ("direction", "spike", "score", "min_gain", "rr_ratio", "max_stop_pct"):
        if key not in raw:
            continue
        try:
            out[key] = float(raw[key])
        except Exception:
            continue
    if "score" not in out and "direction" in out and "spike" in out:
        out["score"] = float(np.clip(float(out["direction"]) * float(out["spike"]), 0.05, 0.95))
    out["max_stop_pct"] = float(out.get("max_stop_pct", 15.0) or 15.0)
    return out


def _build_gate_mask(
    preds: Dict[str, Any],
    *,
    direction_thr: float,
    spike_thr: float,
    score_thr: float,
    min_gain: float,
    rr_thr: float,
    max_stop_pct: float,
    disable_spike_gate: bool,
) -> np.ndarray:
    gain = np.asarray(preds["gain_pred"], dtype=np.float64)
    stop = np.asarray(preds["stop_pred"], dtype=np.float64)
    direction_prob = np.asarray(preds["direction_prob"], dtype=np.float64)
    spike_prob = np.asarray(preds["spike_prob"], dtype=np.float64)
    spike_score = np.asarray(preds["spike_score"], dtype=np.float64)
    rr = np.where(np.abs(stop) > 1e-9, np.abs(gain / stop), 0.0).astype(np.float64)
    mask = (
        (direction_prob >= float(direction_thr))
        & (gain >= float(min_gain))
        & (rr >= float(rr_thr))
        & (np.abs(stop) <= float(max_stop_pct))
    )
    if not disable_spike_gate:
        mask = mask & (spike_prob >= float(spike_thr)) & (spike_score >= float(score_thr))
    return mask


def _gate_summary(preds: Dict[str, Any], mask: np.ndarray, *, direction_thr: float) -> Dict[str, Any]:
    n = int(mask.size)
    passed = int(mask.sum())
    gain = np.asarray(preds["gain_pred"], dtype=np.float64)
    stop = np.asarray(preds["stop_pred"], dtype=np.float64)
    direction_prob = np.asarray(preds["direction_prob"], dtype=np.float64)
    spike_prob = np.asarray(preds["spike_prob"], dtype=np.float64)
    spike_score = np.asarray(preds["spike_score"], dtype=np.float64)
    rr = np.where(np.abs(stop) > 1e-9, np.abs(gain / stop), 0.0).astype(np.float64)
    y_direction = np.asarray(preds["y_direction"], dtype=np.int32)
    dir_pred = (direction_prob >= float(direction_thr)).astype(np.int32)

    out: Dict[str, Any] = {
        "pass_count": passed,
        "entry_rate_pct": float((passed / n) * 100.0) if n > 0 else 0.0,
        "avg_predicted_gain": 0.0,
        "avg_predicted_stop": 0.0,
        "avg_rr": 0.0,
        "avg_direction_prob": 0.0,
        "avg_spike_prob": 0.0,
        "avg_spike_score": 0.0,
        "direction_agreement_pct": 0.0,
    }
    if passed <= 0:
        return out
    out.update(
        {
            "avg_predicted_gain": float(np.mean(gain[mask])),
            "avg_predicted_stop": float(np.mean(stop[mask])),
            "avg_rr": float(np.mean(rr[mask])),
            "avg_direction_prob": float(np.mean(direction_prob[mask])),
            "avg_spike_prob": float(np.mean(spike_prob[mask])),
            "avg_spike_score": float(np.mean(spike_score[mask])),
            "direction_agreement_pct": float(np.mean(dir_pred[mask] == y_direction[mask]) * 100.0),
        }
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate one custom symbol against current ultra-hybrid segment gates.")
    ap.add_argument("--symbol", required=True, help="Symbol to evaluate, e.g. SENSEX")
    ap.add_argument("--segment", default="INTRADAY_INDEX_15M", help="Ultra-hybrid segment key")
    ap.add_argument("--lookback-days", type=int, default=0, help="Optional DB lookback filter before feature build")
    ap.add_argument("--db-path", default=str(DB_PATH), help="DuckDB path containing the symbol rows to evaluate")
    args = ap.parse_args()

    symbol = str(args.symbol or "").upper().strip()
    segment_key = str(args.segment or "").upper().strip()
    db_path = Path(str(args.db_path or DB_PATH)).expanduser()
    if not symbol:
        raise SystemExit("Missing --symbol")
    if not db_path.exists():
        raise SystemExit(f"DB path not found: {db_path}")

    engine = PredictionEngine()
    if not engine.load_models():
        raise SystemExit("Could not load current predictor models.")

    ds = _load_custom_dataset(
        symbol=symbol,
        segment_key=segment_key,
        db_path=db_path,
        lookback_days=int(args.lookback_days or 0),
    )
    seg_meta = ds["seg_meta"]
    train_symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
    thresholds = _current_segment_thresholds(engine, segment_key)
    disable_spike_gate = (segment_key == "EOD_INDEX")

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "symbol": symbol,
        "segment": segment_key,
        "db_path": str(db_path),
        "segment_source": str(ds["src_type"]),
        "symbol_in_training_universe": bool(symbol in train_symbols),
        "segment_training_symbols": train_symbols,
        "rows": {
            "raw": int(len(ds["df_raw"])),
            "features": int(len(ds["df_feat"])),
            "pair": int(len(ds["df_pair"])),
            "train": int(len(ds["train_df"])),
            "val": int(len(ds["val_df"])),
            "test": int(len(ds["test_df"])),
        },
        "thresholds": dict(thresholds),
    }

    if ds["test_df"].is_empty():
        report["skipped"] = True
        report["reason"] = "no test rows available after feature/pair build"
    else:
        eval_metrics = eval_head_models(
            test_df=ds["test_df"],
            feature_cols=list(ds["feature_cols"]),
            seg_dir=ds["seg_dir"],
            direction_thr=float(thresholds["direction"]),
            spike_thr=float(thresholds.get("spike", 0.5)),
        )
        preds = _predict_current(
            seg_dir=ds["seg_dir"],
            feature_cols=list(ds["feature_cols"]),
            threshold_dir=float(thresholds["direction"]),
            threshold_spike=float(thresholds.get("spike", 0.5)),
            test_df=ds["test_df"],
        )
        preds["y_direction"] = ds["test_df"]["y_direction"].to_numpy().astype(np.int32)
        gate_mask = _build_gate_mask(
            preds,
            direction_thr=float(thresholds["direction"]),
            spike_thr=float(thresholds.get("spike", 0.5)),
            score_thr=float(thresholds.get("score", 0.5)),
            min_gain=float(thresholds.get("min_gain", 5.0)),
            rr_thr=float(thresholds.get("rr_ratio", 1.5)),
            max_stop_pct=float(thresholds.get("max_stop_pct", 15.0)),
            disable_spike_gate=bool(disable_spike_gate),
        )
        report["metrics_current_models"] = eval_metrics
        report["gate_summary_current_thresholds"] = _gate_summary(
            preds,
            gate_mask,
            direction_thr=float(thresholds["direction"]),
        )
        report["gate_summary_current_thresholds"]["disable_spike_gate"] = bool(disable_spike_gate)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = _now_ts()
    out_json = LOGS_DIR / f"symbol_ultra_eval_{symbol.lower()}_{stamp}.json"
    latest_json = LOGS_DIR / f"symbol_ultra_eval_{symbol.lower()}_latest.json"
    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    print(str(out_json))


if __name__ == "__main__":
    main()
