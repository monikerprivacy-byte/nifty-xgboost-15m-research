#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from operator_clean.feature_contract import FEATURE_COLUMNS, build_feature_frame
from operator_clean.training_dataset import load_latest_operator_snapshot
from settings import INDEX_SYMBOLS


def _import_xgboost() -> Any:
    try:
        import xgboost as xgb
    except Exception as exc:
        raise RuntimeError("xgboost is required for scoring operator-clean hybrid model.") from exc
    return xgb


def _choose_active_side(ce_score: float, pe_score: float, min_score: float = 60.0, min_gap: float = 12.0) -> tuple[str, float, str]:
    gap = abs(float(ce_score) - float(pe_score))
    if ce_score >= min_score and (ce_score - pe_score) >= min_gap:
        return "CE", gap, ""
    if pe_score >= min_score and (pe_score - ce_score) >= min_gap:
        return "PE", gap, ""
    if gap < min_gap:
        return "NONE", gap, "side_gap_too_small"
    return "NONE", gap, "side_score_below_floor"


def _ensure_output_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS operator_model_score_snapshot (
            schema_version VARCHAR NOT NULL,
            model_family VARCHAR NOT NULL,
            session_date DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            event_ts TIMESTAMP NOT NULL,
            publish_ts TIMESTAMP NOT NULL,
            ce_prob_1p5x DOUBLE,
            pe_prob_1p5x DOUBLE,
            ce_score_blend DOUBLE,
            pe_score_blend DOUBLE,
            active_side VARCHAR,
            active_side_gap DOUBLE,
            no_trade_reason VARCHAR,
            PRIMARY KEY (symbol, event_ts)
        )
        """
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Score latest operator snapshot with operator-clean hybrid models.")
    ap.add_argument("--db-path", default="data/nifty_options_master.duckdb")
    ap.add_argument("--model-dir", default="models/operator_clean_hybrid_v1")
    ap.add_argument("--symbols", default="")
    ap.add_argument("--lookback-days", type=int, default=7)
    ap.add_argument("--ce-prob-weight", type=float, default=0.35)
    ap.add_argument("--pe-prob-weight", type=float, default=0.35)
    ap.add_argument("--index-min-score", type=float, default=50.0)
    ap.add_argument("--stock-min-score", type=float, default=60.0)
    ap.add_argument("--min-gap", type=float, default=10.0)
    args = ap.parse_args()

    xgb = _import_xgboost()

    model_dir = Path(str(args.model_dir)).expanduser().resolve()
    manifest_path = model_dir / "manifest.json"
    ce_model_path = model_dir / "ce_1p5x_model.json"
    pe_model_path = model_dir / "pe_1p5x_model.json"
    if not manifest_path.exists() or not ce_model_path.exists() or not pe_model_path.exists():
        raise RuntimeError("Missing operator-clean model artifacts. Run train_operator_clean_hybrid.py first.")

    with manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    snapshot = load_latest_operator_snapshot(
        db_path=args.db_path,
        lookback_days=args.lookback_days,
        symbols=args.symbols,
    )
    if snapshot.empty:
        print(json.dumps({"ok": True, "rows": 0, "note": "no snapshot rows"}, indent=2))
        return 0

    ce_model = xgb.XGBClassifier()
    pe_model = xgb.XGBClassifier()
    ce_model.load_model(str(ce_model_path))
    pe_model.load_model(str(pe_model_path))

    feature_frame = build_feature_frame(snapshot.to_dict("records"))
    model_feature_columns = [str(c) for c in (manifest.get("feature_columns") or FEATURE_COLUMNS)]
    for col in model_feature_columns:
        if col not in feature_frame.columns:
            feature_frame[col] = 0.0
    feature_frame = feature_frame[model_feature_columns]

    ce_prob = ce_model.predict_proba(feature_frame)[:, 1]
    pe_prob = pe_model.predict_proba(feature_frame)[:, 1]

    ce_weight = max(0.0, min(1.0, float(args.ce_prob_weight)))
    pe_weight = max(0.0, min(1.0, float(args.pe_prob_weight)))

    out = snapshot[["session_date", "symbol", "event_ts", "ce_trade_score_final", "pe_trade_score_final"]].copy()
    out["ce_prob_1p5x"] = ce_prob
    out["pe_prob_1p5x"] = pe_prob

    out["ce_score_blend"] = (
        (1.0 - ce_weight) * pd.to_numeric(out["ce_trade_score_final"], errors="coerce").fillna(50.0)
        + ce_weight * (out["ce_prob_1p5x"] * 100.0)
    )
    out["pe_score_blend"] = (
        (1.0 - pe_weight) * pd.to_numeric(out["pe_trade_score_final"], errors="coerce").fillna(50.0)
        + pe_weight * (out["pe_prob_1p5x"] * 100.0)
    )

    active_side: list[str] = []
    active_gap: list[float] = []
    no_trade_reason: list[str] = []
    index_set = {str(sym).strip().upper() for sym in INDEX_SYMBOLS if str(sym).strip()}
    index_min_score = max(0.0, min(100.0, float(args.index_min_score)))
    stock_min_score = max(0.0, min(100.0, float(args.stock_min_score)))
    min_gap = max(0.0, min(100.0, float(args.min_gap)))
    for _, row in out.iterrows():
        sym_u = str(row.get("symbol") or "").strip().upper()
        min_score = index_min_score if sym_u in index_set else stock_min_score
        side, gap, reason = _choose_active_side(
            ce_score=float(row["ce_score_blend"]),
            pe_score=float(row["pe_score_blend"]),
            min_score=min_score,
            min_gap=min_gap,
        )
        active_side.append(side)
        active_gap.append(float(gap))
        no_trade_reason.append(reason)

    out["active_side"] = active_side
    out["active_side_gap"] = active_gap
    out["no_trade_reason"] = no_trade_reason

    publish_ts = datetime.now().isoformat(timespec="seconds")
    out.insert(0, "schema_version", "operator_clean_score_v1")
    out.insert(1, "model_family", str(manifest.get("family") or "operator_clean_hybrid_v1"))
    out.insert(5, "publish_ts", publish_ts)

    db_path = Path(str(args.db_path)).expanduser().resolve()
    with duckdb.connect(str(db_path)) as conn:
        _ensure_output_table(conn)
        conn.register("_operator_clean_score_df", out)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO operator_model_score_snapshot
                SELECT
                    schema_version,
                    model_family,
                    CAST(session_date AS DATE),
                    UPPER(symbol),
                    CAST(event_ts AS TIMESTAMP),
                    CAST(publish_ts AS TIMESTAMP),
                    CAST(ce_prob_1p5x AS DOUBLE),
                    CAST(pe_prob_1p5x AS DOUBLE),
                    CAST(ce_score_blend AS DOUBLE),
                    CAST(pe_score_blend AS DOUBLE),
                    active_side,
                    CAST(active_side_gap AS DOUBLE),
                    no_trade_reason
                FROM _operator_clean_score_df
                """
            )
        finally:
            conn.unregister("_operator_clean_score_df")

    summary = {
        "ok": True,
        "rows": int(len(out)),
        "thresholds": {
            "index_min_score": float(index_min_score),
            "stock_min_score": float(stock_min_score),
            "min_gap": float(min_gap),
        },
        "active_side_counts": {
            "CE": int(np.sum(out["active_side"] == "CE")),
            "PE": int(np.sum(out["active_side"] == "PE")),
            "NONE": int(np.sum(out["active_side"] == "NONE")),
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
