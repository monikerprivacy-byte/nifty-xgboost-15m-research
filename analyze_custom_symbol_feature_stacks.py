#!/usr/bin/env python3
"""
Train temporary per-symbol shadow models to inspect which feature stacks
actually matter on a custom symbol such as SENSEX.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import polars as pl

from data_engine import DataEngine
from evaluate_symbol_current_ultra import _load_custom_dataset
from train_ultra_hybrid_fresh import ensure_feature_cols, train_direction, train_regressor, train_spike


ROOT = Path(__file__).resolve().parent
ULTRA_DIR = ROOT / "models" / "ultra_hybrid"
LOGS_DIR = ROOT / "logs"


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_segment_feature_cols(seg_dir: Path) -> List[str]:
    feature_path = seg_dir / "feature_columns.pkl"
    cols = [str(c).strip() for c in list(joblib.load(feature_path) or []) if str(c).strip()]
    if not cols:
        raise RuntimeError(f"Empty segment feature columns: {feature_path}")
    return cols


def _full_intraday_pair_features() -> List[str]:
    base = [str(c).strip() for c in DataEngine().get_feature_columns() if str(c).strip()]
    out: List[str] = []
    for name in base:
        out.append(f"ce_{name}")
        out.append(f"pe_{name}")
    return out


def _gain_vector_from_model(model: Any, feature_cols: List[str]) -> np.ndarray:
    vec = np.zeros(len(feature_cols), dtype=np.float64)
    booster = model.get_booster() if hasattr(model, "get_booster") else None
    if booster is None:
        return vec
    raw = booster.get_score(importance_type="gain") or {}
    for key, value in raw.items():
        if not (isinstance(key, str) and key.startswith("f")):
            continue
        try:
            idx = int(key[1:])
        except Exception:
            continue
        if 0 <= idx < len(feature_cols):
            vec[idx] = float(value)
    return vec


def _top_features(vec: np.ndarray, feature_cols: List[str], top_n: int) -> List[Dict[str, Any]]:
    pairs = [(feature_cols[i], float(vec[i])) for i in range(len(feature_cols)) if float(vec[i]) > 0.0]
    pairs.sort(key=lambda x: x[1], reverse=True)
    return [{"feature": name, "gain": gain} for name, gain in pairs[: max(1, int(top_n))]]


def _train_feature_pack(
    *,
    pack_name: str,
    feature_cols: List[str],
    ds: Dict[str, Any],
    dir_params: Dict[str, Any],
    top_n: int,
) -> Dict[str, Any]:
    train_df = ensure_feature_cols(ds["train_df"], feature_cols)
    val_df = ensure_feature_cols(ds["val_df"], feature_cols)
    test_df = ensure_feature_cols(ds["test_df"], feature_cols)

    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(feature_cols).to_numpy().astype(np.float32)

    y_train_dir = train_df["y_direction"].to_numpy().astype(np.int32)
    y_val_dir = val_df["y_direction"].to_numpy().astype(np.int32)
    y_test_dir = test_df["y_direction"].to_numpy().astype(np.int32)

    y_train_gain = train_df["y_gain"].to_numpy().astype(np.float32)
    y_val_gain = val_df["y_gain"].to_numpy().astype(np.float32)
    y_test_gain = test_df["y_gain"].to_numpy().astype(np.float32)

    y_train_stop = train_df["y_stop"].to_numpy().astype(np.float32)
    y_val_stop = val_df["y_stop"].to_numpy().astype(np.float32)
    y_test_stop = test_df["y_stop"].to_numpy().astype(np.float32)

    y_train_spike = train_df["y_spike"].to_numpy().astype(np.int32)
    y_val_spike = val_df["y_spike"].to_numpy().astype(np.int32)
    y_test_spike = test_df["y_spike"].to_numpy().astype(np.int32)

    direction_model, direction_thr, direction_metrics = train_direction(
        params=dir_params,
        X_train=X_train,
        y_train=y_train_dir,
        X_val=X_val,
        y_val=y_val_dir,
        X_test=X_test,
        y_test=y_test_dir,
    )
    gain_model, gain_metrics = train_regressor(
        params=dir_params,
        X_train=X_train,
        y_train=y_train_gain,
        X_val=X_val,
        y_val=y_val_gain,
        X_test=X_test,
        y_test=y_test_gain,
    )
    stop_model, stop_metrics = train_regressor(
        params=dir_params,
        X_train=X_train,
        y_train=y_train_stop,
        X_val=X_val,
        y_val=y_val_stop,
        X_test=X_test,
        y_test=y_test_stop,
    )
    spike_model, spike_thr, spike_metrics = train_spike(
        params=dir_params,
        X_train=X_train,
        y_train=y_train_spike,
        X_val=X_val,
        y_val=y_val_spike,
        X_test=X_test,
        y_test=y_test_spike,
    )

    gains_by_head = {
        "direction": _gain_vector_from_model(direction_model, feature_cols),
        "gain": _gain_vector_from_model(gain_model, feature_cols),
        "stop": _gain_vector_from_model(stop_model, feature_cols),
        "spike": _gain_vector_from_model(spike_model, feature_cols),
    }
    overall_gain = np.zeros(len(feature_cols), dtype=np.float64)
    for vec in gains_by_head.values():
        overall_gain += vec

    nonzero_idx = [i for i, val in enumerate(overall_gain.tolist()) if float(val) > 0.0]
    zero_idx = [i for i, val in enumerate(overall_gain.tolist()) if float(val) <= 0.0]

    return {
        "pack": pack_name,
        "feature_count_input": int(len(feature_cols)),
        "feature_count_nonzero_gain": int(len(nonzero_idx)),
        "feature_count_zero_gain": int(len(zero_idx)),
        "thresholds": {
            "direction": float(direction_thr),
            "spike": float(spike_thr),
        },
        "metrics": {
            "direction_test_accuracy": float(direction_metrics["test_accuracy"]),
            "direction_test_balanced_accuracy": float(direction_metrics["test_balanced_accuracy"]),
            "spike_test_accuracy": float(spike_metrics["test_accuracy"]),
            "spike_test_balanced_accuracy": float(spike_metrics["test_balanced_accuracy"]),
            "gain_rmse": float(gain_metrics["rmse"]),
            "gain_mae": float(gain_metrics["mae"]),
            "stop_rmse": float(stop_metrics["rmse"]),
            "stop_mae": float(stop_metrics["mae"]),
        },
        "top_features_overall": _top_features(overall_gain, feature_cols, top_n=top_n),
        "top_features_by_head": {
            head: _top_features(vec, feature_cols, top_n=min(12, int(top_n)))
            for head, vec in gains_by_head.items()
        },
        "nonzero_features": [str(feature_cols[i]) for i in nonzero_idx],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze custom symbol feature stacks with temporary local training.")
    ap.add_argument("--symbol", required=True, help="Custom symbol, e.g. SENSEX")
    ap.add_argument("--segment", default="INTRADAY_INDEX_15M", help="Reference production segment")
    ap.add_argument("--db-path", required=True, help="DuckDB path containing experiment rows")
    ap.add_argument("--lookback-days", type=int, default=180, help="Optional raw lookback before feature build")
    ap.add_argument("--top-n", type=int, default=20, help="Top features to include in report")
    args = ap.parse_args()

    symbol = str(args.symbol or "").upper().strip()
    segment_key = str(args.segment or "").upper().strip()
    db_path = Path(str(args.db_path or "")).expanduser()
    if not db_path.exists():
        raise SystemExit(f"DB path not found: {db_path}")

    seg_dir = ULTRA_DIR / segment_key.lower()
    seg_meta = json.loads((seg_dir / "meta.json").read_text(encoding="utf-8"))
    dir_params = dict(((seg_meta.get("best", {}) or {}).get("params", {}) or {}))
    if not dir_params:
        raise RuntimeError(f"Missing best params in {seg_dir / 'meta.json'}")

    ds = _load_custom_dataset(
        symbol=symbol,
        segment_key=segment_key,
        db_path=db_path,
        lookback_days=int(args.lookback_days or 0),
    )

    current_best_cols = _load_segment_feature_cols(seg_dir)
    full_cols = _full_intraday_pair_features()

    packs = []
    packs.append(
        _train_feature_pack(
            pack_name="current_segment_best_features",
            feature_cols=current_best_cols,
            ds=ds,
            dir_params=dir_params,
            top_n=int(args.top_n),
        )
    )
    packs.append(
        _train_feature_pack(
            pack_name="full_engineered_pair_features",
            feature_cols=full_cols,
            ds=ds,
            dir_params=dir_params,
            top_n=int(args.top_n),
        )
    )

    current_best_set = set(packs[0]["nonzero_features"])
    full_set = set(packs[1]["nonzero_features"])
    outside_current = sorted(full_set - current_best_set)
    outside_current_top = [
        row
        for row in packs[1]["top_features_overall"]
        if str(row.get("feature")) in set(outside_current)
    ]

    report = {
        "generated_at": datetime.now().isoformat(),
        "symbol": symbol,
        "segment": segment_key,
        "db_path": str(db_path),
        "rows": {
            "raw": int(len(ds["df_raw"])),
            "features": int(len(ds["df_feat"])),
            "pair": int(len(ds["df_pair"])),
            "train": int(len(ds["train_df"])),
            "val": int(len(ds["val_df"])),
            "test": int(len(ds["test_df"])),
        },
        "reference_segment_feature_count": int(len(current_best_cols)),
        "all_engineered_pair_feature_count": int(len(full_cols)),
        "feature_stacks": packs,
        "outside_current_best_features": {
            "count_nonzero_gain": int(len(outside_current)),
            "features": outside_current,
            "top_features": outside_current_top[: min(12, int(args.top_n))],
        },
    }

    out_path = LOGS_DIR / f"custom_symbol_feature_stacks_{symbol.lower()}_{_now_ts()}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(str(out_path))


if __name__ == "__main__":
    main()
