#!/usr/bin/env python3
"""
validate_upgrade.py
===================

Sanity validator for the current (XGBoost) training stack.
This script is intentionally lightweight and non-destructive.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _ok(msg: str) -> None:
    print(f"PASS: {msg}")


def _fail(msg: str) -> None:
    print(f"FAIL: {msg}")
    raise SystemExit(1)


def main() -> int:
    print("=" * 72)
    print("TRAINING STACK SANITY VALIDATION")
    print("=" * 72)

    # ------------------------------------------------------------------
    # TEST 1: Import surface (current codebase)
    # ------------------------------------------------------------------
    print("\nTEST 1: imports")
    try:
        from trainer import XGBTrainer, make_json_safe
        from data_engine import DataEngine
        from sequence_builder import build_flat_sequences
        from settings import (
            XGB_TRAINING_CONFIG,
            FLAT_FEATURE_DIM,
            SEQUENCE_FEATURE_DIM,
            N_DE_FEATURES,
            SEQ_LEN,
        )
    except Exception as exc:
        _fail(f"import error: {type(exc).__name__}: {exc}")
    _ok("current modules imported")

    # ------------------------------------------------------------------
    # TEST 2: Dimension invariants from settings
    # ------------------------------------------------------------------
    print("\nTEST 2: dimension invariants")
    if int(N_DE_FEATURES) <= 0:
        _fail(f"N_DE_FEATURES must be > 0, got {N_DE_FEATURES}")
    if int(SEQUENCE_FEATURE_DIM) != int(N_DE_FEATURES):
        _fail(
            f"SEQUENCE_FEATURE_DIM mismatch: {SEQUENCE_FEATURE_DIM} != {N_DE_FEATURES}"
        )
    if int(FLAT_FEATURE_DIM) != int(N_DE_FEATURES) * int(SEQ_LEN):
        _fail(
            "FLAT_FEATURE_DIM mismatch: "
            f"{FLAT_FEATURE_DIM} != {N_DE_FEATURES}*{SEQ_LEN}"
        )
    _ok(
        f"dims OK (N_DE_FEATURES={N_DE_FEATURES}, SEQ_LEN={SEQ_LEN}, FLAT_FEATURE_DIM={FLAT_FEATURE_DIM})"
    )

    # ------------------------------------------------------------------
    # TEST 3: JSON safety helper
    # ------------------------------------------------------------------
    print("\nTEST 3: json safety")
    payload = {
        "a": np.float32(1.25),
        "b": np.int64(7),
        "c": np.array([1.0, 2.0], dtype=np.float64),
        "d": np.bool_(True),
    }
    safe = make_json_safe(payload)
    if not isinstance(safe.get("a"), float):
        _fail("make_json_safe failed for numpy float")
    if not isinstance(safe.get("b"), int):
        _fail("make_json_safe failed for numpy int")
    if not isinstance(safe.get("c"), list):
        _fail("make_json_safe failed for ndarray")
    if not isinstance(safe.get("d"), bool):
        _fail("make_json_safe failed for numpy bool")
    _ok("numpy types converted")

    # ------------------------------------------------------------------
    # TEST 4: Sequence builder smoke (no leakage between partitions)
    # ------------------------------------------------------------------
    print("\nTEST 4: sequence builder smoke")
    rows = []
    start = date(2026, 1, 1)
    for i in range(6):
        rows.append(
            {
                "date": start + timedelta(days=i),
                "symbol": "NIFTY",
                "strike": 25000.0,
                "option_type": "CE",
                "expiry_date": date(2026, 1, 29),
                "close": 100.0 + i,
                "f1": float(i),
                "f2": float(i * 2),
                "gain": float(i) * 0.1,
                "stop": float(i) * -0.05,
                "direction": 1 if i % 2 else 0,
                "spike": 1 if i >= 3 else 0,
            }
        )
    df = pl.DataFrame(rows)
    x, y_dict, metadata = build_flat_sequences(
        df=df,
        seq_len=3,
        feature_cols=["f1", "f2"],
        return_metadata=True,
    )
    if x.shape != (4, 6):
        _fail(f"unexpected sequence shape: {x.shape}, expected (4, 6)")
    if "direction" not in y_dict or "spike" not in y_dict:
        _fail("missing required targets in sequence output")
    if len(metadata) != 4:
        _fail(f"metadata length mismatch: {len(metadata)} != 4")
    _ok("sequence output shape/targets/metadata OK")

    # ------------------------------------------------------------------
    # TEST 5: DataEngine feature contract
    # ------------------------------------------------------------------
    print("\nTEST 5: data engine feature contract")
    de = DataEngine()
    feature_cols = de.get_feature_columns()
    if not isinstance(feature_cols, list) or not feature_cols:
        _fail("DataEngine.get_feature_columns returned empty list")
    if len(feature_cols) != int(N_DE_FEATURES):
        _fail(
            "feature count mismatch: "
            f"len(DataEngine.features)={len(feature_cols)} vs N_DE_FEATURES={N_DE_FEATURES}"
        )
    _ok(f"feature columns = {len(feature_cols)}")

    # ------------------------------------------------------------------
    # TEST 6: Trainer initialization contract (no training run)
    # ------------------------------------------------------------------
    print("\nTEST 6: trainer init contract")
    try:
        trainer = XGBTrainer()
    except Exception as exc:
        _fail(f"XGBTrainer init failed: {type(exc).__name__}: {exc}")

    if int(trainer.seq_len) <= 0:
        _fail(f"invalid trainer.seq_len={trainer.seq_len}")
    if not isinstance(trainer.feature_columns, list) or not trainer.feature_columns:
        _fail("trainer.feature_columns empty")
    if len(trainer.feature_columns) != int(N_DE_FEATURES):
        _fail(
            f"trainer feature count mismatch: {len(trainer.feature_columns)} != {N_DE_FEATURES}"
        )

    if "train_split" not in XGB_TRAINING_CONFIG:
        _fail("XGB_TRAINING_CONFIG missing train_split")
    _ok(
        f"trainer init OK (seq_len={trainer.seq_len}, features={len(trainer.feature_columns)})"
    )

    print("\n" + "=" * 72)
    print("ALL VALIDATION TESTS PASSED")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
