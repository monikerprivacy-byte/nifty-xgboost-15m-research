from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import sys

import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_engine import DataEngine
from sequence_builder import build_flat_sequences
from settings import (
    CUSTOM_SYMBOL_UNIVERSE,
    FLAT_FEATURE_DIM,
    LIQUID_STOCK_SYMBOLS,
    N_DE_FEATURES,
    SEQ_LEN,
    SEQUENCE_FEATURE_DIM,
)
from symbol_universe import _normalize_symbols, resolve_symbol_universe


def _sample_df() -> pl.DataFrame:
    rows = []
    base = date(2026, 1, 1)
    for i in range(5):
        rows.append(
            {
                "date": base + timedelta(days=i),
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
    return pl.DataFrame(rows)


def test_settings_dimension_invariants() -> None:
    assert N_DE_FEATURES > 0
    assert SEQUENCE_FEATURE_DIM == N_DE_FEATURES
    assert FLAT_FEATURE_DIM == N_DE_FEATURES * SEQ_LEN


def test_symbol_normalization_deduplicates_and_uppercases() -> None:
    out = _normalize_symbols([" nifty ", "NIFTY", "", "banknifty", None, "BANKNIFTY"])
    assert out == ["NIFTY", "BANKNIFTY"]


def test_resolve_symbol_universe_prefers_explicit_list() -> None:
    explicit = ["nifty", "banknifty", "NIFTY"]
    out = resolve_symbol_universe(configured_symbols=explicit, use_db=False)
    assert out == ["NIFTY", "BANKNIFTY"]
    assert len(CUSTOM_SYMBOL_UNIVERSE) > 0
    assert set(LIQUID_STOCK_SYMBOLS).issubset(set(CUSTOM_SYMBOL_UNIVERSE))


def test_build_flat_sequences_smoke() -> None:
    df = _sample_df()
    x, y_dict, metadata = build_flat_sequences(
        df=df,
        seq_len=3,
        feature_cols=["f1", "f2"],
        return_metadata=True,
    )
    assert x.shape == (3, 6)
    assert set(["close", "gain", "stop", "direction", "spike"]).issubset(y_dict.keys())
    assert len(metadata) == 3


def test_oi_change_momentum_handles_sparse_oi_change() -> None:
    de = DataEngine()
    rows = []
    start = date(2026, 1, 1)
    for i in range(12):
        rows.append(
            {
                "date": start + timedelta(days=i),
                "symbol": "ONGC",
                "strike": 230.0,
                "option_type": "CE",
                "expiry_date": date(2026, 2, 24),
                "vol": float(100 + (i * 5)),
                "oi": float(1000 + (i * 20)),
                "oi_change": None if i % 3 else float(i * 10),
            }
        )
    df = pl.DataFrame(rows)
    out = de._compute_volume_oi_mtf(
        df=df,
        partition_cols=["symbol", "strike", "option_type", "expiry_date"],
    )
    assert "oi_change_momentum" in out.columns
    assert bool(out.select(pl.col("oi_change_momentum").is_finite().all()).item()) is True


def test_requirements_has_no_cli_commands() -> None:
    req = Path(__file__).resolve().parents[1] / "requirements.txt"
    lines = [ln.strip() for ln in req.read_text(encoding="utf-8").splitlines()]
    forbidden = [ln for ln in lines if ln.startswith("python -m")]
    assert not forbidden, f"requirements.txt contains CLI command lines: {forbidden}"
