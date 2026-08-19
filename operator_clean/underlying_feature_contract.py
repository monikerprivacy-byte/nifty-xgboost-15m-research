from __future__ import annotations

from typing import Any, Iterable, Mapping

import pandas as pd

from operator_clean.feature_contract import (
    FEATURE_COLUMNS,
    INTERACTION_GROUPS_BY_NAME,
    _clamp,
    _safe_float,
    monotone_constraints_tuple,
    operator_row_to_feature_dict,
)


REMOVED_CE_PE_FEATURE_COLUMNS: tuple[str, ...] = (
    "htf_ce_core",
    "htf_pe_core",
    "htf_gap_signed",
    "ltf_ce_core",
    "ltf_pe_core",
    "ltf_gap_signed",
    "liquidity_gap_signed",
    "contract_quality_gap_signed",
    "ce_contract_quality_norm",
    "pe_contract_quality_norm",
    "ce_trade_score_raw_norm",
    "pe_trade_score_raw_norm",
)


UNDERLYING_OHLCV_FEATURE_COLUMNS: tuple[str, ...] = (
    "return_1b",
    "return_2b",
    "return_4b",
    "atr_ratio_5b",
    "atr_ratio_10b",
    "vwap_distance_pct",
    "rsi_14",
    "bb_pct_b",
    "volume_surge_flag",
)


UNDERLYING_V1_FEATURE_COLUMNS: list[str] = [
    *(col for col in FEATURE_COLUMNS if col not in set(REMOVED_CE_PE_FEATURE_COLUMNS)),
    *UNDERLYING_OHLCV_FEATURE_COLUMNS,
]


UNDERLYING_V1_INTERACTION_GROUPS_BY_NAME: list[list[str]] = [
    [col for col in group if col in set(UNDERLYING_V1_FEATURE_COLUMNS)]
    for group in INTERACTION_GROUPS_BY_NAME
]
UNDERLYING_V1_INTERACTION_GROUPS_BY_NAME = [
    group for group in UNDERLYING_V1_INTERACTION_GROUPS_BY_NAME if len(group) >= 2
] + [list(UNDERLYING_OHLCV_FEATURE_COLUMNS)]


def _signed_pct_feature(row: Mapping[str, Any], key: str, *, cap_pct: float) -> float:
    value = _safe_float(row.get(key, 0.0), 0.0)
    return _clamp(value / max(float(cap_pct), 0.01), -1.0, 1.0)


def _atr_ratio_feature(row: Mapping[str, Any], key: str) -> float:
    value = _safe_float(row.get(key, 1.0), 1.0)
    return _clamp(value / 3.0, 0.0, 1.0)


def _rsi_feature(row: Mapping[str, Any]) -> float:
    value = _safe_float(row.get("rsi_14", 50.0), 50.0)
    if 0.0 <= value <= 1.0:
        return _clamp(value, 0.0, 1.0)
    return _clamp(value / 100.0, 0.0, 1.0)


def _volume_surge_feature(row: Mapping[str, Any]) -> float:
    explicit = row.get("volume_surge_flag")
    if explicit is not None:
        return 1.0 if bool(_safe_float(explicit, 0.0)) else 0.0
    volume = _safe_float(row.get("volume", row.get("underlying_volume", 0.0)), 0.0)
    median = _safe_float(row.get("trailing_volume_median", row.get("volume_median_20b", 0.0)), 0.0)
    if median <= 0.0:
        return 0.0
    return 1.0 if volume > (2.0 * median) else 0.0


def underlying_ohlcv_feature_dict(row: Mapping[str, Any]) -> dict[str, float]:
    return {
        "return_1b": _signed_pct_feature(row, "return_1b", cap_pct=1.0),
        "return_2b": _signed_pct_feature(row, "return_2b", cap_pct=1.5),
        "return_4b": _signed_pct_feature(row, "return_4b", cap_pct=2.5),
        "atr_ratio_5b": _atr_ratio_feature(row, "atr_ratio_5b"),
        "atr_ratio_10b": _atr_ratio_feature(row, "atr_ratio_10b"),
        "vwap_distance_pct": _signed_pct_feature(row, "vwap_distance_pct", cap_pct=2.0),
        "rsi_14": _rsi_feature(row),
        "bb_pct_b": _clamp(_safe_float(row.get("bb_pct_b", 0.5), 0.5), 0.0, 1.0),
        "volume_surge_flag": _volume_surge_feature(row),
    }


def operator_row_to_underlying_v1_feature_dict(row: Mapping[str, Any]) -> dict[str, float]:
    base = operator_row_to_feature_dict(row)
    cleaned = {col: float(base[col]) for col in FEATURE_COLUMNS if col not in set(REMOVED_CE_PE_FEATURE_COLUMNS)}
    cleaned.update(underlying_ohlcv_feature_dict(row))
    return {col: float(cleaned.get(col, 0.0)) for col in UNDERLYING_V1_FEATURE_COLUMNS}


def build_underlying_v1_feature_frame(rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    records = [operator_row_to_underlying_v1_feature_dict(row) for row in rows]
    if not records:
        return pd.DataFrame(columns=UNDERLYING_V1_FEATURE_COLUMNS)
    frame = pd.DataFrame.from_records(records)
    for col in UNDERLYING_V1_FEATURE_COLUMNS:
        if col not in frame.columns:
            frame[col] = 0.0
    return frame[UNDERLYING_V1_FEATURE_COLUMNS].astype(float)


def underlying_v1_monotone_constraints_tuple(feature_columns: Iterable[str], side: str) -> tuple[int, ...]:
    return monotone_constraints_tuple(feature_columns, side)


# ---------------------------------------------------------------------------
# Hybrid v1: 113 legacy + 9 OHLCV = 122 features
# ---------------------------------------------------------------------------

HYBRID_V1_FEATURE_COLUMNS: list[str] = [
    *FEATURE_COLUMNS,
    *UNDERLYING_OHLCV_FEATURE_COLUMNS,
]

HYBRID_V1_INTERACTION_GROUPS_BY_NAME: list[list[str]] = [
    [*group, *UNDERLYING_OHLCV_FEATURE_COLUMNS]
    if any("session" in col for col in group)
    else group
    for group in INTERACTION_GROUPS_BY_NAME
]


def operator_row_to_hybrid_v1_feature_dict(row: Mapping[str, Any]) -> dict[str, float]:
    base = operator_row_to_feature_dict(row)
    base.update(underlying_ohlcv_feature_dict(row))
    return {col: float(base.get(col, 0.0)) for col in HYBRID_V1_FEATURE_COLUMNS}


def build_hybrid_v1_feature_frame(rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    records = [operator_row_to_hybrid_v1_feature_dict(row) for row in rows]
    if not records:
        return pd.DataFrame(columns=HYBRID_V1_FEATURE_COLUMNS)
    frame = pd.DataFrame.from_records(records)
    for col in HYBRID_V1_FEATURE_COLUMNS:
        if col not in frame.columns:
            frame[col] = 0.0
    return frame[HYBRID_V1_FEATURE_COLUMNS].astype(float)


def hybrid_v1_monotone_constraints_tuple(feature_columns: Iterable[str], side: str) -> tuple[int, ...]:
    return monotone_constraints_tuple(feature_columns, side)


def resolve_hybrid_v1_interaction_constraints(feature_columns: Iterable[str]) -> list[list[str]]:
    names = [str(col) for col in feature_columns]
    present = set(names)
    out: list[list[str]] = []
    for group in HYBRID_V1_INTERACTION_GROUPS_BY_NAME:
        cols = [name for name in group if name in present]
        if len(cols) >= 2:
            out.append(cols)
    return out


def resolve_underlying_v1_interaction_constraints(feature_columns: Iterable[str]) -> list[list[str]]:
    names = [str(col) for col in feature_columns]
    present = set(names)
    out: list[list[str]] = []
    for group in UNDERLYING_V1_INTERACTION_GROUPS_BY_NAME:
        cols = [name for name in group if name in present]
        if len(cols) >= 2:
            out.append(cols)
    return out
