from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

import pandas as pd

from operator_clean.feature_contract import (
    FEATURE_COLUMNS,
    build_feature_frame,
    monotone_constraints_tuple,
    resolve_interaction_constraints,
)
from operator_clean.feature_registry import (
    build_operator_clean_feature_registry,
    build_operator_clean_underlying_v1_feature_registry,
    build_operator_clean_hybrid_v1_feature_registry,
)
from operator_clean.underlying_feature_contract import (
    HYBRID_V1_FEATURE_COLUMNS,
    UNDERLYING_V1_FEATURE_COLUMNS,
    build_hybrid_v1_feature_frame,
    build_underlying_v1_feature_frame,
    resolve_hybrid_v1_interaction_constraints,
    resolve_underlying_v1_interaction_constraints,
    hybrid_v1_monotone_constraints_tuple,
    underlying_v1_monotone_constraints_tuple,
)


@dataclass(frozen=True)
class FeatureContractSpec:
    name: str
    feature_columns: list[str]
    build_frame: Callable[[Iterable[Mapping[str, Any]]], pd.DataFrame]
    monotone_constraints: Callable[[Iterable[str], str], tuple[int, ...]]
    interaction_constraints: Callable[[Iterable[str]], list[list[str]]]
    registry_builder: Callable[[], Mapping[str, Any]]


def normalize_feature_contract_name(name: str | None) -> str:
    txt = str(name or "").strip().lower().replace("-", "_")
    if txt in {"", "legacy", "operator_clean", "operator_clean_legacy", "89", "old_89"}:
        return "operator_clean_legacy"
    if txt in {"underlying_v1", "operator_clean_underlying_v1", "clean_underlying_v1"}:
        return "underlying_v1"
    if txt in {"hybrid_v1", "operator_clean_hybrid_v1", "hybrid"}:
        return "hybrid_v1"
    raise ValueError(f"unsupported feature contract: {name!r}")


def resolve_feature_contract(name: str | None) -> FeatureContractSpec:
    normalized = normalize_feature_contract_name(name)
    if normalized == "operator_clean_legacy":
        return FeatureContractSpec(
            name=normalized,
            feature_columns=list(FEATURE_COLUMNS),
            build_frame=build_feature_frame,
            monotone_constraints=monotone_constraints_tuple,
            interaction_constraints=resolve_interaction_constraints,
            registry_builder=build_operator_clean_feature_registry,
        )
    if normalized == "underlying_v1":
        return FeatureContractSpec(
            name=normalized,
            feature_columns=list(UNDERLYING_V1_FEATURE_COLUMNS),
            build_frame=build_underlying_v1_feature_frame,
            monotone_constraints=underlying_v1_monotone_constraints_tuple,
            interaction_constraints=resolve_underlying_v1_interaction_constraints,
            registry_builder=build_operator_clean_underlying_v1_feature_registry,
        )
    if normalized == "hybrid_v1":
        return FeatureContractSpec(
            name=normalized,
            feature_columns=list(HYBRID_V1_FEATURE_COLUMNS),
            build_frame=build_hybrid_v1_feature_frame,
            monotone_constraints=hybrid_v1_monotone_constraints_tuple,
            interaction_constraints=resolve_hybrid_v1_interaction_constraints,
            registry_builder=build_operator_clean_hybrid_v1_feature_registry,
        )
    raise AssertionError(f"unreachable feature contract: {normalized}")
