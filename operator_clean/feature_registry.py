from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from operator_clean.feature_contract import FEATURE_COLUMNS, INTERACTION_GROUPS_BY_NAME
from operator_clean.underlying_feature_contract import (
    HYBRID_V1_FEATURE_COLUMNS,
    HYBRID_V1_INTERACTION_GROUPS_BY_NAME,
    UNDERLYING_OHLCV_FEATURE_COLUMNS,
    UNDERLYING_V1_FEATURE_COLUMNS,
    UNDERLYING_V1_INTERACTION_GROUPS_BY_NAME,
)


VALID_LOOKAHEAD_RISK = {"none", "low", "medium", "high"}
VALID_MISSING_POLICIES = {
    "zero_fill",
    "neutral_fill",
    "median_fill",
    "drop_row",
    "gate_only",
    "sample_weight_only",
    "not_applicable",
}
VALID_TRAIN_LIVE_PARITY = {
    "required",
    "confirmed_only",
    "developing_low_trust",
    "gate_only",
    "offline_only",
}

# Hard blockers for feature columns. These may exist in outcome/label tables, but never in
# a trainable feature contract.
FORBIDDEN_FEATURE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(^|_)future(_|$)|future_(high|low|max|min|mult|return|atm)", re.I), "future outcome leakage"),
    (re.compile(r"(^|_)label(_|$)|(^|_)y_(ce|pe|up|down|hit|side)", re.I), "label/target leakage"),
    (re.compile(r"first[_-]?touch|touch[_-]?ts|hit[_-]?(1p|2p|target|time)", re.I), "post-entry first-touch leakage"),
    (re.compile(r"max[_-]?mult|min[_-]?return|mfe|mae[_-]?before", re.I), "post-entry path outcome leakage"),
    (re.compile(r"selected[_-]?after|future[_-]?atm|post[_-]?move[_-]?strike", re.I), "post-move contract-selection leakage"),
    (re.compile(r"post[_-]?close[_-]?oi|same[_-]?day[_-]?eod[_-]?oi|unsafe[_-]?oi", re.I), "timestamp-unsafe OI leakage"),
    (re.compile(r"panel[_-]?derived|ui[_-]?derived|screen[_-]?only", re.I), "non-causal UI/panel leakage"),
)


@dataclass(frozen=True)
class FeatureSpec:
    feature_name: str
    feature_group: str
    source: str
    live_available_at_decision_time: bool
    lookahead_risk: str
    missing_policy: str
    monotonic_direction: int
    interaction_group: str
    sample_weight_role: str
    expected_live_latency_sec: float
    train_live_parity_check: str
    trainable: bool = True
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FeatureRegistryIssue:
    feature_name: str
    severity: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class FeatureRegistryValidation:
    ok: bool
    issues: tuple[FeatureRegistryIssue, ...]
    warnings: tuple[FeatureRegistryIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "issues": [issue.to_dict() for issue in self.issues],
            "warnings": [warning.to_dict() for warning in self.warnings],
        }


def _normalize_feature_name(value: Any) -> str:
    return str(value or "").strip()


def detect_forbidden_feature_name(feature_name: str) -> str | None:
    name = _normalize_feature_name(feature_name)
    if not name:
        return "empty feature name"
    for pattern, reason in FORBIDDEN_FEATURE_PATTERNS:
        if pattern.search(name):
            return reason
    return None


def _interaction_group_lookup() -> dict[str, str]:
    out: dict[str, str] = {}
    for idx, group in enumerate(INTERACTION_GROUPS_BY_NAME, start=1):
        group_name = f"operator_clean_interaction_{idx}"
        for feature_name in group:
            out[str(feature_name)] = group_name
    return out


def _hybrid_v1_interaction_group_lookup() -> dict[str, str]:
    out: dict[str, str] = {}
    for idx, group in enumerate(HYBRID_V1_INTERACTION_GROUPS_BY_NAME, start=1):
        group_name = f"operator_clean_hybrid_v1_interaction_{idx}"
        for feature_name in group:
            out[str(feature_name)] = group_name
    return out


def _underlying_v1_interaction_group_lookup() -> dict[str, str]:
    out: dict[str, str] = {}
    for idx, group in enumerate(UNDERLYING_V1_INTERACTION_GROUPS_BY_NAME, start=1):
        group_name = f"operator_clean_underlying_v1_interaction_{idx}"
        for feature_name in group:
            out[str(feature_name)] = group_name
    return out


def _infer_feature_group(name: str) -> str:
    if name in UNDERLYING_OHLCV_FEATURE_COLUMNS:
        return "underlying_ohlcv_state"
    if name.startswith("session_"):
        return "session_clock"
    if name in {
        "demand_zone_score",
        "supply_zone_score",
        "buying_power_score",
        "selling_power_score",
        "support_anchor_distance_norm",
        "support_anchor_below_score",
        "vacuum_above_support_score",
        "support_to_next_wall_range_norm",
        "support_reclaim_advantage_score",
        "support_break_risk_norm",
        "ce_demand_bounce_score",
        "breakdown_acceptance_score",
        "lower_liquidity_magnet_score",
        "downside_toxic_flow_score",
        "panic_velocity_score",
        "put_bid_expansion_score",
        "failed_bounce_context_score",
        "pe_breakdown_pressure_score",
        "vacuum_zone_edge_score",
        "zone_no_power_risk_norm",
        "one_side_thin_risk_norm",
        "stale_quote_risk_norm",
        "zone_in_accept_band_flag",
        "zone_location_norm",
    }:
        return "market_zone_pressure"
    if name.startswith(("same_time_rvol_", "volume_clock_", "effort_", "result_", "dir_er_", "trap_", "power_")) or name in {
        "mtf_confirmed_share",
        "mtf_developing_share",
        "net_power_mtf_signed",
        "net_over_trap_mtf_signed",
        "power_alignment_mtf_norm",
        "power_conflict_flag",
        "high_power_high_trap_flag",
    }:
        return "mtf_rvol_mechanics"
    if name.startswith(("ce_", "pe_")) or "contract_quality" in name or name in {
        "execution_friction_norm",
        "pin_risk_norm",
    }:
        return "option_contract_quality"
    if name.startswith(("htf_", "ltf_", "regime_", "sponsor_", "anchor_", "trigger_")):
        return "mtf_structure_effort"
    if name.startswith("setup_"):
        return "auction_setup_state"
    if name in {
        "liquidity_gap_signed",
        "flow_persistence_norm",
        "vacuum_norm",
        "flow_toxicity_norm",
        "money_flow_stack_signed",
        "effort_velocity_sync_norm",
        "absorption_support_norm",
        "vacuum_fragility_risk_norm",
        "impact_flow_signed",
        "impact_depth_stress_norm",
        "replenishment_norm",
        "fragility_norm",
        "inventory_pressure_signed",
        "cross_asset_agreement_norm",
        "effort_result_liquidity_agreement_norm",
    }:
        return "liquidity_effort_result"
    return "legacy_indicator_baseline"


def _missing_policy_for(name: str) -> str:
    if name.startswith("session_") or name.startswith("setup_"):
        return "zero_fill"
    return "neutral_fill"


def _latency_for_group(feature_group: str) -> float:
    if feature_group == "session_clock":
        return 0.05
    if feature_group == "underlying_ohlcv_state":
        return 0.5
    if feature_group == "market_zone_pressure":
        return 0.8
    if feature_group == "option_contract_quality":
        return 1.5
    if feature_group == "liquidity_effort_result":
        return 1.0
    return 0.5


def build_operator_clean_feature_registry() -> dict[str, FeatureSpec]:
    interaction_lookup = _interaction_group_lookup()
    registry: dict[str, FeatureSpec] = {}
    for feature_name in FEATURE_COLUMNS:
        name = str(feature_name)
        group = _infer_feature_group(name)
        registry[name] = FeatureSpec(
            feature_name=name,
            feature_group=group,
            source="operator_clean.feature_contract",
            live_available_at_decision_time=True,
            lookahead_risk="none",
            missing_policy=_missing_policy_for(name),
            # CE/PE monotonicity is side-specific and remains in feature_contract.
            monotonic_direction=0,
            interaction_group=interaction_lookup.get(name, "operator_clean_misc"),
            sample_weight_role="none",
            expected_live_latency_sec=_latency_for_group(group),
            train_live_parity_check="required",
            trainable=True,
            notes="operator-clean current trainable feature; side-specific constraints live in feature_contract",
        )
    return registry


def build_operator_clean_underlying_v1_feature_registry() -> dict[str, FeatureSpec]:
    interaction_lookup = _underlying_v1_interaction_group_lookup()
    registry: dict[str, FeatureSpec] = {}
    for feature_name in UNDERLYING_V1_FEATURE_COLUMNS:
        name = str(feature_name)
        group = _infer_feature_group(name)
        source = (
            "native_underlying_ohlcv"
            if name in UNDERLYING_OHLCV_FEATURE_COLUMNS
            else "operator_clean.underlying_feature_contract"
        )
        registry[name] = FeatureSpec(
            feature_name=name,
            feature_group=group,
            source=source,
            live_available_at_decision_time=True,
            lookahead_risk="none",
            missing_policy=_missing_policy_for(name),
            monotonic_direction=0,
            interaction_group=interaction_lookup.get(name, "operator_clean_underlying_v1_misc"),
            sample_weight_role="none",
            expected_live_latency_sec=_latency_for_group(group),
            train_live_parity_check="required",
            trainable=True,
            notes="operator-clean underlying_v1 trainable feature; CE/PE score-gap fields removed from side engine",
        )
    return registry


def build_operator_clean_hybrid_v1_feature_registry() -> dict[str, FeatureSpec]:
    interaction_lookup = _hybrid_v1_interaction_group_lookup()
    registry: dict[str, FeatureSpec] = {}
    for feature_name in HYBRID_V1_FEATURE_COLUMNS:
        name = str(feature_name)
        group = _infer_feature_group(name)
        source = (
            "native_underlying_ohlcv"
            if name in UNDERLYING_OHLCV_FEATURE_COLUMNS
            else "operator_clean.feature_contract"
        )
        registry[name] = FeatureSpec(
            feature_name=name,
            feature_group=group,
            source=source,
            live_available_at_decision_time=True,
            lookahead_risk="none",
            missing_policy=_missing_policy_for(name),
            monotonic_direction=0,
            interaction_group=interaction_lookup.get(name, "operator_clean_hybrid_v1_misc"),
            sample_weight_role="none",
            expected_live_latency_sec=_latency_for_group(group),
            train_live_parity_check="required",
            trainable=True,
            notes="operator-clean hybrid_v1 trainable feature; full legacy + OHLCV augmentation",
        )
    return registry


def validate_feature_specs(specs: Mapping[str, FeatureSpec] | Sequence[FeatureSpec]) -> FeatureRegistryValidation:
    if isinstance(specs, Mapping):
        values = list(specs.values())
    else:
        values = list(specs)

    issues: list[FeatureRegistryIssue] = []
    warnings: list[FeatureRegistryIssue] = []
    seen: set[str] = set()
    for spec in values:
        name = _normalize_feature_name(spec.feature_name)
        if not name:
            issues.append(FeatureRegistryIssue(name, "error", "empty feature name"))
            continue
        if name in seen:
            issues.append(FeatureRegistryIssue(name, "error", "duplicate feature spec"))
        seen.add(name)

        forbidden = detect_forbidden_feature_name(name)
        if forbidden:
            issues.append(FeatureRegistryIssue(name, "error", forbidden))

        if not _normalize_feature_name(spec.feature_group):
            issues.append(FeatureRegistryIssue(name, "error", "missing feature_group"))
        if not _normalize_feature_name(spec.source):
            issues.append(FeatureRegistryIssue(name, "error", "missing source"))
        if spec.lookahead_risk not in VALID_LOOKAHEAD_RISK:
            issues.append(FeatureRegistryIssue(name, "error", f"invalid lookahead_risk={spec.lookahead_risk!r}"))
        if spec.missing_policy not in VALID_MISSING_POLICIES:
            issues.append(FeatureRegistryIssue(name, "error", f"invalid missing_policy={spec.missing_policy!r}"))
        if int(spec.monotonic_direction) not in {-1, 0, 1}:
            issues.append(FeatureRegistryIssue(name, "error", "monotonic_direction must be -1, 0, or 1"))
        if not _normalize_feature_name(spec.interaction_group):
            issues.append(FeatureRegistryIssue(name, "error", "missing interaction_group"))
        if float(spec.expected_live_latency_sec) < 0:
            issues.append(FeatureRegistryIssue(name, "error", "negative expected_live_latency_sec"))
        if spec.train_live_parity_check not in VALID_TRAIN_LIVE_PARITY:
            issues.append(
                FeatureRegistryIssue(name, "error", f"invalid train_live_parity_check={spec.train_live_parity_check!r}")
            )
        if spec.trainable and not spec.live_available_at_decision_time:
            issues.append(FeatureRegistryIssue(name, "error", "trainable feature is not live-available at decision time"))
        if spec.trainable and spec.lookahead_risk == "high":
            issues.append(FeatureRegistryIssue(name, "error", "trainable feature has high lookahead risk"))
        if spec.trainable and spec.train_live_parity_check == "offline_only":
            issues.append(FeatureRegistryIssue(name, "error", "offline-only feature marked trainable"))
        if spec.lookahead_risk == "medium":
            warnings.append(FeatureRegistryIssue(name, "warning", "medium lookahead risk requires explicit review"))

    return FeatureRegistryValidation(ok=not issues, issues=tuple(issues), warnings=tuple(warnings))


def validate_feature_columns(
    feature_columns: Iterable[str],
    registry: Mapping[str, FeatureSpec] | None = None,
    *,
    allow_unregistered: bool = False,
) -> FeatureRegistryValidation:
    registry_map = registry or build_operator_clean_feature_registry()
    issues: list[FeatureRegistryIssue] = []
    warnings: list[FeatureRegistryIssue] = []
    seen: set[str] = set()
    for raw_name in feature_columns:
        name = _normalize_feature_name(raw_name)
        if name in seen:
            issues.append(FeatureRegistryIssue(name, "error", "duplicate feature column"))
        seen.add(name)
        forbidden = detect_forbidden_feature_name(name)
        if forbidden:
            issues.append(FeatureRegistryIssue(name, "error", forbidden))
        spec = registry_map.get(name)
        if spec is None:
            if allow_unregistered:
                warnings.append(FeatureRegistryIssue(name, "warning", "feature not registered"))
            else:
                issues.append(FeatureRegistryIssue(name, "error", "feature not registered"))
            continue
        spec_validation = validate_feature_specs([spec])
        issues.extend(spec_validation.issues)
        warnings.extend(spec_validation.warnings)
    return FeatureRegistryValidation(ok=not issues, issues=tuple(issues), warnings=tuple(warnings))


def ensure_feature_columns_safe(
    feature_columns: Iterable[str],
    registry: Mapping[str, FeatureSpec] | None = None,
    *,
    allow_unregistered: bool = False,
) -> None:
    validation = validate_feature_columns(
        feature_columns,
        registry=registry,
        allow_unregistered=allow_unregistered,
    )
    if validation.ok:
        return
    detail = "; ".join(f"{issue.feature_name}: {issue.reason}" for issue in validation.issues)
    raise ValueError(f"feature registry validation failed: {detail}")


def feature_registry_manifest(
    registry: Mapping[str, FeatureSpec] | None = None,
    *,
    schema_version: str = "mechanics_feature_registry_v1",
) -> dict[str, Any]:
    registry_map = registry or build_operator_clean_feature_registry()
    validation = validate_feature_specs(registry_map)
    return {
        "schema_version": schema_version,
        "feature_count": len(registry_map),
        "trainable_feature_columns": list(registry_map.keys()),
        "forbidden_feature_patterns": [
            {"pattern": pattern.pattern, "reason": reason} for pattern, reason in FORBIDDEN_FEATURE_PATTERNS
        ],
        "features": [spec.to_dict() for spec in registry_map.values()],
        "validation": validation.to_dict(),
    }


def write_feature_registry_manifest(path: str | Path, registry: Mapping[str, FeatureSpec] | None = None) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = feature_registry_manifest(registry)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return out
