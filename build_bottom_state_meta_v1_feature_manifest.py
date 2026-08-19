#!/usr/bin/env python3
"""
Generate the bottom_state_meta_v1 XGBoost feature manifest.

Purpose:
- keep the bottom-state training contract machine-readable
- separate trainable columns from future/leakage columns
- publish evidence-aligned interaction constraints for XGBoost
- lock explicit "no blind monotonic DTE constraint" doctrine
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import duckdb

from build_bottom_state_meta_v1 import BOTTOM_STATE_META_V1_COLUMNS


ROOT = Path(__file__).resolve().parent
DEFAULT_PARQUET = ROOT / "artifacts" / "research" / "bottom_state_meta_v1_latest.parquet"
ARTIFACTS_DIR = ROOT / "artifacts" / "research"
LOGS_DIR = ROOT / "logs"

CATEGORICAL_DOMAINS: Dict[str, List[str]] = {
    "segment": ["INDEX", "STOCK"],
    "option_type": ["CE", "PE"],
    "expiry_bucket": ["0DTE", "1DTE", "2_3DTE", "4D_PLUS"],
    "premium_bucket": ["LT20", "20_TO_50", "50_TO_100", "100_PLUS"],
}

IDENTITY_COLUMNS: List[str] = [
    "ts",
    "trade_date",
    "symbol",
    "strike",
    "expiry_date",
    "source",
]

RAW_CATEGORICAL_FEATURES: List[str] = [
    "segment",
    "option_type",
    "expiry_bucket",
    "premium_bucket",
]

RAW_NUMERIC_FEATURES: List[str] = [
    "close",
    "vol",
    "oi",
    "days_to_expiry",
    "same_day_expiry_flag",
    "expiry_bucket_ord",
    "time_from_open_min",
    "time_to_close_min",
    "dte_x_time_to_close",
    "strike_distance_pct",
    "strike_distance_x_dte",
    "contract_ret_1m_pct",
    "contract_ret_3m_pct",
    "contract_ret_5m_pct",
    "underlying_ret_1m_pct",
    "underlying_ret_3m_pct",
    "underlying_ret_5m_pct",
    "range_pct",
    "vol_ratio_5",
    "oi_ratio_5",
    "oi_delta_1m",
    "close_vs_ema3_pct",
    "close_vs_ema8_pct",
    "flush_drawdown_10m_pct",
    "reclaim_from_low_5m_pct",
    "reclaim_from_low_10m_pct",
]

FUTURE_LEAKAGE_COLUMNS: List[str] = [
    "future_max_mult_5m",
    "future_max_mult_15m",
    "future_max_mult_30m",
    "future_max_mult_session",
    "future_min_return_15m_pct",
    "future_min_return_30m_pct",
    "future_min_return_session_pct",
    "hit_1p2x_15m",
    "hit_1p2x_session",
    "hit_1p3x_session",
    "hit_1p5x_session",
    "hit_2p0x_session",
]

RULE_DERIVED_COLUMNS: List[str] = [
    "flush_seed_v1",
    "reclaim_seed_v1",
    "continuation_seed_v1",
    "continuation_floor_mult_v1",
    "continuation_early_mae_floor_pct_v1",
    "bottom_state_label_v1",
    "bottom_state_label_id_v1",
]

PROHIBITED_MONOTONIC_FEATURES: List[str] = [
    "days_to_expiry",
    "same_day_expiry_flag",
    "expiry_bucket_ord",
    "time_to_close_min",
    "dte_x_time_to_close",
    "strike_distance_x_dte",
]

INTERACTION_GROUP_SPECS: Dict[str, List[str]] = {
    "contract_momentum_state": [
        "segment",
        "option_type",
        "close",
        "premium_bucket",
        "contract_ret_1m_pct",
        "contract_ret_3m_pct",
        "contract_ret_5m_pct",
        "close_vs_ema3_pct",
        "close_vs_ema8_pct",
        "range_pct",
        "flush_drawdown_10m_pct",
        "reclaim_from_low_5m_pct",
        "reclaim_from_low_10m_pct",
    ],
    "expiry_clock_regime": [
        "segment",
        "option_type",
        "days_to_expiry",
        "same_day_expiry_flag",
        "expiry_bucket",
        "expiry_bucket_ord",
        "time_from_open_min",
        "time_to_close_min",
        "dte_x_time_to_close",
        "strike_distance_pct",
        "strike_distance_x_dte",
    ],
    "underlying_reclaim_context": [
        "segment",
        "option_type",
        "days_to_expiry",
        "expiry_bucket",
        "strike_distance_pct",
        "underlying_ret_1m_pct",
        "underlying_ret_3m_pct",
        "underlying_ret_5m_pct",
        "flush_drawdown_10m_pct",
        "reclaim_from_low_5m_pct",
        "reclaim_from_low_10m_pct",
    ],
    "liquidity_participation": [
        "segment",
        "option_type",
        "close",
        "premium_bucket",
        "vol",
        "oi",
        "vol_ratio_5",
        "oi_ratio_5",
        "oi_delta_1m",
        "range_pct",
    ],
}

PRIMARY_PROFILE: Dict[str, Any] = {
    "name": "pooled_bottom_state_multiclass_v1",
    "target_column": "bottom_state_label_id_v1",
    "label_column": "bottom_state_label_v1",
    "objective": "multi:softprob",
    "num_class": 4,
    "recommended_eval_metrics": [
        "mlogloss",
        "merror",
        "macro_f1",
        "continuation_precision",
        "continuation_recall",
        "continuation_hit_rate_1p5x",
        "continuation_hit_rate_2p0x",
    ],
}

SPLIT_RECOMMENDATION: Dict[str, Any] = {
    "primary": "trade_date_time_ordered",
    "fold_style": "blocked_time_series",
    "minimum_holdout_days": 20,
    "compare_profiles": [
        "pooled_multiclass_with_interaction_constraints",
        "expiry_split_heads_0dte_1dte_vs_2_3dte_vs_4d_plus",
    ],
}


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _sanitize_token(value: str) -> str:
    txt = str(value).strip()
    return "".join(ch if ch.isalnum() else "_" for ch in txt)


def infer_schema_columns_from_parquet(parquet_path: Path) -> List[str]:
    con = duckdb.connect()
    try:
        escaped = str(parquet_path.resolve()).replace("'", "''")
        rows = con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{escaped}')"
        ).fetchall()
    finally:
        con.close()
    return [str(row[0]) for row in rows]


def expanded_categorical_feature_columns(
    categorical_domains: Mapping[str, Sequence[str]] | None = None,
) -> Dict[str, List[str]]:
    domains = categorical_domains or CATEGORICAL_DOMAINS
    out: Dict[str, List[str]] = {}
    for feature_name, categories in domains.items():
        out[str(feature_name)] = [
            f"{feature_name}__{_sanitize_token(category)}" for category in categories
        ]
    return out


def training_feature_columns(
    categorical_domains: Mapping[str, Sequence[str]] | None = None,
) -> List[str]:
    expanded = expanded_categorical_feature_columns(categorical_domains=categorical_domains)
    cols: List[str] = list(RAW_NUMERIC_FEATURES)
    for feature_name in RAW_CATEGORICAL_FEATURES:
        cols.extend(expanded.get(feature_name, []))
    return cols


def _expand_group_feature_names(
    raw_feature_names: Iterable[str],
    expanded_categories: Mapping[str, Sequence[str]],
) -> List[str]:
    out: List[str] = []
    for raw_name in raw_feature_names:
        if raw_name in expanded_categories:
            out.extend([str(col) for col in expanded_categories[raw_name]])
        else:
            out.append(str(raw_name))
    deduped: List[str] = []
    seen: set[str] = set()
    for col in out:
        if col in seen:
            continue
        seen.add(col)
        deduped.append(col)
    return deduped


def interaction_constraints_feature_names(
    categorical_domains: Mapping[str, Sequence[str]] | None = None,
) -> Dict[str, List[str]]:
    expanded = expanded_categorical_feature_columns(categorical_domains=categorical_domains)
    return {
        group_name: _expand_group_feature_names(raw_names, expanded)
        for group_name, raw_names in INTERACTION_GROUP_SPECS.items()
    }


def resolve_xgboost_interaction_constraint_indices(
    feature_columns: Sequence[str],
    group_map: Mapping[str, Sequence[str]] | None = None,
) -> Dict[str, List[int]]:
    feature_index = {str(name): idx for idx, name in enumerate(feature_columns)}
    groups = group_map or interaction_constraints_feature_names()
    out: Dict[str, List[int]] = {}
    for group_name, names in groups.items():
        missing = [name for name in names if name not in feature_index]
        if missing:
            raise ValueError(f"Interaction group {group_name} has unknown features: {missing}")
        out[str(group_name)] = [int(feature_index[name]) for name in names]
    return out


def validate_bottom_state_feature_manifest(
    manifest: Mapping[str, Any],
    *,
    schema_columns: Sequence[str],
) -> Dict[str, Any]:
    schema_set = {str(col) for col in schema_columns}
    required_raw = set(RAW_NUMERIC_FEATURES) | set(RAW_CATEGORICAL_FEATURES) | set(RULE_DERIVED_COLUMNS)
    missing_required = sorted(col for col in required_raw if col not in schema_set)

    training_cols = [str(col) for col in manifest.get("training_feature_columns") or []]
    excluded = {str(col) for col in manifest.get("excluded_columns") or []}
    training_set = set(training_cols)
    leakage_overlap = sorted(training_set.intersection(excluded))

    groups = manifest.get("interaction_constraints_feature_names") or {}
    bad_group_refs: Dict[str, List[str]] = {}
    for group_name, cols in groups.items():
        unknown = [str(col) for col in cols if str(col) not in training_set]
        if unknown:
            bad_group_refs[str(group_name)] = unknown

    return {
        "missing_required_schema_columns": missing_required,
        "training_vs_excluded_overlap": leakage_overlap,
        "bad_group_refs": bad_group_refs,
        "ok": not missing_required and not leakage_overlap and not bad_group_refs,
    }


def build_bottom_state_feature_manifest(
    *,
    schema_columns: Sequence[str],
    parquet_path: Path | None = None,
) -> Dict[str, Any]:
    schema_list = [str(col) for col in schema_columns]
    schema_set = set(schema_list)
    required_schema = set(BOTTOM_STATE_META_V1_COLUMNS)
    missing_schema = sorted(col for col in required_schema if col not in schema_set)
    if missing_schema:
        raise ValueError(f"bottom_state_meta_v1 schema missing required columns: {missing_schema}")

    expanded = expanded_categorical_feature_columns()
    training_cols = training_feature_columns()
    group_names = interaction_constraints_feature_names()
    group_indices = resolve_xgboost_interaction_constraint_indices(training_cols, group_names)
    excluded_columns = IDENTITY_COLUMNS + FUTURE_LEAKAGE_COLUMNS + RULE_DERIVED_COLUMNS

    manifest: Dict[str, Any] = {
        "schema_version": "bottom_state_meta_v1_feature_manifest_v1",
        "generated_at": _now_iso(),
        "parquet_source": str(parquet_path.resolve()) if parquet_path else None,
        "research_objective": {
            "primary_contract_target": "1.5x",
            "stretch_contract_target": "2.0x",
            "calibration_required_for_live_probability": True,
            "direct_broker_autotrade_ready": False,
        },
        "schema_columns": schema_list,
        "target_profiles": {
            "primary": PRIMARY_PROFILE,
            "candidate_followups": [
                {
                    "name": "continuation_binary_sidecar_v1",
                    "target_column": "continuation_seed_v1",
                    "objective": "binary:logistic",
                    "note": "Sidecar candidate only; primary profile remains multiclass bottom state.",
                }
            ],
        },
        "split_recommendation": SPLIT_RECOMMENDATION,
        "identity_columns": IDENTITY_COLUMNS,
        "raw_numeric_features": RAW_NUMERIC_FEATURES,
        "raw_categorical_features": RAW_CATEGORICAL_FEATURES,
        "categorical_domains": CATEGORICAL_DOMAINS,
        "expanded_categorical_feature_columns": expanded,
        "training_feature_columns": training_cols,
        "excluded_columns": excluded_columns,
        "excluded_reasons": {
            "identity_or_time_keys": IDENTITY_COLUMNS,
            "future_outcome_leakage": FUTURE_LEAKAGE_COLUMNS,
            "label_or_rule_outputs": RULE_DERIVED_COLUMNS,
        },
        "interaction_constraint_groups_raw": INTERACTION_GROUP_SPECS,
        "interaction_constraints_feature_names": group_names,
        "interaction_constraints_indices": group_indices,
        "monotonic_constraints": {},
        "prohibited_monotonic_features": PROHIBITED_MONOTONIC_FEATURES,
        "training_notes": [
            "Use one-hot encoded categorical columns exactly as listed in training_feature_columns.",
            "Do not train on symbol, exact strike, expiry_date, source, or future outcome columns.",
            "Do not apply blind monotonic constraints on days_to_expiry or expiry_bucket_ord.",
            "Compare pooled constrained multiclass against expiry-split heads before promotion.",
        ],
    }
    validation = validate_bottom_state_feature_manifest(manifest, schema_columns=schema_list)
    manifest["validation"] = validation
    return manifest


def _write_outputs(manifest: Mapping[str, Any]) -> Dict[str, str]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    tag = _now_tag()
    versioned_json = ARTIFACTS_DIR / f"bottom_state_meta_v1_feature_manifest_{tag}.json"
    latest_json = ARTIFACTS_DIR / "bottom_state_meta_v1_feature_manifest_latest.json"
    versioned_md = LOGS_DIR / f"bottom_state_meta_v1_feature_manifest_{tag}.md"
    latest_md = LOGS_DIR / "bottom_state_meta_v1_feature_manifest_latest.md"

    blob = json.dumps(manifest, indent=2, ensure_ascii=True)
    versioned_json.write_text(blob, encoding="utf-8")
    latest_json.write_text(blob, encoding="utf-8")

    lines: List[str] = []
    lines.append("# Bottom State Meta V1 Feature Manifest")
    lines.append("")
    lines.append(f"- Generated: `{manifest.get('generated_at')}`")
    lines.append(f"- Schema version: `{manifest.get('schema_version')}`")
    lines.append(f"- Parquet source: `{manifest.get('parquet_source')}`")
    lines.append(f"- Training features: `{len(manifest.get('training_feature_columns') or [])}`")
    lines.append(f"- Excluded columns: `{len(manifest.get('excluded_columns') or [])}`")
    lines.append("")
    lines.append("## Raw Numeric Features")
    for col in manifest.get("raw_numeric_features") or []:
        lines.append(f"- `{col}`")
    lines.append("")
    lines.append("## Raw Categorical Features")
    for col in manifest.get("raw_categorical_features") or []:
        lines.append(f"- `{col}` -> `{(manifest.get('categorical_domains') or {}).get(col)}`")
    lines.append("")
    lines.append("## Interaction Constraint Groups")
    for group_name, cols in (manifest.get("interaction_constraints_feature_names") or {}).items():
        lines.append(f"- `{group_name}`: `{cols}`")
    lines.append("")
    lines.append("## Validation")
    validation = manifest.get("validation") or {}
    lines.append(f"- `ok`: `{validation.get('ok')}`")
    lines.append(f"- `missing_required_schema_columns`: `{validation.get('missing_required_schema_columns')}`")
    lines.append(f"- `training_vs_excluded_overlap`: `{validation.get('training_vs_excluded_overlap')}`")
    lines.append(f"- `bad_group_refs`: `{validation.get('bad_group_refs')}`")
    md_text = "\n".join(lines)
    versioned_md.write_text(md_text, encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    return {
        "manifest_json_latest": str(latest_json.resolve()),
        "manifest_json_versioned": str(versioned_json.resolve()),
        "manifest_md_latest": str(latest_md.resolve()),
        "manifest_md_versioned": str(versioned_md.resolve()),
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build bottom_state_meta_v1 XGBoost feature manifest.")
    ap.add_argument(
        "--parquet-path",
        default=str(DEFAULT_PARQUET),
        help="Optional parquet source for schema introspection",
    )
    ap.add_argument(
        "--allow-missing-parquet",
        action="store_true",
        help="Fallback to builder schema if parquet is unavailable",
    )
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    parquet_path = Path(str(args.parquet_path)).expanduser().resolve()
    if parquet_path.exists():
        schema_columns = infer_schema_columns_from_parquet(parquet_path)
        manifest = build_bottom_state_feature_manifest(schema_columns=schema_columns, parquet_path=parquet_path)
    elif bool(args.allow_missing_parquet):
        manifest = build_bottom_state_feature_manifest(
            schema_columns=list(BOTTOM_STATE_META_V1_COLUMNS),
            parquet_path=None,
        )
    else:
        raise FileNotFoundError(f"Parquet source not found: {parquet_path}")
    outputs = _write_outputs(manifest)
    print(json.dumps(outputs, ensure_ascii=True))


if __name__ == "__main__":
    main()
