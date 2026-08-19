#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.target_ladder import (
    TARGET_LADDER,
    ensure_ladder_outcome_columns,
    target_label_col,
    target_mae_col,
    target_minutes_col,
)


DEFAULT_REPLAY_PATH = Path("artifacts/research/compact_replay/operator_clean_events_latest.parquet")
DEFAULT_OUTPUT_PREFIX = Path("logs/operator_clean_vacuum_layer")


def _safe_num(frame: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in frame.columns:
        return pd.Series(np.full(len(frame), float(default)), index=frame.index, dtype=float)
    return pd.to_numeric(frame[col], errors="coerce").fillna(float(default)).astype(float)


def _clip01(values: np.ndarray | pd.Series | float) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), 0.0, 1.0)


def _baseline_side(frame: pd.DataFrame) -> np.ndarray:
    if "baseline_selected_side" in frame.columns:
        side = frame["baseline_selected_side"].astype(str).str.upper().to_numpy(dtype=object)
    else:
        side = np.full(len(frame), "", dtype=object)
    ce_score = _safe_num(frame, "ce_trade_score_final", 50.0).to_numpy(dtype=float)
    pe_score = _safe_num(frame, "pe_trade_score_final", 50.0).to_numpy(dtype=float)
    fallback = np.where(ce_score >= pe_score, "CE", "PE")
    return np.where(np.isin(side, ["CE", "PE"]), side, fallback)


def add_vacuum_layer_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Add side-aware vacuum diagnostics without changing trainable features.

    Current `vacuum_norm` is directional around 0.50: values above 0.50 are CE/up
    vacuum, below 0.50 are PE/down vacuum. The analyzer separates direction,
    magnitude, and trap/fragility so vacuum is not treated as a generic bullish
    feature.
    """
    out = ensure_ladder_outcome_columns(frame).copy()
    side = _baseline_side(out)
    sign = np.where(side == "CE", 1.0, -1.0)
    out["vacuum_layer_side"] = side
    out["vacuum_layer_side_sign"] = sign

    vacuum_norm = _safe_num(out, "vacuum_norm", 0.5).to_numpy(dtype=float)
    signed_vacuum = np.clip((vacuum_norm - 0.5) * 2.0, -1.0, 1.0)
    side_aligned_vacuum = np.clip(sign * signed_vacuum, -1.0, 1.0)
    vacuum_magnitude = np.abs(signed_vacuum)

    flow_persistence = _safe_num(out, "flow_persistence_norm", 0.5).to_numpy(dtype=float)
    effort_velocity = _safe_num(out, "effort_velocity_sync_norm", 0.5).to_numpy(dtype=float)
    impact_depth = _safe_num(out, "impact_depth_stress_norm", 0.5).to_numpy(dtype=float)
    fragility = _safe_num(out, "fragility_norm", 0.5).to_numpy(dtype=float)
    legacy_vacuum_fragility = _safe_num(out, "vacuum_fragility_risk_norm", 0.5).to_numpy(dtype=float)
    execution_friction = _safe_num(out, "execution_friction_norm", 0.5).to_numpy(dtype=float)
    net_power = sign * _safe_num(out, "net_power_mtf_signed", 0.0).to_numpy(dtype=float)
    net_over_trap = sign * _safe_num(out, "net_over_trap_mtf_signed", 0.0).to_numpy(dtype=float)

    trap_cols = [
        _safe_num(out, "trap_15m_norm", 0.0).to_numpy(dtype=float),
        _safe_num(out, "trap_1h_norm", 0.0).to_numpy(dtype=float),
        _safe_num(out, "trap_4h_norm", 0.0).to_numpy(dtype=float),
    ]
    trap_max = np.nanmax(np.vstack(trap_cols), axis=0)

    # Clean vacuum means thin resistance in the selected direction plus
    # follow-through and low execution/trap friction. It is not raw speed alone.
    clean_score = _clip01(
        0.30 * _clip01(side_aligned_vacuum)
        + 0.20 * flow_persistence
        + 0.20 * effort_velocity
        + 0.15 * _clip01(net_power + 0.5)
        + 0.15 * _clip01(net_over_trap + 0.5)
        - 0.20 * impact_depth
        - 0.15 * execution_friction
        - 0.20 * trap_max
    )
    # Fragile/trap vacuum means fast movement with weak replenishment, stress,
    # friction, or trap pressure. Magnitude is side-neutral by design.
    trap_score = _clip01(
        0.35 * vacuum_magnitude
        + 0.20 * impact_depth
        + 0.15 * fragility
        + 0.15 * legacy_vacuum_fragility
        + 0.15 * trap_max
        + 0.10 * execution_friction
        - 0.15 * flow_persistence
    )
    edge_score = clean_score - trap_score

    out["vacuum_signed_score"] = signed_vacuum
    out["vacuum_magnitude_score"] = vacuum_magnitude
    out["side_aligned_vacuum_score"] = side_aligned_vacuum
    out["vacuum_clean_score"] = clean_score
    out["vacuum_trap_score"] = trap_score
    out["vacuum_edge_score"] = edge_score
    out["vacuum_trap_max_score"] = trap_max
    return out


def _chosen_label(frame: pd.DataFrame, side: np.ndarray, tag: str) -> np.ndarray:
    ce = _safe_num(frame, target_label_col("ce", tag), 0.0).to_numpy(dtype=float)
    pe = _safe_num(frame, target_label_col("pe", tag), 0.0).to_numpy(dtype=float)
    return np.where(side == "CE", ce, pe)


def _chosen_numeric(frame: pd.DataFrame, side: np.ndarray, ce_col: str, pe_col: str) -> np.ndarray:
    ce = _safe_num(frame, ce_col, np.nan).to_numpy(dtype=float)
    pe = _safe_num(frame, pe_col, np.nan).to_numpy(dtype=float)
    return np.where(side == "CE", ce, pe)


def _nanmedian_or_none(values: np.ndarray) -> float | None:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or np.isnan(arr).all():
        return None
    return float(np.nanmedian(arr))


def slice_metrics(frame: pd.DataFrame, mask: np.ndarray) -> dict[str, Any]:
    f = frame.loc[np.asarray(mask, dtype=bool)].copy().reset_index(drop=True)
    side = _baseline_side(f)
    out: dict[str, Any] = {"rows": int(len(f))}
    if f.empty:
        return out

    for tag, _multiple in TARGET_LADDER:
        chosen = _chosen_label(f, side, tag).astype(float)
        hit_mask = chosen >= 0.5
        minutes = _chosen_numeric(f, side, target_minutes_col("ce", tag), target_minutes_col("pe", tag))
        mae = _chosen_numeric(f, side, target_mae_col("ce", tag), target_mae_col("pe", tag))
        out[f"hit_rate_{tag}"] = float(np.nanmean(chosen)) if len(chosen) else None
        out[f"hit_count_{tag}"] = int(np.nansum(chosen))
        out[f"median_minutes_to_{tag}"] = _nanmedian_or_none(minutes[hit_mask])
        out[f"median_mae_before_{tag}_pct"] = _nanmedian_or_none(mae[hit_mask])

    ce_15 = _safe_num(f, target_label_col("ce", "1p5x"), 0.0).to_numpy(dtype=float)
    pe_15 = _safe_num(f, target_label_col("pe", "1p5x"), 0.0).to_numpy(dtype=float)
    actual_ce = (ce_15 >= 0.5) & (pe_15 < 0.5)
    actual_pe = (pe_15 >= 0.5) & (ce_15 < 0.5)
    decisive = actual_ce | actual_pe
    correct = ((side == "CE") & actual_ce) | ((side == "PE") & actual_pe)
    out["decisive_rows_1p5x"] = int(decisive.sum())
    out["decisive_accuracy_1p5x"] = None if int(decisive.sum()) == 0 else float(correct[decisive].mean())
    for col in (
        "side_aligned_vacuum_score",
        "vacuum_magnitude_score",
        "vacuum_clean_score",
        "vacuum_trap_score",
        "vacuum_edge_score",
    ):
        out[f"avg_{col}"] = float(_safe_num(f, col, 0.0).mean())
    return out


def _quantiles(frame: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for col in columns:
        values = _safe_num(frame, col, 0.0)
        out[col] = {str(q): float(values.quantile(q)) for q in (0.0, 0.1, 0.2, 0.5, 0.8, 0.9, 1.0)}
    return out


def _segment_masks(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    n = len(frame)
    side_vac = _safe_num(frame, "side_aligned_vacuum_score", 0.0).to_numpy(dtype=float)
    magnitude = _safe_num(frame, "vacuum_magnitude_score", 0.0).to_numpy(dtype=float)
    clean = _safe_num(frame, "vacuum_clean_score", 0.0).to_numpy(dtype=float)
    trap = _safe_num(frame, "vacuum_trap_score", 0.0).to_numpy(dtype=float)
    edge = _safe_num(frame, "vacuum_edge_score", 0.0).to_numpy(dtype=float)
    return {
        "all_lane_a": np.ones(n, dtype=bool),
        "side_vacuum_positive": side_vac > 0.0,
        "side_vacuum_negative": side_vac < 0.0,
        "side_vacuum_top10": side_vac >= float(np.nanquantile(side_vac, 0.90)) if n else np.zeros(0, dtype=bool),
        "vacuum_magnitude_top20": magnitude >= float(np.nanquantile(magnitude, 0.80)) if n else np.zeros(0, dtype=bool),
        "vacuum_clean_top20": clean >= float(np.nanquantile(clean, 0.80)) if n else np.zeros(0, dtype=bool),
        "vacuum_trap_top20": trap >= float(np.nanquantile(trap, 0.80)) if n else np.zeros(0, dtype=bool),
        "vacuum_edge_top20": edge >= float(np.nanquantile(edge, 0.80)) if n else np.zeros(0, dtype=bool),
        "vacuum_edge_bottom20": edge <= float(np.nanquantile(edge, 0.20)) if n else np.zeros(0, dtype=bool),
    }


def build_report(
    frame: pd.DataFrame,
    *,
    source_path: str,
    holdout_start_date: str | None = "2026-03-09",
    holdout_end_date: str | None = None,
) -> dict[str, Any]:
    enriched = add_vacuum_layer_scores(frame)
    if holdout_start_date and "session_date" in enriched.columns:
        enriched = enriched.loc[enriched["session_date"].astype(str) >= str(holdout_start_date)].copy()
    if holdout_end_date and "session_date" in enriched.columns:
        enriched = enriched.loc[enriched["session_date"].astype(str) <= str(holdout_end_date)].copy()
    enriched = enriched.reset_index(drop=True)

    masks = _segment_masks(enriched)
    by_side: dict[str, Any] = {}
    side = _baseline_side(enriched)
    for side_name in ("CE", "PE"):
        side_mask = side == side_name
        by_side[side_name] = {name: slice_metrics(enriched, side_mask & mask) for name, mask in masks.items()}

    segments = {name: slice_metrics(enriched, mask) for name, mask in masks.items()}
    baseline = segments["all_lane_a"]
    clean = segments["vacuum_clean_top20"]
    edge_bottom = segments["vacuum_edge_bottom20"]

    clean_hit15 = float(clean.get("hit_rate_1p5x") or 0.0)
    base_hit15 = float(baseline.get("hit_rate_1p5x") or 0.0)
    clean_acc = float(clean.get("decisive_accuracy_1p5x") or 0.0)
    base_acc = float(baseline.get("decisive_accuracy_1p5x") or 0.0)
    edge_bottom_acc = edge_bottom.get("decisive_accuracy_1p5x")

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_path": source_path,
        "holdout_start_date": holdout_start_date,
        "holdout_end_date": holdout_end_date,
        "rows": int(len(enriched)),
        "date_min": str(enriched["session_date"].min()) if "session_date" in enriched.columns and len(enriched) else None,
        "date_max": str(enriched["session_date"].max()) if "session_date" in enriched.columns and len(enriched) else None,
        "quantiles": _quantiles(
            enriched,
            [
                "side_aligned_vacuum_score",
                "vacuum_magnitude_score",
                "vacuum_clean_score",
                "vacuum_trap_score",
                "vacuum_edge_score",
                "flow_persistence_norm",
                "effort_velocity_sync_norm",
                "impact_depth_stress_norm",
                "execution_friction_norm",
            ],
        ),
        "segments": segments,
        "by_side": by_side,
        "verdict": {
            "vacuum_standalone_gate": "reject",
            "vacuum_layer_posture": "observer_replay_first",
            "clean_top20_lifts_1p5x_vs_baseline": clean_hit15 > base_hit15,
            "clean_top20_lifts_decisive_accuracy_vs_baseline": clean_acc > base_acc,
            "edge_bottom20_decisive_accuracy": edge_bottom_acc,
            "schema_gap": "current trainable vacuum_norm is directional; add side_aligned_vacuum_score and vacuum_magnitude_score before any specialist XGBoost head",
            "buyer_lock": "judge only through 1.2x/1.3x/1.5x/1.7x/2.0x plus time-to-hit and MAE",
        },
    }


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value) * 100.0:.2f}%"
    except Exception:
        return "-"


def _fmt_num(value: Any) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.2f}"
    except Exception:
        return "-"


def markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Operator Clean Vacuum Layer Research")
    lines.append("")
    lines.append(f"- created_at: `{report.get('created_at')}`")
    lines.append(f"- source: `{report.get('source_path')}`")
    lines.append(f"- rows: `{report.get('rows')}`")
    lines.append(f"- date_range: `{report.get('date_min')}` -> `{report.get('date_max')}`")
    lines.append("")
    verdict = report.get("verdict", {})
    lines.append("## Verdict")
    lines.append(f"- standalone vacuum gate: `{verdict.get('vacuum_standalone_gate')}`")
    lines.append(f"- posture: `{verdict.get('vacuum_layer_posture')}`")
    lines.append(f"- schema gap: {verdict.get('schema_gap')}")
    lines.append("")
    lines.append("## Core Segments")
    lines.append("| segment | rows | 1.2x | 1.3x | 1.5x | 1.7x | 2.0x | dec acc 1.5x | med min 1.5x | med MAE 1.5x |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, metrics in report.get("segments", {}).items():
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    str(metrics.get("rows", 0)),
                    _fmt_pct(metrics.get("hit_rate_1p2x")),
                    _fmt_pct(metrics.get("hit_rate_1p3x")),
                    _fmt_pct(metrics.get("hit_rate_1p5x")),
                    _fmt_pct(metrics.get("hit_rate_1p7x")),
                    _fmt_pct(metrics.get("hit_rate_2p0x")),
                    _fmt_pct(metrics.get("decisive_accuracy_1p5x")),
                    _fmt_num(metrics.get("median_minutes_to_1p5x")),
                    _fmt_num(metrics.get("median_mae_before_1p5x_pct")),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Side Split")
    for side_name, side_segments in report.get("by_side", {}).items():
        lines.append(f"### {side_name}")
        for segment_name in ("all_lane_a", "vacuum_clean_top20", "vacuum_edge_top20", "vacuum_edge_bottom20", "vacuum_trap_top20"):
            metrics = side_segments.get(segment_name, {})
            lines.append(
                f"- `{segment_name}` rows `{metrics.get('rows', 0)}`: "
                f"1.5x `{_fmt_pct(metrics.get('hit_rate_1p5x'))}`, "
                f"2.0x `{_fmt_pct(metrics.get('hit_rate_2p0x'))}`, "
                f"dec-acc `{_fmt_pct(metrics.get('decisive_accuracy_1p5x'))}`, "
                f"MAE `{_fmt_num(metrics.get('median_mae_before_1p5x_pct'))}`"
            )
        lines.append("")
    lines.append("## Formula Lock")
    lines.append("- `vacuum_signed_score = 2 * (vacuum_norm - 0.5)`")
    lines.append("- `side_aligned_vacuum_score = side_sign * vacuum_signed_score`")
    lines.append("- `vacuum_magnitude_score = abs(vacuum_signed_score)`")
    lines.append("- clean vacuum requires side-aligned vacuum + flow persistence + effort/velocity sync + low trap + low execution friction.")
    lines.append("- trap vacuum is side-neutral magnitude plus impact-depth stress, legacy fragility, MTF trap, and execution friction.")
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], output_prefix: Path) -> tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_prefix.with_name(f"{output_prefix.name}_{timestamp}.json")
    md_path = output_prefix.with_name(f"{output_prefix.name}_{timestamp}.md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(markdown_report(report), encoding="utf-8")

    latest_json = output_prefix.with_name(f"{output_prefix.name}_latest.json")
    latest_md = output_prefix.with_name(f"{output_prefix.name}_latest.md")
    shutil.copyfile(json_path, latest_json)
    shutil.copyfile(md_path, latest_md)
    return json_path, md_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze side-aware vacuum/velocity layer against buyer target ladder.")
    parser.add_argument("--input", type=Path, default=DEFAULT_REPLAY_PATH, help="Compact replay parquet path.")
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX, help="Output path prefix under logs/.")
    parser.add_argument("--holdout-start-date", default="2026-03-09", help="Inclusive holdout start date.")
    parser.add_argument("--holdout-end-date", default=None, help="Inclusive holdout end date.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    frame = load_compact_replay_events(args.input)
    report = build_report(
        frame,
        source_path=str(args.input),
        holdout_start_date=args.holdout_start_date,
        holdout_end_date=args.holdout_end_date,
    )
    json_path, md_path = write_report(report, args.output_prefix)
    print(json.dumps({"status": "OK", "json": str(json_path), "md": str(md_path), "rows": report["rows"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
