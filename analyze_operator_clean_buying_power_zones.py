#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from analyze_operator_clean_vacuum_layer import add_vacuum_layer_scores
from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.target_ladder import (
    TARGET_LADDER,
    ensure_ladder_outcome_columns,
    target_label_col,
    target_mae_col,
    target_minutes_col,
)


DEFAULT_REPLAY_PATH = Path("artifacts/research/compact_replay/operator_clean_events_latest.parquet")
DEFAULT_SHADOW_DB_PATH = Path("data/shadow_db_runtime/nifty_options_master.shadow.duckdb")
DEFAULT_OUTPUT_PREFIX = Path("logs/operator_clean_buying_power_zones")


def _safe_num(frame: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in frame.columns:
        return pd.Series(np.full(len(frame), float(default)), index=frame.index, dtype=float)
    return pd.to_numeric(frame[col], errors="coerce").fillna(float(default)).astype(float)


def _clip01(value: np.ndarray | pd.Series | float) -> np.ndarray:
    return np.clip(np.asarray(value, dtype=float), 0.0, 1.0)


def _baseline_side(frame: pd.DataFrame) -> np.ndarray:
    if "baseline_selected_side" in frame.columns:
        side = frame["baseline_selected_side"].astype(str).str.upper().to_numpy(dtype=object)
    else:
        side = np.full(len(frame), "", dtype=object)
    ce_score = _safe_num(frame, "ce_trade_score_final", 50.0).to_numpy(dtype=float)
    pe_score = _safe_num(frame, "pe_trade_score_final", 50.0).to_numpy(dtype=float)
    fallback = np.where(ce_score >= pe_score, "CE", "PE")
    return np.where(np.isin(side, ["CE", "PE"]), side, fallback)


def _signed_score(frame: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    return np.clip(_safe_num(frame, col, default).to_numpy(dtype=float), -1.0, 1.0)


def load_zone_context(db_path: Path, frame: pd.DataFrame) -> pd.DataFrame:
    """Load causal 15m demand/supply zone fields for replay rows."""
    if frame.empty:
        return pd.DataFrame(columns=["symbol", "event_ts"])
    start_date = pd.to_datetime(frame["session_date"], errors="coerce").min().date()
    end_date = pd.to_datetime(frame["session_date"], errors="coerce").max().date()
    symbols = sorted({str(x).upper().strip() for x in frame["symbol"].dropna().unique() if str(x).strip()})
    placeholders = ",".join(["?"] * len(symbols))
    query = f"""
        SELECT
            UPPER(symbol) AS symbol,
            CAST(event_ts AS TIMESTAMP) AS event_ts,
            CAST(accept_zone_low AS DOUBLE) AS accept_zone_low,
            CAST(accept_zone_high AS DOUBLE) AS accept_zone_high,
            CAST(break_level AS DOUBLE) AS break_level,
            CAST(pullback_ref AS DOUBLE) AS pullback_ref,
            CAST(nearest_liquidity_above AS DOUBLE) AS nearest_liquidity_above,
            CAST(nearest_liquidity_below AS DOUBLE) AS nearest_liquidity_below,
            CAST(next_liquidity_above AS DOUBLE) AS next_liquidity_above,
            CAST(next_liquidity_below AS DOUBLE) AS next_liquidity_below,
            CAST(anchor_15m_accept_reject_state_code AS INTEGER) AS anchor_15m_accept_reject_state_code,
            CAST(anchor_15m_liquidity_state_code AS INTEGER) AS anchor_15m_liquidity_state_code,
            CAST(anchor_15m_structure_state_code AS INTEGER) AS anchor_15m_structure_state_code,
            anchor_15m_setup_label
        FROM operator_underlying_15m
        WHERE CAST(session_date AS DATE) BETWEEN ? AND ?
          AND UPPER(symbol) IN ({placeholders})
    """
    params: list[Any] = [start_date, end_date, *symbols]
    with duckdb.connect(str(db_path), read_only=True) as conn:
        return conn.execute(query, params).fetchdf()


def attach_zone_context(frame: pd.DataFrame, zone_context: pd.DataFrame | None = None) -> pd.DataFrame:
    out = frame.copy()
    out["symbol"] = out["symbol"].astype(str).str.upper().str.strip()
    out["event_ts"] = pd.to_datetime(out["event_ts"], errors="coerce")
    if zone_context is None or zone_context.empty:
        return out
    zones = zone_context.copy()
    zones["symbol"] = zones["symbol"].astype(str).str.upper().str.strip()
    zones["event_ts"] = pd.to_datetime(zones["event_ts"], errors="coerce")
    return out.merge(zones.drop_duplicates(["symbol", "event_ts"]), on=["symbol", "event_ts"], how="left")


def add_buying_power_zone_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Add buying/selling pressure, demand/supply proximity, and zone-action scores."""
    out = add_vacuum_layer_scores(ensure_ladder_outcome_columns(frame)).copy()
    side = _baseline_side(out)
    sign = np.where(side == "CE", 1.0, -1.0)
    out["zone_layer_side"] = side
    out["zone_layer_side_sign"] = sign

    price = _safe_num(out, "underlying_close", 0.0).to_numpy(dtype=float)
    low = _safe_num(out, "accept_zone_low", np.nan).to_numpy(dtype=float)
    high = _safe_num(out, "accept_zone_high", np.nan).to_numpy(dtype=float)
    nearest_above = _safe_num(out, "nearest_liquidity_above", np.nan).to_numpy(dtype=float)
    nearest_below = _safe_num(out, "nearest_liquidity_below", np.nan).to_numpy(dtype=float)
    zone_width = np.maximum(np.abs(high - low), np.maximum(np.abs(price) * 0.001, 1e-6))
    zone_mid = (low + high) / 2.0
    loc = np.clip((price - low) / zone_width, -1.5, 2.5)
    in_zone = np.isfinite(low) & np.isfinite(high) & (price >= low) & (price <= high)

    demand_core = _clip01(1.0 - np.abs(loc - 0.15) / 0.85)
    supply_core = _clip01(1.0 - np.abs(loc - 0.85) / 0.85)
    demand_liq_distance = np.maximum(price - nearest_below, 0.0) / zone_width
    supply_liq_distance = np.maximum(nearest_above - price, 0.0) / zone_width
    demand_liquidity_proximity = _clip01(1.0 - demand_liq_distance)
    supply_liquidity_proximity = _clip01(1.0 - supply_liq_distance)
    absorption = _safe_num(out, "absorption_support_norm", 0.5).to_numpy(dtype=float)
    accept_state = _safe_num(out, "anchor_accept_state_norm", 0.5).to_numpy(dtype=float)

    demand_zone_score = _clip01(0.40 * demand_core + 0.30 * demand_liquidity_proximity + 0.20 * absorption + 0.10 * accept_state)
    supply_zone_score = _clip01(0.40 * supply_core + 0.30 * supply_liquidity_proximity + 0.20 * absorption + 0.10 * (1.0 - accept_state))

    net_power = _signed_score(out, "net_power_mtf_signed")
    impact_flow = _signed_score(out, "impact_flow_signed")
    money_flow = _signed_score(out, "money_flow_stack_signed")
    inventory = _signed_score(out, "inventory_pressure_signed")
    liquidity_gap = _signed_score(out, "liquidity_gap_signed")
    effort_sync = _safe_num(out, "effort_velocity_sync_norm", 0.5).to_numpy(dtype=float)
    flow_persistence = _safe_num(out, "flow_persistence_norm", 0.5).to_numpy(dtype=float)
    trap = np.nanmax(
        np.vstack(
            [
                _safe_num(out, "trap_15m_norm", 0.0).to_numpy(dtype=float),
                _safe_num(out, "trap_1h_norm", 0.0).to_numpy(dtype=float),
                _safe_num(out, "trap_4h_norm", 0.0).to_numpy(dtype=float),
            ]
        ),
        axis=0,
    )
    execution_friction = _safe_num(out, "execution_friction_norm", 0.5).to_numpy(dtype=float)
    vacuum_clean = _safe_num(out, "vacuum_clean_score", 0.0).to_numpy(dtype=float)
    vacuum_trap = _safe_num(out, "vacuum_trap_score", 0.0).to_numpy(dtype=float)

    buying_power = _clip01(
        0.24 * _clip01(net_power)
        + 0.18 * _clip01(impact_flow)
        + 0.14 * _clip01(money_flow)
        + 0.10 * _clip01(inventory)
        + 0.09 * _clip01(liquidity_gap)
        + 0.10 * effort_sync
        + 0.08 * flow_persistence
        + 0.07 * absorption
        - 0.13 * trap
        - 0.08 * execution_friction
    )
    selling_power = _clip01(
        0.24 * _clip01(-net_power)
        + 0.18 * _clip01(-impact_flow)
        + 0.14 * _clip01(-money_flow)
        + 0.10 * _clip01(-inventory)
        + 0.09 * _clip01(-liquidity_gap)
        + 0.10 * effort_sync
        + 0.08 * flow_persistence
        + 0.07 * absorption
        - 0.13 * trap
        - 0.08 * execution_friction
    )

    demand_bounce_score = _clip01(
        0.42 * demand_zone_score
        + 0.34 * buying_power
        + 0.14 * vacuum_clean
        + 0.10 * _clip01(1.0 - vacuum_trap)
    )
    supply_reject_score = _clip01(
        0.42 * supply_zone_score
        + 0.34 * selling_power
        + 0.14 * vacuum_clean
        + 0.10 * _clip01(1.0 - vacuum_trap)
    )
    side_zone_power_score = np.where(side == "CE", demand_bounce_score, supply_reject_score)
    opposite_zone_power_score = np.where(side == "CE", supply_reject_score, demand_bounce_score)
    vacuum_zone_edge_score = _clip01(0.55 * side_zone_power_score + 0.30 * vacuum_clean + 0.15 * _clip01(1.0 - trap))

    out["zone_in_accept_band"] = in_zone
    out["zone_location_norm"] = loc
    out["zone_mid"] = zone_mid
    out["zone_width"] = zone_width
    out["demand_zone_score"] = demand_zone_score
    out["supply_zone_score"] = supply_zone_score
    out["buying_power_score"] = buying_power
    out["selling_power_score"] = selling_power
    out["demand_bounce_score"] = demand_bounce_score
    out["supply_reject_score"] = supply_reject_score
    out["side_zone_power_score"] = side_zone_power_score
    out["opposite_zone_power_score"] = opposite_zone_power_score
    out["vacuum_zone_edge_score"] = vacuum_zone_edge_score
    out["zone_action_label"] = np.where(
        side_zone_power_score >= 0.62,
        np.where(side == "CE", "DEMAND_BOUNCE_CANDIDATE", "SUPPLY_REJECT_CANDIDATE"),
        np.where(side_zone_power_score <= 0.36, "ZONE_NO_POWER", "ZONE_NEUTRAL"),
    )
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
        "buying_power_score",
        "selling_power_score",
        "demand_zone_score",
        "supply_zone_score",
        "side_zone_power_score",
        "vacuum_zone_edge_score",
        "vacuum_clean_score",
        "vacuum_trap_score",
    ):
        out[f"avg_{col}"] = float(_safe_num(f, col, 0.0).mean())
    return out


def _segment_masks(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    n = len(frame)
    side = _baseline_side(frame)
    buying = _safe_num(frame, "buying_power_score", 0.0).to_numpy(dtype=float)
    selling = _safe_num(frame, "selling_power_score", 0.0).to_numpy(dtype=float)
    demand = _safe_num(frame, "demand_bounce_score", 0.0).to_numpy(dtype=float)
    supply = _safe_num(frame, "supply_reject_score", 0.0).to_numpy(dtype=float)
    side_zone = _safe_num(frame, "side_zone_power_score", 0.0).to_numpy(dtype=float)
    vacuum_zone = _safe_num(frame, "vacuum_zone_edge_score", 0.0).to_numpy(dtype=float)
    zone_in = frame.get("zone_in_accept_band", pd.Series(False, index=frame.index)).astype(bool).to_numpy()
    return {
        "all_lane_a": np.ones(n, dtype=bool),
        "in_accept_zone": zone_in,
        "ce_demand_bounce_top20": (side == "CE") & (demand >= float(np.nanquantile(demand[side == "CE"], 0.80)) if np.any(side == "CE") else False),
        "pe_supply_reject_top20": (side == "PE") & (supply >= float(np.nanquantile(supply[side == "PE"], 0.80)) if np.any(side == "PE") else False),
        "selected_zone_power_top20": side_zone >= float(np.nanquantile(side_zone, 0.80)) if n else np.zeros(0, dtype=bool),
        "selected_zone_power_bottom20": side_zone <= float(np.nanquantile(side_zone, 0.20)) if n else np.zeros(0, dtype=bool),
        "vacuum_zone_edge_top20": vacuum_zone >= float(np.nanquantile(vacuum_zone, 0.80)) if n else np.zeros(0, dtype=bool),
        "vacuum_zone_edge_bottom20": vacuum_zone <= float(np.nanquantile(vacuum_zone, 0.20)) if n else np.zeros(0, dtype=bool),
        "buying_power_top20": buying >= float(np.nanquantile(buying, 0.80)) if n else np.zeros(0, dtype=bool),
        "selling_power_top20": selling >= float(np.nanquantile(selling, 0.80)) if n else np.zeros(0, dtype=bool),
    }


def _quantiles(frame: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for col in columns:
        values = _safe_num(frame, col, 0.0)
        out[col] = {str(q): float(values.quantile(q)) for q in (0.0, 0.1, 0.2, 0.5, 0.8, 0.9, 1.0)}
    return out


def build_report(
    frame: pd.DataFrame,
    *,
    source_path: str,
    db_path: str | None = None,
    holdout_start_date: str | None = "2026-03-09",
    holdout_end_date: str | None = None,
    zone_context: pd.DataFrame | None = None,
) -> dict[str, Any]:
    work = ensure_ladder_outcome_columns(frame).copy()
    if zone_context is not None:
        work = attach_zone_context(work, zone_context)
    enriched = add_buying_power_zone_scores(work)
    if holdout_start_date and "session_date" in enriched.columns:
        enriched = enriched.loc[enriched["session_date"].astype(str) >= str(holdout_start_date)].copy()
    if holdout_end_date and "session_date" in enriched.columns:
        enriched = enriched.loc[enriched["session_date"].astype(str) <= str(holdout_end_date)].copy()
    enriched = enriched.reset_index(drop=True)

    masks = _segment_masks(enriched)
    segments = {name: slice_metrics(enriched, mask) for name, mask in masks.items()}
    side = _baseline_side(enriched)
    by_side: dict[str, Any] = {}
    for side_name in ("CE", "PE"):
        side_mask = side == side_name
        by_side[side_name] = {name: slice_metrics(enriched, side_mask & mask) for name, mask in masks.items()}

    baseline = segments["all_lane_a"]
    selected_top = segments["selected_zone_power_top20"]
    vacuum_top = segments["vacuum_zone_edge_top20"]

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_path": source_path,
        "db_path": db_path,
        "holdout_start_date": holdout_start_date,
        "holdout_end_date": holdout_end_date,
        "rows": int(len(enriched)),
        "date_min": str(enriched["session_date"].min()) if "session_date" in enriched.columns and len(enriched) else None,
        "date_max": str(enriched["session_date"].max()) if "session_date" in enriched.columns and len(enriched) else None,
        "zone_context_attached_rate": float(enriched["accept_zone_low"].notna().mean()) if "accept_zone_low" in enriched.columns and len(enriched) else 0.0,
        "quantiles": _quantiles(
            enriched,
            [
                "buying_power_score",
                "selling_power_score",
                "demand_zone_score",
                "supply_zone_score",
                "side_zone_power_score",
                "vacuum_zone_edge_score",
                "vacuum_clean_score",
                "vacuum_trap_score",
            ],
        ),
        "segments": segments,
        "by_side": by_side,
        "verdict": {
            "buying_power_zone_posture": "observer_replay_first",
            "standalone_zone_power_gate": "reject_until_side_split_holds",
            "selected_zone_top20_lifts_1p5x_vs_baseline": float(selected_top.get("hit_rate_1p5x") or 0.0)
            > float(baseline.get("hit_rate_1p5x") or 0.0),
            "vacuum_zone_top20_lifts_1p5x_vs_baseline": float(vacuum_top.get("hit_rate_1p5x") or 0.0)
            > float(baseline.get("hit_rate_1p5x") or 0.0),
            "buyer_lock": "zone action must be judged by full target ladder, MAE, minutes-to-hit, and CE/PE split",
            "runtime_boundary": "do not override max-pay, spread, freshness, one-sided/thin, or soft-risk danger",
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
    lines = [
        "# Operator Clean Buying Power Zones Research",
        "",
        f"- created_at: `{report.get('created_at')}`",
        f"- source: `{report.get('source_path')}`",
        f"- zone_db: `{report.get('db_path')}`",
        f"- rows: `{report.get('rows')}`",
        f"- date_range: `{report.get('date_min')}` -> `{report.get('date_max')}`",
        f"- zone_context_attached_rate: `{_fmt_pct(report.get('zone_context_attached_rate'))}`",
        "",
        "## Verdict",
        f"- posture: `{report.get('verdict', {}).get('buying_power_zone_posture')}`",
        f"- standalone zone-power gate: `{report.get('verdict', {}).get('standalone_zone_power_gate')}`",
        "",
        "## Core Segments",
        "| segment | rows | 1.2x | 1.3x | 1.5x | 1.7x | 2.0x | dec acc 1.5x | med min 1.5x | med MAE 1.5x |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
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
    lines.extend(["", "## Side Split"])
    for side_name, side_segments in report.get("by_side", {}).items():
        lines.append(f"### {side_name}")
        for segment_name in (
            "all_lane_a",
            "ce_demand_bounce_top20",
            "pe_supply_reject_top20",
            "selected_zone_power_top20",
            "vacuum_zone_edge_top20",
            "selected_zone_power_bottom20",
        ):
            metrics = side_segments.get(segment_name, {})
            lines.append(
                f"- `{segment_name}` rows `{metrics.get('rows', 0)}`: "
                f"1.5x `{_fmt_pct(metrics.get('hit_rate_1p5x'))}`, "
                f"2.0x `{_fmt_pct(metrics.get('hit_rate_2p0x'))}`, "
                f"dec-acc `{_fmt_pct(metrics.get('decisive_accuracy_1p5x'))}`, "
                f"MAE `{_fmt_num(metrics.get('median_mae_before_1p5x_pct'))}`"
            )
        lines.append("")
    lines.extend(
        [
            "## Formula Lock",
            "- `buying_power` = positive MTF power + positive flow + inventory + liquidity gap + effort/velocity sync, penalized by trap and execution friction.",
            "- `demand_bounce_score` = demand-zone proximity + buying power + clean vacuum + low trap.",
            "- `supply_reject_score` = supply-zone proximity + selling power + clean vacuum + low trap.",
            "- `vacuum_zone_edge_score` = selected zone power + clean vacuum + low trap.",
            "- This is observer/replay proof only; it must not override buyer execution gates.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], output_prefix: Path) -> tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_prefix.with_name(f"{output_prefix.name}_{timestamp}.json")
    md_path = output_prefix.with_name(f"{output_prefix.name}_{timestamp}.md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(markdown_report(report), encoding="utf-8")
    shutil.copyfile(json_path, output_prefix.with_name(f"{output_prefix.name}_latest.json"))
    shutil.copyfile(md_path, output_prefix.with_name(f"{output_prefix.name}_latest.md"))
    return json_path, md_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze buying/selling power around demand/supply zones and vacuum.")
    parser.add_argument("--input", type=Path, default=DEFAULT_REPLAY_PATH)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_SHADOW_DB_PATH)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--holdout-start-date", default="2026-03-09")
    parser.add_argument("--holdout-end-date", default=None)
    parser.add_argument("--no-zone-db", action="store_true", help="Skip DuckDB zone join and use frame columns only.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    frame = load_compact_replay_events(args.input)
    zone_context = None
    if not args.no_zone_db:
        zone_context = load_zone_context(args.db_path, frame)
        frame = attach_zone_context(frame, zone_context)
    report = build_report(
        frame,
        source_path=str(args.input),
        db_path=None if args.no_zone_db else str(args.db_path),
        holdout_start_date=args.holdout_start_date,
        holdout_end_date=args.holdout_end_date,
    )
    json_path, md_path = write_report(report, args.output_prefix)
    print(json.dumps({"status": "OK", "json": str(json_path), "md": str(md_path), "rows": report["rows"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
