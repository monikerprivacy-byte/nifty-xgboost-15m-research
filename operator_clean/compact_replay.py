from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd

from operator_clean.feature_contract import FEATURE_COLUMNS, build_feature_frame
from operator_clean.feature_registry import (
    build_operator_clean_feature_registry,
    validate_feature_columns,
)
from operator_clean.sample_weights import add_mechanics_sample_weights
from operator_clean.target_ladder import (
    TARGET_LADDER,
    TARGET_LADDER_TAGS,
    ensure_ladder_outcome_columns,
    target_first_touch_col,
    target_label_col,
    target_mae_col,
    target_minutes_col,
)
from operator_clean.training_dataset import (
    build_operator_clean_training_frame,
    discover_available_session_dates,
    split_chronological,
)

BASELINE_LANE_NAME = "A_current_score_argmax"

IDENTITY_COLUMNS = [
    "event_id",
    "prev_event_id",
    "sequence_num",
    "session_date",
    "symbol",
    "event_ts",
    "event_ts_15m",
    "execution_ts",
    "horizon_bars",
    "baseline_lane",
    "baseline_selected_side",
    "feature_vector_hash",
]

OPTION_CONTEXT_COLUMNS = [
    "underlying_close",
    "underlying_close_fwd_2",
    "source_truth_state",
    "pair_truth_state",
    "freshness_class",
    "data_completeness_pct",
    "is_partial",
    "accept_zone_low",
    "accept_zone_high",
    "break_level",
    "pullback_ref",
    "nearest_liquidity_above",
    "nearest_liquidity_below",
    "next_liquidity_above",
    "next_liquidity_below",
    "anchor_15m_setup_label",
    "ce_trade_score_final",
    "pe_trade_score_final",
    "ce_trade_score_raw",
    "pe_trade_score_raw",
    "ce_option_ts",
    "pe_option_ts",
    "ce_expiry_date",
    "pe_expiry_date",
    "ce_strike",
    "pe_strike",
    "ce_option_close",
    "pe_option_close",
    "ce_option_volume",
    "pe_option_volume",
    "ce_option_oi",
    "pe_option_oi",
]

OUTCOME_COLUMNS = [
    "y_ce_1p2x",
    "y_pe_1p2x",
    "y_ce_1p3x",
    "y_pe_1p3x",
    "y_ce_1p5x",
    "y_pe_1p5x",
    "y_ce_1p7x",
    "y_pe_1p7x",
    "y_ce_2p0x",
    "y_pe_2p0x",
    "y_underlying_up_2bar",
    "y_underlying_down_2bar",
    "ce_minutes_to_1p2x",
    "pe_minutes_to_1p2x",
    "ce_minutes_to_1p3x",
    "pe_minutes_to_1p3x",
    "ce_minutes_to_1p5x",
    "pe_minutes_to_1p5x",
    "ce_minutes_to_1p7x",
    "pe_minutes_to_1p7x",
    "ce_minutes_to_2p0x",
    "pe_minutes_to_2p0x",
    "ce_mae_before_1p2x_pct",
    "pe_mae_before_1p2x_pct",
    "ce_mae_before_1p3x_pct",
    "pe_mae_before_1p3x_pct",
    "ce_mae_before_1p5x_pct",
    "pe_mae_before_1p5x_pct",
    "ce_mae_before_1p7x_pct",
    "pe_mae_before_1p7x_pct",
    "ce_mae_before_2p0x_pct",
    "pe_mae_before_2p0x_pct",
    "ce_mfe_next_n_pct",
    "pe_mfe_next_n_pct",
    "ce_option_max_next_n",
    "pe_option_max_next_n",
    "ce_option_low_min_next_n",
    "pe_option_low_min_next_n",
    "ce_first_touch_1p2_ts",
    "pe_first_touch_1p2_ts",
    "ce_first_touch_1p3_ts",
    "pe_first_touch_1p3_ts",
    "ce_first_touch_1p5_ts",
    "pe_first_touch_1p5_ts",
    "ce_first_touch_1p7_ts",
    "pe_first_touch_1p7_ts",
    "ce_first_touch_2p0_ts",
    "pe_first_touch_2p0_ts",
]

SAMPLE_WEIGHT_COLUMNS = [
    "sample_weight_ce_1p2x",
    "sample_weight_pe_1p2x",
    "sample_weight_ce_1p3x",
    "sample_weight_pe_1p3x",
    "sample_weight_ce_1p5x",
    "sample_weight_pe_1p5x",
    "sample_weight_ce_1p7x",
    "sample_weight_pe_1p7x",
    "sample_weight_ce_2p0x",
    "sample_weight_pe_2p0x",
]


@dataclass(frozen=True)
class CompactReplayResult:
    events: pd.DataFrame
    feature_availability: dict[str, Any]
    baseline_metrics: dict[str, Any]


def load_compact_replay_events(
    parquet_path: str | Path,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    symbols: str | Sequence[str] | None = None,
    horizon_bars: int = 4,
    ensure_sample_weights_present: bool = False,
) -> pd.DataFrame:
    path = Path(parquet_path).expanduser().resolve()
    frame = pd.read_parquet(path)
    if frame.empty:
        return frame

    if "session_date" in frame.columns:
        frame["session_date"] = pd.to_datetime(frame["session_date"], errors="coerce").dt.date
    if "event_ts" in frame.columns:
        frame["event_ts"] = pd.to_datetime(frame["event_ts"], errors="coerce")

    if start_date:
        start = pd.to_datetime(start_date, errors="coerce")
        if pd.notna(start) and "session_date" in frame.columns:
            frame = frame.loc[pd.to_datetime(frame["session_date"], errors="coerce") >= start.normalize()].copy()
    if end_date:
        end = pd.to_datetime(end_date, errors="coerce")
        if pd.notna(end) and "session_date" in frame.columns:
            frame = frame.loc[pd.to_datetime(frame["session_date"], errors="coerce") <= end.normalize()].copy()

    if symbols:
        if isinstance(symbols, str):
            symbol_list = [s.strip().upper() for s in str(symbols).split(",") if s.strip()]
        else:
            symbol_list = [str(s).strip().upper() for s in symbols if str(s).strip()]
        if symbol_list and "symbol" in frame.columns:
            frame = frame.loc[frame["symbol"].astype(str).str.upper().isin(symbol_list)].copy()

    frame = frame.sort_values(["symbol", "event_ts"]).reset_index(drop=True)
    frame = ensure_ladder_outcome_columns(frame)
    if ensure_sample_weights_present:
        missing = [col for col in SAMPLE_WEIGHT_COLUMNS if col not in frame.columns]
        if missing:
            frame = add_mechanics_sample_weights(frame, horizon_bars=int(horizon_bars))
    return frame


def _json_default(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return str(value)


def _event_id(symbol: Any, event_ts: Any) -> str:
    ts = pd.to_datetime(event_ts, errors="coerce")
    ts_txt = "NA" if pd.isna(ts) else ts.isoformat()
    raw = f"{str(symbol or '').upper().strip()}|{ts_txt}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def _feature_vector_hash(row: pd.Series) -> str:
    parts: list[str] = []
    for col in FEATURE_COLUMNS:
        value = row.get(col)
        if pd.isna(value):
            parts.append(f"{col}=NA")
        else:
            parts.append(f"{col}={float(value):.10g}")
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:20]


def baseline_selected_side(frame: pd.DataFrame) -> pd.Series:
    ce_raw = frame["ce_trade_score_final"] if "ce_trade_score_final" in frame.columns else pd.Series(50.0, index=frame.index)
    pe_raw = frame["pe_trade_score_final"] if "pe_trade_score_final" in frame.columns else pd.Series(50.0, index=frame.index)
    ce = pd.to_numeric(ce_raw, errors="coerce").fillna(50.0)
    pe = pd.to_numeric(pe_raw, errors="coerce").fillna(50.0)
    side = np.where(ce >= pe, "CE", "PE")
    return pd.Series(side, index=frame.index, dtype="object")


def _numeric_series(frame: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    raw = frame[col] if col in frame.columns else pd.Series(default, index=frame.index)
    return pd.to_numeric(raw, errors="coerce")


def _chosen_series(frame: pd.DataFrame, side: pd.Series, ce_col: str, pe_col: str) -> pd.Series:
    ce = _numeric_series(frame, ce_col)
    pe = _numeric_series(frame, pe_col)
    return pd.Series(np.where(side.to_numpy() == "CE", ce.to_numpy(), pe.to_numpy()), index=frame.index)


def _opposite_series(frame: pd.DataFrame, side: pd.Series, ce_col: str, pe_col: str) -> pd.Series:
    ce = _numeric_series(frame, ce_col)
    pe = _numeric_series(frame, pe_col)
    return pd.Series(np.where(side.to_numpy() == "CE", pe.to_numpy(), ce.to_numpy()), index=frame.index)


def _safe_mean(series: pd.Series) -> float | None:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return None
    return float(vals.mean())


def _safe_median(series: pd.Series) -> float | None:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return None
    return float(vals.median())


def _safe_min(series: pd.Series) -> float | None:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return None
    return float(vals.min())


def _baseline_metrics_for_frame(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {
            "rows": 0,
            "baseline_lane": BASELINE_LANE_NAME,
            "chosen_side_counts": {},
        }
    side = baseline_selected_side(frame)
    ce_1p5 = _numeric_series(frame, "y_ce_1p5x").fillna(0).astype(int)
    pe_1p5 = _numeric_series(frame, "y_pe_1p5x").fillna(0).astype(int)
    decisive = ce_1p5 != pe_1p5

    chosen_mfe = _chosen_series(frame, side, "ce_mfe_next_n_pct", "pe_mfe_next_n_pct")

    metrics: dict[str, Any] = {
        "rows": int(len(frame)),
        "baseline_lane": BASELINE_LANE_NAME,
        "chosen_side_counts": {str(k): int(v) for k, v in side.value_counts().to_dict().items()},
        "decisive_rows_1p5x": int(decisive.sum()),
        "median_mfe_next_n_pct": _safe_median(chosen_mfe),
        "label_support": {},
    }
    for tag, _ in TARGET_LADDER:
        ce_label = target_label_col("ce", tag)
        pe_label = target_label_col("pe", tag)
        chosen = _chosen_series(frame, side, ce_label, pe_label).fillna(0).astype(int)
        opp = _opposite_series(frame, side, ce_label, pe_label).fillna(0).astype(int)
        wrong_side = ((opp == 1) & (chosen == 0)).astype(int)
        ce_label_s = _numeric_series(frame, ce_label).fillna(0).astype(int)
        pe_label_s = _numeric_series(frame, pe_label).fillna(0).astype(int)
        decisive_tag = ce_label_s != pe_label_s
        chosen_minutes = _chosen_series(frame, side, target_minutes_col("ce", tag), target_minutes_col("pe", tag))
        chosen_mae = _chosen_series(frame, side, target_mae_col("ce", tag), target_mae_col("pe", tag))
        metrics[f"chosen_hit_rate_{tag}"] = _safe_mean(chosen)
        metrics[f"wrong_side_rate_{tag}"] = _safe_mean(wrong_side)
        metrics[f"decisive_rows_{tag}"] = int(decisive_tag.sum())
        metrics[f"decisive_accuracy_{tag}"] = _safe_mean(chosen.loc[decisive_tag]) if bool(decisive_tag.any()) else None
        metrics[f"median_minutes_to_{tag}"] = _safe_median(chosen_minutes.loc[chosen == 1])
        metrics[f"median_mae_before_{tag}_pct"] = _safe_median(chosen_mae)
        metrics[f"worst_mae_before_{tag}_pct"] = _safe_min(chosen_mae)
        metrics["label_support"][ce_label] = int(ce_label_s.sum())
        metrics["label_support"][pe_label] = int(pe_label_s.sum())
    return metrics


def baseline_lane_metrics(frame: pd.DataFrame, *, embargo_bars: int = 0) -> dict[str, Any]:
    split = split_chronological(frame, embargo_bars=max(0, int(embargo_bars))) if not frame.empty else {}
    return {
        "overall": _baseline_metrics_for_frame(frame),
        "splits": {name: _baseline_metrics_for_frame(df) for name, df in split.items()},
    }


def feature_availability_report(
    frame: pd.DataFrame,
    feature_frame: pd.DataFrame,
    *,
    extra_feature_columns: Iterable[str] | None = None,
) -> dict[str, Any]:
    registry = build_operator_clean_feature_registry()
    feature_columns = list(FEATURE_COLUMNS)
    validation = validate_feature_columns(feature_columns)
    extra_validation = validate_feature_columns(extra_feature_columns or [], allow_unregistered=True)

    feature_distribution: dict[str, dict[str, float | int | None]] = {}
    for col in feature_columns:
        if col not in feature_frame.columns:
            continue
        vals = pd.to_numeric(feature_frame[col], errors="coerce")
        valid = vals.dropna()
        feature_distribution[col] = {
            "null_count": int(vals.isna().sum()),
            "min": float(valid.min()) if not valid.empty else None,
            "max": float(valid.max()) if not valid.empty else None,
            "mean": float(valid.mean()) if not valid.empty else None,
            "std": float(valid.std(ddof=0)) if len(valid) > 1 else 0.0 if len(valid) == 1 else None,
        }
    missing_after_build = [col for col in feature_columns if col not in feature_frame.columns]
    return {
        "registered_features_total": int(len(registry)),
        "feature_columns_total": int(len(feature_columns)),
        "features_present_count": int(len([col for col in feature_columns if col in feature_frame.columns])),
        "features_missing_count": int(len(missing_after_build)),
        "missing_feature_columns": missing_after_build,
        "feature_distribution": feature_distribution,
        "forbidden_leak_scan_ok": bool(validation.ok and extra_validation.ok),
        "feature_registry_validation": validation.to_dict(),
        "extra_feature_validation": extra_validation.to_dict(),
        "train_live_parity_status": "required",
        "rows": int(len(frame)),
        "date_min": str(pd.to_datetime(frame["session_date"]).dt.date.min()) if not frame.empty and "session_date" in frame else None,
        "date_max": str(pd.to_datetime(frame["session_date"]).dt.date.max()) if not frame.empty and "session_date" in frame else None,
        "symbols": sorted({str(s) for s in frame.get("symbol", pd.Series(dtype=str)).dropna().unique()}),
    }


def data_invariant_report(events: pd.DataFrame) -> dict[str, Any]:
    if events.empty:
        return {
            "rows": 0,
            "ok": True,
            "duplicate_event_id_count": 0,
            "negative_value_violations": {},
            **{f"same_timestamp_dual_touch_{tag}_count": 0 for tag in TARGET_LADDER_TAGS},
            "within_session_gap_gt_15m_count": 0,
            "non_monotonic_sequence_count": 0,
        }

    duplicate_event_id_count = int(events["event_id"].duplicated().sum()) if "event_id" in events else 0
    non_negative_cols = [
        "underlying_close",
        "ce_strike",
        "pe_strike",
        "ce_option_close",
        "pe_option_close",
        "ce_option_volume",
        "pe_option_volume",
        "ce_option_oi",
        "pe_option_oi",
    ]
    negative_violations: dict[str, int] = {}
    for col in non_negative_cols:
        if col not in events.columns:
            continue
        vals = pd.to_numeric(events[col], errors="coerce")
        count = int((vals < 0).sum())
        if count:
            negative_violations[col] = count

    dual_touch_counts: dict[str, int] = {}
    for tag in TARGET_LADDER_TAGS:
        ce_col = target_first_touch_col("ce", tag)
        pe_col = target_first_touch_col("pe", tag)
        if {ce_col, pe_col}.issubset(events.columns):
            ce = pd.to_datetime(events[ce_col], errors="coerce")
            pe = pd.to_datetime(events[pe_col], errors="coerce")
            dual_touch_counts[tag] = int(((ce.notna()) & (pe.notna()) & (ce == pe)).sum())
        else:
            dual_touch_counts[tag] = 0

    gap_count = 0
    non_monotonic_count = 0
    if {"symbol", "session_date", "event_ts"}.issubset(events.columns):
        ordered = events.sort_values(["symbol", "session_date", "event_ts"])
        for _, group in ordered.groupby(["symbol", "session_date"], dropna=False):
            diffs = pd.to_datetime(group["event_ts"], errors="coerce").diff().dt.total_seconds().div(60.0)
            gap_count += int((diffs > 15.0).sum())
            non_monotonic_count += int((diffs < 0.0).sum())

    ok = duplicate_event_id_count == 0 and not negative_violations
    return {
        "rows": int(len(events)),
        "ok": bool(ok),
        "duplicate_event_id_count": duplicate_event_id_count,
        "negative_value_violations": negative_violations,
        **{f"same_timestamp_dual_touch_{tag}_count": count for tag, count in dual_touch_counts.items()},
        "within_session_gap_gt_15m_count": int(gap_count),
        "non_monotonic_sequence_count": int(non_monotonic_count),
    }


def _order_event_columns(events: pd.DataFrame) -> pd.DataFrame:
    ordered_cols = [c for c in IDENTITY_COLUMNS if c in events.columns]
    ordered_cols += [c for c in OPTION_CONTEXT_COLUMNS if c in events.columns and c not in ordered_cols]
    ordered_cols += [c for c in FEATURE_COLUMNS if c in events.columns and c not in ordered_cols]
    ordered_cols += [c for c in SAMPLE_WEIGHT_COLUMNS if c in events.columns and c not in ordered_cols]
    ordered_cols += [c for c in OUTCOME_COLUMNS if c in events.columns and c not in ordered_cols]
    ordered_cols += [c for c in events.columns if c not in ordered_cols]
    return events[ordered_cols]


def _resequence_events(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events.copy()
    ordered = events.sort_values(["symbol", "event_ts", "event_id"]).reset_index(drop=True).copy()
    ordered["sequence_num"] = ordered.groupby("symbol").cumcount() + 1
    ordered["prev_event_id"] = ordered.groupby("symbol")["event_id"].shift(1)
    return _order_event_columns(ordered)


def build_compact_replay_from_frame(
    frame: pd.DataFrame,
    *,
    horizon_bars: int = 4,
    embargo_bars: int = 0,
) -> CompactReplayResult:
    raw = frame.copy()
    raw = ensure_ladder_outcome_columns(raw)
    if raw.empty:
        events = pd.DataFrame(columns=IDENTITY_COLUMNS + FEATURE_COLUMNS)
        return CompactReplayResult(
            events=events,
            feature_availability=feature_availability_report(raw, events),
            baseline_metrics=baseline_lane_metrics(raw, embargo_bars=embargo_bars),
        )

    raw["event_ts"] = pd.to_datetime(raw["event_ts"], errors="coerce")
    if "session_date" in raw.columns:
        raw["session_date"] = pd.to_datetime(raw["session_date"], errors="coerce").dt.date
    if any(col not in raw.columns for col in SAMPLE_WEIGHT_COLUMNS):
        raw = add_mechanics_sample_weights(raw, horizon_bars=int(horizon_bars))
    side = baseline_selected_side(raw)
    feature_frame = build_feature_frame(raw.to_dict("records"))

    identity = pd.DataFrame(
        {
            "event_id": [_event_id(sym, ts) for sym, ts in zip(raw.get("symbol"), raw.get("event_ts"))],
            "session_date": raw.get("session_date"),
            "symbol": raw.get("symbol").astype(str).str.upper().str.strip(),
            "event_ts": raw["event_ts"],
            "event_ts_15m": raw["event_ts"].dt.floor("15min"),
            "execution_ts": raw["event_ts"] + pd.Timedelta(milliseconds=500),
            "horizon_bars": int(horizon_bars),
            "baseline_lane": BASELINE_LANE_NAME,
            "baseline_selected_side": side,
            "feature_vector_hash": feature_frame.apply(_feature_vector_hash, axis=1),
        },
        index=raw.index,
    )
    passthrough_cols = [col for col in OPTION_CONTEXT_COLUMNS + SAMPLE_WEIGHT_COLUMNS + OUTCOME_COLUMNS if col in raw.columns]
    passthrough = raw[passthrough_cols].copy() if passthrough_cols else pd.DataFrame(index=raw.index)
    events = pd.concat([identity, passthrough, feature_frame], axis=1)
    events = _resequence_events(events)

    availability = feature_availability_report(raw, feature_frame)
    availability["data_invariants"] = data_invariant_report(events)
    metrics = baseline_lane_metrics(raw, embargo_bars=embargo_bars)
    return CompactReplayResult(events=events, feature_availability=availability, baseline_metrics=metrics)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True, default=_json_default) + "\n", encoding="utf-8")


def _write_parquet_with_duckdb(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        con.register("events_df", frame)
        escaped = str(path).replace("'", "''")
        con.execute(f"COPY events_df TO '{escaped}' (FORMAT PARQUET)")
    finally:
        con.close()


def _write_partitioned_events(root: Path, frame: pd.DataFrame) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        return
    for (session_date, symbol), part in frame.groupby(["session_date", "symbol"], dropna=False):
        date_txt = str(session_date)
        symbol_txt = str(symbol or "UNKNOWN").upper().strip() or "UNKNOWN"
        part_path = root / f"date={date_txt}" / f"symbol={symbol_txt}" / "data.parquet"
        _write_parquet_with_duckdb(part_path, part.reset_index(drop=True))


def export_compact_replay(
    result: CompactReplayResult,
    *,
    output_dir: str | Path,
    tag: str | None = None,
    shard_manifest: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_tag = tag or datetime.now().strftime("%Y%m%d_%H%M%S")

    events_path = out_dir / f"operator_clean_events_{run_tag}.parquet"
    latest_events_path = out_dir / "operator_clean_events_latest.parquet"
    availability_path = out_dir / f"operator_clean_feature_availability_{run_tag}.json"
    latest_availability_path = out_dir / "operator_clean_feature_availability_latest.json"
    baseline_path = out_dir / f"operator_clean_baseline_lane_a_{run_tag}.json"
    latest_baseline_path = out_dir / "operator_clean_baseline_lane_a_latest.json"
    partitioned_dir = out_dir / f"operator_clean_events_partitioned_{run_tag}"

    _write_parquet_with_duckdb(events_path, result.events)
    _write_partitioned_events(partitioned_dir, result.events)
    shutil.copyfile(events_path, latest_events_path)
    _write_json(availability_path, result.feature_availability)
    _write_json(latest_availability_path, result.feature_availability)
    _write_json(baseline_path, result.baseline_metrics)
    _write_json(latest_baseline_path, result.baseline_metrics)
    paths = {
        "events_parquet": str(events_path),
        "events_parquet_latest": str(latest_events_path),
        "feature_availability_json": str(availability_path),
        "feature_availability_json_latest": str(latest_availability_path),
        "baseline_lane_a_json": str(baseline_path),
        "baseline_lane_a_json_latest": str(latest_baseline_path),
        "events_partitioned_dir": str(partitioned_dir),
    }
    if shard_manifest is not None:
        manifest_path = out_dir / f"operator_clean_shard_manifest_{run_tag}.json"
        latest_manifest_path = out_dir / "operator_clean_shard_manifest_latest.json"
        _write_json(manifest_path, shard_manifest)
        _write_json(latest_manifest_path, shard_manifest)
        paths["shard_manifest_json"] = str(manifest_path)
        paths["shard_manifest_json_latest"] = str(latest_manifest_path)
    return paths


def build_and_export_compact_replay(
    *,
    db_path: str | Path,
    start_date: str | None = None,
    end_date: str | None = None,
    symbols: str | Sequence[str] | None = None,
    horizon_bars: int = 4,
    embargo_bars: int = 0,
    output_dir: str | Path = "artifacts/research/compact_replay",
    tag: str | None = None,
    shard_by: str | None = "auto",
    continue_on_error: bool = True,
) -> dict[str, Any]:
    shard_mode = str(shard_by or "auto").strip().lower()
    if shard_mode not in {"auto", "none", "session_date"}:
        raise ValueError(f"unsupported shard_by={shard_by!r}")

    shard_manifest: dict[str, Any] | None = None
    session_dates: list[date] = []
    if shard_mode != "none":
        session_dates = discover_available_session_dates(
            db_path=db_path,
            start_date=start_date,
            end_date=end_date,
            symbols=symbols,
        )

    sharding_enabled = shard_mode == "session_date" or (shard_mode == "auto" and len(session_dates) > 1)
    if sharding_enabled:
        shard_entries: list[dict[str, Any]] = []
        shard_events: list[pd.DataFrame] = []

        for session_date in session_dates:
            started = perf_counter()
            entry: dict[str, Any] = {
                "session_date": str(session_date),
                "status": "pending",
            }
            try:
                frame = build_operator_clean_training_frame(
                    db_path=db_path,
                    start_date=session_date,
                    end_date=session_date,
                    symbols=symbols,
                    horizon_bars=horizon_bars,
                )
                result = build_compact_replay_from_frame(
                    frame,
                    horizon_bars=horizon_bars,
                    embargo_bars=embargo_bars,
                )
                row_count = int(len(result.events))
                entry.update(
                    {
                        "status": "ok" if row_count > 0 else "empty",
                        "rows": row_count,
                        "symbols": sorted({str(s) for s in result.events.get("symbol", pd.Series(dtype=str)).dropna().unique()}),
                        "feature_registry_validation_ok": bool(result.feature_availability.get("feature_registry_validation", {}).get("ok", False)),
                        "forbidden_leak_scan_ok": bool(result.feature_availability.get("forbidden_leak_scan_ok", False)),
                        "invariants_ok": bool(result.feature_availability.get("data_invariants", {}).get("ok", False)),
                        **{
                            f"chosen_hit_rate_{tag}": result.baseline_metrics.get("overall", {}).get(f"chosen_hit_rate_{tag}")
                            for tag in TARGET_LADDER_TAGS
                        },
                    }
                )
                if row_count > 0:
                    shard_events.append(result.events)
            except Exception as exc:
                entry.update(
                    {
                        "status": "error",
                        "error_type": exc.__class__.__name__,
                        "error": str(exc),
                    }
                )
                if not continue_on_error:
                    entry["elapsed_sec"] = round(perf_counter() - started, 3)
                    shard_entries.append(entry)
                    raise
            entry["elapsed_sec"] = round(perf_counter() - started, 3)
            shard_entries.append(entry)

        if not shard_events:
            raise RuntimeError("sharded compact replay produced no successful event shards")

        events = _resequence_events(pd.concat(shard_events, ignore_index=True))
        feature_frame = events.reindex(columns=FEATURE_COLUMNS)
        feature_availability = feature_availability_report(events, feature_frame)
        feature_availability["data_invariants"] = data_invariant_report(events)
        feature_availability["sharding"] = {
            "enabled": True,
            "shard_by": "session_date",
            "session_dates_total": int(len(session_dates)),
            "successful_shards": int(sum(1 for item in shard_entries if item["status"] == "ok")),
            "empty_shards": int(sum(1 for item in shard_entries if item["status"] == "empty")),
            "failed_shards": int(sum(1 for item in shard_entries if item["status"] == "error")),
        }
        baseline_metrics = baseline_lane_metrics(events, embargo_bars=embargo_bars)
        result = CompactReplayResult(
            events=events,
            feature_availability=feature_availability,
            baseline_metrics=baseline_metrics,
        )
        failed_shards = int(sum(1 for item in shard_entries if item["status"] == "error"))
        status = "success" if failed_shards == 0 else "partial_success"
        shard_manifest = {
            "status": status,
            "sharding_enabled": True,
            "shard_by": "session_date",
            "continue_on_error": bool(continue_on_error),
            "requested_start_date": str(start_date) if start_date is not None else None,
            "requested_end_date": str(end_date) if end_date is not None else None,
            "resolved_session_dates": [str(value) for value in session_dates],
            "successful_shards": int(sum(1 for item in shard_entries if item["status"] == "ok")),
            "empty_shards": int(sum(1 for item in shard_entries if item["status"] == "empty")),
            "failed_shards": failed_shards,
            "total_rows": int(len(events)),
            "entries": shard_entries,
        }
    else:
        frame = build_operator_clean_training_frame(
            db_path=db_path,
            start_date=start_date,
            end_date=end_date,
            symbols=symbols,
            horizon_bars=horizon_bars,
        )
        result = build_compact_replay_from_frame(
            frame,
            horizon_bars=horizon_bars,
            embargo_bars=embargo_bars,
        )
        shard_manifest = {
            "status": "success",
            "sharding_enabled": False,
            "shard_by": "none",
            "continue_on_error": bool(continue_on_error),
            "requested_start_date": str(start_date) if start_date is not None else None,
            "requested_end_date": str(end_date) if end_date is not None else None,
            "resolved_session_dates": [str(value) for value in session_dates],
            "successful_shards": 1 if not result.events.empty else 0,
            "empty_shards": 0 if not result.events.empty else 1,
            "failed_shards": 0,
            "total_rows": int(len(result.events)),
            "entries": [
                {
                    "session_date": None,
                    "status": "ok" if not result.events.empty else "empty",
                    "rows": int(len(result.events)),
                    "elapsed_sec": None,
                }
            ],
        }

    paths = export_compact_replay(result, output_dir=output_dir, tag=tag, shard_manifest=shard_manifest)
    return {
        "paths": paths,
        "feature_availability": result.feature_availability,
        "baseline_metrics": result.baseline_metrics,
        "shard_manifest": shard_manifest,
    }
