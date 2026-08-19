from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from operator_clean.target_ladder import TARGET_LADDER, target_label_col


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return float(default)
    if not np.isfinite(out):
        return float(default)
    return float(out)


def _clamp(value: float, low: float, high: float) -> float:
    return float(max(float(low), min(float(high), float(value))))


def _truth_weight(row: pd.Series) -> float:
    source = str(row.get("source_truth_state") or "").upper().strip()
    pair = str(row.get("pair_truth_state") or "").upper().strip()
    freshness = str(row.get("freshness_class") or "").upper().strip()
    completeness = _safe_float(row.get("data_completeness_pct"), 100.0)

    source_w = {
        "CLEAN": 1.00,
        "MIXED": 0.62,
        "STALE": 0.45,
        "UNKNOWN": 0.50,
    }.get(source, 0.55)
    pair_w = {
        "PAIRED": 1.00,
        "PAIR_PARTIAL": 0.72,
        "PAIR_ONE_SIDED": 0.45,
        "PAIR_MISSING": 0.25,
    }.get(pair, 0.55)
    freshness_w = {
        "FRESH": 1.00,
        "WARM": 0.84,
        "AGING": 0.62,
        "STALE": 0.35,
    }.get(freshness, 0.85)
    complete_w = _clamp(completeness / 100.0, 0.30, 1.00)
    return _clamp(source_w * pair_w * freshness_w * complete_w, 0.05, 1.00)


def _contract_weight(row: pd.Series, side: str) -> float:
    side_l = str(side).lower()
    quality = _safe_float(row.get(f"{side_l}_contract_quality_score"), 50.0)
    spread = max(0.0, _safe_float(row.get(f"{side_l}_spread_pct"), 0.02))
    slip = max(0.0, _safe_float(row.get(f"{side_l}_slippage_budget_pct"), 0.01))
    entry_px = _safe_float(row.get(f"{side_l}_option_close"), 0.0)

    quality_w = _clamp(0.35 + 0.75 * (quality / 100.0), 0.35, 1.10)
    spread_w = _clamp(1.0 - (spread / 0.08), 0.30, 1.00)
    slip_w = _clamp(1.0 - (slip / 0.04), 0.35, 1.00)
    if entry_px <= 0.0:
        price_w = 0.20
    elif entry_px < 5.0:
        price_w = 0.58
    elif entry_px < 20.0:
        price_w = 0.84
    else:
        price_w = 1.00
    return _clamp(quality_w * spread_w * slip_w * price_w, 0.05, 1.15)


def _overlap_uniqueness(frame: pd.DataFrame, horizon_bars: int) -> pd.Series:
    if frame.empty or "event_ts" not in frame.columns:
        return pd.Series(1.0, index=frame.index, dtype=float)
    horizon_min = max(15.0, float(max(1, int(horizon_bars)) * 15))
    ordered = frame[["symbol", "event_ts"]].copy()
    ordered["symbol"] = ordered["symbol"].astype(str).str.upper()
    ordered["event_ts"] = pd.to_datetime(ordered["event_ts"], errors="coerce")
    ordered["_orig_idx"] = ordered.index
    ordered = ordered.sort_values(["symbol", "event_ts", "_orig_idx"])
    delta_min = ordered.groupby("symbol", sort=False)["event_ts"].diff().dt.total_seconds().div(60.0)
    raw = (delta_min / horizon_min).clip(lower=0.0, upper=1.0).fillna(1.0)
    weight = 0.55 + (0.45 * raw)
    out = pd.Series(weight.to_numpy(dtype=float), index=ordered["_orig_idx"].to_numpy())
    return out.reindex(frame.index).fillna(1.0).astype(float)


def _recency_weight(frame: pd.DataFrame) -> pd.Series:
    if frame.empty or "session_date" not in frame.columns:
        return pd.Series(1.0, index=frame.index, dtype=float)
    dates = pd.to_datetime(frame["session_date"], errors="coerce")
    if dates.isna().all():
        return pd.Series(1.0, index=frame.index, dtype=float)
    day_num = dates.dt.normalize().map(pd.Timestamp.toordinal).astype(float)
    lo = float(day_num.min())
    hi = float(day_num.max())
    if hi <= lo:
        return pd.Series(1.0, index=frame.index, dtype=float)
    return (0.65 + 0.35 * ((day_num - lo) / (hi - lo))).clip(0.65, 1.0).astype(float)


def _regime_balance_weight(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(1.0, index=frame.index, dtype=float)
    if "setup_label" in frame.columns:
        key = frame["setup_label"].astype(str).str.upper().str.strip().replace("", "UNKNOWN")
    else:
        key = frame.get("pair_truth_state", pd.Series("UNKNOWN", index=frame.index)).astype(str).str.upper().str.strip()
    counts = key.map(key.value_counts()).astype(float)
    raw = 1.0 / np.sqrt(counts.clip(lower=1.0))
    mean = float(raw.mean()) if len(raw) else 1.0
    if mean <= 0.0 or not np.isfinite(mean):
        return pd.Series(1.0, index=frame.index, dtype=float)
    return (raw / mean).clip(0.70, 1.30).astype(float)


def sample_weight_column(side: str, target_tag: str) -> str:
    side_txt = str(side or "").lower().strip()
    tag = str(target_tag or "").lower().strip().replace(".", "p")
    if not tag.endswith("x"):
        tag = f"{tag}x"
    return f"sample_weight_{side_txt}_{tag}"


def _positive_boost_for_tag(tag: str) -> float:
    return {
        "1p2x": 1.03,
        "1p3x": 1.06,
        "1p5x": 1.10,
        "1p7x": 1.17,
        "2p0x": 1.25,
    }.get(str(tag), 1.10)


def _negative_scale_for_tag(tag: str) -> float:
    return {
        "1p2x": 1.02,
        "1p3x": 1.01,
        "1p5x": 1.00,
        "1p7x": 0.97,
        "2p0x": 0.95,
    }.get(str(tag), 1.00)


def add_mechanics_sample_weights(frame: pd.DataFrame, *, horizon_bars: int = 4) -> pd.DataFrame:
    """Add side/target sample weights before XGBoost sees the rows.

    The weights intentionally down-rank noisy market truth instead of asking the
    model to learn around stale quotes, one-sided pairs, bad spreads, or highly
    overlapping event samples.
    """
    if frame.empty:
        out = frame.copy()
        for side in ("ce", "pe"):
            for tag, _ in TARGET_LADDER:
                out[f"sample_weight_{side}_{tag}"] = pd.Series(dtype=float)
        return out

    out = frame.copy()
    truth = out.apply(_truth_weight, axis=1).astype(float)
    uniqueness = _overlap_uniqueness(out, horizon_bars=horizon_bars)
    recency = _recency_weight(out)
    regime_balance = _regime_balance_weight(out)

    for side in ("CE", "PE"):
        side_l = side.lower()
        contract = out.apply(lambda row: _contract_weight(row, side), axis=1).astype(float)
        base = (truth * contract * uniqueness * recency * regime_balance).clip(0.03, 2.0)
        for tag, _ in TARGET_LADDER:
            label_col = target_label_col(side_l, tag)
            positive_boost = _positive_boost_for_tag(tag)
            negative_scale = _negative_scale_for_tag(tag)
            raw_label = out[label_col] if label_col in out.columns else pd.Series(0, index=out.index)
            label = pd.to_numeric(raw_label, errors="coerce").fillna(0).astype(int)
            target_w = np.where(label.to_numpy() == 1, positive_boost, negative_scale)
            out[sample_weight_column(side, tag)] = (base.to_numpy(dtype=float) * target_w).clip(0.03, 3.0)

    return out


def summarize_sample_weights(frame: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
    summary: dict[str, dict[str, float | int | None]] = {}
    for col in [c for c in frame.columns if str(c).startswith("sample_weight_")]:
        vals = pd.to_numeric(frame[col], errors="coerce").dropna()
        if vals.empty:
            summary[str(col)] = {"rows": 0, "mean": None, "p10": None, "p90": None}
        else:
            summary[str(col)] = {
                "rows": int(len(vals)),
                "mean": float(vals.mean()),
                "p10": float(vals.quantile(0.10)),
                "p90": float(vals.quantile(0.90)),
            }
    return summary
