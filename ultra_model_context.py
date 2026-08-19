#!/usr/bin/env python3
"""
Utilities for model-context metadata used by ultra-hybrid training and live guards.
"""

from __future__ import annotations

import os
import platform
from copy import deepcopy
from datetime import date as date_type
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import polars as pl

try:
    import duckdb  # type: ignore
except Exception:
    duckdb = None  # type: ignore


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _to_iso(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, datetime):
        return v.isoformat(sep=" ", timespec="seconds")
    if isinstance(v, date_type):
        return datetime.combine(v, datetime.min.time()).isoformat(sep=" ", timespec="seconds")
    s = str(v).strip()
    return s


def _parse_dt(v: Any) -> Optional[datetime]:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v
    if isinstance(v, date_type):
        return datetime.combine(v, datetime.min.time())
    s = str(v).strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        pass
    fmts = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d")
    for fmt in fmts:
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            continue
    return None


def _frame_bounds(df: pl.DataFrame, time_col: str) -> Tuple[str, str]:
    if not isinstance(df, pl.DataFrame) or df.is_empty() or time_col not in df.columns:
        return "", ""
    try:
        out = df.select(
            [
                pl.col(time_col).min().alias("_min"),
                pl.col(time_col).max().alias("_max"),
            ]
        ).row(0, named=True)
    except Exception:
        return "", ""
    return _to_iso(out.get("_min")), _to_iso(out.get("_max"))


def _bool_env(name: str, default: bool = False) -> bool:
    raw = str(os.getenv(name, "")).strip().lower()
    if not raw:
        return bool(default)
    return raw in {"1", "true", "yes", "on", "y"}


def _float_env(name: str, default: float = 0.0) -> float:
    raw = str(os.getenv(name, "")).strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except Exception:
        return float(default)


def _append_reason(reasons: List[str], item: str) -> None:
    text = str(item or "").strip()
    if text and text not in reasons:
        reasons.append(text)


def _calc_time_checks(
    train_end: str,
    val_start: str,
    val_end: str,
    test_start: str,
) -> Tuple[bool, bool, List[str]]:
    reasons: List[str] = []
    t_train_end = _parse_dt(train_end)
    t_val_start = _parse_dt(val_start)
    t_val_end = _parse_dt(val_end)
    t_test_start = _parse_dt(test_start)
    if not all([t_train_end, t_val_start, t_val_end, t_test_start]):
        _append_reason(reasons, "missing_split_timestamps")
        return False, False, reasons

    time_order_ok = bool(t_train_end <= t_val_start <= t_val_end <= t_test_start)
    if not time_order_ok:
        _append_reason(reasons, "time_order_invalid")

    # In multi-symbol time-ordered splits, boundary timestamps frequently match
    # (different symbols, same candle time). Treat boundary-touch as safe by
    # default; strict no-touch mode can be enabled via env when needed.
    strict_no_touch = _bool_env("ULTRA_CTX_STRICT_NO_TOUCH_SPLIT", False)
    if strict_no_touch:
        split_no_overlap = bool(t_train_end < t_val_start and t_val_end < t_test_start)
    else:
        split_no_overlap = bool(t_train_end <= t_val_start and t_val_end <= t_test_start)
    if not split_no_overlap:
        _append_reason(reasons, "split_overlap")
    return time_order_ok, split_no_overlap, reasons


def _hours_since(ts_text: str) -> float:
    dt = _parse_dt(ts_text)
    if dt is None:
        return 0.0
    return float(max(0.0, (datetime.now() - dt).total_seconds() / 3600.0))


def _default_notes() -> List[str]:
    raw = str(os.getenv("ULTRA_CTX_NOTES", "")).strip()
    if not raw:
        return []
    parts = [p.strip() for p in raw.split("||") if p.strip()]
    return parts[:8]


def build_training_context_from_bounds(
    *,
    run_id: str,
    run_type: str,
    segment_key: str,
    source: str,
    feature_mode: str,
    feature_count: int,
    time_col: str,
    raw_start: str,
    raw_end: str,
    pair_start: str,
    pair_end: str,
    train_start: str,
    train_end: str,
    val_start: str,
    val_end: str,
    test_start: str,
    test_end: str,
    rows: Optional[Dict[str, Any]] = None,
    notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    rows_payload = dict(rows or {})
    segment_u = str(segment_key or "").strip().upper()
    source_u = str(source or "").strip().upper()
    mode = str(feature_mode or "").strip().lower() or "full"

    env_net_issue = _bool_env("ULTRA_CTX_NET_ISSUE", False)
    env_eod_only = _bool_env("ULTRA_CTX_EOD_ONLY", False)
    env_intraday_only = _bool_env("ULTRA_CTX_INTRADAY_ONLY", False)
    env_leakage = _bool_env("ULTRA_CTX_LEAKAGE_SUSPECTED", False)
    env_known_gap = max(0.0, _float_env("ULTRA_CTX_KNOWN_GAP_HOURS", 0.0))
    stale_threshold_h = max(24.0, _float_env("ULTRA_CTX_STALE_TRAIN_HOURS", 168.0))

    auto_notes = list(notes or [])
    for n in _default_notes():
        _append_reason(auto_notes, n)

    time_order_ok, split_no_overlap, split_reasons = _calc_time_checks(
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        test_start=test_start,
    )
    for r in split_reasons:
        _append_reason(auto_notes, r)

    leakage_reasons: List[str] = []
    if env_leakage:
        _append_reason(leakage_reasons, "env_flag_ultra_ctx_leakage_suspected")
    if not time_order_ok:
        _append_reason(leakage_reasons, "time_order_invalid")
    if not split_no_overlap:
        _append_reason(leakage_reasons, "split_overlap_or_touch")
    leakage_suspected = bool(leakage_reasons)

    train_data_age_hours = _hours_since(pair_end or raw_end or test_end or val_end or train_end)
    known_gap_hours = float(max(env_known_gap, train_data_age_hours))
    stale_train_gap = bool(train_data_age_hours > stale_threshold_h)
    if stale_train_gap:
        _append_reason(auto_notes, f"train_data_age_gt_{int(stale_threshold_h)}h")

    mode_mismatch = bool(
        (segment_u.startswith("INTRADAY") and env_eod_only)
        or (segment_u.startswith("EOD") and env_intraday_only)
    )
    if mode_mismatch:
        _append_reason(auto_notes, "segment_mode_mismatch_with_env_flags")

    suggested_penalty = 0.0
    if leakage_suspected:
        suggested_penalty = max(suggested_penalty, 35.0)
    if env_net_issue:
        suggested_penalty += 8.0
    if stale_train_gap:
        stale_days = max(0.0, (train_data_age_hours - stale_threshold_h) / 24.0)
        suggested_penalty += min(20.0, stale_days * 2.0)
    if mode_mismatch:
        suggested_penalty += 12.0
    suggested_penalty = float(max(0.0, min(55.0, suggested_penalty)))
    if suggested_penalty >= 30.0:
        severity = "high"
    elif suggested_penalty >= 12.0:
        severity = "medium"
    elif suggested_penalty > 0.0:
        severity = "low"
    else:
        severity = "none"

    ctx = {
        "schema_version": "v1",
        "run_id": str(run_id or ""),
        "run_type": str(run_type or ""),
        "segment": segment_u,
        "source": source_u,
        "feature_mode": mode,
        "feature_count": int(max(0, feature_count)),
        "time_col": str(time_col or ""),
        "data_window": {
            "raw_start": str(raw_start or ""),
            "raw_end": str(raw_end or ""),
            "pair_start": str(pair_start or ""),
            "pair_end": str(pair_end or ""),
        },
        "split_window": {
            "train_start": str(train_start or ""),
            "train_end": str(train_end or ""),
            "val_start": str(val_start or ""),
            "val_end": str(val_end or ""),
            "test_start": str(test_start or ""),
            "test_end": str(test_end or ""),
        },
        "rows": rows_payload,
        "checks": {
            "time_order_ok": bool(time_order_ok),
            "split_no_overlap": bool(split_no_overlap),
            "leakage_suspected": bool(leakage_suspected),
            "leakage_reasons": leakage_reasons,
        },
        "flags": {
            "net_issue": bool(env_net_issue),
            "eod_only_training": bool(env_eod_only),
            "intraday_only_training": bool(env_intraday_only),
            "mode_mismatch": bool(mode_mismatch),
            "stale_train_gap": bool(stale_train_gap),
            "leakage_suspected": bool(leakage_suspected),
        },
        "quality": {
            "train_data_age_hours": round(float(train_data_age_hours), 3),
            "known_gap_hours": round(float(known_gap_hours), 3),
            "stale_threshold_hours": round(float(stale_threshold_h), 3),
            "network_issue_flag": bool(env_net_issue),
        },
        "penalty_recommendation": {
            "suggested_penalty_pct": round(float(suggested_penalty), 3),
            "severity": severity,
        },
        "notes": auto_notes[:12],
        "env_snapshot": {
            "duckdb_version": str(getattr(duckdb, "__version__", "")) if duckdb is not None else "",
            "python_version": str(platform.python_version()),
            "platform": str(platform.platform()),
        },
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
    }
    return ctx


def build_training_context(
    *,
    run_id: str,
    run_type: str,
    segment_key: str,
    source: str,
    feature_mode: str,
    feature_count: int,
    time_col: str,
    df_raw: pl.DataFrame,
    df_pair: pl.DataFrame,
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    rows: Optional[Dict[str, Any]] = None,
    notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    raw_start, raw_end = _frame_bounds(df_raw, time_col)
    pair_start, pair_end = _frame_bounds(df_pair, time_col)
    train_start, train_end = _frame_bounds(train_df, time_col)
    val_start, val_end = _frame_bounds(val_df, time_col)
    test_start, test_end = _frame_bounds(test_df, time_col)
    return build_training_context_from_bounds(
        run_id=run_id,
        run_type=run_type,
        segment_key=segment_key,
        source=source,
        feature_mode=feature_mode,
        feature_count=feature_count,
        time_col=time_col,
        raw_start=raw_start,
        raw_end=raw_end,
        pair_start=pair_start,
        pair_end=pair_end,
        train_start=train_start,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        test_start=test_start,
        test_end=test_end,
        rows=rows,
        notes=notes,
    )


def attach_training_context(
    meta: Dict[str, Any],
    context: Dict[str, Any],
    *,
    keep_history: int = 20,
) -> Dict[str, Any]:
    out = dict(meta or {})
    ctx = deepcopy(dict(context or {}))
    history = list(out.get("training_context_history") or [])
    history.append(deepcopy(ctx))
    if keep_history > 0 and len(history) > keep_history:
        history = history[-int(keep_history) :]
    out["training_context"] = ctx
    out["training_context_history"] = history
    return out


def attach_manifest_run_log(
    manifest: Dict[str, Any],
    *,
    run_id: str,
    run_type: str,
    segment_contexts: Dict[str, Dict[str, Any]],
    keep_history: int = 40,
) -> Dict[str, Any]:
    out = dict(manifest or {})
    runs = list(out.get("training_runs") or [])
    compact_segments: Dict[str, Any] = {}
    for seg, ctx in (segment_contexts or {}).items():
        c = dict(ctx or {})
        compact_segments[str(seg)] = {
            "run_type": str(c.get("run_type", "")),
            "created_at": str(c.get("created_at", "")),
            "feature_mode": str(c.get("feature_mode", "")),
            "feature_count": int(c.get("feature_count", 0) or 0),
            "train_data_age_hours": float(
                ((c.get("quality", {}) or {}).get("train_data_age_hours", 0.0) or 0.0)
            ),
            "leakage_suspected": bool(
                ((c.get("flags", {}) or {}).get("leakage_suspected", False))
            ),
            "suggested_penalty_pct": float(
                ((c.get("penalty_recommendation", {}) or {}).get("suggested_penalty_pct", 0.0) or 0.0)
            ),
        }
    runs.append(
        {
            "run_id": str(run_id or ""),
            "run_type": str(run_type or ""),
            "created_at": _now_iso(),
            "segments": compact_segments,
        }
    )
    if keep_history > 0 and len(runs) > keep_history:
        runs = runs[-int(keep_history) :]
    out["training_runs"] = runs
    out["latest_training_run_id"] = str(run_id or "")
    out["latest_training_run_type"] = str(run_type or "")
    return out
