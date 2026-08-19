#!/usr/bin/env python3
"""
Validate replay-derived suppressors against actual buyer outcomes from archived dumps.

Scope:
- load suppressor candidates from ultra_negative_filter_replay_latest.json
- join deployed pair features onto actual selected dump rows on overlapping dates
- report real 1.5x / 2.0x / MAE tradeoffs where overlap exists

This is still research-only. No runtime changes.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import polars as pl

import analyze_live_index_modern_dump_replay as live_replay
import analyze_shadow_ultra_past_compare as past_compare
from analyze_session_normal_shadow_performance import (
    ContractEvent,
    _floor_15m,
    _in_session,
    _load_contract_maps_with_fallback,
    _parse_ist_dt,
    _safe_float,
)
from evaluate_ultra_full_current import _load_segment_dataset


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ARTIFACTS_DIR = ROOT / "artifacts" / "research"
SUPPRESSOR_LATEST = ARTIFACTS_DIR / "ultra_negative_filter_replay_latest.json"

SEGMENTS = ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M")


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_recommended_candidates() -> Dict[str, Dict[str, Any]]:
    payload = json.loads(SUPPRESSOR_LATEST.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, Any]] = {}
    for seg in payload.get("segments_inspected") or []:
        seg_payload = ((payload.get("segments") or {}).get(seg) or {})
        out[str(seg)] = {
            "single": ((seg_payload.get("best_single_filters") or [None])[0]),
            "combo": seg_payload.get("best_combo_filter"),
        }
    return out


def _feature_key(symbol: str, strike: float, expiry_date: str, ts: Any) -> Tuple[str, float, str, datetime]:
    if isinstance(expiry_date, pd.Timestamp):
        expiry_norm = expiry_date.date().isoformat()
    else:
        expiry_norm = str(expiry_date).strip()
        if " " in expiry_norm:
            expiry_norm = expiry_norm.split(" ", 1)[0]
    if isinstance(ts, pd.Timestamp):
        dt = ts.to_pydatetime()
    else:
        dt = ts
    if getattr(dt, "tzinfo", None) is not None:
        dt = dt.replace(tzinfo=None)
    return (
        str(symbol).upper().strip(),
        float(strike),
        expiry_norm,
        _floor_15m(dt),
    )


def _feature_frame(seg_key: str, required_features: Sequence[str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    ds = _load_segment_dataset(seg_key)
    feature_cols = list(dict.fromkeys(feat for feat in required_features if feat in ds["df_pair"].columns))
    pair = ds["df_pair"].select(
        [c for c in ("symbol", "strike", "expiry_date", "ts") if c in ds["df_pair"].columns] + feature_cols
    ).to_pandas()
    if pair.empty:
        return pair, {"rows": 0, "feature_rows": 0}
    pair["join_key"] = [
        _feature_key(row.symbol, float(row.strike), str(row.expiry_date), row.ts)
        for row in pair.itertuples(index=False)
    ]
    pair = pair.drop_duplicates(subset=["join_key"], keep="last").copy()
    coverage = {
        "rows": int(len(ds["df_pair"])),
        "feature_rows": int(len(pair)),
        "min_ts": str(ds["df_pair"].select(pl.col("ts").min()).item()),
        "max_ts": str(ds["df_pair"].select(pl.col("ts").max()).item()),
        "symbols": [str(s).upper().strip() for s in (ds["seg_meta"].get("symbols") or []) if str(s).strip()],
    }
    return pair, coverage


def _scan_selected_dump_rows(
    files: Iterable[Path],
    session_date: str,
    symbols: Sequence[str],
) -> Tuple[Dict[Any, ContractEvent], Dict[Any, Dict[str, Any]]]:
    allowed_symbols = {str(s).upper().strip() for s in symbols}
    events: Dict[Any, ContractEvent] = {}
    meta: Dict[Any, Dict[str, Any]] = {}
    for path in files:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                dt = _parse_ist_dt(row.get("ts_iso"))
                if not _in_session(dt, session_date):
                    continue
                symbol = str(row.get("symbol") or "").upper().strip()
                if symbol not in allowed_symbols:
                    continue
                option_type = str(row.get("option_type") or row.get("side") or "").upper().strip()
                selected_side = str(
                    row.get("selected_side")
                    or row.get("side")
                    or row.get("option_type")
                    or ""
                ).upper().strip()
                if option_type not in {"CE", "PE"} or option_type != selected_side:
                    continue
                expiry_date = str(row.get("expiry_date") or "").strip()
                strike = _safe_float(row.get("strike"))
                price = _safe_float(row.get("contract_ltp") or row.get("current_price"))
                confidence = _safe_float(row.get("confidence_pct"))
                if not expiry_date or strike is None or price is None or price <= 0.0 or confidence is None:
                    continue
                dedupe_key = live_replay._record_key(symbol, option_type, float(strike), expiry_date, dt)
                if dedupe_key in events:
                    continue
                events[dedupe_key] = ContractEvent(
                    symbol=symbol,
                    option_type=option_type,
                    expiry_date=expiry_date,
                    strike=float(strike),
                    entry_dt=dt,
                    entry_price=float(price),
                    confidence_pct=float(confidence),
                    is_allowed=bool(row.get("is_allowed", False)),
                )
                meta[dedupe_key] = {
                    "selection_confidence_pct": _safe_float(row.get("selection_confidence_pct")),
                    "selected_prob_pct": _safe_float(row.get("selected_prob_pct")),
                    "selected_side": selected_side,
                    "selection_status": row.get("selection_status"),
                    "switch_reason": row.get("switch_reason"),
                    "trade": row.get("trade"),
                    "block_reason": row.get("block_reason"),
                    "entry_block_reason": row.get("entry_block_reason"),
                    "signal_age_sec": _safe_float(row.get("signal_age_sec")),
                    "signal_refresh_age_sec": _safe_float(row.get("signal_refresh_age_sec")),
                    "signal_origin_age_sec": _safe_float(row.get("signal_origin_age_sec")),
                    "signal_anchor_age_sec": _safe_float(row.get("signal_anchor_age_sec")),
                    "feed_quality_grade": row.get("feed_quality_grade"),
                    "auto_quality_pass": row.get("auto_quality_pass"),
                    "same_contract_refresh_count": row.get("same_contract_refresh_count"),
                    "ts_iso": row.get("ts_iso"),
                }
    return events, meta


def _actual_dump_frame(seg_key: str, symbols: Sequence[str], pair_coverage: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    max_ts = str(pair_coverage.get("max_ts") or "")
    max_date = max_ts[:10] if max_ts else ""
    grouped = {date: files for date, files in past_compare._iter_dump_files().items() if (not max_date or date <= max_date)}
    rows: List[Dict[str, Any]] = []
    coverage: Dict[str, Any] = {"dates_considered": sorted(grouped), "session_coverage": {}}
    for session_date, files in sorted(grouped.items()):
        try:
            contract_map, _by_sem, db_source = _load_contract_maps_with_fallback(
                live_replay.DB_PATH,
                session_date,
                live_replay.SHADOW_DB_PATH,
            )
        except Exception as exc:
            coverage["session_coverage"][session_date] = {"status": "db_error", "error": f"{type(exc).__name__}: {exc}"}
            continue
        if not contract_map:
            coverage["session_coverage"][session_date] = {"status": "empty_contract_map", "db_source": db_source}
            continue
        events, meta = _scan_selected_dump_rows(files, session_date, symbols)
        actual_records = live_replay._records_with_actual_meta(
            live_replay._evaluate_model_events_rich(contract_map, events.values()),
            meta,
            session_date=session_date,
        )
        coverage["session_coverage"][session_date] = {
            "status": "covered",
            "db_source": db_source,
            "dump_files": int(len(files)),
            "actual_records": int(len(actual_records)),
        }
        rows.extend(actual_records)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, coverage
    frame["entry_dt_parsed"] = pd.to_datetime(frame["entry_dt"], errors="coerce")
    frame["join_key"] = [
        _feature_key(row.symbol, float(row.strike), str(row.expiry_date), row.entry_dt_parsed)
        for row in frame.itertuples(index=False)
    ]
    return frame, coverage


def _apply_rule(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    parts = str(rule).split()
    if len(parts) != 3:
        return frame.iloc[0:0].copy()
    feature, op, threshold_txt = parts
    vals = pd.to_numeric(frame.get(feature), errors="coerce")
    try:
        threshold = float(threshold_txt)
    except Exception:
        return frame.iloc[0:0].copy()
    if op == "<=":
        mask = vals.notna() & (vals <= threshold)
    elif op == ">=":
        mask = vals.notna() & (vals >= threshold)
    else:
        return frame.iloc[0:0].copy()
    return frame.loc[mask].copy()


def _summary(frame: pd.DataFrame) -> Dict[str, Any]:
    records = frame.to_dict(orient="records")
    return live_replay._summarize_selected(records)


def _segment_validation(seg_key: str, suppressors: Dict[str, Any]) -> Dict[str, Any]:
    single = suppressors.get("single") or {}
    combo = suppressors.get("combo") or {}
    required_features = []
    if single:
        required_features.append(str(single.get("feature") or ""))
    for rule in combo.get("rules") or []:
        required_features.append(str(rule).split()[0])
    required_features = [x for x in required_features if x]

    pair_frame, pair_coverage = _feature_frame(seg_key, required_features)
    actual_frame, dump_coverage = _actual_dump_frame(seg_key, pair_coverage.get("symbols") or [], pair_coverage)
    if actual_frame.empty or pair_frame.empty:
        return {
            "segment": seg_key,
            "pair_coverage": pair_coverage,
            "dump_coverage": dump_coverage,
            "join_coverage": {"actual_rows": int(len(actual_frame)), "joined_rows": 0, "join_rate_pct": 0.0},
            "baseline_actual": {},
            "single_candidate": single,
            "single_validation": {},
            "combo_candidate": combo,
            "combo_validation": {},
            "key_findings": ["No overlap between actual dump-selected rows and available feature rows."],
        }

    merged = actual_frame.merge(pair_frame, how="inner", on="join_key", suffixes=("_actual", ""))
    join_cov = {
        "actual_rows": int(len(actual_frame)),
        "joined_rows": int(len(merged)),
        "join_rate_pct": round((len(merged) * 100.0 / max(1, len(actual_frame))), 2),
    }

    baseline = _summary(merged) if not merged.empty else {}
    single_valid = {}
    combo_valid = {}

    if single and not merged.empty:
        single_rule = f"{single.get('feature')} {single.get('rule')} {single.get('threshold')}"
        single_subset = _apply_rule(merged, single_rule)
        single_valid = {
            "rule": single_rule,
            "summary": _summary(single_subset) if not single_subset.empty else {},
            "rows_kept_pct": round((len(single_subset) * 100.0 / max(1, len(merged))), 2),
        }

    if combo and not merged.empty:
        combo_subset = merged.copy()
        for rule in combo.get("rules") or []:
            combo_subset = _apply_rule(combo_subset, str(rule))
        combo_valid = {
            "rules": list(combo.get("rules") or []),
            "summary": _summary(combo_subset) if not combo_subset.empty else {},
            "rows_kept_pct": round((len(combo_subset) * 100.0 / max(1, len(merged))), 2),
        }

    findings: List[str] = []
    if join_cov["joined_rows"] == 0:
        findings.append("No overlap between actual dump-selected rows and available feature rows.")
    else:
        findings.append(
            f"Actual dump join coverage is `{join_cov['joined_rows']} / {join_cov['actual_rows']}` rows "
            f"(`{join_cov['join_rate_pct']}%`)."
        )
        if single_valid.get("summary"):
            findings.append(
                f"Single suppressor actual 1.5x is `{(single_valid['summary'] or {}).get('success_rate_1p5x')}` "
                f"vs baseline `{(baseline or {}).get('success_rate_1p5x')}`."
            )
        if combo_valid.get("summary"):
            findings.append(
                f"Combo suppressor actual 1.5x is `{(combo_valid['summary'] or {}).get('success_rate_1p5x')}` "
                f"vs baseline `{(baseline or {}).get('success_rate_1p5x')}`."
            )

    return {
        "segment": seg_key,
        "pair_coverage": pair_coverage,
        "dump_coverage": dump_coverage,
        "join_coverage": join_cov,
        "baseline_actual": baseline,
        "single_candidate": single,
        "single_validation": single_valid,
        "combo_candidate": combo,
        "combo_validation": combo_valid,
        "key_findings": findings,
    }


def _render_metric_block(summary: Dict[str, Any]) -> str:
    if not summary:
        return "-"
    return (
        f"trades=`{summary.get('trades')}` "
        f"1.5x=`{summary.get('success_rate_1p5x')}` "
        f"2.0x=`{summary.get('success_rate_2p0x')}` "
        f"mins1.5=`{summary.get('median_minutes_to_1p5x')}` "
        f"mae1.5=`{summary.get('mae_before_1p5x_median_pct')}`"
    )


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    suppressors = _load_recommended_candidates()
    report: Dict[str, Any] = {
        "generated_at": _now_iso(),
        "scope": "ultra_suppressor_actual_buyer_validation",
        "source_suppressor_artifact": str(SUPPRESSOR_LATEST),
        "segments_inspected": list(SEGMENTS),
        "segments": {},
        "hard_lock": "Actual buyer validation uses archived dump-selected rows only where feature-row overlap exists.",
    }
    for seg in SEGMENTS:
        report["segments"][seg] = _segment_validation(seg, suppressors.get(seg, {}))

    ts = _now_ts()
    json_path = LOGS_DIR / f"ultra_suppressor_buyer_validation_{ts}.json"
    md_path = LOGS_DIR / f"ultra_suppressor_buyer_validation_{ts}.md"
    latest_json = ARTIFACTS_DIR / "ultra_suppressor_buyer_validation_latest.json"
    text = json.dumps(report, indent=2, ensure_ascii=True) + "\n"
    json_path.write_text(text, encoding="utf-8")
    latest_json.write_text(text, encoding="utf-8")

    lines: List[str] = []
    lines.append("# Ultra Suppressor Buyer Validation")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Source suppressor artifact: `{report.get('source_suppressor_artifact')}`")
    lines.append(f"- Hard lock: {report.get('hard_lock')}")
    lines.append("")
    for seg in report.get("segments_inspected") or []:
        payload = (report.get("segments") or {}).get(seg) or {}
        lines.append(f"## {seg}")
        jc = payload.get("join_coverage") or {}
        lines.append(
            f"- Join coverage: actual=`{jc.get('actual_rows')}` joined=`{jc.get('joined_rows')}` rate=`{jc.get('join_rate_pct')}`"
        )
        lines.append(f"- Baseline actual: {_render_metric_block(payload.get('baseline_actual') or {})}")
        single_valid = payload.get("single_validation") or {}
        combo_valid = payload.get("combo_validation") or {}
        lines.append(
            f"- Single `{single_valid.get('rule')}`: {_render_metric_block((single_valid.get('summary') or {}))} "
            f"rows_kept=`{single_valid.get('rows_kept_pct')}`"
        )
        lines.append(
            f"- Combo `{'; '.join(combo_valid.get('rules') or [])}`: {_render_metric_block((combo_valid.get('summary') or {}))} "
            f"rows_kept=`{combo_valid.get('rows_kept_pct')}`"
        )
        for item in payload.get("key_findings") or []:
            lines.append(f"- {item}")
        lines.append("")
    md_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print(str(json_path))


if __name__ == "__main__":
    main()
