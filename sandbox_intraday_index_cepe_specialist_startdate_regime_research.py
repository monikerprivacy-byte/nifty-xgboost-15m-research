#!/usr/bin/env python3
"""
Start-date and regime-gating research for the index CE/PE specialist lane.

Purpose:
- Scan trimmed chronology windows after the CE/PE event-overlay repair.
- Compare full-history vs post-emergence windows.
- Check whether market-state gating improves side coverage and buyer outcomes.

Research only: no deployment / manifest overwrite / live runtime changes.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import sandbox_intraday_index_cepe_specialist_replay as replay
import sandbox_intraday_index_cepe_specialist_tuner as tuner
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

STATE_SETS: List[Tuple[str, Optional[Sequence[str]]]] = [
    ("ALL", None),
    ("BEAR", ["BEAR"]),
    ("BEAR_NEUTRAL", ["BEAR", "NEUTRAL"]),
]


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        fv = float(v)
    except Exception:
        return None
    if not np.isfinite(fv):
        return None
    return float(fv)


def _round(v: Any, digits: int = 4) -> Any:
    fv = _safe_float(v)
    if fv is None:
        return None
    return round(float(fv), digits)


def _default_start_dates(frame: pd.DataFrame) -> List[Optional[str]]:
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    daily = (
        df.groupby("date", as_index=False)
        .agg(
            rows=("date", "size"),
            ce_pos=("y_ce_1p5x", lambda s: int(pd.to_numeric(s, errors="coerce").fillna(0).sum())),
            pe_pos=("y_pe_1p5x", lambda s: int(pd.to_numeric(s, errors="coerce").fillna(0).sum())),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    starts: List[Optional[str]] = [None]
    for row in daily.itertuples(index=False):
        if int(row.ce_pos) > 0:
            starts.append(str(row.date))
    return starts


def _filter_frame(
    frame: pd.DataFrame,
    *,
    start_date: Optional[str],
    states: Optional[Sequence[str]],
) -> pd.DataFrame:
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.date
    if start_date:
        start = pd.Timestamp(start_date).date()
        out = out.loc[out["date"] >= start].copy()
    if states:
        state_set = {str(x).upper() for x in states}
        out = out.loc[out["market_state"].astype(str).str.upper().isin(state_set)].copy()
    return out.reset_index(drop=True)


def _split_filtered(frame: pd.DataFrame, holdout_days: int) -> Dict[str, Any]:
    dates = sorted(pd.Series(frame["date"]).drop_duplicates().tolist())
    if len(dates) < int(holdout_days) + 2:
        raise RuntimeError(f"insufficient unique dates for holdout={holdout_days}; found={len(dates)}")
    holdout_dates = dates[-int(holdout_days):]
    holdout_start = holdout_dates[0]
    train_pool_df = frame.loc[frame["date"] < holdout_start].copy().reset_index(drop=True)
    test_df = frame.loc[frame["date"].isin(holdout_dates)].copy().reset_index(drop=True)
    if train_pool_df.empty or test_df.empty:
        raise RuntimeError("invalid filtered split")
    return {
        "train_pool_df": train_pool_df,
        "test_df": test_df,
        "holdout_dates": [str(x) for x in holdout_dates],
    }


def _frame_stats(frame: pd.DataFrame) -> Dict[str, Any]:
    if frame.empty:
        return {"rows": 0, "unique_dates": 0, "ce_pos": 0, "pe_pos": 0, "labels": {}, "states": {}}
    return jsonify(
        {
            "rows": int(len(frame)),
            "unique_dates": int(pd.Series(frame["date"]).nunique()),
            "ce_pos": int(pd.to_numeric(frame["y_ce_1p5x"], errors="coerce").fillna(0).sum()),
            "pe_pos": int(pd.to_numeric(frame["y_pe_1p5x"], errors="coerce").fillna(0).sum()),
            "labels": {str(k): int(v) for k, v in frame["label"].astype(str).value_counts().to_dict().items()},
            "states": {str(k): int(v) for k, v in frame["market_state"].astype(str).value_counts().to_dict().items()},
        }
    )


def _result_score(summary: Dict[str, Any]) -> float:
    hit15 = _safe_float(summary.get("chosen_side_hit_1p5x")) or 0.0
    hit20 = _safe_float(summary.get("chosen_side_hit_2p0x")) or 0.0
    trades = _safe_float(summary.get("trades")) or 0.0
    side_counts = (summary.get("summary") or {}).get("selected_counts") or {}
    ce = float(side_counts.get("CE", 0) or 0)
    pe = float(side_counts.get("PE", 0) or 0)
    balanced = 1.0 if ce > 0 and pe > 0 else 0.0
    return (hit15 * 100.0) + (hit20 * 20.0) + min(trades, 100.0) * 0.05 + balanced * 3.0


def _scenario_name(start_date: Optional[str], state_name: str) -> str:
    prefix = f"start_{start_date}" if start_date else "full"
    return f"{prefix}__states_{state_name.lower()}"


def _evaluate_variant(
    split: Dict[str, Any],
    variant_name: str,
) -> Dict[str, Any]:
    variant = tuner.SpecialistVariant(
        name=str(variant_name),
        feature_cols=list(tuner.FEATURE_VARIANTS[str(variant_name)]),
    )
    tune_payload = tuner._train_variant(split, variant)
    replay_payload = replay._run_variant_replay(split, variant)
    result: Dict[str, Any] = {
        "variant": str(variant_name),
        "tuner_error": tune_payload.get("error"),
        "replay_error": replay_payload.get("error"),
    }
    if tune_payload.get("error"):
        result["tuner_coverage"] = tune_payload.get("coverage_guard")
    else:
        result["tuner"] = tune_payload.get("router_side_thresholds")
        result["tuner_coverage"] = tune_payload.get("coverage_guard")
    if replay_payload.get("error"):
        result["replay_coverage"] = replay_payload.get("coverage")
    else:
        policy = (replay_payload.get("policies") or {}).get("side_thresholds") or {}
        result["replay"] = policy
        result["replay_coverage"] = replay_payload.get("coverage")
        result["score"] = _round(_result_score(policy), 4)
        counts = (policy.get("summary") or {}).get("selected_counts") or {}
        result["side_balance_ok"] = bool((counts.get("CE", 0) or 0) > 0 and (counts.get("PE", 0) or 0) > 0)
    return jsonify(result)


def _best_replay(results: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    valid = [item for item in results if item.get("replay") and not item.get("replay_error")]
    if not valid:
        return None
    return max(valid, key=lambda item: (_safe_float(item.get("score")) or -1e9))


def run_research(
    *,
    scope: str,
    holdouts: Sequence[int],
    variants: Sequence[str],
    start_dates: Sequence[Optional[str]],
) -> Dict[str, Any]:
    bundle = tuner._build_event_frame_bundle(holdout_days=max(int(h) for h in holdouts), scope=str(scope))
    base = bundle["frame"].copy()
    base["date"] = pd.to_datetime(base["date"]).dt.date

    scenarios: List[Dict[str, Any]] = []
    best_by_holdout: Dict[str, List[Dict[str, Any]]] = {str(int(h)): [] for h in holdouts}

    for start_date in start_dates:
        for state_name, states in STATE_SETS:
            filtered = _filter_frame(base, start_date=start_date, states=states)
            scenario: Dict[str, Any] = {
                "scenario": _scenario_name(start_date, state_name),
                "start_date": start_date,
                "states": list(states) if states else [],
                "frame": _frame_stats(filtered),
                "holdouts": [],
            }
            for holdout in holdouts:
                holdout_payload: Dict[str, Any] = {"holdout_days": int(holdout)}
                try:
                    split = _split_filtered(filtered, int(holdout))
                except Exception as exc:
                    holdout_payload["error"] = str(exc)
                    scenario["holdouts"].append(jsonify(holdout_payload))
                    continue
                holdout_payload["holdout_dates"] = split["holdout_dates"]
                variant_results = [_evaluate_variant(split, name) for name in variants]
                holdout_payload["variants"] = variant_results
                holdout_payload["best_replay"] = _best_replay(variant_results)
                scenario["holdouts"].append(jsonify(holdout_payload))
                best = holdout_payload.get("best_replay")
                if best:
                    best_by_holdout[str(int(holdout))].append(
                        jsonify(
                            {
                                "scenario": scenario["scenario"],
                                "start_date": start_date,
                                "states": list(states) if states else [],
                                "frame": scenario["frame"],
                                "holdout_days": int(holdout),
                                "holdout_dates": split["holdout_dates"],
                                "best_replay": best,
                            }
                        )
                    )
            scenarios.append(jsonify(scenario))

    ranked_best: Dict[str, List[Dict[str, Any]]] = {}
    for holdout_key, items in best_by_holdout.items():
        ranked_best[holdout_key] = sorted(
            items,
            key=lambda item: (_safe_float(((item.get("best_replay") or {}).get("score"))) or -1e9),
            reverse=True,
        )[:8]

    return jsonify(
        {
            "generated_at": _now_iso(),
            "scope": str(scope),
            "holdouts": [int(h) for h in holdouts],
            "variants": [str(v) for v in variants],
            "start_dates": [str(x) if x is not None else None for x in start_dates],
            "base_frame": _frame_stats(base),
            "scenarios": scenarios,
            "best_by_holdout": ranked_best,
        }
    )


def _format_best(best_items: Sequence[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    for item in best_items:
        replay_best = item.get("best_replay") or {}
        summary = replay_best.get("replay") or {}
        counts = (summary.get("summary") or {}).get("selected_counts") or {}
        start_label = item.get("start_date") or "FULL"
        state_label = ",".join(item.get("states") or []) or "ALL"
        lines.append(
            "- `{scenario}` start=`{start}` states=`{states}` variant=`{variant}` trades=`{trades}` "
            "1.5x=`{hit15}` 2.0x=`{hit20}` score=`{score}` sides=`CE {ce} / PE {pe}`".format(
                scenario=item.get("scenario"),
                start=start_label,
                states=state_label,
                variant=replay_best.get("variant"),
                trades=summary.get("trades"),
                hit15=roundish(summary.get("chosen_side_hit_1p5x")),
                hit20=roundish(summary.get("chosen_side_hit_2p0x")),
                score=roundish(replay_best.get("score")),
                ce=int(counts.get("CE", 0) or 0),
                pe=int(counts.get("PE", 0) or 0),
            )
        )
    return lines


def write_reports(result: Dict[str, Any]) -> Dict[str, str]:
    ts = _now_ts()
    json_path = LOGS_DIR / f"sandbox_intraday_index_cepe_specialist_startdate_regime_research_{ts}.json"
    md_path = LOGS_DIR / f"sandbox_intraday_index_cepe_specialist_startdate_regime_research_{ts}.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines: List[str] = [
        "# Index CE/PE Specialist Start-Date / Regime Gating Research",
        "",
        f"- Generated: `{result.get('generated_at')}`",
        f"- Scope: `{result.get('scope')}`",
        f"- Holdouts: `{result.get('holdouts')}`",
        f"- Variants: `{result.get('variants')}`",
        "",
        "## Base Frame",
        "",
        f"- Rows: `{((result.get('base_frame') or {}).get('rows'))}`",
        f"- Unique dates: `{((result.get('base_frame') or {}).get('unique_dates'))}`",
        f"- CE positives: `{((result.get('base_frame') or {}).get('ce_pos'))}`",
        f"- PE positives: `{((result.get('base_frame') or {}).get('pe_pos'))}`",
        f"- Labels: `{((result.get('base_frame') or {}).get('labels'))}`",
        f"- States: `{((result.get('base_frame') or {}).get('states'))}`",
        "",
        "## Best Replay By Holdout",
        "",
    ]
    for holdout_key, items in (result.get("best_by_holdout") or {}).items():
        lines.append(f"### Holdout `{holdout_key}`")
        lines.append("")
        if not items:
            lines.append("- No valid scenario")
        else:
            lines.extend(_format_best(items))
        lines.append("")

    lines.extend(["## Scenario Matrix", ""])
    for scenario in result.get("scenarios") or []:
        lines.append(f"### `{scenario.get('scenario')}`")
        lines.append("")
        frame = scenario.get("frame") or {}
        lines.append(
            f"- Frame: rows=`{frame.get('rows')}` dates=`{frame.get('unique_dates')}` "
            f"CE+=`{frame.get('ce_pos')}` PE+=`{frame.get('pe_pos')}` labels=`{frame.get('labels')}`"
        )
        for holdout in scenario.get("holdouts") or []:
            holdout_days = holdout.get("holdout_days")
            if holdout.get("error"):
                lines.append(f"- Holdout `{holdout_days}`: error=`{holdout.get('error')}`")
                continue
            best = holdout.get("best_replay") or {}
            replay_best = best.get("replay") or {}
            counts = (replay_best.get("summary") or {}).get("selected_counts") or {}
            lines.append(
                f"- Holdout `{holdout_days}` best=`{best.get('variant')}` dates=`{holdout.get('holdout_dates')}` "
                f"trades=`{replay_best.get('trades')}` 1.5x=`{roundish(replay_best.get('chosen_side_hit_1p5x'))}` "
                f"2.0x=`{roundish(replay_best.get('chosen_side_hit_2p0x'))}` sides=`CE {int(counts.get('CE', 0) or 0)} / PE {int(counts.get('PE', 0) or 0)}` "
                f"score=`{roundish(best.get('score'))}`"
            )
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": str(json_path), "md": str(md_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Index CE/PE specialist start-date / regime gating research")
    parser.add_argument("--scope", default="all_index", choices=["all_index", "nifty_only"])
    parser.add_argument("--holdouts", nargs="+", type=int, default=[2, 5])
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[
            "base_option_only",
            "base_plus_trend_geom",
            "base_plus_pressure",
            "base_plus_trend_pressure",
            "base_plus_trend_pressure_cepe",
        ],
    )
    parser.add_argument("--start-date", action="append", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = tuner._build_event_frame_bundle(holdout_days=max(int(h) for h in args.holdouts), scope=str(args.scope))["frame"].copy()
    start_dates = list(args.start_date) if args.start_date else _default_start_dates(base)
    result = run_research(
        scope=str(args.scope),
        holdouts=[int(x) for x in args.holdouts],
        variants=[str(x) for x in args.variants],
        start_dates=start_dates,
    )
    paths = write_reports(result)
    print(json.dumps({"result": result, "paths": paths}, indent=2))


if __name__ == "__main__":
    main()
