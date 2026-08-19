#!/usr/bin/env python3
"""
Replay the live-index observer overlay across multiple snapshot sessions and rank branches.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

import observe_live_index_core_gate_overlay as overlay


ROOT = Path(__file__).resolve().parent
DEFAULT_SNAPSHOT_PATH = ROOT / "data" / "live_intraday_snapshots.jsonl"
DEFAULT_CONFIG_PATH = ROOT / "data" / "live_index_observer_overlay_config.json"
LOGS_DIR = ROOT / "logs"
ARTIFACTS_DIR = ROOT / "artifacts" / "research"
IST = ZoneInfo("Asia/Kolkata")


def _now_ist() -> datetime:
    return datetime.now(tz=IST)


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        fv = float(v)
    except Exception:
        return None
    if fv != fv:
        return None
    return float(fv)


def _median(values: Iterable[Optional[float]]) -> Optional[float]:
    nums = sorted(float(v) for v in values if v is not None)
    if not nums:
        return None
    return float(nums[len(nums) // 2])


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _discover_session_dates(snapshot_path: Path) -> List[str]:
    dates: Dict[str, int] = {}
    if not snapshot_path.exists():
        return []
    with snapshot_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            ts = row.get("ts_iso") or row.get("timestamp") or row.get("ts") or ""
            if isinstance(ts, str) and len(ts) >= 10:
                key = ts[:10]
                dates[key] = int(dates.get(key, 0) or 0) + 1
    return sorted(dates)


def _filter_dates(all_dates: List[str], include_dates: List[str], min_date: str, max_date: str) -> List[str]:
    if include_dates:
        wanted = set(include_dates)
        return [d for d in all_dates if d in wanted]
    out: List[str] = []
    for date_txt in all_dates:
        if min_date and date_txt < min_date:
            continue
        if max_date and date_txt > max_date:
            continue
        out.append(date_txt)
    return out


def _patch_overlay_paths(snapshot_path: Path, config_path: Path, work_dir: Path) -> Dict[str, Path]:
    backup = {
        "SNAPSHOT_LOG_PATH": overlay.SNAPSHOT_LOG_PATH,
        "CONFIG_PATH": overlay.CONFIG_PATH,
        "STATE_PATH": overlay.STATE_PATH,
        "EVENTS_LOG_PATH": overlay.EVENTS_LOG_PATH,
        "SUMMARY_JSON_PATH": overlay.SUMMARY_JSON_PATH,
        "SUMMARY_MD_PATH": overlay.SUMMARY_MD_PATH,
    }
    overlay.SNAPSHOT_LOG_PATH = snapshot_path
    overlay.CONFIG_PATH = config_path
    overlay.STATE_PATH = work_dir / "live_index_observer_overlay_state.json"
    overlay.EVENTS_LOG_PATH = work_dir / "live_index_observer_overlay_events.jsonl"
    overlay.SUMMARY_JSON_PATH = work_dir / "live_index_observer_overlay_summary.json"
    overlay.SUMMARY_MD_PATH = work_dir / "live_index_observer_overlay_summary.md"
    return backup


def _restore_overlay_paths(backup: Dict[str, Path]) -> None:
    overlay.SNAPSHOT_LOG_PATH = backup["SNAPSHOT_LOG_PATH"]
    overlay.CONFIG_PATH = backup["CONFIG_PATH"]
    overlay.STATE_PATH = backup["STATE_PATH"]
    overlay.EVENTS_LOG_PATH = backup["EVENTS_LOG_PATH"]
    overlay.SUMMARY_JSON_PATH = backup["SUMMARY_JSON_PATH"]
    overlay.SUMMARY_MD_PATH = backup["SUMMARY_MD_PATH"]


def _aggregate_branch_metrics(
    branches: List[str],
    session_results: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for branch_name in branches:
        trades: List[Dict[str, Any]] = []
        intents: List[Dict[str, Any]] = []
        sessions_seen = 0
        sessions_with_exec = 0
        for result in session_results:
            branch_payload = dict((result.get("summary", {}).get("branch_summaries") or {}).get(branch_name) or {})
            sessions_seen += 1
            if int(branch_payload.get("executed_trades") or 0) > 0:
                sessions_with_exec += 1
            state = dict(result.get("state") or {})
            trades.extend(
                x for x in list(state.get("closed_trades") or [])
                if str(x.get("branch_name") or "") == branch_name
            )
            intents.extend(
                x for x in list(state.get("intent_history") or [])
                if str(x.get("branch_name") or "") == branch_name
            )
        hit15 = sum(1 for x in trades if bool(x.get("hit_1p5x_raw", False)))
        hit20 = sum(1 for x in trades if bool(x.get("hit_2p0x_raw", False)))
        fill_minutes = [_safe_float(x.get("minutes_to_fill")) for x in trades]
        t1_minutes = [_safe_float(x.get("minutes_to_1p5x_raw")) for x in trades]
        mae15 = [_safe_float(x.get("mae_before_1p5x_raw_pct")) for x in trades]
        pnl = [_safe_float(x.get("final_pnl_points_net")) for x in trades]
        out[branch_name] = {
            "sessions_seen": int(sessions_seen),
            "sessions_with_exec": int(sessions_with_exec),
            "executed_trades": int(len(trades)),
            "intents_created": int(len(intents)),
            "intents_filled": int(sum(1 for x in intents if str(x.get("status") or "") == "FILLED")),
            "intents_expired_or_cancelled": int(sum(1 for x in intents if str(x.get("status") or "") in {"EXPIRED", "CANCELLED"})),
            "missed_fast_winner_count": int(sum(1 for x in intents if bool(x.get("missed_fast_winner", False)))),
            "hit_1p5x_trades": int(hit15),
            "hit_2p0x_trades": int(hit20),
            "hit_rate_1p5x": round(hit15 / max(1, len(trades)), 4) if trades else None,
            "hit_rate_2p0x": round(hit20 / max(1, len(trades)), 4) if trades else None,
            "median_minutes_to_fill": _median(fill_minutes),
            "median_minutes_to_1p5x_raw": _median(t1_minutes),
            "median_mae_before_1p5x_raw_pct": _median(mae15),
            "total_final_pnl_points_net": round(sum(float(x) for x in pnl if x is not None), 4) if pnl else 0.0,
            "avg_final_pnl_points_net": round(sum(float(x) for x in pnl if x is not None) / max(1, len(pnl)), 4) if pnl else None,
        }
    return out


def _rank_branches(branch_aggregate: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    ranked = sorted(
        (
            {
                "branch_name": branch_name,
                **payload,
            }
            for branch_name, payload in branch_aggregate.items()
        ),
        key=lambda x: (
            float(x.get("hit_rate_1p5x") if x.get("hit_rate_1p5x") is not None else -1.0),
            float(x.get("hit_rate_2p0x") if x.get("hit_rate_2p0x") is not None else -1.0),
            float(x.get("total_final_pnl_points_net") if x.get("total_final_pnl_points_net") is not None else -10**9),
            int(x.get("executed_trades") or 0),
            -float(x.get("median_mae_before_1p5x_raw_pct") if x.get("median_mae_before_1p5x_raw_pct") is not None else -10**9),
        ),
        reverse=True,
    )
    return ranked


def _markdown_report(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Live Index Observer Overlay Multi-Session Replay")
    lines.append("")
    lines.append(f"- Generated: `{payload.get('generated_at')}`")
    lines.append(f"- Config: `{payload.get('config_path')}`")
    lines.append(f"- Session Count: `{payload.get('session_count')}`")
    lines.append(f"- Snapshot Paths: `{len(list(payload.get('snapshot_paths') or []))}`")
    lines.append("")
    lines.append("## Branch Ranking")
    lines.append("")
    for idx, row in enumerate(list(payload.get("branch_ranking") or []), start=1):
        lines.append(
            f"{idx}. `{row.get('branch_name')}`: trades=`{row.get('executed_trades')}` "
            f"1.5x=`{row.get('hit_rate_1p5x')}` 2.0x=`{row.get('hit_rate_2p0x')}` "
            f"net_pnl_pts=`{row.get('total_final_pnl_points_net')}` "
            f"med_mae_before_1.5x=`{row.get('median_mae_before_1p5x_raw_pct')}` "
            f"missed_fast_winner=`{row.get('missed_fast_winner_count')}`"
        )
    lines.append("")
    lines.append("## Sessions")
    lines.append("")
    for result in list(payload.get("session_results") or []):
        lines.append(
            f"- `{result.get('session_date')}` from `{result.get('snapshot_path')}` "
            f"rows=`{result.get('processed_rows')}`"
        )
    lines.append("")
    lines.append("## Per-Session Branch Summaries")
    lines.append("")
    for result in list(payload.get("session_results") or []):
        lines.append(f"### {result.get('session_date')}")
        for branch_name, branch_payload in list((result.get("summary", {}).get("branch_summaries") or {}).items()):
            lines.append(
                f"- `{branch_name}`: trades=`{branch_payload.get('executed_trades')}` "
                f"1.5x=`{branch_payload.get('hit_rate_1p5x')}` 2.0x=`{branch_payload.get('hit_rate_2p0x')}` "
                f"net_pnl_pts=`{branch_payload.get('total_final_pnl_points_net')}` "
                f"missed_fast_winner=`{branch_payload.get('missed_fast_winner_count')}`"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def run_analysis(snapshot_paths: List[Path], config_path: Path, include_dates: List[str], min_date: str, max_date: str) -> Dict[str, Any]:
    cfg = overlay._load_config(config_path)
    branches = [str(x.get("name") or "") for x in list(cfg.get("branches") or []) if str(x.get("name") or "")]
    run_stamp = _now_ist().strftime("%Y%m%d_%H%M%S")
    tmp_root = ARTIFACTS_DIR / f"live_index_observer_overlay_replays_{run_stamp}"
    tmp_root.mkdir(parents=True, exist_ok=True)
    session_results: List[Dict[str, Any]] = []

    for snapshot_path in snapshot_paths:
        all_dates = _discover_session_dates(snapshot_path)
        target_dates = _filter_dates(all_dates, include_dates, min_date, max_date)
        for session_date in target_dates:
            work_dir = tmp_root / f"{snapshot_path.stem}_{session_date.replace('-', '')}"
            work_dir.mkdir(parents=True, exist_ok=True)
            backup = _patch_overlay_paths(snapshot_path.resolve(), config_path.resolve(), work_dir.resolve())
            try:
                result = overlay.run(
                    follow=False,
                    from_start=True,
                    session_date_filter=session_date,
                    reset_state=True,
                    max_rows=0,
                )
                summary = _read_json(work_dir / "live_index_observer_overlay_summary.json")
                state = _read_json(work_dir / "live_index_observer_overlay_state.json")
            finally:
                _restore_overlay_paths(backup)
            session_results.append(
                {
                    "snapshot_path": str(snapshot_path.resolve()),
                    "session_date": str(session_date),
                    "processed_rows": int(result.get("processed_rows") or 0),
                    "summary": summary,
                    "state": state,
                }
            )

    branch_aggregate = _aggregate_branch_metrics(branches, session_results)
    branch_ranking = _rank_branches(branch_aggregate)
    return {
        "generated_at": _now_ist().isoformat(),
        "task": "Replay observer overlay branches across multiple snapshot sessions and rank them.",
        "config_path": str(config_path.resolve()),
        "snapshot_paths": [str(p.resolve()) for p in snapshot_paths],
        "session_count": int(len(session_results)),
        "session_results": session_results,
        "branch_aggregate": branch_aggregate,
        "branch_ranking": branch_ranking,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay the live-index observer overlay across multiple sessions.")
    parser.add_argument("--snapshot-path", action="append", default=[], help="Optional snapshot JSONL path. Repeatable.")
    parser.add_argument("--config-path", default=str(DEFAULT_CONFIG_PATH), help="Observer config path.")
    parser.add_argument("--session-date", action="append", default=[], help="Optional YYYY-MM-DD session date filter. Repeatable.")
    parser.add_argument("--min-date", default="2026-03-17", help="Minimum session date for auto-discovery.")
    parser.add_argument("--max-date", default="", help="Maximum session date for auto-discovery.")
    args = parser.parse_args()

    snapshot_paths = [Path(x).expanduser() for x in list(args.snapshot_path or [])] or [DEFAULT_SNAPSHOT_PATH]
    config_path = Path(str(args.config_path)).expanduser()
    payload = run_analysis(
        snapshot_paths=snapshot_paths,
        config_path=config_path,
        include_dates=[str(x).strip() for x in list(args.session_date or []) if str(x).strip()],
        min_date=str(args.min_date or "").strip(),
        max_date=str(args.max_date or "").strip(),
    )

    stamp = _now_ist().strftime("%Y%m%d_%H%M%S")
    json_path = LOGS_DIR / f"live_index_observer_overlay_replay_compare_{stamp}.json"
    md_path = LOGS_DIR / f"live_index_observer_overlay_replay_compare_{stamp}.md"
    latest_path = ARTIFACTS_DIR / "live_index_observer_overlay_replay_compare_latest.json"
    _write_json(json_path, payload)
    md_path.write_text(_markdown_report(payload), encoding="utf-8")
    _write_json(latest_path, payload)
    print(
        json.dumps(
            {
                "session_count": payload["session_count"],
                "json_report": str(json_path),
                "md_report": str(md_path),
                "latest_artifact": str(latest_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
