#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

import sandbox_router_specialist_rollback_compare as router
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
DEFAULT_PROFILE_PATH = (
    ROOT / "models" / "ultra_hybrid_research_special" / "router_specialist_profile_shadow_core_eod_4.json"
)
METRIC_KEYS: Sequence[str] = (
    "selected",
    "signal_rate",
    "no_trade_rate",
    "chosen_side_accuracy",
    "chosen_side_hit_rate_1p3x",
    "chosen_side_hit_rate_1p5x",
    "chosen_side_hit_rate_2p0x",
    "chosen_side_median_minutes_to_1p5x",
    "chosen_side_mae_before_1p5x_median_pct",
    "objective_score",
)
CANDIDATES: Sequence[str] = (
    "baseline_current_like",
    "shadow_index_upgrade_like",
    "research_broad_best",
    "router_specialist",
)
DATASETS: Sequence[str] = (
    "index_nifty_only",
    "index_all",
    "stocks_balanced_ge3",
    "stocks_all",
)


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _candidate_delta(new: Dict[str, Any], old: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in METRIC_KEYS:
        av = new.get(key)
        bv = old.get(key)
        if av is None or bv is None:
            out[key] = None
        else:
            out[key] = roundish(float(av) - float(bv))
    return jsonify(out)


def _candidate_block(full: Dict[str, Any], core: Dict[str, Any]) -> Dict[str, Any]:
    return jsonify(
        {
            "full_profile": {k: full.get(k) for k in METRIC_KEYS},
            "core_profile": {k: core.get(k) for k in METRIC_KEYS},
            "core_minus_full": _candidate_delta(core, full),
        }
    )


def build_report(*, db_path: Path, profile_path: Path) -> Dict[str, Any]:
    profile = router._load_profile(profile_path)
    full = router.build_report(
        db_path=db_path,
        profile_name="default_full_eod",
        profile_source=None,
        index_eod_cols=router.fusion.EOD_PREV_FEATURES,
        stocks_eod_cols=router.fusion.EOD_PREV_FEATURES,
    )
    core = router.build_report(
        db_path=db_path,
        profile_name=str(profile["profile_name"]),
        profile_source=str(profile["profile_source"]),
        index_eod_cols=profile["index_eod_features"],
        stocks_eod_cols=profile["stocks_eod_features"],
    )

    dataset_blocks: Dict[str, Any] = {}
    for dataset_name in DATASETS:
        full_ds = ((full.get("datasets") or {}).get(dataset_name) or {})
        core_ds = ((core.get("datasets") or {}).get(dataset_name) or {})
        cand_block: Dict[str, Any] = {}
        for candidate in CANDIDATES:
            full_c = ((full_ds.get("candidates") or {}).get(candidate) or {})
            core_c = ((core_ds.get("candidates") or {}).get(candidate) or {})
            cand_block[candidate] = _candidate_block(full_c, core_c)
        dataset_blocks[dataset_name] = jsonify(
            {
                "coverage_full": full_ds.get("coverage"),
                "coverage_core": core_ds.get("coverage"),
                "candidates": cand_block,
            }
        )

    idx_shadow = (((dataset_blocks.get("index_nifty_only") or {}).get("candidates") or {}).get("shadow_index_upgrade_like") or {})
    idx_router = (((dataset_blocks.get("index_nifty_only") or {}).get("candidates") or {}).get("router_specialist") or {})
    stocks_control = (((dataset_blocks.get("stocks_all") or {}).get("candidates") or {}).get("shadow_index_upgrade_like") or {})

    conclusions: List[str] = []
    conclusions.append(
        "index_nifty_only shadow-like core-minus-full: "
        f"1.5x={((idx_shadow.get('core_minus_full') or {}).get('chosen_side_hit_rate_1p5x'))} "
        f"2.0x={((idx_shadow.get('core_minus_full') or {}).get('chosen_side_hit_rate_2p0x'))} "
        f"objective={((idx_shadow.get('core_minus_full') or {}).get('objective_score'))} "
        f"mae={((idx_shadow.get('core_minus_full') or {}).get('chosen_side_mae_before_1p5x_median_pct'))}"
    )
    conclusions.append(
        "index_nifty_only router core-minus-full: "
        f"1.5x={((idx_router.get('core_minus_full') or {}).get('chosen_side_hit_rate_1p5x'))} "
        f"2.0x={((idx_router.get('core_minus_full') or {}).get('chosen_side_hit_rate_2p0x'))} "
        f"objective={((idx_router.get('core_minus_full') or {}).get('objective_score'))}"
    )
    conclusions.append(
        "stocks_all control shadow-like core-minus-full: "
        f"1.5x={((stocks_control.get('core_minus_full') or {}).get('chosen_side_hit_rate_1p5x'))} "
        f"objective={((stocks_control.get('core_minus_full') or {}).get('objective_score'))}"
    )

    return jsonify(
        {
            "generated_at": now_iso(),
            "db_path": str(db_path),
            "profile_path": str(profile_path),
            "profile_loaded": profile.get("raw"),
            "full_report_design": full.get("design"),
            "core_report_design": core.get("design"),
            "datasets": dataset_blocks,
            "conclusions": conclusions,
        }
    )


def render_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Router Specialist Core-EOD Profile Compare")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- DB path: `{report.get('db_path')}`")
    lines.append(f"- Profile path: `{report.get('profile_path')}`")
    lines.append("")
    for dataset_name in DATASETS:
        ds = (report.get("datasets") or {}).get(dataset_name) or {}
        lines.append(f"## {dataset_name}")
        for candidate in CANDIDATES:
            row = ((ds.get("candidates") or {}).get(candidate) or {})
            delta = row.get("core_minus_full") or {}
            lines.append(
                f"- {candidate}: full_1.5x=`{((row.get('full_profile') or {}).get('chosen_side_hit_rate_1p5x'))}` "
                f"core_1.5x=`{((row.get('core_profile') or {}).get('chosen_side_hit_rate_1p5x'))}` "
                f"delta_1.5x=`{delta.get('chosen_side_hit_rate_1p5x')}` "
                f"full_2.0x=`{((row.get('full_profile') or {}).get('chosen_side_hit_rate_2p0x'))}` "
                f"core_2.0x=`{((row.get('core_profile') or {}).get('chosen_side_hit_rate_2p0x'))}` "
                f"delta_obj=`{delta.get('objective_score')}` "
                f"delta_mae=`{delta.get('chosen_side_mae_before_1p5x_median_pct')}`"
            )
        lines.append("")
    lines.append("## Conclusions")
    for row in report.get("conclusions") or []:
        lines.append(f"- {row}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-path", type=str, required=True, help="DuckDB path for lock-safe research.")
    ap.add_argument("--profile-path", type=str, default=str(DEFAULT_PROFILE_PATH), help="Research profile JSON.")
    args = ap.parse_args()

    report = build_report(db_path=Path(args.db_path), profile_path=Path(args.profile_path))
    md = render_markdown(report)
    ts = now_ts()
    out_json = LOGS_DIR / f"router_specialist_core_eod_profile_compare_{ts}.json"
    out_md = LOGS_DIR / f"router_specialist_core_eod_profile_compare_{ts}.md"
    latest_json = LOGS_DIR / "router_specialist_core_eod_profile_compare_latest.json"
    latest_md = LOGS_DIR / "router_specialist_core_eod_profile_compare_latest.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(md, encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")
    print(str(out_json))
    print(str(out_md))


if __name__ == "__main__":
    main()
