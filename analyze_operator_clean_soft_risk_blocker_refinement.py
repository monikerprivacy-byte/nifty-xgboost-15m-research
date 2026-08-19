#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from analyze_operator_clean_hybrid_policy_ablation import evaluate_accept_policy
from analyze_operator_clean_soft_risk_tiers import add_soft_risk_tiers, resolve_holdout_dates
from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.target_ladder import TARGET_LADDER, target_mae_col, target_minutes_col


SIDE_ORDER = ("CE", "PE")
RISK_TIERS = ("CAUTION", "DANGER")


@dataclass(frozen=True)
class RuleAtom:
    name: str
    mask: np.ndarray


@dataclass(frozen=True)
class BlockRule:
    name: str
    side: str
    atoms: tuple[str, ...]


def _normalize_dates(values: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for value in values:
        ts = pd.to_datetime(value, errors="coerce")
        if pd.isna(ts):
            continue
        out.append(str(ts.date()))
    return sorted(set(out))


def _subset(frame: pd.DataFrame, dates: list[str]) -> pd.DataFrame:
    return frame.loc[frame["session_date"].astype(str).isin(dates)].copy().reset_index(drop=True)


def _num(frame: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in frame.columns:
        return np.full(len(frame), float(default), dtype=float)
    return pd.to_numeric(frame[col], errors="coerce").fillna(float(default)).to_numpy(dtype=float)


def _enrich(frame: pd.DataFrame) -> pd.DataFrame:
    f = add_soft_risk_tiers(frame).copy().reset_index(drop=True)
    side = f["policy_lane_a_side"].astype(str).to_numpy()
    ce_score = _num(f, "ce_trade_score_final", 50.0)
    pe_score = _num(f, "pe_trade_score_final", 50.0)
    f["policy_side_score"] = np.where(side == "CE", ce_score, pe_score)
    f["policy_other_side_score"] = np.where(side == "CE", pe_score, ce_score)
    f["policy_side_score_gap"] = f["policy_side_score"] - f["policy_other_side_score"]
    return f


def _missed_counts(metrics: dict[str, Any]) -> dict[str, int]:
    return {tag: int(metrics.get(f"abstained_hit_count_{tag}") or 0) for tag, _ in TARGET_LADDER}


def _winner_preserving(metrics: dict[str, Any], targets: Iterable[str]) -> bool:
    return all(int(metrics.get(f"abstained_hit_count_{tag}") or 0) == 0 for tag in targets)


def _metrics(frame: pd.DataFrame, accept: np.ndarray) -> dict[str, Any]:
    frame = frame.copy()
    for col in ("ce_option_max_next_n", "pe_option_max_next_n"):
        if col not in frame.columns:
            frame[col] = np.nan
    for side in ("ce", "pe"):
        for tag, _ in TARGET_LADDER:
            for col in (target_minutes_col(side, tag), target_mae_col(side, tag)):
                if col not in frame.columns:
                    frame[col] = np.nan
    return evaluate_accept_policy(frame.reset_index(drop=True), np.asarray(accept, dtype=bool))


def _risk_side_mask(frame: pd.DataFrame, side: str, *, tiers: tuple[str, ...] = RISK_TIERS) -> np.ndarray:
    return (
        frame["policy_lane_a_side"].astype(str).eq(side).to_numpy(dtype=bool)
        & frame["soft_risk_tier"].astype(str).isin(set(tiers)).to_numpy(dtype=bool)
    )


def build_atoms(frame: pd.DataFrame, side: str) -> list[RuleAtom]:
    f = frame
    atoms: list[RuleAtom] = []

    def add(name: str, mask: np.ndarray) -> None:
        arr = np.asarray(mask, dtype=bool)
        if arr.any():
            atoms.append(RuleAtom(name=name, mask=arr))

    side_score = _num(f, "policy_side_score", 50.0)
    score_gap = _num(f, "policy_side_score_gap", 0.0)
    side_power = _num(f, "policy_side_net_power", 0.0)
    side_over = _num(f, "policy_side_net_over_trap", 0.0)
    p15 = _num(f, "policy_side_power_15m", 0.0)
    p1h = _num(f, "policy_side_power_1h", 0.0)
    p4h = _num(f, "policy_side_power_4h", 0.0)
    trap = _num(f, "policy_trap_max", 0.0)
    align = _num(f, "policy_alignment", 0.0)
    confirmed = _num(f, "policy_confirmed_share", 0.0)
    risk_score = _num(f, "soft_risk_score", 0.0)
    conflict = f.get("policy_conflict", pd.Series(False, index=f.index)).astype(bool).to_numpy()
    high_power_trap = f.get("policy_high_power_high_trap", pd.Series(False, index=f.index)).astype(bool).to_numpy()

    for threshold in (45.0, 50.0, 55.0, 60.0):
        add(f"side_score_le_{threshold:.0f}", side_score <= threshold)
    for threshold in (0.0, 3.0, 6.0, 9.0):
        add(f"score_gap_le_{threshold:.0f}", score_gap <= threshold)
    for threshold in (-0.30, -0.20, -0.10, 0.0):
        add(f"side_power_lt_{threshold:+.2f}", side_power < threshold)
        add(f"power15_lt_{threshold:+.2f}", p15 < threshold)
        add(f"power1h_lt_{threshold:+.2f}", p1h < threshold)
        add(f"power4h_lt_{threshold:+.2f}", p4h < threshold)
    for threshold in (-0.65, -0.50, -0.35, -0.15):
        add(f"side_over_lt_{threshold:+.2f}", side_over < threshold)
    for threshold in (0.55, 0.65, 0.75, 0.85):
        add(f"trap_ge_{threshold:.2f}", trap >= threshold)
    for threshold in (0.3333, 0.50, 0.6666):
        add(f"alignment_le_{threshold:.2f}", align <= threshold)
    for threshold in (0.25, 0.50, 0.65):
        add(f"confirmed_le_{threshold:.2f}", confirmed <= threshold)
    for threshold in (45.0, 55.0, 65.0, 75.0):
        add(f"risk_score_ge_{threshold:.0f}", risk_score >= threshold)

    add("conflict", conflict)
    add("high_power_high_trap", high_power_trap)
    add("danger_tier", f["soft_risk_tier"].astype(str).eq("DANGER").to_numpy(dtype=bool))
    add("caution_tier", f["soft_risk_tier"].astype(str).eq("CAUTION").to_numpy(dtype=bool))
    # Keep side in the atom namespace for easier report audit.
    return [RuleAtom(name=f"{side}:{atom.name}", mask=atom.mask) for atom in atoms]


def _rule_mask(frame: pd.DataFrame, side: str, atoms: tuple[RuleAtom, ...]) -> np.ndarray:
    base = _risk_side_mask(frame, side)
    if not atoms:
        return base
    mask = base.copy()
    for atom in atoms:
        mask &= atom.mask
    return mask


def _evaluate_rule_on_frame(
    frame: pd.DataFrame,
    *,
    side: str,
    atoms: tuple[RuleAtom, ...],
    required_targets: list[str],
) -> dict[str, Any]:
    block = _rule_mask(frame, side, atoms)
    accept = ~block
    metrics_all = _metrics(frame, accept)
    side_frame = frame.loc[frame["policy_lane_a_side"].astype(str).eq(side)].copy().reset_index(drop=True)
    side_block = block[frame["policy_lane_a_side"].astype(str).eq(side).to_numpy(dtype=bool)]
    side_metrics = _metrics(side_frame, ~side_block) if len(side_frame) else {}
    blocked = frame.loc[block].copy()
    rule = BlockRule(name="+".join(atom.name.split(":", 1)[1] for atom in atoms) if atoms else "block_all_risk", side=side, atoms=tuple(atom.name for atom in atoms))
    return {
        "rule": {"name": rule.name, "side": rule.side, "atoms": list(rule.atoms)},
        "blocked_rows": int(block.sum()),
        "blocked_rate": float(block.mean()) if len(block) else 0.0,
        "blocked_side_rows": int(side_block.sum()) if len(side_frame) else 0,
        "blocked_tier_counts": blocked["soft_risk_tier"].astype(str).value_counts(dropna=False).to_dict() if not blocked.empty else {},
        "winner_preserving_required_targets": _winner_preserving(metrics_all, required_targets),
        "missed_winners_by_target": _missed_counts(metrics_all),
        "metrics_all": metrics_all,
        "metrics_side": side_metrics,
    }


def search_side_rules(
    calibration: pd.DataFrame,
    *,
    side: str,
    required_targets: list[str],
    max_atoms: int,
    min_blocked_rows: int,
    top_n: int,
) -> list[dict[str, Any]]:
    atoms = build_atoms(calibration, side)
    candidates: list[dict[str, Any]] = []
    for n_atoms in range(1, max(1, int(max_atoms)) + 1):
        for atom_tuple in itertools.combinations(atoms, n_atoms):
            payload = _evaluate_rule_on_frame(calibration, side=side, atoms=atom_tuple, required_targets=required_targets)
            if int(payload["blocked_rows"]) < int(min_blocked_rows):
                continue
            if not payload["winner_preserving_required_targets"]:
                continue
            candidates.append(payload)
    candidates.sort(
        key=lambda item: (
            int(item["blocked_rows"]),
            float(item["metrics_all"].get("decisive_accuracy") or 0.0),
            float(item["metrics_all"].get("chosen_hit_rate_1p5x") or 0.0),
        ),
        reverse=True,
    )
    # Deduplicate equivalent names after sorting.
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in candidates:
        name = str(item["rule"]["name"])
        if name in seen:
            continue
        seen.add(name)
        out.append(item)
        if len(out) >= int(top_n):
            break
    return out


def evaluate_selected_rules(
    frame: pd.DataFrame,
    selected: dict[str, list[dict[str, Any]]],
    *,
    required_targets: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for side, rules in selected.items():
        atoms_by_name = {atom.name: atom for atom in build_atoms(frame, side)}
        side_rows: list[dict[str, Any]] = []
        for rule_payload in rules:
            atom_names = tuple(str(x) for x in rule_payload["rule"]["atoms"])
            atoms = tuple(atoms_by_name[name] for name in atom_names if name in atoms_by_name)
            side_rows.append(_evaluate_rule_on_frame(frame, side=side, atoms=atoms, required_targets=required_targets))
        out[side] = side_rows
    return out


def combined_rule_metrics(
    frame: pd.DataFrame,
    selected_rules: dict[str, list[dict[str, Any]]],
    *,
    rule_rank: int,
    required_targets: list[str],
) -> dict[str, Any]:
    block = np.zeros(len(frame), dtype=bool)
    applied: dict[str, Any] = {}
    for side in SIDE_ORDER:
        rules = selected_rules.get(side, [])
        if len(rules) <= rule_rank:
            continue
        atom_names = tuple(str(x) for x in rules[rule_rank]["rule"]["atoms"])
        atom_map = {atom.name: atom for atom in build_atoms(frame, side)}
        atoms = tuple(atom_map[name] for name in atom_names if name in atom_map)
        side_block = _rule_mask(frame, side, atoms)
        block |= side_block
        applied[side] = rules[rule_rank]["rule"]
    metrics = _metrics(frame, ~block)
    return {
        "rank": int(rule_rank),
        "applied_rules": applied,
        "blocked_rows": int(block.sum()),
        "blocked_rate": float(block.mean()) if len(block) else 0.0,
        "blocked_tier_counts": frame.loc[block, "soft_risk_tier"].astype(str).value_counts(dropna=False).to_dict() if block.any() else {},
        "winner_preserving_required_targets": _winner_preserving(metrics, required_targets),
        "missed_winners_by_target": _missed_counts(metrics),
        "metrics_all": metrics,
    }


def _write_report(report: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = Path("logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = out_dir / f"operator_clean_soft_risk_blocker_refinement_{ts}.json"
    out_md = out_dir / f"operator_clean_soft_risk_blocker_refinement_{ts}.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Operator-Clean Soft Risk Blocker Refinement",
        "",
        f"- generated_at: `{report['generated_at']}`",
        f"- rows: `{report['scope']['rows']}`",
        f"- holdout_rows: `{report['scope']['holdout_rows']}`",
        "",
        "## Verdict",
        json.dumps(report["verdict"], indent=2),
        "",
        "## Calibration Selected Rules",
        json.dumps(report["calibration_selected_rules"], indent=2),
        "",
        "## Holdout Selected Rule Evaluation",
        json.dumps(report["holdout_selected_rule_evaluation"], indent=2),
        "",
        "## Holdout Combined Rule Evaluation",
        json.dumps(report["holdout_combined_rule_evaluation"], indent=2),
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    latest_json = out_dir / "operator_clean_soft_risk_blocker_refinement_latest.json"
    latest_md = out_dir / "operator_clean_soft_risk_blocker_refinement_latest.md"
    latest_json.write_text(out_json.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")
    return out_json, out_md


def main() -> int:
    ap = argparse.ArgumentParser(description="Search side-specific Caution/Danger refinements that preserve target-ladder winners.")
    ap.add_argument("--compact-replay-parquet", default="artifacts/research/compact_replay/operator_clean_events_latest.parquet")
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--symbols", default="NIFTY,BANKNIFTY,SENSEX")
    ap.add_argument("--horizon-bars", type=int, default=4)
    ap.add_argument("--holdout-sessions", type=int, default=26)
    ap.add_argument("--holdout-start-date", default=None)
    ap.add_argument("--holdout-end-date", default=None)
    ap.add_argument("--required-targets", default="1p2x,1p3x,1p5x,1p7x,2p0x")
    ap.add_argument("--max-atoms", type=int, default=2)
    ap.add_argument("--min-calibration-blocked-rows", type=int, default=10)
    ap.add_argument("--top-n", type=int, default=10)
    args = ap.parse_args()

    frame = load_compact_replay_events(
        args.compact_replay_parquet,
        start_date=args.start_date,
        end_date=args.end_date,
        symbols=args.symbols,
        horizon_bars=int(args.horizon_bars),
        ensure_sample_weights_present=False,
    )
    if frame.empty:
        raise RuntimeError("No rows available for blocker refinement.")
    frame = _enrich(frame)
    calibration_dates, holdout_dates = resolve_holdout_dates(
        frame,
        holdout_sessions=int(args.holdout_sessions),
        holdout_start_date=args.holdout_start_date,
        holdout_end_date=args.holdout_end_date,
    )
    calibration = _subset(frame, calibration_dates)
    holdout = _subset(frame, holdout_dates)
    if calibration.empty or holdout.empty:
        raise RuntimeError("Calibration or holdout split produced no rows.")
    required_targets = [s.strip() for s in str(args.required_targets).split(",") if s.strip()]

    selected: dict[str, list[dict[str, Any]]] = {}
    for side in SIDE_ORDER:
        selected[side] = search_side_rules(
            calibration,
            side=side,
            required_targets=required_targets,
            max_atoms=int(args.max_atoms),
            min_blocked_rows=int(args.min_calibration_blocked_rows),
            top_n=int(args.top_n),
        )
    holdout_eval = evaluate_selected_rules(holdout, selected, required_targets=required_targets)
    combined = [
        combined_rule_metrics(holdout, selected, rule_rank=i, required_targets=required_targets)
        for i in range(min(len(selected.get("CE", [])), len(selected.get("PE", [])), int(args.top_n)))
    ]
    deployable_combined = [
        item
        for item in combined
        if item["winner_preserving_required_targets"] and int(item["blocked_rows"]) >= int(args.min_calibration_blocked_rows)
    ]
    deployable_side: dict[str, list[dict[str, Any]]] = {}
    for side, rows in holdout_eval.items():
        deployable_side[side] = [
            item
            for item in rows
            if item["winner_preserving_required_targets"] and int(item["blocked_rows"]) >= int(args.min_calibration_blocked_rows)
        ]

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {
            "compact_replay_parquet": str(Path(str(args.compact_replay_parquet)).expanduser().resolve()),
            "start_date": str(args.start_date) if args.start_date else None,
            "end_date": str(args.end_date) if args.end_date else None,
            "symbols": [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()],
            "horizon_bars": int(args.horizon_bars),
            "rows": int(len(frame)),
            "session_count": int(len(_normalize_dates(frame["session_date"].unique()))),
            "calibration_dates": calibration_dates,
            "holdout_dates": holdout_dates,
            "calibration_rows": int(len(calibration)),
            "holdout_rows": int(len(holdout)),
            "required_targets": required_targets,
            "max_atoms": int(args.max_atoms),
            "min_calibration_blocked_rows": int(args.min_calibration_blocked_rows),
        },
        "verdict": {
            "deployable_combined_blocker_found": bool(deployable_combined),
            "best_deployable_combined_blocker": deployable_combined[0] if deployable_combined else None,
            "deployable_side_blocker_counts": {side: len(rows) for side, rows in deployable_side.items()},
            "advisory_only_unless_promoted": True,
            "reason": "Rules are selected on calibration with zero target-ladder winner misses, then judged on frozen holdout. Promotion requires holdout winner preservation and meaningful blocked rows.",
        },
        "calibration_selected_rules": selected,
        "holdout_selected_rule_evaluation": holdout_eval,
        "holdout_combined_rule_evaluation": combined,
    }
    out_json, out_md = _write_report(report)
    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
