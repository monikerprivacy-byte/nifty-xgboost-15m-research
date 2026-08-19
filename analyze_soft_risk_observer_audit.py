#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from operator_clean.target_ladder import TARGET_LADDER


TIER_ORDER = ("A_PLUS", "A", "NORMAL", "CAUTION", "DANGER")
SIDE_ORDER = ("CE", "PE")


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _clean_str(value: Any) -> str:
    return str(value or "").strip()


def _tier(value: Any) -> str:
    raw = _clean_str(value).upper().replace(" ", "_")
    if raw == "A+":
        return "A_PLUS"
    return raw


def _side(row: dict[str, Any]) -> str:
    side = _clean_str(row.get("selected_side") or row.get("option_type") or row.get("side") or row.get("bias")).upper()
    return side if side in SIDE_ORDER else "UNKNOWN"


def _num(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        out = float(value)
    except Exception:
        return None
    if out != out or out in {float("inf"), float("-inf")}:
        return None
    return out


def _boolish(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    return None


def _mean(values: Iterable[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return float(sum(clean) / len(clean))


def _rate(values: Iterable[bool | None]) -> float | None:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return float(sum(1 for v in clean if v) / len(clean))


def _hit_value(row: dict[str, Any], tag: str, side: str) -> bool | None:
    keys = (
        f"chosen_hit_{tag}",
        f"hit_{tag}",
        f"y_chosen_{tag}",
        f"target_hit_{tag}",
    )
    if side in SIDE_ORDER:
        keys = (
            *keys,
            f"y_{side.lower()}_{tag}",
            f"{side.lower()}_hit_{tag}",
        )
    for key in keys:
        if key in row:
            return _boolish(row.get(key))
    return None


def _metric_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sides = [_side(row) for row in rows]
    max_pay_ok: list[bool | None] = []
    live_source: list[bool | None] = []
    for row in rows:
        entry = _num(row.get("entry_price") or row.get("current_price") or row.get("contract_ltp"))
        max_pay = _num(row.get("entry_option_max_pay"))
        if entry is not None and max_pay is not None and max_pay > 0:
            max_pay_ok.append(entry <= max_pay)
        else:
            max_pay_ok.append(None)
        source = _clean_str(row.get("contract_source")).upper()
        live_source.append(True if "LIVE" in source or "WS" in source else False if source else None)

    block: dict[str, Any] = {
        "rows": len(rows),
        "side_rows": dict(Counter(sides)),
        "avg_soft_risk_score_pct": _mean(_num(row.get("soft_risk_score_pct") or row.get("soft_risk_score")) for row in rows),
        "avg_suggested_size_mult": _mean(_num(row.get("suggested_size_mult")) for row in rows),
        "avg_target_confidence_1p5x_pct": _mean(_num(row.get("target_confidence_1p5x_pct")) for row in rows),
        "avg_prediction_publish_score_pct": _mean(_num(row.get("prediction_contract_publish_score_pct")) for row in rows),
        "avg_contract_spread_pct": _mean(_num(row.get("contract_spread_pct") or row.get("spread_gate_pct")) for row in rows),
        "avg_signal_refresh_age_sec": _mean(_num(row.get("signal_refresh_age_sec") or row.get("signal_age_sec")) for row in rows),
        "max_pay_ok_rate": _rate(max_pay_ok),
        "live_contract_source_rate": _rate(live_source),
    }

    outcome_available = False
    for tag, _multiple in TARGET_LADDER:
        hits: list[bool] = []
        for row, side in zip(rows, sides):
            hit = _hit_value(row, tag, side)
            if hit is not None:
                hits.append(bool(hit))
        if hits:
            outcome_available = True
            block[f"hit_rate_{tag}"] = float(sum(1 for x in hits if x) / len(hits))
            block[f"hit_count_{tag}"] = int(sum(1 for x in hits if x))
            block[f"outcome_rows_{tag}"] = int(len(hits))
        else:
            block[f"hit_rate_{tag}"] = None
            block[f"hit_count_{tag}"] = None
            block[f"outcome_rows_{tag}"] = 0
    block["outcome_available"] = outcome_available
    return block


def load_jsonl_rows(path: Path, *, max_rows: int | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total_lines = 0
    bad_lines = 0
    if not path.exists():
        return [], {"input_path": str(path), "input_exists": False, "total_lines": 0, "bad_lines": 0}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            total_lines += 1
            if max_rows is not None and len(rows) >= max_rows:
                break
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except Exception:
                bad_lines += 1
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    return rows, {
        "input_path": str(path),
        "input_exists": True,
        "total_lines": total_lines,
        "bad_lines": bad_lines,
        "loaded_rows": len(rows),
        "max_rows": max_rows,
    }


def audit_soft_risk_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    soft_rows = [row for row in rows if _tier(row.get("soft_risk_tier")) in TIER_ORDER]
    status = "OK" if soft_rows else "NO_SOFT_RISK_ROWS"
    by_tier: dict[str, Any] = {}
    by_side: dict[str, Any] = {}
    by_tier_side: dict[str, Any] = {}

    for tier in TIER_ORDER:
        tier_rows = [row for row in soft_rows if _tier(row.get("soft_risk_tier")) == tier]
        by_tier[tier] = _metric_block(tier_rows) if tier_rows else {"rows": 0, "outcome_available": False}

    for side in SIDE_ORDER:
        side_rows = [row for row in soft_rows if _side(row) == side]
        by_side[side] = _metric_block(side_rows) if side_rows else {"rows": 0, "outcome_available": False}

    for tier in TIER_ORDER:
        by_tier_side[tier] = {}
        for side in SIDE_ORDER:
            subset = [row for row in soft_rows if _tier(row.get("soft_risk_tier")) == tier and _side(row) == side]
            by_tier_side[tier][side] = _metric_block(subset) if subset else {"rows": 0, "outcome_available": False}

    size_mismatch = 0
    for row in soft_rows:
        tier = _tier(row.get("soft_risk_tier"))
        size = _num(row.get("suggested_size_mult"))
        if tier in TIER_ORDER and size is None:
            size_mismatch += 1

    return {
        "status": status,
        "rows_total": len(rows),
        "rows_with_soft_risk": len(soft_rows),
        "soft_risk_coverage_rate": float(len(soft_rows) / len(rows)) if rows else 0.0,
        "tier_rows": dict(Counter(_tier(row.get("soft_risk_tier")) for row in soft_rows)),
        "side_rows": dict(Counter(_side(row) for row in soft_rows)),
        "suggested_size_missing_rows": size_mismatch,
        "outcome_available": any(_metric_block(soft_rows).get(f"outcome_rows_{tag}", 0) for tag, _ in TARGET_LADDER) if soft_rows else False,
        "by_tier": by_tier,
        "by_side": by_side,
        "by_tier_side": by_tier_side,
        "next_action": (
            "restart_or_wait_for_next_active_prediction_cycle_to_collect_soft_risk_rows"
            if not soft_rows
            else "collect_post_session_outcomes_and_compare_full_target_ladder"
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Soft Risk Observer Audit",
        "",
        f"- Status: `{report.get('status')}`",
        f"- Input rows: `{report.get('rows_total')}`",
        f"- Rows with soft risk: `{report.get('rows_with_soft_risk')}`",
        f"- Coverage: `{float(report.get('soft_risk_coverage_rate') or 0.0):.4f}`",
        f"- Outcome available: `{bool(report.get('outcome_available'))}`",
        f"- Next action: `{report.get('next_action')}`",
        "",
        "## Tier Summary",
        "",
        "| Tier | Rows | Avg Size | Avg Risk | 1.5x Hit | Live Source | Max Pay OK |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    by_tier = report.get("by_tier", {}) if isinstance(report.get("by_tier"), dict) else {}
    for tier in TIER_ORDER:
        block = by_tier.get(tier, {}) if isinstance(by_tier.get(tier), dict) else {}
        hit15 = block.get("hit_rate_1p5x")
        lines.append(
            "| {tier} | {rows} | {size} | {risk} | {hit15} | {live} | {maxpay} |".format(
                tier=tier,
                rows=int(block.get("rows") or 0),
                size="-" if block.get("avg_suggested_size_mult") is None else f"{float(block['avg_suggested_size_mult']):.2f}",
                risk="-" if block.get("avg_soft_risk_score_pct") is None else f"{float(block['avg_soft_risk_score_pct']):.1f}",
                hit15="-" if hit15 is None else f"{float(hit15):.4f}",
                live="-" if block.get("live_contract_source_rate") is None else f"{float(block['live_contract_source_rate']):.2f}",
                maxpay="-" if block.get("max_pay_ok_rate") is None else f"{float(block['max_pay_ok_rate']):.2f}",
            )
        )
    lines.extend(["", "## Side Summary", "", "| Side | Rows | Avg Size | 1.5x Hit | Avg Spread | Avg Age Sec |", "|---|---:|---:|---:|---:|---:|"])
    by_side = report.get("by_side", {}) if isinstance(report.get("by_side"), dict) else {}
    for side in SIDE_ORDER:
        block = by_side.get(side, {}) if isinstance(by_side.get(side), dict) else {}
        hit15 = block.get("hit_rate_1p5x")
        lines.append(
            "| {side} | {rows} | {size} | {hit15} | {spread} | {age} |".format(
                side=side,
                rows=int(block.get("rows") or 0),
                size="-" if block.get("avg_suggested_size_mult") is None else f"{float(block['avg_suggested_size_mult']):.2f}",
                hit15="-" if hit15 is None else f"{float(hit15):.4f}",
                spread="-" if block.get("avg_contract_spread_pct") is None else f"{float(block['avg_contract_spread_pct']):.2f}",
                age="-" if block.get("avg_signal_refresh_age_sec") is None else f"{float(block['avg_signal_refresh_age_sec']):.1f}",
            )
        )
    return "\n".join(lines) + "\n"


def run_audit(input_jsonl: Path, output_dir: Path, *, max_rows: int | None = None, tag: str | None = None) -> dict[str, Any]:
    rows, input_meta = load_jsonl_rows(input_jsonl, max_rows=max_rows)
    audit = audit_soft_risk_rows(rows)
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    payload = {
        "generated_at": generated_at,
        "input": input_meta,
        **audit,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = tag or _now_tag()
    json_path = output_dir / f"soft_risk_observer_audit_{suffix}.json"
    md_path = output_dir / f"soft_risk_observer_audit_{suffix}.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    (output_dir / "soft_risk_observer_audit_latest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "soft_risk_observer_audit_latest.md").write_text(render_markdown(payload), encoding="utf-8")
    payload["output_json"] = str(json_path)
    payload["output_md"] = str(md_path)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit observer-only soft-risk tier rows from live snapshots or mechanics dumps.")
    parser.add_argument("--input-jsonl", default="data/live_intraday_snapshots.jsonl")
    parser.add_argument("--output-dir", default="logs")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_audit(
        Path(args.input_jsonl),
        Path(args.output_dir),
        max_rows=args.max_rows,
        tag=args.tag,
    )
    print(json.dumps({k: report.get(k) for k in ("status", "rows_total", "rows_with_soft_risk", "soft_risk_coverage_rate", "next_action", "output_json", "output_md")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
