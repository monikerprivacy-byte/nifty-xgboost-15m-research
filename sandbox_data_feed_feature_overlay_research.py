#!/usr/bin/env python3
"""
Research-only:
- Improve same-day buyer-context overlay using live snapshot proxy features.
- Test whether proxy-feature buckets plus a same-day day-health suppressor beat plain buyer-context.

This is not true raw feature-weight mutation.
It uses only what the live feed logs actually contain.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from sandbox_data_feed_live_adaptive_research import (
    ALLOW_THRESHOLD,
    FEED_FILES,
    HORIZON_SEC,
    LOGS_DIR,
    Event,
    OnlineBucketScorer,
    _clamp,
    _round,
    _threshold_metrics,
    _top_rate_metrics,
    json_safe,
    load_feed,
)


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _mny_bucket(ev: Event) -> str:
    und = float(ev.underlying)
    strike = float(ev.strike)
    if und <= 0:
        return "UNK"
    abs_pct = abs((strike - und) / und) * 100.0
    if abs_pct < 0.5:
        return "ATM"
    if abs_pct < 1.5:
        return "NEAR"
    return "FAR"


def _quality_state(feed_date: str, ev: Event) -> str:
    if str(feed_date) == "2026-03-13":
        return "PASS" if int(ev.auto_quality_pass) == 1 else "FAIL"
    return "UNK"


def _gate_bucket(feed_date: str, ev: Event) -> str:
    if str(feed_date) != "2026-03-13":
        return "UNK"
    fails = int(ev.gate_fail_count)
    if fails <= 0:
        return "0"
    if fails == 1:
        return "1"
    return "2P"


def _feature_tags(feed_date: str, ev: Event) -> Dict[str, str]:
    return {
        "symbol_type": str(ev.symbol_type),
        "side": str(ev.side),
        "time_bucket": str(ev.time_bucket),
        "conf_bucket": str(ev.conf_bucket),
        "mny_bucket": _mny_bucket(ev),
        "quality_state": _quality_state(feed_date, ev),
        "gate_bucket": _gate_bucket(feed_date, ev),
    }


class HierarchyOverlay:
    def __init__(
        self,
        level_defs: List[Tuple[str, ...]],
        weights: List[float],
        objective: str,
        cap_pct: float,
        min_samples: int,
    ) -> None:
        self.level_defs = list(level_defs)
        self.weights = list(weights)
        self.objective = str(objective)
        self.scorers = [
            OnlineBucketScorer(cap_pct=float(cap_pct), min_samples=int(min_samples), prior=18.0)
            for _ in self.level_defs
        ]

    def update(self, bucket_payload: Dict[str, str], ev: Event) -> None:
        signed_under = float(ev.underlying_move_end_pct) if ev.side == "CE" else -float(ev.underlying_move_end_pct)
        for scorer, parts in zip(self.scorers, self.level_defs):
            key = tuple(bucket_payload[p] for p in parts)
            scorer.update(
                key,
                conf=float(ev.base_score),
                hit13=int(ev.hit_1p3),
                hit15=int(ev.hit_1p5),
                hit20=int(ev.hit_2p0),
                maxret_pct=float(ev.contract_move_max_pct),
                signed_under_move_pct=float(signed_under),
            )

    def score(self, base_score: float, bucket_payload: Dict[str, str], target: str = "hit15_sum") -> float:
        delta_pct = 0.0
        for scorer, parts, w in zip(self.scorers, self.level_defs, self.weights):
            key = tuple(bucket_payload[p] for p in parts)
            stats = scorer.buckets.get(key)
            if not isinstance(stats, dict):
                continue
            delta = scorer._bucket_delta(
                stats,
                target=str(target),
                objective=str(self.objective),
                global_base=scorer.global_stats,
            )
            delta_pct += float(w) * float(delta)
        return _clamp(float(base_score) + (float(delta_pct) / 100.0), 0.0, 1.0)


class DayHealthSuppressor:
    def __init__(self) -> None:
        self.samples = 0
        self.hit13 = 0
        self.hit15 = 0

    def update(self, ev: Event) -> None:
        self.samples += 1
        self.hit13 += int(ev.hit_1p3)
        self.hit15 += int(ev.hit_1p5)

    def delta_pct(self, ev: Event) -> float:
        hhmm = str(ev.ts_iso)[11:16]
        if self.samples < 400 or hhmm < "12:00":
            return 0.0
        rate13 = float(self.hit13) / max(1.0, float(self.samples))
        rate15 = float(self.hit15) / max(1.0, float(self.samples))
        if rate15 <= 0.005 and rate13 <= 0.02:
            return -8.0
        if rate15 >= 0.12 and rate13 >= 0.20:
            return 4.0
        return 0.0


def _variant_metrics(scores: np.ndarray, hit13: np.ndarray, hit15: np.ndarray, hit20: np.ndarray, maxret: np.ndarray) -> Dict[str, Any]:
    return {
        "threshold_allow": _threshold_metrics(scores, hit13, hit15, hit20, ALLOW_THRESHOLD),
        "top_rate": {
            "5pct": {
                "selected": _top_rate_metrics(scores, hit15, 0.05)["selected"],
                "hit_1p3": _top_rate_metrics(scores, hit13, 0.05)["hit_rate"],
                "hit_1p5": _top_rate_metrics(scores, hit15, 0.05)["hit_rate"],
                "hit_2p0": _top_rate_metrics(scores, hit20, 0.05)["hit_rate"],
            },
            "10pct": {
                "selected": _top_rate_metrics(scores, hit15, 0.10)["selected"],
                "hit_1p3": _top_rate_metrics(scores, hit13, 0.10)["hit_rate"],
                "hit_1p5": _top_rate_metrics(scores, hit15, 0.10)["hit_rate"],
                "hit_2p0": _top_rate_metrics(scores, hit20, 0.10)["hit_rate"],
            },
        },
        "score_vs_maxret_corr": float(np.corrcoef(scores, maxret)[0, 1]) if len(scores) > 2 else None,
    }


def _rank_proxy_buckets(feed_date: str, events: List[Event], target: str, min_samples: int = 120) -> List[Dict[str, Any]]:
    buckets: Dict[Tuple[str, str], Dict[str, float]] = {}
    target_attr = "hit_1p5" if target == "1p5" else "hit_2p0"
    overall_rate = float(np.mean([getattr(ev, target_attr) for ev in events])) if events else 0.0
    for ev in events:
        tags = _feature_tags(feed_date, ev)
        keys = [
            ("time", tags["time_bucket"]),
            ("conf", tags["conf_bucket"]),
            ("mny", tags["mny_bucket"]),
            ("quality", tags["quality_state"]),
            ("gate", tags["gate_bucket"]),
            ("side", tags["side"]),
            ("time_mny", f"{tags['time_bucket']}|{tags['mny_bucket']}"),
            ("conf_mny", f"{tags['conf_bucket']}|{tags['mny_bucket']}"),
        ]
        hit = int(getattr(ev, target_attr))
        for key in keys:
            row = buckets.setdefault(key, {"samples": 0.0, "hits": 0.0})
            row["samples"] += 1.0
            row["hits"] += float(hit)
    ranked: List[Dict[str, Any]] = []
    for (family, value), row in buckets.items():
        samples = int(row["samples"])
        if samples < int(min_samples):
            continue
        rate = float(row["hits"]) / max(1.0, float(samples))
        lift = (rate / overall_rate) if overall_rate > 0 else 0.0
        ranked.append(
            {
                "family": family,
                "value": value,
                "samples": samples,
                "hit_rate": rate,
                "lift_vs_day": lift,
            }
        )
    ranked.sort(key=lambda r: (float(r["lift_vs_day"]), float(r["hit_rate"]), int(r["samples"])), reverse=True)
    return ranked[:12]


def simulate_feed(feed: Dict[str, Any]) -> Dict[str, Any]:
    feed_date = str(feed.get("date") or "")
    events: List[Event] = list(feed.get("events") or [])
    if not events:
        return {"skipped": True}

    buyer_context = HierarchyOverlay(
        level_defs=[
            ("symbol_type", "side", "time_bucket", "quality_state", "conf_bucket"),
            ("symbol_type", "side", "time_bucket"),
            ("symbol_type", "side"),
            ("side",),
        ],
        weights=[0.40, 0.25, 0.20, 0.15],
        objective="buyer_contract",
        cap_pct=8.0,
        min_samples=18,
    )
    feature_context = HierarchyOverlay(
        level_defs=[
            ("symbol_type", "side", "time_bucket", "conf_bucket", "mny_bucket", "quality_state", "gate_bucket"),
            ("symbol_type", "side", "time_bucket", "mny_bucket", "quality_state"),
            ("symbol_type", "side", "conf_bucket", "mny_bucket"),
            ("symbol_type", "side"),
        ],
        weights=[0.35, 0.25, 0.20, 0.20],
        objective="buyer_contract",
        cap_pct=8.0,
        min_samples=18,
    )
    day_health = DayHealthSuppressor()

    scores: Dict[str, List[float]] = {
        "base_conf": [],
        "buyer_context": [],
        "buyer_context_dayhealth": [],
        "feature_proxy_context": [],
        "feature_proxy_dayhealth": [],
    }

    m_idx = 0
    for ev in events:
        cutoff_ts = float(ev.ts) - float(HORIZON_SEC)
        while m_idx < len(events) and float(events[m_idx].ts) <= cutoff_ts:
            done = events[m_idx]
            tags_done = _feature_tags(feed_date, done)
            buyer_context.update(tags_done, done)
            feature_context.update(tags_done, done)
            day_health.update(done)
            m_idx += 1

        tags = _feature_tags(feed_date, ev)
        base = float(ev.base_score)
        buyer_score = buyer_context.score(base, tags, target="hit15_sum")
        feature_score = feature_context.score(base, tags, target="hit15_sum")
        day_delta = float(day_health.delta_pct(ev))

        scores["base_conf"].append(base)
        scores["buyer_context"].append(buyer_score)
        scores["buyer_context_dayhealth"].append(_clamp(buyer_score + (day_delta / 100.0), 0.0, 1.0))
        scores["feature_proxy_context"].append(feature_score)
        scores["feature_proxy_dayhealth"].append(_clamp(feature_score + (day_delta / 100.0), 0.0, 1.0))

    hit13 = np.asarray([e.hit_1p3 for e in events], dtype=np.int32)
    hit15 = np.asarray([e.hit_1p5 for e in events], dtype=np.int32)
    hit20 = np.asarray([e.hit_2p0 for e in events], dtype=np.int32)
    maxret = np.asarray([e.contract_move_max_pct for e in events], dtype=np.float32)

    out = {
        "date": feed_date,
        "eval_events": int(len(events)),
        "overall_hits": {
            "hit_1p3": float(np.mean(hit13)),
            "hit_1p5": float(np.mean(hit15)),
            "hit_2p0": float(np.mean(hit20)),
        },
        "variants": {},
        "top_proxy_buckets_1p5": _rank_proxy_buckets(feed_date, events, target="1p5"),
        "top_proxy_buckets_2p0": _rank_proxy_buckets(feed_date, events, target="2p0"),
    }
    for name, vals in scores.items():
        out["variants"][name] = _variant_metrics(np.asarray(vals, dtype=np.float32), hit13, hit15, hit20, maxret)
    return out


def run_research() -> Dict[str, Any]:
    feeds = [load_feed(path) for path in FEED_FILES]
    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "research_only_no_deploy",
        "goal": "improve same-day buyer-context overlay with feature proxy buckets and dead-day suppressor",
        "days": {},
        "summary": [],
    }
    for feed in feeds:
        payload = simulate_feed(feed)
        report["days"][feed["date"]] = payload
        v = payload["variants"]
        report["summary"].append(
            {
                "date": feed["date"],
                "base_allow_1p5": _round(v["base_conf"]["threshold_allow"]["hit_1p5"]),
                "buyer_allow_1p5": _round(v["buyer_context"]["threshold_allow"]["hit_1p5"]),
                "buyer_day_allow_1p5": _round(v["buyer_context_dayhealth"]["threshold_allow"]["hit_1p5"]),
                "feature_allow_1p5": _round(v["feature_proxy_context"]["threshold_allow"]["hit_1p5"]),
                "feature_day_allow_1p5": _round(v["feature_proxy_dayhealth"]["threshold_allow"]["hit_1p5"]),
                "base_selected": int(v["base_conf"]["threshold_allow"]["selected"]),
                "feature_day_selected": int(v["feature_proxy_dayhealth"]["threshold_allow"]["selected"]),
                "feature_day_top10_1p5": _round(v["feature_proxy_dayhealth"]["top_rate"]["10pct"]["hit_1p5"]),
                "feature_day_top10_2p0": _round(v["feature_proxy_dayhealth"]["top_rate"]["10pct"]["hit_2p0"]),
            }
        )
    return report


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_ts()
    out_json = LOGS_DIR / f"data_feed_feature_overlay_research_{stamp}.json"
    out_md = LOGS_DIR / f"data_feed_feature_overlay_research_{stamp}.md"
    latest_json = LOGS_DIR / "data_feed_feature_overlay_research_latest.json"
    latest_md = LOGS_DIR / "data_feed_feature_overlay_research_latest.md"

    payload = json.dumps(report, indent=2, default=json_safe)
    out_json.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")

    lines: List[str] = [
        "# Data Feed Feature Overlay Research",
        "",
        f"- Generated: `{report['generated_at']}`",
        "",
        "## Summary",
    ]
    for row in report.get("summary", []):
        lines.append(
            f"- `{row['date']}` "
            f"base_allow_1p5=`{row['base_allow_1p5']}` "
            f"buyer_allow_1p5=`{row['buyer_allow_1p5']}` "
            f"buyer_day_allow_1p5=`{row['buyer_day_allow_1p5']}` "
            f"feature_allow_1p5=`{row['feature_allow_1p5']}` "
            f"feature_day_allow_1p5=`{row['feature_day_allow_1p5']}` "
            f"base_sel=`{row['base_selected']}` "
            f"feature_day_sel=`{row['feature_day_selected']}` "
            f"feature_day_top10_1p5=`{row['feature_day_top10_1p5']}` "
            f"feature_day_top10_2p0=`{row['feature_day_top10_2p0']}`"
        )
    for day, payload_day in (report.get("days", {}) or {}).items():
        lines.extend(["", f"## {day}"])
        for name, row in (payload_day.get("variants", {}) or {}).items():
            a = row["threshold_allow"]
            t10 = row["top_rate"]["10pct"]
            lines.append(
                f"- `{name}` allow sel=`{a['selected']}` rate=`{_round(a['signal_rate'])}` "
                f"allow hits `1.3x={_round(a['hit_1p3'])}` `1.5x={_round(a['hit_1p5'])}` `2.0x={_round(a['hit_2p0'])}` "
                f"| top10 `1.5x={_round(t10['hit_1p5'])}` `2.0x={_round(t10['hit_2p0'])}` "
                f"| corr=`{_round(row.get('score_vs_maxret_corr'))}`"
            )
        lines.append("- top proxy buckets 1.5x:")
        for row in payload_day.get("top_proxy_buckets_1p5", []):
            lines.append(
                f"  - `{row['family']}={row['value']}` samples=`{row['samples']}` hit=`{_round(row['hit_rate'])}` lift=`{_round(row['lift_vs_day'])}`"
            )
        lines.append("- top proxy buckets 2.0x:")
        for row in payload_day.get("top_proxy_buckets_2p0", []):
            lines.append(
                f"  - `{row['family']}={row['value']}` samples=`{row['samples']}` hit=`{_round(row['hit_rate'])}` lift=`{_round(row['lift_vs_day'])}`"
            )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    latest_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_json, out_md


def main() -> None:
    report = run_research()
    out_json, out_md = write_report(report)
    print(json.dumps({"ok": True, "json": str(out_json), "md": str(out_md)}, indent=2))


if __name__ == "__main__":
    main()
