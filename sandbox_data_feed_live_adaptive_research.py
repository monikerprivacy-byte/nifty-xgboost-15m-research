#!/usr/bin/env python3
"""
Research-only rollback study on local data-feed snapshots.

Goal:
- Inspect two live snapshot days with very different market behavior.
- Simulate bounded online/live adaptation without future leakage.
- Test whether buyer-first live adaptation can help contract 1.3x / 1.5x / 2.0x capture.

Important limitation:
- These feed files are post-signal runtime snapshots, not full model feature vectors.
- So this study can validate live overlay/context adaptation, not true raw feature-weight mutation.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
FEED_DIR = ROOT / "data" / "data feed"
FEED_FILES = (
    FEED_DIR / "live_intraday_snapshots1.jsonl",
    FEED_DIR / "live_intraday_snapshots2.jsonl",
)

HORIZON_SEC = 30 * 60
DEDUP_GAP_SEC = 30.0
ALLOW_THRESHOLD = 0.55
TOP_RATES = (0.05, 0.10)


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    return str(obj)


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return None
        return round(float(v), d)
    return v


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


@dataclass
class Event:
    ts: float
    ts_iso: str
    date: str
    symbol: str
    side: str
    option_type: str
    strike: float
    expiry_date: str
    contract_key: Tuple[str, str, float, str]
    symbol_type: str
    underlying: float
    contract_ltp: float
    confidence_pct: float
    base_score: float
    auto_quality_pass: int
    gate_fail_count: int
    conf_bucket: str
    time_bucket: str
    contract_move_end_pct: float
    contract_move_max_pct: float
    underlying_move_end_pct: float
    hit_1p3: int
    hit_1p5: int
    hit_2p0: int


class OnlineBucketScorer:
    def __init__(self, cap_pct: float = 8.0, min_samples: int = 24, prior: float = 18.0) -> None:
        self.cap_pct = float(cap_pct)
        self.min_samples = int(min_samples)
        self.prior = float(prior)
        self.global_stats = self._empty_stats()
        self.buckets: Dict[Any, Dict[str, float]] = {}

    @staticmethod
    def _empty_stats() -> Dict[str, float]:
        return {
            "samples": 0.0,
            "conf_sum": 0.0,
            "hit13_sum": 0.0,
            "hit15_sum": 0.0,
            "hit20_sum": 0.0,
            "maxret_sum": 0.0,
            "signed_under_sum": 0.0,
        }

    def update(
        self,
        bucket_key: Any,
        *,
        conf: float,
        hit13: int,
        hit15: int,
        hit20: int,
        maxret_pct: float,
        signed_under_move_pct: float,
    ) -> None:
        for target in (self.global_stats, self.buckets.setdefault(bucket_key, self._empty_stats())):
            target["samples"] += 1.0
            target["conf_sum"] += float(conf)
            target["hit13_sum"] += float(hit13)
            target["hit15_sum"] += float(hit15)
            target["hit20_sum"] += float(hit20)
            target["maxret_sum"] += float(maxret_pct)
            target["signed_under_sum"] += float(signed_under_move_pct)

    def _bucket_delta(
        self,
        stats: Dict[str, float],
        *,
        target: str,
        objective: str,
        global_base: Dict[str, float],
    ) -> float:
        samples = float(stats.get("samples", 0.0) or 0.0)
        if samples <= 0:
            return 0.0
        base_samples = max(1.0, float(global_base.get("samples", 0.0) or 0.0))
        base_hit15 = float(global_base.get("hit15_sum", 0.0) or 0.0) / base_samples
        base_hit13 = float(global_base.get("hit13_sum", 0.0) or 0.0) / base_samples
        base_maxret = float(global_base.get("maxret_sum", 0.0) or 0.0) / base_samples
        avg_conf = float(stats.get("conf_sum", 0.0) or 0.0) / max(1.0, samples)
        avg_maxret = float(stats.get("maxret_sum", 0.0) or 0.0) / max(1.0, samples)
        sample_weight = _clamp(samples / max(1.0, float(self.min_samples)), 0.15, 1.0)

        if objective == "existing_underlying":
            avg_signed = float(stats.get("signed_under_sum", 0.0) or 0.0) / max(1.0, samples)
            edge = _clamp(avg_signed / 0.40, -1.0, 1.0)
            conf_edge = _clamp((avg_conf - 0.5) * 1.2, -1.0, 1.0)
            score = sample_weight * ((0.80 * edge) + (0.20 * conf_edge))
            return _clamp(score * self.cap_pct, -self.cap_pct, self.cap_pct)

        target_rate = float(stats.get(target, 0.0) or 0.0) / max(1.0, samples)
        base_rate = base_hit15 if target == "hit15_sum" else base_hit13
        hit_edge = _clamp((target_rate - base_rate) / max(0.02, base_rate + 0.02), -1.0, 1.0)
        maxret_edge = _clamp((avg_maxret - base_maxret) / max(5.0, abs(base_maxret) + 5.0), -1.0, 1.0)
        conf_edge = _clamp((avg_conf - 0.5) * 1.2, -1.0, 1.0)
        score = sample_weight * ((0.60 * hit_edge) + (0.25 * maxret_edge) + (0.15 * conf_edge))
        return _clamp(score * self.cap_pct, -self.cap_pct, self.cap_pct)

    def score(
        self,
        *,
        base_score: float,
        bucket_keys: Iterable[Any],
        target: str,
        objective: str,
        weights: Iterable[float],
    ) -> Tuple[float, Dict[str, Any]]:
        global_samples = float(self.global_stats.get("samples", 0.0) or 0.0)
        if global_samples <= 0:
            return float(base_score), {"delta_pct": 0.0, "source": "BASE_ONLY"}

        bucket_keys = list(bucket_keys)
        weights = list(weights)
        deltas: List[float] = []
        used_keys: List[str] = []
        for key, weight in zip(bucket_keys, weights):
            stats = self.buckets.get(key)
            if not isinstance(stats, dict):
                continue
            delta = self._bucket_delta(stats, target=target, objective=objective, global_base=self.global_stats)
            deltas.append(float(delta) * float(weight))
            used_keys.append(str(key))

        global_delta = self._bucket_delta(self.global_stats, target=target, objective=objective, global_base=self.global_stats)
        delta_pct = float(sum(deltas)) + (0.35 * float(global_delta))
        score = _clamp(float(base_score) + (delta_pct / 100.0), 0.0, 1.0)
        return score, {
            "delta_pct": round(delta_pct, 4),
            "source": "ADAPTIVE" if used_keys else "GLOBAL_ONLY",
            "keys": used_keys[:5],
            "global_samples": int(global_samples),
        }


def _symbol_type(symbol: str) -> str:
    return "INDEX" if str(symbol).upper() in {"NIFTY", "BANKNIFTY", "SENSEX"} else "STOCK"


def _time_bucket(ts_iso: str) -> str:
    hh = int(ts_iso[11:13])
    mm = int(ts_iso[14:16])
    minutes = (hh * 60) + mm
    if minutes < 11 * 60:
        return "EARLY"
    if minutes < 13 * 60:
        return "MID"
    return "LATE"


def _conf_bucket(conf_pct: float) -> str:
    if conf_pct < 40.0:
        return "LT40"
    if conf_pct < 50.0:
        return "40_50"
    if conf_pct < 60.0:
        return "50_60"
    return "GE60"


def load_feed(path: Path) -> Dict[str, Any]:
    raw_rows: List[Dict[str, Any]] = []
    last_ts_by_contract: Dict[Tuple[str, str, float, str], float] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = (line or "").strip()
            if not s:
                continue
            rec = json.loads(s)
            try:
                ts = float(rec.get("ts") or 0.0)
                ltp = float(rec.get("contract_ltp") or 0.0)
                und = float(rec.get("underlying") or 0.0)
                strike = float(rec.get("strike") or 0.0)
            except Exception:
                continue
            if ts <= 0 or ltp <= 0 or und <= 0 or strike <= 0:
                continue
            side = str(rec.get("option_type") or rec.get("side") or "").strip().upper()
            symbol = str(rec.get("symbol") or "").strip().upper()
            expiry_date = str(rec.get("expiry_date") or "").strip()
            if not symbol or side not in {"CE", "PE"} or not expiry_date:
                continue
            key = (symbol, side, strike, expiry_date)
            prev_ts = last_ts_by_contract.get(key)
            if prev_ts is not None and (ts - prev_ts) < DEDUP_GAP_SEC:
                continue
            last_ts_by_contract[key] = ts
            raw_rows.append(
                {
                    "ts": ts,
                    "ts_iso": str(rec.get("ts_iso") or ""),
                    "date": str(rec.get("ts_iso") or "")[:10],
                    "symbol": symbol,
                    "side": side,
                    "option_type": side,
                    "strike": strike,
                    "expiry_date": expiry_date,
                    "contract_key": key,
                    "symbol_type": _symbol_type(symbol),
                    "underlying": und,
                    "contract_ltp": ltp,
                    "confidence_pct": float(rec.get("confidence_pct") or 0.0),
                    "auto_quality_pass": 1 if bool(rec.get("auto_quality_pass", False)) else 0,
                    "gate_fail_count": int(len(rec.get("auto_gate_reasons") or [])),
                }
            )

    raw_rows.sort(key=lambda r: (float(r["ts"]), str(r["symbol"]), str(r["side"]), float(r["strike"])))
    by_contract: Dict[Tuple[str, str, float, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        by_contract[row["contract_key"]].append(row)
    for arr in by_contract.values():
        arr.sort(key=lambda r: float(r["ts"]))

    events: List[Event] = []
    for contract_key, arr in by_contract.items():
        ts_vec = [float(r["ts"]) for r in arr]
        ltp_vec = [float(r["contract_ltp"]) for r in arr]
        under_vec = [float(r["underlying"]) for r in arr]
        for i, row in enumerate(arr):
            end_idx = bisect_right(ts_vec, float(row["ts"]) + float(HORIZON_SEC))
            if end_idx <= i + 1:
                continue
            fut_slice = arr[i + 1 : end_idx]
            if not fut_slice:
                continue
            end_row = fut_slice[-1]
            ltp0 = float(row["contract_ltp"])
            if ltp0 <= 0:
                continue
            max_ltp = max(float(x["contract_ltp"]) for x in fut_slice)
            end_ltp = float(end_row["contract_ltp"])
            und0 = float(row["underlying"])
            end_und = float(end_row["underlying"])
            max_ret_pct = ((max_ltp / ltp0) - 1.0) * 100.0
            end_ret_pct = ((end_ltp / ltp0) - 1.0) * 100.0
            under_move_pct = ((end_und / und0) - 1.0) * 100.0 if und0 > 0 else 0.0
            events.append(
                Event(
                    ts=float(row["ts"]),
                    ts_iso=str(row["ts_iso"]),
                    date=str(row["date"]),
                    symbol=str(row["symbol"]),
                    side=str(row["side"]),
                    option_type=str(row["option_type"]),
                    strike=float(row["strike"]),
                    expiry_date=str(row["expiry_date"]),
                    contract_key=contract_key,
                    symbol_type=str(row["symbol_type"]),
                    underlying=float(row["underlying"]),
                    contract_ltp=ltp0,
                    confidence_pct=float(row["confidence_pct"]),
                    base_score=_clamp(float(row["confidence_pct"]) / 100.0, 0.0, 1.0),
                    auto_quality_pass=int(row["auto_quality_pass"]),
                    gate_fail_count=int(row["gate_fail_count"]),
                    conf_bucket=_conf_bucket(float(row["confidence_pct"])),
                    time_bucket=_time_bucket(str(row["ts_iso"])),
                    contract_move_end_pct=float(end_ret_pct),
                    contract_move_max_pct=float(max_ret_pct),
                    underlying_move_end_pct=float(under_move_pct),
                    hit_1p3=1 if max_ret_pct >= 30.0 else 0,
                    hit_1p5=1 if max_ret_pct >= 50.0 else 0,
                    hit_2p0=1 if max_ret_pct >= 100.0 else 0,
                )
            )
    events.sort(key=lambda e: (float(e.ts), e.symbol, e.side, e.strike))
    return {
        "path": str(path),
        "date": events[0].date if events else "",
        "raw_rows_deduped": int(len(raw_rows)),
        "eval_events": int(len(events)),
        "events": events,
    }


def _top_rate_metrics(scores: np.ndarray, hits: np.ndarray, rate: float) -> Dict[str, Any]:
    n = int(len(scores))
    if n <= 0:
        return {"selected": 0, "hit_rate": None}
    k = max(1, int(round(float(n) * float(rate))))
    order = np.argsort(scores)[::-1][:k]
    return {
        "selected": int(k),
        "hit_rate": float(np.mean(hits[order])) if len(order) else None,
    }


def _threshold_metrics(scores: np.ndarray, hit13: np.ndarray, hit15: np.ndarray, hit20: np.ndarray, threshold: float) -> Dict[str, Any]:
    mask = scores >= float(threshold)
    count = int(np.sum(mask))
    if count <= 0:
        return {"selected": 0, "signal_rate": 0.0, "hit_1p3": None, "hit_1p5": None, "hit_2p0": None}
    return {
        "selected": count,
        "signal_rate": float(np.mean(mask)),
        "hit_1p3": float(np.mean(hit13[mask])),
        "hit_1p5": float(np.mean(hit15[mask])),
        "hit_2p0": float(np.mean(hit20[mask])),
    }


def simulate_online(feed: Dict[str, Any]) -> Dict[str, Any]:
    events: List[Event] = list(feed["events"])
    if not events:
        return {"skipped": True, "reason": "NO_EVENTS"}

    existing_side = OnlineBucketScorer(cap_pct=10.0, min_samples=24, prior=18.0)
    buyer_global = OnlineBucketScorer(cap_pct=8.0, min_samples=30, prior=18.0)
    buyer_context = OnlineBucketScorer(cap_pct=8.0, min_samples=18, prior=18.0)

    scores: Dict[str, List[float]] = defaultdict(list)
    matured: List[Event] = []
    m_idx = 0
    seen_global = 0

    for ev in events:
        cutoff = float(ev.ts) - float(HORIZON_SEC)
        while m_idx < len(events) and float(events[m_idx].ts) <= cutoff:
            done = events[m_idx]
            signed_under = float(done.underlying_move_end_pct) if done.side == "CE" else -float(done.underlying_move_end_pct)
            existing_side.update(
                (done.symbol, done.side),
                conf=done.base_score,
                hit13=done.hit_1p3,
                hit15=done.hit_1p5,
                hit20=done.hit_2p0,
                maxret_pct=done.contract_move_max_pct,
                signed_under_move_pct=signed_under,
            )
            buyer_global.update(
                "GLOBAL",
                conf=done.base_score,
                hit13=done.hit_1p3,
                hit15=done.hit_1p5,
                hit20=done.hit_2p0,
                maxret_pct=done.contract_move_max_pct,
                signed_under_move_pct=signed_under,
            )
            buyer_context.update(
                (done.symbol_type, done.side, done.time_bucket, done.auto_quality_pass, done.conf_bucket),
                conf=done.base_score,
                hit13=done.hit_1p3,
                hit15=done.hit_1p5,
                hit20=done.hit_2p0,
                maxret_pct=done.contract_move_max_pct,
                signed_under_move_pct=signed_under,
            )
            m_idx += 1
            seen_global += 1

        scores["base_conf"].append(ev.base_score)

        s1, _ = existing_side.score(
            base_score=ev.base_score,
            bucket_keys=[(ev.symbol, ev.side)],
            target="hit15_sum",
            objective="existing_underlying",
            weights=[1.0],
        )
        scores["existing_live_symbol_side"].append(s1)

        s2, _ = buyer_global.score(
            base_score=ev.base_score,
            bucket_keys=["GLOBAL"],
            target="hit15_sum",
            objective="buyer_contract",
            weights=[1.0],
        )
        scores["buyer_global_1p5"].append(s2)

        s3, _ = buyer_context.score(
            base_score=ev.base_score,
            bucket_keys=[
                (ev.symbol_type, ev.side, ev.time_bucket, ev.auto_quality_pass, ev.conf_bucket),
                (ev.symbol_type, ev.side, ev.time_bucket),
                (ev.symbol_type, ev.side),
                ev.side,
            ],
            target="hit15_sum",
            objective="buyer_contract",
            weights=[0.40, 0.25, 0.20, 0.15],
        )
        scores["buyer_context_1p5"].append(s3)

    hit13 = np.asarray([e.hit_1p3 for e in events], dtype=np.int32)
    hit15 = np.asarray([e.hit_1p5 for e in events], dtype=np.int32)
    hit20 = np.asarray([e.hit_2p0 for e in events], dtype=np.int32)
    maxret = np.asarray([e.contract_move_max_pct for e in events], dtype=np.float32)

    variants: Dict[str, Any] = {}
    for name, vals in scores.items():
        arr = np.asarray(vals, dtype=np.float32)
        row: Dict[str, Any] = {
            "mean_score": float(np.mean(arr)),
            "threshold_allow": _threshold_metrics(arr, hit13, hit15, hit20, ALLOW_THRESHOLD),
            "top_rate": {
                "5pct": {
                    "hit_1p3": _top_rate_metrics(arr, hit13, 0.05)["hit_rate"],
                    "hit_1p5": _top_rate_metrics(arr, hit15, 0.05)["hit_rate"],
                    "hit_2p0": _top_rate_metrics(arr, hit20, 0.05)["hit_rate"],
                    "selected": _top_rate_metrics(arr, hit15, 0.05)["selected"],
                },
                "10pct": {
                    "hit_1p3": _top_rate_metrics(arr, hit13, 0.10)["hit_rate"],
                    "hit_1p5": _top_rate_metrics(arr, hit15, 0.10)["hit_rate"],
                    "hit_2p0": _top_rate_metrics(arr, hit20, 0.10)["hit_rate"],
                    "selected": _top_rate_metrics(arr, hit15, 0.10)["selected"],
                },
            },
            "score_vs_maxret_corr": float(np.corrcoef(arr, maxret)[0, 1]) if len(arr) > 2 else None,
        }
        variants[name] = row

    return {
        "date": feed["date"],
        "raw_rows_deduped": int(feed["raw_rows_deduped"]),
        "eval_events": int(len(events)),
        "overall_hits": {
            "hit_1p3": float(np.mean(hit13)),
            "hit_1p5": float(np.mean(hit15)),
            "hit_2p0": float(np.mean(hit20)),
        },
        "variants": variants,
        "adaptive_samples_seen_end": int(seen_global),
    }


def build_carry_stats(events: List[Event], objective: str) -> OnlineBucketScorer:
    scorer = OnlineBucketScorer(cap_pct=8.0 if objective == "buyer_contract" else 10.0, min_samples=24, prior=18.0)
    for ev in events:
        signed_under = float(ev.underlying_move_end_pct) if ev.side == "CE" else -float(ev.underlying_move_end_pct)
        bucket = (ev.symbol, ev.side) if objective == "existing_underlying" else (ev.symbol_type, ev.side, ev.time_bucket, ev.auto_quality_pass, ev.conf_bucket)
        scorer.update(
            bucket,
            conf=ev.base_score,
            hit13=ev.hit_1p3,
            hit15=ev.hit_1p5,
            hit20=ev.hit_2p0,
            maxret_pct=ev.contract_move_max_pct,
            signed_under_move_pct=signed_under,
        )
        if objective == "buyer_contract":
            scorer.update(
                "GLOBAL",
                conf=ev.base_score,
                hit13=ev.hit_1p3,
                hit15=ev.hit_1p5,
                hit20=ev.hit_2p0,
                maxret_pct=ev.contract_move_max_pct,
                signed_under_move_pct=signed_under,
            )
    return scorer


def simulate_carryover(train_feed: Dict[str, Any], test_feed: Dict[str, Any]) -> Dict[str, Any]:
    train_events: List[Event] = list(train_feed["events"])
    test_events: List[Event] = list(test_feed["events"])
    if not train_events or not test_events:
        return {"skipped": True}

    existing = build_carry_stats(train_events, "existing_underlying")
    buyer = build_carry_stats(train_events, "buyer_contract")

    scores: Dict[str, List[float]] = defaultdict(list)
    for ev in test_events:
        scores["base_conf"].append(ev.base_score)
        s1, _ = existing.score(
            base_score=ev.base_score,
            bucket_keys=[(ev.symbol, ev.side)],
            target="hit15_sum",
            objective="existing_underlying",
            weights=[1.0],
        )
        scores["carry_existing_side"].append(s1)
        s2, _ = buyer.score(
            base_score=ev.base_score,
            bucket_keys=[
                (ev.symbol_type, ev.side, ev.time_bucket, ev.auto_quality_pass, ev.conf_bucket),
                (ev.symbol_type, ev.side, ev.time_bucket),
                (ev.symbol_type, ev.side),
                ev.side,
                "GLOBAL",
            ],
            target="hit15_sum",
            objective="buyer_contract",
            weights=[0.35, 0.20, 0.15, 0.10, 0.20],
        )
        scores["carry_buyer_context"].append(s2)

    hit13 = np.asarray([e.hit_1p3 for e in test_events], dtype=np.int32)
    hit15 = np.asarray([e.hit_1p5 for e in test_events], dtype=np.int32)
    hit20 = np.asarray([e.hit_2p0 for e in test_events], dtype=np.int32)

    out: Dict[str, Any] = {
        "train_date": train_feed["date"],
        "test_date": test_feed["date"],
        "test_eval_events": int(len(test_events)),
        "variants": {},
    }
    for name, vals in scores.items():
        arr = np.asarray(vals, dtype=np.float32)
        out["variants"][name] = {
            "threshold_allow": _threshold_metrics(arr, hit13, hit15, hit20, ALLOW_THRESHOLD),
            "top_rate": {
                "5pct": {
                    "hit_1p3": _top_rate_metrics(arr, hit13, 0.05)["hit_rate"],
                    "hit_1p5": _top_rate_metrics(arr, hit15, 0.05)["hit_rate"],
                    "hit_2p0": _top_rate_metrics(arr, hit20, 0.05)["hit_rate"],
                    "selected": _top_rate_metrics(arr, hit15, 0.05)["selected"],
                },
                "10pct": {
                    "hit_1p3": _top_rate_metrics(arr, hit13, 0.10)["hit_rate"],
                    "hit_1p5": _top_rate_metrics(arr, hit15, 0.10)["hit_rate"],
                    "hit_2p0": _top_rate_metrics(arr, hit20, 0.10)["hit_rate"],
                    "selected": _top_rate_metrics(arr, hit15, 0.10)["selected"],
                },
            },
        }
    return out


def run_research() -> Dict[str, Any]:
    feeds = [load_feed(path) for path in FEED_FILES]
    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "research_only_no_deploy",
        "horizon_min": round(HORIZON_SEC / 60.0, 2),
        "dedup_gap_sec": float(DEDUP_GAP_SEC),
        "threshold_allow": float(ALLOW_THRESHOLD),
        "feed_files": [str(p) for p in FEED_FILES],
        "notes": [
            "These feed files are runtime snapshots, not raw feature vectors.",
            "So this validates live overlay/context adaptation, not direct feature-weight mutation.",
            "Buyer targets use forward max contract move within 30 minutes.",
        ],
        "days": {},
        "carryover": [],
    }

    for feed in feeds:
        report["days"][feed["date"]] = simulate_online(feed)

    for i, src in enumerate(feeds):
        for j, dst in enumerate(feeds):
            if i == j:
                continue
            report["carryover"].append(simulate_carryover(src, dst))
    return report


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_ts()
    out_json = LOGS_DIR / f"data_feed_live_adaptive_research_{stamp}.json"
    out_md = LOGS_DIR / f"data_feed_live_adaptive_research_{stamp}.md"
    latest_json = LOGS_DIR / "data_feed_live_adaptive_research_latest.json"
    latest_md = LOGS_DIR / "data_feed_live_adaptive_research_latest.md"

    payload = json.dumps(report, indent=2, default=json_safe)
    out_json.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")

    lines: List[str] = [
        "# Data Feed Live Adaptive Research",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Horizon: `{report['horizon_min']} min`",
        f"- Dedupe gap: `{report['dedup_gap_sec']} sec`",
        f"- Allow threshold: `{report['threshold_allow']}`",
        "",
    ]
    for day, payload_day in (report.get("days", {}) or {}).items():
        lines.extend(
            [
                f"## {day}",
                f"- eval_events: `{payload_day.get('eval_events')}`",
                f"- overall hits: `1.3x={_round(payload_day['overall_hits']['hit_1p3'])}` `1.5x={_round(payload_day['overall_hits']['hit_1p5'])}` `2.0x={_round(payload_day['overall_hits']['hit_2p0'])}`",
            ]
        )
        for name, row in (payload_day.get("variants", {}) or {}).items():
            t = row["threshold_allow"]
            top5 = row["top_rate"]["5pct"]
            top10 = row["top_rate"]["10pct"]
            lines.append(
                f"- `{name}`: allow sel=`{t['selected']}` rate=`{_round(t['signal_rate'])}` "
                f"allow hits `1.3x={_round(t['hit_1p3'])}` `1.5x={_round(t['hit_1p5'])}` `2.0x={_round(t['hit_2p0'])}` "
                f"| top5 `1.5x={_round(top5['hit_1p5'])}` `2.0x={_round(top5['hit_2p0'])}` "
                f"| top10 `1.5x={_round(top10['hit_1p5'])}` `2.0x={_round(top10['hit_2p0'])}` "
                f"| corr=`{_round(row.get('score_vs_maxret_corr'))}`"
            )
        lines.append("")

    lines.append("## Carryover")
    for row in report.get("carryover", []):
        lines.append(f"- `{row['train_date']} -> {row['test_date']}`")
        for name, vr in (row.get("variants", {}) or {}).items():
            t = vr["threshold_allow"]
            top10 = vr["top_rate"]["10pct"]
            lines.append(
                f"  - `{name}` allow hits `1.3x={_round(t['hit_1p3'])}` `1.5x={_round(t['hit_1p5'])}` "
                f"sel=`{t['selected']}` | top10 `1.5x={_round(top10['hit_1p5'])}` `2.0x={_round(top10['hit_2p0'])}`"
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
