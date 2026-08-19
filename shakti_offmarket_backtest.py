#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "research_output"
TRADE_LEARNING_PATH = PROJECT_ROOT / "data" / "live_trade_learning.csv"

from duckdb_chunk_query import DuckDBChunkQuery


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _system_windows() -> Tuple[int, int]:
    dna = _load_json(PROJECT_ROOT / "system_dna.json")
    mh = dna.get("model_health", {}) if isinstance(dna, dict) else {}
    return int(mh.get("seq_len", 20) or 20), int(mh.get("forward_window", 3) or 3)


def _candidate_keys() -> List[Dict[str, Any]]:
    smart = _load_json(OUTPUT_DIR / "smart_research_latest.json")
    candidates = []
    for row in ((smart.get("pattern_report", {}) or {}).get("patterns", []) or [])[:12]:
        if not isinstance(row, dict):
            continue
        candidates.append({
            "symbol": str(row.get("symbol", "")),
            "side": str(row.get("side", row.get("option_type", ""))),
            "hour": str(row.get("hour", "")),
            "seq_bucket": str(row.get("seq_bucket", "")),
            "vol_bucket": str(row.get("vol_bucket", "")),
            "oi_bucket": str(row.get("oi_bucket", "")),
            "discovery_rows": int(row.get("rows", 0) or 0),
            "discovery_hit_rate_1p5x": float(row.get("hit_rate_1p5x", 0.0) or 0.0),
            "discovery_avg_fwd_ret": float(row.get("avg_fwd_ret", 0.0) or 0.0),
        })
    return candidates


def _agg(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    rows = list(rows)
    total = sum(int(r.get("rows", 0) or 0) for r in rows)
    if total <= 0:
        return {"rows": 0, "hit_rate_1p5x": 0.0, "hit_rate_3p0x": 0.0, "avg_fwd_ret": 0.0, "days": 0}
    hit1 = sum(float(r.get("hit_1p5", 0.0) or 0.0) for r in rows)
    hit3 = sum(float(r.get("hit_3p0", 0.0) or 0.0) for r in rows)
    sum_ret = sum(float(r.get("sum_fwd_ret", 0.0) or 0.0) for r in rows)
    return {
        "rows": int(total),
        "days": len({str(r.get("date")) for r in rows}),
        "hit_rate_1p5x": round(hit1 / total, 4),
        "hit_rate_3p0x": round(hit3 / total, 4),
        "avg_fwd_ret": round(sum_ret / total, 6),
    }


def _grade(train: Dict[str, Any], test: Dict[str, Any]) -> str:
    if test.get("rows", 0) < 25 or test.get("days", 0) < 3:
        return "insufficient_holdout"
    if test.get("hit_rate_1p5x", 0.0) >= 0.58 and test.get("avg_fwd_ret", 0.0) > 0:
        if abs(test.get("hit_rate_1p5x", 0.0) - train.get("hit_rate_1p5x", 0.0)) <= 0.25:
            return "candidate"
        return "unstable_candidate"
    if test.get("hit_rate_1p5x", 0.0) >= 0.50 and test.get("avg_fwd_ret", 0.0) > 0:
        return "watch"
    return "reject"


def _query_daily_buckets(seq_len: int, forward_window: int, lookback_days: int, symbols: List[str]) -> List[Dict[str, Any]]:
    placeholders = ", ".join("?" for _ in symbols)
    seq_bars = max(5, int(seq_len))
    fwd_bars = max(1, int(forward_window))
    query = f"""
    WITH base AS (
        SELECT
            date,
            ts,
            symbol,
            strike,
            option_type,
            expiry_date,
            close,
            vol,
            oi,
            underlying_price,
            lag(close, {seq_bars - 1}) OVER part AS close_seq_ago,
            avg(vol) OVER win AS vol_avg,
            avg(oi) OVER win AS oi_avg,
            lead(close, {fwd_bars}) OVER part AS close_fwd,
            count(*) OVER win AS bars_ready
        FROM intraday_options_data
        WHERE date >= (
            SELECT max(date) - INTERVAL '{max(10, int(lookback_days))} day'
            FROM intraday_options_data
        )
          AND symbol IN ({placeholders})
        WINDOW
            part AS (
                PARTITION BY date, symbol, strike, option_type, expiry_date
                ORDER BY ts
            ),
            win AS (
                PARTITION BY date, symbol, strike, option_type, expiry_date
                ORDER BY ts
                ROWS BETWEEN {seq_bars - 1} PRECEDING AND CURRENT ROW
            )
    ),
    bucketed AS (
        SELECT
            date,
            symbol,
            option_type,
            strftime(ts, '%H') AS hour_bucket,
            CASE
                WHEN close_seq_ago IS NULL OR close_seq_ago <= 0 OR close <= 0 OR close_fwd IS NULL OR close_fwd <= 0 THEN NULL
                ELSE (close / close_seq_ago) - 1.0
            END AS seq_ret,
            CASE
                WHEN close IS NULL OR close <= 0 OR close_fwd IS NULL OR close_fwd <= 0 THEN NULL
                ELSE (close_fwd / close) - 1.0
            END AS fwd_ret,
            CASE WHEN vol_avg IS NULL OR vol_avg <= 0 THEN NULL ELSE vol / vol_avg END AS vol_ratio,
            CASE WHEN oi_avg IS NULL OR oi_avg <= 0 THEN NULL ELSE oi / oi_avg END AS oi_ratio,
            bars_ready
        FROM base
    ),
    labeled AS (
        SELECT
            date,
            symbol,
            option_type,
            hour_bucket,
            CASE
                WHEN seq_ret >= 0.030 THEN 'SEQ_UP_STRONG'
                WHEN seq_ret >= 0.010 THEN 'SEQ_UP'
                WHEN seq_ret <= -0.030 THEN 'SEQ_DOWN_STRONG'
                WHEN seq_ret <= -0.010 THEN 'SEQ_DOWN'
                ELSE 'SEQ_FLAT'
            END AS seq_bucket,
            CASE
                WHEN vol_ratio >= 1.50 THEN 'VOL_HIGH'
                WHEN vol_ratio >= 1.00 THEN 'VOL_OK'
                ELSE 'VOL_LOW'
            END AS vol_bucket,
            CASE
                WHEN oi_ratio >= 1.05 THEN 'OI_BUILD'
                WHEN oi_ratio <= 0.95 THEN 'OI_DROP'
                ELSE 'OI_FLAT'
            END AS oi_bucket,
            fwd_ret
        FROM bucketed
        WHERE bars_ready >= {seq_bars}
          AND seq_ret IS NOT NULL
          AND fwd_ret IS NOT NULL
          AND vol_ratio IS NOT NULL
          AND oi_ratio IS NOT NULL
    )
    SELECT
        date,
        symbol,
        option_type,
        hour_bucket,
        seq_bucket,
        vol_bucket,
        oi_bucket,
        count(*) AS rows,
        sum(CASE WHEN fwd_ret >= 0.015 THEN 1 ELSE 0 END) AS hit_1p5,
        sum(CASE WHEN fwd_ret >= 0.030 THEN 1 ELSE 0 END) AS hit_3p0,
        sum(fwd_ret) AS sum_fwd_ret
    FROM labeled
    GROUP BY 1,2,3,4,5,6,7
    HAVING count(*) >= 3
    """
    dq = DuckDBChunkQuery()
    try:
        return dq.conn.execute(query, symbols).fetchdf().to_dict(orient="records")
    finally:
        dq.close()


def build_offmarket_backtest(lookback_days: int = 120, holdout_days: int = 15) -> Dict[str, Any]:
    seq_len, forward_window = _system_windows()
    candidates = _candidate_keys()
    symbols = sorted({c["symbol"] for c in candidates if c.get("symbol")}) or ["NIFTY", "BANKNIFTY"]
    rows = _query_daily_buckets(seq_len, forward_window, lookback_days, symbols)
    dates = sorted({str(r.get("date")) for r in rows})
    holdout_dates = set(dates[-max(3, min(holdout_days, len(dates))):])

    by_key: Dict[Tuple[str, str, str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row.get("symbol", "")),
            str(row.get("option_type", "")),
            str(row.get("hour_bucket", "")),
            str(row.get("seq_bucket", "")),
            str(row.get("vol_bucket", "")),
            str(row.get("oi_bucket", "")),
        )
        by_key[key].append(row)

    validations: List[Dict[str, Any]] = []
    for candidate in candidates:
        key = (
            candidate["symbol"],
            candidate["side"],
            candidate["hour"],
            candidate["seq_bucket"],
            candidate["vol_bucket"],
            candidate["oi_bucket"],
        )
        key_rows = by_key.get(key, [])
        train_rows = [r for r in key_rows if str(r.get("date")) not in holdout_dates]
        test_rows = [r for r in key_rows if str(r.get("date")) in holdout_dates]
        train = _agg(train_rows)
        test = _agg(test_rows)
        grade = _grade(train, test)
        validations.append({
            "key": {
                "symbol": candidate["symbol"],
                "side": candidate["side"],
                "hour": candidate["hour"],
                "seq_bucket": candidate["seq_bucket"],
                "vol_bucket": candidate["vol_bucket"],
                "oi_bucket": candidate["oi_bucket"],
            },
            "discovery": {
                "rows": candidate["discovery_rows"],
                "hit_rate_1p5x": round(candidate["discovery_hit_rate_1p5x"], 4),
                "avg_fwd_ret": round(candidate["discovery_avg_fwd_ret"], 6),
            },
            "train": train,
            "holdout": test,
            "grade": grade,
            "action": "promote_to_watchlist" if grade in {"candidate", "watch"} else "keep_research_only",
        })

    validations.sort(
        key=lambda x: (
            {"candidate": 4, "watch": 3, "unstable_candidate": 2, "insufficient_holdout": 1, "reject": 0}.get(x["grade"], 0),
            x["holdout"].get("hit_rate_1p5x", 0.0),
            x["holdout"].get("rows", 0),
        ),
        reverse=True,
    )
    report = {
        "generated_at": datetime.now().isoformat(),
        "mode": "offmarket_walk_forward",
        "seq_len": seq_len,
        "forward_window": forward_window,
        "lookback_days": lookback_days,
        "holdout_days": holdout_days,
        "date_count": len(dates),
        "holdout_date_range": [min(holdout_dates) if holdout_dates else "", max(holdout_dates) if holdout_dates else ""],
        "candidate_count": len(candidates),
        "validated": validations,
        "top_watchlist": [v for v in validations if v["grade"] in {"candidate", "watch"}][:8],
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "offmarket_backtest_latest.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    return report


def build_model_mistake_report() -> Dict[str, Any]:
    rows: List[Dict[str, str]] = []
    if TRADE_LEARNING_PATH.exists():
        with TRADE_LEARNING_PATH.open() as f:
            rows = list(csv.DictReader(f))

    buckets: Dict[Tuple[str, str], Dict[str, Any]] = defaultdict(lambda: {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0, "high_conf_losses": 0})
    for row in rows:
        key = (str(row.get("symbol", "")), str(row.get("option_type", "")))
        pnl = float(row.get("pnl") or 0.0)
        conf = float(row.get("confidence") or 0.0)
        b = buckets[key]
        b["trades"] += 1
        b["pnl"] += pnl
        if pnl > 0:
            b["wins"] += 1
        else:
            b["losses"] += 1
            if conf >= 50:
                b["high_conf_losses"] += 1

    summaries = []
    for (symbol, side), b in buckets.items():
        trades = max(1, int(b["trades"]))
        win_rate = b["wins"] / trades
        avg_pnl = b["pnl"] / trades
        status = "ok"
        if trades >= 3 and win_rate < 0.35 and avg_pnl < 0:
            status = "model_mistake_watch"
        summaries.append({
            "symbol": symbol,
            "side": side,
            "trades": int(b["trades"]),
            "win_rate": round(win_rate, 4),
            "avg_pnl": round(avg_pnl, 2),
            "total_pnl": round(float(b["pnl"]), 2),
            "high_conf_losses": int(b["high_conf_losses"]),
            "status": status,
            "correction": "lower confidence or require pattern/backtest confirmation" if status == "model_mistake_watch" else "none",
        })
    summaries.sort(key=lambda x: (x["status"] != "model_mistake_watch", x["avg_pnl"]))
    report = {
        "generated_at": datetime.now().isoformat(),
        "source": str(TRADE_LEARNING_PATH),
        "rows": len(rows),
        "mistake_watch": [x for x in summaries if x["status"] == "model_mistake_watch"],
        "summaries": summaries,
        "rule": "This is a confidence correction watchlist, not a live trade instruction.",
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "model_mistake_report_latest.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    return report


def build_live_pick_guard_report() -> Dict[str, Any]:
    import urllib.request

    state: Dict[str, Any] = {}
    health: Dict[str, Any] = {}
    try:
        with urllib.request.urlopen("http://127.0.0.1:8900/api/state", timeout=8) as resp:
            state = json.loads(resp.read().decode("utf-8"))
        with urllib.request.urlopen("http://127.0.0.1:8900/api/health", timeout=8) as resp:
            health = json.loads(resp.read().decode("utf-8"))
    except Exception:
        pass

    backtest = _load_json(OUTPUT_DIR / "offmarket_backtest_latest.json")
    mistake = _load_json(OUTPUT_DIR / "model_mistake_report_latest.json")
    watch_keys = {
        (w.get("key", {}).get("symbol"), w.get("key", {}).get("side")): w
        for w in (backtest.get("top_watchlist", []) or [])
        if isinstance(w, dict)
    }
    mistake_keys = {
        (m.get("symbol"), m.get("side")): m for m in (mistake.get("mistake_watch", []) or [])
        if isinstance(m, dict)
    }

    picks: List[Dict[str, Any]] = []
    market = state.get("market", {}) if isinstance(state.get("market"), dict) else {}
    for symbol, row in market.items():
        if not isinstance(row, dict):
            continue
        side = str(row.get("bias") or row.get("side") or "").upper()
        if side not in {"CE", "PE"}:
            continue
        key = (str(symbol), side)
        confidence = float(row.get("confidence_final", row.get("confidence", 0.0)) or 0.0)
        pattern = watch_keys.get(key)
        mistake_row = mistake_keys.get(key)
        block_reasons = []
        if row.get("trade") == "AVOID":
            block_reasons.append("gateway_trade_avoid")
        if row.get("entry_block_reason"):
            block_reasons.append(str(row.get("entry_block_reason")))
        if health.get("market_session_phase") != "OPEN":
            block_reasons.append("market_not_open")
        if not pattern:
            block_reasons.append("no_walk_forward_pattern")
        if mistake_row:
            block_reasons.append("model_mistake_watch")
        score = confidence
        if pattern:
            score += 15.0 * float(pattern.get("holdout", {}).get("hit_rate_1p5x", 0.0) or 0.0)
        if mistake_row:
            score -= 20.0
        score -= min(35.0, 6.0 * len(block_reasons))
        picks.append({
            "symbol": str(symbol),
            "side": side,
            "score": round(score, 2),
            "confidence": round(confidence, 2),
            "trade": row.get("trade"),
            "pattern_grade": pattern.get("grade") if pattern else "",
            "pattern_holdout": pattern.get("holdout") if pattern else {},
            "block_reasons": block_reasons,
            "allowed_for_live_pick": not block_reasons and score >= 65.0,
        })

    picks.sort(key=lambda x: x["score"], reverse=True)
    report = {
        "generated_at": datetime.now().isoformat(),
        "market_session_phase": health.get("market_session_phase", ""),
        "mode": "live_pick_guard",
        "picks": picks[:12],
        "note": "Use as candidate board only. Execution must remain behind gateway safety gates.",
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "live_pick_guard_latest.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    return report


def build_all_reports() -> Dict[str, Any]:
    backtest = build_offmarket_backtest()
    mistake = build_model_mistake_report()
    live_pick = build_live_pick_guard_report()
    payload = {
        "generated_at": datetime.now().isoformat(),
        "offmarket_backtest": {
            "candidate_count": backtest.get("candidate_count", 0),
            "watchlist_count": len(backtest.get("top_watchlist", []) or []),
        },
        "mistakes": {
            "rows": mistake.get("rows", 0),
            "mistake_watch_count": len(mistake.get("mistake_watch", []) or []),
        },
        "live_pick": {
            "picks": len(live_pick.get("picks", []) or []),
            "allowed": sum(1 for p in (live_pick.get("picks", []) or []) if p.get("allowed_for_live_pick")),
        },
    }
    (OUTPUT_DIR / "auto_backtest_ops_latest.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    return payload


if __name__ == "__main__":
    print(json.dumps(build_all_reports(), indent=2, default=str))
