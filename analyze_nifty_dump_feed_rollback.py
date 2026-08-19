from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import live_gateway
from utils.live_dump_reader import load_session_rows


LOCAL_OFFSET = "+05:30"
DATE = "2026-03-16"
SYMBOL = "NIFTY"
STRIKE = 23150.0
EXPIRY = "2026-03-17"
LOT_SIZE = 50
CAPTURE_TOLERANCE_SEC = 60.0


@dataclass(frozen=True)
class Scenario:
    name: str
    side: str
    start: str
    end: str
    note: str


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        name="morning_pe_0955_1130",
        side="PE",
        start="2026-03-16T09:55:00+05:30",
        end="2026-03-16T11:30:00+05:30",
        note="Single PE continuation ride from the morning evidence window.",
    ),
    Scenario(
        name="ce_mid_1055_1130",
        side="CE",
        start="2026-03-16T10:55:00+05:30",
        end="2026-03-16T11:30:00+05:30",
        note="CE continuation window from 10:55 to 11:30.",
    ),
    Scenario(
        name="ce_long_1055_1445",
        side="CE",
        start="2026-03-16T10:55:00+05:30",
        end="2026-03-16T14:45:00+05:30",
        note="Single CE ride held from 10:55 toward 14:45 with auto-trend management.",
    ),
    Scenario(
        name="ce_blind_1345_1445",
        side="CE",
        start="2026-03-16T13:45:00+05:30",
        end="2026-03-16T14:45:00+05:30",
        note="Blind CE entry at 13:45 without gate conversion.",
    ),
    Scenario(
        name="ce_gate_142532_1445",
        side="CE",
        start="2026-03-16T14:25:32+05:30",
        end="2026-03-16T14:45:00+05:30",
        note="CE re-entry from the 14:25:32 survivable window.",
    ),
    Scenario(
        name="ce_gate_143649_1445",
        side="CE",
        start="2026-03-16T14:36:49+05:30",
        end="2026-03-16T14:45:00+05:30",
        note="CE re-entry from the 14:36:49 survivable window.",
    ),
)


def parse_ts(raw: Any) -> datetime:
    text = str(raw or "")
    if not text:
        raise ValueError("empty timestamp")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    if "T" in text and ("+" not in text[10:] and "-" not in text[10:]):
        text = text + LOCAL_OFFSET
    return datetime.fromisoformat(text)


def load_rows(rows: list[dict[str, Any]], side: str, start: str, end: str) -> list[dict[str, Any]]:
    start_dt = parse_ts(start)
    end_dt = parse_ts(end)
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("record_type"):
            continue
        if row.get("symbol") != SYMBOL or row.get("option_type") != side:
            continue
        if float(row.get("strike") or 0.0) != STRIKE:
            continue
        if str(row.get("expiry_date") or "") != EXPIRY:
            continue
        if row.get("contract_ltp") is None:
            continue
        ts_iso = str(row.get("ts_iso") or "")
        ts = parse_ts(ts_iso)
        if ts < start_dt or ts > end_dt:
            continue
        copied = dict(row)
        copied["_ts"] = ts
        unique[ts_iso] = copied
    return [unique[key] for key in sorted(unique)]


def build_gateway() -> live_gateway.LiveGateway:
    gateway = live_gateway.LiveGateway()
    gateway.state["config"] = json.loads(Path("data/live_gateway_config.json").read_text())
    gateway.state["closed_trades"] = []
    gateway.state["positions"] = {}
    gateway._append_trade_log = lambda *args, **kwargs: None
    gateway._append_trade_learning_row = lambda *args, **kwargs: None
    gateway._refresh_performance_metrics = lambda *args, **kwargs: None
    gateway._mark_reentry_block = lambda *args, **kwargs: None
    gateway._save_positions = lambda *args, **kwargs: None
    return gateway


def forced_signal(
    gateway: live_gateway.LiveGateway,
    side: str,
    first_row: dict[str, Any],
    start_ts: str,
) -> dict[str, Any]:
    pm = gateway.state["config"]["ai_position_manager"]
    side_l = side.lower()
    strength = float(
        first_row.get("candidate_prob_pct")
        or first_row.get("selection_confidence_pct")
        or first_row.get("confidence_pct")
        or 50.0
    )
    return {
        "symbol": SYMBOL,
        "option_type": side,
        "adjusted_strike": STRIKE,
        "selected_expiry": EXPIRY,
        "lot_size": LOT_SIZE,
        "target_gain_%": 50.0,
        "stoploss_%": -float(pm[f"auto_trend_structural_stop_pct_{side_l}"]),
        "blast_probability": strength / 100.0,
        "selection_confidence_pct": strength,
        "feed_quality_grade": str(first_row.get("feed_quality_grade") or "AMBER"),
        "signal_selected_at": first_row.get("signal_selected_at") or start_ts,
        "_same_contract_refresh_count": 0,
        "_auto_trend_mode": "CE_BURST" if side == "CE" else "PE_CONTINUATION",
        "_auto_trend_structural_stop_pct": float(pm[f"auto_trend_structural_stop_pct_{side_l}"]),
        "_auto_trend_catastrophic_stop_pct": float(pm[f"auto_trend_catastrophic_stop_pct_{side_l}"]),
        "_auto_trend_partial_trigger_pct": float(pm[f"auto_trend_partial_trigger_pct_{side_l}"]),
        "_auto_trend_partial_book_pct": float(pm[f"auto_trend_partial_book_pct_{side_l}"]),
        "_auto_trend_partial_lock_capture_ratio": float(pm[f"auto_trend_partial_lock_capture_ratio_{side_l}"]),
        "_auto_trend_breakeven_trigger_pct": float(pm[f"auto_trend_breakeven_trigger_pct_{side_l}"]),
        "_auto_trend_trail_trigger_pct": float(pm[f"auto_trend_trail_trigger_pct_{side_l}"]),
        "_auto_trend_trail_gap_pct": float(pm[f"auto_trend_trail_gap_pct_{side_l}"]),
        "_auto_trend_target_extend_trigger_pct": float(pm[f"auto_trend_target_extend_trigger_pct_{side_l}"]),
        "_auto_trend_target_extend_gap_pct": float(pm[f"auto_trend_target_extend_gap_pct_{side_l}"]),
        "_auto_trend_disable_time_exit": bool(pm["auto_trend_disable_time_exit"]),
        "_auto_trend_disable_conf_reversal_exit": bool(pm["auto_trend_disable_conf_reversal_exit"]),
        "_auto_trend_disable_signal_flip_exit": bool(pm["auto_trend_disable_signal_flip_exit"]),
    }


def simulate_source(
    source_name: str,
    rows: list[dict[str, Any]],
    scenario: Scenario,
) -> dict[str, Any]:
    matched_rows = load_rows(rows, scenario.side, scenario.start, scenario.end)
    if not matched_rows:
        return {
            "source": source_name,
            "scenario": scenario.name,
            "note": scenario.note,
            "coverage_ok": False,
            "reason": "no_rows",
        }
    first_row = matched_rows[0]
    requested_start = parse_ts(scenario.start)
    actual_start = first_row["_ts"]
    coverage_gap_sec = round((actual_start - requested_start).total_seconds(), 3)
    coverage_ok = coverage_gap_sec <= CAPTURE_TOLERANCE_SEC
    gateway = build_gateway()
    signal = forced_signal(gateway, scenario.side, first_row, str(first_row["ts_iso"]))
    entry_quote = float(first_row["contract_ltp"])
    position = gateway._open_position(signal, entry_quote)
    gateway.state["positions"][SYMBOL] = position

    for row in matched_rows:
        pos = gateway.state["positions"].get(SYMBOL)
        if not pos:
            break
        ltp = float(row["contract_ltp"])
        pos["ltp"] = ltp
        gateway._update_position_extremes(pos, ltp)
        tick_signal = dict(signal)
        tick_signal["selection_confidence_pct"] = float(
            row.get("candidate_prob_pct")
            or row.get("selection_confidence_pct")
            or row.get("confidence_pct")
            or signal["selection_confidence_pct"]
        )
        tick_signal["feed_quality_grade"] = str(row.get("feed_quality_grade") or signal["feed_quality_grade"])
        gateway._auto_adjust_position(pos, tick_signal)
        if gateway._close_if_needed(SYMBOL, pos, tick_signal, ltp_source="DHAN_WS_LIVE"):
            break

    if gateway.state["positions"].get(SYMBOL):
        pos = gateway.state["positions"][SYMBOL]
        gateway._close_position(SYMBOL, pos, float(matched_rows[-1]["contract_ltp"]), "WINDOW_END")

    closed = gateway.state["closed_trades"]
    total_pnl = round(sum(float(item.get("pnl", 0.0) or 0.0) for item in closed), 2)
    total_records = len(closed)
    entry_count = 1 if total_records else 0
    return {
        "source": source_name,
        "scenario": scenario.name,
        "note": scenario.note,
        "coverage_ok": coverage_ok,
        "coverage_gap_sec": coverage_gap_sec,
        "requested_start": scenario.start,
        "requested_end": scenario.end,
        "actual_start": matched_rows[0]["ts_iso"],
        "actual_end": matched_rows[-1]["ts_iso"],
        "row_count": len(matched_rows),
        "entry_count": entry_count,
        "exit_record_count": total_records,
        "entry_quote": entry_quote,
        "entry_exec": round(float(closed[0].get("entry_price", 0.0) or 0.0), 4) if closed else None,
        "max_ltp": round(max(float(row["contract_ltp"]) for row in matched_rows), 4),
        "min_ltp": round(min(float(row["contract_ltp"]) for row in matched_rows), 4),
        "last_quote": round(float(matched_rows[-1]["contract_ltp"]), 4),
        "net_pnl": total_pnl,
        "trade_records": [
            {
                "status": str(item.get("status") or ""),
                "qty": int(item.get("qty", 0) or 0),
                "entry_price": round(float(item.get("entry_price", 0.0) or 0.0), 4),
                "exit_price": round(float(item.get("exit_price", 0.0) or 0.0), 4),
                "exit_reason": str(item.get("exit_reason") or ""),
                "pnl": round(float(item.get("pnl", 0.0) or 0.0), 2),
                "mfe_pct": round(float(item.get("mfe_pct", 0.0) or 0.0), 2),
                "mae_pct": round(float(item.get("mae_pct", 0.0) or 0.0), 2),
            }
            for item in closed
        ],
    }


def plan_summary(name: str, scenario_names: list[str], results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    picked = [results[key] for key in scenario_names if key in results and results[key].get("coverage_ok")]
    return {
        "plan_name": name,
        "scenario_names": scenario_names,
        "entry_count": int(sum(int(item.get("entry_count", 0) or 0) for item in picked)),
        "net_pnl": round(sum(float(item.get("net_pnl", 0.0) or 0.0) for item in picked), 2),
        "valid_scenarios": [item["scenario"] for item in picked],
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    dump_source, dump_session_rows = load_session_rows(DATE, root=root)
    feed_source, feed_session_rows = load_session_rows(
        DATE,
        explicit_input=root / "data" / "data feed" / "live_intraday_snapshots3.jsonl",
        root=root,
    )
    dump_results = {
        scenario.name: simulate_source(str(dump_source.kind), dump_session_rows, scenario) for scenario in SCENARIOS
    }
    feed_results = {
        scenario.name: simulate_source(str(feed_source.kind), feed_session_rows, scenario)
        for scenario in SCENARIOS
    }

    parity = {}
    for scenario in SCENARIOS:
        dump_item = dump_results[scenario.name]
        feed_item = feed_results[scenario.name]
        if dump_item.get("coverage_ok") and feed_item.get("coverage_ok"):
            parity[scenario.name] = {
                "entry_quote_match": round(float(dump_item["entry_quote"]) - float(feed_item["entry_quote"]), 6) == 0.0,
                "net_pnl_match": round(float(dump_item["net_pnl"]) - float(feed_item["net_pnl"]), 6) == 0.0,
                "max_ltp_match": round(float(dump_item["max_ltp"]) - float(feed_item["max_ltp"]), 6) == 0.0,
                "min_ltp_match": round(float(dump_item["min_ltp"]) - float(feed_item["min_ltp"]), 6) == 0.0,
            }

    plans = {
        "dump_core_two_trade": plan_summary(
            "dump_core_two_trade",
            ["morning_pe_0955_1130", "ce_long_1055_1445"],
            dump_results,
        ),
        "dump_split_three_trade_best_reentry": plan_summary(
            "dump_split_three_trade_best_reentry",
            ["morning_pe_0955_1130", "ce_mid_1055_1130", "ce_gate_143649_1445"],
            dump_results,
        ),
        "dump_split_three_trade_conservative_reentry": plan_summary(
            "dump_split_three_trade_conservative_reentry",
            ["morning_pe_0955_1130", "ce_mid_1055_1130", "ce_gate_142532_1445"],
            dump_results,
        ),
    }

    payload = {
        "date": DATE,
        "symbol": SYMBOL,
        "contract": f"{SYMBOL}|{EXPIRY}|{STRIKE}",
        "method": {
            "entry_source": "dump/feed snapshot rows",
            "execution_engine": "current auto-trend management rules with forced evidence windows",
            "cost_model": {
                "virtual_slippage_pct": 0.15,
                "virtual_spread_half_pct": 0.05,
                "brokerage_per_order": 20.0,
            },
            "qty_model": "current live gateway risk-sized qty using structural stop as opening stop",
        },
        "sources": {
            "dump_source": {
                "path": dump_source.path,
                "kind": dump_source.kind,
                "auto_resolved": bool(dump_source.auto_resolved),
                "row_count": int(dump_source.row_count),
            },
            "data_feed_source": {
                "path": feed_source.path,
                "kind": feed_source.kind,
                "auto_resolved": bool(feed_source.auto_resolved),
                "row_count": int(feed_source.row_count),
            },
        },
        "dump_results": dump_results,
        "feed_results": feed_results,
        "parity_checks": parity,
        "plans": plans,
    }

    out_path = Path("logs/nifty_dump_feed_rollback_20260316.json")
    out_path.write_text(json.dumps(payload, indent=2))
    print(out_path)


if __name__ == "__main__":
    main()
