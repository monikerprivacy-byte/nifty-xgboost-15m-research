from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import backfill_buyer_flow_daily_archives as backfill


def test_backfill_gateway_market_now_local_uses_project_market_timezone() -> None:
    gateway = backfill.BuyerFlowBackfillGateway()
    naive = datetime(2026, 4, 6, 9, 35, 0)
    aware_utc = datetime(2026, 4, 6, 4, 5, 0, tzinfo=ZoneInfo("UTC"))

    assert gateway._market_now_local(naive).isoformat() == "2026-04-06T09:35:00+05:30"
    assert gateway._market_now_local(aware_utc).isoformat() == "2026-04-06T09:35:00+05:30"


def test_rebuild_state_handles_snapshot_records_without_live_gateway_ist(tmp_path) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    ts = datetime(2026, 4, 6, 9, 35, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    rec = {
        "ts_iso": ts.isoformat(),
        "symbol": "NIFTY",
        "side": "CE",
        "contract_ltp": 250.0,
        "contract_source": "DHAN_WS_LIVE",
        "contract_tick_flow_source": "DHAN_WS_LIVE",
        "contract_tick_flow_age_sec": 2.0,
        "contract_total_buy_qty": 120000,
        "contract_total_sell_qty": 90000,
        "trade": "AVOID",
        "tick_volume_delta": 150.0,
        "tick_oi_delta": 20.0,
        "tick_updated_at": ts.isoformat(),
        "selected_contract_key": "NIFTY|CE|2026-04-09|22800",
    }
    snapshot_path.write_text(json.dumps(rec, ensure_ascii=True) + "\n", encoding="utf-8")

    payload, records, errors = backfill._rebuild_state([snapshot_path], "2026-04-06")

    assert records == 1
    assert errors == []
    assert payload is not None
    assert payload["session_date"] == "2026-04-06"
    assert payload["totals"]["samples"] == 1
