from __future__ import annotations

import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

import live_gateway as live_gateway_module
from live_gateway import LiveGateway


def _gateway_for_buyer_flow(
    monkeypatch: pytest.MonkeyPatch,
    *,
    now_local: datetime,
) -> LiveGateway:
    class _FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is not None:
                return now_local.replace(tzinfo=tz)
            return now_local

    monkeypatch.setattr(live_gateway_module, "datetime", _FixedDateTime)
    gateway = LiveGateway()
    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {"enabled": False, "connected": False})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {"enabled": False, "connected": False})
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {})
    monkeypatch.setattr(gateway, "_startup_bootstrap_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_buyer_board_snapshot", lambda market, compact=False: {})
    monkeypatch.setattr(gateway, "_model_feature_snapshot", lambda force=False: {})
    monkeypatch.setattr(gateway, "_load_market_close_snapshot", lambda force=False: {})
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_market_now_local", lambda now_dt=None: now_dt if now_dt is not None else now_local)
    monkeypatch.setattr(gateway, "_upstox_sync_lock_active", lambda: False)
    gateway._load_buyer_flow_daily_state()
    return gateway


def test_buyer_flow_daily_accumulates_fallback_and_archives_on_new_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 18, 10, 35, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)

    rec_tick = {
        "ts_iso": now_local.isoformat(),
        "symbol": "NIFTY",
        "side": "CE",
        "contract_ltp": 182.0,
        "contract_source": "DHAN_WS_LIVE",
        "trade": "ALLOWED",
        "tick_volume_delta": 200.0,
        "tick_oi_delta": 50.0,
        "tick_updated_at": now_local.isoformat(),
        "selected_contract_key": "NIFTY|CE|2026-03-26|23650",
    }
    gateway._update_buyer_flow_daily_from_snapshot_record(
        rec_tick,
        now_ts=now_local.timestamp(),
    )
    gateway._update_buyer_flow_daily_from_snapshot_record(
        rec_tick,
        now_ts=now_local.timestamp() + 5.0,
    )

    rec_fb_1 = {
        "ts_iso": (now_local + timedelta(minutes=1)).isoformat(),
        "symbol": "RELIANCE",
        "side": "PE",
        "contract_ltp": 120.0,
        "contract_source": "UPSTOX_WS_LIVE",
        "trade": "AVOID",
        "tick_volume_delta": None,
        "tick_oi_delta": None,
        "selected_contract_key": "RELIANCE|PE|2026-03-26|2900",
    }
    rec_fb_2 = {
        **rec_fb_1,
        "ts_iso": (now_local + timedelta(minutes=4)).isoformat(),
        "contract_ltp": 126.0,
    }
    gateway._update_buyer_flow_daily_from_snapshot_record(
        rec_fb_1,
        now_ts=(now_local + timedelta(minutes=1)).timestamp(),
    )
    gateway._update_buyer_flow_daily_from_snapshot_record(
        rec_fb_2,
        now_ts=(now_local + timedelta(minutes=4)).timestamp(),
    )
    gateway._persist_buyer_flow_daily_state(archive=False)

    payload = gateway._buyer_flow_daily_snapshot(compact=False)
    assert payload["available"] is True
    assert payload["session_date"] == "2026-03-18"
    assert payload["totals"]["tick_buying_total"] == pytest.approx(200.0)
    assert payload["totals"]["ce_tick_buying_total"] == pytest.approx(200.0)
    assert payload["totals"]["tick_buying_per_hit"] == pytest.approx(200.0)
    assert payload["totals"]["tick_hit_rate_pct"] == pytest.approx(33.3333)
    assert payload["totals"]["fallback_share_pct"] == pytest.approx(33.3333)
    assert payload["totals"]["fresh_dhan_depth_rows"] == 0
    assert payload["totals"]["fresh_dhan_depth_share"] == pytest.approx(0.0)
    assert payload["totals"]["fallback_positive_count"] == 1
    assert payload["totals"]["new_money_tick_buying_total"] == pytest.approx(200.0)
    assert payload["totals"]["churn_tick_buying_total"] == pytest.approx(0.0)
    assert payload["totals"]["new_money_share_pct"] == pytest.approx(100.0)
    assert payload["totals"]["churn_share_pct"] == pytest.approx(0.0)
    assert payload["totals"]["symbols_active"] == 2
    assert payload["top_symbols"][0]["symbol"] == "NIFTY"
    assert latest_path.exists()

    next_day = datetime(2026, 3, 19, 10, 0, 0)
    monkeypatch.setattr(gateway, "_market_now_local", lambda now_dt=None: now_dt if now_dt is not None else next_day)
    rec_next_day = {
        "ts_iso": next_day.isoformat(),
        "symbol": "BANKNIFTY",
        "side": "PE",
        "contract_ltp": 310.0,
        "contract_source": "DHAN_WS_LIVE",
        "trade": "AVOID",
        "tick_volume_delta": 75.0,
        "tick_oi_delta": 10.0,
        "tick_updated_at": next_day.isoformat(),
        "selected_contract_key": "BANKNIFTY|PE|2026-03-26|55000",
    }
    gateway._update_buyer_flow_daily_from_snapshot_record(
        rec_next_day,
        now_ts=next_day.timestamp(),
    )

    archive_path = tmp_path / "buyer_flow_daily_20260318.json"
    assert archive_path.exists()
    archived = json.loads(archive_path.read_text(encoding="utf-8"))
    assert archived["session_date"] == "2026-03-18"
    assert archived["totals"]["tick_buying_total"] == pytest.approx(200.0)
    assert gateway._buyer_flow_daily_snapshot(compact=False)["session_date"] == "2026-03-19"


def test_buyer_flow_daily_off_market_uses_close_snapshot_session_archive(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    archive_payload = {
        "session_date": "2026-03-30",
        "generated_at": "2026-03-30T15:29:15.206322",
        "last_update_at": "2026-03-30T15:29:15.204929",
        "last_reset_reason": "INIT_REBUILT_FROM_SNAPSHOTS",
        "totals": {
            "label": "TOTAL",
            "segment": "",
            "samples": 1,
            "live_samples": 1,
            "allowed_samples": 0,
            "fresh_dhan_depth_rows": 0,
            "tick_positive_count": 1,
            "tick_buying_total": 1091025.0,
            "ce_tick_buying_total": 1091025.0,
            "pe_tick_buying_total": 0.0,
            "fallback_positive_count": 0,
            "fallback_positive_score_pct": 0.0,
            "oi_support_count": 0,
            "new_money_positive_count": 0,
            "new_money_tick_buying_total": 0.0,
            "churn_positive_count": 0,
            "churn_tick_buying_total": 0.0,
            "last_at": "2026-03-30T14:53:26.161632",
        },
        "large_ticks": {
            "event_side": "BUY",
            "min_tick_qty": 1000000.0,
            "max_tick_qty": 5000000.0,
            "event_count": 1,
            "ce_event_count": 1,
            "pe_event_count": 0,
            "index_event_count": 1,
            "stock_event_count": 0,
            "total_tick_qty": 1091025.0,
            "largest_tick_qty": 1091025.0,
            "largest_symbol": "NIFTY",
            "largest_side": "CE",
            "largest_at": "2026-03-30T14:53:26.161632",
            "last_at": "2026-03-30T14:53:26.161632",
            "rows": [
                {
                    "ts_iso": "2026-03-30T14:53:26.161632",
                    "tick_updated_at": "2026-03-30T14:53:03.520768",
                    "symbol": "NIFTY",
                    "segment": "INDEX",
                    "side": "CE",
                    "tick_qty": 1091025.0,
                    "underlying": 22366.55,
                    "strike": 22450.0,
                    "expiry_date": "2026-03-30",
                    "contract_ltp": 4.85,
                    "confidence_pct": 45.16,
                    "selection_confidence_pct": 23.04,
                    "composite_confidence_pct": 45.89,
                    "trade": "AVOID",
                    "is_allowed": False,
                    "contract_source": "DHAN_WS_LIVE",
                    "tick_flow_source": "UPSTOX_WS_LIVE",
                    "bucket": "13:30-15:30",
                    "selected_contract_key": "NIFTY|CE|2026-03-30|22450",
                }
            ],
        },
    }
    latest_payload = {
        "session_date": "2026-03-31",
        "generated_at": "",
        "last_update_at": "",
        "last_reset_reason": "INIT_NEW_SESSION",
    }
    (tmp_path / "buyer_flow_daily_20260330.json").write_text(
        json.dumps(archive_payload, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )
    latest_path.write_text(
        json.dumps(latest_payload, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )

    now_local = datetime(2026, 3, 31, 16, 29, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: False)
    monkeypatch.setattr(
        gateway,
        "_load_market_close_snapshot",
        lambda force=False: {"session_date": "2026-03-30", "rows": [{"symbol": "NIFTY"}]},
    )

    gateway._load_buyer_flow_daily_state()
    payload = gateway._buyer_flow_daily_snapshot(compact=False)

    assert payload["session_date"] == "2026-03-30"
    assert payload["available"] is True
    assert payload["archive_path"].endswith("buyer_flow_daily_20260330.json")
    assert payload["large_ticks"]["event_count"] == 1
    assert payload["large_ticks"]["events"][0]["symbol"] == "NIFTY"
    assert payload["large_ticks"]["events"][0]["tick_qty"] == pytest.approx(1091025.0)


def test_append_live_intraday_snapshots_updates_buyer_flow_daily_and_persists_tick_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 18, 10, 40, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)
    gateway.load_config()
    gateway.state["config"]["live_intraday_persist_enabled"] = False
    gateway.state["config"]["live_snapshot_file_enabled"] = True
    gateway.state["config"]["live_intraday_store_live_only"] = False
    gateway.state["config"]["live_intraday_drop_stale_ticks"] = False
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_append_reversal_diagnostics_lines", lambda **kwargs: None)

    tick_updated_at = now_local.isoformat()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "bias": "CE",
            "selected_side": "CE",
            "selected_contract_key": "NIFTY|CE|2026-03-26|23650",
            "underlying": 23620.0,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
            "confidence": 51.2,
            "trade": "ALLOWED",
            "strike": 23650.0,
            "expiry": "2026-03-26",
            "contract_ltp": 182.5,
            "contract_volume": 1200.0,
            "contract_oi": 5200.0,
            "contract_bid_price": 182.0,
            "contract_ask_price": 183.0,
            "contract_bid_qty": 1500,
            "contract_ask_qty": 1800,
            "contract_tbq": 22000.0,
            "contract_tsq": 21000.0,
            "contract_iv": 15.2,
            "contract_delta": 0.41,
            "lot_size": 75,
            "contract_total_buy_qty": 250000.0,
            "contract_total_sell_qty": 2500000.0,
            "ce_volume": 14000.0,
            "ce_oi": 650000.0,
            "ce_selection_confidence": 49.5,
            "ce_confidence_composite": 51.2,
            "ce_tick_volume_delta": 120.0,
            "ce_tick_oi_delta": 40.0,
            "ce_tick_updated_at": tick_updated_at,
            "signal_age_sec": 0.0,
            "signal_refresh_age_sec": 0.0,
            "signal_origin_age_sec": 15.0,
            "signal_anchor_age_sec": 15.0,
            "signal_updated_at": tick_updated_at,
            "signal_selected_at": tick_updated_at,
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
                "min_gain": False,
                "rr_ratio": False,
                "max_stop_pct": True,
            },
        }
    }

    rows_written = gateway._append_live_intraday_snapshots(
        now_ts=now_local.timestamp(),
        force_store=True,
    )

    assert rows_written == 1
    lines = snapshot_path.read_text(encoding="utf-8").strip().splitlines()
    row = json.loads(lines[0])
    assert row["tick_volume_delta"] == pytest.approx(120.0)
    assert row["tick_oi_delta"] == pytest.approx(40.0)
    assert row["tick_updated_at"] == tick_updated_at
    assert row["contract_total_buy_qty"] == 250000
    assert row["contract_total_sell_qty"] == 2500000
    assert row["segment_type"] == "INDEX"
    assert row["dump_quality_class"] == "CLEAN"
    assert row["dump_quality_allow_learning"] is True
    assert latest_path.exists()

    snap = gateway.snapshot(compact=True)
    buyer_flow = snap["buyer_flow_daily"]
    assert buyer_flow["available"] is True
    assert buyer_flow["session_date"] == "2026-03-18"
    assert buyer_flow["totals"]["tick_buying_total"] == pytest.approx(120.0)
    assert buyer_flow["totals"]["allowed_samples"] == 1
    assert buyer_flow["totals"]["fresh_dhan_depth_rows"] == 1
    assert buyer_flow["totals"]["fresh_dhan_depth_share"] == pytest.approx(100.0)
    assert buyer_flow["aggressive_sell_ticks"]["event_count"] == 1
    assert buyer_flow["aggressive_sell_ticks"]["largest_tick_qty"] == pytest.approx(2250000.0)


def test_append_live_intraday_snapshots_treats_sensex_as_index_segment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 18, 11, 10, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)
    gateway.load_config()
    gateway.state["config"]["live_intraday_persist_enabled"] = False
    gateway.state["config"]["live_snapshot_file_enabled"] = True
    gateway.state["config"]["live_intraday_store_live_only"] = False
    gateway.state["config"]["live_intraday_drop_stale_ticks"] = False
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["SENSEX"])
    monkeypatch.setattr(gateway, "_append_reversal_diagnostics_lines", lambda **kwargs: None)

    tick_updated_at = now_local.isoformat()
    gateway.state["market"] = {
        "SENSEX": {
            "symbol": "SENSEX",
            "bias": "CE",
            "selected_side": "CE",
            "selected_contract_key": "SENSEX|CE|2026-03-26|75000",
            "underlying": 75285.15,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
            "confidence": 49.2,
            "trade": "WATCH",
            "strike": 75000.0,
            "expiry": "2026-03-26",
            "contract_ltp": 210.5,
            "contract_volume": 980.0,
            "contract_oi": 4100.0,
            "contract_bid_price": 210.0,
            "contract_ask_price": 211.0,
            "contract_bid_qty": 1200,
            "contract_ask_qty": 1100,
            "contract_tbq": 15000.0,
            "contract_tsq": 14200.0,
            "contract_iv": 13.6,
            "contract_delta": 0.38,
            "lot_size": 20,
            "contract_total_buy_qty": 180000.0,
            "contract_total_sell_qty": 150000.0,
            "ce_volume": 9200.0,
            "ce_oi": 310000.0,
            "ce_selection_confidence": 49.2,
            "ce_confidence_composite": 49.2,
            "ce_tick_volume_delta": 155.0,
            "ce_tick_oi_delta": 30.0,
            "ce_tick_updated_at": tick_updated_at,
            "signal_age_sec": 0.0,
            "signal_refresh_age_sec": 0.0,
            "signal_origin_age_sec": 10.0,
            "signal_anchor_age_sec": 10.0,
            "signal_updated_at": tick_updated_at,
            "signal_selected_at": tick_updated_at,
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
            },
        }
    }

    rows_written = gateway._append_live_intraday_snapshots(
        now_ts=now_local.timestamp(),
        force_store=True,
    )

    assert rows_written == 1
    row = json.loads(snapshot_path.read_text(encoding="utf-8").strip().splitlines()[0])
    assert row["symbol"] == "SENSEX"
    assert row["segment_type"] == "INDEX"
    assert row["dump_quality_class"] == "CLEAN"

    buyer_flow = gateway.snapshot(compact=True)["buyer_flow_daily"]
    assert buyer_flow["available"] is True
    assert buyer_flow["top_symbols"][0]["symbol"] == "SENSEX"
    assert buyer_flow["top_symbols"][0]["segment"] == "INDEX"


def test_append_live_intraday_snapshots_quarantines_broken_dump_rows_from_buyer_flow_daily(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 18, 11, 35, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)
    gateway.load_config()
    gateway.state["config"]["live_intraday_persist_enabled"] = False
    gateway.state["config"]["live_snapshot_file_enabled"] = True
    gateway.state["config"]["live_intraday_store_live_only"] = False
    gateway.state["config"]["live_intraday_drop_stale_ticks"] = False
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_append_reversal_diagnostics_lines", lambda **kwargs: None)

    tick_updated_at = now_local.isoformat()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "bias": "CE",
            "selected_side": "CE",
            "selected_contract_key": "NIFTY|CE|2026-03-26|23650",
            "underlying": 23620.0,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "UPSTOX_WS_LIVE",
            "confidence": 48.1,
            "trade": "AVOID",
            "strike": 23650.0,
            "expiry": "2026-03-26",
            "contract_ltp": 182.5,
            "contract_volume": 1200.0,
            "contract_oi": 5200.0,
            "ce_volume": 14000.0,
            "ce_oi": 650000.0,
            "ce_selection_confidence": 47.5,
            "ce_confidence_composite": 48.1,
            "ce_tick_volume_delta": 120.0,
            "ce_tick_oi_delta": 40.0,
            "ce_tick_updated_at": tick_updated_at,
            "signal_updated_at": tick_updated_at,
            "signal_selected_at": tick_updated_at,
            "live_side_balance_issue": True,
            "live_side_balance_one_sided": True,
            "live_side_balance_pair_issue": True,
            "threshold_pass_breakdown": {
                "direction": False,
                "spike": True,
                "score": False,
                "min_gain": False,
                "rr_ratio": False,
                "max_stop_pct": True,
            },
        }
    }

    rows_written = gateway._append_live_intraday_snapshots(
        now_ts=now_local.timestamp(),
        force_store=True,
    )

    assert rows_written == 1
    row = json.loads(snapshot_path.read_text(encoding="utf-8").strip().splitlines()[0])
    assert row["dump_quality_class"] == "BROKEN"
    assert row["dump_quality_quarantine"] is True
    assert "source_mixed_gt_25pct" in row["dump_quality_reasons"]

    buyer_flow = gateway.snapshot(compact=True)["buyer_flow_daily"]
    assert buyer_flow["available"] is False
    assert latest_path.exists() is False


def test_load_buyer_flow_daily_rebuilds_current_session_from_snapshot_file_when_stronger(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 18, 14, 40, 0)
    latest_path.write_text(
        json.dumps(
            {
                "session_date": "2026-03-18",
                "generated_at": now_local.isoformat(),
                "last_update_at": now_local.isoformat(),
                "last_reset_reason": "INIT_EMPTY",
                "totals": {
                    "label": "TOTAL",
                    "samples": 1,
                    "live_samples": 1,
                    "allowed_samples": 0,
                    "tick_positive_count": 1,
                    "tick_buying_total": 100.0,
                    "ce_tick_buying_total": 100.0,
                    "pe_tick_buying_total": 0.0,
                    "fallback_positive_count": 0,
                    "fallback_positive_score_pct": 0.0,
                    "oi_support_count": 0,
                    "last_at": now_local.isoformat(),
                },
                "segments": {},
                "buckets": {},
                "symbols": {},
            },
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )
    snapshot_rows = [
        {
            "ts": now_local.timestamp(),
            "ts_iso": now_local.isoformat(),
            "symbol": "NIFTY",
            "side": "CE",
            "contract_ltp": 200.0,
            "contract_source": "DHAN_WS_LIVE",
            "trade": "ALLOWED",
            "tick_volume_delta": 120.0,
            "tick_oi_delta": 20.0,
            "tick_updated_at": now_local.isoformat(),
            "selected_contract_key": "NIFTY|CE|2026-03-26|23650",
        },
        {
            "ts": (now_local + timedelta(minutes=4)).timestamp(),
            "ts_iso": (now_local + timedelta(minutes=4)).isoformat(),
            "symbol": "BANKNIFTY",
            "side": "PE",
            "contract_ltp": 310.0,
            "contract_source": "UPSTOX_WS_LIVE",
            "trade": "AVOID",
            "tick_volume_delta": 80.0,
            "tick_oi_delta": 15.0,
            "tick_updated_at": (now_local + timedelta(minutes=4)).isoformat(),
            "selected_contract_key": "BANKNIFTY|PE|2026-03-30|55000",
        },
    ]
    snapshot_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=True) for row in snapshot_rows) + "\n",
        encoding="utf-8",
    )

    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)

    buyer_flow = gateway._buyer_flow_daily_snapshot(compact=False)
    assert buyer_flow["session_date"] == "2026-03-18"
    assert buyer_flow["last_reset_reason"] == "INIT_REBUILT_FROM_SNAPSHOTS"
    assert buyer_flow["totals"]["tick_buying_total"] == pytest.approx(200.0)
    assert buyer_flow["totals"]["ce_tick_buying_total"] == pytest.approx(120.0)
    assert buyer_flow["totals"]["pe_tick_buying_total"] == pytest.approx(80.0)
    assert buyer_flow["totals"]["samples"] == 2
    assert buyer_flow["totals"]["tick_buying_per_hit"] == pytest.approx(100.0)
    assert buyer_flow["totals"]["tick_hit_rate_pct"] == pytest.approx(100.0)
    assert buyer_flow["totals"]["fallback_share_pct"] == pytest.approx(0.0)
    assert buyer_flow["totals"]["fresh_dhan_depth_rows"] == 0
    assert buyer_flow["totals"]["fresh_dhan_depth_share"] == pytest.approx(0.0)
    top_symbols = {row["symbol"]: row for row in buyer_flow["top_symbols"]}
    assert top_symbols["NIFTY"]["dominant_side"] == "CE"
    assert top_symbols["BANKNIFTY"]["dominant_side"] == "PE"


def test_load_buyer_flow_daily_rebuild_skips_quarantined_snapshot_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 18, 14, 45, 0)
    snapshot_rows = [
        {
            "ts": now_local.timestamp(),
            "ts_iso": now_local.isoformat(),
            "symbol": "NIFTY",
            "side": "CE",
            "contract_ltp": 200.0,
            "contract_source": "DHAN_WS_LIVE",
            "trade": "ALLOWED",
            "tick_volume_delta": 120.0,
            "tick_oi_delta": 20.0,
            "tick_updated_at": now_local.isoformat(),
            "selected_contract_key": "NIFTY|CE|2026-03-26|23650",
            "dump_quality_class": "BROKEN",
            "dump_quality_quarantine": True,
            "dump_quality_allow_learning": False,
            "dump_quality_reasons": ["source_mixed_gt_25pct"],
        },
        {
            "ts": (now_local + timedelta(minutes=3)).timestamp(),
            "ts_iso": (now_local + timedelta(minutes=3)).isoformat(),
            "symbol": "BANKNIFTY",
            "side": "PE",
            "contract_ltp": 310.0,
            "contract_source": "UPSTOX_WS_LIVE",
            "trade": "AVOID",
            "tick_volume_delta": 80.0,
            "tick_oi_delta": 15.0,
            "tick_updated_at": (now_local + timedelta(minutes=3)).isoformat(),
            "selected_contract_key": "BANKNIFTY|PE|2026-03-30|55000",
            "dump_quality_class": "CLEAN",
            "dump_quality_quarantine": False,
            "dump_quality_allow_learning": True,
        },
    ]
    snapshot_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=True) for row in snapshot_rows) + "\n",
        encoding="utf-8",
    )

    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)

    buyer_flow = gateway._buyer_flow_daily_snapshot(compact=False)
    assert buyer_flow["session_date"] == "2026-03-18"
    assert buyer_flow["totals"]["samples"] == 1
    assert buyer_flow["totals"]["tick_buying_total"] == pytest.approx(80.0)
    top_symbols = {row["symbol"]: row for row in buyer_flow["top_symbols"]}
    assert set(top_symbols) == {"BANKNIFTY"}


def test_buyer_flow_daily_tracks_fresh_dhan_depth_share_when_selected_contract_depth_is_present(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 23, 14, 0, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)

    rec = {
        "ts_iso": now_local.isoformat(),
        "symbol": "NIFTY",
        "side": "PE",
        "contract_ltp": 210.0,
        "contract_source": "DHAN_WS_LIVE",
        "contract_tick_flow_source": "DHAN_WS_LIVE",
        "contract_tick_flow_age_sec": 2.5,
        "contract_total_buy_qty": 120000,
        "contract_total_sell_qty": 90000,
        "trade": "AVOID",
        "tick_volume_delta": 150.0,
        "tick_oi_delta": 20.0,
        "tick_updated_at": now_local.isoformat(),
        "selected_contract_key": "NIFTY|PE|2026-03-27|22500",
    }
    gateway._update_buyer_flow_daily_from_snapshot_record(rec, now_ts=now_local.timestamp())

    buyer_flow = gateway._buyer_flow_daily_snapshot(compact=False)
    assert buyer_flow["totals"]["fresh_dhan_depth_rows"] == 1
    assert buyer_flow["totals"]["fresh_dhan_depth_share"] == pytest.approx(100.0)
    assert buyer_flow["segments"][0]["fresh_dhan_depth_share"] == pytest.approx(100.0)
    assert buyer_flow["top_symbols"][0]["fresh_dhan_depth_share"] == pytest.approx(100.0)


def test_buyer_flow_daily_handles_mixed_timezone_snapshot_timestamps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 4, 6, 9, 35, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)

    rec = {
        "ts_iso": now_local.replace(tzinfo=ZoneInfo("Asia/Kolkata")).isoformat(),
        "symbol": "NIFTY",
        "side": "CE",
        "contract_ltp": 250.0,
        "contract_source": "DHAN_WS_LIVE",
        "contract_tick_flow_source": "DHAN_WS_LIVE",
        "contract_total_buy_qty": 120000,
        "contract_total_sell_qty": 90000,
        "trade": "AVOID",
        "tick_volume_delta": 150.0,
        "tick_oi_delta": 20.0,
        "tick_updated_at": now_local.isoformat(),
        "selected_contract_key": "NIFTY|CE|2026-04-09|22800",
    }

    gateway._update_buyer_flow_daily_from_snapshot_record(rec, now_ts=now_local.timestamp())

    buyer_flow = gateway._buyer_flow_daily_snapshot(compact=False)
    assert buyer_flow["totals"]["samples"] == 1
    assert buyer_flow["totals"]["fresh_dhan_depth_rows"] == 1


def test_position_hold_seconds_handles_aware_opened_at(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    now_local = datetime(2026, 4, 6, 9, 35, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)
    opened_at = (now_local.replace(tzinfo=ZoneInfo("Asia/Kolkata")) - timedelta(seconds=75)).isoformat()

    assert gateway._position_hold_seconds({"opened_at": opened_at}) == 75


def test_buyer_flow_daily_exposes_analytics_desk_metrics_and_no_trade_verdict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 25, 10, 20, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)

    rec = {
        "ts_iso": now_local.isoformat(),
        "symbol": "NIFTY",
        "side": "PE",
        "contract_ltp": 210.0,
        "contract_source": "DHAN_WS_LIVE",
        "contract_tick_flow_source": "DHAN_WS_LIVE",
        "contract_tick_flow_age_sec": 2.0,
        "contract_total_buy_qty": 120000,
        "contract_total_sell_qty": 90000,
        "trade": "AVOID",
        "is_allowed": False,
        "tick_volume_delta": 450.0,
        "tick_oi_delta": 20.0,
        "tick_updated_at": now_local.isoformat(),
        "selected_contract_key": "NIFTY|PE|2026-03-27|22500",
    }
    gateway._update_buyer_flow_daily_from_snapshot_record(rec, now_ts=now_local.timestamp())

    buyer_flow = gateway._buyer_flow_daily_snapshot(compact=False)
    desk = buyer_flow["desk"]
    top = buyer_flow["top_symbols"][0]

    assert desk["available"] is True
    assert desk["metric_kind"] == "buyer_flow_analytics_desk_v1"
    assert desk["totals"]["context_verdict"] == "NO TRADE"
    assert desk["totals"]["allowed_rate_pct"] == pytest.approx(0.0)
    assert desk["totals"]["real_share_pct"] == pytest.approx(100.0)
    assert desk["active_bucket"]["label"] == "09:15-10:30"
    assert desk["focus_symbol"]["symbol"] == "NIFTY"
    assert top["analytics_tag"] == "NO TRADE"
    assert top["context_verdict"] == "NO TRADE"
    assert top["flow_strength_score"] > 0.0
    assert top["flow_reliability_score"] > 0.0
    assert top["buyer_tradeability_score"] == pytest.approx(0.0)
    assert top["new_money_share_pct"] == pytest.approx(100.0)
    assert top["churn_share_pct"] == pytest.approx(0.0)


def test_buyer_flow_daily_no_data_stays_blank_not_fake_full_real_share(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 25, 9, 20, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)

    buyer_flow = gateway._buyer_flow_daily_snapshot(compact=False)
    desk = buyer_flow["desk"]
    totals = desk["totals"]

    assert totals["context_verdict"] == "NO DATA"
    assert totals["analytics_tag"] == "NO DATA"
    assert totals["real_share_pct"] is None
    assert totals["live_rate_pct"] is None
    assert totals["allowed_rate_pct"] is None
    assert totals["flow_strength_score"] == pytest.approx(0.0)
    assert totals["flow_reliability_score"] == pytest.approx(0.0)
    assert totals["buyer_tradeability_score"] == pytest.approx(0.0)
    assert totals["analytics_score"] == pytest.approx(0.0)


def test_buyer_flow_daily_snapshot_recovers_richer_same_session_saved_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 4, 6, 14, 55, 0)
    saved_state = {
        "session_date": "2026-04-06",
        "generated_at": now_local.isoformat(),
        "last_update_at": now_local.isoformat(),
        "last_reset_reason": "INIT_NEW_SESSION",
        "latest_path": str(latest_path),
        "archive_path": str(tmp_path / "buyer_flow_daily_20260406.json"),
        "totals": {
            "label": "TOTAL",
            "segment": "",
            "samples": 4,
            "live_samples": 4,
            "allowed_samples": 0,
            "fresh_dhan_depth_rows": 4,
            "tick_positive_count": 3,
            "tick_buying_total": 425000.0,
            "ce_tick_buying_total": 125000.0,
            "pe_tick_buying_total": 300000.0,
            "fallback_positive_count": 0,
            "fallback_positive_score_pct": 0.0,
            "oi_support_count": 0,
            "new_money_positive_count": 0,
            "new_money_tick_buying_total": 0.0,
            "churn_positive_count": 3,
            "churn_tick_buying_total": 425000.0,
            "last_at": now_local.isoformat(),
        },
        "segments": {},
        "buckets": {},
        "symbols": {
            "NIFTY": {
                "label": "NIFTY",
                "segment": "INDEX",
                "samples": 4,
                "live_samples": 4,
                "allowed_samples": 0,
                "fresh_dhan_depth_rows": 4,
                "tick_positive_count": 3,
                "tick_buying_total": 425000.0,
                "ce_tick_buying_total": 125000.0,
                "pe_tick_buying_total": 300000.0,
                "fallback_positive_count": 0,
                "fallback_positive_score_pct": 0.0,
                "oi_support_count": 0,
                "new_money_positive_count": 0,
                "new_money_tick_buying_total": 0.0,
                "churn_positive_count": 3,
                "churn_tick_buying_total": 425000.0,
                "last_at": now_local.isoformat(),
            }
        },
        "large_ticks": {
            "event_side": "BUY",
            "min_tick_qty": 100000.0,
            "max_tick_qty": 20000000.0,
            "event_count": 2,
            "ce_event_count": 1,
            "pe_event_count": 1,
            "index_event_count": 2,
            "stock_event_count": 0,
            "total_tick_qty": 325000.0,
            "largest_tick_qty": 200000.0,
            "largest_symbol": "NIFTY",
            "largest_side": "PE",
            "largest_at": now_local.isoformat(),
            "last_at": now_local.isoformat(),
            "rows": [
                {
                    "ts_iso": now_local.isoformat(),
                    "tick_updated_at": now_local.isoformat(),
                    "symbol": "NIFTY",
                    "segment": "INDEX",
                    "side": "PE",
                    "tick_qty": 200000.0,
                    "underlying": 22900.0,
                    "strike": 22800.0,
                    "expiry_date": "2026-04-07",
                    "contract_ltp": 130.0,
                    "confidence_pct": 34.0,
                    "selection_confidence_pct": 6.0,
                    "composite_confidence_pct": 35.0,
                    "trade": "AVOID",
                    "is_allowed": False,
                    "contract_source": "DHAN_WS_LIVE",
                    "tick_flow_source": "DHAN_WS_LIVE",
                    "bucket": "13:30-15:30",
                    "selected_contract_key": "NIFTY|PE|2026-04-07|22800",
                }
            ],
        },
        "aggressive_sell_ticks": {
            "event_side": "SELL",
            "min_tick_qty": 2000000.0,
            "max_tick_qty": None,
            "event_count": 0,
            "ce_event_count": 0,
            "pe_event_count": 0,
            "index_event_count": 0,
            "stock_event_count": 0,
            "total_tick_qty": 0.0,
            "largest_tick_qty": 0.0,
            "largest_symbol": "",
            "largest_side": "",
            "largest_at": "",
            "last_at": "",
            "rows": [],
        },
    }
    latest_path.write_text(json.dumps(saved_state, ensure_ascii=True, indent=2), encoding="utf-8")

    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)
    gateway._buyer_flow_daily_state = gateway._buyer_flow_empty_state("2026-04-06", reason="RUNTIME_EMPTY")

    buyer_flow = gateway._buyer_flow_daily_snapshot(compact=True)

    assert buyer_flow["available"] is True
    assert buyer_flow["totals"]["samples"] == 4
    assert buyer_flow["totals"]["tick_buying_total"] == pytest.approx(425000.0)
    assert buyer_flow["large_ticks"]["event_count"] == 2
    assert buyer_flow["large_ticks"]["largest_symbol"] == "NIFTY"
    assert buyer_flow["generated_at"] == now_local.isoformat()
    assert gateway._buyer_flow_daily_state["totals"]["samples"] == 4


def test_buyer_flow_daily_splits_new_money_and_churn_from_oi_support(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 25, 10, 45, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)

    rec_new_money = {
        "ts_iso": now_local.isoformat(),
        "symbol": "NIFTY",
        "side": "CE",
        "contract_ltp": 180.0,
        "contract_source": "DHAN_WS_LIVE",
        "trade": "ALLOWED",
        "is_allowed": True,
        "tick_volume_delta": 300.0,
        "tick_oi_delta": 25.0,
        "tick_updated_at": now_local.isoformat(),
        "selected_contract_key": "NIFTY|CE|2026-03-27|22850",
    }
    rec_churn = {
        "ts_iso": (now_local + timedelta(minutes=5)).isoformat(),
        "symbol": "BANKNIFTY",
        "side": "PE",
        "contract_ltp": 410.0,
        "contract_source": "DHAN_WS_LIVE",
        "trade": "ALLOWED",
        "is_allowed": True,
        "tick_volume_delta": 100.0,
        "tick_oi_delta": 0.0,
        "tick_updated_at": (now_local + timedelta(minutes=5)).isoformat(),
        "selected_contract_key": "BANKNIFTY|PE|2026-03-27|52000",
    }

    gateway._update_buyer_flow_daily_from_snapshot_record(rec_new_money, now_ts=now_local.timestamp())
    gateway._update_buyer_flow_daily_from_snapshot_record(rec_churn, now_ts=(now_local + timedelta(minutes=5)).timestamp())

    buyer_flow = gateway._buyer_flow_daily_snapshot(compact=False)
    totals = buyer_flow["totals"]
    top_symbols = buyer_flow["top_symbols"]

    assert totals["tick_buying_total"] == pytest.approx(400.0)
    assert totals["new_money_tick_buying_total"] == pytest.approx(300.0)
    assert totals["churn_tick_buying_total"] == pytest.approx(100.0)
    assert totals["new_money_share_pct"] == pytest.approx(75.0)
    assert totals["churn_share_pct"] == pytest.approx(25.0)
    assert totals["new_money_hit_share_pct"] == pytest.approx(50.0)
    assert totals["churn_hit_share_pct"] == pytest.approx(50.0)
    assert any(row["symbol"] == "NIFTY" and row["new_money_share_pct"] == pytest.approx(100.0) for row in top_symbols)
    assert any(row["symbol"] == "BANKNIFTY" and row["churn_share_pct"] == pytest.approx(100.0) for row in top_symbols)


def test_buyer_flow_daily_tracks_large_tick_events_with_details(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 20, 11, 5, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)

    large_tick_rec = {
        "ts_iso": now_local.isoformat(),
        "symbol": "RELIANCE",
        "side": "CE",
        "underlying": 1431.2,
        "strike": 1420.0,
        "expiry_date": "2026-03-30",
        "contract_ltp": 42.75,
        "contract_source": "DHAN_WS_LIVE",
        "trade": "ALLOWED",
        "is_allowed": True,
        "confidence_pct": 58.1,
        "selection_confidence_pct": 63.4,
        "composite_confidence_pct": 60.2,
        "tick_volume_delta": 750000.0,
        "tick_oi_delta": 125000.0,
        "tick_updated_at": now_local.isoformat(),
        "tick_flow_source": "DHAN_DEPTH",
        "selected_contract_key": "RELIANCE|CE|2026-03-30|1420",
    }
    gateway._update_buyer_flow_daily_from_snapshot_record(
        large_tick_rec,
        now_ts=now_local.timestamp(),
    )
    gateway._update_buyer_flow_daily_from_snapshot_record(
        large_tick_rec,
        now_ts=now_local.timestamp() + 1.0,
    )

    buyer_flow = gateway._buyer_flow_daily_snapshot(compact=False)
    large_ticks = buyer_flow["large_ticks"]
    assert large_ticks["available"] is True
    assert large_ticks["event_count"] == 1
    assert large_ticks["ce_event_count"] == 1
    assert large_ticks["stock_event_count"] == 1
    assert large_ticks["largest_symbol"] == "RELIANCE"
    assert large_ticks["largest_side"] == "CE"
    assert large_ticks["largest_tick_qty"] == pytest.approx(750000.0)
    assert large_ticks["events"][0]["symbol"] == "RELIANCE"
    assert large_ticks["events"][0]["tick_qty"] == pytest.approx(750000.0)
    assert large_ticks["events"][0]["selected_contract_key"] == "RELIANCE|CE|2026-03-30|1420"
    assert large_ticks["events"][0]["bucket"] == "10:30-12:00"


def test_buyer_flow_daily_tracks_aggressive_sell_ticks_with_timings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 20, 12, 20, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)

    sell_tick_rec = {
        "ts_iso": now_local.isoformat(),
        "symbol": "BANKNIFTY",
        "side": "PE",
        "underlying": 54120.5,
        "strike": 54100.0,
        "expiry_date": "2026-03-24",
        "contract_ltp": 812.25,
        "contract_source": "DHAN_WS_LIVE",
        "trade": "AVOID",
        "is_allowed": False,
        "confidence_pct": 44.8,
        "selection_confidence_pct": 41.2,
        "composite_confidence_pct": 46.0,
        "tick_volume_delta": -4000000.0,
        "tick_oi_delta": -250000.0,
        "tick_updated_at": now_local.isoformat(),
        "tick_flow_source": "DHAN_DEPTH",
        "selected_contract_key": "BANKNIFTY|PE|2026-03-24|54100",
    }
    gateway._update_buyer_flow_daily_from_snapshot_record(
        sell_tick_rec,
        now_ts=now_local.timestamp(),
    )
    gateway._update_buyer_flow_daily_from_snapshot_record(
        sell_tick_rec,
        now_ts=now_local.timestamp() + 1.0,
    )

    buyer_flow = gateway._buyer_flow_daily_snapshot(compact=False)
    sell_ticks = buyer_flow["aggressive_sell_ticks"]
    assert sell_ticks["available"] is True
    assert sell_ticks["event_count"] == 1
    assert sell_ticks["pe_event_count"] == 1
    assert sell_ticks["index_event_count"] == 1
    assert sell_ticks["largest_symbol"] == "BANKNIFTY"
    assert sell_ticks["largest_side"] == "PE"
    assert sell_ticks["largest_tick_qty"] == pytest.approx(4000000.0)
    assert sell_ticks["events"][0]["symbol"] == "BANKNIFTY"
    assert sell_ticks["events"][0]["event_side"] == "SELL"
    assert sell_ticks["events"][0]["option_side"] == "PE"
    assert sell_ticks["events"][0]["tick_qty"] == pytest.approx(4000000.0)
    assert sell_ticks["events"][0]["tick_updated_at"] == now_local.isoformat()
    assert sell_ticks["events"][0]["bucket"] == "12:00-13:30"
    assert buyer_flow["large_ticks"]["event_count"] == 0


def test_buyer_flow_daily_tracks_aggressive_sell_depth_imbalance_hits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 20, 12, 25, 0)
    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)

    rec = {
        "ts_iso": now_local.isoformat(),
        "symbol": "NIFTY",
        "side": "CE",
        "underlying": 22890.0,
        "strike": 22900.0,
        "expiry_date": "2026-03-24",
        "contract_ltp": 118.25,
        "contract_source": "DHAN_WS_LIVE",
        "trade": "AVOID",
        "is_allowed": False,
        "confidence_pct": 48.4,
        "selection_confidence_pct": 44.1,
        "composite_confidence_pct": 49.8,
        "tick_volume_delta": 250000.0,
        "tick_oi_delta": 0.0,
        "tick_updated_at": now_local.isoformat(),
        "tick_flow_source": "DHAN_WS_LIVE",
        "contract_total_buy_qty": 650000.0,
        "contract_total_sell_qty": 2950000.0,
        "selected_contract_key": "NIFTY|CE|2026-03-24|22900",
    }
    gateway._update_buyer_flow_daily_from_snapshot_record(
        rec,
        now_ts=now_local.timestamp(),
    )
    gateway._update_buyer_flow_daily_from_snapshot_record(
        {
            **rec,
            "ts_iso": (now_local + timedelta(seconds=4)).isoformat(),
            "tick_updated_at": (now_local + timedelta(seconds=4)).isoformat(),
            "contract_total_sell_qty": 3215000.0,
        },
        now_ts=(now_local + timedelta(seconds=4)).timestamp(),
    )

    buyer_flow = gateway._buyer_flow_daily_snapshot(compact=False)
    sell_ticks = buyer_flow["aggressive_sell_ticks"]
    assert sell_ticks["available"] is True
    assert sell_ticks["event_count"] == 2
    assert sell_ticks["ce_event_count"] == 2
    assert sell_ticks["index_event_count"] == 2
    assert sell_ticks["largest_symbol"] == "NIFTY"
    assert sell_ticks["largest_side"] == "CE"
    assert sell_ticks["largest_tick_qty"] == pytest.approx(2565000.0)
    assert sell_ticks["events"][0]["event_source"] == "DHAN_SELL_DEPTH_IMBALANCE"
    assert sell_ticks["events"][0]["sell_pressure_qty"] == pytest.approx(2565000.0)
    assert sell_ticks["events"][0]["sell_pressure_delta_qty"] == pytest.approx(265000.0)
    assert sell_ticks["events"][1]["sell_pressure_qty"] == pytest.approx(2300000.0)
    assert sell_ticks["events"][1]["event_source"] == "DHAN_SELL_DEPTH_IMBALANCE"


def test_buyer_flow_daily_rebuilds_large_ticks_when_threshold_migrates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    latest_path = tmp_path / "buyer_flow_daily_latest.json"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "BUYER_FLOW_DAILY_LATEST_PATH", latest_path)
    monkeypatch.setattr(
        LiveGateway,
        "_buyer_flow_archive_path",
        staticmethod(lambda session_date: tmp_path / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"),
    )

    now_local = datetime(2026, 3, 23, 15, 30, 0)
    old_state = {
        "session_date": "2026-03-23",
        "generated_at": now_local.isoformat(),
        "last_update_at": now_local.isoformat(),
        "last_reset_reason": "INIT_LOADED",
        "latest_path": str(latest_path),
        "archive_path": str(tmp_path / "buyer_flow_daily_20260323.json"),
        "totals": {
            "label": "TOTAL",
            "segment": "",
            "samples": 1,
            "live_samples": 1,
            "allowed_samples": 0,
            "tick_positive_count": 1,
            "tick_buying_total": 295100.0,
            "ce_tick_buying_total": 0.0,
            "pe_tick_buying_total": 295100.0,
            "fallback_positive_count": 0,
            "fallback_positive_score_pct": 0.0,
            "oi_support_count": 0,
            "last_at": now_local.isoformat(),
        },
        "segments": {},
        "buckets": {},
        "symbols": {
            "NIFTY": {
                "label": "NIFTY",
                "segment": "INDEX",
                "samples": 1,
                "live_samples": 1,
                "allowed_samples": 0,
                "tick_positive_count": 1,
                "tick_buying_total": 295100.0,
                "ce_tick_buying_total": 0.0,
                "pe_tick_buying_total": 295100.0,
                "fallback_positive_count": 0,
                "fallback_positive_score_pct": 0.0,
                "oi_support_count": 0,
                "last_at": now_local.isoformat(),
            }
        },
        "large_ticks": {
            "event_side": "BUY",
            "min_tick_qty": 500000.0,
            "max_tick_qty": 20000000.0,
            "event_count": 0,
            "ce_event_count": 0,
            "pe_event_count": 0,
            "index_event_count": 0,
            "stock_event_count": 0,
            "total_tick_qty": 0.0,
            "largest_tick_qty": 0.0,
            "largest_symbol": "",
            "largest_side": "",
            "largest_at": "",
            "last_at": "",
            "rows": [],
        },
        "aggressive_sell_ticks": {
            "event_side": "SELL",
            "min_tick_qty": 2000000.0,
            "max_tick_qty": None,
            "event_count": 0,
            "ce_event_count": 0,
            "pe_event_count": 0,
            "index_event_count": 0,
            "stock_event_count": 0,
            "total_tick_qty": 0.0,
            "largest_tick_qty": 0.0,
            "largest_symbol": "",
            "largest_side": "",
            "largest_at": "",
            "last_at": "",
            "rows": [],
        },
    }
    latest_path.write_text(json.dumps(old_state), encoding="utf-8")

    rec = {
        "ts_iso": now_local.isoformat(),
        "symbol": "NIFTY",
        "side": "PE",
        "underlying": 22521.25,
        "strike": 22550.0,
        "expiry_date": "2026-03-24",
        "contract_ltp": 236.5,
        "contract_source": "DHAN_WS_LIVE",
        "trade": "AVOID",
        "is_allowed": False,
        "confidence_pct": 62.05,
        "selection_confidence_pct": 57.47,
        "composite_confidence_pct": 62.05,
        "tick_volume_delta": 295100.0,
        "tick_oi_delta": 0.0,
        "tick_updated_at": now_local.isoformat(),
        "tick_flow_source": "DHAN_WS_LIVE",
        "selected_contract_key": "NIFTY|PE|2026-03-24|22550",
    }
    snapshot_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    gateway = _gateway_for_buyer_flow(monkeypatch, now_local=now_local)
    buyer_flow = gateway._buyer_flow_daily_snapshot(compact=False)

    assert buyer_flow["large_ticks"]["min_tick_qty"] == pytest.approx(100000.0)
    assert buyer_flow["large_ticks"]["event_count"] == 1
    assert buyer_flow["large_ticks"]["largest_symbol"] == "NIFTY"
    assert buyer_flow["large_ticks"]["largest_tick_qty"] == pytest.approx(295100.0)
