from __future__ import annotations

import duckdb
import json
from datetime import datetime, timedelta

import pytest

import live_gateway as live_gateway_module
from live_gateway import LiveGateway


def _gateway_for_panel_meta(monkeypatch: pytest.MonkeyPatch) -> LiveGateway:
    gateway = LiveGateway()
    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_active_symbols", lambda: [])
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_upstox_sync_lock_active", lambda: False)
    monkeypatch.setattr(
        gateway,
        "_health_payload_truth_snapshot",
        lambda now_ts=None, force=False: {
            "available": False,
            "checked_at": "",
            "payload_age_sec": None,
            "payload_stale": False,
            "recorded_session_phase": "",
            "session_mismatch": False,
        },
    )
    monkeypatch.setattr(
        gateway,
        "_dump_recorder_snapshot",
        lambda now_ts=None, force=False: {
            "available": False,
            "finished": False,
            "records_written": 0,
            "event_records_written": 0,
            "symbols_seen_today_count": 0,
            "activity_age_sec": None,
            "writer_live": False,
            "recorder_blind": True,
            "blind_reason": "dump summary missing",
        },
    )
    monkeypatch.setattr(
        gateway,
        "_live_snapshot_file_truth_snapshot",
        lambda now_ts=None, force=False: {
            "available": False,
            "path_exists": False,
            "latest_session_date": "",
            "rows": 0,
            "unique_symbol_ts_rows": 0,
            "duplicate_symbol_ts_rows": 0,
            "duplicate_pct": 0.0,
            "symbols_seen_count": 0,
        },
    )
    return gateway


def test_snapshot_panel_meta_exposes_authoritative_section_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)
    now = datetime.now()
    now_iso = now.isoformat()
    fresh_iso = (now - timedelta(seconds=2)).isoformat()
    signal_a_iso = (now - timedelta(seconds=45)).isoformat()
    signal_b_iso = (now - timedelta(seconds=300)).isoformat()
    heartbeat_iso = (now - timedelta(minutes=25)).isoformat()
    shadow_iso = (now - timedelta(seconds=7)).isoformat()

    monkeypatch.setattr(
        gateway,
        "_dhan_ws_health",
        lambda: {
            "enabled": True,
            "connected": True,
            "mode": "quote",
            "last_message_at": fresh_iso,
            "message_count": 100,
            "quote_update_count": 50,
        },
    )
    monkeypatch.setattr(
        gateway,
        "_upstox_ws_health",
        lambda: {
            "enabled": True,
            "connected": False,
            "mode": "ltpc",
            "last_message_at": "",
            "message_count": 0,
            "quote_update_count": 0,
        },
    )
    monkeypatch.setattr(
        gateway,
        "_shadow_execution_snapshot",
        lambda compact=False: {
            "available": True,
            "rollup_mode": "realtime",
            "rollup_latest_sample_ts": shadow_iso,
            "last_sample_at": shadow_iso,
            "sample_fresh": True,
            "sample_stale_threshold_sec": 90.0,
            "current": True,
            "status": "live",
            "status_reason": "",
            "daemon_running": True,
            "daemon_pid": 12345,
            "heartbeat_last_at": shadow_iso,
            "heartbeat_age_sec": 7.0,
            "heartbeat_fresh": True,
            "heartbeat_status": "LIVE_CYCLE",
            "heartbeat_status_reason": "market_session_active",
            "restart_recommended": False,
            "restart_reason": "",
            "frozen_slot_count": 2,
            "auto_reset_pending_count": 1,
            "latest_session": {
                "rows": 5,
                "allowed_flip_pos": 0,
                "allowed_flip_neg": 0,
            },
            "latest_session_by_symbol": {},
        },
    )
    monkeypatch.setattr(
        gateway,
        "_health_payload_truth_snapshot",
        lambda now_ts=None, force=False: {
            "available": True,
            "checked_at": fresh_iso,
            "payload_age_sec": 2.0,
            "payload_stale": False,
            "recorded_session_phase": "MARKET",
            "session_mismatch": False,
        },
    )
    monkeypatch.setattr(
        gateway,
        "_dump_recorder_snapshot",
        lambda now_ts=None, force=False: {
            "available": True,
            "finished": False,
            "records_written": 0,
            "event_records_written": 3,
            "symbols_seen_today_count": 0,
            "activity_age_sec": 8.0,
            "writer_live": True,
            "recorder_blind": True,
            "blind_reason": "writer active but no snapshot rows captured",
        },
    )
    monkeypatch.setattr(
        gateway,
        "_live_snapshot_file_truth_snapshot",
        lambda now_ts=None, force=False: {
            "available": True,
            "path_exists": True,
            "latest_session_date": now.date().isoformat(),
            "rows": 12,
            "unique_symbol_ts_rows": 9,
            "duplicate_symbol_ts_rows": 3,
            "duplicate_pct": 25.0,
            "symbols_seen_count": 2,
        },
    )
    monkeypatch.setattr(
        gateway,
        "_model_feature_snapshot",
        lambda force=False: {
            "available": True,
            "importance_type": "gain",
            "cards": [
                {
                    "label": "Normal Index",
                    "family": "normal",
                    "segment": "INTRADAY_INDEX_15M",
                    "features": [
                        {"rank": 1, "feature": "oi_delta_5m", "gain_share_pct": 22.5},
                    ],
                }
            ],
        },
    )

    gateway.state["ts"] = now_iso
    gateway.state["tick"] = 1
    gateway.state["config"]["auto_intraday_sync_enabled"] = False
    gateway.state["config"]["auto_intraday_sync_interval_sec"] = 120
    gateway.state["config"]["performance_mode"] = "low_cpu"
    gateway.state["config"]["underlying_quote_batch_size"] = 12
    gateway.state["config"]["contract_quote_batch_size"] = 10
    gateway.state["config"]["issue_auto_backfill_enabled"] = True
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "underlying": 23750.0,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": fresh_iso,
            "contract_ltp": 180.5,
            "contract_source": "UPSTOX_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "contract_bid_price": 180.0,
            "contract_ask_price": 181.0,
            "contract_bid_qty": 1200,
            "contract_ask_qty": 1500,
            "contract_tbq": 8000.0,
            "contract_tsq": 7000.0,
            "contract_oi": 250000.0,
            "contract_iv": 14.2,
            "contract_delta": 0.42,
            "contract_theta": -2.8,
            "lot_size": 75,
            "quantity_freeze": 1800,
            "signal_updated_at": signal_a_iso,
            "confidence": 54.2,
            "selected_side": "CE",
            "trade": "AVOID",
            "entry_block_reason": "signal_not_allowed",
            "rr_ratio": 3.58,
            "target_gain_pct": 6.4,
            "stoploss_pct": -1.8,
            "thresholds_used": {
                "direction": 45.0,
                "spike": 45.0,
                "score": 45.0,
                "min_gain": 5.0,
                "rr_ratio": 4.0,
                "max_stop_pct": 2.0,
            },
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
                "min_gain": True,
                "rr_ratio": False,
                "max_stop_pct": True,
            },
            "live_side_balance_dual_fresh": True,
        },
        "BANKNIFTY": {
            "symbol": "BANKNIFTY",
            "underlying": 55380.0,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": fresh_iso,
            "contract_ltp": 0.0,
            "contract_source": "DB_FALLBACK",
            "contract_updated_at": fresh_iso,
            "signal_updated_at": signal_b_iso,
            "confidence": 39.8,
            "selected_side": "PE",
            "trade": "AVOID",
            "entry_block_reason": "opening_window_expired",
            "auto_gate_reasons": ["signal_refresh_stale"],
            "rr_ratio": 5.1,
            "target_gain_pct": 8.2,
            "stoploss_pct": -1.3,
            "thresholds_used": {
                "direction": 45.0,
                "spike": 45.0,
                "score": 45.0,
                "min_gain": 5.0,
                "rr_ratio": 4.0,
                "max_stop_pct": 2.0,
            },
            "threshold_pass_breakdown": {
                "direction": False,
                "spike": True,
                "score": False,
                "min_gain": True,
                "rr_ratio": True,
                "max_stop_pct": True,
            },
            "live_side_balance_issue": True,
            "live_side_balance_one_sided": True,
        },
    }
    gateway.state["learning"].update(
        {
            "upstox_intraday_last_sync_at": heartbeat_iso,
            "upstox_intraday_sync_status": "STALE",
            "upstox_intraday_sync_message": "Stale sync heartbeat from morning batch.",
            "daily_summary": {
                "summary_date": now.date().isoformat(),
                "trade_count": 2,
                "realized_pnl": 5.0,
                "win_rate_pct": 50.0,
            },
        }
    )
    gateway.state["closed_trades"] = [
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "opened_at": now_iso,
            "closed_at": now_iso,
            "hold_sec": 1800,
            "mfe_pct": 75.0,
            "mae_pct": -12.0,
            "pnl": 10.0,
        },
        {
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "opened_at": now_iso,
            "closed_at": now_iso,
            "hold_sec": 3600,
            "mfe_pct": 110.0,
            "mae_pct": -8.0,
            "pnl": -5.0,
        },
        {
            "symbol": "RELIANCE",
            "option_type": "CE",
            "opened_at": (now - timedelta(days=1)).isoformat(),
            "closed_at": (now - timedelta(days=1)).isoformat(),
            "hold_sec": 300,
            "mfe_pct": 12.0,
            "mae_pct": -4.0,
            "pnl": 7.5,
        },
    ]
    gateway._refresh_performance_metrics()

    snap = gateway.snapshot(compact=True)
    panel_meta = snap["panel_meta"]

    assert snap["market_session_phase"] == "MARKET"
    assert snap["market_preopen_now"] is False

    assert panel_meta["market"]["scope"] == "streaming_quotes_plus_prediction_snapshot"
    assert panel_meta["market"]["signal_scope"] == "prediction_snapshot"
    assert panel_meta["market"]["rows_total"] == 2
    assert panel_meta["market"]["session_phase"] == "MARKET"
    assert panel_meta["market"]["session_phase_label"] == "MARKET LIVE"
    assert panel_meta["market"]["options_tradable"] is True
    assert panel_meta["market"]["options_tradable_label"] == "YES"
    assert panel_meta["market"]["review_only"] is False
    assert panel_meta["market"]["live_underlying_fresh_rows"] == 2
    assert panel_meta["market"]["live_contract_fresh_rows"] == 1
    assert panel_meta["market"]["dual_live_fresh_rows"] == 1
    assert panel_meta["market"]["one_sided_live_rows"] == 1
    assert panel_meta["market"]["live_side_balance_issue_rows"] == 1
    assert panel_meta["market"]["hold_contract_rows"] == 0
    assert panel_meta["market"]["fallback_contract_rows"] == 1
    assert panel_meta["market"]["blank_contract_rows"] == 1
    assert panel_meta["market"]["source_mixed_rows"] == 2
    assert panel_meta["market"]["source_hold_rows"] == 0
    assert panel_meta["market"]["signal_rows"] == 2
    assert panel_meta["market"]["signal_max_age_sec"] >= 299.0
    assert panel_meta["market"]["underlying_quote_min_age_sec"] is not None
    assert panel_meta["market"]["contract_quote_min_age_sec"] is not None
    assert panel_meta["market"]["gate_starvation"]["scope"] == "selected_row_gate_starvation_v1"
    assert panel_meta["market"]["gate_starvation"]["rows"] == 2
    assert panel_meta["market"]["gate_starvation"]["allowed_rows"] == 0
    assert panel_meta["market"]["gate_starvation"]["blocked_rows"] == 2
    assert panel_meta["market"]["gate_starvation"]["buyer_fail_rows"] == 1
    assert panel_meta["market"]["gate_starvation"]["timing_expired_rows"] == 1
    assert panel_meta["market"]["gate_starvation"]["freshness_fail_rows"] == 2
    assert panel_meta["market"]["gate_starvation"]["buyer_cost_fail_rows"] == 1
    assert panel_meta["market"]["gate_starvation"]["spread_fail_rows"] == 0
    assert panel_meta["market"]["gate_starvation"]["liquidity_fail_rows"] == 0
    assert panel_meta["market"]["gate_starvation"]["pair_truth_fail_rows"] == 1
    assert panel_meta["market"]["gate_starvation"]["model_context_fail_rows"] == 0
    assert panel_meta["market"]["gate_starvation"]["contract_truth_fail_rows"] == 0
    assert panel_meta["market"]["gate_starvation"]["one_gate_away_rows"] == 0
    assert panel_meta["market"]["gate_starvation"]["rr_ratio_fail_rows"] == 1
    assert panel_meta["market"]["gate_starvation"]["score_fail_rows"] == 1
    assert panel_meta["market"]["gate_starvation"]["near_pass_rows"] == []
    assert panel_meta["market"]["session_truth"]["phase_label"] == "MARKET LIVE"
    assert panel_meta["market"]["selected_contract_reality"]["scope"] == "selected_contract_reality_v1"
    assert panel_meta["market"]["selected_contract_reality"]["rows"] == 2
    assert panel_meta["market"]["selected_contract_reality"]["exact_live_rows"] == 1
    assert panel_meta["market"]["selected_contract_reality"]["hold_rows"] == 0
    assert panel_meta["market"]["selected_contract_reality"]["bid_ask_rows"] == 1
    assert panel_meta["market"]["selected_contract_reality"]["depth_rows"] == 1
    assert panel_meta["market"]["selected_contract_reality"]["greeks_rows"] == 1
    assert panel_meta["market"]["selected_contract_reality"]["iv_rows"] == 1
    assert panel_meta["market"]["selected_contract_reality"]["oi_rows"] == 1
    assert panel_meta["market"]["selected_contract_reality"]["blind_rows"] == 1
    assert panel_meta["market"]["selected_contract_reality"]["wide_spread_rows"] == 0
    assert panel_meta["market"]["selected_contract_reality"]["thin_depth_rows"] == 0
    assert panel_meta["market"]["selected_contract_reality"]["focus_symbol"] == "NIFTY"
    assert panel_meta["market"]["selected_contract_reality"]["focus_grade"] == "A"
    assert panel_meta["market"]["selected_contract_reality"]["median_spread_pct"] == pytest.approx(0.554, rel=1e-2)
    assert panel_meta["market"]["selected_contract_reality"]["median_depth_support_lots"] == pytest.approx(93.3333, rel=1e-4)
    assert panel_meta["market"]["execution_latency"]["scope"] == "execution_latency_guard_v1"
    assert panel_meta["market"]["execution_latency"]["execution_safe"] is True
    assert panel_meta["market"]["execution_latency"]["ws_fresh_provider_count"] == 1
    assert panel_meta["market"]["execution_latency"]["fresh_live_contract_rows"] == 1

    assert snap["market"]["NIFTY"]["source_alignment_tag"] == "MIXED"
    assert snap["market"]["BANKNIFTY"]["source_alignment_tag"] == "MIXED"
    assert snap["market"]["NIFTY"]["contract_reality_grade"] == "A"
    assert snap["market"]["NIFTY"]["contract_mark_mode"] == "BID_ASK_DEPTH_LIVE"
    assert panel_meta["sync"]["quote_capture_live"] is True
    assert panel_meta["sync"]["dhan_quote_live"] is True
    assert panel_meta["sync"]["heartbeat_stale"] is True
    assert panel_meta["sync"]["heartbeat_relevance"] == "secondary"
    assert panel_meta["sync"]["sync_lock_active"] is False

    assert panel_meta["shadow"]["scope"] == "shadow_rollup"
    assert panel_meta["shadow"]["rows"] == 5
    assert panel_meta["shadow"]["gate_allowed_total"] == 0
    assert panel_meta["shadow"]["gate_blocked"] is True
    assert panel_meta["shadow"]["sample_age_sec"] is not None
    assert panel_meta["shadow"]["sample_fresh"] is True
    assert panel_meta["shadow"]["current"] is True
    assert panel_meta["shadow"]["status"] == "live"
    assert panel_meta["shadow"]["daemon_running"] is True
    assert panel_meta["shadow"]["daemon_pid"] == 12345
    assert panel_meta["shadow"]["heartbeat_status"] == "LIVE_CYCLE"
    assert panel_meta["shadow"]["heartbeat_fresh"] is True
    assert panel_meta["shadow"]["frozen_slot_count"] == 2
    assert panel_meta["shadow"]["auto_reset_pending_count"] == 1

    assert panel_meta["evidence"]["scope"] == "truth_first_observability_v1"
    assert panel_meta["evidence"]["selected_rows"] == 2
    assert panel_meta["evidence"]["configured_symbols"] == 0
    assert panel_meta["evidence"]["selected_coverage_pct"] is None
    assert panel_meta["evidence"]["health_payload_age_sec"] == pytest.approx(2.0)
    assert panel_meta["evidence"]["health_session_mismatch"] is False
    assert panel_meta["evidence"]["dump_writer_live"] is True
    assert panel_meta["evidence"]["dump_recorder_blind"] is True
    assert panel_meta["evidence"]["dump_blind_reason"] == "writer active but no snapshot rows captured"
    assert panel_meta["evidence"]["source_hold_rows"] == 0
    assert panel_meta["evidence"]["source_mixed_rows"] == 2
    assert panel_meta["evidence"]["source_mixed_pct"] == pytest.approx(100.0)
    assert panel_meta["evidence"]["snapshot_rows"] == 12
    assert panel_meta["evidence"]["snapshot_unique_symbol_ts_rows"] == 9
    assert panel_meta["evidence"]["snapshot_duplicate_symbol_ts_rows"] == 3
    assert panel_meta["evidence"]["snapshot_duplicate_pct"] == pytest.approx(25.0)
    assert panel_meta["evidence"]["dump_quality"]["scope"] == "snapshot_dump_quality_v1"
    assert panel_meta["evidence"]["dump_quality"]["rows"] == 2
    assert panel_meta["evidence"]["dump_quality"]["class"] == "BROKEN"
    assert panel_meta["evidence"]["dump_quality"]["quarantine"] is True
    assert panel_meta["evidence"]["dump_quality"]["source_mixed_pct"] == pytest.approx(100.0)
    assert panel_meta["evidence"]["dump_quality"]["pair_full_pct"] == pytest.approx(0.0)
    assert "source_mixed_gt_25pct" in panel_meta["evidence"]["dump_quality"]["reasons"]
    assert panel_meta["evidence"]["collector_warmup"] is True
    assert panel_meta["evidence"]["collector_warmup_reason"] == "writer active but no snapshot rows captured"

    assert panel_meta["closed_trades"]["scope"] == "today_only"
    assert panel_meta["closed_trades"]["count"] == 2
    assert panel_meta["performance"]["scope"] == "cumulative_closed_trades_log"
    assert panel_meta["performance"]["today_closed_count"] == 2
    assert panel_meta["performance"]["today_realized_pnl"] == pytest.approx(5.0)
    assert panel_meta["performance"]["cumulative_closed_count"] == 3
    assert panel_meta["performance"]["buyer_lens"]["scope"] == "today_closed_trades_proxy"
    assert panel_meta["performance"]["buyer_lens"]["source_mode"] == "PROXY"
    assert panel_meta["performance"]["buyer_lens"]["source_label"] == "Proxy"
    assert panel_meta["performance"]["buyer_lens"]["exact_trade_count"] == 0
    assert panel_meta["performance"]["buyer_lens"]["exact_used_count"] == 0
    assert panel_meta["performance"]["buyer_lens"]["overall"]["proxy_mode"] == "closed_trade_mfe_mae_hold_proxy_v1"
    assert panel_meta["performance"]["buyer_lens"]["overall"]["source_mode"] == "PROXY"
    assert panel_meta["performance"]["buyer_lens"]["overall"]["source_label"] == "Proxy"
    assert panel_meta["performance"]["buyer_lens"]["overall"]["trades"] == 2


def test_snapshot_panel_meta_tracks_opening_window_pair_truth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            current = cls(2026, 4, 7, 9, 42, 0)
            if tz is not None:
                return current.replace(tzinfo=tz)
            return current

    monkeypatch.setattr(live_gateway_module, "datetime", FrozenDateTime)
    gateway = _gateway_for_panel_meta(monkeypatch)
    now = FrozenDateTime.now()
    fresh_iso = (now - timedelta(seconds=1)).isoformat()
    stale_iso = (now - timedelta(seconds=90)).isoformat()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "underlying_source": "UPSTOX_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
            "underlying_updated_at": fresh_iso,
            "contract_updated_at": fresh_iso,
            "signal_updated_at": fresh_iso,
            "source_alignment_tag": "MIXED",
            "source_alignment_truth_tier": "MIXED_PAIR",
            "live_side_balance_issue": True,
            "live_side_balance_one_sided": True,
            "live_side_balance_pair_issue": True,
            "contract_ltp": 210.0,
            "trade": "AVOID",
        },
        "BANKNIFTY": {
            "symbol": "BANKNIFTY",
            "underlying_source": "UPSTOX_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
            "underlying_updated_at": fresh_iso,
            "contract_updated_at": stale_iso,
            "signal_updated_at": stale_iso,
            "source_alignment_tag": "MIXED",
            "source_alignment_truth_tier": "MIXED_PAIR",
            "live_side_balance_issue": False,
            "live_side_balance_one_sided": False,
            "live_side_balance_pair_issue": False,
            "contract_ltp": 0.0,
            "trade": "AVOID",
        },
    }

    snap = gateway.snapshot(compact=True)
    opening = snap["panel_meta"]["market"]["opening_window_pair_truth"]

    assert opening["scope"] == "opening_window_pair_truth_v1"
    assert opening["session_date"] == "2026-04-07"
    assert opening["window_label"] == "09:15-10:30"
    assert opening["active_now"] is True
    assert opening["window_complete"] is False
    assert opening["samples"] == 1
    assert opening["latest_rows_total"] == 2
    assert opening["latest_one_sided_live_rows"] == 1
    assert opening["latest_pair_truth_fail_rows"] == 1
    assert opening["latest_source_mixed_rows"] == 2
    assert opening["max_one_sided_live_rows"] == 1
    assert opening["max_pair_truth_fail_rows"] == 1
    assert opening["max_source_mixed_rows"] == 2
    assert opening["peak_one_sided_symbols"] == ["NIFTY"]
    assert opening["peak_pair_truth_symbols"] == ["NIFTY"]
    assert opening["peak_source_mixed_symbols"] == ["BANKNIFTY", "NIFTY"]
    assert opening["top_one_sided_symbols"] == [{"symbol": "NIFTY", "samples": 1}]
    assert opening["top_pair_truth_symbols"] == [{"symbol": "NIFTY", "samples": 1}]
    assert snap["market"]["NIFTY"]["contract_wide_spread"] is False
    assert snap["market"]["NIFTY"]["contract_thin_depth"] is False


def test_dump_recorder_snapshot_uses_snapshot_source_truth_when_dump_rows_are_zero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    dump_path = tmp_path / "live_market_dump_latest.json"
    monkeypatch.setattr("live_gateway.LIVE_MARKET_DUMP_LATEST_PATH", dump_path)
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=4)).isoformat()
    dump_path.write_text(
        json.dumps(
            {
                "finished": False,
                "records_written": 0,
                "event_records_written": 0,
                "snapshot_source_truth": {
                    "path_exists": True,
                    "latest_session_date": now.date().isoformat(),
                    "session_rows": 12,
                    "unique_symbol_ts_rows": 9,
                    "duplicate_symbol_ts_rows": 3,
                    "latest_record_at": fresh_iso,
                    "latest_symbol": "NIFTY",
                },
            }
        ),
        encoding="utf-8",
    )

    gateway = LiveGateway()
    snap = gateway._dump_recorder_snapshot(force=True)

    assert snap["records_written"] == 0
    assert snap["source_session_rows"] == 12
    assert snap["writer_live"] is True
    assert snap["recorder_blind"] is False
    assert snap["blind_reason"] == "recorder started after existing snapshot rows"


def test_dump_recorder_snapshot_marks_events_only_mode_as_non_blind(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    dump_path = tmp_path / "live_market_dump_latest.json"
    monkeypatch.setattr("live_gateway.LIVE_MARKET_DUMP_LATEST_PATH", dump_path)
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=3)).isoformat()
    dump_path.write_text(
        json.dumps(
            {
                "finished": False,
                "capture_mode": "events_only",
                "row_copy_enabled": False,
                "records_written": 0,
                "observed_snapshot_rows": 8,
                "event_records_written": 2,
                "last_record": {
                    "ts_iso": fresh_iso,
                    "symbol": "NIFTY",
                },
                "snapshot_source_truth": {
                    "path_exists": True,
                    "latest_session_date": now.date().isoformat(),
                    "session_rows": 12,
                    "unique_symbol_ts_rows": 9,
                    "duplicate_symbol_ts_rows": 3,
                    "latest_record_at": fresh_iso,
                    "latest_symbol": "NIFTY",
                },
            }
        ),
        encoding="utf-8",
    )

    gateway = LiveGateway()
    snap = gateway._dump_recorder_snapshot(force=True)

    assert snap["capture_mode"] == "events_only"
    assert snap["row_copy_enabled"] is False
    assert snap["observed_snapshot_rows"] == 8
    assert snap["recorder_blind"] is False
    assert snap["blind_reason"] == "events-only recorder observing snapshot rows"


def test_buyer_lens_metrics_split_index_stock_time_buckets_and_false_greens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)
    now = datetime.now()
    opening_iso = now.replace(hour=9, minute=20, second=0, microsecond=0).isoformat()
    mid_iso = now.replace(hour=12, minute=5, second=0, microsecond=0).isoformat()
    late_iso = now.replace(hour=14, minute=25, second=0, microsecond=0).isoformat()
    trades = [
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "opened_at": opening_iso,
            "closed_at": opening_iso,
            "expiry": (now + timedelta(days=2)).date().isoformat(),
            "hold_sec": 1800,
            "mfe_pct": 60.0,
            "mae_pct": -7.0,
            "pnl": 12.0,
        },
        {
            "symbol": "RELIANCE",
            "option_type": "PE",
            "opened_at": mid_iso,
            "closed_at": mid_iso,
            "expiry": (now + timedelta(days=8)).date().isoformat(),
            "hold_sec": 5460,
            "mfe_pct": 120.0,
            "mae_pct": -14.0,
            "pnl": 18.0,
        },
        {
            "symbol": "SBIN",
            "option_type": "CE",
            "opened_at": late_iso,
            "closed_at": late_iso,
            "expiry": (now + timedelta(days=21)).date().isoformat(),
            "hold_sec": 2400,
            "mfe_pct": 30.0,
            "mae_pct": -5.0,
            "pnl": 4.0,
        },
    ]

    lens = gateway._buyer_lens_metrics_from_trades(trades, scope="unit_test_closed_trade_proxy")

    assert lens["overall"]["trades"] == 3
    assert lens["overall"]["source_mode"] == "PROXY"
    assert lens["overall"]["source_label"] == "Proxy"
    assert lens["overall"]["hit_rate_1p5x_pct"] == pytest.approx(66.67, rel=1e-2)
    assert lens["overall"]["late_rate_pct"] == pytest.approx(33.33, rel=1e-2)
    assert lens["overall"]["false_green_count"] == 1
    assert lens["index"]["available"] is True
    assert lens["index"]["trades"] == 1
    assert lens["index"]["hit_rate_1p5x_pct"] == pytest.approx(100.0)
    assert lens["stock"]["available"] is True
    assert lens["stock"]["trades"] == 2
    assert lens["stock"]["hit_rate_1p5x_pct"] == pytest.approx(50.0)
    assert lens["time_buckets"]["opening"]["trades"] == 1
    assert lens["time_buckets"]["opening"]["hit_rate_1p5x_pct"] == pytest.approx(100.0)
    assert lens["time_buckets"]["mid"]["trades"] == 1
    assert lens["time_buckets"]["mid"]["late_rate_pct"] == pytest.approx(100.0)
    assert lens["time_buckets"]["late"]["trades"] == 1
    assert lens["time_buckets"]["late"]["false_green_count"] == 1
    assert lens["false_green_count"] == 1
    assert lens["false_green_rows"][0]["symbol"] == "SBIN"
    assert lens["false_green_rows"][0]["segment"] == "STOCK"
    assert lens["false_green_rows"][0]["time_bucket"] == "LATE"
    assert lens["symbol_rows"][0]["label"] == "NIFTY"
    assert lens["symbol_rows"][0]["trades"] == 1
    assert lens["expiry_bucket_rows"][0]["label"] == "0-3D"
    assert lens["expiry_bucket_rows"][0]["trades"] == 1
    assert lens["expiry_bucket_rows"][1]["label"] == "8-14D"
    assert lens["expiry_bucket_rows"][1]["trades"] == 1
    assert lens["expiry_bucket_rows"][2]["label"] == "15D+"
    assert lens["expiry_bucket_rows"][2]["false_green_count"] == 1


def test_buyer_lens_metrics_promotes_exact_snapshot_hits_when_contract_tape_matches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)
    snap_path = tmp_path / "live_intraday_snapshots.jsonl"
    monkeypatch.setattr("live_gateway.LIVE_INTRADAY_SNAPSHOT_PATH", snap_path)
    opened_dt = datetime(2026, 3, 27, 9, 20, 0)
    closed_dt = datetime(2026, 3, 27, 9, 30, 0)
    records = [
        {
            "ts_iso": datetime(2026, 3, 27, 9, 20, 20).isoformat(),
            "symbol": "NIFTY",
            "option_type": "CE",
            "side": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 95.0,
        },
        {
            "ts_iso": datetime(2026, 3, 27, 9, 22, 40).isoformat(),
            "symbol": "NIFTY",
            "option_type": "CE",
            "side": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 151.0,
        },
        {
            "ts_iso": datetime(2026, 3, 27, 9, 29, 40).isoformat(),
            "symbol": "NIFTY",
            "option_type": "CE",
            "side": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 144.0,
        },
    ]
    snap_path.write_text("".join(f"{json.dumps(row)}\n" for row in records), encoding="utf-8")
    trades = [
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "contract_key": "NIFTY|CE|2026-03-30|23000",
            "opened_at": opened_dt.isoformat(),
            "closed_at": closed_dt.isoformat(),
            "entry_price": 100.0,
            "expiry": "2026-03-30",
            "qty": 75,
            "hold_sec": 600,
            "mfe_pct": 60.0,
            "mae_pct": -5.0,
            "pnl": 12.0,
        }
    ]

    lens = gateway._buyer_lens_metrics_from_trades(trades, scope="unit_test_closed_trade_exact")

    assert lens["source_mode"] == "EXACT"
    assert lens["source_label"] == "Exact"
    assert lens["exact_trade_count"] == 1
    assert lens["exact_used_count"] == 1
    assert lens["proxy_trade_count"] == 0
    assert lens["overall"]["source_mode"] == "EXACT"
    assert lens["overall"]["exact_used_count"] == 1
    assert lens["overall"]["hit_rate_1p5x_pct"] == pytest.approx(100.0)
    assert lens["overall"]["median_minutes_to_1p5x"] == pytest.approx(2.667, rel=1e-2)
    assert lens["overall"]["median_mae_before_1p5x_pct"] == pytest.approx(-5.0)
    assert "Exact minute-of-hit" in lens["proxy_label"]


def test_buyer_lens_metrics_falls_back_to_proxy_when_exact_tape_is_gappy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)
    snap_path = tmp_path / "live_intraday_snapshots.jsonl"
    monkeypatch.setattr("live_gateway.LIVE_INTRADAY_SNAPSHOT_PATH", snap_path)
    opened_dt = datetime(2026, 3, 27, 10, 0, 0)
    closed_dt = datetime(2026, 3, 27, 10, 5, 0)
    records = [
        {
            "ts_iso": datetime(2026, 3, 27, 10, 3, 0).isoformat(),
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "side": "PE",
            "expiry_date": "2026-03-30",
            "strike": 52000,
            "contract_ltp": 160.0,
        },
        {
            "ts_iso": datetime(2026, 3, 27, 10, 4, 40).isoformat(),
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "side": "PE",
            "expiry_date": "2026-03-30",
            "strike": 52000,
            "contract_ltp": 155.0,
        },
    ]
    snap_path.write_text("".join(f"{json.dumps(row)}\n" for row in records), encoding="utf-8")
    trades = [
        {
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "contract_key": "BANKNIFTY|PE|2026-03-30|52000",
            "opened_at": opened_dt.isoformat(),
            "closed_at": closed_dt.isoformat(),
            "entry_price": 100.0,
            "expiry": "2026-03-30",
            "qty": 15,
            "hold_sec": 300,
            "mfe_pct": 60.0,
            "mae_pct": -8.0,
            "pnl": 10.0,
        }
    ]

    lens = gateway._buyer_lens_metrics_from_trades(trades, scope="unit_test_closed_trade_exact_gap")

    assert lens["source_mode"] == "PROXY"
    assert lens["exact_trade_count"] == 1
    assert lens["exact_used_count"] == 0
    assert lens["proxy_trade_count"] == 1
    assert lens["overall"]["source_mode"] == "PROXY"
    assert lens["overall"]["median_minutes_to_1p5x"] == pytest.approx(5.0)
    assert lens["overall"]["median_mae_before_1p5x_pct"] == pytest.approx(-8.0)


def test_buyer_lens_metrics_promotes_exact_from_legacy_snapshot_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)
    primary_path = tmp_path / "live_intraday_snapshots.jsonl"
    legacy_path = tmp_path / "legacy_live_intraday_snapshots1.jsonl"
    parquet_dir = tmp_path / "parquet_1m"
    monkeypatch.setattr("live_gateway.LIVE_INTRADAY_SNAPSHOT_PATH", primary_path)
    monkeypatch.setattr("live_gateway.LEGACY_LIVE_INTRADAY_SNAPSHOT_PATHS", (legacy_path,))
    monkeypatch.setattr("live_gateway.LIVE_SNAPSHOT_PARQUET_1M_DIR", parquet_dir)
    opened_dt = datetime(2026, 3, 27, 9, 20, 0)
    closed_dt = datetime(2026, 3, 27, 9, 30, 0)
    records = [
        {
            "ts_iso": datetime(2026, 3, 27, 9, 20, 15).isoformat(),
            "symbol": "NIFTY",
            "option_type": "CE",
            "side": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 97.0,
        },
        {
            "ts_iso": datetime(2026, 3, 27, 9, 23, 0).isoformat(),
            "symbol": "NIFTY",
            "option_type": "CE",
            "side": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 152.0,
        },
        {
            "ts_iso": datetime(2026, 3, 27, 9, 29, 30).isoformat(),
            "symbol": "NIFTY",
            "option_type": "CE",
            "side": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 141.0,
        },
    ]
    legacy_path.write_text("".join(f"{json.dumps(row)}\n" for row in records), encoding="utf-8")
    trades = [
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "contract_key": "NIFTY|CE|2026-03-30|23000",
            "opened_at": opened_dt.isoformat(),
            "closed_at": closed_dt.isoformat(),
            "entry_price": 100.0,
            "expiry": "2026-03-30",
            "qty": 75,
            "hold_sec": 600,
            "mfe_pct": 52.0,
            "mae_pct": -4.0,
            "pnl": 9.0,
        }
    ]

    lens = gateway._buyer_lens_metrics_from_trades(trades, scope="unit_test_closed_trade_exact_legacy")

    assert lens["source_mode"] == "EXACT"
    assert lens["exact_trade_count"] == 1
    assert lens["exact_used_count"] == 1
    assert lens["overall"]["source_mode"] == "EXACT"
    assert lens["overall"]["median_minutes_to_1p5x"] == pytest.approx(3.0)


def test_closed_trade_exact_outcome_snapshot_dedupes_overlapping_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)
    primary_path = tmp_path / "live_intraday_snapshots.jsonl"
    legacy_path = tmp_path / "legacy_live_intraday_snapshots1.jsonl"
    parquet_dir = tmp_path / "parquet_1m"
    monkeypatch.setattr("live_gateway.LIVE_INTRADAY_SNAPSHOT_PATH", primary_path)
    monkeypatch.setattr("live_gateway.LEGACY_LIVE_INTRADAY_SNAPSHOT_PATHS", (legacy_path,))
    monkeypatch.setattr("live_gateway.LIVE_SNAPSHOT_PARQUET_1M_DIR", parquet_dir)
    opened_dt = datetime(2026, 3, 27, 9, 20, 0)
    closed_dt = datetime(2026, 3, 27, 9, 30, 0)
    records = [
        {
            "ts_iso": datetime(2026, 3, 27, 9, 20, 20).isoformat(),
            "symbol": "NIFTY",
            "option_type": "CE",
            "side": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 95.0,
        },
        {
            "ts_iso": datetime(2026, 3, 27, 9, 22, 40).isoformat(),
            "symbol": "NIFTY",
            "option_type": "CE",
            "side": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 151.0,
        },
        {
            "ts_iso": datetime(2026, 3, 27, 9, 29, 40).isoformat(),
            "symbol": "NIFTY",
            "option_type": "CE",
            "side": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 144.0,
        },
    ]
    payload = "".join(f"{json.dumps(row)}\n" for row in records)
    primary_path.write_text(payload, encoding="utf-8")
    legacy_path.write_text(payload, encoding="utf-8")
    trades = [
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "contract_key": "NIFTY|CE|2026-03-30|23000",
            "opened_at": opened_dt.isoformat(),
            "closed_at": closed_dt.isoformat(),
            "entry_price": 100.0,
            "expiry": "2026-03-30",
            "qty": 75,
        }
    ]

    exact = gateway._closed_trade_exact_outcome_snapshot(trades, force=True)
    trade_row = next(iter((exact.get("trade_rows") or {}).values()))

    assert exact["jsonl_source_count"] == 2
    assert exact["matched_snapshot_rows"] == 3
    assert exact["matched_snapshot_points"] == 3
    assert trade_row["matched_snapshot_points"] == 3
    assert trade_row["exact_used"] is True


def test_buyer_lens_metrics_promotes_exact_from_parquet_replay_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)
    primary_path = tmp_path / "live_intraday_snapshots.jsonl"
    parquet_dir = tmp_path / "parquet_1m"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = parquet_dir / "date=2026-03-27.parquet"
    monkeypatch.setattr("live_gateway.LIVE_INTRADAY_SNAPSHOT_PATH", primary_path)
    monkeypatch.setattr("live_gateway.LEGACY_LIVE_INTRADAY_SNAPSHOT_PATHS", ())
    monkeypatch.setattr("live_gateway.LIVE_SNAPSHOT_PARQUET_1M_DIR", parquet_dir)
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
            SELECT
                TIMESTAMP '2026-03-27 09:20:20' AS bucket_ts,
                '2026-03-27' AS bucket_date,
                'NIFTY' AS symbol,
                'CE' AS option_type,
                23000.0 AS strike,
                '2026-03-30' AS expiry_date,
                TIMESTAMP '2026-03-27 09:20:20' AS ts_last,
                'CE' AS side_last,
                95.0 AS contract_ltp_last,
                95.0 AS contract_ltp_mean
            UNION ALL
            SELECT
                TIMESTAMP '2026-03-27 09:22:40',
                '2026-03-27',
                'NIFTY',
                'CE',
                23000.0,
                '2026-03-30',
                TIMESTAMP '2026-03-27 09:22:40',
                'CE',
                151.0,
                151.0
            UNION ALL
            SELECT
                TIMESTAMP '2026-03-27 09:29:40',
                '2026-03-27',
                'NIFTY',
                'CE',
                23000.0,
                '2026-03-30',
                TIMESTAMP '2026-03-27 09:29:40',
                'CE',
                144.0,
                144.0
        ) TO '{str(parquet_path)}' (FORMAT PARQUET)
        """
    )
    con.close()
    opened_dt = datetime(2026, 3, 27, 9, 20, 0)
    closed_dt = datetime(2026, 3, 27, 9, 30, 0)
    trades = [
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "contract_key": "NIFTY|CE|2026-03-30|23000",
            "opened_at": opened_dt.isoformat(),
            "closed_at": closed_dt.isoformat(),
            "entry_price": 100.0,
            "expiry": "2026-03-30",
            "qty": 75,
            "hold_sec": 600,
            "mfe_pct": 60.0,
            "mae_pct": -5.0,
            "pnl": 12.0,
        }
    ]

    lens = gateway._buyer_lens_metrics_from_trades(trades, scope="unit_test_closed_trade_exact_parquet")

    assert lens["source_mode"] == "EXACT"
    assert lens["exact_trade_count"] == 1
    assert lens["exact_used_count"] == 1
    assert lens["overall"]["source_mode"] == "EXACT"
    assert lens["overall"]["median_minutes_to_1p5x"] == pytest.approx(2.667, rel=1e-2)


def test_abstain_quality_snapshot_tracks_protected_high_confidence_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)
    rows = [
        {
            "symbol": "NIFTY",
            "trade": "ALLOWED",
            "is_allowed": True,
            "confidence": 61.0,
        },
        {
            "symbol": "RELIANCE",
            "trade": "AVOID",
            "is_allowed": False,
            "confidence": 58.0,
            "entry_block_reason": "opening_window_expired",
            "auto_gate_reasons": ["signal_refresh_stale"],
            "spread_gate_blocked": True,
        },
        {
            "symbol": "SBIN",
            "trade": "AVOID",
            "is_allowed": False,
            "confidence": 44.0,
            "entry_block_reason": "signal_not_allowed",
            "threshold_pass_breakdown": {
                "direction": False,
                "spike": True,
                "score": True,
                "min_gain": True,
                "rr_ratio": True,
                "max_stop_pct": True,
            },
        },
    ]

    abstain = gateway._abstain_quality_snapshot(
        rows,
        gate_starvation={
            "one_gate_away_rows": 1,
            "timing_expired_rows": 1,
            "freshness_fail_rows": 1,
            "buyer_cost_fail_rows": 1,
            "spread_fail_rows": 1,
            "liquidity_fail_rows": 0,
            "pair_truth_fail_rows": 0,
            "contract_truth_fail_rows": 0,
            "model_context_fail_rows": 0,
            "near_pass_rows": [{"symbol": "SBIN", "gate": "direction"}],
        },
    )

    assert abstain["blocked_rows"] == 2
    assert abstain["allowed_rows"] == 1
    assert abstain["protected_quality_rows"] == 1
    assert abstain["one_gate_away_rows"] == 1
    assert abstain["high_conf_blocked_rows"] == 1
    assert abstain["high_conf_quality_blocked_rows"] == 1
    assert abstain["false_positive_reduction_pct"] == pytest.approx(100.0)
    assert abstain["protected_symbols"] == ["RELIANCE"]
    assert abstain["high_conf_blocked_symbols"] == ["RELIANCE"]
    assert abstain["top_quality_block_reasons"][0]["reason"] == "opening_window_expired"


def test_panel_meta_keeps_held_underlyings_out_of_fresh_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=3)).isoformat()

    panel_meta = gateway._build_panel_meta(
        market={
            "RELIANCE": {
                "symbol": "RELIANCE",
                "underlying": 1418.5,
                "underlying_source": "UPSTOX_WS_LIVE_HOLD",
                "underlying_updated_at": fresh_iso,
                "contract_ltp": 20.9,
                "contract_source": "DHAN_WS_LIVE",
                "contract_updated_at": fresh_iso,
                "signal_updated_at": fresh_iso,
            },
            "ICICIBANK": {
                "symbol": "ICICIBANK",
                "underlying": 1236.2,
                "underlying_source": "DHAN_WS_LIVE",
                "underlying_updated_at": fresh_iso,
                "contract_ltp": 69.5,
                "contract_source": "DHAN_WS_LIVE",
                "contract_updated_at": fresh_iso,
                "signal_updated_at": fresh_iso,
            },
        },
        positions={},
        closed_trades=[],
        learning={},
        performance={},
        runtime_health={},
        shadow_execution={},
        compact=True,
    )

    market_meta = panel_meta["market"]
    assert market_meta["live_underlying_rows"] == 2
    assert market_meta["live_underlying_fresh_rows"] == 1
    assert market_meta["hold_underlying_rows"] == 1
    assert market_meta["source_hold_rows"] == 0
    assert market_meta["source_mixed_rows"] == 1
    assert market_meta["source_agree_rows"] == 1
    assert market_meta["live_contract_rows"] == 2
    assert market_meta["live_contract_fresh_rows"] == 2


def test_panel_meta_readiness_gate_blocks_on_shadow_analytics_and_prediction_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=2)).isoformat()
    market = {
        "NIFTY": {
            "symbol": "NIFTY",
            "underlying": 22480.0,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": fresh_iso,
            "contract_ltp": 118.4,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "signal_updated_at": fresh_iso,
            "contract_bid_price": 118.0,
            "contract_ask_price": 118.8,
            "contract_bid_qty": 900,
            "contract_ask_qty": 1200,
            "lot_size": 75,
        }
    }
    gateway.state["market"] = market
    gateway.state["errors"] = ["step_prediction_symbol:NIFTY:Timeout(10.0s)"]

    panel_meta = gateway._build_panel_meta(
        market=market,
        positions={},
        closed_trades=[],
        learning={},
        performance={},
        runtime_health={
            "dhan_ws": {
                "connected": True,
                "mode": "quote",
                "last_message_at": fresh_iso,
            },
            "upstox_ws": {
                "connected": False,
                "mode": "ltpc",
                "last_message_at": "",
            },
        },
        shadow_execution={
            "status": "stale",
            "daemon_running": False,
            "current": False,
            "sample_fresh": False,
            "heartbeat_fresh": False,
        },
        compact=True,
        buyer_boards={},
        buyer_flow_daily={},
        analysis_scores={},
    )

    readiness = panel_meta["readiness"]
    checks = {row["id"]: row for row in readiness["checks"]}

    assert readiness["scope"] == "operator_open_readiness_v1"
    assert readiness["status"] == "BLOCKED"
    assert readiness["prediction_timeout_count"] == 1
    assert checks["quotes"]["status"] == "PASS"
    assert checks["underlying"]["status"] == "PASS"
    assert checks["contracts"]["status"] == "PASS"
    assert checks["shadow"]["status"] == "FAIL"
    assert checks["analytics"]["status"] == "FAIL"
    assert checks["predictor"]["status"] == "FAIL"
    assert any("Analytics:" in reason for reason in readiness["blocking_reasons"])
    assert any("Predictor:" in reason for reason in readiness["blocking_reasons"])


def test_panel_meta_preopen_readiness_treats_shadow_no_sample_as_warmup_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=2)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: False)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "PREOPEN")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "DISABLED")

    market = {
        "NIFTY": {
            "symbol": "NIFTY",
            "underlying": 22480.0,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": fresh_iso,
            "contract_ltp": 118.4,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "signal_updated_at": fresh_iso,
            "contract_bid_price": 118.0,
            "contract_ask_price": 118.8,
            "contract_bid_qty": 900,
            "contract_ask_qty": 1200,
            "lot_size": 75,
        }
    }
    gateway.state["market"] = market

    panel_meta = gateway._build_panel_meta(
        market=market,
        positions={},
        closed_trades=[],
        learning={},
        performance={},
        runtime_health={
            "dhan_ws": {
                "connected": True,
                "mode": "quote",
                "last_message_at": fresh_iso,
            },
            "upstox_ws": {
                "connected": True,
                "mode": "ltpc",
                "last_message_at": fresh_iso,
            },
        },
        shadow_execution={
            "status": "no_sample",
            "daemon_running": True,
            "current": False,
            "sample_fresh": False,
            "sample_age_sec": None,
            "heartbeat_fresh": True,
            "heartbeat_age_sec": 5.0,
        },
        compact=True,
        buyer_boards={"sides": {"CE": {"summary": {"row_count": 1}}}},
        buyer_flow_daily={"large_ticks": {"event_count": 1}},
        analysis_scores={"NIFTY": {"score": 1}},
    )

    readiness = panel_meta["readiness"]
    checks = {row["id"]: row for row in readiness["checks"]}

    assert readiness["status"] == "WATCH"
    assert checks["quotes"]["status"] == "PASS"
    assert checks["underlying"]["status"] == "PASS"
    assert checks["contracts"]["status"] == "PASS"
    assert checks["shadow"]["status"] == "WARN"
    assert "Pre-open shadow lane warming up." in checks["shadow"]["detail"]


def test_panel_meta_quotes_warn_when_secondary_provider_is_connected_but_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=2)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")

    market = {
        "NIFTY": {
            "symbol": "NIFTY",
            "underlying": 22480.0,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": fresh_iso,
            "contract_ltp": 118.4,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "signal_updated_at": fresh_iso,
            "contract_bid_price": 118.0,
            "contract_ask_price": 118.8,
            "contract_bid_qty": 900,
            "contract_ask_qty": 1200,
            "lot_size": 75,
        }
    }
    gateway.state["market"] = market

    panel_meta = gateway._build_panel_meta(
        market=market,
        positions={},
        closed_trades=[],
        learning={},
        performance={},
        runtime_health={
            "dhan_ws": {
                "connected": True,
                "mode": "full",
                "last_message_at": fresh_iso,
                "health_state": "LIVE_QUOTES",
            },
            "upstox_ws": {
                "connected": True,
                "mode": "full",
                "last_message_at": fresh_iso,
                "health_state": "CONNECTED_NO_VALID_QUOTES",
            },
        },
        shadow_execution={
            "status": "live",
            "daemon_running": True,
            "current": True,
            "sample_fresh": True,
            "heartbeat_fresh": True,
            "heartbeat_age_sec": 5.0,
        },
        compact=True,
        buyer_boards={"sides": {"CE": {"summary": {"row_count": 1}}}},
        buyer_flow_daily={"large_ticks": {"event_count": 1}},
        analysis_scores={"NIFTY": {"score": 1}},
    )

    readiness = panel_meta["readiness"]
    checks = {row["id"]: row for row in readiness["checks"]}

    assert checks["quotes"]["status"] == "WARN"
    assert "provider is degraded" in checks["quotes"]["detail"]
    assert "Upstox degraded(no valid quotes)" in checks["quotes"]["detail"]


def test_gate_starvation_snapshot_surfaces_one_gate_away_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)

    snap = gateway._gate_starvation_snapshot(
        [
            {
                "symbol": "NIFTY",
                "selected_side": "CE",
                "trade": "AVOID",
                "entry_block_reason": "signal_not_allowed",
                "rr_ratio": 3.58,
                "target_gain_pct": 6.4,
                "stoploss_pct": -1.8,
                "thresholds_used": {
                    "direction": 45.0,
                    "spike": 45.0,
                    "score": 45.0,
                    "min_gain": 5.0,
                    "rr_ratio": 4.0,
                    "max_stop_pct": 2.0,
                },
                "threshold_pass_breakdown": {
                    "direction": True,
                    "spike": True,
                    "score": True,
                    "min_gain": True,
                    "rr_ratio": False,
                    "max_stop_pct": True,
                },
            }
        ]
    )

    assert snap["rows"] == 1
    assert snap["blocked_rows"] == 1
    assert snap["buyer_fail_rows"] == 1
    assert snap["one_gate_away_rows"] == 1
    assert snap["near_pass_rows"][0]["symbol"] == "NIFTY"
    assert snap["near_pass_rows"][0]["gate"] == "rr_ratio"


def test_stock_pressure_sidecar_flags_bear_warning_and_dual_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)

    def _row(ce: float, pe: float) -> dict:
        return {
            "ce_selection_confidence": float(ce),
            "pe_selection_confidence": float(pe),
            "auto_quality_pass": True,
            "feed_quality_grade": "GREEN",
            "live_side_balance_class": "OK",
        }

    bear_sidecar = gateway._stock_pressure_sidecar_snapshot(
        market={
            "NIFTY": _row(41.0, 46.5),
            "HDFCBANK": _row(24.0, 57.0),
            "ICICIBANK": _row(28.0, 54.0),
            "RELIANCE": _row(31.0, 55.0),
            "BHARTIARTL": _row(34.0, 50.0),
            "SBIN": _row(37.0, 44.0),
            "AXISBANK": _row(33.0, 48.0),
            "KOTAKBANK": _row(32.0, 49.0),
            "BAJFINANCE": _row(29.0, 51.0),
        }
    )

    assert bear_sidecar["available"] is True
    assert bear_sidecar["breadth_confirm_state"] == "PE_CONFIRM"
    assert bear_sidecar["stock_side"] == "PE"
    assert bear_sidecar["stock_bear_warning_score"] >= 55.0
    assert bear_sidecar["suppressor_active"] is True
    assert bear_sidecar["suppressor_mode"] == "CE_ONLY"
    assert bear_sidecar["suppressor_ce_penalty_pct"] >= 6.0

    dual_sidecar = gateway._stock_pressure_sidecar_snapshot(
        market={
            "NIFTY": _row(39.0, 38.2),
            "HDFCBANK": _row(38.5, 37.8),
            "ICICIBANK": _row(39.0, 38.1),
            "RELIANCE": _row(37.5, 37.9),
            "BHARTIARTL": _row(38.2, 37.6),
            "SBIN": _row(38.7, 38.4),
            "AXISBANK": _row(37.9, 38.0),
            "KOTAKBANK": _row(38.3, 37.7),
            "BAJFINANCE": _row(38.1, 37.9),
        }
    )

    assert dual_sidecar["breadth_confirm_state"] == "DUAL_PRESSURE"
    assert dual_sidecar["dual_pressure_flag"] is True
    assert dual_sidecar["dual_pressure_score"] >= 60.0
    assert dual_sidecar["suppressor_active"] is True
    assert dual_sidecar["suppressor_mode"] == "BOTH"
    assert dual_sidecar["suppressor_ce_penalty_pct"] == pytest.approx(8.0)
    assert dual_sidecar["suppressor_pe_penalty_pct"] == pytest.approx(8.0)


def test_snapshot_refreshes_market_row_data_freshness_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_panel_meta(monkeypatch)
    freshness = {
        "intraday_max_date": "2026-03-25",
        "intraday_max_ts": "2026-03-25 15:29:58.620000",
        "intraday_data_age_sec": 7200.0,
        "intraday_lag_days": 0,
        "symbol_max_ts": {"NIFTY": "2026-03-25 15:29:58.620000"},
        "symbol_data_age_sec": {"NIFTY": 7200.0},
        "symbol_lag_days": {"NIFTY": 0},
        "eod_max_date": "2026-03-24",
    }
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda force=False: freshness)
    gateway.state["ts"] = datetime.now().isoformat()
    gateway.state["tick"] = 1
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "underlying": 23306.5,
            "confidence": 43.0,
            "trade": "AVOID",
            "signal_updated_at": (datetime.now() - timedelta(minutes=5)).isoformat(),
        }
    }

    snap = gateway.snapshot(compact=True)
    row = snap["market"]["NIFTY"]

    assert row["data_last_ts"] == "2026-03-25 15:29:58.620000"
    assert row["data_age_sec"] == pytest.approx(7200.0)
    assert row["data_lag_days"] == 0
    assert row["intraday_max_ts"] == "2026-03-25 15:29:58.620000"
