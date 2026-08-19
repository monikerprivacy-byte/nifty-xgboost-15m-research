from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import shadow_execution_intraday_index_15m as shadow_module
import utils.shadow_runtime as shadow_runtime
from utils.shadow_runtime import build_shadow_heartbeat_payload, shadow_runtime_status_from_files


def test_extract_signal_backfills_shadow_segment_key_for_index_symbol() -> None:
    signal = shadow_module._extract_signal(
        {
            "direction_probability": 0.61,
            "spike_probability": 0.42,
            "blast_probability": 0.24,
            "data_source_used": "INTRADAY",
            "segment_key": "",
            "adjusted_strike": 23600,
            "contract_updated_at": "2026-03-17T15:29:52+05:30",
            "underlying_updated_at": "2026-03-17T15:29:52+05:30",
            "contract_quote_source_used": "LIVE_GATEWAY",
            "contract_quote_match_type": "exact_intraday",
        },
        symbol="NIFTY",
    )

    assert signal["segment_key"] == "INTRADAY_INDEX_15M"
    assert signal["run_type"] == "shadow_intraday"
    assert signal["strike"] == 23600.0
    assert signal["contract_updated_at"] == "2026-03-17T15:29:52+05:30"
    assert signal["underlying_updated_at"] == "2026-03-17T15:29:52+05:30"
    assert signal["contract_quote_source_used"] == "LIVE_GATEWAY"
    assert signal["contract_quote_match_type"] == "exact_intraday"


def test_summarize_from_log_keeps_symbol_segment_metadata(monkeypatch, tmp_path) -> None:
    log_path = tmp_path / "shadow_intraday_index_15m_predictions.jsonl"
    row = {
        "ts": "2026-03-12T12:35:34+05:30",
        "session_date": "2026-03-12",
        "symbol": "NIFTY",
        "option_type": "CE",
        "baseline": {
            "segment_key": "",
            "run_type": "",
        },
        "challenger": {
            "segment_key": "",
            "run_type": "shadow_micro_alpha_pack",
        },
        "delta": {
            "direction_probability": 0.02,
            "spike_probability": 0.0,
            "target_gain_pct": 1.25,
            "stoploss_pct": -0.4,
            "trade_allowed_flip": 0,
        },
    }
    log_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(shadow_module, "SHADOW_PRED_LOG", log_path)

    summary = shadow_module._summarize_from_log(session_dates=["2026-03-12"])
    slot = summary["sessions_by_symbol"]["2026-03-12"]["NIFTY"]

    assert slot["segment_key"] == "INTRADAY_INDEX_15M"
    assert slot["run_type"] == "shadow_micro_alpha_pack"


def test_summarize_from_log_keeps_latest_side_shadow_strike_metadata(monkeypatch, tmp_path) -> None:
    log_path = tmp_path / "shadow_intraday_index_15m_predictions.jsonl"
    rows = [
        {
            "ts": "2026-03-12T12:35:34+05:30",
            "session_date": "2026-03-12",
            "symbol": "NIFTY",
            "option_type": "CE",
            "challenger": {
                "segment_key": "INTRADAY_INDEX_15M",
                "run_type": "shadow_micro_alpha_pack",
                "selected_expiry": "2026-03-17",
                "strike": 23600,
                "current_price": 172.3,
                "confidence_pct": 0.4147,
                "is_trade_allowed": False,
            },
            "delta": {
                "direction_probability": 0.02,
                "spike_probability": 0.0,
                "target_gain_pct": 1.25,
                "stoploss_pct": -0.4,
                "trade_allowed_flip": 0,
            },
        },
        {
            "ts": "2026-03-12T12:35:40+05:30",
            "session_date": "2026-03-12",
            "symbol": "NIFTY",
            "option_type": "PE",
            "challenger": {
                "segment_key": "INTRADAY_INDEX_15M",
                "run_type": "shadow_micro_alpha_pack",
                "selected_expiry": "2026-03-17",
                "strike": 23600,
                "current_price": 149.2,
                "confidence_pct": 0.3947,
                "is_trade_allowed": False,
            },
            "delta": {
                "direction_probability": -0.01,
                "spike_probability": 0.0,
                "target_gain_pct": 0.95,
                "stoploss_pct": -0.2,
                "trade_allowed_flip": 0,
            },
        },
    ]
    log_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(shadow_module, "SHADOW_PRED_LOG", log_path)

    summary = shadow_module._summarize_from_log(session_dates=["2026-03-12"])
    slot = summary["sessions_by_symbol"]["2026-03-12"]["NIFTY"]

    assert slot["ce_shadow_strike"] == 23600.0
    assert slot["ce_shadow_expiry"] == "2026-03-17"
    assert slot["ce_shadow_current_price"] == 172.3
    assert slot["pe_shadow_strike"] == 23600.0
    assert slot["pe_shadow_current_price"] == 149.2


def test_shadow_cycle_sleep_sec_subtracts_compute_elapsed() -> None:
    assert shadow_module._shadow_cycle_sleep_sec(elapsed_sec=3.0, poll_sec=20.0) == 17.0
    assert shadow_module._shadow_cycle_sleep_sec(elapsed_sec=25.0, poll_sec=20.0) == 0.0
    assert shadow_module._shadow_cycle_sleep_sec(elapsed_sec=1.0, poll_sec=2.0) == 4.0


def test_is_live_session_respects_holiday_calendar() -> None:
    holiday_dt = datetime(2026, 3, 26, 10, 0, tzinfo=shadow_module.IST)

    assert "2026-03-26" in shadow_module.SHADOW_NSE_HOLIDAYS
    assert shadow_module._is_live_session(holiday_dt) is False


def test_is_live_session_uses_915_open_not_900() -> None:
    pre_open = datetime(2026, 3, 25, 9, 10, tzinfo=shadow_module.IST)
    at_open = datetime(2026, 3, 25, 9, 15, tzinfo=shadow_module.IST)

    assert shadow_module._is_live_session(pre_open) is False
    assert shadow_module._is_live_session(at_open) is True


def test_refresh_empty_shadow_latest_artifacts_clears_stale_rollups_when_logs_are_empty(
    monkeypatch,
    tmp_path: Path,
) -> None:
    pred_log = tmp_path / "shadow_intraday_index_15m_predictions.jsonl"
    summary_path = tmp_path / "shadow_intraday_index_15m_summary_latest.json"
    trades_log = tmp_path / "shadow_intraday_index_15m_trades.jsonl"
    trades_summary_path = tmp_path / "shadow_intraday_index_15m_trades_summary_latest.json"
    pred_log.write_text("", encoding="utf-8")
    trades_log.write_text("", encoding="utf-8")
    summary_path.write_text(json.dumps({"session_dates": ["2026-03-19"], "sessions": {"2026-03-19": {"rows": 282}}}), encoding="utf-8")
    trades_summary_path.write_text(json.dumps({"overall": {"closed_count": 4}}), encoding="utf-8")
    monkeypatch.setattr(shadow_module, "SHADOW_PRED_LOG", pred_log)
    monkeypatch.setattr(shadow_module, "SHADOW_SUMMARY_LATEST", summary_path)
    monkeypatch.setattr(shadow_module, "SHADOW_TRADES_LOG", trades_log)
    monkeypatch.setattr(shadow_module, "SHADOW_TRADES_SUMMARY_LATEST", trades_summary_path)

    shadow_module._refresh_empty_shadow_latest_artifacts_if_needed()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    trades_summary = json.loads(trades_summary_path.read_text(encoding="utf-8"))
    assert summary["overall"]["rows"] == 0
    assert summary.get("session_dates", []) == []
    assert trades_summary["overall"]["closed_trades"] == 0


def test_entry_from_signal_persists_contract_metadata() -> None:
    trade = shadow_module._entry_from_signal(
        ts_iso="2026-03-16T09:00:04.275229+05:30",
        session_date="2026-03-16",
        model_name="BASELINE",
        symbol="NIFTY",
        option_type="CE",
        signal={
            "is_trade_allowed": True,
            "current_price": 265.85,
            "model_stoploss_pct": -2.5,
            "target_gain_pct": 7.0,
            "selected_expiry": "2026-03-17",
            "strike": 23150.0,
        },
        tgt1_book_frac=0.4,
        be_buffer_pct=0.2,
        tgt2_use_model_gain=True,
        tgt2_risk_cap_mult=2.0,
        trail_gap_mult=0.65,
    )

    assert trade is not None
    assert trade["strike"] == 23150.0
    assert trade["expiry"] == "2026-03-17"
    assert trade["contract_key"] == "NIFTY|CE|2026-03-17|23150"


def test_runtime_apply_target_policy_uses_nifty_regime_target_for_short_dte_otm() -> None:
    cfg = shadow_module._runtime_v21_default()
    cfg["enabled"] = True
    cfg["target_policy"]["enabled"] = True
    cfg["target_policy"]["mode"] = "nifty_dte_moneyness_ladder_v1"
    cfg["target_policy"]["gain_mult"] = 1.25

    out = shadow_module._runtime_apply_target_policy(
        {
            "symbol": "NIFTY",
            "option_type": "PE",
            "target_gain_%": 4.0,
            "model_stoploss_%": -5.0,
            "selected_expiry": "2026-03-17",
            "contract_updated_at": "2026-03-16T10:00:00+05:30",
            "moneyness_label": "OTM",
        },
        cfg=cfg,
        runtime_enabled=True,
    )

    assert out["target_gain_%"] == 50.0
    assert out["shadow_target_regime_key"] == "SHORT_DTE_OTM_1P5X_TO_2P0X"
    assert out["shadow_target_regime_dte_bucket"] == "1DTE"
    assert out["shadow_target_regime_moneyness_label"] == "OTM"
    assert out["shadow_target_primary_target_pct"] == 50.0
    assert out["shadow_target_secondary_target_pct"] == 100.0


def test_runtime_apply_target_policy_falls_back_to_dynamic_clip_for_non_nifty() -> None:
    cfg = shadow_module._runtime_v21_default()
    cfg["enabled"] = True
    cfg["target_policy"]["enabled"] = True
    cfg["target_policy"]["mode"] = "nifty_dte_moneyness_ladder_v1"
    cfg["target_policy"]["gain_mult"] = 1.25

    out = shadow_module._runtime_apply_target_policy(
        {
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "target_gain_%": 8.0,
            "model_stoploss_%": -4.0,
            "selected_expiry": "2026-03-17",
            "contract_updated_at": "2026-03-16T10:00:00+05:30",
            "moneyness_label": "OTM",
        },
        cfg=cfg,
        runtime_enabled=True,
    )

    assert out["target_gain_%"] == 10.0
    assert "shadow_target_regime_key" not in out


class _FakeShadowEngine:
    def __init__(self, label: str) -> None:
        self.label = label
        self.calls = []

    def predict_auto(self, *, symbol: str, option_type: str, use_optimized_settings: bool = True, **kwargs):
        self.calls.append(
            {
                "symbol": symbol,
                "option_type": option_type,
                "use_optimized_settings": use_optimized_settings,
                "kwargs": dict(kwargs),
            }
        )
        is_challenger = self.label == "challenger"
        return {
            "direction_probability": 0.72 if is_challenger else 0.61,
            "spike_probability": 0.44,
            "current_price": 112.5 if option_type == "CE" else 87.25,
            "target_gain_%": 2.5 if is_challenger else 1.2,
            "stoploss_%": -0.75 if is_challenger else -0.5,
            "model_stoploss_%": -0.75 if is_challenger else -0.5,
            "rr_ratio": 3.33 if is_challenger else 2.4,
            "is_trade_allowed": False,
            "moneyness_bucket": -1,
            "blast_probability": 0.41 if is_challenger else 0.39,
            "selected_expiry": "2026-03-30",
            "auto_gate_reasons": [],
            "data_source_used": "INTRADAY",
            "segment_key": "INTRADAY_INDEX_15M",
            "run_type": "shadow_micro_alpha_pack" if is_challenger else "best_mix_deploy",
        }


def test_snapshot_pair_reuses_recent_baseline_cache() -> None:
    baseline = _FakeShadowEngine("baseline")
    challenger = _FakeShadowEngine("challenger")
    cache = {}

    first = shadow_module._snapshot_pair(
        baseline_engine=baseline,
        challenger_engine=challenger,
        symbol="NIFTY",
        baseline_cache=cache,
        baseline_refresh_sec=90.0,
    )
    second = shadow_module._snapshot_pair(
        baseline_engine=baseline,
        challenger_engine=challenger,
        symbol="NIFTY",
        baseline_cache=cache,
        baseline_refresh_sec=90.0,
    )

    assert len(first) == 2
    assert len(second) == 2
    assert len(baseline.calls) == 2
    assert len(challenger.calls) == 4
    assert sorted(cache.keys()) == ["NIFTY|CE", "NIFTY|PE"]


def test_snapshot_pair_refreshes_baseline_when_cache_is_stale() -> None:
    baseline = _FakeShadowEngine("baseline")
    challenger = _FakeShadowEngine("challenger")
    cache = {}

    shadow_module._snapshot_pair(
        baseline_engine=baseline,
        challenger_engine=challenger,
        symbol="BANKNIFTY",
        baseline_cache=cache,
        baseline_refresh_sec=90.0,
    )
    for slot in cache.values():
        slot["ts_monotonic"] = 0.0

    shadow_module._snapshot_pair(
        baseline_engine=baseline,
        challenger_engine=challenger,
        symbol="BANKNIFTY",
        baseline_cache=cache,
        baseline_refresh_sec=90.0,
    )

    assert len(baseline.calls) == 4
    assert len(challenger.calls) == 4


def _shadow_watchdog_row(
    *,
    ts: str,
    current_price: float,
    contract_updated_at: str,
    contract_quote_source_used: str = "INTRADAY",
    contract_quote_match_type: str = "",
) -> dict:
    return {
        "ts": ts,
        "symbol": "NIFTY",
        "option_type": "CE",
        "challenger": {
            "current_price": current_price,
            "confidence_pct": 0.44,
            "target_gain_pct": 2.5,
            "stoploss_pct": -0.5,
            "is_trade_allowed": False,
            "strike": 23150.0,
            "selected_expiry": "2026-03-17",
            "data_source_used": "INTRADAY",
            "segment_key": "INTRADAY_INDEX_15M",
            "run_type": "shadow_intraday",
            "contract_updated_at": contract_updated_at,
            "underlying_updated_at": contract_updated_at,
            "contract_quote_source_used": contract_quote_source_used,
            "contract_quote_match_type": contract_quote_match_type,
        },
    }


def test_shadow_watchdog_keeps_fresh_same_signature_live_until_input_is_old(monkeypatch) -> None:
    watchdog = shadow_module._normalize_watchdog_state({"freeze_cycles": 3, "slots": {}})
    monkeypatch.setattr(shadow_module, "SHADOW_FROZEN_SLOT_MIN_INPUT_AGE_SEC", 60.0)

    row1 = _shadow_watchdog_row(
        ts="2026-03-16T10:00:00+05:30",
        current_price=100.0,
        contract_updated_at="2026-03-16T09:59:58",
    )
    row2 = _shadow_watchdog_row(
        ts="2026-03-16T10:00:20+05:30",
        current_price=100.0,
        contract_updated_at="2026-03-16T09:59:58",
    )
    row3 = _shadow_watchdog_row(
        ts="2026-03-16T10:00:40+05:30",
        current_price=100.0,
        contract_updated_at="2026-03-16T09:59:58",
    )
    live = shadow_module._update_shadow_watchdog_state(watchdog, row1, freeze_cycles=3)
    assert live["status"] == "LIVE"
    live = shadow_module._update_shadow_watchdog_state(watchdog, row2, freeze_cycles=3)
    assert live["status"] == "LIVE"
    live = shadow_module._update_shadow_watchdog_state(watchdog, row3, freeze_cycles=3)
    assert live["status"] == "LIVE"
    assert live["same_signature_count"] == 3
    assert live["last_input_age_sec"] == 42.0

    frozen = shadow_module._update_shadow_watchdog_state(
        watchdog,
        _shadow_watchdog_row(
            ts="2026-03-16T10:01:10+05:30",
            current_price=100.0,
            contract_updated_at="2026-03-16T09:59:58",
        ),
        freeze_cycles=3,
    )
    assert frozen["status"] == "STALE_FROZEN"
    assert frozen["status_reason"] == "same_signature_4"
    assert frozen["last_input_age_sec"] == 72.0


def test_shadow_watchdog_marks_frozen_and_resets_on_fresh_input(monkeypatch) -> None:
    watchdog = shadow_module._normalize_watchdog_state({"freeze_cycles": 3, "slots": {}})
    monkeypatch.setattr(shadow_module, "SHADOW_FROZEN_SLOT_MIN_INPUT_AGE_SEC", 60.0)

    row1 = _shadow_watchdog_row(
        ts="2026-03-16T10:00:00+05:30",
        current_price=100.0,
        contract_updated_at="2026-03-16T09:58:58+05:30",
        contract_quote_source_used="LIVE_GATEWAY",
        contract_quote_match_type="nearest_intraday_reanchor",
    )
    row2 = _shadow_watchdog_row(
        ts="2026-03-16T10:00:20+05:30",
        current_price=100.0,
        contract_updated_at="2026-03-16T09:58:58+05:30",
        contract_quote_source_used="LIVE_GATEWAY",
        contract_quote_match_type="nearest_intraday_reanchor",
    )
    row3 = _shadow_watchdog_row(
        ts="2026-03-16T10:00:40+05:30",
        current_price=100.0,
        contract_updated_at="2026-03-16T09:58:58+05:30",
        contract_quote_source_used="LIVE_GATEWAY",
        contract_quote_match_type="nearest_intraday_reanchor",
    )
    frozen = shadow_module._update_shadow_watchdog_state(watchdog, row1, freeze_cycles=3)
    assert frozen["status"] == "LIVE"
    frozen = shadow_module._update_shadow_watchdog_state(watchdog, row2, freeze_cycles=3)
    assert frozen["status"] == "LIVE"
    frozen = shadow_module._update_shadow_watchdog_state(watchdog, row3, freeze_cycles=3)
    assert frozen["status"] == "STALE_FROZEN"

    reset = shadow_module._update_shadow_watchdog_state(
        watchdog,
        _shadow_watchdog_row(
            ts="2026-03-16T10:01:00+05:30",
            current_price=100.0,
            contract_updated_at="2026-03-16T10:00:59+05:30",
        ),
        freeze_cycles=3,
    )
    assert reset["status"] == "AUTO_RESET_PENDING"
    assert reset["status_reason"] == "fresh_signature_after_frozen"


def test_shadow_runtime_status_requests_restart_when_heartbeat_is_stale(tmp_path: Path) -> None:
    pid_path = tmp_path / "shadow.pid"
    heartbeat_path = tmp_path / "shadow_heartbeat.json"
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    stale_iso = (datetime.now().astimezone() - timedelta(minutes=5)).isoformat()
    heartbeat_path.write_text(
        json.dumps(
            build_shadow_heartbeat_payload(
                daemon_pid=os.getpid(),
                status="OFFMARKET_IDLE",
                status_reason="market_closed_idle",
                market_session_active=False,
                last_cycle_at=stale_iso,
                last_write_ts=stale_iso,
            )
        ),
        encoding="utf-8",
    )

    payload = shadow_runtime_status_from_files(pid_path, heartbeat_path, stale_after_sec=30.0)

    assert payload["daemon_running"] is True
    assert payload["heartbeat_fresh"] is False
    assert payload["should_restart"] is True
    assert payload["restart_reason"] == "shadow_heartbeat_age_gt_30s"


def test_shadow_runtime_status_prefers_fresh_heartbeat_pid_when_pid_file_is_stale(tmp_path: Path) -> None:
    pid_path = tmp_path / "shadow.pid"
    heartbeat_path = tmp_path / "shadow_heartbeat.json"
    pid_path.write_text("999999", encoding="utf-8")
    fresh_iso = datetime.now().astimezone().isoformat()
    heartbeat_path.write_text(
        json.dumps(
            build_shadow_heartbeat_payload(
                daemon_pid=os.getpid(),
                status="OFFMARKET_IDLE",
                status_reason="market_closed_idle",
                market_session_active=False,
                last_cycle_at=fresh_iso,
                last_write_ts=fresh_iso,
            )
        ),
        encoding="utf-8",
    )

    payload = shadow_runtime_status_from_files(pid_path, heartbeat_path, stale_after_sec=30.0)

    assert payload["daemon_pid"] == os.getpid()
    assert payload["daemon_running"] is True
    assert payload["heartbeat_fresh"] is True
    assert payload["should_restart"] is False
    assert payload["restart_reason"] == ""


def test_shadow_runtime_status_resolves_matching_port_scoped_pid_file_from_heartbeat(tmp_path: Path) -> None:
    pid_path = tmp_path / "shadow_intraday_index_15m_daemon.pid"
    port_pid_path = tmp_path / "shadow_intraday_index_15m_daemon_8900.pid"
    heartbeat_path = tmp_path / "shadow_intraday_index_15m_heartbeat.json"
    port_pid_path.write_text(str(os.getpid()), encoding="utf-8")
    fresh_iso = datetime.now().astimezone().isoformat()
    heartbeat_path.write_text(
        json.dumps(
            build_shadow_heartbeat_payload(
                daemon_pid=os.getpid(),
                status="OFFMARKET_IDLE",
                status_reason="market_closed_idle",
                market_session_active=False,
                last_cycle_at=fresh_iso,
                last_write_ts=fresh_iso,
            )
        ),
        encoding="utf-8",
    )

    payload = shadow_runtime_status_from_files(pid_path, heartbeat_path, stale_after_sec=30.0)

    assert payload["daemon_pid"] == os.getpid()
    assert payload["daemon_running"] is True
    assert payload["pid_file_present"] is True
    assert payload["pid_file_path"] == str(port_pid_path)
    assert payload["should_restart"] is False


def test_shadow_runtime_status_uses_last_write_ts_for_fresh_bootstrap_heartbeat(tmp_path: Path) -> None:
    pid_path = tmp_path / "shadow.pid"
    heartbeat_path = tmp_path / "shadow_heartbeat.json"
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    stale_cycle_iso = (datetime.now().astimezone() - timedelta(minutes=5)).isoformat()
    fresh_write_iso = datetime.now().astimezone().isoformat()
    heartbeat_path.write_text(
        json.dumps(
            build_shadow_heartbeat_payload(
                daemon_pid=os.getpid(),
                daemon_started_at=fresh_write_iso,
                status="STARTING",
                status_reason="shadow_loop_bootstrap",
                market_session_active=True,
                last_cycle_at=stale_cycle_iso,
                last_write_ts=fresh_write_iso,
            )
        ),
        encoding="utf-8",
    )

    payload = shadow_runtime_status_from_files(pid_path, heartbeat_path, stale_after_sec=30.0)

    assert payload["daemon_running"] is True
    assert payload["heartbeat_fresh"] is True
    assert payload["heartbeat_last_at"] == fresh_write_iso
    assert payload["should_restart"] is False
    assert payload["restart_reason"] == ""
    assert payload["bootstrap_grace_active"] is True


def test_read_json_dict_retries_transient_json_parse_error(
    tmp_path: Path, monkeypatch
) -> None:
    heartbeat_path = tmp_path / "shadow_heartbeat.json"
    heartbeat_path.write_text('{"status":"LIVE_CYCLE"}', encoding="utf-8")
    original_loads = shadow_runtime.json.loads
    calls = {"count": 0}

    def _loads_once_flaky(raw: str, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise json.JSONDecodeError("transient", raw, 0)
        return original_loads(raw, *args, **kwargs)

    monkeypatch.setattr(shadow_runtime.json, "loads", _loads_once_flaky)

    payload = shadow_runtime.read_json_dict(heartbeat_path)

    assert payload["status"] == "LIVE_CYCLE"
    assert calls["count"] == 2


def test_shadow_runtime_status_requests_restart_when_starting_state_exceeds_grace(tmp_path: Path) -> None:
    pid_path = tmp_path / "shadow.pid"
    heartbeat_path = tmp_path / "shadow_heartbeat.json"
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    old_iso = (datetime.now().astimezone() - timedelta(minutes=20)).isoformat()
    heartbeat_path.write_text(
        json.dumps(
            build_shadow_heartbeat_payload(
                daemon_pid=os.getpid(),
                daemon_started_at=old_iso,
                status="STARTING",
                status_reason="shadow_loop_bootstrap",
                market_session_active=True,
                last_cycle_at=old_iso,
                last_write_ts=datetime.now().astimezone().isoformat(),
            )
        ),
        encoding="utf-8",
    )

    payload = shadow_runtime_status_from_files(pid_path, heartbeat_path, stale_after_sec=30.0)

    assert payload["daemon_running"] is True
    assert payload["heartbeat_fresh"] is True
    assert payload["should_restart"] is True
    assert payload["restart_reason"] == "shadow_startup_age_gt_720s"


def test_shadow_pid_alive_treats_zombie_status_as_dead(monkeypatch) -> None:
    monkeypatch.setattr(shadow_runtime.os, "kill", lambda pid, sig: None)

    class _Result:
        stdout = "Z+\n"

    monkeypatch.setattr(shadow_runtime.subprocess, "run", lambda *args, **kwargs: _Result())

    assert shadow_runtime.pid_alive(424242) is False


def test_shadow_runtime_status_requests_restart_when_pid_is_zombie(
    tmp_path: Path, monkeypatch
) -> None:
    pid_path = tmp_path / "shadow.pid"
    heartbeat_path = tmp_path / "shadow_heartbeat.json"
    pid_path.write_text("424242", encoding="utf-8")
    fresh_iso = datetime.now().astimezone().isoformat()
    heartbeat_path.write_text(
        json.dumps(
            build_shadow_heartbeat_payload(
                daemon_pid=424242,
                status="OFFMARKET_IDLE",
                status_reason="market_closed_idle",
                market_session_active=False,
                last_cycle_at=fresh_iso,
                last_write_ts=fresh_iso,
            )
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(shadow_runtime.os, "kill", lambda pid, sig: None)

    class _Result:
        stdout = "Z+\n"

    monkeypatch.setattr(shadow_runtime.subprocess, "run", lambda *args, **kwargs: _Result())

    payload = shadow_runtime_status_from_files(pid_path, heartbeat_path, stale_after_sec=30.0)

    assert payload["daemon_running"] is False
    assert payload["heartbeat_fresh"] is True
    assert payload["should_restart"] is True
    assert payload["restart_reason"] == "shadow_pid_not_running"
