from __future__ import annotations

import asyncio
from collections import deque
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import live_gateway as live_gateway_module
from live_gateway import LiveGateway


def _gateway_for_off_market() -> LiveGateway:
    gateway = LiveGateway()
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "confidence": 41.84,
            "ce_confidence": 19.28,
            "pe_confidence": 41.84,
            "trade": "AVOID",
            "bias": "PE",
            "underlying": 23866.85,
            "contract_ltp": 356.0,
            "source": "DHAN_WS_LIVE_HOLD",
            "close_snapshot_bootstrapped": True,
        }
    }
    gateway.state["config"]["off_session_eod_predictions_enabled"] = True
    return gateway


def test_prediction_loop_mode_is_disabled_when_market_closed(monkeypatch) -> None:
    gateway = _gateway_for_off_market()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: False)
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    assert gateway._prediction_loop_mode() == "DISABLED"


def test_live_runtime_defaults_stay_on_safe_lane() -> None:
    gateway = LiveGateway()
    gateway.load_config()

    cfg = gateway.state["config"]
    assert isinstance(cfg["issue_auto_backfill_enabled"], bool)
    assert cfg["issue_auto_backfill_market_open_only"] is True
    assert cfg["live_meta_refresh_auto_enabled"] is True
    assert int(cfg["live_intraday_store_every_sec"]) >= 10
    assert cfg["live_intraday_store_live_only"] is True


def test_live_meta_refresh_script_uses_current_repo_root() -> None:
    script = PROJECT_ROOT / "run_live_meta_desk_refresh.sh"
    text = script.read_text(encoding="utf-8")

    assert 'ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"' in text
    assert "/Users/shakti/Desktop/shakti xgboost with 15m" not in text


def test_off_market_step_keeps_snapshot_rows_stable(monkeypatch) -> None:
    gateway = _gateway_for_off_market()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: False)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda now_dt=None: "CLOSED")
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(gateway, "_sync_config_from_shared_token_cache", lambda force=False: False)
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_write_live_health_snapshot", lambda **kwargs: None)

    before = dict(gateway.state["market"]["NIFTY"])
    asyncio.run(gateway.step())
    first = dict(gateway.state["market"]["NIFTY"])
    asyncio.run(gateway.step())
    second = dict(gateway.state["market"]["NIFTY"])

    assert first == before
    assert second == before
    assert gateway.state["learning"]["off_market_state_frozen"] is True
    assert gateway.state["learning"]["prediction_loop_mode"] == "DISABLED"
    assert gateway.state["learning"]["prediction_last_skip_reason"] == "off_market_runtime_frozen"


def test_off_market_step_filters_stale_prediction_timeout_errors(monkeypatch) -> None:
    gateway = _gateway_for_off_market()
    gateway.state["errors"] = deque(
        [
            "step_prediction_symbol:NIFTY:Timeout(10.0s):source_truth_mixed",
            "step_prediction_symbol:BANKNIFTY:Timeout(10.0s):pair_refresh_wait",
            "append_live_snapshot:duckdb_insert_failed rows=5",
        ],
        maxlen=gateway._max_errors,
    )
    gateway._record_prediction_timeout_event("NIFTY", reason="Timeout(10.0s):source_truth_mixed")
    gateway._record_prediction_timeout_event("BANKNIFTY", reason="Timeout(10.0s):pair_refresh_wait")

    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: False)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda now_dt=None: "CLOSED")
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(gateway, "_sync_config_from_shared_token_cache", lambda force=False: False)
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_write_live_health_snapshot", lambda **kwargs: None)

    asyncio.run(gateway.step())

    remaining_errors = list(gateway.state["errors"])
    assert remaining_errors == ["append_live_snapshot:duckdb_insert_failed rows=5"]
    assert gateway.state["learning"]["offmarket_prediction_timeout_errors_filtered_total"] >= 2
    assert list(gateway._prediction_timeout_events) == []
    assert gateway._prediction_timeout_events_primed is False


def test_off_market_forced_live_training_fails_closed_without_snapshot_source(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", tmp_path / "missing.jsonl")
    monkeypatch.setattr(live_gateway_module, "DB_PATH", tmp_path / "missing.duckdb")
    gateway = _gateway_for_off_market()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: False)

    asyncio.run(gateway._run_live_self_training(force=True))

    learning = gateway.state["learning"]
    assert learning["live_last_training_status"] == "NO_SNAPSHOT_SOURCE"
    assert learning["live_last_force_mode"] is True
    assert learning["live_adaptive_summary"]["rows"] == 0
    assert learning["live_adaptive_summary"]["pairs"] == 0


def test_off_market_auto_live_meta_refresh_schedules_when_artifacts_stale(monkeypatch) -> None:
    gateway = _gateway_for_off_market()
    gateway.state["config"]["live_meta_refresh_auto_enabled"] = True
    gateway.state["config"]["live_meta_refresh_delay_sec"] = 0.0
    gateway.state["config"]["live_meta_refresh_retry_cooldown_sec"] = 300.0

    monkeypatch.setattr(gateway, "_market_session_phase", lambda now_dt=None: "CLOSED")
    monkeypatch.setattr(
        gateway,
        "_load_market_close_snapshot",
        lambda force=True: {
            "session_date": "2026-03-30",
            "saved_at": "2026-03-30T15:31:00+05:30",
            "source": "market_close_transition",
        },
    )
    monkeypatch.setattr(
        gateway,
        "_live_meta_refresh_stale_reason",
        lambda **kwargs: "observer_as_of:2026-03-27|continuity_latest:2026-03-27",
    )

    called = {}

    async def _fake_run(*, session_date: str, stale_reason: str) -> None:
        called["session_date"] = session_date
        called["stale_reason"] = stale_reason

    monkeypatch.setattr(gateway, "_run_live_meta_refresh_pack", _fake_run)

    async def _run() -> None:
        gateway._maybe_schedule_live_meta_refresh(now_ts=time.time())
        await asyncio.sleep(0)

    asyncio.run(_run())

    assert called["session_date"] == "2026-03-30"
    assert "observer_as_of" in called["stale_reason"]
    assert gateway.state["learning"]["live_meta_refresh_last_status"] in {"SCHEDULED", "RUNNING"}


def test_off_market_auto_trade_is_blocked_even_when_enabled(monkeypatch) -> None:
    gateway = _gateway_for_off_market()
    gateway.state["config"]["auto_trade_enabled"] = True
    gateway.state["config"]["auto_trade_index_only_enabled"] = True
    gateway.state["config"]["auto_trade_relaxed_index_virtual_enabled"] = True
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: False)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda now_dt=None: "CLOSED")
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(gateway, "_fetch_option_live_multi_meta", lambda signal: (356.0, "DHAN_WS_LIVE"))

    signal = {
        "symbol": "NIFTY",
        "option_type": "PE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23800.0,
        "current_price": 356.0,
        "selection_confidence_pct": 44.0,
        "auto_quality_pass": True,
        "atm_corr_gate_reasons": [],
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
            "max_stop_pct": True,
        },
        "entry_block_reason": "signal_not_allowed",
        "is_trade_allowed": False,
    }

    gateway._apply_auto_trade("NIFTY", signal)

    assert gateway.state["positions"] == {}
    assert gateway.state["market"]["NIFTY"]["entry_block_reason"] == "market_closed_session_guard"
