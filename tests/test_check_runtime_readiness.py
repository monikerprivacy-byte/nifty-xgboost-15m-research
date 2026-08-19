from __future__ import annotations

from datetime import datetime

import pytest

import check_runtime_readiness
from check_runtime_readiness import evaluate, evaluate_snapshot


def test_offmarket_mode_allows_deferred_live_checks_when_freeze_is_active() -> None:
    result = evaluate_snapshot(
        cfg={
            "provider_priority": ["dhan", "upstox", "db"],
            "issue_auto_backfill_enabled": False,
            "auto_intraday_sync_enabled": False,
            "symbols": ["NIFTY", "BANKNIFTY"],
        },
        health={
            "checked_at": "2026-03-12T18:01:00+05:30",
            "dhan_ws": {"enabled": True, "connected": False, "symbols_subscribed": ["NIFTY", "BANKNIFTY"]},
            "upstox_ws": {"enabled": True, "connected": False, "symbols_subscribed": ["NIFTY", "BANKNIFTY"]},
        },
        state={
            "market_open_now": False,
            "config": {
                "provider_priority": ["dhan", "upstox", "db"],
                "issue_auto_backfill_enabled": False,
                "auto_intraday_sync_enabled": False,
                "symbols": ["NIFTY", "BANKNIFTY"],
            },
            "learning": {
                "off_market_state_frozen": True,
            },
            "panel_meta": {
                "sync": {"heartbeat_relevance": "secondary"},
            },
        },
        requested_mode="auto",
        now_dt=datetime.fromisoformat("2026-03-12T18:05:00+05:30"),
    )
    assert result["resolved_mode"] == "offmarket"
    assert result["errors"] == []
    assert "live_quote_capture_freshness" in result["deferred"]
    assert "health_checked_at_parse_failed" not in result["warnings"]


def test_offmarket_mode_requires_frozen_runtime() -> None:
    result = evaluate_snapshot(
        cfg={
            "provider_priority": ["dhan", "upstox", "db"],
            "issue_auto_backfill_enabled": False,
            "auto_intraday_sync_enabled": False,
        },
        health={
            "checked_at": "2026-03-12T18:01:00+05:30",
            "dhan_ws": {"enabled": True, "connected": False, "symbols_subscribed": []},
            "upstox_ws": {"enabled": True, "connected": False, "symbols_subscribed": []},
        },
        state={
            "market_open_now": False,
            "learning": {"off_market_state_frozen": False},
            "panel_meta": {"sync": {"heartbeat_relevance": "secondary"}},
        },
        requested_mode="offmarket",
        now_dt=datetime.fromisoformat("2026-03-12T18:05:00+05:30"),
    )
    assert "off_market_state_frozen_expected_true" in result["errors"]


def test_offmarket_mode_allows_phase_gated_issue_auto_backfill_profile() -> None:
    result = evaluate_snapshot(
        cfg={
            "provider_priority": ["dhan", "upstox", "db"],
            "issue_auto_backfill_enabled": True,
            "issue_auto_backfill_market_open_only": True,
            "auto_intraday_sync_enabled": False,
            "symbols": ["NIFTY", "BANKNIFTY"],
        },
        health={
            "checked_at": "2026-03-12T18:01:00+05:30",
            "dhan_ws": {"enabled": True, "connected": False, "symbols_subscribed": ["NIFTY", "BANKNIFTY"]},
            "upstox_ws": {"enabled": True, "connected": False, "symbols_subscribed": ["NIFTY", "BANKNIFTY"]},
        },
        state={
            "market_open_now": False,
            "config": {
                "provider_priority": ["dhan", "upstox", "db"],
                "issue_auto_backfill_enabled": True,
                "issue_auto_backfill_market_open_only": True,
                "auto_intraday_sync_enabled": False,
                "symbols": ["NIFTY", "BANKNIFTY"],
            },
            "learning": {"off_market_state_frozen": True},
            "panel_meta": {"sync": {"heartbeat_relevance": "secondary"}},
        },
        requested_mode="offmarket",
        now_dt=datetime.fromisoformat("2026-03-12T18:05:00+05:30"),
    )
    assert "issue_auto_backfill_enabled_without_market_phase_gate" not in result["errors"]
    assert "issue_auto_backfill_phase_gated_profile_enabled" in result["info"]


def test_offmarket_mode_blocks_ungated_issue_auto_backfill_profile() -> None:
    result = evaluate_snapshot(
        cfg={
            "provider_priority": ["dhan", "upstox", "db"],
            "issue_auto_backfill_enabled": True,
            "issue_auto_backfill_market_open_only": False,
            "auto_intraday_sync_enabled": False,
            "symbols": ["NIFTY", "BANKNIFTY"],
        },
        health={
            "checked_at": "2026-03-12T18:01:00+05:30",
            "dhan_ws": {"enabled": True, "connected": False, "symbols_subscribed": ["NIFTY", "BANKNIFTY"]},
            "upstox_ws": {"enabled": True, "connected": False, "symbols_subscribed": ["NIFTY", "BANKNIFTY"]},
        },
        state={
            "market_open_now": False,
            "config": {
                "provider_priority": ["dhan", "upstox", "db"],
                "issue_auto_backfill_enabled": True,
                "issue_auto_backfill_market_open_only": False,
                "auto_intraday_sync_enabled": False,
                "symbols": ["NIFTY", "BANKNIFTY"],
            },
            "learning": {"off_market_state_frozen": True},
            "panel_meta": {"sync": {"heartbeat_relevance": "secondary"}},
        },
        requested_mode="offmarket",
        now_dt=datetime.fromisoformat("2026-03-12T18:05:00+05:30"),
    )
    assert "issue_auto_backfill_enabled_without_market_phase_gate" in result["errors"]


def test_live_mode_flags_missing_capture_and_full_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("check_runtime_readiness.socket.getaddrinfo", lambda *args, **kwargs: [(None, None, None, None, None)])
    result = evaluate_snapshot(
        cfg={
            "provider_priority": ["dhan", "upstox", "db"],
            "issue_auto_backfill_enabled": False,
            "auto_intraday_sync_enabled": False,
            "symbols": ["NIFTY", "BANKNIFTY"],
        },
        health={
            "checked_at": "2026-03-12T10:01:00+05:30",
            "dhan_ws": {
                "enabled": True,
                "connected": True,
                "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
                "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
            },
            "upstox_ws": {
                "enabled": True,
                "connected": True,
                "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
                "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
            },
        },
        state={
            "market_open_now": True,
            "config": {
                "provider_priority": ["dhan", "upstox", "db"],
                "issue_auto_backfill_enabled": False,
                "auto_intraday_sync_enabled": False,
                "symbols": ["NIFTY", "BANKNIFTY"],
            },
            "panel_meta": {
                "market": {
                    "rows_total": 2,
                    "live_underlying_fresh_rows": 0,
                    "live_contract_fresh_rows": 0,
                    "signal_rows": 0,
                    "fallback_contract_rows": 2,
                    "blank_contract_rows": 0,
                },
                "sync": {"quote_capture_live": False},
                "shadow": {"sample_age_sec": 600.0},
            },
        },
        requested_mode="live",
        now_dt=datetime.fromisoformat("2026-03-12T10:05:00+05:30"),
    )
    assert result["resolved_mode"] == "live"
    assert "quote_capture_live_false" in result["errors"]
    assert "live_underlying_fresh_rows_zero" in result["errors"]
    assert "signal_rows_zero" in result["errors"]
    assert "all_contract_rows_fallback:2/2" in result["errors"]


def test_live_mode_passes_when_core_panel_meta_is_healthy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("check_runtime_readiness.socket.getaddrinfo", lambda *args, **kwargs: [(None, None, None, None, None)])
    result = evaluate_snapshot(
        cfg={
            "provider_priority": ["dhan", "upstox", "db"],
            "issue_auto_backfill_enabled": False,
            "auto_intraday_sync_enabled": False,
            "symbols": ["NIFTY", "BANKNIFTY"],
        },
        health={
            "checked_at": "2026-03-12T10:04:00+05:30",
            "dhan_ws": {
                "enabled": True,
                "connected": True,
                "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
                "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
            },
            "upstox_ws": {
                "enabled": True,
                "connected": True,
                "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
                "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
            },
        },
        state={
            "market_open_now": True,
            "config": {
                "provider_priority": ["dhan", "upstox", "db"],
                "issue_auto_backfill_enabled": False,
                "auto_intraday_sync_enabled": False,
                "symbols": ["NIFTY", "BANKNIFTY"],
            },
            "panel_meta": {
                "market": {
                    "rows_total": 2,
                    "live_underlying_fresh_rows": 2,
                    "live_contract_fresh_rows": 2,
                    "signal_rows": 2,
                    "fallback_contract_rows": 0,
                    "blank_contract_rows": 0,
                    "quote_max_age_sec": 6.0,
                    "signal_max_age_sec": 120.0,
                },
                "sync": {"quote_capture_live": True},
                "shadow": {"sample_age_sec": 45.0},
            },
        },
        requested_mode="live",
        now_dt=datetime.fromisoformat("2026-03-12T10:05:00+05:30"),
    )
    assert result["errors"] == []


def test_preopen_mode_allows_market_open_only_startup_backfill_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("check_runtime_readiness.socket.getaddrinfo", lambda *args, **kwargs: [(None, None, None, None, None)])
    cfg = {
        "provider_priority": ["dhan", "upstox", "db"],
        "issue_auto_backfill_enabled": True,
        "issue_auto_backfill_market_open_only": True,
        "auto_intraday_sync_enabled": False,
        "symbols": ["NIFTY", "BANKNIFTY"],
        "market_preopen_hhmm": "09:00",
        "market_open_hhmm": "09:15",
    }
    result = evaluate_snapshot(
        cfg=cfg,
        health={
            "checked_at": "2026-03-12T09:05:00+05:30",
            "dhan_ws": {
                "enabled": True,
                "connected": True,
                "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
                "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
            },
            "upstox_ws": {
                "enabled": True,
                "connected": False,
                "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
                "latest_prices": {},
            },
        },
        state={
            "market_open_now": False,
            "config": cfg,
            "panel_meta": {
                "market": {"rows_total": 0},
                "sync": {"quote_capture_live": False},
                "shadow": {"sample_age_sec": None},
            },
        },
        requested_mode="preopen",
        now_dt=datetime.fromisoformat("2026-03-12T09:06:00+05:30"),
    )

    assert "issue_auto_backfill_enabled_should_be_false" not in result["errors"]
    assert "issue_auto_backfill_preopen_safe_profile_enabled" in result["info"]


def test_live_mode_uses_provider_specific_websocket_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("check_runtime_readiness.socket.getaddrinfo", lambda *args, **kwargs: [(None, None, None, None, None)])
    cfg = {
        "provider_priority": ["dhan", "upstox", "db"],
        "issue_auto_backfill_enabled": False,
        "auto_intraday_sync_enabled": False,
        "symbols": ["NIFTY", "BANKNIFTY", "SENSEX"],
        "dhan": {"websocket_enabled": True, "websocket_symbols": ["NIFTY", "BANKNIFTY"]},
        "upstox": {"websocket_enabled": True, "websocket_symbols": ["NIFTY", "BANKNIFTY"]},
    }
    result = evaluate_snapshot(
        cfg=cfg,
        health={
            "checked_at": "2026-03-12T10:04:00+05:30",
            "dhan_ws": {
                "enabled": True,
                "connected": True,
                "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
                "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
            },
            "upstox_ws": {
                "enabled": True,
                "connected": True,
                "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
                "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
            },
        },
        state={
            "market_open_now": True,
            "config": cfg,
            "panel_meta": {
                "market": {
                    "rows_total": 3,
                    "live_underlying_fresh_rows": 3,
                    "live_contract_fresh_rows": 3,
                    "signal_rows": 3,
                    "fallback_contract_rows": 0,
                    "blank_contract_rows": 0,
                    "quote_max_age_sec": 3.0,
                },
                "sync": {"quote_capture_live": True},
                "shadow": {"sample_age_sec": 30.0},
            },
        },
        requested_mode="live",
        now_dt=datetime.fromisoformat("2026-03-12T10:05:00+05:30"),
    )

    assert result["errors"] == []
    assert not any("missing_symbols" in item for item in result["warnings"])
    assert not any("missing_latest_prices" in item for item in result["warnings"])


def test_live_mode_secondary_upstox_ws_disconnect_is_warning_when_dhan_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("check_runtime_readiness.socket.getaddrinfo", lambda *args, **kwargs: [(None, None, None, None, None)])
    cfg = {
        "provider_priority": ["dhan", "upstox", "db"],
        "issue_auto_backfill_enabled": False,
        "auto_intraday_sync_enabled": False,
        "symbols": ["NIFTY", "BANKNIFTY"],
        "dhan": {"websocket_enabled": True, "websocket_symbols": ["NIFTY", "BANKNIFTY"]},
        "upstox": {"websocket_enabled": True, "websocket_symbols": ["NIFTY", "BANKNIFTY"]},
    }
    result = evaluate_snapshot(
        cfg=cfg,
        health={
            "checked_at": "2026-03-12T10:04:00+05:30",
            "dhan_ws": {
                "enabled": True,
                "connected": True,
                "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
                "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
            },
            "upstox_ws": {
                "enabled": True,
                "connected": False,
                "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
                "latest_prices": {},
            },
        },
        state={
            "market_open_now": True,
            "config": cfg,
            "panel_meta": {
                "market": {
                    "rows_total": 2,
                    "live_underlying_fresh_rows": 2,
                    "live_contract_fresh_rows": 2,
                    "signal_rows": 2,
                    "fallback_contract_rows": 0,
                    "blank_contract_rows": 0,
                    "quote_max_age_sec": 3.0,
                    "signal_max_age_sec": 30.0,
                },
                "sync": {"quote_capture_live": True},
                "shadow": {"sample_age_sec": 30.0},
            },
        },
        requested_mode="live",
        now_dt=datetime.fromisoformat("2026-03-12T10:05:00+05:30"),
    )

    assert result["errors"] == []
    assert "upstox_ws_not_connected" in result["warnings"]
    assert any("upstox_ws_missing_latest_prices" in item for item in result["warnings"])


def test_live_mode_reprobes_and_downgrades_transient_freshness_fail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    cfg = {
        "provider_priority": ["dhan", "upstox", "db"],
        "issue_auto_backfill_enabled": False,
        "auto_intraday_sync_enabled": False,
        "symbols": ["NIFTY", "BANKNIFTY"],
    }
    health = {
        "checked_at": "2026-03-12T10:04:00+05:30",
        "dhan_ws": {
            "enabled": True,
            "connected": True,
            "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
            "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
        },
        "upstox_ws": {
            "enabled": True,
            "connected": True,
            "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
            "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
        },
    }
    bad_state = {
        "market_open_now": True,
        "config": cfg,
        "panel_meta": {
            "market": {
                "rows_total": 2,
                "live_underlying_fresh_rows": 0,
                "live_contract_fresh_rows": 0,
                "signal_rows": 2,
                "fallback_contract_rows": 0,
                "blank_contract_rows": 0,
                "quote_max_age_sec": 47.46,
                "signal_max_age_sec": 100.847,
            },
            "sync": {"quote_capture_live": True},
            "shadow": {"sample_age_sec": 141.061},
        },
    }
    good_state = {
        "market_open_now": True,
        "config": cfg,
        "panel_meta": {
            "market": {
                "rows_total": 2,
                "live_underlying_fresh_rows": 2,
                "live_contract_fresh_rows": 2,
                "signal_rows": 2,
                "fallback_contract_rows": 0,
                "blank_contract_rows": 0,
                "quote_max_age_sec": 1.329,
                "signal_max_age_sec": 101.918,
            },
            "sync": {"quote_capture_live": True},
            "shadow": {"sample_age_sec": 214.653},
        },
    }
    states = iter([bad_state, good_state])
    cfg_path = tmp_path / "cfg.json"
    health_path = tmp_path / "health.json"
    cfg_path.write_text("{}", encoding="utf-8")
    health_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(check_runtime_readiness, "CFG_PATH", cfg_path)
    monkeypatch.setattr(check_runtime_readiness, "HEALTH_PATH", health_path)
    monkeypatch.setattr(check_runtime_readiness, "_load_json", lambda path: cfg if "cfg" in str(path) else health)
    monkeypatch.setattr(check_runtime_readiness, "_fetch_state", lambda api_base: next(states))
    monkeypatch.setattr(check_runtime_readiness, "_probe_latency", lambda api_base, samples: {})
    monkeypatch.setattr(check_runtime_readiness.socket, "getaddrinfo", lambda *args, **kwargs: [(None, None, None, None, None)])
    monkeypatch.setattr(check_runtime_readiness.time, "sleep", lambda _: None)

    result = evaluate(
        api_base="http://127.0.0.1:8900",
        requested_mode="live",
        latency_samples=0,
        live_confirm_samples=2,
        live_confirm_sleep_sec=0.0,
        now_dt=datetime.fromisoformat("2026-03-12T10:05:00+05:30"),
    )

    assert result["status"] == "PASS_WITH_WARNINGS"
    assert "live_underlying_fresh_rows_zero" not in result["errors"]
    assert "live_contract_fresh_rows_zero" not in result["warnings"]
    assert not any(str(item).startswith("quote_max_age_high:") for item in result["warnings"])
    assert any(
        str(item).startswith("live_freshness_recovered_after_reprobe:")
        for item in result["warnings"]
    )
    assert any(
        str(item).startswith("live_freshness_probe_series=")
        for item in result["info"]
    )


def test_evaluate_retries_initial_state_fetch_before_failing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    cfg = {
        "provider_priority": ["dhan", "upstox", "db"],
        "issue_auto_backfill_enabled": False,
        "auto_intraday_sync_enabled": False,
        "symbols": ["NIFTY", "BANKNIFTY"],
    }
    health = {
        "checked_at": "2026-03-12T10:04:00+05:30",
        "dhan_ws": {
            "enabled": True,
            "connected": True,
            "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
            "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
        },
        "upstox_ws": {
            "enabled": True,
            "connected": True,
            "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
            "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
        },
    }
    good_state = {
        "market_open_now": True,
        "config": cfg,
        "panel_meta": {
            "market": {
                "rows_total": 2,
                "live_underlying_fresh_rows": 2,
                "live_contract_fresh_rows": 2,
                "signal_rows": 2,
                "fallback_contract_rows": 0,
                "blank_contract_rows": 0,
                "quote_max_age_sec": 2.0,
                "signal_max_age_sec": 45.0,
            },
            "sync": {"quote_capture_live": True},
            "shadow": {"sample_age_sec": 25.0},
        },
    }
    attempts = {"count": 0}
    cfg_path = tmp_path / "cfg.json"
    health_path = tmp_path / "health.json"
    cfg_path.write_text("{}", encoding="utf-8")
    health_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(check_runtime_readiness, "CFG_PATH", cfg_path)
    monkeypatch.setattr(check_runtime_readiness, "HEALTH_PATH", health_path)
    monkeypatch.setattr(check_runtime_readiness, "_load_json", lambda path: cfg if "cfg" in str(path) else health)
    monkeypatch.setattr(check_runtime_readiness.socket, "getaddrinfo", lambda *args, **kwargs: [(None, None, None, None, None)])
    monkeypatch.setattr(check_runtime_readiness.time, "sleep", lambda _: None)

    def _fake_fetch_state(api_base: str):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TimeoutError("first fetch timed out")
        return good_state

    monkeypatch.setattr(check_runtime_readiness, "_fetch_state", _fake_fetch_state)
    monkeypatch.setattr(check_runtime_readiness, "_probe_latency", lambda api_base, samples: {})

    result = evaluate(
        api_base="http://127.0.0.1:8900",
        requested_mode="live",
        latency_samples=0,
        now_dt=datetime.fromisoformat("2026-03-12T10:05:00+05:30"),
    )

    assert result["status"] == "PASS_WITH_WARNINGS"
    assert "api_state_unreachable" not in result["errors"]
    assert "api_state_recovered_after_retry:2" in result["warnings"]


def test_evaluate_keeps_state_when_latency_probe_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    cfg = {
        "provider_priority": ["dhan", "upstox", "db"],
        "issue_auto_backfill_enabled": False,
        "auto_intraday_sync_enabled": False,
        "symbols": ["NIFTY", "BANKNIFTY"],
    }
    health = {
        "checked_at": "2026-03-12T10:04:00+05:30",
        "dhan_ws": {
            "enabled": True,
            "connected": True,
            "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
            "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
        },
        "upstox_ws": {
            "enabled": True,
            "connected": True,
            "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
            "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
        },
    }
    good_state = {
        "market_open_now": True,
        "config": cfg,
        "panel_meta": {
            "market": {
                "rows_total": 2,
                "live_underlying_fresh_rows": 2,
                "live_contract_fresh_rows": 2,
                "signal_rows": 2,
                "fallback_contract_rows": 0,
                "blank_contract_rows": 0,
                "quote_max_age_sec": 2.0,
                "signal_max_age_sec": 45.0,
            },
            "sync": {"quote_capture_live": True},
            "shadow": {"sample_age_sec": 25.0},
        },
    }
    cfg_path = tmp_path / "cfg.json"
    health_path = tmp_path / "health.json"
    cfg_path.write_text("{}", encoding="utf-8")
    health_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(check_runtime_readiness, "CFG_PATH", cfg_path)
    monkeypatch.setattr(check_runtime_readiness, "HEALTH_PATH", health_path)
    monkeypatch.setattr(check_runtime_readiness, "_load_json", lambda path: cfg if "cfg" in str(path) else health)
    monkeypatch.setattr(check_runtime_readiness, "_fetch_state", lambda api_base: good_state)
    monkeypatch.setattr(check_runtime_readiness, "_probe_latency", lambda api_base, samples: (_ for _ in ()).throw(TimeoutError("latency timed out")))
    monkeypatch.setattr(check_runtime_readiness.socket, "getaddrinfo", lambda *args, **kwargs: [(None, None, None, None, None)])

    result = evaluate(
        api_base="http://127.0.0.1:8900",
        requested_mode="live",
        latency_samples=3,
        now_dt=datetime.fromisoformat("2026-03-12T10:05:00+05:30"),
    )

    assert result["status"] == "PASS_WITH_WARNINGS"
    assert "api_state_unreachable" not in result["errors"]
    assert "api_latency_probe_failed" in result["warnings"]


def test_live_mode_keeps_fail_when_freshness_stays_bad(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    cfg = {
        "provider_priority": ["dhan", "upstox", "db"],
        "issue_auto_backfill_enabled": False,
        "auto_intraday_sync_enabled": False,
        "symbols": ["NIFTY", "BANKNIFTY"],
    }
    health = {
        "checked_at": "2026-03-12T10:04:00+05:30",
        "dhan_ws": {
            "enabled": True,
            "connected": True,
            "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
            "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
        },
        "upstox_ws": {
            "enabled": True,
            "connected": True,
            "symbols_subscribed": ["NIFTY", "BANKNIFTY"],
            "latest_prices": {"NIFTY": 1, "BANKNIFTY": 1},
        },
    }
    bad_state = {
        "market_open_now": True,
        "config": cfg,
        "panel_meta": {
            "market": {
                "rows_total": 2,
                "live_underlying_fresh_rows": 0,
                "live_contract_fresh_rows": 0,
                "signal_rows": 2,
                "fallback_contract_rows": 0,
                "blank_contract_rows": 0,
                "quote_max_age_sec": 47.46,
                "signal_max_age_sec": 100.847,
            },
            "sync": {"quote_capture_live": True},
            "shadow": {"sample_age_sec": 141.061},
        },
    }
    states = iter([bad_state, bad_state])
    cfg_path = tmp_path / "cfg.json"
    health_path = tmp_path / "health.json"
    cfg_path.write_text("{}", encoding="utf-8")
    health_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(check_runtime_readiness, "CFG_PATH", cfg_path)
    monkeypatch.setattr(check_runtime_readiness, "HEALTH_PATH", health_path)
    monkeypatch.setattr(check_runtime_readiness, "_load_json", lambda path: cfg if "cfg" in str(path) else health)
    monkeypatch.setattr(check_runtime_readiness, "_fetch_state", lambda api_base: next(states))
    monkeypatch.setattr(check_runtime_readiness, "_probe_latency", lambda api_base, samples: {})
    monkeypatch.setattr(check_runtime_readiness.socket, "getaddrinfo", lambda *args, **kwargs: [(None, None, None, None, None)])
    monkeypatch.setattr(check_runtime_readiness.time, "sleep", lambda _: None)

    result = evaluate(
        api_base="http://127.0.0.1:8900",
        requested_mode="live",
        latency_samples=0,
        live_confirm_samples=2,
        live_confirm_sleep_sec=0.0,
        now_dt=datetime.fromisoformat("2026-03-12T10:05:00+05:30"),
    )

    assert result["status"] == "FAIL"
    assert "live_underlying_fresh_rows_zero" in result["errors"]
    assert "live_contract_fresh_rows_zero" in result["warnings"]
    assert any(str(item).startswith("quote_max_age_high:") for item in result["warnings"])
    assert any(
        str(item).startswith("live_freshness_probe_series=")
        for item in result["info"]
    )
