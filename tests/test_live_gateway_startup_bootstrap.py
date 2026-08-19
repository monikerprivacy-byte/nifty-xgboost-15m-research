from __future__ import annotations

import base64
import json
from datetime import datetime

import pytest

import live_gateway as live_gateway_module
from live_gateway import LiveGateway


def _gateway_for_bootstrap(monkeypatch: pytest.MonkeyPatch) -> LiveGateway:
    gateway = LiveGateway()
    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_active_symbols", lambda: [])
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: False)
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "DISABLED")
    return gateway


def test_basic_auth_header_validation_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live_gateway_module, "LIVE_PANEL_AUTH_USER", "alpha")
    monkeypatch.setattr(live_gateway_module, "LIVE_PANEL_AUTH_PASSWORD", "beta")
    monkeypatch.setattr(live_gateway_module, "LIVE_PANEL_AUTH_FORCE", "1")
    token = base64.b64encode(b"alpha:beta").decode("ascii")

    assert live_gateway_module._basic_auth_header_is_valid(f"Basic {token}") is True
    assert live_gateway_module._basic_auth_header_is_valid("Basic bad") is False
    assert live_gateway_module._basic_auth_header_is_valid("") is False


def test_basic_auth_disabled_by_default_even_with_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live_gateway_module, "LIVE_PANEL_AUTH_USER", "alpha")
    monkeypatch.setattr(live_gateway_module, "LIVE_PANEL_AUTH_PASSWORD", "beta")
    monkeypatch.setattr(live_gateway_module, "LIVE_PANEL_AUTH_FORCE", "0")

    assert live_gateway_module._live_panel_auth_enabled() is False
    assert live_gateway_module._basic_auth_header_is_valid("") is True


def test_startup_bootstrap_snapshot_reads_runtime_state(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    state_path = tmp_path / "shadow_startup_bootstrap_state.json"
    payload = {
        "status": "running",
        "phase": "data_inspect",
        "message": "Checking missing data",
        "progress_pct": 61.5,
        "started_at": datetime.now().astimezone().isoformat(),
        "updated_at": datetime.now().astimezone().isoformat(),
        "steps": [
            {"id": "gateway", "label": "Gateway", "status": "done", "detail": "API reachable"},
            {"id": "data", "label": "Missing Data", "status": "running", "detail": "Inspecting gaps"},
        ],
        "auth_enabled": True,
    }
    state_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(live_gateway_module, "STARTUP_BOOTSTRAP_STATE_PATH", state_path)
    monkeypatch.setattr(live_gateway_module, "STARTUP_BOOTSTRAP_STATE_TTL_SEC", 1800.0)
    gateway = _gateway_for_bootstrap(monkeypatch)

    snap = gateway._startup_bootstrap_snapshot()

    assert snap["enabled"] is True
    assert snap["active"] is True
    assert snap["ready"] is False
    assert snap["failed"] is False
    assert snap["phase"] == "data_inspect"
    assert snap["auth_enabled"] is True
    assert len(snap["steps"]) == 2


def test_snapshot_exposes_bootstrap_block(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    state_path = tmp_path / "shadow_startup_bootstrap_state.json"
    state_path.write_text(
        json.dumps(
            {
                "status": "ready",
                "phase": "ready",
                "message": "Bootstrap complete",
                "progress_pct": 100.0,
                "started_at": datetime.now().astimezone().isoformat(),
                "updated_at": datetime.now().astimezone().isoformat(),
                "steps": [],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "STARTUP_BOOTSTRAP_STATE_PATH", state_path)
    monkeypatch.setattr(live_gateway_module, "STARTUP_BOOTSTRAP_STATE_TTL_SEC", 1800.0)
    gateway = _gateway_for_bootstrap(monkeypatch)

    snap = gateway.snapshot(compact=True)

    assert "bootstrap" in snap
    assert snap["bootstrap"]["ready"] is True
