from pathlib import Path


def test_run_live_shadow_mode_uses_bootstrap_grace_contract() -> None:
    text = Path("run_live_shadow_mode.sh").read_text(encoding="utf-8")

    assert 'MARKET_API_STARTUP_WAIT_SEC="${MARKET_API_STARTUP_WAIT_SEC:-90}"' in text
    assert 'SHADOW_RUNTIME_HEALTH_WAIT_SEC="${SHADOW_RUNTIME_HEALTH_WAIT_SEC:-45}"' in text
    assert 'if ! wait_for_market_api "${MARKET_API_STARTUP_WAIT_SEC}"; then' in text
    assert 'Market mode still bootstrapping after ${MARKET_API_STARTUP_WAIT_SEC}s; continuing and leaving readiness to follow-up checks.' in text
    assert 'if ! wait_for_shadow_runtime_healthy "${SHADOW_RUNTIME_HEALTH_WAIT_SEC}"; then' in text
    assert 'Shadow runner still bootstrapping after ${SHADOW_RUNTIME_HEALTH_WAIT_SEC}s; continuing under supervisor.' in text
    assert 'Shadow bootstrap grace: pending heartbeat/sample readiness (wait_sec=${SHADOW_RUNTIME_HEALTH_WAIT_SEC})' in text
    assert 'Market mode did not expose a stable API on http://${HOST}:${PORT} within 12s' not in text
    assert 'Shadow runner did not publish a healthy heartbeat within 12s' not in text


def test_run_shadow_only_mode_uses_bootstrap_grace_contract() -> None:
    text = Path("run_shadow_only_mode.sh").read_text(encoding="utf-8")

    assert 'SHADOW_RUNTIME_HEALTH_WAIT_SEC="${SHADOW_RUNTIME_HEALTH_WAIT_SEC:-45}"' in text
    assert 'if ! wait_for_shadow_runtime_healthy "${SHADOW_RUNTIME_HEALTH_WAIT_SEC}"; then' in text
    assert 'Shadow-only runner still bootstrapping after ${SHADOW_RUNTIME_HEALTH_WAIT_SEC}s; continuing under supervisor.' in text
    assert 'Shadow bootstrap grace: pending heartbeat/sample readiness (wait_sec=${SHADOW_RUNTIME_HEALTH_WAIT_SEC})' in text
    assert 'Shadow-only runner did not publish a healthy heartbeat within 12s' not in text
