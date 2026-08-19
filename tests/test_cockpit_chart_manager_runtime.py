from pathlib import Path


def test_cockpit_chart_manager_sidecar_contract() -> None:
    text = Path("web/cockpit_chart_manager.js").read_text(encoding="utf-8")

    assert "class CockpitChartManager" in text
    assert "this.resizeObserver = typeof global.ResizeObserver === 'function'" in text
    assert "this.prototypePayloads = {};" in text
    assert "this.prototypeFrame = 0;" in text
    assert "global.document.addEventListener('visibilitychange'" in text
    assert "global.document.addEventListener('focusin'" in text
    assert "scheduleSync(reason = 'runtime')" in text
    assert "schedulePrototypeRender(reason = 'payload')" in text
    assert "handleVisibilityChange()" in text
    assert "handleCardKeydown(event, slot)" in text
    assert "renderPrototypeNow()" in text
    assert "ensurePrototypeHostBindings(host, slot)" in text
    assert "ArrowLeft" in text
    assert "ArrowRight" in text
    assert "Home" in text
    assert "End" in text
    assert "Escape" in text
    assert "aria-live', 'polite'" in text
    assert "data-cockpit-sr-slot" in text
    assert "Arrow keys move crosshair. Escape clears hover." in text
    assert "data-cockpit-chart-manager" in text
    assert "card.dataset.cockpitRenderOwner = 'manager';" in text
    assert "anchor: cleanText(card && card.dataset.cockpitAnchor)," in text
    assert "Number.isFinite(Number(hover.selectedIndexed)) ? `idx ${fmtNum(hover.selectedIndexed, 1)}` : ''" in text
    assert "card.dataset.cockpitPrototypeState = cleanText(state) || 'svg-fallback';" in text
    assert "global.syncCockpitChartManagerRuntime = function syncCockpitChartManagerRuntime(payload)" in text
    assert "global.notifyCockpitChartManagerHoverRuntime = function notifyCockpitChartManagerHoverRuntime(payload)" in text
    assert "global.syncCockpitChartManagerPrototype = function syncCockpitChartManagerPrototype(payload)" in text
    assert "global.requestCockpitChartManagerPrototypeRender = function requestCockpitChartManagerPrototypeRender(reason)" in text
    assert "global.renderCockpitPrototypeChartsFromManager = function renderCockpitPrototypeChartsFromManager()" in text
    assert "global.markPanelHelperAsset('cockpit_chart_manager', 'loaded');" in text
