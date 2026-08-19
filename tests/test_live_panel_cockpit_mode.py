from pathlib import Path


def test_live_panel_has_separate_buyer_cockpit_mode() -> None:
    text = Path("web/live_panel.html").read_text(encoding="utf-8")

    assert "board_mode_cockpit_btn" in text
    assert "board_mode_cockpit" in text
    assert "live_board_cockpit_shell" in text
    assert "onclick=\"setLiveBoardModeTab('cockpit')\"" in text
    assert "const validModes = ['trade', 'contract', 'virtual', 'ce', 'pe', 'cockpit', 'analysis'];" in text
    assert "const active = ['trade', 'contract', 'virtual', 'ce', 'pe', 'cockpit', 'analysis'].includes(mode) ? mode : 'trade';" in text
    assert "saved = ['trade', 'contract', 'virtual', 'ce', 'pe', 'cockpit', 'analysis'].includes(raw) ? raw : 'trade';" in text
    assert "function getPreferredBoardModeForRestore() {" in text
    assert "const currentMode = getActiveBoardModeName();" in text
    assert "const boardMode = getPreferredBoardModeForRestore();" in text
    assert "setLiveBoardModeTab(boardMode);" in text
    assert "function renderBuyerDecisionCockpit(stateObj, renderRows) {" in text
    assert "function renderBoardModeStageFallback(stage, err) {" in text
    assert "renderBoardModeStageFallback(stage, err);" in text
    assert "function displaySnapshotModeLabel(rawMode) {" in text
    assert "function displaySnapshotModeTone(rawMode) {" in text
    assert "const snapshotLabel = displaySnapshotModeLabel(snapshotMode);" in text
    assert "const snapshotTone = displaySnapshotModeTone(snapshotMode);" in text
    assert "Off-market cockpit sealed server close snapshot" in text
    assert "Off-market cockpit cached close snapshot" in text
    assert "Recent retained live snapshot" in text
    assert "runPanelRenderStage('buyer_cockpit', () => renderBuyerDecisionCockpit(s, displayRows));" in text
    assert "primeCockpitHistoryCaches(displayRows, s);" in text
    assert "const COCKPIT_PRIMARY_SYMBOL_KEY = 'lg_cockpit_primary_symbol';" in text
    assert "const COCKPIT_INDEX_SYMBOL_KEY = 'lg_cockpit_index_symbol';" in text
    assert "const COCKPIT_STOCK_SYMBOL_KEY = 'lg_cockpit_stock_symbol';" in text
    assert "const COCKPIT_CANVAS_PROTOTYPE_ENABLED = true;" in text
    assert "const COCKPIT_FULLSCREEN_CHART_KEY = 'lg_cockpit_fullscreen_chart';" in text
    assert "localStorage.removeItem(COCKPIT_FULLSCREEN_CHART_KEY);" in text
    assert "const COCKPIT_CHART_TIMEFRAME_KEY = 'lg_cockpit_chart_timeframe';" in text
    assert "const COCKPIT_CHART_LOOKBACK_KEY = 'lg_cockpit_chart_lookback';" in text
    assert "const COCKPIT_CHART_VIEW_KEY = 'lg_cockpit_chart_view';" in text
    assert "const COCKPIT_CHART_VIEW_SLOT_KEYS = Object.freeze({" in text
    assert "const COCKPIT_CHART_VIEW_DEFAULTS = Object.freeze({" in text
    assert "const COCKPIT_CHART_LAYOUT_KEY = 'lg_cockpit_chart_layout';" in text
    assert "const COCKPIT_CHART_LAYERS_KEY = 'lg_cockpit_chart_layers';" in text
    assert '/web/cockpit_chart_manager.js?v=20260408_phase1_retained_host_1' in text
    assert "markPanelHelperAsset('cockpit_chart_manager','error')" in text
    assert "const COCKPIT_CONF_MARKET_MIN = -100;" in text
    assert "const COCKPIT_CONF_MARKET_MAX = 100;" in text
    assert "const COCKPIT_CONF_MARKET_STEP = 10;" in text
    assert "const COCKPIT_FIB_LEVELS = Object.freeze([0.236, 0.382, 0.5, 0.618, 0.786]);" in text
    assert "const cockpitChartHoverHtmlCache = {};" in text
    assert "const cockpitAutoFocusRuntime = {" in text
    assert "const COCKPIT_AUTO_FOCUS_RANK_TOLERANCE = Object.freeze({" in text
    assert "const COCKPIT_AUTO_FOCUS_SCORE_DRIFT = Object.freeze({" in text
    assert "function setCockpitFocusSelection(bucket, rawValue) {" in text
    assert "function resetCockpitFocusSelections() {" in text
    assert "function rememberCockpitAutoFocus(bucket, item) {" in text
    assert "function resolveStableCockpitAutoFocus(bucket, items) {" in text
    assert "function setCockpitChartTimeframe(rawValue) {" in text
    assert "function setCockpitChartLookback(rawValue) {" in text
    assert "function setCockpitChartView(rawValue) {" in text
    assert "function getCockpitChartViewForSlot(rawSlot = '') {" in text
    assert "function setCockpitChartViewForSlot(rawValue, rawSlot = '') {" in text
    assert "function normalizeCockpitChartLayout(rawValue) {" in text
    assert "function getCockpitChartLayout() {" in text
    assert "function setCockpitChartLayout(rawValue) {" in text
    assert "function toggleCockpitChartLayer(layerKey) {" in text
    assert "function registerCockpitChartHoverPayload(rawSlot = '', payload = null) {" in text
    assert "function formatCockpitHoverTs(rawTs) {" in text
    assert "return formatMarketClockTs(rawTs, { seconds: true });" in text
    assert "function buildCockpitHoverBoxHtml(payload, point) {" in text
    assert "function applyCockpitChartHoverState() {" in text
    assert "notifyCockpitChartManagerHoverRuntime" in text
    assert "function setCockpitChartHover(rawSlot = '', rawIndex = -1) {" in text
    assert "function clearCockpitChartHover(force = false) {" in text
    assert "function cancelCockpitChartHoverClear() {" in text
    assert "function queueCockpitChartHoverClear(delayMs = 140) {" in text
    assert "hoverBox.classList.toggle('is-empty', !!isEmpty);" in text
    assert "if (cockpitChartHoverHtmlCache[slot] === html) return;" in text
    assert "if (cockpitChartHoverState.sourceSlot === slot && cockpitChartHoverState.sourceIndex === idx && Number(cockpitChartHoverState.ts) === nextTs) {" in text
    assert "function toggleCockpitChartFullscreen(rawValue = '') {" in text
    assert "function clearCockpitChartFullscreen(shouldRender = true) {" in text
    assert "function requestCockpitBrowserFullscreenFromGesture() {" in text
    assert "function scheduleCockpitBrowserFullscreen(rawValue = '') {" in text
    assert "function syncCockpitBrowserFullscreenState() {" in text
    assert "function ensureCockpitChartFullscreenHost() {" in text
    assert "function setCockpitChartFullscreenHostHtml(html = '') {" in text
    assert "setStablePaneHtml(host, nextHtml, '.cockpit-chart-card.is-fullscreen, .cockpit-chart-study-rail, .table-wrap');" in text
    assert "const COCKPIT_BROWSER_FULLSCREEN_ENABLED = true;" in text
    assert "requestFullscreen" in text
    assert "requestFullscreen({ navigationUI: 'hide' })" in text
    assert "const host = ensureCockpitChartFullscreenHost();" in text
    assert "Promise.resolve(host.requestFullscreen({ navigationUI: 'hide' })).catch(() => {" in text
    assert "function setCockpitChartFullscreen(rawValue = '', shouldRender = true, preferBrowserFullscreen = false) {" in text
    assert "if (cockpitChartFullscreenSlot && preferBrowserFullscreen) {" in text
    assert "requestCockpitBrowserFullscreenFromGesture();" in text
    assert "const enabling = cockpitChartFullscreenSlot !== slot;" in text
    assert "setCockpitChartFullscreen(enabling ? slot : '', true, enabling);" in text
    assert "fullscreenchange" in text
    assert "const cockpitEventHistory = {};" in text
    assert "const cockpitBuyerCostHistory = {};" in text
    assert "function sanitizeCompactDetailPart(part) {" in text
    assert "function resolveConfidenceAnchorTs(row, stateObj = null) {" in text
    assert "function isFreshMetaSelectionConfidence(metaRow, selectedSide, anchorTsRaw = '') {" in text
    assert "function resolveCurrentSelectionConfidence(row, selectedSide, metaRow = null, stateObj = null) {" in text
    assert "const normalizeCockpitTraceSegment = (rawValue) => {" in text
    assert "const compactCockpitTraceText = (...parts) => {" in text
    assert "const shortCockpitTraceText = (rawValue, fallback = '-', maxLen = 84) => {" in text
    assert "const CHART_CACHE_MAX_POINTS_EVENTS = 480;" in text
    assert "const CHART_CACHE_MAX_POINTS_COST = 720;" in text
    assert "const shadowCeContractHistory = {};" in text
    assert "const shadowPeContractHistory = {};" in text
    assert "function buildCockpitEventFeedCandidates(focusItem) {" in text
    assert "function primeCockpitEventHistory(items) {" in text
    assert "function getCockpitConfidenceSyncWindowMs(timeframeCfg = null) {" in text
    assert "function filterCockpitConfidenceSeries(symbol, selectedSide, anchorTsRaw, timeframeCfg = null) {" in text
    assert "function trackCockpitBuyerCost(symbol, side, rowPayload, tsIso) {" in text
    assert "function renderCockpitFocusChartHtml(focusItem, stateObj = null) {" in text
    assert "syncCockpitChartManagerRuntime" in text
    assert "function mergeChartHistoryFromApi(symbol, rows, sideHint = '') {" in text
    assert "function requestChartHistory(symbol, minutes = 480, limit = 2400, bucketSec = 60, side = '') {" in text
    assert "Buyer Decision Cockpit" in text
    assert "Regime Radar + Trap Engine" in text
    assert "Contract-First Chart" in text
    assert "Contract-First Multi Chart" in text
    assert "Buyer Cost Strip" in text
    assert "Contract Selection Ladder" in text
    assert "Action Watchboard" in text
    assert "Model + Tree Decision Trace" in text
    assert "Gamma / Vega / Rho" in text
    assert "Signal / Quote Freshness" in text
    assert "Gate Reason Detail" in text
    assert "Buyer Cost Trail" in text
    assert "Live mark" in text
    assert "TP1 1.5x" in text
    assert "TP2 2.0x" in text
    assert "[100, 0, -100]" in text
    assert "Mkt ${escapeHtml(text)}" in text
    assert "vector-effect=\"non-scaling-stroke\"" in text
    assert "Buyer guide ladder active: live / TP1 / TP2 / Stop." in text
    assert "Fib ladder active on visible swing range." in text
    assert "Confidence ribbon signed: CE positive, PE negative, zero anchored." in text
    assert "const confidenceRulerStrip = showConfidence" in text
    assert "Latest mkt conf" in text
    assert "Buyer Cost 10m" in text
    assert "Compact buyer-cost summary. Open Full Screen for IV / Theta / Spread / Gap lanes." in text
    assert "Bid / Ask Regime" in text
    assert "Theta burn" in text
    assert "Bid/Ask Gap" in text
    assert "params.set('side', sideKey);" in text
    assert "const requestMinutes = Math.max(" in text
    assert "const requestBucketSec = Math.max(60, Math.round(Number(timeframeCfg.bucketMs || (60 * 1000)) / 1000));" in text
    assert "requestChartHistory(sym, requestMinutes, 12000, requestBucketSec, selectedSide);" in text
    assert "const resolveSessionOpenAnchorMs = (referenceMs) => {" in text
    assert "const sessionOpenAnchorMs = resolveSessionOpenAnchorMs(anchorReferenceMs);" in text
    assert "const buildAnchorLineSeries = (arr, seedValue, key = 'p') => {" in text
    assert "const normSelectedPack = normalizeSeries(selectedSeries, selectedAnchorSeries);" in text
    assert "const currentConfidenceSeed = resolveCurrentSelectionConfidence(row, selectedSide, focus.metaRow, state);" in text
    assert "const confidenceAnchorTs = resolveConfidenceAnchorTs(row, state);" in text
    assert "const sideAlignedConfidenceHistory = filterCockpitConfidenceSeries(sym, selectedSide, confidenceAnchorTs, timeframeCfg);" in text
    assert "Confidence trail stale / side-unsynced; old" in text
    assert "? formatMarketClockTs(ts)" in text
    assert ": formatMarketDateTs(ts);" in text
    assert "side-aware chart_history backfill for premium and buyer-cost continuity." in text
    assert "const eventLaneCount = showEvents ? 3 : 0;" in text
    assert "const eventBandH = showEvents ? (isFullscreen ? 68 : 58) : 0;" in text
    assert "const plotTop = top + eventBandH;" in text
    assert 'paint-order="stroke"' in text
    assert "const eventMarkerLayout = (() => {" in text
    assert "laneEnds = new Array(eventLaneCount).fill(left - 20);" in text
    assert "persistedEventCandidates" in text
    assert "formatAgeBrief(tsAgeSec(ev.t))" in text
    assert "Primary Focus" in text
    assert "Index Focus" in text
    assert "Stock Focus" in text
    assert "Reset Auto" in text
    assert "cockpit-chart-toolbar-group" in text
    assert "cockpit-chart-study-layout" in text
    assert "cockpit-chart-study-main" in text
    assert "cockpit-chart-study-rail" in text
    assert "cockpit-chart-frame" in text
    assert "cockpit-chart-summaryband" in text
    assert "cockpit-chart-summarypill-k" in text
    assert "cockpit-chart-summarypill-v" in text
    assert ".cockpit-chart-sr-only {" in text
    assert "cockpit-chart-dock" in text
    assert "cockpit-chart-dock-chip-k" in text
    assert "cockpit-chart-dock-chip-v" in text
    assert "cockpit-chart-dock-chip-note" in text
    assert "cockpit-chart-statusbar" in text
    assert "Buyer Cost" in text
    assert "Targets" in text
    assert "Mkt Conf" in text
    assert "cockpit-chart-hover-box" in text
    assert "cockpit-chart-crosshair" in text
    assert "cockpit-chart-hitzone" in text
    assert "setCockpitChartTimeframe" in text
    assert "setCockpitChartLookback" in text
    assert "setCockpitChartView" in text
    assert "toggleCockpitChartLayer" in text
    assert "setCockpitChartHover" in text
    assert "clearCockpitChartHover" in text
    assert 'onmousemove="setCockpitChartHover' not in text
    assert "hover: true," in text
    assert "hover: { label: 'Hover' }," in text
    assert 'onmouseleave="queueCockpitChartHoverClear()"' in text
    assert ".cockpit-chart-card--primary .cockpit-align-strip {" in text
    assert ".cockpit-chart-card--primary .cockpit-chart-svg-wrap {" in text
    assert ".cockpit-chart-card--primary .cockpit-chart-frame {" in text
    assert "height: clamp(420px, 52dvh, 680px);" in text
    assert ".cockpit-chart-card--compact .cockpit-chart-canvas-wrap {" in text
    assert ".cockpit-chart-card--compact .cockpit-chart-frame {" in text
    assert "height: clamp(320px, 38dvh, 480px);" in text
    assert "aspect-ratio: 1080 / 520;" in text
    assert "aspect-ratio: 980 / 452;" in text
    assert "aspect-ratio: 1720 / 980;" in text
    assert "width: 100dvw;" in text
    assert "height: 100dvh;" in text
    assert "overflow-x: hidden;" in text
    assert "overflow-y: auto;" in text
    assert "scrollbar-gutter: stable both-edges;" in text
    assert "grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));" in text
    assert "grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));" in text
    assert ".cockpit-chart-shell {" in text
    assert "width: 100%;" in text
    assert "box-sizing: border-box;" in text
    assert "align-items: stretch;" in text
    assert "overflow-x: auto;" in text
    assert "scrollbar-width: thin;" in text
    assert "clamp(620px, 78dvh, 1160px)" in text
    assert "@media (min-width: 1480px)" in text
    assert "top: 122px;" in text
    assert "#live_board_section.board-primary {" in text
    assert "#live_board_section .board-mode-pane.active {" in text
    assert ".cockpit-shell .signal-estate-panel {" in text
    assert "min-height: 282px;" in text
    assert "const shortWindowMode = lookbackMs <= (2 * 60 * 60 * 1000);" in text
    assert "const computeAdaptiveChartPad = (span, normalFloor, shortFloor, ratio) => {" in text
    assert "const stableAuto = resolveStableCockpitAutoFocus(bucket, list);" in text
    assert "const rankTolerance = Number(COCKPIT_AUTO_FOCUS_RANK_TOLERANCE[key]);" in text
    assert "const scoreTolerance = Number(COCKPIT_AUTO_FOCUS_SCORE_DRIFT[key]);" in text
    assert "const showHoverHud = chartLayerState.hover !== false;" in text
    assert "const initialHoverHtml = buildCockpitHoverBoxHtml(hoverPayload, initialHoverPoint);" in text
    assert "!showHoverHud ? 'Hover HUD hidden.' : ''" in text
    assert 'class="cockpit-chart-hover-box${initialHoverEmptyClass}"' in text
    assert "Selected LTP" in text
    assert "Raw Premium" in text
    assert "Session Open 100" in text
    assert "Visible Left 100" in text
    assert "const initialCrosshairStyle = Number.isFinite(initialCrosshairX) ? 'display:block' : 'display:none';" in text
    assert 'data-cockpit-symbol="${escapeHtml(sym)}"' in text
    assert 'data-cockpit-side="${escapeHtml(selectedSide)}"' in text
    assert 'data-cockpit-layout="${escapeHtml(chartLayoutKey)}"' in text
    assert 'data-cockpit-view="${escapeHtml(chartViewKey)}"' in text
    assert 'data-cockpit-anchor="${escapeHtml(compareAnchorLabel)}"' in text
    assert 'data-cockpit-timeframe="${escapeHtml(chartTimeframeKey)}"' in text
    assert 'data-cockpit-lookback="${escapeHtml(chartLookbackKey)}"' in text
    assert 'data-cockpit-point-count="${escapeHtml(String(Array.isArray(hoverPoints) ? hoverPoints.length : 0))}"' in text
    assert 'data-cockpit-runtime-mode="svg-shell"' in text
    assert 'tabindex="0"' in text
    assert 'role="group"' in text
    assert "TF" in text
    assert "Window" in text
    assert "View" in text
    assert "Layout" in text
    assert "Layers" in text
    assert "Clean" in text
    assert "Full" in text
    assert "Compare" in text
    assert "Premium" in text
    assert "Structure" in text
    assert "Session" in text
    assert "2D" in text
    assert "Events" in text
    assert "Cost" in text
    assert "Conf" in text
    assert "Under" in text
    assert "Ghost" in text
    assert "Hover" in text
    assert "Full Screen" in text
    assert "Restore" in text
    assert "cockpit-chart-primary-stack" in text
    assert "cockpit-chart-secondary-stack" in text
    assert "body.cockpit-chart-fullscreen-active" in text
    assert "Compact context" in text
    assert "cleanChromeMode ? 'is-clean' : ''" in text
    assert ".cockpit-chart-fullscreen-host" in text
    assert "cockpit_chart_fullscreen_host" in text
    assert "fullscreen overlay me detached hai" in text
    assert "applyCockpitChartFullscreenState();" in text
    assert "data-cockpit-chart-slot=" in text
    assert "Multi-Timeframe Alignment" in text
    assert "Stack Verdict" in text
    assert "Tick Confirm" in text
    assert "1m Timing" in text
    assert "15m Anchor" in text
    assert "1h Context" in text
    assert "Noise Guard" in text
    assert "Tick confirm only. 1m timing entry gate hai. 15m buyer anchor hai." in text
    assert "const stackValue = stackReady ? 'STACK READY' : (stackBlocked ? 'NO TRADE / NO CHASE' : 'WAIT / FILTER');" in text
    assert "const noiseGuardTone = dedupNoiseReasons.length >= 2 ? 'bad' : (dedupNoiseReasons.length === 1 ? 'warn' : 'ok');" in text
    assert "premium spike > spot follow-through" in text
    assert "Retail Trap" in text
    assert "Observer Freshness" in text
    assert "Signal" in text
    assert "Promote" in text
    assert "Block" in text
    assert "Current model stack already has best-head selections." in text
    assert "Tree evidence should stay suppressor/meta-only until buyer-side 1.5x / 2.0x validation passes." in text
    assert "const treeUseChip = 'Meta Only';" in text
    assert "const treeUseNote = shortCockpitTraceText(COCKPIT_MODEL_STACK_LOCK.treeUse, 'Tree meta-only', 88);" in text
    assert "`Tree ${treeUseChip}`" in text
    assert "compactCockpitTraceText(" in text
    assert "selectedSide, 'profile'" in text
    assert "Tick + 1m + 15m + EOD stays the locked stack" in text
    assert "Front expiry stays execution lane. Next expiry stays context only." in text
    assert "Hover any cockpit chart to inspect synchronized timestamp across primary, index, and stock lanes." in text
    assert "queueCockpitPrototypeChartRender();" in text
    assert "flushCockpitPrototypeChartRender();" in text
    assert "applyCockpitChartHoverState();" in text
    assert "const minHeight = slot === 'primary' ? 420 : 320;" in text
    assert "const resolveSecondaryCompareItem = (selection, list, excludeSym) => {" in text
    assert "const indexFocus = resolveSecondaryCompareItem(indexSelection, indexRows, focusSym);" in text
    assert "const stockFocus = resolveSecondaryCompareItem(stockSelection, stockRows, focusSym);" in text
    assert "Fresh Desk replay dock owns 1.3x / 1.5x / 2.0x plus MAE/MFE target-path audit; cockpit chart stays timing, structure, and buyer-cost read." in text


def test_live_panel_has_primary_canvas_cockpit_prototype() -> None:
    text = Path("web/live_panel.html").read_text(encoding="utf-8")

    assert "const COCKPIT_CANVAS_PROTOTYPE_ENABLED = true;" in text
    assert "const cockpitPrototypeChartPayloads = {};" in text
    assert "let cockpitPrototypeChartRenderFrame = 0;" in text
    assert "function registerCockpitPrototypeChartPayload(rawSlot = '', payload = null) {" in text
    assert "function queueCockpitPrototypeChartRender() {" in text
    assert "function flushCockpitPrototypeChartRender() {" in text
    assert "function renderCockpitPrototypeChartHost(host, payload = null) {" in text
    assert "function applyCockpitPrototypeChartRender() {" in text
    assert "syncCockpitChartManagerPrototype({ slot, payload: cockpitPrototypeChartPayloads[slot] || null });" in text
    assert "requestCockpitChartManagerPrototypeRender('queue');" in text
    assert "renderCockpitPrototypeChartsFromManager()" in text
    assert "typeof ResizeObserver === 'function'" in text
    assert "cockpit-chart-render-stack" in text
    assert "cockpit-chart-canvas-wrap" in text
    assert "cockpit-chart-canvas-crosshair" in text
    assert "mode: 'canvas-prototype'" in text
    assert "class=\"cockpit-chart-canvas-wrap js-cockpit-chart-canvas-wrap\"" in text
    assert "class=\"cockpit-chart-canvas js-cockpit-chart-canvas\"" in text
    assert "class=\"cockpit-chart-canvas-crosshair js-cockpit-chart-canvas-crosshair\"" in text
    assert "registerCockpitPrototypeChartPayload(chartKey, prototypeChartPayload);" in text
    assert "queueCockpitPrototypeChartRender();" in text
    assert "Market Confidence Ribbon" in text
    assert "const badgeText = compactTradeDetails([" in text


def test_live_panel_cockpit_uses_panel_aligned_theme_tokens() -> None:
    text = Path("web/live_panel.html").read_text(encoding="utf-8")
    start = text.index(".cockpit-shell")
    end = text.index(".buyer-desk-shell")
    cockpit_css = text[start:end]

    assert "--cockpit-surface:" in text
    assert "--cockpit-ce:" in text
    assert "--cockpit-pe:" in text
    assert "--cockpit-underlying:" in text
    assert "--cockpit-conf:" in text
    assert "background: var(--cockpit-surface);" in cockpit_css
    assert "border: 1px solid var(--cockpit-border);" in cockpit_css
    assert ".cockpit-chart-legend .selected-ce { color: var(--cockpit-ce); }" in cockpit_css
    assert ".cockpit-chart-legend .selected-pe { color: var(--cockpit-pe); }" in cockpit_css
    assert ".cockpit-chart-legend .underlying { color: var(--cockpit-underlying); }" in cockpit_css
    assert "#7bb8ff" not in cockpit_css
    assert "#8fb6d6" not in cockpit_css
    assert "#9db2d0" not in cockpit_css


def test_cockpit_chart_statusbar_dependencies_are_local_to_render_function() -> None:
    text = Path("web/live_panel.html").read_text(encoding="utf-8")
    start = text.index("function renderCockpitFocusChartHtml(focusItem, stateObj = null) {")
    end = text.index("\n\nfunction renderState(", start)
    func = text[start:end]

    assert "const latestConfDisplay =" in func
    assert "const latestConfTone =" in func
    assert "const scoreToneLocal =" in func
    assert "const tradeabilitySummary =" in func
    assert "const tradeabilityTone =" in func
    assert "const sourceTruthSummary =" in func
    assert "const sourceTruthTone =" in func
    assert "const sourceTruthNote =" in func
    assert "const buyerCostTruthSummary =" in func
    assert "const buyerCostTruthNote =" in func
    assert "const buyerCostToneClass =" in func
    assert "clsNum(" not in func
