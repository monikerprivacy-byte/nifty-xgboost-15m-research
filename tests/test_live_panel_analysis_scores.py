from pathlib import Path


def test_analysis_panel_renders_multilevel_probability_sections() -> None:
    text = Path("web/live_panel.html").read_text(encoding="utf-8")
    helper_text = Path("web/live_panel_runtime_helpers.js").read_text(encoding="utf-8")
    analysis_helper_text = Path("web/live_panel_analysis_runtime_helpers.js").read_text(encoding="utf-8")
    section_helper_text = Path("web/live_panel_analysis_section_helpers.js").read_text(encoding="utf-8")
    dashboard_helper_text = Path("web/live_panel_dashboard_helpers.js").read_text(encoding="utf-8")

    assert "s && s.analysis_scores" in text
    assert "s && s.bottom_state_observer" in text
    assert "s && s.bottom_state_live_observer" in text
    assert "s && s.option_chain_precursors" in text
    assert "window.__panelHelperAssets = window.__panelHelperAssets || Object.create(null);" in text
    assert "function markPanelHelperAsset(name, status = 'loaded')" in text
    assert '<script src="/web/live_panel_runtime_helpers.js?v=20260402_board_cache_truth_1" onerror="markPanelHelperAsset(\'runtime\',\'error\')"></script>' in text
    assert '<script src="/web/live_panel_analysis_runtime_helpers.js?v=20260330_premarket_watch_2" onerror="markPanelHelperAsset(\'analysis_runtime\',\'error\')"></script>' in text
    assert '<script src="/web/live_panel_analysis_section_helpers.js?v=20260330_premarket_watch_2" onerror="markPanelHelperAsset(\'analysis_section\',\'error\')"></script>' in text
    assert '<script src="/web/live_panel_dashboard_helpers.js?v=20260330_premarket_watch_2" onerror="markPanelHelperAsset(\'dashboard\',\'error\')"></script>' in text
    assert "Index Probability Ladder" in text
    assert "EOD Carry Probability (Static Research Prior)" in text
    assert "carry_eod_meta" in text
    assert "Research As Of" in text
    assert "STATIC PRIOR" in text
    assert "not daily recalculated" in text
    assert "Carry lane hidden because no fresh research-calibrated carry prior is currently available." in text
    assert "Side Aggregate Volume Analysis (Proxy)" in text
    assert "Intraday True Live Volume (Contract-Based)" in text
    assert "paired / ${String(Number(liveTotals.symbols_single_side_live || 0))} single" in text
    assert "Intent-Weighted Tick Flow (Dhan-Backed)" in text
    assert "Session Intent (Since Open)" in text
    assert "Intent Velocity Breadth" in text
    assert "Micro Persistence" in text
    assert "Session CE / PE Weighted Total" in text
    assert "Session Dominant Side" in text
    assert "Session Coverage" in text
    assert "Session State Mix" in text
    assert "Session NIFTY" in text
    assert "Session Window" in text
    assert "Absorption" in text
    assert "MTF Sync" in text
    assert "NIFTY Guard" in text
    assert "Audio Alerts" in text
    assert "State Breadth" in text
    assert "State Aging" in text
    assert "summarizeIntentStateSymbols" in text
    assert "setStablePaneHtml" in text
    assert "captureNestedScrollState" in text
    assert "restoreNestedScrollState" in text
    assert "maybePingDominantSelectedSideFlip" in text
    assert "playDominantSelectedSideFlipTone" in text
    assert "playIntentDecayTone" in text
    assert "playBigTickHitTone" in text
    assert "playBigTickFallbackTone" in text
    assert "flushPendingDominantSelectedSidePing" in text
    assert "flushPendingIntentDecayAlert" in text
    assert "flushPendingBigTickAlert" in text
    assert "maybePingNiftyIntentDecayAlert" in text
    assert "maybePingBigTickAlert" in text
    assert "dominantSelectedSidePending" in text
    assert "bigTickAlertPendingKey" in text
    assert "bigTickAlertAudioPrimed" in text
    assert "audio_alert_arm_btn" in text
    assert "audio_alert_arm_btn_analysis" in text
    assert "audio_alert_status" in text
    assert "audio_alert_analysis_val" in text
    assert "audio_alert_analysis_note" in text
    assert "const PANEL_AUDIO_ALERTS_ENABLED_KEY = 'lg_panel_audio_alerts_enabled';" in text
    assert "panelAudioAlertsEnabled = loadPanelAudioAlertsPreference();" in text
    assert "function loadPanelAudioAlertsPreference()" in text
    assert "function persistPanelAudioAlertsPreference(enabled)" in text
    assert "function primePanelAudioAlertsFromGesture()" in text
    assert "Audio on · unlock pending, tap once after reload." in text
    assert "Flip + NIFTY decay + 20L tick · unlock pending, tap once" in text
    assert "persistPanelAudioAlertsPreference(panelAudioAlertsEnabled);" in text
    assert "if (panelAudioAlertsEnabled && !String(dominantSelectedSideLast || '').trim()) {" in text
    assert "armPanelAudioAlerts()" in text
    assert "currentDominantSelectedSideBaseline" in text
    assert "querySelectorAll('.js-panel-audio-alert-btn')" in text
    assert "/audio/big_tick_hit.mp3" in text
    assert "window.AudioContext || window.webkitAudioContext" in text
    assert "board_mode_virtual_btn" in text
    assert "{ key: 'buyer_ce', label: 'CE Buyer Desk', mode: 'ce', tab: null, ids: ['buyer_board_ce'] }" in text
    assert "{ key: 'buyer_pe', label: 'PE Buyer Desk', mode: 'pe', tab: null, ids: ['buyer_board_pe'] }" in text
    assert "const BOARD_MODE_PANE_IDS = Object.freeze({" in text
    assert "const boardModePaneLastGoodHtml = {};" in text
    assert "function rememberBoardModePaneHtml(mode, html = '') {" in text
    assert "function buildBoardModePaneCachedFallbackHtml(mode, message = '') {" in text
    assert "function restoreBoardModePaneFromCache(mode, message = '') {" in text
    assert "Virtual desk restoring last good snapshot while market rows refresh." in helper_text
    assert "desk restoring last good snapshot while per-side runtime cache refreshes." in text
    assert "function compactMarketSourceTruthTierLabel(tier)" in helper_text
    assert "function compactMarketSourceTruthTierTone(tier)" in helper_text
    assert "PAIR FULL" in helper_text
    assert "LTP ONLY" in helper_text
    assert "Virtual Trade Desk" in text
    assert "Gateway / Manual Positions" in text
    assert "Gateway open ${gatewayOpenCount} | Manual open ${manualOpenCount} | Shadow open ${shPaperPositions.length}" in text
    assert "No gateway or manual virtual positions open." in text
    assert "function sanitizeBuyerAggMetric(value, refValue = null)" in text
    assert "function readMarketSideSelectionMeta(row, side)" in text
    assert "function renderMarketSideSelectionCell(row, side)" in text
    assert "function isMarketPredictionPending(row)" in text
    assert "function renderMarketFinalConfidenceCell(row, deltaText = '')" in text
    assert "return !!(pairUntrusted || oneSided || quoteFresh === false);" in text
    assert "const softPairAgedIssue = !!(" in text
    assert "const hardSideIssue = !!(sideBalanceIssue && !softPairAgedIssue);" in text
    assert "side hard ${hardSideIssueRows} soft-pair ${softPairIssueRows}" in text
    assert "Prediction pending; side confidence is not finalized yet." in text
    assert "Prediction pending; final composite is not finalized yet." in text
    assert "push('PENDING');" in text
    assert "0.00 would be misleading here." in text
    assert "side confidence is currently 0.00 on a clean live row." in text
    assert "function buyerTiltPairHtml(pcrVol, pcrOi)" in text
    assert "#positions th.col-qty," in text
    assert "#positions td.col-details {" in text
    assert "Mode Manual" in text
    assert "class=\"col-qty\"" in text
    assert "const ceDeskText = await inspectMode('ce', ['buyer_board_ce']);" in text
    assert "const peDeskText = await inspectMode('pe', ['buyer_board_pe']);" in text
    assert "`ce:${marker(ceDeskText" in text
    assert "`pe:${marker(peDeskText" in text
    assert "virtual_trade_desk" in text
    assert "runManualVirtualTradeAction" in helper_text
    assert "open_manual_virtual_trade" in helper_text
    assert "close_manual_virtual_trade" in helper_text
    assert "Manual virtual CE/PE entries per symbol. Entry, MTM, and close use exact-contract live quote discipline plus India option charges; DB or signal fallback is blocked. Auto-trend already uses a buyer ladder, and manual virtual now follows the same 1.5x-first / 2.0x-stretch exit concept with lot-aware handling." in helper_text
    assert "Off-market snapshot mode. Manual virtual entry is blocked until market open; use this desk for contract, signal-age, EMA-plan, charge review, and buyer-ladder exit preview only." in helper_text
    assert "EMA review plan (underlying)" in helper_text
    assert "Buy CE Virtual" in helper_text
    assert "Buy PE Virtual" in helper_text
    assert "function humanizeVirtualTradeReason(reason)" in helper_text
    assert "market closed · snapshot only" in helper_text
    assert "market_preopen_review_only" in helper_text
    assert "manual_virtual_exit_quote_unreliable" in helper_text
    assert "Snapshot mode: manual virtual entry is blocked until market open." in helper_text
    assert "Pre-open review mode: manual virtual entry stays blocked until the normal options session starts." in helper_text
    assert "Manual virtual entry blocked while market is closed." in helper_text
    assert "panel_virtual_trade_requested_lots_v1" in helper_text
    assert "body.lots = getVirtualTradeRequestedLots();" in helper_text
    assert "Requested lots" in helper_text
    assert "ENTRY LOCKED" in helper_text
    assert "CE Review Only" in helper_text
    assert "PE Review Only" in helper_text
    assert "data-manual-virtual-action=\"open_manual_virtual_trade\"" in helper_text
    assert "data-manual-virtual-action=\"close_manual_virtual_trade\"" in helper_text
    assert "data-manual-virtual-block-reason" in helper_text
    assert "Action locked on current review state." in helper_text
    assert "blocked: ${localBlockReason}" in helper_text
    assert "opens clamp to capital/risk; exchange freeze uses slicing when needed." in helper_text
    assert "Cap ${Number.isFinite(openMaxLotsCapital) ? fmtOrDash(openMaxLotsCapital, 0) : '-'}" in helper_text
    assert "Reliability ${openReliabilityGrade}" in helper_text
    assert "Reliability ${flatReliabilityGrade}" in helper_text
    assert "Requested ${openRequestedLots} -> Opened ${openLots}" in helper_text
    assert "Quote ${openQuoteReliability}" in helper_text
    assert "Entry ${openEntrySliceCount > 1 ? `${openEntrySliceCount} slices / ${openEntryOrderCount} orders` : 'single order'}" in helper_text
    assert "Entry chg ${fmtOrDash(openEntryCharges)}" in helper_text
    assert "Exit est ${fmtOrDash(openExitCharges)}" in helper_text
    assert "Manual buyer exit preview: TP1 +50%; multi-lot books 50% there, single lot stays runner; TP2 +100% with exact-live trail." in helper_text
    assert "Base model tgt ${openBaseModelTargetPct.toFixed(1)}% overridden to buyer ladder" in helper_text
    assert "Charges model: brokerage + exchange + SEBI + GST + stamp/STT." in helper_text
    assert "EXEC SAFE" in helper_text
    assert "EXEC BLOCK" in helper_text
    assert "Execution Safe" in text
    assert "Latency Pulse" in text
    assert "function metricCard(key, value, note, extraClass = '')" in helper_text
    assert "function normalizeReason(txt)" in helper_text
    assert "const INDEX_VERDICT_SYMBOLS = ['NIFTY', 'BANKNIFTY', 'SENSEX'];" in text
    assert "const isIndexVerdictSymbol = (value) => INDEX_VERDICT_SYMBOLS.includes(String(value || '').trim().toUpperCase());" in text
    assert text.index("const INDEX_VERDICT_SYMBOLS = ['NIFTY', 'BANKNIFTY', 'SENSEX'];") < text.index("function renderAutoHealth(s, marketRows, shadowBySymbolOverride = null) {")
    assert text.index("const isIndexVerdictSymbol = (value) => INDEX_VERDICT_SYMBOLS.includes(String(value || '').trim().toUpperCase());") < text.index("function renderAutoHealth(s, marketRows, shadowBySymbolOverride = null) {")
    assert "indexVerdictSymbols" not in text
    assert "function getPanelReadinessMeta(stateObj) {" in analysis_helper_text
    assert "function getPanelBoardReviewMode(stateObj)" in analysis_helper_text
    assert "PRE-MARKET WATCH" in analysis_helper_text
    assert "FROZEN SNAPSHOT" in analysis_helper_text
    assert "PREP MODE" in analysis_helper_text
    assert "updateWorkspaceModeSessionNote" in text
    assert "execution_transport_stale" in helper_text
    assert "execution_no_fresh_live_contract_rows" in helper_text
    assert "manual_virtual_missing_lot_size" in helper_text
    assert "manual_virtual_missing_quantity_freeze" in helper_text
    assert "manual_virtual_contract_truth_incomplete" in helper_text
    assert "title=\"${escapeHtml(openCeReason || 'Open CE virtual position.')}\"" in helper_text
    assert "title=\"${escapeHtml(openPeReason || 'Open PE virtual position.')}\"" in helper_text
    assert "title=\"${escapeHtml(closeReason)}\"" in helper_text
    assert "onclick='runManualVirtualTradeAction(\"open_manual_virtual_trade\", ${JSON.stringify(sym)}, \"CE\")'" in helper_text
    assert "onclick='runManualVirtualTradeAction(\"open_manual_virtual_trade\", ${JSON.stringify(sym)}, \"PE\")'" in helper_text
    assert "onclick='runManualVirtualTradeAction(\"close_manual_virtual_trade\", ${JSON.stringify(sym)})'" in helper_text
    assert "const badgeText = meta.hasContract" in helper_text
    assert "? (entryUsable ? 'LIVE' : 'STALE')" in helper_text
    assert ": 'SNAPSHOT')" in helper_text
    assert "Follow ${followStateNames}" in text
    assert "FOLLOW / ARMING / EXHAUST / CONTRA" in text
    assert "TK:WEAK / TK:CONF / TK:STRONG / TK:OPPOSE" in text
    assert "selected_contract_intent_session_cumulative_v1" not in text
    assert "tick_overlay_status" in text
    assert "analysis_tab_livevol_btn" in text
    assert "analysis_tab_intent_btn" in text
    assert "analysis_tab_ticks_btn" in text
    assert "flushVisiblePanelRender('codex_diag');" in text
    assert "const settlePanelDiagRender = async () => {" in text
    assert "runPanelRenderStage('auto_health', () => renderAutoHealth(s, displayRows, displayShadowBySymbol));" in text
    assert "if (autoSyncVisible) {\n    runPanelRenderStage('auto_health', () => renderAutoHealth(s, displayRows, displayShadowBySymbol));\n  }" not in text
    assert "setBoardAnalysisTab('livevol')" in text
    assert "setBoardAnalysisTab('intent')" in text
    assert "setBoardAnalysisTab('ticks')" in text
    assert "live_board_large_ticks" in text
    assert "Large Buyer Ticks" in text
    assert "Aggressive Sell Ticks" in text
    assert "Tracked Index Tick Lens" in text
    assert "TRACKED_BUYER_FLOW_INDEX_SYMBOLS = ['NIFTY', 'BANKNIFTY', 'SENSEX'];" in analysis_helper_text
    assert "<option value=\"SENSEX\">SENSEX</option>" in text
    assert "function getPanelMeta(stateObj) {" in analysis_helper_text
    assert "function getPanelSessionTruth(stateObj) {" in analysis_helper_text
    assert "function providerLabelFromSource(raw) {" in analysis_helper_text
    assert "function sourceLaneState(row, fieldName, options = {}) {" in analysis_helper_text
    assert "function humanCoverageMode(mode) {" in analysis_helper_text
    assert "function humanSourceTruthTag(tag) {" in analysis_helper_text
    assert "function analysisIndexCapabilityRows(stateObj) {" in analysis_helper_text
    assert "function summarizeTrackedIndexCapability(stateObj) {" in analysis_helper_text
    assert "function trackedBuyerFlowSymbolRows(flowSymbols, stateObj) {" in analysis_helper_text
    assert "function trackedLargeTickIndexRows(largeTickEvents, aggressiveSellEvents, stateObj) {" in analysis_helper_text
    assert "function renderBuyerFlowDailySection(options = {}) {" in section_helper_text
    assert "function renderTrackedIndexTickSection(options = {}) {" in section_helper_text
    assert "function renderBuyerPcrSection(options = {}) {" in section_helper_text
    assert "function renderBuyerSurgeSection(options = {}) {" in section_helper_text
    assert "function renderGateWaterfallSection(options = {}) {" in section_helper_text
    assert "</div>`}`}" not in section_helper_text
    assert "function bindPanelHelper(name, fallback, requiredAssets = [])" in text
    assert "const boundRenderBuyerFlowDailySection = bindPanelHelper('renderBuyerFlowDailySection'" in text
    assert "const boundRenderTrackedIndexTickSection = bindPanelHelper('renderTrackedIndexTickSection'" in text
    assert "const boundRenderBuyerPcrSection = bindPanelHelper('renderBuyerPcrSection'" in text
    assert "const boundRenderBuyerSurgeSection = bindPanelHelper('renderBuyerSurgeSection'" in text
    assert "const boundRenderGateWaterfallSection = bindPanelHelper('renderGateWaterfallSection'" in text
    assert "const boundRenderTopSectionSummaries = bindPanelHelper('renderTopSectionSummaries'" in text
    assert "const boundRenderTradingCoreContractReality = bindPanelHelper('renderTradingCoreContractReality'" in text
    assert "const boundRenderMasterControlStatuses = bindPanelHelper('renderMasterControlStatuses'" in text
    assert "function getCombinedOpenReadinessMeta(stateObj)" in dashboard_helper_text
    assert "Pre-Market Auto Health Gate" in dashboard_helper_text
    assert "buildCompactChip('Panel', selfTestMeta.label || 'PENDING'" in dashboard_helper_text
    assert "Tracked indexes NIFTY, BANKNIFTY, and SENSEX stay visible here even when no large-tick event is captured." in text
    assert "Tracked indexes stay pinned in the buyer-flow table." in analysis_helper_text
    assert "capability_note: `${sym} capability pending.`" in analysis_helper_text
    assert "const sensexNote = String(sensexRow && sensexRow.capability_note || '').trim();" in analysis_helper_text
    assert "Index Capability" in text
    assert "SENSEX Honest" in text
    assert "Avg Qty / Hit" in text
    assert "Avg buyer qty per positive tick hit" in text
    assert "Buyer Readiness Lens (Analytics Only)" in text
    assert "Context Verdict" in text
    assert "Flow Strength" in text
    assert "Flow Reliability" in text
    assert "Buyer Tradeability" in text
    assert "Real vs Synthetic" in text
    assert "Active Bucket" in text
    assert "Focus Symbol" in text
    assert "Hard gated by allowed-rate, not raw flow alone" in text
    assert "buyer_flow_analytics_desk_v1" in text
    assert "Hit Density" in text
    assert "Fresh Dhan Depth" in text
    assert "Fallback Share" in text
    assert "fresh_dhan_depth_share" in text
    assert "fallback_share_pct" in text


def test_analysis_chart_lab_has_tradingview_style_study_shell() -> None:
    text = Path("web/live_panel.html").read_text(encoding="utf-8")
    helper_text = Path("web/live_panel_runtime_helpers.js").read_text(encoding="utf-8")
    analysis_helper_text = Path("web/live_panel_analysis_runtime_helpers.js").read_text(encoding="utf-8")
    section_helper_text = Path("web/live_panel_analysis_section_helpers.js").read_text(encoding="utf-8")
    dashboard_helper_text = Path("web/live_panel_dashboard_helpers.js").read_text(encoding="utf-8")
    chart_start = text.index("function renderAnalysisChartLab(rows, evalBySymbolRaw, shadowBySymbolRaw = null, oiPrecursorsRaw = null, oiCalibrationRaw = null) {")
    chart_end = text.index("function renderCockpitFocusChartHtml")
    chart_section = text[chart_start:chart_end]

    assert "const ANALYSIS_CHART_SURFACE_KEY = 'lg_analysis_chart_surface';" in text
    assert "const ANALYSIS_CHART_WINDOW_KEY = 'lg_analysis_chart_window';" in text
    assert "const ANALYSIS_CHART_VIEW_KEY = 'lg_analysis_chart_view';" in text
    assert "const ANALYSIS_CHART_LAYERS_KEY = 'lg_analysis_chart_layers';" in text
    assert "const ANALYSIS_CHART_SURFACE_OPTIONS = Object.freeze({" in text
    assert "const ANALYSIS_SESSION_TIMEZONE = 'Asia/Kolkata';" in text
    assert "function parseMarketTimestampMs(rawValue)" in text
    assert "function formatMarketClockTs(rawValue, { seconds = false } = {})" in text
    assert "function formatMarketDateTs(rawValue)" in text
    assert "function displaySnapshotModeLabel(rawMode) {" in text
    assert "if (mode === 'closed_server') return 'Sealed close snapshot';" in text
    assert "if (mode === 'closed_current') return 'Current close snapshot';" in text
    assert "const snapshotLabel = displaySnapshotModeLabel(snapshotMeta.mode);" in text
    assert "const ANALYSIS_CHART_SYMBOL_OPTIONS = Object.freeze([" in text
    assert "analysis_chart_stage" in text
    assert "analysis_chart_surface" in text
    assert "analysis_chart_window" in text
    assert "analysis_chart_view" in text
    assert "analysis_chart_fullscreen_btn" in text
    assert "analysis_chart_layer_volume_btn" in text
    assert "analysis_chart_layer_obv_btn" in text
    assert "analysis_chart_layer_confidence_btn" in text
    assert "analysis_chart_layer_microstructure_btn" in text
    assert "analysis_chart_layer_patterns_btn" in text
    assert '<option value="renko">Underlying Renko</option>' in text
    assert '<option value="premium_renko">Premium Renko</option>' in text
    assert "function getAnalysisChartWindow()" in text
    assert "function setAnalysisChartWindow(rawValue)" in text
    assert "function getAnalysisChartSurface()" in text
    assert "function setAnalysisChartSurface(rawValue)" in text
    assert "function getAnalysisChartView()" in text
    assert "function setAnalysisChartView(rawValue)" in text
    assert "function getAnalysisChartLayerState()" in text
    assert "function toggleAnalysisChartLayer(layerKey)" in text
    assert "function applyAnalysisChartToolbarState()" in text
    assert "const swingSurfaceActive = surfaceKey === 'nifty_swing';" in text
    assert "function setAnalysisChartFullscreen(nextValue, shouldRender = true)" in text
    assert "function toggleAnalysisChartFullscreen()" in text
    assert "function syncAnalysisChartBrowserFullscreenState()" in text
    assert "chartlab-pulse-strip" in text
    assert "chartlab-pulse-card" in text
    assert "chartlab-truth-strip" in text
    assert "chartlab-truth-card" in text
    assert "chartlab-marker-strip" in text
    assert "chartlab-marker-card" in text
    assert "const fullscreenPulseHtml = isFullscreen" in chart_section
    assert "if (swingSurfaceActive) {" in chart_section
    assert "NIFTY Swing Surface" in chart_section
    assert "chartlab-swing-topline" in text
    assert "chartlab-swing-level-grid" in text
    assert "chartlab-swing-cost-grid" in text
    assert "chartlab-swing-context-grid" in text
    assert "chartlab-swing-replay-grid" in text
    assert "chartlab-swing-ruler" in text
    assert "chartlab-swing-ruler-track" in text
    assert "chartlab-swing-ruler-mark" in text
    assert "chartlab-swing-driver-note" in text
    assert "NIFTY Swing surface symbol ko NIFTY par lock karta hai." in text
    assert "const swingFibLevels = swingFibSpan > 0.5" in chart_section
    assert "swingCard('Fib Ladder', swingFibLevels.length ? '23 / 38 / 50 / 62 / 79'" in chart_section
    assert "swingCard('Fib Ladder', fibLevels.length ? '23 / 38 / 50 / 62 / 79'" not in chart_section
    assert "const truthStripHtml = `" in chart_section
    assert "const replayMarkerStripHtml = `" in chart_section
    assert "const selectedSymbolPinned = selectedRaw !== 'AUTO';" in chart_section
    assert "const buildChartReadinessHtml = (label, note, detail = '') => `" in chart_section
    assert "const chartReadinessStatus = String(chartMeta.readinessStatus || '').trim().toLowerCase();" in chart_section
    assert "const chartReadinessMetaNote = String(chartMeta.readinessNote || '').trim();" in chart_section
    assert "const chartMetaKey = `${symbol}:ALL:${historyLookbackMin}:12000:${chartBucketSec}`;" in chart_section
    assert "const matches = Object.entries(chartApiHistoryMeta || {})" in chart_section
    assert "const recentPriceHistCount = Array.isArray(priceHist)" in chart_section
    assert "const recentPulseHistCount = Array.isArray(priceHist)" in chart_section
    assert "history low; chart stays pinned to selection." in chart_section
    assert "History Status" in chart_section
    assert "History warming" in chart_section
    assert "Sparse for timeframe" in chart_section
    assert "Chart stays pinned to the selected symbol/timeframe" in chart_section
    assert "stays pinned while history/backfill warms." in chart_section
    assert "ready ${chartMetaMinPoints}" in chart_section
    assert "Runtime Cleanliness" in chart_section
    assert "Confidence Provenance" in chart_section
    assert "Buyer Cost Truth" in chart_section
    assert "OI Precursor" in chart_section
    assert "Lottery Lane" in chart_section
    assert "Lottery Side Edge" in chart_section
    assert "Front Expiry" in chart_section
    assert "Next Expiry" in chart_section
    assert "Front Hist" in chart_section
    assert "Next Hist" in chart_section
    assert "Lottery Odds" in chart_section
    assert "const oiStripHtml = `" in chart_section
    assert "railCard('OI + Lottery'" in chart_section
    assert "Archive-derived chain context only. Do not promote this into a standalone trigger." in chart_section
    assert "Historical precursor calibration warming up." in chart_section
    assert "const calibrationObject = (rawValue) => (rawValue && typeof rawValue === 'object') ? rawValue : null;" in chart_section
    assert "const calibrationNumber = (rawValue, key) => {" in chart_section
    assert "const formatOiLeadDetail = (oiRow, prefix, label) => {" in chart_section
    assert "const nearLead = formatOiLeadDetail(oiRow, 'near_atm', 'near');" in chart_section
    assert "const farLead = formatOiLeadDetail(oiRow, 'far_otm', 'far');" in chart_section
    assert "const compareLotterySideEdge = (ceCal, peCal, selectedSide = '') => {" in chart_section
    assert "const lotteryCeOutcomeCalibration = lookupLotteryOutcomeCalibration('CE');" in chart_section
    assert "const lotteryPeOutcomeCalibration = lookupLotteryOutcomeCalibration('PE');" in chart_section
    assert "Truth + Provenance" in chart_section
    assert "Signal" in chart_section
    assert "1st Large Tick" in chart_section
    assert "MAE Zone" in chart_section
    assert "Selected-side replay path" in chart_section
    assert "const replayMarkers = [];" in chart_section
    assert "const replayMarkerSvg = visibleReplayMarkers.map((marker, idx) => {" in chart_section
    assert "const ms = parseMarketTimestampMs(String(rawValue || '').trim());" in chart_section
    assert "return formatMarketClockTs(ms);" in chart_section
    assert "return formatMarketDateTs(ms);" in chart_section
    assert "const tickLabel = isEodTf ? formatMarketDateTs(Number(c.t || 0)) : formatMarketClockTs(Number(c.t || 0));" in chart_section
    assert "pulseCard('Runtime'" in chart_section
    assert "pulseCard('Conf Source'" in chart_section
    assert "pulseCard('Live CE / PE'" in chart_section
    assert "pulseCard('Shadow CE / PE'" in chart_section
    assert "pulseCard('Raw / Selected'" in chart_section
    assert "pulseCard('Tradeability'" in chart_section
    assert "pulseCard('OI Precursor'" in chart_section
    assert "pulseCard('Front Hist'" in chart_section
    assert "pulseCard('Lottery Lane'" in chart_section
    assert "pulseCard('Lottery Side Edge'" in chart_section
    assert "pulseCard('Lottery Odds'" in chart_section
    assert "Microstructure Drawer" in chart_section
    assert "Pattern State" in chart_section
    assert "Side Read" in chart_section
    assert "Chart Mode" in chart_section
    assert "Renko Study" in chart_section
    assert "Raw / Selected" in chart_section
    assert "Tradeability" in chart_section
    assert "selected contract is actually usable" in chart_section
    assert "buildFixedRenkoSeries" in chart_section
    assert "buildRenkoCandlesFromPoints" in chart_section
    assert "mergePremiumRenkoSourcePoints" in chart_section
    assert "Premium Renko" in chart_section
    assert "Underlying Renko" in chart_section
    assert "Renko Source" in chart_section
    assert "Selected-side premium mid overlays replay continuity so Renko stays aligned with the live premium path." in chart_section
    assert "showMicrostructure" in chart_section
    assert "showPatterns" in chart_section
    assert "railRow('Live CE / PE'" in chart_section
    assert "railRow('Shadow CE / PE'" in chart_section
    assert "railCard('Pulse Stack'" in chart_section
    assert "railRow('Replay Owner', legacyReplayOwnerLabel, 'ok', legacyReplayOwnerNote)" in chart_section
    assert "railRow('Front Hist'" in chart_section
    assert "railRow('Next Hist'" in chart_section
    assert "railRow('Lottery Side Edge'" in chart_section
    assert "railRow('Lottery Buyer'" in chart_section
    assert "railRow('Lottery Odds'" in chart_section
    assert "Last Sel Conf" in chart_section
    assert "showing ${alt.sym} chart." not in chart_section
    assert "const sideLiveConfidencePct = (side) => {" in chart_section
    assert "const shadowSideConfidencePct = (side) => {" in chart_section
    assert "const liveCeConfPct = sideLiveConfidencePct('CE');" in chart_section
    assert "const livePeConfPct = sideLiveConfidencePct('PE');" in chart_section
    assert "const shadowCeConfPct = shadowSideConfidencePct('CE');" in chart_section
    assert "const shadowPeConfPct = shadowSideConfidencePct('PE');" in chart_section
    assert "Chart + Replay Studio" in chart_section
    assert "contract-first swing study" in chart_section
    assert "Fresh Desk replay dock owns 1.3x / 1.5x / 2.0x plus MAE/MFE target-path audit." in chart_section
    assert "swingCard('Replay Owner', legacyReplayOwnerLabel, 'ok', legacyReplayOwnerNote, 'soft')" in chart_section
    assert "swingCard('Current Path'" in chart_section
    assert "MIXED_PAIR / ONE_SIDED rows ko clean trigger ki tarah treat mat karo" in chart_section
    assert "Replay Lens" in text
    assert "Flash Tracker" in text
    assert "chartlab-study-layout" in text
    assert "chartlab-replay-grid" in text
    assert "grid-template-columns: minmax(0, 1.85fr) minmax(300px, 0.8fr);" in text
    assert "@media (max-width: 1480px)" in text
    assert "width: max(100%, 1120px);" in text
    assert "overscroll-behavior-x: contain;" in text
    assert "analysis-chart-fullscreen-active" in text
    assert "--chartlab-surface:" in text
    assert "--chartlab-bull:" in text
    assert "--chartlab-conf:" in text
    assert "resolveChartLabThemeColor('--chartlab-bull'" in chart_section
    assert "resolveChartLabThemeColor('--chartlab-conf'" in chart_section
    assert "#64ffd1" not in chart_section
    assert "#58a6ff" not in chart_section
    assert "#f59e0b" not in chart_section
    assert "#22d3ee" not in chart_section
    assert "aggressive_sell_ticks" in text
    assert "Fresh Dhan sell-depth imbalance or legacy signed sell proxy above 20 lakh" in text
    assert "This is a sell-pressure watch layer, not true executed sell tape." in text
    assert "Resolved-expiry side aggregate" in text
    assert "Selected CE/PE contract volume" in text
    assert "Observer Desk Context · Stocks v2" in text
    assert "const observerReferenceDate = String(dataFreshnessMeta.freshness_reference_date || dataFreshnessMeta.today || '-');" in text
    assert "const observerFreshnessLabel = observerReferenceAligned" in text
    assert "metricCard('Context Freshness', observerFreshnessLabel, observerFreshnessNote)" in text
    assert "as-of ${observerAsOfDate} · ref ${observerReferenceDate}" in text
    assert "Meta Score Mode" in text
    assert "<th>Bucket</th><th>Symbol</th><th>Side</th><th>Lane</th><th>Trend</th><th>Next Exp</th><th>Buyer Flow</th><th>Meta Score</th><th>Hist 30 / Post / Next</th><th>Why</th>" in text
    assert "metaScore.selected_side_profile" in text
    assert "metaScore.selected_side_score_pct" in text
    assert "Live Meta Desk · Model + Regime" in text
    assert "Stock rows use side-specific observer scores after gates; index rows stay model+gate only." in text
    assert "Bottom Continuation Observer · Meta v1" in text
    assert "Bottom Continuation Observer · Live Rows" in text
    assert "Live Continuation Candidates" in text
    assert "This lane ranks current rows only." in text
    assert "Read-only observer lane only. Pair truth, spread, buyer cost, and tradeability gates still own live eligibility." in text
    assert "row && row.meta_score_pct" in text
    assert "row && row.meta_score_label" in text
    assert "<th>Tier</th><th>Symbol</th><th>Seg</th><th>Side</th><th>Conf / Exec</th><th>Meta Score</th><th>Why Promoted</th><th>Why Blocked</th><th>Regime Match</th><th>Contract Quality</th><th>Exit Plan</th>" in text
    assert "Dhan depth support + intent-ratio velocity over raw tick delta" in text
    assert "summarizeTrackedIndexCapability(s)" in text
    assert "DAR and Time in State are additive overlays" in text
    assert "const BOARD_ANALYSIS_HIDDEN_RENDER_MIN_MS = 15000;" in text
    assert "const PANEL_HIDDEN_MARKET_POLL_OK_MS = 4000;" in text
    assert "const PANEL_HIDDEN_CLOSED_POLL_OK_MS = 12000;" in text
    assert "function panelShouldThrottleHiddenRendering() {" in text
    assert "function panelShouldDeferTransportFallback() {" in text
    assert "function isPanelApiFailsafeState(stateObj) {" in text
    assert "function chooseRetainedLiveRenderState(stateObj, source = 'stream') {" in text
    assert "function flushBufferedHiddenStateRender(source = 'visible_flush') {" in text
    assert "function renderIncomingPanelState(s, source = 'stream') {" in text
    assert "async function pollState(options = {}) {" in text
    assert "const hiddenFallbackDeferred = panelShouldDeferTransportFallback();" in text
    assert "const retainedState = chooseRetainedLiveRenderState(s, source);" in text
    assert "const nextState = retainedState || s;" in text
    assert "if (!force && hasRecentWSFullStateMessage()) {" in text
    assert "renderIncomingPanelState(s, 'poll');" in text
    assert "renderIncomingPanelState(s, 'ws');" in text
    assert "const forceRetainedLiveMode = !marketClosed && String(statePanelMeta.transport_retained_live_mode || '').trim().toLowerCase() === 'live_cached_recent';" in text
    assert "const hiddenAnalysisDegraded = panelShouldThrottleHiddenRendering();" in text
    assert "const analysisRenderMinMs = hiddenAnalysisDegraded ? BOARD_ANALYSIS_HIDDEN_RENDER_MIN_MS : BOARD_ANALYSIS_RENDER_MIN_MS;" in text
    assert "@import url('https://fonts.googleapis.com" not in text
    assert "text-rendering: optimizeLegibility;" in text
    assert "min-width: max(100%, 760px);" in text
    assert "grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));" in text
    assert "<th>DAR</th>" in text
    assert "<th>Absorb</th>" in text
    assert "<th>1/5/15</th>" in text
    assert "<th>State Age</th>" in text
    assert "<th>15m Regime</th>" in text
    assert "<th>Caution</th>" in text
    assert "<th>CE Sess WΔ</th>" in text
    assert "<th>PE Sess WΔ</th>" in text
    assert "<th>Depth Samp</th>" in text
    assert "<th>Latest State</th>" in text
    assert "<th>Latest Regime</th>" in text
    assert "flushes after EOD" in text
    assert "<th>State</th>" in text
    assert "Intent Vel" in text
    assert "1m Signal Rate" in text
    assert "Score Quality Guardrails" in text
    assert "display_latest_session_by_symbol" in text
    assert "last_valid_session_by_symbol" in text
    assert "function shadowShouldUseRetainedRows(shExec) {" in text
    assert "function shadowSessionBySymbolPayload(shExec, override = null) {" in text
    assert "Current shadow rows are hidden until shadow becomes live again." in text
    assert "Showing last valid shadow rows until a fresh shadow sample arrives." in text
    assert "Signal Intelligence · Option Flow" in text
    assert "Option Flow <span class=\"accent\">Signals</span>" in text
    assert "Signal Watchlist" in text
    assert "Index Verdict Grid" in text
    assert "CE vs PE Selection" in text
    assert "const rows = displayRows.slice();" in text
    assert "runPanelRenderStage('market_board'" in text
    assert "renderAnalysisChartLab(safeRenderRows, {" in text
    assert "mainChartShadowBySymbol, (s && s.option_chain_precursors" in text
    assert "s && s.option_chain_precursor_calibration" in text
    assert "const mainChartShadowBySymbol = {};" in text
    assert "}, mainChartShadowBySymbol, (s && s.option_chain_precursors" in text
    assert "const chartShadowBySymbol = {};" in text
    assert "}, chartShadowBySymbol, (s && s.option_chain_precursors" in text
    assert "runPanelRenderStage('open_positions'" in text
    assert "runPanelRenderStage('closed_trades'" in text
    assert "runPanelRenderStage('master_control_statuses'" in text
    assert "runPanelRenderStage('trading_shadow_boards'" in text
    assert "renderErrorTerminal(errors, panelRenderErrors);" in text
    assert "panelRenderErrors = [];" in text
    assert "ensureVisiblePanelSurface('visibility_failsafe');" in text
    assert "restoreCriticalPanelVisibility(reason = '')" in text
    assert "PRIMARY_PANEL_SECTION_IDS" in text
    assert "const performanceVisible = isSectionVisible('ai_performance_section') || panelSelfTestRunning;" in text
    assert "if (panelSelfTestRunning || panelSelfTestRestoreRenderActive) return false;" in text
    assert "Run Panel Self-Test" in text
    assert "panel_self_test_btn" in text
    assert "panel_self_test_note" in text
    assert "analysis-status-stack" in text
    assert ".analysis-auto-hide-note:empty {" in text
    assert 'role="status" aria-live="polite"' in text
    assert "panelSelfTestRunning = false;" in text
    assert "let panelSelfTestRestoreRenderActive = false;" in text
    assert "panelSelfTestLast = { status: 'idle'" in text
    assert "const PANEL_SELF_TEST_MAX_RUNTIME_MS = 12000;" in text
    assert "const PANEL_SELF_TEST_AUTO_RUN_ENABLED = false;" in text
    assert "const LIVE_STATE_MARKET_FALLBACK_MAX_AGE_MS = 90 * 1000;" in text
    assert "const WS_FALLBACK_TRIGGER_MS = 2500;" in text
    assert "const WS_FALLBACK_STALE_POLL_MS = 2500;" in text
    assert "const WS_STARTUP_GRACE_MS = 3500;" in text
    assert "let wsFullStateLastMessageAt = 0;" in text
    assert "let wsHeartbeatLastMessageAt = 0;" in text
    assert "let autoPanelSelfTestSeenSessionKeys = new Set();" in text
    assert "runPanelSelfTest()" in text
    assert "function maybeRunAutoPanelSelfTest(stateObj)" in text
    assert "if (!PANEL_SELF_TEST_AUTO_RUN_ENABLED) return;" in text
    assert "function marketRowsFromState(stateObj) {" in text
    assert "function isLiveMarketSnapshotWeak(stateObj, statsOverride = null) {" in text
    assert "mode: marketClosed ? (useServer ? 'closed_server' : (useCache ? 'closed_cached' : 'closed_current')) : (useLiveCache ? 'live_cached_recent' : 'live')" in text
    assert "!marketClosed &&" in text
    assert "const serverSealed = marketClosed && serverStats.score > 0;" in text
    assert "const cacheSealed = marketClosed && !serverSealed && cacheStats.score > 0;" in text
    assert ": ((useServer || useCache)" in text
    assert "safeCloneJson(sealedShadowBySymbol, {})" in text
    assert "Market live | recent populated snapshot retained during latency burst" in text
    assert "Recent retained live snapshot" in text
    assert "shadowStatus === 'idle'" in text
    assert "readinessReason = row ? 'shadow idle (market closed)' : 'market closed';" in text
    assert "readinessReason = row ? 'shadow sample missing' : 'no live index row';" in text
    assert "panelSelfTestRestoreRenderActive" in text
    assert "if (autoPanelSelfTestSeenSessionKeys.has(sessionKey)) return;" in text
    assert "autoPanelSelfTestSeenSessionKeys.add(sessionKey);" in text
    assert "Panel self-test auto-running… checking trading + analytics panes." in text
    assert "maybeRunAutoPanelSelfTest(s);" in text
    assert "panelSelfTestCases()" in text
    assert "panelSelfTestHasRenderFailure" in text
    assert "reason: 'render_fallback'" in text
    assert "panelSelfTestElementState" in text
    assert "function waitForPanelSelfTestSettle(timeoutMs = 180) {" in text
    assert "auto self-test cannot remain stuck in RUNNING forever." in text
    assert "await waitForPanelSelfTestSettle();" in text
    assert "ensureVisiblePanelSurface('panel_self_test');" in text
    assert "flushVisiblePanelRender('panel_self_test');" in text
    assert "timeout>${String(PANEL_SELF_TEST_MAX_RUNTIME_MS)}ms" in text
    assert "panelSelfTestRestoreRenderActive = true;" in text
    assert "panelSelfTestRestoreRenderActive = false;" in text
    assert "getActiveAnalysisTabName()" in text
    assert "getActiveBoardModeName()" in text
    assert "buildAnalysisStageFallbackHtml" in text
    assert "renderAnalysisStageFallback('analysis_core'" in text
    assert "setLiveBoardModeTab('analysis');" in text
    assert "if (panelSelfTestHasRenderFailure(lower)) return 'fallback';" in text
    assert "qualityCoverageMeta.fallbackPct" in text
    assert "qualityCoverageMeta.coveragePct" in text
    assert "<form id=\"broker_console_form\" onsubmit=\"return false;\">" in text
    assert "<link rel=\"icon\" href=\"data:,\" />" in text
    assert "const symbols = ['NIFTY', 'BANKNIFTY', 'SENSEX'];" in text
    assert "const candidates = ['NIFTY', 'BANKNIFTY', 'SENSEX'];" in text
    assert "const indexSyms = ['NIFTY', 'BANKNIFTY', 'SENSEX'];" in text
    assert "const sparkCards = ['NIFTY', 'BANKNIFTY', 'SENSEX'].map((sym) => {" in text
    assert "const shadowCards = ['NIFTY', 'BANKNIFTY', 'SENSEX'].map((sym) => {" in text
    assert "['AUTO', 'NIFTY', 'BANKNIFTY', 'SENSEX'].includes(saved)" in text
    assert "${signalEstateIndexCard('SENSEX', sensexEval, sensexStatus, 'ok')}" in text
    assert "function sourceLaneState(row, fieldName, options = {}) {" in analysis_helper_text
    assert "function getPanelEvidenceMeta(stateObj) {" in analysis_helper_text
    assert "function getPanelSessionTruth(stateObj) {" in analysis_helper_text
    assert "function humanCoverageMode(mode) {" in analysis_helper_text
    assert "function humanSourceTruthTag(tag) {" in analysis_helper_text
    assert "function providerLabelFromSource(raw) {" in analysis_helper_text
    assert "function rowSourceAgeSec(row, fieldName) {" in analysis_helper_text
    assert "coverageModeTone(row && row.coverage_mode)" in text
    assert "humanCoverageNote(row && row.coverage_mode)" in text
    assert "Session Phase" in text
    assert "Options Tradable" in text
    assert "Evidence Health" in text
    assert "Capture Honesty" in text
    assert "Source Truth" in text
    assert "Buyer Cost Gate" in text
    assert "Trading-Core Selected Contract Reality" in dashboard_helper_text
    assert "trading_core_contract_reality_shell" in text
    assert "humanContractRealityMarkMode" in analysis_helper_text
    assert "const focusSymbol = String(realityMeta.focus_symbol || '').trim();" in dashboard_helper_text
    assert "exact-vs-fallback mark for the active selected contracts" in dashboard_helper_text
    assert "Blocked vs Allowed" in text
    assert "Model / Contract Truth" in text
    assert "Timing / Freshness" in text
    assert "Artifact Lag" in text
    assert "Snapshot Dupes" in text
    assert "Quote Age Split" in text
    assert "Near Pass isolates rows blocked by exactly one threshold without hard timing, freshness, or pair-truth issues." in text
    assert "buyerLensOverall && buyerLensOverall.median_minutes_to_1p5x" in text
    assert "buyerLensOverall && buyerLensOverall.median_mae_before_1p5x_pct" in text
    assert "Buyer Scope" in text
    assert "Buyer Source" in text
    assert "Buyer Outcome Note" in text
    assert "New Money Flow" in text
    assert "New Money Bias" in text
    assert "OI-backed positive flow is tagged as new money; positive flow without OI support stays churn / cover." in text
    assert "Buyer 1.5x Hit" in text
    assert "Buyer 2.0x Hit" in text
    assert "Buyer 1.5x Time" in text
    assert "Buyer 1.5x MAE" in text
    assert "Buyer Late Flag" in text
    assert "Buyer CE 1.5x" in text
    assert "Buyer PE 1.5x" in text
    assert "Buyer Review (Exact / Proxy)" in text
    assert "Buyer INDEX 1.5x" in text
    assert "Buyer STOCK 1.5x" in text
    assert "Buyer OPEN 1.5x" in text
    assert "Buyer MID 1.5x" in text
    assert "Buyer LATE 1.5x" in text
    assert "Buyer False Green" in text
    assert "Buyer 1.5x Outcome" in text
    assert "Contract-matched intraday snapshots promote exact buyer timing only when entry/exit tape coverage is clean." in text
    assert "<th>Symbol</th><th>Trades</th><th>1.5x</th><th>2.0x</th><th>1.5x Time</th><th>MAE</th><th>Late%</th><th>False Green</th>" in text
    assert "<th>Expiry Bucket</th><th>Trades</th><th>1.5x</th><th>2.0x</th><th>1.5x Time</th><th>MAE</th><th>Late%</th><th>False Green</th>" in text
    assert "False Green rows:" in text
    assert "Abstain Scope" in text
    assert "Protected Quality Blocks" in text
    assert "False-Positive Reduction" in text
    assert "Protected Symbols" in text
    assert "Top Quality Reasons" in text
    assert "raw ${String(Number(evidenceMeta.snapshot_rows || 0))} · unique ${String(Number(evidenceMeta.snapshot_unique_symbol_ts_rows || 0))} · dup ${String(Number(evidenceMeta.snapshot_duplicate_symbol_ts_rows || 0))}" in text
    assert "Coverage labels split pair live, pair cache, selected fallback, and single-side live truth." in text
    assert "Coverage labels split depth-backed, unsupported-depth, and tick-backed raw truth." in text
    assert "source_alignment_tag" in text
    assert "<th>Src Truth</th>" in text
    assert "shadow-index-action-card" in text
    assert "shadow_index_extras_fill" in text
    assert "trade-shadow-layout" in text
    assert "trade-shadow-passport" in text
    assert "trade-shadow-passport-controls" in text
    assert "trade-shadow-passport-control" in text
    assert "shadow_passport_stock_summary" in text
    assert "Shadow Desk Passport" in text
    assert "Desk Snapshot" in text
    assert "stock_pressure_sidecar" in text
    assert "Stock Confidence" in text
    assert "Suppressor" in text
    assert "Weighted stock confidence context pending." in text
    assert "Suppressor pending." in text
    assert "stock_bear_warning_score" in text
    assert "breadth_confirm_state" in text
    assert "suppressor_ce_penalty_pct" in text
    assert "no bullish stock boost" in text
    assert "Rows left · passport right." in text
    assert "Index CE" in text
    assert "Index PE" in text
    assert "Stock CE Conf" in text
    assert "Stock PE Conf" in text
    assert "stock_ce_conf_meter_value" in text
    assert "stock_pe_conf_meter_value" in text
    assert "summarizeStockWeightedConfidence" in text
    assert "summarizeIndexSideConfidence" in text
    assert "TRACKED_STOCK_WEIGHT_PRIORS" in text
    assert "Tracked stock CE confidence pending." in text
    assert "Tracked stock PE confidence pending." in text
    assert "Stock Conf Context" in text
    assert "CE / PE Flow" in text
    assert "function buildSignalEstateFlowMeta(options = {})" in text
    assert "buyer_flow_daily" in text
    assert "true_live_volume" in text
    assert "volume_proxy" in text
    assert "sourceKey === 'volume_proxy' && cardTone !== 'ok'" in text
    assert "session tick buying" not in text
    assert "proxy volume fallback" not in text
    assert "current row volume summary" not in text
    assert "Index rows side confidence pending." in text
    assert "ce_pe_live_volume_shift" not in text
    assert "Gate Cards" in text
    assert "Trust + gate cards visible below index rows." in text
    assert "Trust + gate cards hidden below index rows." in text
    assert "--master-ctl-section-bg:" in text
    assert "--master-ctl-section-bg: linear-gradient(180deg, var(--card), var(--card-2));" in text
    assert "--master-ctl-button-text: var(--text);" in text
    assert "#master_control_section .master-toggle-label," in text
    assert "body.theme-terminal #master_control_section {" in text
    assert "--master-ctl-section-bg: linear-gradient(180deg, var(--term-panel), var(--term-panel-2));" in text
    assert "--master-ctl-button-bg: linear-gradient(180deg, var(--term-panel), var(--term-panel-2));" in text
    assert "body.theme-terminal #master_control_section .master-ctl-status.ok" in text
    assert "body.theme-white:not(.theme-terminal) #master_control_section {" in text
    assert "body.theme-terminal.theme-white #master_control_section {" not in text
    assert "Stock Pressure" not in text
    assert "Stock CE Wt" not in text
    assert "Stock PE Wt" not in text
    assert "grid-template-columns: minmax(0, 1fr) clamp(340px, 23vw, 392px);" in text
    assert ".trade-shadow-passport {\n      min-width: 0;\n      width: 100%;\n      max-width: 392px;" in text
    assert ".trade-shadow-passport-cards {\n      display: grid;\n      grid-template-columns: repeat(2, minmax(0, 1fr));" in text
    assert "body:not(.theme-terminal) .trade-shadow-layout {" in text
    assert "grid-template-columns: minmax(0, 1fr) clamp(324px, 20.8vw, 356px);" in text
    assert "body:not(.theme-terminal) .health-card {" in text
    assert "body:not(.theme-terminal) .unified-model-row {" in text
    assert "body:not(.theme-terminal) .trade-shadow-passport-head {" in text
    assert "background: var(--live-board-panel-soft);" in text
    assert "body:not(.theme-terminal) .trade-shadow-passport-note {" in text
    assert "font-size: 7.25px;" in text
    assert "body.ui-scale-comfort:not(.theme-terminal) .trade-shadow-layout {" in text
    assert "grid-template-columns: minmax(0, 1fr) clamp(334px, 21.2vw, 368px);" in text
    assert "body.ui-scale-large:not(.theme-terminal) .trade-shadow-layout {" in text
    assert "grid-template-columns: minmax(0, 1fr) clamp(346px, 22.2vw, 380px);" in text
    assert "body.theme-terminal .trade-shadow-layout {" in text
    assert "grid-template-columns: minmax(0, 1fr) clamp(344px, 20.6vw, 372px);" in text
    assert "body.theme-terminal .trade-shadow-passport {" in text
    assert "max-width: 372px;" in text
    assert "body.ui-scale-comfort.theme-terminal .trade-shadow-layout {" in text
    assert "grid-template-columns: minmax(0, 1fr) clamp(356px, 21.4vw, 388px);" in text
    assert "body.ui-scale-large.theme-terminal .trade-shadow-layout {" in text
    assert "grid-template-columns: minmax(0, 1fr) clamp(368px, 22.2vw, 402px);" in text
    assert "body:not(.theme-terminal) .trade-shadow-main {" in text
    assert "body:not(.theme-terminal) .trade-shadow-passport {" in text
    assert "body:not(.theme-terminal) .trade-shadow-passport .shadow-index-meter-strip {" in text
    assert "el.textContent = `Panel WS | U ${underlyingLane.label} | C ${contractLane.label}`;" in text
    assert "Fresh live pairs ${liveSourcePairs.size}" in text
    assert "const liveCount = (uLane.countsAsLive ? 1 : 0) + (cLane.countsAsLive ? 1 : 0);" in text
    assert "const staleLiveCount = (!uLane.countsAsLive && uSrc.includes('LIVE') ? 1 : 0)" in text
    assert "`WS live | U ${underlyingLane} | C ${contractLane}`" not in text
    assert "const marketOpenNow = !!(s && s.market_open_now);" in text
    assert "function getMarketSessionBadge(stateObj)" in dashboard_helper_text
    assert "if (phase === 'PREOPEN') return { text: 'PRE MKT', tone: 'warn', title: 'Header pre-open session status' };" in dashboard_helper_text
    assert "buildCompactChip('Options', sessionTruth.optionsLabel, sessionTruth.optionsTone || 'warn')" in dashboard_helper_text
    assert "buildCompactChip('Capture', sessionTruth.collectorLabel, sessionTruth.collectorTone || 'warn')" in dashboard_helper_text
    assert "const staleStatus = currentStatus.startsWith('cached snapshot')" in text
    assert "if (wsUp && staleStatus) setStatus('live-ws');" in text
    assert "function isWSConnected() {" in text
    assert "function hasRecentWSMessage(maxAgeMs = WS_MESSAGE_FRESH_MS) {" in text
    assert "function hasRecentWSFullStateMessage(maxAgeMs = WS_MESSAGE_FRESH_MS) {" in text
    assert "const WS_MESSAGE_FRESH_MS = 3000;" in text
    assert "const WS_STARTUP_GRACE_MS = 3500;" in text
    assert "if (!isWSConnected()) connectWS();" in text
    assert "pollState({ force: true }).catch(() => {});" in text
    assert "if (panelShouldDeferTransportFallback()) {" in text
    assert "if (panelShouldDeferTransportFallback()) return;" in text
    assert "startPollingFallback(WS_STARTUP_GRACE_MS);" in text
    assert "if (!force && hasRecentWSFullStateMessage()) {" in text
    assert "if (hasRecentWSFullStateMessage()) {" in text
    assert "if (!hiddenFallbackDeferred && !isWSLive() && (isWSConnected() || wsDisconnectedAt > 0)) {" in text
    assert "if (s && s.kind === 'ws_heartbeat') {" in text
    assert "wsHeartbeatLastMessageAt = now;" in text
    assert "wsFullStateLastMessageAt = now;" in text
    assert "wsFullStateLastMessageAt = 0;" in text
    assert "wsHeartbeatLastMessageAt = 0;" in text
    assert "setStatus(wsConnected ? `live(ws stale ${age}s)` : `live(stale ${age}s)`);" in text
    assert "const uLane = sourceLaneState(r, 'underlying_source', { marketOpenNow });" in text
    assert "const cLane = sourceLaneState(r, 'contract_source', { marketOpenNow });" in text
    assert "const wsFullUp = hasRecentWSFullStateMessage();" in text
    assert "el.textContent = `${wsFullUp ? (marketOpenNow ? 'Panel WS stale' : 'Panel WS snapshot') : 'Panel WS + HTTP assist'} | U ${underlyingLane.label} | C ${contractLane.label}`;" in text


def test_analysis_panel_exposes_cpu_mode_controls_and_badges() -> None:
    text = Path("web/live_panel.html").read_text(encoding="utf-8")
    helper_text = Path("web/live_panel_runtime_helpers.js").read_text(encoding="utf-8")
    analysis_helper_text = Path("web/live_panel_analysis_runtime_helpers.js").read_text(encoding="utf-8")
    dashboard_helper_text = Path("web/live_panel_dashboard_helpers.js").read_text(encoding="utf-8")

    assert "hero_cpu_mode_pill" in text
    assert "<select id=\"performance_mode\">" in text
    assert "<option value=\"low_cpu\">Low CPU</option>" in text
    assert "<option value=\"emergency_cool\">Emergency Cool</option>" in text
    assert "function humanPerformanceMode(mode) {" in analysis_helper_text
    assert "function getPerformanceModeMeta(stateObj) {" in analysis_helper_text
    assert "CPU Mode" in text
    assert "buildCompactChip('CPU', cpuLabel, performanceModeMeta.tone || 'ok')" in dashboard_helper_text
    assert "heroCpuPill.textContent = cpuLabel || 'CPU Normal';" in dashboard_helper_text
    assert "Runtime cadence profile." in dashboard_helper_text
    assert "btn.textContent = hidden ? 'Show' : 'Hide';" in text
    assert "const gatesCellHtml = hideShadowIndexExtras" in text
    assert "const shadowDeskTableMeta = hideShadowIndexExtras" in text
    assert "gate details hidden" in text
    assert "const shadowDeskGateHeadHtml = hideShadowIndexExtras ? '' : '<th>Readiness / Gates</th>';" in text
    assert "hideShadowIndexExtras ? { tag: 'HIDDEN', cls: 'watch' }" not in text
    assert "hideShadowIndexExtras\n    ? { ready: 0, watch: 0, blocked: 0 }" not in text
    assert "Index Passport" not in text
    assert "Lead Symbol" not in text
    assert "Index Gates Visible" not in text
    assert "document.documentElement.style.setProperty('--panel-scale', '1');" in text
    assert "--trade-shadow-table-min-width:" in text
    assert "width: max-content;" in text
    assert "body.ui-scale-large.theme-terminal .field-inline" in text
    assert "@media (min-width: 1680px) and (min-height: 1050px)" in text
    assert "body.theme-terminal .hero-main {" in text
    assert "body.theme-terminal #live_board_shadow_shell {" in text
    assert "body.theme-terminal .trade-shadow-main {" in text
    assert "padding: 5px;" in text
    assert "body.theme-terminal .trade-shadow-row-table {" in text
    assert "min-width: max(100%, var(--trade-shadow-table-min-width)) !important;" in text
    assert "--trade-side-ce-color:" in text
    assert "--trade-side-pe-color:" in text
    assert ".trade-shadow-row-table .trade-shadow-side {" in text
    assert ".trade-shadow-row-table .trade-shadow-side.bias-ce {" in text
    assert ".trade-shadow-row-table .trade-shadow-side.bias-pe {" in text
    assert "body.theme-terminal .trade-shadow-passport-cards {" in text
    assert "grid-template-columns: repeat(3, minmax(0, 1fr));" in text
    assert "body.theme-terminal #market {" in text
    assert "min-width: max(100%, var(--live-board-table-min-width)) !important;" in text
    assert "function compactMarketSourceLabel(source)" in helper_text
    assert "function compactMarketReasonLabel(reason)" in helper_text
    assert "function compactMarketSelectToken(token)" in helper_text
    assert "function renderMarketChipStack(tokens, title = '', extraClass = '')" in helper_text
    assert "#market .market-chip-stack {" in text
    assert "#market .market-chip {" in text
    assert "market-chip-stack-source" in text
    assert "market-chip-stack-select" in text
    assert "market-chip-stack-block" in text
    assert "--market-ce-color:" in text
    assert "--market-pe-color:" in text
    assert "#market .market-side-badge {" in text
    assert "#market .market-side-badge.bias-ce {" in text
    assert "#market .market-side-badge.bias-pe {" in text
    assert "const biasBadge = `<span class=\"market-side-badge ${biasCls}\">${escapeHtml(biasText)}</span>`;" in text
    assert '<td class="bias-cell">${biasBadge}</td>' in text
    assert "width: 100% !important;" in text
    assert "min-width: 1560px;" in text
    assert '<div id="bootstrap_overlay" class="bootstrap-overlay is-hidden">' in text
    assert "function renderBootstrapOverlay(bootstrap, stateObj = null) {" in text
    assert "const hasRenderableRows = marketRows.length > 0;" in text
    assert "const shouldShow = !hasRenderableRows && (active || failed);" in text
    assert "renderBootstrapOverlay(s.bootstrap || {}, s);" in text
    assert "`1m`" not in text
    assert "`15m`" not in text
    assert "`1.5x`" not in text


def test_panel_runtime_helper_asset_is_served_from_gateway() -> None:
    gateway_text = Path("live_gateway.py").read_text(encoding="utf-8")
    helper_text = Path("web/live_panel_runtime_helpers.js").read_text(encoding="utf-8")
    analysis_helper_text = Path("web/live_panel_analysis_runtime_helpers.js").read_text(encoding="utf-8")
    section_helper_text = Path("web/live_panel_analysis_section_helpers.js").read_text(encoding="utf-8")
    dashboard_helper_text = Path("web/live_panel_dashboard_helpers.js").read_text(encoding="utf-8")

    assert '@app.get("/web/live_panel_runtime_helpers.js", response_class=FileResponse)' in gateway_text
    assert 'ROOT / "web" / "live_panel_runtime_helpers.js"' in gateway_text
    assert '@app.get("/web/live_panel_analysis_runtime_helpers.js", response_class=FileResponse)' in gateway_text
    assert 'ROOT / "web" / "live_panel_analysis_runtime_helpers.js"' in gateway_text
    assert '@app.get("/web/live_panel_analysis_section_helpers.js", response_class=FileResponse)' in gateway_text
    assert 'ROOT / "web" / "live_panel_analysis_section_helpers.js"' in gateway_text
    assert '@app.get("/web/live_panel_dashboard_helpers.js", response_class=FileResponse)' in gateway_text
    assert 'ROOT / "web" / "live_panel_dashboard_helpers.js"' in gateway_text
    assert '@app.get("/web/{asset_path:path}")' in gateway_text
    assert 'mimetypes.guess_type(str(candidate))' in gateway_text
    assert 'media_type="application/javascript"' in gateway_text
    assert "function renderVirtualTradeDesk(rows, s)" in helper_text
    assert "manual_virtual_entry_block_reason" in helper_text
    assert "function renderMarketChipStack(tokens, title = '', extraClass = '')" in helper_text
    assert "window.markPanelHelperAsset('runtime', 'loaded');" in helper_text
    assert "function getPanelMeta(stateObj) {" in analysis_helper_text
    assert "function summarizeTrackedIndexCapability(stateObj) {" in analysis_helper_text
    assert "window.markPanelHelperAsset('analysis_runtime', 'loaded');" in analysis_helper_text
    assert "function renderBuyerFlowDailySection(options = {}) {" in section_helper_text
    assert "function renderGateWaterfallSection(options = {}) {" in section_helper_text
    assert "window.markPanelHelperAsset('analysis_section', 'loaded');" in section_helper_text
    assert "function renderTopSectionSummaries(s, marketRows) {" in dashboard_helper_text
    assert "function renderTradingCoreContractReality(stateObj, marketRows) {" in dashboard_helper_text
    assert "function renderMasterControlStatuses(s, marketRows, extras = {}) {" in dashboard_helper_text
    assert "window.markPanelHelperAsset('dashboard', 'loaded');" in dashboard_helper_text
