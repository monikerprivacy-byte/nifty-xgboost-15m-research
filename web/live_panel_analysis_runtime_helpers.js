function getPanelMeta(stateObj) {
  return (stateObj && stateObj.panel_meta && typeof stateObj.panel_meta === 'object')
    ? stateObj.panel_meta
    : {};
}

function getPanelMarketMeta(stateObj) {
  const meta = getPanelMeta(stateObj);
  return (meta.market && typeof meta.market === 'object') ? meta.market : {};
}

function getPanelSyncMeta(stateObj) {
  const meta = getPanelMeta(stateObj);
  return (meta.sync && typeof meta.sync === 'object') ? meta.sync : {};
}

function getPanelReadinessMeta(stateObj) {
  const meta = getPanelMeta(stateObj);
  return (meta.readiness && typeof meta.readiness === 'object') ? meta.readiness : {};
}

function getPanelPerformanceMeta(stateObj) {
  const meta = getPanelMeta(stateObj);
  return (meta.performance && typeof meta.performance === 'object') ? meta.performance : {};
}

function humanPerformanceMode(mode) {
  const raw = String(mode || '').trim().toLowerCase();
  if (raw === 'low_cpu') return 'Low CPU';
  if (raw === 'emergency_cool') return 'Emergency Cool';
  return 'Normal';
}

function getPerformanceModeMeta(stateObj) {
  const perfMeta = getPanelPerformanceMeta(stateObj);
  const cpu = (perfMeta.cpu_mode && typeof perfMeta.cpu_mode === 'object') ? perfMeta.cpu_mode : {};
  const runtime = (stateObj && stateObj.runtime_health && typeof stateObj.runtime_health === 'object') ? stateObj.runtime_health : {};
  const cfg = (stateObj && stateObj.config && typeof stateObj.config === 'object') ? stateObj.config : {};
  const mode = String(cpu.mode || runtime.performance_mode || cfg.performance_mode || 'normal').trim().toLowerCase() || 'normal';
  const label = String(cpu.label || runtime.performance_mode_label || humanPerformanceMode(mode));
  const tone = String(cpu.tone || runtime.performance_mode_tone || (mode === 'emergency_cool' ? 'bad' : (mode === 'low_cpu' ? 'warn' : 'ok')));
  return {
    mode,
    label,
    tone,
    active: cpu.active != null ? !!cpu.active : !!runtime.performance_mode_active,
    note: String(cpu.note || runtime.performance_mode_note || ''),
    effectiveGatewayLoopSleepSec: Number(cpu.effective_gateway_loop_sleep_sec ?? runtime.effective_gateway_loop_sleep_sec),
    effectiveWsPushIntervalSec: Number(cpu.effective_ws_push_interval_sec ?? runtime.effective_ws_push_interval_sec),
    effectivePredSyncSec: Number(cpu.effective_pred_sync_sec ?? runtime.effective_pred_sync_sec),
    effectivePredictionBatchSize: Number(cpu.effective_prediction_batch_size ?? runtime.effective_prediction_batch_size),
    effectiveUnderlyingSyncSec: Number(cpu.effective_underlying_sync_sec ?? runtime.effective_underlying_sync_sec),
    effectiveContractSyncSec: Number(cpu.effective_contract_sync_sec ?? runtime.effective_contract_sync_sec),
    effectiveIssueAutoBackfillEnabled: cpu.effective_issue_auto_backfill_enabled != null
      ? !!cpu.effective_issue_auto_backfill_enabled
      : !!runtime.effective_issue_auto_backfill_enabled,
  };
}

function getPanelEvidenceMeta(stateObj) {
  const meta = getPanelMeta(stateObj);
  return (meta.evidence && typeof meta.evidence === 'object') ? meta.evidence : {};
}

function getPanelSessionTruth(stateObj) {
  const marketMeta = getPanelMarketMeta(stateObj);
  const evidenceMeta = getPanelEvidenceMeta(stateObj);
  const freshness = (stateObj && stateObj.data_freshness && typeof stateObj.data_freshness === 'object')
    ? stateObj.data_freshness
    : {};
  const session = (marketMeta.session_truth && typeof marketMeta.session_truth === 'object')
    ? marketMeta.session_truth
    : {};
  const phase = String(
    session.phase
    || marketMeta.session_phase
    || (stateObj && stateObj.market_session_phase)
    || ((stateObj && stateObj.market_open_now) ? 'MARKET' : 'CLOSED')
  ).trim().toUpperCase();
  let phaseLabel = String(session.phase_label || '').trim();
  let optionsLabel = String(session.options_tradable_label || '').trim();
  let note = String(session.note || '').trim();
  let phaseTone = phase === 'MARKET' ? 'ok' : 'warn';
  let optionsTone = phase === 'MARKET' ? 'ok' : 'warn';
  if (!phaseLabel) {
    if (phase === 'MARKET') phaseLabel = 'MARKET LIVE';
    else if (phase === 'PREOPEN') phaseLabel = 'PRE-OPEN REVIEW';
    else phaseLabel = 'SNAPSHOT ONLY';
  }
  if (!optionsLabel) {
    if (phase === 'MARKET') optionsLabel = 'YES';
    else if (phase === 'PREOPEN') optionsLabel = 'FUTURES PRE-OPEN ONLY';
    else optionsLabel = 'NO';
  }
  if (!note) {
    note = phase === 'MARKET'
      ? 'Normal market session.'
      : (phase === 'PREOPEN'
        ? 'Pre-open review window. Options stay review-only.'
        : 'Off-market snapshot / fallback review state.');
  }
  if (
    phase === 'MARKET'
    && Number(marketMeta.live_contract_fresh_rows || 0) <= 0
    && Number(marketMeta.fallback_contract_rows || 0) > 0
  ) {
    phaseLabel = 'FALLBACK WATCH';
    phaseTone = 'warn';
    note = 'Market is open, but selected contracts lean on fallback or stale quote paths.';
  }
  const collectorWarmup = !!evidenceMeta.collector_warmup;
  const collectorLabel = collectorWarmup ? 'COLLECTOR WARMUP' : 'ARTIFACTS SYNCED';
  const collectorTone = collectorWarmup
    ? 'warn'
    : ((evidenceMeta.dump_recorder_blind || evidenceMeta.health_payload_stale || evidenceMeta.health_session_mismatch) ? 'warn' : 'ok');
  const collectorNote = collectorWarmup
    ? String(evidenceMeta.collector_warmup_reason || 'Persisted artifacts are still warming up.')
    : (evidenceMeta.dump_recorder_blind
      ? String(evidenceMeta.dump_blind_reason || 'Capture blind.')
      : `Health ${formatAgeBrief(evidenceMeta.health_payload_age_sec)} · dump ${formatAgeBrief(evidenceMeta.dump_activity_age_sec)}`);
  return {
    phase,
    phaseLabel,
    phaseTone,
    optionsLabel,
    optionsTone,
    optionsTradable: phase === 'MARKET',
    note,
    collectorWarmup,
    collectorLabel,
    collectorTone,
    collectorNote,
    underlyingAgeSec: Number(marketMeta.underlying_quote_min_age_sec),
    contractAgeSec: Number(marketMeta.contract_quote_min_age_sec),
  };
}

function getPanelBoardReviewMode(stateObj) {
  const sessionTruth = getPanelSessionTruth(stateObj);
  const evidenceMeta = getPanelEvidenceMeta(stateObj);
  const freshness = (stateObj && stateObj.data_freshness && typeof stateObj.data_freshness === 'object')
    ? stateObj.data_freshness
    : {};
  const phase = String(sessionTruth.phase || '').trim().toUpperCase();
  const snapshotDate = String(
    evidenceMeta.snapshot_session_date
    || freshness.intraday_max_date
    || ''
  ).trim();
  const snapshotTs = String(
    freshness.intraday_max_ts
    || freshness.max_ts
    || ''
  ).trim();
  const snapshotStamp = [snapshotDate, snapshotTs.slice(11, 19)].filter(Boolean).join(' ');
  const frozenScope = snapshotStamp || snapshotDate || 'last captured session';
  if (phase === 'MARKET') {
    return {
      active: false,
      tradeLabel: '',
      tradeTone: 'ok',
      blockLabel: '',
      selectLabel: '',
      note: '',
      bannerLabel: 'LIVE BOARD',
      bannerTone: 'ok',
    };
  }
  if (phase === 'PREOPEN') {
    return {
      active: true,
      tradeLabel: 'WATCH',
      tradeTone: 'warn',
      blockLabel: 'PRE-OPEN WAIT',
      selectLabel: 'PREP MODE',
      note: `Pre-open review only. Options live session starts at 09:15 IST. Latest reference snapshot: ${frozenScope}.`,
      bannerLabel: 'PRE-MARKET WATCH',
      bannerTone: 'warn',
    };
  }
  return {
    active: true,
    tradeLabel: 'FROZEN',
    tradeTone: 'warn',
    blockLabel: 'SNAPSHOT ONLY',
    selectLabel: 'LAST SESSION',
    note: `Previous-session snapshot is visible for study only. Latest reference snapshot: ${frozenScope}.`,
    bannerLabel: 'FROZEN SNAPSHOT',
    bannerTone: 'warn',
  };
}

function providerLabelFromSource(raw) {
  const src = String(raw || '').trim().toUpperCase();
  if (!src) return 'No feed';
  if (src.includes('UPSTOX')) return 'Upstox';
  if (src.includes('DHAN')) return 'Dhan';
  if (src.includes('DB')) return 'DB';
  if (src.includes('CHART_HISTORY')) return 'Chart';
  return 'Feed';
}

function humanContractRealityMarkMode(raw) {
  const mode = String(raw || '').trim().toUpperCase();
  if (mode === 'BID_ASK_DEPTH_LIVE') return 'Exact live';
  if (mode === 'BID_ASK_LIVE') return 'Bid/ask live';
  if (mode === 'LIVE_LTP_PLUS_CONTEXT') return 'Live context';
  if (mode === 'LIVE_LTP_ONLY') return 'LTP only';
  if (mode === 'LIVE_HOLD') return 'Held live';
  if (mode === 'SNAPSHOT_ONLY') return 'Snapshot only';
  if (mode === 'NO_CONTRACT') return 'No contract';
  return mode || '-';
}

function rowSourceAgeSec(row, fieldName) {
  if (!row || typeof row !== 'object') return null;
  const updatedAt = String(fieldName || '').trim() === 'underlying_source'
    ? row.underlying_updated_at
    : resolveContractUpdatedAt(row);
  const directAge = tsAgeSec(updatedAt);
  if (Number.isFinite(directAge)) return Number(directAge);
  const dataAge = Number(row && row.data_age_sec);
  return Number.isFinite(dataAge) ? dataAge : null;
}

function sourceLaneState(row, fieldName, options = {}) {
  const src = String((row && row[fieldName]) || '').trim().toUpperCase();
  const provider = providerLabelFromSource(src);
  const providerKey = provider.replace(/[^A-Z0-9]+/gi, '_').toUpperCase() || 'FEED';
  const ageSec = rowSourceAgeSec(row, fieldName);
  const freshAgeSec = Math.max(1, Number(options.freshAgeSec) || 120);
  const marketOpenNow = Object.prototype.hasOwnProperty.call(options, 'marketOpenNow')
    ? !!options.marketOpenNow
    : !!(last && last.market_open_now);
  if (!src) {
    return {
      raw: src,
      provider,
      ageSec,
      status: 'missing',
      label: 'No feed',
      key: 'NO_FEED',
      countsAsLive: false,
    };
  }
  if (src.includes('CHART_HISTORY')) {
    return {
      raw: src,
      provider,
      ageSec,
      status: 'fallback',
      label: 'Chart fallback',
      key: 'CHART_FALLBACK',
      countsAsLive: false,
    };
  }
  if (src.includes('FALLBACK')) {
    return {
      raw: src,
      provider,
      ageSec,
      status: 'fallback',
      label: `${provider} fallback`,
      key: `${providerKey}_FALLBACK`,
      countsAsLive: false,
    };
  }
  if (src.includes('_HOLD')) {
    return {
      raw: src,
      provider,
      ageSec,
      status: 'hold',
      label: `${provider} hold`,
      key: `${providerKey}_HOLD`,
      countsAsLive: false,
    };
  }
  if (src.includes('SNAPSHOT')) {
    return {
      raw: src,
      provider,
      ageSec,
      status: 'snapshot',
      label: `${provider} snapshot`,
      key: `${providerKey}_SNAPSHOT`,
      countsAsLive: false,
    };
  }
  if (src.includes('LIVE')) {
    if (Number.isFinite(ageSec) && ageSec <= freshAgeSec) {
      return {
        raw: src,
        provider,
        ageSec,
        status: 'live',
        label: `${provider} live`,
        key: `${providerKey}_LIVE`,
        countsAsLive: true,
      };
    }
    const staleLabel = marketOpenNow ? `${provider} stale` : `${provider} snapshot`;
    return {
      raw: src,
      provider,
      ageSec,
      status: marketOpenNow ? 'stale' : 'snapshot',
      label: staleLabel,
      key: `${providerKey}_${marketOpenNow ? 'STALE' : 'SNAPSHOT'}`,
      countsAsLive: false,
    };
  }
  return {
    raw: src,
    provider,
    ageSec,
    status: 'other',
    label: provider,
    key: providerKey,
    countsAsLive: false,
  };
}

function humanCoverageMode(mode) {
  const raw = String(mode || '').trim();
  const key = raw.toLowerCase();
  if (!key) return '-';
  if (key === 'paired_live_contract_rows') return 'Pair live';
  if (key === 'paired_live_contract_cache') return 'Pair cache';
  if (key === 'selected_contract_fallback') return 'Sel fallback';
  if (key === 'single_side_live_only') return 'Single-side';
  if (key === 'no_live_contract_volume') return 'No live vol';
  if (key === 'dhan_depth_weighted') return 'Depth-backed';
  if (key === 'depth_present_non_dhan') return 'Depth non-Dhan';
  if (key === 'tick_only_fallback') return 'Tick-backed';
  return raw.replace(/_/g, ' ');
}

function humanCoverageNote(mode) {
  const key = String(mode || '').trim().toLowerCase();
  if (key === 'paired_live_contract_rows') return 'Both CE and PE from current live contract rows.';
  if (key === 'paired_live_contract_cache') return 'Both sides resolved from cached live contract metadata.';
  if (key === 'selected_contract_fallback') return 'Only selected contract had usable live volume.';
  if (key === 'single_side_live_only') return 'One side had live contract volume; the other side was missing.';
  if (key === 'dhan_depth_weighted') return 'Raw tick delta weighted by fresh Dhan depth.';
  if (key === 'depth_present_non_dhan') return 'Depth exists but is not on the trusted Dhan weighting lane.';
  if (key === 'tick_only_fallback') return 'Raw tick delta only; no fresh depth support.';
  if (key === 'no_live_contract_volume') return 'No live contract volume resolved.';
  return '';
}

function coverageModeTone(mode) {
  const key = String(mode || '').trim().toLowerCase();
  if (['paired_live_contract_rows', 'dhan_depth_weighted'].includes(key)) return 'ok';
  if (['paired_live_contract_cache', 'selected_contract_fallback', 'single_side_live_only', 'depth_present_non_dhan', 'tick_only_fallback'].includes(key)) return 'warn';
  return 'bad';
}

function humanSourceTruthTag(tag) {
  const raw = String(tag || '').trim().toUpperCase();
  if (raw === 'AGREE') return 'Agree';
  if (raw === 'MIXED') return 'Mixed';
  if (raw === 'HOLD') return 'Hold';
  if (raw === 'FALLBACK') return 'Fallback';
  if (raw === 'BLANK') return 'Blank';
  return raw || '-';
}

function sourceTruthTone(tag) {
  const raw = String(tag || '').trim().toUpperCase();
  if (raw === 'AGREE') return 'ok';
  if (raw === 'MIXED' || raw === 'HOLD' || raw === 'FALLBACK') return 'warn';
  return 'bad';
}

const TRACKED_BUYER_FLOW_INDEX_SYMBOLS = ['NIFTY', 'BANKNIFTY', 'SENSEX'];

function analysisIndexCapabilityRows(stateObj) {
  const analysisScores = (stateObj && stateObj.analysis_scores && typeof stateObj.analysis_scores === 'object')
    ? stateObj.analysis_scores
    : {};
  const capabilities = (analysisScores && analysisScores.index_capabilities && typeof analysisScores.index_capabilities === 'object')
    ? analysisScores.index_capabilities
    : {};
  const rows = Array.isArray(capabilities && capabilities.rows) ? capabilities.rows : [];
  const bySymbol = new Map();
  rows.forEach((row) => {
    const sym = String(row && row.symbol || '').trim().toUpperCase();
    if (!sym) return;
    bySymbol.set(sym, { ...(row || {}) });
  });
  TRACKED_BUYER_FLOW_INDEX_SYMBOLS.forEach((sym) => {
    if (bySymbol.has(sym)) return;
    bySymbol.set(sym, {
      symbol: sym,
      tick_capability: 'PENDING',
      depth_capability: 'PENDING',
      intent_capability: 'PENDING',
      capability_tier: 'PENDING',
      capability_note: `${sym} capability pending.`,
    });
  });
  return Array.from(bySymbol.values());
}

function analysisIndexCapabilityMap(stateObj) {
  const out = {};
  analysisIndexCapabilityRows(stateObj).forEach((row) => {
    const sym = String(row && row.symbol || '').trim().toUpperCase();
    if (sym) out[sym] = row;
  });
  return out;
}

function formatIndexCapabilityLine(row) {
  if (!row || typeof row !== 'object') return 'Capability pending';
  const sym = String(row.symbol || '-').trim().toUpperCase() || '-';
  const tick = String(row.tick_capability || 'PENDING').trim().toUpperCase() || 'PENDING';
  const depth = String(row.depth_capability || 'PENDING').trim().toUpperCase() || 'PENDING';
  const intent = String(row.intent_capability || 'PENDING').trim().toUpperCase() || 'PENDING';
  return `${sym} ${tick} tick · ${depth} depth · ${intent} intent`;
}

function summarizeTrackedIndexCapability(stateObj) {
  const caps = analysisIndexCapabilityRows(stateObj);
  if (!caps.length) return 'Tracked index capability pending.';
  const compact = caps.map((row) => formatIndexCapabilityLine(row)).join(' · ');
  const sensexRow = caps.find((row) => String(row && row.symbol || '').trim().toUpperCase() === 'SENSEX') || null;
  const sensexNote = String(sensexRow && sensexRow.capability_note || '').trim();
  if (sensexNote) return `${compact}. ${sensexNote}`;
  return compact;
}

function trackedBuyerFlowSymbolRows(flowSymbols, stateObj) {
  const rows = Array.isArray(flowSymbols) ? flowSymbols : [];
  const market = (stateObj && stateObj.market && typeof stateObj.market === 'object') ? stateObj.market : {};
  const capabilityBySymbol = analysisIndexCapabilityMap(stateObj);
  const bySymbol = new Map();
  rows.forEach((row) => {
    const sym = String(row && row.symbol || '').trim().toUpperCase();
    if (!sym) return;
    bySymbol.set(sym, { ...(row || {}) });
  });
  TRACKED_BUYER_FLOW_INDEX_SYMBOLS.forEach((sym) => {
    if (bySymbol.has(sym)) return;
    const marketRow = (market && typeof market[sym] === 'object' && market[sym]) ? market[sym] : {};
    const capability = (capabilityBySymbol && capabilityBySymbol[sym] && typeof capabilityBySymbol[sym] === 'object')
      ? capabilityBySymbol[sym]
      : {};
    const marketPresent = Object.keys(marketRow || {}).length > 0;
    const marketSide = String(
      (marketRow && (marketRow.selected_side || marketRow.bias || marketRow.option_type)) || '',
    ).trim().toUpperCase();
    const marketTrade = String((marketRow && marketRow.trade) || '').trim().toUpperCase();
    bySymbol.set(sym, {
      symbol: sym,
      segment: 'INDEX',
      dominant_side: ['CE', 'PE'].includes(marketSide) ? marketSide : '-',
      tick_buying_total: 0,
      tick_hit_rate_pct: 0,
      fresh_dhan_depth_share: marketPresent ? 0 : null,
      real_share_pct: null,
      tick_buying_per_hit: null,
      live_rate_pct: marketPresent ? 100 : null,
      allowed_rate_pct: marketTrade === 'ALLOWED' ? 100 : 0,
      flow_strength_score: 0,
      flow_reliability_score: marketPresent ? 0 : null,
      buyer_tradeability_score: 0,
      analytics_tag: marketPresent ? 'PENDING' : 'NO DATA',
      context_verdict: marketPresent ? 'PENDING' : 'NO DATA',
      capability_tier: String(capability && capability.capability_tier || (marketPresent ? 'LIMITED' : 'PENDING')).trim().toUpperCase(),
      capability_note: String(capability && capability.capability_note || '').trim(),
      _tracked_placeholder: true,
      _tracked_market_present: marketPresent,
    });
  });
  return Array.from(bySymbol.values());
}

function trackedBuyerFlowSymbolNote(rows, stateObj = null) {
  const arr = Array.isArray(rows) ? rows : [];
  const stateRef = (stateObj && typeof stateObj === 'object') ? stateObj : (last || {});
  const placeholders = arr.filter((row) => row && row._tracked_placeholder);
  if (!placeholders.length) {
    return `Tracked indexes NIFTY / BANKNIFTY / SENSEX stay pinned in the buyer-flow table. ${summarizeTrackedIndexCapability(stateRef)}`;
  }
  const missing = placeholders
    .filter((row) => !row._tracked_market_present)
    .map((row) => String(row && row.symbol || '').trim().toUpperCase())
    .filter(Boolean);
  if (missing.length > 0) {
    return `Tracked indexes stay pinned in the buyer-flow table. ${missing.join(', ')} currently has no active live row, so it stays pending.`;
  }
  const capabilityNote = summarizeTrackedIndexCapability(stateRef);
  return `Tracked indexes stay pinned in the buyer-flow table even when no buyer-flow samples are captured yet. ${capabilityNote}`;
}

function trackedLargeTickIndexRows(largeTickEvents, aggressiveSellEvents, stateObj) {
  const buyRows = Array.isArray(largeTickEvents) ? largeTickEvents : [];
  const sellRows = Array.isArray(aggressiveSellEvents) ? aggressiveSellEvents : [];
  const market = (stateObj && stateObj.market && typeof stateObj.market === 'object') ? stateObj.market : {};
  const capabilityBySymbol = analysisIndexCapabilityMap(stateObj);
  return TRACKED_BUYER_FLOW_INDEX_SYMBOLS.map((sym) => {
    const marketRow = (market && typeof market[sym] === 'object' && market[sym]) ? market[sym] : {};
    const capability = (capabilityBySymbol && capabilityBySymbol[sym] && typeof capabilityBySymbol[sym] === 'object')
      ? capabilityBySymbol[sym]
      : {};
    const marketPresent = Object.keys(marketRow || {}).length > 0;
    const buyEvents = buyRows.filter((row) => String(row && row.symbol || '').trim().toUpperCase() === sym);
    const sellEvents = sellRows.filter((row) => String(row && row.symbol || '').trim().toUpperCase() === sym);
    const buyQty = buyEvents.reduce((acc, row) => acc + (Number(row && row.tick_qty) || 0), 0);
    const sellQty = sellEvents.reduce((acc, row) => acc + (Number(row && row.tick_qty) || 0), 0);
    let lastTs = '';
    const trackLatest = (row) => {
      const ts = String((row && (row.ts_iso || row.tick_updated_at)) || '').trim();
      if (ts && (!lastTs || ts.localeCompare(lastTs) > 0)) lastTs = ts;
    };
    buyEvents.forEach(trackLatest);
    sellEvents.forEach(trackLatest);
    const fallbackSide = String(
      (marketRow && (marketRow.selected_side || marketRow.bias || marketRow.option_type)) || '',
    ).trim().toUpperCase();
    const latestBuySide = String((buyEvents[0] && (buyEvents[0].side || buyEvents[0].option_side)) || '').trim().toUpperCase();
    const latestSellSide = String((sellEvents[0] && (sellEvents[0].option_side || sellEvents[0].side)) || '').trim().toUpperCase();
    let domSide = '-';
    if (buyQty > sellQty) domSide = ['CE', 'PE'].includes(latestBuySide) ? latestBuySide : fallbackSide;
    else if (sellQty > buyQty) domSide = ['CE', 'PE'].includes(latestSellSide) ? latestSellSide : fallbackSide;
    else if (['CE', 'PE'].includes(latestBuySide)) domSide = latestBuySide;
    else if (['CE', 'PE'].includes(fallbackSide)) domSide = fallbackSide;
    const totalHits = buyEvents.length + sellEvents.length;
    const capabilityTier = String(capability && capability.capability_tier || '').trim().toUpperCase();
    const status = totalHits > 0 ? 'ACTIVE' : ((marketPresent || capabilityTier === 'LIMITED' || capabilityTier === 'FULL') ? 'TRACKED' : 'PENDING');
    const note = totalHits > 0
      ? `${buyEvents.length} buy · ${sellEvents.length} sell hits`
      : (String(capability && capability.capability_note || '').trim()
        || (marketPresent ? 'Live row tracked · no large tick yet' : 'Not in active live symbols'));
    return {
      symbol: sym,
      dominant_side: ['CE', 'PE'].includes(domSide) ? domSide : '-',
      buy_hits: buyEvents.length,
      sell_hits: sellEvents.length,
      buy_qty: buyQty,
      sell_qty: sellQty,
      last_at: lastTs,
      status,
      note,
      market_present: marketPresent,
    };
  });
}

if (typeof window !== 'undefined' && typeof window.markPanelHelperAsset === 'function') {
  window.markPanelHelperAsset('analysis_runtime', 'loaded');
}
