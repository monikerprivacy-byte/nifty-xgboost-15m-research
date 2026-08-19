function buildVirtualDeskSideMeta(row, side) {
  const sideU = String(side || '').trim().toUpperCase();
  const sideL = sideU.toLowerCase();
  const selectedSide = String((row && (row.selected_side || row.bias || row.option_type)) || '').trim().toUpperCase();
  const isSelected = sideU === selectedSide;
  const ltp = toFiniteOrNull(isSelected ? row && row.contract_ltp : row && row[`${sideL}_contract_ltp_live`]);
  const source = String(isSelected ? (row && row.contract_source) : (row && row[`${sideL}_contract_source_live`]) || '').trim().toUpperCase();
  const updatedAt = isSelected ? (row && resolveContractUpdatedAt(row)) : (row && row[`${sideL}_contract_updated_at_live`]);
  const expiry = String(isSelected ? (row && row.expiry) : (row && row[`${sideL}_contract_expiry_live`]) || '').trim();
  const strike = toFiniteOrNull(isSelected ? (row && row.strike) : (row && row[`${sideL}_contract_strike_live`]));
  const conf = readSideSelectionConfidence(row, sideU);
  const allowed = !!(row && row[`${sideL}_allowed`]);
  const ageSec = tsAgeSec(updatedAt);
  const hasContract = Number.isFinite(ltp) && ltp > 0 && !!expiry && Number.isFinite(strike);
  const isLive = source.includes('LIVE');
  return {
    side: sideU,
    ltp,
    source,
    updatedAt,
    expiry,
    strike,
    conf,
    allowed,
    ageSec,
    hasContract,
    isLive,
    selected: isSelected,
  };
}

function collectVirtualTradeDeskRows(rows, positionsMap) {
  const bySymbol = {};
  (Array.isArray(rows) ? rows : []).forEach((row) => {
    const sym = String(row && row.symbol || '').trim().toUpperCase();
    if (!sym) return;
    bySymbol[sym] = row;
  });
  Object.values((positionsMap && typeof positionsMap === 'object') ? positionsMap : {}).forEach((pos) => {
    const sym = String(pos && pos.symbol || '').trim().toUpperCase();
    if (!sym || bySymbol[sym]) return;
    bySymbol[sym] = Object.assign({ symbol: sym }, (pos && typeof pos === 'object') ? pos : {});
  });
  return Object.values(bySymbol).sort((a, b) => String(a && a.symbol || '').localeCompare(String(b && b.symbol || '')));
}

function humanizeVirtualTradeReason(reason) {
  const raw = String(reason || '').trim();
  if (!raw) return '';
  if (raw.startsWith('data_stale_intraday_')) return 'same-day context stale';
  const exactMap = {
    market_closed_session_guard: 'market closed · snapshot only',
    market_preopen_review_only: 'pre-open review only',
    manual_virtual_missing_market_row: 'market row missing',
    manual_virtual_missing_side_contract: 'same-strike side contract missing',
    manual_virtual_contract_not_live: 'side contract not live',
    manual_virtual_contract_stale: 'side contract stale',
    manual_virtual_thin_contract_truth: 'thin contract truth',
    manual_virtual_missing_lot_size: 'lot size missing',
    manual_virtual_missing_quantity_freeze: 'quantity freeze missing',
    manual_virtual_contract_truth_incomplete: 'contract truth incomplete',
    manual_virtual_position_already_open: 'virtual position already open',
    manual_virtual_no_open_position: 'no open virtual position',
    manual_virtual_missing_entry_ltp: 'entry quote missing',
    manual_virtual_missing_exit_ltp: 'exit quote missing',
    manual_virtual_exit_quote_unreliable: 'exact live exit quote unavailable',
    execution_transport_stale: 'broker transport stale',
    execution_no_fresh_live_contract_rows: 'no fresh live contract rows',
    execution_quote_latency_burst: 'quote latency burst',
    execution_no_market_rows: 'market rows unavailable',
    opening_window_expired: 'opening window expired',
    signal_not_allowed: 'signal not allowed',
    pair_truth_issue: 'pair truth broken',
    stock_thin: 'stock contract truth thin',
    stock_thin_stale_pairing: 'stock contract truth thin / stale pairing',
    stale_pairing_counts: 'pairing counts stale',
    source_truth_mixed_pair: 'source truth mixed',
    source_truth_missing: 'source truth missing',
    source_truth_ltp_only: 'source truth ltp only',
    source_truth_hold_pair: 'source truth hold pair',
  };
  return exactMap[raw] || raw.replace(/_/g, ' ');
}

function virtualContractPolicyTone(rawValue) {
  const value = String(rawValue || '').trim().toUpperCase();
  if (value === 'RUNNER_2P0X' || value === 'FULL_1P5X') return 'ok';
  if (value === 'PROBE_1P3X') return 'warn';
  if (value === 'NO_TRADE') return 'bad';
  return 'warn';
}

function virtualContractGateTone(rawValue) {
  const value = String(rawValue || '').trim().toUpperCase();
  if (value === 'ALLOW') return 'ok';
  if (value === 'WATCH') return 'warn';
  if (value === 'COOL_OFF' || value === 'BLOCK') return 'bad';
  return 'warn';
}

function virtualContractPolicyRank(rawValue) {
  const value = String(rawValue || '').trim().toUpperCase();
  if (value === 'RUNNER_2P0X') return 4;
  if (value === 'FULL_1P5X') return 3;
  if (value === 'PROBE_1P3X') return 2;
  if (value === 'NO_TRADE') return 0;
  return 1;
}

function readVirtualDeskPredictionContractMeta(row) {
  const contract = (row && row.prediction_contract && typeof row.prediction_contract === 'object')
    ? row.prediction_contract
    : {};
  const confidenceVector = (contract.confidence_vector && typeof contract.confidence_vector === 'object')
    ? contract.confidence_vector
    : {};
  const barrierProbabilities = (contract.barrier_probabilities_pct && typeof contract.barrier_probabilities_pct === 'object')
    ? contract.barrier_probabilities_pct
    : {};
  const etaMinutes = (contract.eta_minutes && typeof contract.eta_minutes === 'object')
    ? contract.eta_minutes
    : {};
  const virtualPolicy = (contract.virtual_trade_policy && typeof contract.virtual_trade_policy === 'object')
    ? contract.virtual_trade_policy
    : {};
  const numOrNull = (value) => {
    const num = Number(value);
    return Number.isFinite(num) ? num : null;
  };
  return {
    publishGrade: String((row && row.prediction_contract_publish_grade) || contract.publish_grade || '-').trim() || '-',
    publishScore: numOrNull((row && row.prediction_contract_publish_score_pct) || contract.publish_score_pct),
    gateState: String((row && row.prediction_contract_gate_state) || contract.gate_state || '-').trim().toUpperCase() || '-',
    gateReason: String((row && row.prediction_contract_gate_reason) || contract.gate_reason || '').trim(),
    policyClass: String((row && row.auto_virtual_trade_class) || virtualPolicy.class || 'NO_TRADE').trim().toUpperCase() || 'NO_TRADE',
    policyState: String((row && row.auto_virtual_trade_state) || virtualPolicy.state || 'IDLE').trim().toUpperCase() || 'IDLE',
    policyReason: String((row && row.auto_virtual_trade_reason) || virtualPolicy.reason || '').trim(),
    sideConfidence: numOrNull((row && row.side_confidence_pct) || confidenceVector.side_confidence_pct),
    pathConfidence: numOrNull((row && row.path_confidence_pct) || confidenceVector.path_confidence_pct),
    executionConfidence: numOrNull((row && row.execution_confidence_pct) || confidenceVector.execution_confidence_pct),
    riskConfidence: numOrNull((row && row.risk_confidence_pct) || confidenceVector.risk_confidence_pct),
    target13: numOrNull((row && row.target_confidence_1p3x_pct) || barrierProbabilities.p_hit_1p3x),
    target15: numOrNull((row && row.target_confidence_1p5x_pct) || barrierProbabilities.p_hit_1p5x),
    target20: numOrNull((row && row.target_confidence_2p0x_pct) || barrierProbabilities.p_hit_2p0x),
    eta13: numOrNull((row && row.eta_1p3x_p50_min) || (((etaMinutes['1p3x'] || {}).p50))),
    eta15: numOrNull((row && row.eta_1p5x_p50_min) || (((etaMinutes['1p5x'] || {}).p50))),
    eta20: numOrNull((row && row.eta_2p0x_p50_min) || (((etaMinutes['2p0x'] || {}).p50))),
    fairPrice: numOrNull((row && row.entry_option_fair_price) || contract.entry_option_fair_price),
    maxPay: numOrNull((row && row.entry_option_max_pay) || contract.entry_option_max_pay),
    livePrice: numOrNull((row && (row.current_price != null ? row.current_price : row.contract_ltp)) || contract.entry_price),
  };
}

function readAutoVirtualDeskMeta(pos) {
  const row = (pos && typeof pos === 'object') ? pos : {};
  const numOrNull = (value) => {
    const num = Number(value);
    return Number.isFinite(num) ? num : null;
  };
  return {
    isOpen: !!(row && String(row.status || 'OPEN').trim().toUpperCase() === 'OPEN'),
    state: String((row && (row.auto_virtual_trade_state || row.auto_virtual_state || row.manual_virtual_stage)) || 'IDLE').trim().toUpperCase() || 'IDLE',
    policyClass: String((row && (row.auto_virtual_policy_class || row.auto_virtual_trade_class)) || 'NO_TRADE').trim().toUpperCase() || 'NO_TRADE',
    policyReason: String((row && (row.auto_virtual_policy_reason || row.auto_virtual_trade_reason)) || '').trim(),
    publishScore: numOrNull(row && (row.auto_virtual_publish_score_pct || row.prediction_contract_publish_score_pct)),
    gateState: String((row && (row.auto_virtual_gate_state || row.prediction_contract_gate_state)) || '').trim().toUpperCase(),
    gateReason: String((row && (row.auto_virtual_gate_reason || row.prediction_contract_gate_reason)) || '').trim(),
    entryPrice: numOrNull(row && row.entry_price),
    livePrice: numOrNull(row && row.ltp),
    targetPrice: numOrNull(row && row.target_price),
    stopPrice: numOrNull(row && row.stop_price),
    mtmPnl: numOrNull(row && row.mtm_pnl),
    lots: numOrNull(row && row.lots),
    qty: numOrNull(row && row.qty),
    quoteNote: String((row && (row.manual_virtual_quote_note || row.manual_virtual_reliability_note)) || '').trim(),
  };
}

function compactMarketSourceLabel(source) {
  const raw = String(source || '').trim().toUpperCase();
  if (!raw) return '-';
  const thin = raw.includes('THIN');
  const base = raw.replace(/\s+THIN\b/g, '').trim();
  const map = {
    DHAN_WS_LIVE: 'DHAN LIVE',
    UPSTOX_WS_LIVE: 'UPSTOX LIVE',
    FYERS_WS_LIVE: 'FYERS LIVE',
    MSTOCK_WS_LIVE: 'MSTOCK LIVE',
    DHAN_SNAPSHOT: 'DHAN SNAP',
    UPSTOX_SNAPSHOT: 'UPSTOX SNAP',
    DB_SNAPSHOT: 'DB SNAP',
    DB: 'DB SNAP',
  };
  const label = map[base] || base.replace(/_/g, ' ');
  return thin ? `${label} THIN` : label;
}

function compactMarketSourceTruthTierLabel(tier) {
  const raw = String(tier || '').trim().toUpperCase();
  if (!raw) return '';
  const map = {
    PAIR_FULL: 'PAIR FULL',
    PAIR_PARTIAL: 'PAIR PART',
    LTP_ONLY: 'LTP ONLY',
    HOLD_PAIR: 'HOLD PAIR',
    MIXED_PAIR: 'MIXED PAIR',
    FALLBACK_ONLY: 'FALLBACK',
    NO_TRUTH: 'NO TRUTH',
  };
  return map[raw] || raw.replace(/_/g, ' ');
}

function compactMarketSourceTruthTierTone(tier) {
  const raw = String(tier || '').trim().toUpperCase();
  if (!raw) return 'muted';
  if (raw === 'PAIR_FULL') return 'ok';
  if (raw === 'PAIR_PARTIAL') return 'info';
  if (raw === 'LTP_ONLY' || raw === 'HOLD_PAIR') return 'warn';
  if (raw === 'MIXED_PAIR' || raw === 'FALLBACK_ONLY' || raw === 'NO_TRUTH') return 'bad';
  return 'muted';
}

function compactMarketReasonLabel(reason) {
  const raw = String(reason || '').trim().toLowerCase();
  if (!raw) return '-';
  const map = {
    signal_not_allowed: 'signal block',
    opening_window_expired: 'window over',
    market_closed_session_guard: 'market closed',
    entry_quote_not_live_or_stale: 'stale quote',
    missing_contract_fields: 'contract miss',
    prediction_pending: 'pending',
    manual_virtual_missing_market_row: 'row missing',
    manual_virtual_missing_side_contract: 'side miss',
    manual_virtual_contract_not_live: 'quote stale',
    manual_virtual_contract_stale: 'quote stale',
    execution_transport_stale: 'transport stale',
    execution_no_fresh_live_contract_rows: 'no fresh rows',
    execution_quote_latency_burst: 'latency burst',
    execution_no_market_rows: 'rows missing',
  };
  if (map[raw]) return map[raw];
  return raw.replace(/_/g, ' ').replace(/\blate session\b/g, 'late').trim();
}

function compactMarketAgeToken(sec) {
  const n = Number(sec);
  if (!Number.isFinite(n) || n < 0) return '';
  if (n >= 3600) return `A${(n / 3600).toFixed(n >= 36000 ? 0 : 1)}h`;
  if (n >= 60) return `A${Math.round(n / 60)}m`;
  return `A${Math.round(n)}s`;
}

function compactMarketSelectToken(token) {
  const raw = String(token || '').trim();
  const upper = raw.toUpperCase();
  if (!upper) return null;
  if (upper === 'SAME_CONTRACT_NOTRADE_REANCHOR') return { label: 'REANCHOR', tone: 'warn' };
  if (upper === 'SAME_CONTRACT_REFRESH') return { label: 'REFRESH', tone: 'info' };
  if (upper === 'SAME_CONTRACT_HOLD') return { label: 'HOLD', tone: 'muted' };
  if (upper === 'SAME_CONTRACT_REANCHOR') return { label: 'REANCHOR', tone: 'warn' };
  if (/^LATE_SESSION_LT_30M_LEFT_\d+M$/.test(upper)) return { label: 'LT30', tone: 'muted' };
  if (/^R#\d+$/.test(upper)) return { label: upper, tone: 'muted' };
  if (/^A\d+S$/.test(upper)) {
    const ageLabel = compactMarketAgeToken(Number(upper.slice(1, -1)));
    return ageLabel ? { label: ageLabel, tone: 'muted' } : null;
  }
  if (upper === 'TK:STRONG') return { label: 'TK STR', tone: 'ok' };
  if (upper === 'TK:CONF') return { label: 'TK CONF', tone: 'info' };
  if (upper === 'TK:WEAK') return { label: 'TK WEAK', tone: 'warn' };
  if (upper === 'TK:OPPOSE') return { label: 'TK OPP', tone: 'bad' };
  return { label: upper.replace(/_/g, ' ').slice(0, 12), tone: 'muted' };
}

function renderMarketChipStack(tokens, title = '', extraClass = '') {
  const safeTokens = Array.isArray(tokens)
    ? tokens.filter((t) => t && String(t.label || '').trim()).slice(0, 4)
    : [];
  if (!safeTokens.length) return '<span class="market-empty">-</span>';
  const titleAttr = title ? ` title="${escapeHtml(String(title))}"` : '';
  const extra = String(extraClass || '').trim();
  return `<div class="market-chip-stack${extra ? ` ${escapeHtml(extra)}` : ''}"${titleAttr}>${safeTokens.map((t) => {
    const tone = String(t.tone || 'muted').trim().toLowerCase();
    return `<span class="market-chip ${escapeHtml(tone)}">${escapeHtml(String(t.label || ''))}</span>`;
  }).join('')}</div>`;
}

const VIRTUAL_TRADE_LOTS_STORAGE_KEY = 'panel_virtual_trade_requested_lots_v1';

function getVirtualTradeRequestedLots() {
  try {
    const raw = window.localStorage ? window.localStorage.getItem(VIRTUAL_TRADE_LOTS_STORAGE_KEY) : '';
    const n = Math.max(1, Math.floor(Number(raw || 1)));
    return Number.isFinite(n) && n > 0 ? n : 1;
  } catch (_err) {
    return 1;
  }
}

function setVirtualTradeRequestedLots(rawValue) {
  let next = Math.max(1, Math.floor(Number(rawValue || 1)));
  if (!Number.isFinite(next) || next <= 0) next = 1;
  try {
    if (window.localStorage) window.localStorage.setItem(VIRTUAL_TRADE_LOTS_STORAGE_KEY, String(next));
  } catch (_err) {
  }
  const el = document.getElementById('virtual_trade_requested_lots');
  if (el) el.value = String(next);
  return String(next);
}

async function runManualVirtualTradeAction(action, symbol, side = '') {
  const sym = String(symbol || '').trim().toUpperCase();
  const sideU = String(side || '').trim().toUpperCase();
  if (!sym) return false;
  const label = action === 'open_manual_virtual_trade'
    ? `Manual virtual ${sym} ${sideU}`
    : `Manual virtual close ${sym}`;
  const actionSelectorEscape = (value) => {
    const raw = String(value || '');
    if (window.CSS && typeof window.CSS.escape === 'function') return window.CSS.escape(raw);
    return raw.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
  };
  const actionBtn = (() => {
    const selector = [
      'button',
      `[data-manual-virtual-action="${actionSelectorEscape(action)}"]`,
      `[data-manual-virtual-symbol="${actionSelectorEscape(sym)}"]`,
      sideU ? `[data-manual-virtual-side="${actionSelectorEscape(sideU)}"]` : '',
    ].filter(Boolean).join('');
    try {
      return selector ? document.querySelector(selector) : null;
    } catch (_err) {
      return null;
    }
  })();
  const localBlockReason = (() => {
    const stateObj = (last && typeof last === 'object') ? last : {};
    const marketOpenNow = !!stateObj.market_open_now;
    const phase = String(stateObj.market_session_phase || (marketOpenNow ? 'MARKET' : 'CLOSED')).trim().toUpperCase();
    const btnReason = humanizeVirtualTradeReason(actionBtn && actionBtn.getAttribute('data-manual-virtual-block-reason'));
    if (action === 'open_manual_virtual_trade') {
      if (phase === 'PREOPEN') {
        return btnReason || 'Pre-open review only. Manual virtual entry opens after the normal options session starts.';
      }
      if (!marketOpenNow) {
        return btnReason || 'Off-market snapshot only. Manual virtual entry opens only during market hours.';
      }
    }
    if (actionBtn && actionBtn.disabled) {
      return btnReason || 'Action locked on current review state.';
    }
    return '';
  })();
  if (localBlockReason) {
    setStatus(`${label} blocked: ${localBlockReason}`, 12000, true);
    return false;
  }
  try {
    setStatus(`${label} running`, 8000, true);
    const body = { action, symbol: sym };
    if (sideU) body.side = sideU;
    if (action === 'open_manual_virtual_trade') body.lots = getVirtualTradeRequestedLots();
    const r = await fetch('/api/control', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(body),
    });
    const out = await r.json().catch(() => ({}));
    await pollState();
    if (!r.ok || !out || !out.ok) {
      const errTxt = String(out && out.error || `http_${r.status}`);
      setStatus(`${label} failed: ${humanizeVirtualTradeReason(errTxt) || errTxt}`, 12000, true);
      return false;
    }
    setStatus(`${label} done`, 6000, true);
    return true;
  } catch (e) {
    setStatus(`${label} error`, 12000, true);
    return false;
  }
}

function renderVirtualTradeDesk(rows, s) {
  const shell = document.getElementById('virtual_trade_desk');
  if (!shell) return;
  const cfg = (s && s.config) || {};
  const positions = (s && s.positions && typeof s.positions === 'object') ? s.positions : {};
  const autoPositions = (s && s.auto_virtual_positions && typeof s.auto_virtual_positions === 'object') ? s.auto_virtual_positions : {};
  const autoClosedTrades = Array.isArray(s && s.auto_virtual_closed_trades) ? s.auto_virtual_closed_trades : [];
  const allRows = collectVirtualTradeDeskRows(rows, Object.assign({}, positions, autoPositions));
  const manualOpenCount = Object.keys(positions).length;
  const autoOpenCount = Object.keys(autoPositions).length;
  const openCount = manualOpenCount + autoOpenCount;
  const manualCount = Object.values(positions).filter((pos) => !!(pos && pos.manual_virtual_mode)).length;
  const requestedLots = getVirtualTradeRequestedLots();
  const marketOpenNow = !!(s && s.market_open_now);
  const marketSessionPhase = String((s && s.market_session_phase) || (marketOpenNow ? 'MARKET' : 'CLOSED')).trim().toUpperCase();
  const entryMaxQuoteAgeSec = Math.max(1, Number((cfg && cfg.entry_max_quote_age_sec) || 8));
  const marketMeta = getPanelMarketMeta(s);
  const executionLatencyMeta = (marketMeta && marketMeta.execution_latency && typeof marketMeta.execution_latency === 'object')
    ? marketMeta.execution_latency
    : {};
  const executionSafe = !!executionLatencyMeta.execution_safe;
  const executionGuardReason = marketOpenNow && !executionSafe
    ? humanizeVirtualTradeReason(executionLatencyMeta.reason || '')
    : '';
  if (!allRows.length) {
    if (!restoreBoardModePaneFromCache('virtual', 'Virtual desk restoring last good snapshot while market rows refresh.')) {
      setStablePaneHtml(shell, '<div class="buyer-empty">Virtual trade desk waiting for market rows.</div>');
    }
    return;
  }
  const deskRows = allRows.map((row) => {
    const sym = String(row && row.symbol || '').trim().toUpperCase();
    return {
      sym,
      row,
      pos: positions[sym] || null,
      autoPos: autoPositions[sym] || null,
      contractMeta: readVirtualDeskPredictionContractMeta(row),
    };
  }).sort((a, b) => {
    const aOpen = (a.pos || a.autoPos) ? 1 : 0;
    const bOpen = (b.pos || b.autoPos) ? 1 : 0;
    if (aOpen !== bOpen) return bOpen - aOpen;
    const aPolicy = virtualContractPolicyRank(a.contractMeta && a.contractMeta.policyClass);
    const bPolicy = virtualContractPolicyRank(b.contractMeta && b.contractMeta.policyClass);
    if (aPolicy !== bPolicy) return bPolicy - aPolicy;
    const aPublish = Number(a.contractMeta && a.contractMeta.publishScore);
    const bPublish = Number(b.contractMeta && b.contractMeta.publishScore);
    if ((Number.isFinite(bPublish) ? bPublish : -1) !== (Number.isFinite(aPublish) ? aPublish : -1)) {
      return (Number.isFinite(bPublish) ? bPublish : -1) - (Number.isFinite(aPublish) ? aPublish : -1);
    }
    const aTarget = Number(a.contractMeta && a.contractMeta.target15);
    const bTarget = Number(b.contractMeta && b.contractMeta.target15);
    if ((Number.isFinite(bTarget) ? bTarget : -1) !== (Number.isFinite(aTarget) ? aTarget : -1)) {
      return (Number.isFinite(bTarget) ? bTarget : -1) - (Number.isFinite(aTarget) ? aTarget : -1);
    }
    return String(a && a.sym || '').localeCompare(String(b && b.sym || ''));
  });
  const policyCounts = {
    NO_TRADE: 0,
    PROBE_1P3X: 0,
    FULL_1P5X: 0,
    RUNNER_2P0X: 0,
  };
  deskRows.forEach((item) => {
    const policyClass = String(item && item.contractMeta && item.contractMeta.policyClass || 'NO_TRADE').trim().toUpperCase();
    if (policyCounts[policyClass] == null) policyCounts[policyClass] = 0;
    policyCounts[policyClass] += 1;
  });
  const allowCount = deskRows.filter((item) => String(item && item.contractMeta && item.contractMeta.gateState || '').trim().toUpperCase() === 'ALLOW').length;
  const topContractItem = deskRows.find((item) => String(item && item.contractMeta && item.contractMeta.policyClass || '').trim().toUpperCase() !== 'NO_TRADE') || deskRows[0] || null;
  const topContractMeta = topContractItem ? topContractItem.contractMeta : {};
  const topContractSide = String((topContractItem && topContractItem.row && (topContractItem.row.selected_side || topContractItem.row.bias || topContractItem.row.option_type)) || '-').trim().toUpperCase() || '-';
  const topContractLabel = topContractItem
    ? `${topContractItem.sym} ${topContractSide} · ${topContractMeta.policyClass || 'NO_TRADE'}`
    : 'No contract candidate';
  const topContractNote = topContractItem
    ? `Publish ${topContractMeta.publishGrade || '-'}${Number.isFinite(Number(topContractMeta.publishScore)) ? ` ${Number(topContractMeta.publishScore).toFixed(1)}` : ''} · 1.5x ${Number.isFinite(Number(topContractMeta.target15)) ? `${Number(topContractMeta.target15).toFixed(1)}%` : '-'} · ETA ${Number.isFinite(Number(topContractMeta.eta15)) ? `${Number(topContractMeta.eta15).toFixed(1)}m` : '-'}`
    : 'Waiting for prediction_contract rows.';
  const summaryBox = `
    <div class="virtual-trade-open-box">
      <div class="virtual-trade-open-head">
        <div class="virtual-trade-open-title">Auto Virtual Contract Rail</div>
        <span class="virtual-trade-pill ${escapeHtml(virtualContractPolicyTone(topContractMeta.policyClass))}">${escapeHtml(topContractMeta.policyClass || 'NO_TRADE')}</span>
      </div>
      <div class="virtual-trade-open-meta">${escapeHtml(topContractLabel)}</div>
      <div class="virtual-trade-open-meta">${escapeHtml(topContractMeta.policyReason || topContractMeta.gateReason || topContractNote || 'Prediction contract policy pending.')}</div>
      <div class="virtual-trade-ema-grid">
        <div class="virtual-trade-kpi">
          <div class="virtual-trade-kpi-key">1.3x Probe</div>
          <div class="virtual-trade-kpi-val">${escapeHtml(String(policyCounts.PROBE_1P3X || 0))}</div>
          <div class="virtual-trade-kpi-note">rows in PROBE_1P3X policy</div>
        </div>
        <div class="virtual-trade-kpi">
          <div class="virtual-trade-kpi-key">1.5x Full</div>
          <div class="virtual-trade-kpi-val">${escapeHtml(String(policyCounts.FULL_1P5X || 0))}</div>
          <div class="virtual-trade-kpi-note">rows in FULL_1P5X policy</div>
        </div>
        <div class="virtual-trade-kpi">
          <div class="virtual-trade-kpi-key">2.0x Runner</div>
          <div class="virtual-trade-kpi-val">${escapeHtml(String(policyCounts.RUNNER_2P0X || 0))}</div>
          <div class="virtual-trade-kpi-note">rows in RUNNER_2P0X policy</div>
        </div>
        <div class="virtual-trade-kpi">
          <div class="virtual-trade-kpi-key">Gate Allow</div>
          <div class="virtual-trade-kpi-val">${escapeHtml(String(allowCount))}</div>
          <div class="virtual-trade-kpi-note">rows currently publish-allow</div>
        </div>
        <div class="virtual-trade-kpi">
          <div class="virtual-trade-kpi-key">Auto Open</div>
          <div class="virtual-trade-kpi-val">${escapeHtml(String(autoOpenCount))}</div>
          <div class="virtual-trade-kpi-note">${escapeHtml(`${autoClosedTrades.length} closed on this snapshot rail`)}</div>
        </div>
      </div>
      <div class="virtual-trade-open-meta">Manual action behavior still follows review/live contract checks; auto-virtual uses an isolated prediction_contract lane and does not touch the main positions ledger.</div>
    </div>`;
  const cards = deskRows.map((item) => {
    const row = item.row;
    const sym = item.sym;
    const pos = item.pos;
    const autoPos = item.autoPos;
    const contractMeta = item.contractMeta;
    const autoMeta = readAutoVirtualDeskMeta(autoPos);
    const ceMeta = buildVirtualDeskSideMeta(row, 'CE');
    const peMeta = buildVirtualDeskSideMeta(row, 'PE');
    const ema = getVirtualDeskEmaSummary(sym, row, pos);
    const segment = defaultSegmentForSymbol(sym, row && row.data_source_used);
    const selectedSide = String((row && (row.selected_side || row.bias || row.option_type)) || '').trim().toUpperCase() || '-';
    const balanceClass = String((row && row.live_side_balance_class) || '').trim().toUpperCase();
    const balanceIssue = !!(row && row.live_side_balance_issue);
    const thinPairTruth = balanceIssue && ['THIN', '1SIDE', 'ONE_SIDE'].includes(balanceClass);
    const manualBlockReason = String((row && row.manual_virtual_entry_block_reason) || '').trim();
    const autoBlockReason = String((row && row.auto_virtual_entry_block_reason) || '').trim();
    const manualBlockReasonDetail = String((row && row.manual_virtual_entry_block_reason_detail) || '').trim();
    const blockReason = String((row && (row.entry_block_reason || row.relaxed_reason)) || '').trim();
    const selectedSignalAgeText = fmtAgeSec(tsAgeSec(row && row.signal_updated_at));
    const openSide = String((pos && pos.option_type) || '').trim().toUpperCase();
    const openPnl = Number(pos && pos.mtm_pnl);
    const openPnlCls = Number.isFinite(openPnl) && openPnl >= 0 ? 'ok' : 'bad';
    const hasAnyOpen = !!(pos || autoPos);
    const openDisabledReason = (meta) => {
      if (pos) return 'Virtual position already open for this symbol.';
      if (marketSessionPhase === 'PREOPEN') return 'Pre-open review only. Manual virtual entry opens after the normal options session starts.';
      if (!marketOpenNow) return 'Off-market snapshot only. Manual virtual entry opens only during market hours.';
      if (executionGuardReason) return `Execution safe OFF: ${executionGuardReason}.`;
      if (thinPairTruth) return 'Paired CE/PE contract truth is thin right now.';
      if (!meta.hasContract) return `${meta.side} same-strike contract quote missing.`;
      if (!meta.isLive) return `${meta.side} contract source is not live.`;
      if (!(meta.hasContract && meta.isLive && Number.isFinite(meta.ageSec) && meta.ageSec <= entryMaxQuoteAgeSec)) {
        return `${meta.side} contract quote is stale for entry.`;
      }
      return '';
    };
    const openCeReason = openDisabledReason(ceMeta);
    const openPeReason = openDisabledReason(peMeta);
    const closeReason = pos ? 'Close open virtual position.' : 'No open virtual position to close.';
    const canOpenCe = !openCeReason;
    const canOpenPe = !openPeReason;
    const openCeLabel = canOpenCe ? 'Buy CE Virtual' : (!marketOpenNow ? 'CE Review Only' : 'Buy CE Locked');
    const openPeLabel = canOpenPe ? 'Buy PE Virtual' : (!marketOpenNow ? 'PE Review Only' : 'Buy PE Locked');
    const closeLabel = pos ? 'Close' : 'No Position';
    const positionTitle = pos
      ? `${openSide || '-'} ${fmtOrDash(pos && pos.entry_price)} -> ${fmtOrDash(pos && pos.ltp)}`
      : 'No open virtual position';
    const contractPolicyTone = virtualContractPolicyTone(contractMeta.policyClass);
    const contractGateTone = virtualContractGateTone(contractMeta.gateState);
    const liveVsMaxPayNote = Number.isFinite(contractMeta.livePrice) && Number.isFinite(contractMeta.maxPay)
      ? (contractMeta.livePrice <= contractMeta.maxPay ? 'within chase' : 'above max pay')
      : 'max pay pending';
    const openLots = Math.max(1, Number(pos && pos.lots) || 1);
    const openRequestedLots = Math.max(1, Number(pos && pos.manual_virtual_requested_lots) || openLots || 1);
    const openLotSize = Math.max(1, Number(pos && pos.lot_size) || 1);
    const openQuantityFreeze = Number(pos && pos.quantity_freeze);
    const openTruthSource = String(pos && pos.contract_truth_source || '').trim() || '-';
    const openExchange = String(pos && pos.contract_exchange || '').trim().toUpperCase() || '-';
    const openTruthNote = String(pos && pos.contract_truth_note || '').trim();
    const openQuoteReliability = String(pos && pos.manual_virtual_quote_reliability || '').trim() || 'ENTRY LIVE';
    const openQuoteNote = String(pos && pos.manual_virtual_quote_note || '').trim();
    const openReliabilityGrade = String(pos && pos.manual_virtual_reliability_grade || '').trim() || 'A';
    const openReliabilityNote = String(pos && pos.manual_virtual_reliability_note || '').trim();
    const openManagerMode = String(pos && (pos.manual_virtual_manager_mode || pos.strategy_mode || pos.mode) || '').trim() || '-';
    const autoPnlCls = Number.isFinite(autoMeta.mtmPnl) && autoMeta.mtmPnl >= 0 ? 'ok' : 'bad';
    const openEntryCharges = Number(pos && pos.entry_charges_total);
    const openExitCharges = Number(pos && (pos.mark_to_close_charges_total ?? pos.exit_charges_total));
    const openChargesTotal = (Number.isFinite(openEntryCharges) ? openEntryCharges : 0) + (Number.isFinite(openExitCharges) ? openExitCharges : 0);
    const openChargeModel = String(pos && pos.virtual_charge_model_version || '').trim() || 'india_option_cost_v1';
    const openDynamicRisk = (pos && pos.dynamic_risk && typeof pos.dynamic_risk === 'object') ? pos.dynamic_risk : {};
    const openMaxLotsCapital = Number(openDynamicRisk.max_lots_by_capital);
    const openMaxLotsRisk = Number(openDynamicRisk.max_lots_by_risk);
    const openMaxLotsFreeze = Number(openDynamicRisk.max_lots_by_freeze);
    const openEntrySliceCount = Math.max(1, Number(pos && pos.entry_slice_count) || 1);
    const openExitSliceCount = Math.max(1, Number(pos && pos.mark_to_close_slice_count) || 1);
    const openEntryOrderCount = Math.max(1, Number(pos && pos.entry_order_count) || openEntrySliceCount || 1);
    const openExitOrderCount = Math.max(1, Number(pos && pos.mark_to_close_order_count) || openExitSliceCount || 1);
    const openLotsLine = openRequestedLots === openLots
      ? `Opened ${openLots} × Lot ${openLotSize} = Qty ${String(pos && pos.qty || '-')}`
      : `Requested ${openRequestedLots} -> Opened ${openLots} × Lot ${openLotSize} = Qty ${String(pos && pos.qty || '-')}`;
    const openFreezeText = Number.isFinite(openQuantityFreeze) && openQuantityFreeze > 0
      ? `Freeze ${fmtOrDash(openQuantityFreeze, 0)}`
      : 'Freeze n/a';
    const openLotCapText = `Cap ${Number.isFinite(openMaxLotsCapital) ? fmtOrDash(openMaxLotsCapital, 0) : '-'} · Risk ${Number.isFinite(openMaxLotsRisk) ? fmtOrDash(openMaxLotsRisk, 0) : '-'} · Freeze ${Number.isFinite(openMaxLotsFreeze) ? fmtOrDash(openMaxLotsFreeze, 0) : 'n/a'}`;
    const openSliceText = `Entry ${openEntrySliceCount > 1 ? `${openEntrySliceCount} slices / ${openEntryOrderCount} orders` : 'single order'} · Exit est ${openExitSliceCount > 1 ? `${openExitSliceCount} slices / ${openExitOrderCount} orders` : 'single order'}`;
    const openExitPlanSummary = String(pos && pos.manual_virtual_exit_plan_summary || '').trim();
    const openPrimaryTarget = Number(pos && pos.manual_virtual_primary_target_price);
    const openSecondaryTarget = Number(pos && pos.manual_virtual_secondary_target_price);
    const openBaseModelTargetPct = Number(pos && pos.manual_virtual_model_target_pct);
    const openPrimaryBooked = !!(pos && pos.manual_virtual_primary_booked);
    const openPrimaryBookedQty = Number(pos && pos.manual_virtual_primary_booked_qty);
    const openExitPlanText = openExitPlanSummary
      || `TP1 ${fmtOrDash(openPrimaryTarget)} · TP2 ${fmtOrDash(openSecondaryTarget)} · buyer-first runner`;
    const openExitPlanNote = Number.isFinite(openBaseModelTargetPct)
      ? `Base model tgt ${openBaseModelTargetPct.toFixed(1)}% overridden to buyer ladder`
      : 'Buyer ladder overrides tiny early take-profit';
    const openPrimaryBookText = openPrimaryBooked
      ? `TP1 booked ${fmtOrDash(openPrimaryBookedQty, 0)} qty`
      : String(pos && pos.manual_virtual_single_lot_runner ? 'Single-lot runner after TP1' : 'TP1 not booked yet');
    const emaPlan = ema.ready
      ? `${String((ema.openPlan && ema.openPlan.tag) || '-')} · ${String((ema.openPlan && ema.openPlan.note) || `CE ${ema.cePlan.tag} / PE ${ema.pePlan.tag}`)}`
      : String(ema.note || 'Need more history');
    const buildSideHtml = (meta, plan) => {
      const entryUsable = meta.hasContract && meta.isLive && Number.isFinite(meta.ageSec) && meta.ageSec <= entryMaxQuoteAgeSec;
      const quoteTone = meta.hasContract
        ? (marketOpenNow
          ? (entryUsable ? 'ok' : 'warn')
          : 'warn')
        : 'warn';
      const badgeText = meta.hasContract
        ? (marketOpenNow
          ? (entryUsable ? 'LIVE' : 'STALE')
          : 'SNAPSHOT')
        : 'WAIT';
      const contractText = meta.hasContract
        ? `${fmtOrDash(meta.ltp)} · ${fmtOrDash(meta.strike, 0)} · ${escapeHtml(meta.expiry || '-')}`
        : 'No live contract';
      const subText = meta.hasContract
        ? (marketOpenNow
          ? `Conf ${fmtOrDash(meta.conf)} · Age ${fmtAgeSec(meta.ageSec)} · ${entryUsable ? (meta.allowed ? 'ALLOWED' : 'WATCH') : 'STALE'}`
          : `Conf ${fmtOrDash(meta.conf)} · Snapshot ${fmtAgeSec(meta.ageSec)} · review only`)
        : (marketOpenNow ? 'Needs same-strike live quote' : 'No snapshot contract');
      return `
        <div class="virtual-trade-side ${escapeHtml(meta.side.toLowerCase())}">
          <div class="virtual-trade-side-head">
            <span>${escapeHtml(meta.side)}</span>
            <span class="virtual-trade-pill ${escapeHtml(quoteTone)}">${escapeHtml(badgeText)}</span>
          </div>
          <div class="virtual-trade-side-meta">${contractText}</div>
          <div class="virtual-trade-side-meta">${escapeHtml(subText)}</div>
          <div class="virtual-trade-side-meta">${escapeHtml(`EMA ${plan.tag} · ${plan.note}`)}</div>
        </div>
      `;
    };
    const selectedBiasMeta = marketOpenNow
      ? `Selected ${escapeHtml(selectedSide)} · signal age ${escapeHtml(selectedSignalAgeText)} · ${escapeHtml(balanceClass || 'PAIR REVIEW')}`
      : `Selected ${escapeHtml(selectedSide)} · snapshot age ${escapeHtml(selectedSignalAgeText)} · snapshot review`;
    const flatReliabilityGrade = marketSessionPhase === 'PREOPEN' ? 'X' : (marketOpenNow ? 'A' : 'X');
    const flatReliabilityNote = marketSessionPhase === 'PREOPEN'
      ? 'Pre-open review only until options session starts.'
      : (marketOpenNow ? 'Exact live side contract truth required.' : 'Snapshot review only.');
    const blockReasonText = manualBlockReasonDetail || humanizeVirtualTradeReason(
      manualBlockReason
      || blockReason
      || (marketSessionPhase === 'PREOPEN' ? 'market_preopen_review_only' : (!marketOpenNow ? 'market_closed_session_guard' : ''))
    );
    const openBox = pos
      ? `<div class="virtual-trade-open-box">
          <div class="virtual-trade-open-head">
          <div class="virtual-trade-open-title">Open Virtual Position</div>
            <span class="virtual-trade-pill ${escapeHtml(openPnlCls)}">${escapeHtml(openSide || '-')}</span>
          </div>
          <div class="virtual-trade-open-meta">${escapeHtml(positionTitle)}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(openLotsLine)} · PnL <span class="virtual-pnl ${escapeHtml(openPnlCls)}">${escapeHtml(fmtOrDash(pos.mtm_pnl))}</span> · ${escapeHtml(openManagerMode)}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(openLotCapText)}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(`${openExchange} · ${openFreezeText} · Truth ${openTruthSource} · Quote ${openQuoteReliability}`)}${openTruthNote ? ` · ${escapeHtml(openTruthNote)}` : ''}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(`Reliability ${openReliabilityGrade}`)}${openReliabilityNote ? ` · ${escapeHtml(openReliabilityNote)}` : ''}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(openSliceText)}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(`Entry chg ${fmtOrDash(openEntryCharges)} · Exit est ${fmtOrDash(openExitCharges)} · Total chg ${fmtOrDash(openChargesTotal)} · ${openChargeModel}`)}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(openExitPlanText)}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(`${openPrimaryBookText} · Stop ${fmtOrDash(pos.stop_price)} · Target ${fmtOrDash(pos.target_price)} · Trail ${pos.trail_active ? 'ON' : 'OFF'}`)}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(openExitPlanNote)}${openQuoteNote ? ` · ${escapeHtml(openQuoteNote)}` : ''}</div>
        </div>`
      : `<div class="virtual-trade-open-box">
          <div class="virtual-trade-open-head">
            <div class="virtual-trade-open-title">${escapeHtml(marketOpenNow ? 'No Open Virtual Position' : 'Off-Market Snapshot')}</div>
            <span class="virtual-trade-pill warn">${escapeHtml(marketOpenNow ? 'READY' : 'READ ONLY')}</span>
          </div>
          <div class="virtual-trade-open-meta">${selectedBiasMeta}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(marketOpenNow ? (blockReasonText || 'Manual desk ignores allowed gate, but still requires live side contract truth.') : (marketSessionPhase === 'PREOPEN' ? 'Manual virtual entry blocked during pre-open review.' : 'Manual virtual entry blocked while market is closed.'))}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(`Reliability ${flatReliabilityGrade} · ${flatReliabilityNote}`)}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(`Requested lots ${requestedLots} · opens clamp to capital/risk; exchange freeze uses slicing when needed.`)}</div>
          <div class="virtual-trade-open-meta">${escapeHtml('Manual buyer exit preview: TP1 +50%; multi-lot books 50% there, single lot stays runner; TP2 +100% with exact-live trail.')}</div>
          <div class="virtual-trade-open-meta">${escapeHtml('Charges model: brokerage + exchange + SEBI + GST + stamp/STT.')}</div>
        </div>`;
    const contractBox = `
        <div class="virtual-trade-open-box">
          <div class="virtual-trade-open-head">
            <div class="virtual-trade-open-title">Prediction Contract</div>
            <span class="virtual-trade-pill ${escapeHtml(contractPolicyTone)}">${escapeHtml(contractMeta.policyClass || 'NO_TRADE')}</span>
          </div>
          <div class="virtual-trade-open-meta">${escapeHtml(`${contractMeta.policyState || 'IDLE'} · Publish ${contractMeta.publishGrade || '-'}${Number.isFinite(contractMeta.publishScore) ? ` ${contractMeta.publishScore.toFixed(1)}` : ''} · Gate ${contractMeta.gateState || '-'}`)}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(contractMeta.policyReason || contractMeta.gateReason || 'Prediction contract pending for this symbol.')}</div>
          <div class="virtual-trade-ema-grid">
            <div class="virtual-trade-kpi">
              <div class="virtual-trade-kpi-key">Publish / Gate</div>
              <div class="virtual-trade-kpi-val">${escapeHtml(Number.isFinite(contractMeta.publishScore) ? `${contractMeta.publishScore.toFixed(1)}` : '-')}${Number.isFinite(contractMeta.publishScore) ? '/100' : ''}</div>
              <div class="virtual-trade-kpi-note">${escapeHtml(`${contractMeta.publishGrade || '-'} · ${contractMeta.gateState || '-'}`)}</div>
            </div>
            <div class="virtual-trade-kpi">
              <div class="virtual-trade-kpi-key">Side Conf</div>
              <div class="virtual-trade-kpi-val">${escapeHtml(Number.isFinite(contractMeta.sideConfidence) ? `${contractMeta.sideConfidence.toFixed(1)}%` : '-')}</div>
              <div class="virtual-trade-kpi-note">selected side confidence</div>
            </div>
            <div class="virtual-trade-kpi">
              <div class="virtual-trade-kpi-key">Path Conf</div>
              <div class="virtual-trade-kpi-val">${escapeHtml(Number.isFinite(contractMeta.pathConfidence) ? `${contractMeta.pathConfidence.toFixed(1)}%` : '-')}</div>
              <div class="virtual-trade-kpi-note">path cleanliness probability</div>
            </div>
            <div class="virtual-trade-kpi">
              <div class="virtual-trade-kpi-key">Exec Conf</div>
              <div class="virtual-trade-kpi-val">${escapeHtml(Number.isFinite(contractMeta.executionConfidence) ? `${contractMeta.executionConfidence.toFixed(1)}%` : '-')}</div>
              <div class="virtual-trade-kpi-note">${escapeHtml(Number.isFinite(contractMeta.riskConfidence) ? `risk ${contractMeta.riskConfidence.toFixed(1)}%` : 'risk pending')}</div>
            </div>
          </div>
          <div class="virtual-trade-ema-grid">
            <div class="virtual-trade-kpi">
              <div class="virtual-trade-kpi-key">1.3x Policy</div>
              <div class="virtual-trade-kpi-val">${escapeHtml(Number.isFinite(contractMeta.target13) ? `${contractMeta.target13.toFixed(1)}%` : '-')}</div>
              <div class="virtual-trade-kpi-note">${escapeHtml(Number.isFinite(contractMeta.eta13) ? `ETA ${contractMeta.eta13.toFixed(1)}m` : 'ETA pending')}</div>
            </div>
            <div class="virtual-trade-kpi">
              <div class="virtual-trade-kpi-key">1.5x Primary</div>
              <div class="virtual-trade-kpi-val">${escapeHtml(Number.isFinite(contractMeta.target15) ? `${contractMeta.target15.toFixed(1)}%` : '-')}</div>
              <div class="virtual-trade-kpi-note">${escapeHtml(Number.isFinite(contractMeta.eta15) ? `ETA ${contractMeta.eta15.toFixed(1)}m` : 'ETA pending')}</div>
            </div>
            <div class="virtual-trade-kpi">
              <div class="virtual-trade-kpi-key">2.0x Runner</div>
              <div class="virtual-trade-kpi-val">${escapeHtml(Number.isFinite(contractMeta.target20) ? `${contractMeta.target20.toFixed(1)}%` : '-')}</div>
              <div class="virtual-trade-kpi-note">${escapeHtml(Number.isFinite(contractMeta.eta20) ? `ETA ${contractMeta.eta20.toFixed(1)}m` : 'ETA pending')}</div>
            </div>
            <div class="virtual-trade-kpi">
              <div class="virtual-trade-kpi-key">Fair / Max Pay</div>
              <div class="virtual-trade-kpi-val">${escapeHtml(`${fmtOrDash(contractMeta.fairPrice)} / ${fmtOrDash(contractMeta.maxPay)}`)}</div>
              <div class="virtual-trade-kpi-note">${escapeHtml(`Live ${fmtOrDash(contractMeta.livePrice)} · ${liveVsMaxPayNote}`)}</div>
            </div>
          </div>
          <div class="virtual-trade-open-meta">Manual entry logic remains separate from the auto policy class. This block exposes the same contract language used by the fresh desk.</div>
        </div>`;
    const autoBox = autoPos
      ? `<div class="virtual-trade-open-box">
          <div class="virtual-trade-open-head">
            <div class="virtual-trade-open-title">Auto Virtual Position</div>
            <span class="virtual-trade-pill ${escapeHtml(autoPnlCls)}">${escapeHtml(autoMeta.policyClass || 'OPEN')}</span>
          </div>
          <div class="virtual-trade-open-meta">${escapeHtml(`${autoMeta.state || 'OPEN'} · ${fmtOrDash(autoMeta.entryPrice)} -> ${fmtOrDash(autoMeta.livePrice)} · MTM ${fmtOrDash(autoMeta.mtmPnl)}`)}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(autoMeta.policyReason || autoMeta.gateReason || autoMeta.quoteNote || 'Prediction-contract auto lane active.')}</div>
          <div class="virtual-trade-ema-grid">
            <div class="virtual-trade-kpi">
              <div class="virtual-trade-kpi-key">Publish / Gate</div>
              <div class="virtual-trade-kpi-val">${escapeHtml(Number.isFinite(autoMeta.publishScore) ? `${autoMeta.publishScore.toFixed(1)}` : '-')}</div>
              <div class="virtual-trade-kpi-note">${escapeHtml(`${autoMeta.gateState || '-'} · isolated auto rail`)}</div>
            </div>
            <div class="virtual-trade-kpi">
              <div class="virtual-trade-kpi-key">Target / Stop</div>
              <div class="virtual-trade-kpi-val">${escapeHtml(`${fmtOrDash(autoMeta.targetPrice)} / ${fmtOrDash(autoMeta.stopPrice)}`)}</div>
              <div class="virtual-trade-kpi-note">${escapeHtml(`Lots ${fmtOrDash(autoMeta.lots, 0)} · Qty ${fmtOrDash(autoMeta.qty, 0)}`)}</div>
            </div>
          </div>
          <div class="virtual-trade-open-meta">Prediction-contract auto lane is isolated from manual/live positions and only audits buyer-style path execution.</div>
        </div>`
      : `<div class="virtual-trade-open-box">
          <div class="virtual-trade-open-head">
            <div class="virtual-trade-open-title">Auto Virtual Position</div>
            <span class="virtual-trade-pill ${escapeHtml(virtualContractPolicyTone(contractMeta.policyClass))}">${escapeHtml('FLAT')}</span>
          </div>
          <div class="virtual-trade-open-meta">${escapeHtml(`Pending ${contractMeta.policyClass || 'NO_TRADE'} · ${contractMeta.policyState || 'IDLE'}`)}</div>
          <div class="virtual-trade-open-meta">${escapeHtml(humanizeVirtualTradeReason(autoBlockReason) || contractMeta.policyReason || contractMeta.gateReason || 'Waiting for prediction-contract entry gate.')}</div>
          <div class="virtual-trade-open-meta">Prediction-contract auto lane is isolated from manual/live positions and only opens on publish-allow exact-contract rows.</div>
        </div>`;
    const actionsNote = !marketOpenNow
      ? (marketSessionPhase === 'PREOPEN'
        ? 'Pre-open review mode: manual virtual entry stays blocked until the normal options session starts.'
        : 'Snapshot mode: manual virtual entry is blocked until market open.')
      : (thinPairTruth
        ? 'Thin pair truth: manual entry stays blocked until CE/PE contract coverage improves.'
        : '');
    return `
      <article class="virtual-trade-card">
        <div class="virtual-trade-top">
          <div>
            <div class="virtual-trade-symbol">${escapeHtml(sym)}</div>
            <div class="virtual-trade-sub">${escapeHtml(segment)} · Selected ${escapeHtml(selectedSide)} · Signal age ${escapeHtml(selectedSignalAgeText)}</div>
          </div>
          <div class="virtual-trade-pill-row">
            <span class="virtual-trade-pill ${escapeHtml(hasAnyOpen ? 'ok' : (marketOpenNow ? 'warn' : 'bad'))}">${escapeHtml(hasAnyOpen ? 'OPEN' : (marketOpenNow ? 'FLAT' : (marketSessionPhase === 'PREOPEN' ? 'PRE MKT' : 'OFF MKT')))}</span>
            <span class="virtual-trade-pill ${escapeHtml(marketOpenNow ? (balanceClass === 'THIN' ? 'bad' : 'warn') : 'warn')}">${escapeHtml(marketOpenNow ? (balanceClass || 'PAIR') : 'SNAPSHOT')}</span>
            <span class="virtual-trade-pill ${escapeHtml(autoPos ? virtualContractPolicyTone(autoMeta.policyClass) : 'warn')}">${escapeHtml(autoPos ? (autoMeta.state || 'AUTO') : 'AUTO FLAT')}</span>
          </div>
        </div>
        <div class="virtual-trade-side-grid">
          ${buildSideHtml(ceMeta, ema.cePlan || { tag: 'PENDING', note: 'EMA pending' })}
          ${buildSideHtml(peMeta, ema.pePlan || { tag: 'PENDING', note: 'EMA pending' })}
        </div>
        <div class="virtual-trade-ema-grid">
          <div class="virtual-trade-kpi">
            <div class="virtual-trade-kpi-key">Underlying</div>
            <div class="virtual-trade-kpi-val">${escapeHtml(fmtOrDash(row && row.underlying))}</div>
            <div class="virtual-trade-kpi-note">${escapeHtml(ema.ready ? 'EMA review plan (underlying)' : (ema.note || 'Waiting'))}</div>
          </div>
          <div class="virtual-trade-kpi">
            <div class="virtual-trade-kpi-key">EMA 9</div>
            <div class="virtual-trade-kpi-val">${escapeHtml(fmtOrDash(ema.ema9))}</div>
            <div class="virtual-trade-kpi-note">${escapeHtml(ema.ready ? `Slope ${fmtSigned(ema.slope9Pct, 2)}%` : 'pending')}</div>
          </div>
          <div class="virtual-trade-kpi">
            <div class="virtual-trade-kpi-key">EMA 21</div>
            <div class="virtual-trade-kpi-val">${escapeHtml(fmtOrDash(ema.ema21))}</div>
            <div class="virtual-trade-kpi-note">${escapeHtml(ema.ready ? `Book stretch ${Number(ema.partialStretchPct || 0).toFixed(2)}%` : 'pending')}</div>
          </div>
          <div class="virtual-trade-kpi">
            <div class="virtual-trade-kpi-key">EMA Plan</div>
            <div class="virtual-trade-kpi-val">${escapeHtml(ema.ready ? (ema.openPlan ? ema.openPlan.tag : 'SCAN') : 'WAIT')}</div>
            <div class="virtual-trade-kpi-note">${escapeHtml(emaPlan)}</div>
          </div>
        </div>
        ${openBox}
        ${contractBox}
        ${autoBox}
        <div class="virtual-trade-actions">
          <button type="button" class="buy-ce${canOpenCe ? '' : ' is-locked'}" title="${escapeHtml(openCeReason || 'Open CE virtual position.')}" data-manual-virtual-action="open_manual_virtual_trade" data-manual-virtual-symbol="${escapeHtml(sym)}" data-manual-virtual-side="CE" data-manual-virtual-block-reason="${escapeHtml(openCeReason)}" ${canOpenCe ? '' : 'disabled aria-disabled="true"'} onclick='runManualVirtualTradeAction("open_manual_virtual_trade", ${JSON.stringify(sym)}, "CE")'>${escapeHtml(openCeLabel)}</button>
          <button type="button" class="buy-pe${canOpenPe ? '' : ' is-locked'}" title="${escapeHtml(openPeReason || 'Open PE virtual position.')}" data-manual-virtual-action="open_manual_virtual_trade" data-manual-virtual-symbol="${escapeHtml(sym)}" data-manual-virtual-side="PE" data-manual-virtual-block-reason="${escapeHtml(openPeReason)}" ${canOpenPe ? '' : 'disabled aria-disabled="true"'} onclick='runManualVirtualTradeAction("open_manual_virtual_trade", ${JSON.stringify(sym)}, "PE")'>${escapeHtml(openPeLabel)}</button>
          <button type="button" class="close-pos${pos ? '' : ' is-locked'}" title="${escapeHtml(closeReason)}" data-manual-virtual-action="close_manual_virtual_trade" data-manual-virtual-symbol="${escapeHtml(sym)}" data-manual-virtual-side="" data-manual-virtual-block-reason="${escapeHtml(pos ? '' : closeReason)}" ${pos ? '' : 'disabled aria-disabled="true"'} onclick='runManualVirtualTradeAction("close_manual_virtual_trade", ${JSON.stringify(sym)})'>${escapeHtml(closeLabel)}</button>
          ${actionsNote ? `<div class="virtual-trade-actions-note">${escapeHtml(actionsNote)}</div>` : ''}
        </div>
      </article>
    `;
  }).join('');
  const html = `
    <div class="buyer-desk-header">
      <div>
        <div class="buyer-desk-title">Virtual Trade Desk</div>
        <div class="buyer-desk-sub">${escapeHtml(marketOpenNow
          ? 'Manual virtual CE/PE entries stay operator-driven. The new auto-virtual lane is isolated, prediction-contract driven, and audits buyer-style 1.3x / 1.5x / 2.0x path execution without touching the main positions ledger.'
          : 'Off-market snapshot mode. Manual virtual entry is blocked until market open; use this desk for contract, signal-age, EMA-plan, charge review, and auto-virtual path preview only.')}</div>
      </div>
      <div class="buyer-desk-chip-row">
        <span class="buyer-desk-chip ${marketOpenNow ? 'ready' : 'blocked'}">${marketOpenNow ? 'MARKET OPEN' : 'SNAPSHOT MODE'}</span>
        <span class="buyer-desk-chip ${executionSafe ? 'ready' : (marketOpenNow ? 'blocked' : 'watch')}">${executionSafe ? 'EXEC SAFE' : (marketOpenNow ? 'EXEC BLOCK' : 'EXEC REVIEW')}</span>
        <span class="buyer-desk-chip ${marketOpenNow ? 'watch' : 'blocked'}">${marketOpenNow ? 'ENTRY LIVE' : 'ENTRY LOCKED'}</span>
        <span class="buyer-desk-chip ${openCount > 0 ? 'watch' : 'ready'}">Open ${String(openCount)}</span>
        <span class="buyer-desk-chip ${manualCount > 0 ? 'watch' : 'ready'}">Manual ${String(manualCount)}</span>
        <span class="buyer-desk-chip ${autoOpenCount > 0 ? 'watch' : 'ready'}">Auto Open ${String(autoOpenCount)}</span>
        <span class="buyer-desk-chip ${escapeHtml(virtualContractPolicyTone(topContractMeta.policyClass))}">Auto ${escapeHtml(topContractMeta.policyClass || 'NO_TRADE')}</span>
        <span class="buyer-desk-chip ${escapeHtml(virtualContractGateTone(topContractMeta.gateState))}">Gate ${escapeHtml(topContractMeta.gateState || '-')}</span>
        <span class="buyer-desk-chip watch">Capital ${escapeHtml(fmtOrDash(cfg.capital_per_trade, 0))}</span>
        <label class="buyer-desk-chip watch buyer-desk-lot-chip">Lots <input id="virtual_trade_requested_lots" type="number" min="1" step="1" value="${escapeHtml(String(requestedLots))}" onchange="this.value = setVirtualTradeRequestedLots(this.value)"></label>
      </div>
    </div>
    ${summaryBox}
    <div class="virtual-trade-desk-grid">${cards}</div>
  `;
  setStablePaneHtml(shell, html);
  rememberBoardModePaneHtml('virtual', html);
}

function normalizeReason(txt) {
  return String(txt || '').trim().replace(/_/g, ' ');
}

function metricCard(key, value, note, extraClass = '') {
  return `<div class="analysis-card ${escapeHtml(String(extraClass || '').trim())}">
      <div class="analysis-key">${escapeHtml(String(key || '-'))}</div>
      <div class="analysis-val">${escapeHtml(String(value || '-'))}</div>
      <div class="analysis-note">${escapeHtml(String(note || '-'))}</div>
    </div>`;
}

if (typeof window !== 'undefined' && typeof window.markPanelHelperAsset === 'function') {
  window.markPanelHelperAsset('runtime', 'loaded');
}
