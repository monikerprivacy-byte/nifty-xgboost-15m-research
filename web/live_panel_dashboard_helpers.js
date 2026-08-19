function gateStatusTone(status) {
  const raw = String(status || '').trim().toUpperCase();
  if (raw === 'READY' || raw === 'PASS') return 'ok';
  if (raw === 'BLOCKED' || raw === 'FAIL') return 'bad';
  return 'warn';
}

function gateStatusRank(status) {
  const raw = String(status || '').trim().toUpperCase();
  if (raw === 'BLOCKED' || raw === 'FAIL') return 3;
  if (raw === 'WATCH' || raw === 'WARN' || raw === 'RUNNING' || raw === 'PENDING') return 2;
  if (raw === 'READY' || raw === 'PASS') return 1;
  return 0;
}

function getPanelSelfTestMeta() {
  const snapshot = (typeof panelSelfTestLast === 'object' && panelSelfTestLast) ? panelSelfTestLast : {};
  const running = !!(typeof panelSelfTestRunning !== 'undefined' && panelSelfTestRunning);
  let status = String(snapshot.status || '').trim().toUpperCase();
  if (running || status === 'RUNNING') status = 'RUNNING';
  else if (!status || status === 'IDLE') status = 'PENDING';
  const note = String(
    snapshot.note
    || (status === 'PASS'
      ? 'Panel self-test passed.'
      : (status === 'FAIL'
        ? 'Panel self-test found issues.'
        : (status === 'RUNNING'
          ? 'Panel self-test running.'
          : 'Panel self-test pending for this session.')))
  ).trim();
  return {
    status,
    label: status,
    tone: String(snapshot.tone || gateStatusTone(status)).trim() || gateStatusTone(status),
    note,
    auto: !!snapshot.auto,
    checkedAt: String(snapshot.checkedAt || '').trim(),
    sessionKey: String(snapshot.sessionKey || '').trim(),
  };
}

function getPanelReadinessMeta(stateObj) {
  if (!stateObj || typeof stateObj !== 'object') return {};
  const panelMeta = (stateObj.panel_meta && typeof stateObj.panel_meta === 'object')
    ? stateObj.panel_meta
    : {};
  const readiness = (panelMeta.readiness && typeof panelMeta.readiness === 'object')
    ? panelMeta.readiness
    : ((stateObj.readiness && typeof stateObj.readiness === 'object') ? stateObj.readiness : {});
  return readiness;
}

function getCombinedOpenReadinessMeta(stateObj) {
  const readiness = getPanelReadinessMeta(stateObj);
  const selfTest = getPanelSelfTestMeta();
  const phase = String(
    readiness.phase
    || (stateObj && stateObj.market_session_phase)
    || ((stateObj && stateObj.market_open_now) ? 'MARKET' : 'CLOSED')
  ).trim().toUpperCase() || 'CLOSED';
  const active = readiness.active != null ? !!readiness.active : (phase === 'PREOPEN' || phase === 'MARKET');
  let combinedStatus = String(readiness.status || (active ? 'WATCH' : 'REVIEW')).trim().toUpperCase() || 'WATCH';
  let combinedTone = String(readiness.tone || gateStatusTone(combinedStatus)).trim() || gateStatusTone(combinedStatus);
  let combinedScore = Number(readiness.score);
  const blockingReasons = Array.isArray(readiness.blocking_reasons) ? readiness.blocking_reasons.slice() : [];
  const warningReasons = Array.isArray(readiness.warning_reasons) ? readiness.warning_reasons.slice() : [];
  if (active && (selfTest.status === 'FAIL' || selfTest.status === 'BLOCKED')) {
    combinedStatus = 'BLOCKED';
    combinedTone = 'bad';
    if (Number.isFinite(combinedScore)) combinedScore = Math.min(combinedScore, 39);
    blockingReasons.unshift(`Panel: ${selfTest.note}`);
  } else if (active && (selfTest.status === 'RUNNING' || selfTest.status === 'PENDING')) {
    if (gateStatusRank(combinedStatus) < gateStatusRank('WATCH')) {
      combinedStatus = 'WATCH';
      combinedTone = 'warn';
      if (Number.isFinite(combinedScore)) combinedScore = Math.min(combinedScore, 79);
    }
    warningReasons.unshift(`Panel: ${selfTest.note}`);
  }
  return {
    ...readiness,
    active,
    phase,
    selfTest,
    combinedStatus,
    combinedTone,
    combinedScore: Number.isFinite(combinedScore) ? combinedScore : null,
    combinedBlockingReasons: blockingReasons,
    combinedWarningReasons: warningReasons,
  };
}

function getPanelIssueMeta(stateObj) {
  if (!stateObj || typeof stateObj !== 'object') {
    return {
      issues: [],
      count: 0,
      blockingCount: 0,
      warningCount: 0,
      status: 'CLEAN',
      tone: 'ok',
      headline: 'No active issues.',
      latestIssue: null,
    };
  }
  const issues = [];
  const seen = new Set();
  const pushIssue = (level, source, text, detail = '') => {
    const rawLevel = String(level || 'WARN').trim().toUpperCase();
    const normalizedLevel = (rawLevel === 'ERROR' || rawLevel === 'ERR' || rawLevel === 'FAIL' || rawLevel === 'BLOCKED')
      ? 'ERR'
      : 'WARN';
    const src = String(source || 'Issue').trim() || 'Issue';
    const msg = String(text || '').trim();
    const det = String(detail || '').trim();
    if (!msg) return;
    const key = `${normalizedLevel}|${src}|${msg}|${det}`;
    if (seen.has(key)) return;
    seen.add(key);
    issues.push({ level: normalizedLevel, source: src, text: msg, detail: det });
  };
  const sampleList = (vals, limit = 4) => (Array.isArray(vals) ? vals : [])
    .map((v) => String(v || '').trim())
    .filter(Boolean)
    .slice(-Math.max(1, Number(limit) || 4));

  const runtimeErrors = Array.isArray(stateObj.errors) ? stateObj.errors.slice(-8) : [];
  runtimeErrors.forEach((msg) => pushIssue('ERR', 'Runtime', msg));

  const errorBacklog = (stateObj.error_backlog && typeof stateObj.error_backlog === 'object') ? stateObj.error_backlog : {};
  const errorBacklogCount = Number(errorBacklog.count || 0) || 0;
  if (errorBacklogCount > 0) {
    const tail = sampleList(errorBacklog.tail || [], 4);
    const latest = String(errorBacklog.latest_error || '').trim();
    const detailParts = [`count=${errorBacklogCount}`];
    if (errorBacklog.capped) detailParts.push('capped');
    const timeoutCount = Number(errorBacklog.prediction_timeout_count_recent || 0) || 0;
    if (timeoutCount > 0) detailParts.push(`timeouts=${timeoutCount}`);
    if (latest) detailParts.push(`latest=${latest}`);
    pushIssue(errorBacklog.capped || timeoutCount > 0 ? 'ERR' : 'WARN', 'Error Backlog', detailParts.join(' · '));
    tail.forEach((msg) => pushIssue('ERR', 'Error Backlog', msg));
  }

  const servingBacklog = (stateObj.serving_backlog && typeof stateObj.serving_backlog === 'object')
    ? stateObj.serving_backlog
    : ((stateObj.runtime_health && typeof stateObj.runtime_health === 'object' && stateObj.runtime_health.serving_backlog && typeof stateObj.runtime_health.serving_backlog === 'object')
      ? stateObj.runtime_health.serving_backlog
      : {});
  const servingTimeoutCount = Number(servingBacklog.timeout_count_recent || 0) || 0;
  const apiTimeoutCount = Number(servingBacklog.api_state_timeout_count_recent || 0) || 0;
  const wsTimeoutCount = Number(servingBacklog.ws_live_timeout_count_recent || 0) || 0;
  const busyCount = Number(servingBacklog.busy_count_recent || 0) || 0;
  if (servingTimeoutCount > 0 || apiTimeoutCount > 0 || wsTimeoutCount > 0 || busyCount > 0) {
    const detailParts = [`recent=${servingTimeoutCount}`];
    if (apiTimeoutCount > 0) detailParts.push(`api=${apiTimeoutCount}`);
    if (wsTimeoutCount > 0) detailParts.push(`ws=${wsTimeoutCount}`);
    if (busyCount > 0) detailParts.push(`busy=${busyCount}`);
    const tail = sampleList(servingBacklog.tail || [], 4);
    pushIssue('WARN', 'Serving Backlog', detailParts.join(' · '));
    tail.forEach((msg) => pushIssue('WARN', 'Serving Backlog', msg));
  }

  const runtimeHealth = (stateObj.runtime_health && typeof stateObj.runtime_health === 'object') ? stateObj.runtime_health : {};
  const dhanWs = (runtimeHealth.dhan_ws && typeof runtimeHealth.dhan_ws === 'object') ? runtimeHealth.dhan_ws : {};
  const upstoxWs = (runtimeHealth.upstox_ws && typeof runtimeHealth.upstox_ws === 'object') ? runtimeHealth.upstox_ws : {};
  [
    ['Dhan WS', dhanWs],
    ['Upstox WS', upstoxWs],
  ].forEach(([label, ws]) => {
    if (!ws || typeof ws !== 'object') return;
    const connected = ws.connected;
    const healthState = String(ws.health_state || '').trim().toUpperCase();
    const lastMessageAt = String(ws.last_message_at || '').trim();
    const notes = [];
    if (healthState && healthState !== 'LIVE_QUOTES' && healthState !== 'CONNECTED_WITH_VALID_QUOTES') {
      notes.push(healthState.toLowerCase().replace(/_/g, ' '));
    }
    if (connected === false) notes.push('disconnected');
    if (!notes.length) return;
    const tone = connected === false || healthState === 'DISCONNECTED' ? 'ERR' : 'WARN';
    pushIssue(tone, label, notes.join(' · ') || 'degraded');
    if (lastMessageAt) pushIssue('WARN', label, `last message ${lastMessageAt}`);
  });

  if (runtimeHealth.rate_limit_relief_active) {
    const left = Number(runtimeHealth.rate_limit_relief_sticky_sec_left || 0) || 0;
    pushIssue('WARN', 'Rate Limit', left > 0 ? `relief active · ${left.toFixed(0)}s left` : 'relief active');
  }
  if (runtimeHealth.manual_intraday_sync_in_progress || runtimeHealth.intraday_sync_task_active) {
    pushIssue('WARN', 'Sync', 'intraday sync running');
  }
  if (runtimeHealth.issue_auto_backfill_task_active) {
    pushIssue('WARN', 'Repair', 'issue auto backfill running');
  }

  const readiness = getCombinedOpenReadinessMeta(stateObj);
  const readinessBlocking = Array.isArray(readiness.combinedBlockingReasons) ? readiness.combinedBlockingReasons : [];
  const readinessWarnings = Array.isArray(readiness.combinedWarningReasons) ? readiness.combinedWarningReasons : [];
  readinessBlocking.slice(0, 5).forEach((reason) => pushIssue('ERR', 'Readiness', reason));
  readinessWarnings.slice(0, 5).forEach((reason) => pushIssue('WARN', 'Readiness', reason));

  const evidenceMeta = getPanelEvidenceMeta(stateObj);
  if (String(evidenceMeta.collector_warmup_reason || '').trim()) {
    pushIssue('WARN', 'Evidence', evidenceMeta.collector_warmup_reason);
  }
  if (evidenceMeta.health_payload_stale) {
    pushIssue('WARN', 'Evidence', 'health payload stale');
  }

  const panelCapture = (stateObj.panel_error_capture && typeof stateObj.panel_error_capture === 'object')
    ? stateObj.panel_error_capture
    : {};
  const captureErrors = Number(panelCapture.sample_errors || 0) || 0;
  const captureFinished = !!panelCapture.finished;
  const captureStopReason = String(panelCapture.stop_reason || '').trim();
  if (captureErrors > 0) {
    pushIssue('ERR', 'Collector', `sample_errors=${captureErrors}${captureStopReason ? ` · ${captureStopReason}` : ''}`);
  } else if (captureStopReason && !captureFinished) {
    pushIssue('WARN', 'Collector', captureStopReason);
  }
  const captureTail = Array.isArray(panelCapture.events_tail) ? panelCapture.events_tail.slice(-8) : [];
  captureTail.forEach((evt) => {
    if (!evt || typeof evt !== 'object') return;
    const level = String(evt.level || 'WARN').trim().toUpperCase();
    const source = String(evt.source || 'Collector').trim() || 'Collector';
    const message = String(evt.message || '').trim();
    if (!message) return;
    pushIssue(level, source, message);
  });

  const marketRows = Object.values((stateObj.market && typeof stateObj.market === 'object') ? stateObj.market : {})
    .filter((row) => row && typeof row === 'object');
  const staleRows = marketRows.filter((row) => row.data_stale || row.data_stale_reason).length;
  if (staleRows > 0) {
    pushIssue('WARN', 'Feed', `${staleRows} stale market row${staleRows === 1 ? '' : 's'}`);
  }
  const blankContracts = marketRows.filter((row) => {
    const ltp = Number(row.contract_ltp);
    return !Number.isFinite(ltp) || ltp <= 0;
  }).length;
  if (blankContracts > 0) {
    pushIssue('WARN', 'Feed', `${blankContracts} blank contract row${blankContracts === 1 ? '' : 's'}`);
  }

  const blockingCount = issues.filter((item) => item.level === 'ERR').length;
  const warningCount = issues.filter((item) => item.level === 'WARN').length;
  const status = blockingCount > 0 ? 'BLOCKED' : (warningCount > 0 ? 'WATCH' : 'CLEAN');
  const tone = blockingCount > 0 ? 'bad' : (warningCount > 0 ? 'warn' : 'ok');
  const headline = blockingCount > 0
    ? `${blockingCount} blocking issue${blockingCount === 1 ? '' : 's'} · ${warningCount} warning${warningCount === 1 ? '' : 's'}`
    : (warningCount > 0
      ? `${warningCount} warning${warningCount === 1 ? '' : 's'}`
      : 'No active issues.');
  return {
    issues,
    count: issues.length,
    blockingCount,
    warningCount,
    status,
    tone,
    headline,
    latestIssue: issues.length ? issues[issues.length - 1] : null,
  };
}

function renderTopSectionSummaries(s, marketRows) {
  const rows = Array.isArray(marketRows) ? marketRows : [];
  const cfg = (s && s.config) || {};
  const runtime = (s && s.runtime_health) || {};
  const performanceModeMeta = getPerformanceModeMeta(s);
  const learning = (s && s.learning) || {};
  const panelMarket = getPanelMarketMeta(s);
  const panelSync = getPanelSyncMeta(s);
  const readinessMeta = getCombinedOpenReadinessMeta(s);
  const marketOpenNow = !!(s && s.market_open_now);
  const positions = Object.values((s && s.positions) || {});
  const closedTrades = Array.isArray(s && s.closed_trades) ? s.closed_trades : [];
  const blankContracts = rows.filter((row) => {
    const ltp = Number(row && row.contract_ltp);
    return !Number.isFinite(ltp) || ltp <= 0;
  }).length;
  const fallbackRows = Number(panelMarket.fallback_contract_rows || 0);
  const holdRows = Number(panelMarket.hold_contract_rows || 0);
  const liveUnderlyingFreshRows = Number(panelMarket.live_underlying_fresh_rows || 0);
  const liveContractFreshRows = Number(panelMarket.live_contract_fresh_rows || 0);
  const issueMeta = getPanelIssueMeta(s);
  const underlyingSource = dominantRowSource(rows, 'underlying_source', { marketOpenNow });
  const contractSource = dominantRowSource(rows, 'contract_source', { marketOpenNow });
  const evidenceMeta = getPanelEvidenceMeta(s);
  const sessionTruth = getPanelSessionTruth(s);
  const heroCpuPill = document.getElementById('hero_cpu_mode_pill');
  if (heroCpuPill) {
    const cpuLabel = performanceModeMeta.active ? `${performanceModeMeta.label} Active` : performanceModeMeta.label;
    heroCpuPill.textContent = cpuLabel || 'CPU Normal';
    heroCpuPill.title = performanceModeMeta.note || 'Runtime cadence profile.';
  }
  const heroEl = document.getElementById('hero_summary_bar');
  if (heroEl) {
    const autoTradeLabel = cfg.auto_trade_enabled ? 'AUTO ON' : 'AUTO OFF';
    const rowsLabel = rows.length ? `${rows.length} rows | ${positions.length} open | ${closedTrades.length} closed` : 'No board rows yet';
    const feedLabel = rows.length
      ? `U ${liveUnderlyingFreshRows}/${rows.length} live | C ${liveContractFreshRows}/${rows.length} live`
      : 'Feed state pending';
    const freshnessLabel = rows.length
      ? `U ${formatAgeBrief(sessionTruth.underlyingAgeSec)} · C ${formatAgeBrief(sessionTruth.contractAgeSec)}`
      : 'Freshness pending';
    const captureLabel = Number(evidenceMeta.snapshot_rows || 0) > 0
      ? `${String(Number(evidenceMeta.snapshot_rows || 0))} raw · dup ${String(Number(evidenceMeta.snapshot_duplicate_symbol_ts_rows || 0))}`
      : (sessionTruth.collectorWarmup ? 'warming up' : 'raw pending');
    const issueLabel = issueMeta.count > 0
      ? `${issueMeta.count} issue${issueMeta.count === 1 ? '' : 's'}`
      : (rows.length
        ? `${blankContracts} blank | ${fallbackRows} fallback | ${holdRows} hold`
        : 'No contracts yet');
    const cpuLabel = performanceModeMeta.active
      ? `${performanceModeMeta.label} · ws ${Number.isFinite(performanceModeMeta.effectiveWsPushIntervalSec) ? performanceModeMeta.effectiveWsPushIntervalSec.toFixed(2) : '-'}s · loop ${Number.isFinite(performanceModeMeta.effectiveGatewayLoopSleepSec) ? performanceModeMeta.effectiveGatewayLoopSleepSec.toFixed(2) : '-'}s`
      : `${performanceModeMeta.label} · full cadence`;
    heroEl.innerHTML = [
      buildCompactChip('Session', sessionTruth.phaseLabel, sessionTruth.phaseTone || 'warn'),
      buildCompactChip('Options', sessionTruth.optionsLabel, sessionTruth.optionsTone || 'warn'),
      buildCompactChip('Auto Trade', autoTradeLabel, cfg.auto_trade_enabled ? 'ok' : 'warn'),
      buildCompactChip('Board', rowsLabel, rows.length ? 'ok' : 'warn'),
      buildCompactChip('Feeds', rows.length ? `${feedLabel} · ${underlyingSource.label}/${contractSource.label}` : feedLabel, rows.length ? 'ok' : 'warn'),
      buildCompactChip('Freshness', freshnessLabel, rows.length ? 'ok' : 'warn'),
      buildCompactChip('Capture', sessionTruth.collectorLabel, sessionTruth.collectorTone || 'warn'),
      buildCompactChip('CPU', cpuLabel, performanceModeMeta.tone || 'ok'),
      buildCompactChip('Issues', issueLabel, issueMeta.count > 0 ? issueMeta.tone : (blankContracts > 0 ? 'bad' : (fallbackRows > 0 ? 'warn' : 'ok'))),
    ].join('');
    heroEl.title = `${sessionTruth.note} | ${captureLabel}${issueMeta.count > 0 ? ` | ${issueMeta.headline}` : ''}`;
  }

  const onboardEl = document.getElementById('onboard_summary');
  if (onboardEl) {
    const syncEnabled = !!cfg.auto_intraday_sync_enabled;
    const marketClosed = !marketOpenNow;
    const gateStatus = String(readinessMeta.combinedStatus || readinessMeta.status || 'WATCH').trim().toUpperCase() || 'WATCH';
    const gateTone = String(readinessMeta.combinedTone || gateStatusTone(gateStatus)).trim() || gateStatusTone(gateStatus);
    const gateScore = Number(readinessMeta.combinedScore);
    const selfTestMeta = readinessMeta.selfTest || getPanelSelfTestMeta();
    const readinessChecks = Array.isArray(readinessMeta.checks) ? readinessMeta.checks : [];
    const gateLabel = Number.isFinite(gateScore) ? `${gateStatus} ${Math.round(gateScore)}/100` : gateStatus;
    let summaryCopy = String(readinessMeta.headline || '').trim();
    if (!summaryCopy) {
      summaryCopy = 'Guide-only section. Yahan live table nahi hota; ye next step batata hai.';
      if (marketClosed) {
        summaryCopy = 'Guide-only section. Off-market mode me next session ke liye review, sync-check, aur repair order yahin se samjho.';
      } else if (!cfg.auto_trade_enabled) {
        summaryCopy = 'Guide-only section. Save API -> verify board confidence -> confirm feed freshness -> phir auto enable karo.';
      } else if (syncEnabled) {
        summaryCopy = 'Guide-only section. Auto active hai; ab primary check feed freshness, fallback count, aur trade gate par hona chahiye.';
      }
    }
    const lastSyncAt = panelSync.heartbeat_last_at || learning.upstox_intraday_last_sync_at || learning.dhan_intraday_last_sync_at || learning.auto_intraday_sync_last_at || '';
    const captureLabel = panelSync.quote_capture_live ? 'LIVE' : 'WAIT';
    const heartbeatLabel = panelSync.heartbeat_stale
      ? `HB STALE ${lastSyncAt ? formatClock(lastSyncAt) : ''}`.trim()
      : (lastSyncAt ? `HB ${formatClock(lastSyncAt)}` : 'HB n/a');
    const nextAction = String(readinessMeta.next_action || '').trim();
    const blockerText = Array.isArray(readinessMeta.combinedBlockingReasons) && readinessMeta.combinedBlockingReasons.length
      ? readinessMeta.combinedBlockingReasons.join(' | ')
      : '';
    const warningText = !blockerText && Array.isArray(readinessMeta.combinedWarningReasons) && readinessMeta.combinedWarningReasons.length
      ? readinessMeta.combinedWarningReasons.join(' | ')
      : '';
    const infoText = blockerText || warningText || String(selfTestMeta.note || '').trim();
    const checkChips = readinessChecks.slice(0, 6).map((item) => buildCompactChip(
      item && item.short_label ? item.short_label : 'Check',
      item && item.status ? item.status : '-',
      item && item.tone ? item.tone : 'warn',
    )).join('');
    onboardEl.innerHTML = `
      <div class="section-summary-title">${escapeHtml(readinessMeta.active ? 'Pre-Market Auto Health Gate' : 'Operator Checklist')}</div>
      <div class="section-summary-copy">${escapeHtml(summaryCopy)}</div>
      <div class="section-summary-meta">Session ${escapeHtml(readinessMeta.phase || (marketClosed ? 'CLOSED' : 'MARKET'))} | Gate ${escapeHtml(gateLabel)} | Auto trade ${escapeHtml(cfg.auto_trade_enabled ? 'ON' : 'OFF')} | Auto sync ${escapeHtml(syncEnabled ? 'ON' : 'OFF')} | Quote capture ${escapeHtml(captureLabel)} | ${escapeHtml(heartbeatLabel)} | Open positions ${escapeHtml(String(positions.length))}</div>
      <div class="section-summary-bar">
        ${buildCompactChip('Gate', gateLabel, gateTone)}
        ${buildCompactChip('Panel', selfTestMeta.label || 'PENDING', selfTestMeta.tone || 'warn')}
        ${checkChips}
      </div>
      <div class="section-summary-meta">${escapeHtml(nextAction ? `Next: ${nextAction}` : 'Next: keep the panel self-test and readiness chips green before relying on live entries.')}</div>
      <div class="section-summary-meta">${escapeHtml(infoText || 'No current blocker. Keep quote freshness, shadow runtime, and panel self-test aligned.')}</div>
    `;
  }

  const syncEl = document.getElementById('auto_sync_summary_bar');
  if (syncEl) {
    const dhanWs = runtime.dhan_ws || {};
    const upstoxWs = runtime.upstox_ws || {};
    const dhanAge = tsAgeSec(dhanWs.last_message_at);
    const upstoxAge = tsAgeSec(upstoxWs.last_message_at);
    const syncEnabled = !!cfg.auto_intraday_sync_enabled;
    const syncEverySec = Number(cfg.auto_intraday_sync_interval_sec || 0);
    const issueActive = !!runtime.issue_auto_backfill_task_active;
    const intradayActive = !!runtime.intraday_sync_task_active || !!runtime.manual_intraday_sync_in_progress;
    const issueStatus = String(learning.issue_auto_backfill_last_status || '').trim().toUpperCase();
    const lastIssueAt = String(learning.issue_auto_backfill_last_run_at || '').trim();
    const lastSyncAt = String(
      panelSync.heartbeat_last_at ||
      learning.upstox_intraday_last_sync_at ||
      learning.dhan_intraday_last_sync_at ||
      learning.auto_intraday_sync_last_at ||
      ''
    ).trim();
    const heartbeatStale = !!panelSync.heartbeat_stale;
    const quoteCaptureLive = !!panelSync.quote_capture_live;
    const syncTaskText = intradayActive
      ? 'RUNNING'
      : (quoteCaptureLive && !syncEnabled
        ? 'CAPTURE LIVE'
        : (heartbeatStale && lastSyncAt
          ? `HB STALE ${formatClock(lastSyncAt)}`
          : (lastSyncAt ? `LAST ${formatClock(lastSyncAt)}` : 'IDLE')));
    const syncTaskTone = intradayActive
      ? 'warn'
      : (quoteCaptureLive
        ? (heartbeatStale ? 'warn' : 'ok')
        : (lastSyncAt ? (heartbeatStale ? 'warn' : 'ok') : 'warn'));
    const gateStatus = String(readinessMeta.combinedStatus || readinessMeta.status || 'WATCH').trim().toUpperCase() || 'WATCH';
    const gateTone = String(readinessMeta.combinedTone || gateStatusTone(gateStatus)).trim() || gateStatusTone(gateStatus);
    const gateScore = Number(readinessMeta.combinedScore);
    const selfTestMeta = readinessMeta.selfTest || getPanelSelfTestMeta();
    syncEl.innerHTML = [
      buildCompactChip('Gate', Number.isFinite(gateScore) ? `${gateStatus} ${Math.round(gateScore)}/100` : gateStatus, gateTone),
      buildCompactChip('Panel', selfTestMeta.label || 'PENDING', selfTestMeta.tone || 'warn'),
      buildCompactChip('Auto Sync', syncEnabled ? `ON/${syncEverySec || 0}s` : 'OFF', syncEnabled ? 'ok' : 'warn'),
      buildCompactChip('Dhan WS', dhanWs.connected ? `${String(dhanWs.mode || 'live').toUpperCase()} · ${formatAgeBrief(dhanAge)}` : 'DOWN', dhanWs.connected ? (Number.isFinite(dhanAge) && dhanAge <= 60 ? 'ok' : 'warn') : 'bad'),
      buildCompactChip('Upstox WS', upstoxWs.connected ? `${String(upstoxWs.mode || 'live').toUpperCase()} · ${formatAgeBrief(upstoxAge)}` : 'DOWN', upstoxWs.connected ? (Number.isFinite(upstoxAge) && upstoxAge <= 60 ? 'ok' : 'warn') : 'bad'),
      buildCompactChip('Sync Task', syncTaskText, syncTaskTone),
      buildCompactChip('Issue Heal', issueActive ? 'RUNNING' : (issueStatus ? `${issueStatus}${lastIssueAt ? ` ${formatClock(lastIssueAt)}` : ''}` : 'IDLE'), issueActive ? 'warn' : (issueStatus === 'COMPLETE' ? 'ok' : 'warn')),
    ].join('');
  }
}

function renderTradingCoreContractReality(stateObj, marketRows) {
  const shell = document.getElementById('trading_core_contract_reality_shell');
  if (!shell) return;
  const rows = Array.isArray(marketRows) ? marketRows.filter((row) => row && row.symbol) : [];
  const marketMeta = getPanelMarketMeta(stateObj);
  const sessionTruth = getPanelSessionTruth(stateObj);
  const gateMeta = (marketMeta.gate_starvation && typeof marketMeta.gate_starvation === 'object')
    ? marketMeta.gate_starvation
    : {};
  const realityMeta = (marketMeta.selected_contract_reality && typeof marketMeta.selected_contract_reality === 'object')
    ? marketMeta.selected_contract_reality
    : {};
  const fmtWhole = (v) => Number.isFinite(Number(v)) ? Math.round(Number(v)).toLocaleString('en-IN') : '-';
  const fmtPct = (v) => Number.isFinite(Number(v)) ? `${Number(v).toFixed(2)}%` : '-';
  const toneClass = (tone) => {
    const raw = String(tone || '').trim().toLowerCase();
    if (raw === 'ok') return 'ok';
    if (raw === 'warn') return 'warn';
    return 'bad';
  };
  const card = (key, value, note, tone = '') => `<div class="analysis-card ${escapeHtml(String(tone || '').trim())}">
    <div class="analysis-key">${escapeHtml(String(key || '-'))}</div>
    <div class="analysis-val">${escapeHtml(String(value || '-'))}</div>
    <div class="analysis-note">${escapeHtml(String(note || '-'))}</div>
  </div>`;
  const gradeRank = { A: 5, B: 4, C: 3, D: 2, X: 1 };
  const rankedRows = rows.slice().sort((a, b) => {
    const ga = String(a && a.contract_reality_grade || '').trim().toUpperCase();
    const gb = String(b && b.contract_reality_grade || '').trim().toUpperCase();
    const ra = Object.prototype.hasOwnProperty.call(gradeRank, ga) ? gradeRank[ga] : 0;
    const rb = Object.prototype.hasOwnProperty.call(gradeRank, gb) ? gradeRank[gb] : 0;
    if (ra !== rb) return rb - ra;
    const sa = Number(a && (a.confidence_pct != null ? a.confidence_pct : a.confidence));
    const sb = Number(b && (b.confidence_pct != null ? b.confidence_pct : b.confidence));
    if (Number.isFinite(sa) && Number.isFinite(sb) && sa !== sb) return sb - sa;
    return String(a && a.symbol || '').localeCompare(String(b && b.symbol || ''));
  });
  const focusRows = rankedRows.slice(0, 6);
  const focusSymbol = String(realityMeta.focus_symbol || '').trim();
  const focusRow = (focusSymbol
    ? rows.find((row) => String(row && row.symbol || '').trim().toUpperCase() === focusSymbol.toUpperCase())
    : null) || focusRows[0] || null;
  const focusLabel = focusSymbol
    ? `${focusSymbol} ${String(realityMeta.focus_grade || '').trim()}`.trim()
    : (focusRow ? `${String(focusRow.symbol || '-')} ${String(focusRow.contract_reality_grade || '').trim()}`.trim() : '-');
  const focusNote = focusSymbol
    ? String(realityMeta.focus_note || (focusRow && (focusRow.contract_buyer_cost_note || focusRow.contract_reality_note)) || 'Selected contract reality is row-scoped and capability-aware.')
    : (focusRow ? `${humanContractRealityMarkMode(focusRow.contract_mark_mode)} · ${String(focusRow.contract_buyer_cost_note || focusRow.contract_reality_note || '-').trim()}` : 'Selected contract reality is row-scoped and capability-aware.');
  const rowsHtml = focusRows.length > 0
    ? focusRows.map((row) => {
        const side = String((row && (row.selected_side || row.bias || row.option_type)) || '-').trim().toUpperCase() || '-';
        const grade = String(row && row.contract_reality_grade || 'X').trim().toUpperCase() || 'X';
        const markMode = humanContractRealityMarkMode(row && row.contract_mark_mode);
        const markNote = String(row && row.contract_reality_note || 'Selected contract reality pending.').trim();
        const buyerCostNote = String(row && row.contract_buyer_cost_note || 'Buyer cost truth pending.').trim();
        const bidAskText = (Number.isFinite(Number(row && row.contract_bid_price)) || Number.isFinite(Number(row && row.contract_ask_price)))
          ? `${fmtNum(row && row.contract_bid_price, 2) || '-'} / ${fmtNum(row && row.contract_ask_price, 2) || '-'}`
          : '-';
        const topBookText = (Number.isFinite(Number(row && row.contract_bid_qty)) || Number.isFinite(Number(row && row.contract_ask_qty)))
          ? `${fmtWhole(row && row.contract_bid_qty)} / ${fmtWhole(row && row.contract_ask_qty)}`
          : '-';
        const tbqTsqText = (Number.isFinite(Number(row && row.contract_tbq)) || Number.isFinite(Number(row && row.contract_tsq)))
          ? `${fmtWhole(row && row.contract_tbq)} / ${fmtWhole(row && row.contract_tsq)}`
          : '-';
        const oiIvText = (Number.isFinite(Number(row && row.contract_oi)) || Number.isFinite(Number(row && row.contract_iv)))
          ? `${fmtWhole(row && row.contract_oi)} / ${fmtNum(row && row.contract_iv, 2) || '-'}`
          : '-';
        const greeksText = (Number.isFinite(Number(row && row.contract_delta)) || Number.isFinite(Number(row && row.contract_theta)))
          ? `${fmtSigned(row && row.contract_delta, 2)} / ${fmtSigned(row && row.contract_theta, 2)}`
          : '-';
        const lotFreezeText = (Number.isFinite(Number(row && row.lot_size)) || Number.isFinite(Number(row && row.quantity_freeze)))
          ? `${fmtWhole(row && row.lot_size)} / ${fmtWhole(row && row.quantity_freeze)}`
          : '-';
        return `<tr>
          <td class="col-tight">${escapeHtml(String(row && row.symbol || '-'))}</td>
          <td class="col-tight"><span class="${escapeHtml(side === 'PE' ? 'bias-pe' : (side === 'CE' ? 'bias-ce' : 'bias-neutral'))}">${escapeHtml(side)}</span></td>
          <td class="col-tight">${escapeHtml(fmtNum(row && row.contract_ltp, 2) || '-')}</td>
          <td class="col-tight">${escapeHtml(bidAskText)}</td>
          <td class="col-tight">${escapeHtml(fmtPct(row && row.contract_spread_pct))}</td>
          <td class="col-tight">${escapeHtml(topBookText)}</td>
          <td class="col-tight">${escapeHtml(tbqTsqText)}</td>
          <td class="col-tight">${escapeHtml(oiIvText)}</td>
          <td class="col-tight">${escapeHtml(greeksText)}</td>
          <td class="col-tight">${escapeHtml(lotFreezeText)}</td>
          <td class="col-tight"><span class="verdict-pill ${escapeHtml(toneClass(row && row.contract_reality_tone))}" title="${escapeHtml(markNote)}">${escapeHtml(`${grade} · ${markMode}`)}</span></td>
          <td><span class="verdict-pill ${escapeHtml(toneClass(row && row.contract_buyer_cost_tone))}" title="${escapeHtml(buyerCostNote)}">${escapeHtml(buyerCostNote || '-')}</span></td>
        </tr>`;
      }).join('')
    : '<tr><td colspan="12">No selected contract rows available.</td></tr>';
  const html = `<div class="live-board-analysis-head">
      <div>
        <div class="live-board-analysis-title">Trading-Core Selected Contract Reality</div>
        <div class="live-board-analysis-sub">Bid / ask, spread, depth support, OI / IV / Greeks, and exact-vs-fallback mark for the active selected contracts.</div>
      </div>
    </div>
    <div class="heat-section">
      <div class="analysis-grid">
        ${card('Exact Bid / Ask', `${String(Number(realityMeta.bid_ask_rows || 0))} / ${String(Number(realityMeta.rows || rows.length))}`, `exact live ${String(Number(realityMeta.exact_live_rows || 0))} · hold ${String(Number(realityMeta.hold_rows || 0))}`)}
        ${card('Median Spread', Number.isFinite(Number(realityMeta.median_spread_pct)) ? `${Number(realityMeta.median_spread_pct).toFixed(2)}%` : '-', `wide ${String(Number(realityMeta.wide_spread_rows || 0))} · thin ${String(Number(realityMeta.thin_depth_rows || 0))}`)}
        ${card('Depth Support', Number.isFinite(Number(realityMeta.median_depth_support_lots)) ? `${Number(realityMeta.median_depth_support_lots).toFixed(1)} lots` : '-', `depth rows ${String(Number(realityMeta.depth_rows || 0))} · blind ${String(Number(realityMeta.blind_rows || 0))}`)}
        ${card('OI / IV / Greeks', `${String(Number(realityMeta.oi_rows || 0))} / ${String(Number(realityMeta.iv_rows || 0))} / ${String(Number(realityMeta.greeks_rows || 0))}`, 'OI rows / IV rows / Greeks rows')}
        ${card('Buyer Cost Gate', `${String(Number(gateMeta.buyer_cost_fail_rows || 0))} / ${String(Number(gateMeta.rows || rows.length))}`, `spread ${String(Number(gateMeta.spread_fail_rows || 0))} · liquidity ${String(Number(gateMeta.liquidity_fail_rows || 0))} · pair-truth ${String(Number(gateMeta.pair_truth_fail_rows || 0))}`, Number(gateMeta.buyer_cost_fail_rows || 0) > 0 ? 'warn' : 'ok')}
        ${card('Focus Contract', focusLabel, focusNote)}
      </div>
      <div class="table-wrap analysis-table-wrap"><table>
        <tr><th>Symbol</th><th>Side</th><th>LTP</th><th>Bid / Ask</th><th>Spread</th><th>Top Book</th><th>TBQ / TSQ</th><th>OI / IV</th><th>Δ / Θ</th><th>Lot / Freeze</th><th>Mark</th><th>Buyer Cost</th></tr>
        ${rowsHtml}
      </table></div>
      <div class="driver-note">${escapeHtml(sessionTruth.optionsTradable ? 'Normal options session me selected contract truth buyer-first rahega: exact bid/ask when available, depth support, and honest cost note before confidence.' : 'Review-only phase me selected contract reality snapshot-bound ho sakti hai; cost note ko execution-ready truth mat mano until the normal options session is live.')}</div>
    </div>`;
  setStablePaneHtml(shell, html);
}

function setMasterControlStatus(controlId, text, tone = 'warn', title = '') {
  const el = document.getElementById(`${controlId}_status`);
  if (!el) return;
  el.textContent = String(text || '-');
  el.className = `master-ctl-status ${String(tone || '').trim()}`.trim();
  el.title = String(title || text || '');
}

function getMarketSessionBadge(stateObj) {
  const phase = String((stateObj && stateObj.market_session_phase) || ((stateObj && stateObj.market_open_now) ? 'MARKET' : 'CLOSED')).trim().toUpperCase();
  if (phase === 'MARKET') return { text: 'LIVE', tone: 'ok', title: 'Header session status' };
  if (phase === 'PREOPEN') return { text: 'PRE MKT', tone: 'warn', title: 'Header pre-open session status' };
  return { text: 'OFF MKT', tone: 'warn', title: 'Header session status' };
}

function renderMasterControlStatuses(s, marketRows, extras = {}) {
  const rows = Array.isArray(marketRows) ? marketRows : [];
  const cfg = (s && s.config) || {};
  const perf = (s && s.performance) || {};
  const panelMarket = getPanelMarketMeta(s);
  const panelSync = getPanelSyncMeta(s);
  const readinessMeta = getCombinedOpenReadinessMeta(s);
  const issueMeta = getPanelIssueMeta(s);
  const perfMeta = getPanelPerformanceMeta(s);
  const openGateway = Number(extras.openGateway || 0);
  const openShadow = Number(extras.openShadow || 0);
  const closedGateway = Number(extras.closedGateway || 0);
  const closedLabel = String(extras.closedLabel || 'TODAY').trim().toUpperCase() || 'TODAY';
  const shadowLogRows = Number(extras.shadowLogRows || 0);
  const eodRows = countDedicatedEodRows(rows);
  const blankContracts = rows.filter((row) => {
    const ltp = Number(row && row.contract_ltp);
    return !Number.isFinite(ltp) || ltp <= 0;
  }).length;
  const liveContractFreshRows = Number(panelMarket.live_contract_fresh_rows || 0);
  const autoSyncLabel = panelSync.quote_capture_live && !cfg.auto_intraday_sync_enabled ? 'CAPTURE' : (cfg.auto_intraday_sync_enabled ? 'SYNC ON' : 'SYNC OFF');
  const autoSyncTone = panelSync.quote_capture_live ? 'ok' : (cfg.auto_intraday_sync_enabled ? 'ok' : 'warn');
  const sessionBadge = getMarketSessionBadge(s);
  const onboardStatus = String(readinessMeta.combinedStatus || readinessMeta.status || 'GUIDE').trim().toUpperCase();
  const onboardTone = String(readinessMeta.combinedTone || gateStatusTone(onboardStatus)).trim() || gateStatusTone(onboardStatus);
  const onboardLabel = onboardStatus === 'BLOCKED' ? 'BLOCK' : (onboardStatus === 'REVIEW' ? 'GUIDE' : onboardStatus);
  setMasterControlStatus('show_hero_section', sessionBadge.text, sessionBadge.tone, sessionBadge.title);
  setMasterControlStatus('show_onboard_section', onboardLabel, onboardTone, String(readinessMeta.headline || readinessMeta.next_action || 'Starter flow is a guide section'));
  setMasterControlStatus('show_auto_sync_section', autoSyncLabel, autoSyncTone, `${panelSync.quote_capture_live ? 'Quote capture live; auto sync heartbeat is secondary' : 'Auto sync state'} | Gate ${String(onboardStatus || '-')}`);
  setMasterControlStatus('show_eod_targets_section', eodRows > 0 ? `EOD ${eodRows}` : (rows.length ? 'LIVE FB' : 'EMPTY'), eodRows > 0 ? 'ok' : (rows.length ? 'warn' : 'warn'), eodRows > 0 ? 'Dedicated EOD rows available' : 'EOD cards are using live/shadow fallback rows');
  setMasterControlStatus('show_long_term_eod_section', eodRows > 0 ? 'EOD' : (rows.length ? 'FALLBACK' : 'EMPTY'), eodRows > 0 ? 'ok' : (rows.length ? 'warn' : 'warn'), eodRows > 0 ? 'Dedicated long-term EOD rows available' : 'Long-term cards are using non-EOD fallback rows');
  setMasterControlStatus('show_live_board_section', blankContracts > 0 ? `Q ${liveContractFreshRows}/${rows.length} · ${blankContracts} BLANK` : `Q ${liveContractFreshRows}/${rows.length}`, blankContracts > 0 ? 'warn' : (rows.length ? 'ok' : 'warn'), 'Live board quote freshness');
  setMasterControlStatus('show_open_positions_section', `${openGateway + openShadow} OPEN`, (openGateway + openShadow) > 0 ? 'ok' : 'warn', `Gateway ${openGateway} | Shadow ${openShadow}`);
  setMasterControlStatus('show_closed_trades_section', `${closedLabel} ${closedGateway}`, closedGateway > 0 ? 'ok' : 'warn', `Gateway ${closedLabel.toLowerCase()} closed trades ${closedGateway} | Shadow events ${shadowLogRows}`);
  setMasterControlStatus('show_ai_performance_section', `${Number(perf.closed_count || 0)} CUM`, Number(perf.closed_count || 0) > 0 ? 'ok' : 'warn', `Cumulative AI performance | today ${Number(perfMeta.today_closed_count || 0)} trades`);
  setMasterControlStatus('show_errors_section', issueMeta.count ? `${issueMeta.count} ISSUE` : 'CLEAN', issueMeta.tone || (issueMeta.count ? 'warn' : 'ok'), issueMeta.headline || 'Issue feed');
  setMasterControlStatus('show_broker_console_section', 'SETUP', 'warn', 'Broker/API credential controls');
  setMasterControlStatus('show_mapping_console_section', 'TOOLS', 'warn', 'Mapping override tools');
  setMasterControlStatus('show_manual_train_sync_section', 'TOOLS', 'warn', 'Train and sync controls');
}

if (typeof window !== 'undefined' && typeof window.markPanelHelperAsset === 'function') {
  window.markPanelHelperAsset('dashboard', 'loaded');
}
