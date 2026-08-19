function renderBuyerFlowDailySection(options = {}) {
  const active = !!options.active;
  if (!active) {
    const emptyNote = String(options.emptyNote || 'Collecting live buyer-flow samples for the current session.').trim();
    return `<div class="heat-section"><div class="heat-title">Buyer Flow Daily (Auto Session Reset)</div><div class="driver-note">${escapeHtml(emptyNote)}</div></div>`;
  }
  const cardsHtml = String(options.cardsHtml || '').trim();
  const segmentHeadersHtml = String(options.segmentHeadersHtml || '').trim();
  const segmentRowsHtml = String(options.segmentRowsHtml || '').trim();
  const bucketHeadersHtml = String(options.bucketHeadersHtml || '').trim();
  const bucketRowsHtml = String(options.bucketRowsHtml || '').trim();
  const symbolHeadersHtml = String(options.symbolHeadersHtml || '').trim();
  const symbolRowsHtml = String(options.symbolRowsHtml || '').trim();
  const trackedNote = String(options.trackedNote || '').trim();
  const bodyNote = String(options.bodyNote || '').trim();
  return `<div class="heat-section">
    <div class="heat-title">Buyer Flow Daily (Auto Session Reset)</div>
    ${cardsHtml ? `<div class="analysis-grid">${cardsHtml}</div>` : ''}
    <div class="table-wrap analysis-table-wrap"><table>
      <tr>${segmentHeadersHtml}</tr>
      ${segmentRowsHtml || '<tr><td colspan="1">No segment flow captured.</td></tr>'}
    </table></div>
    <div class="table-wrap analysis-table-wrap"><table>
      <tr>${bucketHeadersHtml}</tr>
      ${bucketRowsHtml || '<tr><td colspan="1">No session-bucket flow captured.</td></tr>'}
    </table></div>
    <div class="table-wrap analysis-table-wrap"><table>
      <tr>${symbolHeadersHtml}</tr>
      ${symbolRowsHtml || '<tr><td colspan="1">No daily buyer flow samples yet.</td></tr>'}
    </table></div>
    ${trackedNote ? `<div class="driver-note">${escapeHtml(trackedNote)}</div>` : ''}
    ${bodyNote ? `<div class="driver-note">${escapeHtml(bodyNote)}</div>` : ''}
  </div>`;
}

function renderTrackedIndexTickSection(options = {}) {
  const rowsHtml = String(options.rowsHtml || '').trim();
  const note = String(options.note || '').trim();
  return `<div class="heat-section">
    <div class="heat-title">Tracked Index Tick Lens</div>
    <div class="table-wrap analysis-table-wrap"><table>
      <tr><th>Symbol</th><th>Dom Side</th><th>Buyer Hits</th><th>Sell Hits</th><th>Buyer Qty</th><th>Sell Qty</th><th>Last Event</th><th>Status</th><th>Note</th></tr>
      ${rowsHtml || '<tr><td colspan="9">No tracked index tick rows available.</td></tr>'}
    </table></div>
    <div class="driver-note">${escapeHtml(note || 'Tracked indexes stay visible even when no large-tick event is captured.')}</div>
  </div>`;
}

function renderBuyerPcrSection(options = {}) {
  const rowsHtml = String(options.rowsHtml || '').trim();
  const note = String(options.note || '').trim();
  const emptyNote = String(options.emptyNote || '').trim();
  const showWhenEmpty = !!options.showWhenEmpty;
  if (!rowsHtml && !showWhenEmpty) return '';
  return `<div class="pcr-section"><div class="pcr-title">Buyer Tilt (Volume + OI PCR)</div>${rowsHtml || `<div class="driver-note">${escapeHtml(emptyNote || 'Waiting for both-side CE/PE volume or OI balance.')}</div>`}${rowsHtml ? `<div class="driver-note">${escapeHtml(note)}</div>` : ''}</div>`;
}

function renderBuyerSurgeSection(options = {}) {
  const rowsHtml = String(options.rowsHtml || '').trim();
  const note = String(options.note || '').trim();
  const emptyNote = String(options.emptyNote || '').trim();
  const showWhenEmpty = !!options.showWhenEmpty;
  if (!rowsHtml && !showWhenEmpty) return '';
  return `<div class="surge-section"><div class="surge-title">Buyer Participation (Tick Δ / 3m Fallback)</div>${rowsHtml || `<div class="driver-note">${escapeHtml(emptyNote || 'No buyer-side tick or fallback participation rows available.')}</div>`}${rowsHtml ? `<div class="driver-note">${escapeHtml(note)}</div>` : ''}</div>`;
}

function renderGateWaterfallSection(options = {}) {
  const rowsHtml = String(options.rowsHtml || '').trim();
  const emptyNote = String(options.emptyNote || '').trim();
  if (!rowsHtml && !emptyNote) return '';
  return `<div class="waterfall-section"><div class="waterfall-title">Gate Stage Pass/Fail Waterfall</div>${rowsHtml || `<div class="driver-note">${escapeHtml(emptyNote)}</div>`}</div>`;
}

if (typeof window !== 'undefined' && typeof window.markPanelHelperAsset === 'function') {
  window.markPanelHelperAsset('analysis_section', 'loaded');
}
