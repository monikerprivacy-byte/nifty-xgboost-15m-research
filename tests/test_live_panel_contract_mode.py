from pathlib import Path


def test_live_panel_has_contract_first_desk_mode() -> None:
    text = Path("web/live_panel.html").read_text(encoding="utf-8")

    assert "board_mode_contract_btn" in text
    assert "board_mode_contract" in text
    assert "live_board_contract_shell" in text
    assert "onclick=\"setLiveBoardModeTab('contract')\"" in text
    assert "contract-mode-active" in text
    assert "const CONTRACT_PANEL_TAB_KEY = 'lg_contract_panel_tab';" in text
    assert "const CONTRACT_PANEL_SYMBOL_KEY = 'lg_contract_panel_symbol';" in text
    assert "function normalizeContractPanelTab(rawValue) {" in text
    assert "function setContractPanelTab(rawValue) {" in text
    assert "function setContractPanelSymbol(rawValue) {" in text
    assert "window.setContractPanelTab = setContractPanelTab;" in text
    assert "window.setContractPanelSymbol = setContractPanelSymbol;" in text
    assert "{ key: 'contract_desk', label: 'Fresh Desk', mode: 'contract', tab: null, ids: ['live_board_contract_shell'] }" in text
    assert "else if (mode === 'contract') setLiveBoardModeTab('contract');" in text
    assert "runPanelRenderStage('contract_first_desk', () => renderContractFirstDesk(s, displayRows));" in text
    assert "function renderContractFirstDesk(stateObj, renderRows) {" in text
    assert "analyst_desk_toggle_btn" in text
    assert "function turnAnalystDeskOff() {" in text
    assert "live_meta_refresh_auto_enabled: false" in text
    assert "provider_rate_limit_relief_enabled: true" in text
    assert "Fresh Contract Desk" in text
    assert "Contract-First Buyer Surface" in text
    assert "What To Do Now" in text
    assert "Action Now" in text
    assert "Next Step" in text
    assert "Board State" in text
    assert "contract-panel-frame--terminal" in text
    assert "contract-panel-desk-grid" in text
    assert "contract-panel-desk-main" in text
    assert "contract-panel-desk-side" in text
    assert "Desk" in text
    assert "Structure" in text
    assert "Execution" in text
    assert "Barrier Map" in text
    assert "Path Envelope" in text
    assert "Mechanics Map" in text
    assert "Execution Strip" in text
    assert "Execution Friction" in text
    assert "soft_risk_advisory" in text
    assert "suggested_size_mult" in text
    assert "Soft Risk Tier" in text
    assert "Suggested Size" in text
    assert "Selected Strike + Targets" in text
    assert "Target 1.2x" in text
    assert "Target 1.5x" in text
    assert "Target 2.0x" in text
    assert "Model SL" in text
    assert "Strike / SL" in text
    assert "priorityContractPanelSymbols" in text
    assert "'BANKNIFTY'" in text
    assert "operator_nest" in text
    assert "buildFallbackOperatorNest" in text
    assert "frontend_row_field_fallback_not_runtime_operator_nest" in text
    assert "Operator Nest" in text
    assert "Day Bias" in text
    assert "Primary Scenario" in text
    assert "Counter Scenario" in text
    assert "Action" in text
    assert "Entry / Invalidation" in text
    assert "Liq Targets" in text
    assert "Support Ladder" in text
    assert "Resistance Ladder" in text
    assert "Probability Note" in text
    assert "Market Structure Ladder" in text
    assert "Accuracy Hints" in text
    assert "Side Weakness" in text
    assert "Underlying Authority" in text
    assert "Confidence Shift" in text
    assert "Penalty / Cap" in text
    assert "Underlying-first rerank is active." in text
    assert "Lower Support Anchor" in text
    assert "Bounce Memory" in text
    assert "Anchor Strength" in text
    assert "Anchor Break Risk" in text
    assert "Vacuum Above Support" in text
    assert "Support Reclaim Edge" in text
    assert "Support Break Risk" in text
    assert "Demand Bounce Power" in text
    assert "Vacuum Zone Edge" in text
    assert "Zone No Power" in text
    assert "PE Formula" in text
    assert "sourceTruthTier" in text
