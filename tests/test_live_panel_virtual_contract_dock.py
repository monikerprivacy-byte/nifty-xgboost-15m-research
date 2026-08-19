from pathlib import Path


def test_virtual_trade_desk_reads_prediction_contract_language() -> None:
    helper_text = Path("web/live_panel_runtime_helpers.js").read_text(encoding="utf-8")

    assert "function virtualContractPolicyTone(rawValue) {" in helper_text
    assert "function virtualContractGateTone(rawValue) {" in helper_text
    assert "function virtualContractPolicyRank(rawValue) {" in helper_text
    assert "function readVirtualDeskPredictionContractMeta(row) {" in helper_text
    assert "prediction_contract_publish_grade" in helper_text
    assert "target_confidence_1p5x_pct" in helper_text
    assert "entry_option_max_pay" in helper_text
    assert "auto_virtual_trade_class" in helper_text
    assert "auto_virtual_positions" in helper_text
    assert "readAutoVirtualDeskMeta" in helper_text
    assert "Auto Virtual Contract Rail" in helper_text
    assert "Auto Virtual Position" in helper_text
    assert "Prediction Contract" in helper_text
    assert "Publish / Gate" in helper_text
    assert "1.3x Policy" in helper_text
    assert "1.5x Primary" in helper_text
    assert "2.0x Runner" in helper_text
    assert "Fair / Max Pay" in helper_text
    assert "auto-virtual uses an isolated prediction_contract lane and does not touch the main positions ledger." in helper_text
    assert "Prediction-contract auto lane is isolated from manual/live positions and only audits buyer-style path execution." in helper_text
