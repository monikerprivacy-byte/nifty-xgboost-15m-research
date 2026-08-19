from pathlib import Path


def test_contract_panel_has_prediction_contract_replay_dock() -> None:
    text = Path("web/live_panel.html").read_text(encoding="utf-8")

    assert "function contractReplayTsMs(rawValue) {" in text
    assert "function formatContractReplayTs(rawValue, bucketSec = 60) {" in text
    assert "function buildContractReplayDockHtml(focusRow, replayMeta = {}, replayContext = {}) {" in text
    assert "requestChartHistory(focusSymbol, replayMinutes, 12000, replayBucketSec, focusSide);" in text
    assert "chartApiHistoryMeta[replayHistoryKey]" in text
    assert "Replay Dock" in text
    assert "Predicted vs Realized" in text
    assert "Replay Readiness" in text
    assert "MAE vs Contract" in text
    assert "MFE so far" in text
    assert "1.3x Probe" in text
    assert "1.5x Primary" in text
    assert "2.0x Runner" in text
    assert "${replayDockHtml}" in text
