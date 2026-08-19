from pathlib import Path


LIVE_PANEL_PATH = Path(__file__).resolve().parents[1] / "web" / "live_panel.html"


def test_chart_lab_separates_signal_and_analysis_confidence_histories() -> None:
    text = LIVE_PANEL_PATH.read_text(encoding="utf-8")

    assert "const analysisConfidenceHistory = {};" in text
    assert "const CHART_HISTORY_CACHE_KEY = 'lg_chart_history_cache_v2';" in text
    assert "loadMap(obj.ac, analysisConfidenceHistory" in text
    assert "ac: trimMap(analysisConfidenceHistory, CHART_CACHE_MAX_POINTS_CONF)" in text
    assert "analysisConfidenceHistory[sym] = [];" in text
    assert "const arr = analysisConfidenceHistory[sym];" in text
    assert "live signal cache" in text
    assert "stale signal cache" in text
