from pathlib import Path


def test_live_panel_uses_signal_block_wording_for_index_readiness() -> None:
    text = Path("web/live_panel.html").read_text(encoding="utf-8")

    assert "Issue Feed" in text
    assert "core signal block" in text
    assert "risk not cleared" in text
    assert "core gate fail" not in text
    assert "risk gate pending" not in text
