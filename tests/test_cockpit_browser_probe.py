from pathlib import Path


def test_cockpit_browser_probe_uses_live_frame_document() -> None:
    text = Path("web/cockpit_browser_probe.html").read_text(encoding="utf-8")

    assert "const frameWin = () => iframe.contentWindow;" in text
    assert "const frameDoc = () => iframe.contentDocument;" in text
    assert "await waitFor(() => frameWin() && frameDoc());" in text
    assert "const waitForCardReady = async (slot, label = 'card_runtime_wait_timeout') => {" in text
    assert "frameDoc().getElementById('board_mode_cockpit_btn')" in text
    assert "const currentDoc = frameDoc();" in text
    assert "collectProbe(win, frameDoc(), 'primary', 'baseline')" in text
    assert "const rail = card ? card.querySelector('.cockpit-chart-study-rail') : null;" in text
    assert "pageScrollY: Math.round(Number(win.scrollY || win.pageYOffset || 0))" in text
    assert "cardScrollTop: card ? Math.round(Number(card.scrollTop || 0)) : 0" in text
    assert "railScrollTop: rail ? Math.round(Number(rail.scrollTop || 0)) : 0" in text
    assert "managerState: currentDoc ? String(currentDoc.documentElement.getAttribute('data-cockpit-chart-manager') || '') : ''" in text
    assert "await waitForStage('board_mode_runtime_wait', () => typeof frameWin().setLiveBoardModeTab === 'function', 6000, 120);" in text
    assert "renderOwner: card ? String(card.dataset.cockpitRenderOwner || '') : ''" in text
    assert "prototypeState: card ? String(card.dataset.cockpitPrototypeState || '') : ''" in text
    assert "stackPrototypeState: renderStack ? String(renderStack.dataset.cockpitPrototypeState || '') : ''" in text
    assert "canvasWrapFound: !!canvasWrap" in text
    assert "canvasFound: !!canvas" in text
    assert "const secondarySlots = ['index', 'stock']" in text
    assert "log('secondary_slots', secondarySlots.join(',') || 'none');" in text
    assert "await waitForCardReady('primary', 'primary_restore_runtime_wait');" in text
    assert "await waitForCardReady(slot, `${slot}_restore_runtime_wait`);" in text
    assert "const restoreSnapshots = snapshots.filter((snap) => /_restored$/.test(String(snap.label || '')));" in text
    assert "pageScrollStable," in text
