#!/usr/bin/env python3
import argparse
import json
import sys
import time
import urllib.parse
import urllib.request

import websocket


def http_json(url: str):
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


class CDPClient:
    def __init__(self, ws_url: str):
        self.ws = websocket.create_connection(ws_url, timeout=60)
        self.next_id = 1

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass

    def call(self, method: str, params=None):
        msg_id = self.next_id
        self.next_id += 1
        payload = {"id": msg_id, "method": method, "params": params or {}}
        self.ws.send(json.dumps(payload))
        while True:
            raw = self.ws.recv()
            msg = json.loads(raw)
            if msg.get("id") != msg_id:
                continue
            if "error" in msg:
                raise RuntimeError(f"CDP {method} failed: {msg['error']}")
            return msg.get("result", {})


def ensure_target(base_url: str, target_url: str):
    targets = http_json(f"{base_url}/json")
    first_page = None
    for target in targets:
        if target.get("type") != "page":
            continue
        if first_page is None:
            first_page = target
        url = str(target.get("url") or "")
        if url.startswith(target_url):
            return target
    new_url = f"{base_url}/json/new?{urllib.parse.quote(target_url, safe='')}"
    try:
        return http_json(new_url)
    except Exception:
        targets = http_json(f"{base_url}/json")
        for target in targets:
            if target.get("type") != "page":
                continue
            url = str(target.get("url") or "")
            if url.startswith(target_url):
                return target
            if first_page is None:
                first_page = target
        if first_page is not None:
            return first_page
        raise RuntimeError("unable_to_create_target")


PROBE_JS = r"""
(async () => {
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const textOf = (el) => String((el && (el.textContent || el.innerText)) || '').replace(/\s+/g, ' ').trim();
  const fatalErrors = () => Array.isArray(window.__panelFatalErrors) ? window.__panelFatalErrors.slice(-8) : [];
  const chartErrors = () => {
    const out = [];
    try {
      const compact = (window.last && window.last.live_health && Array.isArray(window.last.live_health.error_tail))
        ? window.last.live_health.error_tail.slice(-8)
        : [];
      compact.forEach((item) => out.push(String(item || '').trim()));
    } catch (_) {}
    return out.filter(Boolean);
  };
  const waitFor = async (fn, label, timeoutMs = 40000, stepMs = 150) => {
    const start = Date.now();
    while ((Date.now() - start) <= timeoutMs) {
      try {
        const value = fn();
        if (value) return value;
      } catch (_) {}
      await wait(stepMs);
    }
    throw new Error(`wait_timeout:${label}`);
  };
  const findChartCard = (slot) => {
    const host = document.getElementById('cockpit_chart_fullscreen_host');
    const hostCard = host ? host.querySelector(`.cockpit-chart-card[data-cockpit-chart-slot="${slot}"]`) : null;
    return hostCard || document.querySelector(`.cockpit-chart-card[data-cockpit-chart-slot="${slot}"]`);
  };
  const clickButton = async (slot, label) => {
    const card = findChartCard(slot);
    if (!card) throw new Error(`missing_card:${slot}`);
    const button = Array.from(card.querySelectorAll('button')).find((el) => textOf(el) === label);
    if (!button) throw new Error(`missing_button:${slot}:${label}`);
    button.click();
    await wait(900);
    return true;
  };
  const collect = (slot, label) => {
    const host = document.getElementById('cockpit_chart_fullscreen_host');
    const card = findChartCard(slot);
    const wrap = card ? card.querySelector('.cockpit-chart-svg-wrap') : null;
    const svg = wrap ? wrap.querySelector('svg') : null;
    const hover = card ? card.querySelector('.cockpit-chart-hover-box') : null;
    const empty = card ? card.querySelector('.cockpit-chart-empty') : null;
    const detached = card ? card.querySelector('.cockpit-chart-detached-note') : null;
    const rect = wrap ? wrap.getBoundingClientRect() : null;
    const svgRect = svg ? svg.getBoundingClientRect() : null;
    const full = document.fullscreenElement;
    return {
      label,
      slot,
      readyState: document.readyState,
      boardMode: document.getElementById('board_mode_cockpit')?.classList.contains('active') ? 'cockpit' : 'other',
      fullscreenSlot: String(window.cockpitChartFullscreenSlot || ''),
      fullscreenHostActive: !!(host && host.classList.contains('active')),
      browserFullscreenTag: full ? full.tagName : '',
      browserFullscreenClass: !!document.body.classList.contains('cockpit-chart-fullscreen-active'),
      cardFound: !!card,
      wrapFound: !!wrap,
      svgFound: !!svg,
      hoverFound: !!hover,
      emptyText: textOf(empty),
      detachedText: textOf(detached),
      wrapWidth: rect ? Math.round(rect.width) : 0,
      wrapHeight: rect ? Math.round(rect.height) : 0,
      svgWidth: svgRect ? Math.round(svgRect.width) : 0,
      svgHeight: svgRect ? Math.round(svgRect.height) : 0,
      buttonLabels: card ? Array.from(card.querySelectorAll('.cockpit-chart-toolbar-group button')).map((el) => textOf(el)) : [],
      headerText: card ? textOf(card.querySelector('.cockpit-chart-head')) : '',
      noteText: card ? textOf(card.querySelector('.cockpit-chart-study-note')) : '',
      legendText: card ? textOf(card.querySelector('.cockpit-chart-legend')) : '',
      fatalErrors: fatalErrors(),
      runtimeErrors: chartErrors(),
    };
  };
  const collectSlots = (label) => ({
    label,
    primary: collect('primary', `${label}:primary`),
    index: collect('index', `${label}:index`),
    stock: collect('stock', `${label}:stock`),
  });

  await waitFor(() => document.getElementById('board_mode_cockpit_btn'), 'cockpit_button');
  if (typeof window.setLiveBoardModeTab === 'function') {
    window.setLiveBoardModeTab('cockpit');
  } else {
    document.getElementById('board_mode_cockpit_btn').click();
  }
  await wait(600);
  await waitFor(() => findChartCard('primary'), 'primary_card');
  await waitFor(() => {
    const card = findChartCard('primary');
    return card && card.querySelector('svg');
  }, 'primary_svg', 45000, 200);
  await waitFor(() => {
    const indexCard = findChartCard('index');
    const stockCard = findChartCard('stock');
    return indexCard && stockCard && indexCard.querySelector('svg') && stockCard.querySelector('svg');
  }, 'secondary_svgs', 45000, 200);

  const shots = [];
  shots.push(collectSlots('baseline'));

  if (typeof window.setCockpitChartFullscreen === 'function') {
    window.clearCockpitChartFullscreen?.();
    await wait(1400);
    shots.push(collectSlots('after_fullscreen_clear'));
  }

  await clickButton('primary', '15m');
  shots.push(collectSlots('after_tf_15m'));

  await clickButton('primary', '2D');
  shots.push(collectSlots('after_window_2d'));

  await clickButton('primary', 'Session');
  shots.push(collectSlots('after_window_session'));

  await clickButton('primary', 'Premium');
  shots.push(collectSlots('after_view_premium'));

  await clickButton('primary', 'Structure');
  shots.push(collectSlots('after_view_structure'));

  await clickButton('primary', 'Compare');
  shots.push(collectSlots('after_view_compare'));

  const slotOk = (shot) => (
    shot.cardFound &&
    shot.wrapFound &&
    shot.svgFound &&
    shot.wrapWidth >= (shot.slot === 'primary' ? 700 : 380) &&
    shot.wrapHeight >= (shot.slot === 'primary' ? 420 : 320) &&
    shot.svgWidth >= (shot.slot === 'primary' ? 700 : 380) &&
    shot.svgHeight >= (shot.slot === 'primary' ? 420 : 320) &&
    !shot.emptyText &&
    !shot.detachedText &&
    ((shot.wrapWidth / Math.max(1, shot.wrapHeight)) <= (shot.slot === 'primary' ? 1.9 : 2.15))
  );

  return {
    ok: shots.every((group) => (
      slotOk(group.primary) &&
      slotOk(group.index) &&
      slotOk(group.stock)
    )),
    shots,
  };
})()
"""

PREPARE_FULLSCREEN_CLICK_JS = r"""
(async () => {
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const textOf = (el) => String((el && (el.textContent || el.innerText)) || '').replace(/\s+/g, ' ').trim();
  const waitFor = async (fn, label, timeoutMs = 40000, stepMs = 150) => {
    const start = Date.now();
    while ((Date.now() - start) <= timeoutMs) {
      try {
        const value = fn();
        if (value) return value;
      } catch (_) {}
      await wait(stepMs);
    }
    throw new Error(`wait_timeout:${label}`);
  };
  const findChartCard = (slot) => document.querySelector(`.cockpit-chart-card[data-cockpit-chart-slot="${slot}"]`);
  await waitFor(() => document.getElementById('board_mode_cockpit_btn'), 'cockpit_button');
  if (typeof window.setLiveBoardModeTab === 'function') {
    window.setLiveBoardModeTab('cockpit');
  } else {
    document.getElementById('board_mode_cockpit_btn').click();
  }
  await wait(600);
  await waitFor(() => findChartCard('primary'), 'primary_card');
  await waitFor(() => {
    const card = findChartCard('primary');
    return card && card.querySelector('svg');
  }, 'primary_svg', 45000, 200);
  const card = findChartCard('primary');
  const button = Array.from(card.querySelectorAll('button')).find((el) => textOf(el) === 'Full Screen');
  if (!button) {
    throw new Error('missing_button:primary:Full Screen');
  }
  const rect = button.getBoundingClientRect();
  return {
    x: rect.left + (rect.width / 2),
    y: rect.top + (rect.height / 2),
    width: rect.width,
    height: rect.height,
    viewportW: window.innerWidth,
    viewportH: window.innerHeight,
  };
})()
"""

FULLSCREEN_STATE_JS = r"""
(() => {
  const host = document.getElementById('cockpit_chart_fullscreen_host');
  const full = document.fullscreenElement;
  return {
    tag: full ? String(full.tagName || '') : '',
    id: full ? String(full.id || '') : '',
    className: full ? String(full.className || '') : '',
    hostActive: !!(host && host.classList.contains('active')),
    bodyClass: !!document.body.classList.contains('cockpit-chart-fullscreen-active'),
    viewportW: window.innerWidth,
    viewportH: window.innerHeight,
  };
})()
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cdp-base", default="http://127.0.0.1:9222")
    parser.add_argument("--url", default="http://127.0.0.1:8900/")
    parser.add_argument("--out", default="/tmp/cockpit_probe_result.json")
    args = parser.parse_args()

    target = ensure_target(args.cdp_base, args.url)
    ws_url = str(target.get("webSocketDebuggerUrl") or "").strip()
    if not ws_url:
        raise RuntimeError("missing_websocket_debugger_url")

    client = CDPClient(ws_url)
    try:
      client.call("Page.enable")
      client.call("Runtime.enable")
      client.call("Input.setIgnoreInputEvents", {"ignore": False})
      client.call("Page.bringToFront")
      client.call("Page.navigate", {"url": args.url})
      client.call("Runtime.evaluate", {
          "expression": "document.readyState",
          "returnByValue": True,
      })
      time.sleep(2.0)
      prep = client.call("Runtime.evaluate", {
          "expression": PREPARE_FULLSCREEN_CLICK_JS,
          "awaitPromise": True,
          "returnByValue": True,
      })
      prep_value = prep.get("result", {}).get("value") or {}
      click_x = float(prep_value.get("x") or 0.0)
      click_y = float(prep_value.get("y") or 0.0)
      if click_x > 0 and click_y > 0:
          client.call("Input.dispatchMouseEvent", {
              "type": "mouseMoved",
              "x": click_x,
              "y": click_y,
              "button": "left",
          })
          client.call("Input.dispatchMouseEvent", {
              "type": "mousePressed",
              "x": click_x,
              "y": click_y,
              "button": "left",
              "clickCount": 1,
          })
          client.call("Input.dispatchMouseEvent", {
              "type": "mouseReleased",
              "x": click_x,
              "y": click_y,
              "button": "left",
              "clickCount": 1,
          })
          time.sleep(1.2)
      fullscreen_state = client.call("Runtime.evaluate", {
          "expression": FULLSCREEN_STATE_JS,
          "returnByValue": True,
      }).get("result", {}).get("value")
      result = client.call("Runtime.evaluate", {
          "expression": PROBE_JS,
          "awaitPromise": True,
          "returnByValue": True,
      })
      value = result.get("result", {}).get("value")
      if isinstance(value, dict):
          value["user_gesture_fullscreen"] = fullscreen_state
          value["fullscreen_click_probe"] = prep_value
      with open(args.out, "w", encoding="utf-8") as fh:
          json.dump(value, fh, indent=2, ensure_ascii=True)
      print(json.dumps(value, indent=2, ensure_ascii=True))
    finally:
      client.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        raise
