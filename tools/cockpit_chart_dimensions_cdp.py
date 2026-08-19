#!/usr/bin/env python3
import argparse
import json
import urllib.parse
import urllib.request

import websocket


def http_json(url: str):
    with urllib.request.urlopen(url, timeout=20) as resp:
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
        self.ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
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
    for target in targets:
        if target.get("type") != "page":
            continue
        if str(target.get("url") or "").startswith(target_url):
            return target
    try:
        return http_json(f"{base_url}/json/new?{urllib.parse.quote(target_url, safe='')}")
    except Exception:
        targets = http_json(f"{base_url}/json")
        for target in targets:
            if target.get("type") != "page":
                continue
            if str(target.get("url") or "").startswith(target_url):
                return target
        raise RuntimeError("unable_to_create_target")


INSPECT_JS = r"""
(async () => {
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const textOf = (el) => String((el && (el.textContent || el.innerText)) || '').replace(/\s+/g, ' ').trim();
  const card = (slot) => document.querySelector(`.cockpit-chart-card[data-cockpit-chart-slot="${slot}"]`);

  for (let i = 0; i < 160; i += 1) {
    if (document.getElementById('board_mode_cockpit_btn')) break;
    await wait(250);
  }
  if (typeof window.setLiveBoardModeTab === 'function') {
    window.setLiveBoardModeTab('cockpit');
  } else {
    document.getElementById('board_mode_cockpit_btn')?.click();
  }
  for (let i = 0; i < 200; i += 1) {
    if (card('primary') && card('index') && card('stock')) break;
    await wait(250);
  }

  const collect = (slot) => {
    const el = card(slot);
    const wrap = el?.querySelector('.cockpit-chart-svg-wrap');
    const svg = wrap?.querySelector('svg');
    const stack = el?.querySelector('.js-cockpit-chart-render-stack');
    const wrapRect = wrap?.getBoundingClientRect();
    const svgRect = svg?.getBoundingClientRect();
    const cardRect = el?.getBoundingClientRect();
    return {
      slot,
      found: !!el,
      canvasReady: !!stack?.classList.contains('is-canvas-ready'),
      title: textOf(el?.querySelector('.cockpit-chart-title')),
      empty: textOf(el?.querySelector('.cockpit-chart-empty')),
      wrapWidth: wrapRect ? Math.round(wrapRect.width) : 0,
      wrapHeight: wrapRect ? Math.round(wrapRect.height) : 0,
      wrapRatio: wrapRect && wrapRect.height ? Number((wrapRect.width / wrapRect.height).toFixed(3)) : 0,
      svgWidth: svgRect ? Math.round(svgRect.width) : 0,
      svgHeight: svgRect ? Math.round(svgRect.height) : 0,
      cardWidth: cardRect ? Math.round(cardRect.width) : 0,
      cardHeight: cardRect ? Math.round(cardRect.height) : 0,
      toolbarButtons: Array.from(el?.querySelectorAll('.cockpit-chart-toolbar-group button') || []).map(textOf),
      note: textOf(el?.querySelector('.cockpit-chart-study-note')),
    };
  };

  return {
    viewportWidth: window.innerWidth,
    viewportHeight: window.innerHeight,
    fullscreenSlot: String(window.cockpitChartFullscreenSlot || ''),
    bodyFullscreen: document.body.classList.contains('cockpit-chart-fullscreen-active'),
    cards: [collect('primary'), collect('index'), collect('stock')],
  };
})()
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cdp-base", required=True)
    parser.add_argument("--url", required=True)
    args = parser.parse_args()

    target = ensure_target(args.cdp_base, args.url)
    client = CDPClient(target["webSocketDebuggerUrl"])
    try:
        client.call("Page.enable")
        client.call("Runtime.enable")
        client.call("Page.navigate", {"url": args.url})
        result = client.call(
            "Runtime.evaluate",
            {
                "expression": INSPECT_JS,
                "awaitPromise": True,
                "returnByValue": True,
            },
        )
        print(json.dumps(result.get("result", {}).get("value"), indent=2))
    finally:
        client.close()


if __name__ == "__main__":
    main()
