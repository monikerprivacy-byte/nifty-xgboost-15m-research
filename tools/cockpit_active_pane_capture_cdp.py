#!/usr/bin/env python3
import argparse
import base64
import json
import urllib.parse
import urllib.request
from pathlib import Path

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
  for (let i = 0; i < 240; i += 1) {
    if (document.getElementById('board_mode_cockpit_btn')) break;
    await wait(200);
  }
  if (typeof window.setLiveBoardModeTab === 'function') {
    window.setLiveBoardModeTab('cockpit');
  } else {
    document.getElementById('board_mode_cockpit_btn')?.click();
  }
  const pane = () => document.querySelector('#board_mode_cockpit.active');
  const card = (slot) => pane()?.querySelector(`.cockpit-chart-card[data-cockpit-chart-slot="${slot}"]`) || null;
  for (let i = 0; i < 240; i += 1) {
    if (card('primary') && card('index')) break;
    await wait(200);
  }
  pane()?.scrollIntoView({ block: 'start' });
  await wait(800);

  const paneRect = pane()?.getBoundingClientRect();
  const collect = (slot) => {
    const el = card(slot);
    const wrap = el?.querySelector('.cockpit-chart-svg-wrap');
    const canvasWrap = el?.querySelector('.cockpit-chart-canvas-wrap');
    const cardRect = el?.getBoundingClientRect();
    const wrapRect = wrap?.getBoundingClientRect();
    const canvasRect = canvasWrap?.getBoundingClientRect();
    return {
      slot,
      found: !!el,
      title: textOf(el?.querySelector('.cockpit-chart-title')),
      cardWidth: cardRect ? Math.round(cardRect.width) : 0,
      cardHeight: cardRect ? Math.round(cardRect.height) : 0,
      wrapWidth: wrapRect ? Math.round(wrapRect.width) : 0,
      wrapHeight: wrapRect ? Math.round(wrapRect.height) : 0,
      wrapRatio: wrapRect && wrapRect.height ? Number((wrapRect.width / wrapRect.height).toFixed(3)) : 0,
      canvasWidth: canvasRect ? Math.round(canvasRect.width) : 0,
      canvasHeight: canvasRect ? Math.round(canvasRect.height) : 0,
      canvasReady: !!el?.querySelector('.js-cockpit-chart-render-stack.is-canvas-ready'),
      emptyText: textOf(el?.querySelector('.cockpit-chart-empty')),
      noteText: textOf(el?.querySelector('.cockpit-chart-study-note')),
      display: el ? getComputedStyle(el).display : '',
    };
  };
  return {
    viewportWidth: window.innerWidth,
    viewportHeight: window.innerHeight,
    fullscreenSlot: String(window.cockpitChartFullscreenSlot || ''),
    bodyFullscreen: document.body.classList.contains('cockpit-chart-fullscreen-active'),
    paneRect: paneRect ? {
      x: Math.max(0, Math.floor(paneRect.left)),
      y: Math.max(0, Math.floor(paneRect.top)),
      width: Math.ceil(paneRect.width),
      height: Math.ceil(Math.min(paneRect.height, window.innerHeight - 20)),
    } : null,
    cards: [collect('primary'), collect('index'), collect('stock')],
  };
})()
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cdp-base", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    target = ensure_target(args.cdp_base, args.url)
    client = CDPClient(target["webSocketDebuggerUrl"])
    try:
        client.call("Page.enable")
        client.call("Runtime.enable")
        client.call("Page.navigate", {"url": args.url})
        eval_result = client.call(
            "Runtime.evaluate",
            {
                "expression": INSPECT_JS,
                "awaitPromise": True,
                "returnByValue": True,
            },
        )
        payload = eval_result.get("result", {}).get("value")
        print(json.dumps(payload, indent=2))
        pane_rect = (payload or {}).get("paneRect") or {}
        out_path = Path(args.out)
        if pane_rect.get("width", 0) > 0 and pane_rect.get("height", 0) > 0:
            screenshot = client.call(
                "Page.captureScreenshot",
                {
                    "format": "png",
                    "clip": {
                        "x": pane_rect["x"],
                        "y": pane_rect["y"],
                        "width": pane_rect["width"],
                        "height": pane_rect["height"],
                        "scale": 1,
                    },
                },
            )
            out_path.write_bytes(base64.b64decode(screenshot["data"]))
            print(str(out_path))
    finally:
        client.close()


if __name__ == "__main__":
    main()
