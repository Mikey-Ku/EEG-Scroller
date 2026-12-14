"""Instagram Reels in a controlled browser; reports keys and reels."""

import threading
from collections.abc import Callable

import pandas as pd

from eegscroll.clock import now, unix_to_clock_offset
from eegscroll.data import ROOT

REELS_URL = "https://www.instagram.com/reels/"

# Rating keys (also scroll on): k = liked, j = didn't like
RATING_NAMES = {"k": "liked", "j": "didn't like"}

# Saved login, so you sign in only once
PROFILE_DIR = ROOT / ".browser_profile"

# Runs inside every page; reports to Python
WATCHER_JS = r"""
(() => {
  // Only the top page, only once
  if (window.top !== window || window.__eegWatcher) return;
  window.__eegWatcher = true;

  // Precise Unix time in seconds
  const now = () => (performance.timeOrigin + performance.now()) / 1000;

  // Log key presses, ignoring typing in text boxes.
  // Rating keys: k = liked, j = didn't like; both also move to the next reel.
  document.addEventListener('keydown', (e) => {
    const el = e.target;
    const tag = (el.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || el.isContentEditable) return;
    window.eegReport({ type: 'key', t: now(), key: e.key });
    const rating = { k: '\u{1F44D} liked', j: "\u{1F44E} didn't like" }[(e.key || '').toLowerCase()];
    if (rating && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
      e.stopPropagation();
      toast(rating);
      nextReel();
    }
  }, true);

  // Short label so you see the rating counted
  const toast = (text) => {
    let el = document.getElementById('__eegToast');
    if (!el) {
      el = document.createElement('div');
      el.id = '__eegToast';
      el.style.cssText = 'position:fixed;top:20px;left:50%;transform:translateX(-50%);z-index:2147483647;' +
        'font:600 22px system-ui;color:#fff;background:rgba(0,0,0,.7);padding:8px 18px;border-radius:16px;' +
        'pointer-events:none;transition:opacity .3s';
      document.body.appendChild(el);
    }
    el.textContent = text;
    el.style.opacity = 1;
    clearTimeout(el.__timer);
    el.__timer = setTimeout(() => { el.style.opacity = 0; }, 700);
  };

  // Element that scrolls the reels feed
  const scroller = (v) => {
    for (let el = v && v.parentElement; el; el = el.parentElement) {
      const s = getComputedStyle(el).overflowY;
      if ((s === 'auto' || s === 'scroll') && el.scrollHeight > el.clientHeight) return el;
    }
    return document.scrollingElement;
  };

  // Next reel: send the page an ArrowDown; if nothing scrolled, scroll the feed by one screen
  const nextReel = () => {
    const box = scroller(mainVideo());
    const before = box ? box.scrollTop : 0;
    document.dispatchEvent(new KeyboardEvent('keydown',
      { key: 'ArrowDown', code: 'ArrowDown', keyCode: 40, which: 40, bubbles: true }));
    setTimeout(() => {
      if (box && box.scrollTop === before) box.scrollBy({ top: box.clientHeight, behavior: 'smooth' });
    }, 400);
  };

  // How much of a video is on screen
  const visibleArea = (v) => {
    const r = v.getBoundingClientRect();
    const w = Math.max(0, Math.min(r.right, innerWidth) - Math.max(r.left, 0));
    const h = Math.max(0, Math.min(r.bottom, innerHeight) - Math.max(r.top, 0));
    return w * h;
  };

  // Most visible video, playing or not
  const mainVideo = () =>
    [...document.querySelectorAll('video')].sort((a, b) => visibleArea(b) - visibleArea(a))[0] || null;

  // Most visible playing video, or null
  const playingVideo = () => {
    const playing = [...document.querySelectorAll('video')]
      .filter((v) => !v.paused && !v.ended && v.readyState > 2);
    playing.sort((a, b) => visibleArea(b) - visibleArea(a));
    return playing[0] || null;
  };

  // Video element identity: stable id plus its source
  let nextId = 0;
  const elemKey = (v) => {
    if (!v.dataset.eegId) v.dataset.eegId = String(nextId++);
    return v.dataset.eegId + '|' + v.currentSrc;
  };

  // Reel identity: Instagram's reel code in the URL, else the video element
  const reelKey = (v) => {
    const m = location.pathname.match(/^\/reels?\/([^/]+)\/?$/);
    return m ? m[1] : (v ? elemKey(v) : null);
  };

  // Best effort caption: longest text on screen right now
  const onScreen = (el) => {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && r.bottom > 0 && r.top < innerHeight;
  };
  const caption = () => {
    const texts = [...document.querySelectorAll('span, h1')]
      .filter(onScreen).map((s) => s.innerText.trim()).filter((t) => t.length > 12 && t.length < 500);
    return texts.sort((a, b) => b.length - a.length)[0] || '';
  };

  // Report a reel start; duration null if its video never played
  let currentKey = null, pending = null, lastElem = null;
  const flush = (duration) => {
    window.eegReport({ type: 'video', t: pending.t, id: pending.id, duration, caption: caption() });
    pending = null;
  };

  // Every 100 ms: which reel is on screen now?
  setInterval(() => {
    const v = playingVideo();
    const key = reelKey(v);
    if (key === null) return;

    // New reel: close the old one, remember when this one began
    if (key !== currentKey) {
      if (pending) flush(null);
      currentKey = key;
      pending = { t: now(), id: key, prev: lastElem };
    }
    if (v) lastElem = elemKey(v);
    if (!pending) return;

    // Length must come from this reel's own video, not the last one still playing
    if (v && elemKey(v) !== pending.prev && isFinite(v.duration) && v.duration > 0) {
      flush(v.duration);
    } else if (now() - pending.t > 3) {
      flush(null);
    }
  }, 100);
})();
"""


# TV overlay: headset status dot plus a big toast per command
HUD_JS = r"""
(() => {
  if (window.top !== window || window.__hud) return;
  const box = document.createElement('div');
  box.style.cssText = 'position:fixed;top:16px;right:16px;z-index:2147483647;font:600 18px system-ui;' +
    'color:#fff;background:rgba(0,0,0,.55);padding:8px 14px;border-radius:20px;pointer-events:none;display:none';
  const toast = document.createElement('div');
  toast.style.cssText = 'position:fixed;left:50%;top:45%;transform:translate(-50%,-50%);z-index:2147483647;' +
    'font:700 64px system-ui;color:#fff;background:rgba(0,0,0,.6);padding:20px 40px;border-radius:24px;' +
    'opacity:0;transition:opacity .25s;pointer-events:none';
  const colors = { 'ok': '#3c3', 'check fit': '#f90', 'no signal': '#e33' };
  let timer = null;

  // Most visible video, playing or paused
  const mainVideo = () => {
    const area = (v) => { const r = v.getBoundingClientRect();
      return Math.max(0, Math.min(r.bottom, innerHeight) - Math.max(r.top, 0)) * Math.max(0, Math.min(r.right, innerWidth) - Math.max(r.left, 0)); };
    return [...document.querySelectorAll('video')].sort((a, b) => area(b) - area(a))[0] || null;
  };

  window.__hud = {
    status: (s) => { box.style.display = ''; box.innerHTML = '<span style="color:' + (colors[s] || '#ccc') + '">&#9679;</span> headset ' + s; },
    toast: (text) => { toast.textContent = text; toast.style.opacity = 1;
      clearTimeout(timer); timer = setTimeout(() => { toast.style.opacity = 0; }, 900); },
    togglePause: () => { const v = mainVideo(); if (!v) return 'none';
      if (v.paused) { v.play(); return 'play'; } v.pause(); return 'pause'; },

    // Click the biggest heart beside the main video (comment hearts are smaller)
    like: () => { const v = mainVideo(); if (!v) return 'none';
      const r = v.getBoundingClientRect();
      const beside = (el) => { const b = el.getBoundingClientRect(); return b.width > 0 && b.bottom > r.top && b.top < r.bottom; };
      const heart = [...document.querySelectorAll('svg[aria-label="Like"], svg[aria-label="Unlike"]')].filter(beside)
        .sort((a, b) => b.getBoundingClientRect().width - a.getBoundingClientRect().width)[0];
      if (!heart) return 'no like button';
      if (heart.getAttribute('aria-label') === 'Unlike') return 'liked';
      (heart.closest('[role="button"], button') || heart.parentElement).click();
      return 'like'; },
  };
  const mount = () => document.body.append(box, toast);
  document.body ? mount() : addEventListener('DOMContentLoaded', mount);
})();
"""

# What each command does and the toast it shows
TOASTS = {
    "next": "\u23ed Next",
    "prev": "\u23ee Back",
    "play": "\u25b6 Play",
    "pause": "\u23f8 Pause",
    "like": "\u2665 Like",
    "liked": "\u2665 Already liked",
}


class ReelWatcher:
    """Opens Reels, collects key presses and reel starts.

    decide(reel, watched_s) -> True makes the watcher scroll on;
    this is where the EEG model plugs in later. None = scroll by hand.
    decide may also return "next", "prev", "pause" or "like" (couch mode);
    tv=True opens full screen with the status/toast overlay.
    """

    def __init__(
        self,
        decide: Callable[[dict, float], bool] | None = None,
        max_reels: int | None = None,
        tv: bool = False,
    ) -> None:
        # Everything logged this session, on the shared clock
        self.keys: list[dict] = []
        self.videos: list[dict] = []
        self.auto_scrolls: list[dict] = []
        self.commands: list[dict] = []

        # Who scrolls, when to stop, how to show it
        self.decide = decide
        self.max_reels = max_reels
        self.stop = threading.Event()
        self.tv = tv

        # Browser time -> shared clock; last reel left; status on screen
        self._offset = unix_to_clock_offset()
        self._left: dict | None = None
        self._shown_status: str | None = None

    def handle(self, event: dict) -> None:
        """One event from WATCHER_JS (Playwright here, or the app's embedded view)."""
        # Browser Unix time -> shared clock time
        t = event["t"] + self._offset
        if event["type"] == "key":
            self.keys.append({"t": t, "key": event["key"]})
            if event["key"] in ("q", "Q"):
                self.stop.set()
            rating = RATING_NAMES.get(str(event["key"]).lower())
            if rating:
                print(f"    rated: {rating}")
        elif event["type"] == "video":
            # Duration is None when the reel's video never played (ad, photo, stall)
            duration = event["duration"]
            self.videos.append(
                {"t": t, "video_id": event["id"], "duration": duration, "caption": event.get("caption", "")}
            )
            print(f"  reel {len(self.videos)}: " + (f"{duration:.1f} s" if duration is not None else "no video played"))

            # Enough reels scrolled away: end the session
            if self.max_reels and len(self.videos) > self.max_reels:
                self.stop.set()

    def _maybe_auto_scroll(self, page) -> None:
        """Ask decide() whether to leave the current reel."""
        if self.decide is None or not self.videos:
            return
        reel = self.videos[-1]
        if reel is self._left:
            return  # already scrolled; waiting for the next reel to appear

        # True means "next"; couch mode can also say prev/pause/like
        watched = now() - reel["t"]
        action = self.decide(reel, watched)
        if action is True:
            action = "next"
        if not action:
            return

        # Arrow keys scroll, so the page logs them like human presses
        if action == "next":
            page.keyboard.press("ArrowDown")
            self._left = reel
            self.auto_scrolls.append({"t": now(), "video_id": reel["video_id"], "watched": watched})
        elif action == "prev":
            page.keyboard.press("ArrowUp")  # no _left: on the first reel nothing changes
        elif action == "pause":
            action = page.evaluate("window.__hud ? window.__hud.togglePause() : 'none'")
        elif action == "like":
            action = page.evaluate("window.__hud ? window.__hud.like() : 'none'")
        self.commands.append({"t": now(), "video_id": reel["video_id"], "action": action})
        print(f"  command: {action}")
        if self.tv:
            page.evaluate("(t) => window.__hud && window.__hud.toast(t)", TOASTS.get(action, action))

    def _show_status(self, page) -> None:
        """Push the headset status to the overlay when it changes."""
        status = getattr(self.decide, "status", None)
        if self.tv and status and status != self._shown_status:
            page.evaluate("(s) => window.__hud && window.__hud.status(s)", status)
            self._shown_status = status

    def run(self, url: str = REELS_URL) -> None:
        """Block until q is pressed or the window closes."""
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            # Use installed Chrome with a saved profile
            context = p.chromium.launch_persistent_context(
                str(PROFILE_DIR),
                channel="chrome",
                headless=False,
                viewport=None,
                args=["--autoplay-policy=no-user-gesture-required"] + (["--start-fullscreen"] if self.tv else []),
            )

            # Connect page script to Python, then open Reels
            context.expose_function("eegReport", self.handle)
            context.add_init_script(WATCHER_JS)
            context.add_init_script(HUD_JS)  # overlay stays hidden unless used
            page = context.pages[0] if context.pages else context.new_page()
            page.goto(url)

            # Short waits let Playwright deliver page events
            try:
                while not self.stop.is_set() and not page.is_closed():
                    page.wait_for_timeout(100)
                    self._maybe_auto_scroll(page)
                    self._show_status(page)
            except PlaywrightError:
                pass  # window closed by the user
            finally:
                try:
                    context.close()
                except PlaywrightError:
                    pass

    def keys_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.keys, columns=["t", "key"])

    def videos_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.videos, columns=["t", "video_id", "duration", "caption"])

    def auto_scrolls_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.auto_scrolls, columns=["t", "video_id", "watched"])
