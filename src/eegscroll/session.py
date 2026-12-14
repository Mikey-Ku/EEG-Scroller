"""Record one session: browser and EEG on one clock, then save it."""

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from eegscroll.browser import REELS_URL, ReelWatcher
from eegscroll.clock import now
from eegscroll.couch.blinks import load_calibration
from eegscroll.couch.gestures import GestureControl
from eegscroll.data import (
    CHANNELS,
    SESSIONS_DIR,
    SFREQ,
    Recording,
    Session,
    save_session,
)
from eegscroll.eeg_sources import make_source
from eegscroll.fit_check import wait_for_fit


def record_session(
    eeg_kind: str = "sim",
    url: str = REELS_URL,
    root: Path = SESSIONS_DIR,
    notes: str = "",
    scroll_after: float | None = None,
    max_reels: int | None = None,
    control: str | None = None,
    fit_check: bool = True,
    tv: bool = False,
    jaw_sensitivity: float = 1.0,
    on_start=None,
) -> Path:
    """Run until q / window closed / max_reels; save; return folder.

    scroll_after: seconds before the program scrolls on by itself
    (timer stand-in for the EEG model). None = the viewer scrolls.
    control: "gestures" = headset gestures drive Reels (couch mode).
    tv: full-screen browser with headset status and command toasts.
    jaw_sensitivity: >1 makes the jaw hold easier to trigger.
    on_start(watcher): called right before the browser opens (gesture_test cues).
    fit_check: with a real Muse, wait for AF7/AF8 to settle first.
    """
    session_id = new_session_id()

    # Start EEG first; it feeds the fit check and gestures
    eeg = make_source(eeg_kind)
    eeg.start()
    fit = wait_for_fit(eeg) if fit_check and eeg_kind == "muse" else None

    # Who scrolls: viewer, timer, or headset gestures
    decide = (lambda reel, watched: watched >= scroll_after) if scroll_after else None
    if control == "gestures":
        decide = GestureControl(eeg, load_calibration(), jaw_sensitivity)

    # Browser watcher, plus any cue player (gesture_test.py)
    watcher = ReelWatcher(decide, max_reels, tv=tv)
    t_start = now()
    if on_start:
        on_start(watcher)

    # Browser runs here until the session ends
    print(f"Session {session_id}: scroll reels, press q in the browser to stop.")
    try:
        watcher.run(url)
    except KeyboardInterrupt:
        print("Stopped with Ctrl+C.")
    finally:
        # Stop everything, even after errors
        t_end = now()
        eeg.stop()

    # Gather everything into one Session and save it
    eeg_data, eeg_times = eeg.to_arrays()
    couch = {
        "control": control,
        "fit": fit,
        "calibration": (load_calibration() or {}).get("calib_id"),
        "jaw_sensitivity": jaw_sensitivity if control == "gestures" else None,
    }
    return save_recorded(
        session_id, eeg.name, eeg_data, eeg_times, watcher, t_start, t_end,
        url=url, notes=notes, scroll_after=scroll_after, root=root,
        extra_meta=couch, acc=eeg.acc_arrays(),
    )


def new_session_id(name: str = "") -> str:
    """Date-time id, plus a short name if given: 20261119-131505_david-desk."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40]
    return f"{stamp}_{slug}" if slug else stamp


def save_recorded(
    session_id: str,
    eeg_source: str,
    eeg_data: np.ndarray,
    eeg_times: np.ndarray,
    watcher: ReelWatcher,
    t_start: float,
    t_end: float,
    url: str = REELS_URL,
    notes: str = "",
    scroll_after: float | None = None,
    root: Path = SESSIONS_DIR,
    extra_meta: dict | None = None,
    acc: tuple[np.ndarray, np.ndarray] | None = None,
) -> Path:
    """Save one recorded session to root/<id>/ and print a summary.

    extra_meta: more meta.json fields (couch mode); acc: (samples x 3, times).
    """
    keys = watcher.keys_frame()
    meta = {
        "session_id": session_id,
        "eeg_source": eeg_source,
        "sfreq": SFREQ,
        "channels": CHANNELS,
        "url": url,
        "start": t_start,
        "end": t_end,
        "scroll_after": scroll_after,
        **(extra_meta or {}),
        "notes": notes,
    }
    session = Session(
        Recording(session_id, eeg_data, eeg_times),
        watcher.videos_frame(),
        keys,
        meta,
        watcher.auto_scrolls_frame(),
    )

    # Save to data/sessions/<id>/
    out = root / session_id
    save_session(session, out)

    # Couch-mode commands and head motion, for checking false triggers later
    if watcher.commands:
        pd.DataFrame(watcher.commands).to_csv(out / "commands.csv", index=False)
    if acc is not None and acc[1].size:
        xyz, acc_t = acc
        pd.DataFrame({"t": acc_t, "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]}).to_csv(out / "acc.csv", index=False)
    print(
        f"Saved {out}\n  {len(watcher.videos)} reels, {len(keys)} key presses, "
        f"{len(watcher.auto_scrolls)} auto scrolls, {eeg_times.size} EEG samples"
    )
    return out
