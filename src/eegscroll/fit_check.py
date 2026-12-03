"""Live headset fit check: wait until AF7/AF8 read clean signal (before recording).

Dry Muse electrodes need a few minutes to settle. Before that
the signal sits at the ±1000 µV rail and nothing is usable.
"""

import time

import numpy as np

from eegscroll.clean import BRAIN, FLAT_UV, LOOSE_UV, bandpass
from eegscroll.data import CHANNELS, SFREQ
from eegscroll.eeg_sources import EEGSource

# Spread is judged over this many recent seconds
LOOK_S: int = 5

# Clean Muse EEG is ~10-30 µV; LOOSE_UV only marks unusable
GOOD_UV: float = 40.0


def channel_spread(eeg: np.ndarray, sfreq: float = SFREQ) -> np.ndarray:
    """Median 1 s spread per channel; one blink barely moves it."""
    n = int(sfreq)
    clean = bandpass(eeg, sfreq)[:, n // 2 : -n // 2]  # trim filter edges
    k = clean.shape[1] // n
    sd = clean[:, : k * n].reshape(len(eeg), k, n).std(axis=-1)
    return np.median(sd, axis=-1)


def _status(sd: float) -> str:
    """Word for one channel's spread."""
    if sd < FLAT_UV:
        return "FLAT"
    if sd <= GOOD_UV:
        return "ok"
    return "meh" if sd <= LOOSE_UV else "LOOSE"


def wait_for_fit(source: EEGSource, need_s: int = 30, timeout_s: int = 600) -> dict:
    """Block until AF7/AF8 are good for need_s seconds in a row.

    Returns {"fit_s": seconds waited, "spread": {channel: µV}}.
    Ctrl+C skips the check.
    """
    brain = [CHANNELS.index(c) for c in BRAIN]
    print(f"Fit check: wait for AF7/AF8 'ok' for {need_s} s. Sit still. Ctrl+C skips.")
    print("  Tips: wet the sensors a little, push hair away behind the ears, band snug on forehead.")
    t0, streak, sd = time.time(), 0, np.full(len(CHANNELS), np.nan)
    try:
        while streak < need_s and time.time() - t0 < timeout_s:
            time.sleep(1.0)

            # Stop if the headset stream never came
            if source.error:
                raise RuntimeError(source.error)
            eeg, _ = source.recent(LOOK_S + 1)
            if eeg.shape[1] < (LOOK_S + 1) * SFREQ * 0.9:
                print("\r  waiting for EEG samples...", end="", flush=True)
                continue

            # One status line, rewritten each second
            sd = channel_spread(eeg)
            good = all(_status(sd[c]) == "ok" for c in brain)
            streak = streak + 1 if good else 0
            parts = [f"{ch} {sd[c]:5.0f} µV {_status(sd[c]):5}" for c, ch in enumerate(CHANNELS)]
            print(f"\r  {' | '.join(parts)} | good {streak:2d}/{need_s} s", end="", flush=True)
    except KeyboardInterrupt:
        print("\n  Fit check skipped.")
    print()
    if streak < need_s:
        print("  Warning: AF7/AF8 never settled; this session may be mostly dropped.")
    return {"fit_s": round(time.time() - t0, 1), "spread": {ch: round(float(v), 1) for ch, v in zip(CHANNELS, sd)}}
