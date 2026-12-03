"""Deliberate control: a double blink scrolls to the next reel.

Blinks are 10-100x bigger than brain rhythms, so a simple rule
works reliably on a Muse (same idea as alberthodo's neuroOrb).
"""

import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from eegscroll.clean import BLINK_BAND, FRONTAL, band_filter
from eegscroll.data import CHANNELS, SFREQ
from eegscroll.eeg_sources import EEGSource

# Latest calibration result, written by scripts/calibrate.py
CALIB_DIR = Path(__file__).resolve().parents[2] / "data" / "calibration"
LATEST_CALIB = CALIB_DIR / "latest.json"

# Defaults until a calibration exists
DEFAULT_BLINK_UV: float = 100.0
DEFAULT_BLINK_SIGN: int = 1  # blinks are positive spikes on our Muse

# Double blink: two peaks this far apart (seconds)
MIN_PEAK_GAP_S: float = 0.2
DOUBLE_GAP_S: tuple[float, float] = (0.2, 1.2)  # Mikey's doubles are ~1 s apart
SECOND_BLINK_FRAC: float = 0.7  # the weaker blink of a double needs 70% of threshold

# Live buffer length and the pause after a reel starts
BUFFER_S: float = 3.0
IGNORE_FIRST_S: float = 0.5


def frontal_slow(eeg: np.ndarray, sfreq: float = SFREQ, ch_names: list[str] = CHANNELS) -> np.ndarray:
    """Average of AF7/AF8 in the blink band (0.5-6 Hz)."""
    frontal = [ch_names.index(c) for c in FRONTAL]
    return band_filter(eeg[frontal], sfreq, BLINK_BAND).mean(axis=0)


def blink_peaks(slow: np.ndarray, times: np.ndarray, threshold: float, sign: int, sfreq: float = SFREQ) -> np.ndarray:
    """Times of blink peaks; signed so the after-dip isn't a 2nd blink."""
    peaks, _ = find_peaks(sign * slow, height=threshold, distance=int(MIN_PEAK_GAP_S * sfreq))
    return times[peaks]


def double_blinks(peak_times: np.ndarray, strong: np.ndarray | None = None) -> np.ndarray:
    """Times of the second blink in each double blink.

    strong: which peaks passed the full threshold; one per pair must.
    """
    if strong is None:
        strong = np.ones(len(peak_times), dtype=bool)
    out: list[float] = []
    for i, (a, b) in enumerate(zip(peak_times[:-1], peak_times[1:])):
        # A blink can only belong to one double
        if DOUBLE_GAP_S[0] <= b - a <= DOUBLE_GAP_S[1] and (strong[i] or strong[i + 1]) and (not out or a > out[-1]):
            out.append(float(b))
    return np.asarray(out)


def find_double_blinks(slow: np.ndarray, times: np.ndarray, threshold: float, sign: int, after: float = -np.inf, sfreq: float = SFREQ) -> np.ndarray:
    """Double blinks: one blink over threshold, the other over SECOND_BLINK_FRAC of it.

    While watching, the 2nd blink of a double is often smaller (12/1 gesture test).
    """
    peaks, _ = find_peaks(sign * slow, height=SECOND_BLINK_FRAC * threshold, distance=int(MIN_PEAK_GAP_S * sfreq))
    keep = times[peaks] > after
    strong = (sign * slow[peaks] >= threshold)[keep]
    return double_blinks(times[peaks][keep], strong)


def load_calibration(path: Path = LATEST_CALIB) -> dict | None:
    """Latest calibration result, or None."""
    return json.loads(path.read_text()) if path.exists() else None


class BlinkControl:
    """decide() hook for ReelWatcher: True after a double blink."""

    def __init__(self, source: EEGSource, calib: dict | None = None) -> None:
        self.source = source
        calib = calib or {}
        self.threshold = calib.get("blink_threshold", DEFAULT_BLINK_UV)
        self.sign = calib.get("blink_sign", DEFAULT_BLINK_SIGN)
        print(f"Double-blink control: threshold {self.threshold:.0f} µV, sign {self.sign:+d}")

    def __call__(self, reel: dict, watched: float) -> bool:
        # Ignore blinks from before this reel appeared
        if watched < IGNORE_FIRST_S:
            return False
        eeg, times = self.source.recent(BUFFER_S)
        if times.size < BUFFER_S * SFREQ * 0.9:
            return False

        # Only blinks after this reel started count
        return len(find_double_blinks(frontal_slow(eeg), times, self.threshold, self.sign, after=reel["t"])) > 0
