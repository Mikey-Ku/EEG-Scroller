"""Headset gestures for couch mode: double blink and jaw hold.

Double blink = next reel. Clench and HOLD the jaw ~1 s = pause/play.
A short clench is ignored: a strong blink also jolts the ear sensors.
The jaw start/end lines follow your recent resting level (two set points).
"""

import numpy as np
import pandas as pd

from eegscroll.clean import BRAIN, JAW_BAND, TEMPORAL, _moving_rms, band_filter
from eegscroll.clock import now
from eegscroll.couch.blinks import (
    DEFAULT_BLINK_SIGN,
    DEFAULT_BLINK_UV,
    IGNORE_FIRST_S,
    find_double_blinks,
    frontal_slow,
)
from eegscroll.data import CHANNELS, SFREQ
from eegscroll.eeg_sources import EEGSource

# Jaw: 0.5 s RMS of 20-44 Hz on the louder ear sensor
JAW_RMS_WIN_S: float = 0.5
DEFAULT_JAW_UV: float = 15.0
JAW_HOLD_S: float = 0.8

# Start above 2x resting level, end below 1.2x (never under the calibrated floor)
JAW_ON_X: float = 2.0
JAW_OFF_X: float = 1.2
JAW_FLOOR_OFF: float = 0.75
JAW_BASELINE_S: float = 30.0

# After any command, ignore gestures this long
REFRACTORY_S: float = 1.5

# Live buffer, and how often contact is rechecked
BUFFER_S: float = 3.0
CONTACT_EVERY_S: float = 1.0

# Contact: 13-30 Hz spread ignores blinks; median over 10 s ignores spikes
CONTACT_BAND: tuple[float, float] = (13.0, 30.0)
CONTACT_S: float = 10.0
CONTACT_UV: float = 10.0
STALE_S: float = 1.0  # no new samples this long = disconnected


def jaw_rms(eeg: np.ndarray, sfreq: float = SFREQ, ch_names: list[str] = CHANNELS) -> np.ndarray:
    """Short-window jaw muscle RMS, louder of TP9/TP10."""
    temporal = [ch_names.index(c) for c in TEMPORAL]
    fast = band_filter(eeg[temporal], sfreq, JAW_BAND)
    return _moving_rms(fast, int(JAW_RMS_WIN_S * sfreq)).max(axis=0)


def jaw_thresholds(floor_uv: float, baseline, on_x: float = JAW_ON_X) -> tuple:
    """(start, end) clench thresholds from the floor and resting level."""
    on = np.maximum(floor_uv, on_x * baseline)
    off = np.maximum(JAW_FLOOR_OFF * floor_uv, JAW_OFF_X * baseline)
    return on, off


def rolling_baseline(rms: np.ndarray, sfreq: float = SFREQ) -> np.ndarray:
    """Resting jaw level at each sample: median of the past 30 s (offline use)."""
    step = 32
    med = pd.Series(rms[::step]).rolling(int(JAW_BASELINE_S * sfreq / step), min_periods=8).median().bfill()
    return np.repeat(med.to_numpy(), step)[: len(rms)]


def jaw_holds(rms: np.ndarray, times: np.ndarray, on_uv, off_uv, hold_s: float = JAW_HOLD_S) -> np.ndarray:
    """Times when a clench has lasted hold_s.

    A clench starts above on_uv and ends only below off_uv (numbers or arrays).
    One already going at the first sample is skipped (you must let go first).
    """
    need = int(hold_s * SFREQ)
    on_uv = np.broadcast_to(on_uv, rms.shape)
    off_uv = np.broadcast_to(off_uv, rms.shape)
    out: list[float] = []
    on, start, skip = False, 0, bool(len(rms)) and rms[0] > off_uv[0]
    for i, v in enumerate(rms):
        # Track clench on/off with two thresholds
        if not on and v > on_uv[i]:
            on, start = True, i
        elif on and v < off_uv[i]:
            on = False
        if skip and v < off_uv[i]:
            skip = False

        # Fire once per clench, when it has lasted long enough
        if on and not skip and i - start == need:
            out.append(float(times[i]))
    return np.asarray(out)


def contact_spread(eeg: np.ndarray, sfreq: float = SFREQ, ch_names: list[str] = CHANNELS) -> np.ndarray:
    """Median 1 s spread of AF7/AF8 at 13-30 Hz (blinks barely reach it)."""
    brain = [ch_names.index(c) for c in BRAIN]
    x = band_filter(eeg[brain], sfreq, CONTACT_BAND)
    n = int(sfreq)
    k = x.shape[1] // n
    return np.median(x[:, : k * n].reshape(len(brain), k, n).std(axis=-1), axis=-1)


class GestureControl:
    """decide() hook for ReelWatcher: returns "next", "pause" or None.

    Also keeps .status ("ok" / "check fit" / "no signal") for the TV overlay.
    """

    def __init__(self, source: EEGSource, calib: dict | None = None, jaw_sensitivity: float = 1.0) -> None:
        calib = calib or {}
        self.source = source
        self.blink_uv = calib.get("blink_threshold", DEFAULT_BLINK_UV)
        self.blink_sign = calib.get("blink_sign", DEFAULT_BLINK_SIGN)
        # Sensitivity > 1 lowers the jaw thresholds (easier, more false pauses)
        self.jaw_uv = calib.get("jaw_threshold", DEFAULT_JAW_UV) / jaw_sensitivity
        self.jaw_on_x = max(JAW_OFF_X + 0.1, JAW_ON_X / jaw_sensitivity)
        self.jaw_base = 0.0
        self.status = "no signal"
        self.last_fire = -np.inf
        self._last_contact = -np.inf
        self.log: list[dict] = []
        print(
            f"Gestures: double blink > {self.blink_uv:.0f} µV = next; "
            f"jaw hold > max({self.jaw_uv:.1f} µV, {self.jaw_on_x:.1f}x rest) for {JAW_HOLD_S} s = pause"
        )

    def _refresh(self, t: float) -> None:
        """Once a second: contact (last 10 s) and jaw resting level (last 30 s)."""
        if t - self._last_contact < CONTACT_EVERY_S:
            return
        self._last_contact = t
        eeg, _ = self.source.recent(JAW_BASELINE_S)
        self.jaw_base = float(np.median(jaw_rms(eeg)))
        self.status = "ok" if (contact_spread(eeg[:, -int(CONTACT_S * SFREQ) :]) <= CONTACT_UV).all() else "check fit"

    def _fire(self, action: str, t: float) -> str:
        """Remember a command so it can't repeat right away."""
        self.last_fire = t
        self.log.append({"t": t, "action": action})
        return action

    def __call__(self, reel: dict, watched: float) -> str | None:
        # No fresh samples: headset really disconnected
        eeg, times = self.source.recent(BUFFER_S)
        if times.size < BUFFER_S * SFREQ * 0.9 or now() - times[-1] > STALE_S:
            self.status = "no signal"
            return None

        # Bad contact: ignore gestures until it is fixed
        self._refresh(times[-1])
        if self.status != "ok":
            return None

        # Only gestures after the last command and this reel's start
        since = max(self.last_fire + REFRACTORY_S, reel["t"] + IGNORE_FIRST_S)
        if times[-1] < since:
            return None

        # Double blink: next reel
        doubles = find_double_blinks(frontal_slow(eeg), times, self.blink_uv, self.blink_sign, after=since)
        if len(doubles):
            return self._fire("next", times[-1])

        # Jaw hold: pause or play
        after = times > since
        on_uv, off_uv = jaw_thresholds(self.jaw_uv, self.jaw_base, self.jaw_on_x)
        if len(jaw_holds(jaw_rms(eeg)[after], times[after], on_uv, off_uv)):
            return self._fire("pause", times[-1])
        return None
