"""Filter raw EEG and flag stretches we should not trust.

Thresholds follow open Muse 2 projects (neuroscope, neurofeedback-muse):
contact is judged by signal spread, blinks by slow frontal swings,
jaw tension by fast temporal power. Tune them on inspect_session.py plots.
"""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

# Keep 1-40 Hz; remove mains hum
BAND: tuple[float, float] = (1.0, 40.0)
MAINS_HZ: float = 60.0

# Contact check on 1 s chunks: too flat = no contact, too wild = loose
FLAT_UV: float = 1.5
LOOSE_UV: float = 90.0

# Blink: 0.5-6 Hz swing on the forehead channels
BLINK_BAND: tuple[float, float] = (0.5, 6.0)
BLINK_UV: float = 90.0
BLINK_GAP_S: float = 0.3

# Jaw / muscle: 20-44 Hz RMS behind the ears
JAW_BAND: tuple[float, float] = (20.0, 44.0)
JAW_UV: float = 28.0
JAW_RMS_S: float = 0.5

FRONTAL = ["AF7", "AF8"]
TEMPORAL = ["TP9", "TP10"]

# Brain features and the contact gate use these only;
# TP9/TP10 sit on hair and jaw muscle, so they only detect jaw tension
BRAIN = FRONTAL


def band_filter(x: np.ndarray, sfreq: float, band: tuple[float, float]) -> np.ndarray:
    """Zero-phase Butterworth band-pass along the last axis."""
    sos = butter(4, band, btype="bandpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, x - x.mean(axis=-1, keepdims=True), axis=-1)


def bandpass(eeg: np.ndarray, sfreq: float) -> np.ndarray:
    """Clean copy of the whole recording: notch, then 1-40 Hz."""
    b, a = iirnotch(MAINS_HZ, Q=30, fs=sfreq)
    return band_filter(filtfilt(b, a, eeg, axis=-1), sfreq, BAND)


def _moving_rms(x: np.ndarray, n: int) -> np.ndarray:
    """RMS over a sliding box of n samples, same length as x."""
    kernel = np.ones(n) / n
    return np.sqrt(np.apply_along_axis(np.convolve, -1, x**2, kernel, mode="same"))


def artifact_masks(eeg: np.ndarray, sfreq: float, ch_names: list[str]) -> dict[str, np.ndarray]:
    """Per-sample flags for the whole raw recording.

    bad_by_channel: (n_channels, n_samples) flat or loose in that 1 s chunk
    bad:   any BRAIN channel bad (drop these windows)
    blink: frontal slow swing above BLINK_UV (count these, don't drop)
    jaw:   temporal fast RMS above JAW_UV
    """
    n_ch, n_samples = eeg.shape
    frontal = [ch_names.index(c) for c in FRONTAL]
    temporal = [ch_names.index(c) for c in TEMPORAL]

    # Contact: spread of the cleaned signal per 1 s chunk
    n = int(sfreq)
    n_chunks = n_samples // n
    clean = bandpass(eeg, sfreq)[:, : n_chunks * n].reshape(n_ch, n_chunks, n)
    sd = clean.std(axis=-1)
    bad_chunk = (sd < FLAT_UV) | (sd > LOOSE_UV)
    bad_by_channel = np.ones((n_ch, n_samples), dtype=bool)  # trailing partial chunk stays unchecked
    bad_by_channel[:, : n_chunks * n] = np.repeat(bad_chunk, n, axis=1)

    # Blink: biggest slow swing across AF7/AF8
    slow = band_filter(eeg[frontal], sfreq, BLINK_BAND)
    blink = np.abs(slow).max(axis=0) > BLINK_UV

    # Jaw: biggest fast RMS across TP9/TP10
    fast = band_filter(eeg[temporal], sfreq, JAW_BAND)
    jaw = _moving_rms(fast, int(JAW_RMS_S * sfreq)).max(axis=0) > JAW_UV
    brain = [ch_names.index(c) for c in BRAIN]
    bad = bad_by_channel[brain].any(axis=0)
    return {"bad_by_channel": bad_by_channel, "bad": bad, "blink": blink, "jaw": jaw}


def blink_onsets(blink: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Times where a blink begins; swings closer than BLINK_GAP_S merge."""
    rises = np.flatnonzero(np.diff(blink.astype(int)) == 1) + 1
    if blink[0]:
        rises = np.insert(rises, 0, 0)
    onsets: list[float] = []
    for i in rises:
        if not onsets or times[i] - onsets[-1] > BLINK_GAP_S:
            onsets.append(float(times[i]))
    return np.asarray(onsets)
