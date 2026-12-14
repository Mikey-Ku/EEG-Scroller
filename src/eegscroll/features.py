"""EEG band power, noise-robust metrics and webcam features per video."""

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.spatial.distance import pdist

from eegscroll.clean import band_filter

from eegscroll.labels import WINDOW_S

# Frequency bands in Hz: (low, high)
BANDS: dict[str, tuple[float, float]] = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}

# Range used as "total" for relative power
TOTAL_RANGE: tuple[float, float] = (1.0, 40.0)


def _spectrum(x: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Welch PSD along the last axis -> (freqs, psd, bin width)."""
    # Up to 2 s segments (same as 1 s for 1 s windows; longer windows get finer bins)
    nperseg = min(x.shape[-1], int(2 * sfreq))
    freqs, psd = welch(x, fs=sfreq, nperseg=nperseg, axis=-1)
    return freqs, psd, freqs[1] - freqs[0]


def _band_powers(x: np.ndarray, sfreq: float) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Absolute power per band and total power, over the last axis."""
    freqs, psd, df = _spectrum(x, sfreq)

    def power(lo: float, hi: float) -> np.ndarray:
        return psd[..., (freqs >= lo) & (freqs < hi)].sum(axis=-1) * df

    return {b: power(lo, hi) for b, (lo, hi) in BANDS.items()}, power(*TOTAL_RANGE)


def band_power(windows: np.ndarray, sfreq: float, ch_names: list[str]) -> pd.DataFrame:
    """Windows (n_videos, n_channels, n_samples) -> feature table.

    Columns like AF7_alpha_abs, AF7_alpha_rel, AF7_engagement.
    """
    absolute, total = _band_powers(windows, sfreq)

    # Readable columns per channel and band
    cols: dict[str, np.ndarray] = {}
    for c, ch in enumerate(ch_names):
        for band in BANDS:
            cols[f"{ch}_{band}_abs"] = absolute[band][:, c]
            cols[f"{ch}_{band}_rel"] = absolute[band][:, c] / total[:, c]

        # Engagement index: beta / (alpha + theta)
        cols[f"{ch}_engagement"] = absolute["beta"][:, c] / (absolute["alpha"][:, c] + absolute["theta"][:, c])
    return pd.DataFrame(cols)


def sample_entropy(x: np.ndarray, m: int = 2, r_frac: float = 0.2) -> float:
    """Regularity of one signal: low = repetitive, high = irregular."""
    r = r_frac * x.std()
    if r == 0:
        return np.nan

    # Count template pairs within r, for lengths m and m+1
    def matches(k: int) -> int:
        emb = np.lib.stride_tricks.sliding_window_view(x, k)[: len(x) - m]
        return int((pdist(emb, "chebyshev") <= r).sum())

    b, a = matches(m), matches(m + 1)
    return float(-np.log(a / b)) if a > 0 and b > 0 else np.nan


def robust_features(windows: np.ndarray, sfreq: float, ch_names: list[str]) -> pd.DataFrame:
    """Metrics that survive noise better than raw band power.

    log power medians over 1 s pieces, drift across the window,
    frontal asymmetry, Hjorth shape, spectral and sample entropy.
    """
    n_videos, n_ch, n_samples = windows.shape
    cols: dict[str, np.ndarray] = {}

    # Log power per 1 s piece: (videos, channels, pieces)
    n = int(sfreq)
    n_pieces = n_samples // n
    pieces = windows[:, :, : n_pieces * n].reshape(n_videos, n_ch, n_pieces, n)
    log_pw = {b: np.log(p + 1e-12) for b, p in _band_powers(pieces, sfreq)[0].items()}

    for c, ch in enumerate(ch_names):
        for band in BANDS:
            # Median resists one bad second; drift = last piece minus first
            cols[f"{ch}_{band}_logmed"] = np.median(log_pw[band][:, c], axis=-1)
            cols[f"{ch}_{band}_drift"] = log_pw[band][:, c, -1] - log_pw[band][:, c, 0]

    # Frontal asymmetry: right (AF8) minus left (AF7) log power
    for band in ("alpha", "beta"):
        cols[f"asym_{band}"] = cols[f"AF8_{band}_logmed"] - cols[f"AF7_{band}_logmed"]

    # Hjorth mobility and complexity from signal derivatives
    d1 = np.diff(windows, axis=-1)
    d2 = np.diff(d1, axis=-1)
    mob = np.sqrt(d1.var(axis=-1) / windows.var(axis=-1))
    mob_d1 = np.sqrt(d2.var(axis=-1) / d1.var(axis=-1))
    for c, ch in enumerate(ch_names):
        cols[f"{ch}_mobility"] = mob[:, c]
        cols[f"{ch}_complexity"] = mob_d1[:, c] / mob[:, c]

    # Spectral entropy of the 1-40 Hz spectrum, 0 = one peak, 1 = flat
    freqs, psd, _ = _spectrum(windows, sfreq)
    keep = (freqs >= TOTAL_RANGE[0]) & (freqs < TOTAL_RANGE[1])
    p = psd[..., keep]
    p = p / p.sum(axis=-1, keepdims=True)
    spec_ent = -(p * np.log(p + 1e-12)).sum(axis=-1) / np.log(p.shape[-1])
    for c, ch in enumerate(ch_names):
        cols[f"{ch}_spec_entropy"] = spec_ent[:, c]

    # Sample entropy per band-filtered channel
    for band, lim in BANDS.items():
        filt = band_filter(windows, sfreq, lim)
        for c, ch in enumerate(ch_names):
            cols[f"{ch}_{band}_sampen"] = np.array([sample_entropy(filt[v, c]) for v in range(n_videos)])
    return pd.DataFrame(cols)


def artifact_features(flags: np.ndarray) -> pd.DataFrame:
    """Flags (n_videos, 3, n_samples) = bad, blink, jaw masks cut per window."""
    blink = flags[:, 1]
    rises = (np.diff(blink, axis=-1) == 1).sum(axis=-1) + blink[:, 0]
    return pd.DataFrame(
        {"eeg_blink_count": rises, "eeg_blink_frac": blink.mean(axis=-1), "jaw_frac": flags[:, 2].mean(axis=-1)}
    )


def zscore_within_session(features: pd.DataFrame, session_ids: pd.Series) -> pd.DataFrame:
    """Z-score every column using only that session's rows."""
    # Group by session, never look at labels
    by_session = features.groupby(np.asarray(session_ids))

    # Subtract session mean, divide by session std
    mean = by_session.transform("mean")
    std = by_session.transform("std", ddof=0).replace(0, 1.0)
    return (features - mean) / std


def webcam_features(frames: pd.DataFrame, videos: pd.DataFrame, window_s: float = WINDOW_S) -> pd.DataFrame:
    """Per-video face features from the per-frame webcam table.

    Uses the same [start, start + window_s) window as the EEG.
    """
    rows = []
    for start in videos["start_time"]:
        # Frames inside this video's window
        w = frames[(frames["t"] >= start) & (frames["t"] < start + window_s)]
        face = w[w["face"] == 1]
        if face.empty:
            rows.append({"face_present": 0.0, "blink_rate": np.nan, "head_motion": np.nan})
            continue

        # Blink = eyes-closed score rising past 0.3
        closed = (face["blink"] > 0.3).astype(int)
        blinks = int((closed.diff() == 1).sum())

        # Head motion: average angle change per frame
        motion = (face["yaw"].diff().abs() + face["pitch"].diff().abs()).mean()
        rows.append(
            {"face_present": len(face) / max(len(w), 1), "blink_rate": blinks / window_s, "head_motion": motion}
        )
    return pd.DataFrame(rows)
