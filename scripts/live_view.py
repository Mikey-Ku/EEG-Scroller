"""Live Muse viewer: see what the headset reads, as it reads it.

Run: muselsl stream --lsltime --acc      (other terminal, keep it open)
     python scripts/live_view.py           (real Muse)
     python scripts/live_view.py --eeg sim (no headset)
     python scripts/live_view.py --save live.png --wait 10   (one frame to a file)

Things to try: blink, double blink, clench your jaw, close your eyes
for 20 s (alpha should rise), raise your eyebrows, tilt your head
to each shoulder (head roll should say LEFT / RIGHT the right way round).
"""

import argparse
import time

import numpy as np
from scipy.signal import welch

from eegscroll.clean import FLAT_UV, JAW_BAND, JAW_UV, LOOSE_UV, band_filter, bandpass
from eegscroll.couch.blinks import (
    DEFAULT_BLINK_SIGN,
    DEFAULT_BLINK_UV,
    blink_peaks,
    find_double_blinks,
    frontal_slow,
    load_calibration,
)
from eegscroll.couch.gestures import LEFT_SIGN, TILT_DEG, TILT_REST_S, head_roll
from eegscroll.data import CHANNELS, SFREQ
from eegscroll.eeg_sources import make_source
from eegscroll.fit_check import GOOD_UV

# How much signal each panel shows
TRACE_S: float = 5.0
SPECTRUM_S: float = 4.0
BAND_S: float = 2.0
HISTORY_S: float = 60.0

# Bands drawn on the spectrum and tracked over time
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}
TRACKED = ["theta", "alpha", "beta"]
COLORS = {"ok": "tab:green", "meh": "tab:orange", "bad": "tab:red"}


def status(sd: float) -> str:
    """Contact word from 1 s spread, same rule as fit_check.py."""
    if sd < FLAT_UV or sd > LOOSE_UV:
        return "bad"
    return "ok" if sd <= GOOD_UV else "meh"


def rel_band_power(x: np.ndarray) -> dict[str, float]:
    """Share of 1-40 Hz power in each band, averaged over channels."""
    freqs, psd = welch(x, fs=SFREQ, nperseg=min(x.shape[-1], int(SFREQ)), axis=-1)
    total = psd[:, (freqs >= 1) & (freqs < 40)].sum(axis=-1)
    return {b: float(np.mean(psd[:, (freqs >= lo) & (freqs < hi)].sum(axis=-1) / total)) for b, (lo, hi) in BANDS.items()}


def build(source, calib: dict | None, scale: float):
    """Make the figure; return (fig, update function)."""
    import matplotlib.pyplot as plt

    calib = calib or {}
    thr = calib.get("blink_threshold", DEFAULT_BLINK_UV)
    sign = calib.get("blink_sign", DEFAULT_BLINK_SIGN)

    # Layout: traces on the left, spectrum and history on the right
    fig = plt.figure(figsize=(14, 8))
    grid = fig.add_gridspec(5, 2, width_ratios=[3, 2], hspace=0.45, wspace=0.18)
    trace_ax = [fig.add_subplot(grid[i, 0]) for i in range(4)]
    blink_ax = fig.add_subplot(grid[4, 0])
    spec_ax = fig.add_subplot(grid[0:2, 1])
    hist_ax = fig.add_subplot(grid[2:4, 1])
    info_ax = fig.add_subplot(grid[4, 1])
    info_ax.axis("off")

    # Raw-ish traces: 1-40 Hz filtered, fixed scale
    n = int(TRACE_S * SFREQ)
    t_axis = np.linspace(-TRACE_S, 0, n)
    lines = []
    for ax, ch in zip(trace_ax, CHANNELS):
        (ln,) = ax.plot(t_axis, np.zeros(n), lw=0.7)
        ax.set_ylim(-scale, scale)
        ax.set_xlim(-TRACE_S, 0)
        ax.set_ylabel("µV")
        ax.tick_params(labelbottom=False)
        lines.append(ln)

    # Blink signal with the calibrated threshold
    (blink_ln,) = blink_ax.plot(t_axis, np.zeros(n), color="tab:purple", lw=0.9)
    blink_ax.axhline(sign * thr, color="k", ls="--", lw=0.8)
    blink_ax.set_ylim(-1.5 * thr, 1.5 * thr)
    blink_ax.set_xlim(-TRACE_S, 0)
    blink_ax.set_xlabel("seconds ago")
    blink_ax.set_title(f"AF7/AF8 blink band (0.5-6 Hz), threshold {thr:.0f} µV", fontsize=9, loc="left")
    blink_dots = blink_ax.scatter([], [], color="k", zorder=3, s=15)

    # Spectrum of the forehead channels
    for (lo, hi), shade in zip(BANDS.values(), ["#eee", "#ddd", "#cfe8cf", "#ddd", "#eee"]):
        spec_ax.axvspan(lo, hi, color=shade, zorder=0)
    spec_lines = [spec_ax.semilogy([], [], label=ch)[0] for ch in ["AF7", "AF8"]]
    spec_ax.set_xlim(1, 50)
    spec_ax.set_ylim(1e-2, 1e3)
    spec_ax.set_ylabel("µV²/Hz")
    spec_ax.set_title("Spectrum in Hz, last 4 s (green = alpha)", fontsize=9, loc="left")
    spec_ax.legend(fontsize=8, loc="upper right")

    # Relative band power over the last minute
    hist_t: list[float] = []
    hist_v: dict[str, list[float]] = {b: [] for b in TRACKED}
    hist_lines = {b: hist_ax.plot([], [], label=b)[0] for b in TRACKED}
    hist_ax.set_xlim(-HISTORY_S, 0)
    hist_ax.set_ylim(0, 0.6)
    hist_ax.set_ylabel("share of power")
    hist_ax.set_title("AF7/AF8 relative band power (close eyes: alpha up)", fontsize=9, loc="left")
    hist_ax.legend(fontsize=8, loc="upper left")
    info = info_ax.text(0, 1, "", va="top", family="monospace", fontsize=9)
    front = [CHANNELS.index(c) for c in ["AF7", "AF8"]]
    temporal = [CHANNELS.index(c) for c in ["TP9", "TP10"]]
    seen_doubles: list[float] = []

    def update(_frame=None):
        eeg, times = source.recent(TRACE_S)
        if times.size < n:
            info.set_text(source.error or "waiting for EEG samples...")
            return

        # Traces, titled with spread and contact status
        clean = bandpass(eeg, SFREQ)
        for c, (ax, ln) in enumerate(zip(trace_ax, lines)):
            sd = float(np.median(clean[c].reshape(-1, int(SFREQ)).std(axis=-1)))
            word = status(sd)
            ln.set_ydata(clean[c])
            ln.set_color(COLORS[word])
            ax.set_title(f"{CHANNELS[c]}  spread {sd:5.1f} µV  {word}", fontsize=9, loc="left", color=COLORS[word])

        # Blink peaks and double blinks in view
        slow = frontal_slow(eeg)
        blink_ln.set_ydata(slow)
        peaks = blink_peaks(slow, times, thr, sign)
        idx = np.searchsorted(times, peaks)
        blink_dots.set_offsets(np.c_[times[idx] - times[-1], slow[idx]] if len(idx) else np.empty((0, 2)))
        for d in find_double_blinks(slow, times, thr, sign):
            if not seen_doubles or d - seen_doubles[-1] > 0.5:
                seen_doubles.append(d)

        # Spectrum from raw (unfiltered) so the 60 Hz line shows
        x = eeg[front, -int(SPECTRUM_S * SFREQ) :]
        freqs, psd = welch(x - x.mean(axis=-1, keepdims=True), fs=SFREQ, nperseg=int(2 * SFREQ), axis=-1)
        for ln, p in zip(spec_lines, psd):
            ln.set_data(freqs, p)

        # Band history from the last 2 s
        rel = rel_band_power(clean[front, -int(BAND_S * SFREQ) :])
        hist_t.append(times[-1])
        for b in TRACKED:
            hist_v[b].append(rel[b])
        while hist_t and times[-1] - hist_t[0] > HISTORY_S:
            hist_t.pop(0)
            for b in TRACKED:
                hist_v[b].pop(0)
        for b in TRACKED:
            hist_lines[b].set_data(np.asarray(hist_t) - times[-1], hist_v[b])

        # Jaw tension and summary text
        fast = band_filter(eeg[temporal, -int(0.5 * SFREQ) :], SFREQ, JAW_BAND)
        jaw = np.sqrt((fast**2).mean(axis=-1)).max()
        recent_doubles = sum(times[-1] - d < 2 for d in seen_doubles)

        # Head roll vs the last 10 s (accelerometer, if streamed)
        acc, _ = source.recent_acc(TILT_REST_S)
        tilt = "no accelerometer (muselsl stream --acc)"
        if acc.shape[1]:
            roll = head_roll(acc)
            r = roll[-1] - np.median(roll)
            side = "LEFT" if np.sign(r) == LEFT_SIGN else "RIGHT"
            tilt = f"head roll {r:+5.0f}°  {side if abs(r) > TILT_DEG else ''}"
        info.set_text(
            f"jaw RMS {jaw:5.1f} µV  {'JAW TENSION' if jaw > JAW_UV else ''}\n"
            f"blinks in view {len(peaks)}\n"
            f"double blinks total {len(seen_doubles)}  {'<<< DOUBLE BLINK' if recent_doubles else ''}\n"
            f"alpha {rel['alpha']:.2f}  beta {rel['beta']:.2f}  theta {rel['theta']:.2f}\n"
            f"engagement beta/(alpha+theta) {rel['beta'] / (rel['alpha'] + rel['theta']):.2f}\n"
            f"{tilt}"
        )

    return fig, update


def main() -> None:
    # Command-line options
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eeg", choices=["sim", "muse"], default="muse", help="EEG input")
    parser.add_argument("--scale", type=float, default=100.0, help="trace y-limit in µV")
    parser.add_argument("--save", help="save one frame to this PNG instead of a live window")
    parser.add_argument("--wait", type=float, default=8.0, help="seconds to collect before --save")
    args = parser.parse_args()

    # Pick a backend before pyplot loads
    import matplotlib

    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    # Start streaming in the background
    source = make_source(args.eeg)
    source.start()
    fig, update = build(source, load_calibration(), args.scale)

    # One frame to a file, or a live window
    try:
        if args.save:
            time.sleep(args.wait)
            update()
            fig.savefig(args.save, dpi=110)
            print(f"Saved {args.save}")
        else:
            _anim = FuncAnimation(fig, update, interval=100, cache_frame_data=False)
            plt.show()
    finally:
        source.stop()


if __name__ == "__main__":
    main()
