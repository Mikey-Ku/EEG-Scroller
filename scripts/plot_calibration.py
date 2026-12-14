"""Report figures from one calibration: blink signal, threshold search, jaw holds.

Run: python scripts/plot_calibration.py                       (latest calibration)
     python scripts/plot_calibration.py data/calibration/<id>
Saves data/figures/calib_blink_signal.png, calib_threshold_search.png, calib_jaw.png.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eegscroll.couch.blinks import (
    CALIB_DIR,
    LATEST_CALIB,
    SECOND_BLINK_FRAC,
    find_double_blinks,
    frontal_slow,
)
from eegscroll.couch.calibration import REST_SKIP_S, SECONDS
from eegscroll.couch.gestures import (
    jaw_holds,
    jaw_rms,
    jaw_thresholds,
    rolling_baseline,
)
from eegscroll.data import CHANNELS, ROOT

OUT = ROOT / "data" / "figures"

# Report style: serif text, quiet axes
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load(folder: Path) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """Raw EEG, times, cue start times, saved result."""
    frame = pd.read_csv(folder / "eeg.csv")
    events = pd.read_csv(folder / "events.csv")
    starts = {name: events.loc[events["event"] == name, "t"].to_numpy() for name in SECONDS}
    result = json.loads((folder / "result.json").read_text())
    return frame[CHANNELS].to_numpy().T, frame["t"].to_numpy(), starts, result


def label_line(ax, y: float, text: str, style: str, va: str = "center") -> None:
    """Horizontal reference line with its name at the right."""
    ax.axhline(y, color=MUTED, linestyle=style, linewidth=1.2)
    nudge = {"bottom": 2, "top": -2, "center": 0}[va]
    ax.annotate(text, (1.0, y), xycoords=("axes fraction", "data"), xytext=(4, nudge),
                textcoords="offset points", va=va, color=INK, fontsize=10)


def plot_blink_signal(slow, times, starts, result) -> None:
    """Forehead blink-band signal across the double-blink cues."""
    thr, sign = result["blink_threshold"], result["blink_sign"]
    t0 = starts["double_blink"][0] - 1
    t1 = t0 + 10
    keep = (times >= t0) & (times <= t1)
    doubles = find_double_blinks(slow, times, thr, sign)
    doubles = doubles[(doubles >= t0) & (doubles <= t1)]

    fig, ax = plt.subplots(figsize=(8, 3.4))
    # Cue times as faint markers
    for t in starts["double_blink"][(starts["double_blink"] >= t0) & (starts["double_blink"] <= t1)]:
        ax.axvline(t - t0, color="#b3b3b3", linewidth=1.0, zorder=0)
    ax.plot(times[keep] - t0, sign * slow[keep], color=BLUE, linewidth=1.5)
    label_line(ax, thr, f"threshold {thr:.0f} µV", "--", "bottom")
    label_line(ax, SECOND_BLINK_FRAC * thr, f"70%: {SECOND_BLINK_FRAC * thr:.0f} µV", ":", "top")
    ax.scatter(doubles - t0, np.interp(doubles, times, sign * slow), s=40, color=ORANGE,
               edgecolor="white", linewidth=1.5, zorder=3, label="double blink detected")
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Seconds (gray lines = audio cue \"double blink\")")
    ax.set_ylabel("Forehead signal, 0.5–6 Hz (µV)")
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    fig.savefig(OUT / "calib_blink_signal.png")
    plt.close(fig)


def plot_threshold_search(slow, times, starts, result) -> None:
    """Score of every candidate threshold, as calibration computed it."""
    sign, open_t = result["blink_sign"], starts["eyes_open"][0]
    candidates = np.arange(max(3 * result["rest_slow_p90"], 50.0), 1000.0, 10.0)
    scores = []
    for thr in candidates:
        doubles = find_double_blinks(slow, times, thr, sign)

        def fired(name: str) -> int:
            return sum(bool(((doubles >= t) & (doubles < t + SECONDS[name])).any()) for t in starts[name])

        rest = ((doubles >= open_t + REST_SKIP_S) & (doubles < open_t + SECONDS["eyes_open"])).sum()
        scores.append(fired("double_blink") - 2 * (fired("blink") + fired("jaw") + rest))
    scores = np.asarray(scores)
    chosen = result["blink_threshold"]

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(candidates, scores, color=BLUE, linewidth=2)
    # Mark the plateau and the chosen value
    best = candidates[scores == scores.max()]
    ax.axvspan(best.min(), best.max(), color=BLUE, alpha=0.08, linewidth=0)
    ax.scatter([chosen], [scores.max()], s=60, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
    ax.annotate(f"chosen: {chosen:.0f} µV, the lowest\nthreshold with the best score",
                (chosen, scores.max()), xytext=(600, 8.2), textcoords="data", color=INK, fontsize=10,
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    ax.set_xlabel("Candidate blink threshold (µV)")
    ax.set_ylabel("Score = doubles caught − 2 × false")
    fig.savefig(OUT / "calib_threshold_search.png")
    plt.close(fig)
    print(f"  best score {scores.max()} for {best.min():.0f}–{best.max():.0f} µV, worst {scores.min()}")


def plot_jaw(eeg, times, starts, result) -> None:
    """Ear-sensor buzz through the five jaw holds, with on/off lines."""
    # Same jaw detector couch mode runs
    rms = jaw_rms(eeg)
    on_uv, off_uv = jaw_thresholds(result["jaw_threshold"], rolling_baseline(rms))
    holds = jaw_holds(rms, times, on_uv, off_uv)
    # Crop to the five cued holds
    t0 = starts["jaw"][0] - 2
    t1 = starts["jaw"][-1] + SECONDS["jaw"] + 1
    keep = (times >= t0) & (times <= t1)
    holds = holds[(holds >= t0) & (holds <= t1)]

    # Cues, buzz, start/end lines, detected holds
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for t in starts["jaw"]:
        ax.axvline(t - t0, color="#b3b3b3", linewidth=1.0, zorder=0)
    ax.plot(times[keep] - t0, rms[keep], color=BLUE, linewidth=1.3)
    ax.plot(times[keep] - t0, on_uv[keep], color=MUTED, linestyle="--", linewidth=1.2)
    ax.plot(times[keep] - t0, off_uv[keep], color=MUTED, linestyle=":", linewidth=1.2)
    x_end = times[keep][-1] - t0
    for line, name in ((on_uv, "start line"), (off_uv, "end line")):
        ax.annotate(name, (x_end, line[keep][-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=10)
    ax.scatter(holds - t0, np.interp(holds, times, rms), s=40, color=ORANGE, edgecolor="white",
               linewidth=1.5, zorder=3, label="jaw hold detected (after 0.8 s)")
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Seconds (gray lines = audio cue \"hold jaw\")")
    ax.set_ylabel("Ear-sensor buzz, 20–44 Hz RMS (µV)")
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    fig.savefig(OUT / "calib_jaw.png")
    plt.close(fig)


def main() -> None:
    # Pick the calibration folder
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
    else:
        folder = CALIB_DIR / json.loads(LATEST_CALIB.read_text())["calib_id"]
    OUT.mkdir(parents=True, exist_ok=True)

    # Load once, filter once
    eeg, times, starts, result = load(folder)
    slow = frontal_slow(eeg)
    print(f"Calibration {folder.name}")
    plot_blink_signal(slow, times, starts, result)
    plot_threshold_search(slow, times, starts, result)
    plot_jaw(eeg, times, starts, result)
    print(f"Saved 3 figures to {OUT}")


if __name__ == "__main__":
    main()
