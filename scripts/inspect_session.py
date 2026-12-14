"""Look at one session's EEG with reel starts and artifact flags.

Run: python scripts/inspect_session.py data/sessions/<id>
     python scripts/inspect_session.py data/sessions/<id> --start 30 --seconds 60
     python scripts/inspect_session.py data/sessions/<id> --seconds 0   (whole session)

Prints contact quality, blink and jaw counts, and how well EEG blinks
match webcam blinks. Saves <session>/inspect.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eegscroll.clean import artifact_masks, bandpass, blink_onsets
from eegscroll.data import CHANNELS, SFREQ, load_session
from eegscroll.train import session_features

WEBCAM_BLINK_CUTOFF = 0.3  # same as features.py
MATCH_S = 0.3  # EEG blink counts as matched if a webcam blink is this close


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("--start", type=float, default=0.0, help="seconds into the session")
    parser.add_argument("--seconds", type=float, default=60.0, help="span to plot; 0 = all")
    args = parser.parse_args()

    session = load_session(args.session)
    rec = session.recording
    t = rec.eeg_times - rec.eeg_times[0]
    clean = bandpass(rec.eeg, SFREQ)
    masks = artifact_masks(rec.eeg, SFREQ, CHANNELS)
    blinks = blink_onsets(masks["blink"], rec.eeg_times)

    # Quality summary
    minutes = t[-1] / 60
    print(f"{rec.session_id}: {t[-1]:.0f} s, {rec.eeg.shape[1]} samples, source {session.meta.get('eeg_source')}")
    for c, ch in enumerate(CHANNELS):
        print(f"  {ch}: {100 * masks['bad_by_channel'][c].mean():.0f}% bad contact")
    print(f"  EEG blinks: {len(blinks)} ({len(blinks) / max(minutes, 1e-9):.1f}/min)")
    print(f"  jaw/muscle: {100 * masks['jaw'].mean():.0f}% of time")

    # Compare with webcam blinks when the camera ran
    if session.frames is not None:
        face = session.frames[session.frames["face"] == 1]
        closed = (face["blink"] > WEBCAM_BLINK_CUTOFF).astype(int)
        cam_blinks = face["t"].to_numpy()[np.flatnonzero(closed.diff() == 1)]
        matched = sum(np.abs(cam_blinks - b).min() <= MATCH_S for b in blinks) if len(cam_blinks) else 0
        print(f"  webcam blinks: {len(cam_blinks)}; EEG blinks with a webcam blink within {MATCH_S} s: {matched}/{len(blinks)}")

    # Labeled reels for coloring the start lines
    videos, _ = session_features(session, 3.0, 0.9, labels="time", clean=True)
    label_at = dict(zip(videos["start_time"], videos["label"]))

    # Plot span
    lo, hi = args.start, (t[-1] if args.seconds <= 0 else args.start + args.seconds)
    sel = (t >= lo) & (t <= hi)
    ts = t[sel]
    fig, ax = plt.subplots(figsize=(max(10, (hi - lo) / 4), 7))
    step = 150.0
    for c, ch in enumerate(CHANNELS):
        ax.plot(ts, clean[c, sel] - c * step, lw=0.5, color="black")
        ax.text(lo, -c * step + 40, ch, fontsize=9)

    # Shaded flags: grey bad, yellow blink, orange jaw
    ymin, ymax = -(len(CHANNELS) - 0.5) * step, step / 2
    for key, color in (("bad", "grey"), ("blink", "gold"), ("jaw", "darkorange")):
        ax.fill_between(ts, ymin, ymax, where=masks[key][sel], color=color, alpha=0.3, step="post", lw=0, label=key)

    # Reel starts: green watched, red skipped, grey not usable
    for start in session.videos["t"]:
        s = start - rec.eeg_times[0]
        if not (lo <= s <= hi):
            continue
        label = label_at.get(start)
        color = "grey" if label is None else ("red" if label == 1 else "green")
        ax.axvline(s, color=color, lw=1.2, ls="--" if label is None else "-")

    ax.set(xlim=(lo, hi), ylim=(ymin, ymax), xlabel="seconds", yticks=[],
           title=f"{rec.session_id}  (green start = watched, red = skipped, dashed = unlabeled)")
    ax.legend(loc="upper right", fontsize=8)
    out = args.session / "inspect.png"
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
