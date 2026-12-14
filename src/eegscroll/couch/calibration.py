"""Cued calibration: known blinks, jaw clenches and eyes-closed rest.

Every cue is timestamped, so thresholds are fitted to this person
and headset fit instead of copied from other projects. The result
also says whether we are recording real EEG (alpha goes up with eyes closed).
"""

import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from eegscroll.clean import (
    BRAIN,
    JAW_BAND,
    JAW_RMS_S,
    TEMPORAL,
    _moving_rms,
    artifact_masks,
    band_filter,
    bandpass,
)
from eegscroll.clock import now
from eegscroll.couch.blinks import find_double_blinks, frontal_slow
from eegscroll.couch.gestures import (
    jaw_holds,
    jaw_rms,
    jaw_thresholds,
    rolling_baseline,
)
from eegscroll.data import CHANNELS, SFREQ

# Protocol: event, repeats, seconds each, instruction
STEPS: list[tuple[str, int, float, str]] = [
    ("eyes_open", 1, 60.0, "Eyes OPEN, look at one spot, stay still"),
    ("eyes_closed", 1, 60.0, "Eyes CLOSED, relax (a sound means open them)"),
    ("blink", 10, 3.0, "Blink ONCE, naturally (no squeeze), at each sound"),
    ("double_blink", 10, 3.0, "DOUBLE blink at each sound"),
    ("jaw", 5, 5.0, "Clench your jaw and HOLD ~2 s at each sound"),
]
SECONDS = {name: secs for name, _, secs, _ in STEPS}

# Skip the first seconds of rest (settling after the cue)
REST_SKIP_S: float = 5.0

# The Muse reports at most ±1000 µV; near it the signal is clipped
RAIL_UV: float = 900.0


def beep() -> None:
    """Short sound, so cues work with eyes closed."""
    sound = Path("/System/Library/Sounds/Tink.aiff")
    if shutil.which("afplay") and sound.exists():
        subprocess.Popen(["afplay", str(sound)])
    else:
        print("\a", end="", flush=True)


def run_protocol() -> pd.DataFrame:
    """Give cues in the terminal; return (t, event) for each cue."""
    events: list[dict] = []
    for name, repeats, secs, text in STEPS:
        print(f"\nNext: {text}  ({repeats} x {secs:.0f} s)")
        input("  Press Enter to start...")
        for i in range(repeats):
            beep()
            events.append({"t": now(), "event": name})
            print(f"  [{i + 1}/{repeats}] {text}", flush=True)
            time.sleep(secs)
        beep()
    print("\nDone. You can relax.")
    return pd.DataFrame(events, columns=["t", "event"])


def _between(times: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """Sample mask for t0 <= t < t1."""
    return (times >= t0) & (times < t1)


def pick_blink_threshold(slow, times, starts, open_t, sign, rest_p90, sfreq=SFREQ) -> float:
    """Double-blink threshold that catches the most cues with the fewest false hits."""
    candidates = np.arange(max(3 * rest_p90, 50.0), 1000.0, 10.0)
    scores = []
    for thr in candidates:
        doubles = find_double_blinks(slow, times, thr, sign, sfreq=sfreq)

        # Cue windows of one kind that fired a double blink
        def fired(name: str) -> int:
            return sum(bool(((doubles >= t) & (doubles < t + SECONDS[name])).any()) for t in starts[name])

        # False commands cost double: they skip reels you wanted
        rest = ((doubles >= open_t + REST_SKIP_S) & (doubles < open_t + SECONDS["eyes_open"])).sum()
        scores.append(fired("double_blink") - 2 * (fired("blink") + fired("jaw") + rest))
    # Lowest of the best: blinks while watching are smaller than cued ones
    best = np.flatnonzero(np.asarray(scores) == max(scores))
    return float(candidates[best].min())


def analyze(eeg: np.ndarray, times: np.ndarray, events: pd.DataFrame, sfreq: float = SFREQ) -> dict:
    """Recording + cue times -> thresholds and quality report."""
    starts = {name: events.loc[events["event"] == name, "t"].to_numpy() for name in SECONDS}
    open_t, closed_t = starts["eyes_open"][0], starts["eyes_closed"][0]
    rest = _between(times, open_t + REST_SKIP_S, open_t + SECONDS["eyes_open"])
    closed = _between(times, closed_t + REST_SKIP_S, closed_t + SECONDS["eyes_closed"])
    result: dict = {}

    # Contact: % of bad 1 s chunks per channel during eyes-open rest
    masks = artifact_masks(eeg, sfreq, CHANNELS)
    result["bad_pct_rest"] = {ch: round(100 * float(masks["bad_by_channel"][c, rest].mean()), 1) for c, ch in enumerate(CHANNELS)}

    # Real EEG check: relative alpha (8-13 Hz) eyes closed / eyes open,
    # median over clean seconds so one artifact can't decide it
    clean = bandpass(eeg, sfreq)
    n = int(sfreq)
    result["alpha_ratio"] = {}
    for c, ch in enumerate(CHANNELS):
        medians = []
        for mask in (closed, rest):
            x, bad = clean[c, mask], masks["bad_by_channel"][c, mask]
            k = len(x) // n
            good = ~bad[: k * n].reshape(k, n).any(axis=1)
            f, p = welch(x[: k * n].reshape(k, n)[good], sfreq, nperseg=n, axis=-1)
            # Relative alpha: eye movements inflate all power with eyes open
            alpha = p[:, (f >= 8) & (f < 13)].sum(axis=1) / p[:, (f >= 1) & (f < 40)].sum(axis=1)
            medians.append(np.median(alpha) if good.any() else np.nan)
        result["alpha_ratio"][ch] = round(float(medians[0] / medians[1]), 2)

    # Blink size and direction at each single-blink cue
    slow = frontal_slow(eeg, sfreq)
    amps = []
    for t in starts["blink"]:
        seg = slow[_between(times, t, t + 2.5)]
        amps.append(seg.max() if seg.max() >= -seg.min() else seg.min())
    amps = np.asarray(amps)
    sign = 1 if np.median(amps) >= 0 else -1
    size = np.abs(amps)
    rest_p90 = float(np.percentile(np.abs(slow[rest]), 90))  # p99 would include natural blinks

    # Threshold: try many, keep the lowest of the best-scoring ones
    # (a missed blink cue can't drag it down this way)
    threshold = pick_blink_threshold(slow, times, starts, open_t, sign, rest_p90, sfreq)
    result.update(
        blink_sign=sign,
        blink_threshold=round(threshold, 1),
        blink_amp_median=round(float(np.median(size)), 1),
        rest_slow_p90=round(rest_p90, 1),
    )

    # Score the double-blink detector against the cues
    doubles = find_double_blinks(slow, times, threshold, sign, sfreq=sfreq)

    def hits(name: str) -> int:
        """Cue windows of this kind that triggered a double blink."""
        return sum(bool(((doubles >= t) & (doubles < t + SECONDS[name])).any()) for t in starts[name])

    rest_minutes = (SECONDS["eyes_open"] - REST_SKIP_S) / 60
    result["double_blink"] = {
        "caught": f"{hits('double_blink')}/{len(starts['double_blink'])}",
        "false_on_single_blinks": f"{hits('blink')}/{len(starts['blink'])}",
        "false_on_jaw": f"{hits('jaw')}/{len(starts['jaw'])}",
        "false_per_min_rest": round(float(((doubles >= open_t + REST_SKIP_S) & (doubles < open_t + SECONDS['eyes_open'])).sum()) / rest_minutes, 2),
    }

    # Jaw: fast RMS during clenches vs rest, per temporal channel
    result["jaw"] = {}
    for ch in TEMPORAL:
        c = CHANNELS.index(ch)
        rms = _moving_rms(band_filter(eeg[c], sfreq, JAW_BAND), int(JAW_RMS_S * sfreq))
        clench = np.median([np.median(rms[_between(times, t + 0.3, t + 1.5)]) for t in starts["jaw"]])
        quiet = float(np.percentile(rms[rest], 95))
        result["jaw"][ch] = {
            "clench_uv": round(float(clench), 1),
            "rest_p95_uv": round(quiet, 1),
            "usable": bool(clench > 2 * quiet),
        }

    # Jaw-hold gesture: threshold between rest and clench, then score it
    rms = jaw_rms(eeg, sfreq)
    quiet = float(np.percentile(rms[rest], 99))
    clench = float(np.median([np.median(rms[_between(times, t + 0.3, t + 1.8)]) for t in starts["jaw"]]))
    jaw_thr = max(1.2 * quiet, (quiet + clench) / 2)
    on_uv, off_uv = jaw_thresholds(jaw_thr, rolling_baseline(rms, sfreq))
    holds = jaw_holds(rms, times, on_uv, off_uv)

    def jaw_hits(name: str) -> int:
        """Cue windows of this kind that triggered a jaw hold."""
        return sum(bool(((holds >= t) & (holds < t + SECONDS[name])).any()) for t in starts[name])

    result["jaw_threshold"] = round(jaw_thr, 1)
    result["jaw_hold"] = {
        "caught": f"{jaw_hits('jaw')}/{len(starts['jaw'])}",
        "false_on_blinks": f"{jaw_hits('blink') + jaw_hits('double_blink')}/{len(starts['blink']) + len(starts['double_blink'])}",
        "false_per_min_rest": round(float(((holds >= open_t + REST_SKIP_S) & (holds < open_t + SECONDS['eyes_open'])).sum()) / rest_minutes, 2),
    }

    # Clipping: raw forehead samples at the ±1000 µV limit during blinks
    during = np.zeros_like(times, dtype=bool)
    for t in starts["blink"]:
        during |= _between(times, t, t + 2.5)
    frontal = [CHANNELS.index(c) for c in BRAIN]
    result["clipped_pct_blinks"] = round(100 * float((np.abs(eeg[frontal][:, during]) > RAIL_UV).mean()), 1)

    # Anything that makes the thresholds untrustworthy
    problems = []
    for ch in BRAIN:
        if result["bad_pct_rest"][ch] > 20:
            problems.append(f"{ch} bad contact during rest ({result['bad_pct_rest'][ch]}%)")
    if result["clipped_pct_blinks"] > 5:
        problems.append(f"blinks clip at ±1000 µV ({result['clipped_pct_blinks']}% of samples): blink softer or refit the band")
    if rest_p90 > 50:
        problems.append(f"forehead signal not calm at rest ({rest_p90:.0f} µV)")
    if hits("double_blink") < 8:
        problems.append(f"double blink caught only {result['double_blink']['caught']}")
    result["problems"] = problems
    return result


def print_report(r: dict) -> None:
    """Readable summary with pass/fail hints."""
    # One line per check, with the value we want
    print("\n=== Calibration report ===")
    print("Bad contact during rest (%):", r["bad_pct_rest"], "  want AF7/AF8 under 10")
    print("Alpha eyes closed / open:", r["alpha_ratio"], "  want > 1.2 (real EEG)")
    print(
        f"Blinks: median {r['blink_amp_median']} µV, rest wiggle {r['rest_slow_p90']} µV, clipped {r['clipped_pct_blinks']}%, "
        f"threshold {r['blink_threshold']} µV, sign {r['blink_sign']:+d}"
    )
    print("Double-blink detector:", r["double_blink"], "  want caught 9-10/10, false ~0")
    print("Jaw (per ear sensor):", r["jaw"])
    if "jaw_hold" in r:
        print(f"Jaw-hold detector (threshold {r['jaw_threshold']} µV):", r["jaw_hold"], "  want caught 5/5, false 0")
    # Verdict: only a passing run feeds couch mode
    if r["problems"]:
        print("\nNOT USABLE, redo after fixing:")
        for p in r["problems"]:
            print("  -", p)
    else:
        print("\nPASS: thresholds look trustworthy.")
