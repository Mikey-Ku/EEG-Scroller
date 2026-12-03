"""Scored gesture test: spoken cues while Reels play, then hit/false counts.

Run: muselsl stream --lsltime --acc    (other terminal, keep it open)
     python scripts/gesture_test.py     (~4 min of cues)
     python scripts/gesture_test.py --jaw-sensitivity 1.15

Your Mac says "double blink", "hold jaw", "tilt left", "tilt right" or
"just watch". Do what it says, hands off the keyboard. Hold the jaw until
the Pause/Play label shows, then let go. Tilt = head to the shoulder and
straight back up. Tilt right really likes the reel.
It ends by itself after the last cue. Cues go to cues.csv in the session folder.
"""

import argparse
import random
import subprocess
import threading

import pandas as pd

from eegscroll.clock import now
from eegscroll.session import record_session

# Cue plan: shuffled, with a pause between cues
CUES = ["double blink"] * 8 + ["hold jaw"] * 8 + ["just watch"] * 4
TILT_CUES = ["tilt left"] * 5 + ["tilt right"] * 5  # only with an accelerometer
GAP_S: tuple[float, float] = (8.0, 12.0)
START_DELAY_S: float = 12.0  # time to log in / let the page load

# A command within this long after a cue counts for it
ANSWER_S: float = 6.0  # spoken cue + reaction + gesture took 3-5 s on 12/1
EXPECT = {
    "double blink": {"next"},
    "hold jaw": {"pause", "play"},
    "tilt left": {"prev"},
    "tilt right": {"like", "liked", "no like button"},
    "just watch": set(),
}


def run_cues(watcher, cues: list[dict]) -> None:
    """Speak each cue, log its time, then stop the session."""
    if watcher.stop.wait(START_DELAY_S):
        return

    # Tilt cues only if the accelerometer is streaming by now
    has_acc = watcher.decide.source.recent_acc(1.0)[1].size > 0
    plan = CUES + (TILT_CUES if has_acc else [])
    random.shuffle(plan)
    if not has_acc:
        print("  (no accelerometer: skipping tilt cues)")
    for i, cue in enumerate(plan):
        cues.append({"t": now(), "cue": cue})
        print(f"  cue {i + 1}/{len(plan)}: {cue}")
        subprocess.Popen(["say", cue])
        if watcher.stop.wait(random.uniform(*GAP_S)):
            return
    watcher.stop.set()


def score(cues: pd.DataFrame, commands: pd.DataFrame) -> None:
    """Print hits per gesture and every command no cue asked for."""
    used = set()
    print("\n=== Gesture test ===")
    for kind in [k for k in EXPECT if k != "just watch"]:
        rows = cues[cues["cue"] == kind]
        if rows.empty:
            continue
        hits = 0
        for t in rows["t"]:
            # First matching command in the answer window
            ok = commands[(commands["t"] >= t) & (commands["t"] < t + ANSWER_S) & commands["action"].isin(EXPECT[kind])]
            if len(ok):
                hits += 1
                used.add(ok.index[0])
                print(f"  {kind}: answered in {ok['t'].iloc[0] - t:.1f} s")
        print(f"{kind}: {hits}/{len(rows)} worked")
    false = commands.drop(index=list(used))
    counts = {k: int(v) for k, v in false["action"].value_counts().items()}
    print(f"Unasked commands (false triggers): {len(false)} {counts if counts else ''}")


def main() -> None:
    # Command-line options
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eeg", choices=["sim", "muse"], default="muse", help="EEG input")
    parser.add_argument("--jaw-sensitivity", type=float, default=1.0, help=">1 = easier jaw hold, <1 = stricter")
    parser.add_argument("--notes", default="", help="anything odd")
    args = parser.parse_args()

    # Cues run in the background while the browser runs
    cues: list[dict] = []
    start = lambda w: threading.Thread(target=run_cues, args=(w, cues), daemon=True).start()
    out = record_session(
        args.eeg,
        use_webcam=False,
        notes=f"gesture test {args.notes}".strip(),
        control="gestures",
        tv=True,
        jaw_sensitivity=args.jaw_sensitivity,
        on_start=start,
    )

    # Save cues next to the session, then score
    cue_df = pd.DataFrame(cues, columns=["t", "cue"])
    cue_df.to_csv(out / "cues.csv", index=False)
    path = out / "commands.csv"
    commands = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["t", "video_id", "action"])
    score(cue_df, commands)


if __name__ == "__main__":
    main()
