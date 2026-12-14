"""Test and retrain the skip model on every saved session in data/sessions/.

Run: python scripts/run_session.py --real-only
     python scripts/run_session.py --real-only --labels time   (5-second rule instead of k/j ratings)
"""

import argparse

from eegscroll.skip.labels import GAP_S, LABELS, STAY_S, WINDOW_S
from eegscroll.skip.train import retrain


def main() -> None:
    # Same settings record.py uses by default
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real-only", action="store_true", help="skip simulated-EEG sessions")
    parser.add_argument("--window", type=float, default=WINDOW_S, help="seconds of EEG from reel start")
    parser.add_argument("--stay", type=float, default=STAY_S, help="stayed this long = watch, sooner = skip")
    parser.add_argument("--gap", type=float, default=GAP_S, help="seconds before a scroll never used")
    parser.add_argument("--labels", choices=["rating", "time"], default=LABELS, help="rating = your j/k keys; time = stayed --stay s")
    args = parser.parse_args()
    retrain(real_only=args.real_only, window_s=args.window, stay_s=args.stay, gap_s=args.gap, labels=args.labels)


if __name__ == "__main__":
    main()
