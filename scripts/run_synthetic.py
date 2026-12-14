"""Check the skip-prediction code on fake sessions with a hidden alpha effect.

Run: python scripts/run_synthetic.py   (the model should beat chance here)
"""

from eegscroll.skip.synthetic import make_synthetic_session
from eegscroll.skip.train import build_dataset, evaluate

N_SESSIONS = 5


def main() -> None:
    # Fake sessions with a known alpha effect
    sessions = [make_synthetic_session(f"syn{i}", seed=i) for i in range(N_SESSIONS)]

    # Same dataset code as real recordings
    X, y, groups, videos = build_dataset(sessions)
    print(f"{len(videos)} reels, {X.shape[1]} features, {int((y == 1).sum())} skips")

    # Leave-one-session-out report
    evaluate(X, y, groups)


if __name__ == "__main__":
    main()
