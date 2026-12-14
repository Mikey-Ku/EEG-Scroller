"""Which single metrics separate skip from watch, past the noise?

Run: python scripts/sweep_metrics.py              (all saved sessions)
     python scripts/sweep_metrics.py --real-only  (Muse sessions only)
     python scripts/sweep_metrics.py --synthetic  (fake sessions, sanity check)

For every feature: AUC against the skip label, a permutation p-value
(labels shuffled within each session), and how many sessions agree on
the direction. No model is trained; this is the step before retraining.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from eegscroll.data import load_all_sessions
from eegscroll.synthetic import make_synthetic_session
from eegscroll.train import build_dataset

N_PERMUTATIONS = 2000
TOP = 25

# Feature families, matched on column name
FAMILIES = {
    "webcam": ("face_present", "blink_rate", "head_motion"),
    "eeg_artifact": ("eeg_blink", "jaw_frac"),
    "sample_entropy": ("_sampen",),
    "spectral_entropy": ("_spec_entropy",),
    "hjorth": ("_mobility", "_complexity"),
    "drift": ("_drift",),
    "asymmetry": ("asym_",),
    "log_power": ("_logmed",),
    "power": ("_abs", "_rel", "_engagement"),
}


def auc_all(ranks: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUC of every column at once from its ranks (Mann-Whitney)."""
    n1 = y.sum()
    n0 = len(y) - n1
    return (y @ ranks - n1 * (n1 + 1) / 2) / (n1 * n0)


def family_of(name: str) -> str:
    for fam, keys in FAMILIES.items():
        if any(k in name for k in keys):
            return fam
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real-only", action="store_true", help="only Muse sessions")
    parser.add_argument("--synthetic", action="store_true", help="five fake sessions instead")
    args = parser.parse_args()

    # Same dataset the trainer sees: per-session z-scored features
    if args.synthetic:
        sessions = [make_synthetic_session(f"syn{i}", seed=i) for i in range(5)]
    else:
        sessions = load_all_sessions(real_only=args.real_only)
    X, y, groups, videos = build_dataset(sessions, labels="time", features=None, clean=True)
    print(f"{len(sessions)} sessions, {len(videos)} usable reels, {int(y.sum())} skips, {X.shape[1]} features")
    if len(videos) < 6 or len(np.unique(y)) < 2:
        print("Need at least six reels with both labels.")
        return

    # Observed AUC per feature
    ranks = np.apply_along_axis(rankdata, 0, X.to_numpy())
    auc = auc_all(ranks, y)

    # Null: shuffle labels inside each session, many times
    rng = np.random.default_rng(0)
    idx_by_session = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    null = np.empty((N_PERMUTATIONS, X.shape[1]))
    for i in range(N_PERMUTATIONS):
        yp = y.copy()
        for idx in idx_by_session:
            yp[idx] = rng.permutation(yp[idx])
        null[i] = auc_all(ranks, yp)
    p = (np.abs(null - 0.5) >= np.abs(auc - 0.5)).mean(axis=0)

    # Does each session point the same way as the pooled result?
    agree = np.zeros(X.shape[1], dtype=int)
    n_sessions = 0
    for idx in idx_by_session:
        if len(np.unique(y[idx])) < 2:
            continue
        n_sessions += 1
        auc_s = auc_all(np.apply_along_axis(rankdata, 0, X.to_numpy()[idx]), y[idx])
        agree += np.sign(auc_s - 0.5) == np.sign(auc - 0.5)

    table = pd.DataFrame(
        {
            "feature": X.columns,
            "family": [family_of(c) for c in X.columns],
            "auc": np.where(auc >= 0.5, auc, 1 - auc).round(3),
            "higher_means": np.where(auc >= 0.5, "skip", "watch"),
            "p": p.round(4),
            "sessions_agree": [f"{a}/{n_sessions}" for a in agree],
        }
    ).sort_values("auc", ascending=False)

    print(f"\nTop {TOP} features (AUC 0.5 = chance; p from {N_PERMUTATIONS} label shuffles):")
    print(table.head(TOP).to_string(index=False))

    print("\nBest feature per family:")
    best = table.groupby("family").head(1).sort_values("auc", ascending=False)
    print(best.to_string(index=False))
    print(f"\n{int((table['p'] < 0.05).sum())} of {len(table)} features have p < 0.05 "
          f"(about {int(0.05 * len(table))} expected by chance).")


if __name__ == "__main__":
    main()
