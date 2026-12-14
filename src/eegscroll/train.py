"""Turn sessions into a dataset, evaluate, and retrain."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from eegscroll.clean import BRAIN, artifact_masks, bandpass
from eegscroll.data import CHANNELS, SESSIONS_DIR, SFREQ, Session, load_all_sessions
from eegscroll.evaluate import evaluate_models, permutation_p_value, print_feature_importance
from eegscroll.features import artifact_features, band_power, robust_features, webcam_features, zscore_within_session
from eegscroll.labels import GAP_S, LABELS, STAY_S, WINDOW_S, boundaries, build_video_table, rating_labels
from eegscroll.models import get_models
from eegscroll.windows import covered_mask, cut_windows

# Where the retrained model is saved
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "latest.joblib"

# The one model we use, chosen in advance (picking the best of several inflates the score)
MODEL = "logistic_regression"

# 8 EEG features: relative theta/alpha/beta and engagement on the forehead sensors.
# No blink/webcam features, so the model can't win on eye movements.
FEATURES = [f"{ch}_{f}" for ch in ("AF7", "AF8") for f in ("theta_rel", "alpha_rel", "beta_rel", "engagement")]


def session_features(
    session: Session,
    window_s: float = WINDOW_S,
    stay_s: float = STAY_S,
    gap_s: float = GAP_S,
    labels: str = LABELS,
    clean: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One session -> (video table, raw feature table).

    clean=False: band power of the raw signal, all four sensors (the trained model; report Table 3).
    clean=True: drop bad-contact reels, filter AF7/AF8, add robust and artifact metrics (sweep_metrics.py).
    """
    rec = session.recording

    # Reel starts -> labeled videos
    starts, ends = boundaries(session.videos["t"].to_numpy())
    durations = session.videos["duration"].to_numpy()[:-1]

    # Drop reels the program scrolled away; only the viewer's choices are labels
    auto_ids = set(session.auto_scrolls["video_id"].astype(str))
    human = ~session.videos["video_id"].astype(str).isin(auto_ids).to_numpy()[:-1]
    videos = build_video_table(
        rec.session_id, starts[human], ends[human], durations[human], window_s, stay_s, gap_s
    )

    # Your j/k rating replaces the time rule; unrated reels are dropped
    if labels == "rating":
        rated = rating_labels(videos, session.keys)
        videos = videos.assign(label=rated)[~np.isnan(rated)].reset_index(drop=True)
        videos["label"] = videos["label"].astype(int)

    # Keep videos with full EEG coverage
    videos = videos[covered_mask(rec.eeg_times, videos, window_s, SFREQ)].reset_index(drop=True)
    if videos.empty:
        return videos, pd.DataFrame()

    # EEG band power per video window, on the raw signal
    if not clean:
        windows = cut_windows(rec.eeg, rec.eeg_times, videos, window_s, SFREQ)
        return videos, band_power(windows, SFREQ, CHANNELS)

    # Drop windows where AF7/AF8 lost contact; keep blink and jaw as flags
    masks = artifact_masks(rec.eeg, SFREQ, CHANNELS)
    flags = np.stack([masks["bad"], masks["blink"], masks["jaw"]]).astype(float)
    flags = cut_windows(flags, rec.eeg_times, videos, window_s, SFREQ)
    ok = flags[:, 0].max(axis=-1) == 0
    if not ok.all():
        print(f"  {rec.session_id}: dropped {int((~ok).sum())} reel(s) with bad AF7/AF8 contact")
    videos, flags = videos[ok].reset_index(drop=True), flags[ok]
    if videos.empty:
        return videos, pd.DataFrame()

    # Filtered AF7/AF8 per video window -> power, robust metrics, artifact counts
    brain = [CHANNELS.index(c) for c in BRAIN]
    windows = cut_windows(bandpass(rec.eeg[brain], SFREQ), rec.eeg_times, videos, window_s, SFREQ)
    X = pd.concat(
        [band_power(windows, SFREQ, BRAIN), robust_features(windows, SFREQ, BRAIN), artifact_features(flags)],
        axis=1,
    )

    # Add face features when the webcam ran
    if session.frames is not None:
        X = pd.concat([X, webcam_features(session.frames, videos, window_s)], axis=1)
    return videos, X


def build_dataset(
    sessions: list[Session],
    window_s: float = WINDOW_S,
    stay_s: float = STAY_S,
    gap_s: float = GAP_S,
    labels: str = LABELS,
    features: list[str] | None = FEATURES,
    clean: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """All sessions -> X, y, groups, videos. features=None keeps every column all sessions have."""
    parts = [session_features(s, window_s, stay_s, gap_s, labels, clean) for s in sessions]
    parts = [(v, X) for v, X in parts if not v.empty]
    if not parts:
        return pd.DataFrame(), np.array([]), np.array([]), pd.DataFrame()

    # The 8 chosen EEG features (or every shared column, for sweep_metrics.py)
    videos = pd.concat([v for v, _ in parts], ignore_index=True)
    if features is None:
        X = pd.concat([X for _, X in parts], ignore_index=True, join="inner")
    else:
        X = pd.concat([X[features] for _, X in parts], ignore_index=True)

    # Per-session z-score; missing values -> session average
    X = zscore_within_session(X, videos["session_id"]).fillna(0.0)
    return X, videos["label"].to_numpy(), videos["session_id"].to_numpy(), videos


def evaluate(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n_permutations: int = 100) -> None:
    """Logistic regression vs. always-guess baseline, one held-out session at a time."""
    # One session: hold out 5 blocks in time order instead of whole sessions
    if len(np.unique(groups)) < 2:
        print("One session: testing on 5 time blocks instead (train on 4, test the 5th).")
        groups = np.arange(len(y)) * 5 // len(y)
    models = {name: m for name, m in get_models().items() if name in ("baseline", MODEL)}

    # Per-session and mean balanced accuracy
    results = evaluate_models(models, X, y, groups)
    print("\nBalanced accuracy per held-out part:")
    print(results.pivot(index="held_out_session", columns="model", values="balanced_accuracy").round(3))
    means = results.groupby("model")["balanced_accuracy"].mean()

    # The one answer: does it beat guessing, and could shuffled labels do as well?
    p = permutation_p_value(models[MODEL], X, y, groups, n_permutations)
    print(f"\nLogistic regression {means[MODEL]:.3f} vs. baseline {means['baseline']:.3f}  (permutation p = {p:.3f})")
    if means[MODEL] > means["baseline"] and p < 0.05:
        print("Beats guessing.")
    else:
        print("Does NOT beat guessing yet.")

    # Which features it leaned on (+ means skip)
    print_feature_importance({MODEL: models[MODEL]}, X, y)


def retrain(
    root: Path = SESSIONS_DIR,
    real_only: bool = False,
    window_s: float = WINDOW_S,
    stay_s: float = STAY_S,
    gap_s: float = GAP_S,
    model_path: Path = MODEL_PATH,
    labels: str = LABELS,
) -> Path | None:
    """Rebuild from every saved session and save the best model."""
    sessions = load_all_sessions(root, real_only)

    # Warn when training on fake EEG
    fake = [s.meta["session_id"] for s in sessions if s.meta.get("eeg_source") != "muse"]
    if fake:
        print(f"Note: {len(fake)} session(s) use simulated EEG: {', '.join(fake)}")

    X, y, groups, videos = build_dataset(sessions, window_s, stay_s, gap_s, labels)
    used = len(np.unique(groups))
    if labels == "rating":
        print(f"Labels: your rating keys (k = liked, j = didn't like). {used} of {len(sessions)} sessions have ratings.")
        print(f"{len(videos)} rated reels, {int((y == 0).sum())} liked, {int((y == 1).sum())} didn't like")
    else:
        print(f"Labels: time (stayed {stay_s:g} s = watch). {used} of {len(sessions)} sessions used.")
        print(f"{len(videos)} usable reels, {int((y == 1).sum())} skips")

    # Need enough reels and both labels
    if len(videos) < 10 or len(np.unique(y)) < 2:
        print("Not enough labeled reels yet to train.")
        return None

    evaluate(X, y, groups)

    # Final model sees all data
    best = MODEL
    model = clone(get_models()[best]).fit(X, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "name": best,
            "features": list(X.columns),
            "window_s": window_s,
            "stay_s": stay_s,
            "gap_s": gap_s,
            "labels": labels,
            "sessions": sorted(set(groups)),
        },
        model_path,
    )
    print(f"Saved {best} to {model_path}")
    return model_path
