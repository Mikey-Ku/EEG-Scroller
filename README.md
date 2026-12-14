# EEG-Scroller
**Goal:** predict whether you will *skip* or *keep watching* an Instagram Reel from the
**first second of EEG** after it starts, recorded with a Muse 2 headband.

The pipeline records EEG, reel timing and key presses while you scroll Reels normally,
labels each reel skip/watch from how long you stayed, cuts the EEG window at reel start,
turns it into band power, and tests whether a simple model beats guessing.
Webcam face data is a side signal: it is there to check that an EEG result is not just blinks.

## Pipeline
```
record (session) → save (data) → label (labels) → filter + contact gate (clean) → cut windows (windows)
→ band power + robust metrics (features) → model (models) → leave-one-session-out test (evaluate) → retrain + save (train)
```

## Setup
```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```
Needs Google Chrome installed. The first webcam run downloads a ~4 MB face model into `models/`.

## Check the pipeline (no Muse, no Instagram login)
```bash
python scripts/check_pipeline.py   # Chrome opens a fake Reels page, records ~1 min with simulated EEG, retrains
python scripts/run_synthetic.py    # fake sessions with a known alpha effect; models should score well above 0.5
```
`check_pipeline.py` should end with `12 usable reels, 6 skips` and a saved model.

## The app (easiest way to record, macOS)
```bash
python scripts/app.py          # real Muse
python scripts/app.py --sim    # simulated EEG, to try it without the headset
```
One window holds everything; leave it open across sessions:
- **Headset:** starts `muselsl stream --lsltime` itself (or reuses a stream already running).
  A light per sensor shows signal size: green under 50 uV, yellow under 100, red above, plus a hint
  when there's 60 Hz hum or poor contact.
- **Live EEG:** the last 5 s of each channel, filtered 1-40 Hz.
- **Webcam:** preview, face found, live blink score; warns if the camera stops.
- **Session:** name + notes, Start/Stop (or `q` in Reels). Saved as `data/sessions/<date-time>_<name>/`.
  After Stop it shows a quality report and asks: **Keep and retrain**, **Keep**, or **Delete**.
- **Reels:** embedded on the right using Safari's engine (log in once; it's remembered).
  Click the reels before scrolling with the arrow keys.

Check any saved session from the terminal: `python -m eegscroll.quality [session folder]` (default: newest).

## Record a real session
```bash
python scripts/record.py              # you scroll; simulated EEG + webcam
python scripts/record.py --eeg muse   # real Muse: run `muselsl stream` first
python scripts/record.py --no-webcam --notes "Mikey, library"
```
1. A Chrome window opens on instagram.com/reels. First time only: log in (saved in `.browser_profile/`).
2. Scroll normally (arrow keys, wheel or trackpad all work). The terminal prints each reel's length.
3. Press `q` in the browser (or close the window) to end.
4. The session is saved to `data/sessions/<date-time>/`, then the model retrains on **all** sessions
   and is saved to `models/latest.joblib`.

### Recording day checklist (Muse 2)
1. Terminal 1: `muselsl stream --lsltime` (leave it open).
2. Terminal 2: `python scripts/calibrate.py --eeg muse --notes "<name>"` (~5 min).
   It waits until AF7/AF8 settle (fit check), then gives sound cues: eyes open 60 s,
   eyes closed 60 s, 10 blinks, 10 double blinks, 5 jaw clenches. It prints a report and
   saves thresholds to `data/calibration/latest.json`. Look for: AF7/AF8 under 10% bad,
   alpha ratio > 1.2, double blinks caught 9-10/10.
3. Passive data: `python scripts/record.py --eeg muse --real-only --no-webcam --notes "..."`, 15 min, scroll normally.
4. Control demo: `python scripts/record.py --eeg muse --control blink --no-retrain` — double blink to skip.

Only AF7/AF8 are used for brain features and the contact gate; TP9/TP10 only detect jaw tension.

### With the Muse 2
In one terminal, keep the headset streaming (`--lsltime` is required; without it EEG
timestamps won't line up with the reels):
```bash
muselsl stream --lsltime
```
Then in another terminal, for real sessions:
```bash
python scripts/record.py --eeg muse --real-only --notes "..."
```

## Couch mode (watch Reels on a TV, control with the headset)
```bash
muselsl stream --lsltime --acc            # terminal 1 (--acc = accelerometer for head tilts)
python scripts/calibrate.py --eeg muse    # once per wear: fits blink and jaw thresholds
python scripts/couch.py                   # full-screen Reels; --eeg sim to try without a headset
```
| Gesture | Action |
|---|---|
| Double blink | Next reel |
| Clench jaw and **hold** ~1 s, then let go | Pause / play |
| Tilt head to the left shoulder and straight back | Previous reel (also undoes a wrong "next") |
| Tilt head to the right shoulder and straight back | Like |

Tilts use the Muse accelerometer: past 20° from your resting angle and back within 2 s.
Leaning or lying down never counts (no quick return). Without `--acc` tilts are just off.
Check which way is "left" once in `live_view.py` (head roll line); if it's swapped, flip `LEFT_SIGN` in `gestures.py`.

A dot in the corner shows headset contact (green ok, orange check fit, red no signal); each command flashes a big label.
Mirror the laptop to the TV (HDMI or AirPlay). Commands are saved to `commands.csv` in the session folder.
A short clench is ignored on purpose: strong blinks also raise the ear sensors for up to ~0.45 s.
The jaw threshold follows your resting jaw level over the last 30 s (it about doubles while watching
vs. calibration). The dot turns orange only for real contact trouble (13-30 Hz noise, so blinks don't count);
while it is orange, gestures are ignored. Jaw too hard? `--jaw-sensitivity 1.15`. Too many false pauses? `0.85`.

Scored test (spoken cues while Reels play, prints hits and false triggers):
```bash
python scripts/gesture_test.py
```

To see what the headset reads live (traces, contact, blinks, spectrum, band history):
```bash
python scripts/live_view.py
```

## Auto-scroller
```bash
python scripts/record.py --auto-scroll 5 --max-reels 20 --no-webcam   # program scrolls every 5 s, stops after 20 reels
```
The program presses ArrowDown itself. Right now the rule is a timer; later the EEG model decides.
The seam is `ReelWatcher(decide=...)` in `browser.py`: `decide(reel, seconds_watched) -> True` means scroll now.
Reels the program scrolled away are listed in `auto_scrolls.csv` and **never used as training labels**
(they were not the viewer's choice).

macOS will ask for camera permission for your terminal/VS Code the first time.

```bash
python scripts/run_session.py    # retrain on saved sessions without recording (--real-only to skip simulated EEG)
```

## Session folder
| File | Contents |
|---|---|
| `eeg.csv` | `t, TP9, AF7, AF8, TP10` – one row per sample at 256 Hz |
| `videos.csv` | `t, video_id, duration, caption` – one row per reel; `video_id` is Instagram's reel code, `duration` is empty if its video never played (ad, photo, stall), `caption` is best-effort on-screen text |
| `auto_scrolls.csv` | `t, video_id, watched` – scrolls made by the program (only in `--auto-scroll` sessions) |
| `keys.csv` | `t, key` – every key press |
| `face.csv` | `t, face, blink, yaw, pitch` – per webcam frame (if webcam on) |
| `commands.csv`, `acc.csv` | couch mode: `t, video_id, action` per headset command; `t, x, y, z` accelerometer (with `--acc`) |
| `meta.json` | session id, EEG source (`simulated`/`muse`), notes |

All `t` values use the same LSL clock, so streams line up.

## Modules (`src/eegscroll/`)
| File | What it does |
|---|---|
| `clock.py` | Shared clock (LSL) for every stream |
| `browser.py` | Opens Reels in Chrome; a page script reports key presses and each reel's start, length and caption, keyed by the reel URL. Holds the `decide` hook that scrolls for you |
| `eeg_sources.py` | `SimulatedMuse` (stand-in until the headset arrives) and `MuseLSL` (real headset) |
| `webcam.py` | MediaPipe face tracking: eyes-closed score and head angles per frame |
| `session.py` | Runs browser + EEG + webcam together and saves the session |
| `data.py` | Save/load session folders |
| `labels.py` | Reel starts become one row per reel with a skip/watch label |
| `windows.py` | Cuts the first N seconds of EEG from each reel (never the pre-scroll seconds) |
| `clean.py` | 1-40 Hz filter + 60 Hz notch; flags bad contact (flat/loose), blinks (AF7/AF8 slow swing) and jaw tension (TP9/TP10 fast RMS) per sample |
| `features.py` | Welch band power (theta/alpha/beta), engagement index; robust metrics (log power medians, drift, frontal asymmetry, Hjorth, spectral and sample entropy); EEG blink/jaw counts; per-session z-score; blink rate and head motion from the webcam |
| `fit_check.py` | Live fit check before recording: waits until AF7/AF8 settle |
| `quality.py` | Quality report for a saved session (signal size, hum, gaps, webcam, usable reels) |
| `control.py` | Double-blink detection (shared by couch mode, calibration and the live viewer) |
| `calibration.py` | Cued calibration: fits your blink and jaw thresholds |
| `gestures.py` | Couch-mode gestures: double blink = next, jaw hold = pause, head tilt = back/like; contact status for the TV overlay |
| `models.py` | Dummy baseline, logistic regression, random forest |
| `evaluate.py` | Leave-one-session-out balanced accuracy, permutation test, feature importances |
| `train.py` | Builds the dataset from all sessions, picks the best model, saves it |
| `synthetic.py` | Fake sessions with a known effect, for checking the pipeline |
| `gui/` | Desktop recording app (`scripts/app.py`): headset, live EEG, webcam, embedded Reels |

### Noise handling
Consumer EEG is mostly artifact. The rules, borrowed from open Muse 2 projects
([neuroscope](https://github.com/dopalici/neuroscope), [neurofeedback-muse](https://github.com/matpb/neurofeedback-muse)),
live as constants at the top of `clean.py`. They apply to the feature sweep and the inspect plot
(`clean=True` in `train.session_features`); the trained model (`run_session.py`) keeps its fixed setup:
the 8 forehead band-power features on the raw signal.
- **Contact gate.** Each 1 s chunk of each channel is bad if its spread is under 1.5 µV (no contact) or over 90 µV (loose).
  A reel window touching a bad chunk is dropped from the sweep, which prints how many.
- **Blinks and jaw are features, not rejects.** A blink is a 0.5-6 Hz swing over 90 µV on AF7/AF8;
  jaw tension is 20-44 Hz RMS over 28 µV on TP9/TP10. Each reel gets `eeg_blink_count`, `eeg_blink_frac`, `jaw_frac`.
- **Metrics that resist noise** (after [Libert & Van Hulle 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC7514236/)):
  median log power over 1 s pieces, drift across the window, AF8 minus AF7 asymmetry, Hjorth mobility and
  complexity, spectral entropy and sample entropy per band.

Two scripts show whether any of this works on your data:
```bash
python scripts/inspect_session.py data/sessions/<id>   # plot channels, reel starts, blink/jaw/bad spans; compare EEG blinks with webcam blinks
python scripts/sweep_metrics.py                        # AUC + permutation p per feature, before training anything
python scripts/sweep_metrics.py --synthetic            # sanity check: alpha features should dominate
```
Tune the thresholds on the inspect plot of a real Muse session before trusting the sweep.

### Labeling rules
**Default: your rating.** Move on from each reel with **`k` = liked** or **`j` = didn't like**
(both scroll down and flash a label; down arrow = no opinion, not used for training).
Each reel's label is the last `k`/`j` pressed while it was on screen. Sessions without ratings are skipped.
`python scripts/run_session.py --labels time` uses the older watch-time rule below instead.
With only one rated session, the model is tested on 5 time blocks of it instead of held-out sessions.

Watch-time rule (`--labels time`), and the timing rules both use:
- A reel ends when the next reel appears (URL changes). The last reel of a session is dropped (it wasn't scrolled away).
- Reels whose video never played (ads, photos, stalls) are dropped, but they still end the reel before them.
- Each reel's EEG window is its **first 1 s** (`WINDOW_S` in `labels.py`, `--window`).
- **Watch** if you stayed at least **5 s** (`STAY_S`, `--stay`); **skip** if you left sooner.
  A reel shorter than that counts as watched if you finished 90% of it.
- Reels left within window + **0.5 s** (`GAP_S`, `--gap`), i.e. under 1.5 s, are dropped: the half second
  before a key press contains planning the press, which would leak the answer.
- Reels shorter than the window are dropped.

The windows → band power → classifier structure follows MNE's
[sleep staging tutorial](https://mne.tools/stable/auto_tutorials/clinical/60_sleep.html), using `scipy.signal.welch` instead of MNE.
