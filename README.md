# EEG-Scroller
Watch Instagram Reels on a TV and control them with a Muse 2 EEG headband, no hands:
**double blink** for the next reel, **hold your jaw clenched** to pause or play,
**tilt your head** left to go back or right to like.

Final project for Data Structures & Algorithms (Olin, Fall 2026) by Michael Ku and David Barsoum.

**Demo video:** coming soon <!-- TODO: unlisted YouTube link -->

**Report:** [Final report (Google Doc)](https://docs.google.com/document/d/1BwPcRAYSN_T7GyC06ZxC1ytdEn_su9b71m6Gr_DPB1E/edit)
explains how everything works, with figures and results.

The project has two tracks:
1. **Couch Mode (main result).** Deliberate gestures read from the headset in real time.
2. **Passive skip prediction (experiment).** Can the first second of EEG after a reel starts
   predict whether you will skip it? None of our models beat chance; the report explains why.

## Repo layout
```
scripts/                  things you run (each file's docstring shows how)
  couch.py                Couch Mode: full-screen Reels controlled by the headset
  calibrate.py            fit check + 5-minute cued calibration (run each time you put it on)
  gesture_test.py         scored gesture test: spoken cues, then hits and false commands
  live_view.py            live view of what the headset reads
  plot_calibration.py     report figures from a calibration (saved to data/figures/)
  app.py                  desktop recording app for skip prediction (macOS)
  record.py               command-line recorder (Chrome), same sessions as the app
  run_session.py          test and retrain the skip model on saved sessions
  sweep_metrics.py        test single EEG measures against the skip label, one at a time
  inspect_session.py      plot one session's EEG with reel starts and artifact flags
  run_synthetic.py        check the skip code on fake sessions with a hidden effect
  check_pipeline.py       record a fake Reels page end to end, no headset or login
  fake_reels/             the fake Reels page check_pipeline.py uses
src/eegscroll/
  clock.py                one shared clock (LSL) for every stream
  data.py                 session folders: save and load
  clean.py                filters and artifact flags (blink, jaw, bad contact)
  eeg_sources.py          real Muse over LSL, or a simulated one
  fit_check.py            waits until the forehead sensors sit well
  browser.py              Reels in Chrome: logs reels and keys, sends commands
  session.py              records browser + EEG together and saves the session
  couch/                  Couch Mode
    blinks.py             double-blink detection and the saved calibration
    gestures.py           double blink, jaw hold, head tilt, contact status
    calibration.py        cued protocol and the threshold search
  skip/                   passive skip prediction
    labels.py             one skip/watch row per reel (k/j rating or 5-second rule)
    windows.py            cuts the first second of EEG from each reel
    features.py           band power, robust metrics, artifact counts
    models.py             baseline, logistic regression, random forest
    evaluate.py           leave-one-session-out testing, permutation p-value
    train.py              builds the dataset, tests, saves the model
    synthetic.py          fake sessions with a known effect
    quality.py            quality report for a saved session
  gui/                    desktop app (scripts/app.py)
```

## Setup
```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```
Couch Mode and the command-line recorder open Reels in Google Chrome, so Chrome must be installed.
Recordings, calibrations and trained models stay on your computer in `data/` and `models/`; they are never committed.

## Couch Mode
```bash
muselsl stream --lsltime --acc            # terminal 1, leave it open (--acc = head tilts)
python scripts/calibrate.py --eeg muse    # terminal 2, once per wear: sets your thresholds
python scripts/couch.py                   # full-screen Reels; press q to stop
python scripts/couch.py --eeg sim         # try the screen without a headset
```
| Gesture | Action |
|---|---|
| Double blink | Next reel |
| Clench jaw and **hold** ~1 s, then let go | Pause / play |
| Tilt head to the left shoulder and straight back | Previous reel (also undoes a wrong "next") |
| Tilt head to the right shoulder and straight back | Like |

Mirror the laptop to the TV (HDMI or AirPlay). A dot in the corner shows headset contact
(green good, orange adjust the fit, red no signal); each command flashes a big label.
Jaw too hard to trigger? `--jaw-sensitivity 1.15`. Too many false pauses? `0.85`.
If left and right tilts are swapped, check the head-roll line in `live_view.py` and flip `LEFT_SIGN` in `couch/gestures.py`.

Calibration plays sound cues (eyes open 60 s, eyes closed 60 s, 10 blinks, 10 double blinks,
5 jaw holds), prints a report and saves `data/calibration/latest.json`, which Couch Mode loads.
Look for: alpha ratio above 1.2, double blinks caught 9-10/10, jaw holds 5/5, no false commands.

Other tools:
```bash
python scripts/gesture_test.py        # spoken cues while Reels play, then hits and false commands
python scripts/live_view.py           # traces, contact, blinks, spectrum and head roll, live
python scripts/plot_calibration.py    # redraw the report figures from the latest calibration
```

### Results (Michael, Dec 1-3)
| Test | Result |
|---|---|
| Calibration double blinks | 10/10 caught; 0 false on single blinks, jaw clenches or rest |
| Calibration jaw holds | 5/5 caught; 0 false |
| Scored gesture test, live while Reels played | double blink 6/8, jaw hold 8/8, 1 unasked command |
| Same test replayed after the 70% second-blink rule | double blink 7/8, jaw hold 8/8, 2 unasked |
| Gesture-controlled sessions (7 sessions, ~35 min) | 128 next, 38 pause, 27 play sent by the headset |
| Head tilt | not scored yet |

## Passive skip prediction
Record sessions while you scroll normally and rate each reel as you leave it:
**`k` = liked**, **`j` = didn't like** (down arrow = no opinion, not used).
```bash
python scripts/app.py              # desktop app: headset, live EEG, embedded Reels (--sim without a headset)
python scripts/record.py --eeg muse --notes "..."   # or the command-line recorder (run muselsl stream --lsltime first)
```
The app starts `muselsl stream --lsltime` itself. After each session it shows a quality report and asks
**Keep and retrain**, **Keep** or **Delete**. Check any saved session with `python -m eegscroll.skip.quality [folder]`.

Test the models:
```bash
python scripts/run_session.py --real-only                 # k/j ratings as labels
python scripts/run_session.py --real-only --labels time   # 5-second rule instead
python scripts/run_synthetic.py                           # fake sessions: the model should beat chance
python scripts/sweep_metrics.py --real-only               # many other measures, one at a time
python scripts/inspect_session.py data/sessions/<id>      # look at one session's EEG
```

**Setup we fixed in advance:** the first 1 s of EEG after each reel starts (`WINDOW_S` in `skip/labels.py`),
8 features (relative theta, alpha and beta power plus the engagement index on AF7 and AF8), logistic regression,
leave-one-session-out testing scored by balanced accuracy, and a 100-shuffle permutation test.

**Labels.** A reel ends when the next one appears; the last reel of a session is dropped.
With `--labels time`, a reel is *watched* if you stayed 5 s (`STAY_S`) and *skipped* if you left sooner;
a shorter reel counts as watched if you finished 90% of it. Reels left within 1.5 s are dropped,
because the half second before a key press contains planning the press, which would leak the answer.
Reels the program scrolled itself (`record.py --auto-scroll`) are never used as labels.

The auto-scroller hook is `ReelWatcher(decide=...)` in `browser.py`: `decide(reel, seconds_watched) -> True`
scrolls now. It runs on a timer today; a working model would plug in there.

## Check it without a headset
```bash
python scripts/check_pipeline.py   # Chrome plays a fake Reels page, records ~1 min of simulated EEG, retrains
python scripts/run_synthetic.py    # fake sessions with a known alpha effect
```
`check_pipeline.py` should end with 12 usable reels (6 skips) and a saved model.

## Session folder
Every recording is saved to `data/sessions/<date-time>[_name]/`. All `t` values use the same LSL clock.

| File | Contents |
|---|---|
| `eeg.csv` | `t, TP9, AF7, AF8, TP10`, one row per sample at 256 Hz |
| `videos.csv` | `t, video_id, duration, caption`, one row per reel; `duration` is empty if the video never played (ad, photo, stall) |
| `keys.csv` | `t, key`, every key press |
| `auto_scrolls.csv` | `t, video_id, watched`, scrolls the program made (`--auto-scroll` only) |
| `commands.csv`, `acc.csv` | Couch Mode: `t, video_id, action` per headset command; `t, x, y, z` accelerometer |
| `cues.csv` | gesture test: `t, cue` per spoken cue |
| `meta.json` | session id, EEG source (`simulated` or `muse`), calibration used, notes |

## Credits
Artifact thresholds follow open Muse 2 projects ([neuroscope](https://github.com/dopalici/neuroscope),
[neurofeedback-muse](https://github.com/matpb/neurofeedback-muse)). Noise-robust metrics follow
[Libert & Van Hulle 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC7514236/). The windows → band power → classifier
structure follows MNE's [sleep staging tutorial](https://mne.tools/stable/auto_tutorials/clinical/60_sleep.html).
