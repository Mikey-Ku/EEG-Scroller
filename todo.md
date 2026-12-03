# EEG Scroller To-do

Goal: skip vs. watch on Instagram Reels from the first 1 s of Muse 2 EEG.

## Understanding

- [ ] **The loop:** Understand the path from sensors to windowed features, prediction, and scroll. Know offline replay vs. a real-time closed loop and where delay comes from.
- [ ] **Syncing:** Understand why each device has its own clock, how LSL timestamps align streams, and what clock drift is.
- [ ] **Labels:** Understand why a skip is only a stand-in for engagement and how a key press can leak into the data.
- [ ] **EEG basics:** Learn what EEG measures, where the four Muse sensors sit, and what delta, theta, alpha, beta, and gamma are linked to.
- [ ] **EEG noise:** Recognize how blinks, eye movements, jaw clenches, head movement, and poor contact look in the raw signal.
- [ ] **Band power:** Understand how an FFT or Welch's method estimates power per frequency and how window length changes the result.
- [ ] **Webcam features:** Learn how face landmarks and blendshapes work and how blinks and head movement are measured.
- [ ] **Classifiers:** Understand how logistic regression and random forests decide and what their outputs mean.
- [ ] **Honest testing:** Understand baselines, balanced accuracy, session-based splits, and overfitting with a few hundred examples.

## Setup

- [x] Create the shared GitHub repo.
- [x] Set up the Python environment and pin dependencies in `requirements.txt` (pylsl, playwright, opencv-python, mediapipe, scipy, scikit-learn).
- [x] Create folders for raw recordings and sessions (`data/`); each session gets its own folder with `meta.json` notes.
- [ ] Confirm the webcam, browser, and LSL tools work on both laptops.

## Recording tools

- [x] Write the scroll logger: timestamp every key press on Instagram Reels web.
- [x] Write a browser script that logs each reel's start and length.
- [x] Write the webcam recorder: face features plus a timestamp for every frame.
- [x] Check the whole recording path without a Muse or login: `python scripts/check_pipeline.py`.
- [x] Test on real instagram.com/reels with a login: reels detected, lengths right, `q` ends the session.
- [x] Auto-scroller: program presses ArrowDown on a timer (`--auto-scroll`), logs it, and those reels are excluded from labels.
- [ ] Log the reel author reliably (caption is best-effort now; the reel code can be looked up later).
- [ ] **11/20:** Record the first labeled webcam session.

## EEG

- [ ] Install `muselsl` and confirm it runs on the Mac (`muselsl list`), before the headset arrives.
- [ ] Run the band-power code on a practice Muse dataset and look at the spectrum (1/f slope, alpha bump, 60 Hz line). Needs a small CSV loader for that dataset.
- [x] Live viewer (`scripts/live_view.py`): traces, contact, blinks, spectrum, band history.
- [ ] Get the Muse 2 streaming into LSL with `muselsl stream`, then `python scripts/record.py --eeg muse`.
- [ ] Do a few hard blinks, then `python scripts/inspect_session.py data/sessions/<id>`: EEG blinks should match webcam blinks; tune `BLINK_UV` in `clean.py` if not.
- [ ] On the first real session, check the contact gate on the inspect plot (grey = dropped) and adjust `FLAT_UV` / `LOOSE_UV`.

## Data quality (plan C: blink control demo + passive skip experiment)

- [x] Live fit check before recording (`quality.py`): wait until AF7/AF8 are clean for 30 s.
- [x] Cued calibration with markers (`scripts/calibrate.py`): alpha check, fitted blink threshold, double-blink hit rate.
- [x] Contact gate and brain features use AF7/AF8 only; TP9/TP10 are jaw sensors.
- [x] Double-blink scroll control (`--control blink`).
- [ ] First real calibration: report numbers pass (AF7/AF8 <10% bad, alpha ratio >1.2, 9-10/10 doubles).
- [ ] ~6 passive 15-min sessions before 12/8, each after a calibration.

## Couch mode (EEG remote for Reels on a TV)

- [x] Gesture control: double blink = next, jaw hold = pause/play (`gestures.py`, `scripts/couch.py`).
- [x] TV overlay: full screen, headset status dot, big toast per command.
- [x] Calibration times held jaw clenches and scores the jaw-hold detector.
- [x] Recalibrate with the new jaw-hold step (12/1: blink threshold re-picked by sweep, 10/10 and 0 false).
- [x] 12/1 tests: headset never dropped (no sample gaps); orange status was blinks, fixed. Unpause missed because jaw
      rest level doubles while watching; jaw threshold now follows rest level. Replayed: cal holds 5/5, 1 false/8 min.
- [x] First `gesture_test.py` (12/1): jaw hold 8/8, double blink 5/8 (+1 late), 2 unasked. Misses = weaker 2nd blink
      while watching; now the 2nd blink needs only 70% of threshold and calibration takes the lowest passing
      threshold (340 µV). Replay: double blink 7/8, jaw 8/8, 2 unasked.
- [x] 3 couch sessions on the new thresholds (12/1 evening, ~17 min): 71 next, 19 pause/play, no keyboard.
- [x] Head tilt (accelerometer): left = back (undo a false next), right = like. Fake-page test passes.
- [ ] `live_view.py`: check head roll says LEFT/RIGHT the right way round (else flip `LEFT_SIGN`).
- [ ] Rerun `gesture_test.py` with `--acc` (want 7/8+ blink/jaw, 4/5+ each tilt, at most 1 unasked).
- [ ] Faster feedback: show a small "blink 1" hint after the first blink so you know it counted.
- [ ] 10 min with `live_view.py`: do look left/right, eyebrow raise and nod show up cleanly? Candidates for "back" and "like".
- [ ] Real test on instagram.com: does pause/play work, does ArrowUp go back, how many false commands in 15 min?
- [ ] Try it on the TV from the couch (Bluetooth range, overlay readable).

## Data collection

- [ ] Record sessions until there are a few hundred labeled reels.
- [ ] Log every session: date, who, and notes (`--notes`).

## Processing

- [x] Turn reel starts and lengths into skip/watch labels (watch = stayed 5 s; was 90% of the reel).
- [x] Cut a 1 s window from the start of each reel (was 3 s; 41% of real reels were left sooner).
- [x] Compute EEG features: band power per channel and the engagement index.
- [x] Compute webcam features: blink rate and head movement.
- [x] Filter 1-40 Hz + notch; drop windows with bad contact; count blinks and jaw tension as features (`clean.py`).
- [x] Add noise-robust metrics: log power medians, drift, frontal asymmetry, Hjorth, spectral and sample entropy.
- [x] Metric sweep: AUC and permutation p per feature (`scripts/sweep_metrics.py`).
- [ ] Run the sweep on a few real sessions; keep the families that hold up, drop the rest before training.
- [x] Log the Muse accelerometer (`acc.csv` when streaming with `--acc`; used for head tilts in couch mode).
- [ ] Use it for skip prediction too: head motion before a swipe; veto EEG during movement.
- [ ] Onset-locked average: mean EEG in the first second after reel start, watched vs. skipped.
- [x] Add a margin so the window ends well before the key press (motor planning leak): 0.5 s.
- [ ] Sliding-window labels: "will scroll in the next 2 s?" through the whole reel, for the auto-scroller.

## Modeling

- [x] Set up a baseline that always guesses the most common label.
- [x] Set up logistic regression and random forest with leave-one-session-out testing.
- [ ] Train on EEG only, webcam only, and both together; report balanced accuracy against the baseline.
- [ ] Check whether EEG adds anything beyond the webcam blink features.

## Demo

- [ ] Write a replay script: load a saved session + `models/latest.joblib`, predict per reel, print predicted vs. real scroll.
- [ ] Plug the model into `decide()` so the EEG window at 1 s decides the scroll (replaces the timer).
- [ ] **12/8:** Run the best model over a recorded session and show its scrolls next to the real ones.

## Final deliverables

- [ ] Write a README that lets a classmate rerun the full pipeline on our data.
- [ ] Write a short summary of what we did and found.
- [ ] Make about five minutes of slides plus the demo, and submit them on Canvas.

## Stretch

- [ ] Build a "learning mode" that slows scrolling on educational reels.
