"""Fit check + cued calibration (~5 min). Run before each recording day.

Run: muselsl stream --lsltime          (other terminal, keep it open)
     python scripts/calibrate.py --eeg muse --notes "Mikey"
     python scripts/calibrate.py --eeg sim --quick   (test without a headset)

Saves data/calibration/<id>/ and data/calibration/latest.json,
which the double-blink control (record.py --control blink) reads.
"""

import argparse
import json
from datetime import datetime

import pandas as pd

import eegscroll.calibration as calibration
from eegscroll.calibration import analyze, print_report, run_protocol
from eegscroll.control import CALIB_DIR, LATEST_CALIB
from eegscroll.data import CHANNELS
from eegscroll.eeg_sources import make_source
from eegscroll.fit_check import wait_for_fit


def main() -> None:
    # Command-line options
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eeg", choices=["sim", "muse"], default="muse", help="EEG input")
    parser.add_argument("--notes", default="", help="who, where, anything odd")
    parser.add_argument("--quick", action="store_true", help="short rests and fit check (testing only)")
    args = parser.parse_args()

    # Quick mode: shorter rests, for checking the script
    if args.quick:
        calibration.STEPS[0] = ("eyes_open", 1, 15.0, calibration.STEPS[0][3])
        calibration.STEPS[1] = ("eyes_closed", 1, 15.0, calibration.STEPS[1][3])
        calibration.SECONDS.update(eyes_open=15.0, eyes_closed=15.0)

    # Start streaming, then wait for a good fit
    source = make_source(args.eeg)
    source.start()
    try:
        fit = wait_for_fit(source, need_s=5 if args.quick else 30)
        events = run_protocol()
    finally:
        source.stop()
    eeg, times = source.to_arrays()

    # Save raw data and cue times
    calib_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = CALIB_DIR / calib_id
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(eeg.T, columns=CHANNELS)
    frame.insert(0, "t", times)
    frame.to_csv(out / "eeg.csv", index=False, float_format="%.6f")
    events.to_csv(out / "events.csv", index=False)

    # Fit thresholds, report, save as latest
    result = {"calib_id": calib_id, "eeg_source": source.name, "notes": args.notes, "fit": fit, **analyze(eeg, times, events)}
    print_report(result)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(f"\nSaved {out}")

    # Only a passing calibration feeds the blink control
    if not result["problems"]:
        LATEST_CALIB.write_text(json.dumps(result, indent=2))
        print(f"Updated {LATEST_CALIB.name}")
    else:
        print(f"Kept the old {LATEST_CALIB.name}; this run is not used for control.")


if __name__ == "__main__":
    main()
