"""Couch mode: watch Reels on a TV, control them with the headset.

Run: muselsl stream --lsltime --acc      (other terminal, keep it open)
     python scripts/calibrate.py --eeg muse   (once per wear; sets your thresholds)
     python scripts/couch.py
     python scripts/couch.py --eeg sim        (check the screen without a headset)

Double blink = next reel. Clench jaw and HOLD ~1 s = pause / play.
Tilt head left and back = previous reel; right and back = like.
Jaw too hard to trigger? --jaw-sensitivity 1.3 (30% easier). Too many
false pauses? --jaw-sensitivity 0.8.
Put the laptop screen on the TV (HDMI or AirPlay screen mirroring).
Press q in the browser to stop. The session is saved like any other.
"""

import argparse

from eegscroll.session import record_session


def main() -> None:
    # Command-line options
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eeg", choices=["sim", "muse"], default="muse", help="EEG input")
    parser.add_argument("--notes", default="couch mode", help="who, where, anything odd")
    parser.add_argument("--no-fit-check", action="store_true", help="skip waiting for a good headset fit")
    parser.add_argument("--jaw-sensitivity", type=float, default=1.0, help=">1 = easier jaw hold, <1 = stricter")
    args = parser.parse_args()

    # Gesture control, full screen, no webcam, no retraining
    record_session(
        args.eeg,
        use_webcam=False,
        notes=args.notes,
        control="gestures",
        fit_check=not args.no_fit_check,
        tv=True,
        jaw_sensitivity=args.jaw_sensitivity,
    )


if __name__ == "__main__":
    main()
