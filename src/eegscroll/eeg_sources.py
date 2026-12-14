"""EEG inputs: the real Muse over LSL, or a simulated one for testing."""

import threading

import numpy as np

from eegscroll.clock import now
from eegscroll.data import CHANNELS, SFREQ


class EEGSource:
    """Base class: background thread collecting timestamped samples."""

    name = "base"

    def __init__(self) -> None:
        self._times: list[np.ndarray] = []
        self._samples: list[np.ndarray] = []
        self._acc_times: list[np.ndarray] = []  # accelerometer, if streamed
        self._acc: list[np.ndarray] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.error: str | None = None

    # Start and stop the background thread
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        raise NotImplementedError

    def recent(self, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        """Last few seconds as (eeg (channels, samples), times), for live checks."""
        # Same number of chunks from both lists (thread may append mid-read)
        n = min(len(self._times), len(self._samples))
        need, got, k = int(seconds * SFREQ), 0, n
        while k > 0 and got < need:
            k -= 1
            got += len(self._times[k])
        if k == n:
            return np.empty((len(CHANNELS), 0)), np.empty(0)
        x = np.concatenate(self._samples[k:n]).T[:, -need:]
        return x, np.concatenate(self._times[k:n])[-need:]

    def recent_acc(self, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        """Last few seconds of accelerometer as (acc (3, samples), times)."""
        n = min(len(self._acc_times), len(self._acc))
        if n == 0:
            return np.empty((3, 0)), np.empty(0)

        # Walk back over chunks until the window is covered
        start = self._acc_times[n - 1][-1] - seconds
        k = n
        while k > 0 and self._acc_times[k - 1][-1] > start:
            k -= 1
        a, t = np.concatenate(self._acc[k:n]), np.concatenate(self._acc_times[k:n])
        return a[t > start].T, t[t > start]

    def acc_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """All accelerometer samples as (acc (samples, 3), times)."""
        if not self._acc_times:
            return np.empty((0, 3)), np.empty(0)
        return np.concatenate(self._acc), np.concatenate(self._acc_times)

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (eeg (channels, samples), times)."""
        if not self._times:
            return np.empty((len(CHANNELS), 0)), np.empty(0)
        return np.concatenate(self._samples).T, np.concatenate(self._times)


class SimulatedMuse(EEGSource):
    """Template input: fake 4-channel EEG at 256 Hz."""

    name = "simulated"

    def _run(self) -> None:
        rng = np.random.default_rng()
        chunk, sent, t0 = 16, 0, now()
        while not self._stop.is_set():
            # Wait until the next chunk is due
            self._stop.wait(max(0.0, t0 + (sent + chunk) / SFREQ - now()))

            # Noise plus a little 10 Hz rhythm
            t = t0 + (sent + np.arange(chunk)) / SFREQ
            x = rng.normal(0, 10, (chunk, len(CHANNELS))) + 3 * np.sin(2 * np.pi * 10 * t)[:, None]
            self._times.append(t)
            self._samples.append(x)
            sent += chunk


class MuseLSL(EEGSource):
    """Real Muse 2: run `muselsl stream` first, then this."""

    name = "muse"

    def _run(self) -> None:
        from pylsl import StreamInlet, proc_clocksync, proc_dejitter, resolve_byprop

        # Find the EEG stream muselsl publishes
        streams = resolve_byprop("type", "EEG", timeout=10)
        if not streams:
            self.error = "No EEG stream found. Is `muselsl stream` running?"
            print(self.error)
            return

        # Clock sync maps Muse times onto our clock
        inlet = StreamInlet(streams[0], processing_flags=proc_clocksync | proc_dejitter)

        # Accelerometer only if `muselsl stream --acc` (head tilts)
        acc_streams = resolve_byprop("type", "ACC", timeout=2)
        acc_inlet = StreamInlet(acc_streams[0], processing_flags=proc_clocksync) if acc_streams else None
        if acc_inlet is None:
            print("No accelerometer stream: head tilts off (add --acc to muselsl stream).")

        while not self._stop.is_set():
            x, t = inlet.pull_chunk(timeout=0.5)
            if t:
                # Muse sends 5 channels; keep first 4
                self._times.append(np.asarray(t))
                self._samples.append(np.asarray(x)[:, : len(CHANNELS)])
            if acc_inlet:
                a, ta = acc_inlet.pull_chunk(timeout=0.0)
                if ta:
                    self._acc_times.append(np.asarray(ta))
                    self._acc.append(np.asarray(a))


def make_source(kind: str) -> EEGSource:
    """'sim' or 'muse' -> an EEG source."""
    return {"sim": SimulatedMuse, "muse": MuseLSL}[kind]()

