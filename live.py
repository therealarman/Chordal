"""Live chord tracking from audio with basic-pitch.

Instead of waiting for finished notes, this reads basic-pitch's frame-by-frame
"note" output (which of the 88 keys is sounding, ~86 times a second) and reports
a chord whenever the set of sounding keys changes and stays changed briefly.
"""
import contextlib
import queue
import sys
import threading
import time
from math import gcd

import numpy as np

MIDI_LO = 21  # basic-pitch's 88 outputs start at A0


@contextlib.contextmanager
def _com_apartment():
    """Join the calling thread to a COM apartment, for soundcard's WASAPI calls.

    soundcard only calls CoInitialize once, on whichever thread first imports it -
    every other thread that touches it (Flask's per-request threads, our capture
    worker thread) needs its own call or WASAPI calls fail with CO_E_NOTINITIALIZED
    (0x800401f0), since COM apartments are per-thread.
    """
    if sys.platform != "win32":
        yield
        return
    import ctypes
    import soundcard  # noqa: F401 - let its own first-import CoInitialize happen first;
                       # it chokes if our call below beats it to it on that one thread.
    ctypes.windll.ole32.CoInitializeEx(None, 0)   # COINIT_MULTITHREADED
    try:
        yield
    finally:
        ctypes.windll.ole32.CoUninitialize()


class ChordTracker:
    """Feed 22.05 kHz mono audio with push(); calls on_chord(time_sec, pitches)."""

    def __init__(self, on_chord, hop_sec=0.1, lookahead_sec=0.12,
                 on_thresh=0.5, off_thresh=0.3, min_frames=3, overtone_ratio=0.5):
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.constants import AUDIO_N_SAMPLES, AUDIO_SAMPLE_RATE, FFT_HOP
        from basic_pitch.inference import Model

        self.model = Model(ICASSP_2022_MODEL_PATH)
        self.sr, self.win, self.fft_hop = AUDIO_SAMPLE_RATE, AUDIO_N_SAMPLES, FFT_HOP
        self.hop = max(FFT_HOP, round(hop_sec * self.sr / FFT_HOP) * FFT_HOP)
        self.lookahead = lookahead_sec
        self.on_thresh, self.off_thresh = on_thresh, off_thresh
        self.min_frames, self.overtone_ratio = min_frames, overtone_ratio
        self.on_chord = on_chord

        self.buf = np.zeros(self.win, dtype=np.float32)
        self.pending = np.zeros(0, dtype=np.float32)
        self.samples_seen = 0
        self.settled_until = 0.0           # audio time already analysed (seconds)
        self.held = np.zeros(88, bool)     # hysteresis state per key
        self.current = ()                  # chord last reported
        self.candidate, self.count = (), 0

    def push(self, audio):
        self.pending = np.concatenate([self.pending, np.asarray(audio, np.float32)])
        while len(self.pending) >= self.hop:
            chunk, self.pending = self.pending[:self.hop], self.pending[self.hop:]
            self.buf = np.concatenate([self.buf[len(chunk):], chunk])
            self.samples_seen += len(chunk)
            self._analyse()

    def _analyse(self):
        out = self.model.predict(self.buf[np.newaxis, :, np.newaxis])
        notes = out["note"][0]                                   # (frames, 88)
        win_end = self.samples_seen / self.sr
        win_start = win_end - self.win / self.sr
        until = win_end - self.lookahead                         # newest audio is still uncertain
        for i, act in enumerate(notes):
            t = win_start + i * self.fft_hop / self.sr
            if self.settled_until <= t < until:
                self._frame(t, act)
        self.settled_until = max(self.settled_until, until)

    def _frame(self, t, act):
        # Hysteresis: a key turns on above on_thresh and stays on until below off_thresh.
        self.held = np.where(self.held, act > self.off_thresh, act > self.on_thresh)
        keys = [k for k in np.flatnonzero(self.held)]
        kept = []
        for k in keys:   # drop likely overtones: much weaker than a key an octave/12th/2 octaves below
            if any((k - d) in kept and act[k] < self.overtone_ratio * act[k - d] for d in (12, 19, 24)):
                continue
            kept.append(k)
        chord = tuple(int(k) + MIDI_LO for k in kept)

        if chord == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = chord, 1
        if self.count == self.min_frames and chord != self.current:
            self.current = chord
            self.on_chord(t - (self.min_frames - 1) * self.fft_hop / self.sr, chord)


class LiveEngine:
    """Owns the audio input stream and a worker thread running the tracker."""

    def __init__(self, on_event):
        self.on_event = on_event       # on_event(dict) for chords and status
        self.stream = None
        self.thread = None
        self.running = False
        self.q = queue.Queue()
        self.recorded = []             # audio blocks seen this session, at self.sr - for finish()
        self.sr = None

    @staticmethod
    def devices():
        import sounddevice as sd
        apis = sd.query_hostapis()
        devices = [{"index": i, "name": f"{d['name']} ({apis[d['hostapi']]['name']})", "loopback": False}
                   for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
        try:                            # computer-audio playback, via WASAPI loopback (Windows only)
            with _com_apartment():
                import soundcard as sc
                devices += [{"index": f"loop:{spk.id}", "name": spk.name, "loopback": True}
                            for spk in sc.all_speakers()]
        except Exception:
            pass                        # soundcard not installed, or no loopback support on this platform
        return devices

    def start(self, device=None):
        if self.running:
            self.stop()
        self.on_event({"type": "status", "text": "Loading model…"})
        tracker = ChordTracker(lambda t, p: self.on_event({"type": "chord", "time": round(t, 3), "pitches": list(p)}))
        self.running = True
        self.recorded = []
        self.sr = tracker.sr
        if isinstance(device, str) and device.startswith("loop:"):
            self._start_loopback(device[len("loop:"):], tracker)
        else:
            self._start_mic(device, tracker)
        self.on_event({"type": "status", "text": "Listening"})

    def _level(self, block):
        rms = float(np.sqrt(np.mean(block ** 2)) + 1e-9)
        self.on_event({"type": "level", "db": round(20 * np.log10(rms), 1)})

    def _start_mic(self, device, tracker):
        import sounddevice as sd
        from scipy.signal import resample_poly

        dev_sr = int(sd.query_devices(device, "input")["default_samplerate"])
        g = gcd(tracker.sr, dev_sr)
        up, down = tracker.sr // g, dev_sr // g
        self.q = queue.Queue()

        def callback(indata, frames, t, status):
            self.q.put(indata.mean(axis=1).copy())

        def work():
            last_level = 0.0
            while self.running:
                try:
                    block = self.q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if time.time() - last_level > 0.15:        # input level for the meter
                    last_level = time.time()
                    self._level(block)
                if up != down:
                    block = resample_poly(block, up, down).astype(np.float32)
                self.recorded.append(block)
                tracker.push(block)

        self.stream = sd.InputStream(device=device, channels=1, samplerate=dev_sr,
                                     blocksize=int(dev_sr * 0.05), dtype="float32", callback=callback)
        self.stream.start()
        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def _start_loopback(self, loopback_id, tracker):
        """Capture whatever's playing through an output device (WASAPI loopback, via soundcard).

        sounddevice's bundled PortAudio build has no WASAPI loopback support on this
        platform, so this path goes through the soundcard package instead - it can
        request audio straight at basic-pitch's sample rate, so no resampling needed.
        """
        with _com_apartment():
            import soundcard as sc
            mic = sc.get_microphone(loopback_id, include_loopback=True)
        blocksize = int(tracker.sr * 0.05)

        def work():
            last_level = 0.0
            with _com_apartment(), mic.recorder(samplerate=tracker.sr, channels=1, blocksize=blocksize) as rec:
                while self.running:
                    block = rec.record(numframes=blocksize).reshape(-1).astype(np.float32)
                    if time.time() - last_level > 0.15:
                        last_level = time.time()
                        self._level(block)
                    self.recorded.append(block)
                    tracker.push(block)

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        if self.thread is not None:
            self.thread.join(timeout=2)
            self.thread = None
        self.on_event({"type": "status", "text": "Stopped"})

    def finish(self):
        """Stop and hand back everything captured this session, for an offline transcription pass."""
        self.stop()
        audio = np.concatenate(self.recorded) if self.recorded else np.zeros(0, dtype=np.float32)
        sr = self.sr
        self.recorded = []
        return audio, sr
