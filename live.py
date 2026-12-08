"""Live audio -> MuScriptor, on a delay.

Audio is captured continuously from the chosen input (a mic via sounddevice, or what's
playing on an output device via soundcard's WASAPI loopback), resampled to 16 kHz mono
and kept. A worker thread transcribes it in chunks: whenever 5 s of new audio has built
up, those 5 s go through MuScriptor as its next chunk (transcriber.LiveTranscriber),
carrying over the notes the previous chunk left sounding exactly as MuScriptor does
within a file, so a held note stays one note and nothing is transcribed twice. The page
shows the result at `now - delay`.

When recording stops, the worker finishes the whole chunks still waiting, the final
part-chunk is transcribed, and the MIDI is built from those same notes with a beat grid
(LiveTranscriber.finish) - the recording isn't transcribed a second time.
"""
import contextlib
import queue
import sys
import threading
import time

import numpy as np
from scipy.signal import resample_poly    # imported up front: it takes ~1 s the first time

import transcriber
from chords import segment_notes

SR = transcriber.SAMPLE_RATE
NEW_SECONDS = transcriber.CHUNK_SECONDS   # new audio per update: one MuScriptor chunk
RTF_WARN = 1.1            # below this the delay keeps growing: say so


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


def devices():
    import sounddevice as sd
    apis = sd.query_hostapis()
    found = [{"index": i, "name": f"{d['name']} ({apis[d['hostapi']]['name']})", "loopback": False}
             for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
    try:                            # computer-audio playback, via WASAPI loopback (Windows only)
        with _com_apartment():
            import soundcard as sc
            found += [{"index": f"loop:{spk.id}", "name": spk.name, "loopback": True}
                      for spk in sc.all_speakers()]
    except Exception:
        pass                        # soundcard not installed, or no loopback support on this platform
    return found


# ---------------------------------------------------------------- session

class StreamResampler:
    """Resamples audio arriving in small blocks as one continuous signal.

    Resampling each 50 ms block on its own treats its edges as silence: a glitch 20
    times a second. This keeps ~50 ms of input on either side of what it outputs, so
    the filter always sees real neighbouring samples; output lags input by that much.
    """

    def __init__(self, sr_in: int, sr_out: int = SR):
        from math import gcd
        g = gcd(int(sr_in), int(sr_out))
        self.up, self.down = sr_out // g, sr_in // g
        self.margin = self.down * max(1, int(0.05 * sr_in) // self.down)   # whole resampling periods
        self.buf = np.zeros(0, np.float32)
        self.done = 0           # buf[:done] is already output (kept as left context)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.up == self.down:
            return x
        self.buf = np.concatenate([self.buf, x])
        end = self.done + (len(self.buf) - self.margin - self.done) // self.down * self.down
        if end <= self.done:
            return np.zeros(0, np.float32)
        y = resample_poly(self.buf, self.up, self.down)
        out = y[self.done * self.up // self.down: end * self.up // self.down].astype(np.float32)
        keep = max(0, end - self.margin) // self.down * self.down
        self.buf = self.buf[keep:]
        self.done = end - keep
        return out



class LiveAudioSession:
    """One recording: capture -> 16 kHz buffer -> chunked transcription on a worker thread.

    `push(block, sr)` is the single entry point for audio, used by both capture paths
    (and by tests, which feed synthetic audio through it in real time).
    """

    def __init__(self, on_event, size: str = transcriber.DEFAULT_SIZE, transcriber_factory=None):
        self.on_event = on_event
        self.size = size
        # Tests swap in a stand-in with the same add_chunk()/collector interface.
        self._make_transcriber = transcriber_factory or (lambda: transcriber.LiveTranscriber(self.size))
        self.transcriber = None
        self._blocks: list[np.ndarray] = []
        self._total = 0
        self._lock = threading.Lock()
        self.running = False          # chunk worker
        self.capturing = False        # capture threads
        self._draining = False        # stopped: worker finishes waiting whole chunks, then exits
        self.dropouts = 0
        self.rtfs: list[float] = []
        self.transcribed_to = 0.0
        self._stream = None
        self._threads: list[threading.Thread] = []           # the chunk worker
        self._capture_threads: list[threading.Thread] = []
        self._q: queue.Queue = queue.Queue()
        self._last_level = 0.0
        self._resampler, self._resampler_sr = None, None

    # ---- audio in
    def recorded_seconds(self) -> float:
        return self._total / SR

    def push(self, block: np.ndarray, sr: int):
        block = np.asarray(block, dtype=np.float32)
        if block.ndim > 1:                       # (frames, channels) -> mono
            block = block.mean(axis=1)
        if sr != SR:
            if self._resampler is None or self._resampler_sr != sr:
                self._resampler, self._resampler_sr = StreamResampler(sr), sr
            block = self._resampler(block)
        with self._lock:
            self._blocks.append(block)
            self._total += len(block)
        now = time.time()
        if now - self._last_level > 0.15:
            self._last_level = now
            rms = float(np.sqrt(np.mean(block ** 2)) + 1e-9) if len(block) else 1e-9
            self.on_event({"type": "level", "db": round(20 * np.log10(rms), 1), "t": round(self.recorded_seconds(), 3)})

    def audio(self, start: float = 0.0, end: float | None = None) -> np.ndarray:
        with self._lock:
            if len(self._blocks) > 1:
                self._blocks = [np.concatenate(self._blocks)]
            buf = self._blocks[0] if self._blocks else np.zeros(0, np.float32)
        a = int(round(start * SR))
        b = len(buf) if end is None else int(round(end * SR))
        return buf[a:b]

    # ---- lifecycle
    def start(self, device=None, capture: bool = True):
        self.on_event({"type": "status", "text": f"Loading the {self.size} model…"})
        self.transcriber = self._make_transcriber()    # loads the model once, before capture starts
        self.running = self.capturing = True
        if capture:
            if isinstance(device, str) and device.startswith("loop:"):
                self._start_loopback(device[len("loop:"):])
            else:
                self._start_mic(device)
        worker = threading.Thread(target=self._work, daemon=True)
        worker.start()
        self._threads.append(worker)
        self.on_event({"type": "status", "text": "Listening"})

    def stop(self, finish: bool = False) -> np.ndarray:
        """Stop capture; returns the whole recording at 16 kHz.

        finish=False (Discard): the chunk worker is cancelled mid-chunk.
        finish=True (Stop & transcribe): the worker first transcribes every whole 5 s
        chunk still waiting, so self.transcriber holds everything but the final
        part-chunk; transcriber.finish() does that one and builds the MIDI."""
        self.capturing = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        for t in self._capture_threads:
            t.join(timeout=10)
        if finish:
            self._draining = True
        else:
            self.running = False
        for t in self._threads:
            t.join(timeout=None if finish else 10)
        self.running = False
        self._threads = self._capture_threads = []
        return self.audio()

    # ---- capture
    def _start_mic(self, device):
        import sounddevice as sd
        dev_sr = int(sd.query_devices(device, "input")["default_samplerate"])

        def callback(indata, frames, t, status):
            if status.input_overflow:
                self.dropouts += 1
            self._q.put(indata.mean(axis=1).copy())

        def pump():          # resampling etc. off the audio callback
            while self.capturing or not self._q.empty():
                try:
                    block = self._q.get(timeout=0.2)
                except queue.Empty:
                    continue
                self.push(block, dev_sr)

        self._stream = sd.InputStream(device=device, channels=1, samplerate=dev_sr,
                                      blocksize=int(dev_sr * 0.05), dtype="float32", callback=callback)
        self._stream.start()
        t = threading.Thread(target=pump, daemon=True)
        t.start()
        self._capture_threads.append(t)

    def _start_loopback(self, loopback_id):
        """What's playing through an output device (WASAPI loopback, via soundcard). It
        can record straight at 16 kHz, so no resampling. sounddevice's bundled PortAudio
        has no loopback support here, hence the second library."""
        with _com_apartment():
            import soundcard as sc
            mic = sc.get_microphone(loopback_id, include_loopback=True)
        blocksize = int(SR * 0.05)

        def work():
            with _com_apartment(), mic.recorder(samplerate=SR, channels=1, blocksize=blocksize) as rec:
                while self.capturing:
                    self.push(rec.record(numframes=blocksize), SR)

        t = threading.Thread(target=work, daemon=True)
        t.start()
        self._capture_threads.append(t)

    # ---- transcription worker
    def _work(self):
        next_start = 0.0
        while self.running:
            if self.recorded_seconds() < next_start + NEW_SECONDS:
                if self._draining:        # stopped, and no whole chunk left: done
                    return
                time.sleep(0.05)
                continue
            chunk = self.audio(next_start, next_start + NEW_SECONDS)
            t0 = time.perf_counter()
            try:
                finished = self.transcriber.add_chunk(chunk, cancel=lambda: not self.running)
            except Exception as e:
                self.on_event({"type": "status", "text": f"Transcription failed: {e}"})
                return
            if not finished or not self.running:      # cancelled mid-chunk by stop()
                return
            took = time.perf_counter() - t0
            rtf = NEW_SECONDS / max(took, 1e-6)
            self.rtfs.append(rtf)
            next_start += NEW_SECONDS
            self.transcribed_to = next_start
            coll = self.transcriber.collector
            new, still_open = coll.flush(next_start)
            self.on_event({
                "type": "live_notes",
                "new": new,                 # completed notes
                "open": still_open,         # still sounding at the transcribed point (provisional)
                "transcribed_to": round(next_start, 3),
                "recorded": round(self.recorded_seconds(), 3),
                "chords": segment_notes([(n["start"], n["end"], n["pitch"])
                                         for n in coll.done + still_open if not n["is_drum"]]),
                "rtf": round(rtf, 2), "slow": rtf < RTF_WARN,
                "dropouts": self.dropouts,
            })
