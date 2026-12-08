"""
MuScriptor: the app's only transcription engine (audio -> notes -> MIDI).

Everything that touches the model lives here:
  - get_model(size): load a model once and keep it (only one size is kept in memory)
  - stream_transcription(audio, size): notes chunk by chunk as MuScriptor finishes each
    5 s chunk, then the final MIDI with its beat grid (same result as
    TranscriptionModel.transcribe_and_postprocess, without transcribing twice)
  - LiveTranscriber(size).add_chunk(audio): live mode, one 5 s chunk at a time

and the conversions between MuScriptor's MIDI and the song shape the page uses:
  - song_from_midi(bytes): notes for display/playback, in seconds of the original audio
  - rebuild_midi(template, tracks): edited notes written on top of the original MIDI, so
    its tempo map, time signature and key signature carry over

torch / muscriptor are imported lazily: the app starts (and plays MIDI files) without them.
"""
import base64
import io
import threading

import numpy as np
import pretty_midi

from chords import segment_notes

SAMPLE_RATE = 16000          # what MuScriptor works at
CHUNK_SECONDS = 5.0          # MuScriptor transcribes in fixed 5 s chunks
MODEL_SIZES = ("small", "medium", "large")
DEFAULT_SIZE = "small"       # medium is slower than real time on CPU

# MuScriptor delays the music by whole bars so bar 1 starts on a downbeat (MIDI has no
# pickup bar), and writes how far in this marker. Subtracting it puts notes back at
# seconds of the original audio.
BAR_OFFSET_MARKER = "muscriptor:bar_offset="
SUSTAIN_CC = 64

_models: dict = {}
_load_lock = threading.Lock()
# One transcription at a time: they share one model (and GPU), and interleaving two
# generations would only make both slower.
model_lock = threading.Lock()


class ModelUnavailable(RuntimeError):
    """MuScriptor couldn't be loaded: not installed, or the weights couldn't be fetched
    (usually the Hugging Face license/login). The message is meant for the user."""


def get_model(size: str = DEFAULT_SIZE):
    if size not in MODEL_SIZES:
        raise ValueError(f"Unknown model size {size!r}; pick one of {', '.join(MODEL_SIZES)}.")
    with _load_lock:
        if size not in _models:
            try:
                from muscriptor import TranscriptionModel
                from muscriptor.utils.download import ModelDownloadError
            except ImportError as e:
                raise ModelUnavailable(f"MuScriptor isn't installed ({e}). Run: pip install -r requirements.txt") from e
            if _models:                      # keep one size in memory at a time
                _models.clear()
                _free_gpu()
            try:
                _models[size] = TranscriptionModel.load_model(size)
            except ModelDownloadError as e:
                raise ModelUnavailable(str(e)) from e
        return _models[size]


def _free_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def model_device(size: str = DEFAULT_SIZE) -> str:
    return str(get_model(size)._device)


def instrument_label(name: str) -> str:
    """MuScriptor streams instruments as "acoustic_piano" and names MIDI tracks
    "acoustic piano"; use the MIDI form everywhere so colours/legend match."""
    return name.replace("_", " ")


def load_audio(path) -> np.ndarray:
    """Any upload -> mono float32 at 16 kHz. soundfile covers wav/flac/ogg/mp3; librosa
    (audioread/ffmpeg) is the fallback for anything else."""
    try:
        import soundfile as sf
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        data = data.mean(axis=1)
    except Exception:
        import librosa
        data, sr = librosa.load(str(path), sr=None, mono=True)
    return resample(np.asarray(data, dtype=np.float32), int(sr), SAMPLE_RATE)


def resample(audio: np.ndarray, sr: int, target: int = SAMPLE_RATE) -> np.ndarray:
    if sr == target:
        return audio.astype(np.float32, copy=False)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(sr), int(target))
    return resample_poly(audio, target // g, sr // g).astype(np.float32)


def _as_input(audio: np.ndarray):
    import torch
    return torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)), SAMPLE_RATE


# ---------------------------------------------------------------- transcription

class _Collector:
    """Turns MuScriptor's NoteStart/NoteEnd stream into note dicts.

    Notes are only complete on their NoteEndEvent; one held across a chunk boundary
    ends in a later chunk. `flush()` hands out notes completed since the last call,
    plus the ones still open (provisional: drawn up to the transcribed point).
    """

    def __init__(self, offset: float = 0.0):
        self.offset = offset
        self.open: dict[int, dict] = {}
        self.done: list[dict] = []
        self._sent = 0
        self.stream_ended = False    # set once the final ProgressEvent has gone by
        self.ended_open: set[int] = set()   # notes still sounding when the audio ran out

    def feed(self, ev):
        from muscriptor.events import NoteEndEvent, NoteStartEvent, ProgressEvent
        if isinstance(ev, NoteStartEvent):
            self.open[ev.index] = {
                "id": ev.index, "pitch": int(ev.pitch),
                "start": round(ev.start_time + self.offset, 4), "end": None,
                "instrument": instrument_label(ev.instrument),
                "is_drum": ev.instrument == "drums",
            }
        elif isinstance(ev, NoteEndEvent):
            n = self.open.pop(ev.start_event_index)
            n["end"] = round(ev.end_time + self.offset, 4)
            if self.stream_ended:
                # MuScriptor closes notes still sounding at the end of the audio with a
                # minimum length; to a caller transcribing a window, they're cut off.
                self.ended_open.add(n["id"])
            self.done.append(n)
        elif isinstance(ev, ProgressEvent) and ev.completed == ev.total and ev.total:
            self.stream_ended = True

    def flush(self, transcribed_to: float) -> tuple[list, list]:
        new = self.done[self._sent:]
        self._sent = len(self.done)
        provisional = [{**n, "end": round(max(transcribed_to, n["start"] + 0.05), 4)} for n in self.open.values()]
        return new, provisional


def stream_transcription(audio: np.ndarray, size: str = DEFAULT_SIZE):
    """Transcribe 16 kHz mono `audio`, yielding as it goes:

        ("progress", {"completed", "total", "transcribed_to", "new", "open"})  per chunk
        ("done", midi_bytes)                                                   at the end

    The final MIDI is built exactly as transcribe_and_postprocess() builds it: beat grid
    detected from the audio, the onsets' lag against it measured, notes written onto
    it. Doing those steps here on the events already streamed (rather than calling
    transcribe_and_postprocess afterwards) avoids transcribing everything twice.
    """
    from muscriptor.events import NoteStartEvent, ProgressEvent
    from muscriptor.utils.midi import ExportOptions

    model = get_model(size)
    inp = _as_input(audio)
    with model_lock:
        events, coll = [], _Collector()
        for ev in model.transcribe(inp):
            events.append(ev)
            coll.feed(ev)
            if isinstance(ev, ProgressEvent):
                done_to = min(ev.completed * CHUNK_SECONDS, len(audio) / SAMPLE_RATE)
                new, provisional = coll.flush(done_to)
                yield "progress", {"completed": ev.completed, "total": ev.total,
                                   "transcribed_to": round(done_to, 3), "new": new, "open": provisional}
        new, _ = coll.flush(len(audio) / SAMPLE_RATE)
        if new:
            yield "progress", {"completed": None, "total": None, "transcribed_to": round(len(audio) / SAMPLE_RATE, 3),
                               "new": new, "open": []}

        yield "status", "Detecting the beat…"
        midi = _midi_with_grid(model, inp, events)
    yield "done", midi


def _midi_with_grid(model, inp, events: list) -> bytes:
    """The note events -> MIDI exactly as transcribe_and_postprocess() does it: beat grid
    detected from the audio, the onsets' lag against it measured, notes written onto it."""
    from muscriptor.events import NoteStartEvent
    from muscriptor.utils.midi import ExportOptions
    grid = model.detect_beat_grid_for(inp)
    if grid is not None:
        grid = grid.with_onset_delay([e.start_time for e in events if isinstance(e, NoteStartEvent)])
    return model.events_to_midi_bytes(iter(events), beat_grid=grid, export=ExportOptions())


def transcribe_full(audio: np.ndarray, size: str = DEFAULT_SIZE) -> bytes:
    """Whole recording -> MIDI bytes with beat grid (transcribe_and_postprocess)."""
    from muscriptor.utils.midi import ExportOptions
    model = get_model(size)
    with model_lock:
        midi, _grid = model.transcribe_and_postprocess(_as_input(audio), export=ExportOptions())
    return midi


class LiveTranscriber:
    """Live mode: MuScriptor's own chunk loop, run one 5 s chunk at a time as audio arrives.

    MuScriptor doesn't use audio context across chunks. Each 5 s chunk is decoded from
    its own audio plus a "tie prologue": the notes the previous chunk left sounding,
    forced as a prompt. That prologue is what keeps a held note one note across chunk
    boundaries. Doing the same here (rather than re-transcribing overlapping windows and
    de-duplicating) gives exactly the notes transcribe() gives for the same audio, at the
    cost of one chunk per update. Overlapping windows also meant a part-filled chunk,
    which MuScriptor pads with silence and which can make it run away (thousands of
    notes, 20 s for one window on a test song).

    This mirrors TranscriptionModel._generate_token_stream (batch size 1, prelude forcing
    on, greedy decoding: transcribe()'s defaults) and so leans on MuScriptor internals;
    requirements.txt pins muscriptor 0.4.x for that reason.
    """

    def __init__(self, size: str = DEFAULT_SIZE):
        from muscriptor.events import OpenNoteTracker, ProgressEvent, decode_model_tokens
        self.model = get_model(size)
        self._tok = self.model._tokenizer
        self._tracker = OpenNoteTracker(self._tok._vocab, self._tok.frame_rate)   # for the prompts
        self._pending: list = []
        self._need_more = ProgressEvent(completed=-1, total=-1)    # "decoder has caught up"
        self._events = decode_model_tokens(self._source(), self._tok._vocab,
                                           self.model._instrument_for_program,
                                           frame_rate=self._tok.frame_rate)
        self.collector = _Collector()
        self.events: list = []         # every note event so far, for the final MIDI
        self.chunks = 0
        self._ended = False

    def _source(self):
        # The decoder pulls tokens from here. When it has had everything so far, hand it
        # a marker (ProgressEvents pass through the decoder untouched) instead of
        # blocking, so the decoder can be driven one chunk at a time from one thread.
        while True:
            if self._pending:
                yield self._pending.pop(0)
            elif self._ended:
                return
            else:
                yield self._need_more

    def _drain(self):
        for ev in self._events:
            if ev is self._need_more:
                return
            self.events.append(ev)
            self.collector.feed(ev)

    def finish(self, audio: np.ndarray) -> bytes:
        """End of the recording: transcribe whatever's left after the last whole chunk
        (as MuScriptor's final, padded chunk), close the notes still sounding, and build
        the MIDI with its beat grid from the notes already transcribed. `audio` is the
        whole recording. Same result as transcribe_and_postprocess() on it, without
        transcribing it all again."""
        rest = audio[int(self.chunks * CHUNK_SECONDS * SAMPLE_RATE):]
        if len(rest):
            self.add_chunk(rest, last=True)
        self._ended = True
        self._drain()                 # the decoder now closes what's still open
        with model_lock:
            return _midi_with_grid(self.model, _as_input(audio), self.events)

    def add_chunk(self, audio: np.ndarray, cancel=None, last: bool = False) -> bool:
        """Transcribe the next 5 s of 16 kHz mono audio (`last`: the recording's final,
        possibly shorter, chunk). Its notes go to self.collector / self.events.
        Returns False if `cancel()` turned True mid-chunk (the session is then over)."""
        import torch
        import torch.nn.functional as F
        from muscriptor.events import ChunkBoundary

        m = self.model
        seg = int(CHUNK_SECONDS * SAMPLE_RATE)
        wav = m._load_wav(_as_input(audio[:seg])[0], SAMPLE_RATE)
        if wav.shape[-1] < seg:
            wav = F.pad(wav, (0, seg - wav.shape[-1]))
        cond = m._build_conditions(wav)[0]
        seek = self.chunks * CHUNK_SECONDS
        boundary = ChunkBoundary(seek, None if last else seek + CHUNK_SECONDS)
        self._tracker.feed(boundary)
        prompt = None
        if self.chunks > 0:
            prompt = torch.tensor([self._tok.tie_section_token_ids(self._tracker.open_keys())],
                                  device=m._device, dtype=torch.long)
        eos = self._tok.eos_id
        tokens = [boundary]
        with model_lock:
            for step in m._model.generate(prompt=prompt, conditions=[cond], max_gen_len=2000,
                                          use_sampling=False, temp=1.0, top_k=0, top_p=0.0,
                                          cfg_coef=1.0, early_stop_on_token=eos, beam_size=1,
                                          forbidden_tokens=None):
                if cancel is not None and cancel():
                    return False
                tok = step.tolist()[0]
                if tok == eos:
                    break
                self._tracker.feed(tok)
                tokens.append(tok)
        self.chunks += 1
        self._pending.extend(tokens)
        self._drain()
        return True


# ---------------------------------------------------------------- MIDI <-> song

def bar_offset(midi_bytes: bytes) -> float:
    """Seconds MuScriptor delayed the music by to start bar 1 on a downbeat (0 if none)."""
    import mido
    try:
        mid = mido.MidiFile(file=io.BytesIO(midi_bytes))
    except Exception:
        return 0.0
    for track in mid.tracks:
        for msg in track:
            if msg.type == "marker" and msg.text.startswith(BAR_OFFSET_MARKER):
                try:
                    return float(msg.text[len(BAR_OFFSET_MARKER):])
                except ValueError:
                    return 0.0
    return 0.0


def _pedal_spans(inst: pretty_midi.Instrument, end_time: float) -> list[tuple[float, float]]:
    spans, down = [], None
    for cc in sorted((c for c in inst.control_changes if c.number == SUSTAIN_CC), key=lambda c: c.time):
        if cc.value >= 64 and down is None:
            down = cc.time
        elif cc.value < 64 and down is not None:
            spans.append((down, cc.time))
            down = None
    if down is not None:
        spans.append((down, end_time))
    return spans


def sounding_notes(inst: pretty_midi.Instrument, end_time: float) -> list[tuple[float, float, int, int]]:
    """(start, end, pitch, velocity) with the sustain pedal applied: a key released while
    the pedal is down keeps sounding until the pedal comes up (or the key is struck
    again). This is what you hear, so it's what chords and the piano roll use."""
    spans = _pedal_spans(inst, end_time)
    notes = sorted(inst.notes, key=lambda n: (n.start, n.pitch))
    out = []
    for i, n in enumerate(notes):
        end = n.end
        for a, b in spans:
            if a <= end < b:
                end = b
                break
        restrike = next((m.start for m in notes[i + 1:] if m.pitch == n.pitch and m.start > n.start), None)
        if restrike is not None and n.end <= restrike < end:   # pedal-held note cut by striking the key again
            end = restrike
        out.append((n.start, end, n.pitch, n.velocity))
    return out


def song_from_midi(midi_bytes: bytes, filename: str, source: str) -> dict:
    """A MIDI file -> the song shape the page uses.

    Note times are seconds of the original performance: MuScriptor's bar-alignment
    delay is taken back off, so notes line up with the original audio. `midi` (the
    file itself) and `offset` ride along so exports can use the real file.
    """
    pm = pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes))
    offset = bar_offset(midi_bytes)
    end_time = pm.get_end_time()
    tracks, pitched = [], []
    for i, inst in enumerate(pm.instruments):
        if not inst.notes:
            continue
        name = inst.name.strip() or ("Drums" if inst.is_drum else pretty_midi.program_to_instrument_name(inst.program))
        notes = [(s - offset, e - offset, p, v) for s, e, p, v in sounding_notes(inst, end_time)]
        tracks.append({
            "id": i, "name": name, "program": int(inst.program), "is_drum": bool(inst.is_drum),
            "notes": [{"pitch": int(p), "start": round(float(s), 4), "end": round(float(e), 4), "velocity": int(v)}
                      for s, e, p, v in notes],
        })
        if not inst.is_drum:
            pitched += [(float(s), float(e), int(p)) for s, e, p, _ in notes]
    if not tracks:
        return None
    return {
        "filename": filename,
        "source": source,
        "duration": round(max(0.0, end_time - offset), 3),
        "offset": round(offset, 4),
        "tracks": tracks,
        "chords": segment_notes(pitched),
        "midi": base64.b64encode(midi_bytes).decode("ascii"),
    }


def rebuild_midi(template: bytes, tracks: list) -> bytes:
    """Edited notes written on top of the original MIDI: tempo map, time signature and
    key signature come from `template`, the notes from `tracks` (song shape, seconds of
    the original audio - the bar offset is added back)."""
    pm = pretty_midi.PrettyMIDI(io.BytesIO(template))
    offset = bar_offset(template)
    instruments = []
    for tr in tracks:
        inst = pretty_midi.Instrument(program=int(tr.get("program", 0)), is_drum=bool(tr.get("is_drum")),
                                      name=tr.get("name", ""))
        for n in tr.get("notes", []):
            inst.notes.append(pretty_midi.Note(velocity=int(n.get("velocity", 100)), pitch=int(n["pitch"]),
                                               start=float(n["start"]) + offset, end=float(n["end"]) + offset))
        instruments.append(inst)
    pm.instruments = instruments
    buf = io.BytesIO()
    pm.write(buf)
    if not offset:
        return buf.getvalue()
    # pretty_midi drops marker events; put the bar-offset marker back, so the exported
    # file still lines up with the audio when it's opened again.
    import mido
    mid = mido.MidiFile(file=io.BytesIO(buf.getvalue()))
    mid.tracks[0].insert(0, mido.MetaMessage("marker", text=f"{BAR_OFFSET_MARKER}{offset:.4f}", time=0))
    out = io.BytesIO()
    mid.save(file=out)
    return out.getvalue()


def midi_from_tracks(tracks: list) -> bytes:
    """Last resort for a song with no source MIDI at all: plain 120 BPM, no grid."""
    pm = pretty_midi.PrettyMIDI()
    for tr in tracks:
        inst = pretty_midi.Instrument(program=int(tr.get("program", 0)), is_drum=bool(tr.get("is_drum")),
                                      name=tr.get("name", ""))
        for n in tr.get("notes", []):
            inst.notes.append(pretty_midi.Note(velocity=int(n.get("velocity", 100)), pitch=int(n["pitch"]),
                                               start=float(n["start"]), end=float(n["end"])))
        pm.instruments.append(inst)
    buf = io.BytesIO()
    pm.write(buf)
    return buf.getvalue()
