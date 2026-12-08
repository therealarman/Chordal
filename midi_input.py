"""Live MIDI input: instant chords while playing, saved straight to a .mid when done.

No transcription anywhere on this path - the notes from a MIDI controller are already
exact. Messages arrive from mido (python-rtmidi backend) on its callback thread.

Sounding notes follow the sustain pedal (CC64): a key released while the pedal is down
keeps sounding until the pedal comes up, and counts toward the chord meanwhile.

Every channel message (notes, CC64 and other controllers, pitch bend, ...) is recorded
with its time since recording started, and written to a .mid with one track, a single
set_tempo at the start, and times converted to delta ticks - so playing the file back
reproduces the performance's timing exactly.
"""
import io
import threading
import time

import mido

from chords import describe

TICKS_PER_BEAT = 960      # at 120 BPM a tick is ~0.52 ms, so timing is kept to within ~0.26 ms
BPM = 120.0
SUSTAIN_CC = 64
# Everything that's part of the performance; clock/active-sensing/sysex are not.
RECORDED = {"note_on", "note_off", "control_change", "pitchwheel", "aftertouch",
            "polytouch", "program_change"}


def ports() -> list[str]:
    return mido.get_input_names()


def write_midi(messages: list[tuple[float, mido.Message]], bpm: float = BPM,
               ticks_per_beat: int = TICKS_PER_BEAT) -> bytes:
    """(seconds since start, message) pairs -> a type-0 .mid with one tempo.

    ticks = seconds * ticks_per_beat * bpm / 60, rounded from the absolute time each
    time (not accumulated deltas), so rounding never drifts over a long take.
    """
    mid = mido.MidiFile(type=0, ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    track.append(mido.MetaMessage("track_name", name="MIDI input", time=0))
    last = 0
    for t, msg in sorted(messages, key=lambda m: m[0]):
        tick = max(0, round(t * ticks_per_beat * bpm / 60.0))
        track.append(msg.copy(time=tick - last))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    buf = io.BytesIO()
    mid.save(file=buf)
    return buf.getvalue()


class MidiInputSession:
    """Owns the open input port, the sounding-note state and the recording."""

    def __init__(self, on_event):
        self.on_event = on_event
        self.port = None
        self.recording = False
        self.messages: list[tuple[float, mido.Message]] = []
        self.t0 = time.perf_counter()
        self._lock = threading.Lock()
        self.held: set[int] = set()        # keys physically down
        self.sustained: set[int] = set()   # released keys the pedal is holding
        self.pedal = False
        self._last_name, self._last_pcs = None, set()

    def open(self, name: str):
        self.close()
        self.port = mido.open_input(name, callback=self.handle)
        self.on_event({"type": "midi_status", "text": f"Listening to {name}"})

    def close(self):
        if self.port is not None:
            self.port.close()
            self.port = None
        self.held.clear(); self.sustained.clear(); self.pedal = False

    def start_recording(self):
        with self._lock:
            self.messages = []
            self.t0 = time.perf_counter()
            self.recording = True
            # Keys/pedal already down when recording starts are part of the take.
            for p in sorted(self.held):
                self.messages.append((0.0, mido.Message("note_on", note=p, velocity=64)))
            if self.pedal:
                self.messages.append((0.0, mido.Message("control_change", control=SUSTAIN_CC, value=127)))

    def stop_recording(self) -> bytes | None:
        with self._lock:
            if not self.recording:          # stopped already: don't hand out the last take again
                return None
            self.recording = False
            t_end = time.perf_counter() - self.t0
            msgs = list(self.messages)
            # Close anything still sounding so the file has no hanging notes.
            for p in sorted(self.held | self.sustained):
                msgs.append((t_end, mido.Message("note_off", note=p, velocity=0)))
            if self.pedal:
                msgs.append((t_end, mido.Message("control_change", control=SUSTAIN_CC, value=0)))
        if not any(m.type == "note_on" and m.velocity > 0 for _, m in msgs):
            return None
        return write_midi(msgs)

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def sounding(self) -> set[int]:
        return self.held | self.sustained

    def handle(self, msg: mido.Message, t: float | None = None):
        """mido's callback (also called directly by tests, with an explicit `t`)."""
        if msg.type not in RECORDED:
            return
        with self._lock:
            t = self.now() if t is None else t
            if self.recording:
                self.messages.append((t, msg))
            before = self.sounding()
            ons, offs = [], []
            if msg.type == "note_on" and msg.velocity > 0:
                if msg.note in self.sounding():
                    offs.append(msg.note)            # struck again while still sounding
                self.held.add(msg.note)
                self.sustained.discard(msg.note)
                ons.append((msg.note, msg.velocity))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                self.held.discard(msg.note)
                if self.pedal:
                    self.sustained.add(msg.note)     # keeps sounding until the pedal lifts
                else:
                    offs.append(msg.note)
            elif msg.type == "control_change" and msg.control == SUSTAIN_CC:
                down = msg.value >= 64
                if self.pedal and not down:
                    offs += sorted(self.sustained - self.held)
                    self.sustained.clear()
                self.pedal = down
            after = self.sounding()
        for p in offs:
            self.on_event({"type": "midi_note", "on": False, "pitch": p, "t": round(t, 4)})
        for p, v in ons:
            self.on_event({"type": "midi_note", "on": True, "pitch": p, "velocity": v, "t": round(t, 4)})
        if after != before or ons:
            self._chord(after, t)

    def _chord(self, pitches: set[int], t: float):
        if not pitches:
            self.on_event({"type": "chord", "pitches": [], "time": round(t, 3)})
            return
        d = describe(tuple(sorted(pitches)))
        pcs = {p % 12 for p in pitches}
        # Same chord name, or only part of the last chord still sounding: update the
        # keys but don't add a new entry to the history strip.
        same = bool(pcs) and (d["name"] == self._last_name or pcs <= self._last_pcs)
        if not same:
            self._last_name, self._last_pcs = d["name"], pcs
        self.on_event({"type": "chord", "pitches": sorted(pitches), "time": round(t, 3),
                       "same_name": same, **d})
