"""
Chord Viewer: see each chord as it's played, from a MIDI/audio file or live input.

    pip install -r requirements.txt
    python app.py
    -> open http://127.0.0.1:5000

Upload tab: chords are worked out in Python (music21) and shown in sync with playback.
  - A .mid file is parsed directly (pretty_midi).
  - An audio file is transcribed to notes first (basic-pitch), then handled the same way.
Live tab: mic/computer audio goes through basic-pitch, or a MIDI controller goes straight
  in via the browser's Web MIDI API; chords stream to the page as you play. Either can be
  "finished" into a note list that's handed back to the Upload tab's view, same as a file.
"""
import base64
import io
import json
import queue
import tempfile
import threading
from pathlib import Path

import pretty_midi
from flask import Flask, Response, jsonify, request, send_file

from chords import describe, segment_notes
from xml_export import musicxml_bytes

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
HERE = Path(__file__).parent

MIDI_EXTS = {".mid", ".midi"}
AUDIO_EXTS = {".wav", ".wave", ".flac", ".ogg", ".mp3", ".m4a", ".aac"}

_offline_model = None   # lazy-loaded basic-pitch Model, shared by every transcription request


def _get_offline_model():
    global _offline_model
    if _offline_model is None:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model
        _offline_model = Model(ICASSP_2022_MODEL_PATH)
    return _offline_model


def _transcribe(path) -> pretty_midi.PrettyMIDI:
    """Run basic-pitch's offline (file-at-a-time, more accurate than the live tracker) model."""
    from basic_pitch.inference import predict
    _, midi_data, _ = predict(path, _get_offline_model())
    return midi_data


def _midi_bytes(pm: pretty_midi.PrettyMIDI) -> bytes:
    buf = io.BytesIO()
    pm.write(buf)
    return buf.getvalue()


def _song_from_pretty_midi(pm: pretty_midi.PrettyMIDI, filename: str, midi: bytes) -> dict:
    """`midi` is the song's source MIDI file (the upload itself, or basic-pitch's output). It
    rides along to the browser and back on export, so exports work from the real file -
    tempo map, time signature and all - instead of a rebuild from the note list."""
    tracks, pitched = [], []
    for i, inst in enumerate(pm.instruments):
        if not inst.notes:
            continue
        notes = sorted(inst.notes, key=lambda n: n.start)
        tracks.append({
            "id": i,
            "name": inst.name.strip() or ("Drums" if inst.is_drum else pretty_midi.program_to_instrument_name(inst.program)),
            "is_drum": bool(inst.is_drum),
            "notes": [{"pitch": int(n.pitch), "start": round(float(n.start), 4),
                       "end": round(float(n.end), 4), "velocity": int(n.velocity)} for n in notes],
        })
        if not inst.is_drum:
            pitched += [(float(n.start), float(n.end), int(n.pitch)) for n in notes]

    if not tracks:
        return None
    return {
        "filename": filename,
        "duration": round(float(pm.get_end_time()), 3),
        "tracks": tracks,
        "chords": segment_notes(pitched),
        "midi": base64.b64encode(midi).decode("ascii"),
    }


def _song_from_notes(notes: list, filename: str) -> dict:
    """Build a song straight from (pitch, start, end, velocity) tuples - no pretty_midi needed.

    Used for a MIDI controller's live input: it's already symbolic note data, not audio.
    """
    notes = sorted(notes, key=lambda n: n[1])
    if not notes:
        return None
    duration = max(n[2] for n in notes)
    track = {
        "id": 0, "name": "MIDI input", "is_drum": False,
        "notes": [{"pitch": int(p), "start": round(float(s), 4), "end": round(float(e), 4), "velocity": int(v)}
                  for p, s, e, v in notes],
    }
    pitched = [(float(s), float(e), int(p)) for p, s, e, v in notes]
    return {
        "filename": filename,
        "duration": round(float(duration), 3),
        "tracks": [track],
        "chords": segment_notes(pitched),
    }

# ---------------------------------------------------------------- uploads

@app.get("/")
def index():
    return send_file(HERE / "index.html")


@app.post("/api/parse")
def parse():
    f = request.files.get("file")
    if f is None or f.filename == "":
        return jsonify(error="No file uploaded."), 400
    ext = Path(f.filename).suffix.lower()
    data = f.read()

    try:
        if ext in AUDIO_EXTS:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            try:
                pm = _transcribe(tmp_path)
            finally:
                Path(tmp_path).unlink(missing_ok=True)
            midi = _midi_bytes(pm)
        else:
            pm = pretty_midi.PrettyMIDI(io.BytesIO(data))
            midi = data
    except ImportError as e:
        return jsonify(error=f"Reading audio files needs basic-pitch installed ({e})."), 500
    except Exception as e:
        kind = "audio" if ext in AUDIO_EXTS else "MIDI"
        return jsonify(error=f"Couldn't read that {kind} file: {e}"), 400

    song = _song_from_pretty_midi(pm, f.filename, midi)
    if song is None:
        return jsonify(error="That file has no notes."), 400
    return jsonify(song)


@app.post("/api/parse_notes")
def parse_notes():
    """Finalize a live MIDI-controller recording (from the browser's Web MIDI API)."""
    body = request.get_json(silent=True) or {}
    try:
        notes = [(n["pitch"], n["start"], n["end"], n.get("velocity", 100)) for n in body.get("notes", [])]
    except (KeyError, TypeError):
        return jsonify(error="Malformed note list."), 400
    song = _song_from_notes(notes, body.get("filename", "Live MIDI input"))
    if song is None:
        return jsonify(error="No notes were recorded."), 400
    return jsonify(song)


@app.post("/api/describe")
def describe_route():
    """Name a held set of MIDI pitches - used for live MIDI-controller display."""
    pitches = (request.get_json(silent=True) or {}).get("pitches", [])
    return jsonify(describe(tuple(int(p) for p in pitches)))

# ---------------------------------------------------------------- export

def _pretty_midi_from_tracks(tracks: list) -> pretty_midi.PrettyMIDI:
    """Rebuild a PrettyMIDI from the song shape the frontend holds - the inverse of
    `_song_from_pretty_midi`. Works for any song, regardless of where it came from.
    """
    pm = pretty_midi.PrettyMIDI()
    for tr in tracks:
        inst = pretty_midi.Instrument(program=0, is_drum=bool(tr.get("is_drum")), name=tr.get("name", ""))
        for n in tr.get("notes", []):
            inst.notes.append(pretty_midi.Note(velocity=int(n.get("velocity", 100)), pitch=int(n["pitch"]),
                                                start=float(n["start"]), end=float(n["end"])))
        pm.instruments.append(inst)
    return pm


def _source_midi(body: dict):
    """The song's source MIDI bytes as sent back by the browser (None for live MIDI-controller
    input, which never had a file). Raises ValueError if the data is garbled."""
    if not body.get("midi"):
        return None
    try:
        return base64.b64decode(body["midi"], validate=True)
    except Exception as e:
        raise ValueError("The song's MIDI data is corrupt.") from e


@app.post("/api/export/midi")
def export_midi():
    body = request.get_json(silent=True) or {}
    tracks = body.get("tracks", [])
    if not any(tr.get("notes") for tr in tracks):
        return jsonify(error="Nothing to export."), 400
    name = Path(body.get("filename") or "song").stem
    try:
        midi = _source_midi(body)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    if midi is None:
        midi = _midi_bytes(_pretty_midi_from_tracks(tracks))
    return send_file(io.BytesIO(midi), mimetype="audio/midi", as_attachment=True, download_name=f"{name}.mid")


@app.post("/api/export/musicxml")
def export_musicxml():
    body = request.get_json(silent=True) or {}
    tracks = body.get("tracks", [])
    if not any(tr.get("notes") for tr in tracks):
        return jsonify(error="Nothing to export."), 400
    name = Path(body.get("filename") or "song").stem
    try:
        midi = _source_midi(body)
    except ValueError as e:
        return jsonify(error=str(e)), 400

    try:
        pm = pretty_midi.PrettyMIDI(io.BytesIO(midi)) if midi is not None else _pretty_midi_from_tracks(tracks)
        data, key_name = musicxml_bytes(pm, name)
    except Exception as e:
        return jsonify(error=f"Couldn't build MusicXML: {e}"), 500

    return Response(data, mimetype="application/vnd.recordare.musicxml+xml",
                     headers={"Content-Disposition": f'attachment; filename="{name}.musicxml"',
                              "X-Detected-Key": key_name or ""})


# ---------------------------------------------------------------- live audio

subscribers: list[queue.Queue] = []
sub_lock = threading.Lock()
engine = None
last_name = None
last_pcs: set = set()


def broadcast(event: dict):
    global last_name, last_pcs
    if event.get("type") == "chord":
        d = describe(tuple(event["pitches"]))
        event.update(d)
        pcs = {p % 12 for p in event["pitches"]}
        # Same chord name, or only part of the last chord still sounding:
        # update the display but don't add a new entry to the history strip.
        event["same_name"] = bool(pcs) and (d["name"] == last_name or pcs <= last_pcs)
        if not event["same_name"]:
            last_name, last_pcs = d["name"], pcs
    with sub_lock:
        for q in list(subscribers):
            q.put(event)


@app.get("/api/devices")
def devices():
    try:
        from live import LiveEngine
        return jsonify(LiveEngine.devices())
    except Exception as e:
        return jsonify(error=f"Couldn't list audio devices: {e}"), 500


@app.post("/api/live/start")
def live_start():
    global engine, last_name, last_pcs
    try:
        from live import LiveEngine
        if engine is None:
            engine = LiveEngine(broadcast)
        dev = (request.get_json(silent=True) or {}).get("device")
        last_name, last_pcs = None, set()
        if dev in (None, ""):
            dev = None
        elif not (isinstance(dev, str) and dev.startswith("loop:")):
            dev = int(dev)
        engine.start(dev)
        return jsonify(ok=True)
    except ImportError as e:
        return jsonify(error=f"Live mode needs basic-pitch and sounddevice installed ({e})."), 500
    except Exception as e:
        return jsonify(error=f"Couldn't start listening: {e}"), 500


@app.post("/api/live/stop")
def live_stop():
    if engine is not None:
        engine.stop()
    return jsonify(ok=True)


@app.post("/api/live/finish")
def live_finish():
    """Stop listening and transcribe the whole recording - same result shape as an upload."""
    if engine is None:
        return jsonify(error="Nothing was listening."), 400
    audio, sr = engine.finish()
    if audio is None or len(audio) < sr * 0.5:
        return jsonify(error="Didn't capture enough audio to transcribe."), 400
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        from scipy.io import wavfile
        wavfile.write(tmp_path, sr, audio)
        pm = _transcribe(tmp_path)
    except Exception as e:
        return jsonify(error=f"Couldn't transcribe the recording: {e}"), 500
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    song = _song_from_pretty_midi(pm, "Live recording", _midi_bytes(pm))
    if song is None:
        return jsonify(error="No notes came out of that recording."), 400
    return jsonify(song)


@app.get("/api/live/stream")
def live_stream():
    q = queue.Queue()
    with sub_lock:
        subscribers.append(q)

    def gen():
        try:
            yield "retry: 2000\n\n"
            while True:
                try:
                    ev = q.get(timeout=15)
                    yield f"data: {json.dumps(ev)}\n\n"
                except queue.Empty:
                    yield ": keep-alive\n\n"
        finally:
            with sub_lock:
                if q in subscribers:
                    subscribers.remove(q)

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    app.run(debug=False, threaded=True)
