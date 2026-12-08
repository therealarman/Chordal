"""
Chord Viewer: see each chord as it's played, from a MIDI/audio file or live input.

    pip install -r requirements.txt
    python app.py
    -> open http://127.0.0.1:5000

Transcription is MuScriptor (transcriber.py), which needs its model weights from Hugging
Face: accept the license at https://huggingface.co/MuScriptor/muscriptor-small and log in
on this machine (`hf auth login`) once.

Three inputs:
  - Files: a .mid is read directly; an audio file is transcribed by MuScriptor, its notes
    streamed to the page chunk by chunk, then replaced by the final MIDI with a beat grid.
  - Live audio (live.py): transcribed in 5 s chunks and shown on a delay; when recording
    stops, the last bit is transcribed and the same notes are written to MIDI with a
    beat grid (nothing is transcribed twice).
  - Live MIDI input (midi_input.py): chords instantly, saved straight to a .mid.
Every song keeps its MIDI file (`song["midi"]`), and exports work from that file.
"""
import base64
import io
import json
import queue
import tempfile
import threading
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_file

import midi_input
import transcriber
from chords import describe, segment_notes
from xml_export import musicxml_bytes

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
HERE = Path(__file__).parent

MIDI_EXTS = {".mid", ".midi"}
AUDIO_EXTS = {".wav", ".wave", ".flac", ".ogg", ".mp3", ".m4a", ".aac"}


def _size(value) -> str:
    return value if value in transcriber.MODEL_SIZES else transcriber.DEFAULT_SIZE


@app.get("/")
def index():
    return send_file(HERE / "index.html")


@app.get("/api/config")
def config():
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        gpu = None
    return jsonify(model_sizes=list(transcriber.MODEL_SIZES), default_size=transcriber.DEFAULT_SIZE, gpu=gpu)


@app.post("/api/describe")
def describe_route():
    """Name a set of MIDI pitches."""
    pitches = (request.get_json(silent=True) or {}).get("pitches", [])
    return jsonify(describe(tuple(int(p) for p in pitches)))

# ---------------------------------------------------------------- files

@app.post("/api/parse")
def parse():
    """A MIDI file: read directly, no transcription."""
    f = request.files.get("file")
    if f is None or f.filename == "":
        return jsonify(error="No file uploaded."), 400
    try:
        song = transcriber.song_from_midi(f.read(), f.filename, source="midi-file")
    except Exception as e:
        return jsonify(error=f"Couldn't read that MIDI file: {e}"), 400
    if song is None:
        return jsonify(error="That file has no notes."), 400
    return jsonify(song)


def _line(obj) -> str:
    return json.dumps(obj) + "\n"


@app.post("/api/transcribe")
def transcribe_route():
    """An audio file, through MuScriptor. Streams newline-delimited JSON:
    start -> progress (per 5 s chunk: new notes, open notes, chords so far) -> done (song)."""
    f = request.files.get("file")
    if f is None or f.filename == "":
        return jsonify(error="No file uploaded."), 400
    size = _size(request.form.get("size"))
    ext = Path(f.filename).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        f.save(tmp)
        tmp_path = tmp.name
    try:
        audio = transcriber.load_audio(tmp_path)
    except Exception as e:
        return jsonify(error=f"Couldn't read that audio file ({str(e) or type(e).__name__})."), 400
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    filename = f.filename

    def gen():
        yield _line({"type": "start", "filename": filename, "duration": round(len(audio) / transcriber.SAMPLE_RATE, 3)})
        try:
            yield _line({"type": "status", "text": f"Loading the {size} model…"})
            transcriber.get_model(size)
            yield _line({"type": "status", "text": "Transcribing…"})
            done, open_notes = [], []
            for kind, payload in transcriber.stream_transcription(audio, size):
                if kind == "progress":
                    done += payload["new"]
                    open_notes = payload["open"]
                    pitched = [(n["start"], n["end"], n["pitch"]) for n in done + open_notes if not n["is_drum"]]
                    yield _line({"type": "progress", **payload, "chords": segment_notes(pitched)})
                elif kind == "status":
                    yield _line({"type": "status", "text": payload})
                elif kind == "done":
                    song = transcriber.song_from_midi(payload, filename, source="muscriptor")
                    if song is None:
                        yield _line({"type": "error", "error": "No notes came out of that file."})
                    else:
                        yield _line({"type": "done", "song": song})
        except transcriber.ModelUnavailable as e:
            yield _line({"type": "error", "error": str(e)})
        except Exception as e:
            yield _line({"type": "error", "error": f"Transcription failed: {e}"})

    return Response(gen(), mimetype="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

# ---------------------------------------------------------------- export

def _export_midi(body: dict) -> bytes:
    """The song's MIDI file: as transcribed/uploaded/recorded, or - if its notes were
    edited - the edits written on top of it, keeping its tempo map and signatures."""
    tracks = body.get("tracks", [])
    if not any(tr.get("notes") for tr in tracks):
        raise ValueError("Nothing to export.")
    if not body.get("midi"):
        return transcriber.midi_from_tracks(tracks)
    try:
        midi = base64.b64decode(body["midi"], validate=True)
    except Exception as e:
        raise ValueError("The song's MIDI data is corrupt.") from e
    if body.get("edited"):
        return transcriber.rebuild_midi(midi, tracks)
    return midi


@app.post("/api/export/midi")
def export_midi():
    body = request.get_json(silent=True) or {}
    try:
        midi = _export_midi(body)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    name = Path(body.get("filename") or "song").stem
    return send_file(io.BytesIO(midi), mimetype="audio/midi", as_attachment=True, download_name=f"{name}.mid")


@app.post("/api/export/musicxml")
def export_musicxml():
    body = request.get_json(silent=True) or {}
    try:
        midi = _export_midi(body)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    name = Path(body.get("filename") or "song").stem
    try:
        data, key_name = musicxml_bytes(midi, name)
    except Exception as e:
        return jsonify(error=f"Couldn't build MusicXML: {e}"), 500
    return Response(data, mimetype="application/vnd.recordare.musicxml+xml",
                    headers={"Content-Disposition": f'attachment; filename="{name}.musicxml"',
                             "X-Detected-Key": key_name or ""})

# ---------------------------------------------------------------- live events (SSE)

subscribers: list[queue.Queue] = []
sub_lock = threading.Lock()


def broadcast(event: dict):
    with sub_lock:
        for q in list(subscribers):
            q.put(event)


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
                    yield f"data: {json.dumps(q.get(timeout=15))}\n\n"
                except queue.Empty:
                    yield ": keep-alive\n\n"
        finally:
            with sub_lock:
                if q in subscribers:
                    subscribers.remove(q)

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

# ---------------------------------------------------------------- live audio

session = None          # the current live.LiveAudioSession
session_lock = threading.Lock()


@app.get("/api/devices")
def devices():
    try:
        import live
        return jsonify(live.devices())
    except Exception as e:
        return jsonify(error=f"Couldn't list audio devices: {e}"), 500


@app.post("/api/live/start")
def live_start():
    global session
    import live
    body = request.get_json(silent=True) or {}
    dev = body.get("device")
    if dev in (None, ""):
        dev = None
    elif not (isinstance(dev, str) and dev.startswith("loop:")):
        dev = int(dev)
    with session_lock:
        if session is not None:
            session.stop()
        session = live.LiveAudioSession(broadcast, size=_size(body.get("size")))
        try:
            session.start(dev)
        except transcriber.ModelUnavailable as e:
            session = None
            return jsonify(error=str(e)), 500
        except Exception as e:
            session = None
            return jsonify(error=f"Couldn't start listening: {e}"), 500
    return jsonify(ok=True)


@app.post("/api/live/stop")
def live_stop():
    """Abort: stop listening, throw the recording away."""
    global session
    with session_lock:
        if session is not None:
            session.stop()
            session = None
    broadcast({"type": "status", "text": "Stopped"})
    return jsonify(ok=True)


@app.post("/api/live/finish")
def live_finish():
    """Stop listening and finish the live transcription: the chunks still waiting and the
    final part-chunk are transcribed, then the MIDI is built (with a beat grid) from the
    notes already transcribed - nothing is transcribed twice."""
    global session
    with session_lock:
        s, session = session, None
    if s is None:
        return jsonify(error="Nothing was listening."), 400
    broadcast({"type": "status", "text": "Finishing the transcription…"})
    audio = s.stop(finish=True)
    if len(audio) < transcriber.SAMPLE_RATE * 0.5:
        return jsonify(error="Didn't capture enough audio to transcribe."), 400
    try:
        midi = s.transcriber.finish(audio)
    except Exception as e:
        return jsonify(error=f"Couldn't transcribe the recording: {e}"), 500
    song = transcriber.song_from_midi(midi, "Live recording", source="muscriptor")
    if song is None:
        return jsonify(error="No notes came out of that recording."), 400
    broadcast({"type": "status", "text": "Done"})
    return jsonify(song)

# ---------------------------------------------------------------- live MIDI input

midi_session = midi_input.MidiInputSession(broadcast)


@app.get("/api/midi/ports")
def midi_ports():
    try:
        return jsonify(midi_input.ports())
    except Exception as e:
        return jsonify(error=f"Couldn't list MIDI inputs: {e}"), 500


@app.post("/api/midi/open")
def midi_open():
    name = (request.get_json(silent=True) or {}).get("port")
    try:
        if name:
            midi_session.open(name)
        else:
            midi_session.close()
    except Exception as e:
        return jsonify(error=f"Couldn't open that MIDI input: {e}"), 500
    return jsonify(ok=True)


@app.post("/api/midi/record")
def midi_record():
    midi_session.start_recording()
    return jsonify(ok=True)


@app.post("/api/midi/discard")
def midi_discard():
    midi_session.recording = False
    return jsonify(ok=True)


@app.post("/api/midi/stop")
def midi_stop():
    """Stop recording; the take is written straight to a .mid - no transcription."""
    midi = midi_session.stop_recording()
    if midi is None:
        return jsonify(error="No notes were recorded."), 400
    return jsonify(transcriber.song_from_midi(midi, "Live MIDI input", source="midi-input"))


if __name__ == "__main__":
    app.run(debug=False, threaded=True)
