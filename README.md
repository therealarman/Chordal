# Chordal, a music analyzer (WIP)

A WIP tool to display chordal information for music (specifically solo piano compositions) either played live via a midi connection or recorded through computer audio and translated to midi.

See each chord as it's played, and save the result as MIDI or MusicXML.

- **Files**: a `.mid` file is read directly. An audio file (`.wav`, `.flac`, `.ogg`,
  `.mp3`, `.m4a`, `.aac`) is transcribed to notes by
  [MuScriptor](https://huggingface.co/MuScriptor/muscriptor-small), shown chunk by
  chunk as it goes.
- **Live audio**: from a microphone, or from your computer's audio (Windows WASAPI
  loopback). It's transcribed in 5-second chunks, so it's shown on a short delay.
- **Live MIDI input**: chords appear instantly from a MIDI keyboard, and the
  performance is saved straight to a `.mid`.

## Setup

Requires Python 3.11 (other recent versions may work, but 3.11 is what it's tested on).

### 1. Install the packages

Create a virtual environment (recommended):

```
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
```

**With an NVIDIA GPU (Windows/Linux)**: install the CUDA build of PyTorch first
(pip's default `torch` on Windows is CPU-only):

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Then, for everyone:

```
pip install -r requirements.txt
```

### 2. Get access to the model (Hugging Face)

MuScriptor's weights are free but gated on Hugging Face, so you need an account.

1. Accept the license for each model size you plan to use (access is granted
   immediately):
   - [muscriptor-small](https://huggingface.co/MuScriptor/muscriptor-small) (the default, recommended)
   - [muscriptor-medium](https://huggingface.co/MuScriptor/muscriptor-medium)
   - [muscriptor-large](https://huggingface.co/MuScriptor/muscriptor-large)
2. Log in on this machine once, with a read token from
   [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens):

   ```
   hf auth login
   ```

   Or set the `HF_TOKEN` environment variable to the token instead.

The first time you transcribe with a model size, its weights are downloaded into the
Hugging Face cache (`~/.cache/huggingface/hub`). After that they load from there. Set
`HF_HOME` to keep them somewhere else.

You can skip this step if you only use MIDI files and live MIDI input.

### 3. Run

```
python app.py
```

Then open <http://127.0.0.1:5000>.


### TO-DO

- ~~Implement chord transcription for livi MIDI~~
- ~~Switch from BasicPitch model to MuScriptor for audio-to-midi support~~
- Swap from running in browswer to running as a local application / VST (or both)
- Parse & analyze multiple instruments from MuScriptor seperately