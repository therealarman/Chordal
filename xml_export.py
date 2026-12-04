"""
MIDI -> MusicXML for the "Save MusicXML" button.

music21 does the conversion itself (it reads the MIDI, quantizes it into measures, and writes
the XML). Around that, this module:
  - splits each wide-range part into a braced treble/bass grand staff, since music21 leaves a
    piano part on a single staff
  - detects the key, writes the key signature, and spells black keys to suit it
    (B-flat, not A-sharp, in F major)
"""
import tempfile
from pathlib import Path

import pretty_midi

SPLIT_PITCH = 60   # middle C: at or above goes on the treble staff


def _part_name(inst: pretty_midi.Instrument) -> str:
    return inst.name.strip() or ("Drums" if inst.is_drum else pretty_midi.program_to_instrument_name(inst.program))


def _split_staves(pm: pretty_midi.PrettyMIDI) -> list:
    """Replace each two-handed part in `pm` with a right-hand and a left-hand instrument, in
    place. The instruments are swapped on the original object, not copied into a new one,
    so the file keeps its own tempo map and time signature when written back out.

    Returns (name, role, is_drum) per instrument, role being None, "rh" or "lh".
    """
    instruments, staves = [], []
    for inst in pm.instruments:
        if not inst.notes:
            continue
        name = _part_name(inst)
        hi = [n for n in inst.notes if n.pitch >= SPLIT_PITCH]
        lo = [n for n in inst.notes if n.pitch < SPLIT_PITCH]
        # A genuinely two-handed part: each side holds a real share of the notes.
        if not inst.is_drum and min(len(hi), len(lo)) >= max(4, 0.1 * len(inst.notes)):
            for notes, role in ((hi, "rh"), (lo, "lh")):
                half = pretty_midi.Instrument(program=inst.program, is_drum=False, name=name)
                half.notes = notes
                instruments.append(half)
                staves.append((name, role, False))
        else:
            inst.name = name
            instruments.append(inst)
            staves.append((name, None, inst.is_drum))
    pm.instruments = instruments
    return staves


def musicxml_bytes(pm: pretty_midi.PrettyMIDI, title: str):
    """Convert `pm` (modified in place) to MusicXML. Returns (xml bytes, detected key name)."""
    from music21 import clef, converter, key, layout, metadata

    staves = _split_staves(pm)

    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp:
        mid_path = tmp.name
    xml_path = mid_path[:-4] + ".musicxml"
    try:
        pm.write(mid_path)
        score = converter.parse(mid_path)
        parts = list(score.parts)
        score.metadata = metadata.Metadata(title=title)

        detected = None
        if any(not drum for _, _, drum in staves):
            try:
                detected = score.analyze("key")
            except Exception:
                detected = None

        for i, (part, (name, role, drum)) in enumerate(zip(parts, staves)):
            part.partName = name
            first = part.getElementsByClass("Measure").first()
            if first is None:
                continue
            if detected is not None and not drum:
                for old in first.getElementsByClass(("KeySignature", "Key")):
                    first.remove(old)
                first.insert(0, key.KeySignature(detected.sharps))
                # Spell black keys to suit the key: B-flat, not A-sharp, in a flat key.
                for n in part.recurse().notes:
                    for p in n.pitches:
                        alter = p.accidental.alter if p.accidental else 0
                        if (detected.sharps < 0 < alter) or (detected.sharps > 0 > alter):
                            p.getEnharmonic(inPlace=True)
            if role:
                for old in first.getElementsByClass("Clef"):
                    first.remove(old)
                first.insert(0, clef.TrebleClef() if role == "rh" else clef.BassClef())
            if role == "lh":
                prev = parts[i - 1]
                score.insert(0, layout.StaffGroup([prev, part], name=name, symbol="brace", barTogether=True))
                prev.partName, part.partName = f"{name} (RH)", f"{name} (LH)"

        score.write("musicxml", fp=xml_path)
        key_name = f"{detected.tonic.name.replace('-', 'b')} {detected.mode}" if detected is not None else None
        return Path(xml_path).read_bytes(), key_name
    finally:
        Path(mid_path).unlink(missing_ok=True)
        Path(xml_path).unlink(missing_ok=True)
