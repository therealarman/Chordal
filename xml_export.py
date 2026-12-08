"""
MIDI -> MusicXML for the "Save MusicXML" button.

The input is always a real MIDI file with its own timing - MuScriptor's (tempo map,
time signature, notes on its beat grid), an uploaded file, or the file written from
live MIDI input - never one rebuilt from note times in seconds. music21 reads it
straight from the bytes and quantizes it into measures. Quantization is restricted to
16ths (`quarterLengthDivisors=(4,)`): with triplets allowed too, music21 "rounds"
slightly early or late notes into spurious triplets.

Around that, this module:
  - splits each wide-range part into a braced treble/bass grand staff, since music21
    leaves a piano part on a single staff. The split is done on the same file (only the
    instrument list changes), so its tempo map and time signature carry over.
  - sets the key signature (the file's own if it has one, else detected) and spells
    black keys to suit it (B-flat, not A-sharp, in F major)
"""
import io

import pretty_midi

SPLIT_PITCH = 60   # middle C: at or above goes on the treble staff
QUANTIZE = (4,)    # 16th-note grid, no triplets


def _part_name(inst: pretty_midi.Instrument) -> str:
    return inst.name.strip() or ("Drums" if inst.is_drum else pretty_midi.program_to_instrument_name(inst.program))


def _two_handed(inst: pretty_midi.Instrument) -> bool:
    """Keyboard-type parts (GM pianos, mallets, organs; harp) spanning both clefs get a
    grand staff. Others (guitar, bass, strings...) keep one staff whatever their range."""
    if inst.is_drum or not inst.notes or not (inst.program <= 23 or inst.program == 46):
        return False
    hi = sum(1 for n in inst.notes if n.pitch >= SPLIT_PITCH)
    lo = len(inst.notes) - hi
    return min(hi, lo) >= max(4, 0.1 * len(inst.notes))


def _split_staves(pm: pretty_midi.PrettyMIDI) -> list:
    """Replace each two-handed part in `pm` with a right-hand and a left-hand instrument, in
    place, keeping the file's tempo map and time signature.

    Returns (name, role, is_drum) per instrument, role being None, "rh" or "lh".
    """
    instruments, staves = [], []
    for inst in pm.instruments:
        if not inst.notes:
            continue
        name = _part_name(inst)
        if _two_handed(inst):
            for notes, role in (([n for n in inst.notes if n.pitch >= SPLIT_PITCH], "rh"),
                                ([n for n in inst.notes if n.pitch < SPLIT_PITCH], "lh")):
                half = pretty_midi.Instrument(program=inst.program, is_drum=False, name=name)
                half.notes = notes
                half.control_changes = list(inst.control_changes)
                instruments.append(half)
                staves.append((name, role, False))
        else:
            inst.name = name
            instruments.append(inst)
            staves.append((name, None, inst.is_drum))
    pm.instruments = instruments
    return staves


def musicxml_bytes(midi: bytes, title: str):
    """Convert a MIDI file to MusicXML. Returns (xml bytes, key name)."""
    from music21 import clef, converter, key, layout, metadata

    pm = pretty_midi.PrettyMIDI(io.BytesIO(midi))
    file_key = pm.key_signature_changes[0] if pm.key_signature_changes else None
    if any(_two_handed(i) for i in pm.instruments):
        staves = _split_staves(pm)
        buf = io.BytesIO()
        pm.write(buf)
        midi = buf.getvalue()
    else:
        staves = [(_part_name(i), None, i.is_drum) for i in pm.instruments if i.notes]

    programs = [i.program for i in pm.instruments if i.notes]     # same order as staves
    score = converter.parseData(midi, format="midi", quarterLengthDivisors=QUANTIZE)
    parts = list(score.parts)
    score.metadata = metadata.Metadata(title=title)
    if len(parts) != len(staves):        # can't map parts to staves reliably: name nothing
        staves = [(p.partName or "Part", None, False) for p in parts]
        programs = [None] * len(parts)

    if file_key is not None:
        tonic = pretty_midi.key_number_to_key_name(file_key.key_number)   # e.g. "Bb Major"
        detected = key.Key(tonic.split()[0].replace("b", "-"), tonic.split()[1].lower())
    else:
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
        program = programs[i]
        if role:
            wanted = clef.TrebleClef() if role == "rh" else clef.BassClef()
        elif drum:
            wanted = clef.PercussionClef()
        elif program is not None and 24 <= program <= 31:     # guitars: written an octave up
            wanted = clef.Treble8vbClef()
        else:
            wanted = None                                       # music21's choice for the range
        if wanted is not None:
            for old in first.getElementsByClass("Clef"):
                first.remove(old)
            first.insert(0, wanted)
        if role == "lh":
            prev = parts[i - 1]
            score.insert(0, layout.StaffGroup([prev, part], name=name, symbol="brace", barTogether=True))
            prev.partName, part.partName = f"{name} (RH)", f"{name} (LH)"

    from music21.musicxml.m21ToXml import GeneralObjectExporter
    xml = GeneralObjectExporter(score).parse()
    key_name = f"{detected.tonic.name.replace('-', 'b')} {detected.mode}" if detected is not None else None
    return xml, key_name
