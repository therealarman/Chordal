"""Chord naming, spelling and segmentation helpers (music21)."""
import re
from functools import lru_cache

from music21 import chord, harmony, pitch

NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
# Conventional root spellings: flats for major-ish chords on black keys, sharps for most minors.
_PREFERRED_MAJOR = {1: "Db", 3: "Eb", 6: "F#", 8: "Ab", 10: "Bb"}
_PREFERRED_MINOR = {1: "C#", 3: "Eb", 6: "F#", 8: "G#", 10: "Bb"}
_ADD_DEGREES = {1: "b9", 2: "9", 3: "#9", 5: "11", 6: "#11", 8: "b13", 9: "13"}


def _spelled(midi: int, prefer: int) -> pitch.Pitch:
    """Spell a MIDI note with sharps (prefer=1) or flats (prefer=-1)."""
    p = pitch.Pitch(midi=midi)
    if p.accidental is not None and p.accidental.alter == -prefer:
        p = p.getEnharmonic()
    return p


def _figure(c: chord.Chord) -> str | None:
    try:
        fig = harmony.chordSymbolFigureFromChord(c)
    except Exception:
        return None
    if not fig or "Cannot Be Identified" in fig:
        return None
    return fig


def _too_cluttered(fig: str) -> bool:
    """music21 sometimes "names" a sparse/ambiguous voicing by listing every
    deviation from a fuller chord (comma-separated add/omit/bare-note clauses,
    e.g. "Gsus4add#9,F,omitD") - technically accurate but unreadable at a glance.
    Treat anything needing more than one such clause as effectively unnamed.
    """
    return "omit" in fig or "," in fig


def _clean_figure(fig: str, root: pitch.Pitch) -> str:
    # music21 writes "addA" style additions; turn them into scale degrees ("add9").
    def fix_add(m):
        added = pitch.Pitch(m.group(1))
        return "add" + _ADD_DEGREES.get((added.pitchClass - root.pitchClass) % 12, m.group(1))
    fig = re.sub(r"add([A-G][#-]*)", fix_add, fig)
    fig = re.sub(r"(?<=[A-G])-", "b", fig)        # E- -> Eb (root and slash bass)
    fig = re.sub(r"/([A-G])-", r"/\1b", fig)
    fig = fig.replace("power", "5")
    fig = re.sub(r"sus(?![24])", "sus4", fig)     # music21 "Dsus" means sus4
    return fig


def _display(p: pitch.Pitch) -> str:
    return p.name.replace("-", "b")


@lru_cache(maxsize=4096)
def describe(midis: tuple[int, ...]) -> dict:
    """Name a set of sounding MIDI pitches.

    Returns {"name", "full", "notes": [{"midi","step","alter","octave","label"}]}.
    """
    midis = tuple(sorted(set(midis)))
    if not midis:
        return {"name": "", "full": "", "notes": []}

    sharps = [_spelled(m, 1) for m in midis]
    candidates = [sharps, [_spelled(m, -1) for m in midis]]
    if len(sharps) > 1:
        candidates.append(pitch.simplifyMultipleEnharmonics(sharps))

    n_pcs = len({m % 12 for m in midis})
    best = None
    for ps in candidates:
        c = chord.Chord(ps)
        fig = _figure(c)
        root = c.root()
        minor = c.isMinorTriad() or (fig is not None and re.match(r"^[A-G][#-]?m(?!aj)", fig) is not None)
        preferred = (_PREFERRED_MINOR if minor else _PREFERRED_MAJOR).get(root.pitchClass)
        odd = fig is not None and (("power" in fig and n_pcs > 2) or re.search(r"add[A-G][#-]", fig))
        score = (
            (0 if fig else 10)                                            # prefer an identifiable chord
            + (4 if odd else 0)                                           # ...that isn't a strange spelling
            + (0 if preferred is None or _display(root) == preferred else 3)
            + sum(abs(p.accidental.alter) if p.accidental else 0 for p in ps) * 0.1
            + (5 if any(p.name in ("B#", "E#", "C-", "F-") for p in ps) else 0)
            + (len(fig) * 0.02 if fig else 0)
        )
        if best is None or score < best[0]:
            best = (score, ps, c, fig, root)
    _, ps, c, fig, root = best

    pcs = {m % 12 for m in midis}
    if len(midis) == 1:
        name, full = _display(ps[0]), ps[0].nameWithOctave.replace("-", "b")
    elif len(pcs) == 1:
        name, full = _display(ps[0]), "octaves"
    elif c.isDiminishedSeventh():                  # symmetrical: name it from the bass
        name, full = f"{_display(ps[0])}dim7", f"{_display(ps[0])} diminished seventh chord"
    elif fig and not _too_cluttered(fig):
        name = _clean_figure(fig, root).replace("ø7", "m7b5").replace("o7", "dim7")
        full = f"{_display(root)} {c.commonName}"
    else:
        name = " ".join(dict.fromkeys(_display(p) for p in ps))
        full = f"{_display(root)} {c.commonName}"

    notes = [{
        "midi": int(m),
        "step": p.step,
        "alter": int(p.accidental.alter) if p.accidental else 0,
        "octave": int(p.octave),
        "label": p.nameWithOctave.replace("-", "b"),
    } for m, p in zip(midis, ps)]
    return {"name": name, "full": full, "notes": notes}


def segment_notes(notes, min_dur=0.08):
    """Turn notes [(start, end, pitch), ...] into a chord timeline.

    Each segment is a stretch of time where the same set of pitches is sounding.
    Segments shorter than min_dur (passing overlaps) are absorbed into neighbours.
    """
    if not notes:
        return []
    bounds = sorted({t for s, e, _ in notes for t in (s, e)})
    starts = sorted(notes)                      # by start time
    segs = []
    active, i = [], 0
    for a, b in zip(bounds, bounds[1:]):
        while i < len(starts) and starts[i][0] <= a:
            active.append(starts[i]); i += 1
        active = [n for n in active if n[1] > a]
        pitches = tuple(sorted({n[2] for n in active}))
        if segs and segs[-1]["pitches"] == pitches:
            segs[-1]["end"] = b
        else:
            segs.append({"start": a, "end": b, "pitches": pitches})

    merged = []
    for s in segs:
        if merged and (s["end"] - s["start"]) < min_dur:
            merged[-1]["end"] = s["end"]          # too short: extend the previous chord
        elif merged and merged[-1]["pitches"] == s["pitches"]:
            merged[-1]["end"] = s["end"]
        else:
            merged.append(dict(s))

    # Harmony pass: a moment where only part of the current chord is sounding
    # (an arpeggio note, a held root+fifth) still belongs to that chord, and
    # neighbouring segments with the same chord name are one chord.
    chords = []
    for s in merged:
        if not s["pitches"]:
            continue
        pcs = {p % 12 for p in s["pitches"]}
        if chords and (pcs <= chords[-1]["pcs"] or describe(s["pitches"])["name"] == chords[-1]["name"]):
            prev = chords[-1]
            prev["end"] = s["end"]
            if len(pcs) > len(prev["pcs"]) or (pcs == prev["pcs"] and len(s["pitches"]) > len(prev["pitches"])):
                prev["pitches"], prev["pcs"] = s["pitches"], pcs     # keep the fullest voicing
            continue
        chords.append({**s, "pcs": pcs, "name": describe(s["pitches"])["name"]})
    if len(chords) > 1 and chords[0]["pcs"] <= chords[1]["pcs"]:     # piece starts with a partial chord
        chords[1]["start"] = chords[0]["start"]
        chords.pop(0)

    out = []
    for c in chords:
        d = describe(c["pitches"])
        out.append({"start": round(c["start"], 4), "end": round(c["end"], 4), **d})
    return out
