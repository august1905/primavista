"""Read a system's MusicXML back into bars of (onset, length, pitches) events
(with music21), for the tests and for scoring."""
import warnings
import xml.etree.ElementTree as ET

from music21 import bar, chord, clef, converter, harmony, key, meter, spanner, stream

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- reading
def _staff_streams(score, n_staves):
    parts = list(score.parts)
    return parts[:n_staves] + [None] * max(0, n_staves - len(parts))


def _first(stream_, cls):
    for e in stream_.recurse().getElementsByClass(cls):
        return e
    return None


def _last(stream_, cls):
    out = None
    for e in stream_.recurse().getElementsByClass(cls):
        out = e
    return out


def _parse(path):
    """music21's score of a file. With no time signature in it, a whole-bar
    rest keeps its written length (music21 would make it a bar of 4/4)."""
    root = ET.parse(path).getroot()
    if root.find(".//time") is None:
        for r in root.iter("rest"):
            r.attrib.pop("measure", None)
        return converter.parseData(ET.tostring(root, encoding="unicode"), format="musicxml")
    return converter.parse(path)


def _member_ties(n):
    """(midi, tie type or None) of each note of a music21 note or chord."""
    mem = list(n.notes) if isinstance(n, chord.Chord) else [n]
    out = []
    for x in mem:
        p = getattr(x, "pitch", None)
        if p is None:
            continue
        t = x.tie if x.tie is not None else (n.tie if len(mem) == 1 else None)
        out.append((p.midi, t.type if t is not None else None))
    return out


TIE_GAP = 2.0   # quarters a tie may bridge when the voices around it don't add up


def staff_events(measures):
    """Events of one staff's bars with ties joined note to note: a note carrying
    a tie stop continues the open tie of its own pitch on the staff, in any
    voice. music21's stripTies flattens the voices and joins by adjacency, so a
    tied note followed by the same pitch in another voice swallowed it, and the
    note it was tied to was played again.
    Returns per bar (events, chords, tie_in, tie_out): tie_in holds the
    (offset, midi) of tie stops with no tie open (tied in from the previous
    system), tie_out the notes whose tie is still open at the end (tied into
    the next system); stitch joins the two."""
    open_ = {}          # midi -> record of the note whose tie is open
    out, pos = [], 0.0
    for m in measures:
        items, chords_ = [], []
        for k, n in enumerate(m.recurse().notes):
            off = float(n.getOffsetInHierarchy(m))
            if isinstance(n, harmony.ChordSymbol):
                chords_.append((off, n.figure))
                continue
            items.append((off, k, n))
        items.sort(key=lambda x: (x[0], x[1]))   # time order across the voices
        recs = []
        for off, k, n in items:
            ql, grace, at = float(n.quarterLength), n.duration.isGrace, pos + off
            for midi, tt in _member_ties(n):
                o = open_.get(midi)
                if not grace and tt in ("stop", "continue") and o is not None \
                        and o["at"] < at - 1e-6 and at - (o["at"] + o["ql"]) <= TIE_GAP + 1e-6:
                    o["ql"] = max(o["at"] + o["ql"], at + ql) - o["at"]
                    if tt == "stop":
                        del open_[midi]
                    continue
                if o is not None and not grace and at >= o["at"] + 1e-6:
                    del open_[midi]     # struck again: that tie went nowhere
                rec = {"off": off, "ql": ql, "midi": midi, "grace": grace, "k": k, "at": at,
                       "tie_in": not grace and tt in ("stop", "continue"), "tie_out": False}
                recs.append(rec)
                if not grace and tt in ("start", "continue"):
                    open_[midi] = rec
        out.append((recs, chords_))
        pos += float(m.highestTime)
    for rec in open_.values():
        rec["tie_out"] = True
    bars = []
    for recs, chords_ in out:
        ev, groups = [], {}
        for r in recs:      # a chord stays one event unless a tie lengthened some of its notes
            key_ = (r["k"], r["ql"])
            if key_ not in groups:
                groups[key_] = (r["off"], r["ql"], [], r["grace"])
                ev.append(groups[key_])
            groups[key_][2].append(r["midi"])
        tin = {(round(r["off"], 3), r["midi"]) for r in recs if r["tie_in"]}
        tout = {(round(r["off"], 3), r["midi"]) for r in recs if r["tie_out"]}
        bars.append((ev, chords_, tin, tout))
    return bars


def _rest_bars(path):
    """Indices of the bars a multi-bar rest stands for after its first one
    (<multiple-rest>n: the next n-1 bars): the truth counts the rest as one
    bar, the MusicXML writes all n."""
    out = set()
    try:
        root = ET.parse(path).getroot()
    except Exception:  # noqa: BLE001
        return out
    part = root.find("part")
    if part is None:
        return out
    for i, m in enumerate(part.findall("measure")):
        n = m.findtext("attributes/measure-style/multiple-rest")
        if n and n.strip().isdigit():
            out.update(range(i + 1, i + int(n)))
    return out


def read_chunk(paths, n_staves):
    """Return dict with measures + attributes, or None."""
    measures, attrs = [], {"fifths": None, "time": None, "clefs_first": [],
                           "clefs_last": []}
    for path in paths:
        try:
            sc = _parse(path)
        except Exception:
            continue
        staves = _staff_streams(sc, n_staves)
        if attrs["fifths"] is None:
            ks = _first(sc, key.KeySignature)
            attrs["fifths"] = ks.sharps if ks is not None else None
        if attrs["time"] is None:
            ts = _first(sc, meter.TimeSignature)
            attrs["time"] = (ts.numerator, ts.denominator) if ts is not None else None
        per_staff = []
        for st in staves:
            if st is None:
                per_staff.append([])
                attrs["clefs_first"].append(None)
                attrs["clefs_last"].append(None)
                continue
            c0, c1 = _first(st, clef.Clef), _last(st, clef.Clef)
            attrs["clefs_first"].append(_clef_name(c0))
            attrs["clefs_last"].append(_clef_name(c1))
            endings = {}
            for rb in st.recurse().getElementsByClass(spanner.RepeatBracket):
                try:
                    num = int(str(rb.number).split(",")[0].strip())
                except ValueError:
                    num = 1
                for m in rb.getSpannedElements():
                    endings[id(m)] = num
            # a bar's length is its own notes', not the joined ones': a note tied
            # into the next bar doesn't make its bar longer (a chord
            # tied over the barline made a 3/4 bar 5 beats)
            bars_ = list(st.getElementsByClass(stream.Measure))
            ms = []
            for m, (ev, chords_, tin, tout) in zip(bars_, staff_events(bars_)):
                lb, rb_ = m.leftBarline, m.rightBarline
                ms.append({
                    "events": ev, "chords": chords_, "tie_in": tin, "tie_out": tout,
                    "len": float(m.highestTime),
                    "has_content": bool(ev) or bool(list(m.recurse().notesAndRests)),
                    "rep_start": isinstance(lb, bar.Repeat) and lb.direction == "start",
                    "rep_end": isinstance(rb_, bar.Repeat) and rb_.direction == "end",
                    "ending": endings.get(id(m), 0),
                    "m21": m,
                })
            per_staff.append(ms)
        n_meas = max(len(x) for x in per_staff) if per_staff else 0
        covered = _rest_bars(path)
        for i in range(n_meas):
            if i in covered:
                continue
            row = [x[i] if i < len(x) else None for x in per_staff]
            if not any(r and r["has_content"] for r in row):
                continue
            measures.append({
                "staves": row,
                "index": i,          # the bar's place in the MusicXML (empty bars are left out)
                "len": max(r["len"] for r in row if r),
                "rep_start": any(r and r["rep_start"] for r in row),
                "rep_end": any(r and r["rep_end"] for r in row),
                "ending": max((r["ending"] for r in row if r), default=0),
                "chords": [c for r in row if r for c in r["chords"]],
            })
    if not measures:
        return None
    return {"measures": measures, **attrs}


def _clef_name(c):
    return "bass" if isinstance(c, clef.FClef) else "treble" if isinstance(c, clef.GClef) else None
