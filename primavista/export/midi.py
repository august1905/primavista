"""MusicXML -> Standard MIDI File (format 1), in pure Python.

One track per staff of each part (a piano score gives its right and left
hand on tracks 1 and 2), a first track with the tempo, meter and key. Tied
notes sound once; grace notes are played short on the beat; repeats are not
unfolded; the tempo is the score's <sound tempo>, else 120 quarters a
minute. Pitches are read as written in the MusicXML (Primavista writes
sounding pitches; a part's <transpose> is applied)."""
from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from fractions import Fraction as F

PPQ = 480
DEFAULT_TEMPO = 120.0
VELOCITY = 80
GRACE = F(1, 8)                      # quarters a grace note sounds
STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _num(e, default=0):
    try:
        return F(str(e.text).strip()) if e is not None and e.text else F(default)
    except (ValueError, ZeroDivisionError):
        return F(default)


def _vlq(n):
    """MIDI variable-length quantity."""
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def _chunk(kind, body):
    return kind + struct.pack(">I", len(body)) + body


def _track(events):
    """events: [(tick, order, bytes)] -> MTrk chunk (sorted, delta times,
    end of track)."""
    body, now = bytearray(), 0
    for tick, _, data in sorted(events, key=lambda e: (e[0], e[1])):
        body += _vlq(max(0, tick - now)) + data
        now = max(now, tick)
    body += b"\x00\xff\x2f\x00"
    return _chunk(b"MTrk", bytes(body))


def _meta(kind, data):
    return bytes([0xFF, kind]) + _vlq(len(data)) + data


def _ticks(q):
    return int(round(q * PPQ))


def read_notes(root):
    """Notes of a score-partwise root: returns (notes, tempos, meters, keys)
    with notes = [(part index, staff, midi, onset, duration)] in quarters
    (ties joined, graces GRACE long), tempos = [(onset, bpm)], meters =
    [(onset, beats, beat type)], keys = [(onset, fifths, mode)]."""
    notes, tempos, meters, keys = [], [], [], []
    for pi, part in enumerate(root.findall("part")):
        div, start = F(1), F(0)
        transpose = 0
        open_ties = {}                # (staff, midi) -> index in notes
        for m in part.findall("measure"):
            pos, end = F(0), F(0)
            last_onset = F(0)
            for e in m:
                if e.tag == "attributes":
                    d = e.find("divisions")
                    if d is not None and _num(d) > 0:
                        div = _num(d)
                    tr = e.find("transpose")
                    if tr is not None:
                        transpose = int(_num(tr.find("chromatic"))) + 12 * int(_num(tr.find("octave-change")))
                    if pi == 0:
                        for t in e.findall("time"):
                            beats = t.findtext("beats")
                            bt = t.findtext("beat-type")
                            try:
                                n = sum(int(x) for x in str(beats).split("+"))
                                meters.append((start + pos, n, int(bt)))
                            except (TypeError, ValueError):
                                pass
                        for k in e.findall("key"):
                            if k.find("fifths") is not None:
                                keys.append((start + pos, int(_num(k.find("fifths"))),
                                             1 if k.findtext("mode") == "minor" else 0))
                elif e.tag in ("direction", "sound"):
                    snd = e if e.tag == "sound" else e.find("sound")
                    if snd is not None and snd.get("tempo"):
                        try:
                            bpm = float(snd.get("tempo"))
                        except ValueError:
                            bpm = 0
                        if bpm > 0:
                            tempos.append((start + pos, bpm))
                elif e.tag == "backup":
                    pos -= _num(e.find("duration")) / div
                    pos = max(pos, F(0))
                elif e.tag == "forward":
                    pos += _num(e.find("duration")) / div
                    end = max(end, pos)
                elif e.tag == "note":
                    grace = e.find("grace") is not None
                    chord = e.find("chord") is not None
                    dur = F(0) if grace else _num(e.find("duration")) / div
                    onset = last_onset if chord else pos
                    if not chord:
                        last_onset = onset
                        pos += dur
                        end = max(end, pos)
                    p = e.find("pitch")
                    if p is None or e.find("rest") is not None or e.find("cue") is not None:
                        continue
                    step = p.findtext("step", "C").strip()
                    midi = 12 * (int(_num(p.find("octave"), 4)) + 1) + STEPS.get(step, 0) \
                        + int(round(float(_num(p.find("alter"))))) + transpose
                    if not 0 <= midi <= 127:
                        continue
                    staff = int(_num(e.find("staff"), 1)) or 1
                    tie = {t.get("type") for t in e.findall("tie")}
                    t0 = start + onset
                    if grace:
                        notes.append((pi, staff, midi, t0, GRACE))
                        continue
                    k = (pi, staff, midi)
                    if "stop" in tie and k in open_ties:
                        i = open_ties.pop(k)
                        a = notes[i]
                        notes[i] = (a[0], a[1], a[2], a[3], max(a[4], t0 + dur - a[3]))
                        if "start" in tie:
                            open_ties[k] = i
                        continue
                    notes.append((pi, staff, midi, t0, dur))
                    if "start" in tie:
                        open_ties[k] = len(notes) - 1
            start += end
    return notes, tempos, meters, keys


def to_midi(musicxml, tempo=None):
    """MusicXML text (or an ElementTree root) -> MIDI file bytes. tempo:
    quarters a minute for the whole piece (overrides the score's)."""
    root = musicxml if isinstance(musicxml, ET.Element) else ET.fromstring(
        musicxml.encode("utf-8") if isinstance(musicxml, str) else musicxml)
    if root.tag != "score-partwise":
        raise ValueError(f"not a partwise MusicXML score ({root.tag})")
    notes, tempos, meters, keys = read_notes(root)
    tempos = sorted(set(tempos))
    if tempo:
        tempos = [(F(0), float(tempo))]
    elif not tempos or tempos[0][0] > 0:
        tempos = [(F(0), DEFAULT_TEMPO)] + tempos
    conductor = [(0, 0, _meta(0x03, b"primavista"))]
    for t, bpm in tempos:
        us = max(1, min(0xFFFFFF, int(round(60_000_000 / bpm))))
        conductor.append((_ticks(t), 1, _meta(0x51, us.to_bytes(3, "big"))))
    for t, n, d in meters:
        dd = max(0, d.bit_length() - 1)
        conductor.append((_ticks(t), 2, _meta(0x58, bytes([n & 0xFF, dd, 24, 8]))))
    for t, fifths, mode in keys:
        conductor.append((_ticks(t), 3, _meta(0x59, bytes([fifths & 0xFF, mode]))))
    tracks = {}
    for pi, staff, midi, t0, dur in notes:
        tracks.setdefault((pi, staff), []).append((midi, t0, dur))
    chunks = [_track(conductor)]
    for ch_i, (key, ns) in enumerate(sorted(tracks.items())):
        pi, staff = key
        ch = [c for c in range(16) if c != 9][ch_i % 15]     # (channel 10 is for drums)
        name = f"Part {pi + 1} staff {staff}" if len({k[0] for k in tracks}) > 1 else f"Staff {staff}"
        ev = [(0, 0, _meta(0x03, name.encode("ascii"))), (0, 1, bytes([0xC0 | ch, 0]))]
        for midi, t0, dur in ns:
            a, b = _ticks(t0), max(_ticks(t0) + 1, _ticks(t0 + dur))
            ev.append((a, 3, bytes([0x90 | ch, midi, VELOCITY])))
            ev.append((b, 2, bytes([0x80 | ch, midi, 0])))      # offs before ons at the same tick
        chunks.append(_track(ev))
    head = _chunk(b"MThd", struct.pack(">HHH", 1, len(chunks), PPQ))
    return head + b"".join(chunks)
