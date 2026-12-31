"""Everything printed besides notes, rests and bars reaches the MusicXML
(primavista/marks.py): articulations, fermatas, ornaments, arpeggios,
tremolos, breath marks, slurs, hairpins, pedal marks, octave-shift lines,
segno and coda; drawn by the toy engraver as a perfect detector sees them."""
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
import musicxml_events as events  # noqa: E402

from primavista import assemble, musicxml, toy  # noqa: E402

G, Fc = ("G", 2, 0), ("F", 4, 0)
STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _spec(measures, **over):
    s = {"staves": 2, "clefs": [G, Fc], "fifths": 0, "time": (4, 4), "measures": measures}
    s.update(over)
    return s


def _read(spec, state=None, dets=None):
    d = dets or toy.engrave(spec)
    res, st, a = assemble.assemble(d, state=state, opts={"strict_marks": True})
    n, ex, det = toy.compare(res, d.truth)
    assert ex == n, det           # marks never change the notes
    return res, st


def _xml(res, tmp_path, name="m.musicxml"):
    p = str(tmp_path / name)
    musicxml.write(res, p)
    return p, ET.parse(p).getroot()


def _midi(note):
    p = note.find("pitch")
    if p is None:
        return None
    return 12 * (int(p.findtext("octave")) + 1) + STEP[p.findtext("step")] + int(p.findtext("alter") or 0)


def _notes(root):
    """[(bar index, midi or None, <note>)] in document order."""
    out = []
    for i, m in enumerate(root.iter("measure")):
        for n in m.findall("note"):
            out.append((i, _midi(n), n))
    return out


def _marks_of(root, bar, midi):
    """Tags under <notations> of the note (bar, midi) (rests: midi None)."""
    for i, md, n in _notes(root):
        if i == bar and md == midi:
            return [e.tag for e in n.iter() if e is not n] if n.find("notations") is not None else []
    raise AssertionError(f"no note {midi} in bar {bar}")


def test_articulations_sit_on_their_notes(tmp_path):
    res, _ = _read(_spec([
        {"voices": [(1, "C5/4+staccato D5/4+accent E5/4+tenuto F5/4+marcato"), (2, "C3/2+artic G2/2")]}]))
    _, root = _xml(res, tmp_path)
    assert "staccato" in _marks_of(root, 0, 72)
    assert "accent" in _marks_of(root, 0, 74)
    assert "tenuto" in _marks_of(root, 0, 76)
    assert "strong-accent" in _marks_of(root, 0, 77)
    assert "other-articulation" in _marks_of(root, 0, 48)
    assert _marks_of(root, 0, 43) == []
    # one articulation each, nothing borrowed from a neighbour
    for md in (72, 74, 76, 77):
        assert len([t for t in _marks_of(root, 0, md) if t in ("staccato", "accent", "tenuto", "strong-accent")]) == 1


def test_articulation_of_a_chord_is_written_once(tmp_path):
    res, _ = _read(_spec([{"voices": [(1, "[C5,E5,G5]/2+accent C6/2"), (2, "C3/1")]}]))
    _, root = _xml(res, tmp_path)
    accents = [n for _, _, n in _notes(root) if n.find("notations/articulations/accent") is not None]
    assert len(accents) == 1 and accents[0].find("chord") is None


def test_fermatas_ornaments_arpeggio_breath(tmp_path):
    res, _ = _read(_spec([
        {"voices": [(1, "G5/4+trill A5/8+orn B5/8 [C5,E5,G5]/4+arp C6/4+breath"), (2, "C3/2 r/2+fermata")]},
        {"voices": [(1, "C6/1+fermata"), (2, "C3/1")]}]))
    _, root = _xml(res, tmp_path)
    assert "trill-mark" in _marks_of(root, 0, 79)
    assert "other-ornament" in _marks_of(root, 0, 81)
    arp = [n for i, md, n in _notes(root) if i == 0 and md in (72, 76, 79) and n.find("notations/arpeggiate") is not None]
    assert len(arp) == 3                      # every note of the chord
    assert "breath-mark" in _marks_of(root, 0, 84)
    assert "fermata" in _marks_of(root, 0, None)      # on the rest
    f = [n for i, md, n in _notes(root) if i == 1 and md == 84][0].find("notations/fermata")
    assert f is not None and f.get("type") == "upright"


def test_tremolo_strokes_are_counted(tmp_path):
    res, _ = _read(_spec([{"voices": [(1, "C5/2+trem E5/2"), (2, "C3/2+trem C3/2")]}]))
    _, root = _xml(res, tmp_path)
    tr = [n.find("notations/ornaments/tremolo") for _, _, n in _notes(root)]
    tr = [t for t in tr if t is not None]
    assert len(tr) == 2
    assert all(t.get("type") == "single" and t.text == "3" for t in tr)


def test_slurs_within_and_across_bars(tmp_path):
    res, _ = _read(_spec([
        {"voices": [(1, "C5/4 D5/4 sl( E5/4 F5/4"), (2, "sl( C3/2 E3/2 sl)")]},
        {"voices": [(1, "G5/4 sl) A5/4 sl( B5/2"), (2, "C3/1")]},
        {"voices": [(1, "[C5,E5]/2 D5/2 sl)"), (2, "C3/1")]}]))
    _, root = _xml(res, tmp_path)
    assert sorted(_slur_pairs(root)) == [((0, 48), (0, 52)), ((0, 76), (1, 79)), ((1, 83), (2, 74))]


def _slur_pairs(root):
    """[((bar, midi) start, (bar, midi) stop)] pairing slurs by number in
    document order."""
    open_, out = {}, []
    for i, md, n in _notes(root):
        for s in sorted(n.iter("slur"), key=lambda s: s.get("type") != "stop"):
            k = s.get("number")
            if s.get("type") == "start":
                assert k not in open_, "a slur number reused while open"
                open_[k] = (i, md)
            else:
                out.append((open_.pop(k), (i, md)))
    assert not open_
    return out


def test_marks_on_chords_leave_the_chord_intact(tmp_path):
    spec = _spec([{"voices": [(1, "sl( [C5,E5,G5]/4+accent+fermata [D5,F5]/4 sl) [E5,G5]/8 [F5,A5]/8 G5/4"),
                              (2, "[C3,G3]/2+arp [B2,G3]/2")]}])
    res, _ = _read(spec)
    path, root = _xml(res, tmp_path)
    assert sorted(_slur_pairs(root)) == [((0, 72), (0, 74))]
    # every note of each chord keeps its own type and duration: the file
    # reads back to exactly the notes engraved
    assert {n.findtext("type") for _, _, n in _notes(root)} <= {"quarter", "eighth", "half"}
    data = events.read_chunk([path], 2)
    got = [(e[0], e[2]) for e in data["measures"][0]["staves"][0]["events"]]
    assert got == [(0.0, [72, 76, 79]), (1.0, [74, 77]), (2.0, [76, 79]), (2.5, [77, 81]), (3.0, [79])]


def test_a_tie_is_no_slur(tmp_path):
    res, _ = _read(_spec([{"voices": [(1, "C5/2~ C5/4 E5/4~"), (2, "C3/1")]},
                          {"voices": [(1, "E5/2 G5/2"), (2, "C3/1")]}]))
    _, root = _xml(res, tmp_path)
    assert not list(root.iter("slur"))


def _arc(mask, x0, y0, x1, y1, bend):
    import math
    import cv2
    pts = np.array([[x0 + (x1 - x0) * u, y0 + (y1 - y0) * u + bend * math.sin(math.pi * u)]
                    for u in np.linspace(0, 1, 30)], np.int32)
    m = (mask > 0.5).astype(np.uint8)
    cv2.polylines(m, [pts], False, 1, 3)
    mask[:] = m


def test_a_slur_into_the_next_system_is_closed_there(tmp_path):
    a = _spec([{"voices": [(1, "C5/4 D5/4 E5/4 F5/4"), (2, "C3/1")]}])
    b = _spec([{"voices": [(1, "G5/4 A5/4 B5/2"), (2, "C3/1")]}], print_time=False)
    il = toy.IL
    da = toy.engrave(a)
    e5 = sorted((g for g in da.glyphs if g.cls == "notehead_black" and g.cy < toy.TOP0 + 4 * il),
                key=lambda g: g.cx)[2]
    W = da.masks["slur"].shape[1]
    _arc(da.masks["slur"], e5.cx + 0.2 * il, e5.cy - 1.2 * il, W - 65, e5.cy - 2.5 * il, -1.5 * il)
    res_a, st = _read(a, dets=da)
    starts = [(m_i, [n.midi for n in e.notes], s) for m_i, m in enumerate(res_a.measures) for e in m.events
              for s in e.slurs]
    assert [x[1] for x in starts] == [[76]] and starts[0][2][0] == "start"
    assert st["slurs"] == [[1, starts[0][2][1]]]
    db = toy.engrave(b)
    g5 = min((g for g in db.glyphs if g.cls == "notehead_black" and g.cy < toy.TOP0 + 4 * il), key=lambda g: g.cx)
    _arc(db.masks["slur"], 45, g5.cy - 2.5 * il, g5.cx - 0.2 * il, g5.cy - 1.2 * il, -1.0 * il)
    res_b, st2 = _read(b, state=st, dets=db)
    stops = [s for m in res_b.measures for e in m.events for s in e.slurs]
    assert stops == [("stop", st["slurs"][0][1], "above")]
    assert not st2.get("slurs")


def test_hairpins_and_pedal(tmp_path):
    res, _ = _read(_spec([
        {"voices": [(1, "C5/4 D5/4 E5/4 F5/4"), (2, "ped cresc( C3/4 D3/4 E3/4 cresc) F3/4")]},
        {"voices": [(1, "G5/1"), (2, "dim( C3/4 D3/4 dim) pedup E3/2")]}]))
    _, root = _xml(res, tmp_path)
    wedges = [(i, w.get("type"), w.get("number")) for i, m in enumerate(root.iter("measure"))
              for w in m.iter("wedge")]
    assert [w[1] for w in wedges] == ["crescendo", "stop", "diminuendo", "stop"]
    assert wedges[0][0] == wedges[1][0] == 0 and wedges[2][0] == wedges[3][0] == 1
    peds = [(i, p.get("type")) for i, m in enumerate(root.iter("measure")) for p in m.iter("pedal")]
    assert peds == [(0, "start"), (1, "stop")]
    # under the bass staff
    for d in root.iter("direction"):
        if d.find("direction-type/pedal") is not None:
            assert d.findtext("staff") == "2" and d.get("placement") == "below"


def test_segno_and_coda(tmp_path):
    res, _ = _read(_spec([{"segno": True, "voices": [(1, "C5/1"), (2, "C3/1")]},
                          {"coda": True, "voices": [(1, "D5/1"), (2, "C3/1")]}]))
    _, root = _xml(res, tmp_path)
    ms = list(root.iter("measure"))
    assert ms[0].find("direction/direction-type/segno") is not None
    assert ms[1].find("direction/direction-type/coda") is not None


def test_ottava_is_an_octave_shift_and_still_sounds_right(tmp_path):
    res, _ = _read(_spec([
        {"voices": [(1, "8va( C7/4 D7/4 E7/4 F7/4 8va)"), (2, "8vb( C1/2 G1/2 8vb)")]},
        {"voices": [(1, "C6/1"), (2, "C2/1")]}]))
    path, root = _xml(res, tmp_path)
    sh = [(d.get("type"), d.get("size"), d.get("number")) for d in root.iter("octave-shift")]
    assert sh == [("down", "8", "1"), ("stop", "8", "1"), ("up", "8", "2"), ("stop", "8", "2")]
    # MusicXML pitches are sounding pitches: reading the file back gives them
    data = events.read_chunk([path], 2)
    top = [e[2][0] for e in data["measures"][0]["staves"][0]["events"]]
    low = [e[2][0] for e in data["measures"][0]["staves"][1]["events"]]
    assert top == [96, 98, 100, 101] and low == [24, 31]
    # the shift starts right before its first note and stops right after its last
    m0 = list(root.iter("measure"))[0]
    kids = [k for k in m0 if k.tag in ("note", "direction", "backup", "forward")]
    i = next(k for k, e in enumerate(kids) if e.find("direction-type/octave-shift") is not None)
    assert kids[i + 1].tag == "note" and _midi(kids[i + 1]) == 96


def test_repeat_dots_whose_barline_was_missed_still_repeat(tmp_path):
    spec = _spec([{"voices": [(1, "C5/1"), (2, "C3/1")]},
                  {"rep_end": True, "voices": [(1, "D5/1"), (2, "G2/1")]},
                  {"voices": [(1, "E5/1"), (2, "C3/1")]}])
    d = toy.engrave(spec)
    res0, _ = _read(spec, dets=toy.engrave(spec))
    assert res0.measures[1].rep_end
    # the repeat's thick barline and its thin one both missed by the masks:
    # the bar boundary comes from the next barline only, the dots are alone
    # (here: keep the thin line, drop the thick one, and move the dots off it)
    thick = d.masks["barline_thick"]
    thick[:] = 0
    for g in d.glyphs:
        if g.cls == "repeat_dots":
            g.cx -= 1.2 * toy.IL
    res, _ = _read(spec, dets=d)
    assert res.measures[1].rep_end


def test_no_marks_no_notations(tmp_path):
    res, _ = _read(_spec([{"voices": [(1, "C5/4 D5/4 E5/4 F5/4"), (2, "C3/1")]}]))
    _, root = _xml(res, tmp_path)
    assert not list(root.iter("notations")) and not list(root.iter("direction"))


def test_x_noteheads_keep_their_shape(tmp_path):
    spec = _spec([{"voices": [(1, "C5/4 D5/4 E5/4 F5/4"), (2, "C3/1")]}])
    d = toy.engrave(spec)
    heads = sorted((g for g in d.glyphs if g.cls == "notehead_black"), key=lambda g: g.cx)
    heads[1].cls = "notehead_x"
    res, _, _ = assemble.assemble(d)
    _, root = _xml(res, tmp_path)
    xs = [(md, n.findtext("notehead")) for _, md, n in _notes(root) if n.find("notehead") is not None]
    assert xs == [(74, "x")]


def test_joined_slurs_are_paired(tmp_path):
    from primavista import join
    # a slur opened at the end of one system and never closed (its next
    # system was not read): the joined score drops it, keeps the closed one
    a = _spec([{"voices": [(1, "sl( C5/4 D5/4 sl) E5/4 F5/4"), (2, "C3/1")]}])
    res_a, _ = _read(a)
    res_a.measures[0].events.sort(key=lambda e: e.x)
    last = [e for e in res_a.measures[0].events if e.staff == 1][-1]
    last.slurs.append(("start", 2, "above"))
    b = _spec([{"voices": [(1, "G5/4 A5/4 B5/2"), (2, "C3/1")]}], print_time=False)
    res_b, _ = _read(b)
    pa, _ = _xml(res_a, tmp_path, "a.musicxml")
    pb, _ = _xml(res_b, tmp_path, "b.musicxml")
    out = tmp_path / "all.musicxml"
    join.join([pa, pb], str(out))
    root = ET.parse(out).getroot()
    assert sorted(_slur_pairs(root)) == [((0, 72), (0, 74))]


def _pedals_in_file_order(root):
    return [(p.get("type"), d.findtext("staff")) for m in root.iter("measure") for d in m.findall("direction")
            for p in d.iter("pedal")]


def _rebuilt_pedals(root):
    """The pedals a reader rebuilds from the file's order (music21: a
    release with no pedal down is lost, a pedal never released too)."""
    down, whole = 0, 0
    for t, _ in _pedals_in_file_order(root):
        if t == "start":
            down += 1
        elif t == "stop" and down:
            down -= 1
            whole += 1
    return whole


def test_a_release_after_its_staffs_last_note_comes_after_its_ped(tmp_path):
    # the star stands after the bass's last note, before a treble note:
    # written among the treble's notes it would come before the "Ped." in
    # the file (the treble is written first) and the pedal would be lost
    res, _ = _read(_spec([{"voices": [(1, "C5/4 D5/4 E5/4 pedup F5/4"), (2, "ped C3/2 D3/2")]}]))
    _, root = _xml(res, tmp_path)
    assert _pedals_in_file_order(root) == [("start", "2"), ("stop", "2")]
    assert _rebuilt_pedals(root) == 1


def test_joined_pedals_are_whole(tmp_path):
    from primavista import join
    # system a: two "Ped." with no star between (the star not read); system
    # b: the star ending a's pedal, then a "Ped." running to the end
    a = _spec([{"voices": [(1, "C5/4 D5/4 E5/4 F5/4"), (2, "ped C3/2 ped D3/2")]}])
    b = _spec([{"voices": [(1, "G5/4 A5/4 B5/2"), (2, "pedup C3/2 ped D3/2")]}], print_time=False)
    pa, _ = _xml(_read(a)[0], tmp_path, "a.musicxml")
    pb, _ = _xml(_read(b)[0], tmp_path, "b.musicxml")
    out = tmp_path / "all.musicxml"
    join.join([pa, pb], str(out))
    root = ET.parse(out).getroot()
    assert [t for t, _ in _pedals_in_file_order(root)] == ["start", "stop", "start", "stop", "start", "stop"]
    assert _rebuilt_pedals(root) == 3
    assert all(st == "2" for _, st in _pedals_in_file_order(root))
    # the release added for the second "Ped." of a stands right before it
    m0 = list(root.iter("measure"))[0]
    kinds = [p.get("type") for d in m0.findall("direction") for p in d.iter("pedal")]
    assert kinds == ["start", "stop", "start"]
    # b alone: its star releases no pedal and is dropped
    out_b = tmp_path / "b_alone.musicxml"
    join.join([pb], str(out_b))
    root_b = ET.parse(out_b).getroot()
    assert [t for t, _ in _pedals_in_file_order(root_b)] == ["start", "stop"]
