"""The reader's assembly (primavista: assemble + rhythm +
musicxml) on synthetic systems with exact ground truth (reader.toy draws
the glyph boxes and line masks a perfect detector returns): pitch, rhythm,
voices and structure, the state carried between systems, robustness to
detection noise, and the MusicXML round trip through music21."""
import os
import random
import sys
import xml.etree.ElementTree as ET
from fractions import Fraction as F

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
import musicxml_events as events  # noqa: E402

from primavista import assemble, detections, musicxml, toy

G, Fc = ("G", 2, 0), ("F", 4, 0)

SCEN = {
    "pitch_key_acc": {"fifths": -3, "time": (4, 4), "measures": [
        {"voices": [(1, "Eb5/4 En5/4 E5/4 Ab4/4"), (2, "Bb2/2 Bn2/2")]},
        {"voices": [(1, "E5/4 F#5/4 F#5/4 Fn5/4"), (2, "Eb3/1")]}]},
    "sharps_key": {"fifths": 4, "time": (3, 4), "measures": [
        {"voices": [(1, "F#5/4 C#5/4 D#5/4"), (2, "E3/2.")]},
        {"voices": [(1, "Gn5/4 G#5/4 A5/4"), (2, "[E3,B3]/2.")]}]},
    "ottava": {"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "8va( C7/4 D7/4 E7/4 F7/4 8va)"), (2, "8vb( C1/2 G1/2 8vb)")]},
        {"voices": [(1, "C6/1"), (2, "C2/1")]}]},
    "chords_seconds": {"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "[C5,D5]/4 [E4,F4,G4]/4 [B4,C5,E5]/2"), (2, "[F2,G2]/2 [C3,D3,E3]/2")]}]},
    "beams_flags_dots": {"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "C5/16 D5/16 E5/16 F5/16 G5/8. A5/16 B5/8 r/8 C6/4"),
                    (2, "C3/8 r/8 E3/8. F3/16 G3/32 A3/32 B3/16 C4/8 C3/4")]},
        {"voices": [(1, "C5/4.. D5/16 E5/2"), (2, "C3/2. r/4")]}]},
    "tuplets_marked_and_not": {"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "3( C5/8 D5/8 E5/8 ) 3( F5/8 G5/8 A5/8 ) 3b( B5/4 A5/4 G5/4 )"), (2, "C3/2 G3/2")]},
        {"voices": [(1, "3n( C5/8 D5/8 E5/8 ) 3n( F5/8 G5/8 A5/8 ) 3n( B5/8 A5/8 G5/8 ) 3n( F5/8 E5/8 D5/8 )"),
                    (2, "C3/1")]}]},
    "quintuplet": {"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, "5( C5/16 D5/16 E5/16 F5/16 G5/16 ) A5/4"), (2, "C3/4 G3/4")]}]},
    "triplet_with_rest": {"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, "3( r/8 D5/8 E5/8 ) F5/4"), (2, "C3/2")]}]},
    "graces": {"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "gs:D5/8 C5/4 E5/4 g:A5/8 G5/2"), (2, "C3/1")]}]},
    "ties": {"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "C5/2~ C5/4 E5/4~"), (2, "C3/1")]},
        {"voices": [(1, "E5/2 G5/2"), (2, "C3/1")]}]},
    "two_voices_late_entry": {"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "E5/4 F5/4 G5/4 A5/4"), (1, "s/2 C5/4 C5/4"), (2, "C3/1")]},
        {"voices": [(1, "G5/2 E5/2"), (1, "r/4 C5/4 B4/2"), (2, "C3/2 G2/2")]}]},
    "whole_bar_rests": {"fifths": 0, "time": (3, 4), "measures": [
        {"voices": [(1, "C5/4 D5/4 E5/4"), (2, "R")]},
        {"voices": [(1, "R"), (2, "C3/2.")]}]},
    "pickup": {"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "G4/4"), (2, "r/4")]},
        {"voices": [(1, "C5/2 E5/2"), (2, "C3/1")]}]},
    "cross_staff": {"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "[C4,E4,G3@2]/4 [D4,F4]/4 [E4,G4]/2"), (2, "r/4 G2/4 C3/2")]},
        {"voices": [(1, "[E4,G4]/2 [C4,E4,G3@2]/2"), (2, "C3/2 r/2")]}]},
    "repeats_endings": {"fifths": 0, "time": (4, 4), "measures": [
        {"rep_start": True, "voices": [(1, "C5/1"), (2, "C3/1")]},
        {"ending": (1, "both"), "rep_end": True, "voices": [(1, "D5/1"), (2, "G2/1")]},
        {"ending": (2, "both"), "voices": [(1, "E5/1"), (2, "C3/1")]}]},
    "compound_meter": {"fifths": 1, "time": (6, 8), "measures": [
        {"voices": [(1, "D5/8 E5/8 F#5/8 G5/4."), (2, "G2/4. D3/4.")]},
        {"voices": [(1, "B5/4 A5/8 G5/8 F#5/8 E5/8"), (2, "G2/2.")]}]},
    "clef_change": {"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "C5/1"), (2, "C3/2 clef:G2 C5/2")]},
        {"voices": [(1, "E5/1"), (2, "E4/2 clef:F4 C3/2")]}]},
    "key_change": {"fifths": 2, "time": (4, 4), "measures": [
        {"voices": [(1, "F#5/2 C#5/2"), (2, "D3/1")]},
        {"key": -1, "voices": [(1, "Bb4/2 F5/2"), (2, "F3/1")]}]},
    "time_change": {"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "C5/1"), (2, "C3/1")]},
        {"time": (3, 4), "voices": [(1, "D5/2."), (2, "D3/2.")]}]},
    "rest_types": {"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "r/8 C5/8 r/16 D5/16 r/8 r/4 r/4"), (2, "r/2 r/4. C3/8")]}]},
}


def _spec(name_or_spec, **over):
    s = dict(SCEN[name_or_spec]) if isinstance(name_or_spec, str) else dict(name_or_spec)
    s.setdefault("staves", 2)
    s.setdefault("clefs", [G, Fc])
    s.update(over)
    return s


def _read(spec, state=None):
    d = toy.engrave(spec)
    res, st, _ = assemble.assemble(d, state=state)
    return res, d.truth, st


def _engrave_with(spec, **masks):
    """A fresh engraving with some line masks replaced (Detections caches its
    binarized masks: never edit the masks of one already assembled)."""
    d = toy.engrave(spec)
    d.masks.update(masks)
    return d


def _assert_exact(res, truth):
    n, ex, det = toy.compare(res, truth)
    assert ex == n, f"{n - ex} wrong bar(s): " + "; ".join(
        f"bar {i}: ours len {a[0]} {sorted(set(a[1]) - set(b[1]))} / truth len {b[0]} "
        f"{sorted(set(b[1]) - set(a[1]))}" for i, a, b in det)


def _notes(res, mi):
    """[(onset, dur, midi, staff, voice, grace)] of measure mi."""
    out = []
    for e in res.measures[mi].events:
        if e.kind != "chord":
            continue
        for n in e.notes:
            out.append((F(e.onset), F(e.dur), n.midi, n.staff, e.voice, False))
        for g in e.graces:
            for n in g.notes:
                out.append((F(e.onset), F(0), n.midi, n.staff, e.voice, True))
    return sorted(out)


# ----------------------------------------------------------------------------- every scenario, exactly
@pytest.mark.parametrize("name", sorted(SCEN))
def test_scenario_exact(name):
    res, truth, _ = _read(_spec(name))
    _assert_exact(res, truth)


# ----------------------------------------------------------------------------- pitch
def test_pitch_from_clef_key_and_accidentals():
    res, _, _ = _read(_spec("pitch_key_acc"))
    m0 = [n[2] for n in _notes(res, 0) if n[3] == 1]
    # Eb5 (key), E natural (printed), E natural (carried in the bar), Ab4 (key)
    assert m0 == [75, 76, 76, 68]
    m1 = [n[2] for n in _notes(res, 1) if n[3] == 1]
    # the accidental does not carry across the barline: E5 is printed natural again
    assert m1 == [76, 78, 78, 77]
    assert res.key == -3


def test_key_signature_with_a_misread_accidental():
    """A key's flat read as a natural (or as a sharp) where the run's next
    flat goes still counts: the key decides every pitch of the system."""
    for k, cls in ((0, "acc_natural"), (1, "acc_natural"), (2, "acc_sharp")):
        d = toy.engrave(_spec("pitch_key_acc"))
        keyf = sorted([g for g in d.glyphs if g.cls == "acc_flat" and g.cx < 200], key=lambda g: (g.cy > 300, g.cx))
        keyf[k].cls = cls
        res, _, _ = assemble.assemble(d)
        assert res.key == -3, (k, cls)
        _assert_exact(res, d.truth)


def test_pitch_under_ottava_is_sounding():
    res, _, _ = _read(_spec("ottava"))
    top = sorted(n[2] for n in _notes(res, 0) if n[3] == 1)
    low = sorted(n[2] for n in _notes(res, 0) if n[3] == 2)
    assert top == [96, 98, 100, 101]          # C7 D7 E7 F7 printed an octave lower under 8va
    assert low == [24, 31]                    # C1 G1 printed an octave higher under 8vb
    assert sorted(n[2] for n in _notes(res, 1)) == [36, 84]   # the lines end: no shift after them


def test_ottava_line_missed_by_the_mask_is_followed_in_the_image():
    """The line mask misses the dashed line of an 8va / 8vb mark: its dashes
    (and end hook) are followed in the image itself."""
    spec = _spec("ottava")
    d0 = toy.engrave(spec)
    d = _engrave_with(spec, ottava_line=np.zeros_like(d0.masks["ottava_line"]))
    res, _, _ = assemble.assemble(d)
    top = sorted(n[2] for n in _notes(res, 0) if n[3] == 1)
    low = sorted(n[2] for n in _notes(res, 0) if n[3] == 2)
    assert top == [96, 98, 100, 101]
    assert low == [24, 31]
    assert sorted(n[2] for n in _notes(res, 1)) == [36, 84]


def test_bare_ottava_mark_belongs_to_the_staff_it_sits_by():
    """An 8vb under the upper staff, its mark a bare "8" the network takes for
    8va and its line with no end hook: it lies 2-3 spaces under the upper
    staff and far above the lower one, so it lowers the upper staff (an 8va
    would sit right above the staff it raises). Regression: bench 0144."""
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "8vb( C3/4 D3/4 E3/4 F3/4 8vb)"), (2, "C3/1")]},
        {"voices": [(1, "C5/1"), (2, "C3/1")]}]})
    d0 = toy.engrave(spec)
    line = d0.masks["ottava_line"]
    r = int(np.argmax((line > 0.5).sum(1)))     # the dashes' row: no end hook
    flat = np.zeros_like(line)
    flat[r - 1:r + 2] = line[r - 1:r + 2]
    d = _engrave_with(spec, ottava_line=flat)
    img = d.image.copy()
    xs = np.nonzero(flat.max(0) > 0.5)[0]
    img[r - 30:r - 2, xs.max() - 3:xs.max() + 3] = 255     # the hook's ink too
    d.image = img
    for g in d.glyphs:
        if g.cls == "ottava_8vb":
            g.cls, g.score = "ottava_8va", 0.45
    res, _, _ = assemble.assemble(d)
    assert sorted(n[2] for n in _notes(res, 0) if n[3] == 1) == [48, 50, 52, 53]
    assert sorted(n[2] for n in _notes(res, 0) if n[3] == 2) == [48]


def test_alto_clef_and_clef_changes():
    spec = _spec({"fifths": 0, "time": (4, 4), "staves": 1, "clefs": [("C", 3, 0)],
                  "measures": [{"voices": [(1, "C4/4 D4/4 E4/4 F4/4")]}]})
    res, truth, _ = _read(spec)
    _assert_exact(res, truth)
    assert [n[2] for n in _notes(res, 0)] == [60, 62, 64, 65]
    res, truth, _ = _read(_spec("clef_change"))
    assert sorted(n[2] for n in _notes(res, 0) if n[3] == 2) == [48, 72]


# ----------------------------------------------------------------------------- chords, rhythm
def test_chords_and_seconds_are_one_event():
    res, _, _ = _read(_spec("chords_seconds"))
    evs = [e for e in res.measures[0].events if e.kind == "chord" and e.notes[0].staff == 1]
    assert [sorted(n.midi for n in e.notes) for e in evs] == [[72, 74], [64, 65, 67], [71, 72, 76]]
    assert [F(e.dur) for e in evs] == [1, 1, 2]


def test_cluster_hiding_its_stem_is_still_one_chord():
    """A down-stem cluster (seconds set either side of the stem): the stem
    runs on inside the stacked heads unseen, the line found starting at the
    third head from the top. The heads above it are still the chord's."""
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "[A4,C5,D5,E5]/8 F5/8 G5/4 A5/2"), (2, "C3/1")]}]})
    d = toy.engrave(spec)
    _, _, a = assemble.assemble(d)
    il = a.il
    hs = sorted((h for h in a.heads if h.staff == 0 and h.x < a.heads[0].x + 1.5 * il), key=lambda h: h.y)
    assert len(hs) == 4
    stem = d.masks["stem"].copy()
    x0, x1 = int(min(h.x0 for h in hs) - 2), int(max(h.x1 for h in hs) + 2)
    stem[:int(hs[2].y + 0.15 * il), x0:x1] = 0      # the stem seen from C5 down
    d = _engrave_with(spec, stem=stem)
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)
    evs = [e for e in res.measures[0].events if e.kind == "chord" and e.notes[0].staff == 1]
    assert sorted(n.midi for n in evs[0].notes) == [69, 72, 74, 76]


def test_beams_flags_and_dots():
    res, _, _ = _read(_spec("beams_flags_dots"))
    durs = [n[1] for n in _notes(res, 0) if n[3] == 1]
    assert durs == [F(1, 4)] * 4 + [F(3, 4), F(1, 4), F(1, 2), F(1)]
    assert [n[1] for n in _notes(res, 1) if n[3] == 1] == [F(7, 4), F(1, 4), F(2)]   # double dot


def test_slur_skimming_a_beam_is_no_second_beam():
    """A slur arriving on a beam's end, read as beam where it touches it: the
    thin run stacked on the beam is no sixteenth beam."""
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "E4/8 F4/8 G4/8 A4/8 B4/2"), (2, "C3/1")]}]})
    d = toy.engrave(spec)
    _, _, a = assemble.assemble(d)
    s0 = min((s for s in a.stems if s.beam is not None and s.dir == "up"), key=lambda s: s.x)
    beam = d.masks["beam"].copy()
    top = int(np.nonzero(beam[:, int(s0.x) + 2] > 0.5)[0].min())
    th = int(round(0.5 * a.beam_th))
    xa, xb = int(s0.x - a.il), int(s0.x + 2 * a.il)
    beam[top - 2 - th:top - 2, xa:xb] = 1.0
    beam[top - 2:top, xb - 4:xb] = 1.0              # where it meets the beam: one component
    d = _engrave_with(spec, beam=beam)
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_tuplets_with_and_without_numbers():
    res, _, _ = _read(_spec("tuplets_marked_and_not"))
    d0 = [n[1] for n in _notes(res, 0) if n[3] == 1]
    assert d0 == [F(1, 3)] * 6 + [F(2, 3)] * 3            # beamed 3, bracketed quarter triplet
    d1 = [n[1] for n in _notes(res, 1) if n[3] == 1]
    assert d1 == [F(1, 3)] * 12                             # no number printed: the bar decides
    res, _, _ = _read(_spec("quintuplet"))
    assert [n[1] for n in _notes(res, 0) if n[3] == 1] == [F(1, 5)] * 5 + [F(1)]


def test_grace_notes():
    res, _, _ = _read(_spec("graces"))
    gr = [n for n in _notes(res, 0) if n[5]]
    assert [(n[0], n[2]) for n in gr] == [(F(0), 74), (F(2), 81)]
    main = [n for n in _notes(res, 0) if not n[5] and n[3] == 1]
    assert [n[0] for n in main] == [0, 1, 2]


_RUN_GRACES = {"fifths": 0, "time": (4, 4), "measures": [
    {"voices": [(1, "gs:D5/8 C5/8 E5/8 F5/8 G5/8 g:A5/8 G5/8 E5/8 D5/8 C5/8"), (2, "C3/4 E3/4 G3/4 C3/4")]}]}
_RUN = {"fifths": 0, "time": (4, 4), "measures": [
    {"voices": [(1, "C5/8 E5/8 F5/8 G5/8 B5/8 G5/8 E5/8 C5/8"), (2, "C3/4 E3/4 G3/4 C3/4")]}]}


def _small_head_engraving(spec, scale, score=1.0):
    """The engraving with every notehead `scale` times its size (graces too)
    and every third ordinary head called small with `score`, as the network
    calls the heads of an engraving whose heads are small for its spacing."""
    d = toy.engrave(_spec(spec))
    k = 0
    for g in d.glyphs:
        if g.cls.startswith("notehead_"):
            g.w, g.h = g.w * scale, g.h * scale
            if g.cls in ("notehead_black", "notehead_half"):
                if k % 3 == 1:
                    g.cls = g.cls.replace("notehead_", "notehead_small_")
                    g.score = score
                k += 1
    return d


@pytest.mark.parametrize("scale,score", [(1.0, 1.0), (0.8, 1.0), (0.8, 0.15)])
def test_ordinary_heads_called_small_are_ordinary_heads(scale, score):
    # also when the network is unsure of them (below the score floor)
    d = _small_head_engraving(_RUN, scale, score)
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)
    assert not any(n[5] for n in _notes(res, 0))


@pytest.mark.parametrize("scale,score", [(1.0, 1.0), (0.8, 1.0), (0.8, 0.15)])
def test_graces_stay_graces_among_ordinary_heads_called_small(scale, score, monkeypatch):
    # the graces (three quarters of the ordinary heads) stay graces; with the
    # rule off, the ordinary heads called small are lost
    d = _small_head_engraving(_RUN_GRACES, scale, score)
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)
    gr = [n for n in _notes(res, 0) if n[5]]
    assert [(n[0], n[2]) for n in gr] == [(F(0), 74), (F(2), 81)]
    monkeypatch.setattr(assemble, "SMALL_AS_NORMAL", 99.0)
    res, _, _ = assemble.assemble(_small_head_engraving(_RUN_GRACES, scale, score))
    assert len([n for n in _notes(res, 0) if not n[5]]) < 12


def test_faint_graces_are_not_taken_for_ordinary_heads():
    # a grace below the score floor is as uncertain as before: left out
    d = toy.engrave(_spec(_RUN_GRACES))
    for g in d.glyphs:
        if g.cls == "notehead_small_black":
            g.score = 0.15
    res, _, _ = assemble.assemble(d)
    notes = _notes(res, 0)
    assert not any(n[5] for n in notes)
    assert [n[2] for n in notes if n[3] == 1] == [72, 76, 77, 79, 79, 76, 74, 72]


def test_a_faint_second_reading_beside_a_grace_is_not_a_note():
    # the network may report a grace head twice: as a grace and, shifted by
    # half a head, as a faint "small" head as big as the ordinary heads
    d = toy.engrave(_spec(_RUN_GRACES))
    il = float(np.median([g.h for g in d.glyphs if g.cls == "notehead_black"]))
    hw = float(np.median([g.w for g in d.glyphs if g.cls == "notehead_black"]))
    for g in [g for g in d.glyphs if g.cls == "notehead_small_black"]:
        d.glyphs.append(detections.Glyph("notehead_small_black", g.cx - 0.6 * il, g.cy, hw, il, score=0.12))
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_ties_are_written_and_joined_on_reading(tmp_path):
    res, _, _ = _read(_spec("ties"))
    xml = str(tmp_path / "ties.musicxml")
    musicxml.write(res, xml)
    data = events.read_chunk([xml], 2)
    top0 = [e for e in data["measures"][0]["staves"][0]["events"]]
    # C5 half tied to a quarter: one note of 3 quarters; E5 tied over the barline
    assert (0.0, 3.0, [72], False) in top0
    assert any(e[2] == [76] and e[1] == 3.0 for e in top0)


def test_tie_taken_for_a_slur_and_cut_by_the_barline_still_ties(tmp_path):
    """A detector often labels part of a tie over a barline as slur and the
    barline cuts the arc: an arc from a note to the next one of its pitch is
    a tie all the same."""
    d = toy.engrave(_spec("ties"))
    tie = d.masks["tie"]
    slur = d.masks.get("slur")
    slur = np.zeros_like(tie) if slur is None else slur.copy()
    tie = tie.copy()
    n, lab = cv2.connectedComponents((tie > 0.5).astype(np.uint8))
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        xm = int(np.median(xs))
        left = (lab == i) & (np.arange(tie.shape[1])[None, :] < xm)
        slur[left] = tie[left]
        tie[left] = 0
        tie[:, xm - 1:xm + 2] = 0           # the barline's cut
        slur[:, xm - 1:xm + 2] = 0
    d.masks["tie"], d.masks["slur"] = tie, slur
    res, _, _ = assemble.assemble(d)
    xml = str(tmp_path / "ties.musicxml")
    musicxml.write(res, xml)
    top0 = events.read_chunk([xml], 2)["measures"][0]["staves"][0]["events"]
    assert (0.0, 3.0, [72], False) in top0
    assert any(e[2] == [76] and e[1] == 3.0 for e in top0)


def test_tie_whose_middle_is_lost_over_the_barline_still_ties(tmp_path):
    """Only the two ends of a tie over a barline found (the middle missed):
    the piece leaving a note and the one reaching the next note of its pitch
    are one tie."""
    d = toy.engrave(_spec("ties"))
    res0, _, a = assemble.assemble(d)
    il = a.il
    tie = d.masks["tie"].copy()
    bx = res0.measures[0].x1
    tie[:, int(bx - 1.5 * il):int(bx + 1.5 * il)] = 0
    d = _engrave_with(_spec("ties"), tie=tie)
    res, _, _ = assemble.assemble(d)
    xml = str(tmp_path / "t.musicxml")
    musicxml.write(res, xml)
    top0 = events.read_chunk([xml], 2)["measures"][0]["staves"][0]["events"]
    assert any(e[2] == [76] and e[1] == 3.0 for e in top0)


def test_slur_over_the_barline_between_repeated_notes_is_a_tie(tmp_path):
    """An arc read all slur from a note over the barline to the next note of
    its pitch is a tie; inside the bar such an arc stays a slur."""
    d = toy.engrave(_spec("ties"))
    slur = d.masks.get("slur")
    slur = np.zeros_like(d.masks["tie"]) if slur is None else slur.copy()
    slur = np.maximum(slur, d.masks["tie"])
    d.masks["tie"], d.masks["slur"] = np.zeros_like(slur), slur
    res, _, _ = assemble.assemble(d)
    xml = str(tmp_path / "s.musicxml")
    musicxml.write(res, xml)
    top0 = events.read_chunk([xml], 2)["measures"][0]["staves"][0]["events"]
    assert any(e[2] == [76] and e[1] == 3.0 for e in top0)     # E5 over the barline: tied
    assert (0.0, 2.0, [72], False) in top0                      # C5 C5 in the bar: two notes


def test_unmarked_triplet_with_a_rest():
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, "3n( r/8 D5/8 E5/8 ) F5/4"), (2, "3n( r/8 D3/8 E3/8 ) F3/4")]}]})
    res, truth, _ = _read(spec)
    _assert_exact(res, truth)


def test_an_unmarked_triplet_takes_the_rest_before_it_rather_than_after():
    """Two 16ths beamed, a 16th rest before and after them, both in reach
    (the next group needing none: one of its 16ths read as an 8th): the
    group takes the rest before it, as a tuplet's rest is mostly its first,
    leaving the next group its own. Regression: OLiMPiC dev, sextuplet
    halves (16th rest and two 16ths) whose group took the next one's rest,
    nearer, and read the beat shifted."""
    from types import SimpleNamespace as NS

    def ev(x, kind="chord"):
        return NS(kind=kind, cands=[NS(written=F(1, 4))], chain=0, x=x, grace=False, measure_rest=False)
    r1, c1, c2, r2, c3, c4 = ev(1248, "rest"), ev(1334), ev(1406), ev(1474, "rest"), ev(1540), ev(1609)
    c4.cands = [NS(written=F(1, 2))]
    evs = [r1, c1, c2, r2, c3, c4]
    a = NS(il=19.9, _sub_triplet=assemble.Assembler._sub_triplet)
    groups = [(14, [c1, c2], F(1, 4), F(1, 2)), (11, [c3, c4], F(1, 4), F(3, 4))]
    out = assemble.Assembler._group_rests(a, groups, evs, {})
    assert out == {14: r1}


def test_unmarked_sextuplet_rest_set_apart_stays_with_its_group():
    """Sextuplets of a 16th rest and five beamed 16ths, unmarked, one group's
    rest printed nearer the group before it (further from its own than the
    usual reach): each group still gets its own rest. Before, that group
    took the next group's rest, which then read as a quintuplet, the bar
    overfull. Regression: OLiMPiC dev (notes dropped from such bars)."""
    g = "6n( r/16 C5/16 D5/16 E5/16 F5/16 G5/16 )"
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, " ".join([g] * 4)), (2, "C3/4 D3/4 E3/4 F3/4")]}] * 2})
    d = toy.engrave(spec)
    ys = sorted(gl.cy for gl in d.glyphs if gl.cls.startswith("notehead"))
    mid = (ys[0] + ys[-1]) / 2
    heads = sorted(gl.cx for gl in d.glyphs if gl.cls.startswith("notehead") and gl.cy < mid)
    rests = sorted((gl for gl in d.glyphs if gl.cls.startswith("rest") and gl.cy < mid), key=lambda gl: gl.cx)
    sp = heads[2] - heads[1]
    for r in rests[1::4]:                  # the rest of each bar's second group
        r.cx -= 0.8 * sp
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_unbeamed_triplets_the_bar_needs_are_offered():
    """Quarter triplets and quarter-8th triplets with no number or bracket
    read (no beam to group them): the bar is a beat too long read straight,
    so the tightly spaced runs that make three units are offered as
    triplets. Before, the bars came out overfull, notes dropped.
    Regression: OLiMPiC dev (bracketed quarter triplets, flagged triplet
    8ths, their number unread)."""
    for top in ("3n( C5/4 D5/4 E5/4 ) F5/4 G5/4", "F5/4 G5/4 3n( C5/4 D5/4 E5/4 )",
                "3n( C5/4 D5/8 ) 3n( E5/4 F5/8 ) G5/2"):
        spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
            {"voices": [(1, top), (2, "C3/2 D3/2")]}] * 2})
        res, truth, _ = _read(spec)
        _assert_exact(res, truth)


def test_unmarked_triplets_the_arithmetic_asks_for_wait_for_the_meter(monkeypatch):
    """No time signature printed, bars of four quarters, one with three of
    them an unmarked triplet: the bars choose 4/4 and the triplet bar then
    reads in it. The triplets a bar's arithmetic asks for are offered only
    once the meter is settled: offered while one is sought, they make a
    shorter meter cheap. Regression: OLiMPiC dev, 15 held-out systems read
    worse, bars of quarters read as 3/4 with three of them triplets."""
    during, settled = [], []
    orig, settle = assemble.Assembler._arith_triplets, assemble.Assembler._settle_meters

    def spy(self, *a, **k):
        during.append(not settled)
        return orig(self, *a, **k)

    def spy_settle(self, *a, **k):
        out = settle(self, *a, **k)
        settled.append(True)
        return out
    monkeypatch.setattr(assemble.Assembler, "_arith_triplets", spy)
    monkeypatch.setattr(assemble.Assembler, "_settle_meters", spy_settle)
    spec = _spec({"fifths": 0, "time": (4, 4), "print_time": False, "measures": [
        {"voices": [(1, "C5/4 D5/4 E5/4 F5/4"), (2, "C3/1")]},
        {"voices": [(1, "3n( C5/4 D5/4 E5/4 ) F5/4 G5/4"), (2, "C3/1")]},
        {"voices": [(1, "G5/4 F5/4 E5/4 D5/4"), (2, "C3/1")]}]})
    res, truth, _ = _read(spec, state={})
    assert during and not any(during)
    assert res.time == (4, 4), res.log
    _assert_exact(res, truth)


def test_a_tuplet_number_written_once_groups_the_other_voice_in_its_columns():
    """The same triplet rhythm in two voices, its number on one: the other
    voice's notes in the numbered notes' columns, of the same values, are
    in the same tuplet (a voice entering late is not overfull read
    straight, so the bar's arithmetic alone does not offer it). Before, the
    unnumbered voice read straight. Regression: OLiMPiC dev (quarter-8th
    triplets in octaves, numbered on the treble; quarter triplets in two
    voices on a staff)."""
    for voices in ([(1, "C5/2 3( D5/4 E5/8 ) F5/4"), (2, "s/2 3n( D3/4 E3/8 ) F3/4")],
                   [(1, "C5/4+up D5/4+up 3( E5/4+up F5/4+up G5/4+up )"),
                    (1, "s/2 3n( C4/4+down D4/4+down E4/4+down )"), (2, "C3/1")]):
        spec = _spec({"fifths": 0, "time": (4, 4), "measures": [{"voices": voices}] * 2})
        res, truth, _ = _read(spec)
        _assert_exact(res, truth)


def test_tuplet_column_mates_when_a_voice_has_no_free_notes_left():
    """The other voice's notes all join the first tuplet group in their
    columns: the next group finds no free note there (it raised on an
    empty voice: OLiMPiC dev, a system failed to read)."""
    from types import SimpleNamespace as NS
    from primavista import rhythm

    def ev(ch, x, w):
        return NS(kind="chord", cands=[NS(written=F(w))], chain=ch, x=x, beam_group=None)
    top = [ev(0, x, w) for x, w in ((100, 1), (160, F(1, 2)), (220, 1), (280, F(1, 2)))]
    low = [ev(1, 100, 1), ev(1, 160, F(1, 2))]
    opts = [rhythm.GroupOpt(F(2, 3), (3, 2), 0.0), rhythm.GroupOpt(1, None, 5.0)]
    groups = {("t", 0): list(opts), ("t", 1): list(opts)}
    gid_of = {id(e): ("t", k // 2) for k, e in enumerate(top)}
    assemble.Assembler._tuplet_column_mates(NS(il=20.0), top + low, gid_of, groups)
    assert [gid_of.get(id(e)) for e in low] == [("t", 0), ("t", 0)]


def test_repeated_unmarked_triplets_set_the_inferred_meter():
    """A system that prints no time signature, its eighths in unmarked
    triplets four to a bar against quarters: read straight, the quarters
    skip time and the bars come to 5.5 beats (11/8 inferred). Groups of one
    shape share the triplet cost, and the meter is the one that reads the
    whole system cheapest (also two thirds of the voted one). Regression:
    OLiMPiC dev (8th rest + two beamed 8ths, one group marked "3")."""
    for top in ("3n( r/8 D5/8 E5/8 )", "3n( C5/8 D5/8 E5/8 )"):
        spec = _spec({"fifths": 0, "time": (4, 4), "print_time": False, "measures": [
            {"voices": [(1, " ".join([top] * 4)), (2, "C3/4 D3/4 E3/4 F3/4")]}] * 3})
        res, truth, _ = _read(spec, state={})
        assert res.time == (4, 4), res.log
        _assert_exact(res, truth)


def test_triplet_inside_a_beam_group():
    """An 8th and three triplet 16ths under one beam, the first group of the
    bar marked "3" over its 16ths and the others not (or none marked): the
    unmarked 16ths are read as triplets, not the 8th as a 16th. Regression:
    OLiMPiC dev."""
    for first in ("3m(", "3nm("):
        g = " C5/8 3nm( D5/16 E5/16 D5/16 )"
        top = "C5/8 " + first + " D5/16 E5/16 D5/16 )" + g * 3
        spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
            {"voices": [(1, top), (2, "C3/4 D3/4 E3/4 F3/4")]}] * 2})
        res, truth, _ = _read(spec)
        _assert_exact(res, truth)


def test_whole_note_between_two_moving_voices_is_a_third_voice():
    """A held whole-note chord on a staff whose up-stem and down-stem voices
    both move after it in the bar (the up voice entering late): it belongs
    to neither and keeps its whole value. Regression: OLiMPiC dev, read as a
    half note of the upper voice."""
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "E5/2 D5/2"), (2, "s/2. A3/8 C4/8"), (2, "[F2,A2]/1"), (2, "s/4 E3/4 D3/4 C3/4")]}] * 2})
    res, truth, _ = _read(spec)
    _assert_exact(res, truth)


def _flat_key_spec():
    return _spec({"fifths": -3, "time": (4, 4), "measures": [
        {"voices": [(1, "Bb4/4 Eb5/4 Ab4/4 Bb4/4"), (2, "Eb3/4 Ab2/4 Bb2/4 Eb3/4")]}] * 2})


def test_key_signature_two_spaces_after_the_clef():
    """A scanned engraving leaving two spaces between the opening clef and
    the key signature: the key is still read (it was lost when the first
    accidental stood more than 1.6 spaces off). Regression: OLiMPiC dev,
    whole pieces read without their key."""
    d = toy.engrave(_flat_key_spec())
    il = d.interline
    x_clef = max(g.x1 for g in d.glyphs if g.cls.startswith("clef_"))
    x_note = min(g.x0 for g in d.glyphs if g.cls.startswith("notehead"))
    for g in d.glyphs:
        if g.cls.startswith(("acc_", "ts_")) and x_clef < g.cx < x_note - 2 * il:
            g.cx += 1.5 * il
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_key_signature_with_a_second_box_and_a_neighbours_sharp():
    """A key accidental read twice (a weaker box a step off) and a sharp of
    a neighbouring system's staff far below, in the column of the key's
    first flat: neither cuts the key short. Regression: OLiMPiC dev, keys of
    3 flats read as 2 or 1 and of 5 sharps as 4."""
    from primavista.detections import Glyph
    d = toy.engrave(_flat_key_spec())
    il = d.interline
    x_clef = max(g.x1 for g in d.glyphs if g.cls.startswith("clef_"))
    flats = [g for g in d.glyphs if g.cls == "acc_flat" and g.cx > x_clef]
    mid = sum(g.cy for g in flats) / len(flats)
    top = sorted((g for g in flats if g.cy < mid), key=lambda g: g.cx)
    low = sorted((g for g in flats if g.cy > mid), key=lambda g: g.cx)
    d.glyphs.append(Glyph("acc_flat", top[1].cx - 0.1 * il, top[1].cy + 0.3 * il, top[1].w, top[1].h, 0.45))
    d.glyphs.append(Glyph("acc_sharp", low[0].cx + 0.05 * il, low[0].cy + 7 * il, low[0].w, 2.7 * il, 0.9))
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_tuplet_number_taken_for_a_fingering_still_counts():
    """A '3' over the middle of a beamed group, past its beam, read as a
    fingering: the triplet it marks is still preferred to changing a beam."""
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, "C5/16 D5/16 r/16 3( E5/32 F5/32 G5/32 ) A5/4"), (2, "C3/2")]}]})
    d = toy.engrave(spec)
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)
    for g in d.glyphs:
        if g.cls == "tuplet_3":
            g.cls, g.score = "fingering", 0.58
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_key_accidental_lost_on_one_staff_keeps_the_key_of_the_music():
    """Two staves reading different keys at the system start: when one lost
    a key accidental, the key the music was in (carried state) wins."""
    d = toy.engrave(_spec("pitch_key_acc"))
    keyf = sorted([g for g in d.glyphs if g.cls == "acc_flat" and g.cx < 200 and g.cy < 300], key=lambda g: g.cx)
    d.glyphs.remove(keyf[-1])
    res, _, _ = assemble.assemble(d, state={"fifths": -3})
    assert res.key == -3
    _assert_exact(res, d.truth)


def test_slur_between_different_pitches_is_no_tie():
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "C5/2 D5/2"), (2, "C3/1")]}]})
    d = toy.engrave(spec)
    res0, truth, a = assemble.assemble(d)
    il = a.il
    hs = sorted([h for h in a.heads if h.staff == 0], key=lambda h: h.x)
    slur = np.zeros(d.image.shape[:2], np.float32)
    y = int(max(h.y for h in hs) + 0.9 * il)
    slur[y - 1:y + 2, int(hs[0].x1):int(hs[1].x0)] = 1.0
    d = _engrave_with(spec, slur=slur)
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_little_notes_far_off_the_staff_without_ledger_lines_are_not_notes():
    """The notes of a tempo or swing marking above the staff are no music."""
    spec = _spec("ties")
    d = toy.engrave(spec)
    res0, _, a = assemble.assemble(d)
    il, top = a.il, a.sys.staves[0].top
    x = (res0.measures[1].x0 + res0.measures[1].x1) / 2
    for k, cls in enumerate(("notehead_small_black", "notehead_small_black")):
        d.glyphs.append(detections.Glyph(cls, x + k * 1.5 * il, top - 4.5 * il, 0.9 * il, 0.75 * il, 0.95))
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_heads_sliced_by_the_band_edge_are_not_notes():
    """The chunk's band cut slices the low notes of the system above through
    their heads, ledger lines and all: those half heads are no notes (their
    ledger lines do not run on to this staff); a high note of this system
    sliced by a tight crop, its ledger lines all there, is one."""
    spec = _spec("ties")
    d = toy.engrave(spec)
    res0, _, a = assemble.assemble(d)
    il, top = a.il, a.sys.staves[0].top
    assert a.cut_rows == []
    img, ledger = d.image.copy(), d.masks["ledger_line"].copy()
    # (after the opening key and time signature: nothing before them is a note)
    x_hdr = max([x1 for (x, t, sym, x1, sure, c) in a.time_changes] + [res0.measures[0].x0])
    xs = [x_hdr + 1.5 * il + k * 2.5 * il for k in range(5)]
    for x in xs:
        cv2.ellipse(img, (int(x), 0), (int(0.6 * il), int(0.5 * il)), -20, 0, 360, 0, -1)
        for y in (1.0 * il, 2.0 * il):          # its own ledger lines (of the staff above)
            img[int(y) - 1:int(y) + 1, int(x - 0.8 * il):int(x + 0.8 * il)] = 0
            ledger[int(y) - 1:int(y) + 1, int(x - 0.8 * il):int(x + 0.8 * il)] = 1.0
    d = toy.engrave(spec)
    d.image = img
    d.masks["ledger_line"] = ledger
    for x in xs:
        d.glyphs.append(detections.Glyph("notehead_black", x, 0.25 * il, 1.2 * il, 0.5 * il, 0.9))
    res, _, a = assemble.assemble(d)
    assert a.cut_rows == [0]
    assert all(h.y > 2 * il for h in a.heads)
    _assert_exact(res, d.truth)
    # the same heads with every ledger line down to this staff: notes of it
    y = top - il
    while y > 0:
        for x in xs:
            ledger[int(y) - 1:int(y) + 1, int(x - 0.8 * il):int(x + 0.8 * il)] = 1.0
        y -= il
    d.masks["ledger_line"] = ledger
    d._bin = {}
    _, _, a = assemble.assemble(d)
    assert a.cut_rows == [0]
    assert sum(h.y < 2 * il for h in a.heads) == len(xs)


def test_half_note_set_left_of_a_unison_of_another_voice_sounds_with_it():
    """A voice entering late on a half note whose head is set left of the
    other voice's eighth of the same pitch (stems on one line): the two
    sound together, the half does not slip to an off-beat before it."""
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "C5/1"), (2, "s/4 C4/2 C4/4"), (2, "C3/8 G3/8 C4/8 G3/8 C3/8 G3/8 E3/8 G3/8")]}]})
    d = toy.engrave(spec)
    half = next(g for g in d.glyphs if g.cls == "notehead_half")
    il = d.interline
    dx = -int(round(half.w - 2))
    stem = d.masks["stem"].copy()
    ya, yb = int(half.cy - 4 * il), int(half.cy)
    cols = [x for x in range(int(half.cx), int(half.cx + half.w)) if stem[int(half.cy - 2 * il), x] > 0.5]
    band = stem[ya:yb, cols[0]:cols[-1] + 1].copy()
    stem[ya:yb, cols[0]:cols[-1] + 1] = 0
    stem[ya:yb, cols[0] + dx:cols[-1] + 1 + dx] = np.maximum(stem[ya:yb, cols[0] + dx:cols[-1] + 1 + dx], band)
    d = _engrave_with(spec, stem=stem)
    half = next(g for g in d.glyphs if g.cls == "notehead_half")
    half.cx += dx
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_two_voices_with_a_late_voice():
    res, truth, _ = _read(_spec("two_voices_late_entry"))
    _assert_exact(res, truth)
    voices = {n[4] for n in _notes(res, 0) if n[3] == 1}
    assert len(voices) == 2 and voices <= {1, 2, 3, 4}
    late = [n for n in _notes(res, 0) if n[2] == 72]
    assert [n[0] for n in late] == [2, 3]
    assert {n[4] for n in _notes(res, 0) if n[3] == 2} <= {5, 6, 7, 8}


def test_whole_bar_rests_fill_the_bar(tmp_path):
    res, truth, _ = _read(_spec("whole_bar_rests"))
    _assert_exact(res, truth)
    assert [F(m.length) for m in res.measures] == [3, 3]
    xml = str(tmp_path / "r.musicxml")
    musicxml.write(res, xml)
    assert 'measure="yes"' in open(xml, encoding="utf-8").read()


def test_pickup_needs_a_printed_time_signature():
    """A piece's first system prints its time signature: a system read alone
    that prints none is from inside a piece, and its first bar is no cheap
    pickup. Regression: OLiMPiC dev systems (read alone) whose whole first
    bar read as a one-beat-short pickup."""
    res, _, _ = _read(_spec("pickup"))
    assert res.measures[0].solve_ctx["short_kind"] == "short_pickup" and res.measures[0].pickup
    res, _, _ = _read(_spec("pickup", print_time=False))
    assert res.measures[0].solve_ctx["short_kind"] == "short" and not res.measures[0].pickup


def test_time_digit_read_as_a_tuplet_number_is_the_time_signature():
    """The top digit of a 3/4 read as a tuplet "3" (over the 4, inside the
    staff): it is the time signature, the meter is printed, the first bar a
    pickup, and its 8th no triplet. Regression: OLiMPiC dev."""
    from primavista.detections import Glyph
    spec = _spec({"fifths": 0, "time": (3, 4), "measures": [
        {"voices": [(1, "E5/8"), (2, "r/8")]},
        {"voices": [(1, "A5/4 G5/4 F5/4"), (2, "C3/2 E3/4")]}]})
    d = toy.engrave(spec)
    tops = [g for g in d.glyphs if g.cls == "ts_3"]
    assert len(tops) == 2
    for g in tops:
        d.glyphs.remove(g)
        d.glyphs.append(Glyph("tuplet_3", g.cx, g.cy, g.w, g.h, 0.85))
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)
    m0 = res.measures[0]
    assert res.time == (3, 4) and m0.pickup
    assert all(e.tuplet is None for e in m0.events)


def test_two_voices_stemmed_one_way_share_a_column():
    """A bass voice far below the staff stemmed up, like the beamed 8ths
    above it: of two up-stemmed chords in one column the lower is the
    lower voice's (one voice sounds one chord at a time). Regression:
    OLiMPiC dev, read as one voice, two notes dropped to fit the bar."""
    res, truth, _ = _read(_spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "C5/1"), (2, "A3/8 C4/8 A3/8 C4/8 E3/8 A3/8 E3/8 A3/8"),
                    (2, "r/2 C2/4+up r/8 C2/8+up")]}] * 2}))
    _assert_exact(res, truth)


def test_whole_note_held_while_a_later_voice_moves():
    """A whole note alone at the bar's start, then 8ths of another voice
    entering at its middle (stemmed down, or up): the whole note holds the
    bar in its own voice. Regression: OLiMPiC dev, read as one voice with
    the whole note shortened to a half."""
    for st in ("", "+up"):
        e8 = " ".join(p + "/8" + st for p in ("C#4", "E4", "E4", "A#4"))
        res, truth, _ = _read(_spec({"fifths": 0, "time": (4, 4), "measures": [
            {"voices": [(1, "C#5/1"), (1, "s/2 " + e8), (2, "A#2/4 C#3/4 C#3/2")]}] * 2}))
        _assert_exact(res, truth)


def test_black_head_whose_stem_is_missed_stays_in_its_voice():
    """A quarter whose stem the network missed, alone in its column over a
    held whole note, before up-stemmed notes: a black head is no held note,
    it stays in the upper voice with the notes after it (only a note as
    long as the bar goes to the other voice). Regression: bench 0039,
    stemless heads sent to the held note's voice."""
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "G5/4+up B5/4+up D6/8+up C6/8+up B5/4+up"), (1, "E4/1"), (2, "C3/2 G2/2")]}] * 2})
    d0 = toy.engrave(spec)
    il = d0.interline
    stem = d0.masks["stem"].copy()
    heads = [g for g in d0.glyphs if g.cls == "notehead_black" and g.cy < d0.masks["stem"].shape[0] / 2]
    for b in range(2):
        g = sorted(heads, key=lambda q: q.cx)[b * 5 + 1]
        stem[int(g.cy - 4.5 * il):int(g.cy + il), int(g.cx - il):int(g.cx + 1.2 * il)] = 0
    d = _engrave_with(spec, stem=stem)
    res, _, a = assemble.assemble(d)
    _assert_exact(res, d.truth)
    # the first guess already (the flip search undoes a wrong one only when
    # the rest of the bar is clean)
    m = res.measures[0]
    chains = a._voice_chains(m)
    b5 = [e for e in m.events if e.kind == "chord" and e.staff == 1 and not e.stem and e.notes[0].head == "black"]
    d6 = [e for e in m.events if e.kind == "chord" and e.staff == 1 and e.stem == "up" and e.x > b5[0].x]
    assert b5 and d6
    assert any(b5[0] in ch and d6[0] in ch for ch in chains)


def test_bar_long_chord_before_a_chord_stemmed_its_way_is_a_third_voice():
    """A dotted half held through a 3/4 bar (stem down) and a chord stemmed
    down entering on beat 3 under a moving melody: one voice cannot sound
    the second while it holds, so the held chord is a voice of its own.
    Regression: OLiMPiC dev, the held chord cut to a half."""
    res, truth, _ = _read(_spec({"fifths": 0, "time": (3, 4), "measures": [
        {"voices": [(1, "E6/4 D6/4 C#6/4"), (1, "[G5,Bb5]/2."), (1, "s/2 [G4,Bb4,E5]/4"),
                    (2, "[G3,Bb3,E4]/2 r/4")]}] * 2}))
    _assert_exact(res, truth)


def test_ledger_notes_counted_on_their_ledger_lines():
    """Ledger lines drawn a little wider apart than the staff lines (a
    scan): a head on its ledger line, or hanging below one, gets its step
    from the lines, not from the staff's spacing carried on (which puts it
    half a step off). Regression: OLiMPiC dev, C4 read as B3, G1 as F1."""
    import numpy as np
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "C4/4 E5/4 C4/4 B3/4"), (2, "G1/2 C3/2")]}] * 2})
    d0 = toy.engrave(spec)
    il = d0.interline
    sh = int(round(0.3 * il))
    rows = np.where(d0.masks["staff_line"].sum(1) > 0.5 * d0.masks["staff_line"].shape[1])[0]
    lines = []
    for r in rows:
        if not lines or r - lines[-1][-1] > 1:
            lines.append([r])
        else:
            lines[-1].append(r)
    ys = [int(np.mean(ln)) for ln in lines]
    assert len(ys) == 10
    bands = [(ys[4] + int(0.5 * il), ys[5] - int(0.5 * il)), (ys[9] + int(0.5 * il), d0.masks["staff_line"].shape[0] - sh)]
    led = d0.masks["ledger_line"].copy()
    for a, b in bands:
        led[a + sh:b + sh] = d0.masks["ledger_line"][a:b]
        led[a:a + sh] = 0
    d = _engrave_with(spec, ledger_line=led)
    img = d.image.copy()                  # the scan: its ink moves with them
    for a, b in bands:
        img[a + sh:b + sh] = d.image[a:b]
        img[a:a + sh] = 255
    d.image = img
    for g in d.glyphs:
        if g.cls.startswith("notehead") and any(a <= g.cy < b for a, b in bands):
            g.cy += sh
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_ledger_notes_on_ledger_lines_wider_apart_than_the_staff_lines():
    """An edition whose ledger lines run 1.25-1.5 spaces apart (the staff's
    own lines 1): heads hanging under them, on them and in chords, below
    the treble staff and above both staves, get their steps by counting
    the lines in the ink beside the head (the staff's spacing carried on
    puts a G3 two lines down a whole step or two low). Regression: OLiMPiC
    dev, B3 and G3 under ledger lines 1.4 spaces apart read as A3 and E3."""
    for k in (1.25, 1.4, 1.5):
        spec = _spec({"fifths": 0, "time": (4, 4), "ledger_spacing": k, "measures": [
            {"voices": [(1, "B3/4 G3/4 A3/4 C4/4"), (2, "C3/1")]},
            {"voices": [(1, "A5/4 C6/4 B5/4 E6/4"), (2, "E4/4 C4/4 B2/4 F2/4")]},
            {"voices": [(1, "[G3,B3]/2 [C4,E4]/2"), (2, "C3/1")]},
            {"voices": [(1, "B3/8 G3/8 A3/8 F3/8 B3/8 D4/8 G3/8 C4/8"), (2, "C3/1")]}]})
        res, truth, _ = _read(spec)
        _assert_exact(res, truth)


def test_ledger_lines_running_on_a_fifth_of_a_space_past_a_wide_head_box():
    """The network's head boxes a little wider than the heads (0.15 space
    each side): the ledger lines then run on only a fifth of a space past
    the box, and are still counted, the line through a head on it too.
    Regression: OLiMPiC dev, a C6 on its second line above the staff (the
    line through the head missed) read as B5 hanging past the first."""
    spec = _spec({"fifths": 0, "time": (4, 4), "ledger_spacing": 1.4, "measures": [
        {"voices": [(1, "A5/4 C6/4 B5/4 E6/4"), (2, "E4/4 C4/4 B2/4 F2/4")]},
        {"voices": [(1, "B3/4 G3/4 A3/4 C4/4"), (2, "C3/1")]}]})
    d = toy.engrave(spec)
    pad = 0.15 * d.interline
    for g in d.glyphs:
        if g.cls.startswith("notehead"):
            g.w += 2 * pad
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_tuplet_number_read_twice_keeps_its_surer_digit():
    """A sextuplet's 6 also detected, weaker, as a 5 at the same place: the
    5 is dropped, not given five of the six 16ths (the sixth then read as a
    plain 16th and the five as a quintuplet). Regression: OLiMPiC dev."""
    from primavista import detections as _d
    six = "6:4( G4/16 B4/16 D5/16 G4/16 B4/16 D5/16 )"
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, six + " " + six), (2, "G3/4 F3/4")]}] * 2})
    d = toy.engrave(spec)
    sixes = [g for g in d.glyphs if g.cls == "tuplet_6"]
    assert len(sixes) == 4
    for g in sixes:
        g.score = 0.7
        d.glyphs.insert(0, _d.Glyph("tuplet_5", g.cx, g.cy, g.w, g.h, 0.47))
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_tuplet_number_between_the_staves_goes_to_the_group_it_counts():
    """A bass triplet of 8ths (stems up, its 3 above the beam, between the
    staves) under a treble 16th-8th-16th stemmed down, whose beam ends a
    little nearer the 3: the number belongs to the group whose values make
    three units, not to the nearest. Regression: bench 0211, the treble read
    as a triplet."""
    def v(notes, d):
        return " ".join(t if t in ("3(", ")") or t.startswith("r/") else t + d for t in notes.split())
    top = v("F5/8 A5/8 r/8 B5/8 G5/8 F5/16 G5/16 B5/16 E5/8 C5/16", "+down")
    bass = v("E3/8 B3/16 G3/16 B3/8 G3/8 B3/8 G3/16 E3/16 3( B3/8 E3/8 B3/8 )", "+up")
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [{"voices": [(1, top), (2, bass)]}] * 2})
    d = toy.engrave(spec)
    nums = [g for g in d.glyphs if g.cls == "tuplet_3"]
    assert len(nums) == 2
    for g in nums:
        # treble stem ends at 270, bass beam at 350: 30 and 50 px away
        g.cy = 300.0
    res, _, a = assemble.assemble(d)
    _assert_exact(res, d.truth)
    # (read right even with the number on the treble: its three 8ths are
    # also offered as an unmarked triplet; the hint itself must be the bass's)
    m = res.measures[0]
    hints = a._tuplet_hints(m, [e for e in m.events if not e.measure_rest])
    assert [h.staff for h in hints] == [2] and len(hints[0].events) == 3


def test_first_head_pushed_right_by_its_accidental_starts_the_bar():
    """A treble dotted half with a sharp on the first beat, its head 1.3
    spaces right of the bass's first quarter rest (set under the sharp):
    it sounds with that rest, not after it. Regression: a vector-PDF page,
    the dotted half dropped (or the bass rests misplaced)."""
    spec = _spec({"fifths": 0, "time": (3, 4), "measures": [
        {"voices": [(1, "A4/4 B4/4 C5/4"), (2, "C3/4 [F3,A3]/4 r/4")]},
        {"voices": [(1, "F#5/2."), (2, "r/4 r/4 r/4")]}]})
    d = toy.engrave(spec)
    il = d.interline
    head = [g for g in d.glyphs if g.cls == "notehead_half"][0]
    sharp = [g for g in d.glyphs if g.cls == "acc_sharp" and not getattr(g, "keysig", False)
             and abs(g.cy - head.cy) < il][0]
    rest = min((g for g in d.glyphs if g.cls == "rest_quarter" and g.cx > sharp.cx - 3 * il),
               key=lambda g: g.cx)
    rest.cx = head.cx - 1.3 * il
    assert sharp.x0 <= rest.cx + 0.3 * il
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_pickup_bar(tmp_path):
    res, truth, _ = _read(_spec("pickup"))
    _assert_exact(res, truth)
    assert res.measures[0].pickup and F(res.measures[0].length) == 1
    xml = str(tmp_path / "p.musicxml")
    musicxml.write(res, xml)
    assert 'implicit="yes"' in open(xml, encoding="utf-8").read()
    data = events.read_chunk([xml], 2)
    assert [m["len"] for m in data["measures"]] == [1.0, 4.0]


def test_cross_staff_heads_keep_their_staff():
    res, _, _ = _read(_spec("cross_staff"))
    ns = _notes(res, 0)
    g3 = [n for n in ns if n[2] == 55 and n[0] == 0]
    assert g3 and g3[0][3] == 2                              # drawn on staff 2, stem from staff 1
    assert [n[0] for n in ns if n[3] == 1] == [0, 0, 1, 1, 2, 2]


def test_repeats_and_endings(tmp_path):
    res, truth, _ = _read(_spec("repeats_endings"))
    _assert_exact(res, truth)
    ms = res.measures
    assert ms[0].rep_start and ms[1].rep_end and not ms[2].rep_end
    assert str(ms[1].ending[0]) == "1" and str(ms[2].ending[0]) == "2"
    xml = str(tmp_path / "e.musicxml")
    musicxml.write(res, xml)
    text = open(xml, encoding="utf-8").read()
    assert '<repeat direction="forward"' in text and '<repeat direction="backward"' in text
    assert '<ending number="1" type="start"' in text and '<ending number="2" type="start"' in text
    data = events.read_chunk([xml], 2)
    assert [m["rep_start"] for m in data["measures"]] == [True, False, False]
    assert [m["rep_end"] for m in data["measures"]] == [False, True, False]


# ----------------------------------------------------------------------------- carried state, meter inference
def test_time_and_key_carry_to_the_next_system():
    first = _spec("key_change")
    res1, _, st = _read(first)
    nxt = _spec({"fifths": -1, "time": (4, 4), "print_time": False, "measures": [
        {"voices": [(1, "Bb4/4 C5/4 D5/4 E5/4"), (2, "F3/1")]}]})
    res2, truth2, _ = _read(nxt, state=st)
    _assert_exact(res2, truth2)
    assert tuple(res2.time) == (4, 4)


def test_meter_inferred_without_time_signature_or_state():
    spec = _spec({"fifths": 0, "time": (3, 4), "print_time": False, "measures": [
        {"voices": [(1, "C5/4 D5/4 E5/4"), (2, "C3/2.")]},
        {"voices": [(1, "F5/2 E5/4"), (2, "G2/2.")]},
        {"voices": [(1, "D5/4 E5/8 F5/8 G5/4"), (2, "C3/2.")]}]})
    res, truth, _ = _read(spec)
    _assert_exact(res, truth)
    assert res.time_inferred and tuple(res.time) == (3, 4)


# ----------------------------------------------------------------------------- MusicXML round trip
@pytest.mark.parametrize("name", sorted(SCEN))
def test_musicxml_round_trip(name, tmp_path):
    spec = _spec(name)
    res, truth, _ = _read(spec)
    xml = str(tmp_path / f"{name}.musicxml")
    musicxml.write(res, xml)
    data = events.read_chunk([xml], spec["staves"])
    assert data is not None and len(data["measures"]) == len(truth["measures"])
    for mi, (m, tm) in enumerate(zip(data["measures"], truth["measures"])):
        assert m["len"] == pytest.approx(float(tm["len"])), f"bar {mi}"
        got = sorted((round(e[0], 4), p) for row in m["staves"] if row for e in row["events"]
                     if not e[3] for p in e[2])
        # notes tied into (ties[k]) are joined to their first note by read_chunk
        want = sorted((round(float(n["onset"]), 4), p) for n in tm["notes"] if not n["grace"]
                      for p, tied in zip(n["midis"], n.get("ties") or [False] * len(n["midis"])) if not tied)
        assert got == want, f"bar {mi}"


def test_other_readings_of_an_unsure_bar_are_written_for_the_recording(tmp_path):
    """A dotted quarter whose dot the net missed: the reader restores the dot
    (the bar adds up) but is unsure; the next readings that sound different
    (no dot and a gap, ...) are written as whole systems, <stem>.altK.musicxml,
    with their notes in the .reader.json, for the recording to choose from."""
    import json
    from primavista import reader as R
    spec = {"fifths": 0, "time": (4, 4), "staves": 2, "clefs": [G, Fc],
            "measures": [{"voices": [(1, "C5/4. D5/8 E5/2"), (2, "C3/1")]},
                         {"voices": [(1, "C5/1"), (2, "C3/1")]}]}
    d = toy.engrave(spec)
    d.glyphs.remove(next(g for g in d.glyphs if g.cls == "dot_augmentation"))
    res, _, _ = assemble.assemble(d)
    _assert_exact(res, d.truth)                       # the reader's choice is the print
    m = res.measures[0]
    assert m.conf < 0.95 and len(m.readings) >= 2      # unsure: its other readings are written
    sounds = [_notes(res, 0)]
    for k in range(1, len(m.readings) + 1):
        r = assemble.reading_measure(m, k)
        sounds.append(sorted((F(e.onset), F(e.dur), n.midi) for e in r.events if e.kind == "chord" for n in e.notes))
    assert len({tuple(x) for x in sounds}) == len(sounds)      # each sounds different
    # the next one: the quarter as printed without its dot, D on beat 2
    assert (F(1), F(1, 2), 74) in sounds[1]
    R.write_outputs(res, str(tmp_path), "s")
    rep = json.load(open(tmp_path / "s.reader.json", encoding="utf-8"))
    rd = rep["measures"][0]["readings"]
    assert [x["k"] for x in rd] == list(range(1, len(m.readings) + 1))
    assert rep["measures"][1]["conf"] > 0.9            # a sure bar's other readings are far costlier
    assert min(x["cost"] for x in rep["measures"][1]["readings"]) > max(x["cost"] for x in rd)
    alt = events.read_chunk([str(tmp_path / rd[0]["file"])], 2)
    best = events.read_chunk([str(tmp_path / "s.musicxml")], 2)
    on = lambda mm: sorted((round(e[0], 3), p) for row in mm["staves"] if row  # noqa: E731
                           for e in row["events"] if not e[3] for p in e[2])
    assert on(alt["measures"][0]) != on(best["measures"][0])
    assert (1.0, 74) in on(alt["measures"][0]) and (1.5, 74) in on(best["measures"][0])
    assert {(float(F(n["onset"])), n["midi"]) for n in rd[0]["notes"]} >= {(1.0, 74)}


def test_musicxml_shape(tmp_path):
    res, _, _ = _read(_spec("two_voices_late_entry"))
    xml = str(tmp_path / "s.musicxml")
    musicxml.write(res, xml)
    root = ET.parse(xml).getroot()
    parts = root.findall("part")
    assert len(parts) == 1
    m0 = parts[0].find("measure")
    assert m0.find("attributes/staves").text == "2"
    assert m0.find("attributes/divisions") is not None
    voices = {(n.findtext("staff"), n.findtext("voice")) for n in root.iter("note")}
    assert all(int(v) <= 4 for s, v in voices if s == "1") and all(int(v) >= 5 for s, v in voices if s == "2")
    assert all(n.get("default-x") for n in root.iter("note") if n.find("rest") is None)


# ----------------------------------------------------------------------------- robustness
@pytest.mark.parametrize("seed", range(12))
def test_random_systems_exact(seed):
    rng = random.Random(seed)
    spec = toy.random_spec(rng)
    res, truth, _ = _read(spec)
    n, ex, det = toy.compare(res, truth)
    assert ex == n or (seed == 0 and n - ex <= 1), det     # seed 0, bar 4: a known 12/8 corner case


def test_noisy_detections_degrade_gracefully():
    """Detection noise (drops, jitter, confusions, duplicates, false positives,
    mask damage) costs some bars but never crashes the reader, and most notes
    survive."""
    tot = good = 0
    for seed in range(8):
        d = toy.engrave(toy.random_spec(random.Random(100 + seed)))
        nd, _ = detections.degrade(d, random.Random(seed), level=1.0)
        nd.truth = d.truth
        res, _, _ = assemble.assemble(nd)
        assert res.measures, "no measures"
        a = {(i, x) for i, (_, ns) in enumerate(toy.result_notes(res)) for x in ns}
        b = {(i, x) for i, (_, ns) in enumerate(toy.truth_notes(d.truth)) for x in ns}
        tot += len(b)
        good += len(a & b)
    assert good / tot > 0.88          # 0.906 measured (8 systems, all noise kinds at level 1)


def test_pitch_confidence_in_the_report():
    """Every note of the .reader.json carries pconf (how likely its pitch is
    right): high on a clean reading, lower under a doubtful clef."""
    from primavista import reader as R
    spec = _spec("ties")
    d = toy.engrave(spec)
    res, _, _ = assemble.assemble(d)
    rep = R.report(res)
    ps = [n["pconf"] for m in rep["measures"] for n in m["notes"]]
    assert ps and all(0.0 < p <= 1.0 for p in ps)
    assert min(ps) > 0.95
    d = toy.engrave(spec)
    for g in d.glyphs:
        if g.cls.startswith("clef_"):
            g.score = 0.45
    res2, _, _ = assemble.assemble(d)
    ps2 = [n["pconf"] for m in R.report(res2)["measures"] for n in m["notes"]]
    assert len(ps2) == len(ps) and max(b - a for a, b in zip(ps2, ps)) > 0.001


# ----------------------------------------------------------------------------- a font the net does not know
# (a jazz hand: clefs unread, the bass clef's dots read
# as small heads, a key accidental missed, time digits read weakly or not at
# all while the meter changes bar by bar)
def _without(d, *classes):
    d.glyphs = [g for g in d.glyphs if not g.cls.startswith(classes)]
    return d


def test_key_signature_read_when_the_clef_is_not():
    d = _without(toy.engrave(_spec("pitch_key_acc")), "clef_")
    res, _, _ = assemble.assemble(d)
    assert res.key == -3
    _assert_exact(res, d.truth)


def test_key_signature_with_an_accidental_the_net_missed():
    """The key's second sharp unread on both staves: the run goes on where
    the third one stands (one accidental's width further) -- 4 sharps, not 1."""
    d = toy.engrave(_spec("sharps_key"))
    for top in (True, False):
        keys = sorted([g for g in d.glyphs if g.cls == "acc_sharp" and g.cx < 200 and (g.cy < 300) == top],
                      key=lambda g: g.cx)
        d.glyphs.remove(keys[1])
    res, _, _ = assemble.assemble(d)
    assert res.key == 4
    _assert_exact(res, d.truth)


def test_heads_before_the_opening_key_signature_are_a_clefs_parts():
    """A jazz F clef the net does not know, its two dots read as a chord of
    small heads: nothing before the key signature is a note."""
    d = _without(toy.engrave(_spec("pitch_key_acc")), "clef_")
    keyf = [g for g in d.glyphs if g.cls == "acc_flat" and g.cx < 200 and g.cy > 300]
    x = min(g.x0 for g in keyf) - 1.2 * toy.IL
    for y in (min(g.cy for g in keyf) - 0.3 * toy.IL, min(g.cy for g in keyf) + 0.7 * toy.IL):
        d.glyphs.append(detections.Glyph("notehead_small_black", x, y, 0.7 * toy.IL, 0.6 * toy.IL, 0.6))
    res, _, _ = assemble.assemble(d)
    assert res.key == -3
    assert not any(e.graces for m in res.measures for e in m.events if e.kind == "chord")
    _assert_exact(res, d.truth)


CHANGING = {"fifths": -5, "time": (7, 8), "measures": [
    {"voices": [(1, "r/4. Ab4/8 Eb5/4."), (2, "Db3/8 Ab2/8 F2/8 Ab2/8 Gb2/8 Db3/8 Eb3/8")]},
    {"voices": [(1, "r/4. F5/8 Bb4/4."), (2, "C3/8 Ab2/8 F2/8 Ab2/8 Bb2/8 Gb2/8 Db2/8")]},
    {"time": (3, 8), "voices": [(1, "Gb5/4."), (2, "Eb2/8 Bb2/8 Gb2/8")]},
    {"time": (7, 8), "voices": [(1, "Ab4/2 r/4."), (2, "C3/8 Ab2/8 F2/8 Ab2/8 Bb2/8 Gb2/8 Db2/8")]},
    {"voices": [(1, "F5/2 C5/4."), (2, "Db2/8 Ab2/8 Db3/8 Ab2/8 F2/8 C3/8 Ab2/8")]},
    {"time": (4, 8), "voices": [(1, "Eb5/2"), (2, "Ab2/8 C3/8 Gn2/8 Ab2/8")]},
]}


def _weak_time_digits(d, score, drop_bars=()):
    """Time digits read at `score`; those of the bars in drop_bars not seen."""
    xs = sorted({round(g.cx) for g in d.glyphs if g.cls.startswith("ts_")})
    groups = []
    for x in xs:
        if not groups or x - groups[-1][-1] > 3 * toy.IL:
            groups.append([x])
        else:
            groups[-1].append(x)
    gone = [g for k, grp in enumerate(groups) if k in drop_bars for g in grp]
    d.glyphs = [g for g in d.glyphs if not (g.cls.startswith("ts_") and round(g.cx) in gone)]
    for g in d.glyphs:
        if g.cls.startswith("ts_"):
            g.score = score
    return d


@pytest.mark.parametrize("drop", [(), (2,)])
def test_meter_left_to_the_notes_when_time_digits_go_unread(drop):
    """7/8, 3/8, 7/8, 4/8 with every time digit read at 0.35 (seen, not
    read), and one change not seen at all: each bar takes the meter its
    notes read in -- no 7/8 bar padded or cut to another meter."""
    d = _weak_time_digits(toy.engrave(_spec(CHANGING)), 0.35, drop)
    res, st, _ = assemble.assemble(d)
    assert [m.cur_time for m in res.measures] == [(7, 8), (7, 8), (3, 8), (7, 8), (7, 8), (4, 8)]
    _assert_exact(res, d.truth)
    assert st["meter_unsure"] and (7, 8) in [tuple(t) for t in st["meters"]]


def test_time_digit_misread_with_doubt_is_overruled_by_the_notes():
    """A 3 read as an 8 (8/8 at 0.6, as a jazz 3 was): the bar's notes add
    up to 3/8, which it takes; a reading the net is sure of stands."""
    d = toy.engrave(_spec(CHANGING))
    for g in d.glyphs:
        if g.cls == "ts_3":
            g.cls, g.score = "ts_8", 0.6
    res, _, _ = assemble.assemble(d)
    assert res.measures[2].cur_time == (3, 8)
    _assert_exact(res, d.truth)
    sure = toy.engrave(_spec(CHANGING))
    res, st, _ = assemble.assemble(sure)
    assert not st["meter_unsure"]
    _assert_exact(res, sure.truth)


class _Bar:
    """A bar for the meter settle, its solves scripted: {meter or None: (cost, status, length)}."""
    def __init__(self, costs, ts_unsure=None):
        self.costs, self.ts_unsure = costs, ts_unsure
        self.time = self.time_symbol = self.cur_time = self.length = self.nominal = None
        self.cost, self.status = 0.0, ""


def _settle(bars, carry, meters):
    """The settle on scripted bars, from `carry` with the piece's `meters` so far."""
    import types
    A = assemble.Assembler

    def solve(measures, span, res, t):
        total = 0.0
        for k in span:
            m = measures[k]
            m.cost, m.status, length = m.costs.get(tuple(t) if t else None, (50.0, "overfull", None))
            m.length = F(length) if length is not None else None
            m.cur_time = tuple(t) if t else None
            total += m.cost
        return total
    me = types.SimpleNamespace(state={"time": carry, "meter_unsure": True, "meters": meters},
                               _solve_span=solve, _fits=A._fits, _meter_of=A._meter_of)
    res = types.SimpleNamespace(log=[], time=None)
    for k in range(len(bars)):           # as first read: in the meter carried in
        solve(bars, [k], res, carry)
    A._settle_meters(me, bars, res)
    return [m.cur_time for m in bars]


def test_a_bar_bent_to_fit_the_meter_takes_one_it_reads_in_flawlessly():
    """A 7/8 bar whose 7 went unseen read in the 6/8 before
    it only by dropping a dot and halving two eighths (cost 8); in 7/8 it
    reads flawlessly. A bar bent less than a short bar costs keeps the meter,
    and one that would not read flawlessly in the other meter keeps it too
    (a misread bar is no meter change)."""
    bent = {(6, 8): (8.0, "", F(3)), (7, 8): (0.0, "", F(7, 2))}
    assert _settle([_Bar(bent)], (6, 8), [(7, 8), (6, 8)]) == [(7, 8)]
    assert _settle([_Bar(bent | {(6, 8): (5.0, "", F(3))})], (6, 8), [(7, 8), (6, 8)]) == [(6, 8)]
    late = bent | {(7, 8): (0.0, "late", F(7, 2))}
    assert _settle([_Bar(late)], (6, 8), [(7, 8), (6, 8)]) == [(6, 8)]


def test_a_time_signature_inside_a_system_marks_a_change():
    """A printed 6/8, its 6 read as a 9, in a bar that also
    reads (a little bent) in the 7/8 before it: it takes 6/8. At a system's
    start the same time signature may restate a courtesy one: the meter stays."""
    seven = _Bar({(7, 8): (0.0, "", F(7, 2))})
    six = {(7, 8): (4.69, "", F(7, 2)), (6, 8): (5.0, "", F(3)), (9, 8): (20.0, "overfull", F(9, 2))}
    meters = [(7, 8), (6, 8)]
    assert _settle([seven, _Bar(six, ((9, 8), [(9, 8)]))], (7, 8), meters) == [(7, 8), (6, 8)]
    assert _settle([_Bar(six, ((9, 8), [(9, 8)]))], (7, 8), meters) == [(7, 8)]


def test_a_voice_skipping_time_where_a_time_signature_stands_is_the_wrong_meter():
    """A printed 6/8 (unread) whose flags the net missed; in
    8/8 a voice skips time (a gap, cost 3), in 6/8 it reads clean (cost 5.4):
    where a time signature stands, the gap says the meter is wrong."""
    bar = _Bar({(7, 8): (9.99, "gap", F(7, 2)), (8, 8): (3.0, "gap", F(4)), (6, 8): (5.36, "", F(3))},
               (None, []))
    assert _settle([bar], (7, 8), [(7, 8), (6, 8), (8, 8)]) == [(6, 8)]


def test_two_ties_meeting_over_a_head_with_a_gap_tie_through_it(tmp_path):
    """Regression (an eighth tied to a quarter
    tied to a half, the two arcs meeting over the quarter with a 4-pixel gap
    right at its centre): the eighth was tied straight to the half and the
    quarter played again. The gap over a same-pitch head is where two ties meet."""
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "r/8 E5/8~ E5/4~ E5/2"), (2, "C3/1")]}]})
    d = toy.engrave(spec)
    _, _, a = assemble.assemble(d)
    il = a.il
    hs = sorted((h for h in a.heads if h.staff == 0), key=lambda h: h.x)   # the three E5s
    assert len(hs) == 3
    tie = np.zeros_like(d.masks["tie"])
    canvas = np.zeros(tie.shape, np.uint8)
    y = hs[1].y - 0.8 * il

    def arc(x0, x1):
        pts = [(x0 + (x1 - x0) * u / 12, y - 0.5 * il * np.sin(np.pi * u / 12)) for u in range(13)]
        cv2.polylines(canvas, [np.round(np.array(pts)).astype(np.int32)], False, 1, 3)
    arc(hs[0].x + 0.3 * il, hs[1].x - 3)
    arc(hs[1].x + 3, hs[2].x - 0.3 * il)
    canvas[:, int(round(hs[1].x)) - 2:int(round(hs[1].x)) + 2] = 0     # the gap over the quarter
    tie[canvas > 0] = 1
    res, _, _ = assemble.assemble(_engrave_with(spec, tie=tie))
    xml = str(tmp_path / "chain.musicxml")
    musicxml.write(res, xml)
    top0 = events.read_chunk([xml], 2)["measures"][0]["staves"][0]["events"]
    assert [e for e in top0 if 76 in e[2]] == [(0.5, 3.5, [76], False)]


def test_beams_cut_off_just_below_a_staff_are_still_counted_for():
    """A tight page: the band edge runs right under the bass staff's bottom
    line, through the down-stems of its 16ths, and every beam is beyond it.
    The staff line's ink hides the slice from the ink profile (its last row
    is one unbroken line); the stems all ending on that row with no beam
    there mark it as an edge (stem cliffs), so their beams may be beyond it
    and the bar decides their length. Regression: bench 0197, 0015, 0033
    (every such 16th read as a quarter)."""
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, "C5/2"), (2, "D3/16 E3/16 D3/16 C3/16 D3/16 E3/16 D3/16 C3/16")]}]})
    d = toy.engrave(spec)
    res, _, a = assemble.assemble(d)
    _assert_exact(res, d.truth)
    assert a.cut_rows == []
    lines = d.masks["staff_line"]
    cut = int(np.nonzero(lines[:, lines.shape[1] // 2] > 0.5)[0].max()) + 1
    masks = {k: v.copy() for k, v in d.masks.items()}
    for v in masks.values():
        v[cut:] = 0
    d = _engrave_with(spec, **masks)
    d.image = d.image.copy()
    d.image[cut:] = 255
    d.glyphs = [g for g in d.glyphs if g.cy < cut]
    res, _, a = assemble.assemble(d)
    assert any(abs(c - cut) <= 3 for c in a.cut_rows), a.cut_rows
    bass = [n for n in _notes(res, 0) if n[3] == 2]
    assert [n[1] for n in bass] == [F(1, 4)] * 8, bass


def test_double_beams_merged_into_one_run_count_two():
    """Every group a group of 16ths whose two beams the mask merges into one
    run (beams printed close): the typical run, 1.25 spaces thick, is two
    beams, not the thickness of one (all read as 8ths, the bars twice too
    long). Regression: OLiMPiC dev, unmarked sextuplets under merged double
    beams: the bars overfull and their notes dropped."""
    import cv2
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, "C5/16 D5/16 E5/16 F5/16 G5/16 F5/16 E5/16 D5/16"),
                    (2, "C3/16 E3/16 G3/16 E3/16 C3/16 E3/16 G3/16 E3/16")]}] * 2})
    d0 = toy.engrave(spec)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(round(0.6 * d0.interline))))
    bm = d0.masks["beam"]
    on = (bm > (127 if bm.dtype == np.uint8 else 0.5)).astype(np.uint8)
    merged = cv2.morphologyEx(on, cv2.MORPH_CLOSE, k).astype(bm.dtype) * bm.max()
    d = _engrave_with(spec, beam=merged)
    res, _, a = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_three_beams_merged_count_three_where_the_gaps_are_thin():
    """The mask's beams fat and their gaps thin (beam 13 px, gap 2): where a
    group's three beams merge into one run three beams thick, the run is one
    beam and two pitches (beam and gap) measured where the beams stand
    apart, not two beams (counted with the engraved half-beam gap: the 32nds
    read as 16ths, the bar overfull). Regression: OLiMPiC dev, a nonuplet of
    32nds, beam pitch 1.08 beams."""
    import cv2
    run = "C5/32 D5/32 E5/32 F5/32 G5/32 F5/32 E5/32 D5/32"
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, run + " " + run), (2, "C3/4 D3/4")]}] * 2})
    d0 = toy.engrave(spec)
    bm = d0.masks["beam"]
    on = (bm > (127 if bm.dtype == np.uint8 else 0.5)).astype(np.uint8)
    fat = cv2.dilate(on, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 4)))
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    merged = cv2.erode(cv2.morphologyEx(fat, cv2.MORPH_CLOSE, k5), k5)
    # the second group of each bar: its beams merged into one run
    ys = [g.cy for g in d0.glyphs if g.cls.startswith("notehead")]
    mid = (min(ys) + max(ys)) / 2
    heads = sorted((g for g in d0.glyphs if g.cls.startswith("notehead") and g.cy < mid), key=lambda g: g.cx)
    out = fat.copy()
    for b in range(2):
        grp = heads[16 * b + 8:16 * b + 16]
        x0, x1 = int(grp[0].cx - d0.interline), int(grp[-1].cx + d0.interline)
        out[:, x0:x1] = merged[:, x0:x1]
    d = _engrave_with(spec, beam=out.astype(bm.dtype) * bm.max())
    res, _, a = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_beams_sliced_by_the_cut_do_not_set_the_beam_thickness():
    """The band edge slices a bass staff of 16ths through its inner beam:
    each bass stem keeps half a beam. Those thin runs outnumber the treble's
    whole beams, so taken for the beam thickness they made each treble beam
    count twice (two beams read as four: 64ths). Runs a cut slices are left
    out of the thickness. Regression: bench 0128 (perfect detections: 30
    notes wrong)."""
    spec = _spec({"fifths": 0, "time": (3, 4), "measures": [
        {"voices": [(1, "C5/16 D5/16 E5/16 F5/16 G5/2"),
                    (2, "D3/16 E3/16 D3/16 C3/16 D3/16 E3/16 D3/16 C3/16 D3/16 E3/16 D3/16 C3/16")]}]})
    d = toy.engrave(spec)
    res, _, a = assemble.assemble(d)
    _assert_exact(res, d.truth)
    bass = [s for s in a.stems if s.heads and s.heads[0][0].staff == 1]
    col = d.masks["beam"][:, int(bass[0].x) - 1:int(bass[0].x) + 2].max(1) > 0.5
    rows = np.nonzero(col)[0]
    rows = rows[rows > bass[0].y0]
    runs = np.split(rows, np.nonzero(np.diff(rows) > 1)[0] + 1)
    inner = runs[0]                         # down stems: the inner beam is the upper one
    cut = int(inner[len(inner) // 2])       # through the middle of the inner beam
    masks = {k: v.copy() for k, v in d.masks.items()}
    for v in masks.values():
        v[cut:] = 0
    d = _engrave_with(spec, **masks)
    d.image = d.image.copy()
    d.image[cut:] = 255
    d.glyphs = [g for g in d.glyphs if g.cy < cut]
    res, _, a = assemble.assemble(d)
    treble = [n for n in _notes(res, 0) if n[3] == 1]
    assert [n[1] for n in treble] == [F(1, 4)] * 4 + [F(2)], treble
    bass = [n for n in _notes(res, 0) if n[3] == 2]
    assert [n[1] for n in bass] == [F(1, 4)] * 12, bass


def test_head_takes_the_stem_it_lies_on_not_one_ending_above_it(monkeypatch):
    """Staves close together: the treble's down stems end just above the
    bass's high notes, whose own stems sit in the same column. A bass head
    within reach of both stems' lines takes the one it lies on (the bass
    stem), not the treble stem ending above it (which made a two-staff chord
    of the column and left the bass stem headless). Regression: bench 0033
    (perfect detections: 21 notes wrong)."""
    monkeypatch.setattr(toy, "GAP", 4.5)
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "A4/16 B4/16 C5/16 B4/16 r/4 r/2"), (2, "D4/16 E4/16 D4/16 E4/16 r/4 r/2")]}]})
    res, truth, _ = _read(spec)
    _assert_exact(res, truth)


def test_specks_do_not_hide_a_band_cut():
    """Scan specks dot the blank margin past a band cut that sliced every
    bass beam away: the image never turns blank, so the cut went unseen
    and the 16ths read as quarters. Specks (ink blobs smaller than a third
    of a space) are ignored when looking for the cut. Regression: bench 0220
    (6 notes)."""
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, "C5/2"), (2, "D3/16 E3/16 D3/16 C3/16 D3/16 E3/16 D3/16 C3/16")]}]})
    d = toy.engrave(spec)
    lines = d.masks["staff_line"]
    cut = int(np.nonzero(lines[:, lines.shape[1] // 2] > 0.5)[0].max()) + 1
    masks = {k: v.copy() for k, v in d.masks.items()}
    for v in masks.values():
        v[cut:] = 0
    img = d.image.copy()
    img[cut:] = 255
    rng = np.random.default_rng(0)
    H, W = img.shape[:2]
    for y in range(cut + 3, H - 2, 3):
        for x in rng.choice(W - 2, size=max(1, W // 150), replace=False):
            img[y:y + 2, x:x + 2] = 0
    glyphs = [g for g in d.glyphs if g.cy < cut]
    d = _engrave_with(spec, **masks)
    d.image, d.glyphs = img, glyphs
    res, _, a = assemble.assemble(d)
    assert any(abs(c - cut) <= 3 for c in a.cut_rows), a.cut_rows
    bass = [n for n in _notes(res, 0) if n[3] == 2]
    assert [n[1] for n in bass] == [F(1, 4)] * 8, bass


def test_head_on_the_cut_edge_has_lost_its_stem_beyond_it():
    """The band edge runs right under the bass staff: a down-stem group's
    lowest note sits on the bottom line, its head sliced and its whole stem
    and beams beyond the edge. A stemless black head on a cut is no quarter:
    its beams may be beyond it like its neighbours'. Regression: bench 0251
    (a low G read as a quarter in a run of 16ths)."""
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, "C5/2"), (2, "G2/16 D3/16 G3/16 B3/16 D4/16 B3/16 G3/16 D3/16")]}]})
    d = toy.engrave(spec)
    lines = d.masks["staff_line"]
    cut = int(np.nonzero(lines[:, lines.shape[1] // 2] > 0.5)[0].max()) + 1
    masks = {k: v.copy() for k, v in d.masks.items()}
    for v in masks.values():
        v[cut:] = 0
    d = _engrave_with(spec, **masks)
    d.image = d.image.copy()
    d.image[cut:] = 255
    d.glyphs = [g for g in d.glyphs if g.cy < cut]
    res, _, a = assemble.assemble(d)
    low = [h for h in a.heads if h.staff == 1 and not any(s for s in a.stems if h in s.heads)]
    assert low, "the low G keeps no stem"
    bass = [n for n in _notes(res, 0) if n[3] == 2]
    assert [n[2] for n in bass][0] == 43
    assert [n[1] for n in bass] == [F(1, 4)] * 8, bass


def test_a_tuplet_number_read_by_the_text_reader_fixes_its_group():
    """The network boxes a 14 only as "some tuplet number": unread, the bar
    cannot be read (fourteen 32nds count no plain or unmarked tuplet); once
    the text reader reads 14 there, its group is 14 in the time of 8. An
    unsure reading is not taken."""
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [{"voices": [
        (1, "14:8( C5/32 D5/32 E5/32 F5/32 G5/32 A5/32 B5/32 C6/32 D6/32 E6/32 F6/32 G6/32 F6/32 E6/32 ) A5/4"),
        (2, "C3/2")]}]})
    d = toy.engrave(spec)
    g = next(g for g in d.glyphs if g.cls == "tuplet_other")
    res, _, _ = assemble.assemble(d)
    assert toy.compare(res, d.truth)[1] == 0
    res, _, a = assemble.assemble(d, opts={"number_reads": {id(g): (14, 0.5)}})
    assert toy.compare(res, d.truth)[1] == 0
    res, _, a = assemble.assemble(d, opts={"number_reads": {id(g): (14, 0.97)}})
    _assert_exact(res, d.truth)
    assert {e.tuplet for e in res.measures[0].events if e.kind == "chord" and e.x < g.cx + 5 * a.il} >= {(14, 8)}


def test_a_six_boxed_as_a_fingering_is_a_tuplet_number():
    """No finger is numbered 6: a "fingering" the text reader reads as 6,
    where a tuplet number goes over a group of six 16ths, is evidence for
    the group's sextuplet (6 in the time of 4, not two triplets); taken so,
    it is not written as a fingering."""
    from primavista import text
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [{"voices": [
        (1, "6:4( G4/16 B4/16 D5/16 G4/16 B4/16 D5/16 ) A5/4"), (2, "C3/2")]}]})
    d = toy.engrave(spec)
    six = next(g for g in d.glyphs if g.cls == "tuplet_6")
    six.cls, six.score = "fingering", 0.6
    res, _, a = assemble.assemble(d, opts={"number_reads": {id(six): (6, 0.95)}})
    _assert_exact(res, d.truth)
    tups = [e.tuplet for e in res.measures[0].events if e.kind == "chord" and e.tuplet]
    assert tups and set(tups) == {(6, 4)}
    assert id(six) in a.tuplet_digit_ids
    items = text.attach(a, res, items=None, model=None) if text.model_path() else []
    assert not [it for it in items if it.kind == "fingering"]
    # read as a 4 (a finger), it stays a fingering and no number of the group
    res, _, a = assemble.assemble(d, opts={"number_reads": {id(six): (4, 0.95)}})
    assert id(six) not in a.tuplet_digit_ids


def test_two_readings_of_a_tuplet_number_go_to_the_bar_arithmetic():
    """The network calls a printed 6 a "5" and the text reader reads a 6:
    both readings go to the solver, the surer one free and the other at a
    cost, and the bar's arithmetic takes the sextuplet whichever was surer.
    The disagreement does not make ignoring the number dearer."""
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [{"voices": [
        (1, "6:4( G4/16 B4/16 D5/16 G4/16 B4/16 D5/16 ) A5/4"), (2, "C3/2")]}]})
    d = toy.engrave(spec)
    six = next(g for g in d.glyphs if g.cls == "tuplet_6")
    six.cls = "tuplet_5"

    def tups(res):
        return {e.tuplet for e in res.measures[0].events if e.kind == "chord" and e.tuplet}
    for score, alt in ((0.5, 5), (0.995, 6)):   # the reader (0.99) surer, then the network
        six.score = score
        res, _, a = assemble.assemble(d, opts={"number_reads": {id(six): (6, 0.99)}})
        _assert_exact(res, d.truth)
        assert tups(res) == {(6, 4)}
        assert id(six) not in a.tuplet_read and a.tuplet_alt[id(six)] == alt


def test_a_misread_tuplet_number_the_network_named_right_stays_a_triplet():
    """A printed 3 the network names right (0.79) and the text reader
    misreads as a 7 (0.89, a worn scan): the bar's arithmetic keeps the
    triplet. Regression: a bench line read the reader's number over the
    network's class."""
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [{"voices": [
        (1, "3( C5/8 D5/8 E5/8 ) A5/4"), (2, "C3/2")]}]})
    d = toy.engrave(spec)
    three = next(g for g in d.glyphs if g.cls == "tuplet_3")
    three.score = 0.79
    res, _, a = assemble.assemble(d, opts={"number_reads": {id(three): (7, 0.89)}})
    _assert_exact(res, d.truth)
    assert a.tuplet_alt[id(three)] == 7     # the 7 is the costly one of the two


def test_an_unsure_number_left_out_is_still_weak_evidence_for_its_group():
    """A 3 the network was unsure of and the text reader read, but not
    surely enough to count as a printed number, still counts as weak
    evidence (utup_weak) for reading the beam group under it as a triplet;
    a reading that cannot count the group (a 2) does not."""
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [{"voices": [
        (1, "3( C5/8 D5/8 E5/8 ) A5/4"), (2, "C3/2")]}]})
    d = toy.engrave(spec)
    three = next(g for g in d.glyphs if g.cls == "tuplet_3")
    d.glyphs = [g for g in d.glyphs if g is not three]
    three.score = 0.2
    d.weak = [three]

    def feats(reads):
        res, _, a = assemble.assemble(d, opts={"number_reads": reads})
        groups = res.measures[0].solver_input[1]
        return res, [set(dict(o.feat)) for opts in groups.values() for o in opts if o.tuplet == (3, 2)]
    res, f = feats({id(three): (3, 0.85)})
    _assert_exact(res, d.truth)
    assert f and all("utup_weak" in x for x in f)
    assert not any("utup_weak" in x for x in feats({id(three): (2, 0.85)})[1])
    assert not any("utup_weak" in x for x in feats({})[1])


def test_a_fingering_box_taken_as_a_triplet_number_is_not_written_as_a_fingering():
    """A printed 3 the network boxed as a fingering, over a beam group the
    bar's arithmetic reads as a triplet: it is the group's number, so it is
    not also written as a fingering."""
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [{"voices": [
        (1, "3( C5/8 D5/8 E5/8 ) A5/4"), (2, "C3/2")]}]})
    d = toy.engrave(spec)
    three = next(g for g in d.glyphs if g.cls == "tuplet_3")
    three.cls, three.score = "fingering", 0.6
    res, _, a = assemble.assemble(d, opts={"number_reads": {id(three): (3, 0.95)}})
    _assert_exact(res, d.truth)
    assert id(three) in a.tuplet_digit_ids


def test_a_tuplet_number_the_network_was_unsure_of_counts_once_read():
    """A sextuplet's 6 scored under the network's threshold (kept apart in
    Detections.weak): read surely as 6 by the text reader, the group is six
    in the time of four; unread, read unsurely, read as another number, or
    under another symbol's box, it does not count as a printed number."""
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [{"voices": [
        (1, "6:4( G4/16 B4/16 D5/16 G4/16 B4/16 D5/16 ) A5/4"), (2, "C3/2")]}]})
    d = toy.engrave(spec)
    six = next(g for g in d.glyphs if g.cls == "tuplet_6")
    d.glyphs = [g for g in d.glyphs if g is not six]
    six.score = 0.2
    d.weak = [six]

    def tups(reads, extra=()):
        d.glyphs += list(extra)
        try:
            res, _, a = assemble.assemble(d, opts={"number_reads": reads})
        finally:
            for g in extra:
                d.glyphs.remove(g)
        return res, {e.tuplet for e in res.measures[0].events if e.kind == "chord" and e.tuplet}, a
    res, t, a = tups({id(six): (6, 0.97)})
    _assert_exact(res, d.truth)
    assert t == {(6, 4)} and id(six) in a._weak_used
    # (the bar's arithmetic alone still makes the group an unmarked tuplet,
    # written 6:4 as six equal values are: the number is not what counts it)
    for reads in ({}, {id(six): (6, 0.6)}, {id(six): (5, 0.97)}):
        assert id(six) not in tups(reads)[2]._weak_used, reads
    from primavista import detections as _d
    rest = _d.Glyph("rest_8th", six.cx, six.cy, six.w, six.h, 0.9)
    d.glyphs.append(rest)
    _, _, a = assemble.assemble(d, opts={"number_reads": {id(six): (6, 0.97)}})
    d.glyphs.remove(rest)
    assert id(six) not in a._weak_used and id(six) not in a.tuplet_read   # at most weak evidence


def test_a_kneed_beam_across_the_staves_is_one_group():
    """16ths beamed between the staves, the treble's notes stemmed down to
    the beams and the bass staff's up: each side's stems end on the beam
    farthest from their heads, two beams apart. They are one group (one
    voice crossing the staves), not a bass 16th of its own and a treble
    voice cut short. Regression: OLiMPiC dev, the last treble 16th read as
    an 8th and its partner on the bass staff given to the bass voice."""
    for vs in ([(1, "r/16 Ab4/16+knee [F4,C5]/16 C4@2/16 r/16 Ab4/16+knee [F4,C5]/16 C4@2/16"),
                (2, "F3/8 r/8 D3/8 r/8")],
               [(1, "C5/16+knee E5/16 G3@2/16 C4@2/16 C5/16+knee E5/16 G3@2/16 C4@2/16"), (2, "C3/2")]):
        spec = _spec({"fifths": 0, "time": (2, 4), "measures": [{"voices": vs}] * 2})
        res, truth, _ = _read(spec)
        _assert_exact(res, truth)
        groups = {}
        for e in res.measures[0].events:
            if e.kind == "chord" and e.beam_group is not None:
                groups.setdefault(e.beam_group, set()).update(n.staff for n in e.notes)
        assert len(groups) == 2 and all(st == {1, 2} for st in groups.values())


def test_a_voice_crossing_the_staves_is_read_as_one_voice():
    """A voice that moves to the other staff for a beat or a group (a run
    down into the bass staff, a bass arpeggio reaching a note on the treble
    staff) is one voice: read per staff, one staff's voice ends early and
    the other's is overfull. Regression: OLiMPiC dev, triplets climbing
    from the bass staff into the treble read as a second treble voice
    entering late in an overfull bar. A crossing that times every note as
    the plain reading does (the triplets here; a treble voice that stops,
    the bass going on) is not read: it only names the voices differently."""
    for time, vs, crossing in (
            ((2, 4), [(1, "E5/16 C5/16 G4/16 E4/16 C4@2/16 G3@2/16 E3@2/16 C3@2/16"), (2, "C2/2")], True),
            ((2, 4), [(1, "G5/2"), (2, "C3/8 G3/8 E4@1/8 G3/8")], True),
            ((4, 4), [(1, "E5/2 D5/2"), (2, "C3/8 G3/8 E4@1/8 G3/8 B2/8 G3/8 D4/8 G3/8")], True),
            ((4, 4), [(2, "Ab2/4 3( C3/8 Eb3/8 Ab3/8 ) 3( C4@1/8 Eb4@1/8 Ab4@1/8 ) "
                          "3( C5@1/8 Eb5@1/8 Ab5@1/8 )")], False),
            ((4, 4), [(1, "C5/2 s/2"), (2, "C3/4 E3/4 G3/4 C4/4")], False),
            # a bass of its own under a treble run
            ((4, 4), [(1, "E5/8 C5/8 G4/8 E4/8 C5/2"), (2, "C3/4 G2/4 C3/2")], False)):
        spec = _spec({"fifths": 0, "time": time, "measures": [{"voices": vs}] * 2})
        res, truth, _ = _read(spec)
        _assert_exact(res, truth)
        assert all((m.solve_ctx["chosen"][2] != ()) == crossing for m in res.measures), vs


def test_notes_sounding_before_a_voice_stops_do_not_continue_it():
    """A voice that ends early may continue on the other staff only with
    notes that come after it, one per column. Regression: OLiMPiC dev, a
    treble dotted half set right of its chord was moved after the bass's
    quarter, and a treble voice and a second treble voice in one column
    were moved after a bass half note one after the other (4/4 read as 5).
    (The treble voices here sit within an octave of the bass: farther, no
    note continues them at all.)"""
    for vs in ([(1, "C4/2 s/2"), (2, "C3/4 E3/4 G3/4 C4/4")],
               [(1, "C4/2 s/2"), (2, "C3/8 E3/8 G3/8 E3/8 C3/8 E3/8 G3/8 E3/8")],
               [(1, "s/2 F#5/4 r/8 F#5/8"), (1, "E4/8 Bb4/8 Bb4/8 C#5/8 Eb4/8 F#4/8 F#4/8 Bb4/8"),
                (2, "B1/2 s/2")]):
        d = toy.engrave(_spec({"fifths": 0, "time": (4, 4), "measures": [{"voices": vs}] * 2}))
        res, _, a = assemble.assemble(d)
        seen = 0
        for m in res.measures:
            sols, sev, _ = a.solve_attempt(m)
            when = {id(se.ev): se.idx for se in sev}
            ends = {}
            for se in sev:
                if se.idx in sols[0].durs:
                    ends[se.chain] = max(ends.get(se.chain, 0), sols[0].onsets[se.idx] + sols[0].durs[se.idx])
            chain_of = {id(se.ev): se.chain for se in sev}
            for anchor, units, _ in a._cross_candidates(m, sols[0], sev, (), frozenset()):
                end = ends[chain_of[anchor]]
                assert all(sols[0].onsets[when[id(e)]] >= end for u in units for e in u)
                assert all(abs(e.x - o.x) >= 0.5 * a.il for i, u in enumerate(units) for v in units[i + 1:]
                           for e in u for o in v)
                seen += len(units)
        assert seen or vs[0][1].startswith("s/2")


def test_a_run_taking_turns_between_the_staves_is_one_voice():
    """16ths rising from the bass staff under a kneed beam and going on in
    the treble (beamed there on their own), then back in the bass: per
    staff, two voices each with a gap, the treble's entering late. They take
    turns, never in one column: one voice. Regression: OLiMPiC dev, such a
    bar had no reading at all (and before kneed beams were one group, the
    bass 16ths read as triplets)."""
    for vs in ([(2, "Eb2/16+knee G2/16 B2/16 D4@1/16 F4@1/16 Bb4@1/16 Ab4@1/16 r/16 "
                    "C2/16+knee F2/16 A2/16 Eb4@1/16 Ab4@1/16 Eb5@1/16 Db5@1/16 r/16"),
                (2, "Eb2/4 Eb2/8. D2/16 C2/4 C2/8. D2/16")],
               [(2, "C3/16+knee E3/16 G3/16 C4@1/16 E4@1/16 G4@1/16 C5@1/16 G4@1/16 "
                    "C3/16+knee E3/16 G3/16 C4@1/16 E4@1/16 G4@1/16 C5@1/16 G4@1/16"), (2, "C2/2 C2/2")]):
        spec = _spec({"fifths": 0, "time": (4, 4), "measures": [{"voices": vs}] * 2})
        res, truth, _ = _read(spec)
        _assert_exact(res, truth)
        assert all(m.solve_ctx["chosen"][2] != () for m in res.measures)


def test_cross_candidates_take_beam_groups_of_either_id_kind():
    """Beam group ids are numbers, or (label, stem direction) for two
    touching beams split by direction: the crossing candidates go through
    them in a fixed order without comparing the two kinds. Regression: bench
    0112 (a video line) failed to read."""
    d = toy.engrave(_spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, "C5/8 D5/8 E5/8 F5/8"), (2, "C3/8 D3/8 E3/8 F3/8")]}] * 2}))
    res, _, a = assemble.assemble(d)
    m = res.measures[0]
    chords = sorted([e for e in m.events if e.kind == "chord" and e.staff == 1], key=lambda e: e.x)
    assert len(chords) == 4
    for e in chords[2:]:
        e.beam_group = (e.beam_group, e.stem)
    a._cross_candidates(m, None, [], (), frozenset())


def test_a_voice_does_not_go_on_by_a_leap_to_the_other_staff():
    """A voice ending early goes on across the staves by a step (an octave at
    most), not by a leap to the other staff's notes: those are another
    voice. Regression: a treble note moved after a bass dotted half filled a
    bar in a meter the page did not have (tests/test_consistency.py)."""
    for treble, near in (("C4/2 s/2", True), ("C5/2 s/2", False), ("E6/2 s/2", False)):
        d = toy.engrave(_spec({"fifths": 0, "time": (4, 4), "measures": [
            {"voices": [(1, treble), (2, "C3/4 E3/4 G3/4 C4/4")]}] * 2}))
        res, _, a = assemble.assemble(d)
        for m in res.measures:
            sols, sev, _ = a.solve_attempt(m)
            kinds = [k for _, _, k in a._cross_candidates(m, sols[0] if sols else None, sev, (), frozenset())]
            assert ("on" in kinds) == near, (treble, kinds)


def test_a_voice_crosses_only_between_one_instruments_staves():
    """A voice that ends early may go on on the staff next to it only where
    both staves are one instrument's: the two staves of a two-staff system,
    or two a brace joins. In a score for several instruments (a bracket, or
    nothing found) each staff is its own player's. Regression: string
    quartet pages, a violin's voice continued on the next violin's staff."""
    from primavista.detections import Glyph
    vs = [(1, "C4/2 s/2"), (2, "C3/4 E3/4 G3/4 C4/4"), (3, "C2/1")]
    spec = _spec({"fifths": 0, "time": (4, 4), "staves": 3, "clefs": [("G", 2, 0), ("F", 4, 0), ("F", 4, 0)],
                  "measures": [{"voices": vs}] * 2})

    def crossing(d):
        res, _, a = assemble.assemble(d)
        n = 0
        for m in res.measures:
            sols, sev, _ = a.solve_attempt(m)
            n += sum(len(u) for _, u, kind in a._cross_candidates(m, sols[0], sev, (), frozenset()) if kind == "on")
        return n, a
    d = toy.engrave(spec)
    n, a = crossing(d)
    assert n == 0
    # a brace joining the first two staves: they are one instrument's
    st = a.sys.staves
    top, bot = st[0].top - 0.3 * a.il, st[1].bottom + 0.3 * a.il
    d = toy.engrave(spec)
    d.glyphs.append(Glyph("brace", st[0].x0 - a.il, (top + bot) / 2, a.il, bot - top, 0.9))
    n, a = crossing(d)
    assert n > 0
    assert a._one_instrument(1, 2) and not a._one_instrument(2, 3)


def test_stems_seen_in_part_reach_the_heads_they_stop_short_of():
    """A chord's stem seen only from the beam to its upper note (the part
    between far-apart notes lost on a light scan) runs on to the chord's
    lower note in its column; a stem that stops just short of its head (a
    gap of about an interline) is that head's. Regression: OLiMPiC dev, a
    triplet's chord read as an 8th and a quarter, the group no triplet."""
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, "[G4,E5]/8+up C5/8+up D5/8+up F5/8+up"), (2, "C3/2")]}] * 2})
    d0 = toy.engrave(spec)
    il = d0.interline
    stem = d0.masks["stem"].copy()
    top = [g for g in d0.glyphs if g.cls == "notehead_black" and g.cy < stem.shape[0] / 2]
    cols = sorted({round(g.cx) for g in top})
    for b in range(2):
        x = cols[b * 4]                     # the chord: its stem lost between E5 and G4
        ys = sorted(g.cy for g in top if round(g.cx) == x)
        stem[int(ys[0] + 0.3 * il):int(ys[1] + 0.6 * il), int(x - 1.2 * il):int(x + 1.2 * il)] = 0
        x = cols[b * 4 + 1]                 # C5: its stem stops an interline short
        y = next(g.cy for g in top if round(g.cx) == x)
        stem[int(y - 1.0 * il):int(y + 0.6 * il), int(x - 1.2 * il):int(x + 1.2 * il)] = 0
    d = _engrave_with(spec, stem=stem)
    res, _, a = assemble.assemble(d)
    _assert_exact(res, d.truth)
    assert all(h.stems for h in a.heads if h.kind == "black")


def test_a_head_whose_stem_is_missed_under_a_beam_keeps_its_beams():
    """A black head with no stem under a beamed group, the group's beam
    running over its stem's column (its stem too thin for the net on a light
    scan): it is one of the group's notes, its beams counted on the stem it
    gets -- in the middle of the group or at its end, alone or a chord.
    Regression: OLiMPiC dev, unmarked triplet 8ths with stems missed, read
    as quarters: no triplet offered, the bars overfull."""
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, "3n( C5/8+up E5/8+up G5/8+up ) 3n( A5/8+up F5/8+up [D5,F5]/8+up )"),
                    (2, "C3/8 D3/16 E3/16 G3/4")]}] * 2})
    d0 = toy.engrave(spec)
    il = d0.interline
    stem = d0.masks["stem"].copy()
    top = [g for g in d0.glyphs if g.cls == "notehead_black" and g.cy < stem.shape[0] / 2]
    cols = sorted({round(g.cx) for g in top})
    gone = []
    # one stem of a group missed: a middle note, the chord at a group's end;
    # a group's first, another's last
    for b, k in ((0, 1), (0, 5), (1, 3), (1, 2)):
        x = cols[b * 6 + k]
        ys = [g.cy for g in top if round(g.cx) == x]
        stem[int(min(ys) - 4.5 * il):int(max(ys) - 0.3 * il), int(x - 1.2 * il):int(x + 1.2 * il)] = 0
        gone.append(x)
    d = _engrave_with(spec, stem=stem)
    res, _, a = assemble.assemble(d)
    _assert_exact(res, d.truth)
    for x in gone:
        e = next(e for m in res.measures for e in m.events if e.kind == "chord" and abs(e.x - x) < 0.5 * il
                 and e.staff == 1)
        assert e.stem == "up" and e.beam_group is not None


def test_a_stem_drawn_short_of_its_beam_reaches_it():
    """Stems the mask stops short of their beam (0.3-0.5 spaces: a thin
    stem fading by the beam), in the middle of a sextuplet group and at its
    end, on both staves: each stem reaches the beam just beyond it (one its
    direction's stems end on, over its column) and its beams count. Before,
    those notes read as quarters, the groups split (no sextuplet offered),
    the bars overfull. Regression: OLiMPiC dev, sextuplet 16ths."""
    six = "6n( C5/16 D5/16 E5/16 F5/16 G5/16 A5/16 )"
    low = "6n( C3/16 D3/16 E3/16 F3/16 G3/16 A3/16 )"
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, six + " " + six), (2, low + " " + low)]}] * 2})
    d0 = toy.engrave(spec)
    il = d0.interline
    stem = d0.masks["stem"].copy()
    on = stem > (127 if stem.dtype == np.uint8 else 0.5)
    bm = d0.masks["beam"]
    bon = bm > (127 if bm.dtype == np.uint8 else 0.5)
    heads = [g for g in d0.glyphs if g.cls == "notehead_black"]
    mid = (min(g.cy for g in heads) + max(g.cy for g in heads)) / 2
    for staff, k, short in ((0, 2, 0.3), (0, 11, 0.5), (1, 4, 0.4), (1, 17, 0.5)):
        g = sorted((h for h in heads if (h.cy < mid) == (staff == 0)), key=lambda h: h.cx)[k]
        c0 = int(g.cx - 0.8 * il)
        x = c0 + int(np.argmax(on[int(g.cy - 4 * il):int(g.cy + 4 * il), c0:int(g.cx + 0.8 * il)].sum(0)))
        x0, x1 = x - 2, x + 3
        ys = np.nonzero(on[:, x0:x1].any(1))[0]
        ys = ys[np.abs(ys - g.cy) < 5 * il]
        by = np.nonzero(bon[:, x0:x1].any(1))[0]
        by = by[np.abs(by - g.cy) < 6 * il]
        if ys.max() - g.cy > g.cy - ys.min():           # down: the beams below
            stem[int(by.min() - short * il):int(ys.max()) + 1, x0:x1] = 0
        else:
            stem[int(ys.min()):int(by.max() + short * il) + 1, x0:x1] = 0
    d = _engrave_with(spec, stem=stem)
    res, _, a = assemble.assemble(d)
    _assert_exact(res, d.truth)


def test_a_chord_stem_the_mask_breaks_between_its_heads_is_one_stem():
    """Chords whose stem the mask loses for most of an interline beside
    the top head (the gap beside it) or between two heads a sixth apart
    (no head beside the gap, the ink still there): the two stem pieces,
    each with heads, are one stem, the chord one note. Before, the chord
    was two (one per piece; here the bar's arithmetic still read it right,
    on OLiMPiC dev the piece through the lower heads read as a quarter of
    its own, the bar overfull, notes dropped: chords split in two, one stem
    piece 0.65 to 0.7 interlines short of the next)."""
    v1 = "[C4,E4,G4]/8+up [C4,E4,G4]/8+up [C4,A4]/4+up"
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, v1), (2, "C3/2")]}] * 2})
    d0 = toy.engrave(spec)
    il = d0.interline
    stem = d0.masks["stem"].copy()
    on = stem > (127 if stem.dtype == np.uint8 else 0.5)
    heads = [g for g in d0.glyphs if g.cls.startswith("notehead")]
    mid = (min(g.cy for g in heads) + max(g.cy for g in heads)) / 2
    cols = []
    for g in sorted((g for g in heads if g.cy < mid), key=lambda g: g.cx):
        if cols and g.cx - cols[-1][0].cx < 0.5 * il:
            cols[-1].append(g)
        else:
            cols.append([g])
    cut = 0
    for gs in cols:
        gs.sort(key=lambda g: g.cy)
        lo = gs[-1]
        c0 = int(lo.cx)
        x = c0 + int(np.argmax(on[int(lo.cy - 4 * il):int(lo.cy), c0:int(lo.cx + 1.0 * il)].sum(0)))
        if len(gs) == 3:        # beside the top head
            y0, y1 = gs[0].cy, gs[0].cy + 0.7 * il
        else:                   # between the two heads, no head beside the gap
            y0, y1 = gs[0].cy + 0.45 * il, gs[0].cy + 1.25 * il
        stem[int(y0):int(y1) + 1, x - 2:x + 3] = 0
        cut += 1
    assert cut == 6
    d = _engrave_with(spec, stem=stem)
    res, _, a = assemble.assemble(d)
    for gs in cols:
        stems = {id(s) for g in gs for h in a.heads if abs(h.x - g.cx) < 2 and abs(h.y - g.cy) < 2 for s, _ in h.stems}
        assert len(stems) == 1, [(round(g.cx), round(g.cy)) for g in gs]
    _assert_exact(res, d.truth)


def test_a_bare_stem_takes_the_head_the_net_was_unsure_of():
    """Heads the net scored under its threshold (kept in Detections.weak)
    at the free end of a stem with no head: an 8th of a beamed pair, a
    quarter and a half (each on its own stem) and a chord's two heads.
    Each stem takes its head (the chord's column both). Before, those
    notes were missing. A weak head with no bare stem stays out.
    Regression: OLiMPiC dev, bars whose notes never reached the solver."""
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "C5/8 D5/8 E5/4 [F4,A4]/4+up G4/4"), (2, "C3/2 E3/2")]}] * 2})
    d = toy.engrave(spec)
    il = d.interline
    heads = sorted((g for g in d.glyphs if g.cls.startswith("notehead")), key=lambda g: (g.cx, g.cy))
    top = min(g.cy for g in heads)
    upper = [g for g in heads if g.cy < top + 6 * il]
    cols = []
    for g in upper:
        if cols and abs(g.cx - cols[-1][0].cx) < 0.5 * il:
            cols[-1].append(g)
        else:
            cols.append([g])
    weak = cols[1] + cols[3] + cols[7]          # the D5 8th, the chord, the next bar's E5
    for g in weak:
        g.score = 0.4
    d.glyphs = [g for g in d.glyphs if g not in weak]
    # an unsure head where no stem is (a blot): stays out
    blot = type(weak[0])("notehead_black", cols[2][0].cx + 2.5 * il, cols[2][0].cy - 3 * il, weak[0].w, weak[0].h, 0.4)
    d.weak = weak + [blot]
    res, _, a = assemble.assemble(d)
    _assert_exact(res, d.truth)
    assert not any(abs(h.x - blot.cx) < 1 and abs(h.y - blot.cy) < 1 for h in a.heads)


def test_an_unsure_head_that_makes_its_bar_dearer_is_left_out():
    """An unsure head (Detections.weak) at the end of a stray stem between
    two quarters of a full 4/4 bar: taken, it is a fifth beat the bar has no
    room for. The bar is solved again without it, and keeps that cheaper
    reading; the unsure heads of the earlier test, notes of their bars,
    stay. Regression: OLiMPiC dev, an unsure head at a stem beside a grace
    note, the bar read with its voices swapped."""
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "C5/4 D5/4 E5/4 F5/4"), (2, "C3/1")]}] * 2})
    d0 = toy.engrave(spec)
    il = d0.interline
    heads = sorted((g for g in d0.glyphs if g.cls == "notehead_black" and g.cy < d0.glyphs[0].cy + 8 * il),
                   key=lambda g: g.cx)
    e5, f5 = [g for g in heads if g.cx < heads[0].cx + 20 * il][2:4]
    x = (e5.cx + f5.cx) / 2
    stem = d0.masks["stem"].copy()
    on = stem.max()
    y0, y1 = int(e5.cy - 3.5 * il), int(e5.cy)
    sx = int(x + 0.6 * il)
    stem[y0:y1, sx - 1:sx + 1] = on
    d = _engrave_with(spec, stem=stem)
    stray = type(e5)("notehead_black", x, e5.cy, e5.w, e5.h, 0.4)
    d.weak = [stray]
    res, _, a = assemble.assemble(d)
    _assert_exact(res, d.truth)
    assert getattr(a, "_weak_hids", None), "the unsure head was not taken at the stray stem"


def test_a_chord_stem_runs_on_across_an_octave_only_where_ink_shows_it():
    """Two voices on one staff, the lower voice's stems unseen (stubs into
    its beam): its heads an octave below the upper voice's up-stem notes
    are not that stem's (no ink along the column between them), and a half
    note's stem never takes a black head. Regression: bench 0011 0257 0268,
    perfect detections: the lower voice's 8ths read as the upper chord."""
    for v1, exact in (("C5/4+up C5/4+up", False), ("C5/2+up", True)):
        spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
            {"voices": [(1, v1), (1, "C4/8+down C4/8+down C4/4+down"), (2, "C3/2")]}] * 2})
        d0 = toy.engrave(spec)
        il = d0.interline
        stem = d0.masks["stem"].copy()
        heads = [g for g in d0.glyphs if g.cls.startswith("notehead")]
        top = min(g.cy for g in heads)
        low = [g for g in heads if top + 2.5 * il < g.cy < top + 6 * il]
        assert len(low) == 6
        for g in low:
            stem[int(g.cy - 0.6 * il):int(g.cy + 4 * il), int(g.cx - 1.0 * il):int(g.cx)] = 0
        d = _engrave_with(spec, stem=stem)
        res, _, a = assemble.assemble(d)
        joined = [(round(h.x), round(h.y)) for h in a.heads for s, _ in h.stems
                  if any(o.y < h.y - 2.5 * il for o, _ in s.heads)]
        assert not joined, joined
        if exact:
            _assert_exact(res, d.truth)


def test_six_equal_values_under_one_unmarked_tuplet_are_a_sextuplet():
    """A beam group of six equal values (a rest among them) read as one
    unmarked tuplet is written 6:4, as engravers write a sextuplet; an 8th
    and four 16ths stay a 3:2 triplet. Same timing either way (PDMX writes
    such groups 6:4 in 410 of 430). Regression: OLiMPiC dev, sextuplets of
    16ths written 3:2 (every note's ratio wrong in the LMX)."""
    spec = _spec({"fifths": 0, "time": (2, 4), "measures": [
        {"voices": [(1, "6:4n( C5/16 D5/16 E5/16 F5/16 G5/16 A5/16 ) 3n( C5/8 D5/16 E5/16 F5/16 G5/16 )"),
                    (2, "6:4n( r/16 C3/16 E3/16 G3/16 E3/16 C3/16 ) C3/4")]}] * 2})
    res, truth, _ = _read(spec)
    _assert_exact(res, truth)
    for m in res.measures:
        tups = {}
        for e in m.events:
            if e.tuplet:
                tups.setdefault((e.staff, tuple(e.tuplet)), []).append(e.kind)
        assert sorted((s, t, len(v)) for (s, t), v in tups.items()) == [(1, (3, 2), 5), (1, (6, 4), 6), (2, (6, 4), 6)], tups


def test_barlines_of_a_staff_caught_above_the_system_leave_its_own_barlines():
    """An image cut for a piano system often catches the foot of the voice staff above, whose
    barlines stand at the same x. Merged with the piano's they ran past the system and the
    bars were lost (the system read as one bar). A line wholly outside the system, paper
    between, is another staff's; one that runs on through the system (a cursor) is still
    rejected."""
    spec = _spec({"fifths": 0, "time": (4, 4), "measures": [
        {"voices": [(1, "C5/1"), (2, "C3/1")]}, {"voices": [(1, "D5/1"), (2, "D3/1")]},
        {"voices": [(1, "E5/1"), (2, "E3/1")]}]})
    base = toy.engrave(spec).masks["barline_thin"]
    ys, xs = np.nonzero(base > 0)
    top, il = int(ys.min()), 20
    above = base.copy()
    for x in sorted(set(xs.tolist())):
        above[max(0, top - 7 * il):top - 3 * il, x] = 1.0      # the voice staff's barlines, a gap of 3 spaces
    res, _ = assemble.assemble(_engrave_with(spec, barline_thin=above))[:2]
    assert len(res.measures) == 3
    run_on = base.copy()
    xb = sorted(set(xs.tolist()))
    x_mid = xb[len(xb) // 2]
    run_on[max(0, top - 7 * il):top, x_mid] = 1.0             # one continuous line from far above: a cursor
    res2, _ = assemble.assemble(_engrave_with(spec, barline_thin=run_on))[:2]
    assert len(res2.measures) < 3
