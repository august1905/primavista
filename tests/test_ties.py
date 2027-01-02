"""Ties broken the same way every run, and ties written as the page has
them.

A tie broken by the order of a set of strings changes from run to run
(Python seeds string hashing per process): the same image read two ways.
Regression: OLiMPiC dev, a system whose first bar read two ways by run."""
import os
import sys
import types
from fractions import Fraction as F

import pytest

from primavista import assemble, toy
from primavista.model import Cand, Event, Note

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
import musicxml_events as events  # noqa: E402

G, Fc = ("G", 2, 0), ("F", 4, 0)


def _two_staff(measures, time=(3, 4), print_time=False):
    return {"staves": 2, "clefs": [G, Fc], "fifths": 0, "time": time, "print_time": print_time,
            "measures": measures}


def _chord_relabelled(bar, relabel, score_new, score_other):
    """The first chord of `bar` (two heads) with its lower head read as
    `relabel` at score_new, the other at score_other: its first candidate."""
    spec = _two_staff([{"voices": [(1, bar), (2, "C3/1")]}], time=(4, 4), print_time=True)
    d = toy.engrave(spec)
    first = sorted((g for g in d.glyphs if g.cls.startswith("notehead") and g.cy < 230), key=lambda g: g.cx)[:2]
    lo, hi = sorted(first, key=lambda g: -g.cy)
    lo.cls, lo.score, hi.score = relabel, score_new, score_other
    res, _, _ = assemble.assemble(d, state={})
    ev = sorted((e for e in res.measures[0].events if e.kind == "chord"), key=lambda e: e.x)
    return ev[0].cands[0].written


def test_a_chord_of_two_head_kinds_takes_the_surer_one():
    assert _chord_relabelled("[C5,E5]/4 D5/4 E5/4 F5/4", "notehead_half", 0.6, 0.95) == F(1)
    assert _chord_relabelled("[C5,E5]/2 D5/4 E5/4", "notehead_black", 0.6, 0.95) == F(2)


def test_a_beam_across_the_staves_takes_the_voice_of_its_own_staff_stems():
    # one chord stemmed one way on the group's own staff, one the other way
    # on the other staff: as many stems each way, so the stems on its own
    # staff tell which voice of that staff the group is
    spec = _two_staff([{"voices": [(1, "C5/4 D5/4 E5/4"), (2, "C3/2.")]}])
    _, _, a = assemble.assemble(toy.engrave(spec), state={})
    il = a.il
    for own, voice in (("up", "upper"), ("down", "lower")):
        other = "down" if own == "up" else "up"
        cross = [Event(kind="chord", staff=1, x=10 * il, stem=own, beam_group=7,
                       notes=[Note(staff=1, x=10 * il)], cands=[Cand(F(1, 2))]),
                 Event(kind="chord", staff=2, x=14 * il, stem=other, beam_group=7,
                       notes=[Note(staff=2, x=14 * il)], cands=[Cand(F(1, 2))])]
        a._voice_chains(types.SimpleNamespace(events=cross, nominal=None), force_split=(1,))
        names = {name for name, _, ch in a._chain_meta if any(o is e for o in ch for e in cross)}
        assert names == {voice}


# ----------------------------------------------------------------------------- writing
# A chord of which only one note is tied on (E4+G4, the E4 tied to an E4):
# MusicXML writes it as one chord with a tie on the tied note. The split
# into voices of their own is a compatibility option for readers that join
# ties chord by chord (music21's stripTies lengthens the whole chord).

def _partial_chord_tie():
    spec = _two_staff([{"voices": [(1, "[E4,G4]/2~ E4/4 C5/4"), (2, "C3/1")]}], time=(4, 4), print_time=True)
    res, _, _ = assemble.assemble(toy.engrave(spec), state={})
    return res


def _top_notes(root):
    return [(n.findtext("pitch/step") + n.findtext("pitch/octave"), n.findtext("voice"), n.find("chord") is not None,
             tuple(t.get("type") for t in n.findall("tie")))
            for n in root.iter("note") if n.findtext("staff") == "1"]


def test_a_chord_tied_on_one_of_its_notes_is_written_as_one_chord():
    from primavista import musicxml
    from primavista.export import midi
    root = musicxml.build(_partial_chord_tie())
    top = _top_notes(root)
    assert {v for _, v, _, _ in top} == {"1"}                      # no voice the page does not have
    first = {t[0]: t for t in top[:2]}
    assert first["E4"][3] == ("start",) and first["G4"][3] == ()     # one chord, the tie on E4 only
    assert sum(t[2] for t in top[:2]) == 1
    assert ("E4", "1", False, ("stop",)) in top[2:]
    notes = {(m, float(on), float(d)) for _, st, m, on, d in midi.read_notes(root)[0] if st == 1}
    assert notes == {(64, 0.0, 3.0), (67, 0.0, 2.0), (72, 3.0, 1.0)}   # ties joined note by note


def test_music21_reads_a_partly_tied_chord_as_written(tmp_path):
    music21 = pytest.importorskip("music21")
    from primavista import musicxml
    path = str(tmp_path / "tie.musicxml")
    musicxml.write(_partial_chord_tie(), path)
    part = music21.converter.parse(path).parts[0]
    chords = list(part.recurse().getElementsByClass("Chord"))
    assert len(chords) == 1 and chords[0].quarterLength == 2
    ties = {p.nameWithOctave: chords[0].getTie(p) for p in chords[0].pitches}
    assert ties["E4"] is not None and ties["E4"].type == "start" and ties["G4"] is None
    # the evaluator joins ties note by note: E4 sounds three quarters, G4 two
    top = events.read_chunk([path], 2)["measures"][0]["staves"][0]["events"]
    assert (0.0, 3.0, [64], False) in top and (0.0, 2.0, [67], False) in top


def test_splitting_partly_tied_chords_is_an_option():
    from primavista import musicxml
    root = musicxml.build(_partial_chord_tie(), split_partial_ties=True)
    top = _top_notes(root)
    tied = [t for t in top if t[0] == "E4" and t[3] == ("start",)]
    assert len(tied) == 1 and int(tied[0][1]) >= 1000                # in a voice of its own
    assert not any(t[2] for t in top)                               # no chord left
