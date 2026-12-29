"""train/real_attribution.py: a score-only truth matched to the reader's
notes by pitch order, and each bar's own notes read from MusicXML (ties not
joined, tuplets exact)."""
import os
import sys
from fractions import Fraction as F
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))

import real_attribution as ra  # noqa: E402


def _event(x, *midis):
    return NS(kind="chord", x=x, notes=[NS(midi=p, gid=object()) for p in midis])


def test_notes_match_by_pitch_order_only_when_counts_agree():
    e1, e2, e3 = _event(10, 60, 64), _event(20, 60), _event(30, 62)
    m = NS(solve_ctx={"solvable": [e3, e1, e2]})
    info = {"tuplet": False, "wdur": "4", "dots": 0, "chord": "0:0"}
    truth = [(0, 60, F(0), F(1), info), (0, 64, F(0), F(1), info), (0, 60, F(1), F(1), info),
             (0, 62, F(2), F(1), info), (0, 62, F(3), F(1), info)]   # two 62s in the truth, one read
    mt = ra.RealMatch()
    mt.add_bar(0, m, truth)
    assert mt.note_of(e1.notes[0].gid)["onset"] == "0" and mt.note_of(e2.notes[0].gid)["onset"] == "1"
    assert mt.note_of(e1.notes[1].gid)["dur"] == "1"
    assert mt.note_of(e3.notes[0].gid) is None          # ambiguous: left free


def test_bar_notes_keep_each_bars_own_values(tmp_path):
    import musicxml_events
    xml = ('<?xml version="1.0"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>P</part-name>'
           '</score-part></part-list><part id="P1">'
           '<measure number="1"><attributes><divisions>6</divisions><time><beats>2</beats><beat-type>4</beat-type>'
           '</time><clef><sign>G</sign><line>2</line></clef></attributes>'
           + "".join('<note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><type>eighth</type>'
                     '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes>'
                     '</time-modification></note>' for _ in range(3))
           + '<note><pitch><step>G</step><octave>4</octave></pitch><duration>6</duration><tie type="start"/>'
             '<type>quarter</type></note></measure>'
             '<measure number="2"><note><pitch><step>G</step><octave>4</octave></pitch><duration>12</duration>'
             '<tie type="stop"/><type>half</type></note></measure></part></score-partwise>')
    p = tmp_path / "t.musicxml"
    p.write_text(xml, encoding="utf-8")
    ms = musicxml_events.read_chunk([str(p)], 1)["measures"]
    b1 = ra.bar_notes(ms[0], True)
    assert [(mi, on, du) for _, mi, on, du, _ in b1] == [(72, F(0), F(1, 3)), (72, F(1, 3), F(1, 3)),
                                                         (72, F(2, 3), F(1, 3)), (67, F(1), F(1))]
    assert b1[0][4]["tuplet"] and b1[0][4]["wdur"] == "8" and not b1[3][4]["tuplet"]
    assert ra.bar_notes(ms[1]) == [(0, 67, F(0), F(2))]  # the tied-into note keeps its own bar's value


def test_pitch_diffs_pair_wrong_notes_by_onset():
    """Wrong pitches are paired with read notes at the same onset, nearest
    first, and classed: 1-2 semitones (accidental or key), 12 or 24 (clef or
    ottava), else a step (head or clef on the wrong line)."""
    t = [(60, 0, 1), (64, 0, 1), (67, 1, 1), (72, 2, 1)]
    p = [(61, 0, 1), (64, 0, 1), (55, 1, 1), (77, 2, 1)]
    assert ra.pitch_diffs(t, p) == {"semitone": 1, "octave": 1, "step": 1}


def test_pitch_diffs_tell_a_wrong_line_from_a_wrong_accidental():
    """With spelled steps, D4 read as E4 (2 semitones) is a head on the wrong
    line, F4 read as F#4 a wrong accidental, and C4 read as C3 an octave."""
    # diatonic note numbers: C4 29, D4 30, E4 31, F4 32, C3 22
    t = [(62, 0, 1, 30), (65, 1, 1, 32), (60, 2, 1, 29)]
    p = [(64, 0, 1, 31), (66, 1, 1, 32), (48, 2, 1, 22)]
    assert ra.pitch_diffs(t, p) == {"step": 1, "accidental": 1, "octave": 1}
