"""train/contam.py: a benchmark piece is recognised in another engraving
(transposed, re-voiced) from its melodic fingerprints, and an unrelated
piece is not."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))

import contam as C  # noqa: E402


def _xml(notes, staff2=None, chord_every=0):
    """One part; notes = [(step, octave, alter)], quarter notes in 4/4."""
    out = ['<score-partwise><part id="P1">']
    m = []
    for k, (st, oc, al) in enumerate(notes):
        alt = f"<alter>{al}</alter>" if al else ""
        m.append(f"<note><pitch><step>{st}</step>{alt}<octave>{oc}</octave></pitch><duration>1</duration>"
                 f"<staff>1</staff></note>")
        if chord_every and k % chord_every == 0:      # a lower chord note: the top line is unchanged
            m.append(f"<note><chord/><pitch><step>{st}</step><octave>{oc - 1}</octave></pitch>"
                     f"<duration>1</duration><staff>1</staff></note>")
        if len(m) >= 4 or k == len(notes) - 1:
            out.append("<measure><attributes><divisions>1</divisions></attributes>" + "".join(m) + "</measure>")
            m = []
    out.append("</part></score-partwise>")
    return "".join(out).encode()


TUNE = [("E", 5, 0), ("D", 5, 1), ("E", 5, 0), ("D", 5, 1), ("E", 5, 0), ("B", 4, 0), ("D", 5, 0), ("C", 5, 0),
        ("A", 4, 0), ("C", 4, 0), ("E", 4, 0), ("A", 4, 0), ("B", 4, 0), ("E", 4, 0), ("G", 4, 1), ("B", 4, 0)]


def test_same_music_other_engraving_matches():
    a = C.prints_of(C.parse_xml(_xml(TUNE)))
    up = [(s, o + 1, al) for s, o, al in TUNE]                  # an octave up, with chords
    b = C.prints_of(C.parse_xml(_xml(up, chord_every=3)))
    assert len(a) == len(TUNE) - 1 - C.N + 1
    assert a <= b                                               # the top line survives (the low line differs)


def test_other_music_does_not_match():
    a = C.prints_of(C.parse_xml(_xml(TUNE)))
    other = [("C", 4, 0), ("E", 4, 0), ("G", 4, 0), ("C", 5, 0), ("G", 4, 0), ("E", 4, 0), ("C", 4, 0),
             ("D", 4, 0), ("F", 4, 0), ("A", 4, 0), ("D", 5, 0), ("A", 4, 0), ("F", 4, 0), ("D", 4, 0)]
    assert not a & C.prints_of(C.parse_xml(_xml(other)))
