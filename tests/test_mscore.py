"""train/mscore.py: what the vector reader leaves unlabelled on a MuseScore
page gets a label (dynamics in a text font, a tempo mark's note, a chord
symbol's flat), and nothing else is merged."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))

import mscore as M  # noqa: E402


class _O:
    def __init__(self, cls, x0, y0, x1, y1, text=None):
        self.cls, self.x0, self.y0, self.x1, self.y1, self.text, self.staff = cls, x0, y0, x1, y1, text, None


class _C:
    def __init__(self, code, x0, y0, x1, y1):
        self.code, self.x0, self.y0, self.x1, self.y1 = code, x0, y0, x1, y1


class _VP:
    def __init__(self, chars):
        self.chars = chars


class _Lay:
    def __init__(self, objects, chars, S=5.0):
        self.objects, self.vp, self.S = objects, _VP(chars), S


def test_orphans_get_labels():
    tempo = _O("tempo_text", 40, 10, 60, 16, "= 100")            # "= 100"; its note and dot drawn apart
    head = _O("notehead_black", 100, 50, 106, 55)
    chars = [_C(0xECA5, 30, 8, 33, 16),                          # metronome note, 1.4 S left of the text
             _C(0x2E, 35, 14, 36.5, 15.5),                       # its dot, between the two
             _C(0xE522, 80, 70, 84, 76), _C(0xE52C, 84.5, 70, 88, 76),   # "f" "m"... one dynamic
             _C(0xE522, 150, 70, 154, 76),                       # another dynamic far away
             _C(0x41, 200, 200, 204, 206),                       # a lone letter far from everything
             _C(0xE0A4, 100.5, 50.5, 105.5, 54.5)]               # the notehead's own char: covered
    out = M.page_objects(_Lay([tempo, head], chars))
    names = sorted(b.cls for b in out)
    assert names == ["dynamic", "dynamic", "notehead_black", "tempo_text"]
    t = [b for b in out if b.cls == "tempo_text"][0]
    assert t.x0 == 30 and t.x1 == 60 and t.added
    d = sorted((b for b in out if b.cls == "dynamic"), key=lambda b: b.x0)
    assert (d[0].x0, d[0].x1) == (80, 88) and (d[1].x0, d[1].x1) == (150, 154)
    h = [b for b in out if b.cls == "notehead_black"][0]
    assert not h.added


class _St:
    def __init__(self, top, S=5.0):
        self.top, self.bottom = top, top + 4 * S


def test_split_barlines_join_the_barline_mask():
    from primavista.vector_pdf import Seg
    S = 5.0
    tops = [100.0, 160.0, 220.0]                                  # three staves, 40 pt apart (gap 40)
    last = Seg(300, 220, 300, 240, 0.8)                          # kept by the reader: ends on the bottom staff
    last.kind = "barline_thin"
    mid = Seg(300, 160, 300, 220, 0.8)                           # top of staff 2 to top of staff 3
    top = Seg(300, 100, 300, 160, 0.8)                           # top of staff 1 to top of staff 2
    stem = Seg(250, 105, 250, 125, 0.6)                          # starts off a staff top: not a barline
    other_x = Seg(400, 100, 400, 160, 0.8)                       # no barline continues it
    lay = type("L", (), {})()
    lay.S, lay.staves = S, [_St(t) for t in tops]
    lay.lines = {"barline_thin": [last], "barline_thick": [], "other": [top, stem, other_x, mid]}
    assert M.join_barlines(lay) == 2
    assert {id(s) for s in lay.lines["barline_thin"]} == {id(last), id(mid), id(top)}
    assert [id(s) for s in lay.lines["other"]] == [id(stem), id(other_x)]
    assert top.kind == mid.kind == "barline_thin"
