"""Text and numbers reach the MusicXML (primavista/text.py, textxml.py):
dynamics, words, tempo marks, chord symbols, lyrics, fingerings, volta
numbers, multi-bar rest counts and bar numbers. The texts are handed to
text.attach as a reader (or a born-digital PDF) would: TextItems with their
boxes, placed around a toy system."""
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from primavista import assemble, musicxml, text, toy
from primavista.text import TextItem

G, Fc = ("G", 2, 0), ("F", 4, 0)


def _spec(measures, **over):
    s = {"staves": 2, "clefs": [G, Fc], "fifths": 0, "time": (4, 4), "measures": measures}
    s.update(over)
    return s


TWO_BARS = _spec([{"voices": [(1, "C5/4 D5/4 E5/4 F5/4"), (2, "C3/1")]},
                  {"voices": [(1, "G5/2 A5/2"), (2, "R")]}])


def _system(spec, state=None):
    d = toy.engrave(spec)
    res, st, a = assemble.assemble(d, state=state, opts={"text": False, "strict_marks": True})
    return res, a


def _chords(res, bar, staff=1):
    return [e for e in res.measures[bar].events if e.kind == "chord" and e.staff == staff]


def _box(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _item(kind, t, box):
    return TextItem(kind, t, box, 1.0, text.parse(kind, t))


def _xml(res, tmp_path, name="t.musicxml"):
    p = str(tmp_path / name)
    musicxml.write(res, p)
    return p, ET.parse(p).getroot()


def _placed(spec, make_items, state=None):
    res, a = _system(spec, state)
    items = make_items(res, a)
    text.attach(a, res, items=items)
    return res, a


def _texts_around(res, a):
    il = a.il
    s1, s2 = a.sys.staves[0], a.sys.staves[1]
    c = _chords(res, 0)
    above = lambda e: s1.top_at(e.x) - 2.2 * il            # noqa: E731
    below = lambda e: s1.bottom_at(e.x) + 2.0 * il         # noqa: E731
    return [
        _item("dynamic", "mf", _box(c[0].x, below(c[0]), 1.6 * il, 1.2 * il)),
        _item("chord_symbol", "F♯m7♭5/C", (c[1].x_left, above(c[1]) - 0.6 * il, c[1].x_left + 4 * il, above(c[1]) + 0.6 * il)),
        _item("tempo_text", "Allegro ♩ = 120", (c[0].x_left - 1.0 * il, above(c[0]) - 2.5 * il,
                                               c[0].x_left + 7 * il, above(c[0]) - 1.3 * il)),
        _item("text_other", "dolce", (c[2].x_left, below(c[2]) - 0.6 * il, c[2].x_left + 3 * il, below(c[2]) + 0.6 * il)),
        _item("lyric", "Oh", _box(c[1].x, s1.bottom_at(c[1].x) + 3.5 * il, 1.4 * il, 1.2 * il)),
        _item("lyric", "Hel-", _box(c[2].x, s1.bottom_at(c[2].x) + 3.5 * il, 2 * il, 1.2 * il)),
        _item("lyric", "lo", _box(c[3].x, s1.bottom_at(c[3].x) + 3.5 * il, 1.4 * il, 1.2 * il)),
        _item("fingering", "3", _box(c[3].x, s1.top_at(c[3].x) - 1.0 * il, 0.6 * il, 0.9 * il)),
        _item("dynamic", "pp", _box(_chords(res, 0, 2)[0].x, s2.bottom_at(0) + 2.0 * il, 1.6 * il, 1.2 * il)),
    ]


def _direction_types(m_el):
    out = []
    for d in m_el.findall("direction"):
        for dt in d.findall("direction-type"):
            for c in dt:
                out.append((c.tag, d.findtext("staff"), d.get("placement"), c))
    return out


def test_parse_chord_symbols():
    p = text.parse_chord
    assert p("F♯m7♭5/C")["kind"] == "half-diminished" and p("F#m7b5/C")["bass"] == ("C", 0)
    assert p("F#m7b5/C")["root"] == ("F", 1)
    assert p("E♭7♭9")["kind"] == "dominant" and (9, -1, "alter") in p("E♭7♭9")["degrees"]
    assert p("G7sus4")["kind"] == "suspended-fourth"
    assert p("C6/9")["kind"] == "major-sixth"
    assert p("N.C.")["kind"] == "none"
    assert p("Fm(maj7)")["kind"] == "major-minor"
    assert p("D-7")["kind"] == "minor-seventh"
    assert p("C°7")["kind"] == "diminished-seventh"
    assert p("Cø7")["kind"] == "half-diminished"
    assert p("Bbmaj7")["root"] == ("B", -1) and p("Bbmaj7")["kind"] == "major-seventh"
    assert p("Hello") is None


def test_parse_numbers_and_tempo():
    assert text.parse_numbers("1.") == [1]
    assert text.parse_numbers("1, 2.") == [1, 2]
    assert text.parse_numbers("1.-3.") == [1, 2, 3]
    t = text.parse_tempo("(♩. = c. 60)")
    assert t["beat_unit"] == "quarter" and t["dots"] == 1 and t["per_minute"] == 60
    t = text.parse_tempo("Allegro ♩ = 120")
    assert t["words"] == "Allegro" and t["per_minute"] == 120
    assert text.parse("fingering", "3-4") == "3-4" and text.parse("fingering", "x") is None
    assert text.parse("dynamic", "sfz") == "sfz" and text.parse("dynamic", "cresc.") is None


def test_truth_text_is_written_as_read():
    assert text.truth_text("Moderato \ue1d5\ue1e7\xa0= 66") == "Moderato ♩· = 66"
    assert text.truth_text("F\uea66m") == "F♯m"
    assert text.truth_text("  cresc.\n    _ _ _") == "cresc."
    assert text.truth_text("\u4e2d") is None


def test_constrained_decoding_keeps_to_each_kind():
    """A digit kind never reads letters; a dynamic is one of the markings
    (or a word clearly written out)."""
    n = text.N_OUT
    lp = np.full((6, n), -20.0, np.float32)
    seq = ["l", "3", "l", "4", None, None]            # "l3l4": a digit kind reads "34"
    for t, ch in enumerate(seq):
        lp[t, text.CHAR_INDEX[ch] if ch else 0] = 0.0
    assert text.decode("fingering", lp)[0] == "34"
    lp = np.full((4, n), -20.0, np.float32)
    for t, ch in enumerate(["m", "f", None, None]):
        lp[t, text.CHAR_INDEX[ch] if ch else 0] = 0.0
    assert text.decode("dynamic", lp)[0] == "mf"


def test_texts_are_placed_and_written(tmp_path):
    res, a = _placed(TWO_BARS, _texts_around)
    _, root = _xml(res, tmp_path)
    m1 = root.findall(".//measure")[0]
    dts = _direction_types(m1)
    dyn = [(st, pl, c) for tag, st, pl, c in dts if tag == "dynamics"]
    assert sorted((st, c[0].tag) for st, pl, c in dyn) == [("1", "mf"), ("2", "pp")]
    assert all(pl == "below" for st, pl, c in dyn)
    snd = [d.find("sound").get("dynamics") for d in m1.findall("direction") if d.find("sound") is not None
           and d.find("sound").get("dynamics")]
    assert sorted(snd) == ["36", "76"]
    words = [c.text for tag, st, pl, c in dts if tag == "words"]
    assert "Allegro" in words and "dolce" in words
    met = [c for tag, st, pl, c in dts if tag == "metronome"]
    assert len(met) == 1 and met[0].findtext("beat-unit") == "quarter" and met[0].findtext("per-minute") == "120"
    assert any(d.find("sound") is not None and d.find("sound").get("tempo") == "120" for d in m1.findall("direction"))
    # the chord symbol stands before the second note of the bar
    kids = list(m1)
    h = m1.find("harmony")
    assert h is not None and h.findtext("root/root-step") == "F" and h.findtext("root/root-alter") == "1"
    assert h.findtext("kind") == "half-diminished" and h.findtext("bass/bass-step") == "C"
    notes = [k for k in kids if k.tag == "note" and k.find("pitch") is not None]
    nxt = kids[kids.index(h) + 1:]
    first_note_after = next(k for k in nxt if k.tag == "note")
    assert first_note_after.findtext("pitch/step") == "D"
    # lyrics: "Oh" on D5, "Hel-" "lo" on E5 and F5, one word
    lyr = {n.findtext("pitch/step"): n.find("lyric") for n in notes if n.find("lyric") is not None}
    assert lyr["D"].findtext("syllabic") == "single" and lyr["D"].findtext("text") == "Oh"
    assert lyr["E"].findtext("syllabic") == "begin" and lyr["E"].findtext("text") == "Hel"
    assert lyr["F"].findtext("syllabic") == "end" and lyr["F"].findtext("text") == "lo"
    # fingering on F5
    fz = [n for n in notes if n.find("notations/technical/fingering") is not None]
    assert [n.findtext("pitch/step") for n in fz] == ["F"]
    assert fz[0].findtext("notations/technical/fingering") == "3"


def test_read_volta_number_replaces_the_inferred_one(tmp_path):
    spec = _spec([{"voices": [(1, "C5/1"), (2, "C3/1")], "rep_start": True},
                  {"ending": (1, "both"), "rep_end": True, "voices": [(1, "D5/1"), (2, "G2/1")]},
                  {"ending": (2, "both"), "voices": [(1, "E5/1"), (2, "C3/1")]}])

    def items(res, a):
        m = res.measures[1]
        top = a.sys.staves[0].top_at(m.x0)
        return [_item("ending_number", "1, 2.", (m.x0 + 0.5 * a.il, top - 3 * a.il, m.x0 + 2.5 * a.il, top - 1.8 * a.il))]
    res, a = _placed(spec, items)
    assert res.measures[1].ending[0] == "1, 2"
    assert res.measures[2].ending[0] == "2"
    p, root = _xml(res, tmp_path)
    assert '<ending number="1, 2" type="start"' in open(p, encoding="utf-8").read()


def test_a_volta_number_out_of_order_is_a_misread():
    """Voltas of one run count 1, 2, ...: a second volta read "1" again, or
    a first volta read "2", is a misread; the inferred number stays."""
    spec = _spec([{"voices": [(1, "C5/1"), (2, "C3/1")], "rep_start": True},
                  {"ending": (1, "both"), "rep_end": True, "voices": [(1, "D5/1"), (2, "G2/1")]},
                  {"ending": (2, "both"), "voices": [(1, "E5/1"), (2, "C3/1")]}])

    def reads(first, second):
        def items(res, a):
            out = []
            for k, t in ((1, first), (2, second)):
                m = res.measures[k]
                top = a.sys.staves[0].top_at(m.x0)
                out.append(_item("ending_number", t, (m.x0 + 0.5 * a.il, top - 3 * a.il,
                                                      m.x0 + 1.5 * a.il, top - 1.8 * a.il)))
            return out
        res, _ = _placed(spec, items)
        return [str(res.measures[k].ending[0]) for k in (1, 2)]
    assert reads("1.", "2.") == ["1", "2"]
    assert reads("1.", "1.") == ["1", "2"]
    assert reads("2.", "2.") == ["1", "2"]
    assert reads("1, 2.", "3.") == ["1, 2", "3"]


def test_multi_bar_rest_is_written_as_its_bars(tmp_path):
    spec = _spec([{"voices": [(1, "C5/1"), (2, "C3/1")]},
                  {"voices": [(1, "R"), (2, "R")]},
                  {"voices": [(1, "D5/1"), (2, "C3/1")]}])

    def items(res, a):
        m = res.measures[1]
        top = a.sys.staves[0].top_at(m.x0)
        cx = (m.x0 + m.x1) / 2
        return [_item("multirest", "4", (cx - 2 * a.il, top - 1.5 * a.il, cx + 2 * a.il, top + 2 * a.il))]
    res, a = _placed(spec, items)
    assert res.measures[1].multi_rest == 4
    _, root = _xml(res, tmp_path)
    ms = root.findall(".//measure")
    assert len(ms) == 6
    assert ms[1].findtext("attributes/measure-style/multiple-rest") == "4"
    assert [m.get("number") for m in ms] == ["1", "2", "3", "4", "5", "6"]
    for m in ms[2:5]:
        assert all(n.find("rest") is not None for n in m.findall("note"))
    assert a.state_out["bars"] == 6


def test_bar_numbers_are_checked_against_the_count():
    def items(res, a):
        m = res.measures[0]
        top = a.sys.staves[0].top_at(m.x0)
        return [_item("measure_number", "12", (m.x0, top - 2.2 * a.il, m.x0 + 1.4 * a.il, top - 1.2 * a.il))]
    res, a = _placed(TWO_BARS, items, state={"seen": True, "bars": 10})
    assert res.bar_numbers == [{"bar": 0, "printed": 12, "counted": 11}]
    assert any("bar number 12" in s for s in res.log)
    assert a.state_out["bars"] == 12
    res, a = _placed(TWO_BARS, items, state={"seen": True, "bars": 11})
    assert res.bar_numbers[0]["counted"] == 12 and not any("bar number" in s for s in res.log)


def test_without_a_model_nothing_is_read_and_nothing_breaks(monkeypatch, tmp_path):
    monkeypatch.setattr(text, "load", lambda *a, **k: None)
    d = toy.engrave(TWO_BARS)
    res, st, a = assemble.assemble(d)
    assert res.texts == []
    _xml(res, tmp_path)


def text_systems():
    """Solved systems with every kind of text (for the schema test)."""
    out = [_placed(TWO_BARS, _texts_around)[0]]
    spec = _spec([{"voices": [(1, "C5/1"), (2, "C3/1")]}, {"voices": [(1, "R"), (2, "R")]}])

    def mr(res, a):
        m = res.measures[1]
        top = a.sys.staves[0].top_at(m.x0)
        cx = (m.x0 + m.x1) / 2
        return [_item("multirest", "3", (cx - 2 * a.il, top - 1.5 * a.il, cx + 2 * a.il, top + 2 * a.il)),
                _item("chord_symbol", "N.C.", (m.x0 + 0.3 * a.il, top - 3 * a.il, m.x0 + 3 * a.il, top - 2 * a.il)),
                _item("chord_symbol", "E♭7♭9", (res.measures[0].x0 + 1.5 * a.il, top - 3 * a.il,
                                                 res.measures[0].x0 + 5 * a.il, top - 2 * a.il)),
                _item("dynamic", "sfz", (res.measures[0].x0 + 1.5 * a.il, top + 6 * a.il,
                                         res.measures[0].x0 + 3 * a.il, top + 7 * a.il))]
    out.append(_placed(spec, mr)[0])
    out.append(_placed(HELD, _held_chords)[0])
    out.append(_placed(TWO_BARS, _jumps)[0])
    return out


def _jumps(res, a):
    """"Fine" at the end of bar 1, "D.C. al Fine" (italic) at the end of
    bar 2, flush with their barlines under the lower staff."""
    s2 = a.sys.staves[1]
    out = []
    for m, t in zip(res.measures, ("Fine", "D.C. al Fine")):
        y = s2.bottom_at(m.x1) + 2 * a.il
        w = (1.5 + 2.2 * (len(t) > 4)) * a.il
        it = _item("text_other", t, (m.x1 - 0.2 * a.il - w, y - 0.6 * a.il, m.x1 - 0.2 * a.il, y + 0.6 * a.il))
        if len(t) > 4:
            it.attrs = {"font-style": "italic"}
        out.append(it)
    return out


def test_jump_words_are_sounds(tmp_path):
    """D.C., D.S., Fine and To Coda written only as words still say where
    the music goes: <sound dacapo/dalsegno/fine/tocoda> after the bar's last
    note, the words kept as printed."""
    assert text.jump_sound("D.S. al Coda") == {"dalsegno": "segno"}
    assert text.jump_sound("Da Capo") == {"dacapo": "yes"}
    assert text.jump_sound("To Coda") == {"tocoda": "coda"}
    assert text.jump_sound("dolce") is None and text.jump_sound("Finest") is None
    res, a = _placed(TWO_BARS, _jumps)
    _, root = _xml(res, tmp_path)
    for m_el, words, snd in zip(root.findall(".//measure"), ("Fine", "D.C. al Fine"),
                                ({"fine": "yes"}, {"dacapo": "yes"})):
        des = [d for d in m_el.findall("direction") if d.find("sound") is not None]
        assert len(des) == 1 and des[0].findtext("direction-type/words") == words
        assert dict(des[0].find("sound").attrib) == snd
        kids = [c.tag for c in m_el]
        assert kids.index("direction") > max(i for i, t in enumerate(kids) if t == "note")   # after the notes
    w = root.findall(".//measure")[1].find("direction/direction-type/words")
    assert w.get("font-style") == "italic"
    # boxed as a tempo mark, a jump is still a jump
    res, a = _placed(TWO_BARS, lambda res, a: [_item("tempo_text", it.text, it.box) for it in _jumps(res, a)])
    _, root = _xml(res, tmp_path, "tempo.musicxml")
    assert [dict(s.attrib) for s in root.iter("sound")] == [{"fine": "yes"}, {"dacapo": "yes"}]


def test_a_hyphen_of_its_own_continues_the_word():
    """A PDF draws a lyric's hyphen as a text of its own: "Oh" "Hel" "-" "lo"."""
    def items(res, a):
        c = _chords(res, 0)
        s1 = a.sys.staves[0]
        y = s1.bottom_at(c[2].x) + 3.5 * a.il
        xm = (c[2].x + c[3].x) / 2
        return [_item("lyric", "Oh", _box(c[1].x, y, 1.4 * a.il, 1.2 * a.il)),
                _item("lyric", "Hel", _box(c[2].x, y, 1.6 * a.il, 1.2 * a.il)),
                _item("lyric", "-", _box(xm, y, 0.5 * a.il, 0.6 * a.il)),
                _item("lyric", "lo", _box(c[3].x, y, 1.2 * a.il, 1.2 * a.il))]
    res, a = _placed(TWO_BARS, items)
    got = [l for e in _chords(res, 0) for l in (getattr(e, "lyrics", None) or [])]
    assert [(syl, t) for _, syl, t, _ in got] == [("single", "Oh"), ("begin", "Hel"), ("end", "lo")]


HELD = _spec([{"voices": [(1, "C5/2 D5/2"), (2, "C3/2 G2/2")]}])


def _held_chords(res, a):
    c = _chords(res, 0)
    top = a.sys.staves[0].top_at(c[0].x)
    x = (c[0].x_left + c[1].x_left) / 2
    return [_item("chord_symbol", "C", (c[0].x_left, top - 3 * a.il, c[0].x_left + a.il, top - 2 * a.il)),
            _item("chord_symbol", "Am", (x, top - 3 * a.il, x + 2 * a.il, top - 2 * a.il)),
            _item("chord_symbol", "G7", (c[1].x_left, top - 3 * a.il, c[1].x_left + 2 * a.il, top - 2 * a.il))]


def test_a_chord_symbol_between_notes_gets_an_offset(tmp_path):
    """A chord that changes while the notes are held: written before the
    held note with the time between as an offset."""
    res, a = _placed(HELD, _held_chords)
    _, root = _xml(res, tmp_path)
    m = root.find(".//measure")
    div = int(m.findtext("attributes/divisions"))
    hs = m.findall("harmony")
    assert [h.findtext("root/root-step") for h in hs] == ["C", "A", "G"]
    assert [int(h.findtext("offset") or 0) for h in hs] == [0, div, 0]


def test_a_chord_symbol_after_the_barline_is_of_that_bar(tmp_path):
    """A chord symbol just after a barline, over a bar whose first note or
    rest stands further right than the last note of the bar before: a time
    of its own bar (its first), not of the bar before."""
    spec = _spec([{"voices": [(1, "C5/8 D5/8 E5/8 F5/8 G5/8 A5/8 B5/8 C6/8"), (2, "C3/1")]},
                  {"voices": [(1, "R"), (2, "R")]}])

    def items(res, a):
        m = res.measures[1]
        first = min(e.x_left for e in m.events)
        last = max(e.x_left for e in res.measures[0].events)
        x = m.x0 + 0.3 * a.il
        assert x - last < first - x               # nearer the bar before's last note
        top = a.sys.staves[0].top_at(x)
        return [_item("chord_symbol", "F", (x, top - 3 * a.il, x + a.il, top - 2 * a.il))]
    res, a = _placed(spec, items)
    _, root = _xml(res, tmp_path)
    ms = root.findall(".//measure")
    assert ms[0].find("harmony") is None
    h = ms[1].find("harmony")
    assert h is not None and h.findtext("root/root-step") == "F" and h.find("offset") is None


def test_stacked_fingerings_go_to_their_notes(tmp_path):
    spec = _spec([{"voices": [(1, "[C5,E5,G5]/1"), (2, "C3/1")]}])

    def items(res, a):
        e = _chords(res, 0)[0]
        top = a.sys.staves[0].top_at(e.x)
        il = a.il
        return [_item("fingering", d, _box(e.x, top - (1.0 + 1.1 * k) * il, 0.6 * il, 0.9 * il))
                for k, d in enumerate(("1", "3", "5"))]       # 1 lowest on the page, 5 on top
    res, a = _placed(spec, items)
    _, root = _xml(res, tmp_path)
    got = {n.findtext("pitch/step"): n.findtext("notations/technical/fingering")
           for n in root.iter("note") if n.find("pitch") is not None and n.findtext("staff") == "1"}
    assert got == {"G": "5", "E": "3", "C": "1"}


def test_a_volta_number_without_its_bracket_makes_the_volta(tmp_path):
    """The bracket cut off by the image's edge, its numbers still printed:
    the first volta runs to the repeat that closes it, the second is its bar."""
    spec = _spec([{"voices": [(1, "C5/1"), (2, "C3/1")]},
                  {"voices": [(1, "D5/1"), (2, "G2/1")]},
                  {"rep_end": True, "voices": [(1, "E5/1"), (2, "C3/1")]},
                  {"voices": [(1, "F5/1"), (2, "C3/1")]}])

    def items(res, a):
        out = []
        for bar, t in ((1, "1."), (3, "2.")):
            m = res.measures[bar]
            top = a.sys.staves[0].top_at(m.x0)
            out.append(_item("ending_number", t, (m.x0 + 0.5 * a.il, top - 3 * a.il, m.x0 + 1.5 * a.il,
                                                  top - 2 * a.il)))
        return out
    res, a = _placed(spec, items)
    assert [m.ending for m in res.measures] == [None, ("1", True, None), ("1", False, "stop"),
                                                ("2", True, "discontinue")]
    p, root = _xml(res, tmp_path)
    assert '<ending number="2" type="discontinue"' in open(p, encoding="utf-8").read()


def test_more_chord_spellings():
    p = text.parse_chord
    assert p("CMaj7/E")["kind"] == "major-seventh" and p("CMaj7/E")["bass"] == ("E", 0)
    assert p("Ab6/C")["kind"] == "major-sixth" and p("Ab6/C")["bass"] == ("C", 0)
    assert p("C6/9")["bass"] is None and (9, 0, "add") in p("C6/9")["degrees"]
    assert p("E7alt")["kind"] == "dominant"
    assert p("DmMaj7")["kind"] == "major-minor"
    assert p("(Em7/B♯)")["bass"] == ("B", 1)


def _words_image(dash=None, line=None):
    """Two syllables on a lyric line (interline 20 px), with a hyphen or an
    extender line drawn between them."""
    img = np.full((80, 300), 255, np.uint8)
    cv2.putText(img, "Chri", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    cv2.putText(img, "stus", (190, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    if dash:
        cv2.rectangle(img, (dash, 40), (dash + 14, 42), 0, -1)
    if line:
        cv2.rectangle(img, (line[0], 49), (line[1], 50), 0, -1)
    a = text.TextItem("lyric", "Chri", (18.0, 30.0, 85.0, 51.0))
    b = text.TextItem("lyric", "stus", (188.0, 30.0, 250.0, 51.0))
    return img, [a, b]


def test_a_hyphen_drawn_apart_continues_the_word():
    img, items = _words_image(dash=130)
    text.lyric_hyphens(img, items, 20.0)
    assert [it.text for it in items] == ["Chri-", "stus"]
    img, items = _words_image()
    text.lyric_hyphens(img, items, 20.0)
    assert [it.text for it in items] == ["Chri", "stus"]
    img, items = _words_image(line=(88, 180))     # a held syllable's extender line
    text.lyric_hyphens(img, items, 20.0)
    assert [it.text for it in items] == ["Chri", "stus"]


def test_lyrics_go_with_the_top_voice(tmp_path):
    """Two voices on the upper staff, a syllable under each pair of chords:
    the words are the top voice's."""
    spec = _spec([{"voices": [(1, "E5/2 F5/4 G5/4"), (1, "C4/2 A3/4 B3/4"), (2, "C3/1")]}])

    def items(res, a):
        s1 = a.sys.staves[0]
        xs = sorted({round(c.x, 1) for c in _chords(res, 0)})
        return [_item("lyric", t, _box(x, s1.bottom_at(x) + 3.5 * a.il, 1.6 * a.il, 1.2 * a.il))
                for x, t in zip(xs, ("Ky-", "ri-", "e"))]
    res, a = _placed(spec, items)
    _, root = _xml(res, tmp_path)
    got = {n.findtext("pitch/step") + n.findtext("pitch/octave"): n.findtext("lyric/text")
           for n in root.iter("note") if n.find("lyric") is not None}
    assert got == {"E5": "Ky", "F5": "ri", "G5": "e"}


def test_only_a_line_of_syllables_below_a_staff_is_a_verse(tmp_path):
    """A lyric is written when it is part of a verse: at least three
    syllables at one height below a staff, each read surely. One or two words
    boxed as lyrics, a "syllable" above the first staff and an unsure reading
    are dropped."""
    def lyrics_of(make):
        res, a = _placed(TWO_BARS, make)
        return [(t, syl) for e in _chords(res, 0) for _, syl, t, _ in (getattr(e, "lyrics", None) or [])]

    def line(words, dy=3.5, conf=1.0, above=False):
        def make(res, a):
            c, s1 = _chords(res, 0), a.sys.staves[0]
            out = []
            for e, t in zip(c, words):
                y = s1.top_at(e.x) - 2.5 * a.il if above else s1.bottom_at(e.x) + dy * a.il
                out.append(TextItem("lyric", t, _box(e.x, y, 1.4 * a.il, 1.2 * a.il), conf, t))
            return out
        return make
    assert lyrics_of(line(["Ah", "the", "sun"])) == [("Ah", "single"), ("the", "single"), ("sun", "single")]
    assert lyrics_of(line(["Ah", "the"])) == []                       # two words: not a verse
    assert lyrics_of(line(["Ah", "the", "sun"], above=True)) == []    # above the first staff
    assert lyrics_of(line(["Ah", "the", "sun"], conf=0.3)) == []      # read too unsure


def _lp(frames):
    """Log-probabilities of a crop: each frame {char or "" (blank): p}."""
    lp = np.full((len(frames), text.N_OUT), 1e-6, np.float32)
    for t, f in enumerate(frames):
        for c, p in f.items():
            lp[t, 0 if c == "" else text.CHAR_INDEX[c]] = p
    lp /= lp.sum(1, keepdims=True)
    return np.log(lp)


def test_a_word_of_music_spelled_right():
    """Greedy reads "Alegro ♩ = 120" (one frame says l a little more than a
    gap); "Allegro", a word of music, is nearly as likely: taken. A word
    that is no word of music stays as read."""
    def frames(word):
        out = []
        for c in word:
            out += [{c: 1.0}, {"": 1.0}]
        return out
    f = frames("Al") + [{"l": 0.55, "": 0.45}] + frames("legro ♩ = 120")
    f[3] = {"l": 1.0}                                # A l l (l|gap) l ...: no gap after the first l
    lp = _lp(f)
    assert text.greedy(lp)[0] == "Alegro ♩ = 120"
    assert text.decode("tempo_text", lp)[0] == "Allegro ♩ = 120"
    lp = _lp(frames("Glorious"))
    assert text.decode("text_other", lp)[0] == "Glorious"


def test_words_of_music_spelled_right_one_by_one():
    """No term reads "Sehr lebohaft" or "dolce lebohaft"; word by word,
    "lebhaft" is a word of music the network finds nearly as likely (one
    frame of o a little more than a gap): taken, the other words kept."""
    def frames(word):
        out = []
        for c in word:
            out += [{c: 1.0}, {"": 1.0}]
        return out
    for first in ("Sehr", "dolce"):
        f = frames(first + " lebo") + frames("haft")
        f[-10] = {"o": 0.6, "": 0.4}                     # the o after "leb"
        lp = _lp(f)
        assert text.greedy(lp)[0] == first + " lebohaft"
        assert text.decode("text_other", lp)[0] == first + " lebhaft"
    lp = _lp(frames("Glorious lebhaft"))
    assert text.decode("text_other", lp)[0] == "Glorious lebhaft"


def test_the_text_reader_trains_only_on_checked_folders():
    """The old train/ folder holds lines of benchmark works: the crops and the
    synthetic backgrounds come from its checked copy, and train/ is refused."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
    import inspect

    import text_synth
    assert inspect.signature(text_synth.Synth.__init__).parameters["split"].default == text_synth.CLEAN_TRAIN
    assert text_synth.check_clean(text_synth.CLEAN_TRAIN) == text_synth.CLEAN_TRAIN
    for bad in ("train", "train/", "train\\"):
        with pytest.raises(ValueError):
            text_synth.check_clean(bad)


def test_a_pedal_sign_boxed_as_words_is_not_written():
    """"Ped." and its star are the pedal's marks, not words."""
    for t in ("Ped.", "Ped", "pcd.", "(Ped.)", "*"):
        assert text.pedal_sign(t), t
    for t in ("pedale", "sempre con pedale", "dolce", "Pedal"):
        assert not text.pedal_sign(t), t

    def items(res, a):
        c = _chords(res, 0)
        y = a.sys.staves[1].bottom_at(c[0].x) + 2.0 * a.il
        return [_item("text_other", "Ped.", _box(c[0].x, y, 2.0 * a.il, 1.2 * a.il)),
                _item("text_other", "dolce", _box(c[2].x, y, 2.5 * a.il, 1.2 * a.il))]
    res, a = _placed(TWO_BARS, items)
    words = [d.text for m in res.measures for d in getattr(m, "directions", []) if d.kind == "words"]
    assert "dolce" in words and "Ped." not in words


def test_the_reader_keeps_unsure_tuplet_numbers_apart():
    """The network's tuplet numbers are decoded down to WEAK_TUPLET and its
    black and half heads down to WEAK_HEAD; those under the model's own
    threshold go to Detections.weak, every other glyph is as before."""
    from types import SimpleNamespace
    from primavista import detections as _d, reader
    model = SimpleNamespace(meta={"class_names": ["notehead_black", "tuplet_3", "tuplet_bracket", "rest_8th"],
                                  "thresholds": [0.65, 0.47, 0.35, 0.4]})
    assert reader._look_thresholds(model) == [reader.WEAK_HEAD, reader.WEAK_TUPLET, 0.35, 0.4]
    gs = [_d.Glyph("notehead_black", 10, 10, 5, 5, 0.7), _d.Glyph("tuplet_3", 20, 5, 5, 5, 0.2),
          _d.Glyph("tuplet_3", 40, 5, 5, 5, 0.6), _d.Glyph("notehead_black", 50, 10, 5, 5, 0.4)]
    dets = reader._split_weak(_d.Detections(None, list(gs), {}), model)
    assert dets.glyphs == [gs[0], gs[2]] and dets.weak == [gs[1], gs[3]]


def test_the_mined_glossary_keeps_words_of_music_only():
    """train/text_glossary.py: frequent direction texts of the checked pool
    become terms; numerals, chord and key names, people's names and rare
    texts do not."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
    import text_glossary
    counts = [("cresc.", 900), ("Un peu retenu", 12), ("Joseph Smith", 200), ("VII", 80), ("Em", 30),
              ("G Major", 15), ("Allegro Moderato", 14), ("rit.", 9), ("3 times", 40), ("tr", 150)]
    assert text_glossary.terms(counts, 10) == ["cresc.", "Un peu retenu", "Allegro Moderato"]
    assert "Un peu retenu" in text.TERMS and "rit." in text.TERMS


def test_page_furniture_far_from_the_music_is_not_written():
    """A title, composer, opus, page number or plate number falls into a
    system's crop margins: far above the first staff (or under the last)
    only a word of music is the score's text; close to the music any words
    are."""
    for t in ("cresc.", "poco a poco cresc.", "Allegro \u2669 = 120", "sostenuto", "D.C. al Fine", "mf"):
        assert text.music_word(t), t
    for t in ("S. LINDQVIST", "Op. 24", "12", "N. & K. 1234", "llNDOvlsI"):
        assert not text.music_word(t), t

    def items(res, a):
        il = a.il
        c = _chords(res, 0)
        s1, s2 = a.sys.staves[0], a.sys.staves[1]

        def above(e, gap, w, t):
            y1 = s1.top_at(e.x) - gap * il
            return _item("text_other", t, (e.x_left, y1 - 1.2 * il, e.x_left + w * il, y1))
        y0 = s2.bottom_at(c[1].x) + 5.0 * il
        return [above(c[2], 4.0, 6, "S. LINDQVIST"), above(c[3], 3.2, 3, "Op. 24"),
                above(c[0], 4.0, 4, "sostenuto"), above(c[1], 1.0, 4, "con anima"),
                _item("text_other", "N. & K. 1234", (c[1].x_left, y0, c[1].x_left + 5 * il, y0 + 1.0 * il))]
    res, a = _placed(TWO_BARS, items)
    words = [d.text for m in res.measures for d in getattr(m, "directions", []) if d.kind == "words"]
    assert "sostenuto" in words and "con anima" in words
    assert not {"S. LINDQVIST", "Op. 24", "N. & K. 1234"} & set(words)


def test_one_printed_text_read_twice_is_written_once():
    """Two boxes on one printed text (the network boxed it twice, or as two
    kinds): the surer reading is written, once."""
    def items(res, a):
        il = a.il
        c = _chords(res, 0)
        y = a.sys.staves[0].bottom_at(c[1].x) + 2.0 * il
        b = _box(c[1].x, y, 3.0 * il, 1.2 * il)
        one, two = _item("text_other", "dolce", b), _item("text_other", "dolec", (b[0] + 0.3 * il, b[1], b[2] + 0.2 * il, b[3]))
        one.conf, two.conf = 0.9, 0.6
        far = _item("text_other", "espress.", _box(c[3].x, y, 3.0 * il, 1.2 * il))
        return [two, one, far]
    res, a = _placed(TWO_BARS, items)
    words = [d.text for m in res.measures for d in getattr(m, "directions", []) if d.kind == "words"]
    assert sorted(words) == ["dolce", "espress."]


def test_a_hand_mark_boxed_as_a_dynamic_stays_words():
    """"m.d." read clearly in a dynamic's box is the hand, not "mf"."""
    n = text.N_OUT
    seq = ["m", ".", "d", "."]
    lp = np.full((2 * len(seq), n), -8.0, np.float32)
    for t, ch in enumerate(seq):
        lp[2 * t, text.CHAR_INDEX[ch]] = 0.0
        lp[2 * t + 1, 0] = 0.0
    assert text.decode("dynamic", lp)[0] == "m.d."
    for t in ("m.d.", "M.G.", "L.H.", "Ziemlich langsam", "zart"):
        assert text.music_word(t), t
