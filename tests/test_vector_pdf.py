"""Born-digital PDFs read from their vectors (primavista/vector_pdf.py): glyph
maps, glyph names from the embedded font, staves and systems from the
vector lines, the fallback rule, and a whole system read into notes. The
PDFs are written by tests/vecpdf_fixture.py (a made-up font, no real
score)."""
import os
import sys

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("fontTools")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vecpdf_fixture as FX  # noqa: E402

from primavista import glyphmaps, vecextract, vector_pdf as V  # noqa: E402
from primavista.glyphmaps import names, smufl  # noqa: E402


def _page(pdf_bytes):
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(pdf_bytes)
    return doc, doc[0]


def _layout(page_spec, names_="smufl", **kw):
    doc, pg = _page(FX.make_pdf(page_spec, names_, **kw))
    vp = vecextract.extract(pg)
    return V.analyse(vp), vp, doc


def _count(lay, cls):
    return sum(1 for o in lay.objects if o.cls == cls)


# ----------------------------------------------------------------------------- glyph maps
def test_smufl_code_points():
    assert smufl.lookup(0xE0A4) == ("notehead_black", None)
    assert smufl.lookup(0xE050) == ("clef_G", None)
    assert smufl.lookup(0xE262) == ("acc_sharp", None)
    assert smufl.lookup(0xE4E5) == ("rest_quarter", None)
    assert smufl.lookup(0xE084) == (None, ("ts", 4))
    assert smufl.lookup(0xE522) == (None, ("dyn", "f"))
    assert smufl.lookup(0xE4EE)[0] == "rest_multi"
    assert smufl.lookup(0xE0DB) == ("notehead_half", None)     # diamond (harmonic)
    assert smufl.lookup(0xE101) is None                         # rhythm slash: no pitch
    assert smufl.lookup(0xF400) is None


def test_glyph_names():
    assert names.lookup("noteheads.s2") == ("notehead_black", None)
    assert names.lookup("accidentals.M2") == ("acc_flat", None)        # old LilyPond name
    assert names.lookup("accidentals.flat") == ("acc_flat", None)
    assert names.lookup("clefs.F_change") == ("clef_F", None)
    assert names.lookup("brace212") == ("brace", None)
    assert names.lookup("uniE050") == ("clef_G", None)                # SMuFL by Unicode name
    assert names.lookup("gClef") == ("clef_G", None)                  # SMuFL by its own name
    assert names.lookup("four") == (None, ("digit", 4))
    assert names.lookup("four", music_font=False) is None
    assert names.lookup("Aring") is None


def test_resolve_by_font():
    # a PUA code with Unicode: SMuFL; the same code from a text font without
    # Unicode and no SMuFL family: not trusted
    assert glyphmaps.resolve(0xE0A4, True, None, "ABCDEF+Anything") == ("notehead_black", None)
    assert glyphmaps.resolve(0xE0A4, False, None, "ABCDEF+Bravura") == ("notehead_black", None)
    assert glyphmaps.resolve(0xE0A4, False, None, "ABCDEF+Arial") is None
    assert glyphmaps.family("ABCDEF+Emmentaler-20") == "emmentaler"
    assert glyphmaps.resolve(ord("&"), False, None, "Maestro") == ("clef_G", None)
    assert glyphmaps.resolve(ord("&"), True, None, "Times-Roman") is None


def test_unnamed_digits_of_a_music_font():
    """Regression: a LilyPond time signature's 8 and 6 whose glyph names
    were not found stayed unmapped; their Unicode gives the digit."""
    assert glyphmaps.resolve(0x38, True, None, "ABCDEF+feta-alphabet18") == (None, ("digit", 8))
    assert glyphmaps.resolve(0x36, True, None, "ABCDEF+Emmentaler-20") == (None, ("digit", 6))
    assert glyphmaps.resolve(0x36, True, None, "ABCDEF+CenturySchL-Roma") is None


def test_smufl_text_fonts_are_not_music_fonts_by_name():
    """Regression: MuseJazzText (chord symbols) counted as a music font, its
    letters as unmapped symbols, and the page went the raster way."""
    assert glyphmaps.is_smufl_font("ABCDEF+MScore") and not glyphmaps.is_smufl_text_font("ABCDEF+MScore")
    assert glyphmaps.is_smufl_text_font("ABCDEF+MuseJazzText")
    assert glyphmaps.is_smufl_text_font("LelandText")
    assert not glyphmaps.is_smufl_text_font("Bravura")


def test_music_font_families():
    assert glyphmaps.is_music_family("ABCDEF+Emmentaler-20")
    assert glyphmaps.is_music_family("ABCDEF+feta-alphabet20")
    assert glyphmaps.is_music_family("Maestro")
    assert glyphmaps.is_music_family("ABCDEF+MScore")
    assert not glyphmaps.is_music_family("ABCDEF+CenturySchL-Roma")
    assert not glyphmaps.is_music_family("ABCDEF+MuseJazzText")


def test_names_that_depend_on_position():
    assert names.lookup("scripts.trill_element") == (None, ("wiggle", "trill"))
    assert names.lookup("dot") == (None, ("dot",))
    assert names.lookup("ties.lyric.default")[1] == ("lyric_tie",)


@pytest.mark.parametrize("font,music", [("ABCDEF+CenturySchL-Roma", False), ("ABCDEF+feta-alphabet20", True)])
def test_digits_alone_make_no_music_font(font, music):
    """Regression: a text font drawing only measure numbers and a few words
    counted as a music font (its digits mapped as time-signature digits),
    its letters as unmapped symbols, and the page went the hybrid way."""
    p = FX.Page()
    p.staff(100.0, 60.0, 300.0)
    for k, shape in enumerate(("timeSig3", "timeSig4", "dynamicForte", "dynamicPiano")):
        p.glyph(shape, 70.0 + 12 * k, 90.0)
    doc, pg = _page(FX.make_pdf(p, "lily", base_font=font))
    vp = vecextract.extract(pg)
    fonts = [f for f in vp.fonts if f.name.endswith(font.split("+")[1])]
    assert fonts and fonts[0].music is music


def test_one_dot_for_staccato_and_augmentation():
    """MusiXTeX draws both dots with one glyph: over a head it is staccato."""
    p = FX.Page()
    p.staff(100.0, 60.0, 300.0)
    p.line(300.0, 100.0, 300.0, 120.0, 0.8)
    p.glyph("gClef", 63.0, 115.0)
    p.glyph("noteheadBlack", 100.0, 110.0)
    p.glyph("noteheadBlack", 140.0, 110.0)
    p.glyph("augmentationDot", 100.0 + 2.5, 102.0)          # over the first head
    p.glyph("augmentationDot", 140.0 + 8.0, 107.5)          # right of the second
    names_ = dict(FX.LILY, augmentationDot="dot")
    old = FX.LILY
    FX.LILY = names_
    try:
        lay, vp, doc = _layout(p, "lily")
    finally:
        FX.LILY = old
    dots = sorted((o for o in lay.objects if o.cls.startswith("dot_")), key=lambda o: o.cx)
    assert [o.cls for o in dots] == ["dot_staccato", "dot_augmentation"]


# ----------------------------------------------------------------------------- extraction
@pytest.mark.parametrize("names_", ["smufl", "lily"])
def test_symbols_named_from_the_pdf(names_):
    """SMuFL code points survive (uniE0A4 names); LilyPond-style names with
    no Unicode are found by matching each glyph's box to the embedded font."""
    lay, vp, doc = _layout(FX.piano_page(), names_)
    assert V.coverage(lay) == 1.0
    assert _count(lay, "notehead_black") == 6
    assert _count(lay, "notehead_half") == 1
    assert _count(lay, "clef_G") == 1 and _count(lay, "clef_F") == 1
    assert _count(lay, "ts_3") == 2 and _count(lay, "ts_4") == 2
    assert _count(lay, "rest_quarter") == 4
    assert _count(lay, "acc_sharp") == 1 and _count(lay, "dot_augmentation") == 1
    dyn = [o for o in lay.objects if o.cls == "dynamic"]
    assert [o.text for o in dyn] == ["f"]


def test_staves_and_systems():
    lay, vp, doc = _layout(FX.piano_page())
    assert len(lay.staves) == 2
    assert abs(lay.S - 5.0) < 1e-3
    assert [round(s.top, 2) for s in lay.staves] == [100.0, 140.0]
    assert lay.systems == [[0, 1]]          # joined by the opening line


def test_staves_without_a_joining_line_are_two_systems():
    p = FX.Page()
    p.staff(100.0, 60.0, 300.0)
    p.staff(140.0, 60.0, 300.0)
    p.line(300.0, 100.0, 300.0, 120.0, 0.8)
    p.line(300.0, 140.0, 300.0, 160.0, 0.8)
    for t in (100.0, 140.0):
        p.glyph("gClef", 63.0, t + 15.0)
        p.glyph("noteheadBlack", 120.0, t + 10.0)
    lay, vp, doc = _layout(p)
    assert lay.systems == [[0], [1]]


def test_a_beam_lying_on_a_staff_line_is_not_a_staff_line():
    """Regression: a thick beam level with (and just above) staff lines made
    a five-line staff with four real lines."""
    segs = [V.Seg(20, 100 + 5 * i, 300, 100 + 5 * i, 0.4) for i in range(5)]
    segs.append(V.Seg(150, 95, 190, 95, 2.5))            # a beam 1 space above
    segs.append(V.Seg(150, 105, 190, 105, 2.5))          # a beam on the 2nd line
    staves, used = V.find_staves(segs)
    assert len(staves) == 1
    assert [round(y, 1) for y in staves[0].ys] == [100.0, 105.0, 110.0, 115.0, 120.0]
    assert all(s.t < 1 for s in used)


def test_a_beams_outline_is_no_volta_bracket():
    """Regression: LilyPond fills a beam and strokes its outline; the outline's
    long edge over the staff was read as a volta bracket (an ending 1 on the
    last bar, and the repeat unfolded wrong)."""
    p = FX.Page()
    p.staff(100.0, 60.0, 300.0)
    p.line(300.0, 100.0, 300.0, 120.0, 0.8)
    p.glyph("gClef", 63.0, 115.0)
    for x, y in ((100.0, 95.0), (140.0, 92.5)):              # A5, B5
        p.glyph("noteheadBlack", x, y)
        p.line(x + 5.6, y, x + 5.6, 84.0, 0.6)
    p.rect(105.3, 84.0, 145.9, 86.5)                         # the beam
    for x0, y0, x1, y1 in ((105.3, 84.0, 145.9, 84.0), (145.9, 84.0, 145.9, 86.5),
                           (145.9, 86.5, 105.3, 86.5), (105.3, 86.5, 105.3, 84.0)):
        p.line(x0, y0, x1, y1, 0.4)                          # and its outline
    lay, vp, doc = _layout(p)
    assert not lay.lines["ending_bracket"] and lay.lines["beam"]


def test_music_glyphs_at_whitespace_codes_are_kept():
    """Regression: LilyPond numbers a subset font's glyphs from 0, so a rest
    at code 9 or a natural at code 10 looked like a tab or a line feed and
    was skipped."""
    p = FX.Page()
    p.staff(100.0, 60.0, 300.0)
    p.line(300.0, 100.0, 300.0, 120.0, 0.8)
    p.glyph("gClef", 63.0, 115.0)
    p.glyph("noteheadBlack", 100.0, 110.0)
    p.glyph("restQuarter", 130.0, 110.0)
    lay, vp, doc = _layout(p, "lily", first_code=4)          # the rest gets code 10
    assert _count(lay, "rest_quarter") == 1 and _count(lay, "notehead_black") == 1


def test_dropped_text_objects_are_put_back():
    """PDFium's text page drops a text object repeating one just before it
    nearby (it takes it for fake bold): the second head of a chord in
    seconds. It is the same characters as that object, moved."""
    from primavista.vecextract import Char, Font, recover_dropped
    f = Font("ABCDEF+MScore", True, b"")
    head = Char(f, 0xE0A4, True, (10.0, 20.0, 16.0, 25.0), (10.0, 22.5), 20.0, 0.0, (0, -0.125, 0.3, 0.125))
    ident = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    recs = [(1, 7, 100.0, (10.0, 817.0, 16.0, 822.0), ident, 0),       # kept: the text page has it
            (2, 7, 100.0, (16.0, 819.5, 22.0, 824.5), ident, 0),       # dropped: same font, size, box
            (3, 7, 100.0, (40.0, 819.5, 44.0, 830.0), ident, 0),       # dropped, but another box: not a copy
            (4, 9, 100.0, (16.0, 812.0, 22.0, 817.0), ident, 0)]       # another font: not a copy
    got = recover_dropped(recs, {1: [head]})
    assert len(got) == 1
    c = got[0]
    assert c.code == 0xE0A4 and abs(c.x0 - 16.0) < 1e-6 and abs(c.y0 - 17.5) < 1e-6


@pytest.mark.parametrize("between,kind,over", [(False, "tie", False), (True, "slur", False), (True, "slur", True)])
def test_a_curve_over_a_note_between_is_a_slur(between, kind, over):
    """Regression: A. G A under one curve was read as a tie from A to A,
    and the second A lost (its curve's ends are at the same height); the
    same with the curve over the notes (the G on its far side)."""
    p = FX.Page()
    p.staff(100.0, 60.0, 300.0)
    p.line(300.0, 100.0, 300.0, 120.0, 0.8)
    p.glyph("gClef", 63.0, 115.0)
    xs = (100.0, 125.0, 150.0) if between else (100.0, 150.0)
    for x in xs:
        yy = 112.5 if x == 125.0 else 110.0          # G below the A's
        p.glyph("noteheadBlack", x, yy)
        p.line(x + 5.6, yy, x + 5.6, yy - 17.5, 0.6)
    if over:
        p.curve(103.0, 106.5, 153.0, 106.5, -5.0)    # over the heads
    else:
        p.curve(103.0, 113.5, 153.0, 113.5, 5.0)     # under the heads
    lay, vp, doc = _layout(p)
    assert len(lay.lines[kind]) == 1 and len(lay.lines["tie" if kind == "slur" else "slur"]) == 0


@pytest.mark.parametrize("where", ["start", "end"])
def test_a_tie_broken_by_the_line_end(where):
    """Regression: the second half of a tie across a line break (from the
    line's start to its first note) was read as a slur, so the tied note
    sounded again."""
    p = FX.Page()
    p.staff(100.0, 60.0, 300.0)
    p.line(300.0, 100.0, 300.0, 120.0, 0.8)
    p.glyph("gClef", 63.0, 115.0)
    for x in (110.0, 150.0, 190.0):
        p.glyph("noteheadBlack", x, 110.0)
        p.line(x + 5.6, 110.0, x + 5.6, 92.5, 0.6)
    if where == "start":         # half an arc: its free end is the arc's lowest point
        p.curve(85.0, 116.0, 113.0, 113.5, 0.8)
    else:
        p.curve(193.0, 113.5, 225.0, 116.0, 0.8)
    lay, vp, doc = _layout(p)
    assert len(lay.lines["tie"]) == 1 and not lay.lines["slur"]


def test_a_tie_under_another_voice():
    """Regression: the upper voice's notes between the ends of a lower
    voice's tie (a third above it) made the tie a slur."""
    p = FX.Page()
    p.staff(100.0, 60.0, 300.0)
    p.line(300.0, 100.0, 300.0, 120.0, 0.8)
    p.glyph("gClef", 63.0, 115.0)
    p.glyph("noteheadHalf", 100.0, 110.0)                  # A4, lower voice
    p.glyph("noteheadHalf", 170.0, 110.0)
    for x in (125.0, 145.0):
        p.glyph("noteheadBlack", x, 105.0)                 # C5, upper voice
        p.line(x + 5.6, 105.0, x + 5.6, 87.5, 0.6)
    p.curve(103.0, 113.5, 173.0, 113.5, 3.0)               # under the A's
    lay, vp, doc = _layout(p)
    assert len(lay.lines["tie"]) == 1 and not lay.lines["slur"]


def test_a_tie_into_a_chord_with_a_second():
    """Regression: the other head of a second (beside the tied head) was
    taken for a note between the tie's ends, and the tie for a slur."""
    p = FX.Page()
    p.staff(100.0, 60.0, 300.0)
    p.line(300.0, 100.0, 300.0, 120.0, 0.8)
    p.glyph("gClef", 63.0, 115.0)
    hw = 5.9
    p.glyph("noteheadBlack", 100.0, 110.0)                 # A4
    p.line(100.0 + hw - 0.3, 110.0, 100.0 + hw - 0.3, 92.5, 0.6)
    p.glyph("noteheadBlack", 150.0, 112.5)                 # G4, left of the stem
    p.glyph("noteheadBlack", 150.0 + hw - 0.6, 110.0)      # A4, right of it
    p.line(150.0 + hw - 0.3, 112.5, 150.0 + hw - 0.3, 92.5, 0.6)
    p.curve(103.0, 113.5, 150.0 + hw + 1.0, 113.5, 3.0)
    lay, vp, doc = _layout(p)
    assert len(lay.lines["tie"]) == 1 and not lay.lines["slur"]


# ----------------------------------------------------------------------------- fallback
def test_no_vector_staves_means_raster():
    p = FX.Page()
    for k in range(6):
        p.glyph("noteheadBlack", 100.0 + 20 * k, 120.0)
    lay, vp, doc = _layout(p)
    assert V.decide(lay)[0] == "raster"


def test_unmapped_glyphs_mean_hybrid_or_raster():
    def page(n_unknown):
        p = FX.Page()
        p.staff(100.0, 60.0, 300.0)
        p.line(300.0, 100.0, 300.0, 120.0, 0.8)
        p.glyph("gClef", 63.0, 115.0)
        for k in range(6):
            p.glyph("noteheadBlack", 100.0 + 20 * k, 110.0)
        for k in range(n_unknown):
            p.glyph("mystery", 100.0 + 15 * k, 90.0)
        return p
    assert V.decide(_layout(page(0))[0])[0] == "vector"
    assert V.decide(_layout(page(2))[0])[0] == "hybrid"         # 2 of 9 unknown
    assert V.decide(_layout(page(12))[0])[0] == "raster"        # most unknown
    assert V.decide(_layout(page(2))[0], "vector")[0] == "hybrid"


def test_scanned_page_is_raster():
    """A page that is an image (a scan, perhaps with staff-like vectors on
    top) goes the raster way."""
    lay, vp, doc = _layout(FX.piano_page())
    vp.image_frac = 0.9
    assert V.decide(lay)[0] == "raster"


# ----------------------------------------------------------------------------- reading
def _read_fixture(names_="smufl"):
    from primavista import pages
    doc, pg = _page(FX.make_pdf(FX.piano_page(), names_))
    w, h = pg.get_size()

    def render(dpi):
        import numpy as np
        bm = pg.render(scale=dpi / 72.0, grayscale=True)
        a = np.asarray(bm.to_numpy())
        return np.ascontiguousarray(a.reshape(a.shape[0], a.shape[1], -1)[..., 0], np.uint8)
    src = pages.PageSource("fixture.pdf", render(72), render, 72, pdf_page=pg)
    pv = V.read_page(src)
    assert pv is not None and pv.mode == "vector"
    assert len(pv.systems) == 1
    res, st, tm = pv.systems[0].read(state={})
    return pv, res, doc


@pytest.mark.parametrize("names_", ["smufl", "lily"])
def test_a_system_read_from_vectors(names_):
    pv, res, doc = _read_fixture(names_)
    assert res.n_staves == 2
    assert len(res.measures) == 2
    assert res.time == (3, 4)

    def notes(m, staff):
        out = []
        for e in sorted(m.events, key=lambda e: e.x):
            if e.staff == staff and e.kind == "chord":
                out.append(sorted(n.midi for n in e.notes))
        return out
    m1, m2 = res.measures
    assert notes(m1, 1) == [[69], [71], [72]]
    assert notes(m1, 2) == [[48], [53, 57]]
    assert notes(m2, 1) == [[78]]
    assert [e.dur for e in m2.events if e.staff == 1 and e.kind == "chord"] == [3]


def test_text_from_the_pdf():
    """Dynamics as <dynamics>, italic text as words, the title."""
    pv, res, doc = _read_fixture()
    dirs = [d for m in res.measures for d in m.directions]
    assert [(d.kind, d.text) for d in dirs if d.kind == "dynamics"] == [("dynamics", "f")]
    assert ("words", "dolce") in [(d.kind, d.text) for d in dirs]
    assert V.title_of(pv.lay) == "Test Title"
    from primavista import musicxml
    root = musicxml.build(res)
    assert root.find(".//dynamics/f") is not None
    # the chord symbol over the second note
    h = [d for d in dirs if d.kind == "harmony"]
    assert len(h) == 1 and h[0].anchor is not None and [n.midi for n in h[0].anchor.notes] == [71]
    he = root.find(".//harmony")
    assert he.findtext("root/root-step") == "B" and he.findtext("root/root-alter") == "-1"
    assert he.findtext("kind") == "minor-seventh" and he.findtext("bass/bass-step") == "F"


def test_text_items_handed_over():
    """The PDF's text as plain records for the MusicXML text writer."""
    from primavista import vectext
    pv, res, doc = _read_fixture()
    items = vectext.text_items(pv.systems[0])
    got = {(t.kind, t.content, t.staff) for t in items}
    assert {("dynamic", "f", 1), ("text_other", "dolce", 1), ("chord_symbol", "Bbm7/F", 1),
            ("ending_number", "1", 1)} <= got
    assert all(t.confidence == 1.0 and len(t.box) == 4 for t in items)
    assert next(t for t in items if t.text == "dolce").attrs.get("font-style") == "italic"
    f = next(t for t in items if t.kind == "dynamic")
    assert 0 <= f.box[0] < f.box[2] and f.box[1] > 0         # under the treble, in the crop's pixels


@pytest.mark.parametrize("names_", ["smufl", "lily"])
def test_volta_number_in_the_music_font(names_):
    """Regression: LilyPond writes a volta's "1." with its music font's
    digits; only text-font numbers were read, the volta got a guessed number
    and the repeats could not be unfolded."""
    pv, res, doc = _read_fixture(names_)
    m1, m2 = res.measures
    assert not m1.ending and m2.ending and m2.ending[0] == "1"     # unread: 2


def test_chord_symbols_parsed():
    from primavista.text import parse_chord
    assert parse_chord("F#m7b5")["kind"] == "half-diminished"
    assert parse_chord("Gadd9")["kind"] == "major"
    assert parse_chord("C")["kind"] == "major" and parse_chord("C")["root"] == ("C", 0)
    assert parse_chord("Hello") is None


def test_multi_bar_rest_is_written_out():
    """A multi-bar rest's count (digits over the H-bar) becomes that many
    bars, the repeat that ends it on the last."""
    from fractions import Fraction as F
    from primavista import musicxml
    from primavista.model import Event, Measure, SystemResult
    m = Measure(x0=0.0, x1=100.0, length=F(4), nominal=F(4), cur_time=(4, 4), rep_end=True)
    m.events.append(Event(kind="rest", staff=1, voice=1, onset=F(0), dur=F(4), x=50.0, measure_rest=True))
    m.multi_rest = 5
    after = Measure(x0=100.0, x1=200.0, length=F(4), nominal=F(4))
    res = SystemResult(measures=[m, after], n_staves=1)
    out = musicxml._with_rest_bars(res)
    assert len(out) == 6 and out[5] is after
    assert all(len(x.events) == 1 and x.events[0].measure_rest for x in out[:5])
    assert [x.rep_end for x in out[:5]] == [False] * 4 + [True]
    ms = musicxml.build(res).findall(".//measure")
    assert len(ms) == 6 and ms[0].findtext("attributes/measure-style/multiple-rest") == "5"


def _system_xml(path, measures, first=True):
    """A one-part MusicXML system: measures as (start ending, stop ending,
    repeat start, repeat end) tuples."""
    import xml.etree.ElementTree as ET
    root = ET.Element("score-partwise", {"version": "4.0"})
    pl = ET.SubElement(root, "part-list")
    ET.SubElement(ET.SubElement(pl, "score-part", {"id": "P1"}), "part-name").text = "Music"
    part = ET.SubElement(root, "part", {"id": "P1"})
    for k, (start, stop, rs, re_) in enumerate(measures):
        m = ET.SubElement(part, "measure", {"number": str(k + 1)})
        if k == 0 and first:
            at = ET.SubElement(m, "attributes")
            ET.SubElement(at, "divisions").text = "1"
        if start or rs:
            bl = ET.SubElement(m, "barline", {"location": "left"})
            if start:
                ET.SubElement(bl, "ending", {"number": start, "type": "start"})
            if rs:
                ET.SubElement(bl, "repeat", {"direction": "forward"})
        n = ET.SubElement(m, "note")
        ET.SubElement(n, "rest", {"measure": "yes"})
        ET.SubElement(n, "duration").text = "4"
        if stop or re_:
            bl = ET.SubElement(m, "barline", {"location": "right"})
            if stop:
                ET.SubElement(bl, "ending", {"number": stop[0], "type": stop[1]})
            if re_:
                ET.SubElement(bl, "repeat", {"direction": "backward"})
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return str(path)


@pytest.mark.parametrize("carried", [False, True])
def test_a_volta_open_at_a_system_end_is_closed(tmp_path, carried):
    """Regression: a second volta drawn to the end of its system was left
    open when the next system has no bracket (LilyPond draws "2." over one
    bar), and the repeats could not be played out (half a piece lost)."""
    import xml.etree.ElementTree as ET
    from primavista import join
    a = _system_xml(tmp_path / "a.musicxml", [(None, None, True, False), ("1", ("1", "stop"), False, True),
                                              ("2", None, False, False)])
    b = _system_xml(tmp_path / "b.musicxml", [(None, ("2", "stop") if carried else None, False, False),
                                              (None, None, False, False)], first=False)
    out = tmp_path / "all.musicxml"
    join.join([a, b], str(out))
    ms = ET.parse(out).getroot().find("part").findall("measure")
    kinds = [[(e.get("number"), e.get("type")) for e in m.iter("ending")] for m in ms]
    if carried:
        assert kinds == [[], [("1", "start"), ("1", "stop")], [("2", "start")], [("2", "stop")], []]
    else:
        assert kinds == [[], [("1", "start"), ("1", "stop")], [("2", "start"), ("2", "discontinue")], [], []]
