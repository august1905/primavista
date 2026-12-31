"""A page is one piece of music: its meter, key and each staff's clef hold
from system to system unless the page draws a change. Systems without a time
signature share the meter all the page's bars read best in; a staff whose
clef went unread keeps (or, on a page's first system, takes from the next
system) the clef read for it; reader.read_images assembles again a system
read on a guess that a later system settled. Synthetic systems
(reader.toy: the glyph boxes a perfect detector returns, minus what a test
takes away)."""
import pytest
import xml.etree.ElementTree as ET

from primavista import assemble, musicxml, reader, toy

G, Fc, ALTO = ("G", 2, 0), ("F", 4, 0), ("C", 3, 0)


def _engrave(spec, drop=None, relabel=None):
    """A toy system; drop(glyph) -> True removes a glyph (the net missed it),
    relabel: {gid: (cls, score)} misreads one."""
    d = toy.engrave(spec)
    if drop:
        d.glyphs = [g for g in d.glyphs if not drop(g)]
    for g in d.glyphs:
        if relabel and g.gid in relabel:
            g.cls, g.score = relabel[g.gid]
    return d


def _midis(res, staff):
    return [n.midi for m in res.measures for e in m.events if e.kind == "chord" for n in e.notes
            if n.staff == staff]



# ----------------------------------------------------------------------------- meter
def _two_staff(measures, time=(3, 4), print_time=False):
    return {"staves": 2, "clefs": [G, Fc], "fifths": 0, "time": time, "print_time": print_time,
            "measures": measures}


SYS2 = _two_staff([{"voices": [(1, "C5/4 D5/4 E5/4"), (2, "C3/2.")]},
                   {"voices": [(1, "F5/2 E5/4"), (2, "G2/2.")]},
                   {"voices": [(1, "D5/4 E5/8 F5/8 G5/4"), (2, "C3/2.")]}])


def _misread_first_system():
    """A 3/4 system from the middle of a piece whose first bar the net misread
    as six beats (its three quarter heads seen hollow): alone, it reads best
    in 6/4."""
    spec = _two_staff([{"voices": [(1, "C5/4 D5/4 E5/4"), (2, "C3/2.")]},
                       {"voices": [(1, "G5/2 F5/4"), (2, "E3/2.")]}])
    d = toy.engrave(spec)
    heads = sorted((g for g in d.glyphs if g.cls == "notehead_black"), key=lambda g: (g.cx, g.cy))
    for h in heads[:3]:
        h.cls = "notehead_half"
    return d


def test_a_page_without_time_signature_takes_the_meter_its_bars_read_best_in(tmp_path):
    res, st, _ = assemble.assemble(toy.engrave(SYS2), state={})
    assert res.time_inferred and tuple(res.time) == (3, 4) and res.meter_open
    assert st["meter_inferred"] and st["meter_pool"]
    # written as the meter in force, not as a printed time signature
    p = tmp_path / "s.musicxml"
    musicxml.write(res, str(p))
    t = ET.parse(p).getroot().find("part/measure/attributes/time")
    assert t is not None and t.get("print-object") == "no"


def test_the_systems_of_a_page_pool_their_evidence_for_one_meter():
    d1 = _misread_first_system()
    res1, st1, _ = assemble.assemble(d1, state={})
    assert tuple(res1.time) == (6, 4)                  # alone, the misread bar wins
    res2, st2, _ = assemble.assemble(toy.engrave(SYS2), state=st1)
    # the next system's bars outweigh it: the page is in 3/4, and stays so
    assert tuple(res2.time) == (3, 4)
    t, lead = assemble.pooled_meter(st2)
    assert t == (3, 4) and lead > 0
    assert all(m.length == 3 for m in res2.measures)


def test_a_printed_time_signature_always_wins_over_the_pooled_meter():
    _, st1, _ = assemble.assemble(toy.engrave(SYS2), state={})
    spec = _two_staff([{"voices": [(1, "C5/4 D5/4 E5/4 F5/4"), (2, "C3/1")]},
                       {"voices": [(1, "G5/1"), (2, "C3/1")]}], time=(4, 4), print_time=True)
    res, st, _ = assemble.assemble(toy.engrave(spec), state=st1)
    assert tuple(res.time) == (4, 4) and res.printed_time and not res.time_inferred
    assert not st["meter_inferred"] and not st["meter_pool"]


def test_short_first_and_final_bars_do_not_change_the_meter():
    # (a page without a time signature is from inside the piece: its short
    # first bar is no pickup, yet it does not make the meter 1/4 or 4/4)
    spec = _two_staff([{"voices": [(1, "G4/4"), (2, "r/4")]},
                       {"voices": [(1, "C5/4 D5/4 E5/4"), (2, "C3/2.")]},
                       {"voices": [(1, "F5/2 E5/4"), (2, "G2/2.")]},
                       {"voices": [(1, "C5/2"), (2, "C3/2")]}])
    res, _, _ = assemble.assemble(toy.engrave(spec), state={})
    assert tuple(res.time) == (3, 4)
    assert [m.length for m in res.measures] == [1, 3, 3, 2]


def test_a_bar_read_too_long_freely_still_reads_in_the_meter():
    # an eighth rest read as a quarter: freely the bar is 3.5 beats long, which
    # the estimate takes for a bar too long for 3/4; solved in 3/4 it costs
    # little (the lengths bars read freely are always solved)
    spec = _two_staff([{"voices": [(1, "C5/4 D5/4 r/8 E5/8"), (2, "C3/2.")]},
                       {"voices": [(1, "F5/2 E5/4"), (2, "G2/2.")]}])
    d = toy.engrave(spec)
    rest = next(g for g in d.glyphs if g.cls == "rest_8th")
    rest.cls = "rest_quarter"
    res, _, _ = assemble.assemble(d, state={})
    assert tuple(res.time) == (3, 4) and [m.length for m in res.measures] == [3, 3]


def test_a_bar_read_badly_whatever_the_meter_says_little_against_one():
    # two bars read 3/4 cleanly; the middle one, a beat too long with a stray
    # rest in the bass, reads badly freely and worse in 3/4: a bar costs at
    # most what a misread bar costs in any meter, so it does not outweigh
    # the bars around it (Regression: OLiMPiC dev, such a system went 4/4)
    from primavista.detections import Glyph
    spec = _two_staff([{"voices": [(1, "C5/4 D5/4 E5/4"), (2, "C3/2.")]},
                       {"voices": [(1, "F5/4 G5/8 A5/8 B5/8 C6/8 D6/4"), (2, "G2/2.")]},
                       {"voices": [(1, "B5/4 A5/4 G5/4"), (2, "C3/2.")]}])
    d = toy.engrave(spec)
    h = sorted((g for g in d.glyphs if g.cls == "notehead_black" and g.cy < 230), key=lambda g: g.cx)[4]
    d.glyphs.append(Glyph("rest_8th", h.cx + 25, 280, 11, 20, 0.95, 9990, {}))
    res, _, _ = assemble.assemble(d, state={})
    assert tuple(res.time) == (3, 4)


FIVE_BARS = [{"voices": [(1, "C5/4 D5/4 E5/4"), (2, "C3/2.")]}, {"voices": [(1, "F5/2 E5/4"), (2, "G2/2.")]},
             {"voices": [(1, "D5/4 E5/8 F5/8 G5/4"), (2, "C3/2.")]}, {"voices": [(1, "E5/2."), (2, "C3/2.")]},
             {"voices": [(1, "C5/4 D5/4 E5/4"), (2, "G2/2.")]}]


def test_a_time_signature_no_bar_starts_with_leaves_the_bars_to_choose():
    # a head misread on the time digits stands before them: the first bar
    # does not start with the time signature, so it sets no meter, and the
    # system must not be left with none (Regression: OLiMPiC dev, a 9/8)
    from primavista.detections import Glyph
    d = toy.engrave(_two_staff(FIVE_BARS, print_time=True))
    low = max((g for g in d.glyphs if g.cls.startswith("ts_")), key=lambda g: g.cy)
    h = next(g for g in d.glyphs if g.cls == "notehead_black")
    d.glyphs.append(Glyph("notehead_black", low.cx - 0.3 * h.w, low.cy, h.w, h.h, 0.6, 9999, {}))
    res, _, _ = assemble.assemble(d, state={})
    assert tuple(res.time) == (3, 4)


def test_a_courtesy_time_signature_is_the_next_systems_and_this_one_still_chooses():
    from primavista.detections import Glyph
    spec = _two_staff(FIVE_BARS[:3])
    res0, _, a0 = assemble.assemble(toy.engrave(spec), state={})
    x_end = res0.measures[-1].x1
    d = toy.engrave(spec)
    for g in toy.engrave(dict(spec, print_time=True)).glyphs:
        if g.cls.startswith("ts_"):
            d.glyphs.append(Glyph("ts_2" if g.cls == "ts_3" else g.cls, x_end - 0.35 * a0.il, g.cy, g.w, g.h,
                                  0.95, 9000 + len(d.glyphs), {}))
    res, st, _ = assemble.assemble(d, state={})
    assert tuple(res.time) == (3, 4)
    assert tuple(st["time"]) == (2, 4) and not st["meter_inferred"]


def test_compound_meter_from_the_beaming():
    spec = _two_staff([{"voices": [(1, "D5/8 E5/8 F5/8 G5/4."), (2, "G2/4. D3/4.")]},
                       {"voices": [(1, "B5/8 A5/8 G5/8 F5/8 E5/8 D5/8"), (2, "G2/2.")]}], time=(6, 8))
    res, _, _ = assemble.assemble(toy.engrave(spec), state={"seen": True})
    assert tuple(res.time) == (6, 8)


def test_the_meter_decision_solves_a_bar_once_per_meter(monkeypatch):
    # a bar's reading in a meter is kept and put back, never solved again
    # (pages of four-staff systems took twice as long)
    seen = []
    orig = assemble.Assembler._solve_span

    def span(self, measures, sp, res, t):
        seen.extend((k, tuple(t) if t else None) for k in sp)
        return orig(self, measures, sp, res, t)
    monkeypatch.setattr(assemble.Assembler, "_solve_span", span)
    res, _, _ = assemble.assemble(_misread_first_system(), state={})
    assert seen and len(seen) == len(set(seen))
    assert tuple(res.time) == (6, 4)


def test_compound_beaming_in_sixteenths_reads_compound():
    # a 12/8 bar beamed in sixes of 16ths: compound beats, as groups of three
    # eighths are (the 16ths once went uncounted: 6/4)
    six = "C5/16 D5/16 E5/16 F5/16 G5/16 A5/16"
    spec = _two_staff([{"voices": [(1, " ".join([six] * 4)), (2, "C3/4. G2/4. C3/4. G2/4.")]}], time=(12, 8))
    res, _, _ = assemble.assemble(toy.engrave(spec), state={})
    assert tuple(res.time) == (12, 8)


@pytest.mark.parametrize("time", [(3, 4), (6, 8), (2, 4)])
def test_a_time_signature_with_unread_digits_chooses_among_their_readings(time):
    # bars that say nothing of the meter (whole-bar rests) under a time
    # signature whose digits were seen but not read: the meter is one the
    # digits could read as, not the commonest
    from test_assembly import _weak_time_digits
    bars = [{"voices": [(1, "R"), (2, "R")]}] * 2
    d = _weak_time_digits(toy.engrave(_two_staff(bars, time=time, print_time=True)), 0.35)
    res, _, _ = assemble.assemble(d, state={})
    assert tuple(res.time) == time
    res, _, _ = assemble.assemble(toy.engrave(_two_staff(bars, time=time)), state={})
    assert tuple(res.time) == (4, 4)


# ----------------------------------------------------------------------------- clefs
QUARTET = {"staves": 4, "clefs": [G, G, ALTO, Fc], "fifths": -1, "time": (4, 4), "print_time": False,
           "measures": [{"voices": [(1, "F5/2 A5/2"), (2, "C5/2 F5/2"), (3, "A4/4 G4/4 F4/4 E4/4"),
                                    (4, "F3/1")]},
                        {"voices": [(1, "G5/1"), (2, "Bb4/1"), (3, "D4/2 C4/2"), (4, "C3/1")]}]}
VIOLA = [69, 67, 65, 64, 62, 60]
# the same without a key signature: nothing but the clef glyph tells the clef
QUARTET_C = dict(QUARTET, fifths=0)


def test_quartet_system_with_an_alto_clef():
    res, st, _ = assemble.assemble(toy.engrave(QUARTET), state={})
    assert res.clefs[2] == ALTO and res.clef_src == ["printed"] * 4
    assert _midis(res, 3) == VIOLA
    assert st["clef_src"] == ["printed"] * 4


def _no_viola_clef(g):
    return g.cls == "clef_C"


def test_a_clef_missed_at_a_system_start_is_kept_from_the_system_before():
    _, st1, _ = assemble.assemble(toy.engrave(QUARTET_C), state={})
    res, st, _ = assemble.assemble(_engrave(QUARTET_C, drop=_no_viola_clef), state=st1)
    assert res.clefs[2] == ALTO and res.clef_src[2] == "carried" and _midis(res, 3) == VIOLA


def test_a_clef_missed_on_the_first_system_is_a_guess():
    res, st, _ = assemble.assemble(_engrave(QUARTET_C, drop=_no_viola_clef), state={})
    assert res.clef_src[2] == "default" and res.clefs[2] != ALTO
    # carried on, it stays a guess until a system reads the staff's clef
    res2, st2, _ = assemble.assemble(_engrave(QUARTET_C, drop=_no_viola_clef), state=st)
    assert res2.clef_src[2] == "default"
    res3, st3, _ = assemble.assemble(toy.engrave(QUARTET_C), state=st2)
    assert res3.clef_src[2] == "printed" and st3["clef_src"][2] == "printed"


def test_one_clef_seen_as_two_is_the_one_the_net_is_surer_of():
    d = toy.engrave(QUARTET)
    c = next(g for g in d.glyphs if g.cls == "clef_C")
    from primavista.detections import Glyph
    d.glyphs.append(Glyph("clef_F", c.cx - 3, c.cy - 4, c.w, c.h, 0.55, 9999, {}))
    c.score = 0.9
    res, _, _ = assemble.assemble(d, state={})
    assert res.clefs[2] == ALTO and _midis(res, 3) == VIOLA


def _viola_as(cls):
    return lambda d: {g.gid: (cls, 0.8) for g in d.glyphs if g.cls == "clef_C"}


def _relabel(spec, how):
    d = toy.engrave(spec)
    lab = how(d)
    for g in d.glyphs:
        if g.gid in lab:
            g.cls, g.score = lab[g.gid]
    return d


QUARTET_3S = dict(QUARTET, fifths=3, measures=[
    {"voices": [(1, "E5/2 A5/2"), (2, "C#5/2 E5/2"), (3, "A4/4 G#4/4 F#4/4 E4/4"), (4, "A2/1")]},
    {"voices": [(1, "B5/1"), (2, "D5/1"), (3, "D4/2 C#4/2"), (4, "E3/1")]}])
VIOLA_3S = [69, 68, 66, 64, 62, 61]


def test_an_alto_clef_read_as_a_bass_or_treble_clef_is_told_by_the_key_signature():
    # the key signature's accidentals stand where an alto clef puts them, and
    # the other staves read that key: the clef is an alto clef
    for spec, viola in ((QUARTET, VIOLA), (QUARTET_3S, VIOLA_3S)):
        for cls in ("clef_F", "clef_G"):
            res, st, _ = assemble.assemble(_relabel(spec, _viola_as(cls)), state={})
            assert res.clefs[2] == ALTO and _midis(res, 3) == viola, (spec["fifths"], cls)
            assert res.key == spec["fifths"] and res.clef_src[2] == "printed"
            assert any("stands where a C3 clef" in x for x in res.log)


def test_a_missed_clef_on_a_first_system_is_told_by_the_key_signature():
    res, st, _ = assemble.assemble(_engrave(QUARTET_3S, drop=_no_viola_clef), state={})
    assert res.clefs[2] == ALTO and res.clef_src[2] == "keyed" and _midis(res, 3) == VIOLA_3S
    # it settles the staff's clef for the systems after
    res2, _, _ = assemble.assemble(_engrave(QUARTET_3S, drop=_no_viola_clef), state=st)
    assert res2.clefs[2] == ALTO and res2.clef_src[2] == "carried"


def test_the_key_signature_keeps_clefs_read_right_and_says_nothing_without_accidentals():
    # read right: unchanged (the cello's bass clef, the violins' treble)
    res, _, _ = assemble.assemble(toy.engrave(QUARTET_3S), state={})
    assert res.clefs == [G, G, ALTO, Fc] and not any("stands where" in x for x in res.log)
    # no key signature: no evidence, the clef read stands
    plain = dict(QUARTET, fifths=0, measures=[{"voices": [(1, "E5/1"), (2, "C5/1"), (3, "A4/1"), (4, "A2/1")]}])
    res, _, _ = assemble.assemble(_relabel(plain, _viola_as("clef_F")), state={})
    assert res.clefs[2] == Fc


def test_a_staff_keeps_its_clef_when_the_other_staves_show_no_key_signature():
    # the other staves read no key signature: the piece is in C, and the two
    # sharps after the first violin's clef (standing where an alto clef's
    # key would put them, a step off a treble clef's) are no key signature
    # of an alto clef. Regression: quartet camera pages, violins read in
    # alto clefs and their pages in the key that gave
    d = toy.engrave(QUARTET_3S)
    first = min(g.cx for g in d.glyphs if g.cls.startswith("notehead"))
    keys = sorted((g for g in d.glyphs if g.cls == "acc_sharp" and g.cx < first), key=lambda g: (g.cy > 300, g.cx))
    for g in keys[:2]:
        g.cy += 0.5 * d.interline
    gone = {id(g) for g in keys[2:]}
    d.glyphs = [g for g in d.glyphs if id(g) not in gone]
    res, _, _ = assemble.assemble(d, state={})
    assert res.clefs[0] == G and not any("stands where" in x for x in res.log)
    assert not res.key


def test_a_staff_alone_takes_the_clef_its_key_signature_shows():
    viola = {"staves": 1, "clefs": [ALTO], "fifths": -3, "time": (4, 4), "print_time": True,
             "measures": [{"voices": [(1, "Eb4/4 D4/4 C4/4 Bb3/4")]}, {"voices": [(1, "Ab3/1")]}]}
    res, _, _ = assemble.assemble(_relabel(viola, _viola_as("clef_G")), state={})
    assert res.clefs[0] == ALTO and _midis(res, 1) == [63, 62, 60, 58, 56]


# ----------------------------------------------------------------------------- key signatures
def _grand(fifths, treble, bass, time=(4, 4), print_time=True):
    return {"staves": 2, "clefs": [G, Fc], "fifths": fifths, "time": time, "print_time": print_time,
            "measures": [{"voices": [(1, treble), (2, bass)]}]}


def _key_glyphs(d, staff_below):
    """The key's accidentals of the upper (False) or lower (True) staff, left to right."""
    first = min(g.cx for g in d.glyphs if g.cls.startswith("notehead"))
    ys = sorted({round(g.cy) for g in d.glyphs if g.cls.startswith("clef_")})
    mid = (ys[0] + ys[-1]) / 2
    return sorted((g for g in d.glyphs if g.cls in ("acc_sharp", "acc_flat") and g.cx < first
                   and (g.cy > mid) == staff_below), key=lambda g: g.cx)


def test_a_key_one_staff_lost_accidentals_of_is_the_key_the_other_staff_reads():
    # the bass staff's run of sharps stops at a faint third sharp: the key is
    # the same on every staff, and the treble's four sharps, none a note's,
    # are the key. Regression: OLiMPiC dev, 4 sharps read as the bass's 2
    spec = _grand(4, "D#5/4 E5/4 F#5/4 G#5/4", "E3/1")
    d = toy.engrave(spec)
    gone = {id(g) for g in _key_glyphs(d, True)[2:]}
    d.glyphs = [g for g in d.glyphs if id(g) not in gone]
    res, _, _ = assemble.assemble(d, state={})
    assert res.key == 4 and _midis(res, 1) == [75, 76, 78, 80]


def test_a_note_accidental_after_the_key_does_not_lengthen_it():
    # the treble's first note's sharp stands where the key's second sharp
    # would go, its head right after it: a note's accidental, so the key is
    # the one sharp both staves read
    spec = _grand(1, "C#5/4 D5/4 E5/4 F#5/4", "G2/1", print_time=False)
    d = toy.engrave(spec)
    f_sharp = _key_glyphs(d, False)[0]
    il = d.interline
    acc = min((g for g in d.glyphs if g.cls == "acc_sharp" and g.cx > f_sharp.cx + 0.5 * il
               and abs(g.cy - f_sharp.cy) < 4 * il), key=lambda g: g.cx)
    head = min((g for g in d.glyphs if g.cls.startswith("notehead") and g.cx > acc.cx
                and abs(g.cy - acc.cy) < 0.5 * il), key=lambda g: g.cx)
    dx = (f_sharp.x1 + 0.3 * il + acc.w / 2) - acc.cx
    for g in d.glyphs:          # the first note's column, moved up to the key
        if acc.x0 - 0.1 * il <= g.cx <= head.x1 + 0.6 * il and abs(g.cy - f_sharp.cy) < 6 * il:
            g.cx += dx
    res, _, _ = assemble.assemble(d, state={})
    assert res.key == 1 and 73 in _midis(res, 1)


def test_a_stray_head_left_of_the_opening_clef_is_no_music():
    # a speck in the margin read as a head: the key after the clef (here
    # read on one staff only, and no time signature) is still the system's
    # opening key.
    # Regression: OLiMPiC dev, the key taken for a key change "after the
    # music", not on every staff, and dropped
    import copy
    spec = _grand(-1, "Bb4/4 C5/4 D5/4 F5/4", "C3/1", print_time=False)
    d = toy.engrave(spec)
    gone = {id(g) for g in _key_glyphs(d, True)}
    d.glyphs = [g for g in d.glyphs if id(g) not in gone]
    clef = min((g for g in d.glyphs if g.cls == "clef_G"), key=lambda g: g.cx)
    speck = copy.copy(next(g for g in d.glyphs if g.cls == "notehead_black"))
    speck.cx, speck.cy = clef.x0 - 1.5 * d.interline, clef.cy + d.interline
    d.glyphs.append(speck)
    res, _, _ = assemble.assemble(d, state={})
    assert res.key == -1 and _midis(res, 1) == [70, 72, 74, 77]


def test_a_key_accidental_also_read_as_a_rest_is_still_the_key():
    # the treble's key sharp read as an 8th rest: the bass's key sharp, right
    # after its clef and before its first note, is the opening key
    spec = _grand(1, "G4/4 A4/4 B4/4 F#5/4", "G2/1")
    d = toy.engrave(spec)
    sharp = _key_glyphs(d, False)[0]
    sharp.cls = "rest_8th"
    clef = max((g for g in d.glyphs if g.cls == "clef_F"), key=lambda g: g.cy)
    sharp.cx = clef.x1 + 0.2 * d.interline + sharp.w / 2
    res, _, _ = assemble.assemble(d, state={})
    assert res.key == 1 and 78 in _midis(res, 1)


def test_a_page_key_printed_in_full_fills_a_system_that_lost_one_accidental():
    # a page is one piece: a later system whose key lost its last sharp on
    # every staff (faint print) keeps the key the systems before printed in
    # full; read alone it would read the shorter key
    first = _grand(3, "C#5/4 D5/4 E5/4 F#5/4", "A2/1", print_time=False)
    later = _grand(3, "G#4/4 A4/4 B4/4 C#5/4", "E3/1", print_time=False)
    d1 = toy.engrave(first)
    _, st, _ = assemble.assemble(d1, state={})
    assert st["fifths"] == 3 and st["key_full"] == 1

    def faint():
        d = toy.engrave(later)
        gone = {id(g) for b in (False, True) for g in _key_glyphs(d, b)[2:]}
        d.glyphs = [g for g in d.glyphs if id(g) not in gone]
        return d
    alone, _, _ = assemble.assemble(faint(), state={})
    assert alone.key == 2
    res, st2, _ = assemble.assemble(faint(), state=st)
    assert res.key == 3 and _midis(res, 1) == [68, 69, 71, 73]
    assert st2["fifths"] == 3 and st2["key_full"] == 1


# ----------------------------------------------------------------------------- tuplets (simile)
TRIPLETS_34 = _two_staff([{"voices": [(1, "3n( C5/8 D5/8 E5/8 ) 3n( F5/8 E5/8 D5/8 ) 3n( C5/8 D5/8 E5/8 )"),
                                      (2, "3n( C3/8 E3/8 G3/8 ) 3n( C3/8 E3/8 G3/8 ) 3n( C3/8 E3/8 G3/8 )")]}] * 3)


def test_a_system_in_unmarked_triplets_reads_its_simple_meter():
    # no number printed (left out after the first ones, simile): the
    # triplets are one decision for the system, not one per bar, and groups
    # read as triplets are no compound beats. Regression: OLiMPiC dev, 3/4
    # in unmarked triplets read as 9/8
    d = toy.engrave(TRIPLETS_34)
    res, st, _ = assemble.assemble(d, state={})
    n, exact, _ = toy.compare(res, d.truth)
    assert res.time == (3, 4) and exact == n
    assert st["tuplet_shapes"]          # read as tuplets: carried to the next system


def test_a_tuplet_read_in_a_system_before_carries_to_the_next():
    # the first system prints its triplets' 3; the next leaves it out: the
    # shape read as a triplet before is the passage's pattern, cheap to read
    # so again (and carried on)
    def spec(mark, print_time):
        return {"staves": 2, "clefs": [G, Fc], "fifths": 0, "time": (4, 4), "print_time": print_time,
                "measures": [{"voices": [(1, f"{mark}( C5/8 D5/8 E5/8 ) F5/4 G5/2"), (2, "C3/1")]}] * 2}
    _, st, _ = assemble.assemble(toy.engrave(spec("3", True)), state={})
    assert len(st["tuplet_shapes"]) == 1
    costs = {}
    for name, state in (("alone", {"time": [4, 4]}), ("after", st)):
        d = toy.engrave(spec("3n", False))
        res, st2, _ = assemble.assemble(d, state=dict(state))
        n, exact, _ = toy.compare(res, d.truth)
        assert exact == n
        costs[name] = sum(m.cost for m in res.measures)
    assert costs["after"] < 0.5 * costs["alone"]
    assert [k for k, _ in st2["tuplet_shapes"]] == [k for k, _ in st["tuplet_shapes"]]


def test_an_inferred_tuplet_carries_as_far_as_it_was_borne_out():
    # a shape the system before read as a triplet in one group without a
    # number counts once here, not as a printed number: one misread group
    # cannot set the pattern for the page
    shape = [["chord", "1/2"]] * 3
    spec = {"staves": 2, "clefs": [G, Fc], "fifths": 0, "time": (4, 4), "print_time": False,
            "measures": [{"voices": [(1, "3n( C5/8 D5/8 E5/8 ) F5/4 G5/2"), (2, "C3/1")]}] * 2}
    cost = {}
    for name, carried in (("alone", []), ("once", [[shape, 1]]), ("printed", [[shape, assemble.SIMILE_PRINTED]])):
        d = toy.engrave(spec)
        res, _, _ = assemble.assemble(d, state={"time": [4, 4], "tuplet_shapes": carried})
        n, exact, _ = toy.compare(res, d.truth)
        assert exact == n
        cost[name] = sum(m.cost for m in res.measures)
    assert cost["printed"] < cost["once"] < cost["alone"]


# ----------------------------------------------------------------------------- read_images settles guesses
def _fake_reader(monkeypatch, systems):
    """read_array reading the toy systems `systems` (detections) in turn, with
    no network; keeps them for a second assembly as the real one does."""
    calls = {"n": 0}

    def fake(gray, model, state=None, log=None, expect=None, keep=None):
        d = systems[calls["n"]]
        calls["n"] += 1
        if keep is not None:
            keep["dets"], keep["system"] = d, None
        res, st, _ = assemble.assemble(d, state=state)
        return res, st, {"staff": 0.0, "net": 0.0, "assemble": 0.0}
    monkeypatch.setattr(reader, "read_array", fake)
    monkeypatch.setattr(reader, "load_model", lambda *a, **k: None)
    monkeypatch.setattr(reader._dets, "read_gray", lambda p: [[0]])


def _clef_lines(path, number):
    root = ET.parse(path).getroot()
    return [(c.findtext("sign"), c.findtext("line")) for c in root.iter("clef") if c.get("number") == str(number)]


def test_the_first_systems_clef_guess_is_settled_by_the_next_system(tmp_path, monkeypatch):
    _fake_reader(monkeypatch, [_engrave(QUARTET_C, drop=_no_viola_clef), _engrave(QUARTET_C, drop=_no_viola_clef),
                               toy.engrave(QUARTET_C)])
    imgs = [str(tmp_path / f"system_{k}.png") for k in range(1, 4)]
    logs = []
    got = reader.read_images(imgs, str(tmp_path), log=logs.append, state={})
    for p in imgs:
        assert _clef_lines(got[p][0], 3) == [("C", "3")]
    assert any("read again" in m for m in logs)


def test_a_clef_a_later_key_signature_shows_settles_the_guess_before(tmp_path, monkeypatch):
    # the first system shows no key (and its viola clef went unread); the
    # second's key signature shows the viola's alto clef
    _fake_reader(monkeypatch, [_engrave(QUARTET_C, drop=_no_viola_clef), _engrave(QUARTET_3S, drop=_no_viola_clef)])
    imgs = [str(tmp_path / f"system_{k}.png") for k in range(1, 3)]
    got = reader.read_images(imgs, str(tmp_path), log=lambda *a: None, state={})
    for p in imgs:
        assert _clef_lines(got[p][0], 3) == [("C", "3")]


def test_the_pages_meter_is_settled_for_the_systems_read_before(tmp_path, monkeypatch):
    _fake_reader(monkeypatch, [_misread_first_system(), toy.engrave(SYS2)])
    imgs = [str(tmp_path / f"system_{k}.png") for k in range(1, 3)]
    got = reader.read_images(imgs, str(tmp_path), log=lambda *a: None, state={})
    for p in imgs:
        t = ET.parse(got[p][0]).getroot().find("part/measure/attributes/time")
        assert (t.findtext("beats"), t.findtext("beat-type"), t.get("print-object")) == ("3", "4", "no")
