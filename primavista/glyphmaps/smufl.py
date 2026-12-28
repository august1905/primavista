"""SMuFL code points (Standard Music Font Layout, w3c.github.io/smufl) -> the
reader's classes (train/taxonomy.py names).

Fonts that follow SMuFL (Bravura, Leland, Petaluma, Leipzig, Gootville,
Gonville, Sebastian, MuseScore's MScore / Emmentaler, the Finale SMuFL
fonts, Dorico's) put each symbol at a fixed code point in the Private Use
Area, so a PDF that keeps the code points (a ToUnicode map, or a font whose
glyph names are the SMuFL names or uniXXXX) names every symbol exactly.

lookup(cp) -> (cls, role) or None:
  cls   a taxonomy class, or None for a part of a bigger object (a digit of
        a number, a letter of a dynamic) that `role` describes;
  role  None, or ("ts", digit) a time-signature digit, ("tuplet", digit),
        ("finger", digit), ("dyn", letters), ("ottava", "8va"|"8vb"|"15ma"|
        "15mb"|"8"|"15"), ("metro", text) a metronome-mark note, ("stem",),
        ("staff",), ("barline", kind), ("wiggle", "trill"|"arpeggio"|"other").
"""
from __future__ import annotations

_T = {}


def _put(cp, cls, role=None):
    _T[cp] = (cls, role)


def _range(a, b, cls, role=None):
    for cp in range(a, b + 1):
        _put(cp, cls, role)


# brackets and braces (E000-E00F)
_put(0xE000, "brace")
_put(0xE001, "brace")
_range(0xE002, 0xE006, "bracket")
# staves drawn as glyphs (E010-E02F)
_range(0xE010, 0xE02F, None, ("staff",))
# barlines (E030-E03F)
for cp, k in ((0xE030, "thin"), (0xE031, "double"), (0xE032, "final"), (0xE033, "reverse_final"),
              (0xE034, "thick"), (0xE035, "thick_thick"), (0xE036, "thin"), (0xE037, "thin"),
              (0xE038, "thin"), (0xE039, "thin")):
    _put(cp, None, ("barline", k))
# repeats (E040-E04F)
_put(0xE040, None, ("barline", "repeat_left"))
_put(0xE041, None, ("barline", "repeat_right"))
_put(0xE042, None, ("barline", "repeat_both"))
_put(0xE043, "repeat_dots")
_put(0xE044, "repeat_dots", ("repeat_dot",))
_put(0xE045, "text_other")          # dal segno (D.S.)
_put(0xE046, "text_other")          # da capo (D.C.)
_put(0xE047, "segno")
_put(0xE048, "coda")
_put(0xE049, "coda")
_put(0xE04A, "segno")
_put(0xE04B, "segno")
# clefs (E050-E07F)
_put(0xE050, "clef_G")
_put(0xE051, "clef_G8vb")           # 15mb: closest class
_put(0xE052, "clef_G8vb")
_put(0xE053, "clef_G8va")
_put(0xE054, "clef_G8va")           # 15ma
_put(0xE055, "clef_G8vb")
_put(0xE056, "clef_G8vb")
_put(0xE057, "clef_G8vb")
_put(0xE058, "clef_G")
_put(0xE059, "clef_G")
_range(0xE05C, 0xE061, "clef_C")
_put(0xE062, "clef_F")
_put(0xE063, "clef_F8vb")
_put(0xE064, "clef_F8vb")
_put(0xE065, "clef_F")
_put(0xE066, "clef_F")
_range(0xE069, 0xE06C, "clef_perc")
_put(0xE07A, "clef_G")              # clef changes (smaller)
_put(0xE07B, "clef_C")
_put(0xE07C, "clef_F")
# time signatures (E080-E09F)
for d in range(10):
    _put(0xE080 + d, None, ("ts", d))
_put(0xE08A, "ts_common")
_put(0xE08B, "ts_cut")
_range(0xE08C, 0xE09F, None, ("ts_other",))
# noteheads (E0A0-E0FF)
_put(0xE0A0, "notehead_breve")
_put(0xE0A1, "notehead_breve")
_put(0xE0A2, "notehead_whole")
_put(0xE0A3, "notehead_half")
_put(0xE0A4, "notehead_black")
_range(0xE0A6, 0xE0A9, "notehead_x")
_put(0xE0AA, "notehead_x")
_range(0xE0B0, 0xE0B3, "notehead_x")
_put(0xE0B8, "notehead_half")       # square white
_put(0xE0B9, "notehead_black")      # square black
# diamond heads (harmonics): a pitch like any head
_put(0xE0D8, "notehead_breve")
_put(0xE0D9, "notehead_whole")
_range(0xE0DA, 0xE0DB, "notehead_half")
_range(0xE0DC, 0xE0DD, "notehead_black")
_range(0xE0DE, 0xE0DF, "notehead_half")
_put(0xE0CE, "parenthesis")         # notehead parentheses
_put(0xE0CF, "parenthesis")
_put(0xE0F5, "parenthesis")
_put(0xE0F6, "parenthesis")
# individual notes, beamed groups (E1D0-E20F): metronome marks and text
_range(0xE1D0, 0xE1E6, None, ("metro", "note"))
_put(0xE1E7, "dot_augmentation")    # augmentationDot
_range(0xE1F0, 0xE20F, None, ("metro", "note"))
# stems (E210-E21F)
_range(0xE210, 0xE21F, None, ("stem",))
# tremolos (E220-E23F)
_range(0xE220, 0xE22F, "tremolo")
# flags (E240-E25F)
_put(0xE240, "flag_8th_up")
_put(0xE241, "flag_8th_down")
_put(0xE242, "flag_16th_up")
_put(0xE243, "flag_16th_down")
_put(0xE244, "flag_32nd_up")
_put(0xE245, "flag_32nd_down")
_put(0xE246, "flag_64th_up")
_put(0xE247, "flag_64th_down")
for cp in range(0xE248, 0xE250, 2):
    _put(cp, "flag_64th_up")
    _put(cp + 1, "flag_64th_down")
# standard accidentals (E260-E26F)
_put(0xE260, "acc_flat")
_put(0xE261, "acc_natural")
_put(0xE262, "acc_sharp")
_put(0xE263, "acc_double_sharp")
_put(0xE264, "acc_double_flat")
_put(0xE265, "acc_sharp")           # triple sharp: no class
_put(0xE266, "acc_flat")
_put(0xE267, "acc_natural")         # natural-flat
_put(0xE268, "acc_natural")         # natural-sharp
_put(0xE269, "acc_double_sharp")    # sharp-sharp
_range(0xE26A, 0xE26D, "parenthesis")
# articulation (E4A0-E4BF)
_put(0xE4A0, "accent")
_put(0xE4A1, "accent")
_put(0xE4A2, "dot_staccato")
_put(0xE4A3, "dot_staccato")
_put(0xE4A4, "tenuto")
_put(0xE4A5, "tenuto")
_range(0xE4A6, 0xE4AB, "artic_other")  # staccatissimo
_put(0xE4AC, "marcato")
_put(0xE4AD, "marcato")
_range(0xE4AE, 0xE4BF, "artic_other")
# holds and pauses (E4C0-E4DF)
_range(0xE4C0, 0xE4CD, "fermata")
_range(0xE4CE, 0xE4D6, "breath_caesura")
# rests (E4E0-E4FF)
_put(0xE4E0, "rest_whole")
_put(0xE4E1, "rest_whole")
_put(0xE4E2, "rest_whole")           # breve rest: labelled whole in training
_put(0xE4E3, "rest_whole")
_put(0xE4E4, "rest_half")
_put(0xE4E5, "rest_quarter")
_put(0xE4E6, "rest_8th")
_put(0xE4E7, "rest_16th")
_put(0xE4E8, "rest_32nd")
_put(0xE4E9, "rest_64th")
_range(0xE4EA, 0xE4ED, "rest_64th")
_range(0xE4EE, 0xE4F1, "rest_multi")
_put(0xE4F2, "rest_quarter")
_put(0xE4F3, "rest_whole")
_put(0xE4F4, "rest_whole")
_put(0xE4F5, "rest_half")
_put(0xE4F6, "rest_quarter")
# octaves (E510-E51F)
_put(0xE510, None, ("ottava", "8"))
_put(0xE511, None, ("ottava", "8va"))
_put(0xE512, None, ("ottava", "8vb"))
_put(0xE513, None, ("ottava", "8vb"))
_put(0xE514, None, ("ottava", "15"))
_put(0xE515, None, ("ottava", "15ma"))
_put(0xE516, None, ("ottava", "15mb"))
_put(0xE517, None, ("ottava", "15"))     # 22: no class, nearest
_range(0xE518, 0xE519, None, ("ottava", "15ma"))
_range(0xE51A, 0xE51B, None, ("ottava_paren",))
_put(0xE51C, None, ("ottava", "8vb"))
_put(0xE51D, None, ("ottava", "15mb"))
_put(0xE51E, None, ("ottava", "15mb"))
# dynamics (E520-E54F)
_DYN = {0xE520: "p", 0xE521: "m", 0xE522: "f", 0xE523: "r", 0xE524: "s", 0xE525: "z", 0xE526: "n",
        0xE527: "pppppp", 0xE528: "ppppp", 0xE529: "pppp", 0xE52A: "ppp", 0xE52B: "pp", 0xE52C: "mp",
        0xE52D: "mf", 0xE52E: "pf", 0xE52F: "ff", 0xE530: "fff", 0xE531: "ffff", 0xE532: "fffff",
        0xE533: "ffffff", 0xE534: "fp", 0xE535: "fz", 0xE536: "sf", 0xE537: "sfp", 0xE538: "sfpp",
        0xE539: "sfz", 0xE53A: "sfzp", 0xE53B: "sffz", 0xE53C: "rf", 0xE53D: "rfz"}
for cp, s in _DYN.items():
    _put(cp, None, ("dyn", s))
_range(0xE53E, 0xE54F, "dynamic")
# common ornaments (E560-E56F)
_range(0xE560, 0xE565, None, ("grace_note",))
_put(0xE566, "trill")
_range(0xE567, 0xE56F, "ornament_other")
_range(0xE570, 0xE5DF, "ornament_other")   # baroque ornaments, ornament components, precomposed
# brass, string, plucked, vocal, keyboard and harp techniques (E5E0-E6BF)
_range(0xE5E0, 0xE62F, "artic_other")
_range(0xE660, 0xE67F, "pedal_mark")
_range(0xE680, 0xE6BF, "artic_other")
# arpeggiation (E630-E63F)
_range(0xE630, 0xE632, "arpeggio")
# keyboard techniques (E650-E67F): pedal marks
_range(0xE650, 0xE65F, "pedal_mark")
# tuplets (E880-E88F)
for d in range(10):
    _put(0xE880 + d, None, ("tuplet", d))
_put(0xE88A, None, ("tuplet_colon",))
# multi-segment lines (EAA0-EB0F): trill and arpeggio wiggles
_range(0xEAA0, 0xEAA8, None, ("wiggle", "trill"))
_range(0xEAA9, 0xEAB0, None, ("wiggle", "arpeggio"))
_range(0xEAB1, 0xEB0F, None, ("wiggle", "other"))
# metronome marks (ECA0-ECBF)
_range(0xECA0, 0xECBF, None, ("metro", "note"))
# fingering (ED10-ED2F)
for d in range(10):
    _put(0xED10 + d, None, ("finger", d))
_range(0xED1A, 0xED2F, "fingering")


def lookup(cp):
    """(cls, role) of a SMuFL code point, or None if not mapped."""
    return _T.get(cp)


def is_smufl_range(cp):
    """In the SMuFL part of the Private Use Area."""
    return 0xE000 <= cp <= 0xF8FF


def code_of_name(name):
    """Code point of a glyph named 'uniE0A4' / 'u1D11E' (fonts subset with
    their Unicode names), else None."""
    if not name:
        return None
    n = name.split(".")[0]
    try:
        if n.startswith("uni") and len(n) == 7:
            return int(n[3:], 16)
        if n.startswith("u") and len(n) in (5, 6, 7):
            return int(n[1:], 16)
    except ValueError:
        return None
    return None


# SMuFL glyph names (fonts that keep them: some Bravura / Leland subsets)
NAMES = {
    "noteheadBlack": 0xE0A4, "noteheadHalf": 0xE0A3, "noteheadWhole": 0xE0A2, "noteheadDoubleWhole": 0xE0A0,
    "noteheadXBlack": 0xE0A9, "noteheadXHalf": 0xE0A8, "noteheadXWhole": 0xE0A7,
    "gClef": 0xE050, "fClef": 0xE062, "cClef": 0xE05C, "gClef8vb": 0xE052, "gClef8va": 0xE053,
    "fClef8vb": 0xE064, "unpitchedPercussionClef1": 0xE069, "gClefChange": 0xE07A, "fClefChange": 0xE07C,
    "cClefChange": 0xE07B,
    "accidentalFlat": 0xE260, "accidentalNatural": 0xE261, "accidentalSharp": 0xE262,
    "accidentalDoubleSharp": 0xE263, "accidentalDoubleFlat": 0xE264,
    "restWhole": 0xE4E3, "restHalf": 0xE4E4, "restQuarter": 0xE4E5, "rest8th": 0xE4E6, "rest16th": 0xE4E7,
    "rest32nd": 0xE4E8, "rest64th": 0xE4E9, "restDoubleWhole": 0xE4E2, "restHBar": 0xE4EE,
    "flag8thUp": 0xE240, "flag8thDown": 0xE241, "flag16thUp": 0xE242, "flag16thDown": 0xE243,
    "flag32ndUp": 0xE244, "flag32ndDown": 0xE245, "flag64thUp": 0xE246, "flag64thDown": 0xE247,
    "augmentationDot": 0xE1E7, "timeSigCommon": 0xE08A, "timeSigCutCommon": 0xE08B,
    "articAccentAbove": 0xE4A0, "articAccentBelow": 0xE4A1, "articStaccatoAbove": 0xE4A2,
    "articStaccatoBelow": 0xE4A3, "articTenutoAbove": 0xE4A4, "articTenutoBelow": 0xE4A5,
    "articMarcatoAbove": 0xE4AC, "articMarcatoBelow": 0xE4AD, "fermataAbove": 0xE4C0, "fermataBelow": 0xE4C1,
    "segno": 0xE047, "coda": 0xE048, "brace": 0xE000, "bracket": 0xE002, "repeatDots": 0xE043,
    "repeatDot": 0xE044, "ornamentTrill": 0xE566, "ornamentMordent": 0xE56D, "ornamentTurn": 0xE567,
    "keyboardPedalPed": 0xE650, "keyboardPedalUp": 0xE655, "ottavaAlta": 0xE511, "ottavaBassa": 0xE512,
    "ottava": 0xE510, "ottavaBassaVb": 0xE51C, "quindicesimaAlta": 0xE515, "quindicesimaBassa": 0xE516,
    "stem": 0xE210, "tremolo1": 0xE220, "tremolo2": 0xE221, "tremolo3": 0xE222,
    "arpeggiatoUp": 0xE630, "arpeggiatoDown": 0xE631, "wiggleArpeggiatoUp": 0xEAA9,
    "wiggleArpeggiatoDown": 0xEAAA, "wiggleTrill": 0xEAA4, "breathMarkComma": 0xE4CE, "caesura": 0xE4D1,
    **{f"timeSig{d}": 0xE080 + d for d in range(10)},
    **{f"tuplet{d}": 0xE880 + d for d in range(10)},
    **{f"fingering{d}": 0xED10 + d for d in range(10)},
    "dynamicPiano": 0xE520, "dynamicMezzo": 0xE521, "dynamicForte": 0xE522, "dynamicRinforzando": 0xE523,
    "dynamicSforzando": 0xE524, "dynamicZ": 0xE525,
}
