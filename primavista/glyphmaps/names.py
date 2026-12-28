"""Glyph NAMES -> the reader's classes, for music fonts that keep glyph names
but not standard code points:

* LilyPond's Emmentaler (feta) and feta-alphabet, and its brace fonts
  (Aybabtu, Emmentaler-Brace): 'noteheads.s2', 'rests.3', 'clefs.G_change',
  'accidentals.sharp' (and the old 'accidentals.2'), 'scripts.ufermata' ...
* MusiXTeX's fonts (PDFs made by TeX + dvips): 'quarthead', 'trebleclef' ...
* SMuFL names and 'uniE0A4'-style names go through smufl.py.

lookup(name) -> (cls, role) like smufl.lookup, or None.
"""
from __future__ import annotations

import re

from . import smufl

_EXACT = {
    # noteheads
    "noteheads.s0": "notehead_whole", "noteheads.s1": "notehead_half", "noteheads.s2": "notehead_black",
    "noteheads.sM1": "notehead_breve", "noteheads.sM1double": "notehead_breve",
    "noteheads.s0cross": "notehead_x", "noteheads.s1cross": "notehead_x", "noteheads.s2cross": "notehead_x",
    "noteheads.s2xcircle": "notehead_x", "noteheads.s0harmonic": "notehead_half",
    "noteheads.s2harmonic": "notehead_half", "noteheads.s0diamond": "notehead_half",
    "noteheads.s1diamond": "notehead_half", "noteheads.s2diamond": "notehead_black",
    # rests
    "rests.0": "rest_whole", "rests.0o": "rest_whole", "rests.1": "rest_half", "rests.1o": "rest_half",
    "rests.2": "rest_quarter", "rests.2classical": "rest_quarter", "rests.3": "rest_8th", "rests.4": "rest_16th",
    "rests.5": "rest_32nd", "rests.6": "rest_64th", "rests.7": "rest_64th", "rests.M1": "rest_whole",
    "rests.M1o": "rest_whole", "rests.M2": "rest_whole", "rests.M3": "rest_whole",
    # accidentals (new and old names)
    "accidentals.sharp": "acc_sharp", "accidentals.2": "acc_sharp",
    "accidentals.flat": "acc_flat", "accidentals.M2": "acc_flat",
    "accidentals.natural": "acc_natural", "accidentals.0": "acc_natural",
    "accidentals.doublesharp": "acc_double_sharp", "accidentals.4": "acc_double_sharp",
    "accidentals.flatflat": "acc_double_flat", "accidentals.M4": "acc_double_flat",
    "accidentals.sharp.slashslash.stem": "acc_sharp", "accidentals.leftparen": "parenthesis",
    "accidentals.rightparen": "parenthesis",
    # clefs
    "clefs.G": "clef_G", "clefs.G_change": "clef_G", "clefs.F": "clef_F", "clefs.F_change": "clef_F",
    "clefs.C": "clef_C", "clefs.C_change": "clef_C", "clefs.percussion": "clef_perc",
    "clefs.percussion_change": "clef_perc",
    # time signatures
    "timesig.C44": "ts_common", "timesig.C22": "ts_cut",
    # dots, flags
    "dots.dot": "dot_augmentation",
    "flags.u3": "flag_8th_up", "flags.d3": "flag_8th_down", "flags.u4": "flag_16th_up",
    "flags.d4": "flag_16th_down", "flags.u5": "flag_32nd_up", "flags.d5": "flag_32nd_down",
    "flags.u6": "flag_64th_up", "flags.d6": "flag_64th_down", "flags.u7": "flag_64th_up",
    "flags.d7": "flag_64th_down", "flags.ugrace": "grace_slash", "flags.dgrace": "grace_slash",
    # scripts
    "scripts.ufermata": "fermata", "scripts.dfermata": "fermata", "scripts.ushortfermata": "fermata",
    "scripts.dshortfermata": "fermata", "scripts.ulongfermata": "fermata", "scripts.dlongfermata": "fermata",
    "scripts.uverylongfermata": "fermata", "scripts.dverylongfermata": "fermata",
    "scripts.sforzato": "accent", "scripts.espr": "artic_other", "scripts.staccato": "dot_staccato",
    "scripts.ustaccatissimo": "artic_other", "scripts.dstaccatissimo": "artic_other",
    "scripts.tenuto": "tenuto", "scripts.uportato": "artic_other", "scripts.dportato": "artic_other",
    "scripts.umarcato": "marcato", "scripts.dmarcato": "marcato",
    "scripts.trill": "trill", "scripts.turn": "ornament_other", "scripts.reverseturn": "ornament_other",
    "scripts.prall": "ornament_other", "scripts.mordent": "ornament_other",
    "scripts.prallprall": "ornament_other", "scripts.prallmordent": "ornament_other",
    "scripts.upprall": "ornament_other", "scripts.downprall": "ornament_other",
    "scripts.upmordent": "ornament_other", "scripts.downmordent": "ornament_other",
    "scripts.lineprall": "ornament_other", "scripts.pralldown": "ornament_other",
    "scripts.prallup": "ornament_other", "scripts.segno": "segno", "scripts.coda": "coda",
    "scripts.varcoda": "coda", "scripts.rcomma": "breath_caesura", "scripts.lcomma": "breath_caesura",
    "scripts.rvarcomma": "breath_caesura", "scripts.lvarcomma": "breath_caesura",
    "scripts.caesura.curved": "breath_caesura", "scripts.caesura.straight": "breath_caesura",
    "scripts.arpeggio": "arpeggio", "scripts.arpeggio.arrow.M1": "arpeggio",
    "scripts.arpeggio.arrow.1": "arpeggio",
    "scripts.upbow": "artic_other", "scripts.downbow": "artic_other", "scripts.open": "artic_other",
    "scripts.stopped": "artic_other", "scripts.flageolet": "artic_other", "scripts.thumb": "artic_other",
    "scripts.snappizzicato": "artic_other", "scripts.halfopen": "artic_other",
    # pedal
    "pedal.Ped": "pedal_mark", "pedal.*": "pedal_mark", "pedal.P": "pedal_mark", "pedal.e": "pedal_mark",
    "pedal.d": "pedal_mark", "pedal..": "pedal_mark", "pedal.M": "pedal_mark",
    # bracket tips
    "brackettips.up": "bracket", "brackettips.down": "bracket",
    # MusiXTeX
    "quarthead": "notehead_black", "halfhead": "notehead_half", "wholehead": "notehead_whole",
    "trebleclef": "clef_G", "ctrebleclef": "clef_G", "bassclef": "clef_F", "cbassclef": "clef_F",
    "altoclef": "clef_C", "caltoclef": "clef_C",
    "eighthflag": "flag_8th_up", "deighthflag": "flag_8th_down", "sixteenthflag": "flag_16th_up",
    "dsixteenthflag": "flag_16th_down", "thirtysecondflag": "flag_32nd_up",
    "dthirtysecondflag": "flag_32nd_down",
    "wholerest": "rest_whole", "halfrest": "rest_half", "quartrest": "rest_quarter",
    "eighthrest": "rest_8th", "sixteenthrest": "rest_16th", "thirtysecondrest": "rest_32nd",
    "sharp": "acc_sharp", "flat": "acc_flat", "natural": "acc_natural", "sharpsharp": "acc_double_sharp",
    "flatflat": "acc_double_flat", "staccato": "dot_staccato", "sforzatoaccent": "accent",
    "ufermata": "fermata", "dfermata": "fermata", "ustaccatissimo": "artic_other",
    "dstaccatissimo": "artic_other", "turn": "ornament_other", "braceAT": "brace",
}
_DIGITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
           "nine": 9}
_DYN_LETTERS = set("fmprsz")


# names whose symbol depends on what is around them
_ROLES = {
    "scripts.trill_element": ("wiggle", "trill"),      # LilyPond's trill line, one wave each
    "dot": ("dot",),          # MusiXTeX: an augmentation dot right of a head, staccato above or below it
    "ties.lyric.default": ("lyric_tie",), "ties.lyric.short": ("lyric_tie",),    # between lyric syllables
}


def lookup(name, music_font=True):
    """(cls, role) of a glyph name, or None. music_font: the name comes from
    a music font (Emmentaler, feta-alphabet), where digits are time
    signatures / fingerings and the letters f m p r s z dynamics."""
    if not name:
        return None
    cp = smufl.NAMES.get(name)
    if cp is None:
        cp = smufl.code_of_name(name)
        if cp is not None and not smufl.is_smufl_range(cp):
            cp = None
    if cp is not None:
        return smufl.lookup(cp)
    if name in _EXACT:
        return (_EXACT[name], None)
    if name in _ROLES:
        return (None, _ROLES[name])
    if re.fullmatch(r"brace\d+", name):
        return ("brace", None)
    if name.startswith("noteheads."):
        # shape-note and other variants: s0 whole, s1 half, s2 black
        m = re.match(r"noteheads\.[a-z]*?(s?)(M1|0|1|2)", name)
        if m:
            return ({"M1": "notehead_breve", "0": "notehead_whole", "1": "notehead_half",
                     "2": "notehead_black"}[m.group(2)], None)
    if music_font:
        if name in _DIGITS:
            return (None, ("digit", _DIGITS[name]))
        if name in _DYN_LETTERS:
            return (None, ("dyn", name))
        if name in ("plus", "period", "comma", "hyphen", "space"):
            return (None, ("punct", name))
    if name.startswith(("scripts.", "accidentals.", "rests.", "flags.", "clefs.", "timesig.")):
        return None
    return None
