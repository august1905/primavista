"""Which symbol a glyph of a PDF's music font is (see vector_pdf.py).

resolve(code, unicode_ok, name, font_name) -> (cls, role) or None
  code        the character's code point (its Unicode when the PDF maps it,
              else the raw character code)
  unicode_ok  the PDF gave a real Unicode value for it
  name        the glyph's name in the embedded font program, if known
  font_name   the font's base name (subset prefix removed)

SMuFL code points first (exact), then glyph names (LilyPond's Emmentaler,
MusiXTeX, SMuFL names), then the legacy 8-bit music fonts by family.
"""
from __future__ import annotations

import re

from . import legacy, names, smufl

# fonts known to follow SMuFL (their code points are SMuFL even when a PDF
# writer leaves no ToUnicode map)
SMUFL_FONTS = ("bravura", "leland", "petaluma", "leipzig", "gootville", "gonville", "sebastian", "mscore",
               "finalemaestro", "finalebroadway", "finaleash", "finaleengraver", "finalejazz", "finalelegacy",
               "musejazz", "november2", "ekmelos", "academico")


def base_name(font_name):
    """'ABCDEF+Emmentaler-20' -> 'Emmentaler-20'."""
    return re.sub(r"^[A-Z]{6}\+", "", font_name or "")


def family(font_name):
    """Lower-case letters only, size suffix dropped: 'Emmentaler-20' ->
    'emmentaler', 'Finale Maestro' -> 'finalemaestro'."""
    n = base_name(font_name)
    n = re.sub(r"[-_ ]?\d+$", "", n)
    n = re.sub(r"[-,](Regular|Roman|Book|Normal)$", "", n, flags=re.I)
    return re.sub(r"[^a-z]", "", n.lower())


def is_smufl_font(font_name):
    f = family(font_name)
    return any(f.startswith(s) for s in SMUFL_FONTS)


def is_smufl_text_font(font_name):
    """A SMuFL font's text companion (MuseJazzText, LelandText,
    BravuraText): chord symbols and words with a few music signs in them,
    a music font only if most of what it draws is music."""
    return is_smufl_font(font_name) and family(font_name).endswith("text")


# music fonts whose digits and letters are music (time signatures,
# fingerings, dynamics) and not text
MUSIC_FAMILIES = ("feta", "emmentaler", "pfaemmentaler", "aybabtu", "parmesan", "lilyjazz", "gonville", "musix",
                  "xmusix")


def is_music_family(font_name):
    """A font known to be a music font, whatever share of its glyphs is
    mapped: a SMuFL font (not its text companion), LilyPond's and
    MusiXTeX's, the legacy Sonata-layout fonts."""
    f = family(font_name)
    if is_smufl_font(font_name):
        return not is_smufl_text_font(font_name)
    return f.startswith(MUSIC_FAMILIES) or (f.startswith(legacy.SONATA_LIKE) and "text" not in f)


def resolve(code, unicode_ok, name, font_name):
    fam = family(font_name)
    if smufl.is_smufl_range(code) and (unicode_ok or is_smufl_font(font_name)):
        hit = smufl.lookup(code)
        if hit is not None:
            return hit
    if name:
        hit = names.lookup(name, music_font=True)
        if hit is not None:
            return hit
    hit = legacy.lookup(fam, code)
    if hit is not None:
        return hit
    # a digit of a LilyPond/MusiXTeX music font whose name was not found:
    # its Unicode says which (time signatures, fingerings)
    if unicode_ok and 0x30 <= code <= 0x39 and fam.startswith(MUSIC_FAMILIES):
        return None, ("digit", code - 0x30)
    return None
