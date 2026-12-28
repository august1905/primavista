"""The 8-bit music fonts from before SMuFL (Finale's Maestro, Petrucci,
Engraver; Sibelius's Opus, Helsinki, Inkpen; Sonata and the fonts that copy
its layout). Their glyphs sit on ASCII / Latin-1 code points ("&" a treble
clef, "?" a bass clef, "#" a sharp ...), and symbolic TrueType fonts put the
same codes at U+F000 + code.

Only the code points shared by the Sonata layout that are certain are
listed here; anything else from these fonts is left unmapped and goes to the
network (vector_pdf's hybrid mode learns the rest of the document's
code -> class map from the network's readings). Fonts are recognised by
family name.
"""
from __future__ import annotations

# family prefixes that use the Sonata layout
SONATA_LIKE = ("maestro", "petrucci", "engraver", "sonata", "opus", "helsinki", "inkpen", "reprise",
               "norfolk", "jazz", "broadway", "kingsbury", "toccata", "golden", "pmusic", "ashmusic")

# code -> (cls, role); the core of the Sonata layout
_SONATA = {
    0x26: ("clef_G", None),        # &
    0x3F: ("clef_F", None),        # ?
    0x42: ("clef_C", None),        # B
    0x23: ("acc_sharp", None),     # #
    0x62: ("acc_flat", None),      # b
    0x6E: ("acc_natural", None),   # n
    0x63: ("ts_common", None),     # c
    0x43: ("ts_cut", None),        # C
    **{0x30 + d: (None, ("ts", d)) for d in range(10)},
}


def lookup(fam, code):
    """(cls, role) for a legacy font family and code, or None."""
    if not fam or not fam.startswith(SONATA_LIKE) or "text" in fam:
        return None
    if 0xF020 <= code <= 0xF0FF:
        code -= 0xF000
    return _SONATA.get(code)
