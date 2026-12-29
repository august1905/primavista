"""What a born-digital PDF's text adds to a system read from its vectors
(vector_pdf): the PDF's text, exact, handed to the text module (text.py)
as TextItems, which places and writes it like the text read from an image:
dynamics, tempo and metronome marks, words (D.C., D.S., Fine as jumps),
chord symbols, lyrics, fingerings, volta numbers, the count of a multi-bar
rest, bar numbers.

    items = text_items(crop)                        # the system's text
    assemble.assemble(dets, state, system, opts={"text_items": items})
"""
from __future__ import annotations

import re

from . import text as T

# the PDF's text classes (vector_pdf) -> TextItem kinds (text.KINDS)
_ITEM_KIND = {"fingering": "fingering", "lyric": "lyric", "measure_number": "measure_number",
              "chord_symbol": "chord_symbol", "ending_number": "ending_number"}


def text_items(crop):
    """The texts of the SystemCrop `crop` as text.TextItem records (box in
    the crop's pixels, confidence 1.0: drawn, not guessed), in reading
    order: dynamics, words and tempo text (a metronome mark's note glyph
    and dot, drawn in the music font, joined to its "= 120"), chord
    symbols, fingerings, lyrics, volta numbers (text, or the music font's
    digits over the top staff), the count over a multi-bar rest, bar
    numbers. A word's italic or bold face is kept (TextItem.attrs)."""
    lay = crop.page.lay
    S = lay.S
    staves = [lay.staves[i] for i in crop.staff_ids]

    def staff_of(o):
        k = 0
        for i, st in enumerate(staves):
            if st.top - 0.5 * S <= o.cy or (i == 0 and o.cy < st.top):
                k = i
        return k + 1

    objs = [o for o in lay.objects if (o.text or o.cls == "rest_multi") and crop.inside(o)]
    rests = [o for o in objs if o.cls == "rest_multi"]
    out = []
    for o in objs:
        box = crop.px_box(o)
        kind, content, attrs = None, o.text, {}
        src = getattr(o, "src", None)
        src_cls = getattr(src, "cls", None)
        if o.cls == "dynamic" and o.text:
            kind = "dynamic"
        elif o.cls in ("tempo_text", "text_other") and src_cls in ("tempo", "words") and o.text \
                and not o.text.isdigit():
            kind = "tempo_text" if src_cls == "tempo" else "text_other"
            mark = _metronome(lay, o)
            if mark:
                words = re.sub(r"\(?\s*=\s*\d{2,3}\s*\)?", " ", o.text).strip(" ()")
                content = (words + " " + mark).strip()
                kind = "tempo_text"
            if getattr(src, "italic", False):
                attrs["font-style"] = "italic"
            if getattr(src, "bold", False):
                attrs["font-weight"] = "bold"
        elif o.cls in _ITEM_KIND:
            kind = _ITEM_KIND[o.cls]
        elif o.cls == "text_other" and o.extra.get("digits"):
            if any(abs(r.cx - o.cx) <= 1.5 * S and 0 <= r.y0 - o.y1 <= 4.5 * S for r in rests):
                kind = "multirest"
            elif o.y1 <= staves[0].top:
                kind = "ending_number"
        if kind:
            content = T.truth_text(content) or content
            out.append(T.TextItem(kind, content, tuple(box), 1.0, T.parse(kind, content),
                                  staff=staff_of(o), attrs=attrs))
    out.sort(key=lambda t: (t.box[0], t.staff))
    return out


def _metronome(lay, o):
    """A metronome mark: the note glyph (and dot) the music font draws left
    of the text's "= 120", as the reader writes it ("♩ = 120"), or None."""
    mt = re.search(r"=\s*(\d{2,3})", o.text or "")
    if not mt:
        return None
    S = lay.S
    for c in lay.vp.chars:
        if c.role and c.role[0] == "metro" and abs(c.cy - o.cy) <= 1.5 * S and 0 <= o.x0 - c.x1 + 0.3 * S <= 3 * S:
            note = T._PUA.get(c.code)
            if note not in T.NOTE_CHARS:
                return None
            dot = any(d.role and d.role[0] == "metro" and d.code in (0xECB7, 0xE1E7) and d.x0 >= c.x1 - 0.2 * S
                      and d.x1 <= o.x0 + 0.5 * S for d in lay.vp.chars)
            return f"{note}{T.MET_DOT if dot else ''} = {mt.group(1)}"
    return None
