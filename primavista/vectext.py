"""What a born-digital PDF's text adds to a system read from its vectors
(vector_pdf): the count of a multi-bar rest (its bars written out, as the
score has them), volta numbers, dynamics as <dynamics>, tempo and
expression text as <words>, a metronome mark as the bar's tempo.

    annotate(res, crop, assembler)     # after assemble.assemble
    text_items(crop)                   # the system's text as TextItem records

text_items hands the PDF's text over as plain records (kind, content, box,
staff, x, confidence) for whatever writes text into MusicXML; annotate's
own writing of dynamics and chord symbols is a stand-in for that.
"""
from __future__ import annotations

import re
from fractions import Fraction as F
from typing import NamedTuple

from .model import Direction, Event, Measure


class TextItem(NamedTuple):
    """A text the PDF draws: kind (dynamics, words, tempo, metronome,
    harmony, fingering, lyric, ending, multirest, measure_number), content
    (the text; metronome: quarter notes per minute), box (x0, y0, x1, y1) px
    in the system crop, staff (1.. in the system: the one it is over or
    under), x (where it applies, crop px), confidence (1.0: drawn, not
    guessed)."""
    kind: str
    content: object
    box: tuple
    staff: int
    x: float
    confidence: float = 1.0


_ITEM_KIND = {"fingering": "fingering", "lyric": "lyric", "measure_number": "measure_number",
              "chord_symbol": "harmony", "ending_number": "ending"}


def text_items(crop):
    """The texts of the SystemCrop `crop` as TextItem records, in reading
    order: dynamics, words and tempo text (with the metronome value read
    from the note glyph before "= 120"), chord symbols, fingerings,
    lyrics, volta numbers (text, or the music font's digits over the top
    staff), the count over a multi-bar rest, measure numbers."""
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
        kind, content = None, o.text
        src_cls = getattr(o.src, "cls", None)
        if o.cls == "dynamic" and o.text and re.fullmatch(r"[pmfrszn]+", o.text):
            kind = "dynamics"
        elif o.cls in ("tempo_text", "text_other") and src_cls in ("tempo", "words") and o.text \
                and not o.text.isdigit():
            kind = "tempo" if src_cls == "tempo" else "words"
            bpm = _metronome(lay, o, crop)
            if bpm:
                out.append(TextItem("metronome", bpm, box, staff_of(o), box[0]))
        elif o.cls in _ITEM_KIND:
            kind = _ITEM_KIND[o.cls]
        elif o.cls == "text_other" and o.extra.get("digits"):
            if any(abs(r.cx - o.cx) <= 1.5 * S and 0 <= r.y0 - o.y1 <= 4.5 * S for r in rests):
                kind = "multirest"
            elif o.y1 <= staves[0].top:
                kind = "ending"
        if kind:
            out.append(TextItem(kind, content, box, staff_of(o), box[0]))
    out.sort(key=lambda t: (t.x, t.staff))
    return out

_METRO_UNIT = {0xECA5: F(1), 0xE1D5: F(1), 0xECA3: F(2), 0xE1D3: F(2), 0xECA7: F(1, 2), 0xE1D7: F(1, 2),
               0xECA2: F(4), 0xE1D2: F(4), 0xECA9: F(1, 4), 0xE1D9: F(1, 4)}


# chord-symbol suffixes -> MusicXML kind, longest first
_KINDS = sorted([
    ("", "major"), ("maj", "major"), ("M", "major"), ("maj7", "major-seventh"), ("M7", "major-seventh"),
    ("ma7", "major-seventh"), ("\u0394", "major-seventh"), ("\u03947", "major-seventh"), ("maj9", "major-ninth"),
    ("\u03949", "major-ninth"), ("m", "minor"), ("mi", "minor"), ("min", "minor"), ("-", "minor"),
    ("m7", "minor-seventh"), ("mi7", "minor-seventh"), ("min7", "minor-seventh"), ("-7", "minor-seventh"),
    ("m6", "minor-sixth"), ("m9", "minor-ninth"), ("m11", "minor-11th"), ("mmaj7", "major-minor"),
    ("m(maj7)", "major-minor"), ("m7b5", "half-diminished"), ("m7\u266d5", "half-diminished"),
    ("\u00f8", "half-diminished"), ("\u00f87", "half-diminished"), ("dim", "diminished"), ("\u00b0", "diminished"),
    ("o", "diminished"), ("dim7", "diminished-seventh"), ("\u00b07", "diminished-seventh"),
    ("o7", "diminished-seventh"), ("aug", "augmented"), ("+", "augmented"), ("7", "dominant"),
    ("9", "dominant-ninth"), ("11", "dominant-11th"), ("13", "dominant-13th"), ("6", "major-sixth"),
    ("69", "major-sixth"), ("sus", "suspended-fourth"), ("sus4", "suspended-fourth"), ("add", "major"), ("madd", "minor"),
    ("7sus4", "suspended-fourth"), ("sus2", "suspended-second"), ("5", "power"), ("aug7", "augmented-seventh"),
    ("+7", "augmented-seventh")], key=lambda t: -len(t[0]))
_ALTER = {"#": 1, "\u266f": 1, "b": -1, "\u266d": -1}
_CHORD = re.compile(r"^([A-G])([#b\u266f\u266d]?)(.*?)(?:/([A-G])([#b\u266f\u266d]?))?$")


def parse_chord(text):
    """'Bbm7/F' -> {root: B, alter: -1, kind: minor-seventh, text: m7,
    bass: F, bass_alter: 0}; None if it is no chord symbol. A suffix
    beyond the known kinds keeps the nearest kind and its own text."""
    m = _CHORD.match((text or "").replace(" ", ""))
    if not m:
        return None
    root, acc, suf, bass, bacc = m.groups()
    kind = None
    for s, k in _KINDS:
        if suf.startswith(s) and (s or not suf or not suf[0].isalpha()):
            kind = k
            break
    if kind is None:
        return None
    return {"root": root, "alter": _ALTER.get(acc, 0), "kind": kind, "text": suf,
            "bass": bass, "bass_alter": _ALTER.get(bacc or "", 0)}


def _events(res):
    out = []
    for m in res.measures:
        for e in m.events:
            out.append((e, m))
    out.sort(key=lambda t: t[0].x)
    return out


def _measure_at(res, x):
    ms = res.measures
    for m in ms:
        if m.x0 <= x < m.x1:
            return m
    return ms[0] if x < ms[0].x0 else ms[-1]


def _staff_place(sys, cx, cy):
    """(staff 1.., placement) of a mark at (cx, cy): above the first staff
    -> 1 above; else the staff it is below."""
    st = sys.staves
    if cy < st[0].top_at(cx):
        return 1, "above"
    k = 0
    for i, s in enumerate(st):
        if s.top_at(cx) <= cy:
            k = i
    return k + 1, ("below" if cy > st[k].bottom_at(cx) else "above")


def _anchor(evs, x, staff, il):
    """The event the mark at x belongs to: the nearest in its staff, within
    2 spaces; else none (the bar's start)."""
    best = None
    for e, m in evs:
        if e.staff != staff:
            continue
        d = abs(e.x - x)
        if best is None or d < best[0]:
            best = (d, e, m)
    if best and best[0] <= 2.5 * il:
        return best[1], best[2]
    return None, None


def _expand_multi(res, m, n):
    """A multi-bar rest of n bars: the bar and n - 1 copies of it after it."""
    i = res.measures.index(m)
    m.multi_rest = n
    for e in m.events:
        if e.kind == "rest":
            e.measure_rest = True
    extra = []
    for _ in range(n - 1):
        c = Measure(x0=m.x1, x1=m.x1, length=m.length, nominal=m.nominal, cur_time=m.cur_time, conf=m.conf,
                    status=m.status)
        c.events = [Event(kind="rest", staff=e.staff, measure_rest=True, voice=e.voice, onset=F(0),
                          dur=m.length if m.length is not None else e.dur, x=m.x1)
                    for e in m.events if e.kind == "rest"]
        c.right_bar = "regular"
        extra.append(c)
    if extra:
        extra[-1].right_bar, m.right_bar = m.right_bar, "regular"
        extra[-1].rep_end, m.rep_end = m.rep_end, False
    res.measures[i + 1:i + 1] = extra


def annotate(res, crop, a):
    """Add the PDF's text to the solved system `res` (assembler `a`) of the
    SystemCrop `crop`. Returns the number of things added."""
    if not res.measures:
        return 0
    lay = crop.page.lay
    il = a.il
    sys = a.sys
    n = 0
    objs = []
    for o in lay.objects:
        if o.text is None and o.cls != "rest_multi":
            continue
        if not crop.inside(o):
            continue
        x0, y0, x1, y1 = crop.px_box(o)
        objs.append((o, x0, y0, x1, y1))
    evs = _events(res)
    # ---- multi-bar rests: the number over the bar
    nums = [t for t in objs if t[0].text and t[0].text.isdigit() and t[0].cls in ("text_other",)]
    for o, x0, y0, x1, y1 in objs:
        if o.cls != "rest_multi":
            continue
        cx = (x0 + x1) / 2
        cand = [t for t in nums if abs((t[1] + t[3]) / 2 - cx) <= 1.5 * il and 0 <= y0 - t[4] <= 4.5 * il]
        if not cand:
            continue
        cnt = int(min(cand, key=lambda t: y0 - t[4])[0].text)
        m = _measure_at(res, cx)
        if cnt > 1 and m.multi_rest is None and all(e.kind == "rest" for e in m.events):
            _expand_multi(res, m, cnt)
            n += 1
    # ---- volta numbers: a text over the top staff, or digits of the music
    # font there (LilyPond draws "1." with its own digits)
    voltas = [t for t in objs if t[0].cls == "ending_number" or
              (t[0].cls == "text_other" and t[0].extra.get("digits") and
               t[4] <= sys.staves[0].top_at((t[1] + t[3]) / 2))]
    for m in res.measures:
        if not (m.ending and m.ending[1]):
            continue
        cand = [t for t in voltas if m.x0 - 1.0 * il <= t[1] <= m.x0 + 4 * il]
        if cand:
            txt = min(cand, key=lambda t: t[1])[0].text
            digits = re.findall(r"\d+", txt)
            if digits:
                num = ", ".join(digits)
                old = m.ending[0]
                m.ending = (num,) + tuple(m.ending[1:])
                for m2 in res.measures[res.measures.index(m) + 1:]:
                    if m2.ending and m2.ending[0] == old and not m2.ending[1]:
                        m2.ending = (num,) + tuple(m2.ending[1:])
                        if m2.ending[2] is not None:
                            break
                n += 1
    # ---- dynamics, words, chord symbols
    for o, x0, y0, x1, y1 in objs:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if o.cls == "chord_symbol":
            ch = parse_chord(o.text)
            if ch is None:
                continue
            staff, place = _staff_place(sys, cx, cy)
            e, m = _anchor(evs, x0 + 0.5 * il, staff, il)
            m = m or _measure_at(res, x0)
            m.directions.append(Direction("harmony", ch, staff, e, "before", place, text=o.text, x=x0))
            n += 1
        elif o.cls == "dynamic" and o.text and re.fullmatch(r"[pmfrszn]+", o.text):
            staff, place = _staff_place(sys, cx, cy)
            e, m = _anchor(evs, cx, staff, il)
            m = m or _measure_at(res, cx)
            m.directions.append(Direction("dynamics", {}, staff, e, "before", place, text=o.text, x=x0))
            n += 1
        elif o.cls in ("tempo_text", "text_other") and o.src is not None and getattr(o.src, "cls", None) in (
                "tempo", "words") and o.text and not o.text.isdigit():
            staff, place = _staff_place(sys, cx, cy)
            e, m = _anchor(evs, x0, staff, il)
            m = m or _measure_at(res, x0)
            attrs = {}
            if getattr(o.src, "italic", False):
                attrs["font-style"] = "italic"
            if getattr(o.src, "bold", False):
                attrs["font-weight"] = "bold"
            m.directions.append(Direction("words", attrs, staff, e, "before", place, text=o.text, x=x0))
            n += 1
            tempo = _metronome(lay, o, crop)
            if tempo and m.tempo is None:
                m.tempo = tempo
    return n


def _metronome(lay, o, crop):
    """'= 120' right of a metronome note glyph -> quarter notes per minute."""
    mt = re.search(r"=\s*(\d{2,3})", o.text or "")
    if not mt:
        return None
    S = lay.S
    for c in lay.vp.chars:
        if c.role and c.role[0] == "metro" and abs(c.cy - o.cy) <= 1.5 * S and 0 <= o.x0 - c.x1 + 0.3 * S <= 3 * S:
            unit = _METRO_UNIT.get(c.code)
            if unit is None:
                return None
            dot = any(d.role and d.role[0] == "metro" and d.code in (0xECB7, 0xE1E7) and d.x0 >= c.x1 - 0.2 * S
                      and d.x1 <= o.x0 + 0.5 * S for d in lay.vp.chars)
            if dot:
                unit = unit * F(3, 2)
            return float(int(mt.group(1)) * unit)
    return None
