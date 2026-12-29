"""MusicXML for text: dynamics, words, tempo (words + metronome), chord
symbols (<harmony>), lyrics, fingering. musicxml.py calls these for the
directions, events and marks that text.py (or any other source of
TextItems, such as a born-digital PDF's text) put on a solved system.

Model objects used (primavista.model):
  Direction(kind="dynamics", attrs={"value": "mf"} or text for other-dynamics)
  Direction(kind="words", text=..., attrs={font-style, font-weight, "sound":
            {dacapo | dalsegno | fine | tocoda: ...}} (all optional))
  Direction(kind="tempo", text=printed, attrs=text.parse_tempo(...))
  Direction(kind="harmony", text=printed, attrs=text.parse_chord(...))
  Event.lyrics: [(number, syllabic, text, extend)]
  Mark(kind="technical", name="fingering", value=text)
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from fractions import Fraction

KINDS = ("dynamics", "tempo", "harmony", "words")
BEAT_QUARTERS = {"breve": 8.0, "whole": 4.0, "half": 2.0, "quarter": 1.0, "eighth": 0.5, "16th": 0.25}
DYNAMIC_TAGS = {"p", "pp", "ppp", "pppp", "ppppp", "pppppp", "f", "ff", "fff", "ffff", "fffff", "ffffff", "mp",
                "mf", "sf", "sfp", "sfpp", "fp", "rf", "rfz", "sfz", "sffz", "fz", "n", "pf", "sfzp"}
DYNAMIC_LEVEL = {"pppppp": 5, "ppppp": 8, "pppp": 12, "ppp": 23, "pp": 36, "p": 49, "mp": 62, "mf": 76, "f": 89,
                 "ff": 102, "fff": 115, "ffff": 127, "fffff": 140, "ffffff": 150}


def _el(parent, tag, value=None, **attrib):
    e = ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrib.items() if v is not None})
    if value is not None:
        e.text = str(value)
    return e


def write_direction(m_el, d, voice=None, div=None):
    """A text Direction (kind in KINDS) into measure element m_el (div: the
    divisions per quarter, for a chord symbol's offset)."""
    if d.kind == "harmony":
        return write_harmony(m_el, d, div)
    de = _el(m_el, "direction", **({"placement": d.placement} if d.placement else {}))
    sound = {}
    if d.kind == "dynamics":
        dt = _el(de, "direction-type")
        dy = _el(dt, "dynamics")
        v = (d.attrs or {}).get("value")
        if v in DYNAMIC_TAGS:
            _el(dy, v)
            if v in DYNAMIC_LEVEL:
                sound["dynamics"] = DYNAMIC_LEVEL[v]
        else:
            _el(dy, "other-dynamics", d.text or v or "")
    elif d.kind == "words":
        a = d.attrs or {}
        _el(_el(de, "direction-type"), "words", d.text or "", **_font(a))
        sound.update(a.get("sound") or {})
    elif d.kind == "tempo":
        a = d.attrs or {}
        if a.get("words"):
            _el(_el(de, "direction-type"), "words", a["words"], **_font(a.get("style") or {}))
        if a.get("beat_unit") and a.get("per_minute"):
            mt = _el(_el(de, "direction-type"), "metronome")
            _el(mt, "beat-unit", a["beat_unit"])
            for _ in range(int(a.get("dots") or 0)):
                _el(mt, "beat-unit-dot")
            _el(mt, "per-minute", a["per_minute"])
            q = BEAT_QUARTERS.get(a["beat_unit"], 1.0) * (2 - 0.5 ** int(a.get("dots") or 0))
            sound["tempo"] = f"{float(a['per_minute']) * q:g}"
        if not len(de):
            _el(_el(de, "direction-type"), "words", d.text or "")
    if voice is not None:
        _el(de, "voice", voice)
    _el(de, "staff", d.staff or 1)
    if sound:
        _el(de, "sound", **sound)
    return de


def _font(attrs):
    """The MusicXML font attributes among a text's attrs."""
    return {k: v for k, v in attrs.items() if k in ("font-style", "font-weight", "font-family", "font-size")
            and isinstance(v, str)}


def write_harmony(m_el, d, div=None):
    """<harmony> of a chord symbol (attrs: text.parse_chord's dict; "offset":
    quarters after the event it is written before, for a chord that changes
    while a note is held)."""
    a = d.attrs or {}
    h = _el(m_el, "harmony", **({"placement": d.placement} if d.placement else {}))
    root = a.get("root")
    r = _el(h, "root")
    if root:
        _el(r, "root-step", root[0])
        if root[1]:
            _el(r, "root-alter", root[1])
    else:
        _el(r, "root-step", "C", text="")
    kind = a.get("kind") or "other"
    _el(h, "kind", kind, **({"text": a["text"]} if a.get("text") else {}))
    bass = a.get("bass")
    if bass:
        b = _el(h, "bass")
        _el(b, "bass-step", bass[0])
        if bass[1]:
            _el(b, "bass-alter", bass[1])
    for val, alter, typ in a.get("degrees") or []:
        g = _el(h, "degree")
        _el(g, "degree-value", val)
        _el(g, "degree-alter", alter)
        _el(g, "degree-type", typ)
    off = a.get("offset")
    if off and div:
        n = round(Fraction(off) * div)
        if n:
            _el(h, "offset", n)
    _el(h, "staff", d.staff or 1)
    return h


def write_lyrics(ne, e):
    """<lyric> elements of an event's first note (after its notations)."""
    for number, syllabic, txt, extend in getattr(e, "lyrics", None) or []:
        ly = _el(ne, "lyric", number=number)
        if syllabic:
            _el(ly, "syllabic", syllabic)
        _el(ly, "text", txt)
        if extend:
            _el(ly, "extend")


def write_technical(ns, marks):
    """<technical> marks (fingering) into a note's <notations>."""
    tech = [mk for mk in marks if mk.kind == "technical"]
    if not tech:
        return
    t = _el(ns, "technical")
    for mk in tech:
        pl = {"placement": mk.placement} if mk.placement in ("above", "below") else {}
        _el(t, mk.name, mk.value if mk.value is not None else "", **pl)
