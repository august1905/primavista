"""Doubt in the output: the bars the reader is unsure of, marked in the
MusicXML so an editor can go straight to them, and the reading stamped with
the program version and model that made it.

Always written (invisible, valid MusicXML 4.0):
* an id on every <measure> ("P1-m12": part id, 1-based position in the
  part), which the JSON report gives for each bar;
* <identification><encoding><software>primavista VERSION</software> and
  <miscellaneous-field>s: primavista-version, primavista-model-sha256,
  primavista-backend, primavista-doubt-below and
  primavista-doubtful-measures (the measure numbers, space-separated).

With mode="color", every note and rest of a doubtful bar gets
color="#D62728" (MuseScore and most editors show it); with mode="words", a
red "?" stands above the bar (as a <direction>, so the score's content
changes).

A bar's confidence is the first value of CONFIDENCE_KEYS its report holds
(today the solver's heuristic "conf"; a calibrated probability, once the
reader writes one, goes first in that list)."""
from __future__ import annotations

import xml.etree.ElementTree as ET

CONFIDENCE_KEYS = ("p_correct", "conf")
DEFAULT_BELOW = 0.5
MODES = ("off", "color", "words")
COLOR = "#D62728"


def bar_confidence(m):
    """The confidence of a bar from its report (a reader.json measure)."""
    for k in CONFIDENCE_KEYS:
        v = m.get(k)
        if v is not None:
            return float(v)
    return 1.0


def measure_ids(root):
    """[(measure element, id)] of every part, setting each measure's id."""
    out = []
    for part in root.findall("part"):
        pid = part.get("id") or "P"
        for i, m in enumerate(part.findall("measure"), 1):
            mid = f"{pid}-m{i}"
            m.set("id", mid)
            out.append((m, mid))
    return out


def _words(m):
    d = ET.Element("direction", {"placement": "above"})
    dt = ET.SubElement(d, "direction-type")
    w = ET.SubElement(dt, "words", {"color": COLOR, "font-weight": "bold"})
    w.text = "?"
    ET.SubElement(d, "staff").text = "1"
    k = 0
    for k, e in enumerate(list(m)):
        if e.tag not in ("print", "attributes", "barline"):
            break
    else:
        k = len(m)
    m.insert(k, d)


def mark(root, doubtful, mode="color"):
    """Mark the measures of the first part whose index (0-based, in order)
    is in `doubtful`; ids are set on every measure. Returns the ids of the
    first part's measures, in order."""
    if mode not in MODES:
        raise ValueError(f"doubt mode {mode!r}: use one of {', '.join(MODES)}")
    ids = measure_ids(root)
    part = root.find("part")
    first = part.findall("measure") if part is not None else []
    doubtful = set(doubtful)
    for i, m in enumerate(first):
        if i not in doubtful or mode == "off":
            continue
        if mode == "color":
            for n in m.iter("note"):
                n.set("color", COLOR)
        else:
            _words(m)
    return [mid for m, mid in ids[:len(first)]]


def stamp(root, version, model=None, doubtful_numbers=(), below=DEFAULT_BELOW):
    """Write the program version, the model and the doubtful measures into
    <identification> (replacing earlier primavista fields)."""
    ident = root.find("identification")
    if ident is None:
        ident = ET.Element("identification")
        # after work, movement-number, movement-title
        k = 0
        for k, e in enumerate(list(root)):
            if e.tag not in ("work", "movement-number", "movement-title"):
                break
        root.insert(k, ident)
    enc = ident.find("encoding")
    if enc is None:
        enc = ET.Element("encoding")
        k = len([e for e in ident if e.tag in ("creator", "rights")])
        ident.insert(k, enc)
    sw = enc.find("software")
    if sw is None:
        sw = ET.SubElement(enc, "software")
    sw.text = f"primavista {version}"
    misc = ident.find("miscellaneous")
    if misc is None:
        misc = ET.SubElement(ident, "miscellaneous")     # last child of identification
    for f in list(misc):
        if (f.get("name") or "").startswith("primavista-"):
            misc.remove(f)
    model = model or {}
    fields = [("primavista-version", str(version)),
              ("primavista-model-sha256", model.get("checkpoint_sha256") or ""),
              ("primavista-backend", model.get("backend") or ""),
              ("primavista-doubt-below", f"{below:g}"),
              ("primavista-doubtful-measures", " ".join(str(n) for n in doubtful_numbers))]
    for name, value in fields:
        f = ET.SubElement(misc, "miscellaneous-field", {"name": name})
        f.text = value
    return root
