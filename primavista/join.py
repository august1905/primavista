"""Join the MusicXML of consecutive systems into one score."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from .musicxml import write_root


def _same(a, b):
    """Do two attribute elements (key, time, clef) say the same?"""
    return a is not None and [(e.tag, e.text) for e in a.iter()] == [(e.tag, e.text) for e in b.iter()]


def join(paths, out, title=None):
    """Write the systems in `paths` (files of musicxml.write, in order) as one
    score. A key, meter or clef a system only repeats is not written again."""
    root, part, now, number = None, None, {}, 0
    for path in paths:
        r = ET.parse(path).getroot()
        p = r.find("part")
        for k, m in enumerate(p.findall("measure")):
            for at in m.findall("attributes"):
                for e in list(at):
                    if e.tag in ("key", "time", "clef", "staves"):
                        slot = (e.tag, e.get("number"))
                        if _same(now.get(slot), e):
                            at.remove(e)
                        now[slot] = e
                if not len(at):
                    m.remove(at)
            if root is None and m.get("implicit") == "yes":
                m.set("number", "0")
            else:
                number += 1
                m.set("number", str(number))
            if k == 0 and root is not None:
                m.insert(0, ET.Element("print", {"new-system": "yes"}))
            if root is not None:
                part.append(m)
        if root is None:
            root, part = r, p
    if root is None:
        raise ValueError("no systems to join")
    if title:
        w = ET.Element("work")
        ET.SubElement(w, "work-title").text = title
        root.insert(0, w)
    return write_root(root, out)
