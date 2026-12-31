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
    _pair_slurs(part)
    _pair_pedals(part)
    _close_endings(part)
    if title:
        w = ET.Element("work")
        ET.SubElement(w, "work-title").text = title
        root.insert(0, w)
    return write_root(root, out)


def _endings(m, kinds):
    return [e for bl in m.findall("barline") for e in bl.findall("ending") if e.get("type") in kinds]


def _close_endings(part):
    """A volta bracket running to the end of its system is carried on in the
    next system when that system's reading closes it there (before any
    other volta starts); else it ends with its system ("discontinue"). An
    ending left open makes the repeats unreadable (they can't be played
    out)."""
    ms = part.findall("measure")
    sys_of, k = [], 0
    for m in ms:
        pr = m.find("print")
        k += pr is not None and pr.get("new-system") == "yes"
        sys_of.append(k)

    def carried_on(i, num):
        for m in ms[i:]:
            if sys_of[ms.index(m)] != sys_of[i]:
                return False
            if _endings(m, ("start",)) and not _endings(m, ("stop", "discontinue")):
                return False
            if any(e.get("number") == num for e in _endings(m, ("stop", "discontinue"))):
                return True
        return False

    def close(m, num):
        bl = next((b for b in m.findall("barline") if b.get("location", "right") == "right"), None)
        if bl is None:
            bl = ET.SubElement(m, "barline", {"location": "right"})
        e = ET.Element("ending", {"number": num, "type": "discontinue"})
        rep = bl.find("repeat")
        bl.insert(list(bl).index(rep) if rep is not None else len(bl), e)

    open_, last = None, None
    for i, m in enumerate(ms):
        if open_ is not None and sys_of[i] != sys_of[i - 1] and not carried_on(i, open_):
            close(last, open_)
            open_ = None
        starts = _endings(m, ("start",))
        if starts:
            if open_ is not None:
                close(last, open_)
            open_ = starts[0].get("number")
        if open_ is not None and _endings(m, ("stop", "discontinue")):
            open_ = None
        last = m
    if open_ is not None:
        close(last, open_)


def _pair_slurs(part):
    """A slur running into the next system is closed there when that
    system's reading found its end (reader state "slurs"); one whose other
    end was never found (a lost or misread system) is dropped rather than
    left open to the end of the piece."""
    open_, dangling = {}, []
    for m in part.findall("measure"):
        for n in m.iter("note"):
            for nt in n.findall("notations"):
                for sl in sorted(nt.findall("slur"), key=lambda e: e.get("type") != "stop"):
                    k = sl.get("number", "1")
                    if sl.get("type") == "start":
                        if k in open_:
                            dangling.append(open_[k])
                        open_[k] = (nt, sl)
                    elif sl.get("type") == "stop":
                        if k in open_:
                            del open_[k]
                        else:
                            dangling.append((nt, sl))
    for nt, sl in dangling + list(open_.values()):
        nt.remove(sl)
    for m in part.findall("measure"):
        for n in m.iter("note"):
            for nt in n.findall("notations"):
                if not len(nt):
                    n.remove(nt)


def _pedal_stop(like, voice=True):
    """A <direction> releasing the pedal, under the same staff as `like` (a
    pedal's <direction>), in its voice (voice=True) or none."""
    d = ET.Element("direction", {"placement": like.get("placement", "below")})
    p = like.find("direction-type/pedal")
    attrs = {"type": "stop"}
    for k in ("line", "sign"):
        if p is not None and p.get(k) is not None:
            attrs[k] = p.get(k)
    ET.SubElement(ET.SubElement(d, "direction-type"), "pedal", attrs)
    if voice and like.find("voice") is not None:
        ET.SubElement(d, "voice").text = like.findtext("voice")
    ET.SubElement(d, "staff").text = like.findtext("staff") or "1"
    return d


def _pair_pedals(part):
    """Pedal marks as a reader rebuilds them, in the file's order (music21
    keeps only the pedals whose start and release it sees, a release first):
    a "Ped." while the pedal is still down releases it there first (its
    star was not read); a release with no pedal down (its "Ped." not read,
    or a mark misread) is dropped; a pedal still down at the end of the
    piece is released there."""
    down = None
    ms = part.findall("measure")
    for m in ms:
        for d in list(m.findall("direction")):
            for dt in list(d.findall("direction-type")):
                p = dt.find("pedal")
                if p is None:
                    continue
                if p.get("type") == "start":
                    if down is not None:
                        m.insert(list(m).index(d), _pedal_stop(d))
                    down = d
                elif p.get("type") == "stop":
                    if down is None:
                        d.remove(dt)
                    else:
                        down = None
            if d.find("direction-type") is None:
                m.remove(d)
    if down is not None and ms:
        last = ms[-1]
        right = [i for i, e in enumerate(last) if e.tag == "barline" and e.get("location", "right") == "right"]
        last.insert(right[0] if right else len(last), _pedal_stop(down, voice=False))
