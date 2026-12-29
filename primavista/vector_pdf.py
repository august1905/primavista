"""Born-digital PDFs (MuseScore, LilyPond, Sibelius, Finale, Dorico exports)
read from what they draw instead of from pixels.

A page's characters name their symbols (glyphmaps: SMuFL code points, glyph
names of the embedded font) and its paths are the staff lines, stems, beams,
barlines, ledger lines, slurs and ties at their exact place. This module
turns them into what the network would have given the assembler, per
system crop at the canonical 20 px interline: Detections (glyph boxes in the
89-class taxonomy, line masks drawn from the paths) and the staff geometry
measured from the staff lines themselves. The assembler, rhythm solver and
MusicXML writer are unchanged.

    vp = vecextract.extract(pdf_page)
    lay = analyse(vp)                         # staves, systems, objects (pt)
    pv = PageVector(lay, render)              # the page drawn at 20 px interline
    for crop in pv.systems: crop.image, crop.detections(), crop.system()

Text comes with the PDF too: dynamics, tempo and other words, the title,
multi-bar rest counts and volta numbers (texts.py writes them).

decide(lay) says whether the page can be read this way ("vector"), needs the
network for the glyphs nobody mapped ("hybrid"), or is a scan or has no
vector staves ("raster").
"""
from __future__ import annotations

import math
import re

import numpy as np
import cv2

from . import detections as _dets
from . import staff as _staff
from . import staves as _staves

CANON_S = float(_staves.CANON_S)


# ============================================================================= objects
class Obj:
    """A symbol on the page (pt): class, box, and what it came from."""
    __slots__ = ("cls", "x0", "y0", "x1", "y1", "text", "src", "staff", "size", "extra")

    def __init__(self, cls, x0, y0, x1, y1, text=None, src=None, size=None, extra=None):
        self.cls = cls
        self.x0, self.y0, self.x1, self.y1 = float(x0), float(y0), float(x1), float(y1)
        self.text, self.src, self.size = text, src, size
        self.staff = None
        self.extra = extra or {}

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2

    def __repr__(self):
        return f"<Obj {self.cls} {self.text or ''} {self.cx:.1f},{self.cy:.1f} {self.x1 - self.x0:.1f}x{self.y1 - self.y0:.1f}>"


class VStaff:
    """A staff found from its five lines (pt)."""

    def __init__(self, ys, x0, x1, lw):
        self.ys = [float(y) for y in ys]
        self.x0, self.x1, self.lw = float(x0), float(x1), float(lw)
        self.S = (self.ys[4] - self.ys[0]) / 4.0

    @property
    def top(self):
        return self.ys[0]

    @property
    def bottom(self):
        return self.ys[4]

    @property
    def mid(self):
        return self.ys[2]

    def __repr__(self):
        return f"<VStaff {self.top:.1f}-{self.bottom:.1f} x {self.x0:.0f}-{self.x1:.0f} S={self.S:.2f}>"


class Layout:
    def __init__(self, vp):
        self.vp = vp
        self.staves = []        # VStaff, top to bottom
        self.systems = []       # [[staff index]]
        self.S = None           # page interline (pt)
        self.objects = []       # Obj
        self.lines = {}         # mask name -> [Shape or Seg]
        self.texts = []         # TextRun
        self.unknown = []       # characters of music fonts no map names (Char)
        self.stats = {}


# ============================================================================= straight pieces
class Seg:
    """A straight stroke (pt): from (xa, ya) to (xb, yb), thickness t."""
    __slots__ = ("xa", "ya", "xb", "yb", "t", "src", "kind", "dashed")

    def __init__(self, xa, ya, xb, yb, t, src=None, dashed=False):
        self.xa, self.ya, self.xb, self.yb, self.t = float(xa), float(ya), float(xb), float(yb), float(t)
        self.src, self.kind, self.dashed = src, None, dashed

    @property
    def length(self):
        return math.hypot(self.xb - self.xa, self.yb - self.ya)

    @property
    def horizontal(self):
        return abs(self.yb - self.ya) <= max(0.02 * abs(self.xb - self.xa), 0.05)

    @property
    def vertical(self):
        return abs(self.xb - self.xa) <= max(0.02 * abs(self.yb - self.ya), 0.05)

    @property
    def x0(self):
        return min(self.xa, self.xb)

    @property
    def x1(self):
        return max(self.xa, self.xb)

    @property
    def y0(self):
        return min(self.ya, self.yb)

    @property
    def y1(self):
        return max(self.ya, self.yb)

    def poly(self):
        """The stroke's outline (4 points)."""
        dx, dy = self.xb - self.xa, self.yb - self.ya
        L = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / L * self.t / 2, dx / L * self.t / 2
        return np.array([(self.xa + nx, self.ya + ny), (self.xb + nx, self.yb + ny),
                         (self.xb - nx, self.yb - ny), (self.xa - nx, self.ya - ny)])

    def __repr__(self):
        return f"<Seg {self.kind} ({self.xa:.1f},{self.ya:.1f})-({self.xb:.1f},{self.yb:.1f}) t={self.t:.2f}>"


def _rect_of(sh):
    """Axis-aligned rectangle (x0, y0, x1, y1) of a closed 4-corner shape, or None."""
    p = sh.pts
    if len(p) == 5 and np.allclose(p[0], p[-1], atol=1e-3):
        p = p[:4]
    if len(p) != 4:
        return None
    xs, ys = np.unique(np.round(p[:, 0], 2)), np.unique(np.round(p[:, 1], 2))
    if len(xs) <= 2 and len(ys) <= 2:
        return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())
    return None


def straight_pieces(shapes):
    """Seg for every straight stroke: stroked 2-point lines, stroked
    polylines (one per edge), thin rectangles (filled or stroked boxes)."""
    segs, rest = [], []
    for sh in shapes:
        if sh.curved:
            rest.append(sh)
            continue
        if (sh.filled or (sh.closed and sh.stroked)) and len(sh.pts) >= 3:
            r = _rect_of(sh)
            if r is not None:
                x0, y0, x1, y1 = r
                grow = sh.width if sh.stroked else 0.0
                w, h = x1 - x0, y1 - y0
                if h <= w:
                    yc = (y0 + y1) / 2
                    segs.append(Seg(x0 - grow / 2, yc, x1 + grow / 2, yc, h + grow, sh))
                else:
                    xc = (x0 + x1) / 2
                    segs.append(Seg(xc, y0 - grow / 2, xc, y1 + grow / 2, w + grow, sh))
                continue
            if sh.filled:
                rest.append(sh)
                continue
        if sh.stroked:
            p = sh.pts
            for i in range(len(p) - 1):
                if np.hypot(*(p[i + 1] - p[i])) > 1e-3:
                    segs.append(Seg(p[i][0], p[i][1], p[i + 1][0], p[i + 1][1], max(sh.width, 0.05), sh, sh.dashed))
            if sh.closed and len(p) > 2 and np.hypot(*(p[0] - p[-1])) > 1e-3:
                segs.append(Seg(p[-1][0], p[-1][1], p[0][0], p[0][1], max(sh.width, 0.05), sh, sh.dashed))
        else:
            rest.append(sh)
    return segs, rest


# ============================================================================= staves
def _merge_hlines(segs, ytol=0.12, gap=1.5):
    """Horizontal segments at one height joined into lines: [(y, x0, x1, t, [segs])]."""
    hs = sorted((s for s in segs if s.horizontal), key=lambda s: ((s.ya + s.yb) / 2, s.x0))
    lines = []
    for s in hs:
        y = (s.ya + s.yb) / 2
        for ln in reversed(lines[-12:]):
            # pieces of one line have one thickness: a beam lying on a staff
            # line is not part of it
            if abs(ln[0] - y) <= ytol and s.x0 <= ln[2] + gap and s.x1 >= ln[1] - gap \
                    and 0.6 <= s.t / max(ln[5], 1e-3) <= 1.6:
                ln[1], ln[2] = min(ln[1], s.x0), max(ln[2], s.x1)
                ln[4].append(s)
                ln[3] = max(ln[3], s.t)
                break
        else:
            lines.append([y, s.x0, s.x1, s.t, [s], s.t])
    return lines


def find_staves(segs, min_len=25.0):
    """Five equally spaced long horizontal lines with a common extent ->
    VStaff. Returns (staves, the segments that are staff lines)."""
    lines = [ln for ln in _merge_hlines(segs) if ln[2] - ln[1] >= min_len]
    lines.sort(key=lambda ln: ln[0])
    used = [False] * len(lines)
    staves, staff_segs = [], []

    def overlap(a, b):
        """Two lines of one staff: one thickness, one extent."""
        d = max(2.0, 0.03 * max(a[2] - a[1], b[2] - b[1]))
        return abs(a[1] - b[1]) <= d and abs(a[2] - b[2]) <= d and 0.6 <= a[5] / max(b[5], 1e-3) <= 1.6

    for i in range(len(lines)):
        if used[i]:
            continue
        found = None
        for j in range(i + 1, len(lines)):
            d = lines[j][0] - lines[i][0]
            if d > 20.0:
                break
            if d < 1.2 or used[j] or not overlap(lines[i], lines[j]) or lines[i][5] > 0.3 * d:
                continue
            seq = [i, j]
            for k in (2, 3, 4):
                want = lines[i][0] + k * d
                cand = [q for q in range(j + 1, len(lines)) if not used[q] and abs(lines[q][0] - want) <= 0.06 * d
                        and overlap(lines[i], lines[q])]
                if not cand:
                    break
                seq.append(min(cand, key=lambda q: abs(lines[q][0] - want)))
            if len(seq) == 5:
                found = seq
                break
        if not found:
            continue
        # a sixth line at the same spacing and extent: a tablature staff, not ours
        d = (lines[found[4]][0] - lines[found[0]][0]) / 4
        six = [q for q in range(len(lines)) if q not in found and abs(lines[q][0] - (lines[found[4]][0] + d)) <= 0.06 * d
               and overlap(lines[found[0]], lines[q]) and abs((lines[q][2] - lines[q][1]) - (lines[found[0]][2] - lines[found[0]][1])) < 2]
        for q in found:
            used[q] = True
        if six:
            continue
        ls = [lines[q] for q in found]
        x0 = float(np.median([ln[1] for ln in ls]))
        x1 = float(np.median([ln[2] for ln in ls]))
        staves.append(VStaff([ln[0] for ln in ls], x0, x1, float(np.median([ln[3] for ln in ls]))))
        for ln in ls:
            staff_segs.extend(ln[4])
    staves.sort(key=lambda s: (s.top, s.x0))
    return staves, staff_segs


def group_systems(staves, segs, objs):
    """Staves joined into systems by what connects them: a vertical stroke
    (barline, the system's opening line, a bracket) or a brace / bracket
    glyph spanning the gap between two staves one above the other."""
    n = len(staves)
    if not n:
        return []
    join = [False] * max(0, n - 1)
    verts = [s for s in segs if s.vertical]
    conn = [o for o in objs if o.cls in ("brace", "bracket")]
    for k in range(n - 1):
        a, b = staves[k], staves[k + 1]
        if min(a.x1, b.x1) - max(a.x0, b.x0) < 0.3 * min(a.x1 - a.x0, b.x1 - b.x0):
            continue      # side by side, not one above the other
        S = (a.S + b.S) / 2
        lo, hi = a.bottom + 0.5 * S, b.top - 0.5 * S
        xa, xb = max(a.x0, b.x0) - 4.0 * S, min(a.x1, b.x1) + 0.5 * S
        for s in verts:
            if s.y0 <= lo and s.y1 >= hi and xa <= s.xa <= xb:
                join[k] = True
                break
        if not join[k]:
            for o in conn:
                if o.y0 <= a.bottom and o.y1 >= b.top and xa - 2 * S <= o.cx <= a.x0 + S:
                    join[k] = True
                    break
    systems, cur = [], [0]
    for k in range(n - 1):
        if join[k]:
            cur.append(k + 1)
        else:
            systems.append(cur)
            cur = [k + 1]
    systems.append(cur)
    return systems


# ============================================================================= glyph objects
def _staff_of(staves, x, y):
    best, bd = None, 1e9
    for k, s in enumerate(staves):
        if x < s.x0 - 6 * s.S or x > s.x1 + 2 * s.S:
            continue
        d = 0.0 if s.top <= y <= s.bottom else min(abs(y - s.top), abs(y - s.bottom))
        if d < bd:
            best, bd = k, d
    return best, bd


def _union(objs, cls, text=None, src=None, size=None, extra=None):
    return Obj(cls, min(o.x0 for o in objs), min(o.y0 for o in objs), max(o.x1 for o in objs),
               max(o.y1 for o in objs), text, src, size, extra)


def glyph_objects(vp, staves, S):
    """Obj for every resolved music character; digits, dynamics letters,
    ottava parts, repeat dots and wiggles combined into their symbols.
    Returns (objects, unknown chars, characters of music fonts)."""
    objs, unknown, parts = [], [], []
    small = _small_heads(vp, staves)
    music = [c for c in vp.chars if c.font.music]
    for c in music:
        if c.role and c.role[0] == "unknown":
            unknown.append(c)
            continue
        o = Obj(c.cls, c.x0, c.y0, c.x1, c.y1, src=c, size=c.size)
        if c.cls is None:
            if c.role and c.role[0] in ("ts", "digit", "tuplet", "finger", "dyn", "ottava", "repeat_dot", "wiggle",
                                        "metro", "punct", "tuplet_colon", "ts_other", "ottava_paren", "dot"):
                o.text = str(c.role[1]) if len(c.role) > 1 else None
                o.extra["role"] = c.role
                parts.append(o)
            elif c.role and c.role[0] in ("stem", "barline", "staff", "grace_note"):
                o.extra["role"] = c.role
                parts.append(o)
            continue
        if id(c) in small:
            o.cls = c.cls.replace("notehead_", "notehead_small_")
        if c.cls == "repeat_dots" and c.role and c.role[0] == "repeat_dot":
            o.extra["role"] = c.role
            parts.append(o)
            continue
        objs.append(o)
    objs.extend(_combine_parts(parts, staves, S, objs))
    _clef_octaves(objs, parts, S)
    return objs, unknown


def _small_heads(vp, staves):
    """ids of the grace / cue noteheads: narrower, for their staff's spacing,
    than the page's normal heads of the same kind (the 90th percentile)."""
    by = {}
    for c in vp.chars:
        if c.cls in ("notehead_black", "notehead_half", "notehead_whole"):
            k, _ = _staff_of(staves, c.cx, c.cy)
            if k is not None:
                by.setdefault(c.cls, []).append((c, c.w / staves[k].S))
    out = set()
    for cls, lst in by.items():
        ref = float(np.percentile([r for _, r in lst], 90))
        out |= {id(c) for c, r in lst if r < 0.8 * ref}
    return out


def _rows(parts, S, gap):
    """Parts on one baseline, left to right, close together -> groups."""
    parts = sorted(parts, key=lambda o: (round(o.cy / (0.5 * S)), o.x0))
    groups = []
    for o in sorted(parts, key=lambda o: o.x0):
        for g in groups:
            last = g[-1]
            if abs(last.cy - o.cy) <= 0.35 * S and o.x0 - last.x1 <= gap * S and o.x0 >= last.x0:
                g.append(o)
                break
        else:
            groups.append([o])
    return groups


def _combine_parts(parts, staves, S, objs):
    out = []
    by_role = {}
    for o in parts:
        by_role.setdefault(o.extra["role"][0], []).append(o)
    # time-signature digits: each its own ts_N inside the staff; above or
    # below it (a multi-bar rest's count, MuseScore) they are a number
    for o in by_role.get("ts", []) + by_role.get("digit", []):
        k, d = _staff_of(staves, o.cx, o.cy)
        st = staves[k] if k is not None else None
        role = o.extra["role"][0]
        if st is not None and st.top - 0.3 * st.S <= o.cy <= st.bottom + 0.3 * st.S \
                and (o.y1 - o.y0) >= 1.2 * st.S:
            out.append(Obj(f"ts_{o.text}", o.x0, o.y0, o.x1, o.y1, src=o.src, size=o.size))
        else:
            o.extra["number"] = True
            by_role.setdefault("number", []).append(o)
    for g in _rows(by_role.get("number", []), S, 0.4):
        txt = "".join(o.text for o in g)
        out.append(_union(g, "text_other", txt, extra={"digits": txt}))
    for g in _rows(by_role.get("tuplet", []), S, 0.4):
        txt = "".join(o.text for o in g)
        cls = f"tuplet_{txt}" if f"tuplet_{txt}" in _dets.NAMES else "tuplet_other"
        out.append(_union(g, cls, txt))
    for g in _rows(by_role.get("finger", []), S, 0.2):
        out.append(_union(g, "fingering", "".join(o.text for o in g)))
    for g in _rows(by_role.get("dyn", []), S, 0.35):
        out.append(_union(g, "dynamic", "".join(o.text for o in g)))
    for g in _rows(by_role.get("ottava", []), S, 0.3):
        kinds = [o.text for o in g]
        k, _ = _staff_of(staves, g[0].cx, g[0].cy)
        below = k is not None and g[0].cy > staves[k].mid
        num = "15" if any(t.startswith("15") for t in kinds) else "8"
        explicit = [t for t in kinds if t not in ("8", "15")]
        if explicit:
            cls = {"8va": "ottava_8va", "8vb": "ottava_8vb", "15ma": "ottava_15ma",
                   "15mb": "ottava_15mb"}.get(explicit[0], "ottava_8va")
        else:
            cls = ("ottava_15mb" if below else "ottava_15ma") if num == "15" else ("ottava_8vb" if below else "ottava_8va")
        out.append(_union(g, cls, "".join(kinds)))
    # single repeat dots (MuseScore draws them one by one): pairs over a staff
    dots = sorted(by_role.get("repeat_dot", []), key=lambda o: (o.cx, o.cy))
    used = set()
    for i, a in enumerate(dots):
        if i in used:
            continue
        for j in range(i + 1, len(dots)):
            b = dots[j]
            if j not in used and abs(b.cx - a.cx) <= 0.3 * S and 0.5 * S <= abs(b.cy - a.cy) <= 1.5 * S:
                used |= {i, j}
                out.append(_union([a, b], "repeat_dots"))
                break
    # a font with one dot for both (MusiXTeX): staccato straight over or
    # under a head, else an augmentation dot
    heads = [o for o in objs if o.cls and o.cls.startswith("notehead")]
    for o in by_role.get("dot", []):
        stacc = any(abs(o.cx - h.cx) <= 0.5 * (h.x1 - h.x0) and 0.3 * S <= abs(o.cy - h.cy) <= 2.5 * S
                    for h in heads)
        out.append(Obj("dot_staccato" if stacc else "dot_augmentation", o.x0, o.y0, o.x1, o.y1, src=o.src,
                       size=o.size))
    # arpeggio wiggles: one arpeggio per vertical run
    wig = [o for o in by_role.get("wiggle", []) if o.extra["role"][1] == "arpeggio"]
    for g in _vruns(wig, S):
        out.append(_union(g, "arpeggio"))
    return out


def _vruns(objs, S):
    groups = []
    for o in sorted(objs, key=lambda o: (o.cx, o.y0)):
        for g in groups:
            last = g[-1]
            if abs(last.cx - o.cx) <= 0.5 * S and o.y0 - last.y1 <= 0.5 * S:
                g.append(o)
                break
        else:
            groups.append([o])
    return groups


def _clef_octaves(objs, parts, S):
    """A clef with a small 8 under (over) it: clef_G8vb (clef_G8va), clef_F8vb."""
    eights = [o for o in objs + parts if o.text == "8" and o.cls in (None, "text_other", "fingering", "ts_8")]
    for c in objs:
        if c.cls not in ("clef_G", "clef_F"):
            continue
        for e in eights:
            if c.x0 - 0.3 * S <= e.cx <= c.x1 + 0.3 * S and (e.y1 - e.y0) < 1.5 * S:
                if 0 <= e.y0 - c.y1 + 0.6 * S <= 1.2 * S:
                    c.cls = c.cls + "8vb"
                elif 0 <= c.y0 - e.y1 + 0.6 * S <= 1.2 * S and c.cls == "clef_G":
                    c.cls = "clef_G8va"


# ============================================================================= shape kinds
MASK_OF = {"staff_line": "staff_line", "ledger": "ledger_line", "stem": "stem", "beam": "beam",
           "barline_thin": "barline_thin", "barline_thick": "barline_thick", "tie": "tie", "slur": "slur",
           "tuplet_bracket": "tuplet_bracket", "ending_bracket": "ending_bracket", "ottava_line": "ottava_line",
           "other": "other_symbol", "text": "text"}


def _near_head(heads, x, y, S, dx=0.35, dy=0.7):
    for h in heads:
        if h.x0 - dx * S <= x <= h.x1 + dx * S and h.y0 - dy * S <= y <= h.y1 + dy * S:
            return h
    return None


def classify(lay, segs, curves, staff_segs):
    """Kind of every stroke and curve: staff line, ledger, stem, beam,
    barline, tie, slur, bracket ... Objects made of strokes (multi-bar
    rest, hairpin, system bracket, brace drawn as a path) join lay.objects."""
    S = lay.S
    staves = lay.staves
    heads = [o for o in lay.objects if o.cls.startswith("notehead_")]
    staff_ids = {id(s) for s in staff_segs}
    lines = {k: [] for k in MASK_OF}
    for s in segs:
        if id(s) in staff_ids:
            s.kind = "staff_line"
            lines["staff_line"].append(s)
    rest = [s for s in segs if s.kind is None]
    # ---- vertical strokes: barlines, stems, brackets
    for s in rest:
        if not s.vertical or s.length < 0.6 * S:
            continue
        x, y0, y1 = s.xa, s.y0, s.y1
        tops = [st for st in staves if st.x0 - 1.0 * st.S <= x <= st.x1 + 0.5 * st.S]
        top_hit = [st for st in tops if abs(y0 - st.top) <= 0.3 * st.S]
        bot_hit = [st for st in tops if abs(y1 - st.bottom) <= 0.3 * st.S]
        at_head = _near_head(heads, x, y0, S) or _near_head(heads, x, y1, S)
        if top_hit and bot_hit and top_hit[0].top <= bot_hit[0].bottom and not (at_head and len(top_hit) == 1
                                                                                and top_hit[0] is bot_hit[0]
                                                                                and s.t < 0.25 * S):
            s.kind = "barline_thick" if s.t >= 0.3 * S else "barline_thin"
            if bot_hit[0] is not top_hit[0] and s.t >= 0.3 * S and x < top_hit[0].x0 + 0.5 * S:
                s.kind = "bracket"
        elif at_head is not None and s.t <= 0.3 * S and s.length <= 14 * S:
            s.kind = "stem"
        elif s.t >= 0.3 * S and s.length >= 3 * S and any(x < st.x0 + 0.5 * S for st in tops):
            s.kind = "bracket"
        if s.kind:
            lines.setdefault(s.kind, []).append(s)
    stems = lines["stem"]
    # ---- horizontal strokes: ledger lines, multi-bar rests, beams drawn as boxes
    for s in rest:
        if s.kind or not s.horizontal:
            continue
        y = (s.ya + s.yb) / 2
        k, d = _staff_of(staves, s.cx if hasattr(s, "cx") else (s.x0 + s.x1) / 2, y)
        st = staves[k] if k is not None else None
        if st is None:
            continue
        SS = st.S
        if s.length <= 4.5 * SS and s.t <= 0.35 * SS and (y < st.top - 0.5 * SS or y > st.bottom + 0.5 * SS):
            off = (st.top - y) / SS if y < st.top else (y - st.bottom) / SS
            if abs(off - round(off)) <= 0.25 and any(h.x1 >= s.x0 - 0.2 * SS and h.x0 <= s.x1 + 0.2 * SS
                                                     and abs(h.cy - y) <= 1.1 * SS for h in heads):
                s.kind = "ledger"
                lines["ledger"].append(s)
                continue
        if s.t >= 0.3 * SS and _touches_stem(s.poly(), stems, SS):
            s.kind = "beam"
            lines["beam"].append(s)
            continue
        if s.t >= 0.35 * SS and s.length >= 1.5 * SS and abs(y - st.mid) <= 0.6 * SS:
            s.kind = "mrest"
            lay.objects.append(Obj("rest_multi", s.x0, y - s.t / 2, s.x1, y + s.t / 2, src=s))
            continue
    # ---- filled polygons: beams (two vertical sides), tremolo strokes
    single = []
    for sh in [c for c in curves if not c.curved and c.filled]:
        p = sh.pts
        S_ = S
        if len(p) in (4, 5):
            q = p[:4]
            xs = np.round(q[:, 0], 1)
            if len(set(xs)) == 2:
                xa, xb = sorted(set(xs))
                left = q[xs == xa][:, 1]
                thick = float(abs(left.max() - left.min()))
                if 0.25 * S_ <= thick <= 0.8 * S_ and xb - xa >= 0.4 * S_:
                    hit = _stems_crossed(sh, stems, S_)
                    sh.kind = "beam"
                    if len(hit) == 1 and xb - xa <= 1.8 * S_ and not _touches_stem_end(sh, hit[0], S_):
                        single.append((sh, hit[0]))
                    else:
                        lines["beam"].append(sh)
                    continue
        sh.kind = "other"
        lines["other"].append(sh)
    # a short stroke across one stem: a partial beam (a 16th's hook) when a
    # beam runs along that stem within a space of it, else a tremolo stroke
    for sh, st in single:
        yc = (sh.y0 + sh.y1) / 2
        hook = any(b is not sh and b.x0 - 0.1 * S <= st.xa <= b.x1 + 0.1 * S and abs((b.y0 + b.y1) / 2 - yc) <= 1.6 * S
                   for b in lines["beam"])
        if hook:
            lines["beam"].append(sh)
        else:
            sh.kind = "tremolo"
            lay.objects.append(Obj("tremolo", sh.x0, sh.y0, sh.x1, sh.y1, src=sh))
    # ---- curves: ties, slurs, braces
    for sh in [c for c in curves if c.curved]:
        w, h = sh.x1 - sh.x0, sh.y1 - sh.y0
        if h >= 3 * S and w <= 1.6 * S:
            sh.kind = "brace"
            lay.objects.append(Obj("brace", sh.x0, sh.y0, sh.x1, sh.y1, src=sh))
            continue
        if w >= 0.6 * S and h <= max(0.8 * w, 2.5 * S):
            sh.kind = "tie" if _is_tie(sh, heads, S, lay.staves) else "slur"
            lines[sh.kind].append(sh)
            continue
        sh.kind = "other"
        lines["other"].append(sh)
    # ---- the remaining strokes: hairpins, brackets, ottava lines, beams drawn as strokes
    _lines_rest(lay, [s for s in rest if not s.kind], lines, heads, stems)
    lay.lines = lines


def _touches_stem(poly, stems, S):
    """A stem ends at or passes through the shape (a beam)."""
    x0, x1 = poly[:, 0].min(), poly[:, 0].max()
    y0, y1 = poly[:, 1].min(), poly[:, 1].max()
    for st in stems:
        if x0 - 0.1 * S <= st.xa <= x1 + 0.1 * S and st.y0 - 0.3 * S <= y1 and st.y1 + 0.3 * S >= y0:
            return True
    return False


def _stems_crossed(sh, stems, S):
    return [st for st in stems if sh.x0 - 0.05 * S <= st.xa <= sh.x1 + 0.05 * S
            and st.y0 - 0.2 * S <= (sh.y0 + sh.y1) / 2 <= st.y1 + 0.2 * S]


def _touches_stem_end(sh, st, S):
    yc = (sh.y0 + sh.y1) / 2
    return min(abs(yc - st.y0), abs(yc - st.y1)) <= 0.6 * S


def _is_tie(sh, heads, S, staves=()):
    """A curve between two heads at the same height with no head between
    them near that height (a tie); else a slur (A. G A under one curve).
    A tie broken by the end of a line has a head at one end only, the other
    end (the arc's top, so a little higher or lower) before the first head
    of its staff or after the last."""
    p = sh.pts
    i0, i1 = int(np.argmin(p[:, 0])), int(np.argmax(p[:, 0]))
    (xa, ya), (xb, yb) = p[i0], p[i1]
    if abs(ya - yb) > 0.8 * S:
        return False
    ha = [h for h in heads if abs(h.cy - ya) <= 1.2 * S and h.x0 - 1.2 * S <= xa <= h.x1 + 0.6 * S]
    hb = [h for h in heads if abs(h.cy - yb) <= 1.2 * S and h.x0 - 0.6 * S <= xb <= h.x1 + 1.2 * S]
    full = [(a, b) for a in ha for b in hb if a is not b and abs(a.cy - b.cy) <= 0.25 * S and b.cx > a.cx + 0.3 * S]
    if full:
        if abs(ya - yb) > 0.35 * S:
            return False
        # between: not a head of either end's chord (a second sits a head's
        # width aside); a step from the ends on either side (A G A), a third
        # only on the curve's side (another voice's notes a third away lie
        # on the other side of a tie)
        down = sh.y1 - max(ya, yb) >= min(ya, yb) - sh.y0
        return any(not any(a.cx + 1.05 * (a.x1 - a.x0) < h.cx < b.cx - 1.05 * (b.x1 - b.x0) and
                           abs(h.cy - a.cy) <= 1.0 * S and
                           (abs(h.cy - a.cy) <= 0.6 * S or
                            (h.cy >= a.cy - 0.1 * S if down else h.cy <= a.cy + 0.1 * S)) for h in heads)
                   for a, b in full)
    if (ha or hb) and staves and sh.x1 - sh.x0 <= 8 * S:
        k, _ = _staff_of(staves, (xa + xb) / 2, (ya + yb) / 2)
        if k is not None:
            mine = [h for h in heads if _staff_of(staves, h.cx, h.cy)[0] == k]
            if hb and xa < min(h.x0 for h in hb) - 0.3 * S and \
                    all(h.cx >= min(b.cx for b in hb) - 0.3 * S for h in mine):
                return True            # the second half: from the line's start to its first note
            if ha and xb > max(h.x1 for h in ha) + 0.3 * S and \
                    all(h.cx <= max(a.cx for a in ha) + 0.3 * S for h in mine):
                return True            # the first half: from its last note to the line's end
    return False


def _lines_rest(lay, segs, lines, heads, stems):
    S = lay.S
    staves = lay.staves
    texts_digits = [o for o in lay.objects if o.cls.startswith("tuplet_")]
    ott = [o for o in lay.objects if o.cls.startswith("ottava_")]
    used = set()
    # hairpins: two strokes from one point, opening symmetrically
    diag = [s for s in segs if not s.horizontal and not s.vertical and s.length >= 1.0 * S]
    for i, a in enumerate(diag):
        if id(a) in used:
            continue
        for b in diag[i + 1:]:
            if id(b) in used:
                continue
            for pa, pb in (((a.xa, a.ya), (b.xa, b.ya)), ((a.xb, a.yb), (b.xb, b.yb)),
                           ((a.xa, a.ya), (b.xb, b.yb)), ((a.xb, a.yb), (b.xa, b.ya))):
                if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) <= 0.15 * S:
                    if abs(a.length - b.length) <= 0.15 * max(a.length, b.length) and \
                            (a.ya - a.yb) * (b.ya - b.yb) * (a.xb - a.xa) * (b.xb - b.xa) < 0:
                        used |= {id(a), id(b)}
                        x0, x1 = min(a.x0, b.x0), max(a.x1, b.x1)
                        y0, y1 = min(a.y0, b.y0), max(a.y1, b.y1)
                        tipx = pa[0]
                        o = Obj("hairpin", x0, y0, x1, y1, src=(a, b),
                                extra={"wedge": "crescendo" if abs(tipx - x0) < abs(tipx - x1) else "diminuendo"})
                        lay.objects.append(o)
                        a.kind = b.kind = "other"
                        lines["other"].extend([a, b])
                    break
            if id(a) in used:
                break
    # horizontal brackets: tuplet (a number in its gap), ottava (dashed, after
    # an 8va), ending (volta: over the top staff with a hook down at its left);
    # a stroke on a beam's edge is that beam's outline (LilyPond strokes it)
    beams = list(lines["beam"])

    def on_beam(s):
        return any(b.x0 - 0.3 * S <= s.x0 and s.x1 <= b.x1 + 0.3 * S and
                   b.y0 - 0.3 * S <= min(s.ya, s.yb) and max(s.ya, s.yb) <= b.y1 + 0.3 * S for b in beams)

    for s in segs:
        if s.kind or id(s) in used:
            continue
        if on_beam(s):
            s.kind = "beam"
            lines["beam"].append(s)
            continue
        y = (s.ya + s.yb) / 2
        xm = (s.x0 + s.x1) / 2
        k, _ = _staff_of(staves, xm, y)
        if k is None:
            s.kind = "other"
            lines["other"].append(s)
            continue
        st = staves[k]
        if s.horizontal or abs(s.yb - s.ya) <= 0.6 * abs(s.xb - s.xa):
            near_t = [o for o in texts_digits if o.x0 - 2.5 * S <= xm <= o.x1 + 2.5 * S and abs(o.cy - y) <= 1.2 * S
                      and (o.x0 - 3 * S <= s.x1 and o.x1 + 3 * S >= s.x0)]
            near_o = [o for o in ott if abs(o.cy - y) <= 1.0 * S and o.x1 - 0.5 * S <= s.x0 <= o.x1 + 6 * S]
            if near_t and s.t <= 0.25 * S and s.length <= 30 * S:
                s.kind = "tuplet_bracket"
            elif (s.dashed or near_o) and s.t <= 0.25 * S:
                s.kind = "ottava_line"
            elif s.horizontal and y < st.top - 1.0 * st.S and s.length >= 2 * S:
                s.kind = "ending_bracket"
            elif not s.horizontal and s.t >= 0.3 * S and _touches_stem(s.poly(), stems, S):
                s.kind = "beam"
            else:
                s.kind = "other"
        else:
            s.kind = "other"
        lines[s.kind].append(s)
    # hooks: short vertical strokes at the end of a tuplet / ending / ottava bracket
    for s in segs:
        if s.kind != "other" or not s.vertical or s.length > 4 * S:
            continue
        for kind in ("tuplet_bracket", "ending_bracket", "ottava_line"):
            for b in lines[kind]:
                if any(math.hypot(px - qx, py - qy) <= 0.3 * S for px, py in ((s.xa, s.ya), (s.xb, s.yb))
                       for qx, qy in ((b.xa, b.ya), (b.xb, b.yb))):
                    s.kind = kind
                    break
            if s.kind != "other":
                lines["other"].remove(s)
                lines[kind].append(s)
                break


# ============================================================================= text
class TextRun:
    """Characters of a text font on one baseline, close together (a word or
    a phrase: a gap wider than a space ends it)."""

    def __init__(self, chars):
        self.chars = chars
        parts = [chars[0].text]
        for p, c in zip(chars, chars[1:]):
            if c.x0 - p.x1 > 0.18 * c.size:
                parts.append(" ")
            parts.append(c.text)
        self.text = "".join(parts).strip()
        self.x0 = min(c.x0 for c in chars)
        self.y0 = min(c.y0 for c in chars)
        self.x1 = max(c.x1 for c in chars)
        self.y1 = max(c.y1 for c in chars)
        self.base = float(np.median([c.oy for c in chars]))
        self.size = float(np.median([c.size for c in chars]))
        self.font = chars[0].font
        self.cls = None
        n = self.font.name.lower()
        self.bold = "bold" in n or "black" in n or "heavy" in n or "semibold" in n
        self.italic = "ital" in n or "oblique" in n
        self.row = None

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2

    def __repr__(self):
        return f"<Text {self.cls} {self.text!r} {self.x0:.0f},{self.y0:.0f} size={self.size:.1f}>"


def text_runs(vp):
    """Runs of text-font characters (words and phrases on one baseline)."""
    cs = [c for c in vp.chars if not c.font.music and c.text and c.text.isprintable() and abs(c.angle) < 5]
    runs = []
    for c in sorted(cs, key=lambda c: c.x0):
        for r in reversed(runs[-40:]):
            last = r[-1]
            if last.font is c.font and abs(last.oy - c.oy) <= 0.25 * c.size and \
                    abs(last.size - c.size) <= 0.15 * c.size and -0.15 * c.size <= c.x0 - last.x1 <= 0.6 * c.size:
                r.append(c)
                break
        else:
            runs.append([c])
    return [TextRun(r) for r in runs]


def _text_rows(runs):
    """Runs on one baseline in one font and size: a row (lyrics, chord names)."""
    rows = []
    for r in sorted(runs, key=lambda r: (r.base, r.x0)):
        for row in rows:
            q = row[0]
            if q.font is r.font and abs(q.size - r.size) <= 0.1 * r.size and abs(q.base - r.base) <= 0.3 * r.size:
                row.append(r)
                break
        else:
            rows.append([r])
    for row in rows:
        for r in row:
            r.row = row
    return rows


_DYN_RE = re.compile(r"^(p{1,6}|f{1,6}|mp|mf|sfz?|sffz|sfp|sfpp|fp|fz|rfz?|sfzp|pf|n)$")
_CHORD_RE = re.compile(r"^(N\.?C\.?|[A-G][#b\u266f\u266d]?(m|maj|min|mi|dim|aug|sus|add|M|\u00b0|\u00f8|o|\+|-|"
                       r"\u0394|alt)*\d*(\(?[#b\u266f\u266d+-]?\d+\)?)*(/[A-G][#b\u266f\u266d]?)?)$")
_VOLTA_RE = re.compile(r"^\d{1,2}(\s*[.,]\s*\d{1,2})*\s*\.?$")


def _staves_near(staves, r, S):
    """(staff the text is above, staff it is below, staff it is inside)."""
    over = [s for s in staves if s.x0 - 6 * S <= r.cx <= s.x1 + 2 * S]
    above_of = [s for s in over if s.top >= r.cy]
    below_of = [s for s in over if s.bottom <= r.cy]
    inside = [s for s in over if s.top < r.cy < s.bottom]
    a = min(above_of, key=lambda s: s.top - r.cy) if above_of else None
    b = max(below_of, key=lambda s: s.bottom) if below_of else None
    return a, b, (inside[0] if inside else None)


def classify_texts(lay):
    """Class of every text run: title, header (credits, page numbers),
    dynamic, tempo, words (expression), lyric, chord, measure_number,
    volta, fingering, tuplet, number."""
    S = lay.S
    staves = lay.staves
    if not lay.texts:
        return
    _text_rows(lay.texts)
    first_top = min(s.top for s in staves)
    last_bot = max(s.bottom for s in staves)
    med = float(np.median([r.size for r in lay.texts]))
    tops = {lay.systems[j][0] for j in range(len(lay.systems))} if lay.systems else set(range(len(staves)))
    heads = [o for o in lay.objects if o.cls.startswith("notehead_")]
    top_hdr = [r for r in lay.texts if r.y1 < first_top - 6 * S]
    big = max((r.size for r in top_hdr), default=0)
    for r in lay.texts:
        t = r.text
        if r.y1 < first_top - 6 * S:
            r.cls = "title" if r.size >= big - 0.01 and r.size >= 1.3 * med else "header"
            continue
        if r.y0 > last_bot + 10 * S:
            r.cls = "header"
            continue
        above, below, inside = _staves_near(staves, r, S)
        if above is None and below is None and inside is None:
            r.cls = "header"
            continue
        is_top = above is not None and staves.index(above) in tops
        if _DYN_RE.match(t) and (r.italic or r.bold):
            r.cls = "dynamic"
        elif t.isdigit() and len(t) <= 3:
            if r.italic:
                r.cls = "tuplet"
            elif above is not None and is_top and r.x1 <= above.x0 + 3 * S and r.y1 <= above.top:
                r.cls = "measure_number"
            elif len(t) == 1 and t in "012345" and _near_head(heads, r.cx, r.cy, S, dx=1.0, dy=3.0) is not None \
                    and r.size <= 1.05 * med:
                r.cls = "fingering"
            else:
                r.cls = "number"
        elif _VOLTA_RE.match(t) and above is not None and is_top and r.y1 <= above.top:
            r.cls = "volta"
        elif t in ("8va", "8vb", "15ma", "15mb", "8va bassa", "8va alta", "loco"):
            r.cls = "ottava"
        elif all(_CHORD_RE.match(w) for w in t.split()) and above is not None and above.top - r.y1 <= 8 * S and \
                sum(1 for q in r.row if _CHORD_RE.match(q.text)) >= max(1, 0.6 * len(r.row)):
            r.cls = "chord"
        elif below is not None and r.y0 > below.bottom + 0.5 * S and not r.bold and not r.italic and \
                len(r.row) >= 2 and r.y0 < below.bottom + 12 * S:
            r.cls = "lyric"
        elif r.bold and above is not None and is_top and r.y1 <= above.top:
            r.cls = "tempo"
        else:
            r.cls = "words"


TEXT_CLASS = {"dynamic": "dynamic", "measure_number": "measure_number", "fingering": "fingering",
              "volta": "ending_number", "chord": "chord_symbol", "lyric": "lyric", "tempo": "tempo_text",
              "words": "text_other", "number": "text_other"}


def text_objects(lay):
    """Obj of the text runs the network would have boxed (titles, credits and
    tuplet numbers are not)."""
    out = []
    for r in lay.texts:
        cls = TEXT_CLASS.get(r.cls)
        t = r.text
        if r.cls == "ottava":
            cls = {"8va": "ottava_8va", "8vb": "ottava_8vb", "15ma": "ottava_15ma", "15mb": "ottava_15mb",
                   "8va bassa": "ottava_8vb", "8va alta": "ottava_8va"}.get(t)
        if cls:
            out.append(Obj(cls, r.x0, r.y0, r.x1, r.y1, text=t, src=r, size=r.size))
    return out


def tuplet_texts(lay):
    """Italic numbers in a text font (tuplet numbers of LilyPond, Sibelius,
    Finale) near the notes."""
    out = []
    heads = [o for o in lay.objects if o.cls.startswith("notehead_")]
    for r in lay.texts:
        if r.italic and r.text.isdigit() and len(r.text) <= 2 and r.size <= 2.6 * lay.S \
                and _near_head(heads, r.cx, r.cy, lay.S, dx=3.0, dy=6.0) is not None:
            k, d = _staff_of(lay.staves, r.cx, r.cy)
            if k is not None and d <= 8 * lay.S:
                cls = f"tuplet_{r.text}" if f"tuplet_{r.text}" in _dets.NAMES else "tuplet_other"
                r.cls = "tuplet"
                out.append(Obj(cls, r.x0, r.y0, r.x1, r.y1, text=r.text, src=r, size=r.size))
    return out


# ============================================================================= the page
def _repeat_dot_pairs(lay):
    """Two augmentation-dot glyphs one over the other in a staff's middle
    spaces, beside a barline and not right of two heads at their heights:
    repeat dots (LilyPond draws them with its one dot)."""
    bars = lay.lines.get("barline_thin", []) + lay.lines.get("barline_thick", [])
    heads = [o for o in lay.objects if o.cls.startswith("notehead_")]
    dots = [o for o in lay.objects if o.cls == "dot_augmentation"]
    gone = set()
    for st in lay.staves:
        S = st.S
        up = [o for o in dots if abs(o.cy - (st.mid - 0.5 * S)) <= 0.25 * S]
        lo = [o for o in dots if abs(o.cy - (st.mid + 0.5 * S)) <= 0.25 * S]
        for a in up:
            for b in lo:
                if id(a) in gone or id(b) in gone or abs(a.cx - b.cx) > 0.2 * S:
                    continue
                if not any(bar.x0 - 1.5 * S <= a.cx <= bar.x1 + 1.5 * S and bar.y0 <= st.mid <= bar.y1
                           for bar in bars):
                    continue
                owned = [any(abs(h.cy - d.cy) <= 0.6 * S and d.x0 - 1.6 * S <= h.x1 <= d.x0 + 0.1 * S
                             for h in heads) for d in (a, b)]
                if all(owned):
                    continue
                gone |= {id(a), id(b)}
                lay.objects.append(_union([a, b], "repeat_dots"))
    if gone:
        lay.objects = [o for o in lay.objects if id(o) not in gone]


def analyse(vp):
    """Layout of a VecPage: staves and systems from the vector lines, every
    symbol as an Obj, every stroke with its kind, text runs."""
    lay = Layout(vp)
    segs, curves = straight_pieces(vp.shapes)
    staves, staff_segs = find_staves(segs)
    lay.staves = staves
    lay.texts = text_runs(vp)
    if not staves:
        lay.stats = {"staves": 0}
        return lay
    lay.S = float(np.median([s.S for s in staves]))
    objs, unknown = glyph_objects(vp, staves, lay.S)
    lay.objects = objs
    lay.unknown = unknown
    lay.objects.extend(tuplet_texts(lay))
    classify(lay, segs, curves, staff_segs)
    _repeat_dot_pairs(lay)
    lay.systems = group_systems(staves, segs, lay.objects)
    classify_texts(lay)
    lay.objects.extend(text_objects(lay))
    n_music = sum(1 for c in vp.chars if c.font.music)
    lay.stats = {"staves": len(staves), "systems": len(lay.systems), "music_chars": n_music,
                 "unknown_chars": len(unknown), "heads": sum(o.cls.startswith("notehead_") for o in objs),
                 "texts": len(lay.texts)}
    return lay


def title_of(lay):
    """The page's title (the largest text above the music), or None."""
    ts = [r for r in lay.texts if r.cls == "title"]
    if not ts:
        return None
    ts.sort(key=lambda r: (r.base, r.x0))
    return " ".join(r.text for r in ts if abs(r.base - ts[0].base) <= 0.3 * ts[0].size) or None


def coverage(lay):
    """Share of the music font's characters that name a symbol."""
    n = lay.stats.get("music_chars", 0)
    return 1.0 - lay.stats.get("unknown_chars", 0) / n if n else 0.0


VECTOR_MIN_COVERAGE = 0.98
HYBRID_MIN_COVERAGE = 0.5


def decide(lay, mode="auto"):
    """"vector", "hybrid" or "raster" for a page (see the module doc).
    mode: "auto", or "vector" to use the vectors whenever there are staves."""
    vp = lay.vp
    if vp.rotation % 360:
        return "raster", "rotated page"
    if not lay.staves:
        return "raster", "no staff lines drawn as vectors"
    if vp.image_frac > 0.5:
        return "raster", "a scanned page (an image covers it)"
    heads = lay.stats.get("heads", 0)
    if heads == 0:
        return "raster", "no noteheads as font glyphs"
    cov = coverage(lay)
    if mode == "vector":
        return ("vector" if cov >= VECTOR_MIN_COVERAGE else "hybrid"), f"glyph coverage {cov:.3f}"
    if cov >= VECTOR_MIN_COVERAGE:
        return "vector", f"glyph coverage {cov:.3f}"
    if cov >= HYBRID_MIN_COVERAGE:
        return "hybrid", f"glyph coverage {cov:.3f}"
    return "raster", f"glyph coverage {cov:.3f}"


# ============================================================================= crops
class SystemCrop:
    """One system of a page drawn at CANON_S px per staff space: the image,
    its box on the page, and the page's vector content mapped into it."""

    def __init__(self, page, index, staff_ids, box):
        self.page = page
        self.needs_model = page.mode == "hybrid"
        self.index = index
        self.staff_ids = staff_ids
        self.box = box                      # (y0, y1, x0, x1) px on the rendered page
        y0, y1, x0, x1 = box
        self.image = page.image[y0:y1, x0:x1]

    def to_px(self, x, y):
        """Page pt -> crop px, continuous (pixel i spans [i, i + 1), as the
        network's boxes)."""
        k = self.page.k
        return x * k - self.box[2], y * k - self.box[0]

    def px_box(self, o, grow=0.0):
        ax, ay = self.to_px(o.x0, o.y0)
        bx, by = self.to_px(o.x1, o.y1)
        return ax - grow, ay - grow, bx + grow, by + grow

    def inside(self, o, margin=0.0):
        y0, y1, x0, x1 = self.box
        cx, cy = self.to_px(o.cx, o.cy)
        return -margin <= cx < (x1 - x0) + margin and -margin <= cy < (y1 - y0) + margin

    def system(self):
        """staff.System from the vector staff lines."""
        H, W = self.image.shape[:2]
        k = self.page.k
        out = []
        for i, sid in enumerate(self.staff_ids):
            st = self.page.lay.staves[sid]
            rows = np.array([self.to_px(0, y)[1] - 0.5 for y in st.ys], np.float32)   # pixel rows
            ys = np.tile(rows[:, None], (1, W)).astype(np.float32)
            x0 = int(max(0, round(self.to_px(st.x0, 0)[0])))
            x1 = int(min(W - 1, round(self.to_px(st.x1, 0)[0])))
            s = _staff.Staff(ys, x0, x1, max(1.0, st.lw * k), i)
            s.support = [W] * 5
            out.append(s)
        il = float(np.median([s.interline for s in out])) if out else CANON_S
        return _staff.System(out, W, H, il)

    def glyphs(self):
        """Detections glyphs (crop px) of the objects in this crop."""
        out = []
        k = self.page.k
        for o in self.page.lay.objects:
            if not o.cls or o.cls not in _dets.NAMES or not self.inside(o):
                continue
            x0, y0 = self.to_px(o.x0, o.y0)
            x1, y1 = self.to_px(o.x1, o.y1)
            g = _dets.Glyph(o.cls, (x0 + x1) / 2, (y0 + y1) / 2, max(1.0, x1 - x0), max(1.0, y1 - y0), 1.0,
                            None, {"vector": True, **({"text": o.text} if o.text else {})})
            out.append(g)
        return out

    def masks(self):
        """The line masks drawn from the strokes and curves, and glyph masks
        (notehead_any, other_symbol, text) from the glyphs' ink."""
        H, W = self.image.shape[:2]
        k = self.page.k
        y0, _, x0, _ = self.box
        sh = 3
        f = float(1 << sh)
        masks = {n: np.zeros((H, W), np.uint8) for n in _dets.MASK_NAMES}

        def P(pts):
            q = np.asarray(pts, np.float64) * k - np.array([x0 + 0.5, y0 + 0.5])
            return np.round(q * f).astype(np.int32)

        for kind, items in self.page.lay.lines.items():
            name = MASK_OF.get(kind)
            if name is None:
                continue
            m = masks[name]
            for it in items:
                if isinstance(it, Seg):
                    t = max(it.t * k, 1.0)
                    poly = it.poly() if it.t * k >= 1.0 else Seg(it.xa, it.ya, it.xb, it.yb, 1.0 / k).poly()
                    cv2.fillPoly(m, [P(poly)], 1, cv2.LINE_8, sh)
                else:
                    pts = P(it.pts)
                    if it.filled:
                        cv2.fillPoly(m, [pts], 1, cv2.LINE_8, sh)
                    if it.stroked:
                        cv2.polylines(m, [pts], bool(it.closed), 1, max(1, int(round(it.width * k))), cv2.LINE_8, sh)
        ink = self.image < 160
        for o in self.page.lay.objects:
            if not o.cls or not self.inside(o, 20):
                continue
            name = "notehead_any" if o.cls.startswith("notehead_") else \
                "text" if o.cls in _TEXTUAL else "other_symbol"
            ax, ay = self.to_px(o.x0, o.y0)
            bx, by = self.to_px(o.x1, o.y1)
            ax, ay = int(max(0, math.floor(ax) - 1)), int(max(0, math.floor(ay) - 1))
            bx, by = int(min(W, math.ceil(bx) + 1)), int(min(H, math.ceil(by) + 1))
            if bx > ax and by > ay:
                masks[name][ay:by, ax:bx] |= ink[ay:by, ax:bx]
                if o.cls.startswith("notehead_small"):
                    masks["grace"][ay:by, ax:bx] |= ink[ay:by, ax:bx]
        return {n: m.astype(np.float32) for n, m in masks.items()}

    def detections(self):
        d = _dets.Detections(self.image, self.glyphs(), self.masks(), "vector")
        d.interline = self.page.k * self.page.lay.S
        return d

    # ------------------------------------------------------------------ reading
    def unknown_boxes(self, grow=None):
        """Crop px boxes of the music-font characters no map names."""
        S = self.page.k * self.page.lay.S
        g = 0.3 * S if grow is None else grow
        return [self.px_box(c, g) for c in self.page.lay.unknown if self.inside(c, 2 * S)]

    def merge_net(self, dets, model, system):
        """Hybrid: the network's glyphs where the PDF has characters nobody
        mapped (their boxes), and its glyph masks there; the vectors
        everywhere else."""
        from . import backends
        boxes = self.unknown_boxes()
        if not boxes:
            return dets
        out = backends.infer(model, self.image, interline=system.interline)   # ONNX Runtime or PyTorch
        nd = _dets.from_net(out, self.image)

        def inside(x, y):
            return any(a <= x <= c and b <= y <= d for a, b, c, d in boxes)

        dets.glyphs.extend(g for g in nd.glyphs if inside(g.cx, g.cy))
        H, W = self.image.shape[:2]
        sel = np.zeros((H, W), bool)
        for a, b, c, d in boxes:
            sel[max(0, int(b)):min(H, int(d) + 1), max(0, int(a)):min(W, int(c) + 1)] = True
        for name in ("notehead_any", "other_symbol", "text", "grace"):
            m = nd.masks.get(name)
            if m is not None and name in dets.masks and m.shape == sel.shape:
                dets.masks[name] = np.where(sel, np.maximum(dets.masks[name], m), dets.masks[name])
        dets.source = "vector+net"
        return dets

    def read(self, state=None, model=None, log=None):
        """Assemble + solve this system from the vectors -> (SystemResult,
        new state, timing). model: the network, for a hybrid page."""
        import time
        from . import assemble as _assemble
        from . import vectext
        tm = {}
        t = time.perf_counter()
        system = self.system()
        dets = self.detections()
        tm["staff"] = 0.0
        tm["vector"] = time.perf_counter() - t
        t = time.perf_counter()
        if self.page.mode == "hybrid" and model is not None:
            dets = self.merge_net(dets, model, system)
        tm["net"] = time.perf_counter() - t
        t = time.perf_counter()
        res, st, a = _assemble.assemble(dets, state=state, system=system,
                                        opts={"text_items": vectext.text_items(self)})
        tm["assemble"] = time.perf_counter() - t
        res.log.append(f"read from the PDF's vectors ({self.page.mode}: {self.page.reason})")
        return res, st, tm


_TEXTUAL = {"measure_number", "fingering", "chord_symbol", "lyric", "tempo_text", "text_other", "ending_number"}


class PageVector:
    """A page read from its vectors: rendered at CANON_S px per staff space,
    one SystemCrop per system."""

    def __init__(self, lay, render, mode="vector", reason="", max_px=7000):
        self.lay = lay
        self.mode, self.reason = mode, reason
        S = lay.S
        k = CANON_S / S
        longest = max(lay.vp.width, lay.vp.height) * k
        if longest > max_px:
            k *= max_px / longest
        self.k = k                                     # px per pt
        from . import pages as _pages
        img = render(72.0 * k)
        self.image = _pages.whiten(img)
        H, W = self.image.shape[:2]
        sys_dicts = []
        for ids in lay.systems:
            sd = []
            for sid in ids:
                st = lay.staves[sid]
                ys = [y * k for y in st.ys]
                sd.append({"top": ys[0], "bot": ys[4], "S": st.S * k, "x0": int(round(st.x0 * k)),
                           "x1": int(round(st.x1 * k)), "ys": ys, "lw": max(1, int(round(st.lw * k)))})
            sys_dicts.append(sd)
        boxes = _pages.system_boxes(sys_dicts, (H, W))
        self.systems = []
        self.sys_dicts = []
        # system_boxes drops tiny systems: match boxes back by position
        for j, ids in enumerate(lay.systems):
            sd = sys_dicts[j]
            for b in boxes:
                if b[0] <= sd[0]["top"] <= b[1] and b[0] <= sd[-1]["bot"] <= b[1]:
                    self.systems.append(SystemCrop(self, len(self.systems), ids, b))
                    self.sys_dicts.append(sd)
                    break

    def as_page(self):
        """This page as pages.Page (its image, systems, crop boxes)."""
        from . import pages as _pages
        boxes = [c.box for c in self.systems]
        staves = [d for sd in self.sys_dicts for d in sd]
        page = _pages.Page(self.image, self.sys_dicts, boxes, staves, self.lay.S, 0.0, self.k)
        page.links = []
        return page

def regroup(systems, n_staves):
    """Systems of exactly n_staves staves each (the --staves hint), in order."""
    flat = [i for sy in systems for i in sy]
    return [flat[i:i + n_staves] for i in range(0, len(flat), n_staves)]


def read_page(src, n_staves=None, mode="auto", log=None):
    """A PDF PageSource (pages.iter_pages) read from its vectors: a
    PageVector (its .systems are SystemCrops) or None when the page must go
    the raster way (see decide). mode: auto | vector (vectors whenever the
    page has vector staves)."""
    from . import vecextract
    pdf_page = getattr(src, "pdf_page", None)
    if pdf_page is None or not vecextract.available():
        return None
    try:
        vp = vecextract.extract(pdf_page)
        lay = analyse(vp)
    except Exception as e:  # noqa: BLE001 - a PDF we can't take apart: the raster way
        if log:
            log(f"{src.label}: vectors not readable ({type(e).__name__}: {e}); read from pixels")
        return None
    how, why = decide(lay, mode)
    if how == "raster":
        if log:
            log(f"{src.label}: read from pixels ({why})")
        return None
    if n_staves and any(len(sy) != n_staves for sy in lay.systems) and len(lay.staves) % n_staves == 0:
        lay.systems = regroup(lay.systems, n_staves)
    pv = PageVector(lay, src.render, how, why)
    if log:
        log(f"{src.label}: read from the PDF's vectors ({how}, {why})")
    return pv
