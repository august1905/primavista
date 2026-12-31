"""What the network finds besides notes, rests and the bar structure, put on
the solved system so musicxml.py writes it: articulations, fermatas,
ornaments, arpeggios, tremolos, breath marks and caesuras, slurs, hairpins,
pedal marks, octave-shift lines, segno and coda, and repeat dots whose
barline was missed.

    attach(assembler, res)       # after Assembler.run(); fills
                                 # Event.marks / Event.slurs, Measure.directions,
                                 # Measure.right_fermata, Measure.rep_*

Each mark goes to the event it is printed on: the chord whose column it
stands in, nearest above or below its heads or stem end (articulations,
fermatas, ornaments), the chords right of it (arpeggio), the stem it
crosses (tremolo), the event before it (breath mark), the notes its ends
reach (slur). Directions (hairpins, pedal, octave shifts, segno, coda) are
anchored to the event where they start or stop and written in that event's
voice. Nothing here changes a pitch, a duration or a bar.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .model import Direction, Mark

ARTIC = {"dot_staccato": "staccato", "accent": "accent", "tenuto": "tenuto", "marcato": "strong-accent",
         "artic_other": "other-articulation"}
ORNAMENT = {"trill": "trill-mark", "ornament_other": "other-ornament"}
MIN_SCORE = 0.4
MAX_SLUR_NUMBER = 16


def attach(a, res):
    """Put every mark the network found on the solved system `res` of the
    assembler `a` (see the module doc). Returns the number of marks placed."""
    if not res.measures or not a.sys.staves:
        return 0
    k = _Marks(a, res)
    return k.run()


class _Marks:
    def __init__(self, a, res):
        self.a, self.res = a, res
        self.il = a.il
        self.staves = a.sys.staves
        self.meas_of = {}
        self.events = []          # chords and rests (no graces), in x order
        self.graces = []
        for m in res.measures:
            for e in m.events:
                self.meas_of[id(e)] = m
                self.events.append(e)
                for g in e.graces:
                    self.meas_of[id(g)] = m
                    self.graces.append(g)
        self.events.sort(key=lambda e: e.x)
        self.chords = [e for e in self.events if e.kind == "chord"]
        self.n_placed = 0

    def glyphs(self, *prefixes):
        return sorted(self.a.glyphs(*prefixes, min_score=MIN_SCORE), key=lambda g: g.cx)

    def run(self):
        self._articulations()
        self._fermatas()
        self._ornaments()
        self._arpeggios()
        self._tremolos()
        self._breaths()
        self._slurs()
        self._hairpins()
        self._pedals()
        self._navigation()
        self._octave_shifts()
        self._orphan_repeats()
        return self.n_placed

    # ------------------------------------------------------------------ geometry
    def _extent(self, e):
        """(top, bottom) rows of an event: its heads (half a space beyond) and
        its stem."""
        il = self.il
        if e.kind == "chord" and e.notes:
            ys = [n.y for n in e.notes]
            top, bot = min(ys) - 0.5 * il, max(ys) + 0.5 * il
            if e.stem_y is not None:
                top, bot = min(top, e.stem_y[0]), max(bot, e.stem_y[1])
            return top, bot
        h = getattr(e, "h", il)
        return e.y - h / 2, e.y + h / 2

    def _dx(self, e, x):
        """Horizontal distance from x to the event's column (its heads, or its
        stem)."""
        d = abs(x - e.x)
        if e.stem_x is not None:
            d = min(d, abs(x - e.stem_x))
        return d

    def _vgap(self, e, g):
        top, bot = self._extent(e)
        if g.cy < top:
            return max(0.0, top - g.y1)
        if g.cy > bot:
            return max(0.0, g.y0 - bot)
        return 0.0

    def _staff_index_above(self, y, x):
        """1-based staff a mark at row y below it belongs to (the lowest staff
        whose bottom line is above y), else the first staff."""
        best = None
        for s in self.staves:
            if s.bottom_at(x) <= y + 0.5 * self.il:
                best = s.index
        return (best if best is not None else 0) + 1

    def _staff_index_below(self, y, x):
        """1-based staff a mark at row y above it belongs to (the highest staff
        whose top line is below y), else the last staff."""
        for s in self.staves:
            if s.top_at(x) >= y - 0.5 * self.il:
                return s.index + 1
        return len(self.staves)

    def _placement(self, e, g):
        ys = [n.y for n in e.notes] if e.kind == "chord" and e.notes else [e.y]
        return "above" if g.cy < float(np.mean(ys)) else "below"

    def _nearest_event(self, g, events, max_dx, max_gap, w_gap=0.5):
        il = self.il
        best = None
        for e in events:
            dx = self._dx(e, g.cx)
            if dx > max_dx * il:
                continue
            gap = self._vgap(e, g)
            if gap > max_gap * il:
                continue
            c = dx / il + w_gap * gap / il
            if best is None or c < best[0]:
                best = (c, e)
        return best[1] if best else None

    # ------------------------------------------------------------------ on the notes
    def _add_mark(self, e, mark):
        for o in e.marks:
            if o.kind == mark.kind and o.name == mark.name:
                return False
        e.marks.append(mark)
        self.n_placed += 1
        return True

    def _articulations(self):
        for g in self.glyphs(*ARTIC):
            e = self._nearest_event(g, self.chords, 1.0, 3.5)
            if e is None:
                continue
            self._add_mark(e, Mark("articulation", ARTIC[g.cls], self._placement(e, g), score=g.score))

    def _fermatas(self):
        il = self.il
        for g in self.glyphs("fermata"):
            # each voice holding on gets its own fermata (two stacked over a
            # staff: one per voice), so the nearest event still without one
            free = [e for e in self.events if not any(k.kind == "fermata" for k in e.marks)]
            e = self._nearest_event(g, free, 1.5, 4.0, w_gap=0.3)
            bar = None
            for m in self.res.measures:
                if abs(m.x1 - g.cx) <= 0.8 * il:
                    bar = m
            if bar is not None and (e is None or self._dx(e, g.cx) > abs(bar.x1 - g.cx) + 0.5 * il):
                s0 = self.staves[0]
                bar.right_fermata = "upright" if g.cy < s0.top_at(g.cx) + 2 * il else "inverted"
                self.n_placed += 1
                continue
            if e is None:
                continue
            up = self._placement(e, g) == "above"
            self._add_mark(e, Mark("fermata", "upright" if up else "inverted", "above" if up else "below",
                                   score=g.score))

    def _ornaments(self):
        for g in self.glyphs(*ORNAMENT):
            e = self._nearest_event(g, self.chords, 1.5, 4.5)
            if e is None:
                continue
            self._add_mark(e, Mark("ornament", ORNAMENT[g.cls], self._placement(e, g), score=g.score))

    def _arpeggios(self):
        il = self.il
        for g in self.glyphs("arpeggio"):
            if g.w > 1.5 * g.h:
                # the box the network learnt lies on its side (the training
                # renderer did not turn the glyph's box with it): it starts at
                # the wavy line, level with its lower end, and runs right as
                # far as the line is long
                y0, y1 = g.y1 - g.w, g.y1 + 0.3 * il
                xr = g.x0 + min(g.h, 0.8 * il)
            else:
                y0, y1 = g.y0, g.y1
                xr = g.x1
            cands = []
            for e in self.chords:
                if e.grace:
                    continue
                d = e.x_left - xr
                if not (-0.5 * il <= d <= 3.5 * il):
                    continue
                ys = [n.y for n in e.notes]
                if max(ys) < y0 - 0.75 * il or min(ys) > y1 + 0.75 * il:
                    continue
                cands.append((d, e))
            if not cands:
                continue
            d0 = min(d for d, _ in cands)
            got = [e for d, e in cands if d <= d0 + 0.8 * il]
            num = 1 if len(got) > 1 else None
            for e in got:
                self._add_mark(e, Mark("arpeggiate", number=num, score=g.score))

    def _tremolos(self):
        il = self.il
        for g in self.glyphs("tremolo"):
            best = None
            for e in self.chords:
                if e.stem_x is not None and e.stem_y is not None:
                    dx = abs(g.cx - e.stem_x)
                    if dx <= 0.8 * il and e.stem_y[0] - 0.5 * il <= g.cy <= e.stem_y[1] + 0.5 * il:
                        if best is None or dx < best[0]:
                            best = (dx, e)
                elif e.stem_x is None:
                    dx = abs(g.cx - e.x)
                    if dx <= 1.0 * il and self._vgap(e, g) <= 3.0 * il:
                        if best is None or dx < best[0]:
                            best = (dx, e)
            n = self._strokes(g, best[1] if best else None)
            if best is not None:
                self._add_mark(best[1], Mark("tremolo", "single", value=n, score=g.score))
                continue
            # between two notes: a fingered (two-note) tremolo
            s = self.a.staff_of(g.cx, g.cy)
            left = [e for e in self.chords if e.x < g.cx and (s is None or e.staff == s + 1)]
            right = [e for e in self.chords if e.x > g.cx and (s is None or e.staff == s + 1)]
            if left and right:
                A, B = max(left, key=lambda e: e.x), min(right, key=lambda e: e.x)
                if B.x - A.x <= 8 * il and self.meas_of.get(id(A)) is self.meas_of.get(id(B)):
                    self._add_mark(A, Mark("tremolo", "start", value=n, score=g.score))
                    self._add_mark(B, Mark("tremolo", "stop", value=n, score=g.score))

    def _strokes(self, g, e):
        """Tremolo strokes: the dark runs down one column of the mark, beside
        the stem (1-4; 3 when they cannot be told apart)."""
        il = self.il
        img = self.a.img
        H, W = img.shape[:2]
        x = g.cx
        if e is not None and e.stem_x is not None and abs(x - e.stem_x) < 0.3 * il:
            x = e.stem_x + 0.35 * il
        xi = int(round(min(max(x, 0), W - 1)))
        y0, y1 = int(max(0, g.y0 - 0.1 * il)), int(min(H, g.y1 + 0.1 * il))
        col = img[y0:y1, max(0, xi - 1):xi + 2]
        if col.size == 0:
            return 3
        dark = (col < 128).mean(1) > 0.5
        # a staff line through the strokes: dark only where a stroke crosses it
        for st in self.staves:
            for i in range(5):
                r = int(round(st.line_y(i, xi))) - y0
                t = max(1, int(round(st.thickness / 2 + 0.5)))
                if -t <= r < len(dark) + t:
                    a_, b_ = max(0, r - t), min(len(dark), r + t + 1)
                    up = dark[a_ - 1] if a_ - 1 >= 0 else False
                    dn = dark[b_] if b_ < len(dark) else False
                    dark[a_:b_] = bool(up and dn)
        runs = np.diff(np.concatenate(([0], dark.astype(np.int8), [0])))
        n = int((runs == 1).sum())
        return n if 1 <= n <= 4 else 3

    def _breaths(self):
        il = self.il
        for g in self.glyphs("breath_caesura"):
            # printed above the staff it belongs to, or through its top lines
            s = self._staff_index_below(g.cy - 2.0 * il, g.cx)
            before = [e for e in self.events if e.x < g.cx - 0.3 * il]
            if not before:
                continue
            same = [e for e in before if e.staff == s]
            e = max(same or before, key=lambda e: e.x)
            top = self.staves[s - 1].top_at(g.cx)
            name = "caesura" if g.y1 > top + 0.5 * il else "breath-mark"
            self._add_mark(e, Mark("articulation", name, "above", score=g.score))

    # ------------------------------------------------------------------ slurs
    def _slur_arcs(self):
        """(lx, ly, rx, ry, above) of every arc of the slur mask."""
        a, il = self.a, self.il
        m = a.bin("slur")
        if m is None or not m.any():
            return []
        k = max(3, int(round(0.45 * il)))
        closed = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, k), np.uint8)) > 0
        n, lab, stats, _ = cv2.connectedComponentsWithStats(closed.astype(np.uint8), connectivity=8)
        out = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if w < 1.5 * il or area < 0.5 * il:
                continue
            sub = (lab[y:y + h, x:x + w] == i) & m[y:y + h, x:x + w]
            cols = np.nonzero(sub.any(0))[0]
            if cols.size < 3:
                continue
            c0, c1 = int(cols.min()), int(cols.max())
            e0 = min(c1, c0 + 2)
            e1 = max(c0, c1 - 2)
            ly = y + float(np.nonzero(sub[:, c0:e0 + 1].any(1))[0].mean())
            ry = y + float(np.nonzero(sub[:, e1:c1 + 1].any(1))[0].mean())
            cm = (c0 + c1) // 2
            mid_rows = np.nonzero(sub[:, max(c0, cm - 1):cm + 2].any(1))[0]
            if mid_rows.size == 0:
                continue
            my = y + float(mid_rows.mean())
            above = my < (ly + ry) / 2
            out.append((x + c0, ly, x + c1 + 1, ry, above))
        return out

    def _slur_end(self, x, y, side, above):
        """The event a slur end at (x, y) reaches: the one with a head or
        stem tip nearest (horizontal distance counts more: an end sits in its
        note's column, above or below it), None if none within 3 spaces."""
        il = self.il
        best = None
        for e in self.chords + self.graces:
            if e.kind != "chord" or not e.notes:
                continue
            pts = [(n.x, n.y) for n in e.notes]
            if e.stem_x is not None and e.stem_y is not None:
                pts.append((e.stem_x, e.stem_y[0] if e.stem == "up" else e.stem_y[1]))
            c = min(math.hypot(1.5 * (x - px), y - py) for px, py in pts)
            if c <= 3.0 * il and (best is None or c < best[0]):
                best = (c, e)
        return best[1] if best else None

    def _tied(self, A, B):
        """Do the notes of A tie into B (the arc was read as a tie)?"""
        ids = {id(n) for n in B.notes}
        for n in A.notes:
            to = getattr(n.gid, "tie_to", None)
            if to is not None and not isinstance(to, str) and id(getattr(to, "note", None)) in ids:
                return True
        return False

    def _slurs(self):
        a, il = self.a, self.il
        sys_r = a._sys_right()
        first_x = min(a.first_x.values()) if getattr(a, "first_x", None) else self.staves[0].x0
        open_in = [tuple(v) for v in (a.state.get("slurs") or [])]     # (staff, number)
        spans = []       # (x0, x1, start ev or None, stop ev or None, placement, number or None, staff)
        for lx, ly, rx, ry, above in self._slur_arcs():
            A = self._slur_end(lx, ly, "left", above)
            B = self._slur_end(rx, ry, "right", above)
            place = "above" if above else "below"
            if A is not None and B is not None:
                if A is B or B.x <= A.x or self._tied(A, B):
                    continue
                spans.append([A.x, B.x, A, B, place, None, A.staff])
            elif B is not None and A is None and lx <= first_x + 1.0 * il:
                # continues from the previous system
                num = next((n for s, n in open_in if s == B.staff), None)
                if num is None:
                    num = next((n for s, n in open_in), None)
                if num is not None:
                    open_in = [(s, n) for s, n in open_in if n != num]
                    spans.append([-1.0, B.x, None, B, place, num, B.staff])
            elif A is not None and B is None and rx >= sys_r - 1.5 * il:
                spans.append([A.x, 1e9, A, None, place, None, A.staff])
        # numbers: the lowest one free over the slur's span
        spans.sort(key=lambda s: (s[0], s[1]))
        busy = [(-1.0, sp[1], sp[5]) for sp in spans if sp[5] is not None]
        for sp in spans:
            if sp[5] is not None:
                continue
            taken = {n for x0, x1, n in busy if not (x1 < sp[0] or x0 > sp[1])}
            num = next((n for n in range(1, MAX_SLUR_NUMBER + 1) if n not in taken), None)
            if num is None:
                continue
            sp[5] = num
            busy.append((sp[0], sp[1], num))
        out = []
        for x0, x1, A, B, place, num, staff in spans:
            if num is None:
                continue
            if A is not None:
                A.slurs.append(("start", num, place))
            if B is not None:
                B.slurs.append(("stop", num, place))
            if B is None:
                out.append([staff, num])
            self.n_placed += 1
        if isinstance(getattr(a, "state_out", None), dict):
            a.state_out["slurs"] = out

    # ------------------------------------------------------------------ directions
    def _direction(self, d):
        m = self.meas_of.get(id(d.anchor)) if d.anchor is not None else None
        if m is None:
            m = self._measure_at(d.x)
        if m is None:
            return
        m.directions.append(d)
        self.n_placed += 1

    def _measure_at(self, x):
        ms = self.res.measures
        for m in ms:
            if m.x0 <= x < m.x1:
                return m
        if x < ms[0].x0:
            return ms[0]
        return ms[-1]

    def _first_after(self, x, staff=None):
        evs = [e for e in self.events if e.x >= x and (staff is None or e.staff == staff)]
        return min(evs, key=lambda e: e.x) if evs else None

    def _last_before(self, x, staff=None):
        evs = [e for e in self.events if e.x <= x and (staff is None or e.staff == staff)]
        return max(evs, key=lambda e: e.x) if evs else None

    def _wedge_kind(self, g):
        """crescendo (opens to the right) or diminuendo: the ink's height at
        either end of the box."""
        a = self.a
        img = a.img
        H, W = img.shape[:2]
        x0, x1 = int(max(0, g.x0)), int(min(W, g.x1))
        y0, y1 = int(max(0, g.y0 - 0.2 * self.il)), int(min(H, g.y1 + 0.2 * self.il))
        if x1 - x0 < 4 or y1 - y0 < 2:
            return None
        ink = img[y0:y1, x0:x1] < 128
        om = a.d.mask("other_symbol")
        if om is not None and om.shape == img.shape[:2]:
            sym = om[y0:y1, x0:x1] >= 0.5
            if sym.sum() >= 0.3 * ink.sum():
                ink = ink & cv2.dilate(sym.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        w = x1 - x0
        q = max(1, w // 5)

        def spread(cols):
            rows = np.nonzero(cols.any(1))[0]
            return float(rows.max() - rows.min()) if rows.size else 0.0
        left, right = spread(ink[:, :q]), spread(ink[:, w - q:])
        if abs(left - right) < 0.2 * self.il:
            return None
        return "crescendo" if right > left else "diminuendo"

    def _hairpins(self):
        il = self.il
        spans = []
        for g in self.glyphs("hairpin"):
            if g.w < 1.5 * il or g.h < 0.3 * il:
                continue
            kind = self._wedge_kind(g)
            if kind is None:
                continue
            s0 = self.staves[0]
            if g.cy < s0.top_at(g.cx):
                staff, place = 1, "above"
            else:
                staff, place = self._staff_index_above(g.cy, g.cx), "below"
            A = self._first_after(g.x0 - 1.0 * il, staff) or self._first_after(g.x0 - 1.0 * il)
            B = self._last_before(g.x1 + 0.5 * il, staff) or self._last_before(g.x1 + 0.5 * il)
            if A is None or B is None or B.x < A.x:
                continue
            spans.append((g.x0, g.x1, kind, staff, place, A, B))
        busy = []
        for x0, x1, kind, staff, place, A, B in sorted(spans, key=lambda s: s[0]):
            taken = {n for a0, a1, n in busy if not (a1 < x0 or a0 > x1)}
            num = next(n for n in range(1, 17) if n not in taken)
            busy.append((x0, x1, num))
            self._direction(Direction("wedge", {"type": kind, "number": num}, staff, A, "before", place, x=x0))
            self._direction(Direction("wedge", {"type": "stop", "number": num}, staff, B, "after", place, x=x1))

    def _pedals(self):
        il = self.il
        for g in self.glyphs("pedal_mark"):
            if g.h < 0.6 * il:
                continue          # a piece of a pedal line
            start = g.w >= 1.25 * g.h and g.w >= 2.3 * il
            staff = self._staff_index_above(g.cy, g.cx)
            if start:
                A = self._first_after(g.x0 - 1.0 * il, staff) or self._first_after(g.x0 - 1.0 * il)
                if A is None:
                    continue
                self._direction(Direction("pedal", {"type": "start", "line": "no", "sign": "yes"}, staff, A,
                                          "before", "below", x=g.cx))
            else:
                # the release is written among its own staff's notes when it
                # has any around it: a reader rebuilds a pedal from its marks
                # in the file's order, and another staff's notes come before
                # this staff's in each bar, so a release anchored to them
                # would come before the "Ped." it ends
                A = self._first_after(g.cx - 0.5 * il, staff)
                if A is None and self._last_before(g.cx, staff) is None:
                    A = self._first_after(g.cx - 0.5 * il)
                if A is not None and self.meas_of.get(id(A)) is self._measure_at(g.cx):
                    self._direction(Direction("pedal", {"type": "stop", "line": "no", "sign": "yes"}, staff, A,
                                              "before", "below", x=g.cx))
                else:
                    B = self._last_before(g.cx, staff) or self._last_before(g.cx)
                    if B is None:
                        continue
                    self._direction(Direction("pedal", {"type": "stop", "line": "no", "sign": "yes"}, staff, B,
                                              "after", "below", x=g.cx))

    def _navigation(self):
        il = self.il
        for g in self.glyphs("segno", "coda"):
            m = self._measure_at(g.cx)
            evs = [e for e in m.events if e.x >= g.cx - 1.5 * il] if m is not None else []
            A = min(evs, key=lambda e: (e.staff != 1, e.x)) if evs else None
            self._direction(Direction(g.cls, {}, 1, A, "before", "above", x=g.cx))

    def _octave_shifts(self):
        """<octave-shift> where the notes of a staff start and stop being
        moved by an ottava line (the notes are written at their sounding
        pitch: MusicXML's pitch is the sounding one, the shift only tells the
        engraver to print them an octave away)."""
        n = len(self.staves)
        for s in range(1, n + 1):
            seq = []
            for m in self.res.measures:
                evs = sorted((e for e in m.events if e.kind == "chord"), key=lambda e: (e.onset or 0, e.x))
                for e in evs:
                    notes = [q for q in e.notes if q.staff == s]
                    notes += [q for gr in e.graces for q in gr.notes if q.staff == s]
                    if not notes:
                        continue
                    sh = max((q.ottava for q in notes), key=abs)
                    seq.append((e, sh))
            cur, last = 0, None
            for e, sh in seq:
                if sh != cur:
                    if cur:
                        self._shift(last, s, cur, stop=True)
                    if sh:
                        self._shift(e, s, sh, stop=False)
                    cur = sh
                last = e
            if cur and last is not None:
                self._shift(last, s, cur, stop=True)

    def _shift(self, e, staff, shift, stop):
        size = 8 if abs(shift) == 1 else 15 if abs(shift) == 2 else 22
        typ = "stop" if stop else ("down" if shift > 0 else "up")
        self._direction(Direction("octave-shift", {"type": typ, "size": size, "number": staff}, staff, e,
                                  "after" if stop else "before", "above" if shift > 0 else "below", x=e.x))

    # ------------------------------------------------------------------ repeats
    def _orphan_repeats(self):
        """Repeat dots with no barline found beside them (the barline mask
        missed it): a repeat at the bar boundary next to them."""
        a, il = self.a, self.il
        used = []
        for b in a.bars:
            used.append((b["x0"] - 1.6 * il, b["x1"] + 1.6 * il))
        dots = [g for g in a.glyphs("repeat_dots", min_score=0.5)
                if not any(x0 <= g.cx <= x1 for x0, x1 in used)]
        ms = self.res.measures
        for g in dots:
            for i, m in enumerate(ms):
                first = min((e.x for e in m.events), default=m.x1)
                last = max((e.x for e in m.events), default=m.x0)
                if abs(g.cx - m.x0) <= 3.0 * il and g.cx < first and not m.rep_start:
                    m.rep_start = True
                    self.n_placed += 1
                    a.log.append(f"repeat dots at x={g.cx:.0f} with no barline: a start repeat")
                    break
                if abs(g.cx - m.x1) <= 3.0 * il and g.cx > last and not m.rep_end:
                    m.rep_end = True
                    self.n_placed += 1
                    a.log.append(f"repeat dots at x={g.cx:.0f} with no barline: an end repeat")
                    break
