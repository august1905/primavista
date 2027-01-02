"""Staff geometry of a chunk image (one system), measured exactly.

A chunk is one system of the canonical layout (staves.py:
interline CANON_S = 20 px, the first staff's top line MARGIN_TOP = 8.5
interlines below the image top). The layout is only a prior: every line is
measured, along x, so a slightly curved or tilted staff (video straightening)
keeps its exact rows.

    find_staves(gray, line_mask=None) -> System

System.staves[k].line_y(i, x) is the row of line i (0 = top) of staff k at
column x (sub-pixel); step(x, y) the staff step of a point (0 = bottom line,
+1 per half space upwards, negative below the staff).
"""
from __future__ import annotations

import numpy as np
import cv2

CANON_S = 20.0


class Staff:
    """Five lines measured along x. ys: (5, W) float rows of the lines per
    column (interpolated where a line is hidden); x0..x1: columns where the
    lines are drawn; thickness: median line thickness (px)."""

    def __init__(self, ys, x0, x1, thickness, index=0):
        self.ys = ys
        self.x0, self.x1 = int(x0), int(x1)
        self.support = None
        self.cut = None              # index of a line cut away by the band edge
        self.thickness = float(thickness)
        self.index = index
        d = np.diff(ys, axis=0)                      # (4, W)
        self._il = d.mean(0)                         # interline per column
        self.interline = float(np.median(self._il[self.x0:self.x1 + 1])) if self.x1 > self.x0 \
            else float(np.median(self._il))

    # ------------------------------------------------------------------ geometry
    def _col(self, x):
        return int(min(max(round(float(x)), 0), self.ys.shape[1] - 1))

    def line_y(self, i, x):
        """Row of line i (0 = top, 4 = bottom) at column x."""
        return float(self.ys[i, self._col(x)])

    def il_at(self, x):
        return float(self._il[self._col(x)])

    @property
    def top(self):
        return float(np.median(self.ys[0, self.x0:self.x1 + 1]))

    @property
    def bottom(self):
        return float(np.median(self.ys[4, self.x0:self.x1 + 1]))

    def top_at(self, x):
        return self.line_y(0, x)

    def bottom_at(self, x):
        return self.line_y(4, x)

    def mid_at(self, x):
        return self.line_y(2, x)

    def step_f(self, x, y):
        """Continuous staff step of row y at column x: 0 = bottom line, 8 = top
        line, half a space per step; beyond the staff the local interline is
        extended."""
        c = self._col(x)
        col = self.ys[:, c]
        if y >= col[4]:
            return float(-(y - col[4]) / (self._il[c] / 2))
        if y <= col[0]:
            return float(8 + (col[0] - y) / (self._il[c] / 2))
        # inside: piecewise linear between lines
        k = int(np.searchsorted(col, y) - 1)         # col ascending (top line first)
        k = min(max(k, 0), 3)
        f = (y - col[k]) / max(1e-6, col[k + 1] - col[k])
        return float(8 - 2 * (k + f))

    def step(self, x, y):
        return int(round(self.step_f(x, y)))

    def y_of_step(self, x, s):
        """Row of staff step s at column x."""
        c = self._col(x)
        col = self.ys[:, c]
        il = self._il[c]
        if s <= 0:
            return float(col[4] + (-s) * il / 2)
        if s >= 8:
            return float(col[0] - (s - 8) * il / 2)
        k = (8 - s) / 2.0
        k0 = int(np.floor(k))
        k0 = min(k0, 3)
        f = k - k0
        return float(col[k0] + f * (col[k0 + 1] - col[k0]))

    def to_dict(self):
        xs = np.linspace(self.x0, self.x1, 9).round().astype(int)
        return {"x0": self.x0, "x1": self.x1, "interline": round(self.interline, 3),
                "thickness": round(self.thickness, 2),
                "lines": [[(int(x), round(float(self.ys[i, x]), 2)) for x in xs] for i in range(5)]}


class System:
    def __init__(self, staves, width, height, interline):
        self.staves = staves
        self.width, self.height = width, height
        self.interline = interline

    def __len__(self):
        return len(self.staves)

    def staff_of_y(self, x, y):
        """Index of the staff whose band contains row y (split half-way between
        staves)."""
        if not self.staves:
            return None
        best, bd = 0, 1e9
        for k, st in enumerate(self.staves):
            t, b = st.top_at(x), st.bottom_at(x)
            d = 0 if t <= y <= b else min(abs(y - t), abs(y - b))
            if d < bd:
                best, bd = k, d
        return best

    @property
    def x0(self):
        return min(s.x0 for s in self.staves)

    @property
    def x1(self):
        return max(s.x1 for s in self.staves)

    def to_dict(self):
        return {"interline": round(self.interline, 3), "staves": [s.to_dict() for s in self.staves]}


# ---------------------------------------------------------------------- helpers
def _line_evidence(gray, line_mask, il):
    """Float map, 1 on staff-line pixels: the staff_line mask when there is
    one, else dark pixels in long horizontal runs."""
    if line_mask is not None:
        m = line_mask.astype(np.float32)
        if m.max() > 1.5:
            m = m / 255.0
        return np.clip(m, 0, 1)
    # faint, anti-aliased lines of a video frame are ~150-200 grey: a light
    # threshold, then only long horizontal runs that are thin (beams are not)
    ink = (gray < 200).astype(np.uint8)
    k = max(8, int(round(2.5 * il)))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    kt = max(3, int(round(0.4 * il)))
    thick = cv2.morphologyEx(lines, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kt)))
    return (lines & (1 - thick)).astype(np.float32)


def _peaks(p, thr):
    """Sub-pixel centres of runs of p above thr (centroid of each run)."""
    above = p > thr
    out = []
    y = 0
    n = len(p)
    while y < n:
        if above[y]:
            a = y
            while y < n and above[y]:
                y += 1
            w = p[a:y]
            out.append((float((np.arange(a, y) * w).sum() / max(1e-9, w.sum())), float(w.max()), y - a))
        else:
            y += 1
    return out


def _interline(ev, il0=CANON_S):
    """Median spacing of neighbouring line peaks across vertical strips."""
    H, W = ev.shape
    sw = 96
    gaps = []
    for x in range(0, max(1, W - sw + 1), sw):
        p = ev[:, x:x + sw].mean(1)
        pk = [c for c, v, _ in _peaks(p, 0.5)]
        for a, b in zip(pk, pk[1:]):
            if 0.55 * il0 <= b - a <= 1.6 * il0:
                gaps.append(b - a)
    if len(gaps) < 8:
        return il0
    return float(np.median(gaps))


def _comb(p, il):
    """comb[y] = sum of p at y, y+il, ..., y+4il (linear interpolation)."""
    n = len(p)
    ys = np.arange(n, dtype=np.float32)
    out = np.zeros(n, np.float32)
    for i in range(5):
        out += np.interp(ys + i * il, ys, p, right=0.0).astype(np.float32)
    return out


def find_staves(gray, line_mask=None, il_hint=CANON_S, min_frac=0.25):
    """Measure the staves of a system image. gray: uint8 (0 = ink); line_mask:
    optional staff_line probability/binary map (same size). Returns System."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    ev = _line_evidence(gray, line_mask, il_hint)
    il = _interline(ev, il_hint)
    # ---- staff tops from the comb response summed over strips (tolerates tilt)
    sw = 128
    strips = list(range(0, max(1, W - sw // 2), sw // 2))
    centers, profs = [], []
    for x in strips:
        p = ev[:, x:x + sw].mean(1)
        profs.append(p)
        centers.append(min(W - 1, x + sw / 2))
    profs = np.array(profs)                               # (S, H)
    # (each staff at its own size: a frame's staves differ by a few per cent,
    # enough to put the fifth line out of reach of a comb of the mean size)
    combs = np.array([np.max([_comb(p, il * f) for f in (0.94, 0.97, 1.0, 1.03, 1.06)], 0)
                      for p in profs])                     # (S, H)
    # allow +-2 px drift per strip
    combs_d = np.array([cv2.dilate(c.reshape(-1, 1), np.ones((5, 1), np.uint8)).ravel() for c in combs])
    good = combs_d > 5 * 0.45                              # strip shows 5 lines here
    n_good = np.convolve(good.sum(0).astype(np.float32), np.ones(3) / 3, "same")
    # strength: the comb sum (5 lines beat the 4 of a comb one space off)
    R = np.where(good, combs_d, 0).sum(0)
    tops = []
    order = np.argsort(-R, kind="stable")
    measured, failed = {}, []
    for y in order:
        if R[y] <= 0:
            break
        if n_good[y] < max(2, min_frac * len(strips)):
            continue
        if all(abs(y - t) > 5 * il for t in tops) and all(abs(y - f) > 0.25 * il for f in failed):
            # a candidate that measures as no staff (a comb one space off
            # the lines) does not hide the true one next to it
            st = _measure_staff(ev, gray, profs, centers, sw, int(y), il)
            if st is None:
                failed.append(int(y))
                continue
            tops.append(int(y))
            measured[int(y)] = st
    tops.sort()
    staves = []
    for t in tops:
        st = measured[t]
        if st is not None:
            # a weak outer line opposite a band edge: the comb took one line
            # of clutter (a beam edge, ledgers) for the line the cut removed
            n = max(st.support)
            for weak, shift in ((0, 1), (4, -1)):
                if st.cut is None and st.support[weak] < 0.6 * n and st.support[4 - weak] >= 0.9 * n:
                    alt = _measure_staff(ev, gray, profs, centers, sw, t + shift * il, il)
                    if alt is not None and alt.cut == 4 - weak:
                        st = alt
                        break
            staves.append(st)
    # drop a "staff" that is a fragment much shorter than the others
    if staves:
        longest = max(s.x1 - s.x0 for s in staves)
        staves = [s for s in staves if s.x1 - s.x0 >= 0.3 * longest]
    for k, s in enumerate(staves):
        s.index = k
    ils = [s.interline for s in staves]
    return System(staves, W, H, float(np.median(ils)) if ils else il)


def _strip_lines(p, cb, H, il, lo, hi):
    """One strip's five line rows for a staff whose top line lies in rows
    lo..hi: (comb row, rows with None for a line not measured) or None."""
    lo, hi = int(max(0, lo)), int(min(H - 1, hi))
    if hi <= lo:
        return None
    y0 = lo + int(np.argmax(cb[lo:hi + 1]))
    if cb[y0] < 5 * 0.35:
        return None
    # refine each line by the centroid of its peak near the comb guess
    ok = []
    for i in range(5):
        g = y0 + i * il
        a, b = int(max(0, np.floor(g - 0.3 * il))), int(min(H, np.ceil(g + 0.3 * il) + 1))
        w = p[a:b]
        if w.size == 0 or w.max() < 0.3:      # (a staff cut by the image's edge)
            ok.append(None)
            continue
        w = np.where(w >= 0.5 * w.max(), w, 0)
        ok.append(float((np.arange(a, b) * w).sum() / w.sum()))
    if sum(o is not None for o in ok) < 4:
        return None
    # a beam or a run of ledger notes lying along a line pulls its
    # centroid: lines off the strip's even spacing are not measured here
    vi = [i for i in range(5) if ok[i] is not None]
    dd = [(ok[j] - ok[i]) / (j - i) for i, j in zip(vi, vi[1:])]
    dm = float(np.median(dd))
    org = [ok[i] - i * dm for i in vi]
    om = float(np.median(org))
    for i, o in zip(vi, org):
        if abs(o - om) > 0.15 * il:
            ok[i] = None
    if sum(o is not None for o in ok) < 3:
        return None
    return y0, ok


DRIFT = 0.3     # spaces a strip's top line may lie off the staff's start row before the lines are followed
SMEAR = 0.15    # spaces a line may climb or fall across one strip before the lines are followed


def _sheared_profile(ev, cx, sw, slope):
    """A strip's row profile taken along lines of the given slope (rows per
    column) through its centre column cx: a line that climbs across the strip
    still makes one sharp peak."""
    H, W = ev.shape
    xa, xb = int(max(0, round(cx - sw / 2))), int(min(W, round(cx + sw / 2)))
    cols = np.arange(xa, xb)
    off = np.round(slope * (cols - cx)).astype(int)
    rows = np.clip(np.arange(H)[:, None] + off[None, :], 0, H - 1)
    return ev[rows, cols[None, :]].mean(1)


def _drifts(found, centers, t0, il, sw):
    """Whether the strips' top lines lie off the start row (a tilted staff) or
    climb or fall at an end of the staff (a bend), enough that strips search
    in the wrong rows or see their lines smeared."""
    idx = [k for k, f in enumerate(found) if f is not None]
    if any(abs(found[k][0] - t0) > DRIFT * il for k in idx):
        return True
    for end, beyond in ((idx[:4], idx[0] - 1 if idx else -1), (idx[-4:], idx[-1] + 1 if idx else -1)):
        if len(end) >= 3:
            a = np.polyfit([centers[k] for k in end], [found[k][0] for k in end], 1)[0]
            # (half that where the strips beyond this end lost the staff)
            lost = 0 <= beyond < len(found)
            if abs(a) * sw > (0.5 if lost else 1.0) * SMEAR * il:
                return True
    return False


def _thin_ink(gray, ev, il):
    """Line evidence for lines at any slope: ink rows that are thin from top
    to bottom (beams, heads, stems and text strokes thicker than 0.4 space
    are left out), joined with the level-line evidence. The level evidence
    keeps only runs 2.5 spaces long, which a line that climbs loses."""
    ink = (gray < 200).astype(np.uint8)
    kt = max(3, int(round(0.4 * il)))
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kt)))
    return np.maximum(ev, (ink & (1 - thick)).astype(np.float32))


def _follow_lines(thin, profs, combs, centers, sw, H, il, found):
    """The strips measured again, each searched near where its neighbours
    put the top line and along their slope (a straight-line fit through the
    last few strips on the side walked from), out from the strip that
    measured best. For lines that tilt or bend away from the staff's start
    row by more than the fixed search window, which loses them, or takes the
    comb a line off for them (every row a line off: pitches a third off)."""
    good = [k for k, f in enumerate(found) if f is not None]
    if not good:
        return found
    anchor = max(good, key=lambda k: combs[k][found[k][0]])
    out = [None] * len(found)
    out[anchor] = found[anchor]
    for step in (1, -1):
        seen = [(centers[anchor], float(found[anchor][0]))]
        k = anchor + step
        while 0 <= k < len(found):
            pts = seen[-4:]
            slope = 0.0
            if len(pts) >= 2:
                slope, b = np.polyfit([x for x, _ in pts], [y for _, y in pts], 1)
                pred = slope * centers[k] + b
            else:
                pred = pts[-1][1]
            p, cb = profs[k], combs[k]
            if abs(slope) * sw > 0.5 * SMEAR * il:
                p = _sheared_profile(thin, centers[k], sw, slope)
                cb = _comb(p, il)
            r = _strip_lines(p, cb, H, il, round(pred - 0.5 * il), round(pred + 0.5 * il))
            if r is not None:
                out[k] = r
                seen.append((centers[k], float(r[0])))
            k += step
    return out


def _measure_staff(ev, gray, profs, centers, sw, t0, il):
    """Lines of the staff whose top line is near row t0, measured per strip:
    in a window about t0, or, where the lines drift from it (a tilted or
    bent staff), following them strip by strip (_follow_lines)."""
    H, W = ev.shape
    combs = [_comb(p, il) for p in profs]
    found = [_strip_lines(p, cb, H, il, t0 - 0.6 * il, t0 + 0.6 * il) for p, cb in zip(profs, combs)]
    ev_ends = ev
    if _drifts(found, centers, t0, il, sw):
        ev_ends = _thin_ink(gray, ev, il)
        found = _follow_lines(ev_ends, profs, combs, centers, sw, H, il, found)
    pts = [[] for _ in range(5)]                          # (x, y) per line
    for f, cx in zip(found, centers):
        if f is None:
            continue
        for i, y in enumerate(f[1]):
            if y is not None:
                pts[i].append((cx, y))
    support = [len(p) for p in pts]
    missing = [i for i in range(5) if support[i] < 2]
    # an outer line cut away by the chunk's band edge (the staff of a tight
    # layout is pasted with its 5th line beyond the band: blank paper there)
    cut = None
    if missing:
        if missing not in ([0], [4]) or min(support[i] for i in range(5) if i not in missing) < 2:
            return None
        cut = missing[0]
    ys = np.zeros((5, W), np.float32)
    xs_all = np.arange(W, dtype=np.float32)
    for i in range(5):
        if i == cut:
            continue
        a = np.array(pts[i])
        x, y = a[:, 0], a[:, 1]
        # outliers: off the running median by more than a quarter space
        if len(y) >= 5:
            med = np.array([np.median(y[max(0, j - 2):j + 3]) for j in range(len(y))])
            keep = np.abs(y - med) <= max(1.5, 0.25 * il)
            x, y = x[keep], y[keep]
        if len(y) >= 3:   # light smoothing
            ys_s = np.convolve(np.pad(y, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
        else:
            ys_s = y
        ys[i] = np.interp(xs_all, x, ys_s)
    if cut is not None:
        if cut == 4:
            ys[4] = ys[3] + (ys[3] - ys[0]) / 3
        else:
            ys[0] = ys[1] - (ys[4] - ys[1]) / 3
        yc = float(np.median(ys[cut]))
        a, b = int(np.floor(yc - 0.15 * il)), int(np.ceil(yc + 0.15 * il)) + 1
        if a >= 0 and b <= H and gray[a:b].min() < 235:
            return None              # ink where the line should be: not a cut staff
    # keep the lines evenly spaced where one of them was poorly measured
    d = np.diff(ys, axis=0)
    med_il = np.median(d, axis=0)
    for i in range(4):
        bad = np.abs(d[i] - med_il) > 0.2 * il
        if bad.any():
            ys[i + 1, bad] = ys[i, bad] + med_il[bad]
    # horizontal extent: columns where >= 4 of the 5 line rows are ink (any ink:
    # a beam lying on a line still continues the staff)
    hit = np.zeros(W, np.int32)
    inkf = np.maximum((gray < 200).astype(np.float32), ev)
    cols = np.arange(W)
    for i in range(5):
        r = np.clip(np.round(ys[i]).astype(int), 1, H - 2)
        v = np.maximum(np.maximum(inkf[r, cols], inkf[r - 1, cols]), inkf[r + 1, cols])
        hit += (v > 0.5).astype(np.int32)
    on = hit >= 4
    # close gaps up to 2 interlines (a white gap, a bracket of the cursor...)
    k = int(2 * il) | 1
    on_c = cv2.morphologyEx(on.astype(np.uint8).reshape(1, -1), cv2.MORPH_CLOSE,
                            np.ones((1, k), np.uint8)).ravel() > 0
    runs, x = [], 0
    while x < W:
        if on_c[x]:
            a = x
            while x < W and on_c[x]:
                x += 1
            runs.append((a, x - 1))
        else:
            x += 1
    if not runs:
        return None
    x0, x1 = max(runs, key=lambda r: r[1] - r[0])
    # merge neighbouring long runs (a long gap inside the staff is rare)
    for a, b in runs:
        if b - a > 10 * il and a > x1 and a - x1 < 6 * il:
            x1 = b
        if b - a > 10 * il and b < x0 and x0 - b < 6 * il:
            x0 = a
    # the ends: where the thin lines themselves are (not a brace or a barline)
    hit_ev = np.zeros(W, np.int32)
    for i in range(5):
        r = np.clip(np.round(ys[i]).astype(int), 1, H - 2)
        v = np.maximum(np.maximum(ev_ends[r, cols], ev_ends[r - 1, cols]), ev_ends[r + 1, cols])
        hit_ev += (v > 0.5).astype(np.int32)
    good = np.nonzero(hit_ev[x0:x1 + 1] >= 3)[0]
    if len(good):
        x0, x1 = x0 + int(good[0]), x0 + int(good[-1])
    if x1 - x0 < 8 * il:
        return None
    # thickness: vertical ink run at the line rows
    th = []
    ink = gray < 200
    for i in range(5):
        for x in np.linspace(x0, x1, 25).astype(int)[1:-1]:
            yc = int(round(ys[i, x]))
            if not (2 <= yc < H - 2) or not ink[yc, x]:
                continue
            a = yc
            while a > 0 and ink[a - 1, x] and yc - a < il / 3:
                a -= 1
            b = yc
            while b < H - 1 and ink[b + 1, x] and b - yc < il / 3:
                b += 1
            th.append(b - a + 1)
    thick = float(np.median(th)) if th else max(1.0, il / 10)
    st = Staff(ys, x0, x1, thick)
    st.support = support
    st.cut = cut
    return st


# ---------------------------------------------------------------------- rescue
# where a start-of-line clef's centre sits, in interlines below its staff's top
# line (measured on the training truth over 5 fonts: +-0.1 interline)
CLEF_TOP = {"clef_G": 2.12, "clef_F": 1.66, "clef_C": 2.0, "clef_G8vb": 2.6}
HEADS = ("notehead_black", "notehead_half", "notehead_whole")


def _start_clefs(objects, staves, il, W):
    """The clefs that open the line, one per staff: (name, cx, cy)."""
    cl = [(o[1], o[2], o[3]) for o in objects if o[1] in CLEF_TOP and o[6] >= 0.5]
    if not cl:
        return []
    x_start = min(s.x0 for s in staves) if staves else min(c[1] for c in cl) - 2 * il
    cl = [c for c in cl if c[1] - x_start < 5 * il and c[1] < 0.3 * W]
    out = []
    for c in sorted(cl, key=lambda c: c[2]):        # one clef per staff height
        if not out or c[2] - out[-1][2] > 3 * il:
            out.append(c)
    return out


def _covered(staves, cy, il):
    return any(s.top - 0.5 * il <= cy <= s.bottom + 0.5 * il for s in staves)


def _synthetic(top, il, x0, x1, W):
    ys = np.tile((top + il * np.arange(5, dtype=np.float32))[:, None], (1, W)).astype(np.float32)
    st = Staff(ys, x0, x1, max(1.0, 0.1 * il))
    st.support = [0] * 5
    st.synthetic = True
    return st


def rescue(gray, system, objects, line_mask=None, il_default=CANON_S):
    """Staves the line finder missed where the network saw a clef opening a
    line: staff lines faded, broken or gone (an old print, a thinned video
    frame). First the network's staff_line mask joins the pixel evidence; a
    staff still missing is placed from its clef (CLEF_TOP) and set on the
    half-space grid its noteheads sit on. Returns `system` itself when
    nothing was missing, else a new System."""
    H, W = gray.shape[:2]
    il = system.interline if system.staves else il_default
    clefs = _start_clefs(objects, system.staves, il, W)
    if not [c for c in clefs if not _covered(system.staves, c[2], il)]:
        return system
    best = system
    if line_mask is not None:
        lm = line_mask.astype(np.float32)
        if lm.max() > 1.5:
            lm = lm / 255.0
        ev = np.maximum(_line_evidence(gray, None, il), lm)
        alt = find_staves(gray, line_mask=ev, il_hint=il)
        n0 = sum(_covered(system.staves, c[2], il) for c in clefs)
        n1 = sum(_covered(alt.staves, c[2], il) for c in clefs)
        if n1 > n0 and len(alt.staves) >= len(system.staves):
            best = alt
    staves = list(best.staves)
    il = best.interline if staves else il
    x0 = min((s.x0 for s in staves), default=None)
    x1 = max((s.x1 for s in staves), default=None)
    heads = [(o[2], o[3]) for o in objects if o[1] in HEADS and o[6] >= 0.5]
    for name, cx, cy in clefs:
        if _covered(staves, cy, il):
            continue
        top = cy - CLEF_TOP[name] * il
        if top < 0 or top + 4 * il >= H or any(abs(top - s.top) < 4.5 * il for s in staves):
            continue
        # noteheads of this staff sit on lines and spaces: their offsets
        # from the guessed lines, in half spaces, say how far the guess is off
        mine = [(x, y) for x, y in heads if top - 1.5 * il <= y <= top + 5.5 * il and x > cx]
        if len(mine) < 3:
            continue                                     # a clef with no music: not a staff
        r = [(y - top) / (0.5 * il) for _, y in mine]
        off = float(np.median([v - round(v) for v in r])) * 0.5 * il
        top += float(np.clip(off, -0.3 * il, 0.3 * il))
        a = x0 if x0 is not None else max(0, int(cx - 2.0 * il))
        b = x1 if x1 is not None else min(W - 1, int(max(x for x, _ in mine) + 1.5 * il))
        staves.append(_synthetic(top, il, a, b, W))
    if len(staves) == len(system.staves) and best is system:
        return system
    staves.sort(key=lambda s: s.top)
    for k, s in enumerate(staves):
        s.index = k
    return System(staves, W, H, float(np.median([s.interline for s in staves])) if staves else il)
