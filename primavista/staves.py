"""Pixels to staves: levels, straightening, finding the five-line staves of a
page and grouping them into systems, and the canonical layout the model was
trained on."""
import cv2
import numpy as np

CANON_S = 20  # staff-line spacing (px) in normalized images
MARGIN_TOP = 8.5  # staff spaces above first staff
MARGIN_BOT = 6.5  # staff spaces below last staff


def imwrite(path, img, params=None):
    """cv2.imwrite that works for any path. OpenCV's own file I/O uses the
    ANSI code page on Windows and silently writes nothing for names like
    accented or emoji names; encode in memory and write with Python."""
    ext = "." + str(path).rsplit(".", 1)[-1]
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        raise RuntimeError(f"could not encode image {path}")
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    return True


# ---------------------------------------------------------------- pixels
def levels(gray):
    small = gray[::4, ::4]
    ink, paper = np.percentile(small, 2), np.percentile(small, 95)
    if paper - ink < 60:
        ink, paper = 0, 255
    return float(ink), float(paper)


def binarize(gray, lv=None):
    ink, paper = lv or levels(gray)
    t = min(max(ink + 0.72 * (paper - ink), 100), 215)
    return gray < t


def normalize(gray, lv=None):
    ink, paper = lv or levels(gray)
    g = (gray.astype(np.float32) - ink) * (255.0 / max(1.0, paper - ink))
    return np.clip(g, 0, 255).astype(np.uint8)


def _strip_staves(prof, h):
    lines = []
    for a, b in _runs(prof > 0.5):
        if b - a <= max(4, h // 150):
            lines.append((a + b - 1) / 2)
    out, i = [], 0
    while i + 4 < len(lines):
        g = np.diff(lines[i:i + 5])
        if g.min() > 3 and g.max() / g.min() < 1.35:
            out.append((lines[i], float(g.mean())))
            i += 5
        else:
            i += 1
    return out


class Dewarp:
    """Straightens wavy / tilted staff lines (filmed or scaled sheets)."""

    def __init__(self, dark):
        h, w = dark.shape
        sw = max(40, w // 24)
        cols = []
        for xs in range(0, w - sw + 1, sw):
            cols.append((xs + sw / 2, _strip_staves(dark[:, xs:xs + sw].mean(1), h)))
        self.maps = None
        if not cols:
            return
        ref_i = max(range(len(cols)), key=lambda i: len(cols[i][1]))
        ref = cols[ref_i][1]
        if not ref:
            return
        tracks = []
        for top, S in ref:
            pts = {ref_i: top}
            for direction in (-1, 1):
                y, i = top, ref_i + direction
                while 0 <= i < len(cols):
                    cand = [t for t, s2 in cols[i][1] if abs(t - y) < 0.45 * S and abs(s2 - S) < 0.15 * S]
                    if cand:
                        y = min(cand, key=lambda t: abs(t - y))
                        pts[i] = y
                    i += direction
            if len(pts) >= max(3, len(cols) // 3):
                xs = np.array([cols[i][0] for i in sorted(pts)])
                ys = np.array([pts[i] for i in sorted(pts)])
                deg = min(3, len(xs) - 1)
                keep = np.ones(len(xs), bool)
                for _ in range(3):
                    p = np.polyfit(xs[keep], ys[keep], deg)
                    res = np.abs(np.polyval(p, xs) - ys)
                    keep = res < max(0.25 * S, np.median(res) * 3)
                    if keep.sum() < deg + 2:
                        break
                xr = np.clip(np.arange(w), xs[keep].min(), xs[keep].max())
                fit = np.polyval(p, xr)
                tracks.append((float(np.median(ys)), fit - np.median(ys)))
        if not tracks:
            return
        amp = max(np.abs(d).max() for _, d in tracks)
        if amp < 0.6:
            return
        tracks.sort(key=lambda t: t[0])
        ys = np.array([t[0] for t in tracks])
        D = np.stack([t[1] for t in tracks])  # (n_staves, w)
        Y = np.arange(h, dtype=np.float32)
        dy = np.empty((h, w), np.float32)
        for x in range(w):
            dy[:, x] = np.interp(Y, ys, D[:, x])
        X, Yg = np.meshgrid(np.arange(w, dtype=np.float32), Y)
        self.maps = (X, Yg + dy)

    def apply(self, gray):
        if self.maps is None:
            return gray
        return cv2.remap(gray, self.maps[0], self.maps[1], cv2.INTER_LINEAR,
                         borderValue=255)


# ---------------------------------------------------------------- staves
def _runs(mask):
    """Start/end (exclusive) of True runs in a 1-D bool array."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def find_staves(dark):
    h, w = dark.shape
    thin = max(4, h // 150)
    d8 = dark.astype(np.uint8)
    L = max(40, w // 25)
    opened = cv2.morphologyEx(d8, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    # drop horizontal structures that are thick (panels, frame borders, beams)
    thick = cv2.morphologyEx(opened, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * thin)))
    thick = cv2.dilate(thick, np.ones((3, 1), np.uint8))
    opened = opened & (1 - thick)
    cnt = opened.sum(1).astype(np.float32)
    lines = []
    for a, b in _runs(cnt >= L):
        seg = cnt[a:b]
        for ca, cb in _runs(seg >= 0.75 * seg.max()):
            if cb - ca <= thin:
                lines.append(((a + ca + a + cb - 1) / 2, cb - ca, float(seg[ca:cb].max())))
    staves, used = [], set()
    ys = [l[0] for l in lines]
    for i in range(len(lines)):
        if i in used:
            continue
        found = None
        for j in range(i + 1, len(lines)):
            g = ys[j] - ys[i]
            if g < 3:
                continue
            if g > h / 8:
                break
            idx = [i, j]
            for k in (2, 3, 4):
                # step from the last line with the mean gap so far: sub-pixel
                # jitter must not accumulate over four gaps (720p videos)
                gk = (ys[idx[-1]] - ys[i]) / (k - 1)
                target = ys[idx[-1]] + gk
                c = [m for m in range(j + 1, len(lines))
                     if abs(ys[m] - target) <= max(1.5, 0.12 * gk) and m not in used]
                if not c:
                    break
                idx.append(min(c, key=lambda m: abs(ys[m] - target)))
            if len(idx) == 5:
                strengths = [lines[m][2] for m in idx]
                if min(strengths) >= 0.5 * max(strengths):
                    found = idx
                    break
        if found:
            used.update(found)
            sy = [ys[m] for m in found]
            staves.append({"ys": sy, "top": sy[0], "bot": sy[4],
                           "S": float(np.mean(np.diff(sy))),
                           "lw": max(1, int(np.mean([lines[m][1] for m in found])))})
    for st in staves:  # horizontal extent from the staff lines themselves
        S = st["S"]
        x0s, x1s = [], []
        for y in st["ys"]:
            yi = int(round(y))
            row = dark[max(0, yi - 1): yi + 2].any(0)
            # bridge small gaps (a removed playback cursor is up to ~1.5 spaces wide)
            k = max(3, int(2 * S))
            row = cv2.morphologyEx(row.astype(np.uint8)[None], cv2.MORPH_CLOSE,
                                   np.ones((1, k), np.uint8))[0].astype(bool)
            runs = _runs(row)
            if runs:
                a, b = max(runs, key=lambda r: r[1] - r[0])
                x0s.append(a)
                x1s.append(b)
        st["x0"], st["x1"] = (int(np.median(x0s)), int(np.median(x1s))) if x0s else (0, 0)
    out = []
    for s in staves:
        if s["x1"] - s["x0"] <= 10 * s["S"]:
            continue
        # a real staff sits on paper: between its lines there is little ink.
        # Video footage (stage lights, keyboards, stripes) is mostly "ink".
        t, b = int(np.ceil(s["top"])) + 1, int(s["bot"])
        band = dark[t:b, s["x0"]:s["x1"]]
        if band.size == 0:
            continue
        lines = np.zeros(band.shape[0], bool)
        for y in s["ys"]:
            lines[max(0, int(round(y)) - t - s["lw"]):int(round(y)) - t + s["lw"] + 1] = True
        gaps = band[~lines]
        if gaps.size == 0 or gaps.mean() <= 0.35:  # tiny staves: nothing to judge, keep
            out.append(s)
    return out


def staff_link(dark, a, b, rows=None):
    """Is staff b (right under staff a) in the same system? Engravers join
    the staves of a system: the system's barline at their left end, a brace
    or a bracket fills the gap between them there, and piano and choir
    systems run their barlines from staff to staff. Returns (linked, why).
    (A staff's measured ends can be off on a dense or broken print, so the
    barlines are looked for across the whole width.) rows: (top, bottom) of
    the page's staves; a stroke at the left end that runs on far past them
    is the page's edge (a scanner's dark border, the table beside a
    photographed page), not a joint."""
    S = (a["S"] + b["S"]) / 2
    h, w = dark.shape
    # staves further apart than staves usually are (many ledger lines between
    # a piano's hands) are one system only by a joint at their left end
    far = not _close(a, b)
    if far and not (_same_size(a, b) and S < b["top"] - a["bot"] <= FAR_GAP * S):
        return False, "too far apart"        # (or staves between them were missed)
    y0, y1 = int(np.ceil(a["bot"] + max(2, a["lw"] + 1))), int(np.floor(b["top"] - max(2, b["lw"] + 1)))
    if y1 - y0 < 2:
        return False, "no gap"
    xl = min(a["x0"], b["x0"])
    # (one staff's measured start can reach out to the brace: the joint is
    # looked for up to the other's start too)
    xr = min(max(a["x0"], b["x0"]), xl + 3 * S)
    # rows of the gap inked at the staves' left end (barline, brace, bracket)
    win = dark[y0:y1, max(0, int(xl - 3.5 * S)):min(w, int(xr + 1.0 * S))]
    left = float(win.any(1).mean()) if win.size else 0.0
    if left >= 0.9:
        # a solid joint, not text: some column of it is ink most of the way
        col = float(win.mean(0).max()) if win.size else 0.0
        brace = _brace_rows(win)
        if col >= 0.8 or brace >= 0.9:
            # (unless all that fills it is the page's edge: an area wider
            # than any barline, bracket or brace, or a stroke running on)
            # (an area the window cuts at its left side is measured whole:
            # the page's edge band reaching into it is wide all the same)
            xw = max(0, int(xl - 3.5 * S))
            xe = max(0, xw - int(round(2 * S)))
            cols = dark[y0:y1, xe:xw + win.shape[1]].mean(0)
            ym = (y0 + y1) // 2
            if not all(q - p > 1.5 * S or _runs_past(dark, xe + p + int(np.argmax(cols[p:q])), ym, rows, S)
                       for p, q in _runs(cols >= 0.5) if q > xw - xe):
                return True, f"left joint ({left:.2f}, column {col:.2f}, curve {brace:.2f})"
    if far:
        return False, "too far apart"
    n_full, n_gap = barlines_between(dark, a, b, rows)
    if n_full >= 1 or n_gap >= 2:
        return True, f"barlines staff to staff ({n_full} whole, {n_gap} through the gap)"
    return False, f"left {left:.2f}"


def one_part(dark, a, b, rows=None):
    """Are staves a and b (b right under a, one system) one instrument's
    part, such as a piano's two hands? Its barlines run on through the gap
    between them (the start barline and at least one more); a voice or a
    choir above a piano is joined to it by the system's start barline (or a
    bracket) only, its barlines stopping at its own staff."""
    return barlines_between(dark, a, b, rows, stop=False)[0] >= 2


def barlines_between(dark, a, b, rows=None, stop=True):
    """Barlines from staff a to staff b (right under it): (columns of ink
    through the gap and both staves, columns through the gap only), the
    most seen at any of SLANTS. Barlines straight through the gap and both
    staves: on a photo the barlines may lean (the camera's tilt shears the
    page, which straightening the staff lines leaves), so a few slants are
    tried too. stop: as soon as they join the staves (one whole or two)."""
    S = (a["S"] + b["S"]) / 2
    h, w = dark.shape
    y0, y1 = int(np.ceil(a["bot"] + max(2, a["lw"] + 1))), int(np.floor(b["top"] - max(2, b["lw"] + 1)))
    if y1 - y0 < 2:
        return 0, 0
    xl = min(a["x0"], b["x0"])
    xa, xb = max(0, int(xl - 4 * S)), min(w, int(max(a["x1"], b["x1"]) + S))
    t, bt = int(a["top"]), int(np.ceil(b["bot"])) + 1
    m = int(round(1.5 * S))
    r0, r1 = max(0, t - 3 * m), min(h, bt + 3 * m)
    region = dark[r0:r1, xa:xb]
    ym = (y0 + y1) // 2

    def bar(p, q):
        return q - p <= 0.6 * S and not _runs_past(dark, xa + (p + q) // 2, ym, rows, S)
    k_side = max(2, int(round(0.4 * S)))

    def stroke(gl, p, q):
        # (a leaning candidate: paper beside it through the gap, so the
        # straight edge of a dark band, crossed at a slant, is no barline)
        side = [gl[:, x].mean() for x in (p - k_side, q - 1 + k_side) if 0 <= x < gl.shape[1]]
        return all(v < 0.5 for v in side)
    n_full = n_gap = 0
    for sh in SLANTS:
        if sh:
            # each row shifted by sh * (its distance from the gap's middle row)
            M = np.float32([[1, sh, -sh * (ym - r0)], [0, 1, 0]])
            reg = cv2.warpAffine(region.astype(np.uint8), M, (region.shape[1], region.shape[0]),
                                 flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)
        else:
            reg = region
        gap = reg[y0 - r0:y1 - r0].mean(0) >= 0.95
        full = reg[t - r0:bt - r0].mean(0) >= 0.9
        # a barline stops at the system's outer lines (at one end at least); a
        # page border or a scanner's edge runs on past both
        above = reg[max(0, t - 3 * m) - r0:max(0, t - m) - r0].mean(0) if t - m > 0 else np.zeros(xb - xa)
        below = reg[min(h, bt + m) - r0:min(h, bt + 3 * m) - r0].mean(0) if bt + m < h else np.zeros(xb - xa)
        full &= (above < 0.5) | (below < 0.5)
        gap &= (above < 0.5) | (below < 0.5)
        gl = reg[y0 - r0:y1 - r0]
        n_full = max(n_full, sum(1 for p, q in _runs(gap & full) if bar(p, q) and (not sh or stroke(gl, p, q))))
        n_gap = max(n_gap, sum(1 for p, q in _runs(gap) if bar(p, q) and (not sh or stroke(gl, p, q))))
        if stop and (n_full >= 1 or n_gap >= 2):
            break
    return n_full, n_gap


EDGE_PAST = 4.0   # staff spaces past the page's outer staves a joint never reaches
FAR_GAP = 24.0    # staff spaces: the widest gap a left joint still joins
SLANTS = [0.0] + [float(np.tan(np.radians(d))) for d in (-1, 1, -2, 2, -3, 3)]   # barline lean tried


def _runs_past(dark, x, y, rows, S):
    """Does the stroke through (x, y) of dark run on more than EDGE_PAST
    spaces above the page's first staff or below its last (rows: their top
    and bottom)? A system's barline, bracket or brace ends at its outer
    staves (a bracket's hooks and a bar number just above stay within
    that); the page's edge (a scanner's dark border, the table beside a
    photographed page) runs on into the margins. The stroke is followed row
    by row (it may slant or bend), across gaps up to half a space; where it
    breaks off (a photo's edge line, broken in places), it is looked for on
    along its course: a line inking most of the margin's rows there, three
    spaces or more of them up to where it ends, is the page's edge too. Only
    a line's ink counts there, not a band across the page (a video frame's
    bar, the dark beyond a photo's top edge): see _line_ink."""
    if rows is None:
        return False
    h, w = dark.shape
    lim_top, lim_bot = rows[0] - EDGE_PAST * S, rows[1] + EDGE_PAST * S
    r = max(2, int(round(0.15 * S)))
    gmax = max(2, int(round(0.5 * S)))
    for step, past in ((-1, lambda yy: yy < lim_top), (1, lambda yy: yy > lim_bot)):
        xx, yy, gap = int(x), int(y), 0
        while 0 <= yy + step < h and gap <= gmax:
            yy += step
            seg = dark[yy, max(0, xx - r):min(w, xx + r + 1)]
            if seg.any():
                idx = np.nonzero(seg)[0] + max(0, xx - r)
                xx = int(idx[np.argmin(np.abs(idx - xx))])
                gap = 0
                if past(yy):
                    return True
            else:
                gap += 1
        # on along its course to the margin, then how much of the margin it
        # inks (up to where it ends: the page's own edge)
        margin = []
        while 0 <= yy + step < h:
            yy += step
            seg = dark[yy, max(0, xx - r):min(w, xx + r + 1)]
            if seg.any():
                idx = np.nonzero(seg)[0] + max(0, xx - r)
                xx = int(idx[np.argmin(np.abs(idx - xx))])
            if past(yy):
                margin.append(bool(seg.any()) and _line_ink(dark[yy], xx, S))
        while margin and not margin[-1]:
            margin.pop()
        if len(margin) >= 3 * S and sum(margin) >= 0.6 * len(margin):
            return True
    return False


def _line_ink(row, x, S):
    """Is the ink at x of a pixel row a line's, not a band's across the page?
    A line (a page's edge, thin or the border of the dark beyond it) ends
    within a space of x on at least one side; a band (a video frame's bar
    above the music, the dark beyond a photo's top edge) runs on far both
    ways."""
    n = int(round(S))
    left, right = row[max(0, x - n):x], row[x + 1:x + 1 + n]
    return not (len(left) == n and left.all() and len(right) == n and right.all())


def _brace_rows(win):
    """How much of a gap a curved stroke (a brace) fills: each row's ink
    run joins the next row's (a curve drawn without breaks)."""
    rows = [np.nonzero(r)[0] for r in win]
    ok = 0
    for r0, r1 in zip(rows, rows[1:]):
        if len(r0) and len(r1) and r1.min() <= r0.max() + 2 and r0.min() <= r1.max() + 2:
            ok += 1
    return ok / max(1, len(rows) - 1)


def link_systems(dark, staves, per_system=None):
    """Group staves (top to bottom) into systems by what joins them (see
    staff_link), not by counting. per_system (a hint, e.g. --staves): a
    group of a multiple of it is split (staves joined across systems by
    a long bracket), consecutive groups adding up to it are merged when
    their staves are close (a joint the ink test missed). Staves never
    join a system they don't fit and are never dropped: a staff on its own
    is a one-staff system. Returns (systems, links) where links[k] says why
    staff k and k+1 are (or aren't) one system."""
    rows = (min(s["top"] for s in staves), max(s["bot"] for s in staves)) if staves else None
    links = [staff_link(dark, a, b, rows) for a, b in zip(staves, staves[1:])]
    groups, cur = [], [staves[0]] if staves else []
    for k, (ok, _) in enumerate(links):
        if ok and _same_size(cur[-1], staves[k + 1]):
            cur.append(staves[k + 1])
        else:
            groups.append(cur)
            cur = [staves[k + 1]]
    if cur:
        groups.append(cur)
    n = per_system
    if not n:
        # no hint: the page's own usual staff count (seen twice at least)
        # only joins neighbours that add up to it
        sizes = [len(g) for g in groups if len(g) > 1]
        common = max(set(sizes), key=sizes.count) if sizes else None
        n = common if common and sizes.count(common) >= 2 else None
    if n:
        out = []
        for g in groups:
            if per_system and len(g) > n and len(g) % n == 0:
                out.extend(g[i:i + n] for i in range(0, len(g), n))
            else:
                out.append(g)
        groups, merged, i = out, [], 0
        while i < len(groups):
            g = groups[i]
            j, acc = i + 1, list(g)
            while len(acc) < n and j < len(groups) and len(acc) + len(groups[j]) <= n \
                    and _close(acc[-1], groups[j][0]):
                # the next group may rather belong with the one after it
                # (closer to it): then this one stays as it is
                if j + 1 < len(groups) and len(groups[j]) + len(groups[j + 1]) == n \
                        and _close(groups[j][-1], groups[j + 1][0]) \
                        and _gap(groups[j][-1], groups[j + 1][0]) < _gap(acc[-1], groups[j][0]):
                    break
                acc += groups[j]
                j += 1
            if len(acc) == n:
                merged.append(acc)
                i = j
            else:
                merged.append(g)
                i += 1
        groups = merged
    return groups, links


def _same_size(a, b):
    return max(a["S"], b["S"]) / min(a["S"], b["S"]) < 1.3


def _gap(a, b):
    return (b["top"] - a["bot"]) / ((a["S"] + b["S"]) / 2)


def _close(a, b):
    S = (a["S"] + b["S"]) / 2
    return _same_size(a, b) and S < b["top"] - a["bot"] < 14 * S


def group_systems(staves, per_system):
    """Group by counting: `per_system` consecutive staves at a time whenever
    their gaps look like one system's (kept for callers without the page
    image; link_systems groups by what joins the staves)."""
    systems, i = [], 0
    while i + per_system <= len(staves):
        grp = staves[i:i + per_system]
        Ss = [s["S"] for s in grp]
        S = np.mean(Ss)
        # staves of one system: same line spacing, stacked (no overlap), close
        ok = max(Ss) / min(Ss) < 1.3 and all(
            S < grp[k + 1]["top"] - grp[k]["bot"] < 14 * S for k in range(per_system - 1))
        if ok:
            systems.append(grp)
            i += per_system
        else:
            i += 1
    return systems


def _barrier_rows(dark, x0, x1, S, system=None):
    """Rows of a keyboard, footage or dark frame border (stops the staff bands).
    Dense runs touching the system's staves or lying between them are chords on
    ledger lines (music), never a barrier: cutting there erased whole bars."""
    frac = dark[:, x0:x1].mean(1)
    bar = np.zeros(len(frac), bool)
    top, bot = (system[0]["top"], system[-1]["bot"]) if system else (np.inf, -np.inf)
    for a, b in _runs(frac > 0.3):
        if b - a >= max(4, 0.5 * S) and not (a <= bot + 1 and b >= top - 1):
            bar[a:b] = True
    return bar


# ---------------------------------------------------------------- canonical
class Layout:
    def __init__(self, n_staves, gaps):
        self.n = n_staves
        self.gaps = gaps  # inner gaps in staff spaces
        S = CANON_S
        self.tops = []
        y = MARGIN_TOP * S
        for k in range(n_staves):
            self.tops.append(y)
            y += 4 * S + (gaps[k] * S if k < n_staves - 1 else 0)
        self.h = int(round(y + MARGIN_BOT * S))


GAP_TOL = 0.75   # staff spaces: a system whose staff gap differs more keeps its own


def system_layout(system, layout, own_layouts):
    """The layout a captured system is pasted into: the song's (from the first
    frame) when its inner staff gaps are within GAP_TOL of it, else one with
    its own gaps (reused for every system within GAP_TOL of it, so captures of
    one system share one geometry). Pasting at the song's gap cuts the bands
    at the system's midpoint and moves them together or apart: one
    nocturne (gaps up to 10.5 spaces in a 6.5 layout) had its dynamics and
    hairpins pasted over the bass staff's notes."""
    S = float(np.mean([st["S"] for st in system]))
    own = [min(max((system[k + 1]["top"] - system[k]["bot"]) / S, 2.5), 16.0)
           for k in range(len(system) - 1)]
    if all(abs(a - b) <= GAP_TOL for a, b in zip(own, layout.gaps)):
        return layout
    for lay in own_layouts:
        if all(abs(a - b) <= GAP_TOL for a, b in zip(own, lay.gaps)):
            return lay
    lay = Layout(layout.n, own)
    own_layouts.append(lay)
    return lay


def _paper_span(norm, system, S):
    """Horizontal run of paper-coloured columns around the staves."""
    y0 = int(max(0, system[0]["top"] - 2 * S))
    y1 = int(min(norm.shape[0], system[-1]["bot"] + 2 * S))
    col = (norm[y0:y1] > 200).mean(0) > 0.4
    col = cv2.morphologyEx(col.astype(np.uint8)[None], cv2.MORPH_CLOSE,
                           np.ones((1, int(3 * S)), np.uint8))[0].astype(bool)
    cx = int(np.mean([(s["x0"] + s["x1"]) / 2 for s in system]))
    for a, b in _runs(col):
        if a <= cx < b:
            return a, b
    return 0, norm.shape[1]


def canonicalize(dark, norm, system, prev_sys, next_sys, layout):
    """Cut each staff's band out of the frame and paste it into the
    normalized layout. Returns uint8 grayscale (0 = ink, 255 = paper)."""
    S = np.mean([s["S"] for s in system])
    f = CANON_S / S
    pa, pb = _paper_span(norm, system, S)
    x0 = int(max(pa, min(s["x0"] for s in system) - 1.5 * S))
    x1 = int(min(pb, max(s["x1"] for s in system) + 0.5 * S))
    if x1 - x0 < 10 * S:
        return None  # not a usable system (caller skips it)
    barrier = _barrier_rows(dark, x0, x1, S, system)
    W = int(round((x1 - x0) * f))
    out = np.full((layout.h, W), 255, np.uint8)
    n = len(system)
    for k, st in enumerate(system):
        if k == 0:
            up = st["top"] - MARGIN_TOP * S
            if prev_sys is not None:
                up = max(up, (prev_sys[-1]["bot"] + st["top"]) / 2)
        else:
            up = (system[k - 1]["bot"] + st["top"]) / 2
        if k == n - 1:
            lo = st["bot"] + MARGIN_BOT * S
            if next_sys is not None:
                lo = min(lo, (st["bot"] + next_sys[0]["top"]) / 2)
        else:
            lo = (st["bot"] + system[k + 1]["top"]) / 2
        # stop at keyboard / frame border
        t, b = int(st["top"]), int(st["bot"])
        for y in range(t - 1, int(max(0, up)) - 1, -1):
            if barrier[y]:
                up = y + 1
                break
        for y in range(b + 1, int(min(dark.shape[0], lo))):
            if barrier[y]:
                lo = y - 0.4 * S
                break
        up = int(max(0, np.ceil(up) - (1 if k else 0)))
        lo = int(min(dark.shape[0], lo + (1 if k < n - 1 else 0)))
        band = norm[up:lo, x0:x1]
        if band.size == 0:
            return None  # degenerate staff band (caller skips the system)
        band = cv2.resize(band, (W, max(1, int(round((lo - up) * f)))),
                          interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        y_dst = int(round(layout.tops[k] - (st["top"] - up) * f))
        sy, dy = max(0, -y_dst), max(0, y_dst)
        hh = min(band.shape[0] - sy, layout.h - dy)
        if hh > 0:
            region = out[dy:dy + hh]
            np.minimum(region, band[sy:sy + hh], out=region)
    return out


# ---------------------------------------------------------------- compare
