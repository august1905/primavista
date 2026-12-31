"""Page geometry from the staff lines themselves: staves found as tracks
across the page (so bent, tilted or unevenly lit lines are still found), and
the warp that makes every staff line straight and level.

    staves = geometry.find_staves(gray)          # tracks, in gray's pixels
    warp = geometry.StaffWarp(staves, shape)      # None-like if nothing to fix
    flat = warp.apply(gray)

How staves are found: the page is cut into narrow vertical strips (a few
staff spaces wide), where even a curled or tilted line is nearly straight.
In each strip the rows' horizontal-line evidence (grey-level opening, so a
blurred or faint line still counts; minus the strip's own background) is
matched against a comb of five equally spaced lines; candidate staves are
chained strip to strip into tracks, followed past their ends and joined
where a dense passage broke them. A staff is a track long enough to be one,
with paper between its lines and, if short, thin lines at the page's
spacing (a fan of beams is neither). Its top line is fitted as a smooth
curve and its spacing as a straight line along the staff (perspective), so
the five lines bend together.

The staff spacing comes from vertical runs of ink, or, when binarizing lost
the lines, from the grey image's own periodicity (grey_spacing).
"""
import cv2
import numpy as np

S_MIN, S_MAX = 4.0, 120.0


# ---------------------------------------------------------------- spacing
def _runs_cols(dark, step):
    """Vertical (black run, black + following white run) lengths over sampled columns."""
    cols = dark[:, ::step].astype(np.int8)
    pad = np.zeros((1, cols.shape[1]), np.int8)
    d = np.diff(np.vstack([pad, cols, pad]), axis=0)
    blacks, periods = [], []
    for c in range(cols.shape[1]):
        st = np.flatnonzero(d[:, c] == 1)
        en = np.flatnonzero(d[:, c] == -1)
        if len(st) < 2:
            continue
        b = en - st
        blacks.append(b)
        periods.append(np.diff(st))       # line top to next line top
    if not blacks:
        return None, None
    return np.concatenate(blacks), np.concatenate(periods)


def spacing(dark):
    """(staff spacing, line thickness) of a page from its vertical run lengths
    (the most common black run is a staff line, the most common distance from
    one black run's top to the next is the spacing), or (None, None)."""
    h, w = dark.shape
    b, p = _runs_cols(dark, max(1, w // 600))
    if b is None or len(p) < 50:
        return None, None
    lw = int(np.argmax(np.bincount(np.clip(b, 0, 64))))
    lw = max(1, lw)
    p = p[(p >= S_MIN) & (p <= S_MAX)]
    if len(p) < 50:
        return None, None
    hist = np.bincount(p).astype(np.float64)
    hist = np.convolve(hist, [0.25, 0.5, 0.25], mode="same")
    k = int(np.argmax(hist))
    if hist[k] < 20:
        return None, None
    # sub-pixel: centre of mass around the mode
    lo, hi = max(0, k - 1), min(len(hist), k + 2)
    S = float(np.sum(np.arange(lo, hi) * hist[lo:hi]) / max(1e-9, hist[lo:hi].sum()))
    return S, lw


# ---------------------------------------------------------------- outside the page
def outside_page(dark, S):
    """What a photo or scan shows around the page: dark areas thicker than
    any notation (2.5 spaces each way, once a table's grain is closed up)
    that reach the image's border (the table beside a photographed page, a
    scanner's lid, a video's black bars), with the dark bands at least 0.8
    spaces thick that run on from them (a scanner's edge). (Closing only
    half a space: staff lines a space apart must not close into a block.)
    A bool mask, grown by half a space, or None when there is none (most
    pages)."""
    h, w = dark.shape
    k1 = max(3, int(round(0.5 * S)) | 1)       # (odd kernels: an even one shifts)
    closed = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k1, k1), np.uint8))
    kt = max(3, int(round(0.8 * S)) | 1)
    thick = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((kt, kt), np.uint8))
    k2 = max(5, int(round(2.5 * S)) | 1)
    seed = cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones((k2, k2), np.uint8))
    if not seed.any():
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    keep = [i for i in range(1, n)
            if (st[i, 0] == 0 or st[i, 1] == 0 or st[i, 0] + st[i, 2] >= w or st[i, 1] + st[i, 3] >= h)
            and st[i, 4] >= (4 * S) ** 2]
    if not keep:
        return None
    seeds = np.isin(lab, keep)
    n, lab = cv2.connectedComponents(thick, connectivity=8)
    labs = np.unique(lab[seeds & (thick > 0)])
    m = np.isin(lab, labs[labs > 0])
    m = cv2.dilate(m.astype(np.uint8), np.ones((k1, k1), np.uint8))
    return m.astype(bool)


def trim_at_walls(dark, staves):
    """Staves whose measured ends ran on into a dark band beside them (a
    scanner's edge, the table, a book's gutter: the lines touch it and seem
    to go on) end where it starts. A wall: columns at least a space wide that
    are ink over seven tenths (a table's grain) of the staff's height and
    1.5 spaces above and below it; barlines, brackets and braces are
    narrower, notes leave paper above or below. Staves without one are
    returned as they are."""
    h, w = dark.shape
    out = []
    for st in staves:
        S = st["S"]
        y0, y1 = int(max(0, st["top"] - 1.5 * S)), int(min(h, st["bot"] + 1.5 * S))
        x0, x1 = int(max(0, st["x0"])), int(min(w, st["x1"]))
        if y1 - y0 < 4 or x1 - x0 < 4:
            out.append(st)
            continue
        col = dark[y0:y1, x0:x1].mean(0) >= 0.7
        mid = (x1 - x0) // 2
        lo, hi = st["x0"], st["x1"]
        for p, q in _wall_runs(col, max(3, int(round(S)))):
            if q <= mid:
                lo = max(lo, x0 + q)
            elif p >= mid:
                hi = min(hi, x0 + p)
        out.append(st if (lo, hi) == (st["x0"], st["x1"]) else dict(st, x0=lo, x1=hi))
    return out


def _wall_runs(mask, min_len):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return [(p, q) for p, q in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if q - p >= min_len]


# ---------------------------------------------------------------- washed-out ink
WASHED = 0.6      # lines with less than this of the page's contrast: washed out
WASHED_RUN = 3.0  # over at least this many spaces along the staff (a glare spot)
MAX_GAIN = 8.0


def line_contrast(g, st, step=None):
    """How much ink a staff's lines carry along the staff: (xs, contrast)
    every half space from x0 to x1, a line's darkness against its paper
    summed across the line (so a thin line drawn grey between two rows, or
    blurred, counts as much as a sharp one). The paper: the bright end (90th
    percentile) of the rows midway between the lines within 2 spaces, which
    notes and beams cross only in places; the lines: the median of the five
    lines' usual ink there (their bare stretches, not what crosses them).
    Also the darkest ink there (1st percentile of the staff's band), for
    (xs, contrast, darkest)."""
    S = st["S"]
    h, w = g.shape
    step = step or max(2, int(round(S / 2)))
    x0, x1 = int(max(0, st["x0"])), int(min(w, st["x1"]))
    if x1 - x0 < 4 * S or len(st["ys"]) < 2:
        return np.zeros(0, int), np.zeros(0), np.zeros(0)
    gf = g.astype(np.float32)
    t, b = int(max(0, np.floor(st["top"] - S / 2))), int(min(h, np.ceil(st["bot"] + S / 2) + 1))
    band = gf[t:b, x0:x1]
    ys = [int(round(y)) for y in st["ys"]]
    # (rows past the image's edge, a staff cut by it: its edge rows again)
    gaps = gf[np.clip([int(round((a + b) / 2)) for a, b in zip(ys[:-1], ys[1:])], 0, h - 1), x0:x1]
    dy = max(2, int(round(S / 6)))      # the lines' rows, give or take a slight tilt
    lines = np.stack([gf[np.clip(np.arange(y - dy, y + dy + 1), 0, h - 1), x0:x1] for y in ys])   # (5, rows, x)
    r = int(round(2 * S))
    xs = np.arange(x0, x1, step)
    out, dark = np.empty(len(xs)), np.empty(len(xs))
    for i, x in enumerate(xs):
        a, c = max(0, x - x0 - r), min(x1 - x0, x - x0 + r + 1)
        paper = float(np.percentile(gaps[:, a:c], 90))
        mass = (paper - lines[:, :, a:c]).sum(1)          # (5, x): each line's ink per column
        out[i] = float(np.median(np.percentile(mass, 20, axis=1)))
        dark[i] = float(np.percentile(band[:, a:c], 1))
    return xs, out, dark


def restore_ink(g, staves):
    """Ink a glare spot washed out (a phone photo: ink and paper both pushed
    towards white), back to black, on a whitened page (ink ~0, paper ~255).
    The staff lines are the probe: they run under everything, so where they
    carry less than WASHED of the page's usual line ink (but some: no line
    at all is no glare) over at least WASHED_RUN spaces, and nothing there
    is near black (binarized scans and sharp prints keep black ink, which
    needs no help), the image is stretched away from white by the missing
    factor: the larger of the lines' and the darkest ink's (at most
    MAX_GAIN), smoothly over the staff's band and 5 spaces above and below.
    A page without such a spot is returned as it is (the same array)."""
    if not staves:
        return g
    rows = [line_contrast(g, st) for st in staves]
    allc = np.concatenate([c for _, c, _ in rows])
    if allc.size == 0:
        return g
    ref = float(np.percentile(allc, 90))
    if ref <= 0:
        return g
    h, w = g.shape
    G = None
    for st, (xs, c, dk) in zip(staves, rows):
        if len(xs) < 2:
            continue
        S = st["S"]
        g_dark = 255.0 / np.maximum(255.0 - dk, 255.0 / MAX_GAIN)
        weak = (c > 0.1 * ref) & (c < WASHED * ref) & (g_dark > 1.0 / WASHED)
        keep = np.zeros_like(weak)
        n = int(np.ceil(WASHED_RUN * S / (xs[1] - xs[0])))
        i = 0
        while i < len(weak):
            j = i
            while j < len(weak) and weak[j] == weak[i]:
                j += 1
            if weak[i] and j - i >= n:
                keep[i:j] = True
            i = j
        if not keep.any():
            continue
        gain = np.where(keep, np.clip(np.maximum(ref / np.maximum(c, 1.0), g_dark), 1.0, MAX_GAIN), 1.0)
        gx = np.interp(np.arange(w), xs, gain, left=1.0, right=1.0).astype(np.float32)
        gx = cv2.GaussianBlur(gx[None], (0, 0), S)[0]
        if G is None:
            G = np.ones((h, w), np.float32)
        y0, y1 = int(max(0, st["top"] - 5 * S)), int(min(h, st["bot"] + 5 * S))
        G[y0:y1] = np.maximum(G[y0:y1], gx[None, :])
    if G is None:
        return g
    S = float(np.median([st["S"] for st in staves]))
    G = np.maximum(cv2.GaussianBlur(G, (0, 0), S), 1.0)
    out = 255.0 - (255.0 - g.astype(np.float32)) * G
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- strips
def _line_evidence(gray, S, close=0.0):
    """0..1 per pixel: ink that belongs to a horizontal stroke at least ~2
    spaces long (grey-level opening, so faint and blurred lines count). A
    slight vertical blur first: a thin line on a bent or tilted page steps
    from row to row, and each row alone is shorter than the opening.
    close: first bridge gaps up to this many spaces along each row (lines
    that binarizing broke into dashes)."""
    ink = 255 - gray
    sig = max(0.8, 0.12 * S)
    ink = cv2.GaussianBlur(ink, (1, 2 * int(np.ceil(2.5 * sig)) + 1), sigmaX=0, sigmaY=sig)
    if close:
        Lc = max(3, int(round(close * S)))
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (Lc, 1)))
    L = max(3, int(round(2.0 * S)))
    op = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    return op.astype(np.float32) / 255.0


def _strip_profiles(ev, ws, step):
    """Row profiles (H, n) of vertical strips [x, x+ws), every `step` columns."""
    h, w = ev.shape
    cs = np.zeros((h, w + 1), np.float32)
    np.cumsum(ev, axis=1, out=cs[:, 1:])
    xs = list(range(0, max(1, w - ws) + 1, step))
    if xs[-1] + ws < w:
        xs.append(w - ws)
    xs = np.array(xs)
    x1 = np.minimum(xs + ws, w)
    prof = (cs[:, x1] - cs[:, xs]) / (x1 - xs)[None, :]
    return prof, xs + (x1 - xs) / 2.0


def _shifted(Pz, H, off):
    """Rows y + off of P for y = 0..H-1 (linear interpolation; Pz is P with
    zero rows appended, so rows past the end read 0)."""
    i = int(np.floor(off))
    a = np.float32(off - i)
    return Pz[i:i + H] * (1 - a) + Pz[i + 1:i + 1 + H] * a


def _comb(P, s, thr):
    """Five-line comb at spacing s over every row of every strip: (score,
    weakest line) arrays of shape (H, n). score = mean line evidence minus
    mean evidence half way between the lines."""
    H, n = P.shape
    Pz = np.vstack([P, np.zeros((int(np.ceil(4 * s)) + 2, n), P.dtype)])
    lines = np.stack([_shifted(Pz, H, k * s) for k in range(5)])
    mids = np.stack([_shifted(Pz, H, (k + 0.5) * s) for k in range(4)])
    weakest = lines.min(0)
    score = lines.mean(0) - mids.mean(0)
    score[weakest < thr] = 0
    score[weakest < 0.4 * np.median(lines, axis=0)] = 0   # one line under a beam may be far stronger
    return score, weakest


def _candidates(P, S):
    """Staff candidates per strip: list (per strip) of (top, spacing, score)."""
    H, n = P.shape
    Ps = cv2.GaussianBlur(P, (1, 0), sigmaX=0, sigmaY=max(0.5, 0.12 * S)) if H > 3 else P
    ref = float(np.percentile(Ps.max(0), 75)) if n else 0.0
    thr = max(0.03, 0.1 * ref)     # ref: beams and dense chords, often far darker than the lines
    best = np.zeros((H, n), np.float32)
    best_s = np.zeros((H, n), np.float32)
    for s in np.arange(0.65 * S, 1.36 * S, max(0.25, 0.03 * S)):
        sc, _ = _comb(Ps, float(s), thr)
        m = sc > best
        best[m] = sc[m]
        best_s[m] = s
    out = []
    win = max(3, int(round(2.0 * S)))
    mx = cv2.dilate(best, np.ones((2 * win + 1, 1), np.uint8))
    for j in range(n):
        col = best[:, j]
        ys = np.flatnonzero((col > 0) & (col >= mx[:, j]) & (col > thr * 0.5))
        cand = []
        for y in ys:
            if cand and y - cand[-1][0] < 2 * best_s[y, j]:
                if col[y] > cand[-1][2]:
                    cand[-1] = (float(y), float(best_s[y, j]), float(col[y]))
                continue
            cand.append((float(y), float(best_s[y, j]), float(col[y])))
        out.append(cand)
    return out, Ps


def _refine(Ps, j, top, s):
    """Each line's row in strip j near top + k s (sub-pixel peak), then the
    least-squares (top, spacing) of the five."""
    H = Ps.shape[0]
    col = Ps[:, j]
    ys = []
    r = max(1, int(round(0.3 * s)))
    for k in range(5):
        c = int(round(top + k * s))
        a, b = max(1, c - r), min(H - 2, c + r)
        if b < a:
            return None
        i = a + int(np.argmax(col[a:b + 1]))
        d = col[i - 1] - 2 * col[i] + col[i + 1]
        off = 0.5 * (col[i - 1] - col[i + 1]) / d if d < -1e-6 else 0.0
        ys.append(i + float(np.clip(off, -0.5, 0.5)))
    ys = np.array(ys)
    k = np.arange(5)
    sp, t0 = np.polyfit(k, ys, 1)
    if sp <= 0:
        return None
    r = np.abs(ys - (t0 + k * sp))
    if r.max() > 0.15 * sp:
        # one line pulled onto a beam, a ledger line or a notehead: the
        # other four place it
        i = int(np.argmax(r))
        m = k != i
        sp, t0 = np.polyfit(k[m], ys[m], 1)
        if sp <= 0 or np.abs(ys[m] - (t0 + k[m] * sp)).max() > 0.15 * sp:
            return None
        ys = ys.copy()
        ys[i] = t0 + i * sp
    return float(t0), float(sp), ys


def _chain(cands, xc, S):
    """Link strip candidates into tracks (a staff each): a candidate joins the
    track whose last top is within half a space and whose spacing agrees;
    up to two strips may be skipped (a beam, a gap, a text block)."""
    tracks = []      # each: list of (strip index, top, spacing, ys)
    open_ = []
    for j, cand in enumerate(cands):
        used = set()
        nxt = []
        # best match for each open track
        for t in sorted(open_, key=lambda t: -len(t)):
            last_j, top, s, _ = t[-1]
            if j - last_j > 3:
                tracks.append(t)
                continue
            # predict from the track's local slope
            if len(t) >= 2:
                pj, ptop = t[-2][0], t[-2][1]
                slope = (top - ptop) / max(1, (last_j - pj))
                pred = top + slope * (j - last_j)
            else:
                pred = top
            best, bd = None, None
            for i, (ct, cs_, _sc, ys) in enumerate(cand):
                if i in used or abs(cs_ - s) > 0.2 * s:
                    continue
                d = abs(ct - pred)
                if d < 0.5 * s and (bd is None or d < bd):
                    best, bd = i, d
            if best is None:
                nxt.append(t)
                continue
            used.add(best)
            ct, cs_, _sc, ys = cand[best]
            t.append((j, ct, cs_, ys))
            nxt.append(t)
        for i, (ct, cs_, _sc, ys) in enumerate(cand):
            if i not in used:
                nxt.append([(j, ct, cs_, ys)])
        open_ = nxt
    tracks.extend(open_)
    return tracks


def _merge(tracks):
    """Join pieces of one staff (a track broken where a wide dense passage
    hid its lines): a piece starting where another one, continued along its
    slope, arrives, with the same spacing."""
    tracks = sorted(tracks, key=lambda t: t[0][0])
    out = []
    for t in tracks:
        best = None
        for i, u in enumerate(out):
            if u[-1][0] >= t[0][0]:
                continue
            gap = t[0][0] - u[-1][0]
            js = np.array([x[0] for x in u[-6:]], np.float64)
            tops = np.array([x[1] for x in u[-6:]])
            slope = np.polyfit(js, tops, 1)[0] if len(u) >= 3 else 0.0
            pred = u[-1][1] + slope * gap
            s = u[-1][2]
            if abs(t[0][1] - pred) < 0.4 * s and abs(t[0][2] - s) < 0.12 * s:
                d = abs(t[0][1] - pred) + 0.02 * gap * s
                if best is None or d < best[0]:
                    best = (d, i)
        if best is None:
            out.append(list(t))
        else:
            out[best[1]] = out[best[1]] + list(t)
    return out


def _strength(Ps, j, ys):
    H = Ps.shape[0]
    return float(np.mean(Ps[np.clip(np.round(ys).astype(int), 0, H - 1), j]))


def _extend(t, Ps):
    """Follow a track's five lines past its ends, strip by strip, where the
    comb missed them (a line bending away, a dense passage): each step looks
    for the lines where the track's slope puts them, one strip may be skipped."""
    n = Ps.shape[1]
    med = float(np.median([_strength(Ps, j, ys) for j, _, _, ys in t]))
    t = list(t)
    for direction in (1, -1):
        while True:
            end = t[-1] if direction == 1 else t[0]
            ref = t[-2] if direction == 1 else t[1]
            slope = (end[1] - ref[1]) / (end[0] - ref[0])
            got = None
            for gap in (1, 2):
                j = end[0] + direction * gap
                if not 0 <= j < n:
                    break
                pred = end[1] + slope * direction * gap
                f = _refine(Ps, j, pred, end[2])
                if f is None:
                    continue
                top, s, ys = f
                if abs(top - pred) > 0.35 * end[2] or abs(s - end[2]) > 0.12 * end[2]:
                    continue
                if _strength(Ps, j, ys) < 0.4 * med:
                    continue
                got = (j, top, s, ys)
                break
            if got is None:
                break
            if direction == 1:
                t.append(got)
            else:
                t.insert(0, got)
    return t


def _fit_staff(xs, tops, sps, w, S):
    """The five line curves of a staff: its top line as a smooth curve and its
    spacing as a straight line along x (both robust fits of the per-strip
    measurements), line k = top + k spacing. A staff's lines bend together."""
    top = _fit(xs, tops, w, S)
    sp = _fit(xs, sps, w, S, max_deg=1)
    return [np.polyadd(top, k * sp) for k in range(5)]


def _fit(xs, ys, w, S, max_deg=3):
    """Robust smooth curve y(x) through track samples: a polynomial of degree
    up to 3 (fewer samples, lower degree), outliers dropped. Between samples
    far apart (a track with a long gap) a curve of high degree can bulge
    where nothing was seen: the degree is lowered until the curve keeps
    within a space of the samples joined by straight segments. Returns poly."""
    xs, ys = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
    deg = int(min(max_deg, max(0, len(xs) - 2), max(1, (xs.max() - xs.min()) // (8 * S))))
    while True:
        keep = np.ones(len(xs), bool)
        p = np.polyfit(xs, ys, deg)
        for _ in range(3):
            r = np.abs(np.polyval(p, xs) - ys)
            k2 = r < max(0.25 * S, 3 * np.median(r))
            if k2.sum() < deg + 2 or (k2 == keep).all():
                break
            keep = k2
            p = np.polyfit(xs[keep], ys[keep], deg)
        if deg <= 1:
            return p
        o = np.argsort(xs[keep])
        xk, yk = xs[keep][o], ys[keep][o]
        grid = np.linspace(xk[0], xk[-1], 64)
        if np.abs(np.polyval(p, grid) - np.interp(grid, xk, yk)).max() <= S:
            return p
        deg -= 1


def _extent(dark, ev, polys, x_lo, x_hi, S):
    """Horizontal ends of a staff, scanning out from the ends of its track
    (where the comb saw it): a column belongs to the staff while at least
    three of its five lines have ink there (binarized, or a grey ridge for a
    faint line) and at most two of the four spaces between them do (a dark
    page border or footage is ink everywhere). Gaps are bridged: up to 3.5
    spaces to the left (a clef, a key), 1.5 to the right, but no run of
    paper a space long."""
    h, w = dark.shape
    xs = np.arange(w)
    xc = np.clip(xs, x_lo - 2 * S, x_hi + 2 * S)
    curves = [np.polyval(p, xc) for p in polys]
    on = np.zeros(w, np.int32)
    for k, yk in enumerate(curves):
        yy = np.clip(np.round(yk).astype(int), 1, h - 2)
        d = dark[yy, xs] | dark[yy - 1, xs] | dark[yy + 1, xs]
        v = np.maximum(np.maximum(ev[yy, xs], ev[yy - 1, xs]), ev[yy + 1, xs])
        other = curves[k + 1] if k < 4 else curves[k - 1]
        ym = np.clip(np.round(0.5 * (yk + other)).astype(int), 0, h - 1)
        inside = (xs >= x_lo) & (xs <= x_hi)
        level = float(np.median(v[inside])) if inside.any() else 0.0
        ridge = (v >= max(0.02, level / 3)) & (v - ev[ym, xs] >= level / 4) if level > 0 else False
        on += (d | ridge).astype(np.int32)
    gaps = np.zeros(w, np.int32)
    for a, b in zip(curves, curves[1:]):
        ym = np.clip(np.round(0.5 * (a + b)).astype(int), 0, h - 1)
        gaps += dark[ym, xs].astype(np.int32)
    good = (on >= 3) & (gaps <= 2)
    # paper: no line and no space inked (or one of each, noise). A staff's
    # lines never all stop for a space or more beside its own clef and key,
    # so a gap is bridged only while it is not that long a run of paper:
    # the shaded margin of a photographed page, its speckle passing for
    # lines here and there, stays off the staff
    blank = (on <= 1) & (gaps <= 1)
    lo, hi = int(max(0, np.floor(x_lo))), int(min(w - 1, np.ceil(x_hi)))
    inner = np.flatnonzero(good[lo:hi + 1])       # the strips reach past the staff's ends
    if len(inner) == 0:
        return None
    lo, hi = lo + int(inner[0]), lo + int(inner[-1])

    def scan(x, step, max_gap):
        last, run = x, 0
        while 0 <= x + step < w:
            x += step
            run = run + 1 if blank[x] else 0
            if good[x]:
                last = x
            elif abs(x - last) > max_gap or run > S:
                break
        return last
    return scan(lo, -1, 3.5 * S), scan(hi, 1, 1.5 * S) + 1


def _on_paper(dark, polys, x0, x1, lw):
    """A real staff sits on paper: half way between its lines (a blurred line
    is thick when binarized) most columns show paper in at least one of the
    four spaces. Notes, even dense blurred chords, leave a space free here
    and there; video footage, keyboards and stripes are ink in all four."""
    h, w = dark.shape
    xs = np.arange(x0, x1)
    if len(xs) == 0:
        return False
    vals = []
    for a, b in zip(polys, polys[1:]):
        ya, yb = np.polyval(a, xs), np.polyval(b, xs)
        yy = np.clip(np.round(0.5 * (ya + yb)).astype(int), 0, h - 1)
        vals.append(dark[yy, xs])
    vals = np.array(vals, bool)
    return float(vals.mean()) <= 0.6 and float(vals.all(0).mean()) <= 0.25


def _ink(dark, polys, x0, x1, S):
    """The fraction of the five lines' length that is ink after binarizing
    (a pixel above or below the fitted line counts)."""
    h, w = dark.shape
    xs = np.arange(max(0, x0), min(w, x1), max(1, int(S // 2)))
    if len(xs) == 0:
        return 0.0
    hit = []
    for p in polys:
        y = np.round(np.polyval(p, xs)).astype(int)
        ok = (y >= 1) & (y < h - 1)
        x_, y_ = xs[ok], y[ok]
        hit.append(dark[y_ - 1, x_] | dark[y_, x_] | dark[y_ + 1, x_])
    hit = np.concatenate(hit)
    return float(hit.mean()) if hit.size else 0.0


def _contrast(gray, polys, x0, x1, S):
    """How dark the five lines are against the paper between them (grey
    levels): the median over the lines' length of the paper half a space
    away less the darkest pixel on the line."""
    h, w = gray.shape
    xs = np.arange(max(0, x0), min(w, x1), max(1, int(S // 2)))
    d = int(round(S / 2))
    out = []
    for p in polys:
        y = np.round(np.polyval(p, xs)).astype(int)
        ok = (y - d >= 0) & (y + d < h)
        x_, y_ = xs[ok], y[ok]
        if not len(x_):
            continue
        line = np.minimum(np.minimum(gray[y_ - 1, x_], gray[y_, x_]), gray[y_ + 1, x_]).astype(np.float32)
        paper = np.maximum(gray[y_ - d, x_], gray[y_ + d, x_]).astype(np.float32)
        out.append(paper - line)
    return float(np.median(np.concatenate(out))) if out else 0.0


def _thin(dark, polys, x0, x1, lw, S):
    """How much of the ink on the five lines is a vertical run about a line's
    thickness (0..1; 1 if too little ink to judge): high for staff lines,
    low for a fan of beams (five thick strokes, evenly spaced)."""
    h, w = dark.shape
    R = max(3, int(np.ceil(S)))
    xs = np.arange(max(0, x0), min(w, x1), max(1, int(S // 2)))
    if len(xs) == 0:
        return False
    X, Y = [], []
    for p in polys:
        X.append(xs)
        Y.append(np.round(np.polyval(p, xs)).astype(int))
    X, Y = np.concatenate(X), np.concatenate(Y)
    ok = (Y >= R) & (Y < h - R)
    X, Y = X[ok], Y[ok]
    on = dark[Y, X].astype(bool)
    X, Y = X[on], Y[on]
    if len(X) < 10:
        return 1.0                     # too little ink to judge: the comb saw grey lines
    seg = dark[Y[:, None] + np.arange(-R, R + 1)[None, :], X[:, None]].astype(bool)
    up = np.argmin(np.concatenate([seg[:, R::-1], np.zeros((len(X), 1), bool)], 1), 1)
    dn = np.argmin(np.concatenate([seg[:, R:], np.zeros((len(X), 1), bool)], 1), 1)
    run = up + dn - 1
    return float(np.mean(run <= max(2 * lw + 1, lw + 0.3 * S)))


def grey_spacing(gray):
    """Staff spacing from the grey image alone, for when binarizing lost the
    lines (faint, blurred): long horizontal strokes, row profiles of a few
    vertical strips, and the lag where those profiles best match themselves
    shifted (five evenly spaced lines: strongest at one spacing). None if
    nothing periodic stands out."""
    h, w = gray.shape
    if h < 40 or w < 40:
        return None
    ink = cv2.GaussianBlur(255 - gray, (1, 3), sigmaX=0, sigmaY=0.8)
    L = max(9, min(60, w // 40))
    ev = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1))).astype(np.float32)
    ws = max(L, w // 12)
    P, _ = _strip_profiles(ev, ws, ws)
    # thin ridges only (top-hat): beams, noteheads and slow shading go
    P = P - cv2.morphologyEx(P, cv2.MORPH_OPEN, np.ones((7, 1), np.uint8))
    P = P - P.mean(0, keepdims=True)
    lags = np.arange(int(S_MIN), int(min(S_MAX, h // 5)))
    if len(lags) < 3:
        return None
    ac = np.array([float(np.sum(P[:-k] * P[k:])) for k in lags])
    ac0 = float(np.sum(P * P))
    if ac0 <= 0:
        return None
    ac = ac / ac0
    # the first strong peak: a page of staves also matches itself one
    # staff (or one system) down, often a little better than one space down
    peaks = [i for i in range(1, len(ac) - 1) if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1]]
    if not peaks:
        return None
    top = max(ac[i] for i in peaks)
    if top < 0.1:
        return None
    i = next(i for i in peaks if ac[i] >= 0.6 * top)
    a, b, c = ac[i - 1], ac[i], ac[i + 1]     # sub-pixel peak
    d = a - 2 * b + c
    off = 0.5 * (a - c) / d if d < 0 else 0.0
    return float(lags[i] + np.clip(off, -0.5, 0.5))


def find_staves(gray, dark=None, S=None):
    """Staves of a page (uint8 gray, ink dark) as tracks. Each staff is a dict
    like staves.find_staves gives ("ys" at its middle, "top", "bot", "S",
    "lw", "x0", "x1") plus "polys" (each line's y(x) polynomial) and "lines"
    ([(xs, ys)] samples of each line, strip by strip). Without a given
    spacing, the page's own is measured twice: from vertical runs of ink and
    from the grey image; where they differ (lines lost or split in two by
    binarizing), the one that finds more staves wins."""
    from . import staves as staves_
    if dark is None:
        dark = staves_.binarize(gray)
    if S is not None:
        return _find(gray, dark, S, None)
    S, lw = spacing(dark)
    Sg = grey_spacing(gray)
    tries = [x for x in (S, Sg) if x is not None]
    if len(tries) == 2 and abs(Sg - S) < 0.1 * S:
        tries = [S]
    best, s_best = [], None

    def key(found):     # staves found (pieces of one counting once), whole, wide
        return rows(found, 2.5), -len(found), sum(t["x1"] - t["x0"] for t in found)
    for s_try in tries:
        found = _find(gray, dark, s_try, lw)
        if key(found) > key(best):
            best, s_best = found, s_try
    if not best:
        # every staff's lines broken into dashes (a 1-bit scan of a
        # thin-lined print): no staff of the first look can call for the
        # second, so the page is read with the gaps bridged
        for s_try in tries:
            found = _find(gray, dark, s_try, lw, close=1.0)
            if key(found) > key(best):
                best, s_best = found, s_try
        return best
    if min(t["ink"] for t in best) < BROKEN:
        best = _rescue_broken(gray, dark, s_best, lw, best)
    return best


def rows(staves, tol=0.5):
    """How many staves the tracks are: pieces side by side at one height
    (their middles, or the next one starting where the line of an earlier
    one would run, within tol spaces) count once. With tol 0.5 they are
    one staff whose lines were lost between them (a smear or a stain on the
    scan); with 2.5 also a piece locked one line off where a staff is
    crowded (beams, ledger lines): staves side by side never overlap."""
    seen = []
    for t in sorted(staves, key=lambda t: t["x0"]):
        x = t["span"][0]
        if not any(t["x0"] >= u["x1"] - 2 * u["S"] and
                   (abs(u["top"] - t["top"]) < tol * u["S"] or
                    abs(np.polyval(u["polys"][0], np.clip(x, *u["span"])) - np.polyval(t["polys"][0], x))
                    < tol * u["S"])
                   for u in seen):
            seen.append(t)
    return len(seen)


BROKEN = 0.8     # a staff with less of its lines inked: lines broken into dashes
SHOW_THROUGH = 0.3   # lines inked less than this of a neighbour's, and
PALE = 0.5           # paler than this: the back page's staves through thin paper


def _rescue_broken(gray, dark, S, lw, found):
    """Where binarizing (a 1-bit scan, a thin-lined print) broke staff lines
    into dashes shorter than the line evidence's opening, some staves leave
    no evidence. Look again with the gaps along each row bridged, and add the
    staves found only so (with the page's spacing) where no staff is yet;
    the first reading's staves stay as they are (bridging also joins dense
    notes and beams into strokes, which can pull a found staff off)."""
    s_ref = float(np.median([t["S"] for t in found]))
    out = list(found)
    for t in _find(gray, dark, S, lw, close=1.0):
        if abs(t["S"] / s_ref - 1) > 0.15:
            continue
        if any(t["top"] < k["bot"] + 1.6 * t["S"] and k["top"] < t["bot"] + 1.6 * t["S"]
               and min(t["x1"], k["x1"]) > max(t["x0"], k["x0"]) for k in out):
            continue
        out.append(t)
    return sorted(out, key=lambda t: t["top"])


def _find(gray, dark, S, lw, close=0.0):
    h, w = gray.shape
    if lw is None:
        lw = max(1, int(round(0.1 * S)))
    ev = _line_evidence(gray, S, close)
    ws = max(8, int(round(4.0 * S)))
    step = max(4, ws // 2)
    P, xc = _strip_profiles(ev, ws, step)
    # minus the strip's own background (grey paper, a shadow, a dense
    # passage): what is left are the thin ridges of the lines
    k = max(3, int(round(0.75 * S)) | 1)
    P = np.maximum(P - cv2.morphologyEx(P, cv2.MORPH_OPEN, np.ones((k, 1), np.uint8)), 0)
    cands, Ps = _candidates(P, S)
    refined = []
    for j, cand in enumerate(cands):
        r = []
        for top, s, sc in cand:
            f = _refine(Ps, j, top, s)
            if f is not None:
                r.append((f[0], f[1], sc, f[2]))
        refined.append(r)
    tracks = _merge([_extend(t, Ps) if len(t) >= 2 else t for t in _chain(refined, xc, S)])

    def staff(t):
        if len(t) < 3:
            return None
        js = np.array([x[0] for x in t])
        xs = xc[js]
        if xs.max() - xs.min() < 6 * S:
            return None
        s_med = float(np.median([x[2] for x in t]))
        ys5 = np.array([x[3] for x in t])           # (n, 5)
        polys = _fit_staff(xs, [x[1] for x in t], [x[2] for x in t], w, s_med)
        ext = _extent(dark, ev, polys, xs.min(), xs.max(), s_med)
        if ext is None:
            return None
        x0, x1 = ext
        if x1 - x0 <= 10 * s_med:
            return None
        if not _on_paper(dark, polys, x0, x1, lw):
            return None
        xm = 0.5 * (x0 + x1)
        ys = [float(np.polyval(p, np.clip(xm, xs.min(), xs.max()))) for p in polys]
        weight = sum(_strength(Ps, j, ys_) for j, _, _, ys_ in t)
        return {"ys": ys, "top": ys[0], "bot": ys[4], "S": float(np.mean(np.diff(ys))),
                "lw": int(lw), "x0": int(x0), "x1": int(x1), "polys": polys,
                "lines": [(xs, ys5[:, k]) for k in range(5)], "span": (float(xs.min()), float(xs.max())),
                "weight": weight, "thin": _thin(dark, polys, x0, x1, lw, s_med),
                "ink": _ink(dark, polys, x0, x1, s_med),
                "contrast": _contrast(gray, polys, x0, x1, s_med), "track": t}
    out = [st for st in map(staff, tracks) if st is not None]
    # one staff in two pieces side by side (where _merge could not tell; a
    # glare spot or a fold took the lines between): the same spacing, no
    # columns in common, and the same height, give or take how much the
    # page's lines rise or fall from one piece to the other (a curled or
    # tilted page bends its staves alike: _drift)
    out.sort(key=lambda s: s["x0"])
    s_page = float(np.median([s["S"] for s in out])) if out else S
    i = 0
    while i < len(out):
        a = out[i]
        for j in range(i + 1, len(out)):
            b = out[j]
            xa, xb = a["span"][1], b["span"][0]
            # (the same spacing: alike, or each near the page's, which pieces
            # of a staff crowded with beams and ledger lines measure apart)
            alike = abs(b["S"] / a["S"] - 1) < 0.1 or max(abs(x["S"] / s_page - 1) for x in (a, b)) < 0.1
            if b["x0"] >= a["x1"] - 2 * a["S"] and alike \
                    and abs(np.polyval(b["polys"][0], xb) - np.polyval(a["polys"][0], xa)
                            - _drift(out, a, b, xa, xb)) < 0.5 * a["S"]:
                ab = staff(sorted([x for x in a["track"] if x[0] < b["track"][0][0]] + b["track"], key=lambda x: x[0]))
                if ab is not None:
                    out[i] = ab
                    del out[j]
                    break
        else:
            i += 1
    # a short track with thick lines or another spacing than the page's
    # staves: a fan of beams, not a staff (a short real staff, such as a
    # last line, has the page's thin lines and spacing)
    if out:
        wide = max(s["x1"] - s["x0"] for s in out)
        s_ref = float(np.median([s["S"] for s in out if s["x1"] - s["x0"] >= 0.6 * wide]))
        out = [s for s in out if s["x1"] - s["x0"] >= 0.6 * wide
               or (s["thin"] >= 0.35 and abs(s["S"] / s_ref - 1) <= 0.12)]
    # a staff whose lines binarizing drops where it keeps the staves next to
    # it, and far paler than theirs: the back page's staves showing through
    # thin paper, between the page's own. (Next to it, not page-wide: on a
    # faint page binarizing drops every staff's lines, and on a photo the
    # lines fade from one end of the page to the other; those stay.)
    if out:
        out.sort(key=lambda s: s["top"])
        keep = []
        for i, s in enumerate(out):
            near = [o for o in (_next_to(out, i, -1), _next_to(out, i, 1)) if o is not None]
            if near and s["ink"] < SHOW_THROUGH * max(o["ink"] for o in near) \
                    and s["contrast"] < PALE * max(o["contrast"] for o in near):
                continue
            keep.append(s)
        out = keep
    # tracks that overlap or nearly touch (one staff found twice; a staff
    # found offset onto its ledger lines; a stack of ledger lines, which
    # continues the staff's own grid a space or two above or below it): the
    # one with the most line evidence along it wins. Two real staves are
    # always more than a space and a half apart, measured in the columns
    # both cover (a curled page bends a staff spaces up or down from its
    # middle, where its top and bottom are given)
    out.sort(key=lambda s: -s["weight"])
    keep = []
    for s in out:
        if any(_overlap(s, k, 1.6 * s["S"]) for k in keep):
            continue
        keep.append(s)
    keep.sort(key=lambda s: s["top"])
    return keep


def _overlap(s, k, gap):
    """Do tracks s and k share columns and, in the middle of those, lie
    closer than gap (their lines' top and bottom there, from their fits)?"""
    a, b = max(s["x0"], k["x0"]), min(s["x1"], k["x1"])
    if b <= a:
        return False
    x = 0.5 * (a + b)

    def ends(t):
        xx = float(np.clip(x, *t["span"]))
        return float(np.polyval(t["polys"][0], xx)), float(np.polyval(t["polys"][-1], xx))
    (st, sb), (kt, kb) = ends(s), ends(k)
    return st < kb + gap and kt < sb + gap


def _drift(staves, a, b, xa, xb):
    """How far the page's lines rise or fall from column xa to column xb
    beside staff pieces a and b: along the nearest other staff (within 30
    spaces) whose lines run through both columns; 0 with none."""
    ya = np.polyval(a["polys"][0], xa)
    best = None
    for o in staves:
        if o is a or o is b or o["span"][0] > xa or o["span"][1] < xb:
            continue
        d = abs(float(np.polyval(o["polys"][0], xa)) - ya)
        if d < 30 * a["S"] and (best is None or d < best[0]):
            best = (d, o)
    if best is None:
        return 0.0
    p = best[1]["polys"][0]
    return float(np.polyval(p, xb) - np.polyval(p, xa))


def _next_to(staves, i, step):
    """The nearest staff above (step -1) or below (+1) staves[i] (sorted by
    top) that shares some of its width, or None."""
    s, j = staves[i], i + step
    while 0 <= j < len(staves):
        o = staves[j]
        if min(o["x1"], s["x1"]) > max(o["x0"], s["x0"]):
            return o
        j += step
    return None


def bow(staff):
    """Peak-to-peak deviation of a staff's lines from straight and level, in
    spaces, over the staff's extent (0 for a straight, level staff)."""
    xs = np.linspace(staff["x0"], staff["x1"], 32)
    lo, hi = staff["span"]
    worst = 0.0
    for k, p in enumerate(staff["polys"]):
        y = np.polyval(p, np.clip(xs, lo, hi))
        worst = max(worst, float(y.max() - y.min()))
    return worst / staff["S"]


# ---------------------------------------------------------------- warp
class StaffWarp:
    """Straightens every staff line found: each line's curve is moved to one
    row (its height at the staff's middle), rows between lines and between
    staves are interpolated, rows above the first and below the last staff
    move with them. Vertical displacement only. .maps as staves.Dewarp has
    them (None: nothing found)."""

    def __init__(self, staves, shape, step=4):
        h, w = shape
        self.maps = None
        if not staves:
            return
        xs = np.arange(0, w + step, step, dtype=np.float64)
        targets, curves = [], []
        for st in staves:
            lo, hi = st["span"]
            for p, yt in zip(st["polys"], st["ys"]):
                curves.append(np.polyval(p, np.clip(xs, lo, hi)))
                targets.append(yt)
        targets = np.array(targets)
        order = np.argsort(targets)
        targets, curves = targets[order], np.stack(curves)[order]
        # keep targets strictly increasing (lines of touching staves)
        keep = np.concatenate([[True], np.diff(targets) > 0.5])
        targets, curves = targets[keep], curves[keep]
        Y = np.arange(h, dtype=np.float64)
        dy = np.empty((h, len(xs)), np.float32)
        for i in range(len(xs)):
            dy[:, i] = np.interp(Y, targets, curves[:, i] - targets)
        dy = cv2.resize(dy, (len(xs) * step, h), interpolation=cv2.INTER_LINEAR)[:, :w]
        X, Yg = np.meshgrid(np.arange(w, dtype=np.float32), Y.astype(np.float32))
        self.maps = (X, Yg + dy)

    def apply(self, gray):
        if self.maps is None:
            return gray
        return cv2.remap(gray, self.maps[0], self.maps[1], cv2.INTER_LINEAR, borderValue=255)
