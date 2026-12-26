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


def group_systems(staves, per_system):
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
