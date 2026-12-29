"""Truth that follows the picture through a geometric warp.

A page is rendered (render.py), turned into a photo whose every pixel knows
the page pixel it shows (camera.py), and read by the reader's own page step
(primavista.pages.prepare_page: light, skew, curl, scale, system crops).
This module replays that page step's geometry on coordinate images, so each
system crop gets a map crop pixel -> page pixel; inverts it for points; and
moves a page-coordinate truth record (render.build_gt) into the crop.

    cap = run_pipeline(photo, n_staves)     # Page + crop -> photo maps
    PX, PY = crop_to_page(cap, k, mapx, mapy)
    fwd = Forward(PX, PY)                   # page points -> crop points
    gt2 = warp_gt(gt_page, fwd, W, H)
    mask2 = warp_mask(page_mask, PX, PY)

Coordinates: maps hold pixel-index coordinates (cv2.remap's); truth records
hold continuous ones (pixel k covers [k, k+1)), so +-0.5 at the edges.
"""
import math

import cv2
import numpy as np

BAD = -1e5        # coordinate-map value outside the source


# ---------------------------------------------------------------- the page step, replayed
class Capture:
    """prepare_page's result plus what its geometry did to the full-size page."""

    def __init__(self):
        self.warp = None
        self.small_shape = None
        self.page = None


def run_pipeline(photo, n_staves):
    """primavista.pages.prepare_page on the photo, recording the curl warp it
    applied (the only step whose parameters the Page does not keep)."""
    from primavista import pages
    cap = Capture()
    orig = pages._warp_like

    def spy(img, warp, small_shape):
        cap.warp, cap.small_shape = warp, small_shape
        return orig(img, warp, small_shape)
    pages._warp_like = spy
    try:
        cap.page = pages.prepare_page(pages.PageSource("photo", photo), n_staves)
    finally:
        pages._warp_like = orig
    cap.native_shape = photo.shape
    return cap


def _rotate_map(m, angle):
    """pages.rotate's geometry on a coordinate map (outside: BAD)."""
    h, w = m.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(round(h * s + w * c)), int(round(h * c + w * s))
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(m, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=BAD)


def _warp_like_map(m, warp, small_shape):
    """pages._warp_like on a coordinate map."""
    hs, ws = small_shape
    dy = warp.maps[1] - np.arange(hs, dtype=np.float32)[:, None]
    H, W = m.shape
    dyb = cv2.resize(dy, (W, H), interpolation=cv2.INTER_LINEAR) * (H / hs)
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(m, X, Y + dyb, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=BAD)


def page_maps(cap):
    """(MX, MY): for every pixel of cap.page.img, the photo pixel it shows."""
    from primavista import pages
    h, w = cap.native_shape
    pg = cap.page
    MX, MY = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    if pg.scale != 1.0:
        MX, MY = pages._resize(MX, pg.scale), pages._resize(MY, pg.scale)
    if pg.angle:
        MX, MY = _rotate_map(MX, pg.angle), _rotate_map(MY, pg.angle)
    if cap.warp is not None:
        MX, MY = _warp_like_map(MX, cap.warp, cap.small_shape), _warp_like_map(MY, cap.warp, cap.small_shape)
    if MX.shape != pg.img.shape:
        raise AssertionError(f"replayed page geometry {MX.shape} != page {pg.img.shape}")
    return MX, MY


def crop_to_page(MX, MY, box, mapx, mapy):
    """Crop (y0, y1, x0, x1) of the page image -> (PX, PY): the rendered-page
    pixel each crop pixel shows (NaN where it shows nothing of the photo)."""
    y0, y1, x0, x1 = box
    cx, cy = MX[y0:y1, x0:x1], MY[y0:y1, x0:x1]
    bad = (cx < -1) | (cy < -1)
    PX = cv2.remap(mapx, cx, cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    PY = cv2.remap(mapy, cx, cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    PX[bad] = np.nan
    PY[bad] = np.nan
    return PX, PY


# ---------------------------------------------------------------- inverse
class Forward:
    """Page points -> crop points, by inverting the dense crop -> page map
    (PX, PY) with Newton steps from an affine first guess. Continuous
    coordinates in and out."""

    def __init__(self, PX, PY):
        self.PX, self.PY = PX.astype(np.float32), PY.astype(np.float32)
        h, w = PX.shape
        self.h, self.w = h, w
        ok = np.isfinite(PX) & np.isfinite(PY)
        if ok.sum() < 100:
            raise ValueError("crop maps to nothing")
        vs, us = np.nonzero(ok)
        sel = np.linspace(0, len(us) - 1, min(len(us), 4000)).astype(int)
        A = np.stack([us[sel], vs[sel], np.ones(len(sel))], 1).astype(np.float64)
        bx = np.linalg.lstsq(A, PX[vs[sel], us[sel]].astype(np.float64), rcond=None)[0]
        by = np.linalg.lstsq(A, PY[vs[sel], us[sel]].astype(np.float64), rcond=None)[0]
        self.aff = np.array([bx, by])                    # page = aff @ [u, v, 1]
        self.aff_inv = np.linalg.inv(np.vstack([self.aff, [0, 0, 1]]))[:2]
        # fill the holes (crop pixels showing nothing of the photo) with the
        # affine map plus the residual of the nearest valid pixel: continuous
        # at the border and never flat, so Newton steps work there too
        if not ok.all():
            from scipy import ndimage
            iv, iu = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
            U, V = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            for M, b in ((self.PX, bx), (self.PY, by)):
                aff = (b[0] * U + b[1] * V + b[2]).astype(np.float32)
                R = np.where(ok, M - aff, 0).astype(np.float32)
                M[:] = np.where(ok, M, aff + R[iv, iu])
        # first guesses: the nearest crop pixel on a coarse grid (a curled
        # page is far from affine)
        from scipy.spatial import cKDTree
        st = 3
        gv, gu = np.mgrid[0:h:st, 0:w:st]
        P = np.stack([self.PX[gv, gu], self.PY[gv, gu]], -1).reshape(-1, 2)
        keep = ok[gv, gu].ravel()
        self.tree = cKDTree(P[keep])
        self.grid = np.stack([gu, gv], -1).reshape(-1, 2)[keep].astype(np.float64)
        self.gxu = np.gradient(self.PX, axis=1)
        self.gxv = np.gradient(self.PX, axis=0)
        self.gyu = np.gradient(self.PY, axis=1)
        self.gyv = np.gradient(self.PY, axis=0)
        self.ok = ok

    def valid(self, x, y):
        """Does the crop point (continuous coords) show the photo?"""
        u, v = int(np.floor(x)), int(np.floor(y))
        return 0 <= u < self.w and 0 <= v < self.h and bool(self.ok[v, u])

    def _sample(self, A, u, v):
        return cv2.remap(A, u.astype(np.float32).reshape(-1, 1), v.astype(np.float32).reshape(-1, 1),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()

    def __call__(self, pts):
        """pts (n, 2) continuous page coordinates -> (n, 2) continuous crop
        coordinates, and (n,) residual in page px (large = not converged)."""
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if not len(pts):
            return pts.copy(), np.zeros(0)
        fin = np.isfinite(pts).all(1)
        pts = np.where(fin[:, None], pts, 0.0)
        px, py = pts[:, 0] - 0.5, pts[:, 1] - 0.5
        uv = self.aff_inv @ np.stack([px, py, np.ones(len(px))])
        u, v = uv[0], uv[1]
        d, idx = self.tree.query(np.stack([px, py], 1))
        near = d < 12.0                  # inside the crop (or at its edge): the grid's guess
        u = np.where(near, self.grid[idx, 0], u)
        v = np.where(near, self.grid[idx, 1], v)
        for _ in range(12):
            uc, vc = np.clip(u, 0, self.w - 1), np.clip(v, 0, self.h - 1)
            qx = self._sample(self.PX, uc, vc) + (u - uc) * self._sample(self.gxu, uc, vc) \
                + (v - vc) * self._sample(self.gxv, uc, vc)
            qy = self._sample(self.PY, uc, vc) + (u - uc) * self._sample(self.gyu, uc, vc) \
                + (v - vc) * self._sample(self.gyv, uc, vc)
            a, b = self._sample(self.gxu, uc, vc), self._sample(self.gxv, uc, vc)
            c, d = self._sample(self.gyu, uc, vc), self._sample(self.gyv, uc, vc)
            det = a * d - b * c
            det = np.where(np.abs(det) < 1e-6, 1e-6, det)
            ex, ey = px - qx, py - qy
            du = (d * ex - b * ey) / det
            dv = (-c * ex + a * ey) / det
            u, v = u + np.clip(du, -200, 200), v + np.clip(dv, -200, 200)
        uc, vc = np.clip(u, 0, self.w - 1), np.clip(v, 0, self.h - 1)
        qx = self._sample(self.PX, uc, vc) + (u - uc) * self._sample(self.gxu, uc, vc) \
            + (v - vc) * self._sample(self.gxv, uc, vc)
        qy = self._sample(self.PY, uc, vc) + (u - uc) * self._sample(self.gyu, uc, vc) \
            + (v - vc) * self._sample(self.gyv, uc, vc)
        res = np.where(fin, np.hypot(px - qx, py - qy), np.inf)
        return np.stack([u + 0.5, v + 0.5], 1), res


# ---------------------------------------------------------------- masks
def warp_mask(m16, PX, PY, cover=0.4):
    """Page mask (uint16 bits) -> crop mask: every bit plane sampled at the
    crop's page coordinates, on where >= cover of it."""
    h, w = PX.shape
    out = np.zeros((h, w), np.uint16)
    bad = ~(np.isfinite(PX) & np.isfinite(PY))
    if bad.all():
        return out
    # only the part of the page the crop sees
    H, W = m16.shape
    x0 = int(np.clip(np.floor(PX[~bad].min()) - 2, 0, W))
    x1 = int(np.clip(np.ceil(PX[~bad].max()) + 3, 0, W))
    y0 = int(np.clip(np.floor(PY[~bad].min()) - 2, 0, H))
    y1 = int(np.clip(np.ceil(PY[~bad].max()) + 3, 0, H))
    m16 = m16[y0:y1, x0:x1]
    px = np.where(bad, -10, PX - x0).astype(np.float32)
    py = np.where(bad, -10, PY - y0).astype(np.float32)
    present = int(np.bitwise_or.reduce(m16, axis=None)) if m16.size else 0
    thr = cover * 255.0
    for b in range(16):
        if not (present >> b) & 1:
            continue
        plane = (((m16 >> np.uint16(b)) & np.uint16(1)) * 255).astype(np.uint8)
        r = cv2.remap(plane, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[r >= thr] |= np.uint16(1 << b)
    return out


# ---------------------------------------------------------------- truth
def _r(v, nd=2):
    return None if v is None else round(float(v), nd)


def _box_pts(b):
    x0, y0, x1, y1 = b
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    return [(x0, y0), (xm, y0), (x1, y0), (x1, ym), (x1, y1), (xm, y1), (x0, y1), (x0, ym)]


class _Mapper:
    """Batched point mapping: collect points, map them once, read back."""

    def __init__(self, fwd):
        self.fwd = fwd
        self.pts = []

    def add(self, pts):
        i = len(self.pts)
        self.pts.extend(pts)
        return i, len(pts)

    def run(self):
        out, res = self.fwd(np.array(self.pts, np.float64).reshape(-1, 2))
        self.out, self.res = out, res

    def get(self, h):
        i, n = h
        return self.out[i:i + n], self.res[i:i + n]


def warp_gt(gt, fwd, W, H, max_res=1.0):
    """A page-coordinate truth record (render.build_gt with an identity cut)
    -> the same truth in a crop of size (H, W). Objects outside the crop are
    dropped, objects cut by its edge get their visible box and fraction
    ("clipped"). Returns (gt, stats)."""
    mp = _Mapper(fwd)
    st = {"objects_in": 0, "objects_kept": 0, "unconverged": 0}
    hs = {}
    # staves: points along each line
    for k, s in enumerate(gt["staves"]):
        xs = np.linspace(s["x0"], s["x1"], int(np.clip((s["x1"] - s["x0"]) / 20, 9, 400)))   # every ~space
        hs[("staff", k)] = [mp.add([(x, y) for x in xs]) if y is not None else None for y in s["lines"]]
    for i, o in enumerate(gt["objects"]):
        hs[("obj", i)] = (mp.add(_box_pts(o["bbox"])), mp.add([o["c"]]))
    for key in ("stems", "barlines"):
        for i, s in enumerate(gt[key]):
            hs[(key, i)] = mp.add([(s["x"], s["y0"]), (s["x"], s["y1"])])
    for i, b in enumerate(gt["beams"]):
        hs[("beams", i)] = mp.add(b["poly"])
    for i, l in enumerate(gt["ledgers"]):
        hs[("ledgers", i)] = mp.add([(l["x0"], l["y"]), (l["x1"], l["y"])])
    for key in ("ties", "slurs"):
        for i, t in enumerate(gt[key]):
            pts = [p for p in (t["p0"], t["p1"]) if p]
            hs[(key, i)] = (mp.add(_box_pts(t["bbox"])), mp.add(pts))
    for key in ("tuplet_brackets", "ottava_lines", "ending_brackets"):
        for i, t in enumerate(gt[key]):
            hs[(key, i)] = mp.add(t["pts"])
    # x ranges (measures, key / time signatures, ottavas, endings) at the
    # height of their staff's middle line (staff 0 when none)
    mids = []
    for s in gt["staves"]:
        ys = [y for y in s["lines"] if y is not None]
        mids.append(float(np.mean(ys)) if ys else None)
    sys_mid = float(np.mean([m for m in mids if m is not None])) if any(m is not None for m in mids) else 0.0

    def ymid(staff):
        if staff is not None and 0 <= staff < len(mids) and mids[staff] is not None:
            return mids[staff]
        return sys_mid
    for i, m in enumerate(gt["measures"]):
        hs[("measures", i)] = mp.add([(m["x0"], sys_mid), (m["x1"], sys_mid)]) if m.get("x0") is not None else None
    for key in ("keysigs", "timesigs"):
        for i, k_ in enumerate(gt[key]):
            hs[(key, i)] = mp.add([(k_["x0"], ymid(k_.get("staff"))), (k_["x1"], ymid(k_.get("staff")))])
    for i, o in enumerate(gt["ottavas"]):
        hs[("ottavas", i)] = mp.add([(o["x0"], ymid(o.get("staff"))), (o["x1"], ymid(o.get("staff")))])
    for i, e in enumerate(gt["endings"]):
        hs[("endings", i)] = mp.add([(e["x0"], sys_mid), (e["x1"], sys_mid)])
    mp.run()

    def inside_x(x):
        return 0 <= x <= W

    out = dict(gt)
    # staves
    staves = []
    bows, tilts, spac = [], [], []
    for k, s in enumerate(gt["staves"]):
        lines, x0s, x1s, ys5 = [], [], [], []
        for h in hs[("staff", k)]:
            if h is None:
                lines.append(None)
                continue
            p, res = mp.get(h)
            # only points the crop shows and the inverse found: a staff
            # running past the photo's edge must not bend the statistics
            ok = (res <= max_res) & (p[:, 0] >= 0) & (p[:, 0] <= W) & (p[:, 1] >= 0) & (p[:, 1] <= H)
            ok &= fwd.ok[np.clip(np.floor(p[:, 1]).astype(int), 0, H - 1),
                         np.clip(np.floor(p[:, 0]).astype(int), 0, W - 1)]
            if ok.sum() < 3:
                lines.append(None)
                continue
            q = p[ok]
            ys5.append(np.where(ok, p[:, 1], np.nan))
            fit = np.polyfit(q[:, 0], q[:, 1], 1)
            bows.append(float(np.ptp(q[:, 1] - np.polyval(fit, q[:, 0]))))
            tilts.append(float(abs(fit[0]) * (q[-1, 0] - q[0, 0])))
            lines.append(_r(np.median(q[:, 1])))
            x0s.append(q[0, 0])
            x1s.append(q[-1, 0])
        if len(ys5) == 5:
            d = (ys5[4] - ys5[0]) / 4.0
            if np.isfinite(d).any():
                spac.append(float(np.nanmean(d)))
        rec = dict(s, lines=lines, x0=_r(max(0.0, np.median(x0s))) if x0s else s["x0"],
                   x1=_r(min(float(W), np.median(x1s))) if x1s else s["x1"])
        staves.append(rec)
    out["staves"] = staves
    S = float(np.mean(spac)) if spac else 20.0
    st["S"] = round(S, 3)
    st["bow"] = round(max(bows) / S, 3) if bows else None        # spaces
    st["tilt"] = round(max(tilts) / S, 3) if tilts else None     # spaces across the staff
    # objects
    objs, by_owner = [], {}
    st["objects_in"] = len(gt["objects"])
    for i, o in enumerate(gt["objects"]):
        hb, hc = hs[("obj", i)]
        p, res = mp.get(hb)
        x0, y0 = p[:, 0].min(), p[:, 1].min()
        x1, y1 = p[:, 0].max(), p[:, 1].max()
        area = max(1e-6, (x1 - x0) * (y1 - y0))
        cx0, cy0, cx1, cy1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        c, rc = mp.get(hc)
        c, rc = c[0], rc[0]
        if res.max() > max_res:
            # a box we cannot place: harmless where the crop shows nothing
            # of the photo, fatal for the crop where it would be seen
            if rc <= max_res and fwd.valid(c[0], c[1]):
                st["unconverged"] += 1
            continue
        if not fwd.valid((cx0 + cx1) / 2, (cy0 + cy1) / 2):
            continue            # in the padding around the photo: not drawn, not labelled
        frac = (cx1 - cx0) * (cy1 - cy0) / area * float(o.get("clipped", 1.0))
        rec = dict(o, bbox=[_r(cx0), _r(cy0), _r(cx1), _r(cy1)],
                   c=[_r((cx0 + cx1) / 2), _r((cy0 + cy1) / 2)])
        rec.pop("clipped", None)
        if frac < 0.98:
            rec["clipped"] = round(frac, 3)
        else:
            # whole: the mapped centre of the glyph box, not of its hull
            rec["c"] = [_r(c[0]), _r(c[1])]
        objs.append(rec)
        if rec.get("owner") and not rec.get("foreign"):
            by_owner.setdefault(rec["owner"], []).append(rec)
    st["objects_kept"] = len(objs)
    out["objects"] = objs
    # stems, barlines
    for key in ("stems", "barlines"):
        L = []
        for i, s in enumerate(gt[key]):
            p, res = mp.get(hs[(key, i)])
            x = float(p[:, 0].mean())
            a, b = sorted((float(np.clip(p[0, 1], 0, H)), float(np.clip(p[1, 1], 0, H))))
            if not inside_x(x) or b - a <= 0.5 or res.max() > max_res:
                continue
            L.append(dict(s, x=_r(x), y0=_r(a), y1=_r(b)))
        out[key] = L
    B = []
    for i, b in enumerate(gt["beams"]):
        p, res = mp.get(hs[("beams", i)])
        if p[:, 0].max() < 0 or p[:, 0].min() > W or p[:, 1].max() < 0 or p[:, 1].min() > H:
            continue
        B.append(dict(b, poly=[[_r(x), _r(y)] for x, y in p]))
    out["beams"] = B
    L = []
    for i, l in enumerate(gt["ledgers"]):
        p, res = mp.get(hs[("ledgers", i)])
        y = float(p[:, 1].mean())
        if not (0 <= y <= H) or p[:, 0].max() < 0 or p[:, 0].min() > W:
            continue
        L.append(dict(l, x0=_r(p[0, 0]), x1=_r(p[1, 0]), y=_r(y)))
    out["ledgers"] = L
    for key in ("ties", "slurs"):
        L = []
        for i, t in enumerate(gt[key]):
            hb, hp = hs[(key, i)]
            p, _ = mp.get(hb)
            x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
            cx0, cy0, cx1, cy1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            q, _ = mp.get(hp)
            ends, j = [], 0
            for e in (t["p0"], t["p1"]):
                if e:
                    pt = q[j]
                    j += 1
                    ends.append([_r(pt[0]), _r(pt[1])] if (0 <= pt[0] <= W and 0 <= pt[1] <= H) else None)
                else:
                    ends.append(None)
            L.append(dict(t, p0=ends[0], p1=ends[1], bbox=[_r(cx0), _r(cy0), _r(cx1), _r(cy1)]))
        out[key] = L
    for key in ("tuplet_brackets", "ottava_lines", "ending_brackets"):
        L = []
        for i, t in enumerate(gt[key]):
            p, _ = mp.get(hs[(key, i)])
            keep = [(x, y) for x, y in p if 0 <= x <= W and 0 <= y <= H]
            if len(keep) >= 2:
                L.append(dict(t, pts=[[_r(x), _r(y)] for x, y in keep]))
        out[key] = L
    M = []
    for i, m in enumerate(gt["measures"]):
        h = hs[("measures", i)]
        if h is None:
            M.append(m)
            continue
        p, _ = mp.get(h)
        M.append(dict(m, x0=_r(p[0, 0]), x1=_r(p[1, 0])))
    out["measures"] = M
    for key in ("keysigs", "timesigs", "ottavas", "endings"):
        L = []
        for i, k_ in enumerate(gt[key]):
            p, _ = mp.get(hs[(key, i)])
            L.append(dict(k_, x0=_r(p[0, 0]), x1=_r(p[1, 0])))
        out[key] = L
    # notes / rests / clefs follow their objects
    heads = {}
    for o in objs:
        if o["name"].startswith("notehead_") and not o.get("foreign") and o.get("owner"):
            heads[o["owner"]] = o
    notes = []
    for n in gt["notes"]:
        h = heads.get(n["id"])
        rec = dict(n, head=h["bbox"] if h else None, head_cls=h["cls"] if h else None,
                   visible=bool(h) and not h.get("clipped"))
        rec["band_shift"] = 0
        if not h:
            rec["stem_dir"] = n.get("stem_dir") if n.get("head") else None
        notes.append(rec)
    out["notes"] = notes
    rests = []
    for r in gt["rests"]:
        o = None
        for cand in by_owner.get(r["id"], []):
            if cand["name"].startswith("rest_"):
                o = cand
        rests.append(dict(r, bbox=o["bbox"] if o else None))
    out["rests"] = rests
    # clefs: the page record's, in order, matched by class and staff
    pool = list(gt["clefs"])
    clefs = []
    for o in objs:
        if not o["name"].startswith("clef_") or o.get("foreign"):
            continue
        meas = None
        for c in pool:
            if c["name"] == o["name"] and c["staff"] == o.get("staff"):
                meas = c.get("measure")
                pool.remove(c)
                break
        clefs.append({"staff": o.get("staff"), "bbox": o["bbox"], "name": o["name"],
                      "change": bool(o.get("change")), "measure": meas})
    out["clefs"] = clefs
    out["size"] = [H, W]
    return out, st
