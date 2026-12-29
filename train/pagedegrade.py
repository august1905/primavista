"""Page-level degradations of a clean rendered page: what a whole page goes
through before Primavista sees it. Unlike degrade.py (system crops, pixel grid
kept), these change the geometry: only the musical truth stays valid.

    img, info = degrade_page(page, rng, kind)

page: uint8 gray, ink 0, paper 255, 20 px per staff space (render.py's page
raster). rng: numpy Generator. info: the parameters drawn (json-able).

kinds:
  clean  born-digital page exported at another resolution (staff space 13-26 px)
  scan   flatbed scan: small skew, paper tone, bleed-through of the back page,
         ink spread or thinning, speckle, a darker band and bent lines near the
         spine of a book, 150-400 dpi, sometimes binarized (keeping the staff
         lines), sometimes JPEG
  photo  phone photo of a page lying flat: camera tilt (perspective), slight
         rotation, a mild bend, defocus varying over the page, uneven light, a
         shadow, sometimes a glare spot, the table around the page, noise, JPEG
  curl   phone photo of a curled page (a book on a stand): as photo, strong bend
  video  a video frame: the top of the page (1-3 systems) in a 16:9 frame,
         blur, codec blocks. info["systems"] = how many systems the frame shows
         (pass the systems' (top, bottom) rows as `systems`).
"""
import cv2
import numpy as np

import degrade as D

KINDS = ("clean", "scan", "photo", "curl", "video")


def _coverage(page):
    return 1.0 - page.astype(np.float32) / 255.0


def _resize(x, f):
    h, w = x.shape[:2]
    return cv2.resize(x, (max(8, int(round(w * f))), max(8, int(round(h * f)))),
                      interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)


def _smooth_field(h, w, rng, cell, amp):
    return D._lowfreq(h, w, rng, max(8, int(cell)), amp)


def _jpeg(x, q):
    return D.jpeg(np.clip(x, 0, 255), int(q))


# ---------------------------------------------------------------- geometry
def _bend_profile(rng, amp, n=2049):
    """Height z(p) of the paper over the table along the page width (p in
    [0, 1], page widths), and the projected position x(p) of each material
    point p (the paper's arc length is fixed, so a bent page is narrower).
    A sum of a few smooth bumps plus, often, a rise toward one edge (a book
    page curling away from the spine)."""
    p = np.linspace(0.0, 1.0, n)
    z = np.zeros(n)
    for _ in range(int(rng.integers(1, 4))):
        c, s = rng.uniform(-0.2, 1.2), rng.uniform(0.15, 0.6)
        z += rng.uniform(-1, 1) * np.exp(-((p - c) / s) ** 2)
    if rng.random() < 0.7:
        e = p if rng.random() < 0.5 else 1 - p
        z += rng.uniform(0.5, 1.5) * e ** rng.uniform(1.5, 3.0)
    z -= z.min()
    z *= amp / max(1e-9, z.max())
    # material coordinate s(x) = arc length; invert to x(s)
    dz = np.gradient(z, p)
    s = np.concatenate([[0], np.cumsum(np.sqrt(1 + dz[1:] ** 2) * np.diff(p))])
    x_of_p = np.interp(p, s, p)        # physical x of material point p (s(x) = p)
    z_of_p = np.interp(x_of_p, p, z)
    return p, x_of_p, z_of_p


def _homography(w, h, rng, tilt):
    """A camera tilt: the canvas corners moved inward/outward by up to `tilt`
    of the canvas size, as a pinhole camera looking a little off-axis does."""
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    d = np.float32(rng.uniform(-tilt, tilt, (4, 2))) * np.float32([w, h])
    # a keystone: one side shorter than the other (the usual hand-held shot)
    k = rng.uniform(-tilt, tilt)
    if rng.random() < 0.5:
        d[0, 0] += k * w
        d[1, 0] -= k * w
    else:
        d[0, 1] += k * h
        d[3, 1] -= k * h
    return cv2.getPerspectiveTransform(src, src + d)


def _camera_warp(cov, f, rng, margin, bend_amp, tilt, rot_deg, cam_dist):
    """Paper coverage (page raster at 20 px/space) -> its photo at scale f:
    the page bent by z(x), seen by a pinhole camera at distance cam_dist page
    widths above its centre, then the camera tilted (homography) and turned
    (rotation). Returns (coverage in the photo, page mask in the photo)."""
    H0, W0 = cov.shape
    w, h = W0 * f, H0 * f
    mx, my = margin[0] * w, margin[1] * h
    Wo, Ho = int(round(w + 2 * mx)), int(round(h + 2 * my))
    # bend + perspective magnification, along x (material p -> image x1)
    p, x_of_p, z_of_p = _bend_profile(rng, bend_amp)
    xc, yc = 0.5, 0.5 * h / w                # principal point (page widths)
    m = cam_dist / (cam_dist - z_of_p)       # magnification of each material column
    x1 = xc + (x_of_p - xc) * m              # page widths
    if np.any(np.diff(x1) <= 0):             # keep it invertible
        x1 = np.maximum.accumulate(x1 + np.arange(len(x1)) * 1e-9)
    # rotation + homography as one 3x3 (output canvas <- bent page canvas)
    R = cv2.getRotationMatrix2D((Wo / 2, Ho / 2), rot_deg, 1.0)
    R = np.vstack([R, [0, 0, 1]])
    Hm = _homography(Wo, Ho, rng, tilt) @ R
    Hinv = np.linalg.inv(Hm)
    # backward map, computed on a coarse grid and interpolated (smooth map)
    step = 8
    gu, gv = np.meshgrid(np.arange(0, Wo + step, step, dtype=np.float64),
                         np.arange(0, Ho + step, step, dtype=np.float64))
    q = Hinv @ np.stack([gu.ravel(), gv.ravel(), np.ones(gu.size)])
    bx, by = q[0] / q[2], q[1] / q[2]          # bent page canvas pixels
    xn = (bx - mx) / w                         # page widths, from the page's left edge
    pm = np.interp(xn, x1, p)
    # beyond the page's edges: continue linearly (a smooth map, a clean edge)
    lo, hi = xn < x1[0], xn > x1[-1]
    pm[lo] = p[0] + (xn[lo] - x1[0]) * (p[1] - p[0]) / (x1[1] - x1[0])
    pm[hi] = p[-1] + (xn[hi] - x1[-1]) * (p[-1] - p[-2]) / (x1[-1] - x1[-2])
    mm = np.interp(pm, p, m)
    yn = yc + ((by - my) / w - yc) / mm
    sx = (pm * w) / f
    sy = (yn * w) / f
    sx = sx.reshape(gu.shape).astype(np.float32)
    sy = sy.reshape(gu.shape).astype(np.float32)
    mapx = cv2.resize(sx, (gu.shape[1] * step, gu.shape[0] * step), interpolation=cv2.INTER_LINEAR)[:Ho, :Wo]
    mapy = cv2.resize(sy, (gu.shape[1] * step, gu.shape[0] * step), interpolation=cv2.INTER_LINEAR)[:Ho, :Wo]
    # sample the page: pre-shrink it close to f first (no aliasing of thin lines)
    if f < 0.9:
        small = cv2.resize(cov, (max(8, int(round(W0 * f * 1.25))), max(8, int(round(H0 * f * 1.25)))),
                           interpolation=cv2.INTER_AREA)
        kx, ky = small.shape[1] / W0, small.shape[0] / H0
        mapx, mapy, src = mapx * kx, mapy * ky, small
    else:
        src = cov
    out = cv2.remap(src, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inside = ((mapx >= 0) & (mapy >= 0) & (mapx <= src.shape[1] - 1) & (mapy <= src.shape[0] - 1))
    return out, inside.astype(np.float32)


# ---------------------------------------------------------------- light
def _illumination(h, w, rng, strength):
    """Uneven light as a factor in (0, 1]: a gradient, vignetting, low-freq."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(a) * (xx / w - 0.5) + np.sin(a) * (yy / h - 0.5))
    vig = ((xx / w - rng.uniform(0.3, 0.7)) ** 2 + (yy / h - rng.uniform(0.3, 0.7)) ** 2)
    L = 1.0 - strength * (rng.uniform(0.3, 1.0) * (grad + 0.7) / 1.4 + rng.uniform(0, 0.8) * vig)
    L += _smooth_field(h, w, rng, min(h, w) / 3, 0.04 * strength)
    return np.clip(L, 0.25, 1.0)


def _shadow(h, w, rng):
    """A soft shadow (hand, phone, lamp arm) entering from one edge: a factor."""
    m = np.zeros((h, w), np.float32)
    edge = int(rng.integers(4))
    depth = rng.uniform(0.15, 0.45)
    t0, t1 = sorted(rng.uniform(0, 1, 2))
    t1 = max(t1, t0 + 0.2)
    if edge in (0, 1):       # top / bottom
        y = 0 if edge == 0 else h
        d = depth * h * (1 if edge == 0 else -1)
        pts = [(t0 * w, y), (t1 * w, y), (t1 * w + rng.uniform(-0.2, 0.2) * w, y + d),
               (t0 * w + rng.uniform(-0.2, 0.2) * w, y + d * rng.uniform(0.5, 1.2))]
    else:                    # left / right
        x = 0 if edge == 2 else w
        d = depth * w * (1 if edge == 2 else -1)
        pts = [(x, t0 * h), (x, t1 * h), (x + d, t1 * h + rng.uniform(-0.2, 0.2) * h),
               (x + d * rng.uniform(0.5, 1.2), t0 * h + rng.uniform(-0.2, 0.2) * h)]
    cv2.fillPoly(m, [np.int32(pts)], 1.0)
    m = cv2.GaussianBlur(m, (0, 0), rng.uniform(0.01, 0.05) * max(h, w))
    return 1.0 - rng.uniform(0.3, 0.65) * m


def _glare(h, w, rng):
    """A specular spot: 0..1 weight of washing the image out to white."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h
    sx, sy = rng.uniform(0.04, 0.16) * w, rng.uniform(0.03, 0.12) * h
    a = rng.uniform(0, np.pi)
    u = (xx - cx) * np.cos(a) + (yy - cy) * np.sin(a)
    v = -(xx - cx) * np.sin(a) + (yy - cy) * np.cos(a)
    g = np.exp(-(u / sx) ** 2 - (v / sy) ** 2)
    return np.clip(rng.uniform(0.5, 0.97) * g * 1.3, 0, 1)


def _variable_blur(x, rng, s_lo, s_hi):
    """Defocus that varies over the image (depth of field of a tilted shot)."""
    h, w = x.shape
    a = cv2.GaussianBlur(x, (0, 0), max(0.1, s_lo))
    b = cv2.GaussianBlur(x, (0, 0), max(0.1, s_hi))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    t = (np.cos(ang) * (xx / w - 0.5) + np.sin(ang) * (yy / h - 0.5)) + 0.5
    t = np.clip(t * rng.uniform(0.6, 1.4) - rng.uniform(0, 0.3), 0, 1)
    return a * (1 - t) + b * t


def _table(h, w, rng):
    base = rng.choice([rng.uniform(20, 70), rng.uniform(70, 140), rng.uniform(140, 200)])
    t = np.full((h, w), base, np.float32)
    t += _smooth_field(h, w, rng, rng.uniform(40, 200), rng.uniform(5, 20))
    t += rng.normal(0, rng.uniform(1, 5), (h, w)).astype(np.float32)
    return t


# ---------------------------------------------------------------- kinds
def clean(page, rng, systems=None):
    s = float(rng.uniform(13, 26))
    return np.clip(_resize(page, s / 20.0), 0, 255).astype(np.uint8), {"S": round(s, 2)}


def _ink_variation(cov, rng):
    r = rng.random()
    if r < 0.35:      # ink spread (bold print)
        k = int(rng.choice([2, 2, 3]))
        cov = np.maximum(cov, cv2.dilate(cov, np.ones((k, k), np.uint8)) * rng.uniform(0.6, 1.0))
    elif r < 0.6:     # thin / light print
        cov = np.maximum(cv2.erode(cov, np.ones((2, 2), np.uint8)), cov * rng.uniform(0.5, 0.8))
    return cov


def _staff_line_mask(page):
    """The page's staff lines: thin (< 3 px) horizontal ink runs 3 spaces long
    or longer on the clean raster (20 px per space), as 0/1 float32."""
    ink = (page < 128).astype(np.uint8)
    long_ = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 61), np.uint8))
    thick = cv2.morphologyEx(long_, cv2.MORPH_OPEN, np.ones((3, 1), np.uint8))
    return ((long_ > 0) & (thick == 0)).astype(np.float32)


def scan(page, rng, systems=None):
    info = {}
    cov = _ink_variation(_coverage(page), rng)
    lines = _staff_line_mask(page)      # where the staff lines go, for the binarized look
    H0, W0 = cov.shape
    # bleed-through of the back page (mirrored, blurred, faint)
    if rng.random() < 0.5:
        back = cv2.flip(cov, 1)
        back = np.roll(back, (int(rng.integers(-200, 200)), int(rng.integers(-100, 100))), axis=(0, 1))
        back = cv2.GaussianBlur(back, (0, 0), rng.uniform(1.0, 3.0))
        k = rng.uniform(0.06, 0.22)
        cov = np.maximum(cov, back * k)
        info["bleed"] = round(k, 3)
    # spine: lines bent and darkened near one edge (a bound book on the glass)
    dark_edge = None
    if rng.random() < 0.4:
        side = int(rng.integers(2))
        wid = rng.uniform(0.06, 0.2) * W0
        amp = rng.uniform(0.3, 1.5) * 20      # bend at the spine, px (0.3-1.5 spaces)
        xx = np.arange(W0, dtype=np.float32)
        dist = xx if side == 0 else (W0 - 1 - xx)
        k = np.exp(-dist / wid)
        yy = np.arange(H0, dtype=np.float32)
        dy = amp * k[None, :] * (0.4 + (yy[:, None] / H0 - 0.5))
        gx, gy = np.meshgrid(xx, yy)
        cov = cv2.remap(cov, gx, gy - dy.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
        lines = cv2.remap(lines, gx, gy - dy.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
        dark_edge = (side, wid)
        info["spine"] = {"side": side, "bend_px": round(float(amp), 1)}
    # paper, light, ink tone
    p = D.paper(H0, W0, rng, textured=rng.random() < 0.4)
    p += D._lowfreq(H0, W0, rng, int(rng.integers(150, 600)), rng.uniform(0, 14))
    if dark_edge is not None:
        side, wid = dark_edge
        xx = np.arange(W0, dtype=np.float32)
        dist = xx if side == 0 else (W0 - 1 - xx)
        p *= 1.0 - rng.uniform(0.2, 0.6) * np.exp(-dist / (0.6 * wid))[None, :]
    x = p * (1 - cov) + rng.uniform(0, 60) * cov
    # speckle / dust
    if rng.random() < 0.7:
        n = int(rng.integers(50, 800))
        ys, xs = rng.integers(0, H0, n), rng.integers(0, W0, n)
        for y, xx_, rr in zip(ys, xs, rng.choice([1, 1, 2, 3], n)):
            cv2.circle(x, (int(xx_), int(y)), int(rr), float(rng.uniform(40, 170)), -1)
    # skew on the glass + scan resolution
    ang = float(rng.choice([rng.uniform(-0.5, 0.5), rng.uniform(-2.5, 2.5)]))
    s = float(rng.choice([rng.uniform(9, 13), rng.uniform(13, 24)]))
    f = s / 20.0
    small = _resize(x, f)
    hh, ww = small.shape
    M = cv2.getRotationMatrix2D((ww / 2, hh / 2), ang, 1.0)
    bg = float(rng.choice([255.0, rng.uniform(180, 250), rng.uniform(20, 90)]))
    small = cv2.warpAffine(small, M, (ww, hh), flags=cv2.INTER_LINEAR, borderValue=bg)
    small = cv2.GaussianBlur(small, (0, 0), rng.uniform(0.3, 0.8))
    small = small + rng.normal(0, rng.uniform(0.5, 4), small.shape).astype(np.float32)
    if rng.random() < 0.25:     # binarized (photocopy / fax look)
        t = rng.uniform(130, 200)
        # a photocopy keeps the staff lines: thin light lines at a low
        # resolution would otherwise fall under any threshold and leave a
        # page whose pitches the picture no longer gives. The threshold sits
        # above the grey of most of the page's own staff-line centres.
        ls = cv2.warpAffine(_resize(lines, f), M, (ww, hh), flags=cv2.INTER_LINEAR, borderValue=0)
        centre = (ls > 0.25) & (ls >= cv2.dilate(ls, np.ones((3, 1), np.uint8)))
        if centre.any():
            t = max(t, min(float(np.percentile(small[centre], 80)) + 8.0, 215.0))
        small = np.where(small < t, rng.uniform(0, 40), 255.0).astype(np.float32)
        info["binarized"] = round(t)
    elif rng.random() < 0.5:
        q = int(rng.integers(50, 95))
        small = _jpeg(small, q)
        info["jpeg"] = q
    info.update({"S": round(s, 2), "angle": round(ang, 2)})
    return np.clip(small, 0, 255).astype(np.uint8), info


def photo(page, rng, systems=None, curl=False):
    cov = _coverage(page)
    s = float(rng.uniform(10, 18))
    f = s / 20.0
    bend = rng.uniform(0.03, 0.09) if curl else rng.choice([0.0, rng.uniform(0.0, 0.02)])
    tilt = rng.uniform(0.01, 0.06) if curl else rng.uniform(0.0, 0.07)
    rot = rng.uniform(-4, 4)
    cam = rng.uniform(1.0, 1.8)
    margin = (rng.uniform(0.02, 0.12), rng.uniform(0.02, 0.1))
    cv_, inside = _camera_warp(cov, f, rng, margin, bend, tilt, rot, cam)
    h, w = cv_.shape
    paper_tone = rng.uniform(205, 250)
    p = np.full((h, w), paper_tone, np.float32) + _smooth_field(h, w, rng, rng.uniform(100, 400), rng.uniform(0, 6))
    ink = rng.uniform(15, 70)
    x = p * (1 - cv_) + ink * cv_
    # the page's own soft edge over the table
    x = x * inside + _table(h, w, rng) * (1 - inside)
    info = {"S": round(s, 2), "bend": round(float(bend), 4), "tilt": round(float(tilt), 3),
            "rot": round(float(rot), 2), "cam": round(float(cam), 2)}
    x = _variable_blur(x, rng, rng.uniform(0.2, 0.7), rng.uniform(0.6, 1.8))
    L = _illumination(h, w, rng, rng.uniform(0.1, 0.5))
    if rng.random() < 0.5:
        L = L * _shadow(h, w, rng)
        info["shadow"] = True
    x = x * L
    if rng.random() < 0.45:
        g = _glare(h, w, rng)
        x = x + g * (265.0 - x)
        info["glare"] = True
    x = x + rng.normal(0, rng.uniform(1.5, 5), x.shape).astype(np.float32)
    q = int(rng.integers(65, 93))
    x = _jpeg(x, q)
    info["jpeg"] = q
    return np.clip(x, 0, 255).astype(np.uint8), info


def curl(page, rng, systems=None):
    return photo(page, rng, systems, curl=True)


def video(page, rng, systems=None):
    """The top of the page in a 16:9 frame, as many whole systems as fit."""
    H0, W0 = page.shape
    Wf = int(rng.choice([854, 1280, 1280, 1920]))
    Hf = Wf * 9 // 16
    f = Wf / W0 * rng.uniform(0.85, 1.0)
    systems = systems or [(0, H0)]
    pad = 3 * 20
    top = max(0, systems[0][0] - 8 * 20)
    n = 0
    for k, (_, b) in enumerate(systems):
        if (min(H0, b + pad) - top) * f <= Hf:
            n = k + 1
    if n == 0:                 # one system does not fit: shrink until it does
        n = 1
        f = min(f, Hf / max(1, (min(H0, systems[0][1] + pad) - top)))
    bot = min(H0, systems[n - 1][1] + pad)
    if n < len(systems):       # cut half way to the next system
        bot = min(bot, (systems[n - 1][1] + systems[n][0]) // 2)
    band = page[top:bot]
    small = _resize(band.astype(np.float32), f)
    frame = np.full((Hf, Wf), float(rng.choice([255.0, rng.uniform(0, 40), rng.uniform(200, 255)])), np.float32)
    hh, ww = min(Hf, small.shape[0]), min(Wf, small.shape[1])
    oy, ox = (Hf - hh) // 2 if rng.random() < 0.5 else 0, (Wf - ww) // 2
    paper_tone = float(rng.choice([255.0, rng.uniform(225, 255)]))
    small = small[:hh, :ww] * (paper_tone / 255.0)
    frame[oy:oy + hh, ox:ox + ww] = small
    if rng.random() < 0.4:     # streamed at a lower resolution, shown upscaled
        k = rng.uniform(0.5, 0.8)
        frame = _resize(_resize(frame, k), 1 / k)[:Hf, :Wf]
    frame = cv2.GaussianBlur(frame, (0, 0), rng.uniform(0.3, 0.9))
    q = int(rng.choice([rng.integers(25, 45), rng.integers(45, 80)]))
    frame = _jpeg(frame, q)
    s = 20 * f
    return np.clip(frame, 0, 255).astype(np.uint8), {"S": round(float(s), 2), "jpeg": q, "systems": n,
                                                      "frame": [Wf, Hf]}


def degrade_page(page, rng, kind, systems=None):
    fn = {"clean": clean, "scan": scan, "photo": photo, "curl": curl, "video": video}[kind]
    return fn(page, rng, systems)
