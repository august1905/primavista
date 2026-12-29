"""Phone-camera photos of a rendered page, with the exact map from every
photo pixel back to the page, so the truth can follow the picture through
the reader's own page pipeline.

    photo, mapx, mapy, info = camera.photo(page_gray, rng, profile=None)

page_gray: uint8, ink 0, paper 255, 20 px per staff space (render.py's page
raster). photo: uint8 gray. mapx, mapy: float32 arrays of the photo's shape
giving, for each photo pixel (index coordinates), the page pixel (index
coordinates) it shows; outside the page they hold page coordinates beyond
its edges (the table around it). info: the parameters drawn (json-able).

The camera: the sheet is a surface z(X, Y) over the table (a bend along the
width, a book's curl rising toward one edge, a lifted corner, low waves),
seen by a pinhole camera tilted up to ~25 degrees and turned, with barrel /
pincushion lens distortion; the photo is made by casting each pixel's ray
onto the surface (a few fixed-point steps), so geometry and truth agree by
construction. Light: paper and ink tone, a gradient and vignetting, soft
shadows, a glare spot, the table around the page. Optics and sensor:
defocus that varies over the frame (depth of field; strong on some
profiles), motion blur, signal-dependent noise, the phone's denoising and
sharpening (halos), JPEG, sometimes a messaging app's downscale.

Profiles (picked at random unless given):
  phone   a hand-held shot of a flat or lightly bent sheet (most common)
  book    a bound book on a stand: strong curl and a dark gutter on one side
  blurry  close, low-resolution, strongly defocused shots with wavy paper
          (the look of Camera-GrandStaff and of quick phone snaps)
  scan_app  a phone "scanner" app: flattened and contrast-boosted, but the
          residual curl and its resampling remain
  lowq    a small, soft, heavily compressed picture: strong defocus all over,
          no sharpening, JPEG quality 15-45, sometimes twice (measured on
          Camera-GrandStaff: staff lines ~7.7 px wide at 20 px per space,
          strong 8x8 blocking)

No profile blurs past BLUR_CAP: Camera-GrandStaff's softest staff lines
(p99) spread like a Gaussian of sigma 0.22 staff space; much past that the
five lines of a staff merge and their labels can't be learned.
"""
import math

import cv2
import numpy as np

import pagedegrade as PD

PROFILES = ("phone", "book", "blurry", "scan_app", "lowq")
PROFILE_P = (0.33, 0.15, 0.15, 0.12, 0.25)
# the softest focus a photo gets: the Gaussian sigma, in staff spaces, that
# spreads a staff line as much as the blur at the frame's most defocused spot,
# motion included. Camera-GrandStaff measures 0.15 at the median and 0.22 at
# p99 (domain_stats line_ew / 2.5 at 20 px per space).
BLUR_CAP = 0.22


# ---------------------------------------------------------------- surface
def _bend(n, rng, amp, edge_rise=0.7):
    """Height profile (page widths) along one axis, n samples over [0, 1]."""
    p = np.linspace(0.0, 1.0, n)
    z = np.zeros(n)
    for _ in range(int(rng.integers(1, 4))):
        c, s = rng.uniform(-0.2, 1.2), rng.uniform(0.15, 0.6)
        z += rng.uniform(-1, 1) * np.exp(-((p - c) / s) ** 2)
    if rng.random() < edge_rise:
        e = p if rng.random() < 0.5 else 1 - p
        z += rng.uniform(0.5, 1.5) * e ** rng.uniform(1.5, 3.0)
    z -= z.min()
    return z * (amp / max(1e-9, z.max()))


class Surface:
    """z(X, Y) in page widths over material coordinates in page widths."""

    def __init__(self, rng, aspect, bend_x, bend_y, corner, waves):
        self.aspect = aspect
        n = 513
        self.zx = _bend(n, rng, bend_x)
        self.zy = _bend(n, rng, bend_y, edge_rise=0.3)
        self.corner = None
        if corner > 0:      # a lifted corner
            cx, cy = rng.choice([0.0, 1.0]), rng.choice([0.0, aspect])
            self.corner = (cx, cy, corner, rng.uniform(0.15, 0.4))
        self.waves = []
        for _ in range(int(waves)):
            ang = rng.uniform(0, np.pi)
            self.waves.append((np.cos(ang), np.sin(ang), rng.uniform(4, 14), rng.uniform(0, 2 * np.pi),
                               rng.uniform(0.001, 0.004)))

    def z(self, X, Y):
        n = len(self.zx) - 1
        out = np.interp(np.clip(X, 0, 1), np.linspace(0, 1, n + 1), self.zx)
        out = out + np.interp(np.clip(Y / max(1e-6, self.aspect), 0, 1), np.linspace(0, 1, n + 1), self.zy)
        if self.corner is not None:
            cx, cy, a, r = self.corner
            d = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
            out = out + a * np.clip(1 - d / r, 0, None) ** 2
        for ux, uy, fr, ph, a in self.waves:
            out = out + a * np.sin(2 * np.pi * fr * (ux * X + uy * Y) + ph)
        return out


# ---------------------------------------------------------------- camera
def _rot(yaw, pitch, roll):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def _arc(z, X):
    """Arc length (page widths) from 0 to X along the profile z (sampled on
    [0, 1]); linear beyond the ends."""
    n = len(z) - 1
    p = np.linspace(0, 1, n + 1)
    dz = np.diff(z)
    s = np.concatenate([[0.0], np.cumsum(np.sqrt((1.0 / n) ** 2 + dz ** 2))])
    out = np.interp(np.clip(X, 0, 1), p, s)
    out = np.where(X < 0, X, out)
    return np.where(X > 1, s[-1] + (X - 1), out)


# ---------------------------------------------------------------- optics
def _motion_kernel(length, angle):
    k = int(max(3, math.ceil(length)) | 1)
    ker = np.zeros((k, k), np.float32)
    c = k // 2
    dx, dy = math.cos(angle), math.sin(angle)
    for t in np.linspace(-length / 2, length / 2, max(2, int(length * 4))):
        x, y = c + t * dx, c + t * dy
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for (xx, yy, w) in ((x0, y0, (1 - fx) * (1 - fy)), (x0 + 1, y0, fx * (1 - fy)),
                            (x0, y0 + 1, (1 - fx) * fy), (x0 + 1, y0 + 1, fx * fy)):
            if 0 <= xx < k and 0 <= yy < k:
                ker[yy, xx] += w
    return ker / max(1e-9, ker.sum())


def sigma_eq(s, disk=False):
    """The Gaussian sigma (px) that spreads a thin line as much as
    _defocus's blur s does (a disk of radius r: about 0.63 r, plus the 0.5 px
    smoothing after it)."""
    if s <= 0.15:
        return 0.0
    if disk and s >= 1.0:
        return math.hypot(0.63 * round(s), 0.5)
    return float(s)


def cap_blur(b0, b1, S, disk=False, motion=0.0, cap=BLUR_CAP):
    """(b0, b1) lowered so that the most defocused spot, with a motion streak
    of `motion` px (sigma motion / sqrt 12), spreads a staff line by at most
    `cap` staff spaces at S px per space."""
    lim = math.sqrt(max((cap * S) ** 2 - motion ** 2 / 12.0, 0.0))

    def down(s):
        if sigma_eq(s, disk) <= lim:
            return float(s)
        if disk:
            r = math.floor(math.sqrt(max(lim * lim - 0.25, 0.0)) / 0.63)
            if r >= 1:
                return float(r)
        return min(float(s), lim, 0.99 if disk else lim)
    b1c = down(b1)
    return min(down(b0), b1c), b1c


def max_motion(S, cap=BLUR_CAP):
    """The longest motion streak (px) allowed: 60 % of the blur budget."""
    return 0.6 * cap * S * math.sqrt(12.0)


def _defocus(x, rng, s_lo, s_hi, disk=False):
    """Blur varying over the frame between s_lo and s_hi (Gaussian sigma or
    disk radius in photo pixels)."""
    def blur(img, s):
        if s <= 0.15:
            return img
        if disk and s >= 1.0:
            r = int(round(s))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(np.float32)
            k /= k.sum()
            return cv2.GaussianBlur(cv2.filter2D(img, -1, k), (0, 0), 0.5)
        return cv2.GaussianBlur(img, (0, 0), s)
    a, b = blur(x, s_lo), blur(x, s_hi)
    h, w = x.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    t = (np.cos(ang) * (xx / w - 0.5) + np.sin(ang) * (yy / h - 0.5)) + 0.5
    if rng.random() < 0.4:      # focus on one spot, blur growing around it
        fx, fy = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)
        t = np.sqrt((xx / w - fx) ** 2 + (yy / h - fy) ** 2) * 1.6
    t = np.clip(t * rng.uniform(0.6, 1.4) - rng.uniform(0, 0.3), 0, 1)
    return a * (1 - t) + b * t


def _sensor(x, rng, info, lowq=False):
    """Signal-dependent noise, the phone's denoise and sharpening, JPEG
    (lowq: no sharpening, quality 15-45, sometimes compressed twice)."""
    lvl = rng.uniform(0.5, 4.0)
    sd = np.sqrt(np.clip(x, 1, 255) / 255.0) * lvl * rng.uniform(1.0, 2.5) + rng.uniform(0.3, 1.5)
    x = x + rng.normal(0, 1, x.shape).astype(np.float32) * sd.astype(np.float32)
    info["noise"] = round(float(lvl), 2)
    if rng.random() < 0.6:      # denoise
        x = cv2.bilateralFilter(np.clip(x, 0, 255).astype(np.float32), 5, rng.uniform(8, 30), rng.uniform(1, 3))
    if not lowq and rng.random() < 0.65:     # sharpening (halos)
        r, a = rng.uniform(0.8, 2.5), rng.uniform(0.3, 1.5)
        x = x + a * (x - cv2.GaussianBlur(x, (0, 0), r))
        info["sharpen"] = [round(float(r), 2), round(float(a), 2)]
    q = int(rng.choice([rng.integers(35, 60), rng.integers(60, 85), rng.integers(80, 95)]))
    if lowq:
        q = int(rng.integers(15, 46))
        if rng.random() < 0.4:
            x = PD._jpeg(x, int(rng.integers(30, 70)))
    x = PD._jpeg(x, q)
    info["jpeg"] = q
    if rng.random() < 0.2:      # sent through a messaging app: smaller, recompressed
        k = rng.uniform(0.55, 0.85)
        h, w = x.shape
        x = PD._resize(x, k)
        x = PD._jpeg(x, int(rng.integers(40, 80)))
        x = cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
        info["resent"] = round(float(k), 2)
    return x


# ---------------------------------------------------------------- the photo
def _draw_profile(rng, profile):
    P = {}
    if profile == "phone":
        P.update(S=rng.choice([rng.uniform(8, 11), rng.uniform(11, 15), rng.uniform(15, 22)]),
                 bend_x=rng.choice([0.0, rng.uniform(0, 0.02), rng.uniform(0.02, 0.05)]),
                 bend_y=rng.choice([0.0, rng.uniform(0, 0.015)]),
                 corner=rng.choice([0.0, 0.0, rng.uniform(0.005, 0.03)]), waves=rng.choice([0, 0, 1, 2]),
                 tilt=rng.uniform(0, 22), roll=rng.uniform(-8, 8), k1=rng.uniform(-0.06, 0.04),
                 blur=(rng.uniform(0.2, 0.7), rng.uniform(0.5, 1.6)), motion=rng.random() < 0.2)
    elif profile == "book":
        P.update(S=rng.choice([rng.uniform(9, 13), rng.uniform(13, 20)]),
                 bend_x=rng.uniform(0.04, 0.1), bend_y=rng.uniform(0, 0.02),
                 corner=0.0, waves=rng.choice([0, 1]),
                 tilt=rng.uniform(0, 18), roll=rng.uniform(-5, 5), k1=rng.uniform(-0.06, 0.03),
                 blur=(rng.uniform(0.2, 0.7), rng.uniform(0.6, 1.8)), motion=rng.random() < 0.15, gutter=True)
    elif profile == "blurry":
        P.update(S=rng.uniform(8, 13),
                 bend_x=rng.uniform(0.0, 0.04), bend_y=rng.uniform(0.0, 0.02),
                 corner=rng.choice([0.0, rng.uniform(0.005, 0.03)]), waves=rng.choice([1, 2, 3]),
                 tilt=rng.uniform(0, 15), roll=rng.uniform(-5, 5), k1=rng.uniform(-0.08, 0.05),
                 blur=(rng.uniform(0.6, 1.4), rng.uniform(1.2, 2.6)), motion=rng.random() < 0.35, disk=True)
    elif profile == "lowq":
        P.update(S=rng.uniform(9.5, 16),
                 bend_x=rng.choice([0.0, rng.uniform(0, 0.03)]), bend_y=rng.choice([0.0, rng.uniform(0, 0.015)]),
                 corner=rng.choice([0.0, 0.0, rng.uniform(0.005, 0.02)]), waves=rng.choice([0, 1, 2]),
                 tilt=rng.uniform(0, 15), roll=rng.uniform(-5, 5), k1=rng.uniform(-0.06, 0.04),
                 blur=None, motion=rng.random() < 0.25, disk=rng.random() < 0.3, lowq=True)
        b1 = P["S"] * rng.uniform(0.12, BLUR_CAP)   # soft all over, the CGS range
        P["blur"] = (b1 * rng.uniform(0.6, 0.9), b1)
    else:   # scan_app
        P.update(S=rng.uniform(9, 18),
                 bend_x=rng.choice([0.0, rng.uniform(0, 0.03)]), bend_y=0.0,
                 corner=0.0, waves=rng.choice([0, 1]),
                 tilt=rng.uniform(0, 6), roll=rng.uniform(-2, 2), k1=rng.uniform(-0.02, 0.02),
                 blur=(rng.uniform(0.2, 0.5), rng.uniform(0.4, 1.0)), motion=False, flat=True)
    return P


def photo(page, rng, profile=None, region=None):
    """See the module docstring. region: (y0, y1) rows of the page to frame
    (a close-up of a few systems; the rest of the page lies outside the
    frame), or None for the whole page on the table."""
    if profile is None:
        profile = PROFILES[int(rng.choice(len(PROFILES), p=PROFILE_P))]
    P = _draw_profile(rng, profile)
    H0, W0 = page.shape
    aspect = H0 / W0
    surf = Surface(rng, aspect, P["bend_x"], P["bend_y"], P["corner"], P["waves"])
    # camera: looks at the page centre from distance D (page widths), tilted
    D = rng.uniform(0.9, 1.8)
    tilt = math.radians(P["tilt"])
    az = rng.uniform(0, 2 * np.pi)                  # direction the camera leans
    if region is None:
        ya, yb = 0.0, aspect
        target = np.array([0.5 + rng.uniform(-0.05, 0.05), aspect / 2 + rng.uniform(-0.05, 0.05), 0.0])
    else:
        ya, yb = region[0] / W0, region[1] / W0
        target = np.array([0.5 + rng.uniform(-0.03, 0.03), (ya + yb) / 2, 0.0])
    # world: X right, Y down the page, Z away from the camera (the sheet bends
    # toward the camera, to negative z); a right-handed camera then sees the
    # page unmirrored with x = +X, y = +Y
    off = np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt)]) * D
    C = target + off
    fwd = -off / np.linalg.norm(off)
    up_hint = np.array([0.0, -1.0, 0.0])            # page top is "up" in the photo
    right = np.cross(fwd, up_hint)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], 1)            # camera axes as columns (world <- camera)
    rr = math.radians(P["roll"])
    R = R @ _rot(0, 0, rr)
    # focal length so that a staff space at the page centre is S photo pixels
    f = P["S"] / 20.0 * W0 * D               # 20 px per space on the page; one page width = W0 px
    # output canvas: the page's projection plus a margin of table
    corners = []
    ym = (ya + yb) / 2
    for X, Y in ((0, ya), (1, ya), (1, yb), (0, yb), (0.5, ya), (0.5, yb), (0, ym), (1, ym)):
        pw = np.array([X, Y, -float(surf.z(np.array(X), np.array(Y)))])
        pc = R.T @ (pw - C)
        corners.append((pc[0] / pc[2] * f, pc[1] / pc[2] * f))
    corners = np.array(corners)
    if region is None:
        mx, my = rng.uniform(0.02, 0.1), rng.uniform(0.02, 0.1)
    else:   # framed close: the page's side edges sometimes in view
        mx, my = rng.uniform(-0.04, 0.05), rng.uniform(-0.02, 0.03)
    span = corners.max(0) - corners.min(0)
    Wo = int(math.ceil(span[0] * (1 + 2 * mx)))
    Ho = int(math.ceil(span[1] * (1 + 2 * my)))
    if Wo * Ho > 16e6 or Wo < 64 or Ho < 64:
        raise ValueError(f"photo canvas {Wo}x{Ho}")
    # shift the principal point so the page sits in the canvas
    ctr = (corners.max(0) + corners.min(0)) / 2
    k1 = P["k1"]
    mapx, mapy = _backward_shifted(W0, H0, Wo, Ho, surf, R, C, f, k1, ctr)
    # sample the page (pre-shrunk close to the photo's scale: no aliasing)
    cov = 1.0 - page.astype(np.float32) / 255.0
    fscale = P["S"] / 20.0
    if fscale < 0.9:
        small = cv2.resize(cov, (max(8, int(round(W0 * fscale * 1.3))), max(8, int(round(H0 * fscale * 1.3)))),
                           interpolation=cv2.INTER_AREA)
        kx, ky = small.shape[1] / W0, small.shape[0] / H0
        src, sx_, sy_ = small, (mapx + 0.5) * kx - 0.5, (mapy + 0.5) * ky - 0.5
    else:
        src, sx_, sy_ = cov, mapx, mapy
    c = cv2.remap(src, sx_, sy_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inside = ((mapx >= -0.5) & (mapy >= -0.5) & (mapx <= W0 - 0.5) & (mapy <= H0 - 0.5)).astype(np.float32)
    inside = cv2.GaussianBlur(inside, (0, 0), 0.7)
    info = {"profile": profile, "S": round(float(P["S"]), 2), "tilt": round(P["tilt"], 1),
            "roll": round(P["roll"], 1), "bend_x": round(float(P["bend_x"]), 4),
            "bend_y": round(float(P["bend_y"]), 4), "corner": round(float(P["corner"]), 4),
            "waves": int(P["waves"]), "k1": round(float(k1), 3), "dist": round(D, 2),
            "region": None if region is None else [int(region[0]), int(region[1])]}
    # paper, ink, table
    h, w = c.shape
    paper_tone = rng.uniform(190, 250) if rng.random() < 0.7 else rng.uniform(150, 200)
    p = np.full((h, w), paper_tone, np.float32) + PD._smooth_field(h, w, rng, rng.uniform(100, 400),
                                                                     rng.uniform(0, 6))
    if rng.random() < 0.4:      # paper grain
        p += cv2.GaussianBlur(rng.normal(0, rng.uniform(2, 6), (h, w)).astype(np.float32), (0, 0), 0.8)
    ink = rng.uniform(10, 80)
    x = p * (1 - c) + ink * c
    x = x * inside + PD._table(h, w, rng) * (1 - inside)
    # light
    L = PD._illumination(h, w, rng, rng.uniform(0.05, 0.5))
    if P.get("gutter"):         # the dark fold of a book along one side
        d0 = np.maximum(mapx if rng.random() < 0.5 else (W0 - 1 - mapx), 0)
        L = L * (1.0 - rng.uniform(0.2, 0.6) * np.exp(-d0 / (rng.uniform(0.04, 0.12) * W0)))
        info["gutter"] = True
    if rng.random() < 0.45:
        L = L * PD._shadow(h, w, rng)
        info["shadow"] = True
    x = x * L
    if rng.random() < 0.3:
        g = PD._glare(h, w, rng)
        x = x + g * (265.0 - x)
        info["glare"] = True
    # optics
    disk = P.get("disk", False)
    ln = 0.0
    if P["motion"]:
        ln, ang = min(rng.uniform(1.5, 5.0), max_motion(P["S"])), rng.uniform(0, np.pi)
    b0, b1 = cap_blur(*P["blur"], P["S"], disk=disk, motion=ln)
    x = _defocus(x, rng, b0, b1, disk=disk)
    info["blur"] = [round(float(b0), 2), round(float(b1), 2)]
    info["disk"] = bool(disk)
    if ln:
        x = cv2.filter2D(x, -1, _motion_kernel(ln, ang))
        info["motion"] = [round(float(ln), 2), round(float(ang), 2)]
    x = _sensor(x, rng, info, lowq=P.get("lowq", False))
    if P.get("flat"):           # a scanner app: light flattened, contrast pushed
        x = x.astype(np.float32)
        bg = cv2.dilate(x, np.ones((15, 15), np.uint8))
        bg = cv2.GaussianBlur(bg, (0, 0), 15)
        x = np.clip(x / np.maximum(bg, 1) * 255.0, 0, 255)
        a, k, b = rng.uniform(20, 80), rng.uniform(1.2, 1.8), rng.uniform(0, 30)
        # the app whitens the paper, not the faint ink: the faintest fifth of
        # the ink (blurred staff lines) stays at least 40 levels under white
        inked = c > 0.5
        if inked.sum() > 50:
            q = float(np.percentile(x[inked], 80))
            if (q - a) * k + b > 215.0:
                k = max(1.0, (215.0 - b) / max(1.0, q - a))
                a = max(a, q - (215.0 - b) / k)
        x = np.clip((x - a) * k + b, 0, 255)
        info["flat"] = [round(float(a), 1), round(float(k), 2), round(float(b), 1)]
    return np.clip(x, 0, 255).astype(np.uint8), mapx, mapy, info


def _backward_shifted(W0, H0, Wo, Ho, surf, R, C, f, k1, ctr):
    """backward_map with the principal point moved so the page's projection
    is centred in the canvas."""
    step = 8
    us = np.arange(0, Wo + step, step, dtype=np.float64)
    vs = np.arange(0, Ho + step, step, dtype=np.float64)
    gu, gv = np.meshgrid(us, vs)
    cx, cy = Wo / 2.0 - ctr[0], Ho / 2.0 - ctr[1]     # principal point in the canvas
    rn = math.hypot(Wo / 2.0, Ho / 2.0)
    xd, yd = (gu - Wo / 2.0) / rn, (gv - Ho / 2.0) / rn
    xu, yu = xd.copy(), yd.copy()
    for _ in range(3):
        r2 = xu * xu + yu * yu
        xu, yu = xd / (1 + k1 * r2), yd / (1 + k1 * r2)
    pu, pv = xu * rn + Wo / 2.0, yu * rn + Ho / 2.0   # undistorted pixel
    d = np.stack([(pu - cx) / f, (pv - cy) / f, np.ones_like(pu)], -1) @ R.T
    zs = np.zeros(gu.shape)
    for _ in range(6):
        dz = np.where(np.abs(d[..., 2]) < 1e-9, -1e-9, d[..., 2])
        t = (zs - C[2]) / dz
        X = C[0] + t * d[..., 0]
        Y = C[1] + t * d[..., 1]
        zs = -surf.z(X, Y)
    mx = _arc(surf.zx, X)
    my = _arc(surf.zy / max(1e-6, surf.aspect), Y / max(1e-6, surf.aspect)) * surf.aspect
    sx = (mx * W0 - 0.5).astype(np.float32)
    sy = (my * W0 - 0.5).astype(np.float32)
    mapx = cv2.resize(sx, (len(us) * step, len(vs) * step), interpolation=cv2.INTER_LINEAR)
    mapy = cv2.resize(sy, (len(us) * step, len(vs) * step), interpolation=cv2.INTER_LINEAR)
    # resize puts coarse sample k at pixel k*step + (step-1)/2; it belongs at
    # k*step: out(u) = resized(u + (step-1)/2)
    sh = (step - 1) / 2.0
    M = np.float32([[1, 0, sh], [0, 1, sh]])
    fl = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    mapx = cv2.warpAffine(mapx, M, (Wo, Ho), flags=fl, borderMode=cv2.BORDER_REPLICATE)
    mapy = cv2.warpAffine(mapy, M, (Wo, Ho), flags=fl, borderMode=cv2.BORDER_REPLICATE)
    return mapx, mapy


# ---------------------------------------------------------------- a line, photographed (no geometry)
def line_look(img, rng, mask=None):
    """The look of a phone photo on a clean 20 px line, without moving
    anything (the truth stays exact): the photo's resolution (7-16 px per
    space), defocus varying along the line (strong on a third of the lines:
    the spread of Camera-GrandStaff's staff lines), motion blur, light
    falloff and shadow, sensor noise, the phone's denoise / sharpening,
    JPEG; then back to 20 px and the page step's flatten_light + whiten.
    For the training loader (degrade.degrade(..., "camera")).
    Returns (uint8 image, info)."""
    from primavista import pages
    h, w = img.shape
    info = {}
    r = rng.random()
    S = rng.uniform(7, 10) if r < 0.3 else (rng.uniform(10, 13) if r < 0.75 else rng.uniform(13, 16))
    f = S / 20.0
    sw, sh = max(16, int(round(w * f))), max(16, int(round(h * f)))
    cov = cv2.resize(1.0 - img.astype(np.float32) / 255.0, (sw, sh), interpolation=cv2.INTER_AREA)
    paper = rng.uniform(150, 245)
    ink = rng.uniform(15, 90)
    p = np.full((sh, sw), paper, np.float32) + PD._smooth_field(sh, sw, rng, rng.uniform(40, 160), rng.uniform(0, 6))
    x = p * (1 - cov) + ink * cov
    L = PD._illumination(sh, sw, rng, rng.uniform(0.0, 0.45))
    if rng.random() < 0.3:
        L = L * PD._shadow(sh, sw, rng)
        info["shadow"] = True
    x = x * L
    r = rng.random()
    if r < 0.3:
        b = (rng.uniform(0.2, 0.5), rng.uniform(0.4, 0.9))
    elif r < 0.7:
        b = (rng.uniform(0.4, 0.9), rng.uniform(0.8, 1.6))
    else:
        b = (rng.uniform(0.8, 1.6), rng.uniform(1.5, 2.6))
    lowq = rng.random() < 0.15          # the lowq profile's soft, blocky look
    if lowq:
        b1 = S * rng.uniform(0.12, BLUR_CAP)
        b = (b1 * rng.uniform(0.6, 0.9), b1)
        info["lowq"] = True
    disk = rng.random() < 0.4
    ln = 0.0
    if rng.random() < 0.2:
        ln, ang = min(rng.uniform(1.2, 4.0), max_motion(S)), rng.uniform(0, np.pi)
    b = cap_blur(b[0], b[1], S, disk=disk, motion=ln)
    x = _defocus(x, rng, b[0], b[1], disk=disk)
    info["blur"] = [round(float(b[0]), 2), round(float(b[1]), 2)]
    info["disk"] = bool(disk)
    if ln:
        x = cv2.filter2D(x, -1, _motion_kernel(ln, ang))
        info["motion"] = [round(float(ln), 2), round(float(ang), 2)]
    x = _sensor(np.asarray(x, np.float32), rng, info, lowq=lowq)
    x = cv2.resize(np.clip(x, 0, 255).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    x = np.clip(x, 0, 255).astype(np.uint8)
    x = pages.whiten(pages.flatten_light(x))
    info["S_native"] = round(float(S), 2)
    return x, info
