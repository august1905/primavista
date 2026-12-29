"""A clean rendered line (ink 0, paper 255, 20 px per staff space) made to
look like a historical print scanned at low resolution, then put through
the reader's own page step (resize to 20 px, flatten_light, whiten), so the
image is what the detector sees on old engraved pages (IMSLP-style scans,
the Polish piano set, OLiMPiC's scans of old editions).

    out, recipe = oldprint(img, rng, mask)      # same shape, same truth

Same pixel grid as the input: only the look changes, nothing moves by more
than a fraction of a pixel, so the line's truth and mask stay exact.

The steps (each drawn at random; recipe records what was done):
  plate    ink spread (bold, blotchy engraving) or thin, light print; the
           edges of strokes made ragged
  lines    staff lines thinned, faded along their length, broken in places
           (only pixels that are nothing but staff line)
  wear     ink fading over the page, missing specks in solid ink
  paper    yellowed / grey paper, fibre texture, stains and foxing
  through  show-through / bleed-through of the other side: mirrored, blurred,
           faint music
  scan     6-13 px per staff space (the scanner's resolution), its blur and
           noise, sometimes bilevel (a global or a local threshold) and JPEG
  page     back to 20 px (cubic, as primavista.pages does), flatten_light,
           whiten
"""
import cv2
import numpy as np

import degrade as D
import taxonomy as T

STAFF_ONLY = 1 << T.MASK_BITS["staff_line"]


def _field(h, w, rng, cell, amp):
    return D._lowfreq(h, w, rng, max(8, int(cell)), amp)


def _plate(cov, rng, R):
    r = rng.random()
    if r < 0.4:      # ink spread: strokes grow, corners round, small gaps close
        s = rng.uniform(0.6, 1.4)
        b = cv2.GaussianBlur(cov, (0, 0), s)
        t = rng.uniform(0.18, 0.35)
        cov = np.clip((b - t) / rng.uniform(0.12, 0.3) + 0.5, 0, 1)
        R["plate"] = ["spread", round(s, 2), round(t, 2)]
    elif r < 0.7:    # thin / light print
        s = rng.uniform(0.4, 0.9)
        b = cv2.GaussianBlur(cov, (0, 0), s)
        t = rng.uniform(0.5, 0.7)
        thin = np.clip((b - t) / rng.uniform(0.12, 0.25) + 0.5, 0, 1) * rng.uniform(0.75, 1.0)
        cov = np.maximum(thin, cov * rng.uniform(0.55, 0.8))     # hairlines fade, never vanish
        R["plate"] = ["thin", round(s, 2), round(t, 2)]
    else:
        R["plate"] = ["as_is"]
    if rng.random() < 0.5:   # ragged edges: a fine noise field moves the threshold
        h, w = cov.shape
        n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), rng.uniform(0.7, 1.5))
        n *= rng.uniform(0.6, 1.6) / max(1e-6, n.std())
        cov = np.clip(cov + 0.18 * n * (cov > 0.05), 0, 1)
        R["ragged"] = True
    return cov


def _staff_lines(cov, rng, mask, R):
    if mask is None:
        return cov
    only = mask == STAFF_ONLY
    if not only.any():
        return cov
    h, w = cov.shape
    k = rng.random()
    # fading along the length (each row its own slow profile)
    if k < 0.7:
        prof = 1.0 - np.clip(_field(1, w, rng, rng.integers(40, 200), rng.uniform(0.15, 0.45)), 0, 0.8)
        lo = rng.uniform(0.5, 0.95)
        fac = np.clip(lo + (1 - lo) * prof, 0.2, 1.0)
        cov = np.where(only, cov * fac, cov)
        R["line_fade"] = round(float(lo), 2)
    # thinning: keep the core of each line, drop one edge row
    if rng.random() < 0.4:
        er = cv2.erode((only & (cov > 0.4)).astype(np.uint8), np.ones((2, 1), np.uint8)).astype(bool)
        cov = np.where(only & ~er, cov * rng.uniform(0.35, 0.7), cov)
        R["line_thin"] = True
    # breaks
    if rng.random() < 0.6:
        ys, xs = np.nonzero(only)
        n = int(rng.integers(5, 80))
        for _ in range(n):
            i = int(rng.integers(len(ys)))
            L = int(rng.integers(2, 30))
            sl = np.s_[max(0, ys[i] - 2):ys[i] + 3, xs[i]:xs[i] + L]
            cov[sl] = np.where(only[sl], cov[sl] * rng.uniform(0.0, 0.4), cov[sl])
        R["line_breaks"] = n
    return cov


def _wear(cov, rng, R):
    h, w = cov.shape
    if rng.random() < 0.6:   # uneven inking / fading over the page
        f = 1.0 - np.clip(np.abs(_field(h, w, rng, rng.integers(60, 300), rng.uniform(0.1, 0.4))), 0, 0.7)
        cov = cov * f
        R["fade"] = True
    if rng.random() < 0.4:   # missing specks inside solid ink
        n = int(rng.integers(50, 600))
        ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
        for y, x in zip(ys, xs):
            if cov[y, x] > 0.5:
                r = int(rng.choice([1, 1, 2]))
                cv2.circle(cov, (int(x), int(y)), r, float(rng.uniform(0.0, 0.5)), -1)
        R["specks"] = n
    return cov


def _paper(h, w, rng, R):
    tone = rng.choice([rng.uniform(215, 250), rng.uniform(180, 225), rng.uniform(150, 195)])
    p = np.full((h, w), tone, np.float32)
    p += _field(h, w, rng, rng.integers(100, 500), rng.uniform(2, 12))
    if rng.random() < 0.7:   # fibres / grain
        t = rng.normal(0, rng.uniform(2, 9), (h, w)).astype(np.float32)
        p += cv2.GaussianBlur(t, (0, 0), rng.uniform(0.6, 1.8))
        if rng.random() < 0.4:   # long fibres along one direction
            t2 = rng.normal(0, rng.uniform(2, 6), (h, w)).astype(np.float32)
            p += cv2.GaussianBlur(t2, (0, 0), sigmaX=rng.uniform(3, 8), sigmaY=0.7)
    if rng.random() < 0.35:  # stains
        for _ in range(int(rng.integers(1, 4))):
            cy, cx = rng.uniform(0, h), rng.uniform(0, w)
            ry, rx = rng.uniform(10, 120), rng.uniform(20, 300)
            yy, xx = np.ogrid[0:h, 0:w]
            d = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
            p -= rng.uniform(8, 40) * np.exp(-d).astype(np.float32)
        R["stains"] = True
    if rng.random() < 0.3:   # foxing: small brown spots
        n = int(rng.integers(5, 60))
        for _ in range(n):
            cv2.circle(p, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(1, 5)),
                       float(tone - rng.uniform(15, 60)), -1)
        p = cv2.GaussianBlur(p, (0, 0), 0.8)
        R["foxing"] = n
    R["paper"] = round(float(tone), 1)
    return p


def _through(cov, rng, R):
    """The other side of the leaf: this line mirrored, moved, blurred, faint."""
    if rng.random() >= 0.55:
        return np.zeros_like(cov)
    h, w = cov.shape
    back = cov[:, ::-1]
    if rng.random() < 0.5:
        back = back[::-1, :]
    dy, dx = int(rng.integers(-h // 3, h // 3 + 1)), int(rng.integers(-w // 4, w // 4 + 1))
    back = np.roll(np.roll(back, dy, 0), dx, 1)
    s = rng.uniform(0.8, 3.0)
    back = cv2.GaussianBlur(back, (0, 0), s)
    a = rng.uniform(0.06, 0.3)
    R["through"] = [round(float(a), 3), round(float(s), 2)]
    return back * a


def oldprint(img, rng, mask=None):
    """See the module docstring. img: uint8 clean line; mask: its uint16 mask."""
    from primavista import pages
    R = {}
    h, w = img.shape
    cov = 1.0 - img.astype(np.float32) / 255.0
    cov = _plate(cov, rng, R)
    cov = _staff_lines(cov, rng, mask, R)
    cov = _wear(cov, rng, R)
    back = _through(cov, rng, R)
    p = _paper(h, w, rng, R)
    ink = rng.uniform(10, 80)
    R["ink"] = round(float(ink), 1)
    x = p * (1 - cov) + ink * cov
    x = x - back * (x - ink * 0.5) * 0.8
    # the scanner
    r = rng.random()
    S = rng.uniform(6, 8) if r < 0.2 else (rng.uniform(8, 11) if r < 0.65 else rng.uniform(11, 13.5))
    f = S / 20.0
    sw, sh = max(8, int(round(w * f))), max(8, int(round(h * f)))
    small = cv2.resize(np.clip(x, 0, 255).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    blur = rng.choice([0.0, rng.uniform(0.2, 0.5), rng.uniform(0.5, 0.9)])
    if blur:
        small = cv2.GaussianBlur(small, (0, 0), blur)
    nsd = rng.uniform(0.5, 6)
    small = small + rng.normal(0, nsd, small.shape).astype(np.float32)
    R.update(S_native=round(float(S), 2), scan_blur=round(float(blur), 2), noise=round(float(nsd), 2))
    rb = rng.random()
    if rb < 0.3:        # bilevel scan
        if rng.random() < 0.5:
            t = rng.uniform(0.45, 0.7) * (np.median(small) + np.percentile(small, 2))
            b = small < t
            R["binarized"] = "global"
        else:
            k = int(max(15, S * rng.uniform(3, 8))) | 1
            loc = cv2.blur(small, (k, k))
            b = small < loc - rng.uniform(5, 25)
            R["binarized"] = "local"
        small = np.where(b, rng.uniform(0, 40), rng.uniform(215, 255)).astype(np.float32)
    else:
        R["binarized"] = None
    if rng.random() < 0.5:
        q = int(rng.integers(45, 92))
        small = D.jpeg(small, q)
        R["jpeg"] = q
    # back to 20 px as the page step does, then its light and whitening
    if R["binarized"] and rng.random() < 0.3:
        x = cv2.resize(np.clip(small, 0, 255), (w, h), interpolation=cv2.INTER_NEAREST)
        R["upscale"] = "nearest"
    else:
        x = cv2.resize(np.clip(small, 0, 255), (w, h), interpolation=cv2.INTER_CUBIC)
    x = np.clip(x, 0, 255).astype(np.uint8)
    x = pages.whiten(pages.flatten_light(x))
    return x, R
