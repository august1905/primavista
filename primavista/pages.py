"""Sheet-music pages (images, PDF) -> one image per system: scaled so the staff
spacing is ~20 px, uneven light flattened, skew and page curl straightened."""
import os

import cv2
import numpy as np

from . import staves as staves_

PDF_EXTS = (".pdf",)
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
MAX_PAGES = 500      # of one file
PROBE_DPI = 150      # first render of a PDF page, to measure its staff size
FALLBACK_DPI = 300   # no staff found at the probe: a usual engraving at 300 dpi is ~20 px
MAX_PAGE_PX = 7000   # never render / scale a page beyond this (long side)


# ================================================================ pages
class PageSource:
    """One page of the input: `gray` at its native (image) or probe (PDF)
    resolution; `render(dpi)` re-renders a PDF page (None for images);
    pdf_page: the pypdfium2 page (PDFs; open while the page is current), for
    reading its vectors (vector_pdf)."""

    def __init__(self, label, gray, render=None, dpi=None, pdf_page=None):
        self.label, self.gray, self.render, self.dpi = label, gray, render, dpi
        self.pdf_page = pdf_page


class Page:
    def __init__(self, img, systems, boxes, staves, interline, angle, scale):
        self.img = img            # normalized grayscale page (ink 0, paper 255)
        self.systems = systems    # staves_.link_systems() groups on img
        self.boxes = boxes        # (y0, y1, x0, x1) crop of each system
        self.staves = staves
        self.interline = interline  # staff spacing found before scaling (px), or None
        self.angle = angle        # skew corrected (degrees)
        self.scale = scale

    def crops(self):
        return [self.img[y0:y1, x0:x1] for y0, y1, x0, x1 in self.boxes]


def _pdf_document(path):
    try:
        import pypdfium2 as pdfium
    except ImportError:
        raise RuntimeError("PDF input needs pypdfium2: pip install pypdfium2") from None
    with open(path, "rb") as f:   # bytes: pdfium can't open every non-ASCII path itself
        data = f.read()
    try:
        return pdfium.PdfDocument(data)
    except Exception as e:  # noqa: BLE001  (PdfiumError: encrypted, damaged, not a PDF)
        raise ValueError(f"cannot read the PDF {os.path.basename(path)} ({e})") from None


def _image_frames(path):
    """Grayscale pages of an image file (a multi-page TIFF gives several),
    EXIF-rotated, transparency on white."""
    from PIL import Image, ImageOps, ImageSequence
    try:
        im = Image.open(path)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"cannot read the image {os.path.basename(path)} ({e})") from None
    out = []
    with im:
        for k, fr in enumerate(ImageSequence.Iterator(im)):
            if k >= MAX_PAGES:
                raise ValueError(f"{os.path.basename(path)}: more than {MAX_PAGES} pages")
            fr = fr.copy()
            if k == 0:
                fr = ImageOps.exif_transpose(fr)
            out.append(_to_gray(fr))
    return out


def _to_gray(fr):
    from PIL import Image
    if fr.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(fr, np.float32)
        lo, hi = float(a.min()), float(a.max())
        return np.clip(np.round((a - lo) * (255.0 / max(1e-6, hi - lo))), 0, 255).astype(np.uint8)
    if fr.mode in ("RGBA", "LA", "PA") or (fr.mode == "P" and "transparency" in fr.info):
        fr = fr.convert("RGBA")
        bg = Image.new("RGBA", fr.size, (255, 255, 255, 255))
        fr = Image.alpha_composite(bg, fr)
    return np.asarray(fr.convert("L"), np.uint8).copy()


def iter_pages(paths, check=None):
    """PageSource per page, in order (PDF pages, then each image / TIFF frame)."""
    for path in paths:
        name = os.path.basename(path)
        if path.lower().endswith(PDF_EXTS):
            doc = _pdf_document(path)
            try:
                n = len(doc)
                if n > MAX_PAGES:
                    raise ValueError(f"{name}: more than {MAX_PAGES} pages")
                for i in range(n):
                    if check:
                        check()
                    page = doc[i]
                    w_pt, h_pt = page.get_size()

                    def render(dpi, page=page, w_pt=w_pt, h_pt=h_pt):
                        dpi = min(dpi, MAX_PAGE_PX * 72.0 / max(1.0, w_pt, h_pt))
                        bm = page.render(scale=dpi / 72.0, grayscale=True)
                        a = np.asarray(bm.to_numpy())
                        a = a.reshape(a.shape[0], a.shape[1], -1)[..., 0]
                        return np.ascontiguousarray(a, np.uint8)
                    label = f"{name} p.{i + 1}" if n > 1 else name
                    yield PageSource(label, render(PROBE_DPI), render, PROBE_DPI, pdf_page=page)
                    page.close()
            finally:
                doc.close()
        else:
            frames = _image_frames(path)
            for i, g in enumerate(frames):
                if check:
                    check()
                yield PageSource(f"{name} p.{i + 1}" if len(frames) > 1 else name, g)


def flatten_light(gray, min_spread=25):
    """Divide out uneven lighting (photos: shadows, a lamp's falloff, a dark
    table around the page). A page lit evenly is returned unchanged."""
    h, w = gray.shape
    f = 0.25
    small = cv2.resize(gray, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    k = max(5, (min(small.shape) // 30) | 1)
    bg = cv2.dilate(small, np.ones((k, k), np.uint8))    # paper wins over ink strokes
    bg = cv2.blur(bg, (k, k))
    lo, hi = np.percentile(bg, (2, 98))
    if hi - lo < min_spread:
        return gray
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    out = gray.astype(np.float32) * (255.0 / np.maximum(bg, 1.0))
    return np.clip(out, 0, 255).astype(np.uint8)


def whiten(g):
    """Ink to black, paper to white. The paper level is the paper's median less
    2.5x its grain, so a photo's grey, grainy paper turns white too ;
    a clean page is only contrast-stretched."""
    s = g[::2, ::2].astype(np.float32)
    ink, mid = float(np.percentile(s, 0.5)), float(np.median(s))
    if mid - ink < 60:   # hardly any contrast (blank page): as the video path does
        return staves_.normalize(g, staves_.levels(g))
    pap = s[s > (ink + mid) / 2]
    paper = float(np.median(pap))
    grain = 1.4826 * float(np.median(np.abs(pap - paper)))
    hi = max(ink + 60.0, paper - 2.5 * grain)
    return np.clip((g.astype(np.float32) - ink) * (255.0 / (hi - ink)), 0, 255).astype(np.uint8)


def skew_angle(dark, max_deg=6.0):
    """Rotation (degrees, cv2 sign) that makes the staff lines horizontal: the
    angle whose horizontal ink profile is sharpest. 0.0 if under 0.05 deg."""
    h, w = dark.shape
    f = min(1.0, 1200.0 / max(h, w))
    small = cv2.resize(dark.astype(np.float32), (max(8, int(w * f)), max(8, int(h * f))),
                       interpolation=cv2.INTER_AREA)
    if small.mean() < 1e-4:
        return 0.0
    hh, ww = small.shape

    def sharp(a):
        M = cv2.getRotationMatrix2D((ww / 2.0, hh / 2.0), float(a), 1.0)
        r = cv2.warpAffine(small, M, (ww, hh), flags=cv2.INTER_LINEAR, borderValue=0)
        p = r.sum(1)
        return float(np.sum(np.diff(p) ** 2))

    best = max(np.arange(-max_deg, max_deg + 1e-9, 0.5), key=sharp)
    for step in (0.1, 0.02):
        best = max(np.arange(best - 5 * step, best + 5 * step + 1e-9, step), key=sharp)
    best = float(round(best, 2))
    return best if abs(best) >= 0.05 else 0.0


def rotate(gray, angle):
    """Rotate by `angle` degrees (cv2 sign), canvas enlarged, the new area the
    page's paper tone (white on a white page: on grey paper a white border
    would be taken for the paper, and the paper for ink, when binarizing)."""
    h, w = gray.shape
    paper = int(round(np.percentile(gray[::4, ::4], 95))) if gray.size else 255
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(round(h * s + w * c)), int(round(h * c + w * s))
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(gray, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=paper)


def _interline(staves):
    return float(np.median([s["S"] for s in staves])) if staves else None


DETECT_PX = 3500   # skew / curl / staves are found on the page at most this big


def _resize(g, f):
    if abs(f - 1.0) < 1e-3:
        return g
    return cv2.resize(g, (max(1, int(round(g.shape[1] * f))), max(1, int(round(g.shape[0] * f)))),
                      interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)


def _warp_like(img, warp, small_shape):
    """Apply a Dewarp found on a smaller copy of the page to `img`."""
    hs, ws = small_shape
    dy = warp.maps[1] - np.arange(hs, dtype=np.float32)[:, None]
    H, W = img.shape
    dyb = cv2.resize(dy, (W, H), interpolation=cv2.INTER_LINEAR) * (H / hs)
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(img, X, Y + dyb, cv2.INTER_LINEAR, borderValue=255)


def _scale_staff(s, fx, fy):
    return dict(s, ys=[y * fy for y in s["ys"]], top=s["top"] * fy, bot=s["bot"] * fy,
                S=s["S"] * fy, x0=int(round(s["x0"] * fx)), x1=int(round(s["x1"] * fx)),
                lw=max(1, int(round(s["lw"] * fy))))


def find_staves(g, n_staves=None):
    """staves_.find_staves on a page, made robust for photos: its line-spacing
    tolerance is tight, and noise or a beam touching a line can shift one line
    out of it at one scale but not another. Tries the page as is, at 0.8x and
    lightly blurred; keeps the reading with the most staves in systems of the
    page's size (see _reading_key). Returns (staves in g's coordinates,
    systems)."""
    best = None
    dg = staves_.binarize(g)
    for k, v in enumerate((g, _resize(g, 0.8), cv2.GaussianBlur(g, (3, 3), 0))):
        st = staves_.find_staves(dg if k == 0 else staves_.binarize(v))
        if v.shape != g.shape:
            st = [_scale_staff(s, g.shape[1] / v.shape[1], g.shape[0] / v.shape[0]) for s in st]
        st = true_size(st)
        sy = staves_.link_systems(dg, st, n_staves)[0] if st else []
        if n_staves:      # a hint: the reading that fits it best
            sy = [s for s in sy if len(s) == n_staves] or sy
        key = _reading_key(st, sy, n_staves) + (-k,)
        if best is None or key > best[0]:
            best = (key, st, sy)
    return best[1], best[2]


def true_size(staves):
    """The staves of a page's size: five evenly spaced rows under half the
    page's staff spacing are a beam group or a hairpin (two or three strokes
    with their edges), never a staff (a cue or ossia staff is about two
    thirds of the size)."""
    if len(staves) < 2:
        return staves
    s_med = float(np.median([s["S"] for s in staves]))
    return [s for s in staves if s["S"] >= 0.5 * s_med]


def _reading_key(staves, systems, n_staves=None):
    """How good a reading of a page's staves is: first the staves in systems
    of the page's size (the hint; with none, the most common size of the
    systems whose staves are joined), so that a false staff between a piano
    system's two staves, which leaves them three systems of one, loses to
    the reading that sees one system of two; then the staves found."""
    if n_staves:
        return (sum(len(s) for s in systems if len(s) == n_staves), len(staves))
    multi = [len(s) for s in systems if len(s) > 1]
    n = max(set(multi), key=lambda z: (multi.count(z) * z, z)) if multi else None
    return (sum(z for z in multi if z == n), len(staves))


def prepare_page(src, n_staves=None):
    """A PageSource -> Page at ~CANON_S px interline, straightened, with its
    systems found. Skew, curl and staves are found at the page's own (or the
    PDF probe's) resolution, where a noisy low-res photo still shows clean
    lines, and carried over to the final raster. No systems: none found."""
    native = src.gray
    d0 = min(1.0, DETECT_PX / max(native.shape))
    g = flatten_light(_resize(native, d0))
    dark = staves_.binarize(g)
    angle = skew_angle(dark)
    if angle:
        g = rotate(g, angle)
        dark = staves_.binarize(g)
    g, dark, outside = clear_outside(g, dark)
    staves, systems = find_staves(g, n_staves)
    warp = staves_.Dewarp(dark)        # page curl / wavy lines (photos of a book)
    if warp.maps is not None:
        st2, sy2 = find_staves(warp.apply(g), n_staves)
        if _reading_key(st2, sy2, n_staves) >= _reading_key(staves, systems, n_staves):
            staves = st2
        else:
            warp = None
    else:
        warp = None
    staves, warp = track_staves(g, dark, staves, warp)
    if staves:
        from . import geometry
        staves = geometry.trim_at_walls(dark if warp is None else staves_.binarize(_warp_like(g, warp, g.shape)),
                                        staves)
    S = _interline(staves)            # at detection resolution
    if src.render is not None:        # PDF: render again at the resolution that gives 20 px
        dpi = src.dpi * staves_.CANON_S / S if S else FALLBACK_DPI
        big = src.render(dpi)
        interline, scale = (S / d0 if S else None), dpi / src.dpi
        big = flatten_light(big)
    else:
        interline = S / d0 if S else None
        f = staves_.CANON_S / interline if interline else 1.0
        f = min(f, MAX_PAGE_PX / max(native.shape))
        big = flatten_light(native) if abs(f - 1.0) < 0.03 else flatten_light(_resize(native, f))
        scale = f if abs(f - 1.0) >= 0.03 else 1.0
    if angle:
        big = rotate(big, angle)
    if warp is not None:
        big = _warp_like(big, warp, g.shape)
    fx, fy = big.shape[1] / g.shape[1], big.shape[0] / g.shape[0]
    staves = [_scale_staff(s, fx, fy) for s in staves]
    if outside is not None:
        big = clear_outside(big, staves_.binarize(big), S * fy if S else staves_.CANON_S)[0]
    norm = whiten(big)
    if staves:
        from . import geometry
        norm = geometry.restore_ink(norm, staves)     # ink a glare spot washed out
    systems, links = staves_.link_systems(staves_.binarize(norm), staves, n_staves) if staves else ([], [])
    boxes = system_boxes(systems, norm.shape)
    page = Page(norm, systems, boxes, staves, interline, angle, scale)
    page.links = links
    return page


# ---------------------------------------------------------------- around the page
def clear_outside(g, dark, S=None):
    """Paper where a photo or scan shows what lies around the page (the
    table, a scanner's lid, black bars: geometry.outside_page), so staves
    don't run on into it and nothing there passes for a system's joint, nor
    darkens the page's levels. Returns (g, dark, mask or None); a page
    without any is returned as it is."""
    from . import geometry
    if S is None:
        S = geometry.spacing(dark)[0]
    m = geometry.outside_page(dark, S) if S else None
    if m is None:
        return g, dark, None
    g = g.copy()
    g[m] = 255
    return g, dark & ~m, m


# ---------------------------------------------------------------- staff tracks
BOW_MAX = 0.3      # staff spaces a line may bow before the page is straightened by its tracks


def track_staves(g, dark, staves, warp):
    """The staves again, followed strip by strip across the page
    (geometry.find_staves), for when the row-projection finder above misses
    some (lines a little bent, tilted, faint, blurred or uneven: a book's
    curl, an old plate, a phone photo) or takes the lines of five different
    staves for one staff (its spacing is then far from the page's).
    The tracks win when they find a staff the first reading missed, when a
    staff of the first reading is such a false one, or when they find the
    same staves but bent more than BOW_MAX spaces where nothing straightened
    them yet; their lines are then made straight (geometry.StaffWarp) if they
    bow. A staff only the first reading saw, at the page's spacing, keeps the
    first reading (a faint staff the tracks lost). Otherwise the first reading
    stands, unchanged. Returns (staves, warp) on g (the warp: None or .maps)."""
    from . import geometry
    tracks = geometry.find_staves(g, dark)
    if not tracks:
        return staves, warp
    s_t = float(np.median([t["S"] for t in tracks]))

    m1 = warp.maps[1] if warp is not None else None

    def gaps(o):
        # how far each track's top lies from staff o's. The first reading
        # was made on the page the dewarp straightened (if it took one), the
        # tracks on the page itself: on a curled page a staff's top there
        # and here can lie spaces apart, so then compare where its top line
        # lies on the page itself, at its middle
        if m1 is None:
            return [abs(o["top"] - t["top"]) for t in tracks]
        h, w = m1.shape
        xm = int(np.clip(round(0.5 * (o["x0"] + o["x1"])), 0, w - 1))
        yr = float(m1[int(np.clip(round(o["top"]), 0, h - 1)), xm])
        return [abs(yr - float(np.polyval(t["polys"][0], np.clip(xm, *t["span"])))) for t in tracks]

    def match(o):
        return next((t for t, d in zip(tracks, gaps(o)) if d < s_t and abs(o["S"] / t["S"] - 1) < 0.2), None)

    def seen(o):
        return match(o) is not None

    def wider(sts):
        # a staff's ends: the first reading measures them along rows, so it
        # stops early where the lines bend or tilt away from their row or
        # where binarizing broke them; the tracks follow the lines on (by
        # more than 2 spaces: then their ends win)
        out = []
        for o in sts:
            t = match(o)
            if t is not None and t["x0"] < o["x0"] - 2 * s_t:
                o = dict(o, x0=t["x0"])
            if t is not None and t["x1"] > o["x1"] + 2 * s_t:
                o = dict(o, x1=t["x1"])
            out.append(o)
        return out
    missed = [o for o in staves if not seen(o)]
    # a staff only the first reading saw, at the page's spacing, keeps the
    # first reading: a faint staff the tracks lost, or a whole staff beside
    # which a track went astray along its beams. Only a short piece of a
    # staff next to a track does not: that is lines read a line or two off
    # (a curled photo), and the tracks win
    wide = max((o["x1"] - o["x0"] for o in staves), default=0)
    lost = [o for o in missed if abs(o["S"] / s_t - 1) <= 0.2
            and (min(gaps(o)) > 4 * s_t or o["x1"] - o["x0"] >= 0.6 * wide)]
    if lost and len(tracks) <= len(staves):
        return wider(staves), warp
    bows = [geometry.bow(t) for t in tracks]
    bent = max(bows)
    new = _rows(tracks, s_t) > len(staves) - len(missed) or missed
    # the page-wide dewarp (one shift per column) can't level staves that
    # bend or lean each their own way (a photographed curl): when most
    # tracks bow, they straighten the page instead (one track bowing on a
    # flat page is more likely a track gone astray along a beam)
    curled = bent > BOW_MAX and (warp is None or float(np.median(bows)) > BOW_MAX)
    if not (new or curled):
        return wider(staves), warp
    keys = ("ys", "top", "bot", "S", "lw", "x0", "x1")
    flat = [{k: t[k] for k in keys} for t in tracks]   # where the warp puts their lines
    if bent > BOW_MAX:
        return flat, geometry.StaffWarp(tracks, g.shape)
    return flat, None


def _rows(tracks, S):
    """How many staves the tracks are (geometry.rows: pieces side by side
    at one height, within half a space, count once)."""
    from . import geometry
    return geometry.rows(tracks, 0.5)


def system_boxes(systems, shape):
    """Crop rectangle of each system: the margins the video chunks have (8.5
    spaces above, 6.5 below), never past half way to the next system.
    Systems too small for a crop get none."""
    return [b for b in (_system_box(systems, j, shape) for j in range(len(systems))) if b is not None]


def _system_box(systems, j, shape):
    h, w = shape
    sy = systems[j]
    S = float(np.mean([s["S"] for s in sy]))
    top, bot = sy[0]["top"], sy[-1]["bot"]
    up = top - staves_.MARGIN_TOP * S
    if j:
        up = max(up, (systems[j - 1][-1]["bot"] + top) / 2)
    lo = bot + staves_.MARGIN_BOT * S
    if j + 1 < len(systems):
        lo = min(lo, (bot + systems[j + 1][0]["top"]) / 2)
    x0 = min(s["x0"] for s in sy) - 3.0 * S   # the brace / bracket left of the staves
    x1 = max(s["x1"] for s in sy) + 1.0 * S
    y0, y1 = int(max(0, np.floor(up))), int(min(h, np.ceil(lo)))
    x0, x1 = int(max(0, np.floor(x0))), int(min(w, np.ceil(x1)))
    if y1 - y0 > 4 * S and x1 - x0 > 10 * S:
        return y0, y1, x0, x1
    return None


def central_system(page, n_staves=None):
    """For an image cut for one system (as benchmarks and the video reader
    give them): (crop, staves) of the system nearest the image's middle, or
    None when no system was found. n_staves: the staves the image was cut
    for (2: a piano system). A system of more, such as a voice staff above
    the piano that the image caught too and that the system's start barline
    joins to it, gives instead its n_staves staves in a row that make one
    part (staves.one_part: barlines through the gaps between them, not just
    the start barline) nearest the middle. (On a page the voice is part of
    the system; the image was cut for the piano.)"""
    systems = page.systems
    boxes = [(j, _system_box(systems, j, page.img.shape)) for j in range(len(systems))]
    boxes = [(j, b) for j, b in boxes if b is not None]
    if not boxes:
        return None
    cy = page.img.shape[0] / 2
    j, (y0, y1, x0, x1) = min(boxes, key=lambda jb: abs((jb[1][0] + jb[1][1]) / 2 - cy))
    sy = systems[j]
    if n_staves and len(sy) > n_staves:
        dark = staves_.binarize(page.img)
        rows = (min(s["top"] for s in page.staves), max(s["bot"] for s in page.staves))
        joined = [staves_.one_part(dark, a, b, rows) for a, b in zip(sy, sy[1:])]
        runs = [i for i in range(len(sy) - n_staves + 1) if all(joined[i:i + n_staves - 1])]
        if runs:
            i = min(runs, key=lambda i: abs((sy[i]["top"] + sy[i + n_staves - 1]["bot"]) / 2 - cy))
            split = systems[:j] + [[s] for s in sy[:i]] + [sy[i:i + n_staves]] + \
                [[s] for s in sy[i + n_staves:]] + systems[j + 1:]
            k = j + i
            box = _system_box(split, k, page.img.shape)
            if box is not None:
                (y0, y1, x0, x1), sy = box, split[k]
    return page.img[y0:y1, x0:x1], sy
