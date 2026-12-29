"""PyTorch data pipeline for ReaderNet (train/train_reader.py).

A sample is one generated system (see train/README.md):
    NNNNNN.png        clean grayscale system, interline 20 px
    NNNNNN.mask.png   uint16 bit mask, bit i = taxonomy.MASK_NAMES[i]
    NNNNNN.json       ground truth (objects with class id, bbox, centre, ...)

Per sample (in a DataLoader worker):
  1. pick the net scale (16 px interline, +-8 % jitter: covers staff-finder error)
     and a crop window in source pixels, biased so it contains staff;
  2. degrade the crop with train/degrade.py (video 60 %, scan 20 %, clean 20 %;
     geometry unchanged, so labels stay valid) + brightness/contrast jitter;
  3. resize with the SAME function the runtime uses (primavista.net),
     small vertical shift, pad to the crop size;
  4. masks: every bit plane is area-resized and thresholded at 40 % coverage
     (thin 1.5 px lines survive the 0.8 scale), packed back into uint16;
  5. objects -> (cls, cx, cy, w, h) in net pixels.

Heatmaps / offset / size targets are built on the GPU from the object list
(`build_targets`): shipping 87 dense heatmaps per crop through worker IPC
would cost ~15 MB per sample.

Data workers do not import torch (`Feeder`, `val_items`): on Windows every
process that imports torch loads all of torch/lib's CUDA DLLs, ~1.5 GB of
commit charge per worker, which a 16 GB machine shared with the generator
cannot afford. With PRIMAVISTA_NO_TORCH=1 this module needs only numpy / cv2 /
degrade.py.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import taxonomy                                       # noqa: E402

NO_TORCH = os.environ.get("PRIMAVISTA_NO_TORCH") == "1"


def _resize_to_copy(img, scale):
    """Copy of primavista.net.resize_to for torch-free workers
    (net.py imports torch); train_reader checks at start that both agree."""
    h, w = img.shape[:2]
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    if (nh, nw) == (h, w):
        return img
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (nw, nh), interpolation=interp)


if NO_TORCH:
    torch = None
    Dataset = object
    resize_to = _resize_to_copy
else:
    import torch                                      # noqa: E402
    from torch.utils.data import Dataset              # noqa: E402
    from primavista import net as rnet        # noqa: E402
    resize_to = rnet.resize_to

CLASS_NAMES = list(taxonomy.NAMES)
CLASSES = dict(taxonomy.CLASSES)
MASK_NAMES = list(taxonomy.MASK_NAMES)
N_CLASSES, N_MASKS = len(CLASS_NAMES), len(MASK_NAMES)
SRC_INTERLINE = 20.0
NET_INTERLINE = 16.0
MAX_OBJS = 1024
MASK_COVER = 0.4             # coverage above which a resized mask pixel is "on"

try:                         # the generator's on-the-fly degradations
    import degrade as _degrade                        # noqa: E402
except Exception as e:       # pragma: no cover - only while degrade.py is being written
    _degrade = None
    _degrade_err = repr(e)


# ----------------------------------------------------------------------------
# ground-truth parsing (the one place that knows the json schema)

MIN_VISIBLE = 0.6           # objects cut by the chunk edge: below this visible fraction, no target


def parse_objects(js, min_visible=MIN_VISIBLE):
    """json -> float32 array (n, 5): cls, cx, cy, w, h in source pixels
    (continuous coordinates: pixel k covers [k, k+1)). "bbox" is the visible
    (clipped) box, "c" its centre; objects with clipped < min_visible are
    dropped (too little of the glyph shows to name it)."""
    out = []
    for o in js.get("objects", []):
        c = o.get("cls")
        if c is None or not (0 <= int(c) < N_CLASSES):
            continue
        if float(o.get("clipped", 1.0)) < min_visible:
            continue
        bb = o.get("bbox")
        if bb is not None:
            x0, y0, x1, y1 = (float(v) for v in bb)
            w, h = x1 - x0, y1 - y0
        else:
            w = h = 0.0
        ce = o.get("c") or o.get("center") or o.get("centre")
        if ce is not None:
            cx, cy = float(ce[0]), float(ce[1])
        elif bb is not None:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        else:
            continue
        out.append((int(c), cx, cy, max(w, 1.0), max(h, 1.0)))
    if not out:
        return np.zeros((0, 5), np.float32)
    return np.asarray(out, np.float32)


# ---------------------------------------------------------------- v2 targets
# Object rows of the v2 loader (parse_objects_v2), float32 (n, OBJ_COLS):
#   0 cls (training target class: octave variants mapped to their base when
#     compose=True), 1-4 cx, cy, w, h (true centre and full size, also for
#     symbols cut by the image edge), 5 peak (1 = a heat peak is taught here;
#     0 = only the Gaussian's tail, i.e. "don't care": centre outside the image
#     or too little of the glyph visible), 6-11 attributes (-1 = none):
#     beams, stem, pos, dots, grace, octave, 12 original class id.
OBJ_COLS = 13
ATTR_NAMES = ("beams", "stem", "pos", "dots", "grace", "octave")
ATTR_SIZES = (5, 3, 33, 3, 2, 5)
POS_MIN, POS_MAX = -12, 20                 # staff position (half spaces above the bottom line), clamped
BEAMS_OF_WDUR = {"8": 1, "16": 2, "32": 3, "64": 4, "128": 4, "256": 4}
STEM_OF = {None: 0, "up": 1, "down": 2}
# octave modifier: 0 none, 1 8 above, 2 8 below, 3 15 above, 4 15 below
OCT_OF = {"clef_G": 0, "clef_F": 0, "clef_C": 0, "clef_perc": 0, "clef_G8va": 1, "clef_G8vb": 2,
          "clef_F8vb": 2, "ottava_8va": 1, "ottava_8vb": 2, "ottava_15ma": 3, "ottava_15mb": 4}
# compositional labels: rare octave variants train their common base heatmap
# (+ the octave attribute); net.py renames detections back to the variant
COMPOSE = {"clef_G8vb": "clef_G", "clef_G8va": "clef_G", "clef_F8vb": "clef_F",
           "ottava_8vb": "ottava_8va", "ottava_15ma": "ottava_8va", "ottava_15mb": "ottava_8va"}
# how net.py turns (base class, octave attribute) back into a class name
# (null = that octave value is impossible for the base)
COMPOSE_DECODE = {"clef_G": ["clef_G", "clef_G8va", "clef_G8vb", None, None],
                  "clef_F": ["clef_F", None, "clef_F8vb", None, None],
                  "ottava_8va": [None, "ottava_8va", "ottava_8vb", "ottava_15ma", "ottava_15mb"]}
# An octave clef's box is its base clef's plus the 8 (interlines, measured on
# the renders: same width, same opposite edge). v2 training targets use the
# base glyph's box, so the clef channel has one geometry and the octave head
# finds the 8 just beyond it; net.read_attrs adds COMPOSE_BOX back.
OCT_EXT = {"clef_G8vb": ("bottom", {"Bravura": 0.88, "Gootville": 0.98, "Leipzig": 0.94, "Leland": 0.93,
                                    "Petaluma": 1.13}),
           "clef_G8va": ("top", {"Bravura": 0.89, "Gootville": 0.98, "Leipzig": 0.94, "Leland": 0.90,
                                 "Petaluma": 1.22}),
           "clef_F8vb": ("bottom", {"Bravura": 0.43, "Gootville": 0.98, "Leipzig": 0.67, "Leland": 0.50,
                                    "Petaluma": 1.27})}
COMPOSE_BOX = {"clef_G8vb": ["bottom", 0.95], "clef_G8va": ["top", 0.95], "clef_F8vb": ["bottom", 0.75]}
# octave clefs: a variant when any read point gives it >= tau (net.read_attrs).
# On the rare-symbol set (3k-step check) the mean of the points found 0/83
# G8vb, this rule 72/83 with 3 of 793 plain G clefs misread.
OCT_MAX = {"clef_G": 0.4, "clef_F": 0.4}
# tall or long symbols without a distinctive centre: elliptical Gaussians
ELONGATED = ("arpeggio", "hairpin")
MIN_KEEP = 0.15             # v2: visible fraction below which a cut object is ignored entirely
PEAK_VISIBLE = 0.3          # v2: visible fraction from which a cut object is a full target

# GT version 1 drew the arpeggio's box unrotated (Verovio draws the wiggle
# horizontally inside a rotate(-90) group): a flat box below the real, upright
# symbol. Metrics (x, y, w, h, SMuFL units) of wiggleArpeggiatoUp per font and
# the px per unit of normal-size glyphs (20 px per staff space) undo it.
_ARP_METRICS = {"Leipzig": (-6.34, 0.0), "Bravura": (-33.0, 0.0), "Leland": (-22.0, 0.0),
                "Petaluma": (-22.0, 0.0), "Gootville": (0.0, 54.0)}
_ARP_PX_PER_UNIT = 0.08


def arpeggio_box_v1(bb, font):
    """Upright box of an arpeggio whose GT-v1 box was left unrotated."""
    x0, y0, x1, y1 = bb
    gx, gy = _ARP_METRICS.get(font, (0.0, 0.0))
    px, py = x0 - gx * _ARP_PX_PER_UNIT, y1 + gy * _ARP_PX_PER_UNIT      # rotation pivot
    return (px - (py - y0), py - (x1 - px), px + (y1 - py), py + (px - x0))


def _note_attrs(n):
    """Attribute targets of a notehead from its note record."""
    pos = n.get("pos")
    return (BEAMS_OF_WDUR.get(str(n.get("wdur")), 0),
            STEM_OF.get(n.get("stem_dir"), 0),
            -1 if pos is None else int(np.clip(round(float(pos)), POS_MIN, POS_MAX)) - POS_MIN,
            min(int(n.get("dots") or 0), 2),
            1 if n.get("grace") else 0)


def parse_objects_v2(js, compose=True, min_keep=MIN_KEEP, peak_visible=PEAK_VISIBLE, reconstruct=True,
                     glyph_box=False):
    """json -> float32 (n, OBJ_COLS) (see OBJ_COLS), source pixels.

    Unlike parse_objects, symbols cut by the image edge are kept: their full
    extent along the cut axis is reconstructed from the visible fraction (a
    cut notehead's height from its staff position), so the target sits at the
    TRUE centre. Cut objects with less than `peak_visible` showing, or whose
    centre lies outside the image, only get a "don't care" region.
    reconstruct=False keeps the visible box (as parse_objects; for validation).
    glyph_box: an octave clef's box without its 8 (OCT_EXT; training targets)."""
    H, W = (js.get("size") or [None, None])[:2]
    notes = {n.get("id"): n for n in js.get("notes", []) or []}
    staves = js.get("staves") or []
    v1 = int(js.get("version", 1) or 1) < 2
    font = (js.get("render") or {}).get("font")
    il = interline_of(js)
    out = []
    for o in js.get("objects", []):
        c = o.get("cls")
        if c is None or not (0 <= int(c) < N_CLASSES):
            continue
        c = int(c)
        name = CLASS_NAMES[c]
        f = float(o.get("clipped", 1.0))
        if f < min_keep:
            continue
        bb = o.get("bbox")
        if bb is None:
            ce = o.get("c") or o.get("center") or o.get("centre")
            if ce is None:
                continue
            bb = (ce[0] - 0.5, ce[1] - 0.5, ce[0] + 0.5, ce[1] + 0.5)
        x0, y0, x1, y1 = (float(v) for v in bb)
        if v1 and name == "arpeggio":
            x0, y0, x1, y1 = arpeggio_box_v1((x0, y0, x1, y1), font)
        if glyph_box and name in OCT_EXT:
            side, per_font = OCT_EXT[name]
            e = min(per_font.get(font, float(np.median(list(per_font.values())))) * il, 0.4 * (y1 - y0))
            if side == "bottom":
                y1 -= e
            else:
                y0 += e
        w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        peak = 1.0
        if reconstruct and f < 0.98 and H and W:
            tt, tb = y0 <= 0.5, y1 >= H - 0.5
            tl, tr = x0 <= 0.5, x1 >= W - 0.5
            if tt != tb:
                full = min(h / max(f, 1e-3), 4 * h)
                cy = y1 - full / 2 if tt else y0 + full / 2
                h = full
            elif tl != tr:
                full = min(w / max(f, 1e-3), 4 * w)
                cx = x1 - full / 2 if tl else x0 + full / 2
                w = full
            if f < peak_visible:
                peak = 0.0
        attrs = [-1] * 6
        n = notes.get(o.get("owner")) if name.startswith("notehead_") else None
        if n is not None:
            attrs[:5] = _note_attrs(n)
            st = n.get("staff")
            if reconstruct and f < 0.98 and n.get("pos") is not None and st is not None \
                    and 0 <= st < len(staves):
                lines = staves[st].get("lines") or []
                ys = [(k, float(v)) for k, v in enumerate(lines) if isinstance(v, (int, float))]
                if ys:
                    k, y = ys[-1]
                    bottom = y + (4 - k) * il
                    cy = bottom - float(n["pos"]) * il / 2
        if name in OCT_OF:
            attrs[5] = OCT_OF[name]
        if H and W and not (0 <= cx < W and 0 <= cy < H):
            peak = 0.0
        ct = CLASSES[COMPOSE[name]] if (compose and name in COMPOSE) else c
        out.append((ct, cx, cy, w, h, peak, *attrs, c))
    if not out:
        return np.zeros((0, OBJ_COLS), np.float32)
    return np.asarray(out, np.float32)


def legacy_rows(objs5):
    """parse_objects rows (n, 5) -> v2 rows (every object a full target, no attributes)."""
    n = len(objs5)
    out = np.full((n, OBJ_COLS), -1.0, np.float32)
    out[:, :5] = objs5
    out[:, 5] = 1.0
    out[:, 12] = objs5[:, 0] if n else 0
    return out


def interline_of(js):
    """Staff interline of a sample in px (render.py: layout.S, = 20)."""
    v = js.get("interline") or (js.get("layout") or {}).get("S")
    return float(v) if v else SRC_INTERLINE


def staff_rows(js, shape):
    """(top, bottom) source-y extents of the staves, for crop biasing."""
    rows = []
    for st in js.get("staves", []) or []:
        ys = st.get("lines") or st.get("line_y") or st.get("y")
        if isinstance(ys, (list, tuple)):
            ys = [float(v) for v in ys if isinstance(v, (int, float))]   # null = line not rendered
            if ys:
                rows.append((min(ys), max(ys)))
        elif isinstance(st, dict) and "top" in st and "bottom" in st:
            rows.append((float(st["top"]), float(st["bottom"])))
    return rows


def unpack_mask(m16):
    """uint16 (H, W) -> uint8 (H, W, 16) with 0/255 per bit (bit i in channel i)."""
    m16 = np.ascontiguousarray(m16, dtype="<u2")
    h, w = m16.shape
    bits = np.unpackbits(m16.view(np.uint8).reshape(h, w, 2), axis=-1, bitorder="little")
    bits *= 255
    return bits


def pack_mask(on):
    """bool (H, W, 16) -> uint16 (H, W)."""
    h, w, _ = on.shape
    return np.packbits(on, axis=-1, bitorder="little").reshape(h, w * 2).view("<u2").reshape(h, w)


_BIT_LUTS = [np.where(np.arange(256) & (1 << b), 255, 0).astype(np.uint8) for b in range(8)]


def resize_mask_ref(m16, scale, out_hw=None):
    """Reference (numpy) version of resize_mask."""
    h, w = m16.shape
    nh, nw = out_hw if out_hw else (max(1, int(round(h * scale))), max(1, int(round(w * scale))))
    anyb = int(np.bitwise_or.reduce(m16, axis=None)) if m16.size else 0
    out = np.zeros((nh, nw), np.uint16)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    thr = max(1, int(255 * MASK_COVER))
    for b in range(16):
        if anyb >> b & 1:
            plane = ((m16 & np.uint16(1 << b)) != 0).view(np.uint8) * np.uint8(255)
            r = cv2.resize(plane, (nw, nh), interpolation=interp)
            out |= (r >= thr).view(np.uint8).astype(np.uint16) << np.uint16(b)
    return out


def resize_mask(m16, scale, out_hw=None):
    """Area-resize every bit plane and keep pixels covered >= MASK_COVER
    (bit-exact with resize_mask_ref, ~3x faster: byte planes + cv2 LUT /
    threshold / bitwise ops)."""
    h, w = m16.shape
    nh, nw = out_hw if out_hw else (max(1, int(round(h * scale))), max(1, int(round(w * scale))))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    thr = max(1, int(255 * MASK_COVER))
    m16 = np.ascontiguousarray(m16, dtype="<u2")
    by = m16.view(np.uint8).reshape(h, w, 2)
    out = np.zeros((nh, nw, 2), np.uint8)
    for half in range(2):
        src = np.ascontiguousarray(by[:, :, half])
        present = int(np.bitwise_or.reduce(src, axis=None)) if src.size else 0   # bits used
        if not present:
            continue
        acc = np.zeros((nh, nw), np.uint8)
        for b in range(8):
            if present >> b & 1:
                plane = cv2.LUT(src, _BIT_LUTS[b])
                r = cv2.resize(plane, (nw, nh), interpolation=interp)
                _, t = cv2.threshold(r, thr - 1, 1 << b, cv2.THRESH_BINARY)
                cv2.bitwise_or(acc, t, dst=acc)
        out[:, :, half] = acc
    return out.view("<u2").reshape(nh, nw)


def read_png(path, flags):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flags)


def list_samples(root):
    """Complete samples (json + png + mask.png) in a split folder, sorted."""
    root = Path(root)
    if not root.exists():
        return []
    names = {e.name for e in os.scandir(root)}
    ids = sorted(n[:-5] for n in names if n.endswith(".json") and not n.endswith(".mask.json"))
    return [root / i for i in ids if i + ".png" in names and i + ".mask.png" in names]


def load_sample(stem):
    stem = Path(stem)
    img = read_png(str(stem) + ".png", cv2.IMREAD_GRAYSCALE)
    m16 = read_png(str(stem) + ".mask.png", cv2.IMREAD_UNCHANGED)
    with open(str(stem) + ".json", encoding="utf-8") as f:
        js = json.load(f)
    if m16 is None or m16.dtype != np.uint16:
        m16 = (m16 if m16 is not None else np.zeros(img.shape, np.uint16)).astype(np.uint16)
    return img, m16, js


# ----------------------------------------------------------------------------
# degradation

def folder_groups(items, weights, repeat=None):
    """Sampling groups for folder shares: (cdf over groups, [(item indices,
    cdf of their repeat factors)]); folders without a share or without
    items are left out. items: sample stems (their parent is the folder)."""
    by = {}
    for i, p in enumerate(items):
        by.setdefault(str(Path(p).parent), []).append(i)
    ws, groups = [], []
    for folder, idx in by.items():
        w = weights.get(folder, 0.0)
        if w <= 0:
            continue
        idx = np.asarray(idx, np.int64)
        f = np.array([repeat.get(str(items[i]), 1.0) for i in idx]) if repeat else np.ones(len(idx))
        ws.append(w)
        groups.append((idx, np.cumsum(f)))
    if not groups:
        return None
    return np.cumsum(ws), groups


def parse_mix(spec, data):
    """'train=1,train_v3/camera=0.25' -> ([folders], {folder: share}),
    folders relative to `data` (the first is the main training root)."""
    folders, weights = [], {}
    for part in spec.split(","):
        if not part.strip():
            continue
        name, _, w = part.partition("=")
        f = Path(data) / name.strip()
        folders.append(f)
        weights[str(f)] = float(w) if w.strip() else 1.0
    return folders, weights


def degrade_crop(img, m16, rng, mix=(0.6, 0.2, 0.2), lowres=0.0):
    """Apply one of video / scan / clean degradations (train/degrade.py).
    Returns (img, m16, kind, noise). Pixels changed by synthetic cursors /
    highlight boxes / erasures go to mask bit cursor_or_noise. lowres: share
    of scans made at 8-13 px staff spacing (degrade.scan)."""
    u = rng.random()
    kind = "video" if u < mix[0] else ("scan" if u < mix[0] + mix[1] else "clean")
    if _degrade is None:
        return _fallback_degrade(img, kind, rng), m16, kind, None
    if lowres > 0:
        out, noise = _degrade.degrade(img, rng, kind, mask=m16, lowres=lowres)
    else:
        out, noise = _degrade.degrade(img, rng, kind, mask=m16)
    if noise is not None and noise.any():
        m16 = _degrade.apply_noise_bit(m16, noise)
    else:
        noise = None
    return out, m16, kind, noise


def drop_erased(objs, before, after, noise, x0=0, y0=0, min_kept=0.35, soft=False):
    """Objects (source px, crop offset x0, y0) that a synthetic erasure (the
    app's removed cursor strip) wiped out are not targets: among objects that
    touch noise pixels, keep those that still show >= min_kept of their ink.
    soft=True (v2 rows): keep them as "don't care" (peak 0) instead of
    dropping them, which would make them negatives."""
    if noise is None or len(objs) == 0:
        return objs
    keep = _erased_keep(objs, before, after, noise, x0, y0, min_kept)
    if soft:
        objs = objs.copy()
        objs[~keep, 5] = 0.0
        return objs
    return objs[keep]


def _erased_keep(objs, before, after, noise, x0, y0, min_kept):
    h, w = before.shape
    ink0 = (before < 128).view(np.uint8)
    kept = ((before < 128) & (after < 170)).view(np.uint8)
    nz = noise.astype(bool).view(np.uint8)
    I0, I1, IN = cv2.integral(ink0), cv2.integral(kept), cv2.integral(nz)
    keep = np.ones(len(objs), bool)
    for k, (c, cx, cy, bw, bh) in enumerate(objs[:, :5]):
        a = int(np.clip(cx - x0 - bw / 2, 0, w)), int(np.clip(cy - y0 - bh / 2, 0, h))
        b = int(np.clip(cx - x0 + bw / 2 + 1, 0, w)), int(np.clip(cy - y0 + bh / 2 + 1, 0, h))
        if b[0] <= a[0] or b[1] <= a[1]:
            continue
        box = lambda I: I[b[1], b[0]] - I[a[1], b[0]] - I[b[1], a[0]] + I[a[1], a[0]]  # noqa: E731
        if box(IN) == 0:
            continue
        n0 = box(I0)
        if n0 > 0 and box(I1) < min_kept * n0:
            keep[k] = False
    return keep


def _fallback_degrade(img, kind, rng):
    """Used only until train/degrade.py exists (mock testing)."""
    if kind == "clean":
        return img
    out = img.astype(np.float32)
    if kind == "video":
        f = rng.uniform(0.45, 0.8)
        h, w = img.shape
        out = cv2.resize(cv2.resize(out, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA),
                         (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 0.9))
        out += rng.normal(0, rng.uniform(3, 12), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    q = int(rng.integers(35, 90))
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)


def photometric(img, rng):
    """Brightness / contrast / gamma jitter that keeps ink dark and paper light."""
    if rng.random() < 0.2:
        return img
    x = np.arange(256, dtype=np.float32) / 255.0
    g = math.exp(rng.uniform(-0.35, 0.35))
    lo, hi = rng.uniform(0.0, 0.25), rng.uniform(0.8, 1.0)        # ink level, paper level
    lut = np.clip((lo + (hi - lo) * x ** g) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


# ----------------------------------------------------------------------------
# the dataset

class ReaderDataset(Dataset):
    """Random crops for training (train=True) or whole systems for validation
    (train=False: deterministic degradation seeded by index, no jitter)."""

    def __init__(self, root, train=True, crop=(448, 768), scale_jitter=0.08, mix=(0.6, 0.2, 0.2),
                 shift=6, seed=0, limit=None, degrade=True, rare_p=0.35, freq_sample=1500,
                 dynamic=False, virtual_len=1_000_000, refresh_s=300, items=None, exclude=None, cls_w=None,
                 v2=False, roots=None, repeat=None, margin=24, gpu_mask=False, lowres=0.0, weights=None):
        """dynamic=True (training while the generator still writes): every
        worker re-lists `root` every refresh_s seconds and samples uniformly
        from the current listing; __len__ is virtual_len. items: explicit list
        of sample stems instead of listing root; exclude: stem names (e.g. a
        validation holdout) never used.
        v2=True: v2 targets (parse_objects_v2: cut symbols, octave labels
        composed onto their base class, per-notehead attributes; validation
        keeps the visible boxes). roots: more split folders listed after `root`
        (exclude applies to `root` only). repeat: {sample path: repeat factor}
        for repeat-factor sampling (missing paths count 1). margin: net px
        around a training crop within which outside objects still get their
        Gaussian's tail (v2). gpu_mask: training items carry the source-
        resolution mask crop and its placement instead of the resized mask
        (masks_from_src resizes them on the GPU, bit-exact; saves ~25% of a
        worker's time per crop).
        weights: {folder: share} of training draws per folder (`root` and
        `roots`; others 0): a folder is drawn with its share (renormalized over
        folders that have samples), then a sample within it (by `repeat`).
        A sample's json "loader_mix" ([video, scan, clean] shares; already
        degraded data says [0, 0, 1]) replaces `mix` for it."""
        self.root = Path(root)
        self.roots = [Path(r) for r in roots] if roots else []
        self.weights = {str(Path(k)): float(v) for k, v in weights.items()} if weights else None
        self._groups = None
        self.v2, self.margin, self.gpu_mask = v2, margin, gpu_mask
        self.lowres = lowres if train else 0.0       # training crops only (validation unchanged)
        self.repeat = dict(repeat) if repeat else None
        self._cdf = None
        self.exclude = {Path(e).name for e in (exclude or ())}
        self.items = [Path(p) for p in items] if items is not None else self._list()
        if limit:
            self.items = self.items[:limit]
        self.limit, self.dynamic, self.virtual_len, self.refresh_s = limit, dynamic, virtual_len, refresh_s
        self._listed = time.time()
        self.train, self.crop, self.jitter, self.mix = train, crop, scale_jitter, mix
        self.shift, self.seed, self.degrade = shift, seed, degrade
        self.epoch = 0
        # class-balanced crops: with probability rare_p a crop is centred on an
        # object drawn with weight 1/sqrt(class frequency) (frequencies from a sample)
        self.rare_p = rare_p if train else 0.0
        self.cls_w = np.ones(N_CLASSES, np.float64)
        if cls_w is not None:
            self.cls_w = np.asarray(cls_w, np.float64)
        elif self.rare_p > 0 and self.items:
            cnt = np.zeros(N_CLASSES)
            r = random.Random(seed)
            for st in r.sample(self.items, min(freq_sample, len(self.items))):
                try:
                    with open(str(st) + ".json", encoding="utf-8") as f:
                        js = json.load(f)
                    o = parse_objects_v2(js)[:, 12] if v2 else parse_objects(js)[:, 0]
                    np.add.at(cnt, o.astype(int), 1)
                except Exception:
                    pass
            self.cls_freq = cnt
            self.cls_w = 1.0 / np.sqrt(np.maximum(cnt, 1.0))

    def _list(self):
        out = [p for p in list_samples(self.root) if p.name not in self.exclude]
        for r in self.roots:
            out += list_samples(r)
        return out

    def _parse(self, js):
        if self.v2:          # validation: the same objects and boxes as parse_objects
            return parse_objects_v2(js, reconstruct=self.train, glyph_box=self.train,
                                    min_keep=MIN_KEEP if self.train else MIN_VISIBLE)
        return parse_objects(js)

    def __len__(self):
        return self.virtual_len if self.dynamic else len(self.items)

    def set_epoch(self, e):
        self.epoch = e

    def _rng(self, i):
        if self.train:
            return np.random.default_rng((self.seed, self.epoch, i, random.getrandbits(32)))
        return np.random.default_rng((self.seed, 12345, i))

    def _pick(self, i, rng):
        if self.dynamic and time.time() - self._listed > self.refresh_s:
            items = self._list()
            if self.limit:
                items = items[:self.limit]
            if items:
                self.items = items
                self._cdf = None
                self._groups = None
            self._listed = time.time()
        if self.weights is not None and self.train:       # folder shares, then repeat factors
            if self._groups is None:
                self._groups = folder_groups(self.items, self.weights, self.repeat)
            if self._groups:
                g_cdf, groups = self._groups
                gi = int(np.searchsorted(g_cdf, rng.random() * g_cdf[-1], side="right"))
                idx, cdf = groups[min(gi, len(groups) - 1)]
                k = int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))
                return self.items[idx[min(k, len(idx) - 1)]]
        if self.repeat is not None and self.train:      # repeat-factor sampling
            if self._cdf is None or len(self._cdf) != len(self.items):
                self._cdf = np.cumsum([self.repeat.get(str(p), 1.0) for p in self.items])
            k = int(np.searchsorted(self._cdf, rng.random() * self._cdf[-1], side="right"))
            return self.items[min(k, len(self.items) - 1)]
        if not self.dynamic:
            return self.items[i]
        return self.items[int(rng.integers(len(self.items)))]

    n_errors = 0

    def multi(self, i, n):
        """n training crops from ONE loaded system (amortizes PNG decode and
        json parsing); each crop has its own window and degradation."""
        assert self.train
        rng = self._rng(i)
        for attempt in range(8):
            stem = self._pick(i, rng)
            try:
                img, m16, js = load_sample(stem)
                if img is None:
                    raise IOError(f"unreadable {stem}")
                objs = self._parse(js)
                src_il = interline_of(js)
                return [self._train_item(img, m16, js, objs, src_il, r) for r in rng.spawn(n)]
            except Exception as e:
                if not self.dynamic or attempt == 7:
                    raise
                ReaderDataset.n_errors += 1
                if ReaderDataset.n_errors <= 20:
                    print(f"reader_data: skipped {stem}: {type(e).__name__}: {e}",
                          file=sys.stderr, flush=True)

    def __getitem__(self, i):
        rng = self._rng(i)
        for attempt in range(8):
            stem = self._pick(i, rng)
            try:
                img, m16, js = load_sample(stem)
                if img is None:
                    raise IOError(f"unreadable {stem}")
                objs = self._parse(js)
                src_il = interline_of(js)
                if self.train:
                    return self._train_item(img, m16, js, objs, src_il, rng)
                return self._val_item(img, m16, objs, src_il, rng, i, js)
            except Exception as e:
                # training: a file still being written or an odd sample must not
                # stop the run; take another one (validation is a fixed set: raise)
                if not self.train or not self.dynamic or attempt == 7:
                    raise
                ReaderDataset.n_errors += 1
                if ReaderDataset.n_errors <= 20:
                    print(f"reader_data: skipped {stem}: {type(e).__name__}: {e}",
                          file=sys.stderr, flush=True)

    # -- validation: the whole system, like inference
    def _mix_of(self, js):
        m = js.get("loader_mix") if js else None
        return tuple(float(v) for v in m) if m and len(m) == 3 else self.mix

    def _val_item(self, img, m16, objs, src_il, rng, i, js=None):
        kind = "clean"
        if self.degrade:
            img0 = img
            img, m16, kind, noise = degrade_crop(img, m16, rng, self._mix_of(js))
            objs = drop_erased(objs, img0, img, noise)
        attrs = None
        if self.v2:
            objs = objs[objs[:, 5] > 0.5] if len(objs) else objs
            attrs = objs[:, 6:12].copy()
            objs = objs[:, [12, 1, 2, 3, 4]].copy()
        s = NET_INTERLINE / src_il
        small = resize_to(img, s)
        hn, wn = small.shape
        sx, sy = wn / img.shape[1], hn / img.shape[0]
        mk = resize_mask(m16, s, (hn, wn))
        o = objs.copy()
        o[:, 1] *= sx
        o[:, 2] *= sy
        o[:, 3] *= sx
        o[:, 4] *= sy
        out = {"img": small, "mask": mk, "objs": o, "scale": (sx, sy), "kind": kind,
               "src_shape": img.shape, "idx": i}
        if attrs is not None:
            out["attrs"] = attrs
        return out

    # -- training: random crop
    def _train_item(self, img, m16, js, objs, src_il, rng):
        ch, cw = self.crop
        s = NET_INTERLINE / src_il * (1.0 + rng.uniform(-self.jitter, self.jitter))
        H, W = img.shape
        # crop window in source pixels (with a margin so resize borders are clean)
        sh, sw = int(math.ceil(ch / s)) + 4, int(math.ceil(cw / s)) + 4
        x0 = int(rng.integers(0, max(1, W - sw + 1)))
        if len(objs) and rng.random() < self.rare_p:          # centre on a (rare) object
            w = self.cls_w[objs[:, 12 if self.v2 else 0].astype(int)]
            k = int(rng.choice(len(objs), p=w / w.sum()))
            cx = objs[k, 1] + rng.uniform(-0.35, 0.35) * sw
            x0 = int(np.clip(cx - sw / 2, 0, max(0, W - sw)))
        if H <= sh:
            y0 = 0
        else:
            rows = staff_rows(js, img.shape)
            if rows and rng.random() < 0.85:          # centre on a random staff
                t, b = rows[int(rng.integers(len(rows)))]
                cy = (t + b) / 2 + rng.normal(0, 2 * src_il)
                y0 = int(np.clip(cy - sh / 2, 0, H - sh))
            else:
                y0 = int(rng.integers(0, H - sh + 1))
        crop = img[y0:y0 + sh, x0:x0 + sw]
        mcrop = m16[y0:y0 + sh, x0:x0 + sw]
        kind = "clean"
        if self.degrade:
            crop0 = crop
            crop, mcrop, kind, noise = degrade_crop(crop, mcrop, rng, self._mix_of(js), lowres=self.lowres)
            objs = drop_erased(objs, crop0, crop, noise, x0, y0, soft=self.v2)
        crop = photometric(crop, rng)
        small = resize_to(crop, s)
        hn, wn = small.shape
        sx, sy = wn / crop.shape[1], hn / crop.shape[0]
        mk = None if self.gpu_mask else resize_mask(mcrop, s, (hn, wn))
        # place into the fixed crop canvas with a small random vertical shift
        dy = int(rng.integers(-self.shift, self.shift + 1)) if self.shift else 0
        oy = max(0, (ch - hn) // 2) + dy if hn < ch else dy
        out = np.full((ch, cw), 255, np.uint8)
        mout = np.zeros((ch, cw), np.uint16)
        ys, yd = max(0, -oy), max(0, oy)
        n_h = min(hn - ys, ch - yd)
        n_w = min(wn, cw)
        if n_h > 0:
            out[yd:yd + n_h, :n_w] = small[ys:ys + n_h, :n_w]
            if mk is not None:
                mout[yd:yd + n_h, :n_w] = mk[ys:ys + n_h, :n_w]
        o = objs.copy()
        if len(o):
            o[:, 1] = (o[:, 1] - x0) * sx
            o[:, 2] = (o[:, 2] - y0) * sy + (yd - ys)
            o[:, 3] *= sx
            o[:, 4] *= sy
            inside = (o[:, 1] >= 0) & (o[:, 1] < n_w) & (o[:, 2] >= yd) & (o[:, 2] < yd + max(n_h, 0))
            if self.v2:
                # objects whose centre is outside the shown region keep only their
                # Gaussian's tail (no peak): no false "nothing here" at the border
                m = self.margin
                near = (o[:, 1] >= -m) & (o[:, 1] < n_w + m) & (o[:, 2] >= yd - m) \
                    & (o[:, 2] < yd + max(n_h, 0) + m)
                o[~inside, 5] = 0.0
                o = o[near]
            else:
                o = o[inside]
        if self.gpu_mask:
            return {"img": out, "mask_src": np.ascontiguousarray(mcrop),
                    "mask_geo": (hn, wn, ys, yd, max(n_h, 0), n_w), "objs": o, "kind": kind}
        return {"img": out, "mask": mout, "objs": o, "kind": kind}


def collate_np(batch):
    """Training items -> numpy batch: img uint8 (B, 1, H, W), mask int16
    (B, H, W) holding the uint16 bits, objs float32 (B, n, 5), valid (B, n)."""
    B = len(batch)
    imgs = np.stack([b["img"] for b in batch])[:, None]
    extra = {}
    if "mask_src" in batch[0]:              # resized on the GPU (masks_from_src)
        hs = np.array([b["mask_src"].shape for b in batch], np.int32)
        src = np.zeros((B, hs[:, 0].max(), hs[:, 1].max()), np.int16)
        for i, b in enumerate(batch):
            src[i, :hs[i, 0], :hs[i, 1]] = b["mask_src"].view(np.int16)
        extra = {"mask_src": src, "mask_src_hw": hs, "mask_geo": np.array([b["mask_geo"] for b in batch], np.int32),
                 "mask_bits": np.array([int(np.bitwise_or.reduce(b["mask_src"], axis=None)) if b["mask_src"].size
                                        else 0 for b in batch], np.int64)}
        masks = np.zeros((B, 1, 1), np.int16)
    else:
        masks = np.stack([b["mask"].view(np.int16) for b in batch])
    n = min(MAX_OBJS, max([len(b["objs"]) for b in batch] + [1]))
    objs = np.zeros((B, n, batch[0]["objs"].shape[1] if batch[0]["objs"].ndim == 2 else 5), np.float32)
    valid = np.zeros((B, n), bool)
    for i, b in enumerate(batch):
        o = b["objs"][:n]
        objs[i, :len(o)] = o
        valid[i, :len(o)] = True
    return {"img": imgs, "mask": masks, "objs": objs, "valid": valid,
            "kind": [b["kind"] for b in batch], **extra}


def batch_to_torch(b):
    return {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v) for k, v in b.items()}


def collate_train(batch):
    return batch_to_torch(collate_np(batch))


def collate_val(batch):
    return batch          # whole systems of different sizes: one at a time


# ----------------------------------------------------------------------------
# torch-free worker processes

class _light_spawn:
    """Context for starting spawn-children that must not import torch: the
    children get PRIMAVISTA_NO_TORCH=1 and do not re-import the parent's __main__
    script (multiprocessing re-runs it via __main__.__file__ otherwise, and
    train_reader.py imports torch)."""

    # OpenBLAS reserves a buffer per thread at numpy import: ~600 MB of commit
    # per process on a 20-thread CPU; the workers do no BLAS work.
    ENV = {"PRIMAVISTA_NO_TORCH": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1"}

    def __enter__(self):
        self.main = sys.modules["__main__"]
        self.file = getattr(self.main, "__file__", None)
        self.env = {k: os.environ.get(k) for k in self.ENV}
        if self.file is not None:
            del self.main.__file__
        os.environ.update(self.ENV)
        return self

    def __exit__(self, *exc):
        if self.file is not None:
            self.main.__file__ = self.file
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return False


def _feed_worker(ds_kwargs, bs, wid, q, stop, per_load=2):
    import multiprocessing as mp
    import queue as _queue
    import traceback
    parent = mp.parent_process()
    try:
        cv2.setNumThreads(1)            # parallelism comes from the worker processes
        ds = ReaderDataset(**ds_kwargs)
        k = 0
        while not stop.is_set():
            items = []
            while len(items) < bs:
                idx = (wid * 1_000_003 + k * bs + len(items)) % max(1, len(ds))
                items += ds.multi(idx, min(per_load, bs - len(items)))
            b = collate_np(items)
            k += 1
            while not stop.is_set():
                try:
                    q.put(b, timeout=1.0)
                    break
                except _queue.Full:
                    if parent is not None and not parent.is_alive():     # trainer killed: exit too
                        return
    except Exception:
        q.put({"error": f"worker {wid}: " + traceback.format_exc()})


class Feeder:
    """Endless stream of training batches (numpy -> torch in the parent) from
    `workers` torch-free processes, each building whole batches of `bs`
    random crops from ReaderDataset(**ds_kwargs)."""

    def __init__(self, ds_kwargs, bs, workers, prefetch=3, per_load=2):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(maxsize=max(2, workers * prefetch))
        self.stop = ctx.Event()
        self.procs = []
        with _light_spawn():
            for w in range(workers):
                p = ctx.Process(target=_feed_worker,
                                args=(ds_kwargs, bs, w, self.q, self.stop, per_load),
                                daemon=True, name=f"feed{w}")
                p.start()
                self.procs.append(p)

    def get(self, timeout=900):
        import queue as _queue
        t0 = time.time()
        while True:
            try:
                b = self.q.get(timeout=10)
                break
            except _queue.Empty:
                dead = [p.name for p in self.procs if not p.is_alive()]
                if len(dead) == len(self.procs) or time.time() - t0 > timeout:
                    raise RuntimeError(f"no batch from the data workers (dead: {dead})")
        if "error" in b:
            raise RuntimeError(b["error"])
        return batch_to_torch(b)

    def __iter__(self):
        while True:
            yield self.get()

    def close(self):
        self.stop.set()
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


_VAL_DS = None


def _val_init(ds_kwargs):
    global _VAL_DS
    _VAL_DS = ReaderDataset(**ds_kwargs)


def _val_get(i):
    return _VAL_DS[i]


def val_items(ds_kwargs, n, workers=2):
    """Yield [item] for the n validation systems in order, prepared by a
    short-lived pool of torch-free processes."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with _light_spawn():
        pool = ctx.Pool(workers, initializer=_val_init, initargs=(ds_kwargs,))
    try:
        for it in pool.imap(_val_get, range(n)):
            yield [it]
    finally:
        pool.terminate()
        pool.join()


# ----------------------------------------------------------------------------
# GPU-side targets

def to_input(img_u8_t):
    """uint8 tensor (B, 1, H, W), 0 ink -> float ink = 1 (same as net.to_input)."""
    return (255.0 - img_u8_t.float()) * (1.0 / 255.0)


def unpack_mask_t(m16, n=N_MASKS):
    """int16 tensor (B, H, W) holding uint16 bits -> float (B, n, H, W), in
    channels-last memory (like the net's outputs)."""
    m = m16.to(torch.int32) & 0xFFFF
    bits = torch.arange(n, device=m.device, dtype=torch.int32)
    return ((m[..., None] >> bits) & 1).float().permute(0, 3, 1, 2)


def sigma_cells(w, h, stride=2):
    """Gaussian sigma (in heat cells) tied to object size (net px)."""
    return (0.12 * torch.sqrt((w / stride).clamp(min=1) * (h / stride).clamp(min=1))).clamp(0.6, 3.0)


def build_targets(objs, valid, n_classes, hh, hw, stride=2, net_interline=NET_INTERLINE, R=9):
    """objs (B, N, 5) = cls, cx, cy, w, h (net px), valid (B, N) ->
    heat (B, K, hh, hw) CenterNet Gaussians (peak 1 at the centre cell),
    ind (B, N) flat cell index, reg (B, N, 4) = dx, dy, w/il, h/il, rmask (B, N)."""
    dev = objs.device
    B, N, _ = objs.shape
    heat = torch.zeros(B * hh * hw * n_classes, device=dev)      # NHWC buffer -> channels-last view
    cls = objs[..., 0].long().clamp(0, n_classes - 1)
    gx, gy = objs[..., 1] / stride, objs[..., 2] / stride
    ix, iy = gx.floor().long(), gy.floor().long()
    ok = valid & (ix >= 0) & (ix < hw) & (iy >= 0) & (iy < hh)
    sig = sigma_cells(objs[..., 3], objs[..., 4], stride)
    if ok.any():
        b_idx = torch.arange(B, device=dev).view(B, 1).expand(B, N)[ok]
        c, x, y, s = cls[ok], ix[ok], iy[ok], sig[ok]
        r = torch.arange(-R, R + 1, device=dev)
        dy_, dx_ = torch.meshgrid(r, r, indexing="ij")
        dx_, dy_ = dx_.reshape(1, -1), dy_.reshape(1, -1)
        g = torch.exp(-(dx_ ** 2 + dy_ ** 2) / (2 * s.view(-1, 1) ** 2))
        X, Y = x.view(-1, 1) + dx_, y.view(-1, 1) + dy_
        inb = (X >= 0) & (X < hw) & (Y >= 0) & (Y < hh) & (g > 1e-3)
        flat = ((b_idx.view(-1, 1) * hh + Y.clamp(0, hh - 1)) * hw + X.clamp(0, hw - 1)) * n_classes \
            + c.view(-1, 1)
        heat.scatter_reduce_(0, flat[inb], g[inb], reduce="amax")
    heat = heat.view(B, hh, hw, n_classes).permute(0, 3, 1, 2)
    ind = (iy.clamp(0, hh - 1) * hw + ix.clamp(0, hw - 1))
    reg = torch.stack([gx - ix, gy - iy, objs[..., 3] / net_interline, objs[..., 4] / net_interline], -1)
    return heat, ind, reg, ok


ELONGATED_IDS = [CLASSES[n] for n in ELONGATED]


def sigma_xy_cells(cls, w, h, stride=2):
    """Per-axis Gaussian sigmas (heat cells): round for most classes; for tall
    or long symbols without a distinctive centre (ELONGATED) the sigma grows
    with the extent along each axis, so a centre a little off along the long
    axis is not punished like a wrong symbol."""
    s = sigma_cells(w, h, stride)
    el = torch.isin(cls, torch.tensor(ELONGATED_IDS, device=cls.device))
    sx = torch.where(el, (0.15 * w / stride).clamp(0.6, 4.5), s)
    sy = torch.where(el, (0.15 * h / stride).clamp(0.6, 4.5), s)
    return sx, sy


def build_targets_v2(objs, valid, n_classes, hh, hw, stride=2, net_interline=NET_INTERLINE, R=9,
                     soft_peak=0.9):
    """v2 rows (B, N, OBJ_COLS) (net px) -> heat, ind, reg, ok as build_targets
    plus attrs (B, N, 6) long (-1 = no target).

    Objects with peak = 1 whose centre cell is on the map are positives (peak 1,
    regression, attributes). Every other row within R cells only draws its
    Gaussian, with the maximum `soft_peak` < 1: never a positive, and the
    focal loss's (1 - y)^4 makes the region nearly "don't care" (a symbol cut
    by the crop or with too little ink showing is not a negative)."""
    dev = objs.device
    B, N, _ = objs.shape
    heat = torch.zeros(B * hh * hw * n_classes, device=dev)
    cls = objs[..., 0].long().clamp(0, n_classes - 1)
    gx, gy = objs[..., 1] / stride, objs[..., 2] / stride
    ix, iy = gx.floor().long(), gy.floor().long()
    on_map = (ix >= 0) & (ix < hw) & (iy >= 0) & (iy < hh)
    ok = valid & on_map & (objs[..., 5] > 0.5)
    draw = valid & (ix >= -R) & (ix < hw + R) & (iy >= -R) & (iy < hh + R)
    sx, sy = sigma_xy_cells(cls, objs[..., 3], objs[..., 4], stride)
    amp = torch.where(ok, torch.ones_like(sx), torch.full_like(sx, soft_peak))
    if draw.any():
        b_idx = torch.arange(B, device=dev).view(B, 1).expand(B, N)[draw]
        c, x, y = cls[draw], ix[draw], iy[draw]
        r = torch.arange(-R, R + 1, device=dev)
        dy_, dx_ = torch.meshgrid(r, r, indexing="ij")
        dx_, dy_ = dx_.reshape(1, -1), dy_.reshape(1, -1)
        g = amp[draw].view(-1, 1) * torch.exp(-dx_ ** 2 / (2 * sx[draw].view(-1, 1) ** 2)
                                              - dy_ ** 2 / (2 * sy[draw].view(-1, 1) ** 2))
        X, Y = x.view(-1, 1) + dx_, y.view(-1, 1) + dy_
        inb = (X >= 0) & (X < hw) & (Y >= 0) & (Y < hh) & (g > 1e-3)
        flat = ((b_idx.view(-1, 1) * hh + Y.clamp(0, hh - 1)) * hw + X.clamp(0, hw - 1)) * n_classes \
            + c.view(-1, 1)
        heat.scatter_reduce_(0, flat[inb], g[inb], reduce="amax")
    heat = heat.view(B, hh, hw, n_classes).permute(0, 3, 1, 2)
    ind = (iy.clamp(0, hh - 1) * hw + ix.clamp(0, hw - 1))
    reg = torch.stack([gx - ix, gy - iy, objs[..., 3] / net_interline, objs[..., 4] / net_interline], -1)
    attrs = torch.where(ok.unsqueeze(-1), objs[..., 6:12].round().long(), torch.full_like(ind, -1).unsqueeze(-1))
    return heat, ind, reg, ok, attrs


# ----------------------------------------------------------------------------
# repeat-factor sampling (LVIS): a system with a class present in a fraction
# f_c < t of all systems is drawn sqrt(t / f_c) times as often (capped)

def _presence(stem):
    try:
        with open(str(stem) + ".json", encoding="utf-8") as f:
            o = parse_objects_v2(json.load(f))
        v = np.zeros(N_CLASSES, bool)
        v[o[:, 12].astype(int)] = True
        return np.packbits(v)
    except Exception:
        return None


def class_presence(items, cache=None, workers=2):
    """items -> bool (n, N_CLASSES): which classes each system contains.
    cache: .npz path reused and extended across runs."""
    keys = [str(p) for p in items]
    known = {}
    if cache and Path(cache).exists():
        # read and close: Windows cannot replace a file that is still open
        with np.load(cache, allow_pickle=False) as z:
            known = dict(zip(z["keys"].tolist(), np.array(z["bits"])))
    todo = [k for k in keys if k not in known]
    if todo:
        if workers > 1 and len(todo) > 2000:
            import multiprocessing as mp
            with _light_spawn():
                pool = mp.get_context("spawn").Pool(workers)
            try:
                res = pool.map(_presence, todo, chunksize=256)
            finally:
                pool.terminate()
                pool.join()
        else:
            res = [_presence(k) for k in todo]
        nb = (N_CLASSES + 7) // 8
        for k, r in zip(todo, res):
            known[k] = r if r is not None else np.zeros(nb, np.uint8)
        if cache:
            ks = sorted(known)
            tmp = str(cache) + ".tmp.npz"
            np.savez(tmp, keys=np.array(ks), bits=np.stack([known[k] for k in ks]))
            os.replace(tmp, cache)
    bits = np.stack([known[k] for k in keys]) if keys else np.zeros((0, (N_CLASSES + 7) // 8), np.uint8)
    return np.unpackbits(bits, axis=1)[:, :N_CLASSES].astype(bool)


def repeat_factors(presence, t=0.1, cap=8.0):
    """bool (n, K) -> per-system repeat factor max(1, max_c sqrt(t / f_c)) (<= cap)."""
    f = presence.mean(0)
    rc = np.where(f > 0, np.sqrt(t / np.maximum(f, 1e-12)), 1.0)
    rc = np.clip(rc, 1.0, cap)
    r = np.where(presence, rc[None, :], 1.0).max(1) if len(presence) else np.zeros(0)
    return r, f


# ----------------------------------------------------------------------------
# mask resize on the GPU (bit-exact with resize_mask for downscaling)

_AREA = {}


def area_matrix(src, dst, device):
    """(dst, src) weights of an area (box) resize: overlap of output pixel i,
    [i * r, (i + 1) * r) with r = src / dst, and source pixel j, divided by r
    (what cv2's INTER_AREA computes for a downscale). Built on `device`."""
    key = (src, dst, str(device))
    w = _AREA.get(key)
    if w is None:
        r = src / dst
        i = torch.arange(dst, device=device, dtype=torch.float64)[:, None]
        j = torch.arange(src, device=device, dtype=torch.float64)[None, :]
        w = ((torch.minimum((i + 1) * r, j + 1) - torch.maximum(i * r, j)).clamp(min=0) / r).float()
        if len(_AREA) > 512:
            _AREA.clear()
        _AREA[key] = w
    return w


def area_taps(src, dst, device):
    """The non-zero band of area_matrix: (dst, T) source indices and weights."""
    key = ("taps", src, dst, str(device))
    v = _AREA.get(key)
    if v is None:
        A = area_matrix(src, dst, device)
        T = int(math.ceil(src / dst)) + 1
        j0 = torch.floor(torch.arange(dst, device=device, dtype=torch.float64) * (src / dst)).long()
        idx = (j0[:, None] + torch.arange(T, device=device)[None, :]).clamp(max=src - 1)
        wts = A.gather(1, idx)
        wts = torch.where(j0[:, None] + torch.arange(T, device=device)[None, :] <= src - 1, wts,
                          torch.zeros_like(wts))
        v = _AREA[key] = (idx, wts)
    return v


def _area_resize(P, hn, wn):
    """(k, h, w) float -> (k, hn, wn) area downscale (separable, banded)."""
    k, h, w = P.shape
    ix, wx = area_taps(w, wn, P.device)
    P = (P[:, :, ix] * wx).sum(-1)                         # (k, h, wn)
    iy, wy = area_taps(h, hn, P.device)
    return (P[:, iy, :] * wy[None, :, :, None]).sum(2)    # (k, hn, wn)


def masks_from_src(src, hw, geo, present, ch, cw, device):
    """Batch of source-resolution mask crops (collate_np with gpu_mask items)
    -> int16 (B, ch, cw) like the CPU path's "mask": every bit plane area-resized
    to (hn, wn), on where coverage >= MASK_COVER (as resize_mask), placed in the
    crop canvas."""
    src = src.to(device, non_blocking=True)
    B = src.shape[0]
    out = torch.zeros((B, ch, cw), dtype=torch.int32, device=device)
    bits = torch.arange(N_MASKS, device=device, dtype=torch.int32)
    thr = (max(1, int(255 * MASK_COVER)) - 0.5) / 255.0     # cv2: round(255 * cover) >= int(255 * MASK_COVER)
    if True:
        for b in range(B):
            h, w = int(hw[b, 0]), int(hw[b, 1])
            hn, wn, ys, yd, n_h, n_w = (int(v) for v in geo[b])
            if n_h <= 0 or h == 0 or w == 0:
                continue
            m = src[b, :h, :w].to(torch.int32) & 0xFFFF
            use = [k for k in range(N_MASKS) if int(present[b]) >> k & 1]
            if not use:
                continue
            ub = bits[use]
            P = ((m[None] >> ub.view(-1, 1, 1)) & 1).float()          # (k, h, w)
            if hn < h and wn < w:
                on = _area_resize(P, hn, wn) >= thr
            else:                                                     # upscaling: bilinear as cv2
                R = torch.nn.functional.interpolate(P[None], size=(hn, wn), mode="bilinear",
                                                    align_corners=False)[0]
                on = R >= thr
            v = (on.to(torch.int32) << ub.view(-1, 1, 1)).sum(0)      # (hn, wn)
            out[b, yd:yd + n_h, :n_w] = v[ys:ys + n_h, :n_w]
    return out.to(torch.int16)
