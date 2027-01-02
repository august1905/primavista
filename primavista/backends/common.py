"""What every ReaderNet backend shares around the network itself, in NumPy
and OpenCV only (no torch): the input preparation, the tiling of wide
chunks, the peak decoding of the class heatmaps and the mask resizing.

These mirror primavista.net (the PyTorch reference: to_gray, resize_to,
resize_channels, resize_split, to_input, pad32, tile_starts, decode_heat,
infer) step for step, so that a backend gives the same objects and masks as
net.infer; tests/test_backends.py checks that they agree."""
from __future__ import annotations

import math
import os

import cv2
import numpy as np


def default_threads():
    """Threads for one inference: $PRIMAVISTA_THREADS, else as primavista.net
    (6-8 is fastest on a laptop with performance and efficiency cores; more
    land on the slow cores)."""
    env = os.environ.get("PRIMAVISTA_THREADS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    n = os.cpu_count() or 4
    return max(1, min(8, n // 2))


def to_gray(img):
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def resize_to(img, scale):
    """Resize a uint8 image by `scale` (area to shrink, linear to enlarge)."""
    h, w = img.shape[:2]
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    if (nh, nw) == (h, w):
        return img
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (nw, nh), interpolation=interp)


def resize_channels(a, size_wh, interp):
    """cv2.resize of an (H, W, C) array with any C, in groups of 4."""
    if a.ndim == 2:
        a = a[:, :, None]
    C = a.shape[2]
    if C <= 4:
        r = cv2.resize(a, size_wh, interpolation=interp)
        return r if r.ndim == 3 else r[:, :, None]
    parts = []
    for i in range(0, C, 4):
        r = cv2.resize(np.ascontiguousarray(a[:, :, i:i + 4]), size_wh, interpolation=interp)
        parts.append(r if r.ndim == 3 else r[:, :, None])
    return np.concatenate(parts, 2)


def resize_split(a, size_wh, interp):
    """The channels of resize_channels(a, size_wh, interp) apart, as a list
    of (h, w) arrays: the same resizes, each group of 4 split as it comes, so
    the whole (h, w, C) result is never held at once (net.resize_split)."""
    if a.ndim == 2:
        a = a[:, :, None]
    C = a.shape[2]
    out = []
    for i in range(0, C, 4):
        g = a if C <= 4 else np.ascontiguousarray(a[:, :, i:i + 4])
        r = cv2.resize(g, size_wh, interpolation=interp)
        del g
        if r.ndim == 2:
            out.append(r)
            continue
        try:
            out += list(cv2.split(r))
        except cv2.error:                        # builds limited in channels
            out += list(np.moveaxis(r, 2, 0).copy())
    return out


def to_input(img_u8):
    """uint8 gray (0 ink, 255 paper) -> float32 with ink = 1."""
    return (255.0 - img_u8.astype(np.float32)) * (1.0 / 255.0)


def pad32(a, mult=32):
    h, w = a.shape
    ph, pw = (-h) % mult, (-w) % mult
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw)))
    return a


def tile_starts(W, tile_w, overlap):
    step = max(32, tile_w - 2 * overlap) // 32 * 32
    starts = list(range(0, max(0, W - tile_w) + 1, step))
    if starts[-1] + tile_w < W:
        starts.append(W - tile_w)
    return starts


def forward_tiled(run, x, max_pixels, tile_w, overlap):
    """Run `run` (a (1, 1, H, W) float32 array -> (heat NCHW, reg NCHW,
    mask NHWC)) on the whole padded input or in overlapping tiles cut along
    x, as net._forward_tiled does."""
    _, _, H, W = x.shape
    tile_w = max(256, (tile_w // 32) * 32)
    overlap = max(32, (overlap // 32) * 32)
    if H * W <= max_pixels or W <= tile_w:
        return run(x)
    starts = tile_starts(W, tile_w, overlap)
    n = len(starts)
    bounds = [0] + [int(round((starts[i + 1] + starts[i] + tile_w) / 64.0)) * 32
                    for i in range(n - 1)] + [W]
    heat = reg = mask = None
    for i, s in enumerate(starts):
        h_, r_, m_ = run(np.ascontiguousarray(x[..., s:s + tile_w]))
        if heat is None:
            heat = np.empty((1, h_.shape[1], H // 2, W // 2), h_.dtype)
            reg = np.empty((1, r_.shape[1], H // 2, W // 2), r_.dtype)
            mask = np.empty((1, H, W, m_.shape[3]), m_.dtype)
        a, b = bounds[i], bounds[i + 1]
        heat[..., a // 2:b // 2] = h_[..., (a - s) // 2:(b - s) // 2]
        reg[..., a // 2:b // 2] = r_[..., (a - s) // 2:(b - s) // 2]
        mask[:, :, a:b] = m_[:, :, a - s:b - s]
        del h_, r_, m_                       # not held while the next tile runs
    return heat, reg, mask


def _logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _top(v, k):
    """Indices of the k largest values, largest first (torch.topk)."""
    return np.argsort(-v, kind="stable")[:k]


def decode_heat(heat, reg, thresholds, max_objects=4000, stride=2, max_candidates=200_000):
    """Peaks of the class heatmaps: heat (K, h, w) logits, reg (4, h, w).
    Returns rows (cls, cx, cy, w, h, score) in NET pixels, w/h in
    interlines: net.decode_heat on (h, w, K) views, in the same order."""
    K, h, w = heat.shape
    thr = np.asarray([_logit(t) for t in thresholds], np.float32)
    c, y, x = np.nonzero(heat > thr[:, None, None])
    if c.size == 0:
        return np.zeros((0, 6), np.float32)
    order = np.lexsort((c, x, y))            # torch's nonzero on (h, w, K): by y, then x, then class
    c, y, x = c[order], y[order], x[order]
    v = heat[c, y, x]
    if v.shape[0] > max_candidates:
        top = _top(v, max_candidates)
        y, x, c, v = y[top], x[top], c[top], v[top]
    keep = np.ones(v.shape, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                ny, nx = y + dy, x + dx
                inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
                n = heat[c, np.clip(ny, 0, h - 1), np.clip(nx, 0, w - 1)]
                # strict on one side so a plateau of equal values yields one peak
                keep &= ((v > n) if (dy, dx) < (0, 0) else (v >= n)) | ~inside
    y, x, c, v = y[keep], x[keep], c[keep], v[keep]
    if v.shape[0] > max_objects:
        top = _top(v, max_objects)
        y, x, c, v = y[top], x[top], c[top], v[top]
    r = reg[:, y, x].T.astype(np.float32)    # (n, 4)
    cx = (x.astype(np.float32) + np.clip(r[:, 0], 0, 1)) * stride
    cy = (y.astype(np.float32) + np.clip(r[:, 1], 0, 1)) * stride
    v = v.astype(np.float32)
    score = (1.0 / (1.0 + np.exp(-v))).astype(np.float32)
    return np.stack([c.astype(np.float32), cx, cy, np.maximum(r[:, 2], 0), np.maximum(r[:, 3], 0), score], 1)


def objects(det, names, sx, sy, il_net):
    """Decoded rows -> [(class_id, class_name, cx, cy, w, h, score)] in the
    ORIGINAL image's pixels, sorted by x then y (as net.infer)."""
    out = []
    for c, cx, cy, bw, bh, sc in det:
        c = int(c)
        out.append((c, names[c], float(cx / sx), float(cy / sy),
                    float(bw * il_net / sx), float(bh * il_net / sy), float(sc)))
    out.sort(key=lambda o: (o[2], o[3]))
    return out


def masks_to_image(mask_u8, mask_names, W, H):
    """Net-resolution uint8 masks (h, w, M) -> {name: (H, W) uint8} at the
    image's size (linear resizes of 4 channels at a time, as net.infer)."""
    chans = resize_split(np.ascontiguousarray(mask_u8), (W, H), cv2.INTER_LINEAR)
    return {name: chans[i] for i, name in enumerate(mask_names)}
