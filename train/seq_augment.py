"""Degradations for the sequence reader's training images.

The detector's degradations (degrade.py) must keep every pixel in place; the
sequence reader learns tokens, not positions, so it can also be shown what real
crops look like geometrically: a crop a little too wide or narrow, a slight
skew left by the page straightener, a photographed page's perspective and
light, blur and codec damage.

    img = augment(img, rng)                 # uint8, 20 px per staff space, 0 = ink

kinds (probabilities in KIND_P): clean, scan, video (degrade.py), camera
(perspective, uneven light, defocus, noise, JPEG), each then with mild
geometric jitter.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import degrade  # noqa: E402
from primavista.seq.read import batch_images, to_input  # noqa: E402,F401  (used by seq_train)

KIND_P = {"clean": 0.15, "scan": 0.40, "video": 0.20, "camera": 0.25}


def camera(img, rng):
    h, w = img.shape
    x = degrade.compose(img, rng, textured=rng.random() < 0.5, ink=rng.uniform(10, 80))
    # uneven light: a broad gradient and a soft shadow
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(ang) * gx / w + np.sin(ang) * gy / h) * rng.uniform(0, 70)
    x = x - grad + rng.uniform(-20, 20)
    if rng.random() < 0.3:
        cx, cy, r = rng.uniform(0, w), rng.uniform(-h, 2 * h), rng.uniform(0.3, 1.0) * w
        x -= rng.uniform(10, 60) * np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * r * r))
    # perspective: corners moved by up to ~4 % of the height / 2 % of the width
    d = np.array([[rng.uniform(-0.02, 0.02) * w, rng.uniform(-0.06, 0.06) * h] for _ in range(4)], np.float32)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, src + d)
    x = cv2.warpPerspective(x.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    # defocus / motion blur at the photo's resolution, sensor noise, JPEG
    s = rng.uniform(9, 18)
    x = degrade.resample(x, rng, s, codec_q=int(rng.integers(30, 90)),
                         blur=rng.uniform(0.3, 1.2), noise_sd=rng.uniform(1, 7))
    if rng.random() < 0.7:
        x = degrade.app_levels(x)
    return np.clip(x, 0, 255).astype(np.uint8)


def jitter(img, rng):
    """Geometric jitter of a canonical crop: margins, small rotation, scale."""
    h, w = img.shape
    out = img
    # crop margins (as a different page pipeline or a tight user crop would)
    if rng.random() < 0.5:
        l = int(rng.uniform(-0.01, 0.03) * w)
        r = int(rng.uniform(-0.01, 0.02) * w)
        t = int(rng.uniform(-0.03, 0.08) * h)
        b = int(rng.uniform(-0.03, 0.08) * h)
        pad = max(0, -l, -r, -t, -b)
        if pad:
            out = cv2.copyMakeBorder(out, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        H, W = out.shape
        out = out[pad + t:H - pad - b, pad + l:W - pad - r]
    if rng.random() < 0.4:      # the page step deskews: real crops tilt by 0.04-0.13 spaces (p50-p90)
        H, W = out.shape
        a = rng.normal(0, 0.4 if rng.random() < 0.1 else 0.12)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), a, 1.0)
        out = cv2.warpAffine(out, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
    return out


_WORDS = ("Edition", "Peters", "Co.", "Op.", "No.", "Lied", "Andante", "dolce", "cresc.", "rit.", "a tempo",
          "Ped.", "Leipzig", "Verlag", "Plate", "Wien", "London", "Paris", "Breitkopf", "sempre", "legato",
          "Allegretto", "poco", "Moderato", "Fine", "Coda", "zart", "leise", "der", "die", "und", "ich", "mein",
          "Herz", "love", "thee", "heart", "the", "my", "night")


def text_noise(img, rng):
    """Words and numbers in the top and bottom margins (publisher lines, page
    numbers, lyrics of a staff above, tempo words): text that is not in the
    target, as real crops have."""
    out = img.copy()
    h, w = out.shape
    S = 20.0
    for _ in range(int(rng.integers(1, 4))):
        n = int(rng.integers(1, 6))
        words = [str(rng.integers(1, 9999)) if rng.random() < 0.2 else _WORDS[int(rng.integers(len(_WORDS)))]
                 for _ in range(n)]
        txt = (" " if rng.random() < 0.6 else " - ").join(words)
        font = int(rng.choice([cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_SIMPLEX,
                               cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX | cv2.FONT_ITALIC]))
        scale = rng.uniform(0.9, 1.6) * S / 22.0
        thick = int(rng.integers(1, 3))
        (tw, th), _ = cv2.getTextSize(txt, font, scale, thick)
        if tw >= w - 10:
            continue
        x = int(rng.integers(0, w - tw))
        if rng.random() < 0.5:     # top margin (above the first staff at 8.5 spaces)
            y = int(rng.uniform(th + 2, 6.5 * S))
        else:                      # bottom margin (below the last staff, 6.5 spaces)
            y = int(rng.uniform(h - 5.0 * S, h - 4))
        cv2.putText(out, txt, (x, y), font, scale, int(rng.integers(0, 60)), thick, cv2.LINE_AA)
    return out


def augment(img, rng, kind=None):
    if kind is None:
        ks = list(KIND_P)
        kind = ks[int(rng.choice(len(ks), p=[KIND_P[k] for k in ks]))]
    if rng.random() < 0.35:
        img = text_noise(img, rng)
    if kind == "camera":
        out = camera(img, rng)
    else:
        out, _ = degrade.degrade(img, rng, kind)
    if kind != "clean" or rng.random() < 0.5:
        out = jitter(out, rng)
    return out

