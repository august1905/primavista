"""Degradations of the sequence reader's training images, run on the training
device.

The CPU path (seq_augment.augment) costs ~0.3 s per system on one core at the
canonical 20 px per staff space, so a GPU that trains on 50-300 systems per
second would need 15-90 cores to feed it. Here the data loader only decodes
the crop and adds the cheap margin text and geometric jitter (raw_sample); the
photometric degradations run on the GPU with the same recipes as degrade.py
(scan, video) and seq_augment.camera, then each image is resized to the
model's scale and batched.

    aug = GpuAug(cfg, device, seed)
    img, mask = aug(u8, sizes)     # uint8 (B, H, W) padded crops (255 = paper), [(h, w)]

JPEG is reproduced exactly where it loses information: 8x8 block DCT and
quantisation with the IJG-scaled luminance table.
"""
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

KIND_P = {"clean": 0.07, "binary": 0.20, "scan": 0.25, "video": 0.13, "camera": 0.35}

# JPEG luminance quantisation table (ITU-T T.81, Annex K)
_QY = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], np.float64)


def _dct8():
    m = np.zeros((8, 8))
    for k in range(8):
        for i in range(8):
            m[k, i] = (math.sqrt(1 / 8) if k == 0 else math.sqrt(2 / 8)) * math.cos(math.pi * (2 * i + 1) * k / 16)
    return m


def _qtable(q):
    q = int(min(100, max(1, q)))
    s = 5000 // q if q < 50 else 200 - 2 * q        # integer, as libjpeg's jpeg_quality_scaling
    return np.clip(np.floor((_QY * s + 50) / 100), 1, 255)


# A batch is as wide as its widest system rounded up to WIDTH_STEP pixels and
# as long as its longest token sequence rounded up to TOKEN_STEP: a few dozen
# shapes in all. cuDNN keeps an execution plan per tensor shape (PyTorch's
# cache holds up to 10,000 of about 1 MB each, in host RAM), so a new shape
# every step costs both RAM and the time to build its plans.
WIDTH_STEP = 128
TOKEN_STEP = 16


def bucket(n, step):
    return int(math.ceil(n / step) * step)


def correlate(y, k):
    """Valid 2-D correlation of y (..., H, W) with a small kernel k (kh, kw,
    numpy) as a sum of shifted copies over its nonzero taps, like
    F.conv2d(y, k[None, None]) but without cuDNN: the degradations work on
    each crop at its own size, a new shape every time."""
    kh, kw = k.shape
    H, W = y.shape[-2] - kh + 1, y.shape[-1] - kw + 1
    out = torch.zeros(y.shape[:-2] + (H, W), device=y.device, dtype=y.dtype)
    for i, j in zip(*np.nonzero(k)):
        out.add_(y[..., i:i + H, j:j + W], alpha=float(k[i, j]))
    return out


class GpuAug:
    """Batched degradations on `device`; numpy rng for the per-image choices,
    a torch generator for the noise fields."""

    def __init__(self, cfg, device, seed=0, kind_p=None, max_w=None):
        self.cfg, self.device, self.max_w = cfg, torch.device(device), max_w
        self.kind_p = kind_p or KIND_P
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        self.D = torch.tensor(_dct8(), dtype=torch.float32, device=self.device)
        self._q = {}

    # ---------------------------------------------------------------- basics
    def _randn(self, *shape):
        return torch.randn(*shape, generator=self.gen, device=self.device)

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.device)

    @staticmethod
    def _4d(x):
        return x[None, None]

    def blur(self, x, sigma):
        if sigma <= 0:
            return x
        r = max(1, int(math.ceil(3 * sigma)))
        t = np.arange(-r, r + 1, dtype=np.float32)
        k = np.exp(-t * t / (2 * sigma * sigma))
        k = k / k.sum()
        y = F.pad(self._4d(x), (r, r, r, r), mode="reflect" if min(x.shape) > r else "replicate")
        y = correlate(y, k[None, :])
        y = correlate(y, k[:, None])
        return y[0, 0]

    def lowfreq(self, h, w, cell, amp):
        gh, gw = max(2, h // cell + 2), max(2, w // cell + 2)
        g = self._randn(1, 1, gh, gw)
        return F.interpolate(g, size=(h, w), mode="bicubic", align_corners=True)[0, 0] * amp

    def paper(self, h, w, textured=None):
        rng = self.rng
        base = rng.uniform(228, 255) if rng.random() < 0.6 else 255.0
        p = torch.full((h, w), float(base), device=self.device)
        if rng.random() < 0.5:
            p = p + self.lowfreq(h, w, int(rng.integers(80, 400)), rng.uniform(1, 8))
        if textured or (textured is None and rng.random() < 0.25):
            t = self._randn(h, w) * rng.uniform(3, 9)
            p = p + self.blur(t, rng.uniform(0.6, 1.6))
        return p

    def compose(self, x, textured=None, ink=None):
        a = 1.0 - x / 255.0
        h, w = x.shape
        p = self.paper(h, w, textured)
        ink = self.rng.uniform(0, 60) if ink is None else ink
        return p * (1 - a) + ink * a

    def gamma(self, x, lo, hi):
        return 255.0 * torch.pow(x.clamp(0, 255) / 255.0, float(self.rng.uniform(lo, hi)))

    @staticmethod
    def app_levels(x):
        x = x.clamp(0, 255).round()
        small = x[::4, ::4].reshape(-1)
        qs = torch.quantile(small, torch.tensor([0.02, 0.95], device=x.device))
        ink, pap = qs[0], qs[1]
        flat = (pap - ink) < 60
        ink = torch.where(flat, torch.zeros_like(ink), ink)
        pap = torch.where(flat, torch.full_like(pap, 255.0), pap)
        return ((x - ink) * (255.0 / torch.clamp(pap - ink, min=1.0))).clamp(0, 255)

    def jpeg(self, x, q, offset=(0, 0)):
        u = x.clamp(0, 255).round()
        oy, ox = offset
        if oy or ox:
            u = F.pad(self._4d(u), (ox, 0, oy, 0), mode="replicate")[0, 0]
        H, W = u.shape
        ph, pw = (-H) % 8, (-W) % 8
        if ph or pw:
            u = F.pad(self._4d(u), (0, pw, 0, ph), mode="replicate")[0, 0]
        Hp, Wp = u.shape
        b = (u - 128.0).reshape(Hp // 8, 8, Wp // 8, 8).permute(0, 2, 1, 3)
        if q not in self._q:
            self._q[q] = torch.tensor(_qtable(q), dtype=torch.float32, device=self.device)
        Q = self._q[q]
        c = self.D @ b @ self.D.T
        # libjpeg rounds halves away from 0, and exact halves are common (the DC
        # term of a block is a multiple of 1/8): nudge float32 ties the same way
        c = torch.sign(c) * torch.floor(torch.abs(c) / Q + (0.5 + 1e-4)) * Q
        b = self.D.T @ c @ self.D
        u = (b + 128.0).permute(0, 2, 1, 3).reshape(Hp, Wp)[:H, :W]
        return u.clamp(0, 255).round()[oy:, ox:]

    def resample(self, x, s_native, codec_q=None, blur=0.0, noise_sd=0.0, native=None):
        """To the source's staff spacing (blur, sensor noise, JPEG, then
        native(small) there), back to 20 px per space."""
        h, w = x.shape
        f = s_native / 20.0
        sw, sh = max(8, int(round(w * f))), max(8, int(round(h * f)))
        mode = "area" if f <= 1 else "bilinear"
        small = F.interpolate(self._4d(x.clamp(0, 255)), size=(sh, sw), mode=mode,
                              **({} if mode == "area" else {"align_corners": False}))[0, 0]
        if blur > 0:
            small = self.blur(small, blur)
        if noise_sd > 0:
            small = small + self._randn(sh, sw) * noise_sd
        if codec_q is not None:
            small = self.jpeg(small, codec_q)
            if self.rng.random() < 0.4:      # a second grid (macroblock / re-encode look)
                small = self.jpeg(small, int(min(95, codec_q + self.rng.integers(0, 25))),
                                  (int(self.rng.integers(1, 8)), int(self.rng.integers(1, 8))))
        if native is not None:
            small = native(small)
        if f > 1:
            return F.interpolate(self._4d(small.clamp(0, 255)), size=(h, w), mode="area")[0, 0]
        return F.interpolate(self._4d(small), size=(h, w), mode="bicubic", align_corners=False)[0, 0]

    def _grid(self, h, w):
        gy = torch.arange(h, device=self.device, dtype=torch.float32)[:, None].expand(h, w)
        gx = torch.arange(w, device=self.device, dtype=torch.float32)[None, :].expand(h, w)
        return gx, gy

    def _sample(self, x, sx, sy):
        h, w = x.shape
        grid = torch.stack([sx * (2.0 / max(1, w - 1)) - 1, sy * (2.0 / max(1, h - 1)) - 1], -1)[None]
        return F.grid_sample(self._4d(x), grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]

    def _dots(self, h, w, n, values, k):
        m = torch.zeros(h * w, device=self.device)
        idx = (torch.randint(0, h, (n,), generator=self.gen, device=self.device) * w
               + torch.randint(0, w, (n,), generator=self.gen, device=self.device))
        m = m.scatter_reduce(0, idx, values, reduce="amax").view(h, w)
        return F.max_pool2d(self._4d(m), k, stride=1, padding=k // 2)[0, 0]

    # ---------------------------------------------------------------- page step and effects
    def _quantiles(self, v, qs):
        v = v.flatten()
        if v.numel() > 200_000:
            v = v[:: v.numel() // 200_000 + 1]
        return torch.quantile(v, torch.tensor(qs, device=v.device, dtype=v.dtype))

    def page_step(self, x, ink_q=0.005):
        """primavista.pages.flatten_light then whiten, on the device: photos and
        scans reach the reader through them, so the training images do too
        (uneven light divided out, ink to black, grey grainy paper to white).
        ink_q: the ink level's quantile (the reader takes 0.5 % of the whole
        page, where titles and dense bars put more pixels at black than a
        system crop has: real camera crops have >= 1 % of their pixels black)."""
        h, w = x.shape
        x = x.clamp(0, 255)
        sh, sw = max(1, int(h * 0.25)), max(1, int(w * 0.25))
        small = F.interpolate(self._4d(x), size=(sh, sw), mode="area")
        k = max(5, (min(sh, sw) // 30) | 1)
        bg = F.max_pool2d(F.pad(small, (k // 2,) * 4, mode="replicate"), k, stride=1)   # paper wins over ink
        bg = F.avg_pool2d(F.pad(bg, (k // 2,) * 4, mode="replicate"), k, stride=1)
        lo, hi = self._quantiles(bg, [0.02, 0.98]).tolist()
        if hi - lo >= 25:
            bg = F.interpolate(bg, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
            x = (x * (255.0 / bg.clamp(min=1.0))).clamp(0, 255)
        s = x[::2, ::2].flatten()
        ink, mid = self._quantiles(s, [ink_q, 0.5]).tolist()
        if mid - ink < 60:
            return self.app_levels(x)
        pap = s[s > (ink + mid) / 2]
        paper = float(pap.median())
        grain = 1.4826 * float((pap - paper).abs().median())
        top = max(ink + 60.0, paper - 2.5 * grain)
        return ((x - ink) * (255.0 / (top - ink))).clamp(0, 255)

    def curl(self, x, amp, tilt=0.0, S=20.0):
        """The bend the page step's dewarp leaves: staff lines bow by `amp` staff
        spaces peak to peak along the width and the system tilts by `tilt`
        spaces end to end, a little differently from top to bottom."""
        if amp <= 0 and tilt <= 0:
            return x
        rng = self.rng
        h, w = x.shape
        t = torch.linspace(0, 1, w, device=self.device)
        prof = torch.zeros(w, device=self.device)
        for _ in range(int(rng.integers(1, 4))):
            prof = prof + rng.uniform(-1, 1) * torch.sin(2 * math.pi * (rng.uniform(0.3, 1.5) * t + rng.uniform(0, 1)))
        prof = (prof - prof.min()) / (prof.max() - prof.min()).clamp(min=1e-6)
        gx, gy = self._grid(h, w)
        v = 1 + rng.uniform(-0.3, 0.3) * (2 * gy / max(1, h - 1) - 1)
        dy = amp * S * prof[None, :] * v + tilt * S * rng.choice([-1, 1]) * (t[None, :] - 0.5)
        dx = self.lowfreq(h, w, int(rng.integers(150, 500)), rng.uniform(0, 0.03) * S)
        return self._sample(x, gx + dx, gy + dy)

    def defocus(self, x, s0, s1):
        """Blur that changes across the frame (depth of field): sigma s0 to s1
        along a random direction."""
        a, b = self.blur(x, s0), self.blur(x, s1)
        h, w = x.shape
        gx, gy = self._grid(h, w)
        ang = self.rng.uniform(0, 2 * np.pi)
        t = np.cos(ang) * gx / max(1, w - 1) + np.sin(ang) * gy / max(1, h - 1)
        t = (t - t.min()) / (t.max() - t.min()).clamp(min=1e-6)
        t = (t * self.rng.uniform(0.6, 1.4) - self.rng.uniform(0, 0.3)).clamp(0, 1)
        return a * (1 - t) + b * t

    def motion(self, x, length, ang):
        n = 2 * int(math.ceil(length / 2)) + 1
        k = np.zeros((n, n), np.float32)
        c = n // 2
        dx, dy = math.cos(ang) * length / 2, math.sin(ang) * length / 2
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1,
                 cv2.LINE_AA)
        y = F.pad(self._4d(x), (c, c, c, c), mode="replicate")
        return correlate(y, k / max(1e-6, k.sum()))[0, 0]

    def sensor(self, x, lowq=False):
        """Signal-dependent noise, then a phone's denoising and sharpening."""
        rng = self.rng
        lvl = rng.uniform(0.5, 4.0)
        sd = torch.sqrt(x.clamp(1, 255) / 255.0) * lvl * rng.uniform(1.0, 2.5) + rng.uniform(0.3, 1.5)
        x = x + self._randn(*x.shape) * sd
        if rng.random() < 0.5:
            x = self.blur(x, rng.uniform(0.4, 0.8))
        if not lowq and rng.random() < 0.4:
            x = x + rng.uniform(0.3, 1.5) * (x - self.blur(x, rng.uniform(0.8, 2.5)))
        return x

    def low_ink(self, x):
        """Bands where the press ran short of ink (Augraphy's LowInkRandomLines)."""
        rng = self.rng
        h, w = x.shape
        vertical = rng.random() < 0.3
        n = h if not vertical else w
        m = torch.ones(n, device=self.device)
        for _ in range(int(rng.integers(3, 16))):
            y, t = int(rng.integers(0, n)), int(rng.integers(1, 4))
            m[y:y + t] = rng.uniform(0.2, 0.8)
        m = m[None, :] if vertical else m[:, None]
        return 255.0 - (255.0 - x) * m

    def bleed_through(self, x, alpha):
        """The other side of the sheet showing through, mirrored and soft."""
        ink = torch.flip(255.0 - x, dims=[1])
        ink = torch.roll(ink, (int(self.rng.integers(-40, 40)), int(self.rng.integers(-200, 200))), (0, 1))
        return x - alpha * self.blur(ink, self.rng.uniform(1.0, 2.5))

    def rollers(self, x):
        """Streaks a scanner's dirty rollers or drum leave (Augraphy's DirtyRollers / DirtyDrum)."""
        rng = self.rng
        h, w = x.shape
        along_x = rng.random() < 0.6
        n = w if along_x else h
        u = torch.arange(n, device=self.device, dtype=torch.float32)
        s = torch.zeros(n, device=self.device)
        for _ in range(int(rng.integers(2, 12))):
            s = s + rng.uniform(8, 50) * torch.exp(-((u - rng.uniform(0, n)) / rng.uniform(0.7, 5)) ** 2)
        mod = (0.5 + self.lowfreq(h, w, int(rng.integers(60, 300)), 0.5)).clamp(0, 1)
        return x - (s[None, :] if along_x else s[:, None]) * mod

    def ink_spread(self, ink):
        """Bold print (ink spread) or thin, light print."""
        rng = self.rng
        r = rng.random()
        if r < 0.4:
            k = int(rng.choice([2, 2, 3]))
            pad = (1, 0, 1, 0) if k == 2 else (1, 1, 1, 1)
            dil = F.max_pool2d(F.pad(self._4d(ink), pad, value=0.0), k, stride=1)[0, 0]
            ink = torch.maximum(ink, dil * rng.uniform(0.6, 1.0))
        elif r < 0.65:
            er = -F.max_pool2d(F.pad(self._4d(-ink), (1, 0, 1, 0), value=-255.0), 2, stride=1)[0, 0]
            ink = torch.maximum(er, ink * rng.uniform(0.5, 0.8))
        if rng.random() < 0.5:   # bleed: blur, then re-sharpen through a soft threshold
            b = self.blur(ink, rng.uniform(0.5, 1.3))
            t, k = rng.uniform(70, 140), rng.uniform(0.03, 0.08)
            ink = 255.0 * torch.sigmoid(k * (b - t))
        return ink.clamp(0, 255)

    def specks(self, x, n_lo=20, n_hi=400):
        n = int(self.rng.integers(n_lo, n_hi))
        n2 = int(self.rng.binomial(n, 0.25))
        h, w = x.shape
        for cnt, k in ((n - n2, 3), (n2, 5)):
            if cnt:
                d = self._dots(h, w, cnt, 40 + 120 * self._rand(cnt), k)
                x = torch.where(d > 0, d, x)
        return x

    # ---------------------------------------------------------------- kinds
    # Ranges from the real benchmark images, measured after the page step at 20 px
    # per staff space (train/domain_stats.py, p10-p90): OLiMPiC scans are bilevel at
    # 16-41 px per space; Polish and Lieder pages were taken at 7-11 px per space;
    # Camera-GrandStaff's staff lines are 6.5-9.5 px wide (defocus), its edges soft
    # (sharpness 0.14-0.18), its 8x8 JPEG blocking strong (~2.0), and a bend of
    # 0.06-0.39 spaces is left after the dewarp.
    def scan(self, x):
        """Grey-level scans of printed pages (old prints, library scans)."""
        rng = self.rng
        h, w = x.shape
        x = 255.0 - self.ink_spread(255.0 - x)
        if rng.random() < 0.25:
            x = self.low_ink(x)
        a = 1.0 - x / 255.0
        p = self.paper(h, w, textured=rng.random() < 0.4)
        p = p - (rng.uniform(0, 50) if rng.random() < 0.4 else 0.0)
        p = p + self.lowfreq(h, w, int(rng.integers(150, 600)), rng.uniform(0, 14))
        x = p * (1 - a) + rng.uniform(0, 90) * a
        if rng.random() < 0.15:
            x = self.bleed_through(x, rng.uniform(0.05, 0.25))
        if rng.random() < 0.2:
            x = self.rollers(x)
        if rng.random() < 0.7:
            x = self.specks(x)
        if rng.random() < 0.3:   # white holes in ink
            n = int(rng.integers(20, 300))
            ys = torch.randint(0, h, (n,), generator=self.gen, device=self.device)
            xs = torch.randint(0, w, (n,), generator=self.gen, device=self.device)
            x = x.clone()
            x[ys, xs] = torch.maximum(x[ys, xs], 120 + 110 * self._rand(n))
        x = self.curl(x, float(rng.choice([0.0, rng.uniform(0, 0.08), rng.uniform(0.05, 0.2)])),
                      rng.uniform(0, 0.06))
        x = (x * rng.uniform(0.7, 1.3)).clamp(0, 255)          # brightness
        r = rng.random()
        s = rng.uniform(8.5, 13) if r < 0.35 else rng.uniform(13, 20) if r < 0.75 else rng.uniform(20, 30)
        step = rng.random() < 0.85
        binar = rng.random() < 0.1
        blur = float(rng.choice([0.0, rng.uniform(0.2, 0.6), rng.uniform(0.5, 1.0)]))
        q = int(rng.integers(55, 96)) if rng.random() < 0.6 else None
        noise = rng.uniform(0, 4)

        def native(small):
            if blur > 0:
                small = self.blur(small, blur)
            small = small + self._randn(*small.shape) * noise
            if q is not None:
                small = self.jpeg(small, q)
            if step:
                small = self.page_step(small)
            if binar:
                small = torch.where(small < rng.uniform(120, 200), torch.zeros_like(small),
                                    torch.full_like(small, 255.0))
            return small
        x = self.resample(x, s, native=native)
        if not step:
            if rng.random() < 0.5:
                x = self.gamma(x, 0.8, 1.3)
            x = self.app_levels(x)
        return x

    def binary(self, x):
        """Bilevel scans (OLiMPiC's IMSLP pages): printed ink thresholded at the
        scan's own resolution, 14-42 px per staff space."""
        rng = self.rng
        x = 255.0 - self.ink_spread(255.0 - x)
        if rng.random() < 0.1:
            x = self.low_ink(x)
        # OLiMPiC dev crops bow 0.03/0.07/0.20 spaces and tilt 0.016/0.04/0.13 (p10/p50/p90)
        x = self.curl(x, float(rng.choice([0.0, rng.uniform(0, 0.05), rng.uniform(0.03, 0.12)])), rng.uniform(0, 0.05))
        s = float(np.exp(rng.uniform(np.log(14), np.log(42))))
        blur = float(rng.choice([0.0, rng.uniform(0.3, 0.9)]))
        noise = rng.uniform(0, 10)
        t = rng.uniform(115, 205)        # real staff lines carry more ink than our engravings
        specks = rng.random() < 0.4

        def native(small):
            if blur > 0:
                small = self.blur(small, blur)
            small = small + self._randn(*small.shape) * noise
            small = torch.where(small < t, torch.zeros_like(small), torch.full_like(small, 255.0))
            if specks:
                n = int(rng.integers(5, 120))
                d = self._dots(small.shape[0], small.shape[1], n, torch.ones(n, device=self.device),
                               int(rng.choice([1, 3])))
                small = torch.where(d > 0, torch.zeros_like(small), small)
            return small
        return self.resample(x, s, native=native)


    def _overlay(self, x, S=20.0):
        """Cursor lines, removed-cursor strips and highlight boxes a video's
        pipeline leaves (degrade.py's overlays, without the arrow heads)."""
        rng = self.rng
        h, w = x.shape
        kind = rng.choice(["cursor", "cursor", "removed", "box", "box"])
        if kind == "cursor":
            c, wd = int(rng.integers(0, w)), int(rng.integers(1, 6))
            val, alpha = rng.uniform(60, 200), rng.uniform(0.4, 1.0)
            y0, y1 = 0, h
            if rng.random() < 0.4:
                y0, y1 = int(rng.integers(0, h // 3)), int(rng.integers(2 * h // 3, h + 1))
            c0 = max(0, c - wd // 2)
            x[y0:y1, c0:c0 + wd] = x[y0:y1, c0:c0 + wd] * (1 - alpha) + val * alpha
        elif kind == "removed":
            wd = int(rng.uniform(0.2, 1.5) * S)
            c = int(rng.integers(0, max(1, w - wd)))
            x[:, c:c + wd] = rng.uniform(245, 255)
            if rng.random() < 0.6:
                v = rng.uniform(150, 235)
                for e in (c - 1, c + wd):
                    if 0 <= e < w:
                        x[:, e] = torch.clamp(x[:, e], max=v)
        else:
            bw = int(rng.uniform(0.8, 4.0) * S)
            c = int(rng.integers(0, max(1, w - bw)))
            if rng.random() < 0.6:
                y0, y1 = 0, h
            else:
                y0 = int(rng.integers(0, h // 2))
                y1 = int(min(h, y0 + rng.uniform(6, 14) * S))
            reg = x[y0:y1, c:c + bw]
            if rng.random() < 0.65:
                g, alpha = rng.uniform(195, 238), rng.uniform(0.5, 1.0)
                reg = torch.minimum(reg, reg * (1 - alpha) + g * alpha) if rng.random() < 0.5 else reg * (g / 255.0)
            else:
                t = rng.uniform(90, 170)
                reg = torch.where(reg > t, torch.full_like(reg, 255.0), reg)
            x[y0:y1, c:c + bw] = reg
        return x

    def video(self, x):
        rng = self.rng
        x = self.compose(x)
        for _ in range(int(rng.choice([0, 0, 1, 1, 2]))):
            x = self._overlay(x)
        r = rng.random()
        s = rng.uniform(9, 13) if r < 0.45 else rng.uniform(13, 17) if r < 0.8 else rng.uniform(17, 24)
        q = int(rng.choice([rng.integers(18, 40), rng.integers(35, 70), rng.integers(60, 92)]))
        blur = float(rng.choice([0.0, rng.uniform(0.2, 0.8)]))
        x = self.resample(x, s, codec_q=q, blur=blur, noise_sd=float(rng.choice([0.0, rng.uniform(0.5, 3)])))
        if rng.random() < 0.5:
            x = self.gamma(x, 0.8, 1.25)
        if rng.random() < 0.85:
            x = self.app_levels(x)
        return x

    def camera(self, x):
        """Phone photos after the page step: paper tone and uneven light,
        perspective and leftover bend, 7-17 px per staff space, defocus that
        varies over the frame (heavy on ~40 %: Camera-GrandStaff's 6.5-9.5 px
        staff lines), motion blur, sensor noise, the phone's denoise and
        sharpening, JPEG (a quarter low-quality and blocky), then the page
        step's flatten_light + whiten."""
        rng = self.rng
        h, w = x.shape
        a = 1.0 - x / 255.0
        p = torch.full((h, w), float(rng.uniform(150, 245) if rng.random() < 0.7 else rng.uniform(120, 200)),
                       device=self.device)
        p = p + self.lowfreq(h, w, int(rng.integers(100, 400)), rng.uniform(0, 6))
        if rng.random() < 0.4:
            p = p + self.blur(self._randn(h, w) * rng.uniform(2, 6), 0.8)
        x = p * (1 - a) + rng.uniform(10, 90) * a
        gx, gy = self._grid(h, w)
        ang = rng.uniform(0, 2 * np.pi)
        light = 1.0 - (np.cos(ang) * gx / w + np.sin(ang) * gy / h + 0.5).clamp(0, 1.5) * rng.uniform(0, 0.4)
        if rng.random() < 0.3:     # a soft shadow
            cx, cy, r = rng.uniform(0, w), rng.uniform(-h, 2 * h), rng.uniform(0.3, 1.0) * w
            light = light * (1 - rng.uniform(0.15, 0.5) * torch.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * r * r)))
        x = x * light
        # bend, tilt and perspective as the page step's dewarp leaves them: real
        # Camera-GrandStaff crops (domain_stats, p10/p50/p90) bow 0.06/0.19/0.39
        # spaces, tilt 0.02/0.07/0.23, spacing differs by 0.4/1.5/6 % end to end
        r = rng.random()
        amp = rng.uniform(0, 0.06) if r < 0.45 else rng.uniform(0.04, 0.14) if r < 0.85 else rng.uniform(0.12, 0.25)
        x = self.curl(x, amp, rng.uniform(0, 0.02) if rng.random() < 0.8 else rng.uniform(0.02, 0.06))
        # perspective: mostly the spacing changing from one end to the other
        # (the left edge taller than the right by pp), plus a little corner jitter
        # (corners TL, TR, BR, BL; real spacing ratios 0.4/1.5/6 % end to end)
        ratio = rng.uniform(0, 0.025) if rng.random() < 0.8 else rng.uniform(0.02, 0.07)
        pp = float(rng.choice([-1, 1])) * ratio * h / 4
        d = np.array([[0, -pp], [0, pp], [0, -pp], [0, pp]], np.float32)
        d = d + np.array([[rng.uniform(-0.004, 0.004) * w, rng.uniform(-0.003, 0.003) * h] for _ in range(4)],
                         np.float32)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        Mi = np.linalg.inv(cv2.getPerspectiveTransform(src, src + d)).astype(np.float32)
        den = Mi[2, 0] * gx + Mi[2, 1] * gy + Mi[2, 2]
        x = self._sample(x, (Mi[0, 0] * gx + Mi[0, 1] * gy + Mi[0, 2]) / den,
                         (Mi[1, 0] * gx + Mi[1, 1] * gy + Mi[1, 2]) / den)
        r = rng.random()
        s = rng.uniform(7, 10) if r < 0.3 else rng.uniform(10, 13.5) if r < 0.75 else rng.uniform(13.5, 17)
        lowq = rng.random() < 0.45        # Camera-GrandStaff is blocky throughout (8x8 grid 1.9-2.2)
        r = rng.random()
        if lowq:
            b = (rng.uniform(1.7, 2.6), rng.uniform(2.2, 3.6))
        elif r < 0.2:
            b = (rng.uniform(0.2, 0.5), rng.uniform(0.4, 0.9))
        elif r < 0.5:
            b = (rng.uniform(0.4, 0.9), rng.uniform(0.8, 1.6))
        else:
            b = (rng.uniform(0.9, 1.7), rng.uniform(1.5, 2.8))
        mot = (rng.uniform(1.2, 4.0), rng.uniform(0, np.pi)) if rng.random() < 0.2 else None
        q = int(rng.integers(15, 46)) if lowq or rng.random() < 0.3 else \
            int(rng.choice([rng.integers(35, 60), rng.integers(60, 85), rng.integers(80, 96)]))
        q2 = int(rng.integers(15, 60)) if lowq and rng.random() < 0.5 else None
        step = rng.random() < 0.9
        spread = rng.uniform(0.2, 0.6) if rng.random() < 0.6 else 0.0
        ink_q = rng.uniform(0.005, 0.04)

        def native(small):
            if spread:              # real camera staff lines carry ~1.5x the ink of ours
                small = 255.0 - F.max_pool2d(self._4d(255.0 - small), 3, stride=1, padding=1)[0, 0] * spread \
                    - (255.0 - small) * (1 - spread)
            small = self.defocus(small, *b)
            if mot:
                small = self.motion(small, *mot)
            small = self.sensor(small, lowq)
            small = self.jpeg(small, q)
            if q2:
                small = self.jpeg(small, q2, (int(rng.integers(1, 8)), int(rng.integers(1, 8))))
            return self.page_step(small, ink_q) if step else small
        x = self.resample(x, s, native=native)
        if not step:
            x = self.app_levels(x)
        return x

    def degrade(self, x, kind):
        if kind == "clean":
            return x
        return getattr(self, kind)(x)

    # ---------------------------------------------------------------- batch
    @torch.no_grad()
    def __call__(self, u8, sizes, kinds=None):
        """u8: uint8 tensor (B, H, W) of padded canonical crops (any device);
        sizes: [(h, w)] of each crop. -> (img (B, 1, height, W) float32 with
        paper = 1, padding mask (B, height/16, W/16) bool, True = padding)."""
        cfg = self.cfg
        ks = list(self.kind_p)
        p = np.array([self.kind_p[k] for k in ks], np.float64)
        u8 = u8.to(self.device, non_blocking=True)
        outs = []
        for i, (h, w) in enumerate(sizes):
            kind = kinds[i] if kinds else ks[int(self.rng.choice(len(ks), p=p / p.sum()))]
            x = self.degrade(u8[i, :h, :w].float(), kind)
            s = cfg.scale * self.rng.uniform(0.92, 1.08)
            s = min(s, cfg.height / h, (self.max_w or 4096) / w)
            nh, nw = max(16, int(round(h * s))), max(16, int(round(w * s)))
            y = F.interpolate(self._4d(x.clamp(0, 255)), size=(nh, nw), mode="area")[0, 0] / 255.0
            outs.append(y)
        W = bucket(max(o.shape[1] for o in outs), WIDTH_STEP)
        img = torch.ones((len(outs), 1, cfg.height, W), device=self.device)
        mask = torch.ones((len(outs), cfg.height // 16, W // 16), dtype=torch.bool, device=self.device)
        for i, o in enumerate(outs):
            h, w = o.shape
            y0 = (cfg.height - h) // 2
            img[i, 0, y0:y0 + h, :w] = o
            mask[i, y0 // 16:int(math.ceil((y0 + h) / 16)), :int(math.ceil(w / 16))] = False
        return img, mask


def raw_sample(img, rng):
    """CPU part of the GPU path: margin text and geometric jitter (cheap)."""
    import seq_augment as A
    if rng.random() < 0.35:
        img = A.text_noise(img, rng)
    if rng.random() < 0.85:
        img = A.jitter(img, rng)
    return img


def collate_raw(batch):
    """[(uint8 (h, w), ids)] -> (uint8 (B, H, W) padded with paper, sizes, tokens)."""
    from primavista.seq import tokens as T
    imgs, ids = zip(*batch)
    H, W = max(i.shape[0] for i in imgs), max(i.shape[1] for i in imgs)
    out = np.full((len(imgs), H, W), 255, np.uint8)
    for k, im in enumerate(imgs):
        out[k, :im.shape[0], :im.shape[1]] = im
    L = max(len(i) for i in ids)
    tok = np.full((len(ids), L), T.PAD, np.int64)
    for k, i in enumerate(ids):
        tok[k, :len(i)] = i
    return torch.from_numpy(out), torch.tensor([im.shape for im in imgs]), torch.from_numpy(tok)


def bucket_tokens(tok, max_len):
    """Pad a (B, L) batch of token ids with PAD up to a multiple of TOKEN_STEP
    (at most max_len + 2, BOS and EOS included; never shorter)."""
    from primavista.seq import tokens as T
    L = tok.shape[1]
    n = max(L, min(bucket(L, TOKEN_STEP), max_len + 2))
    return F.pad(tok, (0, n - L), value=T.PAD) if n > L else tok
