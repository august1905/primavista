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

KIND_P = {"clean": 0.15, "scan": 0.40, "video": 0.20, "camera": 0.25}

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
        t = torch.arange(-r, r + 1, device=self.device, dtype=torch.float32)
        k = torch.exp(-t * t / (2 * sigma * sigma))
        k = k / k.sum()
        y = F.pad(self._4d(x), (r, r, r, r), mode="reflect" if min(x.shape) > r else "replicate")
        y = F.conv2d(y, k.view(1, 1, 1, -1))
        y = F.conv2d(y, k.view(1, 1, -1, 1))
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

    def resample(self, x, s_native, codec_q=None, blur=0.0, noise_sd=0.0):
        """Down to the source's staff spacing (blur, sensor noise, JPEG there),
        back up to 20 px per space."""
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

    # ---------------------------------------------------------------- kinds
    def scan(self, x):
        rng = self.rng
        h, w = x.shape
        ink = 255.0 - x
        r = rng.random()
        if r < 0.4:          # ink spread (bold print)
            k = int(rng.choice([2, 2, 3]))
            pad = (1, 0, 1, 0) if k == 2 else (1, 1, 1, 1)
            dil = F.max_pool2d(F.pad(self._4d(ink), pad, value=0.0), k, stride=1)[0, 0]
            ink = torch.maximum(ink, dil * rng.uniform(0.6, 1.0))
        elif r < 0.65:       # thin / light print
            er = -F.max_pool2d(F.pad(self._4d(-ink), (1, 0, 1, 0), value=-255.0), 2, stride=1)[0, 0]
            ink = torch.maximum(er, ink * rng.uniform(0.5, 0.8))
        if rng.random() < 0.5:   # bleed: blur, then re-sharpen through a soft threshold
            b = self.blur(ink, rng.uniform(0.5, 1.3))
            t, k = rng.uniform(70, 140), rng.uniform(0.03, 0.08)
            ink = 255.0 * torch.sigmoid(k * (b - t))
        x = 255.0 - ink.clamp(0, 255)
        a = 1.0 - x / 255.0
        p = self.paper(h, w, textured=rng.random() < 0.4)
        p = p + self.lowfreq(h, w, int(rng.integers(150, 600)), rng.uniform(0, 14))
        x = p * (1 - a) + rng.uniform(0, 70) * a
        if rng.random() < 0.7:   # speckle
            n = int(rng.integers(20, 400))
            n2 = int(rng.binomial(n, 0.25))
            for cnt, k in ((n - n2, 3), (n2, 5)):
                if cnt:
                    vals = 40 + 120 * self._rand(cnt)
                    d = self._dots(h, w, cnt, vals, k)
                    x = torch.where(d > 0, d, x)
        if rng.random() < 0.3:   # white holes in ink
            n = int(rng.integers(20, 300))
            ys = torch.randint(0, h, (n,), generator=self.gen, device=self.device)
            xs = torch.randint(0, w, (n,), generator=self.gen, device=self.device)
            x = x.clone()
            x[ys, xs] = torch.maximum(x[ys, xs], 120 + 110 * self._rand(n))
        if rng.random() < 0.6:   # small warp (<= 0.3 px)
            amp = rng.uniform(0.1, 0.3)
            gx, gy = self._grid(h, w)
            x = self._sample(x, gx + self.lowfreq(h, w, 120, amp), gy + self.lowfreq(h, w, 120, amp))
        x = self.resample(x, rng.uniform(13, 24),
                          codec_q=int(rng.integers(55, 96)) if rng.random() < 0.6 else None,
                          blur=float(rng.choice([0.0, rng.uniform(0.2, 0.6)])), noise_sd=rng.uniform(0, 4))
        if rng.random() < 0.35:  # binarized scan
            t = rng.uniform(140, 200)
            x = torch.where(x < t, torch.full_like(x, rng.uniform(0, 40)), torch.full_like(x, 255.0))
            if rng.random() < 0.5:
                x = self.blur(x, rng.uniform(0.3, 0.7))
        if rng.random() < 0.5:
            x = self.gamma(x, 0.8, 1.3)
        if rng.random() < 0.85:
            x = self.app_levels(x)
        return x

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
        rng = self.rng
        h, w = x.shape
        x = self.compose(x, textured=rng.random() < 0.5, ink=rng.uniform(10, 80))
        gx, gy = self._grid(h, w)
        ang = rng.uniform(0, 2 * np.pi)
        x = x - (np.cos(ang) * gx / w + np.sin(ang) * gy / h) * rng.uniform(0, 70) + rng.uniform(-20, 20)
        if rng.random() < 0.3:     # a soft shadow
            cx, cy, r = rng.uniform(0, w), rng.uniform(-h, 2 * h), rng.uniform(0.3, 1.0) * w
            x = x - rng.uniform(10, 60) * torch.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * r * r))
        # perspective: corners moved by up to 6 % of the height / 2 % of the width
        d = np.array([[rng.uniform(-0.02, 0.02) * w, rng.uniform(-0.06, 0.06) * h] for _ in range(4)], np.float32)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        Mi = np.linalg.inv(cv2.getPerspectiveTransform(src, src + d)).astype(np.float32)
        den = Mi[2, 0] * gx + Mi[2, 1] * gy + Mi[2, 2]
        x = self._sample(x, (Mi[0, 0] * gx + Mi[0, 1] * gy + Mi[0, 2]) / den,
                         (Mi[1, 0] * gx + Mi[1, 1] * gy + Mi[1, 2]) / den)
        x = self.resample(x, rng.uniform(9, 18), codec_q=int(rng.integers(30, 90)),
                          blur=rng.uniform(0.3, 1.2), noise_sd=rng.uniform(1, 7))
        if rng.random() < 0.7:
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
        W = int(math.ceil(max(o.shape[1] for o in outs) / 16) * 16)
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
