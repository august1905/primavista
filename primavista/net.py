"""ReaderNet: the neural detector of the homemade sheet reader.

Runtime module (imports only torch, numpy, cv2). It holds the model definition
(shared with training in train/train_reader.py) and CPU inference.

Input: a chunk image as pages.py makes them (one system, grayscale uint8,
0 = ink, 255 = paper, staff interline ~20 px). It is resized so the interline
is `net_interline` px (16 by default, stored in the checkpoint) and padded to
a multiple of 32.

Network: a fully convolutional U-Net / FPN with residual blocks
(BatchNorm + Hardswish -- a SiLU-shaped activation that is ~4x cheaper than
SiLU on CPU -- with BN folded into the convs at load time).

    stride 1  stem 8 ch -------------------------------------------+  hi-res skip
    stride 2  24 ch  -----------------------------------+          |
    stride 4  48 ch,  1 res block ---------------+      |          |
    stride 8  96 ch,  2 res blocks -------+      |      |          |
    stride 16 160 ch, 2 dilated blocks +  |      |      |          |
    stride 32 320 ch, 2 dilated blocks -> d16 -> d8 -> d4 -> d2 ---> mask head (stride 1)
                                       96     64    48    32
                                                         |
                                                         +--> heatmaps (one per glyph class),
                                                              offset (2) and size (2), stride 2

(DEFAULT_CONFIG; ~6.0 M parameters, ~35 GMAC for a 512 x 2496 net input,
theoretical receptive field ~700 px = 45 interlines.) The class and mask
heads are deliberately thin at high resolution: CPU time is dominated by the
stride-1/2 layers.

Heads
  heat  (B, K, H/2, W/2)  CenterNet class heatmap logits.
  reg   (B, 4, H/2, W/2)  sub-cell offset (dx, dy in [0, 1) of a stride-2 cell)
                          and box size (w, h) in interlines.
  mask  (B, M, H, W)      logits of every line-like mask bit at full net resolution.

Coordinates are continuous pixel coordinates (pixel k covers [k, k+1)), so a
centre at x = 10.5 is the centre of pixel 10.  `infer` returns them in the
ORIGINAL image's coordinates.
"""
from __future__ import annotations

import json
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

FORMAT = "readernet-v1"
MAX_MODEL_BYTES = 1 << 30

DEFAULT_CONFIG = {
    "stem": 8,                             # stride-1 features (the hi-res skip of the mask head)
    "widths": [24, 48, 96, 160, 320],      # strides 2, 4, 8, 16, 32
    "plain": [0, 0, 0, 0, 0],              # plain 3x3 convs after each stride-2 conv
    "depths": [0, 1, 2, 2, 2],             # residual blocks per stage
    "dilations": [1, 1, 1, 2, 2],          # dilation of the 2nd conv in each res block
    "dec": [96, 64, 48, 32],               # decoder widths at strides 16, 8, 4, 2
    "dec_res": [1, 0, 0, 0],               # residual block after each decoder fusion
    "head": 48,                            # hidden width of the stride-2 heads
    "head_k": 1,                           # kernel of the shared head layer (the fusion before is 3x3)
    "mask_up": 8,                          # stride-2 features passed up to the mask head
    "mask_hidden": 12,                     # hidden width of the stride-1 mask head
    "act": "hardswish",                    # hardswish (SiLU-shaped, ~4x cheaper on CPU) | silu | relu
    # v2 options (off by default, so v1 checkpoints build the same net)
    "side_mask": 0,                        # hidden width of a stride-2 mask head added to the mask logits
    "attrs": [],                           # [[name, n_values], ...] per-object attribute groups (PointHead)
    "attr_hidden": 48,                     # hidden width of the PointHead
    "compose": {},                         # base class -> class name per "octave" value (null = impossible)
    "compose_box": {},                     # variant -> [side, interlines]: its 8 / 15 extends the base box
    "oct_read": [0.0],                     # where the octave is read: fractions of the box height
    "oct_max": {},                         # base -> tau: a variant if any read point gives it >= tau
    # classes whose symbols never overlap one another: weaker peaks within half
    # a box of a stronger one are dropped (a tall arpeggio's or a long hairpin's
    # heatmap ridge has several local maxima). On 250 validation systems (v2
    # proxy) false positives fell arpeggio 41 -> 2, hairpin 7 -> 3, clef_C 9 -> 0
    # for one true arpeggio lost. Composed bases (clefs, ottavas) always count.
    "no_overlap": ["arpeggio", "hairpin", "clef_C"],
}


# ----------------------------------------------------------------------------
# building blocks

ACTS = {"silu": nn.SiLU, "hardswish": nn.Hardswish, "relu": nn.ReLU}


def make_act(name):
    return ACTS[name](inplace=True) if name else nn.Identity()


class ConvBNAct(nn.Module):
    def __init__(self, cin, cout, k=3, s=1, d=1, act="silu"):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, padding=d * (k // 2), dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = make_act(act)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    @torch.no_grad()
    def fuse(self):
        """Fold the BatchNorm into the conv (inference only)."""
        if isinstance(self.bn, nn.Identity):
            return
        c, bn = self.conv, self.bn
        std = torch.sqrt(bn.running_var + bn.eps)
        w = c.weight * (bn.weight / std).reshape(-1, 1, 1, 1)
        b = bn.bias - bn.weight * bn.running_mean / std
        conv = nn.Conv2d(c.in_channels, c.out_channels, c.kernel_size, c.stride,
                         c.padding, c.dilation, c.groups, bias=True)
        conv.weight.copy_(w)
        conv.bias.copy_(b)
        self.conv, self.bn = conv, nn.Identity()


class ResBlock(nn.Module):
    def __init__(self, c, d=1, act="silu"):
        super().__init__()
        self.c1 = ConvBNAct(c, c, 3, act=act)
        self.c2 = ConvBNAct(c, c, 3, d=d, act=None)
        self.act = make_act(act)

    def forward(self, x):
        return self.act(x + self.c2(self.c1(x)))


class Up(nn.Module):
    """FPN-style fusion: upsample the coarse map, add a 1x1 projection of the
    skip, then a 3x3 conv (and an optional residual block)."""

    def __init__(self, c_coarse, c_skip, cout, res=True, act="silu"):
        super().__init__()
        self.top = ConvBNAct(c_coarse, cout, 1, act=None)
        self.lat = ConvBNAct(c_skip, cout, 1, act=None)
        self.act = make_act(act)
        self.mix = ConvBNAct(cout, cout, 3, act=act)
        self.res = ResBlock(cout, act=act) if res else nn.Identity()

    def forward(self, x, skip):
        x = F.interpolate(self.top(x), size=skip.shape[-2:], mode="nearest")
        return self.res(self.mix(self.act(x + self.lat(skip))))


# ----------------------------------------------------------------------------
# the network

class PointHead(nn.Module):
    """Attributes of an object read at its stride-2 centre cell: two 3x3 convs
    without padding over the 5x5 patch of decoder features around the cell,
    then a 1x1 layer to the logits of every attribute group (concatenated).
    Computed only at the requested cells, so it costs nothing per pixel."""

    def __init__(self, cin, hidden, n_out, act):
        super().__init__()
        self.c1 = ConvBNAct(cin, hidden, 3, act=act)
        self.c2 = ConvBNAct(hidden, hidden, 3, act=act)
        self.c1.conv.padding = (0, 0)
        self.c2.conv.padding = (0, 0)
        self.out = nn.Conv2d(hidden, n_out, 1)
        self.n_out = n_out

    def forward(self, d2, b, y, x):
        """d2 (B, C, H2, W2), b/y/x (n,) long cell indices -> logits (n, n_out)."""
        if b.numel() == 0:
            return d2.new_zeros((0, self.n_out))
        p = F.pad(d2, (2, 2, 2, 2)).permute(0, 2, 3, 1)     # zero border, NHWC view
        r = torch.arange(5, device=d2.device)
        Y = y.view(-1, 1, 1) + r.view(1, 5, 1)
        X = x.view(-1, 1, 1) + r.view(1, 1, 5)
        z = p[b.view(-1, 1, 1), Y, X].permute(0, 3, 1, 2)      # (n, C, 5, 5)
        z = self._valid3(self.c2, self._valid3(self.c1, z))  # (n, hidden, 1, 1)
        # the 1x1 layer as a matmul too: a cuDNN conv on a new n is autotuned
        # anew (with cudnn.benchmark), which made training steps 10x slower
        return F.linear(z.flatten(1), self.out.weight.flatten(1).to(z.dtype), self.out.bias.to(z.dtype))

    @staticmethod
    def _valid3(cba, z):
        """3x3 'valid' ConvBNAct as im2col + matmul: the number of patches changes
        every call, and cuDNN autotuning would re-tune a conv for every new size
        (BatchNorm on (n, C, H, W) is not autotuned)."""
        n, _, H, W = z.shape
        w = cba.conv.weight.reshape(cba.conv.out_channels, -1)
        y = torch.matmul(w.to(z.dtype), F.unfold(z, 3))      # (n, out, (H-2)*(W-2))
        if cba.conv.bias is not None:
            y = y + cba.conv.bias.to(y.dtype).view(1, -1, 1)
        return cba.act(cba.bn(y.view(n, -1, H - 2, W - 2)))


class ReaderNet(nn.Module):
    def __init__(self, n_classes, n_masks, config=None):
        super().__init__()
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(config or {})
        self.config = cfg
        self.n_classes, self.n_masks = n_classes, n_masks
        st, W, D, dil, dec = cfg["stem"], cfg["widths"], cfg["depths"], cfg["dilations"], cfg["dec"]

        a = cfg["act"]
        self.stem = nn.Sequential(ConvBNAct(1, st, 3, act=a), ConvBNAct(st, st, 3, act=a))
        stages, cin = [], st
        for w, p, d, dl in zip(W, cfg["plain"], D, dil):
            blocks = ([ConvBNAct(cin, w, 3, s=2, act=a)] + [ConvBNAct(w, w, 3, act=a) for _ in range(p)]
                      + [ResBlock(w, dl, act=a) for _ in range(d)])
            stages.append(nn.Sequential(*blocks))
            cin = w
        self.stages = nn.ModuleList(stages)
        # decoder: 32 -> 16 -> 8 -> 4 -> 2
        dr = cfg["dec_res"]
        self.up16 = Up(W[4], W[3], dec[0], res=bool(dr[0]), act=a)
        self.up8 = Up(dec[0], W[2], dec[1], res=bool(dr[1]), act=a)
        self.up4 = Up(dec[1], W[1], dec[2], res=bool(dr[2]), act=a)
        self.up2 = Up(dec[2], W[0], dec[3], res=bool(dr[3]), act=a)
        h = cfg["head"]
        # one shared hidden layer for the stride-2 heads, then 1x1 to classes / regression
        self.head = ConvBNAct(dec[3], h, cfg.get("head_k", 3), act=a)
        self.heat_out = nn.Conv2d(h, n_classes, 1)
        self.reg_out = nn.Conv2d(h, 4, 1)
        mh, mu = cfg["mask_hidden"], cfg["mask_up"]
        self.mask_up = ConvBNAct(dec[3], mu, 1, act=a)
        self.mask_head = nn.Sequential(ConvBNAct(st + mu, mh, 3, act=a), nn.Conv2d(mh, n_masks, 1))
        # v2: stride-2 mask logits straight from the decoder (classes of line that
        # need context, e.g. tuplet / ending brackets vs staff lines and ledgers)
        sm = int(cfg.get("side_mask") or 0)
        self.side_mask = (nn.Sequential(ConvBNAct(dec[3], sm, 3, act=a), nn.Conv2d(sm, n_masks, 1))
                          if sm else None)
        self.attr_groups = [(str(n), int(k)) for n, k in (cfg.get("attrs") or [])]
        self.point_head = (PointHead(dec[3], int(cfg.get("attr_hidden", 48)),
                                     sum(k for _, k in self.attr_groups), a)
                           if self.attr_groups else None)
        self._init_heads()

    def _init_heads(self):
        # CenterNet prior: heatmaps start near 0.01 so the focal loss is stable
        nn.init.constant_(self.heat_out.bias, -4.6)
        nn.init.normal_(self.heat_out.weight, std=0.001)
        nn.init.constant_(self.mask_head[-1].bias, -3.0)
        if self.side_mask is not None:                     # starts as a no-op
            nn.init.zeros_(self.side_mask[-1].weight)
            nn.init.zeros_(self.side_mask[-1].bias)

    def forward(self, x, feats=False):
        """-> heat, reg, mask logits (and the stride-2 decoder features d2,
        input of the PointHead, if feats).

        Each feature map is let go as soon as the last layer that reads it has
        run, and without autograd the side mask is added in place: at its
        peak the forward holds 269 bytes of tensors per input pixel, not 487,
        the numbers the same to the bit (training keeps what autograd saved
        either way)."""
        f1 = self.stem(x)
        size = f1.shape[-2:]
        f2 = self.stages[0](f1)
        f4 = self.stages[1](f2)
        f8 = self.stages[2](f4)
        f16 = self.stages[3](f8)
        f32 = self.stages[4](f16)
        d = self.up16(f32, f16)
        del f32, f16
        d = self.up8(d, f8)
        del f8
        d = self.up4(d, f4)
        del f4
        d2 = self.up2(d, f2)
        del d, f2
        h = self.head(d2)
        heat = self.heat_out(h)
        reg = self.reg_out(h)
        del h
        m = torch.cat([F.interpolate(self.mask_up(d2), size=size, mode="bilinear", align_corners=False), f1], 1)
        del f1
        m = self.mask_head[0](m)             # its hidden layer takes the concatenation's place
        mask = self.mask_head[1](m)
        del m
        if self.side_mask is not None:
            side = F.interpolate(self.side_mask(d2), size=size, mode="bilinear", align_corners=False)
            mask = mask.add_(side) if not torch.is_grad_enabled() else mask + side
            del side
        if feats:
            return heat, reg, mask, d2
        return heat, reg, mask

    def fuse(self):
        for m in self.modules():
            if isinstance(m, ConvBNAct):
                m.fuse()
        return self


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------
# preprocessing shared by training and inference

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
    """Resize a uint8 image by `scale` the way the net expects (area for
    shrinking, linear for enlarging). Returns the image; its size is
    round(H * scale) x round(W * scale)."""
    h, w = img.shape[:2]
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    if (nh, nw) == (h, w):
        return img
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (nw, nh), interpolation=interp)


def resize_channels(a, size_wh, interp):
    """cv2.resize of an (H, W, C) array with any C (some OpenCV builds and
    interpolations accept at most 4 channels): groups of 4. Returns (h, w, C)."""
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
    of (h, w) arrays: the same resizes (groups of 4 channels), each group
    split as it comes, so the whole (h, w, C) result is never held at once."""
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
        except cv2.error:                                     # builds limited in channels
            out += list(np.moveaxis(r, 2, 0).copy())
    return out


def to_input(img_u8):
    """uint8 gray (0 ink, 255 paper) -> float32 array with ink = 1."""
    return (255.0 - img_u8.astype(np.float32)) * (1.0 / 255.0)


def pad32(a, mult=32):
    """Pad a 2-D float array (ink = 1, paper = 0) at the bottom/right to a multiple."""
    h, w = a.shape
    ph, pw = (-h) % mult, (-w) % mult
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw)))
    return a


# ----------------------------------------------------------------------------
# checkpoint I/O

def make_checkpoint(model, class_names, mask_names, *, src_interline=20.0, net_interline=16.0,
                    thresholds=None, mask_thresholds=None, data_version="", train_info=None,
                    half=True):
    """Build the small shippable checkpoint dict (conv weights fp16, BN fp32)."""
    sd = {}
    for k, v in model.state_dict().items():
        v = v.detach().cpu()
        if half and v.is_floating_point() and v.ndim == 4:
            v = v.half()
        sd[k] = v.clone()
    if thresholds is None:
        thresholds = [0.35] * len(class_names)
    if mask_thresholds is None:
        mask_thresholds = [0.5] * len(mask_names)
    return {
        "format": FORMAT,
        "config": dict(model.config),
        "class_names": list(class_names),
        "mask_names": list(mask_names),
        "src_interline": float(src_interline),
        "net_interline": float(net_interline),
        "thresholds": [float(t) for t in thresholds],
        "mask_thresholds": [float(t) for t in mask_thresholds],
        "data_version": str(data_version),
        "train_info": dict(train_info or {}),
        "state_dict": sd,
    }


def save_checkpoint(ck, path):
    """Write a make_checkpoint() dict as safetensors: plain numbers plus a JSON
    header. Unlike a pickle (.pt), such a file cannot run code when loaded."""
    meta = {k: v for k, v in ck.items() if k != "state_dict"}
    sd = {k: v.contiguous() for k, v in ck["state_dict"].items()}
    save_file(sd, str(path), metadata={"primavista": json.dumps(meta)})


def read_checkpoint(path):
    """A checkpoint file -> the make_checkpoint() dict."""
    if os.path.getsize(path) > MAX_MODEL_BYTES:
        raise ValueError(f"{path}: too big for a {FORMAT} checkpoint")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        head = (f.metadata() or {}).get("primavista")
        if not head:
            raise ValueError(f"{path}: not a {FORMAT} checkpoint")
        ck = json.loads(head)
        ck["state_dict"] = {k: f.get_tensor(k) for k in f.keys()}
    return ck


def default_threads():
    # measured on an i9-13900H (6P+8E, 20 threads): 6-8 threads are fastest,
    # more threads land on E-cores and slow every conv down
    n = os.cpu_count() or 4
    return max(1, min(8, n // 2))


def load(path, threads=None, fuse=True):
    """Load a checkpoint -> ReaderNet on CPU (float32, eval, BN folded).
    The checkpoint's metadata is in `model.meta`."""
    ck = read_checkpoint(path)
    if ck.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} checkpoint")
    model = ReaderNet(len(ck["class_names"]), len(ck["mask_names"]), ck["config"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in ck["state_dict"].items()})
    model.eval()
    if fuse:
        model.fuse()
    model.to(memory_format=torch.channels_last)        # faster oneDNN convs on CPU
    model.meta = {k: v for k, v in ck.items() if k != "state_dict"}
    if threads is None:
        threads = default_threads()
    if threads and torch.get_num_threads() != threads:
        torch.set_num_threads(threads)
    return model


def model_from_checkpoint_dict(ck):
    model = ReaderNet(len(ck["class_names"]), len(ck["mask_names"]), ck["config"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in ck["state_dict"].items()})
    model.meta = {k: v for k, v in ck.items() if k != "state_dict"}
    return model


# ----------------------------------------------------------------------------
# inference

def _forward_tiled(model, x, max_pixels, tile_w, overlap, feats=False):
    """Run the net on a padded (1, 1, H, W) tensor, whole or in overlapping
    vertical-cut tiles along x. Returns heat, reg (stride 2) and mask (stride 1)
    logits for the whole padded image (and the stride-2 features if feats)."""
    _, _, H, W = x.shape
    tile_w = max(256, (tile_w // 32) * 32)
    overlap = max(32, (overlap // 32) * 32)
    if H * W <= max_pixels or W <= tile_w:
        return model(x, feats=True) if feats else model(x)
    starts = tile_starts(W, tile_w, overlap)
    n = len(starts)
    # boundary between tile i and i+1: middle of their overlap, on the 32 grid
    bounds = [0] + [int(round((starts[i + 1] + starts[i] + tile_w) / 64.0)) * 32
                    for i in range(n - 1)] + [W]
    heat = reg = mask = d2 = None
    for i, s in enumerate(starts):
        e = s + tile_w
        if feats:
            h_, r_, m_, f_ = model(x[..., s:e], feats=True)
        else:
            h_, r_, m_ = model(x[..., s:e])
        if heat is None:
            cl = torch.channels_last if h_.is_contiguous(memory_format=torch.channels_last) \
                else torch.contiguous_format
            heat = torch.empty((1, h_.shape[1], H // 2, W // 2), dtype=h_.dtype, memory_format=cl)
            reg = torch.empty((1, r_.shape[1], H // 2, W // 2), dtype=r_.dtype, memory_format=cl)
            mask = torch.empty((1, m_.shape[1], H, W), dtype=m_.dtype, memory_format=cl)
            if feats:
                d2 = torch.empty((1, f_.shape[1], H // 2, W // 2), dtype=f_.dtype, memory_format=cl)
        a, b = bounds[i], bounds[i + 1]
        heat[..., a // 2:b // 2] = h_[..., (a - s) // 2:(b - s) // 2]
        reg[..., a // 2:b // 2] = r_[..., (a - s) // 2:(b - s) // 2]
        mask[..., a:b] = m_[..., a - s:b - s]
        if feats:
            d2[..., a // 2:b // 2] = f_[..., (a - s) // 2:(b - s) // 2]
            del f_
        del h_, r_, m_                  # not held while the next tile runs
    if feats:
        return heat, reg, mask, d2
    return heat, reg, mask


def tile_starts(W, tile_w, overlap):
    """x starts (multiples of 32) of tiles of width tile_w covering [0, W) with
    at least `overlap` px of context on each side of every internal seam."""
    step = max(32, tile_w - 2 * overlap) // 32 * 32
    starts = list(range(0, max(0, W - tile_w) + 1, step))
    if starts[-1] + tile_w < W:
        starts.append(W - tile_w)
    return starts


def _logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


# classes that can be confused with each other (name prefixes): the
# alternatives of a peak are the other classes of its family at its cell
ALT_PREFIXES = ("notehead_", "rest_", "acc_", "clef_", "ts_", "dot_", "flag_", "tuplet_")
N_ALTS = 3


def alt_families(names):
    """Class ids grouped by ALT_PREFIXES (families of two or more)."""
    fams = [[k for k, n in enumerate(names) if n.startswith(p)] for p in ALT_PREFIXES]
    return [f for f in fams if len(f) > 1]


def decode_heat(heat, reg, thresholds, max_objects=4000, stride=2, max_candidates=200_000,
                return_cells=False):
    """Peaks of the class heatmaps (3x3 local maxima above the class threshold).

    heat (h, w, K) logits and reg (h, w, 4), any strides (the NHWC view of a
    channels-last output is free). Returns an array of rows
    (cls, cx, cy, w, h, score) in NET pixel coordinates, w/h in interlines.
    max_pool2d is very slow on CPU, so the threshold goes first and the 3x3
    neighbourhood is only checked at the (few) candidates. return_cells: also
    the (y, x) peak cells (long tensors)."""
    h, w, K = heat.shape
    thr = torch.tensor([_logit(t) for t in thresholds], dtype=heat.dtype)
    cand = (heat > thr).nonzero(as_tuple=False)               # (n, 3) = y, x, cls
    if cand.shape[0] == 0:
        e = np.zeros((0, 6), np.float32)
        return (e, cand[:, 0], cand[:, 1]) if return_cells else e
    y, x, c = cand.unbind(1)
    v = heat[y, x, c]
    if v.shape[0] > max_candidates:
        top = torch.topk(v, max_candidates).indices
        y, x, c, v = y[top], x[top], c[top], v[top]
    keep = torch.ones_like(v, dtype=torch.bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                ny, nx = y + dy, x + dx
                inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
                n = heat[ny.clamp(0, h - 1), nx.clamp(0, w - 1), c]
                # strict on one side so a plateau of equal values yields one peak
                keep &= ((v > n) if (dy, dx) < (0, 0) else (v >= n)) | ~inside
    y, x, c, v = y[keep], x[keep], c[keep], v[keep]
    if v.shape[0] > max_objects:
        top = torch.topk(v, max_objects).indices
        y, x, c, v = y[top], x[top], c[top], v[top]
    r = reg[y, x].float()                                     # (n, 4)
    cx = (x.float() + r[:, 0].clamp(0, 1)) * stride
    cy = (y.float() + r[:, 1].clamp(0, 1)) * stride
    out = torch.stack([c.float(), cx, cy, r[:, 2].clamp(min=0), r[:, 3].clamp(min=0),
                       torch.sigmoid(v.float())], 1)
    if return_cells:
        return out.numpy(), y, x
    return out.numpy()


def alternatives(heat, y, x, c, families):
    """(n, N_ALTS, 2): the other classes of each peak's family (alt_families)
    at its cell (heat (h, w, K) logits, y/x/c the peaks' cells and classes),
    most likely first: (class id or -1 for none, sigmoid score)."""
    n = int(c.shape[0])
    res = np.full((n, N_ALTS, 2), -1.0, np.float32)
    res[:, :, 1] = 0.0
    if n == 0:
        return res
    cell = heat[y, x].float()                                 # (n, K)
    cn = c.numpy()
    for fam in families:
        fam = [k for k in fam if k < cell.shape[1]]
        rows = np.nonzero(np.isin(cn, fam))[0]
        if not len(rows) or len(fam) < 2:
            continue
        ft = torch.tensor(fam)
        sub = cell[torch.from_numpy(rows)][:, ft]             # (m, |fam|)
        own = torch.from_numpy(cn[rows])[:, None] == ft[None, :]
        sub = sub.masked_fill(own, float("-inf"))
        k = min(N_ALTS, len(fam) - 1)
        val, ix = torch.topk(sub, k, dim=1)
        res[rows, :k, 0] = ft[ix].numpy()
        res[rows, :k, 1] = torch.sigmoid(val).numpy()
    return res


# ----------------------------------------------------------------------------
# v2 heads: compositional classes and per-object attributes

STEM_NAMES = ("none", "up", "down")
POS_MIN = -12


def composed_variants(model):
    """Class names that a compositional model never predicts directly (their
    base class + the octave attribute name them)."""
    comp = model.config.get("compose") or {}
    return {n for base, vs in comp.items() for n in vs if n and n != base}


# Where a composed symbol's octave (the 8 / 15 of an octave clef or ottava
# mark) is read: fractions of its (base glyph) box height along its vertical
# axis, averaged. The 8 of a treble clef sits just beyond the glyph, about
# 0.57 box heights from its centre. train_reader.attr_loss teaches these
# points; a checkpoint names its own in config["oct_read"].
OCT_READ_FRACS = (-0.6, -0.45, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6)


def dedup_composed(det, cy_cells, cx_cells, class_names, comp, net_interline=16.0, extra=()):
    """Drop weaker peaks of a composed class (clef, ottava mark), or of a class
    in `extra` (config["no_overlap"]: arpeggio), that lie inside half a box of
    a stronger one: two such symbols never overlap; a clef often draws a second
    weak peak where its octave variant's centre would be (the variants' boxes
    include the 8), a tall arpeggio several along its ridge. det (n, 6) from
    decode_heat (net px, w/h in interlines). Returns det, cy_cells, cx_cells
    filtered."""
    classes = list(comp or {}) + [c for c in extra if c not in (comp or {})]
    if len(det) == 0 or not classes:
        return det, cy_cells, cx_cells
    keep = np.ones(len(det), bool)
    names = np.array([class_names[int(c)] for c in det[:, 0]])
    for base in classes:
        idx = np.nonzero(names == base)[0]
        if len(idx) < 2:
            continue
        idx = idx[np.argsort(-det[idx, 5], kind="stable")]
        kept = []
        for i in idx:
            for k in kept:
                w = max(det[i, 3], det[k, 3]) * net_interline
                h = max(det[i, 4], det[k, 4]) * net_interline
                if abs(det[i, 1] - det[k, 1]) < 0.5 * w and abs(det[i, 2] - det[k, 2]) < 0.5 * h:
                    keep[i] = False
                    break
            if keep[i]:
                kept.append(i)
    if keep.all():
        return det, cy_cells, cx_cells
    sel = torch.as_tensor(np.nonzero(keep)[0], dtype=torch.long)
    return det[keep], cy_cells[sel.to(cy_cells.device)], cx_cells[sel.to(cx_cells.device)]


@torch.no_grad()
def read_attrs(model, d2, det, cy_cells, cx_cells, class_names, net_interline=16.0):
    """Rename composed detections and read per-notehead attributes.

    det (n, 6) rows from decode_heat (classes renamed in place), cells (n,) the
    peak cells, d2 (1, C, H2, W2). Returns a list aligned with det: attribute
    dict or None. A composed detection's octave is read at the
    config["oct_read"] points along its box: for a base in config["oct_max"]
    the variant that any point gives at least tau (the 8 of an octave clef is
    seen only near it), else the default; otherwise the mean's argmax. A
    renamed variant's box is then extended by config["compose_box"] (the 8
    beside the base glyph)."""
    out = [None] * len(det)
    if model.point_head is None or len(det) == 0:
        return out
    comp = model.config.get("compose") or {}
    groups = model.attr_groups
    gi = {n: i for i, (n, _) in enumerate(groups)}
    sel = [i for i, row in enumerate(det)
           if class_names[int(row[0])].startswith("notehead_") or class_names[int(row[0])] in comp]
    if not sel:
        return out
    idx = torch.as_tensor(sel, dtype=torch.long)
    yy, xx = cy_cells[idx].long(), cx_cells[idx].long()
    # extra points along composed boxes, after the centres
    fr = [float(f) for f in (model.config.get("oct_read") or [0.0]) if f != 0.0]
    multi = [j for j, i in enumerate(sel) if class_names[int(det[i, 0])] in comp] if "octave" in gi and fr else []
    extra_of = {}
    if multi:
        h2 = d2.shape[2]
        ey, ex = [], []
        for j in multi:
            hc = float(det[sel[j], 4]) * net_interline / 2.0          # box height in cells
            extra_of[j] = range(len(yy) + len(ey), len(yy) + len(ey) + len(fr))
            ey += [min(max(int(yy[j]) + int(round(f * hc)), 0), h2 - 1) for f in fr]
            ex += [int(xx[j])] * len(fr)
        yy = torch.cat([yy, torch.as_tensor(ey, dtype=yy.dtype, device=yy.device)])
        xx = torch.cat([xx, torch.as_tensor(ex, dtype=xx.dtype, device=xx.device)])
    logits = model.point_head(d2, torch.zeros_like(yy), yy, xx).float()
    parts, o = [], 0
    for _, k in groups:
        parts.append(torch.softmax(logits[:, o:o + k], 1))
        o += k
    ids = {n: i for i, n in enumerate(class_names)}
    for j, i in enumerate(sel):
        name = class_names[int(det[i, 0])]
        if name in comp and "octave" in gi:
            po = parts[gi["octave"]]
            pts = [j] + list(extra_of.get(j, []))
            pr = po[pts].mean(0)
            allowed = torch.tensor([v is not None for v in comp[name]] + [False] * len(pr))[:len(pr)]
            pr[~allowed] = -1
            v = int(pr.argmax())
            tau = (model.config.get("oct_max") or {}).get(name)
            if tau is not None and len(pts) > 1:
                dflt = 0 if comp[name][0] is not None else int(allowed.float().argmax())
                pk = po[pts].clone()
                pk[:, ~allowed] = -1
                pk[:, dflt] = -1
                best = float(pk.max())
                v = int(pk.max(0).values.argmax()) if best >= tau else dflt
                if v != dflt:
                    pr = pk.max(0).values
            var = comp[name][v]
            det[i, 0] = ids[var]
            ext = (model.config.get("compose_box") or {}).get(var)
            if ext:                                   # [side, interlines]
                e = float(ext[1])
                det[i, 2] += (e if ext[0] == "bottom" else -e) * net_interline / 2.0
                det[i, 4] += e
            out[i] = {"octave": v, "octave_p": round(float(pr[v]), 4)}
            continue
        a = {}
        for (g, _), pr in zip(groups, parts):
            if g == "octave":
                continue
            v = int(pr[j].argmax())
            a[g + "_p"] = round(float(pr[j, v]), 4)
            if g == "stem":
                a[g] = STEM_NAMES[v]
            elif g == "pos":
                a[g] = v + POS_MIN
            elif g == "grace":
                a[g] = bool(v)
            else:
                a[g] = v
        out[i] = a
    return out


@torch.inference_mode()
def infer(model, img, interline=None, thresholds=None, want_masks=True, mask_dtype=np.uint8,
          max_pixels=2_600_000, tile_w=1536, overlap=128, max_objects=4000):
    """Detect glyphs and line-like masks in a chunk image.

    img        uint8 grayscale (or BGR) chunk, 0 = ink, 255 = paper.
    interline  measured staff interline of `img` in px (default: the
               checkpoint's src_interline, i.e. 20 px chunks).
    Returns {"objects": [(class_id, class_name, cx, cy, w, h, score), ...]
             (ORIGINAL image coordinates, continuous pixel units),
             "alts": per object, [(class_name, score), ...] the likeliest
             other classes of its family at its peak (alternatives),
             "masks": {name: (H, W) uint8 0-255 (or float32 0-1)},
             "scale": net px per original px, "timing": {...} (seconds),
             "attrs": [None or {...}] aligned with objects: per notehead (v2
             checkpoints) beams 0..4 (4 = four or more), stem none/up/down,
             pos (staff position, half spaces above the bottom line), dots,
             grace, each with a probability "<name>_p"}.
    """
    if getattr(model, "backend", None) == "onnx":       # primavista.backends: ONNX Runtime
        return model.infer(img, interline, thresholds, want_masks, mask_dtype, max_pixels, tile_w,
                           overlap, max_objects)
    t0 = time.perf_counter()
    meta = model.meta
    src_il = float(interline or meta["src_interline"])
    s = meta["net_interline"] / src_il
    names = meta["class_names"]
    thr = thresholds if thresholds is not None else meta["thresholds"]
    if isinstance(thr, (int, float)):
        thr = [float(thr)] * len(names)

    g = to_gray(img)
    H, W = g.shape
    small = resize_to(g, s)
    hn, wn = small.shape
    sx, sy = wn / W, hn / H                                   # exact per-axis scale
    a = pad32(to_input(small))
    x = torch.from_numpy(a)[None, None].contiguous(memory_format=torch.channels_last)
    t1 = time.perf_counter()
    v2 = getattr(model, "point_head", None) is not None
    d2 = None
    if v2:
        heat, reg, mask, d2 = _forward_tiled(model, x, max_pixels, tile_w, overlap, feats=True)
        skip = composed_variants(model)
        thr = [2.0 if n in skip else t for n, t in zip(names, thr)]       # never fire
    else:
        heat, reg, mask = _forward_tiled(model, x, max_pixels, tile_w, overlap)
    t2 = time.perf_counter()

    hh, hw = (hn + 1) // 2, (wn + 1) // 2
    hv, rv = heat[0].permute(1, 2, 0)[:hh, :hw], reg[0].permute(1, 2, 0)[:hh, :hw]
    det, py, px = decode_heat(hv, rv, thr, max_objects, return_cells=True)
    il_net = meta["net_interline"]
    if v2:
        det, py, px = dedup_composed(det, py, px, names, model.config.get("compose") or {}, il_net,
                                     model.config.get("no_overlap") or ())
    # the likeliest other classes at each peak (before read_attrs renames
    # composed classes)
    alt = alternatives(hv, py, px, torch.from_numpy(det[:, 0].astype(np.int64)), alt_families(names))
    attrs = read_attrs(model, d2, det, py, px, names, il_net) if v2 else [None] * len(det)
    del hv, rv, heat, reg, d2            # what is left to do needs only the masks
    objects = []
    for (c, cx, cy, bw, bh, sc), at, al in zip(det, attrs, alt):
        c = int(c)
        objects.append(((c, names[c], float(cx / sx), float(cy / sy),
                         float(bw * il_net / sx), float(bh * il_net / sy), float(sc)), at,
                        [(names[int(k)], float(p)) for k, p in al if k >= 0]))
    objects.sort(key=lambda o: (o[0][2], o[0][3]))
    attrs = [a for _, a, _ in objects]
    alts = [al for _, _, al in objects]
    objects = [o for o, _, _ in objects]
    t3 = time.perf_counter()

    masks = {}
    if want_masks:
        # sigmoid at net resolution (in place: the logits are not needed
        # again), then cv2 resizes of 4 channels (HWC) at a time
        m = torch.sigmoid_(mask)[0].permute(1, 2, 0)[:hn, :wn]
        if mask_dtype == np.uint8:
            m = m.mul_(255.0).add_(0.5).to(torch.uint8)
        else:
            m = m.contiguous()
        del mask
        mn = np.ascontiguousarray(m.numpy())
        del m
        chans = resize_split(mn, (W, H), cv2.INTER_LINEAR)
        del mn
        masks = {name: chans[i] for i, name in enumerate(meta["mask_names"])}
    t4 = time.perf_counter()
    return {"objects": objects, "alts": alts, "masks": masks, "scale": s, "attrs": attrs,
            "timing": {"prep": t1 - t0, "net": t2 - t1, "decode": t3 - t2,
                       "masks": t4 - t3, "total": t4 - t0}}
