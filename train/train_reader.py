"""Train ReaderNet (primavista/net.py) on the generated systems.

Run with the CUDA venv:

    python train/train_reader.py --data data --run r1 --steps 60000 --bs 16

    --smoke          a few minutes on a handful of files (proves the loop works)
    --resume         continue runs/<run>/last_state.pth (model, EMA, optimizer, step)
    --v2             ReaderNet v2: targets for symbols cut by the crop, octave
                     clefs / ottavas composed onto their base class + an octave
                     attribute, per-notehead attributes (beams, stem, staff
                     position, dots, grace) from a PointHead, a stride-2 side
                     mask head, repeat-factor sampling of rare classes
    --extra DIR      more training folders (comma-separated, relative to --data)
    --mix SPEC       training folders with their share of draws instead of
                     train/ + --extra: "train=0.5,train_v2extra=0.1,train_v3/camera=0.2"
                     (relative to --data; the first is the main root). A
                     sample's json "loader_mix" overrides the degradation mix.
    --schedule wsd   warmup-stable-decay instead of cosine
    --eval-ckpt F    only validate checkpoint F (same validation set and code)

Writes <data>/runs/<run>/
    train.log        progress + validation summaries
    val_<step>.json  full validation metrics (per class / per mask bit)
    last_state.pth   resumable state (every --ckpt-every steps and at each validation)
    best.safetensors          shippable checkpoint (EMA weights, fp16 convs, tuned per-class
                     thresholds) with the best val score
    latest.safetensors        the same format, EMA weights at the latest validation

Losses: CenterNet focal loss on the class heatmaps, L1 on sub-cell offsets
and box sizes (in interlines), BCE + soft Dice on the mask bits (thin
structures weighted up). AdamW, linear warmup + cosine, bf16 autocast, EMA.

Validation (EMA weights, whole systems like inference, deterministic
degradations): per-class detection precision / recall / F1 with centre
tolerance 0.3 interline (greedy matching in descending score order, so the
same pass gives PR curves for threshold tuning), and per-bit mask IoU / F1.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")   # else ~600 MB commit for per-thread buffers

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import reader_data as rd                              # noqa: E402
from primavista import net as rnet            # noqa: E402

DATA = Path(os.environ.get("PRIMAVISTA_DATA") or HERE.parent / "data")
TOL_IL = 0.3                                          # detection centre tolerance (interlines)

# mask bits that are thin lines: weighted up in the loss
THIN = {"staff_line", "ledger_line", "stem", "beam", "barline_thin", "barline_thick", "tie",
        "slur", "tuplet_bracket", "ending_bracket", "ottava_line"}


def mask_weights():
    w, pw = [], []
    for n in rd.MASK_NAMES:
        if n in THIN:
            w.append(1.5)
            pw.append(3.0)
        elif n in ("text", "cursor_or_noise"):
            w.append(0.5)
            pw.append(1.0)
        else:
            w.append(1.0)
            pw.append(1.5)
    return torch.tensor(w), torch.tensor(pw)


# ----------------------------------------------------------------------------
# losses

def focal_loss_ref(logits, gt):
    """CenterNet focal loss (alpha 2, beta 4), normalised by #positives (reference)."""
    x = logits.float()
    pos = gt.eq(1).float()
    logp, log1mp = F.logsigmoid(x), F.logsigmoid(-x)
    p = torch.sigmoid(x)
    pos_l = (pos * (1 - p) ** 2 * logp).sum()
    neg_l = ((1 - pos) * (1 - gt.float()) ** 4 * p ** 2 * log1mp).sum()
    return -(pos_l + neg_l) / pos.sum().clamp(min=1.0)


class _Focal(torch.autograd.Function):
    """Same loss (un-normalised) with an analytic gradient, one sample at a
    time: the autograd graph of the reference keeps ~10 fp32 copies of the
    (B, 87, H/2, W/2) heatmaps alive (GBs at batch 16)."""

    @staticmethod
    def _terms(xi, gi):
        xi = xi.float()
        gi = gi.float()
        p = torch.sigmoid(xi)
        logp = F.logsigmoid(xi)
        log1mp = logp - xi                                    # log(1 - sigmoid(x))
        return p, logp, log1mp, gi.eq(1), (1 - gi) ** 4

    @staticmethod
    def forward(ctx, x, gt):
        ctx.save_for_backward(x, gt)
        tot = torch.zeros((), device=x.device, dtype=torch.float32)
        for i in range(x.shape[0]):
            p, logp, log1mp, pos, w = _Focal._terms(x[i], gt[i])
            tot += torch.where(pos, (1 - p) ** 2 * logp, w * p * p * log1mp).sum()
        return -tot

    @staticmethod
    def backward(ctx, g):
        x, gt = ctx.saved_tensors
        gx = torch.empty_like(x)
        for i in range(x.shape[0]):
            p, logp, log1mp, pos, w = _Focal._terms(x[i], gt[i])
            q = 1 - p
            d_pos = 2 * p * q * q * logp - q * q * q
            d_neg = w * (p * p * p - 2 * p * p * q * log1mp)
            gx[i] = (g * torch.where(pos, d_pos, d_neg)).to(x.dtype)
        return gx, None


# --- fused CUDA elementwise kernels (PyTorch jiterator / NVRTC: no Triton or
# nvcc needed on Windows). The eager versions above are memory-bound: ~35
# passes over 60 M heatmap values per batch of 8 = most of the step time.

_JIT = {}

_FOCAL_COMMON = """
    float xf = static_cast<float>(x), gf = static_cast<float>(gt);
    float e = expf(-fabsf(xf));
    float logp = fminf(xf, 0.f) - log1pf(e);
    float log1mp = logp - xf;
    float p = xf >= 0.f ? 1.f / (1.f + e) : e / (1.f + e);
    float q = 1.f - p;
    float w = 1.f - gf; w = w * w; w = w * w;
"""
_FOCAL_FWD = """
template <typename T> T focal_fwd(T x, T gt) {""" + _FOCAL_COMMON + """
    float l = gf == 1.f ? q * q * logp : w * p * p * log1mp;
    return static_cast<T>(-l);
}
"""
_FOCAL_BWD = """
template <typename T> T focal_bwd(T x, T gt, T g) {""" + _FOCAL_COMMON + """
    float d = gf == 1.f ? 2.f * p * q * q * logp - q * q * q
                        : w * (p * p * p - 2.f * p * p * q * log1mp);
    return static_cast<T>(d * static_cast<float>(g));
}
"""
_MASK_COMMON = """
    float xf = static_cast<float>(x), tf = static_cast<float>(t), pwf = static_cast<float>(pw);
    float e = expf(-fabsf(xf));
    float sp_pos = fmaxf(xf, 0.f) + log1pf(e);       // softplus(x)
    float sp_neg = sp_pos - xf;                       // softplus(-x)
    float p = xf >= 0.f ? 1.f / (1.f + e) : e / (1.f + e);
"""
_MASK_FWD = """
template <typename T> void mask_fwd(T x, T t, T pw, T& bce, T& pt, T& pp) {""" + _MASK_COMMON + """
    bce = static_cast<T>(pwf * tf * sp_neg + (1.f - tf) * sp_pos);
    pt = static_cast<T>(p * tf);
    pp = static_cast<T>(p);
}
"""
_MASK_BWD = """
template <typename T> T mask_bwd(T x, T t, T pw, T cb, T S, T J, T cd) {""" + _MASK_COMMON + """
    float s = static_cast<float>(S);
    float d_bce = p * (pwf * tf + 1.f - tf) - pwf * tf;
    float d_dice = -(2.f * tf * s - static_cast<float>(J)) / (s * s) * p * (1.f - p);
    return static_cast<T>(static_cast<float>(cb) * d_bce + static_cast<float>(cd) * d_dice);
}
"""


def _jit(name):
    if name not in _JIT:
        from torch.cuda import jiterator as J
        if name == "focal_fwd":
            _JIT[name] = J._create_jit_fn(_FOCAL_FWD)
        elif name == "focal_bwd":
            _JIT[name] = J._create_jit_fn(_FOCAL_BWD)
        elif name == "mask_fwd":
            _JIT[name] = J._create_multi_output_jit_fn(_MASK_FWD, num_outputs=3)
        elif name == "mask_bwd":
            _JIT[name] = J._create_jit_fn(_MASK_BWD)
    return _JIT[name]


class _FocalJit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gt):
        ctx.save_for_backward(x, gt)
        tot = torch.zeros((), device=x.device, dtype=torch.float32)
        for i in range(x.shape[0]):                           # float outputs, per sample
            tot += _jit("focal_fwd")(x[i].float(), gt[i].float()).sum()
        return tot

    @staticmethod
    def backward(ctx, g):
        x, gt = ctx.saved_tensors
        gx = torch.empty_like(x)
        gf = g.float().reshape(1, 1, 1)
        for i in range(x.shape[0]):
            gx[i] = _jit("focal_bwd")(x[i].float(), gt[i].float(), gf)
        return gx, None


# Soft Dice only for mask bits that have pixels in the batch. On a batch
# without any, Dice = P / (P + 1) (P = summed probabilities) is minimal only
# when every pixel's probability is far below 1 / (pixels in the batch), and
# its gradient outweighs BCE's by ~1e5: sparse bits whose look-alikes are
# common (tuplet and volta brackets vs hairpins, slurs) were pushed to logits
# near -14 everywhere. r1 and the v2 proxy ranked bracket pixels highest
# (best F1 0.55 / 0.79 at logit -14.5) but never fired (F1 0 at logit 0).
DICE_ON_EMPTY = False


def dice_on(T):
    """Per-bit factor of the Dice term from the bits' positive counts T (M,)."""
    return torch.ones_like(T) if DICE_ON_EMPTY else (T > 0).to(T.dtype)


class _MaskJit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, t, w, pw):
        B, M = x.shape[:2]
        N = B * x.shape[2] * x.shape[3]
        z = lambda: torch.zeros(M, device=x.device, dtype=torch.float32)   # noqa: E731
        bce, I, P, T = z(), z(), z(), z()
        pwv = pw.float().view(M, 1, 1)
        for i in range(B):
            ti = t[i].float()
            b_, pt, pp = _jit("mask_fwd")(x[i].float(), ti, pwv)
            bce += b_.sum((1, 2))
            I += pt.sum((1, 2))
            P += pp.sum((1, 2))
            T += ti.sum((1, 2))
        dice = dice_on(T) * (1 - (2 * I + 1) / (P + T + 1))
        per_bit = W_BCE * bce / N + dice
        ctx.save_for_backward(x, t, w, pw, I, P, T)
        ctx.N = N
        ctx.mark_non_differentiable(per_bit)
        return (w * per_bit).sum() / w.sum(), per_bit

    @staticmethod
    def backward(ctx, g, _g2):
        x, t, w, pw, I, P, T = ctx.saved_tensors
        M = x.shape[1]
        ws = w.sum()
        cb = (g * w * W_BCE / (ws * ctx.N)).float().view(M, 1, 1)
        S = (P + T + 1).view(M, 1, 1)
        J = (2 * I + 1).view(M, 1, 1)
        cd = (g * w * dice_on(T) / ws).float().view(M, 1, 1)
        pwv = pw.float().view(M, 1, 1)
        gx = torch.empty_like(x)
        for i in range(x.shape[0]):
            gx[i] = _jit("mask_bwd")(x[i].float(), t[i].float(), pwv, cb, S, J, cd)
        return gx, None, None, None


USE_JIT = True


def focal_loss(logits, gt, npos=None):
    if npos is None:
        npos = gt.eq(1).sum()
    npos = npos.clamp(min=1).float() if torch.is_tensor(npos) else float(max(1, npos))
    fn = _FocalJit if (USE_JIT and logits.is_cuda) else _Focal
    return fn.apply(logits, gt) / npos


def reg_loss(reg_pred, ind, reg_t, ok):
    """L1 at the centre cells. reg_pred (B, 4, hh, hw)."""
    B, C, hh, hw = reg_pred.shape
    pr = reg_pred.float().reshape(B, C, hh * hw).gather(2, ind.unsqueeze(1).expand(B, C, ind.shape[1]))
    pr = pr.permute(0, 2, 1)                                  # (B, N, 4)
    m = ok.unsqueeze(-1).float()
    n = ok.sum().clamp(min=1).float()
    off = (F.l1_loss(pr[..., :2], reg_t[..., :2], reduction="none") * m).sum() / n
    size = (F.l1_loss(pr[..., 2:], reg_t[..., 2:], reduction="none") * m).sum() / n
    return off, size


W_BCE = 4.0


def mask_loss_ref(logits, tgt, w, pw):
    """Per-bit (BCE with pos_weight, mean over pixels) * W_BCE + soft Dice
    (over the batch), weighted mean over bits (reference implementation)."""
    x = logits.float()
    tgt = tgt.float()
    bce = F.binary_cross_entropy_with_logits(x, tgt, pos_weight=pw.view(1, -1, 1, 1),
                                             reduction="none").mean((0, 2, 3))
    p = torch.sigmoid(x)
    inter = (p * tgt).sum((0, 2, 3))
    den = p.sum((0, 2, 3)) + tgt.sum((0, 2, 3))
    dice = dice_on(tgt.sum((0, 2, 3))) * (1 - (2 * inter + 1) / (den + 1))
    per_bit = W_BCE * bce + dice
    return (w * per_bit).sum() / w.sum(), per_bit.detach()


class _MaskLoss(torch.autograd.Function):
    """mask_loss_ref with an analytic, per-sample gradient (low memory)."""

    @staticmethod
    def forward(ctx, x, t, w, pw):
        B, M = x.shape[:2]
        N = B * x.shape[2] * x.shape[3]
        z = lambda: torch.zeros(M, device=x.device, dtype=torch.float32)   # noqa: E731
        bce, I, P, T = z(), z(), z(), z()
        pwv = pw.view(M, 1, 1)
        for i in range(B):
            xi, ti = x[i].float(), t[i].float()
            p = torch.sigmoid(xi)
            bce += (pwv * ti * F.softplus(-xi) + (1 - ti) * F.softplus(xi)).sum((1, 2))
            I += (p * ti).sum((1, 2))
            P += p.sum((1, 2))
            T += ti.sum((1, 2))
        dice = dice_on(T) * (1 - (2 * I + 1) / (P + T + 1))
        per_bit = W_BCE * bce / N + dice
        ctx.save_for_backward(x, t, w, pw, I, P, T)
        ctx.N = N
        ctx.mark_non_differentiable(per_bit)
        return (w * per_bit).sum() / w.sum(), per_bit

    @staticmethod
    def backward(ctx, g, _g2):
        x, t, w, pw, I, P, T = ctx.saved_tensors
        M = x.shape[1]
        ws = w.sum()
        c_bce = (g * w * W_BCE / (ws * ctx.N)).view(M, 1, 1)
        S = (P + T + 1).view(M, 1, 1)
        J = (2 * I + 1).view(M, 1, 1)
        c_dice = (g * w * dice_on(T) / ws).view(M, 1, 1)
        pwv = pw.view(M, 1, 1)
        gx = torch.empty_like(x)
        for i in range(x.shape[0]):
            xi, ti = x[i].float(), t[i].float()
            p = torch.sigmoid(xi)
            d_bce = p * (pwv * ti + 1 - ti) - pwv * ti
            d_dice = -(2 * ti * S - J) / (S * S) * p * (1 - p)
            gx[i] = (c_bce * d_bce + c_dice * d_dice).to(x.dtype)
        return gx, None, None, None


def mask_loss(logits, tgt, w, pw):
    fn = _MaskJit if (USE_JIT and logits.is_cuda) else _MaskLoss
    return fn.apply(logits, tgt, w, pw)


# ----------------------------------------------------------------------------
# EMA

class EMA:
    def __init__(self, model, decay=0.999):
        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / 2000))
        msd = model.state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


# ----------------------------------------------------------------------------
# validation

def match_greedy(dets, gts, tol):
    """dets (n, 3) = cx, cy, score (sorted by score desc), gts (m, 2) ->
    tp flags per det (in the given order), number of gts."""
    tp = np.zeros(len(dets), bool)
    if len(dets) == 0 or len(gts) == 0:
        return tp
    used = np.zeros(len(gts), bool)
    d2 = ((dets[:, None, :2] - gts[None, :, :2]) ** 2).sum(-1)
    for i in range(len(dets)):
        row = np.where(used, np.inf, d2[i])
        j = int(np.argmin(row))
        if row[j] <= tol * tol:
            used[j] = True
            tp[i] = True
    return tp


class DetStats:
    """Accumulates scored detections per class for PR / F1 at any threshold."""

    def __init__(self, n_classes):
        self.K = n_classes
        self.scores = [[] for _ in range(n_classes)]
        self.tps = [[] for _ in range(n_classes)]
        self.n_gt = np.zeros(n_classes, int)
        self.loc_err = [[] for _ in range(n_classes)]

    def add(self, det, gt, tol):
        """det (n, 6) cls, cx, cy, w, h, score; gt (m, 5) cls, cx, cy, w, h (same coords)."""
        for c in range(self.K):
            g = gt[gt[:, 0] == c][:, 1:3] if len(gt) else np.zeros((0, 2))
            d = det[det[:, 0] == c] if len(det) else np.zeros((0, 6))
            self.n_gt[c] += len(g)
            if len(d) == 0:
                continue
            d = d[np.argsort(-d[:, 5])]
            tp = match_greedy(np.c_[d[:, 1:3], d[:, 5]], g, tol)
            self.scores[c].extend(d[:, 5].tolist())
            self.tps[c].extend(tp.tolist())

    def at(self, c, thr):
        s = np.asarray(self.scores[c])
        t = np.asarray(self.tps[c], bool)
        keep = s >= thr
        tp = int(t[keep].sum())
        fp = int(keep.sum() - tp)
        fn = int(self.n_gt[c] - tp)
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-9, p + r)
        return tp, fp, fn, p, r, f1

    def best_threshold(self, c, lo=0.1, hi=0.8, default=0.35, min_support=10):
        if self.n_gt[c] < min_support:
            return default
        best = (-1, default)
        for t in np.arange(lo, hi + 1e-9, 0.025):
            f1 = self.at(c, t)[5]
            if f1 > best[0] + 1e-9:
                best = (f1, float(round(t, 3)))
        return best[1]


@torch.no_grad()
def run_full(model, img_u8, device, amp=True):
    """Whole-system forward on the GPU. Returns heat, reg, mask logits (cropped)
    and the stride-2 features (v2 models, else None)."""
    hn, wn = img_u8.shape
    a = rnet.pad32(rnet.to_input(img_u8), 128)              # few distinct shapes for cuDNN
    x = torch.from_numpy(a)[None, None].to(device).contiguous(memory_format=torch.channels_last)
    d2 = None
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        if getattr(model, "point_head", None) is not None:
            heat, reg, mask, d2 = model(x, feats=True)
        else:
            heat, reg, mask = model(x)
    return heat.float(), reg.float(), mask[..., :hn, :wn].float(), (d2.float() if d2 is not None else None)


# The octave attribute (clefs, ottava marks) is also taught at cells away from
# the centre: along the box's vertical axis (net.OCT_READ_FRACS of its height,
# where net.read_attrs reads and averages it; the 8 of a treble clef sits near
# the bottom of the box) and a few cells around the centre (peaks land off it).
# Taught only at centres, the head had learned position ("clef body above me =
# 8vb") instead of looking for the 8: 4 cells below plain G clefs' centres it
# said 8vb (186/193), and a clef's second weak peak became a false G8vb.
OCT_POINTS = ([(f, 0, dx) for f in rnet.OCT_READ_FRACS for dx in (-2, 0, 2) if (f, dx) != (0.0, 0)]
              + [(0.0, dy, 0) for dy in (-4, -2, 2, 4)])


def attr_loss(model, d2, ok, ind, attrs, hw, box_h=None):
    """Cross-entropy of every attribute group at the positive centre cells
    (mean over the groups that have targets in the batch); the octave group
    also at the OCT_POINTS of each box (box_h (B, N): box heights in cells;
    one PointHead call, so its BatchNorm sees one batch)."""
    if not ok.any():
        return d2.sum() * 0.0
    b = torch.arange(ok.shape[0], device=d2.device).view(-1, 1).expand_as(ok)[ok]
    cell = ind[ok]
    at = attrs[ok]                                         # (n, 6)
    keep = (at >= 0).any(1)
    if not keep.any():
        return d2.sum() * 0.0
    b, cell, at = b[keep], cell[keep], at[keep]
    bh = box_h[ok][keep].float() if box_h is not None else torch.zeros(len(b), device=d2.device)
    names = [g for g, _ in model.attr_groups]
    yy, xx = cell // hw, cell % hw
    n0, jit = len(b), None
    if "octave" in names:
        og = names.index("octave")
        m = at[:, og] >= 0
        if m.any():
            j = torch.tensor(OCT_POINTS, device=d2.device, dtype=torch.float32)
            hh = d2.shape[2]
            dy = torch.round(j[None, :, 0] * bh[m, None]).long() + j[None, :, 1].long()
            jy = (yy[m, None] + dy).clamp(0, hh - 1).flatten()
            jx = (xx[m, None] + j[None, :, 2].long()).clamp(0, hw - 1).flatten()
            jb = b[m, None].expand(-1, len(j)).flatten()
            jit = at[m, og].repeat_interleave(len(j))
            b, yy, xx = torch.cat([b, jb]), torch.cat([yy, jy]), torch.cat([xx, jx])
    logits_all = model.point_head(d2, b, yy, xx).float()
    logits = logits_all[:n0]
    losses, o = [], 0
    for g, (name, k) in enumerate(model.attr_groups):
        t = at[:, g]
        if (t >= 0).any():
            losses.append(F.cross_entropy(logits[:, o:o + k], torch.where(t < k, t, -1), ignore_index=-1))
        if name == "octave" and jit is not None:
            losses.append(F.cross_entropy(logits_all[n0:, o:o + k], torch.where(jit < k, jit, -1), ignore_index=-1))
        o += k
    return torch.stack(losses).mean() if losses else d2.sum() * 0.0


@torch.no_grad()
def validate(model, loader, device, thresholds=None, min_thr=0.1, max_items=None, log=None):
    bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False                  # every system has another size
    try:
        return _validate(model, loader, device, thresholds, min_thr, max_items)
    finally:
        torch.backends.cudnn.benchmark = bench


def _validate(model, loader, device, thresholds, min_thr, max_items):
    model.eval()
    K, M = rd.N_CLASSES, rd.N_MASKS
    stats = DetStats(K)
    inter = np.zeros(M)
    union = np.zeros(M)
    tp_m = np.zeros(M)
    fp_m = np.zeros(M)
    fn_m = np.zeros(M)
    tol = TOL_IL * rd.NET_INTERLINE
    t0 = time.time()
    n = 0
    v2 = getattr(model, "point_head", None) is not None
    skip = rnet.composed_variants(model) if v2 else set()
    dec_thr = [2.0 if nm in skip else min_thr for nm in rd.CLASS_NAMES]
    acc = AttrAcc()
    for batch in loader:
        for it in batch:
            heat, reg, mask, d2 = run_full(model, it["img"], device)
            hn, wn = it["img"].shape
            hh, hw = (hn + 1) // 2, (wn + 1) // 2
            det, py, px = rnet.decode_heat(heat[0].permute(1, 2, 0)[:hh, :hw].cpu(),
                                           reg[0].permute(1, 2, 0)[:hh, :hw].cpu(), dec_thr, 20000,
                                           return_cells=True)
            if v2:
                det, py, px = rnet.dedup_composed(det, py, px, rd.CLASS_NAMES, model.config.get("compose") or {},
                                                  rd.NET_INTERLINE, model.config.get("no_overlap") or ())
                attrs = rnet.read_attrs(model, d2, det, py.to(device), px.to(device), rd.CLASS_NAMES,
                                        rd.NET_INTERLINE)
                if "attrs" in it:
                    acc.add(det, attrs, it["objs"], it["attrs"], tol)
            stats.add(det, it["objs"], tol)
            tgt = rd.unpack_mask_t(torch.from_numpy(it["mask"].view(np.int16))[None].to(device))
            pred = mask > 0                                   # p > 0.5
            tb = tgt > 0.5
            inter += (pred & tb).sum((0, 2, 3)).cpu().numpy()
            union += (pred | tb).sum((0, 2, 3)).cpu().numpy()
            tp_m += (pred & tb).sum((0, 2, 3)).cpu().numpy()
            fp_m += (pred & ~tb).sum((0, 2, 3)).cpu().numpy()
            fn_m += (~pred & tb).sum((0, 2, 3)).cpu().numpy()
            n += 1
            if max_items and n >= max_items:
                break
        if max_items and n >= max_items:
            break
    thr = thresholds or [0.35] * K
    per_class = {}
    for c in range(K):
        tp, fp, fn, p, r, f1 = stats.at(c, thr[c])
        per_class[rd.CLASS_NAMES[c]] = {"n_gt": int(stats.n_gt[c]), "tp": tp, "fp": fp, "fn": fn,
                                        "p": round(p, 4), "r": round(r, 4), "f1": round(f1, 4),
                                        "thr": thr[c], "best_thr": stats.best_threshold(c)}
    TP = sum(v["tp"] for v in per_class.values())
    FP = sum(v["fp"] for v in per_class.values())
    FN = sum(v["fn"] for v in per_class.values())
    micro_p, micro_r = TP / max(1, TP + FP), TP / max(1, TP + FN)
    micro_f1 = 2 * micro_p * micro_r / max(1e-9, micro_p + micro_r)
    supported = [v["f1"] for v in per_class.values() if v["n_gt"] >= 20]
    macro_f1 = float(np.mean(supported)) if supported else 0.0
    per_mask = {}
    for i, name in enumerate(rd.MASK_NAMES):
        iou = inter[i] / max(1, union[i])
        p = tp_m[i] / max(1, tp_m[i] + fp_m[i])
        r = tp_m[i] / max(1, tp_m[i] + fn_m[i])
        f1 = 2 * p * r / max(1e-9, p + r)
        per_mask[name] = {"iou": round(float(iou), 4), "f1": round(float(f1), 4),
                          "p": round(float(p), 4), "r": round(float(r), 4),
                          "pos_px": int(tp_m[i] + fn_m[i])}
    mask_f1 = [v["f1"] for k, v in per_mask.items() if v["pos_px"] > 0 and k != "cursor_or_noise"]
    mean_mask_f1 = float(np.mean(mask_f1)) if mask_f1 else 0.0
    score = 0.5 * macro_f1 + 0.2 * micro_f1 + 0.3 * mean_mask_f1
    res = {"n_images": n, "seconds": round(time.time() - t0, 1), "score": round(score, 4),
           "det_micro": {"p": round(micro_p, 4), "r": round(micro_r, 4), "f1": round(micro_f1, 4)},
           "det_macro_f1": round(macro_f1, 4), "mask_mean_f1": round(mean_mask_f1, 4),
           "per_class": per_class, "per_mask": per_mask,
           "tuned_thresholds": [stats.best_threshold(c) for c in range(K)]}
    if acc.n:
        res["attrs"] = acc.summary()
    return res, stats


class AttrAcc:
    """Accuracy of the per-notehead attributes on validation: every GT
    notehead with a detected notehead (any notehead class, score >= 0.35)
    within the centre tolerance."""
    NAMES = ("beams", "stem", "pos", "dots", "grace")

    def __init__(self):
        self.n = 0
        self.ok = {k: 0 for k in self.NAMES}
        self.cm = {k: {} for k in self.NAMES}

    def add(self, det, attrs, gt, gt_attrs, tol):
        names = rd.CLASS_NAMES
        di = [i for i in range(len(det)) if names[int(det[i, 0])].startswith("notehead_")
              and det[i, 5] >= 0.35 and attrs[i] is not None]
        gi = [j for j in range(len(gt)) if names[int(gt[j, 0])].startswith("notehead_")
              and gt_attrs[j, 0] >= 0]
        if not di or not gi:
            return
        d = det[di][:, 1:3]
        used = set()
        for j in gi:
            dd = ((d - gt[j, 1:3]) ** 2).sum(1)
            k = int(np.argmin(dd))
            if dd[k] > tol * tol or k in used:
                continue
            used.add(k)
            a = attrs[di[k]]
            pred = {"beams": a["beams"], "stem": rnet.STEM_NAMES.index(a["stem"]),
                    "pos": a["pos"] - rnet.POS_MIN, "dots": a["dots"], "grace": int(a["grace"])}
            self.n += 1
            for g, name in enumerate(self.NAMES):
                t = int(gt_attrs[j, g])
                self.ok[name] += int(pred[name] == t)
                key = f"{t}>{pred[name]}"
                self.cm[name][key] = self.cm[name].get(key, 0) + 1

    def summary(self):
        out = {"n_noteheads": self.n}
        for k in self.NAMES:
            out[k] = round(self.ok[k] / max(1, self.n), 4)
            errs = sorted(((v, c) for c, v in self.cm[k].items() if c.split(">")[0] != c.split(">")[1]),
                          reverse=True)[:6]
            out[k + "_top_errors"] = {c: v for v, c in errs}
        return out


def summarize(res, top=8):
    pc = [(k, v) for k, v in res["per_class"].items() if v["n_gt"] >= 20]
    worst = sorted(pc, key=lambda kv: kv[1]["f1"])[:top]
    pm = [(k, v) for k, v in res["per_mask"].items() if v["pos_px"] > 0]
    s = (f"score {res['score']:.4f} | det micro P {res['det_micro']['p']:.3f} R {res['det_micro']['r']:.3f} "
         f"F1 {res['det_micro']['f1']:.3f} macroF1 {res['det_macro_f1']:.3f} | mask meanF1 "
         f"{res['mask_mean_f1']:.3f} | {res['n_images']} imgs {res['seconds']}s\n")
    s += "    worst classes: " + ", ".join(f"{k} {v['f1']:.2f} (P{v['p']:.2f} R{v['r']:.2f} n{v['n_gt']})"
                                         for k, v in worst) + "\n"
    s += "    masks F1: " + ", ".join(f"{k} {v['f1']:.3f}" for k, v in pm)
    rare = [k for k in ("clef_G8vb", "clef_G8va", "clef_F8vb", "ottava_8va", "ottava_8vb", "ottava_15ma",
                        "ottava_15mb", "arpeggio") if res["per_class"].get(k, {}).get("n_gt", 0)]
    if rare:
        s += "\n    rare: " + ", ".join(f"{k} {res['per_class'][k]['tp']}/{res['per_class'][k]['n_gt']}"
                                     f" fp{res['per_class'][k]['fp']}" for k in rare)
    if "attrs" in res:
        a = res["attrs"]
        s += "\n    attrs (" + str(a["n_noteheads"]) + " heads): " + ", ".join(
            f"{k} {a[k]:.4f}" for k in AttrAcc.NAMES)
    return s


# ----------------------------------------------------------------------------
# main

def param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step, total, base, warmup, final_frac=0.02, schedule="cosine", decay_frac=0.2):
    """Linear warmup, then cosine to final_frac * base, or (schedule "wsd")
    constant until the last decay_frac of the steps and a linear decay there
    (warmup-stable-decay: any checkpoint of the stable phase can be cooled
    down later, and the run can be extended)."""
    if step < warmup:
        return base * (step + 1) / warmup
    if schedule == "wsd":
        d0 = total - int(decay_frac * total)
        if step < d0:
            return base
        t = min(1.0, (step - d0) / max(1, total - d0))
        return base * (1 - (1 - final_frac) * t)
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * t)))


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8", buffering=1)

    def __call__(self, *a):
        s = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")


def data_version(root):
    p = Path(root) / "VERSION"
    for cand in (p, Path(root) / "version.txt", Path(root) / "manifest.json"):
        if cand.exists():
            try:
                return cand.read_text(encoding="utf-8")[:200].strip()
            except Exception:
                pass
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--run", default="r1")
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--crop", type=int, nargs=2, default=[448, 768])
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--val-every", type=int, default=3000)
    ap.add_argument("--val-n", type=int, default=400)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--config", default="", help="JSON overrides of net.DEFAULT_CONFIG")
    ap.add_argument("--w-off", type=float, default=1.0)
    ap.add_argument("--w-size", type=float, default=0.2)
    ap.add_argument("--w-mask", type=float, default=1.0)
    ap.add_argument("--no-degrade", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", default="", help="start from these weights (checkpoint)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--v2", action="store_true", help="ReaderNet v2 targets and heads (see the docstring)")
    ap.add_argument("--extra", default="", help="more training folders, comma-separated, relative to --data")
    ap.add_argument("--mix", default="", help="folders with shares, e.g. train=0.6,train_v3/camera=0.2 "
                    "(replaces train/ + --extra)")
    ap.add_argument("--repeat-t", type=float, default=0.1, help="v2 repeat-factor threshold (0 = off)")
    ap.add_argument("--repeat-cap", type=float, default=8.0)
    ap.add_argument("--w-attr", type=float, default=0.2)
    ap.add_argument("--side-mask", type=int, default=16, help="v2 stride-2 side mask head width (0 = off)")
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "wsd"])
    ap.add_argument("--decay-frac", type=float, default=0.2, help="wsd: fraction of steps in the decay")
    ap.add_argument("--per-load", type=int, default=2, help="training crops per loaded system")
    ap.add_argument("--val-root", default="", help="validation folder (default <data>/val)")
    ap.add_argument("--eval-ckpt", default="", help="only validate this checkpoint and exit")
    ap.add_argument("--stop-at", type=int, default=0, help="stop (resumable) after this step")
    ap.add_argument("--bench-every", type=int, default=0,
                    help="run eval_notes on the latest checkpoint every N steps (0 = off), in the background")
    ap.add_argument("--bench-from", type=int, default=0, help="first step eligible for a bench run")
    ap.add_argument("--lowres-scan", type=float, default=0.0,
                    help="share of training scans made at 8-13 px staff spacing, half bilevel (real library scans)")
    ap.add_argument("--dice-on-empty", action="store_true",
                    help="old mask loss: Dice also for bits without pixels in the batch (r1, r2)")
    ap.add_argument("--bench-dir", default="", help="bench folder for --bench-every (default: eval_notes' own)")
    ap.add_argument("--bench-gate", default="",
                    help="job-gate script that queues the background bench with other heavy jobs on a shared PC")
    ap.add_argument("--keep-awake", action="store_true",
                    help="Windows: ask the system not to sleep while this run trains (released when it exits)")
    ap.add_argument("--gpu-mask", action="store_true",
                    help="workers send source-resolution mask crops, resized on the GPU (bit-exact, less worker CPU)")
    ap.add_argument("--no-cudnn-benchmark", action="store_true",
                    help="no cuDNN autotuning (it takes minutes when another process is using the GPU)")
    args = ap.parse_args()
    global DICE_ON_EMPTY
    DICE_ON_EMPTY = args.dice_on_empty
    if args.keep_awake and sys.platform == "win32":
        import ctypes                    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, held by this thread
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    data = Path(args.data)
    if args.smoke:
        args.steps, args.val_every, args.val_n, args.ckpt_every, args.log_every = 300, 150, 8, 150, 20
        args.workers, args.bs, args.warmup = 2, 4, 50
    runs = Path(args.runs_dir) if args.runs_dir else data / ("runs_smoke" if args.smoke else "runs")
    out = runs / args.run
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "train.log")

    while not torch.cuda.is_available():                     # torch may be being reinstalled
        log("CUDA not available; waiting 60 s")
        time.sleep(60)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = not args.no_cudnn_benchmark
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    cfg = dict(rnet.DEFAULT_CONFIG)
    if args.v2:
        cfg.update({"attrs": [[n, k] for n, k in zip(rd.ATTR_NAMES, rd.ATTR_SIZES)],
                    "side_mask": args.side_mask, "compose": rd.COMPOSE_DECODE,
                    "compose_box": rd.COMPOSE_BOX, "oct_read": list(rnet.OCT_READ_FRACS),
                    "oct_max": rd.OCT_MAX})
    cfg.update(json.loads(args.config) if args.config else {})
    if args.eval_ckpt:
        return eval_only(args, data, out, log, device)
    model = rnet.ReaderNet(rd.N_CLASSES, rd.N_MASKS, cfg)
    if args.init:
        ck = rnet.read_checkpoint(args.init)
        sd = ck["state_dict"]
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
        log("init from", args.init)
    model = model.to(device).to(memory_format=torch.channels_last)
    ema = EMA(model, args.ema)
    opt = torch.optim.AdamW(param_groups(model, args.wd), lr=args.lr, betas=(0.9, 0.99))
    step, best, history = 0, -1.0, []
    if args.resume and (out / "last_state.pth").exists():
        st = torch.load(out / "last_state.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"])
        ema.m.load_state_dict(st["ema"])
        ema.updates = st.get("ema_updates", st["step"])
        opt.load_state_dict(st["opt"])
        step, best, history = st["step"], st.get("best", -1.0), st.get("history", [])
        cfg = st.get("config", cfg)
        log(f"resumed from step {step} (best {best:.4f})")

    train_root = data / "train"
    val_root = Path(args.val_root) if args.val_root else data / "val"
    extra = [data / e for e in args.extra.split(",") if e.strip()]
    mix_w = None
    if args.mix:
        folders, mix_w = rd.parse_mix(args.mix, data)
        train_root, extra = folders[0], folders[1:]
    lim = 64 if args.smoke else None
    # validation set: val/ if the generator has written enough of it, else a
    # fixed holdout of train/ (the first val_n samples), excluded from training.
    # The choice is stored in the run state so a resumed run keeps it.
    holdout = None
    if args.resume and (out / "last_state.pth").exists():
        holdout = st.get("val_holdout")
    elif len(rd.list_samples(val_root)) < min(args.val_n, 100):
        holdout = [p.name for p in rd.list_samples(train_root)[:args.val_n]]
    # dynamic: the generator may still be writing train/; workers re-list it every 5 min
    ds_kw = dict(root=train_root, train=True, crop=tuple(args.crop), seed=args.seed + step,
                 limit=lim, degrade=not args.no_degrade, dynamic=not args.smoke, exclude=holdout)
    if args.gpu_mask:
        ds_kw.update(gpu_mask=True)
    if args.lowres_scan > 0:
        ds_kw.update(lowres=args.lowres_scan)
    if args.v2:
        ds_kw.update(v2=True, roots=extra)
    elif extra:
        ds_kw.update(roots=extra)
    if mix_w:
        ds_kw.update(weights=mix_w)
    ds = rd.ReaderDataset(**ds_kw)
    if args.v2 and args.repeat_t > 0 and ds.items:
        t_rf = time.time()
        pres = rd.class_presence(ds.items, cache=out / "class_presence.npz", workers=2)
        rf, freq = rd.repeat_factors(pres, args.repeat_t, args.repeat_cap)
        ds_kw["repeat"] = {str(p_): float(r_) for p_, r_ in zip(ds.items, rf) if r_ > 1.0}
        # crop centring weights from the presence of every system, not a sample
        ds.cls_w = 1.0 / np.sqrt(np.maximum(pres.sum(0), 1.0))
        rare = sorted(((float(freq[c]), rd.CLASS_NAMES[c]) for c in range(rd.N_CLASSES) if freq[c] > 0))[:8]
        log(f"repeat factors (t {args.repeat_t}): mean {rf.mean():.3f}, {int((rf > 1).sum())} systems > 1, "
            f"max {rf.max():.2f} ({time.time() - t_rf:.0f} s); rarest: "
            + ", ".join(f"{n} {f:.4f}" for f, n in rare))
    ds_kw["cls_w"] = ds.cls_w.tolist()          # workers skip the class-frequency scan
    if holdout:
        vs_kw = dict(root=train_root, train=False, degrade=not args.no_degrade,
                     items=[train_root / n for n in holdout], v2=args.v2)
        log(f"val/ not ready: validating on a holdout of {len(holdout)} train systems "
            f"({holdout[0]}..{holdout[-1]}), excluded from training")
    else:
        vs_kw = dict(root=val_root, train=False, limit=args.val_n, degrade=not args.no_degrade, v2=args.v2)
    n_val = len(rd.ReaderDataset(**vs_kw))
    log(f"run {args.run}: {len(ds.items)} train / {n_val} val systems from {data}; "
        f"params {rnet.n_params(model) / 1e6:.2f}M; config {json.dumps(cfg)}")
    log("args", json.dumps(vars(args)))
    if mix_w:
        cnt = {}
        for p_ in ds.items:
            cnt[str(p_.parent)] = cnt.get(str(p_.parent), 0) + 1
        tot = sum(w for f, w in mix_w.items() if cnt.get(f))
        log("mix: " + ", ".join(f"{Path(f).relative_to(data).as_posix()} {cnt.get(f, 0)} systems "
                                f"{(w / tot if cnt.get(f) else 0):.2f}" for f, w in mix_w.items()))
    if rd._degrade is None:
        log("WARNING: train/degrade.py not importable, using the fallback degradation:",
            getattr(rd, "_degrade_err", ""))
    # the torch-free workers resize with a copy of net.resize_to: must be identical
    xr = np.random.default_rng(0).integers(0, 256, (97, 301), dtype=np.uint8)
    for sc in (0.8, 0.737, 0.86, 1.0, 1.13):
        assert np.array_equal(rd._resize_to_copy(xr, sc), rnet.resize_to(xr, sc)), sc

    # data workers are torch-free processes (see reader_data.Feeder)
    feeder = rd.Feeder(ds_kw, args.bs, max(1, args.workers), per_load=args.per_load)
    vl = lambda: rd.val_items(vs_kw, n_val, workers=max(1, min(2, args.workers)))  # noqa: E731
    mw, mpw = (t.to(device) for t in mask_weights())
    meta = dict(class_names=rd.CLASS_NAMES, mask_names=rd.MASK_NAMES,
                src_interline=rd.SRC_INTERLINE, net_interline=rd.NET_INTERLINE,
                data_version=data_version(data))

    def save_last():
        torch.save({"model": model.state_dict(), "ema": ema.m.state_dict(), "ema_updates": ema.updates,
                    "opt": opt.state_dict(), "step": step, "best": best, "history": history,
                    "config": cfg, "args": vars(args), "val_holdout": holdout}, out / "last_state.tmp")
        os.replace(out / "last_state.tmp", out / "last_state.pth")

    def do_val():
        nonlocal best
        res, stats = validate(ema.m, vl(), device)
        res["step"] = step
        (out / f"val_{step:06d}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        history.append({"step": step, "score": res["score"], "det_micro_f1": res["det_micro"]["f1"],
                        "det_macro_f1": res["det_macro_f1"], "mask_mean_f1": res["mask_mean_f1"]})
        log(f"VAL step {step} (train systems now {len(rd.list_samples(train_root))}): " + summarize(res))
        ck = rnet.make_checkpoint(ema.m, thresholds=res["tuned_thresholds"],
                                  train_info={"step": step, "val": {k: res[k] for k in
                                              ("score", "det_micro", "det_macro_f1", "mask_mean_f1")},
                                              "run": args.run},
                                  **meta)
        rnet.save_checkpoint(ck, out / "latest.tmp")
        os.replace(out / "latest.tmp", out / "latest.safetensors")
        if res["score"] > best:
            best = res["score"]
            rnet.save_checkpoint(ck, out / "best.tmp")
            os.replace(out / "best.tmp", out / "best.safetensors")
            log(f"  new best {best:.4f} -> {out / 'best.safetensors'}")
        # plateau report: best of the last 5 evals vs the 5 before
        if len(history) >= 10:
            recent = max(h["score"] for h in history[-5:])
            before = max(h["score"] for h in history[-10:-5])
            if recent - before < 0.002:
                log(f"  PLATEAU: best score of the last 5 evals {recent:.4f} vs {before:.4f} before")
        model.train()

    bench = BenchRunner(out, log, gate=args.bench_gate or None,
                        bench_dir=args.bench_dir or None) if args.bench_every else None
    model.train()
    t_last, n_seen, t_data = time.time(), 0, 0.0
    run_loss = {}
    try:
        while step < args.steps:
            t_d = time.time()
            batch = feeder.get()
            t_data += time.time() - t_d
            for g in opt.param_groups:
                g["lr"] = lr_at(step, args.steps, args.lr, args.warmup, schedule=args.schedule,
                                decay_frac=args.decay_frac)
            img = batch["img"].to(device, non_blocking=True)
            x = rd.to_input(img).contiguous(memory_format=torch.channels_last)
            if "mask_src" in batch:
                m16 = rd.masks_from_src(batch["mask_src"], batch["mask_src_hw"].numpy(), batch["mask_geo"].numpy(),
                                        batch["mask_bits"].numpy(), img.shape[2], img.shape[3], device)
            else:
                m16 = batch["mask"].to(device, non_blocking=True)
            mtgt = rd.unpack_mask_t(m16)
            objs = batch["objs"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            hh, hw = x.shape[2] // 2, x.shape[3] // 2
            if args.v2:
                heat_t, ind, reg_t, ok, attr_t = rd.build_targets_v2(objs, valid, rd.N_CLASSES, hh, hw)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    heat, reg, mask, d2 = model(x, feats=True)
                    l_attr = attr_loss(model, d2, ok, ind, attr_t, hw,
                                       box_h=reg_t[..., 3] * rd.NET_INTERLINE / 2)
            else:
                heat_t, ind, reg_t, ok = rd.build_targets(objs, valid, rd.N_CLASSES, hh, hw)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    heat, reg, mask = model(x)
                l_attr = None
            l_heat = focal_loss(heat, heat_t)
            l_off, l_size = reg_loss(reg, ind, reg_t, ok)
            l_mask, _ = mask_loss(mask, mtgt, mw, mpw)
            loss = l_heat + args.w_off * l_off + args.w_size * l_size + args.w_mask * l_mask
            if l_attr is not None:
                loss = loss + args.w_attr * l_attr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            ema.update(model)
            step += 1
            n_seen += img.shape[0]
            for k, v in (("loss", loss), ("heat", l_heat), ("off", l_off), ("size", l_size),
                         ("mask", l_mask), ("attr", l_attr), ("gn", gn)):
                if v is not None:
                    run_loss[k] = run_loss.get(k, 0.0) + v.detach()
            if step % args.log_every == 0:
                dt = time.time() - t_last
                parts = " ".join(f"{k} {float(v) / args.log_every:.4f}" for k, v in run_loss.items())
                log(f"step {step}/{args.steps} lr {opt.param_groups[0]['lr']:.2e} {parts} | "
                    f"{n_seen / dt:.1f} img/s data-wait {100 * t_data / dt:.0f}% "
                    f"gpu {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
                t_last, n_seen, t_data, run_loss = time.time(), 0, 0.0, {}
                if not math.isfinite(loss.item()):
                    log("non-finite loss, stopping")
                    return
            if step % args.val_every == 0 or step == args.steps:
                do_val()
                save_last()
                if bench is not None and step >= args.bench_from and \
                        (step % args.bench_every == 0 or step == args.steps):
                    bench.start(out / "latest.safetensors", step)
            elif step % args.ckpt_every == 0:
                save_last()
            if bench is not None and step % 200 == 0:
                bench.poll()
            if args.stop_at and step >= args.stop_at:
                save_last()
                log(f"stopped at step {step} (--stop-at); resume with --resume")
                break
    finally:
        feeder.close()
    if bench is not None:
        if device.type == "cuda":
            # the last bench may wait hours in the job queue: free the GPU for
            # the next run meanwhile (everything is saved)
            model.cpu()
            ema.m.cpu()
            opt.state.clear()
            torch.cuda.empty_cache()
        log(f"training finished at step {step}; waiting for the last bench (GPU released)")
        bench.close(wait=step >= args.steps)
    log(f"done: {step} steps, best score {best:.4f}")


# ----------------------------------------------------------------------------
# checkpoint selection on the note-level bench (train/eval_notes.py) in the background

BENCH_DEFECTS = {"0008", "0020", "0061", "0070", "0157", "0233", "0283", "0015"}   # truth / crop defects


def free_ram_gb():
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2**30
    except Exception:
        try:
            with open("/proc/meminfo") as f:
                kv = dict(line.split(":", 1) for line in f)
            return int(kv["MemAvailable"].split()[0]) / 2**20
        except Exception:
            return 99.0


def bench_scores(path):
    """eval_notes --out json -> note F1 per kind, all lines and without the
    known bench defects."""
    import scoring
    got = json.loads(Path(path).read_text(encoding="utf-8"))
    res = {}
    for tag, rows in (("all", got), ("clean_set", [g for g in got if g[0] not in BENCH_DEFECTS])):
        for kind in ("clean", "scan", "video", "all"):
            cs = [c for _, k, c, _ in rows if kind in (k, "all")]
            if cs:
                sm = scoring.summarize(cs)
                res[f"{tag}/{kind}"] = round(sm["pitch_onset"]["F1"], 4)
                if kind == "all":
                    res[f"{tag}/missed"] = int(sum(c.get("n_truth", 0) - c.get("tp_po", 0) for c in cs))
    return res


class BenchRunner:
    """Runs eval_notes.py --context on a checkpoint in a background process
    (CPU; only when enough RAM is free), keeps bench_best.safetensors.
    gate: a job-gate script (gate.py --name LABEL -- command) that queues the
    bench with the other heavy jobs on a shared PC; it then waits for memory
    and a free slot itself."""

    def __init__(self, out, log, workers=2, min_free_gb=4.0, gate=None, bench_dir=None):
        self.out, self.log, self.workers, self.min_free = out, log, workers, min_free_gb
        self.gate, self.bench_dir = gate, bench_dir
        # selection: all lines of a given bench (bench_v2 has no known defects),
        # else the old bench without its defect lines
        self.key = "all/all" if bench_dir else "clean_set/all"
        self.proc, self.job = None, None
        self.best = -1.0
        f = out / "bench_history.json"
        self.history = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        if self.history:
            self.best = max([h[self.key] for h in self.history if self.key in h] or [-1.0])

    def start(self, ck_path, step):
        self.poll()
        if self.proc is not None:
            self.log(f"BENCH step {step} skipped: the previous bench is still running")
            return
        free = free_ram_gb()
        if free < self.min_free and not self.gate:
            self.log(f"BENCH step {step} skipped: {free:.1f} GB RAM free (< {self.min_free})")
            return
        import shutil
        import subprocess
        ck = self.out / f"bench_{step:06d}.safetensors"
        shutil.copyfile(ck_path, ck)
        res = self.out / f"bench_{step:06d}.json"
        env = dict(os.environ, PRIMAVISTA_MODEL=str(ck), PYTHONPATH=str(HERE.parent))
        self.logf = open(self.out / f"bench_{step:06d}.log", "w", encoding="utf-8")
        flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        cmd = [sys.executable, str(HERE / "eval_notes.py"), "--workers", str(self.workers), "--context", "--out", str(res)]
        if self.bench_dir:
            cmd += ["--bench", str(self.bench_dir)]
        if self.gate:
            cmd = [sys.executable, str(self.gate), "--name", f"network:bench_{step:06d}", "--"] + cmd
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.logf, stderr=subprocess.STDOUT, creationflags=flags)
        self.job = (step, ck, res, time.time())
        self.log(f"BENCH step {step} started (pid {self.proc.pid})")

    def poll(self, wait=False):
        if self.proc is None:
            return
        if wait:
            self.proc.wait()
        elif self.proc.poll() is None:
            return
        step, ck, res, t0 = self.job
        self.logf.close()
        self.proc, self.job = None, None
        if not res.exists():
            self.log(f"BENCH step {step} failed (see bench_{step:06d}.log)")
            return
        sc = bench_scores(res)
        sc["step"] = step
        self.history.append(sc)
        (self.out / "bench_history.json").write_text(json.dumps(self.history, indent=1), encoding="utf-8")
        self.log(f"BENCH step {step} ({time.time() - t0:.0f} s): note F1 clean {sc.get('all/clean', 0):.4f} "
                 f"old print {sc.get('all/scan', 0):.4f} video {sc.get('all/video', 0):.4f} "
                 f"(without defect lines {sc.get('clean_set/clean', 0):.4f} / {sc.get('clean_set/scan', 0):.4f}"
                 f" / {sc.get('clean_set/video', 0):.4f}), missed notes {sc.get('all/missed', -1)}")
        if sc.get(self.key, -1) > self.best:
            self.best = sc[self.key]
            os.replace(ck, self.out / "bench_best.safetensors")
            self.log(f"  new bench best {self.best:.4f} -> bench_best.safetensors")
        else:
            ck.unlink(missing_ok=True)

    def close(self, wait=True):
        if self.proc is not None:
            if wait:
                self.poll(wait=True)
            else:
                self.proc.terminate()


def eval_only(args, data, out, log, device):
    """Validate one checkpoint on the run's validation set (v2 ground truth
    with --v2: corrected arpeggio boxes, notehead attributes)."""
    ck = rnet.read_checkpoint(args.eval_ckpt)
    model = rnet.model_from_checkpoint_dict(ck).to(device).to(memory_format=torch.channels_last).eval()
    val_root = Path(args.val_root) if args.val_root else data / "val"
    vs_kw = dict(root=val_root, train=False, limit=args.val_n, degrade=not args.no_degrade, v2=args.v2)
    n_val = len(rd.ReaderDataset(**vs_kw))
    res, _ = validate(model, rd.val_items(vs_kw, n_val, workers=max(1, min(2, args.workers))), device)
    res["checkpoint"] = str(args.eval_ckpt)
    name = Path(args.eval_ckpt).stem
    (out / f"eval_{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"EVAL {args.eval_ckpt} on {n_val} systems of {val_root}: " + summarize(res))
    return res


if __name__ == "__main__":
    main()
