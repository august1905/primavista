"""A licence-clean start for the sequence reader's encoder: supervised dense
pretraining on the detector's rendered training lines.

The pilot's encoder starts from torchvision's ImageNet ConvNeXt-tiny weights,
trained on ImageNet-1k (non-commercial terms); from scratch the same model
reads OLiMPiC dev at SER 71 instead of 14 after the same 8,000 steps. Its
scratch loss follows the pilot's while the decoder learns the token language
(~300 steps) and then lags: the image path learns slowly through the
decoder's cross-attention alone. Here the encoder (the sequence model's own
Encoder: ConvNeXt stages, projection, transformer layers) first learns what
the decoder must read, from free labels of our own renders, with a dense head
on its stride-16 output (pixel-shuffled to stride 4):

  * the detector's pixel classes (staff line, ledger, stem, beam, barlines,
    ties, slurs, brackets, text, noteheads, other symbols, grace) as presence
    per stride-4 cell;
  * symbol centres of 36 class groups (noteheads by kind, rests, accidentals,
    clefs, time signatures, dots, flags, tuplet numbers, ...) as heatmaps;
  * every notehead's staff position, beams, stem direction, dots and grace
    flag at its centre cell.

Data: train_v3's strata (made-up music, and PDMX scores marked public domain
or CC0); music21's corpus lines are left out (mixed licences), and so is every
PDMX score of the sequence data's exclusion lists (benchmark pieces,
system-level matches) and of the detector's own (train_v3/pdmx_exclude.jsonl).
Images are degraded on the GPU with the sequence reader's own recipes
(seq_gpu_aug.GpuAug) with its geometric moves turned off, so targets stay in
place.

    python train/seq_pretrain.py prep  --out $PRIMAVISTA_DATA/seq/licence_clean/pretrain
    python train/seq_pretrain.py train --data $PRIMAVISTA_DATA/seq/licence_clean/pretrain \\
        --run $PRIMAVISTA_DATA/seq/licence_clean/runs/dsup --config pilot_ct --minutes 90
    python train/seq_train.py ... --init-encoder <run>/encoder.safetensors
    python train/seq_pretrain.py compare --a <results>/seq-pilot-dev500 --b <results>/<run>

`train` keeps EMA weights and writes <run>/encoder.safetensors (the encoder's
weights and config) every --save-every steps; the learning rate follows a
cosine over --minutes of training time (or --steps), so a run fits the GPU
time it is given, and a stopped run resumes from <run>/last.pt. `compare`
gives the paired SER difference of two readings of the same OLiMPiC systems
with a 95 % bootstrap interval over pieces.
"""
import argparse
import io
import json
import math
import os
import random
import sys
import tarfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", "1000")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import run_guard  # noqa: E402
import seq_gpu_aug as G  # noqa: E402
import taxonomy  # noqa: E402
from primavista.seq.model import Encoder, SeqReader  # noqa: E402

DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(REPO, "data")
STRATA = ("train_v3/train_clean", "train_v3/engrave", "train_v3/mscore", "train_v3/oldprint", "train_v3/camera")
VAL_STRATA = ("train_v3/val/engrave", "train_v3/val/mscore", "train_v3/val/camera")
CLEAN_LICENCES = ("publicdomain", "cc-zero")
PDMX_KINDS = ("pdmx", "pdmx_pdf")
PDMX_SOURCES = ("pdmx", "pdmx_song", "pdmx_mscore")     # how the sequence data names a PDMX score

# ------------------------------------------------------------------ targets
MASKS = [n for n in taxonomy.MASK_NAMES if n != "cursor_or_noise"]       # 15 pixel classes
GROUP_OF_NAMES = [
    ("notehead_black",), ("notehead_half",), ("notehead_whole", "notehead_breve"), ("notehead_x",),
    ("notehead_small_black", "notehead_small_half", "notehead_small_whole"),
    ("rest_whole", "rest_multi"), ("rest_half",), ("rest_quarter",), ("rest_8th",), ("rest_16th",),
    ("rest_32nd", "rest_64th"),
    ("acc_sharp",), ("acc_flat",), ("acc_natural",), ("acc_double_sharp", "acc_double_flat"),
    ("clef_G", "clef_G8vb", "clef_G8va"), ("clef_F", "clef_F8vb"), ("clef_C", "clef_perc"),
    tuple(f"ts_{d}" for d in range(10)), ("ts_common", "ts_cut"),
    ("dot_augmentation",), ("dot_staccato",),
    ("flag_8th_up", "flag_8th_down"), ("flag_16th_up", "flag_16th_down"),
    ("flag_32nd_up", "flag_32nd_down", "flag_64th_up", "flag_64th_down"),
    ("grace_slash",), ("tuplet_3",),
    ("tuplet_2", "tuplet_4", "tuplet_5", "tuplet_6", "tuplet_7", "tuplet_9", "tuplet_other"),
    ("ottava_8va", "ottava_8vb", "ottava_15ma", "ottava_15mb"),
    ("fermata",), ("arpeggio",), ("trill", "ornament_other", "tremolo"),
    ("accent", "tenuto", "marcato", "artic_other"), ("repeat_dots", "segno", "coda"),
    ("ending_number", "measure_number", "dynamic", "pedal_mark", "fingering", "chord_symbol", "lyric",
     "tempo_text", "text_other"),
    ("brace", "bracket", "breath_caesura", "hairpin", "parenthesis"),
]
N_GROUPS = len(GROUP_OF_NAMES)
GROUP = np.full(taxonomy.N_CLASSES, -1, np.int64)        # class id -> group
for _g, _names in enumerate(GROUP_OF_NAMES):
    for _n in _names:
        GROUP[taxonomy.CLASSES[_n]] = _g
ATTRS = (("beams", 5), ("stem", 3), ("pos", 33), ("dots", 3), ("grace", 2))   # reader_data's v2 attributes
N_ATTR = sum(n for _, n in ATTRS)
N_OUT = len(MASKS) + N_GROUPS + N_ATTR
SIGMA = 0.8          # heatmap Gaussian, in stride-4 cells
RADIUS = 3
MASK_STEP = 4        # stored pixel classes: the OR over 4 x 4 canonical pixels
ROW_COLS = 14        # reader_data.OBJ_COLS (group in column 0) + the batch index


def or_pool(m16, k=MASK_STEP):
    """uint16 (H, W) bit mask -> uint16 (ceil(H/k), ceil(W/k)): the OR of each k x k block."""
    h, w = m16.shape
    H, W = -(-h // k) * k, -(-w // k) * k
    m = np.zeros((H, W), np.uint16)
    m[:h, :w] = m16
    return np.bitwise_or.reduce(np.bitwise_or.reduce(m.reshape(H // k, k, W // k, k), axis=3), axis=1)


def object_rows(js):
    """The detector's v2 object rows (reader_data.parse_objects_v2: class, centre,
    size, peak, beams, stem, pos, dots, grace, octave, original class) with the
    group of each row in column 0; rows of classes without a group are dropped."""
    import reader_data as R
    rows = R.parse_objects_v2(js, compose=True, glyph_box=True)
    if not len(rows):
        return np.zeros((0, R.OBJ_COLS), np.float32)
    g = GROUP[rows[:, 12].astype(np.int64)]
    rows = rows[g >= 0].copy()
    rows[:, 0] = g[g >= 0]
    return rows.astype(np.float32)


# ------------------------------------------------------------------ data selection
def exclusion_ids(seq_lists=None, detector_list=None):
    """PDMX ids no pretraining line may come from: the sequence data's
    exclusions (seq/exclude.jsonl, seq/contam/exclude_systems.jsonl) and the
    detector data's (train_v3/pdmx_exclude.jsonl)."""
    if seq_lists is None:
        seq = os.path.join(DATA, "seq")
        seq_lists = (os.path.join(seq, "exclude.jsonl"), os.path.join(seq, "contam", "exclude_systems.jsonl"))
    if detector_list is None:
        detector_list = os.path.join(DATA, "train_v3", "pdmx_exclude.jsonl")
    out = set()
    for p in seq_lists:
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                out |= {str(r["id"]) for r in map(json.loads, filter(str.strip, f))
                        if r.get("source") in PDMX_SOURCES}
    if detector_list and os.path.exists(detector_list):
        with open(detector_list, encoding="utf-8") as f:
            out |= {str(r["id"]) for r in map(json.loads, filter(str.strip, f))}
    return out


def keep_source(src, bad_ids):
    """(keep, why) for a line's json "source": made-up music (scoregen) and PDMX
    scores marked public domain or CC0 that no exclusion list names. music21's
    corpus (mixed licences, some non-commercial) and anything else is left out."""
    src = src or {}
    kind = src.get("kind")
    if kind == "gen":
        return True, "generated"
    if kind in PDMX_KINDS:
        if src.get("licence") not in CLEAN_LICENCES:
            return False, f"licence {src.get('licence')}"
        if str(src.get("id")) in bad_ids:
            return False, "excluded score"
        return True, src.get("licence")
    return False, f"source {kind}"


# ------------------------------------------------------------------ prep: label shards
def prep_line(stem, bad_ids):
    """One training line (stem.json / .png / .mask.png) -> (record, {ext: bytes})
    or (None, why it is left out)."""
    import reader_data as R
    with open(stem + ".json", encoding="utf-8") as f:
        js = json.load(f)
    ok, why = keep_source(js.get("source"), bad_ids)
    if not ok:
        return None, why
    m16 = R.read_png(stem + ".mask.png", cv2.IMREAD_UNCHANGED)
    h, w = (js.get("size") or (None, None))[:2]
    if m16 is None or m16.dtype != np.uint16 or (h and tuple(m16.shape) != (h, w)):
        return None, "mask"
    rows = object_rows(js)
    _, png = cv2.imencode(".png", or_pool(m16))
    buf = io.BytesIO()
    np.save(buf, rows)
    src = js.get("source") or {}
    rec = {"img": os.path.relpath(stem + ".png", DATA).replace("\\", "/"),
           "size": [int(m16.shape[0]), int(m16.shape[1])],
           "pre_degraded": list(js.get("loader_mix") or []) == [0.0, 0.0, 1.0],
           "kind": src.get("kind"), "licence": src.get("licence") or ("generated" if src.get("kind") == "gen" else None),
           "id": src.get("id"), "interline": R.interline_of(js), "objects": int(len(rows))}
    return rec, {"m4.png": png.tobytes(), "obj.npy": buf.getvalue(), "json": json.dumps(rec).encode()}


def prep(out, strata, split, per_shard=2000, limit=0, seed=0, log=print):
    """Label shards of the pretraining lines -> out/<split>/NNNNN.tar, samples.jsonl, summary.json."""
    import reader_data as R
    bad = exclusion_ids()
    stems = []
    for s in strata:
        stems += [str(p) for p in R.list_samples(os.path.join(DATA, s))]
    random.Random(seed).shuffle(stems)
    if limit:
        stems = stems[:limit]
    d = os.path.join(out, split)
    os.makedirs(d, exist_ok=True)
    why, kept, k, t, t0 = {}, 0, 0, None, time.time()

    def close():
        t.close()
        os.replace(os.path.join(d, f"{k - 1:05d}.tar.part"), os.path.join(d, f"{k - 1:05d}.tar"))
    with open(os.path.join(d, "samples.jsonl"), "w", encoding="utf-8") as fs:
        for i, stem in enumerate(stems):
            try:
                rec, mem = prep_line(stem, bad)
            except (OSError, ValueError, KeyError) as e:
                rec, mem = None, f"error {type(e).__name__}"
            if rec is None:
                why[mem] = why.get(mem, 0) + 1
                continue
            if t is None or kept % per_shard == 0:
                if t is not None:
                    close()
                t = tarfile.open(os.path.join(d, f"{k:05d}.tar.part"), "w")
                k += 1
            key = f"{kept:07d}"
            for ext, b in mem.items():
                ti = tarfile.TarInfo(f"{key}.{ext}")
                ti.size = len(b)
                t.addfile(ti, io.BytesIO(b))
            stratum = os.path.relpath(os.path.dirname(stem), DATA).replace("\\", "/")
            fs.write(json.dumps({"key": key, "shard": k - 1, "stratum": stratum, **rec}) + "\n")
            kept += 1
            if (i + 1) % 2000 == 0:
                log(f"{split}: {i + 1}/{len(stems)} lines, {kept} kept ({time.time() - t0:.0f} s)")
    if t is not None:
        close()
    summary = {"lines": len(stems), "kept": kept, "shards": k, "left_out": why, "strata": list(strata),
               "excluded_pdmx_ids": len(bad), "made": time.strftime("%Y-%m-%d %H:%M")}
    with open(os.path.join(d, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    log(f"{split}: {json.dumps(summary)}")
    return summary


def iter_label_shard(path):
    """(key, record, m4 uint16, rows float32) of every line in a label shard."""
    with tarfile.open(path) as t:
        cur = {}
        for m in t:
            key, ext = m.name.split(".", 1)
            cur.setdefault(key, {})[ext] = t.extractfile(m).read()
            if len(cur[key]) == 3:
                d = cur.pop(key)
                m4 = cv2.imdecode(np.frombuffer(d["m4.png"], np.uint8), cv2.IMREAD_UNCHANGED)
                yield key, json.loads(d["json"]), m4, np.load(io.BytesIO(d["obj.npy"]))


# ------------------------------------------------------------------ loading (CPU)
def load_image(rec, root=None):
    p = os.path.join(root or DATA, rec["img"])
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise OSError(f"cannot read {p}")
    return img


class LineStream(torch.utils.data.IterableDataset):
    """Endless shuffled stream of (uint8 image, uint16 m4, rows, pre_degraded) from label shards."""

    def __init__(self, shards, seed=0, buffer=500, root=None, loop=True):
        self.shards, self.seed, self.buffer, self.root, self.loop = list(shards), seed, buffer, root, loop

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        rs = random.Random(self.seed * 7919 + wid)
        mine = self.shards[wid::nw] or self.shards
        buf = []

        def item(x):
            rec, m4, rows = x
            try:
                return load_image(rec, self.root), m4, rows, bool(rec.get("pre_degraded"))
            except OSError:
                return None
        while True:
            order = mine[:]
            rs.shuffle(order)
            for sh in order:
                for _, rec, m4, rows in iter_label_shard(sh):
                    buf.append((rec, m4, rows))
                    if len(buf) >= self.buffer:
                        i = rs.randrange(len(buf))
                        buf[i], buf[-1] = buf[-1], buf[i]
                        x = item(buf.pop())
                        if x is not None:
                            yield x
            if not self.loop:
                for x in buf:
                    x = item(x)
                    if x is not None:
                        yield x
                return


def collate(batch):
    """-> (uint8 (B, H, W) images padded with paper, sizes (B, 2), int32 (B, H/4, W/4)
    masks, float32 (n, ROW_COLS) rows with the batch index last, pre_degraded (B,))."""
    imgs, m4s, rows, pre = zip(*batch)
    H, W = max(i.shape[0] for i in imgs), max(i.shape[1] for i in imgs)
    out = np.full((len(imgs), H, W), 255, np.uint8)
    mm = np.zeros((len(imgs), -(-H // MASK_STEP), -(-W // MASK_STEP)), np.int32)
    for k, (im, m) in enumerate(zip(imgs, m4s)):
        out[k, :im.shape[0], :im.shape[1]] = im
        mm[k, :m.shape[0], :m.shape[1]] = m
    rr = [np.concatenate([r, np.full((len(r), 1), k, np.float32)], 1) for k, r in enumerate(rows)]
    rr = np.concatenate(rr, 0) if rr else np.zeros((0, ROW_COLS), np.float32)
    return (torch.from_numpy(out), torch.tensor([im.shape for im in imgs]), torch.from_numpy(mm),
            torch.from_numpy(rr), torch.tensor(pre))


# ------------------------------------------------------------------ GPU: degradations, targets, model
class FixedAug(G.GpuAug):
    """seq_gpu_aug.GpuAug without its geometric moves (curl and perspective
    resample through _sample): the photometric looks of the sequence reader's
    training images with every pixel in place."""

    def _sample(self, x, sx, sy):
        return x

    @torch.no_grad()
    def place(self, u8, sizes, pre):
        """-> img (B, 1, height, W), mask (B, height/16, W/16) (True = padding),
        [(scale, y0, nh, nw)]: each image degraded (pre-degraded lines are only
        resized), resized to the model's scale (x U(0.92, 1.08), shrunk to fit)
        and placed at y0, a multiple of 16, so stride-4 targets line up."""
        cfg = self.cfg
        ks = list(self.kind_p)
        p = np.array([self.kind_p[k] for k in ks], np.float64)
        u8 = u8.to(self.device, non_blocking=True)
        outs, geo = [], []
        for i, (h, w) in enumerate(sizes.tolist()):
            kind = "clean" if bool(pre[i]) else ks[int(self.rng.choice(len(ks), p=p / p.sum()))]
            x = self.degrade(u8[i, :h, :w].float(), kind)
            s = cfg.scale * self.rng.uniform(0.92, 1.08)
            s = min(s, cfg.height / h, (self.max_w or 4096) / w)
            nh, nw = max(16, int(round(h * s))), max(16, int(round(w * s)))
            outs.append(F.interpolate(x.clamp(0, 255)[None, None], size=(nh, nw), mode="area")[0, 0] / 255.0)
            geo.append((s, ((cfg.height - nh) // 2) // 16 * 16, nh, nw))
        W = G.bucket(max(o.shape[1] for o in outs), G.WIDTH_STEP)
        img = torch.ones((len(outs), 1, cfg.height, W), device=self.device)
        mask = torch.ones((len(outs), cfg.height // 16, W // 16), dtype=torch.bool, device=self.device)
        for i, (o, (s, y0, nh, nw)) in enumerate(zip(outs, geo)):
            img[i, 0, y0:y0 + nh, :nw] = o
            mask[i, y0 // 16:int(math.ceil((y0 + nh) / 16)), :int(math.ceil(nw / 16))] = False
        return img, mask, geo


def build_targets(m4, sizes, rows, geo, H, W, device):
    """Targets on the stride-4 grid of a placed batch -> masks float
    (B, 15, H/4, W/4), valid bool (B, H/4, W/4) (inside an image), heat float
    (B, N_GROUPS, H/4, W/4) (a Gaussian peak of 1 at each symbol's centre cell),
    attr long (n, 9): batch, y cell, x cell, beams, stem, pos, dots, grace
    (-1 = none), group, for every notehead inside its image."""
    B, hc, wc = len(geo), H // 4, W // 4
    masks = torch.zeros((B, len(MASKS), hc, wc), device=device)
    valid = torch.zeros((B, hc, wc), dtype=torch.bool, device=device)
    bits = torch.tensor([1 << taxonomy.MASK_BITS[n] for n in MASKS], device=device, dtype=torch.int32)
    m4 = m4.to(device)
    for i, ((h, w), (s, y0, nh, nw)) in enumerate(zip(sizes.tolist(), geo)):
        mh, mw = -(-h // MASK_STEP), -(-w // MASK_STEP)
        planes = ((m4[i, :mh, :mw, None] & bits) != 0).permute(2, 0, 1).float()
        th, tw = min(hc - y0 // 4, -(-nh // 4)), min(wc, -(-nw // 4))
        r = F.interpolate(planes[None], size=(th, tw), mode="area")[0] > 0.15
        masks[i, :, y0 // 4:y0 // 4 + th, :tw] = r.float()
        valid[i, y0 // 4:y0 // 4 + th, :tw] = True
    heat = torch.zeros((B, N_GROUPS, hc, wc), device=device)
    attr = torch.zeros((0, 9), dtype=torch.long, device=device)
    if len(rows):
        r = rows.to(device)
        b = r[:, ROW_COLS - 1].long()
        sc = torch.tensor([g[0] for g in geo], device=device, dtype=torch.float32)[b]
        y0 = torch.tensor([g[1] for g in geo], device=device, dtype=torch.float32)[b]
        cx = torch.floor(r[:, 1] * sc / 4).long()
        cy = torch.floor((r[:, 2] * sc + y0) / 4).long()
        inside = (cx >= 0) & (cx < wc) & (cy >= 0) & (cy < hc)
        inside &= valid[b.clamp(0, B - 1), cy.clamp(0, hc - 1), cx.clamp(0, wc - 1)]
        peak = inside & (r[:, 5] > 0)
        g = r[:, 0].long()
        d = torch.arange(-RADIUS, RADIUS + 1, device=device)
        dy, dx = torch.meshgrid(d, d, indexing="ij")
        dy, dx = dy.flatten(), dx.flatten()
        val = torch.exp(-(dx * dx + dy * dy).float() / (2 * SIGMA * SIGMA))
        pb, pg, py, px = b[peak], g[peak], cy[peak], cx[peak]
        yy, xx = py[:, None] + dy[None], px[:, None] + dx[None]
        ok = (yy >= 0) & (yy < hc) & (xx >= 0) & (xx < wc)
        idx = ((pb[:, None] * N_GROUPS + pg[:, None]) * hc + yy) * wc + xx
        heat.view(-1).scatter_reduce_(0, idx[ok], val[None].expand_as(idx)[ok], reduce="amax")
        note = inside & (r[:, 6:11] >= 0).any(1)
        attr = torch.stack([b[note], cy[note], cx[note]] + [r[note, 6 + k].long() for k in range(5)] + [g[note]], 1)
    return masks, valid, heat, attr


def slice_targets(targets, i0, i1):
    """build_targets' output for images i0..i1-1 of the batch (renumbered from 0)."""
    masks, valid, heat, attr = targets
    a = attr[(attr[:, 0] >= i0) & (attr[:, 0] < i1)].clone()
    a[:, 0] -= i0
    return masks[i0:i1], valid[i0:i1], heat[i0:i1], a


def focal(logits, target, valid):
    """CenterNet's focal loss over the valid cells, per positive."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    v = valid[:, None].expand_as(p)
    pos = (target >= 0.999) & v
    neg = (~pos) & v
    lp = -(torch.log(p) * (1 - p) ** 2)[pos].sum()
    ln = -(torch.log(1 - p) * p ** 2 * (1 - target) ** 4)[neg].sum()
    return (lp + ln) / pos.sum().clamp(min=1)


def losses(out, masks, valid, heat, attr):
    """out (B, N_OUT, H/4, W/4) logits -> {"mask", "heat", "attr", "total"}."""
    nm = len(MASKS)
    lm = out[:, :nm].float()
    v = valid[:, None].expand_as(lm)
    l_mask = F.binary_cross_entropy_with_logits(lm[v], masks[v]) if bool(v.any()) else lm.sum() * 0
    l_heat = focal(out[:, nm:nm + N_GROUPS], heat, valid)
    l_attr = out.sum() * 0
    if len(attr):
        a = out[attr[:, 0], nm + N_GROUPS:, attr[:, 1], attr[:, 2]].float()
        k0 = 0
        for j, (_, n) in enumerate(ATTRS):
            t = attr[:, 3 + j]
            m = t >= 0
            if bool(m.any()):
                l_attr = l_attr + F.cross_entropy(a[m][:, k0:k0 + n], t[m].clamp(max=n - 1))
            k0 += n
    return {"mask": l_mask, "heat": l_heat, "attr": l_attr, "total": l_mask + l_heat + 0.5 * l_attr}


class DensePretrain(nn.Module):
    """The sequence model's Encoder (primavista.seq.model) with a dense head: its
    stride-16 output through two 1x1 convolutions, pixel-shuffled to stride 4
    (N_OUT channels). The head is thrown away; the encoder starts SeqReader."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.enc = Encoder(cfg)
        d = cfg.d_model
        self.head = nn.Sequential(nn.Conv2d(d, d, 1), nn.GELU(), nn.Conv2d(d, 16 * N_OUT, 1))
        self.apply(SeqReader._init)
        with torch.no_grad():               # priors: few cells hold a centre or a pixel class
            b = self.head[2].bias.view(N_OUT, 16)
            b[:len(MASKS)] = -2.0
            b[len(MASKS):len(MASKS) + N_GROUPS] = -4.0

    def forward(self, img, mask=None):
        mem, _ = self.enc(img, mask)
        B, _, H, W = img.shape
        x = mem.transpose(1, 2).reshape(B, -1, H // 16, W // 16)
        return F.pixel_shuffle(self.head(x), 4)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def save_encoder(model, path, extra=None):
    """The encoder's weights (named "enc.*", as in a SeqReader) and its config."""
    from safetensors.torch import save_file
    meta = {"config": json.dumps(model.cfg.to_dict()), "kind": "seq_pretrain encoder"}
    if extra:
        meta.update({k: json.dumps(v) for k, v in extra.items()})
    sd = {f"enc.{k}": v.detach().contiguous().cpu() for k, v in model.enc.state_dict().items()}
    save_file(sd, path + ".tmp", metadata=meta)
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ training
@torch.no_grad()
def evaluate(model, vals, device, cfg, seed=777, beat=None):
    """Fixed validation batches (fixed degradations): losses, pixel-class F1,
    black-notehead centre precision and recall (local peaks >= 0.4 within one
    cell of a true centre), staff-position accuracy at noteheads. beat: run_guard's
    heartbeat, renewed after every batch."""
    was = model.training
    model.eval()
    aug = FixedAug(cfg, device, seed=seed)
    tot = {"mask": 0.0, "heat": 0.0, "attr": 0.0, "total": 0.0}
    tp = fp = fn = hp = hm = hr = hn = pos_ok = pos_n = 0
    nm = len(MASKS)
    for u8, sizes, m4, rows, pre in vals:
        img, mask, geo = aug.place(u8, sizes, pre)
        masks, valid, heat, attr = build_targets(m4, sizes, rows, geo, img.shape[2], img.shape[3], device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(img, mask)
        for k, v in losses(out, masks, valid, heat, attr).items():
            tot[k] += float(v)
        if beat is not None:
            beat[0] = time.time()
        pm = (out[:, :nm].float() > 0) & valid[:, None]
        tp += int((pm & (masks > 0)).sum())
        fp += int((pm & (masks == 0)).sum())
        fn += int((~pm & (masks > 0) & valid[:, None]).sum())
        h = torch.sigmoid(out[:, nm].float())
        peaks = (h >= 0.4) & (h == F.max_pool2d(h[:, None], 3, 1, 1)[:, 0]) & valid
        gt = (heat[:, 0] >= 0.999) & valid
        hp += int((peaks & (F.max_pool2d(gt[:, None].float(), 3, 1, 1)[:, 0] > 0)).sum())
        hm += int(peaks.sum())
        hr += int((gt & (F.max_pool2d(peaks[:, None].float(), 3, 1, 1)[:, 0] > 0)).sum())
        hn += int(gt.sum())
        if len(attr):
            k0 = nm + N_GROUPS + 5 + 3
            pred = out[attr[:, 0], k0:k0 + 33, attr[:, 1], attr[:, 2]].float().argmax(1)
            t = attr[:, 5]
            pos_ok += int(((pred == t) & (t >= 0)).sum())
            pos_n += int((t >= 0).sum())
    model.train(was)
    n = max(1, len(vals))
    return {**{f"val_{k}": round(v / n, 4) for k, v in tot.items()},
            "mask_f1": round(2 * tp / max(1, 2 * tp + fp + fn), 4), "head_precision": round(hp / max(1, hm), 4),
            "head_recall": round(hr / max(1, hn), 4), "pos_acc": round(pos_ok / max(1, pos_n), 4)}


def lr_at(step, progress, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    return a.lr * (a.min_lr + (1 - a.min_lr) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def train(a):
    import seq_train as S
    from primavista.seq.model import CONFIGS, Config
    os.makedirs(a.run, exist_ok=True)
    watchdog = S.ram_watchdog(max(a.max_gb * 1.15, a.max_gb + 1.0)) if a.max_gb >= 2 else threading.Event()
    if a.keep_awake:
        S.keep_awake()
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(max(0.5, (total - 1.5) / total),
                                                   device.index if device.index is not None else 0)
    torch.manual_seed(a.seed)
    cfg = CONFIGS[a.config]
    if a.height:
        cfg = Config.from_dict({**cfg.to_dict(), "height": a.height})

    def tars(split):
        d = os.path.join(a.data, split)
        return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".tar")) if os.path.isdir(d) else []
    shards, val_shards = tars("train"), tars("val")
    if not shards:
        raise SystemExit("no label shards")
    model = DensePretrain(cfg).to(device)
    ema = DensePretrain(cfg).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
        ema = ema.to(memory_format=torch.channels_last)
    ema.load_state_dict(model.state_dict())
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.98), eps=1e-8)
    step, spent = 0, 0.0
    ck = os.path.join(a.run, "last.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        step, spent = st["step"], st.get("spent_s", 0.0)
        print(f"resumed at step {step} ({spent / 60:.1f} min trained)", flush=True)
    with open(os.path.join(a.run, "args.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(a), "config_dict": cfg.to_dict(), "params": model.n_params(),
                   "encoder_params": sum(p.numel() for p in model.enc.parameters()), "train_shards": len(shards),
                   "n_out": N_OUT, "groups": [list(g) for g in GROUP_OF_NAMES], "masks": MASKS}, f, indent=1)
    dl = torch.utils.data.DataLoader(LineStream(shards, seed=a.seed + step, buffer=a.buffer), batch_size=a.micro,
                                     num_workers=a.workers, collate_fn=collate, persistent_workers=a.workers > 0,
                                     prefetch_factor=2 if a.workers else None)
    vals = []
    for b in torch.utils.data.DataLoader(LineStream(val_shards or shards[:1], seed=123, buffer=50, loop=False),
                                         batch_size=a.micro, num_workers=0, collate_fn=collate):
        vals.append(b)
        if len(vals) * a.micro >= a.val_n:
            break
    aug = FixedAug(cfg, device, seed=a.seed * 1009 + step, max_w=S.probe_width(cfg))
    log = open(os.path.join(a.run, "log.jsonl"), "a", encoding="utf-8")
    print(f"{model.n_params() / 1e6:.1f}M params ({sum(p.numel() for p in model.enc.parameters()) / 1e6:.1f}M "
          f"encoder), {len(shards)} shards, {len(vals)} val batches, device {device}", flush=True)
    budget = 60.0 * a.minutes

    def progress():
        return max(step / a.steps if a.steps else 0.0, spent / budget if budget else 0.0)
    it = iter(dl)
    accum = max(1, a.batch // a.micro)
    micro = a.micro
    pieces_file = os.path.join(a.run, "pieces.txt")
    pieces = max(a.pieces, S._read_int(pieces_file, 1))      # raised by an earlier launch that ran out
    model.train()
    t0, acc, nacc, t_last, over_mem, skipped = time.time(), {}, 0, time.time(), False, 0
    beat = [time.time()]
    stall = run_guard.stall_watchdog(beat, 60 * a.stall_minutes) if a.stall_minutes else threading.Event()
    while progress() < 1.0:
        lr = lr_at(step, progress(), a)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        part = {}
        try:
            for _ in range(accum):
                u8, sizes, m4, rows, pre = next(it)
                img, mask, geo = aug.place(u8, sizes, pre)
                tg = build_targets(m4, sizes, rows, geo, img.shape[2], img.shape[3], device)
                B = img.shape[0]
                per = math.ceil(B / pieces)
                for i0 in range(0, B, per):
                    i1 = min(B, i0 + per)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        out = model(img[i0:i1], mask[i0:i1])
                    ls = losses(out, *slice_targets(tg, i0, i1))
                    w = (i1 - i0) / B / accum
                    (ls["total"] * w).backward()
                    for k, v in ls.items():
                        part[k] = part.get(k, 0.0) + float(v.detach()) * w
                    del out, ls
        except torch.cuda.OutOfMemoryError:
            # the widest lines of a batch ran out of GPU memory: drop this batch, take
            # the next ones in more pieces (kept for a resumed run in pieces.txt)
            opt.zero_grad(set_to_none=True)
            out = ls = img = mask = tg = None
            torch.cuda.empty_cache()
            pieces = min(micro, pieces * 2)
            skipped += 1
            with open(pieces_file, "w", encoding="utf-8") as f:
                f.write(f"{pieces}\n")
            print(f"out of GPU memory at step {step}: {pieces} pieces per micro-batch from now on", flush=True)
            if skipped > 20:
                raise
            t_last = time.time()
            continue
        for k, v in part.items():
            acc[k] = acc.get(k, 0.0) + v
        nacc += 1
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        now = time.time()
        beat[0] = now
        spent += now - t_last
        t_last = now
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
        if step % 10 == 0 and a.max_gb:
            gb = S.job_gb()
            over_mem = gb is not None and gb > a.max_gb
        if step % 50 == 0:
            dt = time.time() - t0
            rec = {"step": step, **{k: round(v / nacc, 4) for k, v in acc.items()}, "lr": lr, "gnorm": float(gn),
                   "lines_s": round(50 * micro * accum / dt, 1), "progress": round(progress(), 4),
                   "minutes": round(spent / 60, 2)}
            if device.type == "cuda":
                rec["gpu_gb"] = round(torch.cuda.max_memory_reserved(device) / 2 ** 30, 2)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t0, acc, nacc = time.time(), {}, 0
        done = progress() >= 1.0
        if step % a.eval_every == 0 or done:
            te = time.time()
            r = evaluate(ema, vals, device, cfg, beat=beat)
            r.update({"step": step, "eval_s": round(time.time() - te, 1)})
            print("EVAL", json.dumps(r), flush=True)
            log.write(json.dumps({"eval": r}) + "\n")
            log.flush()
            t_last = time.time()        # evaluation time is not training time
            t0 = time.time()
        stop = over_mem or bool(a.max_minutes and spent > 60 * a.max_minutes)
        if step % a.save_every == 0 or done or stop:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "step": step, "spent_s": spent}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            save_encoder(ema, os.path.join(a.run, "encoder.safetensors"),
                         {"step": step, "minutes": round(spent / 60, 1),
                          "data": os.path.basename(os.path.normpath(a.data))})
        if stop:
            print(f"stopping at step {step} ({'memory' if over_mem else 'max-minutes'}); rerun to continue",
                  flush=True)
            break
    watchdog.set()
    stall.set()
    if over_mem:
        sys.exit(3)


# ------------------------------------------------------------------ paired comparison
def paired(a_items, b_items, n=2000, seed=0):
    """Paired SER difference (b - a) over the systems both readings scored, with a
    95 % bootstrap interval over pieces (OLiMPiC item ids are <piece>_<system>).
    items: [{"id", "errors", "gold_tokens"}]."""
    A = {r["id"]: r for r in a_items}
    B = {r["id"]: r for r in b_items}
    ids = sorted(set(A) & set(B))
    groups = {}
    for i in ids:
        groups.setdefault(i.split("_")[0], []).append(i)
    units = list(groups.values())

    def ser(us, D):
        e = sum(D[i]["errors"] for u in us for i in u)
        g = sum(D[i]["gold_tokens"] for u in us for i in u)
        return 100.0 * e / max(1, g)
    rng = random.Random(seed)
    diffs = sorted(ser(s, B) - ser(s, A) for s in ([units[rng.randrange(len(units))] for _ in units]
                                                     for _ in range(n)))
    return {"systems": len(ids), "pieces": len(units), "a": round(ser(units, A), 3), "b": round(ser(units, B), 3),
            "diff": round(ser(units, B) - ser(units, A), 3),
            "ci95": [round(diffs[int(0.025 * n)], 3), round(diffs[int(0.975 * n) - 1], 3)],
            "b_better": sum(1 for i in ids if B[i]["errors"] < A[i]["errors"]),
            "b_worse": sum(1 for i in ids if B[i]["errors"] > A[i]["errors"])}


def _scores(run_dir, set_name="olimpic_dev"):
    with open(os.path.join(run_dir, set_name, "scores_lmx.json"), encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "train", "compare"])
    ap.add_argument("--out", help="prep: output folder (train/ and val/ label shards)")
    ap.add_argument("--limit", type=int, default=0, help="prep: at most this many lines per split (tests)")
    ap.add_argument("--per-shard", type=int, default=2000)
    ap.add_argument("--data", help="train: the prep output folder")
    ap.add_argument("--run")
    ap.add_argument("--config", default="pilot_ct")
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=0, help="train: the cosine runs over this much training time")
    ap.add_argument("--steps", type=int, default=0, help="train: ... or over this many steps (whichever ends first)")
    ap.add_argument("--max-minutes", type=float, default=0, help="train: save and stop after this long (resumable)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro", type=int, default=8, help="lines per data batch (the batch is --batch / --micro of them)")
    ap.add_argument("--pieces", type=int, default=1, help="split each micro-batch into this many forward/backward "
                    "passes (memory); doubled when the GPU runs out of memory")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--buffer", type=int, default=500)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--val-n", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--max-gb", type=float, default=7.0)
    ap.add_argument("--stall-minutes", type=float, default=15,
                    help="train: stop (exit 6) when no step finishes for this long (a hung GPU; 0 = off)")
    ap.add_argument("--keep-awake", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--a", help="compare: results folder of the reference reading")
    ap.add_argument("--b", help="compare: results folder of the new reading")
    ap.add_argument("--set", default="olimpic_dev")
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a.out, STRATA, "train", a.per_shard, a.limit)
        prep(a.out, VAL_STRATA, "val", a.per_shard, min(a.limit, 600) if a.limit else 1500)
    elif a.cmd == "train":
        if not (a.minutes or a.steps):
            raise SystemExit("give --minutes or --steps")
        train(a)
    else:
        print(json.dumps(paired(_scores(a.a, a.set), _scores(a.b, a.set)), indent=1))


if __name__ == "__main__":
    main()
