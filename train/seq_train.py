"""Train the sequence reader (primavista/seq/model.py) on seq_data.py shards.

    python train/seq_train.py --run $PRIMAVISTA_DATA/seq/runs/pilot --config pilot \
        --train $PRIMAVISTA_DATA/seq/shards/train --val $PRIMAVISTA_DATA/seq/shards/val \
        --steps 60000 --batch 24 --accum 1 --lr 5e-4 --workers 4

Resumable: rerunning the same command continues from <run>/last.pt (model,
EMA, optimizer, step, data position). Several GPUs: start it with
`torchrun --nproc_per_node N train/seq_train.py ...` (data-parallel; --batch is
per GPU, each GPU reads its own share of the shards). bf16 autocast on CUDA; gradient
accumulation; EMA of the weights (the EMA model is what gets evaluated and
exported); cosine schedule with warm-up; label smoothing.

Every --eval-every steps: greedy decoding of --val-n validation systems
(degraded with a fixed seed, so numbers compare across steps) -> SER and exact
rate in <run>/log.jsonl; the best EMA weights go to <run>/best.safetensors.

Scores in seq/exclude.jsonl (train/seq_exclude.py: benchmark pieces and their
near copies) and in the --exclude-extra files (train/seq_contam.py's
system-level matches) are skipped in every shard, also in shards rendered
before the list existed. --pretrained starts the encoder from torchvision's ImageNet
ConvNeXt-tiny weights (configs *_ct). A step that runs out of GPU memory is
redone in more, smaller pieces (same effective batch).
"""
import argparse
import contextlib
import glob
import json
import math
import os
import queue
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]
# OpenBLAS commits a buffer per thread at import (0.6 GB on 14 cores, in the main
# process and again in every data-loader worker); nothing here needs threaded BLAS
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# cuDNN execution plans are cached per tensor shape in host RAM (about 1 MB each,
# 10,000 by default); batches come in a few dozen shapes (seq_gpu_aug.WIDTH_STEP)
os.environ.setdefault("TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", "1000")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from primavista.seq import tokens as T  # noqa: E402
from primavista.seq.model import CONFIGS, Config, SeqReader, save  # noqa: E402
import seq_gpu_aug as G  # noqa: E402
import run_guard  # noqa: E402


# ------------------------------------------------------------------ pretrained encoder
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def init_convnext(model, path):
    """Copy torchvision's ImageNet ConvNeXt weights (e.g. convnext_tiny-983f1562.pth,
    BSD-3 code, weights trained on ImageNet-1k) into the encoder's stem, stages
    and downsampling layers. The grey input (paper = 1) is the same image in
    the three colour channels, normalised as ImageNet's: the stem folds that
    into its weights and bias. Stage i takes the first depths[i] blocks of
    ConvNeXt's stage i (dims must be 96-192-384 for convnext_tiny). -> number
    of tensors copied."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    enc = model.enc
    n = 0

    def put(t, v):
        nonlocal n
        if tuple(t.shape) != tuple(v.shape):
            raise ValueError(f"pretrained shape {tuple(v.shape)} does not fit {tuple(t.shape)}")
        with torch.no_grad():
            t.copy_(v.to(t.dtype))
        n += 1
    w = sd["features.0.0.weight"]
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    put(enc.stem[0].weight, (w / std).sum(1, keepdim=True))
    put(enc.stem[0].bias, sd["features.0.0.bias"] - (w * mean / std).sum((1, 2, 3)))
    put(enc.stem[1].w, sd["features.0.1.weight"])
    put(enc.stem[1].b, sd["features.0.1.bias"])
    for i, stage in enumerate(enc.stages):
        f = 1 + 2 * i
        if i > 0:
            k = f"features.{f - 1}."
            down = enc.downs[i - 1]
            put(down[0].w, sd[k + "0.weight"])
            put(down[0].b, sd[k + "0.bias"])
            put(down[1].weight, sd[k + "1.weight"])
            put(down[1].bias, sd[k + "1.bias"])
        for j, blk in enumerate(stage):
            k = f"features.{f}.{j}."
            if k + "block.0.weight" not in sd:
                raise ValueError(f"the pretrained stage {i} has fewer than {len(stage)} blocks")
            put(blk.dw.weight, sd[k + "block.0.weight"])
            put(blk.dw.bias, sd[k + "block.0.bias"])
            put(blk.ln.weight, sd[k + "block.2.weight"])
            put(blk.ln.bias, sd[k + "block.2.bias"])
            put(blk.pw1.weight, sd[k + "block.3.weight"])
            put(blk.pw1.bias, sd[k + "block.3.bias"])
            put(blk.pw2.weight, sd[k + "block.5.weight"])
            put(blk.pw2.bias, sd[k + "block.5.bias"])
            put(blk.gamma, sd[k + "layer_scale"].flatten())
    return n


def init_encoder(model, path):
    """Start the encoder from a licence-clean pretrained one (train/seq_pretrain.py:
    the same Encoder trained on our own renders; weights named "enc.*"). With the
    same encoder config (dims, depths, d_model, encoder layers, heads) every
    encoder tensor is copied; otherwise the ConvNeXt trunk (stem, downsampling,
    the first depths[i] blocks of each stage; dims must match) and the rest stays
    random. -> number of tensors copied."""
    import json as _json
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(path, "pt") as f:
        meta = f.metadata() or {}
    src = Config.from_dict(_json.loads(meta["config"])) if "config" in meta else None
    sd = {k[4:]: v for k, v in load_file(path).items() if k.startswith("enc.")}
    if not sd:
        raise ValueError(f"{path} holds no encoder weights (enc.*)")
    cfg = model.cfg
    same = src is not None and all(getattr(src, k) == getattr(cfg, k)
                                   for k in ("dims", "depths", "d_model", "enc_layers", "heads", "ff_mult"))
    own = model.enc.state_dict()
    if same:
        keys = list(own)
    else:
        if src is not None and tuple(src.dims) != tuple(cfg.dims):
            raise ValueError(f"pretrained encoder dims {src.dims} do not fit {cfg.dims}")
        keys = [k for k in own if k.startswith(("stem.", "downs.", "stages."))]
    missing = [k for k in keys if k not in sd]
    if missing:
        raise ValueError(f"pretrained encoder lacks {missing[:5]}{'...' if len(missing) > 5 else ''}")
    n = 0
    with torch.no_grad():
        for k in keys:
            if tuple(own[k].shape) != tuple(sd[k].shape):
                raise ValueError(f"pretrained {k} {tuple(sd[k].shape)} does not fit {tuple(own[k].shape)}")
            own[k].copy_(sd[k].to(own[k].dtype))
            n += 1
    return n


def keep_awake():
    """Windows: ask the system not to sleep while this process runs (released when it exits)."""
    if sys.platform == "win32":
        import ctypes                    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, held by this thread
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


# ------------------------------------------------------------------ data
def subset(shards, frac):
    """The first ceil(frac * n) shards of each folder (sorted): a fixed smaller
    training set for data-size experiments."""
    if frac >= 1:
        return shards
    by = {}
    for sh in sorted(shards):
        by.setdefault(os.path.dirname(sh), []).append(sh)
    return [sh for v in by.values() for sh in v[:max(1, math.ceil(frac * len(v)))]]

class ShardStream(torch.utils.data.IterableDataset):
    """Endless stream of (image float32 (h, w), token ids) from tar shards,
    shuffled through a buffer, degraded on the fly."""

    def __init__(self, shards, cfg, seed=0, buffer=1500, augment=True, max_len=None, kind_p=None,
                 rank=0, world=1, frac=1.0, exclude=None):
        """augment: True (degraded on the CPU, model-scale float images), False
        (clean), or "raw" (uint8 crops with only margin text and jitter: the
        degradations then run on the GPU, seq_gpu_aug.py)."""
        """shards: a list of .tar files, or folders ("a,b" or a list of
        folders), re-listed on every pass so that shards still being rendered
        join the training as they appear."""
        if isinstance(shards, str):
            shards = shards.split(",")
        self.folders = [x for x in shards if os.path.isdir(x)]
        self.folder = bool(self.folders)
        self.shards, self.cfg, self.seed, self.buffer = ([] if self.folder else list(shards)), cfg, seed, buffer
        self.augment, self.max_len, self.kind_p = augment, max_len or cfg.max_len, kind_p
        self.rank, self.world = rank, world
        self.frac, self.exclude = frac, exclude
        self.epoch = 0

    def __iter__(self):
        import cv2
        import seq_augment as A
        import seq_data as D
        if self.kind_p:
            A.KIND_P = self.kind_p
        wi = torch.utils.data.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        wid, nw = self.rank * nw + wid, self.world * nw          # one share per (GPU, worker)
        rs = random.Random(self.seed * 7919 + wid)
        nrng = np.random.default_rng(self.seed * 7919 + wid)
        buf = []
        bad = D.excluded() if self.exclude is None else self.exclude
        while True:
            shards = (sorted(f for d in self.folders for f in glob.glob(os.path.join(d, "*.tar")))
                      if self.folder else self.shards)
            shards = subset(shards, self.frac)
            mine = shards[wid::nw] or shards
            order = mine[:]
            rs.shuffle(order)
            for sh in order:
                for key, png, meta in D.iter_shard(sh):
                    toks = meta["tokens"].split()
                    if len(toks) + 2 > self.max_len or (meta.get("source"), meta.get("id")) in bad:
                        continue
                    buf.append((png, toks))
                    if len(buf) >= self.buffer:
                        i = rs.randrange(len(buf))
                        buf[i], buf[-1] = buf[-1], buf[i]
                        yield self._make(buf.pop(), cv2, A, nrng)
            self.epoch += 1

    def _make(self, item, cv2, A, nrng):
        png, toks = item
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        if self.augment == "raw":
            return G.raw_sample(img, nrng), T.encode(toks)
        if self.augment:
            img = A.augment(img, nrng)
        x = A.to_input(img, self.cfg, nrng if self.augment else None)
        return x, T.encode(toks)


def job_memory():
    """{"ram_gb": host RAM of this process and its children (the data-loader
    workers), "private_gb": their private bytes, "gpu_gb": GPU memory this
    process holds} or None without psutil. On Windows the RAM is the private
    bytes (what the commit charge and the page file see; the working set
    shrinks under paging and hides a runaway) less the GPU memory: the display
    driver charges every byte a process allocates on the GPU to its private
    bytes too (1 GB on the GPU = 1 GB more private bytes, same working set).
    Elsewhere it is the resident memory. On a shared PC the job, not the
    model, is what must fit."""
    try:
        import psutil
    except ImportError:
        return None
    me = psutil.Process()
    total, private = 0, False
    for p in [me] + me.children(recursive=True):
        try:
            mi = p.memory_info()
            if getattr(mi, "private", 0):
                total, private = total + mi.private, True
            else:
                total += mi.rss
        except psutil.Error:
            pass
    gpu = 0
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        for d in range(torch.cuda.device_count()):
            # PyTorch's own blocks plus the CUDA context, cuDNN and cuBLAS (about 1.2 GB
            # outside its allocator): the device's use, at most 1.5 GB over the
            # allocator's (another program may be using the GPU too)
            res = torch.cuda.memory_reserved(d)
            free, total_d = torch.cuda.mem_get_info(d)
            gpu += min(total_d - free, res + 1.5 * 2 ** 30)
    g = 2 ** 30
    return {"ram_gb": (total - (gpu if private else 0)) / g, "private_gb": total / g, "gpu_gb": gpu / g}


def job_gb():
    """Host RAM of the job in GB (job_memory), or None without psutil."""
    m = job_memory()
    return None if m is None else m["ram_gb"]


def ram_watchdog(limit_gb, every_s=5.0):
    """A thread that stops the job at once (exit code 3) when it commits more
    than limit_gb, wherever it is: loading, a step slowed to minutes by memory
    pressure, an evaluation. The training loop's own check (--max-gb) stops
    cleanly at a step below this; this is the backstop. -> an Event that
    ends the thread."""
    stop = threading.Event()

    def run():
        while not stop.wait(every_s):
            m = job_memory()
            if m is not None and m["ram_gb"] > limit_gb:
                msg = (f"RAM guard: the job holds {m['ram_gb']:.1f} GB of RAM (> {limit_gb:.1f} GB: process + "
                       f"data-loader workers; private bytes {m['private_gb']:.1f} GB less {m['gpu_gb']:.1f} GB "
                       f"on the GPU); stopping now (exit 3). Rerun to continue from last.pt.")
                print(msg, flush=True)
                print(msg, file=sys.stderr, flush=True)
                os._exit(3)
    if job_memory() is not None:
        threading.Thread(target=run, daemon=True).start()
    return stop


def probe_width(cfg):
    """The widest input the model sees: the widest rendered system (3300 px at
    20 px per staff space) at the model's scale and the augmenter's largest
    zoom, rounded up to the encoder's stride (wider ones are scaled down)."""
    return int(math.ceil(3300 * cfg.scale * 1.08 / G.WIDTH_STEP) * G.WIDTH_STEP)


def plan_from_peaks(batch, peaks, adam_gb, budget_gb, margin=1.4):
    """peaks {checkpointing on: (peak GB at micro-batch 2, at 4)} -> (checkpointing,
    micro-batch, predicted GB): for each, the largest micro-batch (a halving of
    the batch) whose predicted peak, extrapolated linearly and times margin,
    fits in budget_gb. No checkpointing whenever it fits at a micro-batch of 2
    or more: recomputing costs more than small micro-batches (measured on the
    laptop: pilot_ct 20.1 systems/s at 4 without vs 16.0 at 16 with; base_ct
    13.0 at 2 without vs 10.7 at 8 with). None if nothing fits."""
    best = None
    for ck, (p2, p4) in sorted(peaks.items()):
        slope = max(0.0, (p4 - p2) / 2)

        def pred(b):
            return margin * (p4 + slope * (b - 4) + adam_gb)
        micro = batch
        while micro > 1 and pred(micro) > budget_gb:
            micro = (micro + 1) // 2
        if pred(micro) > budget_gb:
            continue
        if not ck and micro >= min(2, batch):
            return (False, micro, round(pred(micro), 2))
        if best is None or micro > best[1]:
            best = (ck, micro, round(pred(micro), 2))
    return best


def memory_plan(model, cfg, batch, device, budget_gb, ckpt="auto", amp=True, adam_ready=False, log=print):
    """Activation checkpointing and the micro-batch from measured peaks, not by
    trial: one training step (forward + backward, no optimiser step) at the
    worst case (probe_width x full height, max_len tokens) with micro-batches
    of 2 and 4, extrapolated linearly to larger ones, plus the AdamW moments
    not yet allocated. Picks no checkpointing if the whole batch fits in
    budget_gb, else checkpointing with the largest micro-batch that fits
    (x1.4 margin: allocator fragmentation, the GPU degradations).
    -> (checkpointing on, pieces per batch, details)."""
    W, L = probe_width(cfg), cfg.max_len + 2
    adam = 0.0 if adam_ready else 8 * model.n_params() / 2 ** 30      # AdamW's two fp32 moments
    was = model.training
    model.train()

    def peak(b, ck):
        model.set_grad_ckpt(ck)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        img = torch.ones(b, 1, cfg.height, W, device=device)
        mask = torch.zeros(b, cfg.height // 16, W // 16, dtype=torch.bool, device=device)
        tok = torch.randint(5, 50, (b, L), device=device)
        try:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                lg = model(img, tok[:, :-1], mask)
            F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tok[:, 1:].reshape(-1)).backward()
            return torch.cuda.max_memory_allocated(device) / 2 ** 30
        except torch.cuda.OutOfMemoryError:
            return float("inf")
        finally:
            lg = img = mask = tok = None
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

    info = {"probe_w": W, "probe_len": L, "budget_gb": budget_gb, "adam_gb": round(adam, 2)}
    peaks = {}
    for ck in ([False, True] if ckpt == "auto" else [ckpt == "on"]):
        peaks[ck] = (peak(2, ck), peak(4, ck))
        info[f"ckpt_{ck}"] = {"peak2_gb": round(peaks[ck][0], 2), "peak4_gb": round(peaks[ck][1], 2)}
        c = plan_from_peaks(batch, peaks, adam, budget_gb)
        if not ck and c and not c[0]:
            break                           # fits without recomputation: no need to measure it
    choice = plan_from_peaks(batch, peaks, adam, budget_gb)
    if choice is None:
        raise SystemExit(f"memory plan: even one system ({W} px wide, {L} tokens) does not fit in "
                         f"{budget_gb:.1f} GB of GPU memory: {json.dumps(info)}")
    ck, micro, pr = choice
    model.set_grad_ckpt(ck)
    model.train(was)
    info.update({"grad_ckpt": ck, "micro_batch": micro, "pieces": math.ceil(batch / micro),
                 "predicted_gb": round(pr, 2)})
    log(f"memory plan: {json.dumps(info)}")
    return ck, info["pieces"], info


class AugPrefetcher:
    """The GPU degradations of the next batch, run on a side CUDA stream in a
    background thread while the current batch trains (in line they took 18%
    of pilot_ct's step: 16 crops, each at its own size, many small kernels).
    get() -> (img, mask, tokens) on the device, ready for the training stream."""

    def __init__(self, it, aug, device, max_len, retries=3):
        self.it, self.aug, self.device, self.max_len, self.retries = it, aug, device, max_len, retries
        self.side = torch.cuda.Stream(device) if device.type == "cuda" else None
        self.q = queue.Queue(maxsize=1)
        threading.Thread(target=self._run, daemon=True).start()

    def _one(self, u8, sizes, tok):
        with torch.cuda.stream(self.side) if self.side is not None else contextlib.nullcontext():
            img, mask = self.aug(u8, [tuple(x) for x in sizes.tolist()])
            tok = G.bucket_tokens(tok.to(self.device), self.max_len)
            ev = None
            if self.side is not None:
                ev = torch.cuda.Event()
                ev.record(self.side)
        return img, mask, tok, ev

    def _run(self):
        try:
            while True:
                batch = next(self.it)
                for k in range(self.retries + 1):
                    try:
                        item = self._one(*batch)
                        break
                    except RuntimeError as e:             # out of GPU memory: let the step free some
                        if not is_oom(e) or k == self.retries:
                            raise
                        time.sleep(1.0)
                        torch.cuda.empty_cache()
                self.q.put(item)
        except BaseException as e:      # handed to the training loop
            self.q.put(e)

    def get(self):
        x = self.q.get()
        if isinstance(x, BaseException):
            if isinstance(x, RuntimeError) and is_oom(x):
                restart_for_memory(f"out of GPU memory in the degradations ({type(x).__name__}): exit 4")
            raise x
        img, mask, tok, ev = x
        if ev is not None:
            cur = torch.cuda.current_stream(self.device)
            cur.wait_event(ev)
            for t in (img, mask, tok):
                t.record_stream(cur)
        return img, mask, tok


def collate(batch, height):
    import seq_augment as A
    xs, ids = zip(*batch)
    img, mask = A.batch_images(list(xs), height)
    L = max(len(i) for i in ids)
    tok = np.full((len(ids), L), T.PAD, np.int64)
    for k, i in enumerate(ids):
        tok[k, :len(i)] = i
    return torch.from_numpy(img), torch.from_numpy(mask), torch.from_numpy(tok)


class Collate:
    def __init__(self, height):
        self.height = height

    def __call__(self, batch):
        return collate(batch, self.height)


def val_set(shards, cfg, n, seed=123, bad=None):
    """n validation systems degraded with a fixed seed: [(x, tokens)]."""
    import cv2
    import seq_augment as A
    import seq_data as D
    rng = np.random.default_rng(seed)
    out = []
    bad = D.excluded() if bad is None else bad
    for sh in shards:
        for key, png, meta in D.iter_shard(sh):
            toks = meta["tokens"].split()
            if len(toks) + 2 > cfg.max_len or (meta.get("source"), meta.get("id")) in bad:
                continue
            img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
            kind = ["clean", "scan", "video", "camera"][len(out) % 4]
            img = A.augment(img, rng, kind)
            out.append((A.to_input(img, cfg).astype(np.float16), toks, kind))     # half the RAM
            if len(out) >= n:
                return out
    return out


@torch.no_grad()
def is_oom(e):
    """A CUDA out-of-memory error: torch raises it as OutOfMemoryError, or as a
    plain AcceleratorError (a RuntimeError) when cuDNN or cuBLAS fail to allocate."""
    return isinstance(e, torch.cuda.OutOfMemoryError) or (isinstance(e, RuntimeError) and "out of memory" in str(e))


def restart_for_memory(msg):
    """Out of GPU memory where the CUDA context can't be trusted to recover
    (cuDNN / cuBLAS raised it): stop at once with exit code 4. The run's
    pieces.txt / eval_bs.txt already hold the smaller sizes the rerun uses
    (train/seq_ladder.py reruns it at once; it resumes from its last.pt)."""
    print(msg, flush=True)
    sys.stderr.flush()
    os._exit(4)


def _read_int(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return default


def evaluate(model, vals, device, bs=8, amp=None, beat=None):
    """beat: run_guard's heartbeat, renewed after every batch (an evaluation takes minutes)."""
    import seq_augment as A
    model.eval()
    eds = lens = exact = 0
    by_kind = {}
    i = 0
    while i < len(vals):
        chunk = vals[i:i + bs]
        try:
            img, mask = A.batch_images([c[0] for c in chunk], model.cfg.height, mult=G.WIDTH_STEP)
            img, mask = torch.from_numpy(img).to(device), torch.from_numpy(mask).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp is not None):
                outs = model.greedy(img, mask, max_len=max(len(c[1]) for c in chunk) + 64)
        except torch.cuda.OutOfMemoryError:   # the same systems in smaller batches
            if bs == 1:
                raise
            img = mask = None
            bs = max(1, bs // 2)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        i += len(chunk)
        if beat is not None:
            beat[0] = time.time()
        for (x, gold, kind), o in zip(chunk, outs):
            pred = T.decode(o[0] + [T.EOS])
            ed = T.edit_distance(pred, gold)
            eds += ed
            lens += len(gold)
            exact += ed == 0
            k = by_kind.setdefault(kind, [0, 0])
            k[0] += ed
            k[1] += len(gold)
    model.train()
    return {"ser": 100.0 * eds / max(1, lens), "exact": exact / max(1, len(vals)),
            **{f"ser_{k}": 100.0 * v[0] / max(1, v[1]) for k, v in by_kind.items()}}


# ------------------------------------------------------------------ training
def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    p = min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
    return a.lr * (a.min_lr + (1 - a.min_lr) * 0.5 * (1 + math.cos(math.pi * p)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default="pilot", choices=list(CONFIGS))
    ap.add_argument("--train", required=True,
                    help="folder(s) of training .tar shards, comma-separated (or a glob; or @file: a list of shards)")
    ap.add_argument("--val", required=True)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=0.02, help="final lr as a fraction of --lr")
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--val-n", type=int, default=200)
    ap.add_argument("--keep-every", type=int, default=0,
                    help="also keep the EMA weights of every N-th step (ema_<step>.safetensors), "
                         "to pick the checkpoint on real images afterwards")
    ap.add_argument("--max-len", type=int, default=0)
    ap.add_argument("--buffer", type=int, default=1500, help="shuffle buffer per worker (encoded PNGs)")
    ap.add_argument("--max-gb", type=float, default=7.0,
                    help="save and stop (exit code 3) once this process and its workers hold more than "
                         "this many GB of RAM (job_memory; needs psutil; 0 = no limit); a watchdog stops "
                         "the job at once 15%% above it, wherever it is")
    ap.add_argument("--gpu-budget-gb", type=float, default=0,
                    help="GPU memory the training step may plan for (default 75%% of the GPU's, at most "
                         "all but 2 GB). A file REPLAN in --run makes the run save and exit with code 5, "
                         "to be rerun with another budget")
    ap.add_argument("--grad-ckpt", default="auto", choices=["auto", "on", "off"],
                    help="activation checkpointing: auto = from the measured memory plan")
    ap.add_argument("--prefetch", type=int, default=2, help="batches each data-loader worker prepares ahead")
    ap.add_argument("--channels-last", type=int, default=1, help="1: encoder feature maps NHWC on CUDA (faster)")
    ap.add_argument("--init", default="", help="start from these weights (.safetensors)")
    ap.add_argument("--pretrained", default="",
                    help="start the encoder from torchvision's ImageNet ConvNeXt weights (.pth; configs *_ct)")
    ap.add_argument("--init-encoder", default="",
                    help="start the encoder from train/seq_pretrain.py's encoder.safetensors (licence-clean: "
                         "trained on our own renders only)")
    ap.add_argument("--exclude-extra", default="",
                    help="more exclusion lists (comma-separated jsonl: source, id), e.g. seq/contam/exclude_systems.jsonl")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="train on the first fraction of each folder's shards (data-size experiments)")
    ap.add_argument("--pieces", type=int, default=1,
                    help="split each batch into this many pieces for the forward/backward (memory); "
                         "doubled automatically when the GPU runs out of memory")
    ap.add_argument("--keep-awake", action="store_true",
                    help="Windows: ask the system not to sleep while this run trains")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--stall-minutes", type=float, default=15,
                    help="stop at once (exit 6) when no step finishes for this long: a hung or starved GPU "
                         "(run_guard.py; the rerun resumes from last.pt; 0 = off)")
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="save and stop after this long (a slot of a shared job queue); rerun to continue")
    ap.add_argument("--aug", choices=["auto", "cpu", "gpu"], default="auto",
                    help="where the degradations run (auto: gpu on CUDA; the CPU path needs ~0.3 core-s per system)")
    a = ap.parse_args()

    # data-parallel under torchrun: one process per GPU
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    main_proc = rank == 0
    if world > 1:
        import datetime
        import torch.distributed as dist
        if a.device.startswith("cuda"):
            a.device = f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}"
            torch.cuda.set_device(a.device)
        dist.init_process_group("nccl" if a.device.startswith("cuda") else "gloo",
                                timeout=datetime.timedelta(minutes=30))
    os.makedirs(a.run, exist_ok=True)
    watchdog = threading.Event()
    if a.max_gb >= 2:          # (smaller limits are tests)
        watchdog = ram_watchdog(max(a.max_gb * 1.15, a.max_gb + 1.0))
    if a.keep_awake:
        keep_awake()
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    if device.type == "cuda":
        # never past the GPU's own memory: Windows' driver would otherwise spill
        # allocations into shared system RAM (slow, and real RAM). The CUDA context,
        # cuDNN and cuBLAS hold about 1.2 GB outside PyTorch's allocator.
        total = torch.cuda.get_device_properties(device).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(max(0.5, (total - 1.5) / total),
                                                   device.index if device.index is not None else 0)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)     # attention: flash / memory-efficient kernels
    torch.manual_seed(a.seed)
    cfg = CONFIGS[a.config]
    if a.max_len:
        cfg = Config.from_dict({**cfg.to_dict(), "max_len": a.max_len})

    if a.train.startswith("@"):      # a pinned list of shards, one path per line
        with open(a.train[1:], encoding="utf-8") as f:
            a.train = ",".join(x.strip() for x in f if x.strip())

    def shards_of(p):
        return sorted(f for q in p.split(",")
                      for f in (glob.glob(os.path.join(q, "*.tar")) if os.path.isdir(q) else glob.glob(q)))
    train_shards, val_shards = shards_of(a.train), shards_of(a.val)
    if not train_shards or not val_shards:
        raise SystemExit("no shards found")
    train_shards = subset(train_shards, a.train_frac)

    model = SeqReader(cfg).to(device)
    if a.init:
        from primavista.seq.model import load
        model.load_state_dict(load(a.init).state_dict(), strict=False)
    if a.pretrained and a.init_encoder:
        raise SystemExit("--pretrained and --init-encoder are two different starts: give one")
    if a.pretrained and not os.path.exists(os.path.join(a.run, "last.pt")):
        n = init_convnext(model, a.pretrained)
        if main_proc:
            print(f"encoder from {os.path.basename(a.pretrained)}: {n} tensors", flush=True)
    if a.init_encoder and not os.path.exists(os.path.join(a.run, "last.pt")):
        n = init_encoder(model, a.init_encoder)
        if main_proc:
            print(f"encoder from {os.path.basename(a.init_encoder)}: {n} tensors", flush=True)
    if device.type == "cuda" and a.channels_last:
        model.channels_last()
    ema = SeqReader(cfg).to(device)
    if device.type == "cuda" and a.channels_last:
        ema.channels_last()
    ema.load_state_dict(model.state_dict())
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "emb" in n or "pos" in n else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.98), eps=1e-8)
    amp = torch.bfloat16 if device.type == "cuda" else None

    step, best, epoch_seed = 0, 1e9, a.seed
    ck = os.path.join(a.run, "last.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        step, best = st["step"], st["best"]
        epoch_seed = st.get("data_seed", a.seed) + 1      # fresh data order after a resume
        if main_proc:
            print(f"resumed at step {step}", flush=True)
    if main_proc:
        with open(os.path.join(a.run, "args.json"), "w", encoding="utf-8") as f:
            json.dump({**vars(a), "config_dict": cfg.to_dict(), "params": model.n_params(),
                       "train_shards": len(train_shards), "world": world}, f, indent=1)

    fwd = model
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        fwd = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    if a.compile:
        fwd = torch.compile(fwd)
    gpu_aug = a.aug == "gpu" or (a.aug == "auto" and device.type == "cuda")
    aug = None
    if gpu_aug:
        aug = G.GpuAug(cfg, device, seed=epoch_seed * 1009 + step + 100003 * rank, max_w=probe_width(cfg))
    import seq_data as D
    bad = D.excluded(tuple(x for x in a.exclude_extra.split(",") if x))
    folders = [q for q in a.train.split(",") if os.path.isdir(q)]
    ds = ShardStream(folders or train_shards, cfg, seed=epoch_seed, max_len=cfg.max_len, buffer=a.buffer,
                     augment="raw" if gpu_aug else True, rank=rank, world=world,
                     frac=a.train_frac if folders else 1.0,      # a list is already subset
                     exclude=bad)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers,
                                     collate_fn=G.collate_raw if gpu_aug else Collate(cfg.height),
                                     # not pinned: page-locked copies of variable-size batches pile up
                                     # in the host allocator's cache (GBs of RAM) for ~ms of copy time
                                     pin_memory=False, persistent_workers=a.workers > 0,
                                     prefetch_factor=a.prefetch if a.workers else None)
    vals = val_set(val_shards, cfg, a.val_n, bad=bad) if main_proc else []

    def mem_note(tag):
        m = job_memory()
        if m and main_proc:
            print(f"memory {tag}: RAM {m['ram_gb']:.2f} GB (private {m['private_gb']:.2f} GB, "
                  f"GPU {m['gpu_gb']:.2f} GB)", flush=True)
    mem_note("after the model and the validation set")
    log = open(os.path.join(a.run, "log.jsonl"), "a", encoding="utf-8") if main_proc else None
    if main_proc:
        print(f"{model.n_params() / 1e6:.1f}M params, {len(train_shards)} train shards, {len(vals)} val, "
              f"device {device} x {world}, degradations on the {'GPU' if gpu_aug else 'CPU'}", flush=True)

    pieces_file, eval_bs_file = os.path.join(a.run, "pieces.txt"), os.path.join(a.run, "eval_bs.txt")
    plan_pieces = 1
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory / 2 ** 30
        budget = a.gpu_budget_gb or min(0.75 * total, total - 2.0)
        _, plan_pieces, plan = memory_plan(model, cfg, a.batch, device, budget, a.grad_ckpt,
                                            adam_ready=bool(opt.state), log=(lambda m: print(m, flush=True)) if main_proc else (lambda m: None))
        if main_proc:
            log.write(json.dumps({"memory_plan": plan}) + "\n")
            log.flush()
    elif a.grad_ckpt == "on":
        model.set_grad_ckpt(True)
    mem_note("after the memory plan")
    it = iter(dl)
    pf = AugPrefetcher(it, aug, device, cfg.max_len) if aug is not None else None
    pieces = max(1, a.pieces, plan_pieces, _read_int(pieces_file, 1))      # raised by an earlier run that ran out
    eval_bs = _read_int(eval_bs_file, 8)
    model.train()
    peak_gb, over_mem, gb, mem = 0.0, False, None, None
    t_start = time.time()
    t0, seen_tok, loss_acc, n_acc = time.time(), 0, 0.0, 0
    beat = [time.time()]
    stall = (run_guard.stall_watchdog(beat, 60 * a.stall_minutes) if a.stall_minutes
             else threading.Event())
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        kept = (loss_acc, n_acc, seen_tok)
        while True:     # a step that runs out of GPU memory is redone in more, smaller pieces
            try:
                opt.zero_grad(set_to_none=True)
                for micro in range(a.accum):
                    if pf is not None:
                        img, mask, tok = pf.get()
                    else:
                        img, mask, tok = next(it)
                        img, mask, tok = img.to(device, non_blocking=True), mask.to(device), tok.to(device)
                    tok = G.bucket_tokens(tok, cfg.max_len)
                    B = img.shape[0]
                    per = math.ceil(B / pieces)
                    n_tok = max(1, int((tok[:, 1:] != T.PAD).sum()))
                    loss_sum = 0.0
                    for i0 in range(0, B, per):
                        i1 = min(B, i0 + per)
                        # all-reduce the gradients once per step
                        sync = world == 1 or (micro == a.accum - 1 and i1 == B)
                        with (contextlib.nullcontext() if sync else model_ddp_no_sync(fwd)):
                            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp is not None):
                                logits = fwd(img[i0:i1], tok[i0:i1, :-1], mask[i0:i1])
                            tgt = tok[i0:i1, 1:]
                            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                                   ignore_index=T.PAD, label_smoothing=a.smooth,
                                                   reduction="sum") / n_tok
                            (loss / a.accum).backward()
                        loss_sum += float(loss.detach())
                        del logits, loss
                    loss_acc += loss_sum
                    n_acc += 1
                    seen_tok += n_tok
                break
            except RuntimeError as e:
                if not is_oom(e) or pieces >= a.batch:
                    raise
                pieces *= 2
                if main_proc:
                    with open(pieces_file, "w", encoding="utf-8") as f:
                        f.write(f"{pieces}\n")
                recover = isinstance(e, torch.cuda.OutOfMemoryError)
                if recover:          # the caching allocator ran out: free and go on in this process
                    loss_acc, n_acc, seen_tok = kept
                    try:
                        opt.zero_grad(set_to_none=True)
                        logits = loss = None
                        torch.cuda.empty_cache()
                    except RuntimeError:
                        recover = False
                if not recover:
                    restart_for_memory(f"out of GPU memory at step {step} ({type(e).__name__}): "
                                       f"exit 4; the rerun uses {pieces} pieces per batch")
                if main_proc:
                    print(f"out of GPU memory at step {step}: {pieces} pieces per batch from now on", flush=True)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        beat[0] = time.time()
        if step in (1, 10, 50):
            mem_note(f"at step {step}")
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        if a.max_gb or step % 50 == 0:
            if step <= 50 or step % 10 == 0:      # RAM of the job, workers included (job_memory)
                mem = job_memory()
                gb = None if mem is None else mem["ram_gb"]
                if gb is not None:
                    peak_gb = max(peak_gb, gb)
                    over_mem = bool(a.max_gb and gb > a.max_gb)
        if step % 50 == 0 and main_proc:
            dt = time.time() - t0
            rec = {"step": step, "loss": loss_acc / n_acc, "lr": lr_at(step, a), "gnorm": float(gn), "pieces": pieces,
                   "tok_s": seen_tok * world / dt, "s_per_step": dt / 50,
                   "systems_s": 50 * a.batch * a.accum * world / dt, "peak_gb": round(peak_gb, 2),
                   "ram_gb": round(gb, 2) if gb is not None else None,
                   "private_gb": round(mem["private_gb"], 2) if mem else None}
            if device.type == "cuda":
                rec["gpu_gb"] = round(torch.cuda.max_memory_reserved(device) / 2 ** 30, 2)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t0, seen_tok, loss_acc, n_acc = time.time(), 0, 0.0, 0
        elif step % 50 == 0:
            t0, seen_tok, loss_acc, n_acc = time.time(), 0, 0.0, 0
        if main_proc and (step % a.eval_every == 0 or step == a.steps):
            te = time.time()
            try:
                r = evaluate(ema, vals, device, bs=eval_bs, amp=amp, beat=beat)
            except RuntimeError as e:
                if not is_oom(e) or eval_bs == 1:
                    raise
                with open(eval_bs_file, "w", encoding="utf-8") as f:
                    f.write(f"{eval_bs // 2}\n")
                restart_for_memory(f"out of GPU memory in the evaluation at step {step} ({type(e).__name__}): "
                                   f"exit 4; the rerun evaluates {eval_bs // 2} systems at a time")
            r.update({"step": step, "eval_s": time.time() - te})
            if r["ser"] < best:
                best = r["ser"]
                save(ema, os.path.join(a.run, "best.safetensors"), {"step": step, "val": r})
            r["best"] = best
            print("EVAL", json.dumps(r), flush=True)
            log.write(json.dumps({"eval": r}) + "\n")
            log.flush()
            t0 = time.time()
        replan = world == 1 and os.path.exists(os.path.join(a.run, "REPLAN"))
        out_of_time = bool(a.max_minutes and time.time() - t_start > 60 * a.max_minutes) or over_mem or replan
        if world > 1 and (a.max_minutes or a.max_gb):          # every process stops at the same step
            flag = torch.tensor([float(out_of_time)], device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            out_of_time = bool(flag.item())
        if main_proc and (step % a.save_every == 0 or step == a.steps or out_of_time):
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "step": step, "best": best, "data_seed": epoch_seed}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            save(ema, os.path.join(a.run, "last_ema.safetensors"), {"step": step})
        if main_proc and a.keep_every and step % a.keep_every == 0:
            save(ema, os.path.join(a.run, f"ema_{step:07d}.safetensors"), {"step": step})
        if out_of_time:
            if main_proc:
                why = (f"the job holds {peak_gb:.2f} GB > --max-gb {a.max_gb}" if over_mem
                       else "REPLAN: rerun with a new GPU memory budget" if replan else f"{a.max_minutes} min")
                print(f"stopping at step {step} ({why}); rerun to continue", flush=True)
            break
    watchdog.set()
    stall.set()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    if over_mem:
        sys.exit(3)
    if replan and step < a.steps:
        try:
            os.remove(os.path.join(a.run, "REPLAN"))
        except OSError:
            pass
        sys.exit(5)     # saved; the caller reruns it at once (e.g. the ladder, with the whole GPU again)


def model_ddp_no_sync(fwd):
    """DDP's no_sync() (gradient accumulation without all-reduce), through torch.compile's wrapper."""
    m = getattr(fwd, "_orig_mod", fwd)
    return m.no_sync()


if __name__ == "__main__":
    main()
