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
"""
import argparse
import contextlib
import glob
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from primavista.seq import tokens as T  # noqa: E402
from primavista.seq.model import CONFIGS, Config, SeqReader, save  # noqa: E402


# ------------------------------------------------------------------ data
class ShardStream(torch.utils.data.IterableDataset):
    """Endless stream of (image float32 (h, w), token ids) from tar shards,
    shuffled through a buffer, degraded on the fly."""

    def __init__(self, shards, cfg, seed=0, buffer=1500, augment=True, max_len=None, kind_p=None,
                 rank=0, world=1):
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
        while True:
            shards = (sorted(f for d in self.folders for f in glob.glob(os.path.join(d, "*.tar")))
                      if self.folder else self.shards)
            mine = shards[wid::nw] or shards
            order = mine[:]
            rs.shuffle(order)
            for sh in order:
                for key, png, meta in D.iter_shard(sh):
                    toks = meta["tokens"].split()
                    if len(toks) + 2 > self.max_len:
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
            import seq_gpu_aug as G
            return G.raw_sample(img, nrng), T.encode(toks)
        if self.augment:
            img = A.augment(img, nrng)
        x = A.to_input(img, self.cfg, nrng if self.augment else None)
        return x, T.encode(toks)


def job_gb():
    """Resident memory of this process and its children (the data-loader
    workers) in GB, or None without psutil. On a shared PC the job, not the
    model, is what must fit."""
    try:
        import psutil
    except ImportError:
        return None
    me = psutil.Process()
    total = 0
    for p in [me] + me.children(recursive=True):
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total / 2 ** 30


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


def val_set(shards, cfg, n, seed=123):
    """n validation systems degraded with a fixed seed: [(x, tokens)]."""
    import cv2
    import seq_augment as A
    import seq_data as D
    rng = np.random.default_rng(seed)
    out = []
    for sh in shards:
        for key, png, meta in D.iter_shard(sh):
            toks = meta["tokens"].split()
            if len(toks) + 2 > cfg.max_len:
                continue
            img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
            kind = ["clean", "scan", "video", "camera"][len(out) % 4]
            img = A.augment(img, rng, kind)
            out.append((A.to_input(img, cfg), toks, kind))
            if len(out) >= n:
                return out
    return out


@torch.no_grad()
def evaluate(model, vals, device, bs=8, amp=None):
    import seq_augment as A
    model.eval()
    eds = lens = exact = 0
    by_kind = {}
    for i in range(0, len(vals), bs):
        chunk = vals[i:i + bs]
        img, mask = A.batch_images([c[0] for c in chunk], model.cfg.height)
        img, mask = torch.from_numpy(img).to(device), torch.from_numpy(mask).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp is not None):
            outs = model.greedy(img, mask, max_len=max(len(c[1]) for c in chunk) + 64)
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
    ap.add_argument("--train", required=True, help="folder(s) of training .tar shards, comma-separated (or a glob)")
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
    ap.add_argument("--max-gb", type=float, default=0,
                    help="save and stop (exit code 3) once this process and its workers hold more "
                         "than this many GB (needs psutil; 0 = no limit)")
    ap.add_argument("--init", default="", help="start from these weights (.safetensors)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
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
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    cfg = CONFIGS[a.config]
    if a.max_len:
        cfg = Config.from_dict({**cfg.to_dict(), "max_len": a.max_len})

    def shards_of(p):
        return sorted(f for q in p.split(",")
                      for f in (glob.glob(os.path.join(q, "*.tar")) if os.path.isdir(q) else glob.glob(q)))
    train_shards, val_shards = shards_of(a.train), shards_of(a.val)
    if not train_shards or not val_shards:
        raise SystemExit("no shards found")

    model = SeqReader(cfg).to(device)
    if a.init:
        from primavista.seq.model import load
        model.load_state_dict(load(a.init).state_dict(), strict=False)
    ema = SeqReader(cfg).to(device)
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
        import seq_gpu_aug as G
        aug = G.GpuAug(cfg, device, seed=epoch_seed * 1009 + step + 100003 * rank)
    folders = [q for q in a.train.split(",") if os.path.isdir(q)]
    ds = ShardStream(folders or train_shards, cfg, seed=epoch_seed, max_len=cfg.max_len, buffer=a.buffer,
                     augment="raw" if gpu_aug else True, rank=rank, world=world)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers,
                                     collate_fn=G.collate_raw if gpu_aug else Collate(cfg.height),
                                     pin_memory=device.type == "cuda", persistent_workers=a.workers > 0,
                                     prefetch_factor=4 if a.workers else None)
    vals = val_set(val_shards, cfg, a.val_n) if main_proc else []
    log = open(os.path.join(a.run, "log.jsonl"), "a", encoding="utf-8") if main_proc else None
    if main_proc:
        print(f"{model.n_params() / 1e6:.1f}M params, {len(train_shards)} train shards, {len(vals)} val, "
              f"device {device} x {world}, degradations on the {'GPU' if gpu_aug else 'CPU'}", flush=True)

    it = iter(dl)
    model.train()
    peak_gb, over_mem = 0.0, False
    t_start = time.time()
    t0, seen_tok, loss_acc, n_acc = time.time(), 0, 0.0, 0
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        opt.zero_grad(set_to_none=True)
        for micro in range(a.accum):
            if aug is not None:
                u8, sizes, tok = next(it)
                img, mask = aug(u8, [tuple(x) for x in sizes.tolist()])
                tok = tok.to(device)
            else:
                img, mask, tok = next(it)
                img, mask, tok = img.to(device, non_blocking=True), mask.to(device), tok.to(device)
            sync = world == 1 or micro == a.accum - 1      # all-reduce the gradients once per step
            with (contextlib.nullcontext() if sync else model_ddp_no_sync(fwd)):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp is not None):
                    logits = fwd(img, tok[:, :-1], mask)
                tgt = tok[:, 1:]
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                       ignore_index=T.PAD, label_smoothing=a.smooth)
                (loss / a.accum).backward()
            loss_acc += float(loss.detach())
            n_acc += 1
            seen_tok += int((tgt != T.PAD).sum())
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        if a.max_gb or step % 50 == 0:
            if step <= 50 or step % 10 == 0:
                gb = job_gb()
                if gb is not None:
                    peak_gb = max(peak_gb, gb)
                    over_mem = bool(a.max_gb and gb > a.max_gb)
        if step % 50 == 0 and main_proc:
            dt = time.time() - t0
            rec = {"step": step, "loss": loss_acc / n_acc, "lr": lr_at(step, a), "gnorm": float(gn),
                   "tok_s": seen_tok * world / dt, "s_per_step": dt / 50,
                   "systems_s": 50 * a.batch * a.accum * world / dt, "peak_gb": round(peak_gb, 2)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t0, seen_tok, loss_acc, n_acc = time.time(), 0, 0.0, 0
        elif step % 50 == 0:
            t0, seen_tok, loss_acc, n_acc = time.time(), 0, 0.0, 0
        if main_proc and (step % a.eval_every == 0 or step == a.steps):
            te = time.time()
            r = evaluate(ema, vals, device, amp=amp)
            r.update({"step": step, "eval_s": time.time() - te})
            if r["ser"] < best:
                best = r["ser"]
                save(ema, os.path.join(a.run, "best.safetensors"), {"step": step, "val": r})
            r["best"] = best
            print("EVAL", json.dumps(r), flush=True)
            log.write(json.dumps({"eval": r}) + "\n")
            log.flush()
            t0 = time.time()
        out_of_time = bool(a.max_minutes and time.time() - t_start > 60 * a.max_minutes) or over_mem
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
                       else f"{a.max_minutes} min")
                print(f"stopping at step {step} ({why}); rerun to continue", flush=True)
            break
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    if over_mem:
        sys.exit(3)


def model_ddp_no_sync(fwd):
    """DDP's no_sync() (gradient accumulation without all-reduce), through torch.compile's wrapper."""
    m = getattr(fwd, "_orig_mod", fwd)
    return m.no_sync()


if __name__ == "__main__":
    main()
