"""Train the text reader (primavista/text.py TextNet) on CPU.

    python train/train_text.py --run t1 --steps 30000 [--threads 2] [--chunk N --resume]

Data, mixed per batch:
  * rendered crops (text_data.py crops): every text object of the rendered
    training systems with its truth (Verovio's layout and fonts, limited
    vocabulary)
  * synthetic crops (text_synth.py): open-vocabulary strings in ~70 text
    fonts and the SMuFL music fonts on pieces of real systems
Each crop is degraded like the bench (clean / scan / video, degrade.py), its
box jittered like the network's boxes, and cut by primavista.text.crop.
Validation: the val split's rendered crops, degraded with fixed seeds per
kind, read with primavista.text.decode (exact match per text kind).
Writes DATA/text/runs/<run>/{best,last}.safetensors and log.jsonl.
"""
import argparse
import json
import os
import pickle
import random
import sys
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data")
TEXT = os.path.join(DATA, "text")

# share of each kind in a batch, and how much of it is synthetic
MIX = {"chord_symbol": (0.17, 0.35), "lyric": (0.17, 0.55), "text_other": (0.10, 0.85),
       "tempo_text": (0.08, 0.6), "dynamic": (0.14, 1.0), "fingering": (0.08, 0.3),
       "measure_number": (0.07, 0.35), "ending_number": (0.05, 0.4), "multirest": (0.05, 0.9),
       "tuplet": (0.09, 0.4)}
DEGRADE_P = {"clean": 0.2, "scan": 0.3, "video": 0.5}


def jitter_box(box, il, rng):
    """A truth box moved like the network's boxes: edges off by a fraction
    of a space, sometimes clearly loose or tight."""
    x0, y0, x1, y1 = box
    w = x1 - x0
    s = 0.12 * il if rng.random() < 0.8 else 0.35 * il
    x0 += rng.gauss(0, s)
    x1 += rng.gauss(0, s)
    y0 += rng.gauss(0, 0.6 * s)
    y1 += rng.gauss(0, 0.6 * s)
    if rng.random() < 0.05:   # cut a little off one end
        if rng.random() < 0.5:
            x0 += rng.uniform(0, 0.15) * w
        else:
            x1 -= rng.uniform(0, 0.15) * w
    if x1 - x0 < 3:
        x1 = x0 + 3
    if y1 - y0 < 3:
        y1 = y0 + 3
    return x0, y0, x1, y1


class _G:
    def __init__(self, b):
        self.x0, self.y0, self.x1, self.y1 = b


class Source:
    """Endless (crop uint8, label, kind) samples."""

    def __init__(self, seed, crops_path, synth=True, mix=None, degrade_p=None):
        import degrade
        from primavista import text as T
        self.T, self.degrade = T, degrade
        self.rng = random.Random(seed)
        self.nrng = np.random.default_rng(seed)
        with open(crops_path, "rb") as f:
            recs = pickle.load(f)
        if synth:                                    # training: checked folders only
            import text_synth
            for sp in sorted({r.get("split", "") for r in recs}):
                text_synth.check_clean(sp)
        self.by_kind = defaultdict(list)
        for r in recs:
            self.by_kind[r["kind"]].append(r)
        self.synth = None
        if synth:
            import text_synth
            self.synth = text_synth.Synth(random.Random(seed + 1), log=lambda *_: None)
        self.mix = mix or MIX
        self.kinds = list(self.mix)
        self.w = [self.mix[k][0] for k in self.kinds]
        dp = degrade_p or DEGRADE_P
        self.dk = list(dp)
        self.dp = [dp[k] for k in self.dk]

    def one(self):
        rng = self.rng
        kind = rng.choices(self.kinds, weights=self.w)[0]
        p_syn = self.mix[kind][1]
        if not self.by_kind.get(kind) or (self.synth is not None and rng.random() < p_syn):
            got = self.synth.sample(kind)
            if got is None:
                return None
            reg, box, lab, _ = got
            il = 20.0
        else:
            r = rng.choice(self.by_kind[kind])
            reg = cv2.imdecode(np.frombuffer(r["png"], np.uint8), cv2.IMREAD_GRAYSCALE)
            box, lab, il = r["box"], r["label"], r["il"]
        return self.make(reg, box, lab, kind, il)

    def make(self, reg, box, lab, kind, il, dkind=None, rng=None, nrng=None, jitter=True):
        rng = rng or self.rng
        nrng = nrng or self.nrng
        dkind = dkind or rng.choices(self.dk, weights=self.dp)[0]
        img, _ = self.degrade.degrade(reg, nrng, dkind)
        b = jitter_box(box, il, rng) if jitter else box
        if kind == "multirest":
            # the network's box covers the rest bar and its number: read the
            # number from the top of a box like it
            x0, y0, x1, y1 = b
            b = (x0 - rng.uniform(0, 1.5) * il, y0, x1 + rng.uniform(0, 1.5) * il, y1 + rng.uniform(1.0, 3.0) * il)
            b = self.T.multirest_box(_G(b), il)
        il_seen = il * (rng.uniform(0.88, 1.12) if jitter else 1.0)
        c = self.T.crop(img, b, il_seen)
        return c, lab, kind


def _worker(seed, crops_path, bs, q, pool=8):
    """Batches of crops of about the same width (little padding): `pool`
    batches' worth of samples sorted by width, cut into batches, shuffled."""
    import torch
    torch.set_num_threads(1)
    src = Source(seed, crops_path)
    rng = random.Random(seed)
    while True:
        out = []
        while len(out) < bs * pool:
            s = src.one()
            if s is not None and len(s[1]) <= max(1, s[0].shape[1] // 4 - 1):
                out.append(s)
        out.sort(key=lambda s: s[0].shape[1])
        bl = [out[i:i + bs] for i in range(0, len(out), bs)]
        rng.shuffle(bl)
        for b in bl:
            q.put(b)


def collate(batch, T):
    import torch
    W = max(c.shape[1] for c, _, _ in batch)
    W = (W + 3) // 4 * 4
    x = np.zeros((len(batch), 1, T.H_OUT, W), np.float32)
    lens = []
    for i, (c, _, _) in enumerate(batch):
        x[i, 0, :, :c.shape[1]] = T.normalize(c)
        lens.append((c.shape[1] + 3) // 4)
    tg = [T.CHAR_INDEX[ch] for _, lab, _ in batch for ch in lab]
    return (torch.from_numpy(x), torch.tensor([T.KIND_INDEX[k] for _, _, k in batch]),
            torch.tensor(tg, dtype=torch.long), torch.tensor([len(lab) for _, lab, _ in batch]),
            torch.tensor(lens, dtype=torch.long))


# --------------------------------------------------------------------------- validation
def val_set(crops_path, n_per_kind=400, seed=7):
    """Fixed degraded crops of the val split: [(crop, label, kind, degradation)]."""
    src = Source(seed, crops_path, synth=False)
    rng = random.Random(seed)
    out = []
    for kind, recs in sorted(src.by_kind.items()):
        recs = list(recs)
        rng.shuffle(recs)
        for i, r in enumerate(recs[:n_per_kind]):
            dk = ("clean", "scan", "video")[i % 3]
            reg = cv2.imdecode(np.frombuffer(r["png"], np.uint8), cv2.IMREAD_GRAYSCALE)
            c, lab, k = src.make(reg, r["box"], r["label"], kind, r["il"], dkind=dk,
                                 rng=random.Random(seed * 1000 + i), nrng=np.random.default_rng(seed * 1000 + i))
            out.append((c, lab, k, dk))
    return out


def evaluate(model, vs, T):
    model.eval()
    lps = T.run(model, [c for c, _, _, _ in vs], [k for _, _, k, _ in vs])
    model.train()
    ok, n = Counter(), Counter()
    for (c, lab, k, dk), lp in zip(vs, lps):
        t, _, _ = T.decode(k, lp)
        for key in (k, f"{k}/{dk}", "all"):
            n[key] += 1
            ok[key] += int(t == lab)
    return {key: ok[key] / n[key] for key in n}


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1, help="data processes (each holds the crops)")
    ap.add_argument("--crops", default=os.path.join(TEXT, "crops_train_clean.pkl"))
    ap.add_argument("--val", default=os.path.join(TEXT, "crops_val.pkl"))
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--chunk", type=int, help="stop after this many steps (save, then go on with --resume)")
    ap.add_argument("--config", default="{}", help="TextNet config overrides (json)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import multiprocessing as mp
    import torch
    from primavista import text as T
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    out = os.path.join(TEXT, "runs", a.run)
    os.makedirs(out, exist_ok=True)
    model = T.build(json.loads(a.config))
    n_par = sum(p.numel() for p in model.parameters())
    print(f"TextNet {n_par / 1e6:.2f} M parameters, {len(T.CHARS)} characters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    step0, best = 0, -1.0
    if a.resume and os.path.exists(os.path.join(out, "last_state.pth")):
        st = torch.load(os.path.join(out, "last_state.pth"), weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        fresh = {k: sched.__dict__[k] for k in ("total_steps", "_schedule_phases")}
        sched.load_state_dict(st["sched"])
        sched.__dict__.update(fresh)            # --steps may change on resume: the new total's schedule
        step0, best = st["step"], st["best"]
        print(f"resumed at step {step0}", flush=True)
    vs = val_set(a.val)
    print(f"val: {len(vs)} crops {dict(Counter(k for _, _, k, _ in vs))}", flush=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue(maxsize=12)
    procs = [ctx.Process(target=_worker, args=(1000 + step0 + 17 * i, a.crops, a.bs, q), daemon=True)
             for i in range(a.workers)]
    for p in procs:
        p.start()
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    log = open(os.path.join(out, "log.jsonl"), "a", encoding="utf-8")
    t0, run_loss = time.time(), None
    model.train()
    end = min(a.steps, step0 + a.chunk) if a.chunk else a.steps
    for step in range(step0, end):
        batch = q.get()
        x, k, tg, tl, il_ = collate(batch, T)
        lp = torch.log_softmax(model(x, k), -1).transpose(0, 1)        # T, B, C
        loss = ctc(lp, tg, il_, tl)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        run_loss = loss.item() if run_loss is None else 0.98 * run_loss + 0.02 * loss.item()
        if (step + 1) % 100 == 0:
            el = time.time() - t0
            print(f"step {step + 1} loss {run_loss:.3f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{el / (step + 1 - step0):.3f}s/step", flush=True)
        if (step + 1) % a.eval_every == 0 or step + 1 == end:
            acc = evaluate(model, vs, T)
            rec = {"step": step + 1, "loss": run_loss, "time": time.time() - t0, "acc": acc}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print("  val " + " ".join(f"{kk}={v:.3f}" for kk, v in sorted(acc.items()) if "/" not in kk),
                  flush=True)
            T.save(model, os.path.join(out, "last.safetensors"), {"step": step + 1, "val": acc})
            if acc["all"] > best:
                best = acc["all"]
                T.save(model, os.path.join(out, "best.safetensors"), {"step": step + 1, "val": acc})
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step + 1, "best": best}, os.path.join(out, "last_state.pth"))
    for p in procs:
        p.terminate()
    print(f"{'done' if end == a.steps else f'stopped at step {end}'}, best val {best:.4f}")


if __name__ == "__main__":
    main()
