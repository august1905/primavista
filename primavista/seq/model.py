"""The sequence reader network: a convolutional encoder over the system image
and a transformer decoder that writes LMX tokens (primavista/seq/tokens.py).

    m = SeqReader(CONFIGS["pilot"])
    logits = m(images, tokens_in)            # teacher forcing: (B, T, V)
    seqs = m.generate(images, beam=4)        # [[(token ids, log-prob), ...] per image]

Encoder: ConvNeXt-style stages (depthwise 7x7, inverted bottleneck, LayerNorm),
stride 16 overall, then a few transformer layers over the flattened map with
2D sine positions, so every position sees the whole line (key signature,
meter, long beams). Decoder: pre-norm transformer with cached self-attention
for fast decoding; cross-attention to the encoder map.

Input: float tensor (B, 1, H, W), ink dark (0) on paper (1), H and W multiples
of 16; `mask` (B, H/16, W/16) True where the map covers padding.
"""
import math
from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .tokens import BOS, EOS, PAD, VOCAB


@dataclass
class Config:
    dims: tuple = (64, 128, 256)          # CNN widths at strides 4, 8, 16
    depths: tuple = (2, 2, 8)
    d_model: int = 384
    enc_layers: int = 2                   # transformer layers over the image map
    dec_layers: int = 6
    heads: int = 8
    ff_mult: int = 4
    max_len: int = 1024
    dropout: float = 0.1
    drop_path: float = 0.1
    vocab: int = field(default=len(VOCAB))
    scale: float = 0.5                    # input px per canonical px (canonical = 20 px per staff space)
    height: int = 320                     # padded input height

    def to_dict(self):
        d = asdict(self)
        d["dims"], d["depths"] = list(self.dims), list(self.depths)
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["dims"], d["depths"] = tuple(d["dims"]), tuple(d["depths"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


CONFIGS = {
    # ~2M: proves the loop on a CPU
    "tiny": Config(dims=(32, 64, 128), depths=(1, 1, 3), d_model=192, enc_layers=1, dec_layers=3, heads=4,
                   scale=0.35, height=224, drop_path=0.0),
    # ~10M: CPU pilot (hours on a laptop CPU)
    "small": Config(dims=(48, 96, 192), depths=(2, 2, 6), d_model=256, enc_layers=2, dec_layers=4, heads=8,
                    scale=0.4, height=256),
    # ~24M: laptop-GPU pilot
    "pilot": Config(),
    # The scaling ladder (~11M / ~24M / ~59M): the encoder is ConvNeXt-tiny's first
    # three stages, 96-192-384 wide, so torchvision's ImageNet weights fit it
    # (train/seq_train.py --pretrained; small_ct takes the first blocks of each stage)
    "small_ct": Config(dims=(96, 192, 384), depths=(2, 2, 4), d_model=256, enc_layers=1, dec_layers=4, heads=8),
    "pilot_ct": Config(dims=(96, 192, 384), depths=(3, 3, 9), d_model=320, enc_layers=1, dec_layers=6, heads=8),
    "base_ct": Config(dims=(96, 192, 384), depths=(3, 3, 9), d_model=512, enc_layers=4, dec_layers=8, heads=8,
                      drop_path=0.15),
    # ~100M: rented main run
    "main": Config(dims=(96, 192, 384), depths=(3, 3, 12), d_model=640, enc_layers=4, dec_layers=10, heads=10,
                   scale=0.5, height=352, drop_path=0.15),
}


# ------------------------------------------------------------------ encoder
class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(c))
        self.b = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (x.shape[-1],), self.w, self.b, self.eps)
        return x.permute(0, 3, 1, 2)


class Block(nn.Module):
    """ConvNeXt block: dw 7x7 -> LN -> 4x MLP -> layer scale -> drop path."""

    def __init__(self, c, drop_path=0.0):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.ln = nn.LayerNorm(c, eps=1e-6)
        self.pw1 = nn.Linear(c, 4 * c)
        self.pw2 = nn.Linear(4 * c, c)
        self.gamma = nn.Parameter(1e-6 * torch.ones(c))
        self.dp = drop_path

    def forward(self, x):
        y = self.dw(x).permute(0, 2, 3, 1)
        y = self.pw2(F.gelu(self.pw1(self.ln(y)))) * self.gamma
        y = y.permute(0, 3, 1, 2)
        if self.training and self.dp > 0:
            keep = torch.rand(x.shape[0], 1, 1, 1, device=x.device) >= self.dp
            y = y * keep / (1 - self.dp)
        return x + y


def sine_2d(h, w, d, device):
    """2D sine positions (d/2 channels for y, d/2 for x) -> (h*w, d)."""
    dq = d // 4
    om = 1.0 / (10000 ** (torch.arange(dq, device=device, dtype=torch.float32) / dq))
    y = torch.arange(h, device=device, dtype=torch.float32)[:, None] * om[None]
    x = torch.arange(w, device=device, dtype=torch.float32)[:, None] * om[None]
    py = torch.cat([y.sin(), y.cos()], 1)[:, None, :].expand(h, w, 2 * dq)
    px = torch.cat([x.sin(), x.cos()], 1)[None, :, :].expand(h, w, 2 * dq)
    pe = torch.cat([py, px], -1).reshape(h * w, 4 * dq)
    if pe.shape[1] < d:
        pe = F.pad(pe, (0, d - pe.shape[1]))
    return pe


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c0 = cfg.dims[0]
        self.stem = nn.Sequential(nn.Conv2d(1, c0, 4, stride=4), LayerNorm2d(c0))
        n = sum(cfg.depths)
        rates = [cfg.drop_path * i / max(1, n - 1) for i in range(n)]
        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        k = 0
        for i, (c, d) in enumerate(zip(cfg.dims, cfg.depths)):
            if i > 0:
                self.downs.append(nn.Sequential(LayerNorm2d(cfg.dims[i - 1]), nn.Conv2d(cfg.dims[i - 1], c, 2, 2)))
            self.stages.append(nn.Sequential(*[Block(c, rates[k + j]) for j in range(d)]))
            k += d
        self.proj = nn.Sequential(nn.LayerNorm(cfg.dims[-1]), nn.Linear(cfg.dims[-1], cfg.d_model))
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.heads, cfg.ff_mult * cfg.d_model, cfg.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, cfg.enc_layers, enable_nested_tensor=False) if cfg.enc_layers else None
        self.norm = nn.LayerNorm(cfg.d_model)
        self.d = cfg.d_model
        self.grad_ckpt = False      # training: recompute each block in the backward pass (memory)

    def forward(self, x, mask=None):
        """x (B, 1, H, W) -> memory (B, h*w, d), key padding mask (B, h*w)."""
        ck = self.grad_ckpt and self.training and torch.is_grad_enabled()
        if self.downs and self.downs[0][1].weight.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)     # see SeqReader.channels_last
        x = self.stem(x)
        for i, st in enumerate(self.stages):
            if i > 0:
                x = self.downs[i - 1](x)
            if ck:
                for blk in st:
                    x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = st(x)
        B, C, h, w = x.shape
        x = self.proj(x.flatten(2).transpose(1, 2))
        x = x + sine_2d(h, w, self.d, x.device).to(x.dtype)[None]
        kpm = None
        if mask is not None:
            kpm = mask[:, :h, :w].reshape(B, h * w)
        if self.tf is not None and ck:
            for layer in self.tf.layers:
                x = checkpoint(layer, x, None, kpm, use_reentrant=False)
        elif self.tf is not None:
            x = self.tf(x, src_key_padding_mask=kpm)
        return self.norm(x), kpm


# ------------------------------------------------------------------ decoder
class DecLayer(nn.Module):
    def __init__(self, d, heads, ff, p):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o1 = nn.Linear(d, d)
        self.q2 = nn.Linear(d, d)
        self.kv2 = nn.Linear(d, 2 * d)
        self.o2 = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(p), nn.Linear(ff, d))
        self.drop = nn.Dropout(p)
        self.p = p

    def _split(self, x):
        B, T, D = x.shape
        return x.view(B, T, self.h, D // self.h).transpose(1, 2)

    def _merge(self, x):
        B, H, T, E = x.shape
        return x.transpose(1, 2).reshape(B, T, H * E)

    def cross_kv(self, mem):
        k, v = self.kv2(mem).chunk(2, -1)
        return self._split(k), self._split(v)

    def forward(self, x, ckv, mem_mask=None, cache=None):
        """x (B, T, d). cache: dict with 'k','v' of past positions (decoding);
        when given, x holds only the new position(s) and attention is to past+new."""
        dp = self.p if self.training else 0.0
        q, k, v = self.qkv(self.ln1(x)).chunk(3, -1)
        q, k, v = self._split(q), self._split(k), self._split(v)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
            a = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, is_causal=False)
        else:
            a = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, is_causal=True)
        x = x + self.drop(self.o1(self._merge(a)))
        q2 = self._split(self.q2(self.ln2(x)))
        am = None
        if mem_mask is not None:
            am = ~mem_mask[:, None, None, :]          # True = attend
        a = F.scaled_dot_product_attention(q2, ckv[0], ckv[1], attn_mask=am, dropout_p=dp)
        x = x + self.drop(self.o2(self._merge(a)))
        return x + self.drop(self.ff(self.ln3(x)))


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len + 2, cfg.d_model)
        self.layers = nn.ModuleList([DecLayer(cfg.d_model, cfg.heads, cfg.ff_mult * cfg.d_model, cfg.dropout)
                                     for _ in range(cfg.dec_layers)])
        self.ln = nn.LayerNorm(cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
        self.out.weight = self.emb.weight           # tied
        self.scale = math.sqrt(cfg.d_model)
        self.grad_ckpt = False

    def forward(self, tok, mem, mem_mask=None, caches=None, ckvs=None, start=0):
        T = tok.shape[1]
        pos = torch.arange(start, start + T, device=tok.device)
        x = self.emb(tok) * self.scale + self.pos(pos)[None]
        if ckvs is None:
            ckvs = [layer.cross_kv(mem) for layer in self.layers]
        ck = self.grad_ckpt and self.training and torch.is_grad_enabled() and caches is None
        for i, layer in enumerate(self.layers):
            if ck:
                x = checkpoint(layer, x, ckvs[i], mem_mask, use_reentrant=False)
            else:
                x = layer(x, ckvs[i], mem_mask, None if caches is None else caches[i])
        return self.out(self.ln(x))


class SeqReader(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or Config()
        self.enc = Encoder(self.cfg)
        self.dec = Decoder(self.cfg)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, img, tok_in, mask=None):
        mem, kpm = self.enc(img, mask)
        return self.dec(tok_in, mem, kpm)

    def set_grad_ckpt(self, on=True):
        """Activation checkpointing for training (encoder blocks and layers,
        decoder layers): about a third more compute, a fraction of the memory."""
        self.enc.grad_ckpt = self.dec.grad_ckpt = bool(on)
        return self

    def channels_last(self):
        """Keep the encoder's feature maps channels-last (NHWC): the blocks'
        LayerNorm and MLP work on channel-last views anyway, so the permutes
        become free instead of copies, and cuDNN's depthwise convolutions run
        on NHWC. Same results; checkpoints are saved contiguous."""
        return self.to(memory_format=torch.channels_last)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    # -------------------------------------------------------------- decoding
    @torch.no_grad()
    def generate(self, img, mask=None, beam=1, max_len=None, len_penalty=0.6, allowed=None, bias=None):
        """Beam search per image. Returns, per image, a list of up to `beam`
        (token id list without BOS/EOS, sum log-prob, finished) best first.
        `allowed`: optional callable(prefix ids) -> bool mask over the
        vocabulary (constrained decoding; used by the fusion). `bias`: optional
        callable(prefix ids) -> additive log-prob vector or None (soft
        constraints, e.g. constrain.bar_closing_bias)."""
        self.eval()
        max_len = max_len or self.cfg.max_len
        mem, kpm = self.enc(img, mask)
        out = []
        for b in range(img.shape[0]):
            m = mem[b:b + 1]
            mm = None if kpm is None else kpm[b:b + 1]
            out.append(self._beam(m, mm, beam, max_len, len_penalty, allowed, bias))
        return out

    @torch.no_grad()
    def greedy(self, img, mask=None, max_len=None):
        """Batched greedy decoding: per image (token ids, sum log-prob)."""
        self.eval()
        max_len = max_len or self.cfg.max_len
        mem, kpm = self.enc(img, mask)
        B = img.shape[0]
        ckv = [layer.cross_kv(mem) for layer in self.dec.layers]
        caches = [{} for _ in self.dec.layers]
        last = torch.full((B, 1), BOS, dtype=torch.long, device=img.device)
        seqs = torch.zeros((B, 0), dtype=torch.long, device=img.device)
        lp = torch.zeros(B, device=img.device)
        done = torch.zeros(B, dtype=torch.bool, device=img.device)
        for t in range(max_len):
            logits = self.dec(last, None, kpm, caches=caches, ckvs=ckv, start=t)[:, -1].float()
            logits[:, PAD] = -1e9
            logits[:, BOS] = -1e9
            l = F.log_softmax(logits, -1)
            nxt = l.argmax(-1)
            lp += torch.where(done, torch.zeros_like(lp), l.gather(1, nxt[:, None])[:, 0])
            nxt = torch.where(done, torch.full_like(nxt, EOS), nxt)
            seqs = torch.cat([seqs, nxt[:, None]], 1)
            done |= nxt == EOS
            if bool(done.all()):
                break
            last = nxt[:, None]
        out = []
        for b in range(B):
            s = seqs[b].tolist()
            out.append((s[:s.index(EOS)] if EOS in s else s, float(lp[b])))
        return out

    def _beam(self, mem, mem_mask, K, max_len, alpha, allowed, bias=None):
        dev = mem.device
        ckv1 = [layer.cross_kv(mem) for layer in self.dec.layers]
        beams = [([], 0.0)]
        caches = [{} for _ in self.dec.layers]
        finished = []
        last = torch.tensor([[BOS]], device=dev)
        ckv = ckv1
        for t in range(max_len):
            n = len(beams)
            logits = self.dec(last, None, mem_mask if mem_mask is None else mem_mask.expand(n, -1),
                              caches=caches, ckvs=ckv, start=t)[:, -1].float()
            logp = F.log_softmax(logits, -1)
            logp[:, PAD] = -1e9
            logp[:, BOS] = -1e9
            if allowed is not None:
                for i, (seq, _) in enumerate(beams):
                    ok = allowed(seq)
                    if ok is not None:
                        logp[i, ~ok.to(dev)] = -1e9
            if bias is not None:
                for i, (seq, _) in enumerate(beams):
                    b = bias(seq)
                    if b is not None:
                        logp[i] += b.to(dev)
            scores = torch.tensor([s for _, s in beams], device=dev)[:, None] + logp
            flat = scores.view(-1)
            top = torch.topk(flat, min(flat.numel(), 2 * K))
            new, src = [], []
            V = logp.shape[1]
            for val, idx in zip(top.values.tolist(), top.indices.tolist()):
                bi, tok = divmod(idx, V)
                seq = beams[bi][0] + [tok]
                if tok == EOS:
                    lp = ((5 + len(seq)) / 6) ** alpha
                    finished.append((seq[:-1], val, val / lp, True))
                else:
                    new.append((seq, val))
                    src.append(bi)
                if len(new) >= K:
                    break
            if len(finished) >= K and finished and new:
                best_open = max(s / (((5 + len(q)) / 6) ** alpha) for q, s in new)
                if max(f[2] for f in finished) > best_open:
                    break
            if not new:
                break
            beams = new
            idx = torch.tensor(src, device=dev)
            for c in caches:
                c["k"], c["v"] = c["k"][idx], c["v"][idx]
            if ckv[0][0].shape[0] != len(beams):
                ckv = [(k.expand(len(beams), -1, -1, -1), v.expand(len(beams), -1, -1, -1)) for k, v in ckv1]
            last = torch.tensor([[s[-1]] for s, _ in beams], device=dev)
        for seq, s in beams:
            finished.append((seq, s, s / (((5 + len(seq)) / 6) ** alpha), False))
        finished.sort(key=lambda f: -f[2])
        return [(f[0], f[1], f[3]) for f in finished[:K]]

    @torch.no_grad()
    def score(self, img, seqs, mask=None):
        """Log-probability of given token id sequences (without BOS/EOS) for
        one image: [(total log-prob, per-token log-probs)]. Used to rescore
        the detector's reading with the sequence model (fusion)."""
        self.eval()
        mem, kpm = self.enc(img, mask)
        out = []
        for s in seqs:
            ids = torch.tensor([[BOS] + list(s) + [EOS]], device=img.device)
            logits = self.dec(ids[:, :-1], mem, kpm).float()
            lp = F.log_softmax(logits, -1).gather(-1, ids[:, 1:, None])[0, :, 0]
            out.append((float(lp.sum()), lp.tolist()))
        return out


def save(model, path, extra=None):
    from safetensors.torch import save_file
    import json
    meta = {"config": json.dumps(model.cfg.to_dict()), "vocab": json.dumps(VOCAB)}
    if extra:
        meta.update({k: json.dumps(v) for k, v in extra.items()})
    save_file({k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()
               if not k.endswith("out.weight")}, path, metadata=meta)


def load(path, device="cpu"):
    import json
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(path, "pt") as f:
        meta = f.metadata()
    cfg = Config.from_dict(json.loads(meta["config"]))
    vocab = json.loads(meta["vocab"])
    if vocab != VOCAB:
        raise ValueError("token vocabulary differs from this version of primavista.seq.tokens")
    m = SeqReader(cfg)
    sd = load_file(path, device=str(device))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if unexpected or [k for k in missing if not k.endswith("out.weight")]:
        raise ValueError(f"checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    return m.to(device).eval()
