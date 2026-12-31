"""The sequence reader's trainer (train/seq_train.py): the ImageNet ConvNeXt
encoder start, data subsets, benchmark exclusions and the out-of-memory
fallback, on the CPU."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "train"), os.path.dirname(HERE)]

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
F = torch.nn.functional

import seq_train as S  # noqa: E402
from primavista.seq.model import CONFIGS, SeqReader  # noqa: E402


def _fake_convnext(depths=(3, 3, 9), dims=(96, 192, 384), seed=0):
    """A state dict with torchvision's convnext_tiny names and shapes (stages 1-3), random values."""
    g = torch.Generator().manual_seed(seed)

    def r(*shape, s=0.1):
        return torch.randn(*shape, generator=g) * s
    sd = {"features.0.0.weight": r(dims[0], 3, 4, 4), "features.0.0.bias": r(dims[0]),
          "features.0.1.weight": 1 + r(dims[0]), "features.0.1.bias": r(dims[0])}
    for i, (c, d) in enumerate(zip(dims, depths)):
        f = 1 + 2 * i
        if i:
            sd[f"features.{f - 1}.0.weight"] = 1 + r(dims[i - 1])
            sd[f"features.{f - 1}.0.bias"] = r(dims[i - 1])
            sd[f"features.{f - 1}.1.weight"] = r(c, dims[i - 1], 2, 2)
            sd[f"features.{f - 1}.1.bias"] = r(c)
        for j in range(d):
            k = f"features.{f}.{j}."
            sd.update({k + "layer_scale": r(c, 1, 1, s=0.5), k + "block.0.weight": r(c, 1, 7, 7),
                       k + "block.0.bias": r(c), k + "block.2.weight": 1 + r(c), k + "block.2.bias": r(c),
                       k + "block.3.weight": r(4 * c, c), k + "block.3.bias": r(4 * c),
                       k + "block.5.weight": r(c, 4 * c), k + "block.5.bias": r(c)})
    return sd


def _ln2d(x, w, b):
    return F.layer_norm(x.permute(0, 2, 3, 1), (x.shape[1],), w, b, 1e-6).permute(0, 3, 1, 2)


def _reference(sd, rgb, depths):
    """torchvision's ConvNeXt forward (features[0:6]), written out."""
    x = F.conv2d(rgb, sd["features.0.0.weight"], sd["features.0.0.bias"], stride=4)
    x = _ln2d(x, sd["features.0.1.weight"], sd["features.0.1.bias"])
    for i, d in enumerate(depths):
        f = 1 + 2 * i
        if i:
            x = _ln2d(x, sd[f"features.{f - 1}.0.weight"], sd[f"features.{f - 1}.0.bias"])
            x = F.conv2d(x, sd[f"features.{f - 1}.1.weight"], sd[f"features.{f - 1}.1.bias"], stride=2)
        for j in range(d):
            k = f"features.{f}.{j}."
            y = F.conv2d(x, sd[k + "block.0.weight"], sd[k + "block.0.bias"], padding=3, groups=x.shape[1])
            y = y.permute(0, 2, 3, 1)
            y = F.layer_norm(y, (y.shape[-1],), sd[k + "block.2.weight"], sd[k + "block.2.bias"], 1e-6)
            y = F.linear(F.gelu(F.linear(y, sd[k + "block.3.weight"], sd[k + "block.3.bias"])),
                         sd[k + "block.5.weight"], sd[k + "block.5.bias"])
            x = x + sd[k + "layer_scale"] * y.permute(0, 3, 1, 2)
    return x


def test_convnext_start_reproduces_the_imagenet_trunk(tmp_path):
    """--pretrained: on a grey image the encoder's stem and stages compute what
    torchvision's ConvNeXt computes on the same image in three normalised
    channels; a smaller config takes the first blocks of each stage."""
    for name in ("small_ct", "pilot_ct"):
        cfg = CONFIGS[name]
        sd = _fake_convnext()
        path = tmp_path / "convnext.pth"
        torch.save(sd, path)
        model = SeqReader(cfg).eval()
        n = S.init_convnext(model, str(path))
        assert n == 4 + 4 * (len(cfg.depths) - 1) + 9 * sum(cfg.depths)
        gray = torch.rand(1, 1, 64, 96, generator=torch.Generator().manual_seed(1))
        mean = torch.tensor(S.IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(S.IMAGENET_STD).view(1, 3, 1, 1)
        ref = _reference(sd, (gray.expand(1, 3, 64, 96) - mean) / std, cfg.depths)
        enc = model.enc
        with torch.no_grad():
            x = enc.stem(gray)
            for i, st in enumerate(enc.stages):
                x = st(enc.downs[i - 1](x) if i else x)
        assert torch.allclose(x, ref, atol=1e-4, rtol=1e-4)


def test_subset_takes_the_first_shards_of_each_folder():
    shards = [f"a/{k:03d}.tar" for k in range(8)] + [f"b/{k:03d}.tar" for k in range(3)]
    got = S.subset(shards, 0.25)
    assert got == ["a/000.tar", "a/001.tar", "b/000.tar"]
    assert S.subset(shards, 1.0) == shards


def _crop(h=600, w=300, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 255, np.uint8)
    for k in range(5):
        img[200 + 20 * k, 20:w - 20] = 0
    for x in rng.integers(40, w - 40, 4):
        cv2.ellipse(img, (int(x), 230), (11, 8), -20, 0, 360, 0, -1)
    return img


PITCHES = ["C4", "D4", "E4", "F4"]


def _shards(tmp_path):
    import seq_data as D
    for split in ("train", "val"):
        w = D.ShardWriter(str(tmp_path / split), per_shard=2)
        for k, p in enumerate(PITCHES):
            ok, png = cv2.imencode(".png", _crop(seed=k))
            meta = {"tokens": f"measure {p} voice:1 quarter staff:1", "source": "pdmx", "id": f"{split}{k}"}
            w.add(f"{split}{k}", meta, png.tobytes())
        w.close()


def test_excluded_scores_never_reach_training(tmp_path, monkeypatch):
    """Scores on the benchmark exclusion list are skipped, also in shards
    rendered before the list existed, in training and in validation."""
    import itertools
    import seq_data as D
    from primavista.seq import tokens as T
    _shards(tmp_path)
    monkeypatch.setattr(D, "excluded", lambda: {("pdmx", "train1"), ("pdmx", "train2")})
    ds = S.ShardStream([str(tmp_path / "train")], CONFIGS["tiny"], buffer=1, augment=False)
    got = {T.decode(list(ids))[1] for _, ids in itertools.islice(iter(ds), 12)}
    assert got == {"C4", "F4"}
    vals = S.val_set(sorted(str(p) for p in (tmp_path / "train").glob("*.tar")), CONFIGS["tiny"], 10)
    assert sorted(v[1][1] for v in vals) == ["C4", "F4"]


def _train_argv(tmp_path, run):
    return ["seq_train.py", "--run", str(run), "--config", "tiny", "--train", str(tmp_path / "train"),
            "--val", str(tmp_path / "val"), "--steps", "3", "--batch", "2", "--workers", "0", "--buffer", "1",
            "--warmup", "1", "--eval-every", "100", "--save-every", "100", "--val-n", "2", "--device", "cpu",
            "--aug", "cpu"]


def test_a_step_out_of_memory_is_redone_in_pieces(tmp_path, monkeypatch, capsys):
    """When the GPU's caching allocator runs out of memory the step is redone
    with the batch in smaller pieces (same effective batch) and training goes on."""
    _shards(tmp_path)
    fwd = SeqReader.forward
    state = {"raised": False}

    def forward(self, img, tok, mask=None):
        if img.shape[0] > 1 and not state["raised"]:
            state["raised"] = True
            raise torch.cuda.OutOfMemoryError("test")
        return fwd(self, img, tok, mask)
    monkeypatch.setattr(SeqReader, "forward", forward)
    run = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", _train_argv(tmp_path, run))
    S.main()
    out = capsys.readouterr().out
    assert "2 pieces per batch" in out
    assert torch.load(run / "last.pt", weights_only=False)["step"] == 3


def test_a_cudnn_out_of_memory_restarts_with_more_pieces(tmp_path, monkeypatch):
    """cuDNN / cuBLAS running out (AcceleratorError: 'CUDA error: out of memory')
    leaves a CUDA context that may not recover: the trainer stops with exit 4
    and its rerun takes the batch in more pieces (pieces.txt)."""
    _shards(tmp_path)
    fwd = SeqReader.forward
    sizes = []

    def forward(self, img, tok, mask=None):
        sizes.append(img.shape[0])
        if img.shape[0] > 1:
            raise RuntimeError("CUDA error: out of memory")
        return fwd(self, img, tok, mask)

    def restart(msg):
        raise SystemExit(4)
    monkeypatch.setattr(SeqReader, "forward", forward)
    monkeypatch.setattr(S, "restart_for_memory", restart)
    run = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", _train_argv(tmp_path, run))
    with pytest.raises(SystemExit):
        S.main()
    assert (run / "pieces.txt").read_text().strip() == "2"
    sizes.clear()
    S.main()                                   # the rerun: pieces of one system, no error
    assert sizes and set(sizes) == {1}
    assert torch.load(run / "last.pt", weights_only=False)["step"] == 3


class _EvalModel:
    """Greedy decoding that runs out of memory on batches above two systems."""
    cfg = type("cfg", (), {"height": 64})

    def __init__(self, err):
        self.err, self.batches = err, []

    def eval(self):
        pass

    def train(self):
        pass

    def greedy(self, img, mask=None, max_len=None):
        if img.shape[0] > 2:
            raise self.err
        self.batches.append(img.shape[0])
        return [([], 0.0)] * img.shape[0]


def test_evaluation_out_of_memory_goes_on_in_smaller_batches():
    vals = [(np.ones((32, 48), np.float32), [], "clean")] * 7
    m = _EvalModel(torch.cuda.OutOfMemoryError("test"))
    r = S.evaluate(m, vals, torch.device("cpu"), bs=8)
    assert m.batches == [2, 2, 2, 1] and r["exact"] == 1.0
    # cuDNN's kind goes up to the caller (which restarts with eval_bs.txt halved)
    with pytest.raises(RuntimeError, match="out of memory"):
        S.evaluate(_EvalModel(RuntimeError("CUDA error: out of memory")), vals, torch.device("cpu"), bs=8)
    assert S.is_oom(RuntimeError("CUDA error: out of memory"))
    assert not S.is_oom(RuntimeError("CUDA error: device-side assert triggered"))


def test_memory_plan_from_measured_peaks():
    """Checkpointing and the micro-batch come from measured peaks (GB at micro-
    batches 2 and 4, the laptop's 8 GB GPU), not from trial and retry."""
    pilot = {False: (1.83, 3.38), True: (0.68, 1.07)}       # pilot_ct, measured at the widest input
    base = {False: (3.00, 5.17), True: (1.31, 1.76)}        # base_ct
    assert S.plan_from_peaks(16, pilot, 0.18, 6.0)[:2] == (False, 4)     # no recomputation at 4 x 4
    assert S.plan_from_peaks(16, base, 0.44, 6.0)[:2] == (False, 2)
    assert S.plan_from_peaks(16, {False: (0.5, 0.8)}, 0.1, 6.0)[:2] == (False, 16)
    big = {False: (4.0, 7.0), True: (1.08, 1.53)}           # without: not even 2 fit; with: 8
    assert S.plan_from_peaks(16, big, 0.44, 6.0)[:2] == (True, 8)
    assert S.plan_from_peaks(16, {False: (9.0, 12.0)}, 0.1, 6.0) is None


def test_job_ram_leaves_out_gpu_memory(monkeypatch):
    """On Windows the driver charges a process's GPU memory to its private
    bytes; the RAM guard counts host RAM only (private bytes less the GPU's)."""
    psutil = pytest.importorskip("psutil")
    import collections
    import torch
    G = 2 ** 30
    Mem = collections.namedtuple("Mem", "rss private")

    class Proc:
        def __init__(self, private):
            self.private = private

        def memory_info(self):
            return Mem(rss=G, private=self.private)

        def children(self, recursive=False):
            return [Proc(1 * G), Proc(1 * G)] if self.private > 5 * G else []

    monkeypatch.setattr(psutil, "Process", lambda: Proc(10 * G))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=0: 5 * G)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=0: (1.8 * G, 8 * G))   # 6.2 GB in use
    m = S.job_memory()
    assert m["private_gb"] == pytest.approx(12.0) and m["gpu_gb"] == pytest.approx(6.2)
    assert m["ram_gb"] == pytest.approx(5.8)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=0: (0.5 * G, 8 * G))    # a game holds the rest
    assert S.job_memory()["gpu_gb"] == pytest.approx(6.5)                             # at most 1.5 over ours


def test_activation_checkpointing_gives_the_same_gradients():
    import torch
    torch.manual_seed(0)
    m = SeqReader(CONFIGS["tiny"]).train()
    img = torch.rand(2, 1, m.cfg.height, 96)
    tok = torch.randint(5, 40, (2, 12))
    grads = []
    for ck in (False, True):
        m.set_grad_ckpt(ck)
        m.zero_grad()
        torch.manual_seed(1)
        m(img, tok[:, :-1]).float().pow(2).mean().backward()
        grads.append([p.grad.clone() for p in m.parameters() if p.grad is not None])
    assert len(grads[0]) == len(grads[1]) > 0
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-6)


def test_degradation_prefetcher_hands_batches_over_in_order():
    """AugPrefetcher degrades the next batch in a background thread; batches come
    out in order, the end of the data and errors reach the training loop."""
    import torch
    seen = []

    def aug(u8, sizes):
        seen.append(int(u8[0, 0, 0]))
        return u8.float()[:, None], torch.zeros(len(sizes), 1, 1, dtype=torch.bool)
    batches = [(torch.full((2, 3, 4), k, dtype=torch.uint8), torch.tensor([[3, 4], [3, 4]]),
                torch.ones(2, 5, dtype=torch.long)) for k in range(3)]
    pf = S.AugPrefetcher(iter(batches), aug, torch.device("cpu"), max_len=100)
    got = [int(pf.get()[0][0, 0, 0, 0]) for _ in range(3)]
    assert got == [0, 1, 2] and seen == [0, 1, 2]
    with pytest.raises(StopIteration):
        pf.get()


def test_replan_file_saves_and_exits_for_a_rerun(tmp_path, monkeypatch):
    """A file REPLAN in the run folder (written by the ladder when the GPU it
    shared with a reading is whole again) makes the run save its step and exit
    with code 5; the rerun continues from there and the file is gone."""
    _shards(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    (run / "REPLAN").write_text("")
    monkeypatch.setattr(sys, "argv", _train_argv(tmp_path, run))
    with pytest.raises(SystemExit) as e:
        S.main()
    assert e.value.code == 5
    assert not (run / "REPLAN").exists()
    assert torch.load(run / "last.pt", weights_only=False)["step"] == 1
    S.main()
    assert torch.load(run / "last.pt", weights_only=False)["step"] == 3
