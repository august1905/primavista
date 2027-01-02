"""Reading a large page holds little memory at once, and the same numbers as
before: the network lets each feature map go once it is used (at most 280
bytes of tensors per pixel at its peak, it held 487), its masks are kept as
the uint8 it gives (a quarter of float32) and read as the same float32, a
system kept for a later revision drops its binary masks (made again the
same), a wide system's masks are resized a group of channels at a time, and
OpenBLAS starts one thread, not a buffer per core. On Windows a wide
four-staff system is read whole in a process capped at 1.3 GB of committed
memory (it needed 1.4 GB; now 0.9)."""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from primavista import detections
from primavista.backends import common

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "primavista" / "models" / "reader.safetensors"


def _reference_forward(self, x, feats=False):
    """ReaderNet.forward as it was before it let feature maps go early."""
    import torch
    import torch.nn.functional as F
    f1 = self.stem(x)
    f2 = self.stages[0](f1)
    f4 = self.stages[1](f2)
    f8 = self.stages[2](f4)
    f16 = self.stages[3](f8)
    f32 = self.stages[4](f16)
    d = self.up16(f32, f16)
    d = self.up8(d, f8)
    d = self.up4(d, f4)
    d2 = self.up2(d, f2)
    h = self.head(d2)
    heat = self.heat_out(h)
    reg = self.reg_out(h)
    m = F.interpolate(self.mask_up(d2), size=f1.shape[-2:], mode="bilinear", align_corners=False)
    mask = self.mask_head(torch.cat([m, f1], 1))
    if self.side_mask is not None:
        mask = mask + F.interpolate(self.side_mask(d2), size=f1.shape[-2:], mode="bilinear", align_corners=False)
    if feats:
        return heat, reg, mask, d2
    return heat, reg, mask


def _shipped_net():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    if not MODEL.exists():
        pytest.skip("shipped model primavista/models/reader.safetensors missing")
    from primavista import net
    return net.load(str(MODEL), threads=2)


def test_the_forward_gives_the_same_numbers_as_before_with_and_without_autograd():
    torch = pytest.importorskip("torch")
    from primavista import net
    model = _shipped_net()
    x = torch.rand(1, 1, 96, 160, generator=torch.Generator().manual_seed(0)).contiguous(
        memory_format=torch.channels_last)
    with torch.inference_mode():
        new, old = model(x, feats=True), _reference_forward(model, x, feats=True)
    assert all(torch.equal(a, b) for a, b in zip(new, old))
    # with autograd (training) the side mask is added out of place and gradients flow
    m = net.ReaderNet(model.n_classes, model.n_masks, model.config).train()
    y = torch.rand(2, 1, 64, 96, generator=torch.Generator().manual_seed(1), requires_grad=True)
    new = m(y, feats=True)
    old = _reference_forward(m, y, feats=True)
    assert all(torch.allclose(a, b) for a, b in zip(new, old))
    sum(t.float().square().mean() for t in new).backward()
    assert y.grad is not None and torch.isfinite(y.grad).all()


def _peak_tensor_bytes(fn):
    """Most bytes of tensors alive at once while fn runs (the profiler's
    record of every allocation and release, in order)."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as p:
        fn()
    ev = sorted((e.time_range.start, e.self_cpu_memory_usage) for e in p.events() if e.self_cpu_memory_usage)
    cur = peak = 0
    for _, b in ev:
        cur += b
        peak = max(peak, cur)
    return peak


def test_the_forward_holds_few_bytes_per_pixel_at_its_peak():
    torch = pytest.importorskip("torch")
    model = _shipped_net()
    H, W = 256, 512
    x = torch.rand(1, 1, H, W).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        new = _peak_tensor_bytes(lambda: model(x, feats=True)) / (H * W)
        old = _peak_tensor_bytes(lambda: _reference_forward(model, x, feats=True)) / (H * W)
    assert old > 450          # 487: every feature map lived to the end
    assert new <= 280, new    # 269


def test_network_masks_stay_uint8_and_read_as_the_same_floats():
    rng = np.random.default_rng(0)
    H, W = 40, 64
    u8 = {n: rng.integers(0, 256, (H, W), dtype=np.uint8) for n in ("stem", "beam", "text")}
    u8["stem"].flat[:256] = np.arange(256)                  # every value once
    img = rng.integers(0, 256, (H, W), dtype=np.uint8)
    d = detections.from_net({"objects": [], "masks": u8}, img)
    assert isinstance(d.masks, detections.NetMasks)
    assert all(d.masks.raw[n].dtype == np.uint8 and d.masks.raw[n].nbytes == H * W for n in u8)
    for n, a in u8.items():
        ref = a.astype(np.float32) / 255.0                  # what from_net gave before
        got = d.masks[n]
        assert got.dtype == np.float32 and np.array_equal(got, ref)
        assert np.array_equal(d.mask(n), ref)
        for thr in (0.5, 0.3, 0.25, 0.7):
            b = ref >= thr
            if n in detections.LINE_MASKS:                  # weak pixels on ink count too
                w = (ref >= 0.2) & ~b
                b = b | (w & d.ink())
            assert np.array_equal(d.binary(n, thr), b), (n, thr)
    # a mask set in its place is kept as given; slices keep uint8
    d.masks["text"] = np.ones((H, W), np.float32)
    assert d.masks["text"].dtype == np.float32
    rows = np.arange(H) % 2 == 0
    cut = detections.map_masks(d.masks, lambda m: m[rows])
    assert isinstance(cut, detections.NetMasks) and cut.raw["stem"].dtype == np.uint8
    assert np.array_equal(cut["beam"], (u8["beam"][rows].astype(np.float32) / 255.0))
    assert detections.map_masks({"a": np.zeros((4, 4), np.float32)}, lambda m: m[:2])["a"].shape == (2, 4)


def test_dropped_caches_are_made_again_the_same():
    rng = np.random.default_rng(1)
    u8 = {n: rng.integers(0, 256, (30, 50), dtype=np.uint8) for n in ("staff_line", "beam")}
    d = detections.from_net({"objects": [], "masks": u8}, rng.integers(0, 256, (30, 50), dtype=np.uint8))
    before = {(n, t): d.binary(n, t).copy() for n in u8 for t in (0.3, 0.5)}
    ink = d.ink().copy()
    d.drop_caches()
    assert d._bin == {} and d._ink is None
    assert all(np.array_equal(d.binary(n, t), b) for (n, t), b in before.items())
    assert np.array_equal(d.ink(), ink)


@pytest.mark.parametrize("C", [1, 3, 4, 7, 16])
def test_masks_resized_a_group_at_a_time_are_the_same(C):
    rng = np.random.default_rng(C)
    a = rng.integers(0, 256, (37, 53, C), dtype=np.uint8)
    for size in ((90, 70), (40, 30)):
        whole = common.resize_channels(a, size, cv2.INTER_LINEAR)
        got = common.resize_split(a, size, cv2.INTER_LINEAR)
        assert len(got) == C and all(np.array_equal(g, whole[:, :, i]) for i, g in enumerate(got))
    try:
        from primavista import net
    except ImportError:
        return
    got = net.resize_split(a, (90, 70), cv2.INTER_LINEAR)
    whole = net.resize_channels(a, (90, 70), cv2.INTER_LINEAR)
    assert all(np.array_equal(g, whole[:, :, i]) for i, g in enumerate(got))


def _quartet_system(width=2800, il=20):
    """A wide system of four staves (the size of a string quartet's at the
    reader's 20 px interline): staff lines, heads and stems."""
    top, gap = int(8.5 * il), 8 * il
    h = top + 4 * (4 * il) + 3 * gap + int(6.5 * il)
    img = np.full((h, width), 255, np.uint8)
    for s in range(4):
        y0 = top + s * (4 * il + gap)
        for k in range(5):
            cv2.line(img, (30, y0 + k * il), (width - 30, y0 + k * il), 0, 2)
        for i, x in enumerate(range(150, width - 100, 90)):
            y = y0 + (i % 9) * il // 2
            cv2.ellipse(img, (x, y), (11, 8), -20, 0, 360, 0, -1)
            cv2.line(img, (x + 10, y), (x + 10, y - 70), 0, 2)
    return img


CHILD = r"""
import sys
sys.path.insert(0, sys.argv[1])
from primavista.service import workers
workers._cap_memory(int(sys.argv[3]))
import tempfile
from primavista import reader
out = reader.read_images([sys.argv[2]], tempfile.mkdtemp(), log=lambda *_: None, state={},
                         model=reader.load_model(backend="torch", log=lambda *_: None))
print("read" if list(out.values())[0] else "failed")
"""


@pytest.mark.skipif(sys.platform != "win32", reason="committed-memory cap: a Windows job object")
def test_a_wide_four_staff_system_reads_whole_under_a_memory_cap(tmp_path):
    pytest.importorskip("torch")
    if not MODEL.exists():
        pytest.skip("shipped model missing")
    p = tmp_path / "system.png"
    cv2.imwrite(str(p), _quartet_system())
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", PRIMAVISTA_THREADS="2")
    out = subprocess.run([sys.executable, "-c", CHILD, str(ROOT), str(p), "1300"], capture_output=True, text=True,
                         timeout=300, env=env)
    assert out.returncode == 0 and out.stdout.strip().endswith("read"), out.stdout[-2000:] + out.stderr[-2000:]


BLAS = r"""
import os, sys
sys.path.insert(0, sys.argv[1])
import primavista.cli                      # the command line's module does not load NumPy
assert "numpy" not in sys.modules
from primavista.threads import cap_blas
first = cap_blas()
import numpy
print(first, cap_blas(), os.environ["OPENBLAS_NUM_THREADS"], os.environ["MIMALLOC_PURGE_DELAY"])
"""


def test_blas_threads_are_capped_before_numpy_loads_unless_chosen():
    env = {k: v for k, v in os.environ.items() if k not in ("OPENBLAS_NUM_THREADS", "MIMALLOC_PURGE_DELAY")}
    out = subprocess.run([sys.executable, "-c", BLAS, str(ROOT)], capture_output=True, text=True, env=env,
                         timeout=120)
    assert out.stdout.split() == ["True", "False", "1", "0"], out.stdout + out.stderr
    out = subprocess.run([sys.executable, "-c", BLAS, str(ROOT)], capture_output=True, text=True,
                         env=dict(env, OPENBLAS_NUM_THREADS="4", MIMALLOC_PURGE_DELAY="10"), timeout=120)
    assert out.stdout.split() == ["True", "False", "4", "10"], out.stdout + out.stderr
