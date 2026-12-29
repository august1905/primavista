"""The torch-free backend (ONNX Runtime) gives what PyTorch gives: the shared
NumPy steps equal net.py's, an exported model agrees with its checkpoint,
the shipped ONNX model was made from the shipped checkpoint, the backend is
chosen as documented, and a whole read runs with no torch at all."""
import os
import subprocess
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest

from primavista import backends
from primavista.backends import common

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "primavista" / "models"
CKPT, ONNX = MODELS / "reader.safetensors", MODELS / "reader.onnx"


def _need(*mods):
    for m in mods:
        pytest.importorskip(m)


def _chunk(width=1400, il=20):
    top, gap = int(8.5 * il), 7 * il
    h = top + 4 * il + gap + 4 * il + int(6.5 * il)
    img = np.full((h, width), 255, np.uint8)
    for y0 in (top, top + 4 * il + gap):
        for k in range(5):
            cv2.line(img, (30, y0 + k * il), (width - 30, y0 + k * il), 0, 2)
        for i, x in enumerate(range(150, width - 100, 90)):
            y = y0 + (i % 9) * il // 2
            cv2.ellipse(img, (x, y), (11, 8), -20, 0, 360, 0, -1)
            cv2.line(img, (x + 10, y), (x + 10, y - 70), 0, 2)
    return img


def _same_result(a, b, score_tol=1e-4):
    oa = [(o[0], o[1], round(o[2], 2), round(o[3], 2)) for o in a["objects"]]
    ob = [(o[0], o[1], round(o[2], 2), round(o[3], 2)) for o in b["objects"]]
    assert oa == ob
    for x, y in zip(a["objects"], b["objects"]):
        assert abs(x[6] - y[6]) < score_tol and abs(x[4] - y[4]) < 1e-2 and abs(x[5] - y[5]) < 1e-2
    assert set(a["masks"]) == set(b["masks"])
    for k in a["masks"]:
        assert a["masks"][k].shape == b["masks"][k].shape and a["masks"][k].dtype == b["masks"][k].dtype
        assert np.abs(a["masks"][k].astype(int) - b["masks"][k].astype(int)).max() <= 1, k


# ----------------------------------------------------------------------------- shared steps
def test_shared_steps_equal_the_torch_reference():
    _need("torch")
    import torch

    from primavista import net
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (123, 457), dtype=np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    assert np.array_equal(common.to_gray(bgr), net.to_gray(bgr))
    for s in (0.8, 1.0, 1.25):
        assert np.array_equal(common.resize_to(img, s), net.resize_to(img, s))
    a = common.to_input(img)
    assert np.array_equal(a, net.to_input(img)) and np.array_equal(common.pad32(a), net.pad32(a))
    big = rng.integers(0, 256, (40, 60, 11), dtype=np.uint8)
    assert np.array_equal(common.resize_channels(big, (90, 70), cv2.INTER_LINEAR),
                          net.resize_channels(big, (90, 70), cv2.INTER_LINEAR))
    for W, tw, ov in ((2600, 768, 192), (5000, 1536, 128), (1600, 1536, 128)):
        assert common.tile_starts(W, tw, ov) == net.tile_starts(W, tw, ov)
    # peak decoding, plateaus and image borders included
    K, h, w = 5, 30, 50
    heat = rng.normal(-3, 2, (K, h, w)).astype(np.float32)
    heat[1, 10:12, 20:22] = 4.0                     # a plateau: one peak
    heat[2, 0, 0] = heat[2, h - 1, w - 1] = 5.0     # corners
    reg = rng.random((4, h, w)).astype(np.float32) * 1.4 - 0.2
    thr = [0.3, 0.2, 0.4, 0.5, 0.35]
    for kw in ({}, {"max_objects": 7}, {"max_candidates": 20}):
        ref = net.decode_heat(torch.from_numpy(heat).permute(1, 2, 0), torch.from_numpy(reg).permute(1, 2, 0),
                              thr, **kw)
        got = common.decode_heat(heat, reg, thr, **kw)
        assert got.dtype == np.float32 and got.shape == ref.shape
        if "max_objects" in kw or "max_candidates" in kw:
            ref, got = ref[np.lexsort(ref.T[::-1])], got[np.lexsort(got.T[::-1])]
        assert np.allclose(got, ref, atol=1e-6), kw


# ----------------------------------------------------------------------------- export
@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """A small random model, saved as a checkpoint and exported to ONNX."""
    _need("torch", "onnx", "onnxruntime", "safetensors")
    sys.path.insert(0, str(ROOT / "train"))
    import export_onnx

    from primavista import net
    d = tmp_path_factory.mktemp("export")
    names = [f"c{i}" for i in range(5)]
    masks = ["staff_line", "stem", "beam", "tie", "slur"]
    small = {"stem": 4, "widths": [8, 12, 16, 16, 24], "dec": [16, 12, 8, 8], "head": 8, "mask_up": 4,
             "mask_hidden": 4}
    m = net.ReaderNet(len(names), len(masks), small)
    ck = d / "rand.safetensors"
    net.save_checkpoint(net.make_checkpoint(m, names, masks, thresholds=[0.0099] * len(names)), ck)
    out = d / "rand.onnx"
    export_onnx.export(str(ck), str(out))
    return ck, out


def test_an_exported_model_computes_as_its_checkpoint(exported):
    """Raw outputs agree; the whole inference (tiled, BGR, another interline)
    gives the same masks. (Objects are compared on the shipped model: a
    random model's flat heatmaps make peaks of rounding noise.)"""
    import torch

    from primavista import net
    ck, out = exported
    tm, om = net.load(str(ck), threads=2), backends.load(str(out), threads=2)
    assert om.backend == "onnx" and om.meta["class_names"] == tm.meta["class_names"]
    x = common.pad32(common.to_input(_chunk(900)))[None, None]
    with torch.inference_mode():
        h, r, m = (t.contiguous().numpy() for t in tm(torch.from_numpy(x)))
    oh, orr, om_ = om.run(x)
    assert oh.shape == h.shape and orr.shape == r.shape and om_.shape == (1,) + m.shape[2:] + (m.shape[1],)
    assert np.abs(oh - h).max() < 1e-3 and np.abs(orr - r).max() < 1e-3
    mu8 = np.round(255 / (1 + np.exp(-m.astype(np.float64)))).astype(int).transpose(0, 2, 3, 1)
    assert np.abs(om_.astype(int) - mu8).max() <= 1
    img = _chunk(900)
    for im, kw in ((img, {}), (_chunk(2600), dict(max_pixels=1, tile_w=768, overlap=192)),
                   (cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), dict(interline=18.5))):
        a, b = net.infer(tm, im, **kw), om.infer(im, **kw)
        assert a["scale"] == b["scale"] and set(a["masks"]) == set(b["masks"])
        for k in a["masks"]:
            assert a["masks"][k].shape == b["masks"][k].shape == im.shape[:2]
            assert np.abs(a["masks"][k].astype(int) - b["masks"][k].astype(int)).max() <= 1, k
    f = om.infer(img, mask_dtype=np.float32)["masks"]["stem"]
    assert f.dtype == np.float32 and 0 <= f.min() and f.max() <= 1
    # net.infer hands an ONNX model to its backend
    assert net.infer(om, img)["objects"] == om.infer(img)["objects"]


def test_the_export_stores_the_checkpoint_weights_exactly(exported):
    import onnx
    from onnx import numpy_helper
    from safetensors.numpy import load_file
    ck, out = exported
    sd = load_file(str(ck))
    convs = {k: v for k, v in sd.items() if v.ndim == 4}
    mo = onnx.load(str(out))
    halves = [numpy_helper.to_array(t) for t in mo.graph.initializer if t.data_type == onnx.TensorProto.FLOAT16]
    assert len(halves) == len(convs)
    have = sorted(h.tobytes() for h in halves)
    assert have == sorted(v.astype(np.float16).tobytes() for v in convs.values())
    assert os.path.getsize(out) < 1.1 * os.path.getsize(ck) + 200_000


# ----------------------------------------------------------------------------- shipped model
def test_the_shipped_onnx_model_comes_from_the_shipped_checkpoint():
    _need("onnxruntime")
    assert ONNX.exists(), "primavista/models/reader.onnx is missing: run python train/export_onnx.py"
    m = backends.load(str(ONNX), threads=1)
    assert m.meta.get("source_sha256") == backends.sha256(str(CKPT)), \
        "reader.onnx was exported from another checkpoint: run python train/export_onnx.py"


def test_the_shipped_onnx_model_reads_as_the_checkpoint():
    _need("torch", "onnxruntime", "safetensors")
    from primavista import net
    tm, om = net.load(str(CKPT), threads=2), backends.load(str(ONNX), threads=2)
    img = _chunk(1400)
    a, b = net.infer(tm, img), om.infer(img)
    assert sum(o[1] == "notehead_black" for o in a["objects"]) >= 20
    _same_result(a, b)


# ----------------------------------------------------------------------------- choosing
def test_the_backend_is_chosen_as_documented(tmp_path, monkeypatch):
    _need("torch", "onnxruntime", "safetensors")
    monkeypatch.delenv("PRIMAVISTA_BACKEND", raising=False)
    monkeypatch.delenv("PRIMAVISTA_MODEL", raising=False)
    assert backends.installed() == ["onnx", "torch"]
    assert backends.load().backend == "onnx"
    assert backends.load(str(CKPT), "torch").backend == "torch"
    monkeypatch.setenv("PRIMAVISTA_BACKEND", "torch")
    assert backends.load().backend == "torch"
    with pytest.raises(backends.BackendUnavailable):
        backends.load(str(ONNX))                       # an ONNX file can't run on torch
    monkeypatch.setenv("PRIMAVISTA_BACKEND", "tensorflow")
    with pytest.raises(ValueError):
        backends.load()
    monkeypatch.delenv("PRIMAVISTA_BACKEND")
    # an ONNX model left behind by a newer checkpoint is not used
    import shutil
    ck = tmp_path / "reader.safetensors"
    shutil.copyfile(CKPT, ck)
    shutil.copyfile(ONNX, tmp_path / "reader.onnx")
    assert backends.load(str(ck)).backend == "onnx"
    from primavista import net
    c = net.read_checkpoint(str(CKPT))
    c["train_info"] = dict(c.get("train_info") or {}, note="retrained")
    net.save_checkpoint(c, ck)                         # a new checkpoint, the old ONNX beside it
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert backends.load(str(ck)).backend == "torch"
    assert any("re-export" in str(x.message) for x in w)
    # a checkpoint with no ONNX model beside it runs on torch
    lone = tmp_path / "lone.safetensors"
    shutil.copyfile(CKPT, lone)
    assert backends.load(str(lone)).backend == "torch"
    info = backends.describe(backends.load())
    assert info["backend"] == "onnx" and info["checkpoint_sha256"] == backends.sha256(str(CKPT))


def test_a_whole_page_reads_without_torch(tmp_path):
    """The light install: torch and safetensors cannot be imported at all."""
    _need("onnxruntime")
    out = tmp_path / "page.musicxml"
    code = (
        "import sys\n"
        "for m in ('torch', 'safetensors'):\n"
        "    sys.modules[m] = None\n"
        "from primavista import cli\n"
        f"rc = cli.main([{str(ROOT / 'examples' / 'page.png')!r}, '-o', {str(out)!r}])\n"
        "assert rc == 0, rc\n"
        "assert 'torch' not in sys.modules or sys.modules['torch'] is None\n")
    env = dict(os.environ, PRIMAVISTA_BACKEND="auto", OMP_NUM_THREADS="2",
               PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    env.pop("PRIMAVISTA_MODEL", None)
    r = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "(onnx)" in r.stdout and out.exists()
    assert out.read_text(encoding="utf-8").count("<pitch>") > 100


def test_choosing_the_onnx_backend_does_not_import_torch():
    """Importing PyTorch takes seconds: with both engines installed, the ONNX
    backend is chosen without importing it."""
    _need("onnxruntime")
    code = ("import sys\n"
            "from primavista import backends, reader\n"
            "m = reader.load_model(log=lambda *_: None)\n"
            "print(m.backend, 'torch' in sys.modules)\n")
    env = dict(os.environ, PRIMAVISTA_BACKEND="auto",
               PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    env.pop("PRIMAVISTA_MODEL", None)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split() == ["onnx", "False"]
