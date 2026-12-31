"""The sequence reader's GPU degradations (train/seq_gpu_aug.py), run on the CPU:
JPEG matches OpenCV's codec, every kind gives a model-ready batch."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "train"), os.path.dirname(HERE)]

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")

import seq_gpu_aug as G  # noqa: E402
from primavista.seq.model import CONFIGS  # noqa: E402


def _crop(h=600, w=1400, seed=0):
    """A made-up canonical crop: two five-line staves, note-like blobs, stems."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 255, np.uint8)
    for top in (170, 410):
        for k in range(5):
            img[top + 20 * k, 40:w - 40] = 0
        for x in rng.integers(80, w - 80, 30):
            y = top + int(rng.integers(-2, 10)) * 10
            cv2.ellipse(img, (int(x), y), (11, 8), -20, 0, 360, 0, -1)
            img[y - 70:y, int(x) + 10:int(x) + 12] = 0
    return img


def test_jpeg_matches_opencv():
    aug = G.GpuAug(CONFIGS["tiny"], "cpu")
    x = _crop().astype(np.float32)
    for q in (25, 50, 85):
        ok, buf = cv2.imencode(".jpg", x.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
        ref = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        ours = aug.jpeg(torch.from_numpy(x), q).numpy()
        assert np.abs(ours - ref).mean() < 0.15 * np.abs(ref - x).mean() + 0.05


@pytest.mark.parametrize("kind", sorted(G.KIND_P))
def test_kinds_give_model_input(kind):
    cfg = CONFIGS["tiny"]
    aug = G.GpuAug(cfg, "cpu", seed=3)
    rng = np.random.default_rng(1)
    raws = [G.raw_sample(_crop(seed=s, w=1200 + 100 * s), rng) for s in range(3)]
    u8, sizes, tok = G.collate_raw([(r, [1, 5, 2]) for r in raws])
    img, mask = aug(u8, [tuple(s) for s in sizes.tolist()], kinds=[kind] * 3)
    assert img.shape[0] == 3 and img.shape[2] == cfg.height and img.shape[3] % 16 == 0
    assert mask.shape == (3, cfg.height // 16, img.shape[3] // 16)
    assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0
    for i in range(3):            # some ink where the image is, paper in the padding
        assert float(img[i].min()) < 0.5
        assert not bool(mask[i].all())
    assert tok.shape == (3, 3)


def test_ranks_read_disjoint_shards(tmp_path):
    """Data-parallel training: each (rank, worker) reads its own shards."""
    import itertools
    import seq_data as D
    import seq_train as S
    from primavista.seq import tokens as T
    w = D.ShardWriter(str(tmp_path), per_shard=1)
    pitches = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
    for k, p in enumerate(pitches):                    # 8 shards of one system each
        ok, png = cv2.imencode(".png", _crop(h=600, w=300, seed=k))
        w.add(f"s{k}", {"tokens": f"measure {p} voice:1 quarter staff:1"}, png.tobytes())
    w.close()
    seen = []
    for rank in (0, 1):
        ds = S.ShardStream([str(tmp_path)], CONFIGS["tiny"], buffer=1, augment=False, rank=rank, world=2)
        got = {T.decode(list(ids))[1] for _, ids in itertools.islice(iter(ds), 12)}
        seen.append(got)
    assert len(seen[0]) == len(seen[1]) == 4 and not seen[0] & seen[1]


def test_training_stops_cleanly_over_its_memory_limit(tmp_path, monkeypatch):
    """--max-gb: a job over its memory budget saves its state and exits with
    code 3 (a shared PC must survive the job), and a rerun resumes."""
    pytest.importorskip("psutil")
    import seq_data as D
    import seq_train as S
    for split in ("train", "val"):
        w = D.ShardWriter(str(tmp_path / split), per_shard=2)
        for k in range(2):
            ok, png = cv2.imencode(".png", _crop(h=600, w=300, seed=k))
            w.add(f"{split}{k}", {"tokens": "measure C4 voice:1 quarter staff:1"}, png.tobytes())
        w.close()
    run = tmp_path / "run"
    argv = ["seq_train.py", "--run", str(run), "--config", "tiny", "--train", str(tmp_path / "train"),
            "--val", str(tmp_path / "val"), "--steps", "5", "--batch", "2", "--workers", "0", "--buffer", "1",
            "--warmup", "1", "--eval-every", "100", "--save-every", "100", "--val-n", "2", "--device", "cpu",
            "--aug", "cpu", "--max-gb", "0.01"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as e:
        S.main()
    assert e.value.code == 3
    state = torch.load(run / "last.pt", weights_only=False)
    assert state["step"] == 1 and (run / "last_ema.safetensors").exists()
    argv[argv.index("--max-gb") + 1] = "0"                     # rerun without the limit
    argv[argv.index("--save-every") + 1] = "1"
    S.main()
    assert torch.load(run / "last.pt", weights_only=False)["step"] == 5


def test_page_step_whitens_like_the_page_pipeline():
    """The device copy of pages.flatten_light + whiten: a grey photo with a light
    falloff comes out with white paper and black ink, as the page step makes it."""
    from primavista import pages
    rng = np.random.default_rng(0)
    clean = _crop()
    h, w = clean.shape
    light = np.linspace(1.0, 0.6, w)[None, :]
    photo = (clean.astype(np.float32) / 255.0 * 150 + 60) * light + rng.normal(0, 2, (h, w))
    photo = np.clip(photo, 0, 255).astype(np.uint8)
    ref = pages.whiten(pages.flatten_light(photo)).astype(np.float32)
    aug = G.GpuAug(CONFIGS["tiny"], "cpu")
    ours = aug.page_step(torch.from_numpy(photo.astype(np.float32))).numpy()
    paper, ink = clean > 128, clean < 128
    assert np.median(ours[paper]) > 245 and np.median(ours[ink]) < 40
    assert np.abs(ours - ref).mean() < 6.0


def test_correlate_matches_conv2d():
    """The degradations' blur and motion kernels without cuDNN (whose plan
    cache grows with every new crop shape) give conv2d's result."""
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(0)
    y = torch.rand(1, 1, 23, 41, generator=g)
    k2 = np.random.default_rng(1).random((5, 7)).astype(np.float32)
    k2[k2 < 0.5] = 0.0                                     # sparse, like a motion line
    for k in (k2, np.full((1, 9), 1 / 9, np.float32), np.full((9, 1), 1 / 9, np.float32)):
        want = F.conv2d(y, torch.from_numpy(k)[None, None])
        assert torch.allclose(G.correlate(y, k), want, atol=1e-5)


def test_batches_come_in_few_shapes():
    """Batch widths are multiples of WIDTH_STEP and token lengths multiples of
    TOKEN_STEP (never past max_len + 2): a few dozen tensor shapes in all."""
    cfg = CONFIGS["tiny"]
    aug = G.GpuAug(cfg, "cpu", seed=0, kind_p={"clean": 1.0})
    widths = set()
    for w in (300, 410, 777, 1000, 1290):
        crops = [_crop(h=600, w=w, seed=1), _crop(h=600, w=200, seed=2)]
        u8, sizes, tok = G.collate_raw([(c, [1, 5, 2]) for c in crops])
        img, mask = aug(u8, [tuple(x) for x in sizes.tolist()])
        assert img.shape[-1] % G.WIDTH_STEP == 0 and mask.shape[-1] * 16 == img.shape[-1]
        assert not mask[0, :, 0].all() and mask[1, :, -1].all()     # content kept, padding masked
        widths.add(img.shape[-1])
    assert len(widths) <= 5
    tok = torch.ones(2, 21, dtype=torch.long)
    assert G.bucket_tokens(tok, 1024).shape[1] == 32
    assert G.bucket_tokens(tok, 20).shape[1] == 22          # max_len + 2 caps it
    assert G.bucket_tokens(torch.ones(2, 26, dtype=torch.long), 20).shape[1] == 26   # never shorter
