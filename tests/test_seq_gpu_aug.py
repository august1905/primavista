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


@pytest.mark.parametrize("kind", ["clean", "scan", "video", "camera"])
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
