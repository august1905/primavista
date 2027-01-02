"""The sequence encoder's licence-clean pretraining (train/seq_pretrain.py) and
its start in the trainer (seq_train.py --init-encoder), on the CPU."""
import io
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "train"), os.path.dirname(HERE)]

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("safetensors")

import seq_pretrain as P  # noqa: E402
import seq_train as S  # noqa: E402
import taxonomy  # noqa: E402
from primavista.seq.model import CONFIGS, Config, SeqReader  # noqa: E402


def test_every_symbol_class_has_one_group():
    seen = {}
    for g, names in enumerate(P.GROUP_OF_NAMES):
        for n in names:
            assert n in taxonomy.CLASSES, n
            assert n not in seen, f"{n} in two groups"
            seen[n] = g
    assert sorted(seen) == sorted(taxonomy.NAMES)
    assert (P.GROUP >= 0).all() and P.GROUP.max() == P.N_GROUPS - 1
    assert P.N_OUT == len(P.MASKS) + P.N_GROUPS + P.N_ATTR and "cursor_or_noise" not in P.MASKS


def test_or_pool_is_the_or_of_each_block():
    rng = np.random.default_rng(0)
    m = (rng.integers(0, 2, (23, 37)) * (1 << rng.integers(0, 16, (23, 37)))).astype(np.uint16)
    p = P.or_pool(m, 4)
    assert p.shape == (6, 10)
    for y in range(6):
        for x in range(10):
            assert p[y, x] == np.bitwise_or.reduce(m[4 * y:4 * y + 4, 4 * x:4 * x + 4], axis=None)


def test_only_generated_and_clean_pdmx_lines_are_kept():
    bad = {"42"}
    assert P.keep_source({"kind": "gen", "seed": 1}, bad)[0]
    assert P.keep_source({"kind": "pdmx", "id": "7", "licence": "publicdomain"}, bad)[0]
    assert P.keep_source({"kind": "pdmx_pdf", "id": "8", "licence": "cc-zero"}, bad)[0]
    assert not P.keep_source({"kind": "pdmx", "id": "42", "licence": "publicdomain"}, bad)[0]   # excluded score
    assert not P.keep_source({"kind": "pdmx", "id": "9", "licence": "cc-by"}, bad)[0]
    assert not P.keep_source({"kind": "pdmx", "id": "9"}, bad)[0]
    assert not P.keep_source({"kind": "corpus", "path": "corpus/bach/x.mxl"}, bad)[0]       # music21's corpus
    assert not P.keep_source({}, bad)[0]


def test_exclusion_ids_take_pdmx_scores_of_every_list(tmp_path):
    a, b, d = tmp_path / "exclude.jsonl", tmp_path / "systems.jsonl", tmp_path / "pdmx_exclude.jsonl"
    a.write_text("\n".join(json.dumps(r) for r in [{"source": "pdmx", "id": "1"}, {"source": "pdmx_song", "id": 2},
                                                   {"source": "openscore_lieder", "id": "3"}]) + "\n")
    b.write_text(json.dumps({"source": "pdmx_mscore", "id": "4"}) + "\n")
    d.write_text(json.dumps({"id": "5", "reason": "content"}) + "\n")
    assert P.exclusion_ids((str(a), str(b)), str(d)) == {"1", "2", "4", "5"}


def _write_line(folder, name, source, h=120, w=300, pos=2):
    """A fake training line: grey image, staff-line mask bits, one black notehead."""
    os.makedirs(folder, exist_ok=True)
    img = np.full((h, w), 255, np.uint8)
    m16 = np.zeros((h, w), np.uint16)
    for k in range(5):
        y = 40 + 10 * k
        img[y, 10:290] = 0
        m16[y, 10:290] |= 1 << taxonomy.MASK_BITS["staff_line"]
    cv2.circle(img, (150, 70), 5, 0, -1)
    m16[65:76, 145:156] |= 1 << taxonomy.MASK_BITS["notehead_any"]
    js = {"version": 2, "size": [h, w], "interline": 10.0, "source": source,
          "staves": [{"index": 0, "lines": [40, 50, 60, 70, 80]}],
          "objects": [{"cls": taxonomy.CLASSES["notehead_black"], "bbox": [145, 65, 156, 76], "owner": "n1"},
                      {"cls": taxonomy.CLASSES["acc_sharp"], "bbox": [130, 60, 138, 80]}],
          "notes": [{"id": "n1", "pos": pos, "wdur": "8", "stem_dir": "up", "dots": 1, "staff": 0}]}
    cv2.imwrite(os.path.join(folder, name + ".png"), img)
    cv2.imwrite(os.path.join(folder, name + ".mask.png"), m16)
    with open(os.path.join(folder, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(js, f)


def test_prep_writes_label_shards_of_clean_lines_only(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "DATA", str(tmp_path))
    monkeypatch.setattr(P, "exclusion_ids", lambda: {"666"})
    st = tmp_path / "train_v3" / "engrave"
    _write_line(str(st), "000000", {"kind": "gen", "seed": 3})
    _write_line(str(st), "000001", {"kind": "corpus", "path": "corpus/x.mxl"})
    _write_line(str(st), "000002", {"kind": "pdmx", "id": "666", "licence": "publicdomain"})
    _write_line(str(st), "000003", {"kind": "pdmx", "id": "7", "licence": "cc-zero"}, pos=4)
    s = P.prep(str(tmp_path / "out"), ("train_v3/engrave",), "train", per_shard=1, log=lambda m: None)
    assert s["kept"] == 2 and s["shards"] == 2
    assert s["left_out"] == {"source corpus": 1, "excluded score": 1}
    got = []
    for k in range(2):
        got += list(P.iter_label_shard(str(tmp_path / "out" / "train" / f"{k:05d}.tar")))
    assert sorted(r["kind"] for _, r, _, _ in got) == ["gen", "pdmx"]
    for _, rec, m4, rows in got:
        assert m4.shape == (30, 75) and m4.dtype == np.uint16
        assert m4[10, 5] & (1 << taxonomy.MASK_BITS["staff_line"])          # line at y=40, x 20-23
        img = P.load_image(rec)
        assert img.shape == (120, 300)
        head = rows[rows[:, 0] == P.GROUP[taxonomy.CLASSES["notehead_black"]]]
        assert len(head) == 1 and abs(head[0, 1] - 150.5) < 1 and abs(head[0, 2] - 70.5) < 1
        assert head[0, 6] == 1 and head[0, 7] == 1 and head[0, 9] == 1         # beams 1, stem up, one dot
        assert head[0, 8] == {"gen": 2, "pdmx": 4}[rec["kind"]] + 12            # pos - POS_MIN
    rec_lines = [json.loads(x) for x in open(tmp_path / "out" / "train" / "samples.jsonl")]
    assert {r["stratum"] for r in rec_lines} == {"train_v3/engrave"}


def _batch(cfg, n=2, h=120, w=300):
    items = []
    for k in range(n):
        img = np.full((h, w), 255, np.uint8)
        m16 = np.zeros((h, w), np.uint16)
        m16[40, 10:290] = 1 << taxonomy.MASK_BITS["staff_line"]
        img[40, 10:290] = 0
        rows = np.full((1, 13), -1, np.float32)
        rows[0, :6] = [P.GROUP[taxonomy.CLASSES["notehead_black"]], 150.5, 70.5, 11, 11, 1]
        rows[0, 6:11] = [1, 1, 14, 0, 0]
        items.append((img, P.or_pool(m16), rows, k == 1))
    return P.collate(items)


def test_targets_line_up_with_the_placed_image():
    cfg = CONFIGS["tiny"]
    u8, sizes, m4, rows, pre = _batch(cfg)
    aug = P.FixedAug(cfg, "cpu", seed=0)
    img, mask, geo = aug.place(u8, sizes, pre)
    H, W = img.shape[2:]
    masks, valid, heat, attr = P.build_targets(m4, sizes, rows, geo, H, W, "cpu")
    assert masks.shape == (2, 15, H // 4, W // 4) and heat.shape == (2, P.N_GROUPS, H // 4, W // 4)
    for i, (s, y0, nh, nw) in enumerate(geo):
        assert y0 % 16 == 0 and y0 + nh <= H
        assert int(valid[i].sum()) == ((nh + 3) // 4) * ((nw + 3) // 4)
        cy, cx = int((70.5 * s + y0) // 4), int(150.5 * s // 4)
        assert heat[i, 0, cy, cx] == 1.0 and heat[i, 0].max() == 1.0
        assert 0 < heat[i, 0, cy, cx + 1] < 1 and heat[i, 1:].max() == 0
        line = masks[i, P.MASKS.index("staff_line")]
        ys = torch.nonzero(line.any(1)).flatten().tolist()
        assert ys and all(abs(y - (40 * s + y0) / 4) <= 1.5 for y in ys)
        a = attr[attr[:, 0] == i]
        assert a.tolist() == [[i, cy, cx, 1, 1, 14, 0, 0, 0]]
    # the pre-degraded line is only resized: its pixels are the area-resized original
    s, y0, nh, nw = geo[1]
    ref = torch.nn.functional.interpolate(u8[1:2, None, :120, :300].float(), size=(nh, nw), mode="area")[0, 0] / 255
    assert torch.allclose(img[1, 0, y0:y0 + nh, :nw], ref, atol=1e-5)
    assert bool(mask[1, y0 // 16, 0]) is False and bool(mask[1, 0, -1]) is True


def test_degradations_keep_ink_in_place():
    """Scan, camera and binary looks without their geometric moves: a short
    vertical bar stays in its columns."""
    cfg = CONFIGS["tiny"]
    img = np.full((200, 600), 255, np.uint8)
    img[60:140, 300:306] = 0
    for kind in ("scan", "camera", "binary"):
        aug = P.FixedAug(cfg, "cpu", seed=3, kind_p={kind: 1.0})
        out, _, geo = aug.place(torch.from_numpy(img)[None], torch.tensor([[200, 600]]), torch.tensor([False]))
        s, y0, nh, nw = geo[0]
        x = 1 - out[0, 0, y0:y0 + nh, :nw]
        col = x.sum(0)
        assert abs(int(col.argmax()) - 303 * s) <= 2, kind


def test_the_model_learns_a_batch_and_its_encoder_starts_the_reader(tmp_path):
    torch.manual_seed(0)
    cfg = CONFIGS["tiny"]
    model = P.DensePretrain(cfg)
    u8, sizes, m4, rows, pre = _batch(cfg)
    aug = P.FixedAug(cfg, "cpu", seed=0, kind_p={"clean": 1.0})
    img, mask, geo = aug.place(u8, sizes, pre)
    targets = P.build_targets(m4, sizes, rows, geo, img.shape[2], img.shape[3], "cpu")
    out = model(img, mask)
    assert out.shape == (2, P.N_OUT, img.shape[2] // 4, img.shape[3] // 4)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(25):
        ls = P.losses(model(img, mask), *targets)
        assert all(torch.isfinite(v) for v in ls.values())
        first = first if first is not None else float(ls["total"].detach())
        opt.zero_grad()
        ls["total"].backward()
        opt.step()
    assert float(ls["total"].detach()) < 0.6 * first
    path = str(tmp_path / "encoder.safetensors")
    P.save_encoder(model, path, {"step": 25})
    reader = SeqReader(cfg)
    n = S.init_encoder(reader, path)
    assert n == len(reader.enc.state_dict())
    for k, v in model.enc.state_dict().items():
        assert torch.equal(reader.enc.state_dict()[k], v), k
    r = P.evaluate(model, [(u8, sizes, m4, rows, pre)], torch.device("cpu"), cfg)
    assert 0 <= r["mask_f1"] <= 1 and 0 <= r["pos_acc"] <= 1


def test_init_encoder_takes_the_trunk_into_other_configs(tmp_path):
    big = Config.from_dict({**CONFIGS["tiny"].to_dict(), "depths": [2, 2, 4]})
    model = P.DensePretrain(big)
    path = str(tmp_path / "enc.safetensors")
    P.save_encoder(model, path)
    # fewer blocks, another d_model: the trunk's first blocks, the projection stays random
    small = Config.from_dict({**big.to_dict(), "depths": [1, 1, 3], "d_model": 128})
    r = SeqReader(small)
    proj = r.enc.proj[1].weight.clone()
    n = S.init_encoder(r, path)
    assert n == len([k for k in r.enc.state_dict() if k.startswith(("stem.", "downs.", "stages."))])
    assert torch.equal(r.enc.stages[2][2].pw1.weight, model.enc.stages[2][2].pw1.weight)
    assert torch.equal(r.enc.proj[1].weight, proj)
    with pytest.raises(ValueError):          # a deeper stage than was pretrained
        S.init_encoder(SeqReader(Config.from_dict({**big.to_dict(), "depths": [2, 2, 6]})), path)
    with pytest.raises(ValueError):          # other widths
        S.init_encoder(SeqReader(Config.from_dict({**big.to_dict(), "dims": [48, 96, 192]})), path)


def test_label_stream_and_collate(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "DATA", str(tmp_path))
    monkeypatch.setattr(P, "exclusion_ids", lambda: set())
    st = tmp_path / "train_v3" / "engrave"
    for k in range(5):
        _write_line(str(st), f"{k:06d}", {"kind": "gen", "seed": k}, w=200 + 20 * k)
    P.prep(str(tmp_path / "out"), ("train_v3/engrave",), "train", per_shard=2, log=lambda m: None)
    shards = sorted(str(p) for p in (tmp_path / "out" / "train").glob("*.tar"))
    items = list(P.LineStream(shards, buffer=3, root=str(tmp_path), loop=False))
    assert len(items) == 5
    u8, sizes, m4, rows, pre = P.collate(items)
    assert u8.shape == (5, 120, 280) and m4.shape == (5, 30, 70) and rows.shape[1] == P.ROW_COLS
    assert sorted(rows[:, -1].tolist()) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_paired_comparison_by_piece():
    a = [{"id": f"{p}_s{k}", "errors": 10, "gold_tokens": 100} for p in range(6) for k in range(2)]
    b = [{"id": r["id"], "errors": 8 if r["id"].startswith(("0_", "1_", "2_", "3_")) else 10, "gold_tokens": 100}
         for r in a]
    r = P.paired(a, b)
    assert r["systems"] == 12 and r["pieces"] == 6
    assert r["a"] == 10.0 and abs(r["diff"] - (-4 / 3)) < 1e-3
    assert r["ci95"][0] <= r["diff"] <= r["ci95"][1] <= 0
    assert r["b_better"] == 8 and r["b_worse"] == 0
    same = P.paired(a, a)
    assert same["diff"] == 0 and same["ci95"] == [0, 0]


def test_slice_targets_renumbers_the_images():
    masks = torch.arange(4)[:, None, None, None].expand(4, 15, 2, 2).float()
    valid = torch.ones(4, 2, 2, dtype=torch.bool)
    heat = torch.zeros(4, P.N_GROUPS, 2, 2)
    attr = torch.tensor([[0, 1, 1, 0, 0, 3, 0, 0, 0], [2, 0, 1, 1, 1, 4, 0, 0, 0], [3, 1, 0, 2, 2, 5, 1, 0, 0]])
    m, v, h, a = P.slice_targets((masks, valid, heat, attr), 2, 4)
    assert m.shape[0] == 2 and float(m[0, 0, 0, 0]) == 2.0
    assert a[:, 0].tolist() == [0, 1] and a[:, 5].tolist() == [4, 5]


def test_train_runs_resumes_and_writes_the_encoder(tmp_path, monkeypatch):
    """The whole loop on the CPU: two launches (the second resumes), batches in pieces."""
    monkeypatch.setattr(P, "DATA", str(tmp_path))
    monkeypatch.setattr(P, "exclusion_ids", lambda: set())
    st = tmp_path / "train_v3" / "engrave"
    for k in range(6):
        _write_line(str(st), f"{k:06d}", {"kind": "gen", "seed": k}, w=200 + 20 * k)
    out = tmp_path / "out"
    P.prep(str(out), ("train_v3/engrave",), "train", per_shard=3, log=lambda m: None)
    P.prep(str(out), ("train_v3/engrave",), "val", per_shard=3, limit=2, log=lambda m: None)
    run = tmp_path / "run"
    argv = ["seq_pretrain.py", "train", "--data", str(out), "--run", str(run), "--config", "tiny", "--steps", "4",
            "--micro", "2", "--batch", "4", "--pieces", "2", "--workers", "0", "--val-n", "2", "--eval-every", "2",
            "--save-every", "2", "--device", "cpu", "--max-gb", "0", "--warmup", "1", "--buffer", "2"]
    monkeypatch.setattr(sys, "argv", argv[:9] + ["2"] + argv[10:])      # first launch: 2 steps
    P.main()
    st1 = torch.load(run / "last.pt", weights_only=False)
    assert st1["step"] == 2
    monkeypatch.setattr(sys, "argv", argv)                              # resumed to 4
    P.main()
    assert torch.load(run / "last.pt", weights_only=False)["step"] == 4
    recs = [json.loads(x) for x in open(run / "log.jsonl")]
    assert [r["eval"]["step"] for r in recs if "eval" in r] == [2, 4]
    r = SeqReader(CONFIGS["tiny"])
    assert S.init_encoder(r, str(run / "encoder.safetensors")) == len(r.enc.state_dict())
