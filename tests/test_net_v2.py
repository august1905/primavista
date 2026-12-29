"""ReaderNet v2 heads: PointHead (attributes read at object cells),
compositional octave classes renamed at inference, side mask head; v1
checkpoints build and infer exactly as before."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from primavista import net  # noqa: E402

from test_net import _check_result, _chunk  # noqa: E402

NAMES = ["notehead_black", "clef_G", "clef_G8vb", "clef_G8va", "rest_quarter"]
MASKS = ["staff_line", "stem", "beam"]
V2 = {"attrs": [["beams", 5], ["stem", 3], ["pos", 33], ["dots", 3], ["grace", 2], ["octave", 5]],
      "side_mask": 8, "compose": {"clef_G": ["clef_G", "clef_G8va", "clef_G8vb", None, None]}}


def _v2_model(tmp_path, thr=0.002):
    torch.manual_seed(0)
    m = net.ReaderNet(len(NAMES), len(MASKS), V2)
    for mod in m.modules():                 # non-trivial BN statistics for the fuse check
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.2, 0.2)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
    torch.nn.init.normal_(m.side_mask[-1].weight, std=0.1)
    p = tmp_path / "v2.safetensors"
    net.save_checkpoint(net.make_checkpoint(m, NAMES, MASKS, thresholds=[thr] * len(NAMES)), p)
    return p


def test_point_head_matches_dense_conv():
    """At a cell, the PointHead equals the same convs run densely ('same' padding
    of the first layer only matters at the border, so check interior cells)."""
    torch.manual_seed(1)
    ph = net.PointHead(6, 8, 7, "hardswish").eval()
    d2 = torch.randn(2, 6, 12, 15)
    b = torch.tensor([0, 1, 1])
    y = torch.tensor([5, 2, 9])
    x = torch.tensor([7, 3, 11])
    got = ph(d2, b, y, x)
    dense = ph.out(ph.c2(ph.c1(d2)))           # valid convs: output (H-4, W-4), cell (y, x) at (y-2, x-2)
    want = dense[b, :, y - 2, x - 2]
    assert torch.allclose(got, want, atol=1e-5)
    # border cells read zero padding and still work
    assert ph(d2, torch.tensor([0]), torch.tensor([0]), torch.tensor([0])).shape == (1, 7)


def test_v2_fused_equals_unfused(tmp_path):
    p = _v2_model(tmp_path)
    raw = net.model_from_checkpoint_dict(net.read_checkpoint(str(p))).eval()
    fused = net.load(str(p), threads=2)
    x = torch.from_numpy(net.pad32(net.to_input(_chunk(512)[0]))).float()[None, None]
    with torch.no_grad():
        a = raw(x, feats=True)
        b = fused(x, feats=True)
        for u, v in zip(a, b):
            assert torch.allclose(u, v, atol=2e-3, rtol=1e-3)
        cells = (torch.tensor([0, 0]), torch.tensor([10, 20]), torch.tensor([30, 40]))
        assert torch.allclose(raw.point_head(a[3], *cells), fused.point_head(b[3], *cells), atol=2e-3)


def test_v2_infer_attrs_and_composed_names(tmp_path):
    model = net.load(str(_v2_model(tmp_path)), threads=2)
    img, _ = _chunk(900)
    res = net.infer(model, img)
    _check_result(res, img, NAMES, MASKS)
    assert len(res["attrs"]) == len(res["objects"])
    seen = set()
    for o, a in zip(res["objects"], res["attrs"]):
        seen.add(o[1])
        if o[1] == "notehead_black":
            assert set(a) >= {"beams", "stem", "pos", "dots", "grace"}
            assert a["stem"] in ("none", "up", "down") and -12 <= a["pos"] <= 20 and 0 <= a["beams"] <= 4
        elif o[1].startswith("clef_G"):
            assert a is not None and a["octave"] in (0, 1, 2)
            assert o[1] == ["clef_G", "clef_G8va", "clef_G8vb"][a["octave"]]
        else:
            assert a is None
    assert "notehead_black" in seen


def test_v2_tiling_keeps_attrs(tmp_path):
    model = net.load(str(_v2_model(tmp_path)), threads=2)
    img, _ = _chunk(2600)
    whole = net.infer(model, img, max_pixels=10**9)
    tiled = net.infer(model, img, max_pixels=1, tile_w=768, overlap=192)
    a = {(o[1], round(o[2]), round(o[3])): at for o, at in zip(whole["objects"], whole["attrs"])}
    b = {(o[1], round(o[2]), round(o[3])): at for o, at in zip(tiled["objects"], tiled["attrs"])}
    common = [k for k in a if k in b and k[0] == "notehead_black"]
    assert common
    same = sum(a[k]["pos"] == b[k]["pos"] and a[k]["stem"] == b[k]["stem"] for k in common)
    assert same >= 0.95 * len(common)


def test_v1_config_has_no_v2_modules(tmp_path):
    m = net.ReaderNet(5, 3)
    assert m.point_head is None and m.side_mask is None
    keys = set(m.state_dict())
    assert not any(k.startswith(("point_head", "side_mask")) for k in keys)


def test_dedup_composed_keeps_the_strongest_clef():
    """A clef's second weak peak inside half its box is dropped; a clef on
    another staff and other classes stay."""
    comp = V2["compose"]
    # (cls, cx, cy, w il, h il, score) in net px; clef_G is 7 il (112 px) tall
    det = np.array([[1, 40, 200, 2.7, 7.0, 0.8],      # clef_G
                    [1, 40, 207, 2.7, 7.6, 0.4],      # its weak second peak 7 px lower
                    [1, 40, 360, 2.7, 7.0, 0.7],      # the clef of the next staff
                    [0, 41, 202, 1.2, 1.0, 0.9],      # a notehead on top: another class
                    [1, 120, 200, 2.7, 7.0, 0.3]],    # a clef change further right
                   np.float32)
    cy = torch.tensor([100, 103, 180, 101, 100])
    cx = torch.tensor([20, 20, 20, 20, 60])
    d, y, x = net.dedup_composed(det, cy, cx, NAMES, comp, 16.0)
    assert d[:, 2].tolist() == [200, 360, 202, 200] and y.tolist() == [100, 180, 101, 100]
    assert x.tolist() == [20, 20, 20, 60]
    d0, _, _ = net.dedup_composed(det[[0, 2, 3]], cy[[0, 2, 3]], cx[[0, 2, 3]], NAMES, comp, 16.0)
    assert len(d0) == 3


def test_dedup_keeps_one_peak_per_arpeggio():
    """A tall arpeggio's heatmap ridge has several local maxima (val_rare: 28
    of 80 arpeggios had 2-5 peaks >= 0.35, the false positives behind its
    precision of 0.55): no_overlap classes keep the strongest within half a
    box; the arpeggio of the other staff stays. Without the option they all stay."""
    names = ["notehead_black", "arpeggio"]
    # arpeggio 4.3 il (69 px) tall at y 200; fragments 14 and 22 px off
    det = np.array([[1, 50, 200, 0.6, 3.4, 0.7],
                    [1, 50, 214, 0.6, 2.9, 0.5],
                    [1, 51, 178, 0.6, 3.0, 0.4],
                    [1, 50, 360, 0.6, 3.6, 0.6],       # the other staff's arpeggio
                    [0, 60, 200, 1.2, 1.0, 0.9]], np.float32)
    cy = torch.tensor([100, 107, 89, 180, 100])
    cx = torch.tensor([25, 25, 25, 25, 30])
    d, y, _ = net.dedup_composed(det, cy, cx, names, {}, 16.0, ["arpeggio"])
    assert d[:, 2].tolist() == [200, 360, 200] and y.tolist() == [100, 180, 100]
    assert len(net.dedup_composed(det, cy, cx, names, {}, 16.0)[0]) == 5
    assert "arpeggio" in net.DEFAULT_CONFIG["no_overlap"]


def test_octave_is_the_mean_along_the_box(tmp_path):
    """read_attrs averages the octave over the checkpoint's oct_read points of
    a composed box: a vote of 8vb near the bottom (where the 8 is) names the
    clef G8vb, and its box grows by compose_box (the 8 below the glyph)."""
    model = net.load(str(_v2_model(tmp_path)), threads=2)
    assert model.config["oct_read"] == [0.0]                 # a checkpoint without them: centre only
    model.config["oct_read"] = list(net.OCT_READ_FRACS)
    model.config["compose_box"] = {"clef_G8vb": ["bottom", 1.0]}
    groups = [k for _, k in model.attr_groups]
    o_oct = sum(groups[:5])
    calls = []

    def fake_head(d2, b, y, x):
        calls.append((y.clone(), x.clone()))
        out = torch.zeros(len(y), sum(groups))
        # only the bottom point (row 134, near the 8) says 8vb, strongly; the
        # other eight say treble, weakly
        low = y >= 130
        out[low, o_oct + 2] = 8.0
        out[~low, o_oct + 0] = 0.5
        return out

    model.point_head.forward = fake_head
    det = np.array([[1, 40, 200, 2.7, 7.0, 0.8]], np.float32)       # 7 il = 56 cells tall at 16 px
    d2 = torch.zeros(1, 4, 200, 100)
    at = net.read_attrs(model, d2, det, torch.tensor([100]), torch.tensor([20]), NAMES, 16.0)
    ys = sorted(calls[0][0].tolist())
    assert ys == sorted(100 + round(f * 56) for f in net.OCT_READ_FRACS)
    assert NAMES[int(det[0, 0])] == "clef_G8vb" and at[0]["octave"] == 2
    assert det[0, 2] == pytest.approx(208.0) and det[0, 4] == pytest.approx(8.0)   # 1 il = 16 px more below


def test_octave_clef_max_rule(tmp_path):
    """With oct_max, one read point near the 8 that gives the variant >= tau
    names it, even when the glyph's other points say plain; below tau the
    clef stays plain."""
    model = net.load(str(_v2_model(tmp_path)), threads=2)
    model.config["oct_read"] = list(net.OCT_READ_FRACS)
    model.config["oct_max"] = {"clef_G": 0.4}
    groups = [k for _, k in model.attr_groups]
    o_oct = sum(groups[:5])
    level = {"v": 0.0}

    def fake_head(d2, b, y, x):
        out = torch.zeros(len(y), sum(groups))
        out[:, o_oct + 0] = 3.0                      # every point: plain, confidently
        low = y >= 130                               # the bottom point: the 8
        out[low, o_oct + 0] = 0.0
        out[low, o_oct + 2] = level["v"]
        return out

    model.point_head.forward = fake_head
    d2 = torch.zeros(1, 4, 200, 100)
    for v, want in ((3.0, "clef_G8vb"), (-3.0, "clef_G")):
        level["v"] = v
        det = np.array([[1, 40, 200, 2.7, 7.0, 0.8]], np.float32)
        at = net.read_attrs(model, d2, det, torch.tensor([100]), torch.tensor([20]), NAMES, 16.0)
        assert NAMES[int(det[0, 0])] == want, (v, at)
