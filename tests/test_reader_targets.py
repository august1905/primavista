"""Training targets of ReaderNet v2 (train/reader_data.py, train/render.py):
rotated glyph boxes (arpeggios), v1 arpeggio box correction, symbols cut by
the image edge kept at their true centre, octave classes composed onto their
base, notehead attributes, soft "don't care" peaks, elliptical Gaussians and
repeat-factor sampling."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
TRAIN = Path(__file__).resolve().parents[1] / "train"
sys.path.insert(0, str(TRAIN))

rd = pytest.importorskip("reader_data")

C = rd.CLASSES


def test_rotate_box_like_svg():
    render = pytest.importorskip("render")
    assert render._rotation("rotate(-90 100 50)") == (-90.0, 100.0, 50.0)
    assert render._rotation("translate(3, 4)") is None
    # a flat box right of the pivot turns into an upright box above it (y down, -90 deg)
    x0, y0, x1, y1 = render.rotate_box((100, 40, 160, 50), (-90.0, 100.0, 50.0))
    assert (x0, y0, x1, y1) == pytest.approx((90, -10, 100, 50))


def test_arpeggio_v1_box_is_upright_and_covers_the_wiggle():
    # Bravura: the flat 60 x 9.5 box turns -90 deg about the glyph origin
    # (x0 + 33 units * 0.08 px, y1): measured on rendered data, the corrected
    # boxes hold the wiggle's ink (other_symbol mask fraction 0.01 -> 0.54)
    flat = (100.0, 200.0, 160.0, 209.5)
    box = rd.arpeggio_box_v1(flat, "Bravura")
    assert box == pytest.approx((93.14, 152.14, 102.64, 212.14))
    assert box[2] - box[0] == pytest.approx(9.5) and box[3] - box[1] == pytest.approx(60.0)


def _js(objs, notes=(), size=(400, 600), version=2):
    return {"version": version, "size": list(size), "render": {"font": "Bravura"},
            "staves": [{"lines": [100, 120, 140, 160, 180]}], "objects": list(objs), "notes": list(notes),
            "layout": {"S": 20}}


def test_cut_notehead_gets_true_centre_and_attrs():
    note = {"id": "n1", "staff": 0, "pos": -9, "wdur": "16", "stem_dir": "up", "dots": 1, "grace": None}
    # notehead far below the staff, cut by the bottom edge: only 40% visible
    head = {"cls": C["notehead_black"], "bbox": [50, 392, 72, 400], "owner": "n1", "clipped": 0.4}
    whole = {"cls": C["notehead_black"], "bbox": [80, 150, 102, 170], "owner": "n1"}
    o = rd.parse_objects_v2(_js([head, whole], [note]))
    assert o.shape == (2, rd.OBJ_COLS)
    cut = o[0]
    assert cut[2] == pytest.approx(180 + 9 * 10)               # bottom line - pos * il / 2
    assert cut[4] == pytest.approx(20.0)                       # full height from the visible fraction
    assert cut[5] == 1.0                                       # >= PEAK_VISIBLE: a real target
    assert list(cut[6:11]) == [2, 1, -9 - rd.POS_MIN, 1, 0]
    assert o[1][2] == pytest.approx(160.0)
    # legacy parser drops it, validation keeps the visible box (none below 0.6)
    assert len(rd.parse_objects(_js([head, whole], [note]))) == 1
    assert len(rd.parse_objects_v2(_js([head, whole], [note]), reconstruct=False, min_keep=rd.MIN_VISIBLE)) == 1


def test_barely_visible_object_is_dont_care():
    sl = {"cls": C["slur"] if "slur" in C else 0, "bbox": [0, 10, 30, 20], "clipped": 0.2}
    o = rd.parse_objects_v2(_js([sl]))
    assert len(o) == 1 and o[0, 5] == 0.0
    sl["clipped"] = 0.1
    assert len(rd.parse_objects_v2(_js([sl]))) == 0


def test_octave_clefs_compose_onto_base():
    objs = [{"cls": C["clef_G8vb"], "bbox": [10, 80, 40, 200]},
            {"cls": C["ottava_15mb"], "bbox": [100, 200, 140, 215]},
            {"cls": C["clef_F"], "bbox": [10, 100, 40, 160]}]
    o = rd.parse_objects_v2(_js(objs))
    assert [int(v) for v in o[:, 0]] == [C["clef_G"], C["ottava_8va"], C["clef_F"]]
    assert [int(v) for v in o[:, 12]] == [C["clef_G8vb"], C["ottava_15mb"], C["clef_F"]]
    assert [int(v) for v in o[:, 11]] == [2, 4, 0]
    # every composed variant is decodable from its base and octave value
    for var, base in rd.COMPOSE.items():
        assert rd.COMPOSE_DECODE[base][rd.OCT_OF[var]] == var
    o2 = rd.parse_objects_v2(_js(objs), compose=False)
    assert [int(v) for v in o2[:, 0]] == [C["clef_G8vb"], C["ottava_15mb"], C["clef_F"]]


def test_build_targets_v2_soft_peaks_and_attrs():
    K, hh, hw = rd.N_CLASSES, 32, 48
    rows = np.full((1, 3, rd.OBJ_COLS), -1, np.float32)
    rows[0, 0, :6] = [C["notehead_black"], 21.0, 31.0, 18, 14, 1]    # full target
    rows[0, 0, 6:11] = [1, 2, 10, 0, 0]
    rows[0, 1, :6] = [C["notehead_black"], 61.0, 31.0, 18, 14, 0]    # don't care
    rows[0, 2, :6] = [C["notehead_black"], -5.0, 31.0, 18, 14, 1]    # centre left of the crop
    valid = torch.ones(1, 3, dtype=torch.bool)
    heat, ind, reg, ok, attrs = rd.build_targets_v2(torch.from_numpy(rows), valid, K, hh, hw)
    h = heat[0, C["notehead_black"]]
    assert h[15, 10] == 1.0 and ok[0, 0]
    assert 0.85 < float(h[15, 30]) < 1.0 and not ok[0, 1]           # soft: never a positive
    assert not ok[0, 2] and 0 < float(h[15, 0]) < 1.0               # only the tail
    assert int(heat.eq(1).sum()) == 1
    assert attrs[0, 0].tolist() == [1, 2, 10, 0, 0, -1] and attrs[0, 1].tolist() == [-1] * 6


def test_elongated_classes_get_elliptical_gaussians():
    cls = torch.tensor([C["arpeggio"], C["notehead_black"]])
    sx, sy = rd.sigma_xy_cells(cls, torch.tensor([10.0, 18.0]), torch.tensor([60.0, 14.0]))
    assert float(sy[0]) > 3 * float(sx[0])
    assert float(sx[1]) == float(sy[1])


def test_repeat_factors():
    pres = np.zeros((100, 4), bool)
    pres[:, 0] = True              # everywhere
    pres[:2, 1] = True             # 2 %: sqrt(0.1 / 0.02)
    pres[0, 2] = True              # 1 %: capped
    r, f = rd.repeat_factors(pres, t=0.1, cap=3.0)
    assert r[50] == 1.0
    assert r[1] == pytest.approx(np.sqrt(5.0))
    assert r[0] == pytest.approx(3.0)
    assert f[1] == pytest.approx(0.02)


def test_gpu_mask_path_is_bit_exact():
    """masks_from_src (resize on the device) == resize_mask + canvas placement."""
    rng = np.random.default_rng(0)
    m16 = np.zeros((300, 520), np.uint16)
    for b in range(0, 16, 3):                     # thin lines and blobs on a few bits
        y = int(rng.integers(5, 290))
        m16[y:y + int(rng.integers(1, 4)), 10:500] |= np.uint16(1 << b)
        x = int(rng.integers(5, 500))
        m16[20:280, x:x + int(rng.integers(1, 3))] |= np.uint16(1 << b)
    for s, (hn_off, yd, ys) in ((0.8, (0, 7, 0)), (0.74, (0, 0, 5))):
        hn, wn = int(round(300 * s)), int(round(520 * s))
        ref = rd.resize_mask(m16, s, (hn, wn))
        ch, cw = 256, 400
        n_h, n_w = min(hn - ys, ch - yd), min(wn, cw)
        want = np.zeros((ch, cw), np.uint16)
        want[yd:yd + n_h, :n_w] = ref[ys:ys + n_h, :n_w]
        got = rd.masks_from_src(torch.from_numpy(m16.view(np.int16)[None]), np.array([[300, 520]]),
                                np.array([[hn, wn, ys, yd, n_h, n_w]]),
                                np.array([int(np.bitwise_or.reduce(m16, axis=None))]), ch, cw, "cpu")
        assert np.array_equal(got[0].numpy().view(np.uint16), want)


def test_lowres_scans_are_opt_in():
    """degrade.scan's low-resolution scans (lowres > 0) leave the default random
    stream alone (validation images stay the same) and are band-limited."""
    import cv2
    import degrade
    img = np.full((160, 320), 255, np.uint8)
    for y in range(40, 121, 20):
        img[y:y + 2, 10:310] = 0                          # staff lines at 20 px
    cv2.circle(img, (100, 70), 7, 0, -1)
    a, _ = degrade.degrade(img, np.random.default_rng(1), "scan")
    b, _ = degrade.degrade(img, np.random.default_rng(1), "scan", lowres=0.0)
    assert np.array_equal(a, b)
    lows = [degrade.degrade(img, np.random.default_rng(s), "scan", lowres=1.0)[0] for s in range(4)]
    assert all(lo.shape == img.shape and lo.dtype == np.uint8 for lo in lows)
    assert any(not np.array_equal(lo, degrade.degrade(img, np.random.default_rng(s), "scan")[0])
               for s, lo in enumerate(lows))


def test_class_presence_cache_is_extended_in_place(tmp_path):
    """A second run with more systems extends the cache file it read (on
    Windows the file must be closed before it is replaced)."""
    import json
    stems = []
    for i, name in enumerate(("clef_G", "clef_F8vb", "arpeggio")):
        st = tmp_path / f"{i:06d}"
        st.with_suffix(".json").write_text(json.dumps(_js([{"cls": C[name], "bbox": [10, 80, 40, 200]}])),
                                           encoding="utf-8")
        stems.append(st)
    cache = tmp_path / "class_presence.npz"
    p1 = rd.class_presence(stems[:2], cache=cache, workers=1)
    p2 = rd.class_presence(stems, cache=cache, workers=1)
    assert p1.shape == (2, rd.N_CLASSES) and p2.shape == (3, rd.N_CLASSES)
    assert p2[0, C["clef_G"]] and p2[1, C["clef_F8vb"]] and p2[2, C["arpeggio"]]
    assert (p2[:2] == p1).all()
    with np.load(cache) as z:
        assert len(z["keys"]) == 3


def test_octave_clef_targets_use_the_base_glyph_box():
    """Training targets (glyph_box) drop the 8 from an octave clef's box, so the
    clef channel has one geometry; validation keeps the full box."""
    objs = [{"cls": C["clef_G8vb"], "bbox": [10, 80, 40, 200]},
            {"cls": C["clef_G8va"], "bbox": [60, 60, 90, 180]},
            {"cls": C["clef_G"], "bbox": [110, 80, 140, 180]}]
    js = _js(objs)                                         # Bravura, interline 20
    full = rd.parse_objects_v2(js)
    glyph = rd.parse_objects_v2(js, glyph_box=True)
    assert full[0, 2] == pytest.approx(140) and full[0, 4] == pytest.approx(120)
    e = 0.88 * 20
    assert glyph[0, 2] == pytest.approx(140 - e / 2) and glyph[0, 4] == pytest.approx(120 - e)
    e = 0.89 * 20
    assert glyph[1, 2] == pytest.approx(120 + e / 2) and glyph[1, 4] == pytest.approx(120 - e)
    assert (glyph[2] == full[2]).all() and glyph[0, 3] == full[0, 3]
    # decode adds back about what training removed
    assert rd.COMPOSE_BOX["clef_G8vb"][0] == "bottom" and rd.COMPOSE_BOX["clef_G8va"][0] == "top"


def test_folder_shares_and_loader_mix(tmp_path):
    """--mix: each folder gets its share of draws whatever its size, and a
    sample's json loader_mix (already degraded data: clean only) replaces the
    dataset's degradation mix."""
    import numpy as _np
    from pathlib import Path as _P
    small, big = tmp_path / "small", tmp_path / "big"
    for d, n in ((small, 3), (big, 30)):
        d.mkdir()
        for i in range(n):
            (d / f"{i:06d}.json").write_text("{}")
    items = sorted(_P(p).with_suffix("") for p in list(small.glob("*.json")) + list(big.glob("*.json")))
    ds = rd.ReaderDataset(small, train=True, items=items, weights={str(small): 0.5, str(big): 0.5},
                          rare_p=0.0, degrade=False)
    rng = _np.random.default_rng(0)
    picks = [ds._pick(0, rng).parent.name for _ in range(4000)]
    assert abs(picks.count("small") / len(picks) - 0.5) < 0.04
    # a folder without a share is never drawn
    ds2 = rd.ReaderDataset(small, train=True, items=items, weights={str(big): 1.0}, rare_p=0.0, degrade=False)
    assert {ds2._pick(0, rng).parent.name for _ in range(200)} == {"big"}
    folders, w = rd.parse_mix("small=2,big=0.5", tmp_path)
    assert folders == [small, big] and w == {str(small): 2.0, str(big): 0.5}
    assert ds._mix_of({"loader_mix": [0, 0, 1]}) == (0.0, 0.0, 1.0)
    assert ds._mix_of({}) == ds.mix
