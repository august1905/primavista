"""Truth that follows a camera photo through the page step (train/camera.py,
train/warpgt.py, train/oldprint.py): the photo's map back to the page is
the one its pixels were drawn with, the inverse map puts page points back
where the crop shows them, masks and boxes move with the ink, and the
historical-print look keeps the pixel grid."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))

import camera  # noqa: E402
import oldprint  # noqa: E402
import taxonomy as T  # noqa: E402
import warpgt  # noqa: E402


def _page():
    """A page raster as render.py gives it (20 px per space): five-line
    staves and a few filled 'noteheads'."""
    img = np.full((1400, 1100), 255, np.uint8)
    m16 = np.zeros(img.shape, np.uint16)
    heads = []
    for top in (200, 520, 840):
        for k in range(5):
            y = top + 20 * k
            img[y - 1:y + 1, 80:1020] = 0
            m16[y - 1:y + 1, 80:1020] |= np.uint16(1 << T.MASK_BITS["staff_line"])
        for x in range(150, 1000, 90):
            cy = top + 10 * ((x // 90) % 9)
            cv2.ellipse(img, (x, cy), (12, 9), -20, 0, 360, 0, -1)
            heads.append((x, cy))
    return img, m16, heads


def test_photo_map_matches_pixels():
    page, _, heads = _page()
    rng = np.random.default_rng(3)
    ph, mapx, mapy, info = camera.photo(page, rng, profile="phone", region=(150, 700))
    assert ph.shape == mapx.shape == mapy.shape
    # resampling the clean page with the maps gives the photo's ink where the photo has ink
    re = cv2.remap(page, mapx, mapy, cv2.INTER_LINEAR, borderValue=255)
    dark = ph < np.percentile(ph, 3)
    assert (re[dark] < 160).mean() > 0.8


def _maps(h, w, ang=3.0, bend=6.0):
    """A crop -> page map: rotation, shift and a bend."""
    U, V = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    a = np.deg2rad(ang)
    PX = np.cos(a) * U - np.sin(a) * V + 40
    PY = np.sin(a) * U + np.cos(a) * V + 100 + bend * np.sin(U / w * np.pi)
    return PX.astype(np.float32), PY.astype(np.float32)


def test_inverse_map_round_trip_with_holes():
    PX, PY = _maps(300, 900)
    PX[:, :60] = np.nan              # part of the crop shows nothing of the photo
    PY[:, :60] = np.nan
    fwd = warpgt.Forward(PX, PY)
    rng = np.random.default_rng(0)
    us, vs = rng.uniform(70, 890, 300), rng.uniform(5, 295, 300)
    pts = np.stack([cv2.remap(PX, us.astype(np.float32)[:, None], vs.astype(np.float32)[:, None],
                              cv2.INTER_LINEAR).ravel(),
                    cv2.remap(PY, us.astype(np.float32)[:, None], vs.astype(np.float32)[:, None],
                              cv2.INTER_LINEAR).ravel()], 1) + 0.5
    back, res = fwd(pts)
    assert np.abs(back[:, 0] - 0.5 - us).max() < 0.05
    assert np.abs(back[:, 1] - 0.5 - vs).max() < 0.05
    assert res.max() < 0.05
    assert not fwd.valid(30, 100) and fwd.valid(500, 100)


def test_mask_and_boxes_follow_the_ink():
    page, m16, heads = _page()
    PX, PY = _maps(500, 1000)
    crop = cv2.remap(page, PX, PY, cv2.INTER_LINEAR, borderValue=255)
    m2 = warpgt.warp_mask(m16, PX, PY)
    staff = (m2 & np.uint16(1 << T.MASK_BITS["staff_line"])) > 0
    assert staff.any()
    assert (crop[staff] < 128).mean() > 0.9           # the mask sits on the lines' ink
    fwd = warpgt.Forward(PX, PY)
    ok = 0
    for x, y in heads:
        (u, v), = fwd(np.array([[x + 0.5, y + 0.5]]))[0]
        if 15 <= u < 985 and 15 <= v < 485:
            assert crop[int(v), int(u)] < 80             # a head's centre lands on its ink
            ok += 1
    assert ok >= 5


def test_oldprint_keeps_grid_and_lines():
    page, m16, _ = _page()
    img, mask = page[150:450, :], m16[150:450, :]
    for seed in range(4):
        out, rec = oldprint.oldprint(img, np.random.default_rng(seed), mask)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert 6 <= rec["S_native"] <= 13.5
        lines = (mask & np.uint16(1 << T.MASK_BITS["staff_line"])) > 0
        assert out[lines].mean() < out[~lines].mean() - 20      # staff lines still darker than paper


def test_loader_kinds_keep_shape():
    import degrade as D
    page, m16, _ = _page()
    img, mask = page[150:450, :], m16[150:450, :]
    for kind in D.EXTRA_KINDS:
        out, noise = D.degrade(img, np.random.default_rng(1), kind, mask)
        assert out.shape == img.shape and out.dtype == np.uint8 and noise.shape == img.shape
        lines = (mask & np.uint16(1 << T.MASK_BITS["staff_line"])) > 0
        assert out[lines].mean() < out[~lines].mean()


def _staff_gt(x0, x1, top):
    keys = ("objects", "stems", "barlines", "beams", "ledgers", "ties", "slurs", "tuplet_brackets",
            "ottava_lines", "ending_brackets", "measures", "keysigs", "timesigs", "ottavas", "endings",
            "notes", "rests", "clefs")
    gt = {k: [] for k in keys}
    gt["staves"] = [{"lines": [top + 20.0 * k for k in range(5)], "x0": x0, "x1": x1}]
    return gt


def test_staff_statistics_ignore_points_off_the_crop():
    # a staff running far past both ends of a crop whose left part shows
    # nothing: interline and bow come from what the crop shows
    PX, PY = _maps(300, 900, ang=2.0, bend=8.0)
    PX[:, :120] = np.nan
    PY[:, :120] = np.nan
    fwd = warpgt.Forward(PX, PY)
    gt, st = warpgt.warp_gt(_staff_gt(-900.0, 2400.0, 160.0), fwd, 900, 300)
    assert abs(st["S"] - 20.0) < 0.3
    assert st["bow"] < 0.5                       # the bend is 8 px = 0.4 spaces
    lines = gt["staves"][0]["lines"]
    assert all(v is not None for v in lines)
    assert abs((lines[4] - lines[0]) / 4 - 20.0) < 0.3
    assert gt["staves"][0]["x0"] >= 120 - 1 and gt["staves"][0]["x1"] <= 900   # where the crop shows it
