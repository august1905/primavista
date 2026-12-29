"""Camera blur stays in the range real photos show (train/camera.py,
BLUR_CAP): no photo profile and no loader look spreads a staff line past
the cap, the scanner-app look keeps faint staff lines, and train_v3's audit
(train/make_v3.py) lists and moves lines past the cap or with their staff
lines whitened away."""
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))

import camera  # noqa: E402
import make_v3 as M  # noqa: E402
import taxonomy as T  # noqa: E402

STAFF = 1 << T.MASK_BITS["staff_line"]


def _staves(h, w, tops, x0=40, thick=2):
    img = np.full((h, w), 255, np.uint8)
    m16 = np.zeros((h, w), np.uint16)
    for top in tops:
        for k in range(5):
            y = top + 20 * k
            img[y - thick // 2:y - thick // 2 + thick, x0:w - x0] = 0
            m16[y - thick // 2:y - thick // 2 + thick, x0:w - x0] |= np.uint16(STAFF)
    return img, m16


def test_profiles_stay_under_the_blur_cap():
    rng = np.random.default_rng(0)
    for prof in camera.PROFILES:
        for _ in range(300):
            P = camera._draw_profile(rng, prof)
            disk = P.get("disk", False)
            ln = min(rng.uniform(1.5, 5.0), camera.max_motion(P["S"])) if P["motion"] else 0.0
            b0, b1 = camera.cap_blur(*P["blur"], P["S"], disk=disk, motion=ln)
            assert 0 <= b0 <= b1
            sig = math.hypot(camera.sigma_eq(b1, disk), ln / math.sqrt(12.0)) / P["S"]
            assert sig <= camera.BLUR_CAP + 1e-6, (prof, P["blur"], P["S"], disk, ln)


def test_photos_and_line_looks_record_blur_within_the_cap():
    page, _ = _staves(1400, 1100, (200, 520, 840))
    for k, prof in enumerate(("lowq", "blurry")):
        _, _, _, info = camera.photo(page, np.random.default_rng(10 + k), profile=prof, region=(150, 700))
        assert M.blur_space(info) <= camera.BLUR_CAP * 1.01
    line, m16 = _staves(240, 900, (70,))
    for seed in range(20):
        out, info = camera.line_look(line, np.random.default_rng(seed), m16)
        assert out.shape == line.shape
        assert M.blur_space(dict(info, S=info["S_native"])) <= camera.BLUR_CAP * 1.01


def test_scan_app_keeps_faint_staff_lines():
    page, m16 = _staves(1400, 1100, (200, 520, 840), thick=1)
    for seed in (7, 8, 11):     # 8 and 11 lost 56 % and 84 % of the staff line before the guard
        ph, mapx, mapy, info = camera.photo(page, np.random.default_rng(seed), profile="scan_app", region=(150, 700))
        on = cv2.remap((m16 > 0).astype(np.float32), mapx, mapy, cv2.INTER_LINEAR, borderValue=0) > 0.6
        assert on.sum() > 500
        assert np.mean(ph[on] >= 250) < 0.3, info["flat"]


def _write(folder, n, img, mask, blur, S=12.0, profile="lowq"):
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{n}.png"), img)
    cv2.imwrite(str(folder / f"{n}.mask.png"), mask)
    gt = {"degraded": {"kind": "camera", "photo": {"profile": profile, "S": S, "blur": blur}}}
    (folder / f"{n}.json").write_text(json.dumps(gt), encoding="utf-8")


def test_audit_moves_overblurred_and_washed_out_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    img, mask = _staves(200, 600, (60,))
    cam = tmp_path / "camera"
    _write(cam, "000000", img, mask, [1.2, 1.8])                        # 0.15 space: kept
    _write(cam, "000001", img, mask, [3.0, 4.0])                        # 0.33 space: past the cap
    washed = img.copy()
    washed[(mask & STAFF) > 0] = 255
    _write(cam, "000002", washed, mask, [1.2, 1.8])                     # staff lines gone
    assert M.washed_staff(img, mask) == 0.0 and M.washed_staff(washed, mask) == 1.0
    bad = M.audit(move=True, log=lambda m: None)
    assert sorted((b[0], b[1]) for b in bad) == [("000001", "blur"), ("000002", "washed")]
    assert sorted(p.name for p in cam.glob("*.json")) == ["000000.json"]
    dst = tmp_path / "_excluded" / "camera_blur"
    assert len(list(dst.glob("*.mask.png"))) == 2
    assert (dst / "list.tsv").read_text(encoding="utf-8").count("\n") == 3
