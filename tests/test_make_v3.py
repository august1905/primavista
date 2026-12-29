"""train_v3 bookkeeping (train/make_v3.py): re-degraded oldprint lines come
only from generated music (or MuseScore lines), keep their truth and pixel
grid, and count apart from rendered jobs when a lane resumes."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))

import make_v3 as M  # noqa: E402
import taxonomy as T  # noqa: E402


def _line(kind):
    img = np.full((200, 600), 255, np.uint8)
    mask = np.zeros(img.shape, np.uint16)
    for k in range(5):
        y = 60 + 20 * k
        img[y - 1:y + 1, 20:580] = 0
        mask[y - 1:y + 1, 20:580] |= np.uint16(1 << T.MASK_BITS["staff_line"])
    gt = {"source": {"kind": kind, "seed": 1}, "render": {"font": "Leipzig"}, "layout": {"n_staves": 1, "S": 20},
          "size": [200, 600], "notes": [], "checks": {"problems": []}}
    return img, mask, gt


def test_redeg_takes_generated_lines_only(tmp_path, monkeypatch):
    for k, kind in enumerate(("gen", "corpus", "gen")):
        img, mask, gt = _line(kind)
        cv2.imwrite(str(tmp_path / f"{k:06d}.png"), img)
        cv2.imwrite(str(tmp_path / f"{k:06d}.mask.png"), mask)
        (tmp_path / f"{k:06d}.json").write_text(json.dumps(gt), encoding="utf-8")
    monkeypatch.setattr(M, "TRAIN_V1", tmp_path)
    monkeypatch.setattr(M, "_REDEG", None)
    assert sorted(M.redeg_order()) == ["000000", "000001", "000002"]
    out, fails = M.redeg_samples(M.REDEG_BASE, M.job_seed("oldprint", M.REDEG_BASE, False))
    assert len(out) == 2 and fails == {"redeg_not_generated": 1}
    for img, mask, gt in out:
        assert img.shape == (200, 600) and img.dtype == np.uint8 and mask.dtype == np.uint16
        assert gt["loader_mix"] == M.LOADER_MIX_DONE and gt["degraded"]["kind"] == "oldprint"
        assert gt["source"]["licence"] == "generated" and gt["degraded"]["from"].startswith("train/")


def test_state_counts_redeg_apart(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    d = tmp_path / "oldprint"
    d.mkdir()
    recs = [{"job": 3, "id": "000000"}, {"job": 7, "id": "000001"},
            {"job": M.REDEG_BASE + 4, "id": "000002"}, {"job": M.REDEG_BASE + 4, "id": "000003"},
            {"job": M.REDEG_MS_BASE + 1, "id": "000004"}]
    (d / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    (d / "jobs_done.txt").write_text(f"3\n7\n9\n{M.REDEG_BASE + 4}\n{M.REDEG_BASE + 5}\n"
                                     f"{M.REDEG_MS_BASE + 1}\n{M.REDEG_MS_BASE + 2}\n")
    assert M._state("oldprint", False) == (5, 10, 2, M.REDEG_BASE + 6)
    assert M._state_ms("oldprint") == (1, M.REDEG_MS_BASE + 3)
