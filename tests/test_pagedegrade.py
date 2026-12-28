"""The page bench's degradations (train/pagedegrade.py) keep what the truth
needs: every kind gives a gray image whose staff spacing is the one it
reports, a video frame says how many systems it shows, and the same seed
gives the same image."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))

import pagedegrade  # noqa: E402
from primavista import geometry  # noqa: E402


def _page():
    """A clean page raster as render.py gives it: 20 px per space, 5 staves."""
    img = np.full((2400, 1700), 255, np.uint8)
    rows = []
    for i in range(5):
        top = 200 + i * 420
        for k in range(5):
            cv2.line(img, (120, top + 20 * k), (1580, top + 20 * k), 0, 2)
        for x in range(220, 1540, 70):
            y = top + 10 * ((x // 70) % 9)
            cv2.ellipse(img, (x, y), (12, 9), -20, 0, 360, 0, -1)
            cv2.line(img, (x + 11, y), (x + 11, y - 70), 0, 2)
        rows.append((top, top + 80))
    return img, rows


@pytest.mark.parametrize("kind", pagedegrade.KINDS)
def test_each_kind_keeps_the_staff_spacing_it_reports(kind):
    page, rows = _page()
    img, info = pagedegrade.degrade_page(page, np.random.default_rng([7, 1]), kind, rows)
    assert img.dtype == np.uint8 and img.ndim == 2
    S = geometry.grey_spacing(img)
    assert S is not None and abs(S - info["S"]) < 0.15 * info["S"]
    if kind == "video":
        assert 1 <= info["systems"] <= len(rows)


def test_same_seed_same_image():
    page, rows = _page()
    a, _ = pagedegrade.degrade_page(page, np.random.default_rng([3, 2]), "photo", rows)
    b, _ = pagedegrade.degrade_page(page, np.random.default_rng([3, 2]), "photo", rows)
    assert np.array_equal(a, b)
