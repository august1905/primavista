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


def _page(line=2):
    """A clean page raster as render.py gives it: 20 px per space, 5 staves
    (staff lines `line` px thick)."""
    img = np.full((2400, 1700), 255, np.uint8)
    rows = []
    for i in range(5):
        top = 200 + i * 420
        for k in range(5):
            cv2.line(img, (120, top + 20 * k), (1580, top + 20 * k), 0, line)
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


def test_a_page_rendered_without_margin_gets_paper_around_it():
    # a brace on the raster's edge would touch the table in a photo: every
    # page keeps at least PAGE_MARGIN spaces of paper around its ink
    import pagebench
    img, _ = _page()
    img[300:900, 0:6] = 0                          # a brace cut by the left edge
    out, top = pagebench.with_margin(img)
    m = int(round(pagebench.PAGE_MARGIN * 20))
    cols = np.nonzero((out < 128).any(0))[0]
    assert top == 0 and cols[0] == m and out.shape[1] == img.shape[1] + m
    again, top2 = pagebench.with_margin(out)
    assert again is out and top2 == 0              # a page with margins stays as it is


@pytest.mark.parametrize("seed", [0, 9, 116])
def test_a_binarized_scan_keeps_its_staff_lines(seed):
    # the photocopy look: 1 px staff lines (as the page renders draw them),
    # printed light and scanned small, all fell under a fixed threshold and
    # the page no longer showed its pitches; the threshold now sits above
    # the grey of the page's own staff lines
    page, rows = _page(line=1)
    img, info = pagedegrade.degrade_page(page, np.random.default_rng([seed, 1]), "scan", rows)
    assert "binarized" in info
    assert len(geometry.find_staves(img)) == len(rows)
