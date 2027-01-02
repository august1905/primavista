"""Staff lines that tilt or bend away from the staff's start row are followed
strip by strip (staff._follow_lines). Regression: on scanned systems whose
lines fall towards the right end (a slight hook of the page, or the system
not quite level), the finder searched every strip in a fixed window about
the start row; past it the strips lost the lines, or took the comb a line
off. The staff then ended early, and the notes beyond were pitched against
rows half a space to a space off (OLiMPiC dev, low-resolution scans:
pitches a step or a third off at the end of the system)."""
import cv2
import numpy as np

from primavista import staff

IL, W, H = 20.0, 1900, 520
TOPS = (140.0, 140.0 + 9 * IL)
X0, X1 = 60, W - 20


def _image(drop=0.0, tilt=0.0, frac=0.25):
    """Two staves: level, then falling by `drop` spaces over the last `frac`
    of the width (a bend), and/or `tilt` spaces from end to end."""
    xs = np.arange(X0, X1)
    xb = W * (1 - frac)
    t = np.clip((xs - xb) / (W - xb), 0, 1)
    off = drop * IL * t * t + tilt * IL * (xs - X0) / (X1 - X0)
    img = np.full((H, W), 255, np.uint8)
    rows = []
    for top in TOPS:
        lines = []
        for k in range(5):
            y = top + k * IL + off
            lines.append(y)
            yi = np.round(y).astype(int)
            img[yi - 1, xs] = 0
            img[yi, xs] = 0
        rows.append(np.array(lines))
        for x in range(200, W - 40, 150):                     # heads and stems
            yy = int(top + 2.5 * IL + off[x - X0])
            cv2.ellipse(img, (x, yy), (11, 8), -20, 0, 360, 0, -1)
            cv2.line(img, (x + 10, yy), (x + 10, int(yy - 3.3 * IL)), 0, 2)
    return img, rows


def _worst(found, rows, x_from):
    return max(abs(s.line_y(k, x) - r[k][x - X0]) for s, r in zip(found.staves, rows)
               for k in range(5) for x in range(x_from, X1, 10)) / IL


def test_a_tilted_system_is_measured_to_its_end():
    img, rows = _image(tilt=1.5)
    found = staff.find_staves(img)
    assert len(found.staves) == 2
    assert all(s.x1 >= X1 - 10 for s in found.staves)
    assert _worst(found, rows, X0 + 20) < 0.15


def test_lines_bending_down_at_the_end_are_followed():
    for drop in (0.5, 0.8):
        img, rows = _image(drop=drop)
        found = staff.find_staves(img)
        assert len(found.staves) == 2
        assert all(s.x1 >= X1 - 10 for s in found.staves), drop
        assert _worst(found, rows, X0 + 20) < 0.15, drop


def test_level_staves_are_measured_in_the_fixed_window():
    """A level staff never takes the following pass (its readings stay as they were)."""
    img, rows = _image()
    called = []
    orig = staff._follow_lines
    try:
        staff._follow_lines = lambda *a: called.append(1) or orig(*a)
        found = staff.find_staves(img)
    finally:
        staff._follow_lines = orig
    assert not called
    assert _worst(found, rows, X0 + 20) < 0.1
