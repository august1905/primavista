"""Staves whose lines are too faint, broken or gone to measure are found from
the network's clefs and staff-line mask (staff.rescue). Regression: four bench
lines of an old print (0115, 0220, 0238, 0296: lines thinned away by the scan)
were "no staff found" and read nothing."""
import cv2
import numpy as np

from primavista import staff

IL = 20.0
TOPS = (170.0, 420.0)            # the chunk layout: first staff 8.5 spaces down


def _image(lines=True, w=1200, h=640):
    img = np.full((h, w), 255, np.uint8)
    for top in TOPS:
        if lines:
            for k in range(5):
                y = int(round(top + k * IL))
                cv2.line(img, (30, y), (w - 30, y), 0, 2)
        for i, x in enumerate(range(150, w - 100, 90)):     # heads on lines and spaces
            y = int(round(top + (i % 9) * IL / 2))
            cv2.ellipse(img, (x, y), (11, 8), -20, 0, 360, 0, -1)
    return img


def _objects(clef_shift=0.0):
    """Network output: start clefs and noteheads, (cls, name, cx, cy, w, h, score)."""
    objs = [(21, "clef_G", 70.0, TOPS[0] + 2.12 * IL + clef_shift, 28, 140, 0.9),
            (22, "clef_F", 70.0, TOPS[1] + 1.66 * IL + clef_shift, 28, 70, 0.9)]
    for top in TOPS:
        for i, x in enumerate(range(150, 1100, 90)):
            objs.append((0, "notehead_black", float(x), top + (i % 9) * IL / 2, 22, 16, 0.95))
    return objs


def test_visible_lines_need_no_rescue():
    img = _image()
    found = staff.find_staves(img)
    assert len(found.staves) == 2
    assert staff.rescue(img, found, _objects()) is found


def test_staves_with_no_lines_are_placed_from_their_clefs():
    img = _image(lines=False)
    found = staff.find_staves(img)
    assert not found.staves
    got = staff.rescue(img, found, _objects())
    assert [round(s.top) for s in got.staves] == [170, 420]
    assert all(abs(s.interline - IL) < 0.01 for s in got.staves)


def test_noteheads_correct_a_clef_placed_a_little_off():
    """The clef's place differs by font (+-0.1 space); the heads of its staff
    sit on the half-space grid and pull the staff onto it."""
    got = staff.rescue(_image(lines=False), staff.find_staves(_image(lines=False)), _objects(clef_shift=3.0))
    assert [round(s.top) for s in got.staves] == [170, 420]


def test_a_clef_without_music_makes_no_staff():
    img = np.full((640, 1200), 255, np.uint8)
    objs = [o for o in _objects() if o[1].startswith("clef")]
    found = staff.find_staves(img)
    assert not staff.rescue(img, found, objs).staves


def test_the_network_line_mask_finds_faint_lines():
    """Lines the pixel finder can't see (too light) but the network marks."""
    img = _image(lines=False)
    mask = np.zeros(img.shape, np.uint8)
    for top in TOPS:
        for k in range(5):
            y = int(round(top + k * IL))
            cv2.line(mask, (30, y), (1170, y), 255, 2)
    got = staff.rescue(img, staff.find_staves(img), _objects(), line_mask=mask)
    assert [round(s.top) for s in got.staves] == [170, 420]
    assert not any(getattr(s, "synthetic", False) for s in got.staves)   # measured, not placed
