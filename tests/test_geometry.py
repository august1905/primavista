"""Page geometry: staves are followed strip by strip as curves, so bent,
tilted, blurred and faint staves are found and straightened; a page the old
straight-line finder already reads well is left exactly as it was."""
import cv2
import numpy as np

from primavista import geometry, pages


def _page(n=4, S=12.0, bend=0.0, tilt=0.0, w=1400, lines=0, notes=0, beams=False,
          chords=False, blur=0.0, seed=0, gap=7.0):
    """A white page with n staves (lines `lines` grey, notes `notes` grey):
    each line y(x) = top + k S + bend sin(pi x / w) + tilt x. Returns the
    image and each staff's five line curves (functions of x)."""
    rng = np.random.default_rng(seed)
    h = int(160 + n * (4 + gap) * S + abs(bend) + abs(tilt) * w + 160)
    img = np.full((h, w), 255, np.uint8)
    x0, x1 = 60, w - 60
    xs = np.arange(x0, x1)
    truth = []
    top = 140.0
    lw = max(1, int(round(S / 10)))
    for _ in range(n):
        curves = []
        for k in range(5):
            f = (lambda t, k=k, top=top: top + k * S + bend * np.sin(np.pi * t / w) + tilt * t)
            pts = np.stack([xs, f(xs)], 1).round().astype(np.int32)
            cv2.polylines(img, [pts], False, lines, lw)
            curves.append(f)
        truth.append(curves)
        mid = curves[2]
        for x in range(x0 + 80, x1 - 40, int((2.5 if chords else 3.5) * S)):
            k = rng.integers(-2, 11)
            y = mid(x) + (k - 4) * S / 2
            if chords:          # a cluster filling three of the four spaces
                for d in range(3):
                    yd = curves[0](x) + (d + 0.5 + (k % 2)) * S
                    cv2.ellipse(img, (x, int(yd)), (int(0.65 * S), int(0.5 * S)), -20, 0, 360, notes, -1)
            else:
                cv2.ellipse(img, (x, int(y)), (int(0.6 * S), int(0.45 * S)), -20, 0, 360, notes, -1)
            cv2.line(img, (x + int(0.55 * S), int(y)), (x + int(0.55 * S), int(y - 3.5 * S)), notes, lw + 1)
        if beams:
            for xb in range(x0 + 80, x1 - 200, int(14 * S)):
                yb = mid(xb) - 4.5 * S
                cv2.line(img, (xb, int(yb)), (xb + int(10 * S), int(yb - S)), notes, int(0.5 * S))
        cv2.line(img, (x0, int(curves[0](x0))), (x0, int(curves[4](x0))), lines, lw + 1)
        top += (4 + gap) * S
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return img, truth


def _err(staff, curves):
    """Largest distance (px) between found and true lines over the staff."""
    xs = np.linspace(staff["x0"] + 5, staff["x1"] - 5, 50)
    lo, hi = staff["span"]
    return max(float(np.abs(np.polyval(p, np.clip(xs, lo, hi)) - f(xs)).max())
               for p, f in zip(staff["polys"], curves))


def test_bent_and_tilted_staves_are_followed_as_curves():
    img, truth = _page(bend=14, tilt=0.02)
    found = geometry.find_staves(img)
    assert len(found) == len(truth)
    for st, curves in zip(found, truth):
        assert _err(st, curves) < 1.5
        assert st["x0"] < 80 and st["x1"] > 1320


def test_straightened_staves_are_level():
    img, truth = _page(bend=14, tilt=0.01)
    found = geometry.find_staves(img)
    assert min(geometry.bow(s) for s in found) > 1.0
    flat = geometry.StaffWarp(found, img.shape).apply(img)
    again = geometry.find_staves(flat)
    assert len(again) == len(truth)
    assert max(geometry.bow(s) for s in again) < 0.15


def test_faint_lines_under_black_beams_and_notes():
    # the comb's threshold follows the page's line strength, not its
    # darkest strokes: grey lines among black beams are still lines
    img, truth = _page(lines=130, notes=0, beams=True, blur=0.8)
    assert len(geometry.find_staves(img)) == len(truth)


def test_lines_binarizing_loses_are_measured_on_the_grey_image():
    # blurred grey lines vanish when binarized: the spacing measured from
    # runs of ink is then that of the beams; the grey image still has it
    img, truth = _page(lines=110, notes=0, beams=True, blur=1.2)
    assert abs(geometry.grey_spacing(img) - 12) < 0.3
    assert len(geometry.find_staves(img)) == len(truth)


def test_grey_spacing_is_one_space_not_one_staff():
    img, _ = _page(n=8, S=9.0, w=1100, gap=6.0)
    assert abs(geometry.grey_spacing(img) - 9) < 0.3


def test_dense_chords_between_the_lines_are_still_a_staff():
    img, truth = _page(chords=True, blur=1.2)
    assert len(geometry.find_staves(img)) == len(truth)


def test_the_back_page_showing_through_is_not_a_staff():
    # a thin page: the back's staves, mirrored and faint, between the front's
    img, truth = _page(n=3, S=12.0, gap=14.0)
    back = np.roll(img, int(9 * 12), axis=0)[:, ::-1]     # in the middle of the gaps
    ghost = np.minimum(img, (255 - 0.25 * (255 - back.astype(np.float32))).astype(np.uint8))
    found = geometry.find_staves(ghost)
    assert [round(t["top"]) for t in found] == [round(c[0](700)) for c in truth]


def test_a_dark_striped_area_is_not_a_staff():
    # five dark lines on a dark band (video footage, a keyboard's edge)
    img = np.full((600, 1000), 255, np.uint8)
    img[200:320, 100:900] = 70
    for k in range(5):
        cv2.line(img, (100, 220 + 20 * k), (900, 220 + 20 * k), 0, 2)
    assert geometry.find_staves(img) == []


def test_a_fan_of_beams_between_two_staves_is_not_a_staff():
    # five thick beams, evenly spaced and slowly diverging, across a third
    # of the system between treble and bass: a comb of five lines, but
    # short, thick and at another spacing than the page's staves
    img, truth = _page(n=2, S=12.0, gap=9.0)
    y = int(truth[0][4](0) + 2.5 * 12)
    for k in range(5):
        cv2.line(img, (400, y + int(k * 9.5)), (850, y + int(k * 11)), 0, 6)
    assert len(geometry.find_staves(img)) == 2


def test_a_stack_of_ledger_lines_on_a_staff_is_not_another_staff():
    # an 8va passage: five ledger lines above the staff at its own spacing,
    # under a run of notes, ending on the staff's top line
    img, truth = _page(n=2, S=12.0, gap=9.0)
    top = int(truth[0][0](0))
    for x in range(700, 1300, 30):
        for k in range(1, 6):
            cv2.line(img, (x - 10, top - 12 * k), (x + 10, top - 12 * k), 0, 1)
        cv2.ellipse(img, (x, top - 72), (7, 5), -20, 0, 360, 0, -1)
    found = geometry.find_staves(img)
    assert [round(t["top"]) for t in found] == [round(c[0](700)) for c in truth]


def test_ledger_lines_a_space_above_the_staff_are_not_another_staff():
    # high notes over a short passage: ledger lines from one space above the
    # staff upward, the staff's own grid continued
    img, truth = _page(n=2, S=12.0, gap=9.0)
    top = int(truth[1][0](0))
    for x in range(500, 760, 26):
        for k in range(1, 6):
            cv2.line(img, (x - 10, top - 12 * k), (x + 10, top - 12 * k), 0, 1)
        cv2.ellipse(img, (x, top - 66), (7, 5), -20, 0, 360, 0, -1)
        cv2.line(img, (x + 7, top - 66), (x + 7, top + 6), 0, 1)
    assert len(geometry.find_staves(img)) == 2


def test_a_staff_broken_by_a_dense_passage_is_one_staff():
    # the lines vanish under a wide black cluster: one staff, not two pieces
    img, truth = _page(n=2, S=12.0, gap=9.0)
    y0, y1 = int(truth[0][0](0)) - 5, int(truth[0][4](0)) + 5
    img[y0:y1, 640:760] = 0
    found = geometry.find_staves(img)
    assert len(found) == 2
    assert found[0]["x0"] < 100 and found[0]["x1"] > 1300


def test_rotating_a_grey_page_keeps_its_paper_paper():
    # the corners a rotation adds take the paper's tone: white corners on
    # grey paper made binarizing take the paper for ink
    from primavista import staves as staves_
    img, truth = _page(n=6, S=10.0, gap=4.0, seed=3)
    noise = np.random.default_rng(0).normal(0, 6, img.shape)            # the paper's grain
    grey = np.clip(60 + img * (145 / 255) + noise, 0, 255).astype(np.uint8)   # ink 60, paper ~205
    assert staves_.binarize(grey).mean() < 0.2
    r = pages.rotate(grey, 3.0)
    assert staves_.binarize(r).mean() < 0.2


def test_lone_staves_on_a_small_slightly_bent_scan():
    # an old scan at ~9 px per space with a slight bend: the straight
    # whole-width projection lost most staves here; all are found now
    img, truth = _page(n=8, S=9.0, bend=5, tilt=0.003, w=1100, gap=6.0, blur=0.8)
    pg = pages.prepare_page(pages.PageSource("p", img), 1)
    assert len(pg.staves) == len(truth)


def test_a_straight_clean_page_is_left_exactly_as_it_was(monkeypatch):
    img, truth = _page(n=4)
    pg = pages.prepare_page(pages.PageSource("p", img), None)
    monkeypatch.setattr(pages, "track_staves", lambda g, dark, staves, warp: (staves, warp))
    old = pages.prepare_page(pages.PageSource("p", img), None)
    assert len(pg.staves) == len(truth)
    assert np.array_equal(pg.img, old.img)
    assert pg.boxes == old.boxes
