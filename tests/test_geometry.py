"""Page geometry: staves are followed strip by strip as curves, so bent,
tilted, blurred and faint staves are found and straightened; a page the old
straight-line finder already reads well is left exactly as it was."""
import cv2
import numpy as np
import pytest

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


def test_staves_fading_down_a_photographed_page_all_stay():
    # ink fading from black at the top to light grey at the bottom (a photo
    # lit or focused unevenly): binarizing drops the last staff's lines
    # where it keeps its neighbour's, yet it is no show-through (its lines
    # are about as dark as the staff's next to it)
    img, truth = _page(n=6, S=12.0, gap=7.0)
    k = np.linspace(1.0, 50 / 255.0, img.shape[0])[:, None]
    img = cv2.GaussianBlur(255 - (255 - img.astype(np.float32)) * k, (0, 0), 1.2)
    img = np.clip(img, 0, 255).astype(np.uint8)
    found = geometry.find_staves(img)
    assert [round(t["top"]) for t in found] == [round(c[0](700)) for c in truth]
    assert min(t["ink"] for t in found) < geometry.SHOW_THROUGH    # (binarizing lost it)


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


def _dashed_page(S=12.0, seed=0, kinds=((None, None), (3.0, 1.2), (1.2, 0.6), (1.2, 0.6), (None, None), (1.0, 0.5))):
    """Six staves, some with lines broken into dashes (as binarizing breaks
    thin lines on a low-resolution scan): (dash, gap) in spaces, None solid."""
    rng = np.random.default_rng(seed)
    w, gap = 1400, 7.0
    img = np.full((int(300 + len(kinds) * (4 + gap) * S), w), 255, np.uint8)
    tops, top = [], 140.0
    for d, g in kinds:
        tops.append(top)
        for k in range(5):
            y = int(round(top + k * S))
            if d is None:
                cv2.line(img, (60, y), (w - 60, y), 0, 1)
                continue
            x = 60 + int(rng.integers(0, int((d + g) * S)))
            while x < w - 60:
                L = int(d * S * rng.uniform(0.7, 1.3))
                cv2.line(img, (x, y), (min(w - 60, x + L), y), 0, 1)
                x += L + int(g * S * rng.uniform(0.7, 1.3))
        for x in range(140, w - 100, 42):
            yy = int(top + rng.integers(-2, 11) * S / 2)
            cv2.ellipse(img, (x, yy), (7, 5), -20, 0, 360, 0, -1)
            cv2.line(img, (x + 6, yy), (x + 6, yy - int(3.3 * S)), 0, 1)
        top += (4 + gap) * S
    return img, tops


def test_staves_whose_lines_binarizing_broke_into_dashes_are_found(monkeypatch):
    img, tops = _dashed_page()
    found = geometry.find_staves(img)
    assert [round(t["top"]) for t in found] == [round(t) for t in tops]
    # without the second look (gaps bridged) the dashed staves are lost
    monkeypatch.setattr(geometry, "BROKEN", 0.0)
    assert len(geometry.find_staves(img)) < len(tops)


def test_a_page_whose_every_staff_binarizing_broke_into_dashes_is_read():
    # a 1-bit scan of a thin-lined print: no staff keeps a line long enough
    # for the first look, so no staff of the first reading can call for the
    # second one; the page is then read with the gaps bridged
    img, tops = _dashed_page(kinds=((1.2, 0.6), (1.0, 0.5), (1.2, 0.6), (1.0, 0.5)))
    found = geometry.find_staves(img)
    assert [round(t["top"]) for t in found] == [round(t) for t in tops]
    pg = pages.prepare_page(pages.PageSource("p", img), None)
    assert len(pg.staves) == len(tops)


def test_a_curled_page_the_page_dewarp_took_is_straightened_by_its_staves():
    # the page-wide dewarp (one vertical shift per column) leaves a curled
    # page's staves bowing a little; where the tracked staves still bow more
    # than BOW_MAX they straighten the page themselves, so every system crop
    # comes out level
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
    import eval_pages
    img, truth = _page(bend=14)
    pg = pages.prepare_page(pages.PageSource("page 1", img), None)
    assert [len(s) for s in pg.systems] == [1] * len(truth)
    assert max(eval_pages.bow(c) for c in pg.crops()) < 0.1


def test_a_staff_read_a_line_off_does_not_overrule_the_tracks():
    # the first reading of a curled photo found a piece of a staff a line
    # and a bit off (its five lines from a beam down) beside the real staves;
    # it is no staff the tracks lost (one lies right there), so the tracks,
    # which follow every staff, win
    from primavista import staves as staves_
    img, truth = _page(n=2)
    dark = staves_.binarize(img)
    tracks = geometry.find_staves(img, dark)
    assert len(tracks) == 2
    keys = ("ys", "top", "bot", "S", "lw", "x0", "x1")
    first = [{k: t[k] for k in keys} for t in tracks]
    S = first[0]["S"]
    off = dict(first[0], ys=[y + 1.3 * S for y in first[0]["ys"]], top=first[0]["top"] + 1.3 * S,
               bot=first[0]["bot"] + 1.3 * S, x0=500, x1=900)
    got, warp = pages.track_staves(img, dark, first[:1] + [off] + first[1:], None)
    assert len(got) == 2 and warp is None
    # a staff the tracks really lost (none near it) still keeps the first reading
    lost = dict(first[1], ys=[y + 8 * S for y in first[1]["ys"]], top=first[1]["top"] + 8 * S,
                bot=first[1]["bot"] + 8 * S)
    got, _ = pages.track_staves(img, dark, first + [lost], None)
    assert len(got) == 3
    # and so does a whole staff a track left (the track gone astray along beams)
    whole = dict(first[1], ys=[y + 2 * S for y in first[1]["ys"]], top=first[1]["top"] + 2 * S,
                 bot=first[1]["bot"] + 2 * S)
    got, _ = pages.track_staves(img, dark, first[:1] + [whole], None)
    assert [round(o["top"]) for o in got] == [round(first[0]["top"]), round(whole["top"])]
    # with no first reading at all (a camera image) the tracks stand
    got, _ = pages.track_staves(img, dark, [], None)
    assert len(got) == 2


@pytest.mark.parametrize("tilt,bend,gap", [(0.04, 0, (400, 900)), (0.0, 30, (200, 600)), (0.02, 20, (500, 950))])
def test_a_staff_a_glare_spot_cut_in_two_on_a_bent_page_is_one_staff(tilt, bend, gap):
    # a glare spot washed out the middle of one staff of a tilted or curled
    # photo: its two pieces lie at different heights because the page's
    # lines rise or fall in between, as the staves above and below show
    img, truth = _page(n=3, tilt=tilt, bend=bend)
    curves = truth[1]
    for x in range(*gap):
        img[int(curves[0](x) - 14):int(curves[4](x) + 14), x] = 255
    found = geometry.find_staves(img)
    assert len(found) == 3
    assert all(st["x0"] < 80 and st["x1"] > 1320 for st in found)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_staff_ends_where_its_lines_do_not_in_a_speckled_margin(seed):
    # a photographed page's shaded margin, speckled by binarizing, a space
    # and a bit beside the staves' start: its speckle passes for lines here
    # and there, and the gap bridging (meant for a clef and key) ran the
    # staves on into it; a space of bare paper now stops them
    img, truth = _page(n=3, seed=seed)
    img[:, :200] = 255
    for c in truth:
        cv2.line(img, (200, int(c[0](200))), (200, int(c[4](200))), 0, 2)
    strip = np.random.default_rng(seed).random((img.shape[0], 75)) < 0.3
    img[:, 110:185][strip] = 0
    found = geometry.find_staves(img)
    assert len(found) == 3
    assert all(abs(st["x0"] - 200) <= 4 for st in found)


@pytest.mark.parametrize("s_left,s_right,gap", [(18.6, 21.4, (600, 800)), (18.4, 21.6, (500, 900))])
def test_pieces_of_a_staff_measured_apart_are_one_staff(s_left, s_right, gap):
    # a staff crowded with beams and ledger lines, its lines lost between
    # two pieces: each piece measures its spacing a little off the page's,
    # one under it and one over (more than a tenth apart from each other),
    # yet both are near the page's spacing and at one height: one staff
    img = np.full((1100, 1500), 255, np.uint8)
    for k, top in enumerate((100, 300, 500, 700, 900)):
        for i in range(5):
            if k == 2:
                cv2.line(img, (100, int(top + i * s_left)), (gap[0], int(top + i * s_left)), 0, 2)
                cv2.line(img, (gap[1], int(top + i * s_right)), (1400, int(top + i * s_right)), 0, 2)
            else:
                cv2.line(img, (100, top + i * 20), (1400, top + i * 20), 0, 2)
        rng = np.random.default_rng(k)
        for x in range(160, 1400, 70):
            y = int(top + rng.integers(0, 9) * 10)
            cv2.ellipse(img, (x, y), (10, 7), -20, 0, 360, 0, -1)
            cv2.line(img, (x + 9, y), (x + 9, y - 60), 0, 2)
    found = geometry.find_staves(img)
    assert len(found) == 5
    assert abs(found[2]["x0"] - 100) <= 4 and abs(found[2]["x1"] - 1400) <= 4


def test_a_staff_cut_by_the_image_edge_is_measured_without_error():
    # a photo's frame cuts through the top staff: its top line lies on the
    # image's first row, so the rows around it run past the edge
    img = np.full((300, 800), 255, np.uint8)
    S = 20
    for top in (1, 150):
        for i in range(5):
            cv2.line(img, (50, top + i * S), (750, top + i * S), 0, 2)
    staves = [{"ys": [float(top + i * S) for i in range(5)], "top": float(top), "bot": float(top + 4 * S),
               "S": float(S), "x0": 50, "x1": 750} for top in (1, 150)]
    xs, c, d = geometry.line_contrast(img, staves[0])
    assert len(xs) == len(c) > 0 and (c > 0).all()
    assert geometry.restore_ink(img, staves).shape == img.shape


def test_a_track_with_a_long_gap_does_not_bulge_between_its_samples():
    # a staff seen in one strip, then not for forty spaces, then in five
    # strips (a photo's glare, a blurred stretch): a cubic through those
    # samples swings six spaces away where nothing was seen, which put the
    # staff (and the curl warp built from it) far off its lines
    S = 11.2
    xs = [336, 819, 840, 861, 882, 903]
    ys = [224, 224, 230, 229, 228, 226]
    p = geometry._fit(xs, ys, 1200, S)
    grid = np.linspace(336, 903, 200)
    assert np.abs(np.polyval(p, grid) - np.interp(grid, xs, ys)).max() <= S
    # dense samples along a bent line keep their curve
    xd = np.arange(100, 1100, 22)
    yd = 300 + 40 * np.sin((xd - 100) / 1000 * np.pi)
    pd = geometry._fit(xd, yd, 1200, 20.0)
    assert len(pd) == 4 and np.abs(np.polyval(pd, xd) - yd).max() < 2


def _curl_track(pts, x0, x1, S):
    """A track whose top line runs through pts (x, y) and its lines S apart."""
    xs, ys = zip(*pts)
    top = np.polyfit(xs, ys, len(pts) - 1)
    polys = [top + np.r_[np.zeros(len(top) - 1), k * S] for k in range(5)]
    xm = 0.5 * (x0 + x1)
    ys5 = [float(np.polyval(p, xm)) for p in polys]
    return {"polys": polys, "span": (float(min(xs)), float(max(xs))), "x0": x0, "x1": x1,
            "top": ys5[0], "bot": ys5[4], "S": S}


def test_a_curled_staff_found_again_along_its_end_overlaps_it():
    # page bench 0038 curl: the page's corner lifted, a staff rises four
    # spaces over its last third, and a short track along its end lies on
    # its lines. Their tops, each at its own middle, lie five spaces apart;
    # in the columns both cover, on each other: one staff, found twice (kept
    # both, the warp folded the page there and a ghost staff came out)
    S = 15.0
    long = _curl_track([(330, 760), (1365, 714), (2400, 600)], 317, 2354, S)
    short = _curl_track([(2220, 634), (2400, 608)], 1990, 2393, S)
    assert abs(long["top"] - short["top"]) > 4 * S
    assert geometry._overlap(short, long, 1.6 * S)
    # the next staff down the same curl, five spaces below it, does not
    below = _curl_track([(330, 760 + 9 * S), (1365, 714 + 9 * S), (2400, 600 + 9 * S)], 317, 2354, S)
    assert not geometry._overlap(short, below, 1.6 * S)
    assert not geometry._overlap(long, below, 1.6 * S)
