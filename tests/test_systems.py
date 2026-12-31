"""Staves are grouped into systems by what joins them on the page (the
system's left barline, brace or bracket, barlines through the gap), not by
counting: a missed staff never pairs the bass of one system with the treble
of the next, and pages mixing 3- and 2-staff systems keep both."""
import cv2
import numpy as np

from primavista import pages, staves as staves_

S = 20          # staff space (px)
X0, X1 = 160, 1560


def _page(systems, gap_in=6.0, gap_sys=7.0, h=2200, faint=(), unjoined=()):
    """A white page with `systems`: each a list of staff kinds, "v" a voice
    staff, "p" a piano staff (piano pairs get a brace and barlines through
    their gap; every system a left barline joining all its staves). Staves
    listed in `faint` (page order) are left out (lines too faint to find),
    their joints stay; systems listed in `unjoined` have no joint at all
    (a faded print). Returns the image and the staff tops drawn."""
    img = np.full((h, X0 + X1), 255, np.uint8)
    y, k, tops = 140, 0, []
    rng = np.random.default_rng(1)
    for si, sy in enumerate(systems):
        top0, rows = y, []
        for j, kind in enumerate(sy):
            if k not in faint:
                for i in range(5):
                    cv2.line(img, (X0, int(y + i * S)), (X1, int(y + i * S)), 0, 2)
                tops.append(y)
                # some notes and a clef-ish blob
                cv2.ellipse(img, (X0 + 40, int(y + 2 * S)), (12, 40), 0, 0, 360, 0, 4)
                for x in range(X0 + 150, X1 - 50, 90):
                    yy = int(y + rng.integers(0, 9) * S / 2)
                    cv2.ellipse(img, (x, yy), (11, 8), -20, 0, 360, 0, -1)
                    cv2.line(img, (x + 10, yy), (x + 10, yy - int(3.5 * S)), 0, 2)
            rows.append((y, kind))
            y += 4 * S + gap_in * S
            k += 1
        bot = rows[-1][0] + 4 * S
        y = bot + gap_sys * S
        joined = si not in unjoined
        # the system's left barline
        if joined:
            cv2.line(img, (X0, int(top0)), (X0, int(bot)), 0, 3)
        # a measure number above it, as engravers print them
        cv2.putText(img, str(len(tops)), (X0, int(top0 - 1.2 * S)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        # piano: a brace and barlines through the gap
        for (ya, ka), (yb, kb) in zip(rows, rows[1:]):
            if ka == kb == "p" and joined:
                t, b = int(ya), int(yb + 4 * S)
                pts = [(int(X0 - 18 - 14 * np.sin(np.pi * u) ** 0.5), int(t + (b - t) * u)) for u in np.linspace(0, 1, 60)]
                cv2.polylines(img, [np.array(pts, np.int32)], False, 0, 5)
                for x in range(X0 + 400, X1, 400):
                    cv2.line(img, (x, int(ya)), (x, int(yb + 4 * S)), 0, 2)
            else:
                for x in range(X0 + 400, X1, 400):
                    cv2.line(img, (x, int(ya)), (x, int(ya + 4 * S)), 0, 2)
                    cv2.line(img, (x, int(yb)), (x, int(yb + 4 * S)), 0, 2)
    return img, tops


def _systems(img, hint=None):
    pg = pages.prepare_page(pages.PageSource("page 1", img), hint)
    return [[round(s["top"] / S) for s in sy] for sy in pg.systems], pg


def test_piano_systems_close_together():
    img, tops = _page([["p", "p"]] * 4)
    got, _ = _systems(img)
    assert [len(s) for s in got] == [2, 2, 2, 2]


def test_a_missed_staff_does_not_shift_the_pairing():
    # the bass of system 2 is too faint to find: counting staves would pair
    # system 2's treble with system 3's treble, and so on down the page
    img, tops = _page([["p", "p"]] * 4, faint={3})
    got, _ = _systems(img, hint=2)
    assert [len(s) for s in got] == [2, 1, 2, 2]
    old = staves_.group_systems(pages.prepare_page(pages.PageSource("p", img), 2).staves, 2)
    assert [len(s) for s in old] != [2, 1, 2, 2]     # (what grouping by count did)


def test_voice_and_piano_systems_mixed_on_one_page():
    img, _ = _page([["v", "p", "p"], ["v", "p", "p"], ["p", "p"]])
    got, _ = _systems(img)
    assert [len(s) for s in got] == [3, 3, 2]


def test_single_staff_systems_are_found_without_a_hint():
    img, _ = _page([["v"]] * 6, gap_sys=6.0)
    got, _ = _systems(img)
    assert [len(s) for s in got] == [1] * 6


def test_a_hint_splits_a_bracket_spanning_two_systems():
    # a page whose systems are joined to each other (a bracket drawn too
    # long, a footnote rule): the staff count splits them
    img, _ = _page([["p", "p"]] * 2)
    cv2.line(img, (X0, 140), (X0, 140 + 30 * S), 0, 3)
    got, _ = _systems(img, hint=2)
    assert [len(s) for s in got] == [2, 2]


def test_a_staff_the_page_saw_is_put_back_in_its_system():
    # the system's own staff search finds the treble only (its bass is too
    # faint there); the page step saw both: the bass is placed where it was
    from primavista import reader, staff
    img, _ = _page([["p", "p"]], h=500)
    crop = img[40:420]
    found = staff.find_staves(crop)
    assert len(found.staves) == 2
    one = staff.System(found.staves[:1], found.width, found.height, found.interline)
    expect = {"n_staves": 2, "rows": [(st.top, st.interline, st.x0, st.x1) for st in found.staves]}
    got = reader._from_page(crop, one, expect)
    assert len(got.staves) == 2
    assert abs(got.staves[1].top - found.staves[1].top) < 1 and got.staves[1].index == 1
    # a staff it found itself is kept as found, none is added twice
    assert reader._from_page(crop, found, expect) is found


def test_a_system_whose_joint_faded_is_still_one_system():
    # nothing joins the staves of the second system: the page's usual staff
    # count (2, from the other systems) joins its two close staves
    img, _ = _page([["p", "p"]] * 3, unjoined={1})
    got, pg = _systems(img)
    assert [len(s) for s in got] == [2, 2, 2]
    assert not pg.links[2][0]           # (no joint was seen there)


def _hairpin_system(scale=0.75):
    """One piano system read alone, as a benchmark's system image: white
    margins around it, a decrescendo hairpin in the gap between the staves
    (its two strokes and their edges once passed for a small staff, which
    left the piano staves three systems of one)."""
    img, tops = _page([["p", "p"]], h=700)
    ymid = tops[0] + 7 * S
    for d in (-0.8, 0.8):
        cv2.line(img, (700, int(ymid + d * S)), (1100, int(ymid)), 0, 2)
    H, W = img.shape
    pad = np.full((int(H * 2.2), int(W * 1.1)), 255, np.uint8)
    pad[int(0.6 * H):int(0.6 * H) + H, int(0.05 * W):int(0.05 * W) + W] = img
    return cv2.resize(pad, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def test_a_hairpin_between_piano_staves_keeps_them_one_system(monkeypatch):
    img = _hairpin_system()
    for hint in (2, None):
        assert [len(s) for s in _systems(img, hint)[1].systems] == [2]
    # the same with the first staff reading alone (no strip tracking)
    monkeypatch.setattr(pages, "track_staves", lambda g, d, s, w: (s, w))
    for hint in (2, None):
        assert [len(s) for s in _systems(img, hint)[1].systems] == [2]


def test_a_reading_with_a_false_staff_between_piano_staves_loses():
    a = {"top": 100, "bot": 180, "S": 20.0}
    f = {"top": 220, "bot": 244, "S": 6.0}
    b = {"top": 300, "bot": 380, "S": 20.0}
    for hint in (2, None):
        assert pages._reading_key([a, b], [[a, b]], hint) > pages._reading_key([a, f, b], [[a], [f], [b]], hint)
    assert pages.true_size([a, f, b]) == [a, b]


def _edge(img, x_top, x_bot, width, blotches=0):
    """A dark band from the top of the page to its bottom (a scanner's dark
    border, the table beside a photographed page), slanting from x_top to
    x_bot, touching the staves' left ends; with light blotches in it (a
    table's grain), so no stroke can be followed down it."""
    h = img.shape[0]
    for y in range(h):
        x = int(round(x_top + (x_bot - x_top) * y / h))
        img[y, max(0, x - width):x] = 40
    rng = np.random.default_rng(2)
    for _ in range(blotches):
        y = int(rng.integers(0, h))
        x = int(round(x_top + (x_bot - x_top) * y / h)) - int(rng.integers(0, width))
        cv2.circle(img, (x, y), int(rng.integers(4, 12)), 235, -1)
    return img


def test_the_page_edge_beside_single_staves_does_not_join_them():
    for x_top, x_bot, blotches in ((X0 - 4, X0 - 4, 0), (X0 + 2, X0 - 40, 0), (X0 - 4, X0 - 4, 100)):
        img, _ = _page([["v"]] * 6, gap_sys=6.0)
        img = _edge(img, x_top, x_bot, 60, blotches)
        got, pg = _systems(img)
        assert [len(s) for s in got] == [1] * 6, (x_top, x_bot, [l[1] for l in pg.links])


def test_a_page_edge_does_not_undo_real_joints():
    img, _ = _page([["p", "p"]] * 3 + [["v", "p", "p"]])
    img = _edge(img, X0 - 30, X0 - 60, 40)
    got, _ = _systems(img)
    assert [len(s) for s in got] == [2, 2, 2, 3]


def _on_table(img, border=150, seed=3):
    """The page photographed lying on a dark, grainy table."""
    rng = np.random.default_rng(seed)
    h, w = img.shape
    out = np.full((h + 2 * border, w + 2 * border), 50, np.uint8)
    out = np.clip(out + rng.normal(0, 25, out.shape), 0, 255).astype(np.uint8)
    for _ in range(300):
        y, x = int(rng.integers(0, out.shape[0])), int(rng.integers(0, out.shape[1]))
        cv2.circle(out, (x, y), int(rng.integers(3, 14)), int(rng.integers(150, 240)), -1)
    out[border:border + h, border:border + w] = img
    return out


def test_the_table_around_a_photographed_page_is_cleared():
    # a page with a narrow margin, photographed on a dark grainy table
    img, _ = _page([["p", "p"]] * 3, h=1500)
    img = img[:, 90:]
    photo = _on_table(img, border=150)
    got, pg = _systems(photo)
    assert [len(s) for s in got] == [2, 2, 2]
    # the crops stop at the page's edge (within a space), not 3 spaces into
    # the table, and the table is paper now
    for y0, y1, x0, x1 in pg.boxes:
        assert x0 >= 150 - S
    k = pg.img.shape[0] / photo.shape[0]
    assert (pg.img[:int(140 * k)] < 128).mean() < 0.01
    # a page without anything around it is left alone
    from primavista import geometry
    assert geometry.outside_page(staves_.binarize(img), S) is None


def test_staff_ends_the_first_reading_cut_short_come_from_the_tracks():
    # on a curled photo the first reading measures a staff's ends along
    # rows and stops where the lines bend away from their row; the tracks
    # follow the lines to their real ends
    img, _ = _page([["v"]] * 3)
    dark = staves_.binarize(img)
    first, _ = pages.find_staves(img, None)
    short = [dict(s, x0=s["x0"] + 25 * S, x1=s["x1"] - 10 * S) for s in first]
    out, _ = pages.track_staves(img, dark, short, None)
    assert all(abs(o["x0"] - s["x0"]) <= S / 2 and abs(o["x1"] - s["x1"]) <= S / 2 for o, s in zip(out, first))
    # ends the tracks reach within 2 spaces stay as the first reading has them
    near = [dict(s, x0=s["x0"] + S, x1=s["x1"] - S) for s in first]
    out, _ = pages.track_staves(img, dark, near, None)
    assert [(o["x0"], o["x1"]) for o in out] == [(s["x0"], s["x1"]) for s in near]


def _glare(img, cx, cy, r, g=0.75, paper=None):
    """A specular spot on a photo: everything pushed towards white (paper: the
    paper's level, a number or an array of the image's shape)."""
    hh, ww = img.shape
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    k = g * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / r ** 2)
    x = img.astype(np.float32)
    if paper is not None:
        x = paper * x / 255.0
    return np.clip(x + k * (255.0 - x), 0, 255).astype(np.uint8), k


def test_ink_a_glare_spot_washed_out_is_dark_again():
    img, tops = _page([["v"]] * 5)
    cx, cy = (X0 + X1) // 2, int(tops[2] + 2 * S)
    photo, k = _glare(img, cx, cy, 6 * S, paper=215.0)
    got, pg = _systems(photo)
    assert [len(s) for s in got] == [1] * 5
    # the staff lines under the spot's middle are near black again (washed
    # out to ~200 they were) ...
    f = pg.img.shape[0] / photo.shape[0]
    ys = [int(round((tops[2] + i * S) * f)) for i in range(5)]
    xs = slice(int((cx - 2 * S) * f), int((cx + 2 * S) * f))
    assert np.median([pg.img[y - 2:y + 3, xs].min(0).mean() for y in ys]) < 90
    # ... and a page without glare is left as whitening made it
    _, clean = _systems(img)
    from primavista import geometry
    assert geometry.restore_ink(clean.img, clean.staves) is clean.img


def test_piano_staves_far_apart_are_one_system_by_their_brace():
    # many ledger lines between the hands: the staves of a system lie further
    # apart than staves usually do; the brace and barline at their left still
    # join them (and nothing joins the next system's staves to them)
    img, tops = _page([["p", "p"]] * 2, gap_in=16.0, gap_sys=26.0)
    got, _ = _systems(img)
    assert [len(s) for s in got] == [2, 2]


def test_a_joint_is_found_when_one_staff_starts_at_the_brace():
    # staves far apart, so only a joint at their left end joins them; one
    # staff's measured start reached out to the brace (its lines touched it)
    # and the brace's upper half was lost: the barline at the other staff's
    # start still joins them
    img, tops = _page([["p", "p"]], gap_in=16.0)
    a_top, b_top = tops
    mid = (a_top + 4 * S + b_top) // 2
    img[int(a_top) - 5:int(mid), X0 - 45:X0 - 4] = 255
    _, pg = _systems(img)
    a, b = pg.staves[0], pg.staves[1]
    dark = staves_.binarize(pg.img)
    rows = (a["top"], b["bot"])
    assert staves_.staff_link(dark, a, dict(b, x0=X0 - 1.3 * S), rows)[0]


def test_barlines_leaning_on_a_photo_still_join_the_staves():
    # the camera's tilt shears the page: barlines through the staves and the
    # gap lean 2 degrees once the staff lines are straight; no joint at the
    # left end (it is out of the picture)
    img, tops = _page([["v", "v"]], unjoined=(0,))
    a_top, b_top = tops
    lean = np.tan(np.radians(2.0))
    t, b = a_top, b_top + 4 * S
    for x in range(X0 + 300, X1 - 100, 300):
        cv2.line(img, (x, int(t)), (int(x + lean * (b - t)), int(b)), 0, 2)
    got, _ = _systems(img)
    assert [len(s) for s in got] == [2]


def _cut(img, y0, y1):
    """A benchmark's system image: rows y0..y1 of a page, with white margins
    around it as the benchmark harness adds them."""
    g = img[int(y0):int(y1)]
    H, W = g.shape
    out = np.full((H + 2 * int(0.6 * H), W + 2 * int(0.05 * W)), 255, np.uint8)
    out[int(0.6 * H):int(0.6 * H) + H, int(0.05 * W):int(0.05 * W) + W] = g
    return out


def test_an_image_cut_for_a_piano_system_gives_the_piano_not_the_voice_above():
    # an image cut for a song's piano system catches the voice staff above
    # it, which the system's start barline joins to the piano: on the page
    # that is one system of three; asked for the two staves the image was
    # cut for, the piano (its barlines run through the gap) is given
    img, tops = _page([["v", "p", "p"], ["v", "p", "p"]])
    t = tops[:3]
    sys_img = _cut(img, t[0] - 2 * S, t[2] + 4 * S + 3 * S)
    pg = pages.prepare_page(pages.PageSource("system", sys_img), 2)
    assert [len(s) for s in pg.systems] == [3]            # the page's own grouping stays
    crop, sy = pages.central_system(pg, 2)
    assert len(sy) == 2 and sy == pg.systems[0][1:]
    assert len(staves_.find_staves(staves_.binarize(crop))) == 2
    # without a staff count: the whole system; a piano image: its system
    assert len(pages.central_system(pg)[1]) == 3
    pg2 = pages.prepare_page(pages.PageSource("system", _cut(img, t[1] - 3 * S, t[2] + 7 * S)), 2)
    assert len(pages.central_system(pg2, 2)[1]) == 2


def test_a_staff_the_tracks_lost_in_the_middle_is_not_a_new_one(monkeypatch):
    # a smear across a scanned staff: the first reading (along rows) sees
    # the staff whole, the tracks lose its lines in the smear and give two
    # pieces side by side. That is the same staves, not one more: the first
    # reading stands
    from primavista import geometry
    img, _ = _page([["v"]] * 3)
    dark = staves_.binarize(img)
    first, _ = pages.find_staves(img, None)
    tracks = geometry.find_staves(img, dark)
    assert len(first) == len(tracks) == 3
    t = tracks[1]
    xm = 0.5 * (t["x0"] + t["x1"])

    def piece(x0, x1):
        return dict(t, x0=int(x0), x1=int(x1), span=(x0 + S, x1 - S))
    split = tracks[:1] + [piece(t["x0"], xm - 5 * S), piece(xm + 5 * S, t["x1"])] + tracks[2:]
    monkeypatch.setattr(geometry, "find_staves", lambda g, d=None, S=None: split)
    got, warp = pages.track_staves(img, dark, first, None)
    assert [(o["x0"], o["x1"]) for o in got] == [(o["x0"], o["x1"]) for o in first]


def test_a_page_edge_the_joint_window_cuts_is_still_the_page_edge():
    # single staves far apart (only a joint at their left would join them)
    # and the page's edge, a band two spaces wide, ending three spaces left
    # of them: the window looked at for a joint takes in only a strip of it,
    # narrower than a bracket; it is the band, measured whole, and no joint
    img, _ = _page([["v"]] * 4, gap_sys=20.0)
    img = _edge(img, X0 - 3 * S, X0 - 3 * S, 2 * S, 100)
    got, pg = _systems(img)
    assert [len(s) for s in got] == [1] * 4, [l[1] for l in pg.links]


def _piece(top, x0, x1, S=20.0, slope=0.0):
    polys = [np.array([slope, top + i * S - slope * (x0 + x1) / 2]) for i in range(5)]
    return {"top": top, "x0": x0, "x1": x1, "S": S, "span": (x0 + S, x1 - S), "polys": polys}


def test_pieces_of_a_staff_count_once():
    from primavista import geometry
    a = _piece(300, 100, 900)
    whole = [a, _piece(600, 100, 1500)]
    # the rest of the staff, tracked one line off where it is crowded
    off = whole + [_piece(320, 910, 1500)]
    assert geometry.rows(whole, 2.5) == geometry.rows(off, 2.5) == 2
    assert geometry.rows(off, 0.5) == 3
    # staves one under the other are never pieces of one another
    assert geometry.rows([a, _piece(300 + 7 * S, 950, 1500)], 2.5) == 2


def test_a_reading_with_a_staff_whole_beats_one_with_it_in_pieces(monkeypatch):
    # two readings of a page, at the two spacings measured: one finds the
    # first staff whole, the other the same staff plus the rest of it
    # tracked one line off (one more "staff"); the whole one wins
    from primavista import geometry
    whole = [_piece(300, 100, 1500), _piece(600, 100, 1500)]
    split = [_piece(300, 100, 900), _piece(320, 910, 1500), _piece(600, 100, 1500)]
    for t in whole + split:
        t["ink"] = 1.0
    monkeypatch.setattr(geometry, "spacing", lambda dark: (20.0, 2))
    monkeypatch.setattr(geometry, "grey_spacing", lambda gray: 16.0)
    for first, second in ((split, whole), (whole, split)):
        readings = {20.0: first, 16.0: second}
        monkeypatch.setattr(geometry, "_find", lambda gray, dark, s, lw: readings[s])
        img = np.full((100, 100), 255, np.uint8)
        assert geometry.find_staves(img, img < 128) is whole


def test_a_broken_page_edge_line_does_not_join_single_staves():
    # a photographed page's edge: a thin line (narrower than a bracket)
    # beside the staves' left ends, broken every few spaces, so it cannot
    # be followed past the outer staves; it inks most of the margin above
    # them, as no system's joint does
    img, tops = _page([["v"]] * 6, gap_sys=6.0)
    h = img.shape[0]
    x = X0 - 3 * S
    for y in range(int(tops[0]) - 8 * S, h, 10 * S):     # broken beside each staff
        img[max(0, y):y + 9 * S, x - int(0.8 * S):x] = 30
    got, pg = _systems(img)
    assert [len(s) for s in got] == [1] * 6, [l[1] for l in pg.links]


def test_a_frame_around_the_music_does_not_split_a_piano_system():
    # a video frame round the music: thick dark bars above and below the
    # system, past where a joint may reach; up from the brace the bar inks
    # most of the margin's rows, but as a band across the page, not as a
    # line going on (page bench 0024 video: the piano split in two)
    img, tops = _page([["p", "p"]], h=600)
    pad = np.full((100, img.shape[1]), 255, np.uint8)
    img = np.vstack([pad, img, pad])                  # staves at 240..520
    xa, xb, t = X0 - 4 * S, X1 + 4 * S, int(2.5 * S)
    img[100:100 + t, xa - t:xb + t] = 0               # top bar, 4.5 spaces up
    img[610:610 + t, xa - t:xb + t] = 0               # bottom bar
    img[100:610 + t, xa - t:xa] = 0                   # sides
    img[100:610 + t, xb:xb + t] = 0
    got, pg = _systems(img)
    assert [len(s) for s in got] == [2], [l[1] for l in pg.links]
