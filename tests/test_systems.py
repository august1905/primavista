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
