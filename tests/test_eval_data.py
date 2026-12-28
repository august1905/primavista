"""Evaluation data must be readable: every truth pitch follows from what the
picture draws, and the crop keeps every note of its line.

Regressions: bench v1 had 7 lines from music21's corpus whose excerpt lost its
key and time signature (music21 puts the attributes in force at an excerpt's
start outside its first measure; the grand-staff reduction copies measures
only), so 134 truth notes carried sharps or flats the picture never drew; and
line 0015, whose crop at the midpoint to the system above sliced its high
notes."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))

import checks  # noqa: E402


def _gt(key=0, keysig_n=None, notes=(), n_staves=1, objects=()):
    gt = {"layout": {"n_staves": n_staves}, "measures": [{"index": 0, "key": key}],
          "keysigs": [], "notes": [], "objects": list(objects)}
    if keysig_n is not None:
        gt["keysigs"] = [{"staff": s, "n": keysig_n, "measure": 0, "fifths": key} for s in range(n_staves)]
    for i, n in enumerate(notes):
        rec = {"id": f"n{i}", "measure": 0, "staff": 0, "onset": str(i), "grace": None, "tie_stop": False,
               "accid": None, "accid_ges": None, "head": [0, 0, 1, 1]}
        rec.update(n)
        gt["notes"].append(rec)
    return gt


def test_key_alter():
    assert checks.key_alter("f", 1) == 1 and checks.key_alter("c", 1) == 0
    assert checks.key_alter("b", -1) == -1 and checks.key_alter("e", -1) == 0
    assert checks.key_alter("e", -2) == -1 and checks.key_alter("b", 7) == 1 and checks.key_alter("f", -7) == -1
    assert checks.key_alter("g", 0) == 0


def test_lost_key_signature_is_caught():
    # the bench v1 defect: truth in c minor (A flat sounding), nothing drawn
    gt = _gt(key=0, notes=[{"pname": "a", "oct": 4, "accid_ges": "f"}])
    probs = checks.spelling_problems(gt)
    assert len(probs) == 1 and probs[0].startswith("spelling")


def test_key_without_drawn_signature_is_caught():
    gt = _gt(key=2, keysig_n=None, notes=[{"pname": "f", "oct": 4, "accid_ges": "s"}])
    assert any("no key signature" in p for p in checks.spelling_problems(gt))
    gt = _gt(key=2, keysig_n=2, notes=[{"pname": "f", "oct": 4, "accid_ges": "s"}])
    assert checks.spelling_problems(gt) == []


def test_readable_spellings_pass():
    notes = [
        {"pname": "b", "oct": 4, "accid_ges": "f"},                   # from the key (1 flat)
        {"pname": "b", "oct": 4, "accid": "n", "accid_ges": "n"},     # natural drawn
        {"pname": "b", "oct": 4},                                     # natural carried through the bar
        {"pname": "b", "oct": 5, "accid_ges": "f"},                   # other octave after an accidental: skipped
        {"pname": "c", "oct": 5, "accid": "s", "accid_ges": "s"},
        {"pname": "c", "oct": 5, "accid_ges": "s"},                   # sharp carried
        {"pname": "e", "oct": 4, "accid_ges": "f", "tie_stop": True},  # tied over: inherits
    ]
    assert checks.spelling_problems(_gt(key=-1, keysig_n=1, notes=notes)) == []


def test_accidental_does_not_carry_into_the_next_bar():
    gt = _gt(key=0, notes=[{"pname": "f", "oct": 4, "accid": "s", "accid_ges": "s"}])
    gt["measures"].append({"index": 1, "key": 0})
    gt["notes"].append({"id": "x", "measure": 1, "staff": 0, "onset": "0", "grace": None, "tie_stop": False,
                        "pname": "f", "oct": 4, "accid": None, "accid_ges": "s", "head": [0, 0, 1, 1]})
    probs = checks.spelling_problems(gt)
    assert len(probs) == 1 and "note x" in probs[0]


def test_cut_problems():
    T = checks.T
    head = T.CLASSES["notehead_black"]
    text = T.CLASSES["lyric"]
    gt = _gt(notes=[{"pname": "c", "oct": 6, "head": None}], objects=[
        {"cls": head, "name": "notehead_black", "owner": "a", "clipped": 0.4},
        {"cls": head, "name": "notehead_black", "owner": "b", "clipped": 0.3, "foreign": True},
        {"cls": text, "name": "lyric", "owner": "c", "clipped": 0.1},
        {"cls": head, "name": "notehead_black", "owner": "d", "clipped": 0.97}])
    probs = checks.cut_problems(gt)
    assert len(probs) == 2
    assert any("no head" in p for p in probs) and any("notehead_black a " in p for p in probs)
    assert checks.cut_problems(_gt(notes=[{"pname": "c", "oct": 5}])) == []


def test_excerpt_keeps_key_and_meter():
    """music21 leaves the attributes in force at an excerpt's start outside its
    first measure; carry_part_attributes moves them in, so the measure-by-
    measure grand-staff reduction keeps them."""
    pytest.importorskip("music21")
    from music21 import key, meter, note, stream
    import corpus
    sc = stream.Score()
    for _ in range(4):
        p = stream.Part()
        for i in range(1, 6):
            m = stream.Measure(number=i)
            if i == 1:
                m.insert(0, key.Key("E"))
                m.insert(0, meter.TimeSignature("3/4"))
            for _ in range(3):
                m.append(note.Note("G#4"))
            p.append(m)
        sc.insert(0, p)
    ex = sc.measures(3, 4)
    parts = list(ex.parts)
    for p in parts:
        corpus.carry_part_attributes(p)
        m0 = p.getElementsByClass("Measure")[0]
        assert [k.sharps for k in m0.getElementsByClass("KeySignature")] == [4]
        assert [t.ratioString for t in m0.getElementsByClass("TimeSignature")] == ["3/4"]
        assert not list(p.getElementsByClass("KeySignature"))
    merged = corpus._merge_parts(parts[0], parts[1])
    m0 = merged.getElementsByClass("Measure")[0]
    assert [k.sharps for k in m0.getElementsByClass("KeySignature")] == [4]
    assert [t.ratioString for t in m0.getElementsByClass("TimeSignature")] == ["3/4"]


def test_crop_keeps_own_notes():
    """With the system's own extent, the top band reaches past the midpoint to
    the system above (up to 8.5 spaces), so high notes stay in the image."""
    pytest.importorskip("verovio")
    pytest.importorskip("resvg_py")
    import render
    S = 20.0
    H, W = 900, 1500
    norm = np.full((H, W), 255, np.uint8)
    for top in (200, 400):
        for k in range(5):
            norm[top + int(k * S)] = 0
    dark = norm < 128

    def system(top):
        ys = [top + k * S for k in range(5)]
        return [{"ys": ys, "top": ys[0], "bot": ys[4], "S": S, "lw": 1, "x0": 100, "x1": 1400}]

    prev, cur = system(200), system(400)
    layout = render.VIDEO.Layout(1, [])
    plain = render.bands(dark, norm, cur, prev, None, layout)
    kept = render.bands(dark, norm, cur, prev, None, layout, need=(300.0, 480.0))
    mid = (prev[0]["bot"] + cur[0]["top"]) / 2
    assert plain[3][0][0] >= mid - 1                       # reader's cut: the midpoint
    assert kept[3][0][0] <= 300 - render.OWN_MARGIN * S     # own notes kept, with a margin
    assert kept[3][0][0] >= cur[0]["top"] - 8.5 * S - 1     # never past the layout's margin
    assert kept[3][0][2] == int(round(layout.tops[0] - (cur[0]["top"] - kept[3][0][0])))
    # nothing to keep: the same cut as the reader's
    assert render.bands(dark, norm, cur, prev, None, layout, need=(420.0, 470.0)) == plain


def test_features_and_class_counts():
    import make_eval
    T = checks.T
    gt = {"layout": {"n_staves": 2}, "measures": [{"key": 0}, {"key": 2}], "ottavas": [],
          "notes": [
              {"measure": 0, "layer_staff": 0, "layer": 1, "staff": 0, "stem_staff": 0, "head": [0, 0, 1, 1]},
              {"measure": 0, "layer_staff": 0, "layer": 2, "staff": 0, "stem_staff": 0, "head": [0, 0, 1, 1]},
              {"measure": 1, "layer_staff": 1, "layer": 1, "staff": 1, "stem_staff": 0, "head": [0, 0, 1, 1],
               "tuplet": {"num": 3}},
              {"measure": 1, "layer_staff": 1, "layer": 1, "staff": 1, "stem_staff": 1, "head": [0, 0, 1, 1],
               "grace": "acc"}],
          "objects": [{"cls": T.CLASSES["clef_G8vb"], "name": "clef_G8vb"},
                      {"cls": T.CLASSES["arpeggio"], "name": "arpeggio"},
                      {"cls": T.CLASSES["clef_F"], "name": "clef_F", "foreign": True}],
          "ties": [{"foreign": True}], "slurs": [{}]}
    f = make_eval.features(gt)
    assert f["octave_clef"] and f["arpeggio"] and f["tuplet"] and f["grace"] and f["multi_voice"]
    assert f["cross_staff"] and f["key_change"] and not f["ottava"] and not f["cut_edge"]
    gt["notes"][0]["head"] = None
    assert make_eval.features(gt)["cut_edge"]
    c = make_eval.class_counts(gt)
    assert c["clef_G8vb"] == 1 and "clef_F" not in c and c["lines:slurs"] == 1 and "lines:ties" not in c


def test_feeder_stops_when_done():
    import threading
    import make_eval
    sem = threading.BoundedSemaphore(1)
    state = {"done": False}
    assert make_eval._wait(sem, state)          # a free slot
    state["done"] = True
    assert not make_eval._wait(sem, state)      # no slot, run over: returns instead of blocking


def test_song_excerpt_needs_notes(tmp_path):
    """A song whose piano part was never filled in (it happens in shared
    scores) offers no piano layout, and an excerpt with almost no notes is
    refused (bench_v2 once drew eleven bars of rests)."""
    pytest.importorskip("music21")
    import random
    from music21 import layout, note, stream
    import corpus
    sc = stream.Score()
    voice = stream.Part()
    rh, lh = stream.PartStaff(), stream.PartStaff()
    for i in range(1, 13):
        for p, fill in ((voice, i == 3), (rh, False), (lh, False)):
            m = stream.Measure(number=i)
            m.append(note.Note("C5", quarterLength=4) if fill else note.Rest(quarterLength=4))
            p.append(m)
    for p in (voice, rh, lh):
        sc.insert(0, p)
    sc.insert(0, layout.StaffGroup([rh, lh], symbol="brace"))
    path = tmp_path / "song.musicxml"
    sc.write("musicxml", fp=str(path))
    with pytest.raises(ValueError, match="piano"):
        corpus.excerpt_file(str(path), random.Random(0), layout="piano")
    with pytest.raises(ValueError, match="too few notes"):
        corpus.excerpt_file(str(path), random.Random(0))       # falls back to the voice: 1 note


def test_saved_candidates_resume(tmp_path):
    """An interrupted rareval keeps the candidate lines it wrote whole."""
    import json
    import make_eval
    gt = {"layout": {"n_staves": 1, "cut": {}}, "measures": [{"key": 0}], "notes": [], "objects": [],
          "render": {"font": "Leipzig"}, "size": [10, 20], "source": {"kind": "gen", "profile": "rare3"}}
    for stem, files in (("30000007_2", (".json", ".clean.png", ".mask.png")),
                        ("30000007_3", (".json", ".clean.png")),          # cut off mid-write
                        ("30000009_0", (".json", ".clean.png", ".mask.png"))):
        for e in files:
            (tmp_path / (stem + e)).write_text(json.dumps(gt) if e == ".json" else "", encoding="utf-8")
    (tmp_path / "30000009_1.json").write_text("{trunc", encoding="utf-8")
    got = make_eval.saved_candidates(str(tmp_path))
    assert sorted(got) == [30000007, 30000009]
    assert [ln["system"] for ln in got[30000007]] == [2] and got[30000009][0]["source"]["profile"] == "rare3"
