"""The real-image benchmark's converters (train/realbench_*.py): MusicXML
normalisation to the shape LMX expects, the SER arithmetic, and the truth
matching / kern repair used when unpacking the downloads. No downloads needed."""
import collections
import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))

import realbench_convert as conv  # noqa: E402
import realbench_prep as prep  # noqa: E402


def _note(step, octave, dur, voice, staff=None, typ="quarter", chord=False):
    s = "<note>" + ("<chord/>" if chord else "") + f"<pitch><step>{step}</step><octave>{octave}</octave></pitch>"
    s += f"<duration>{dur}</duration><voice>{voice}</voice><type>{typ}</type>"
    if staff is not None:
        s += f"<staff>{staff}</staff>"
    return s + "</note>"


def _two_part_score():
    """A piano system written as two one-staff parts with different divisions."""
    p1 = ('<part id="P1"><measure number="1"><attributes><divisions>1</divisions><key><fifths>-1</fifths></key>'
          '<time><beats>2</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef>'
          '</attributes>' + _note("C", 5, 1, 1) + _note("D", 5, 1, 1) + '</measure>'
          '<measure number="2">' + _note("E", 5, 2, 1, typ="half") + '</measure></part>')
    p2 = ('<part id="P2"><measure number="1"><attributes><divisions>2</divisions><key><fifths>-1</fifths></key>'
          '<clef><sign>F</sign><line>4</line></clef></attributes>' + _note("C", 3, 4, 1, typ="half") +
          '</measure><measure number="2">' + _note("G", 2, 4, 1, typ="half") + '</measure></part>')
    return ET.fromstring('<score-partwise version="3.1"><part-list><score-part id="P1"/><score-part id="P2"/>'
                         '</part-list>' + p1 + p2 + '</score-partwise>')


def test_levenshtein_and_ser():
    assert conv.levenshtein([], []) == 0
    assert conv.levenshtein("a b c".split(), "a c".split()) == 1
    assert conv.levenshtein("a b c".split(), "x y".split()) == 3
    assert conv.levenshtein("kitten".split(), "sitting".split()) == 1      # one token each
    # SER sums errors and gold lengths over systems (zeus/ser_metric.py)
    assert conv.ser(["a b c d", "e f"], ["a b c d", ""]) == 100.0 * 2 / 6
    assert conv.ser(["a b"], [None]) == 100.0


def test_merge_parts_one_part_two_staves():
    root = conv.normalize(_two_part_score())
    parts = root.findall("part")
    assert len(parts) == 1
    m1, m2 = parts[0].findall("measure")
    at = m1.find("attributes")
    assert [c.tag for c in at] == ["divisions", "key", "time", "staves", "clef", "clef"]
    assert at.find("divisions").text == "2" and at.find("staves").text == "2"
    assert [c.get("number") for c in at.findall("clef")] == ["1", "2"]
    assert len(at.findall("key")) == 1          # the lower part's key is not repeated
    tags = [e.tag for e in m1 if e.tag in ("note", "backup")]
    assert tags == ["note", "note", "backup", "note"]
    assert m1.find("backup/duration").text == "4"          # two quarters at divisions 2
    notes = m1.findall("note")
    assert [n.find("duration").text for n in notes] == ["2", "2", "4"]
    assert [n.find("staff").text for n in notes] == ["1", "1", "2"]
    assert [n.find("voice").text for n in notes] == ["1", "1", "5"]
    n2 = m2.findall("note")
    assert [n.find("staff").text for n in n2] == ["1", "2"]
    assert root.find("part-list").findall("score-part")[0].get("id") == "P1"
    assert len(root.find("part-list").findall("score-part")) == 1


def test_one_part_score_left_alone_but_voices_renumbered():
    xml = ('<score-partwise><part-list><score-part id="P1"/></part-list><part id="P1"><measure number="1">'
           '<attributes><divisions>1</divisions><staves>2</staves></attributes>'
           + _note("C", 5, 1, 1, 1) + _note("E", 5, 1, 2, 1) + _note("C", 3, 1, 3, 2) + _note("E", 3, 1, 4, 2)
           + '</measure></part></score-partwise>')
    root = conv.normalize(ET.fromstring(xml))
    voices = [n.find("voice").text for n in root.iter("note")]
    assert voices == ["1", "2", "5", "6"]       # MuseScore: 1-4 upper staff, 5-8 lower
    assert len(root.findall("part")) == 1


def test_namespaced_musicxml_is_read():
    xml = ('<score-partwise xmlns="http://www.musicxml.org/ns"><part id="P1"><measure number="1">'
           + _note("C", 5, 1, 7, 2) + '</measure></part></score-partwise>')
    root = conv.normalize(ET.fromstring(xml))
    assert root.find("part/measure/note/voice").text == "5"


def test_kern_pitches_kern_and_ekern():
    kern = "**kern\t**kern\n*clefF4\t*clefG2\n4C 4E\t8cc#L\n.\t8b-J\n4r\t4ccc\n*-\t*-\n"
    assert prep.kern_pitches(kern) == {"C3": 1, "E3": 1, "C5": 1, "B4": 1, "C6": 1}
    ek = "**ekern_1.0\t**ekern_1.0\n8\u00b7F\u00b7L\t16\u00b7r\n.\t16\u00b7ff\u00b7LL\n8\u00b7.\u00b7aa\u00b7L 8\u00b7b\u00b7-\t.\n"
    assert prep.kern_pitches(ek) == {"F3": 1, "F5": 1, "A5": 1, "B4": 1}


def test_lmx_pitches_and_overlap():
    lmx = "measure key:fifths:-3 clef:G2 staff:1 G3 eighth chord B3 eighth B4 quarter flat rest quarter"
    got = prep.lmx_pitches(lmx)
    assert got == {"G3": 1, "B3": 1, "B4": 1}
    assert prep.overlap(got, got) == 1.0
    assert prep.overlap(got, collections.Counter({"C1": 3})) == 0.0


def test_spines_after_manipulators():
    assert prep.spines_after("*\t*v\t*v") == 2
    assert prep.spines_after("*^\t*") == 3
    assert prep.spines_after("*v\t*v\t*v\t*") == 2
    assert prep.spines_after("4c\t4e") == 2


def test_explicit_key_added_once():
    xml = ('<score-partwise><part id="P1"><measure number="1"><attributes><divisions>1</divisions>'
           '</attributes>' + _note("C", 5, 1, 1) + '</measure><measure number="2">' + _note("C", 5, 1, 1) +
           '</measure></part></score-partwise>')
    root = conv.normalize(ET.fromstring(xml))
    at = root.find("part/measure/attributes")
    assert [c.tag for c in at] == ["divisions", "key"] and at.find("key/fifths").text == "0"
    assert root.findall("part/measure")[1].find("attributes") is None
    root = conv.normalize(root)                 # idempotent
    assert len(root.findall("part/measure/attributes/key")) == 1


def test_edit_ops_and_categories():
    gold = "measure key:fifths:0 C4 quarter sharp slur:start D4 quarter".split()
    pred = "measure key:fifths:0 C4 eighth D4 quarter E4".split()
    ops = conv.edit_ops(gold, pred)
    assert len(ops) == conv.levenshtein(gold, pred) == 4
    cats = conv.error_categories(" ".join(gold), " ".join(pred))
    assert cats == {"duration:sub": 1, "accidental:del": 1, "slur:del": 1, "pitch:ins": 1}
    assert conv.error_categories("C4 quarter", "") == {"pitch:del": 1, "duration:del": 1}


def test_chords_sorted_bottom_up_with_beams_on_the_first_note():
    def n(step, octave, chord, stem="up"):
        return ("<note>" + ("<chord/>" if chord else "") + f"<pitch><step>{step}</step><octave>{octave}</octave>"
                f"</pitch><duration>1</duration><voice>1</voice><type>eighth</type><stem>{stem}</stem>"
                "<beam number=\"1\">begin</beam></note>")
    xml = ('<score-partwise><part id="P1"><measure number="1"><attributes><divisions>2</divisions>'
           '<key><fifths>0</fifths></key></attributes>' + n("G", 4, False) + n("E", 4, True) + n("C", 4, True)
           + n("D", 4, False) + '</measure></part></score-partwise>')
    root = conv.normalize(ET.fromstring(xml))
    notes = root.findall("part/measure/note")
    assert [x.findtext("pitch/step") for x in notes] == ["C", "E", "G", "D"]
    assert [x.find("chord") is not None for x in notes] == [False, True, True, False]
    assert [len(x.findall("beam")) for x in notes] == [1, 0, 0, 1]
    assert all(x.findtext("stem") == "up" for x in notes)
    root = conv.normalize(root)                                  # idempotent
    assert [x.findtext("pitch/step") for x in root.findall("part/measure/note")] == ["C", "E", "G", "D"]


def test_part_level_elements_outside_measures_are_dropped():
    xml = ('<score-partwise><part id="P1"><sound tempo="90"/><measure number="1"><attributes><divisions>1'
           '</divisions><key><fifths>0</fifths></key></attributes>' + _note("C", 4, 1, 1) + '</measure></part>'
           '</score-partwise>')
    root = conv.normalize(ET.fromstring(xml))
    assert [c.tag for c in root.find("part")] == ["measure"]


def test_legato_sets_rendered_images_and_submission_order(tmp_path):
    import json
    import real_bench
    idx = tmp_path / "data" / "lieder" / "index.jsonl"
    idx.parent.mkdir(parents=True)
    rows = [{"id": f"{i:03d}", "row": i, "split": "test", "image": f"cam{i}.png", "image_rendered": f"ren{i}.png",
             "musicxml": f"t{i}.musicxml"} for i in range(3)]
    idx.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    cam = real_bench.load_items(str(tmp_path), "lieder_camera", 0, 0)
    ren = real_bench.load_items(str(tmp_path), "lieder_rendered", 0, 0)
    assert [x["image"] for x in cam] == ["cam0.png", "cam1.png", "cam2.png"]
    assert [x["image"] for x in ren] == ["ren0.png", "ren1.png", "ren2.png"]
    pred = tmp_path / "pred"
    pred.mkdir()
    (pred / "002.musicxml").write_text("<score-partwise/>", encoding="utf-8")
    s = real_bench.write_submission("imslp_piano", list(reversed(cam)), str(pred), str(tmp_path), "run.1",
                                    lambda m: None)
    assert s["file"].endswith("_xml.json") and "." not in s["file"][:-len(".json")]
    assert json.loads((tmp_path / s["file"]).read_text(encoding="utf-8")) == ["", "", "<score-partwise/>"]


def test_max_new_reads_a_long_set_in_slices(tmp_path):
    import types
    import real_bench
    items = []
    for i in range(5):
        p = tmp_path / f"t{i}.musicxml"
        p.write_text('<score-partwise><part id="P1"><measure number="1"/></part></score-partwise>', encoding="utf-8")
        items.append({"id": f"{i:03d}", "musicxml": str(p)})
    pred = tmp_path / "run" / "lieder_camera" / "pred"
    a = types.SimpleNamespace(max_new=2)
    for done in (2, 4, 5, 5):
        recs = real_bench.read_set("truth", "lieder_camera", items, str(pred), a, None, lambda m: None)
        assert len(recs) == done and len(list(pred.glob("*.musicxml"))) == done


def test_analysis_bar_length_and_meter_category():
    import realbench_analyze as an
    bar = lambda *ev: {"staves": [{"events": list(ev)}, None]}
    three_four = {"measures": [bar((0, 1, [60], False), (1, 2, [62], False)), bar((0, 3, [64], False)),
                               bar((0, 0.5, [65], True), (0, 3, [65], False))]}   # grace notes don't count
    assert an.bar_length(three_four) == 3
    assert an.bar_length({"measures": [bar((0, 1.5, [60], False), (1.5, 1.5, [62], False))]}) == 3
    assert an.bar_length({"measures": []}) is None
    ok = {"ok": True}
    # pitches right, bars counted right, but the bars fill the wrong length: the meter is the first wrong step
    assert an.classify(ok, 0.5, 50, 0.95, 10, 10, True, meter=False) == "meter (bar length)"
    assert an.classify(ok, 0.5, 50, 0.95, 10, 10, True, meter=True) == "rhythm"
    assert an.classify(ok, 0.5, 50, 0.70, 10, 10, True, meter=False) == "symbols"
    assert an.classify(ok, 0.5, 50, 0.95, 10, 10, False, meter=False) == "rhythm"   # systems: not judged
