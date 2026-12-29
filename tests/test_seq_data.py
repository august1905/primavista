"""The sequence reader's training data (train/seq_data.py): a made-up piano
piece and a made-up song are drawn and cut into system crops whose tokens are
the piano part's, system by system. Needs Verovio and resvg (the rendering
environment); skipped elsewhere."""
import os
import sys
import xml.etree.ElementTree as ET

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "train"), os.path.dirname(HERE), HERE]

pytest.importorskip("verovio")
pytest.importorskip("resvg_py")

import random  # noqa: E402

import seq_data as D  # noqa: E402
from primavista.seq import tokens as T  # noqa: E402
from test_seq_tokens import TWO_BARS  # noqa: E402


def _piece(n_repeats):
    bars = T.split_measures(TWO_BARS)
    body = [bars[0]] + [b for _ in range(n_repeats) for b in ([bars[1][:1] + bars[0][9:]] + [bars[1]])]
    return T.tokens_to_musicxml(T.join_measures(body))


def _song(xml):
    """The piano score with a one-staff voice part (whole-bar rests) above it."""
    root = ET.fromstring(xml)
    piano = root.find("part")
    n = len(piano.findall("measure"))
    voice = ET.Element("part", id="PV")
    for k in range(n):
        m = ET.SubElement(voice, "measure", number=str(k + 1))
        if k == 0:
            a = ET.SubElement(m, "attributes")
            ET.SubElement(a, "divisions").text = "1"
            ET.SubElement(ET.SubElement(a, "key"), "fifths").text = "1"
            t = ET.SubElement(a, "time")
            ET.SubElement(t, "beats").text = "3"
            ET.SubElement(t, "beat-type").text = "4"
            c = ET.SubElement(a, "clef")
            ET.SubElement(c, "sign").text = "G"
            ET.SubElement(c, "line").text = "2"
        note = ET.SubElement(m, "note")
        ET.SubElement(note, "rest", measure="yes")
        ET.SubElement(note, "duration").text = "3"
        ET.SubElement(note, "voice").text = "1"
    root.insert(list(root).index(piano), voice)
    sp = ET.Element("score-part", id="PV")
    ET.SubElement(sp, "part-name").text = "Voice"
    root.find("part-list").insert(0, sp)
    return root


@pytest.mark.parametrize("song", [False, True])
def test_systems_carry_their_own_tokens(song):
    xml = _piece(12)
    root = _song(xml) if song else ET.fromstring(xml)
    piano, voice = D.pick_parts(root)
    assert piano is not None and (voice is not None) == song
    root = D.prepare_score(root, piano, voice)
    out = D.render_systems(root, random.Random(3), font="Leipzig")
    assert len(out) >= 2
    whole = T.musicxml_to_tokens(T.tokens_to_musicxml(TWO_BARS))   # canonical form
    for s in out:
        assert s["img"].shape[0] > 400 and s["img"].dtype.name == "uint8"
        assert s["tokens"][0] == "measure"
        assert s["voice_above"] == song
        assert D.count_notes(s["tokens"]) > 0
    # system starts re-state clefs and key, as OLiMPiC's targets do
    assert all(s["tokens"][1] == whole[1] for s in out)
    assert sum(s["tokens"].count("measure") for s in out) == sum(s["measures"][1] - s["measures"][0] for s in out)
