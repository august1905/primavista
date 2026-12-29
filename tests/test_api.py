"""The Python API: a Score from any input, its bars and confidences lined up
with the MusicXML, doubt marked in valid MusicXML, and the other formats
(.mxl, MIDI, JSON) saying the same music."""
import io
import json
import os
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest

import primavista
from primavista import api, export
from primavista.export import doubt, midi, mxl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "examples" / "page.png"


@pytest.fixture(scope="module")
def score():
    return primavista.read(str(PAGE))


@pytest.fixture(scope="module")
def xsd():
    etree = pytest.importorskip("lxml.etree")
    import test_schema
    try:
        d = test_schema._schema_dir()
    except OSError as e:
        pytest.skip(f"MusicXML 4.0 schema not available: {e}")
    return etree.XMLSchema(etree.parse(str(d / "musicxml.xsd")))


def _valid(xsd, text):
    from lxml import etree
    doc = etree.fromstring(text.encode("utf-8"))
    ok = xsd.validate(doc)
    assert ok, "; ".join(f"{e.line}: {e.message}" for e in list(xsd.error_log)[:5])


def _measures(text):
    return ET.fromstring(text.encode("utf-8")).findall("part/measure")


# ----------------------------------------------------------------------------- the Score
def test_a_page_reads_into_a_score(score):
    assert isinstance(score, primavista.Score) and score.ok and not score.warnings
    assert len(score.systems) == 5 and all(s.read and s.bars for s in score.systems)
    ms = _measures(score.to_musicxml())
    bars = score.bars
    assert len(bars) == len(ms) >= 10
    assert [b.index for b in bars] == list(range(1, len(bars) + 1))
    assert [b.number for b in bars] == [m.get("number") for m in ms]
    assert [b.id for b in bars] == [m.get("id") for m in ms] and len({b.id for b in bars}) == len(bars)
    assert all(0 <= b.conf <= 1 and b.x1 > b.x0 for b in bars)
    assert len(score.notes) > 100 and all(21 <= n.midi <= 108 for n in score.notes)
    pitches = sum(len(m.findall("note/pitch")) for m in ms)
    assert pitches == len(score.notes)
    assert all(s.box and s.box[1] > s.box[0] for s in score.systems)
    assert score.model["backend"] in ("onnx", "torch") and len(score.model["checkpoint_sha256"]) == 64
    assert score.timing["total"] > 0 and score.timing["net"] > 0
    assert primavista.Note(60, 1, 1, Fraction(0), Fraction(1), 1.0, 1.0).name == "C4"


def test_the_musicxml_is_stamped_with_version_model_and_doubt(score, xsd):
    text = score.to_musicxml()
    root = ET.fromstring(text.encode("utf-8"))
    assert root.findtext("identification/encoding/software") == f"primavista {primavista.__version__}"
    f = {e.get("name"): e.text or "" for e in root.findall("identification/miscellaneous/miscellaneous-field")}
    assert f["primavista-version"] == primavista.__version__
    assert f["primavista-model-sha256"] == score.model["checkpoint_sha256"]
    assert f["primavista-doubtful-measures"].split() == [b.number for b in score.doubtful_bars()]
    assert not any(n.get("color") for n in root.iter("note"))          # off by default
    _valid(xsd, text)


def test_doubtful_bars_are_marked_in_valid_musicxml(score, xsd):
    below = sorted(b.conf for b in score.bars)[len(score.bars) // 2]     # half the bars doubtful
    bad = {b.id for b in score.doubtful_bars(below)}
    assert 0 < len(bad) < len(score.bars)
    colored = score.to_musicxml(doubt="color", below=below)
    for m in _measures(colored):
        notes = m.findall("note")
        assert all(n.get("color") == doubt.COLOR for n in notes) if m.get("id") in bad else \
            not any(n.get("color") for n in notes)
    _valid(xsd, colored)
    worded = score.to_musicxml(doubt="words", below=below)
    marked = {m.get("id") for m in _measures(worded) if any(w.text == "?" for w in m.iter("words"))}
    assert marked == bad
    _valid(xsd, worded)
    misc = ET.fromstring(worded.encode()).findall("identification/miscellaneous/miscellaneous-field")
    assert {e.get("name"): e.text for e in misc}["primavista-doubt-below"] == f"{below:g}"
    with pytest.raises(ValueError):
        score.to_musicxml(doubt="blink")


def test_the_report_lists_every_bar_and_the_doubtful_ones(score):
    r = json.loads(score.to_json(below=0.95))
    assert r["schema"] == "primavista.report/1" and r["ok"] and r["doubt_below"] == 0.95
    assert len(r["bars"]) == len(score.bars) and [s["read"] for s in r["systems"]] == [True] * 5
    assert [d["id"] for d in r["doubtful"]] == [b.id for b in score.doubtful_bars(0.95)]
    assert r["systems"][0]["bars"][0] == 1 and r["systems"][-1]["bars"][1] == len(score.bars)
    assert {"backend", "sha256", "checkpoint_sha256"} <= set(r["model"])


def test_the_confidence_hook_takes_a_calibrated_probability_first():
    assert doubt.bar_confidence({"conf": 0.9}) == 0.9
    assert doubt.bar_confidence({"conf": 0.9, "p_correct": 0.4}) == 0.4
    assert doubt.bar_confidence({}) == 1.0


# ----------------------------------------------------------------------------- inputs
def test_any_input_kind_becomes_a_file(tmp_path):
    from PIL import Image
    png = PAGE.read_bytes()
    gray = np.asarray(Image.open(PAGE).convert("L"))
    pdf = b"%PDF-1.4\n%..."
    paths, names = api._to_files([str(PAGE), png, io.BytesIO(png), gray, Image.fromarray(gray), pdf],
                                 str(tmp_path))
    assert names[0] == "page.png" and names[1].endswith(".png") and names[5].endswith(".pdf")
    for p in paths[1:5]:
        back = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert np.array_equal(back, gray)
    with pytest.raises(ValueError):
        api._to_files([b"GIF89a..."], str(tmp_path))
    with pytest.raises(ValueError):
        api._to_files([], str(tmp_path))


def test_an_image_array_reads_as_its_file(score):
    from PIL import Image
    gray = np.asarray(Image.open(PAGE).convert("L"))
    again = primavista.read(gray)
    assert again.to_musicxml() == score.to_musicxml()
    assert again.source == ["image1.png"]


def test_a_page_without_music_is_a_read_error(tmp_path):
    blank = np.full((900, 700), 255, np.uint8)
    with pytest.raises(primavista.ReadError):
        primavista.read(blank)
    with pytest.raises(ValueError):
        primavista.read(b"this is no picture")


def test_many_pieces_read_in_worker_processes():
    blank = np.full((600, 500), 255, np.uint8)
    got = primavista.read_many([blank, b"nonsense", blank], workers=2, threads=1)
    assert [type(g).__name__ for _, g in got] == ["ReadError", "ValueError", "ReadError"]
    assert got[1][0] == b"nonsense"


# ----------------------------------------------------------------------------- formats
def test_save_follows_the_extension(score, tmp_path):
    for ext, fmt in ((".musicxml", "musicxml"), (".xml", "musicxml"), (".mxl", "mxl"), (".mid", "midi"),
                     (".json", "json")):
        p = score.save(tmp_path / f"s{ext}")
        assert export.format_of(p) == fmt and os.path.getsize(p) > 100
    assert (tmp_path / "s.musicxml").read_text(encoding="utf-8") == score.to_musicxml()
    with pytest.raises(ValueError):
        score.save(tmp_path / "s.pdf")


def test_mxl_is_a_valid_container(score):
    data = score.to_mxl()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos = z.infolist()
        assert infos[0].filename == "mimetype" and infos[0].compress_type == zipfile.ZIP_STORED
        assert z.read("mimetype") == mxl.MIMETYPE.encode()
        assert ET.fromstring(z.read("META-INF/container.xml")).find("rootfiles/rootfile").get(
            "full-path") == "score.musicxml"
    assert mxl.from_mxl(data) == score.to_musicxml()
    assert score.to_mxl() == data                      # deterministic bytes


def _read_smf(data):
    """A minimal Standard MIDI File reader: [(track, pitch, on tick, off tick)], ppq."""
    assert data[:4] == b"MThd"
    fmt, ntr, ppq = struct.unpack(">HHH", data[8:14])
    pos, notes = 14, []
    for t in range(ntr):
        assert data[pos:pos + 4] == b"MTrk"
        n = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        p, end, tick, on, status = pos + 8, pos + 8 + n, 0, {}, 0
        while p < end:
            d = 0
            while True:
                b = data[p]
                p += 1
                d = (d << 7) | (b & 0x7F)
                if b < 0x80:
                    break
            tick += d
            if data[p] == 0xFF:
                ln = data[p + 2]
                p += 3 + ln
                continue
            status = data[p]
            kind = status & 0xF0
            if kind in (0x80, 0x90):
                pitch, vel = data[p + 1], data[p + 2]
                p += 3
                if kind == 0x90 and vel:
                    on.setdefault(pitch, []).append(tick)
                else:
                    notes.append((t, pitch, on[pitch].pop(0), tick))
            elif kind == 0xC0:
                p += 2
            else:
                raise AssertionError(hex(status))
        pos = end
    return notes, ppq


def test_midi_plays_the_notes_of_the_musicxml(score):
    music21 = pytest.importorskip("music21")
    notes, ppq = _read_smf(score.to_midi())
    got = sorted((p, Fraction(a, ppq), Fraction(b - a, ppq)) for _, p, a, b in notes)
    s = music21.converter.parse(score.to_musicxml(), format="musicxml").stripTies()
    want = []
    for n in s.recurse().notes:
        if n.duration.isGrace:
            continue
        for p in n.pitches:
            want.append((p.midi, Fraction(n.getOffsetInHierarchy(s)).limit_denominator(960),
                         Fraction(n.duration.quarterLength).limit_denominator(960)))
    graces = sum(len(n.pitches) for n in s.recurse().notes if n.duration.isGrace)
    assert len(want) > 100 and len(got) == len(want) + graces
    assert not Counter(want) - Counter(got)              # every note, at its time, for its length
    assert {t for t, *_ in notes} == {1, 2}            # one track per staff


def test_midi_from_a_small_score():
    xml = """<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>x</part-name>
    </score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>2</divisions>
    <time><beats>3</beats><beat-type>4</beat-type></time></attributes>
    <direction><sound tempo="90"/></direction>
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><tie type="start"/></note>
    <note><pitch><step>E</step><alter>-1</alter><octave>4</octave></pitch><duration>2</duration></note>
    <note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration></note>
    <backup><duration>4</duration></backup>
    <note><rest/><duration>2</duration><staff>2</staff></note>
    <note><grace/><pitch><step>D</step><octave>3</octave></pitch><staff>2</staff></note>
    <note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><staff>2</staff></note>
    </measure><measure number="2">
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>6</duration><tie type="stop"/></note>
    </measure></part></score-partwise>"""
    data = midi.to_midi(xml)
    notes, ppq = _read_smf(data)
    got = sorted((t, p, Fraction(a, ppq), Fraction(b - a, ppq)) for t, p, a, b in notes)
    assert got == [(1, 60, 0, 5), (1, 63, 1, 1), (1, 67, 1, 1),        # C tied over the bar: once
                   (2, 48, 1, 1), (2, 50, 1, midi.GRACE)]
    assert b"\xff\x51\x03" + (666667).to_bytes(3, "big") in data      # 90 quarters a minute
    assert b"\xff\x58\x04\x03\x02" in data                             # 3/4


# ----------------------------------------------------------------------------- born-digital PDFs
def _vector_pdf():
    pytest.importorskip("pypdfium2")
    pytest.importorskip("fontTools")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import vecpdf_fixture as FX
    return FX.make_pdf(FX.piano_page(), "smufl")


def test_a_born_digital_pdf_reads_from_its_vectors():
    pdf = _vector_pdf()
    score = primavista.read(pdf, pdf_mode="vector")
    assert score.pages[0]["read"].startswith("vectors")
    assert len(score.bars) == 2
    assert [n.midi for n in score.bars[0].notes if n.staff == 1] == [69, 71, 72]
    with pytest.raises(ValueError):
        primavista.read(pdf, pdf_mode="scan")


def test_the_vector_path_needs_no_torch(tmp_path):
    """The light install (no PyTorch) reads a born-digital PDF, by its vectors
    and, with pdf_mode=raster, by its pixels on ONNX Runtime."""
    pytest.importorskip("onnxruntime")
    pdf = tmp_path / "v.pdf"
    pdf.write_bytes(_vector_pdf())
    code = ("import sys\n"
            "for m in ('torch', 'safetensors'):\n"
            "    sys.modules[m] = None\n"
            "import primavista\n"
            "s = primavista.read(sys.argv[1], pdf_mode='vector')\n"
            "print(s.pages[0]['read'], len(s.bars))\n")
    env = dict(os.environ, PRIMAVISTA_BACKEND="auto",
               PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    env.pop("PRIMAVISTA_MODEL", None)
    r = subprocess.run([sys.executable, "-c", code, str(pdf)], env=env, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split()[0] == "vectors" and r.stdout.split()[-1] == "2"
