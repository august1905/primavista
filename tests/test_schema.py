"""Every MusicXML file the reader writes is valid MusicXML 4.0.

The official schema (the W3C Music Notation Community Group's XSD) is not
copied into this repository: it is fetched once into a cache outside it
(PRIMAVISTA_XSD_DIR, else ~/.cache/primavista/musicxml-4.0). With no network
and no cache, or without lxml (pip install primavista[dev]), these tests are
skipped."""
import os
import re
import sys
import urllib.request
from pathlib import Path

import pytest

etree = pytest.importorskip("lxml.etree")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_assembly as TA  # noqa: E402
import test_marks as TM  # noqa: E402

from primavista import assemble, cli, join, musicxml, toy  # noqa: E402

BASE = "https://raw.githubusercontent.com/w3c-cg/musicxml/v4.0/schema/"
FILES = ("musicxml.xsd", "xlink.xsd", "xml.xsd")
PAGE = Path(__file__).resolve().parent.parent / "examples" / "page.png"


def _schema_dir():
    d = Path(os.environ.get("PRIMAVISTA_XSD_DIR") or Path.home() / ".cache" / "primavista" / "musicxml-4.0")
    if all((d / f).exists() for f in FILES):
        return d
    d.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if (d / f).exists():
            continue
        with urllib.request.urlopen(BASE + f, timeout=30) as r:
            data = r.read().decode("utf-8")
        if f == "musicxml.xsd":
            # the imports point at w3.org / musicxml.org copies: use ours
            data = re.sub(r'schemaLocation="[^"]*/(xml|xlink)\.xsd"', r'schemaLocation="\1.xsd"', data)
        (d / (f + ".part")).write_text(data, encoding="utf-8")
        os.replace(d / (f + ".part"), d / f)
    return d


@pytest.fixture(scope="module")
def xsd():
    try:
        d = _schema_dir()
    except OSError as e:
        pytest.skip(f"MusicXML 4.0 schema not available: {e}")
    return etree.XMLSchema(etree.parse(str(d / "musicxml.xsd")))


def _valid(xsd, path):
    doc = etree.parse(str(path))
    ok = xsd.validate(doc)
    errors = [f"{e.line}: {e.message}" for e in list(xsd.error_log)[:5]]
    assert ok, f"{path}: " + "; ".join(errors)


@pytest.mark.parametrize("name", sorted(TA.SCEN))
def test_every_toy_scenario_is_valid(xsd, tmp_path, name):
    d = toy.engrave(TA._spec(name))
    res, _, _ = assemble.assemble(d)
    _valid(xsd, musicxml.write(res, str(tmp_path / "s.musicxml")))


MARKS = {
    "articulations": [{"voices": [(1, "C5/4+staccato D5/4+accent E5/4+tenuto F5/4+marcato"),
                                  (2, "C3/2+artic G2/2")]}],
    "ornaments": [{"segno": True, "voices": [(1, "G5/4+trill A5/8+orn B5/8 [C5,E5,G5]/4+arp C6/4+breath"),
                                             (2, "C3/2+trem r/2+fermata")]},
                  {"coda": True, "voices": [(1, "C6/1+fermata"), (2, "C3/1")]}],
    "slurs_hairpins_pedal": [
        {"voices": [(1, "C5/4 D5/4 sl( E5/4 F5/4"), (2, "ped cresc( C3/4 D3/4 E3/4 cresc) F3/4")]},
        {"voices": [(1, "G5/4 sl) A5/4 sl( B5/2"), (2, "dim( C3/4 D3/4 dim) pedup E3/2")]},
        {"voices": [(1, "[C5,E5]/2 D5/2 sl)"), (2, "C3/1")]}],
    "octave_shifts": [{"voices": [(1, "8va( C7/4 D7/4 E7/4 F7/4 8va)"), (2, "8vb( C1/2 G1/2 8vb)")]},
                      {"voices": [(1, "C6/1"), (2, "C2/1")]}],
}


@pytest.mark.parametrize("name", sorted(MARKS))
def test_marks_are_valid(xsd, tmp_path, name):
    res, _ = TM._read(TM._spec(MARKS[name]))
    _valid(xsd, musicxml.write(res, str(tmp_path / "s.musicxml")))


def test_joined_systems_are_valid(xsd, tmp_path):
    paths, st = [], {}
    for k, name in enumerate(sorted(MARKS)):
        d = toy.engrave(TM._spec(MARKS[name]))
        res, st, _ = assemble.assemble(d, state=st)
        paths.append(musicxml.write(res, str(tmp_path / f"s{k}.musicxml")))
    out = tmp_path / "all.musicxml"
    join.join(paths, str(out), title="Joined")
    _valid(xsd, out)


def test_joined_pedals_are_valid(xsd, tmp_path):
    # releases the join adds (a "Ped." while the pedal is down, a pedal still
    # down at the end) are valid too
    paths = []
    for k, (spec, over) in enumerate((([{"voices": [(1, "C5/4 D5/4 E5/4 F5/4"), (2, "ped C3/2 ped D3/2")]}], {}),
                                      ([{"voices": [(1, "G5/4 A5/4 B5/2"), (2, "pedup C3/2 ped D3/2")]}],
                                       {"print_time": False}))):
        res, _ = TM._read(TM._spec(spec, **over))
        paths.append(musicxml.write(res, str(tmp_path / f"p{k}.musicxml")))
    out = tmp_path / "pedals.musicxml"
    join.join(paths, str(out))
    _valid(xsd, out)


def test_a_read_page_is_valid(xsd, tmp_path):
    out = tmp_path / "page.musicxml"
    assert cli.main([str(PAGE), "-o", str(out)]) == 0
    _valid(xsd, out)


def test_texts_are_valid(xsd, tmp_path):
    import test_text as TT
    for k, res in enumerate(TT.text_systems()):
        _valid(xsd, musicxml.write(res, str(tmp_path / f"t{k}.musicxml")))
