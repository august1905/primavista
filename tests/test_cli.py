"""Whole pages through the command line, and files that must be refused."""
import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest

from primavista import cli, net

PAGE = Path(__file__).resolve().parent.parent / "examples" / "page.png"


def test_a_page_becomes_one_score(tmp_path):
    out = tmp_path / "Prélude.musicxml"
    keep = tmp_path / "keep"
    assert cli.main([str(PAGE), "-o", str(out), "--title", "A < B & C", "--keep", str(keep)]) == 0
    root = ET.parse(out).getroot()
    assert root.findtext("work/work-title") == "A < B & C"
    bars = root.findall("part/measure")
    numbers = [int(m.get("number")) for m in bars]
    assert numbers == list(range(numbers[0], numbers[0] + len(bars)))
    assert len(root.findall("part/measure/print")) == 4          # 5 systems
    assert len(list(root.iter("pitch"))) > 100
    assert len(list(keep.glob("*.reader.json"))) == 5
    # every voice's time adds up: no bar ends past its longest voice
    for m in bars:
        t = 0
        for e in m:
            d = int(e.findtext("duration") or 0)
            if e.tag == "backup":
                t -= d
            elif e.tag == "forward" or (e.tag == "note" and e.find("chord") is None):
                t += d
            assert t >= 0


def test_an_existing_file_is_not_overwritten(tmp_path):
    out = tmp_path / "x.musicxml"
    out.write_text("mine")
    with pytest.raises(SystemExit):
        cli.main([str(PAGE), "-o", str(out)])
    assert out.read_text() == "mine"


def test_bad_input_gives_an_error_not_a_score(tmp_path):
    out = tmp_path / "x.musicxml"
    junk, blank, other = tmp_path / "junk.png", tmp_path / "blank.png", tmp_path / "x.txt"
    junk.write_bytes(b"not a picture")
    blank.write_bytes(cv2.imencode(".png", np.full((900, 700), 255, np.uint8))[1].tobytes())
    other.write_text("x")
    for p in (junk, blank, other, tmp_path / "missing.png"):
        assert cli.main([str(p), "-o", str(out)]) == 1
        assert not out.exists()


def test_a_pickled_model_is_refused_and_does_not_run(tmp_path):
    flag = tmp_path / "ran"

    class Evil:
        def __reduce__(self):
            return (open, (str(flag), "w"))
    p = tmp_path / "evil.safetensors"
    p.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(Exception):
        net.load(str(p))
    assert not flag.exists()
