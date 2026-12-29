"""No system is ever lost silently: one that cannot be read stands in the
score as a placeholder bar, is reported (warning, run report, --strict exit
status), and the next system starts from a clean state."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from primavista import assemble, cli, musicxml, reader, toy

PAGE = Path(__file__).resolve().parent.parent / "examples" / "page.png"
SPEC = {"staves": 2, "clefs": [("G", 2, 0), ("F", 4, 0)], "fifths": 2, "time": (3, 4),
        "measures": [{"voices": [(1, "D5/4 E5/4 F#5/4"), (2, "D3/2.")]},
                     {"voices": [(1, "A5/2."), (2, "A2/2.")]}]}


MARKERS = {"ties": ["x"], "slurs": [[1, 1]], "ottava": {"0": 1}, "ending": [2, True]}


def _fake_reader(monkeypatch, fail_at):
    """read_array that reads a toy system (no network) and fails on the
    systems in fail_at (1-based); returns the states it was given."""
    seen = []
    calls = {"n": 0}

    def fake(gray, model, state=None, log=None, expect=None, keep=None):
        calls["n"] += 1
        seen.append(dict(state or {}))
        if calls["n"] in fail_at:
            raise ValueError("no staff found")
        # (the markers of things running on are only looked at, not read)
        carried = {k: v for k, v in (state or {}).items() if k not in MARKERS}
        res, st, _ = assemble.assemble(toy.engrave(SPEC), state=carried)
        st = dict(st)
        st.update(MARKERS)
        return res, st, {"staff": 0.0, "net": 0.0, "assemble": 0.0}
    monkeypatch.setattr(reader, "read_array", fake)
    monkeypatch.setattr(reader, "load_model", lambda *a, **k: None)
    return seen


def test_a_system_that_fails_stands_as_a_placeholder(tmp_path, monkeypatch, capsys):
    seen = _fake_reader(monkeypatch, {3})
    out, rep = tmp_path / "s.musicxml", tmp_path / "run.json"
    assert cli.main([str(PAGE), "-o", str(out), "--report", str(rep)]) == 0
    err = capsys.readouterr().err
    assert "system 3" in err and "not read" in err and "placeholder" in err
    root = ET.parse(out).getroot()
    assert len(root.findall("part/measure/print")) == 4          # still 5 systems
    words = [w.text for w in root.iter("words")]
    assert len(words) == 1 and "not read" in words[0]
    # the placeholder bar: a whole-bar rest on each staff, in the meter in force
    ph = [m for m in root.findall("part/measure") if m.find("direction/direction-type/words") is not None][0]
    rests = ph.findall("note/rest")
    assert len(rests) == 2 and all(r.get("measure") == "yes" for r in rests)
    r = json.loads(rep.read_text(encoding="utf-8"))
    assert [s["read"] for s in r["systems"]] == [True, True, False, True, True]
    assert r["failures"][0]["system"] == 3 and "no staff found" in r["failures"][0]["error"]
    # the system after the lost one keeps key, meter and clefs, nothing that ran on
    after = seen[3]
    assert after["fifths"] == 2 and list(after["time"]) == [3, 4] and after["clefs"]
    assert not any(k in after for k in ("ties", "slurs", "ottava", "ending"))
    # ... while one after a system that was read gets all of it
    assert "ties" in seen[1] and "slurs" in seen[1]


def test_strict_fails_when_a_system_is_lost(tmp_path, monkeypatch):
    _fake_reader(monkeypatch, {2})
    assert cli.main([str(PAGE), "-o", str(tmp_path / "s.musicxml"), "--strict"]) == 3
    _fake_reader(monkeypatch, set())
    assert cli.main([str(PAGE), "-o", str(tmp_path / "t.musicxml"), "--strict"]) == 0


def test_nothing_read_is_an_error(tmp_path, monkeypatch):
    _fake_reader(monkeypatch, {1, 2, 3, 4, 5})
    assert cli.main([str(PAGE), "-o", str(tmp_path / "s.musicxml")]) == 1


def test_placeholder_system(tmp_path):
    st = {"fifths": -3, "time": [6, 8], "clefs": [["G", 2, 0], ["F", 4, 0]]}
    res = reader.placeholder(st, 2, "system 4 not read (ValueError: no staff found)", bars=2)
    root = ET.parse(musicxml.write(res, str(tmp_path / "p.musicxml"))).getroot()
    ms = root.findall("part/measure")
    assert len(ms) == 2
    assert root.findtext("part/measure/attributes/key/fifths") == "-3"
    assert root.findtext("part/measure/attributes/time/beats") == "6"
    assert [n.findtext("duration") for n in ms[0].findall("note")] == [n.findtext("duration")
                                                                        for n in ms[1].findall("note")]
    assert len(list(root.iter("words"))) == 1
