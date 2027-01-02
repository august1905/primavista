"""Running out of memory is not something in the image: the system is read
again once memory is freed, and if memory stays short the reading stops with
a clear out-of-memory error. Regression: under memory pressure (benchmark
reads beside a training run) every system of a page failed with MemoryError,
each became a placeholder, and the page came back as "no system could be
read", scored as an empty page, with nothing saying memory was the cause."""
import cv2
import pytest

from primavista import api, assemble, cli, reader, toy

from test_no_loss import PAGE, SPEC


def _fake_reader(monkeypatch, fail_at, exc):
    """read_array that reads a toy system (no network) and raises exc on the
    calls in fail_at (1-based, counting every try)."""
    calls = {"n": 0}

    def fake(gray, model, state=None, log=None, expect=None, keep=None):
        calls["n"] += 1
        if calls["n"] in fail_at:
            raise exc
        res, st, _ = assemble.assemble(toy.engrave(SPEC), state=dict(state or {}))
        return res, st, {"staff": 0.0, "net": 0.0, "assemble": 0.0}
    monkeypatch.setattr(reader, "read_array", fake)
    monkeypatch.setattr(reader, "load_model", lambda *a, **k: None)
    monkeypatch.setattr(reader, "OOM_WAIT", 0.0)
    return calls


def test_a_system_that_ran_out_of_memory_is_read_again(tmp_path, monkeypatch, capsys):
    calls = _fake_reader(monkeypatch, {3}, MemoryError())
    out, rep = tmp_path / "s.musicxml", tmp_path / "run.json"
    assert cli.main([str(PAGE), "-o", str(out), "--report", str(rep)]) == 0
    assert calls["n"] == 6                          # 5 systems, the third read twice
    assert "not read" not in capsys.readouterr().err
    assert "not read" not in out.read_text(encoding="utf-8")


def test_memory_short_on_every_try_stops_the_reading_loudly(tmp_path, monkeypatch, capsys):
    _fake_reader(monkeypatch, {3, 4, 5}, MemoryError())
    out = tmp_path / "s.musicxml"
    assert cli.main([str(PAGE), "-o", str(out)]) == 1
    err = capsys.readouterr().err
    assert "out of memory" in err and "system 3" in err
    assert not out.exists()                         # no score with a hole where music is
    _fake_reader(monkeypatch, {1, 2, 3}, cv2.error("Insufficient memory"))
    with pytest.raises(MemoryError, match="out of memory"):
        api.read(str(PAGE))


def test_out_of_memory_is_recognised_whoever_raised_it():
    assert reader.out_of_memory(MemoryError())
    assert reader.out_of_memory(cv2.error("OpenCV(4.10) Insufficient memory (Failed to allocate 9 bytes)"))
    assert reader.out_of_memory(RuntimeError("[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : bad allocation"))
    assert reader.out_of_memory(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert not reader.out_of_memory(RuntimeError("no staff found"))
    assert not reader.out_of_memory(ValueError("a value that says out of memory"))


def test_nothing_read_says_why(tmp_path, monkeypatch, capsys):
    _fake_reader(monkeypatch, {1, 2, 3, 4, 5}, ValueError("no staff found"))
    assert cli.main([str(PAGE), "-o", str(tmp_path / "s.musicxml")]) == 1
    err = capsys.readouterr().err
    assert "no system could be read" in err and "no staff found" in err
