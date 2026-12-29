"""The same image reads the same every run.

Python seeds its string hashing per process, so anything that breaks a tie
by the order of a set of strings (max(set(...), key=...count), iterating a
set) can read the same image two ways from one run to the next. Two systems
of the example page are read in two processes with different hash seeds and
must give the same MusicXML."""
import os
import subprocess
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "examples" / "page.png"
TWO_SYSTEMS = 923            # a blank row between the example page's second and third systems


def _read(img, out, seed):
    code = ("from primavista import cli\n"
            f"raise SystemExit(cli.main([{str(img)!r}, '-o', {str(out)!r}]))\n")
    env = dict(os.environ, PYTHONHASHSEED=str(seed), OMP_NUM_THREADS="2",
               PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", code], cwd=str(out.parent), env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    return out.read_text(encoding="utf-8")


def test_two_hash_seeds_read_the_same_music(tmp_path):
    img = tmp_path / "two.png"
    cv2.imwrite(str(img), cv2.imread(str(PAGE), cv2.IMREAD_GRAYSCALE)[:TWO_SYSTEMS])
    a = _read(img, tmp_path / "seed0.musicxml", 0)
    b = _read(img, tmp_path / "seed1.musicxml", 1)
    assert a.count("<pitch>") > 20
    assert a == b
