"""The network-output hooks of the training tools (train/netcache.py, the oracle of
train/attribution.py) wrap primavista.backends.infer, what the reader calls on either
backend: wrapping net.infer missed every reading done on ONNX Runtime."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
import netcache  # noqa: E402
from primavista import backends  # noqa: E402


class _OnnxLike:
    """A model as backends.load returns it for ONNX Runtime: infer() is its own method."""
    backend = "onnx"

    def __init__(self):
        self.calls = 0

    def infer(self, img, interline=None, thresholds=None, want_masks=True, **kw):
        self.calls += 1
        return {"objects": [(0, "notehead_black", 10.0, 12.0, 22.0, 20.0, 0.9)], "alts": [],
                "masks": {"stem": np.zeros(img.shape, np.uint8)}, "scale": 1.0, "timing": {}}


def test_the_cache_serves_readings_run_on_onnx_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(netcache, "_orig", None)
    monkeypatch.setattr(backends, "infer", backends.infer)    # restored after the test
    netcache.install(str(tmp_path))
    m, img = _OnnxLike(), np.full((40, 60), 255, np.uint8)
    a = backends.infer(m, img, interline=20.0, thresholds=None)
    b = backends.infer(m, img, interline=20.0, thresholds=None)
    assert m.calls == 1                                       # the second reading came from the cache
    assert a["objects"][0][:2] == b["objects"][0][:2] == (0, "notehead_black")
    assert list(tmp_path.iterdir())


def test_the_attribution_oracle_reaches_readings_run_on_onnx_runtime():
    """read_line's oracle must replace what the reader gets from backends.infer."""
    src = (Path(__file__).resolve().parents[1] / "train" / "attribution.py").read_text(encoding="utf-8")
    body = src[src.index("def read_line"):src.index("# ---", src.index("def read_line"))]
    assert "backends.infer = patched" in body and "net.infer =" not in body
