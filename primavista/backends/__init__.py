"""The engine that runs ReaderNet.

    from primavista import backends
    model = backends.load()                    # the shipped model, best engine installed
    out = backends.infer(model, gray, interline=20.0)    # the result of net.infer

Two backends give the same detections (tests/test_backends.py):

* "onnx": ONNX Runtime, the default install (numpy, OpenCV, onnxruntime);
  runs models/reader.onnx.
* "torch": PyTorch, `pip install primavista[torch]` (also needed to train);
  runs models/reader.safetensors.

Choose with backend= or $PRIMAVISTA_BACKEND: auto (default), onnx or torch;
threads per inference with threads= or $PRIMAVISTA_THREADS.
"auto" takes ONNX Runtime when it is installed and an ONNX model made from the
checkpoint in use is there, else PyTorch. An ONNX model records the SHA-256
of the checkpoint it was exported from (train/export_onnx.py); one that no
longer matches its checkpoint is not used while PyTorch can run the
checkpoint itself.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import threading
import warnings

from . import common  # noqa: F401  (re-exported for callers)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(HERE, "models")
DEFAULT_CHECKPOINT = os.path.join(MODELS, "reader.safetensors")
DEFAULT_ONNX = os.path.join(MODELS, "reader.onnx")
CHOICES = ("auto", "onnx", "torch")


class BackendUnavailable(RuntimeError):
    """No engine installed can run the model asked for."""


def _findable(name):
    """Installed, without importing it (importing PyTorch takes seconds)."""
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def installed():
    """The backends whose engine is installed, preferred first."""
    out = []
    if _findable("onnxruntime"):
        out.append("onnx")
    if _findable("torch") and _findable("safetensors"):
        out.append("torch")
    return out


_hashes = {}
_hash_lock = threading.Lock()


def sha256(path):
    """SHA-256 (hex) of a file, cached by path, size and modification time."""
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    with _hash_lock:
        if key in _hashes:
            return _hashes[key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    with _hash_lock:
        _hashes[key] = h.hexdigest()
    return _hashes[key]


def onnx_for(checkpoint):
    """The ONNX model next to a checkpoint (same name, .onnx), or None."""
    p = os.path.splitext(checkpoint)[0] + ".onnx"
    return p if os.path.isfile(p) else None


def default_model():
    """$PRIMAVISTA_MODEL, else the shipped checkpoint, else the shipped ONNX
    model (an install may carry only that); None if there is none."""
    p = os.environ.get("PRIMAVISTA_MODEL")
    if p:
        return p if os.path.isfile(p) else None
    for p in (DEFAULT_CHECKPOINT, DEFAULT_ONNX):
        if os.path.isfile(p):
            return p
    return None


def choice(backend=None):
    b = (backend or os.environ.get("PRIMAVISTA_BACKEND") or "auto").strip().lower()
    if b not in CHOICES:
        raise ValueError(f"backend {b!r}: use one of {', '.join(CHOICES)}")
    return b


def load(path=None, backend=None, threads=None):
    """Load a ReaderNet model for inference. path: a .safetensors checkpoint
    or an .onnx model (default: default_model()). Returns an object with
    `.meta` (the checkpoint's metadata), `.backend` ("onnx" or "torch") and
    `.path` (the file it runs), for infer()."""
    path = path or default_model()
    if path is None or not os.path.isfile(path):
        raise FileNotFoundError(f"no model file ({path or DEFAULT_CHECKPOINT})")
    b = choice(backend)
    have = installed()
    is_onnx = path.lower().endswith(".onnx")
    if is_onnx:
        if b == "torch":
            raise BackendUnavailable(f"{os.path.basename(path)} is an ONNX model: it runs on ONNX Runtime")
        if "onnx" not in have:
            raise BackendUnavailable("ONNX Runtime is not installed: pip install onnxruntime")
        return _load_onnx(path, threads)
    onnx_path = onnx_for(path)
    if b == "torch" or (b == "auto" and (onnx_path is None or "onnx" not in have)):
        if "torch" not in have:
            if b == "auto" and onnx_path is None:
                raise BackendUnavailable(
                    f"{os.path.basename(path)} needs PyTorch (pip install primavista[torch]) "
                    "or its ONNX export (train/export_onnx.py)")
            raise BackendUnavailable("PyTorch is not installed: pip install primavista[torch]")
        return _load_torch(path, threads)
    # onnx (asked for, or auto with both an ONNX model and ONNX Runtime)
    if onnx_path is None:
        raise BackendUnavailable(f"no ONNX model next to {os.path.basename(path)} "
                                 "(make one with train/export_onnx.py)")
    if "onnx" not in have:
        raise BackendUnavailable("ONNX Runtime is not installed: pip install onnxruntime")
    model = _load_onnx(onnx_path, threads)
    src = model.meta.get("source_sha256")
    if src and src != sha256(path):
        msg = (f"{os.path.basename(onnx_path)} was exported from another checkpoint than "
               f"{os.path.basename(path)}: re-export it with train/export_onnx.py")
        if b == "auto" and "torch" in have:
            warnings.warn(msg + "; using PyTorch", RuntimeWarning, stacklevel=2)
            return _load_torch(path, threads)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return model


def _load_onnx(path, threads):
    from .onnxrt import OnnxReader
    return OnnxReader(path, threads)


def _load_torch(path, threads):
    from .. import net
    if threads is None and os.environ.get("PRIMAVISTA_THREADS"):
        threads = common.default_threads()
    model = net.load(path, threads=threads)
    model.backend = "torch"
    model.path = path
    return model


def infer(model, img, **kw):
    """Detect glyphs and line masks in a chunk image: net.infer's arguments
    and result, on whichever backend `model` was loaded for."""
    if getattr(model, "backend", None) == "onnx":
        return model.infer(img, **kw)
    from .. import net
    return net.infer(model, img, **kw)


def describe(model):
    """{"backend", "file", "sha256", "checkpoint_sha256"} of a loaded model
    (written into outputs so a reading can be traced to the model)."""
    if model is None:
        return {}
    path = getattr(model, "path", None)
    out = {"backend": getattr(model, "backend", "torch"),
           "file": os.path.basename(path) if path else None,
           "sha256": sha256(path) if path and os.path.isfile(path) else None}
    src = (getattr(model, "meta", None) or {}).get("source_sha256")
    out["checkpoint_sha256"] = src or out["sha256"]
    return out
