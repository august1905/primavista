"""A disk cache of the network's output (backends.infer, whichever backend runs it), for experiments that
re-read the same lines many times with a fixed model (rule changes, solver
costs): the assembler then runs without the network.

    import netcache; netcache.install(directory)

Entries are keyed by the image's bytes, the interline, the thresholds and
the model file (its size and first MB), so a new model or image misses."""
import hashlib
import json
import os

import numpy as np

_orig = None


def install(directory):
    """Wrap primavista.backends.infer (what the reader calls, on ONNX Runtime or
    PyTorch) with the cache (idempotent)."""
    global _orig
    from primavista import backends, reader
    os.makedirs(directory, exist_ok=True)
    if _orig is not None:
        return
    _orig = backends.infer
    mp = reader.model_path() or ""
    tag = "none"
    if mp:
        with open(mp, "rb") as f:
            tag = f"{os.path.getsize(mp)}_{hashlib.sha1(f.read(1 << 20)).hexdigest()[:12]}"

    def infer(model, img, interline=None, thresholds=None, want_masks=True, **kw):
        if not want_masks or kw:
            return _orig(model, img, interline=interline, thresholds=thresholds, want_masks=want_masks, **kw)
        h = hashlib.sha1(np.ascontiguousarray(img).tobytes())
        h.update(f"v2|{img.shape}|{float(interline or 0):.4f}|{thresholds!r}|{tag}".encode())
        path = os.path.join(directory, h.hexdigest()[:24] + ".npz")
        if os.path.exists(path):
            try:
                z = np.load(path, allow_pickle=False)
                names = list(z["mask_names"])
                objs = [(int(c), str(n), float(x), float(y), float(w), float(hh), float(s))
                        for (c, x, y, w, hh, s), n in zip(z["objs"], z["obj_names"])]
                alts = [[tuple(a) for a in al] for al in json.loads(str(z["alts"]))]
                return {"objects": objs, "alts": alts, "masks": {n: z["masks"][i] for i, n in enumerate(names)},
                        "scale": float(z["scale"]), "timing": {}}
            except Exception:  # noqa: BLE001 - a broken entry is recomputed
                pass
        out = _orig(model, img, interline=interline, thresholds=thresholds, want_masks=True)
        names = list(out["masks"])
        objs = np.asarray([[o[0], o[2], o[3], o[4], o[5], o[6]] for o in out["objects"]], np.float64).reshape(-1, 6)
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, objs=objs, obj_names=np.asarray([o[1] for o in out["objects"]], dtype=str),
                            mask_names=np.asarray(names, dtype=str),
                            masks=np.stack([out["masks"][n] for n in names]) if names else np.zeros((0, 1, 1), np.uint8),
                            scale=np.float64(out["scale"]), alts=np.asarray(json.dumps(out.get("alts") or [])))
        os.replace(tmp, path)
        return out
    backends.infer = infer
