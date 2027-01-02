"""ReaderNet on ONNX Runtime: the light, torch-free backend.

The .onnx file is made from a .safetensors checkpoint by train/export_onnx.py.
Its graph takes the padded network input (1, 1, H, W) float32 (ink = 1,
H and W multiples of 32) and gives

    heat  (1, K, H/2, W/2) float32   class heatmap logits
    reg   (1, 4, H/2, W/2) float32   sub-cell offset and box size
    mask  (1, H, W, M)     uint8     line-mask probabilities x 255, rounded

and its metadata ("primavista", JSON) holds the checkpoint's metadata (class
and mask names, interlines, thresholds) plus the SHA-256 of the checkpoint
it was exported from (source_sha256)."""
from __future__ import annotations

import json
import os
import time

import numpy as np

from . import common

FORMAT = "readernet-v1"
MAX_MODEL_BYTES = 1 << 30
OUTPUTS = ("heat", "reg", "mask")


def available():
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


class OnnxReader:
    """A loaded ReaderNet on ONNX Runtime. `meta` is the checkpoint's
    metadata; `infer` has the signature and result of primavista.net.infer."""

    backend = "onnx"

    def __init__(self, path, threads=None):
        import onnxruntime as ort
        if os.path.getsize(path) > MAX_MODEL_BYTES:
            raise ValueError(f"{path}: too big for a {FORMAT} model")
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads or common.default_threads())
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # idle threads sleep instead of spinning: the assembler runs between
        # two networks and batch workers share the cores
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        # no CPU arena and no memory pattern: every system has its own input
        # size, so the arena grows (by powers of two) to the largest one and
        # keeps it, and a pattern is never reused. Without them a wide
        # four-staff system peaks at half the memory (0.63 GB, not 1.20), the
        # network 4% slower, the same numbers.
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        so.log_severity_level = 3
        with open(path, "rb") as f:          # bytes: some builds can't open non-ASCII paths
            data = f.read()
        self.session = ort.InferenceSession(data, so, providers=["CPUExecutionProvider"])
        head = self.session.get_modelmeta().custom_metadata_map.get("primavista")
        if not head:
            raise ValueError(f"{path}: not a {FORMAT} ONNX model (no primavista metadata)")
        meta = json.loads(head)
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} ONNX model")
        names = [o.name for o in self.session.get_outputs()]
        if tuple(names[:3]) != OUTPUTS:
            raise ValueError(f"{path}: outputs {names}, expected {list(OUTPUTS)}")
        self.input_name = self.session.get_inputs()[0].name
        self.meta = meta
        self.path = path
        self.threads = so.intra_op_num_threads

    def run(self, x):
        """(1, 1, H, W) float32 -> heat, reg (NCHW float32), mask (NHWC uint8)."""
        return self.session.run(list(OUTPUTS), {self.input_name: x})

    def infer(self, img, interline=None, thresholds=None, want_masks=True, mask_dtype=np.uint8,
              max_pixels=2_600_000, tile_w=1536, overlap=128, max_objects=4000):
        """See primavista.net.infer: the same arguments and result. Masks
        are computed as uint8 in the graph; mask_dtype=np.float32 gives them
        divided by 255."""
        t0 = time.perf_counter()
        meta = self.meta
        src_il = float(interline or meta["src_interline"])
        s = meta["net_interline"] / src_il
        names = meta["class_names"]
        thr = thresholds if thresholds is not None else meta["thresholds"]
        if isinstance(thr, (int, float)):
            thr = [float(thr)] * len(names)

        g = common.to_gray(img)
        H, W = g.shape
        small = common.resize_to(g, s)
        hn, wn = small.shape
        sx, sy = wn / W, hn / H
        x = common.pad32(common.to_input(small))[None, None]
        t1 = time.perf_counter()
        heat, reg, mask = common.forward_tiled(self.run, x, max_pixels, tile_w, overlap)
        t2 = time.perf_counter()

        hh, hw = (hn + 1) // 2, (wn + 1) // 2
        det = common.decode_heat(heat[0, :, :hh, :hw], reg[0, :, :hh, :hw], thr, max_objects)
        objs = common.objects(det, names, sx, sy, meta["net_interline"])
        del heat, reg                        # what is left to do needs only the masks
        t3 = time.perf_counter()

        masks = {}
        if want_masks:
            masks = common.masks_to_image(mask[0, :hn, :wn], meta["mask_names"], W, H)
            if mask_dtype != np.uint8:
                masks = {k: v.astype(np.float32) * (1.0 / 255.0) for k, v in masks.items()}
        t4 = time.perf_counter()
        return {"objects": objs, "masks": masks, "scale": s,
                "timing": {"prep": t1 - t0, "net": t2 - t1, "decode": t3 - t2,
                           "masks": t4 - t3, "total": t4 - t0}}
