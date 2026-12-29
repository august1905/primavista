"""Export a ReaderNet checkpoint (.safetensors) to ONNX for the torch-free
backend (primavista/backends/onnxrt.py).

    python train/export_onnx.py                           # the shipped model -> primavista/models/reader.onnx
    python train/export_onnx.py --model run/best.safetensors --out run/best.onnx
    python train/export_onnx.py --int8 reader.int8.onnx --calib DIR   # also an int8 variant

Run it again whenever the checkpoint changes: the ONNX model records the
SHA-256 of the checkpoint it came from, and the runtime will not use an ONNX
model whose checkpoint is not the one next to it (tests/test_backends.py
fails until it is re-exported).

What the graph holds (needs torch and the `onnx` package, i.e. the train
extra; onnxruntime to check it):
* The network with its BatchNorms unfolded and every conv weight stored as
  the float16 values of the checkpoint (Cast to float32 in the graph), so the
  file is no bigger than the checkpoint and holds exactly its numbers; ONNX
  Runtime folds the BatchNorms into the convs when it loads the model.
* The mask head's sigmoid, x 255 and rounding to uint8, in NHWC, as
  net.infer computes them.
* Metadata "primavista": the checkpoint's metadata, source_sha256, and the
  versions that made it.

The export is checked against PyTorch on a synthetic chunk (and on --check
images): heatmaps and offsets within 1e-3, masks within 1/255, and the
decoded objects the same."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from primavista import net  # noqa: E402
from primavista.backends import common  # noqa: E402

OPSET = 17


class ForExport(nn.Module):
    """ReaderNet with the mask post-processing of net.infer in the graph."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        if len(out) != 3:
            raise SystemExit(f"the network has {len(out)} outputs; export_onnx.py and "
                             "backends/onnxrt.py know heat, reg and mask only: teach them the new ones")
        heat, reg, mask = out
        m = (torch.sigmoid(mask) * 255.0 + 0.5).to(torch.uint8)
        return heat, reg, m.permute(0, 2, 3, 1)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def export_graph(model, dst):
    wrapped = ForExport(model).eval()
    x = torch.rand(1, 1, 256, 1024)
    names = dict(input_names=["image"], output_names=["heat", "reg", "mask"])
    with torch.no_grad():
        try:
            torch.onnx.export(
                wrapped, (x,), dst, dynamo=False, opset_version=OPSET, do_constant_folding=True,
                training=torch.onnx.TrainingMode.PRESERVE,
                dynamic_axes={"image": {2: "H", 3: "W"}, "heat": {2: "H2", 3: "W2"},
                              "reg": {2: "H2", 3: "W2"}, "mask": {1: "H", 2: "W"}}, **names)
        except (TypeError, AttributeError, RuntimeError) as e:     # no legacy exporter: torch.export
            print(f"legacy exporter unavailable ({type(e).__name__}); using torch.export", file=sys.stderr)
            H, W = torch.export.Dim("H", min=1, max=512), torch.export.Dim("W", min=1, max=4096)
            torch.onnx.export(wrapped, (x,), dst, dynamo=True, opset_version=OPSET,
                              dynamic_shapes={"x": {2: 32 * H, 3: 32 * W}}, **names)


def half_storage(mo):
    """Store every conv weight that is exactly a float16 (the checkpoint keeps
    them so) as float16 + a Cast node."""
    from onnx import TensorProto, helper, numpy_helper
    g = mo.graph
    weights = {n.input[1] for n in g.node if n.op_type == "Conv"}
    casts, n = [], 0
    for t in list(g.initializer):
        if t.name not in weights or t.data_type != TensorProto.FLOAT:
            continue
        a = numpy_helper.to_array(t)
        h = a.astype(np.float16)
        if not np.array_equal(h.astype(np.float32), a):
            continue
        g.initializer.remove(t)
        g.initializer.append(numpy_helper.from_array(h, t.name + "__f16"))
        casts.append(helper.make_node("Cast", [t.name + "__f16"], [t.name], to=TensorProto.FLOAT,
                                      name=t.name + "__cast"))
        n += 1
    for c in reversed(casts):
        g.node.insert(0, c)
    return n


def export(src, dst):
    import onnx
    model = net.load(src, threads=2, fuse=False)
    model = model.to(memory_format=torch.contiguous_format).eval()
    meta = dict(model.meta)
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, "raw.onnx")
        export_graph(model, raw)
        mo = onnx.load(raw)
    n16 = half_storage(mo)
    meta.update({
        "source_sha256": file_sha256(src),
        "source_file": os.path.basename(src),
        "export": {"torch": torch.__version__, "onnx": onnx.__version__, "opset": OPSET,
                   "outputs": {"heat": "(1, K, H/2, W/2) float32 logits",
                               "reg": "(1, 4, H/2, W/2) float32: dx, dy, w, h",
                               "mask": "(1, H, W, M) uint8: round(255 * sigmoid)"}},
    })
    del mo.metadata_props[:]
    p = mo.metadata_props.add()
    p.key, p.value = "primavista", json.dumps(meta)
    mo.producer_name = "primavista"
    onnx.checker.check_model(mo)
    tmp_dst = dst + ".part"
    onnx.save(mo, tmp_dst)
    os.replace(tmp_dst, dst)
    print(f"{dst}: {os.path.getsize(dst) / 1e6:.1f} MB ({n16} weights stored as float16)")
    return model


# ----------------------------------------------------------------------------- checks
def synthetic_chunk(width=1800, il=20):
    import cv2
    top, gap = int(8.5 * il), 7 * il
    h = top + 4 * il + gap + 4 * il + int(6.5 * il)
    img = np.full((h, width), 255, np.uint8)
    for y0 in (top, top + 4 * il + gap):
        for k in range(5):
            cv2.line(img, (30, y0 + k * il), (width - 30, y0 + k * il), 0, 2)
        for i, x in enumerate(range(150, width - 100, 90)):
            y = y0 + (i % 9) * il // 2
            cv2.ellipse(img, (x, y), (11, 8), -20, 0, 360, 0, -1)
            cv2.line(img, (x + 10, y), (x + 10, y - 70), 0, 2)
        for bx in (30, width // 2, width - 30):
            cv2.line(img, (bx, y0), (bx, y0 + 4 * il), 0, 2)
    return img


def compare(torch_model, onnx_model, img, label, tiles=False):
    """Max differences of the raw outputs and of the decoded objects."""
    kw = dict(max_pixels=1, tile_w=768, overlap=192) if tiles else {}
    a = net.infer(torch_model, img, **kw)
    b = onnx_model.infer(img, **kw)
    oa = [(o[0], round(o[2], 1), round(o[3], 1)) for o in a["objects"]]
    ob = [(o[0], round(o[2], 1), round(o[3], 1)) for o in b["objects"]]
    same = oa == ob
    dscore = max((abs(x[6] - y[6]) for x, y in zip(a["objects"], b["objects"])), default=0.0)
    dmask = max(int(np.abs(a["masks"][k].astype(int) - b["masks"][k].astype(int)).max()) for k in a["masks"])
    print(f"  {label}{' (tiled)' if tiles else ''}: {len(oa)} / {len(ob)} objects, same {same}, "
          f"max score diff {dscore:.1e}, max mask diff {dmask}/255")
    return same and dscore < 1e-3 and dmask <= 1


def check(src, dst, images=()):
    from primavista.backends.onnxrt import OnnxReader
    from primavista.detections import read_gray
    tm = net.load(src, threads=4)
    om = OnnxReader(dst, threads=4)
    ok = compare(tm, om, synthetic_chunk(), "synthetic chunk")
    ok &= compare(tm, om, synthetic_chunk(2600), "synthetic chunk", tiles=True)
    for p in images:
        ok &= compare(tm, om, read_gray(p), os.path.basename(p))
    print("parity:", "ok" if ok else "FAILED")
    return ok


# ----------------------------------------------------------------------------- int8
def quantize_int8(src_onnx_fp32, dst, calib_images, n=48):
    """Static int8 quantisation (QDQ, per-channel weights), calibrated on
    `calib_images` at the network's input scale."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from primavista.backends.onnxrt import OnnxReader
    from primavista.detections import read_gray
    meta = OnnxReader(src_onnx_fp32, threads=2).meta

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.items = iter(calib_images[:n])

        def get_next(self):
            p = next(self.items, None)
            if p is None:
                return None
            g = read_gray(p)
            small = common.resize_to(g, meta["net_interline"] / meta["src_interline"])
            x = common.pad32(common.to_input(small))[None, None]
            return {"image": x[..., :min(x.shape[-1], 1536)].copy()}

    with tempfile.TemporaryDirectory() as tmp:
        pre = os.path.join(tmp, "pre.onnx")
        quant_pre_process(src_onnx_fp32, pre, skip_symbolic_shape=True)
        quantize_static(pre, dst, Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        op_types_to_quantize=["Conv"])
    import onnx
    mo = onnx.load(dst)
    del mo.metadata_props[:]
    p = mo.metadata_props.add()
    p.key, p.value = "primavista", json.dumps(dict(meta, quantized="int8 static QDQ, per-channel conv weights"))
    onnx.save(mo, dst)
    print(f"{dst}: {os.path.getsize(dst) / 1e6:.1f} MB (int8)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(os.path.dirname(HERE), "primavista", "models",
                                                    "reader.safetensors"))
    ap.add_argument("--out", help="default: the checkpoint's path with .onnx")
    ap.add_argument("--check", nargs="*", default=[], metavar="IMAGE", help="also compare on these chunk images")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--int8", metavar="OUT", help="also write an int8 model here (needs --calib)")
    ap.add_argument("--calib", metavar="DIR", help="chunk images (*.png) to calibrate the int8 model on")
    a = ap.parse_args()
    out = a.out or os.path.splitext(a.model)[0] + ".onnx"
    export(a.model, out)
    if not a.no_check and not check(a.model, out, a.check):
        sys.exit(1)
    if a.int8:
        if not a.calib:
            ap.error("--int8 needs --calib DIR")
        imgs = sorted(os.path.join(a.calib, f) for f in os.listdir(a.calib)
                      if f.endswith(".png") and f[:-4].isdigit())
        imgs = imgs[::max(1, len(imgs) // 48)]
        # quantise from a plain float32 graph (BN folded, no Cast nodes)
        import onnxruntime as ort
        with tempfile.TemporaryDirectory() as tmp:
            f32 = os.path.join(tmp, "f32.onnx")
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            so.optimized_model_filepath = f32
            ort.InferenceSession(out, so, providers=["CPUExecutionProvider"])
            import onnx
            mo = onnx.load(f32)
            del mo.metadata_props[:]
            src_meta = onnx.load(out).metadata_props
            for q in src_meta:
                p = mo.metadata_props.add()
                p.key, p.value = q.key, q.value
            onnx.save(mo, f32)
            quantize_int8(f32, a.int8, imgs)


if __name__ == "__main__":
    main()
