"""Measure the text reader (primavista/text.py).

    python train/eval_text.py crops [--model PATH] [--n 300] [--ocr rapidocr]
        held-out crops: the val split's rendered texts (truth boxes moved like
        the network's) and synthetic texts in fonts the reader never saw,
        each under the bench's three degradations; exact-match accuracy and
        character error rate per kind, and the CPU time per crop
    python train/eval_text.py bench DIR
        the texts read on the bench (DIR from eval_notes.py --keep DIR), each
        matched to the truth object under its box: found (a box on it) and
        read right, per kind and degradation

--ocr rapidocr also runs RapidOCR's recogniser (PP-OCR, ONNX, Apache-2.0;
`pip install rapidocr_onnxruntime`) on the same open-vocabulary crops.
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data")
TEXT = os.path.join(DATA, "text")
DEGS = ("clean", "scan", "video")
OPEN = ("chord_symbol", "lyric", "tempo_text", "text_other")


def cer(a, b):
    """Character edit distance of a to b over len(b)."""
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
            prev, d[j] = d[j], cur
    return d[len(b)] / max(1, len(b))


def crop_sets(n, seed=11):
    """{set name: [(crop, label, kind, degradation)]}: val rendered, held-out synthetic."""
    import pickle
    import text_synth
    import train_text as TT
    out = {}
    with open(os.path.join(TEXT, "crops_val.pkl"), "rb") as f:
        recs = pickle.load(f)
    by = defaultdict(list)
    for r in recs:
        by[r["kind"]].append(r)
    src = TT.Source(seed, os.path.join(TEXT, "crops_val.pkl"), synth=False)
    rows = []
    rng = random.Random(seed)
    for kind, lst in sorted(by.items()):
        lst = list(lst)
        rng.shuffle(lst)
        for i, r in enumerate(lst[:n]):
            reg = cv2.imdecode(np.frombuffer(r["png"], np.uint8), cv2.IMREAD_GRAYSCALE)
            for dk in DEGS:
                s = seed * 100003 + i * 7 + DEGS.index(dk)
                c, lab, k = src.make(reg, r["box"], r["label"], kind, r["il"], dkind=dk,
                                     rng=random.Random(s), nrng=np.random.default_rng(s))
                rows.append((c, lab, k, dk))
    out["rendered (val)"] = rows
    syn = text_synth.Synth(random.Random(seed), n_backgrounds=300, held_out_fonts=True, split="val",
                           log=lambda *_: None)
    rows = []
    for kind in ("chord_symbol", "lyric", "tempo_text", "text_other", "dynamic", "fingering",
                 "measure_number", "ending_number", "multirest", "tuplet"):
        for i in range(n):
            got = syn.sample(kind)
            if got is None:
                continue
            reg, box, lab, _ = got
            for dk in DEGS:
                s = seed * 100003 + 50000 + i * 7 + DEGS.index(dk)
                c, lab2, k = src.make(reg, box, lab, kind, 20.0, dkind=dk, rng=random.Random(s),
                                      nrng=np.random.default_rng(s))
                rows.append((c, lab2, k, dk))
    out["synthetic, held-out fonts"] = rows
    return out


def same(kind, p, lab):
    """The reading means what the truth does: the same string, or for a
    chord symbol the same chord (C# = C♯), for a tempo mark the same words
    and metronome mark, for a number the same number(s) ("1., 2." = "1, 2")."""
    from primavista import text as T
    if p == lab:
        return True
    if kind in ("measure_number", "multirest", "tuplet", "ending_number"):
        a = T.parse(kind, p)
        return a is not None and a == T.parse(kind, lab)
    if kind == "chord_symbol":
        a, b = T.parse_chord(p), T.parse_chord(lab)
        return a is not None and b is not None and all(a.get(k) == b.get(k) for k in ("root", "kind", "bass", "degrees"))
    if kind == "tempo_text":
        a, b = T.parse_tempo(p) or {}, T.parse_tempo(lab) or {}
        return bool(a) and all(a.get(k) == b.get(k) for k in ("words", "beat_unit", "dots", "per_minute"))
    return False


def table(rows, preds, title):
    ok, n, ce = Counter(), Counter(), Counter()
    for (c, lab, k, dk), p in zip(rows, preds):
        for key in ((k, dk), (k, "all"), ("all", dk), ("all", "all")):
            n[key] += 1
            ok[key] += int(same(k, p, lab))
            ce[key] += cer(p, lab)
    print(f"\n{title}: read right (character error rate)")
    print(f"{'kind':16}" + "".join(f"{d:>16}" for d in DEGS + ("all",)) + f"{'n':>7}")
    for k in sorted({k for k, _ in n}, key=lambda k: (k == "all", k)):
        cells = []
        for d in DEGS + ("all",):
            if n[(k, d)]:
                cells.append(f"{ok[(k, d)] / n[(k, d)]:8.3f} ({ce[(k, d)] / n[(k, d)]:.3f})")
            else:
                cells.append(" " * 16)
        print(f"{k:16}" + "".join(f"{c:>16}" for c in cells) + f"{n[(k, 'all')]:7d}")
    return {f"{k}/{d}": ok[(k, d)] / n[(k, d)] for (k, d) in n}


def cmd_crops(a):
    import torch
    from primavista import text as T
    torch.set_num_threads(a.threads)
    model = T.load(a.model) if a.model else T.load()
    if model is None:
        sys.exit("no text model")
    sets = crop_sets(a.n)
    res = {}
    for name, rows in sets.items():
        t = time.perf_counter()
        lps = T.run(model, [r[0] for r in rows], [r[2] for r in rows])
        preds = [T.decode(k, lp)[0] for (c, lab, k, dk), lp in zip(rows, lps)]
        dt = (time.perf_counter() - t) / max(1, len(rows))
        res[name] = table(rows, preds, f"{name}, TextNet ({dt * 1000:.2f} ms per crop, {a.threads} threads)")
        if a.ocr:
            sel = [i for i, r in enumerate(rows) if r[2] in OPEN]
            sub = [rows[i] for i in sel]
            t = time.perf_counter()
            preds = ocr_rapid([r[0] for r in sub])
            dt = (time.perf_counter() - t) / max(1, len(sub))
            res[name + " rapidocr"] = table(sub, [(p or "").strip() for p in preds],
                                            f"{name}, RapidOCR rec ({dt * 1000:.2f} ms per crop)")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


_RAPID = None


def ocr_rapid(crops):
    global _RAPID
    if _RAPID is None:
        from rapidocr_onnxruntime import RapidOCR
        _RAPID = RapidOCR()
    out = []
    for c in crops:
        img = cv2.cvtColor(cv2.copyMakeBorder(c, 8, 8, 8, 8, cv2.BORDER_REPLICATE), cv2.COLOR_GRAY2BGR)
        r, _ = _RAPID(img, use_det=False, use_cls=False, use_rec=True)
        out.append(r[0][0] if r else "")
    return out


# --------------------------------------------------------------------------- bench
def cmd_bench(a):
    from primavista import text as T
    bench = os.path.join(DATA, "bench")
    extra = {}
    p = os.path.join(TEXT, "bench_texts.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            extra = json.load(f)
    n, found, right = Counter(), Counter(), Counter()
    wrong = defaultdict(list)
    for fn in sorted(os.listdir(a.dir)):
        if not fn.endswith(".texts.json"):
            continue
        stem = fn[:-len(".texts.json")]
        with open(os.path.join(a.dir, fn), encoding="utf-8") as f:
            items = json.load(f)
        with open(os.path.join(bench, stem + ".json"), encoding="utf-8") as f:
            gt = json.load(f)
        dk = (gt.get("degradation") or {}).get("kind", "clean")
        dyn = {tuple(round(v) for v in b): t for b, t in (extra.get(stem) or {}).get("dynamics", [])}
        rests = {r["id"]: r.get("bars") for r in gt.get("rests", [])}
        for o in gt["objects"]:
            nm = o["name"]
            kind = T.KIND_OF_CLASS.get(nm) or ("tuplet" if nm.startswith("tuplet_") else None)
            if kind is None or o.get("clipped", 1.0) < 0.9 or o.get("split"):
                continue
            if kind == "multirest":
                if o.get("staff", 0) != 0 or not rests.get(o.get("owner")):
                    continue
                lab = str(rests[o["owner"]])
            elif kind == "tuplet":
                lab = str(o.get("num") or "")
            elif kind == "dynamic":
                lab = T.truth_text(o.get("text") or dyn.get(tuple(round(v) for v in o["bbox"])) or "")
            else:
                lab = T.truth_text(o.get("text") or "")
            if not lab:
                continue
            best, bi = 0.0, None
            for it in items:
                if it["kind"] != kind:
                    continue
                iou = _iou(it["box"], o["bbox"])
                if iou > best:
                    best, bi = iou, it
            for key in ((kind, dk), (kind, "all"), ("all", dk), ("all", "all")):
                n[key] += 1
                if bi is not None and best >= 0.3:
                    found[key] += 1
                    right[key] += int(same(kind, bi["text"], lab))
            if bi is not None and best >= 0.3 and not same(kind, bi["text"], lab) and len(wrong[kind]) < 12:
                wrong[kind].append((stem, lab, bi["text"]))
    print(f"{'kind':16}" + "".join(f"{d:>22}" for d in DEGS + ("all",)) + "   (found / read right of found)")
    for k in sorted({k for k, _ in n}, key=lambda k: (k == "all", k)):
        cells = []
        for d in DEGS + ("all",):
            if n[(k, d)]:
                cells.append(f"{n[(k, d)]:4d} {found[(k, d)] / n[(k, d)]:6.3f} "
                             f"{right[(k, d)] / max(1, found[(k, d)]):6.3f}")
            else:
                cells.append("")
        print(f"{k:16}" + "".join(f"{c:>22}" for c in cells))
    if a.show:
        for k, lst in wrong.items():
            print(k, lst)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("crops")
    p.add_argument("--model")
    p.add_argument("--n", type=int, default=300, help="crops per kind and set")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--ocr", choices=["rapidocr"])
    p.add_argument("--out")
    p = sub.add_parser("bench")
    p.add_argument("dir")
    p.add_argument("--show", action="store_true", help="some misreadings per kind")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"crops": cmd_crops, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
