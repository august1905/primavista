"""Labelled crops for the text reader (primavista/text.py).

    python train/text_data.py dets [--split bench]        # cache the network's text boxes of a split
    python train/text_data.py regen [--limit N]           # re-render the bench: dynamics' text, lyrics' wordpos
    python train/text_data.py crops --split train_v3/train_clean --out NAME [--max-systems N]
                                                          # clean crops of every text object

Everything is written under DATA/text/ (DATA = $PRIMAVISTA_DATA). The source
splits are only read. Training crops come only from train_v3/train_clean (the
old train/ folder holds lines of benchmark works, train/contam.py).
"""
import argparse
import json
import math
import os
import pickle
import random
import re
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data")
TEXT = os.path.join(DATA, "text")

# object classes whose content the text reader reads -> its kind
KIND_OF = {"dynamic": "dynamic", "fingering": "fingering", "chord_symbol": "chord_symbol", "lyric": "lyric",
           "tempo_text": "tempo_text", "text_other": "text_other", "measure_number": "measure_number",
           "ending_number": "ending_number", "rest_multi": "multirest", "tuplet_other": "tuplet"}


# --------------------------------------------------------------------------- labels
def label(text):
    """The truth json's text as the reader writes it (primavista.text.truth_text)."""
    from primavista import text as T
    return T.truth_text(text)


# --------------------------------------------------------------------------- detections
def cmd_dets(a):
    """The network's boxes of every text class on a split (bench: its own
    degraded images), with the staff interline: DATA/text/dets_<split>.json."""
    import torch
    from primavista import net, reader, staff
    torch.set_num_threads(a.threads)
    src = os.path.join(DATA, a.split)
    stems = sorted(f[:-5] for f in os.listdir(src) if f.endswith(".json") and f[:-5].isdigit())
    if a.limit:
        stems = stems[:a.limit]
    out_path = os.path.join(TEXT, f"dets_{a.split}.json")
    got = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            got = json.load(f)
    model = reader.load_model(log=lambda *_: None)
    t0 = time.time()
    keep = set(KIND_OF) | {n for n in net_names(model) if n.startswith("tuplet_")}
    for k, s in enumerate(stems):
        if s in got:
            continue
        gray = cv2.imread(os.path.join(src, s + ".png"), cv2.IMREAD_GRAYSCALE)
        system = staff.find_staves(gray)
        il = system.interline if system.staves else staff.CANON_S
        out = net.infer(model, gray, interline=il, want_masks=False)
        got[s] = {"il": il, "objects": [o[1:] for o in out["objects"] if o[1] in keep]}
        if k % 25 == 0:
            print(f"{k}/{len(stems)} {time.time() - t0:.0f}s", flush=True)
            _dump(got, out_path)
    _dump(got, out_path)
    print(f"done: {len(got)} lines in {time.time() - t0:.0f}s")


def net_names(model):
    return model.meta["class_names"]


def _dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(path + ".part", path)


# --------------------------------------------------------------------------- crops of a split
def region_of(box, il, H, W):
    """Integer region around a text box with room for box jitter."""
    x0, y0, x1, y1 = box
    bh = y1 - y0
    half = max(0.8 * bh, 1.6 * il) + 0.5 * il
    cy = (y0 + y1) / 2
    r0, r1 = int(max(0, math.floor(cy - half))), int(min(H, math.ceil(cy + half)))
    c0, c1 = int(max(0, math.floor(x0 - 1.5 * il))), int(min(W, math.ceil(x1 + 1.5 * il)))
    return r0, r1, c0, c1


def objects_of(gt):
    """(kind, box, label) of every readable object of a truth json."""
    rests = {r["id"]: r for r in gt.get("rests", [])}
    out = []
    for o in gt["objects"]:
        nm = o["name"]
        if o.get("clipped", 1.0) < 0.9 or o.get("split"):
            continue
        if nm in KIND_OF and nm not in ("rest_multi", "tuplet_other"):
            t = label(o.get("text") or "")
            if t:
                out.append((KIND_OF[nm], o["bbox"], t))
        elif nm == "rest_multi":
            r = rests.get(o.get("owner"))
            if r and r.get("bars"):
                out.append(("multirest", o["bbox"], str(r["bars"])))
        elif nm.startswith("tuplet_") and o.get("num"):
            out.append(("tuplet", o["bbox"], str(o["num"])))
    return out


def cmd_crops(a):
    """Clean regions around every readable object of a split, with their
    truth: DATA/text/crops_<out>.pkl ([{png, box (in the region), label,
    kind, il, font, text_font, stem}])."""
    import text_synth
    src = os.path.join(DATA, text_synth.check_clean(a.split))
    stems = sorted(f[:-5] for f in os.listdir(src) if f.endswith(".json") and f[:-5].isdigit())
    rnd = random.Random(a.seed)
    if a.max_systems and len(stems) > a.max_systems:
        stems = sorted(rnd.sample(stems, a.max_systems))
    recs = []
    t0 = time.time()
    for k, s in enumerate(stems):
        with open(os.path.join(src, s + ".json"), encoding="utf-8") as f:
            gt = json.load(f)
        objs = objects_of(gt)
        if not objs:
            continue
        name = s + (".clean.png" if a.split == "bench" else ".png")
        img = cv2.imread(os.path.join(src, name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        H, W = img.shape
        il = float(gt["layout"].get("S", 20))
        for kind, box, lab in objs:
            if kind == "tuplet" and rnd.random() > a.p_tuplet:
                continue
            r0, r1, c0, c1 = region_of(box, il, H, W)
            ok, buf = cv2.imencode(".png", img[r0:r1, c0:c1])
            recs.append({"png": buf.tobytes(), "box": [box[0] - c0, box[1] - r0, box[2] - c0, box[3] - r0],
                         "label": lab, "kind": kind, "il": il, "font": gt["render"]["font"],
                         "text_font": gt["render"].get("text_font"), "stem": s, "split": a.split})
        if k % 1000 == 0:
            print(f"{k}/{len(stems)} systems, {len(recs)} crops, {time.time() - t0:.0f}s", flush=True)
    out = os.path.join(TEXT, f"crops_{a.out}.pkl")
    os.makedirs(TEXT, exist_ok=True)
    with open(out + ".part", "wb") as f:
        pickle.dump(recs, f, protocol=4)
    os.replace(out + ".part", out)
    from collections import Counter
    print(f"{len(recs)} crops -> {out}: {dict(Counter(r['kind'] for r in recs))}")


def cmd_regen(a):
    """Render the bench's scores again with this render.py (CUDA venv: it
    needs Verovio) into DATA/text/regen, check that the images and objects
    are the bench's own (the truth only gains text), and keep what the
    bench's truth lacked: the text of every dynamic and the place of each
    lyric syllable in its word, in DATA/text/bench_texts.json. Lines with
    neither are not rendered."""
    import make_data
    src = os.path.join(DATA, "bench")
    stems = sorted(f[:-5] for f in os.listdir(src) if f.endswith(".json") and f[:-5].isdigit())
    if a.limit:
        stems = stems[:a.limit]
    out_path = os.path.join(TEXT, "bench_texts.json")
    got = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            got = json.load(f)
    make_data.DATA = os.path.join(TEXT, "regen")
    t0, same, differ = time.time(), 0, []
    for n, stem in enumerate(stems):
        if stem in got and "lyrics" in got[stem]:
            continue
        with open(os.path.join(src, stem + ".json"), encoding="utf-8") as f:
            gt = json.load(f)
        if not any(o.get("name") in ("dynamic", "lyric") for o in gt["objects"]):
            got[stem] = {"dynamics": [], "lyrics": []}      # nothing to add: not rendered
            continue
        seed = gt["source"]["seed"]
        i = seed - make_data.SEED_BASE["bench"]
        spec = dict(make_data.job_spec("bench", i), degrade=gt["degradation"]["kind"], one_per_score=True)
        r = make_data.work(spec)
        if not r["samples"]:
            got[stem] = {"error": r.get("error", "no sample")}
            continue
        new_stem = r["samples"][0]["stem"]
        with open(new_stem + ".json", encoding="utf-8") as f:
            ng = json.load(f)
        a_img = cv2.imread(os.path.join(src, stem + ".clean.png"), cv2.IMREAD_GRAYSCALE)
        b_img = cv2.imread(new_stem + ".clean.png", cv2.IMREAD_GRAYSCALE)
        img_same = a_img is not None and b_img is not None and a_img.shape == b_img.shape and \
            bool((a_img == b_img).all())
        strip = lambda objs: [{k: v for k, v in o.items() if k not in ("text", "glyphs", "owner", "wordpos")}  # noqa: E731
                              for o in objs]
        obj_same = strip(gt["objects"]) == strip(ng["objects"])
        got[stem] = {"same_image": img_same, "same_objects": obj_same,
                     "dynamics": [[o["bbox"], o.get("text")] for o in ng["objects"] if o.get("name") == "dynamic"],
                     "lyrics": [[o["bbox"], o.get("text"), o.get("wordpos")] for o in ng["objects"]
                                if o.get("name") == "lyric"]}
        same += int(img_same and obj_same)
        if not (img_same and obj_same):
            differ.append(stem)
        for f in os.listdir(os.path.dirname(new_stem)):
            if f.startswith(os.path.basename(new_stem) + "."):
                os.remove(os.path.join(os.path.dirname(new_stem), f))
        if (n + 1) % 10 == 0:
            print(f"{n + 1}/{len(stems)} {time.time() - t0:.0f}s same {same} differ {differ[-5:]}", flush=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(got, f, ensure_ascii=False)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(got, f, ensure_ascii=False)
    print(f"done: {same} identical, differ: {differ}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dets")
    p.add_argument("--split", default="bench")
    p.add_argument("--limit", type=int)
    p.add_argument("--threads", type=int, default=2)
    p = sub.add_parser("crops")
    p.add_argument("--split", default="train_v3/train_clean")
    p.add_argument("--out", required=True)
    p.add_argument("--max-systems", type=int)
    p.add_argument("--p-tuplet", type=float, default=0.3, help="keep this share of the tuplet numbers")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("regen")
    p.add_argument("--limit", type=int)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"dets": cmd_dets, "crops": cmd_crops, "regen": cmd_regen}[a.cmd](a)


if __name__ == "__main__":
    main()
