"""The page bench: whole pages with exact musical truth, each degraded as a
flatbed scan, a phone photo, a photo of a curled page and a video frame.

    python train/pagebench.py --count 60 [--workers 2] [--start 0]
        -> $PRIMAVISTA_DATA/pagebench/NNNN.json, NNNN.page.png (the clean
           render), NNNN.<kind>.png|jpg for every kind in pagedegrade.KINDS

Each item is page 1 of a made-up piece (scoregen, licence-clean), engraved by
Verovio with randomized options and one of four engraving fonts, one to three
staves per system; a third of the pieces are short (one or two systems), the
rest fill the page. NNNN.json:
    systems  [{"n_staves", "rows": [top, bottom], "measures": [indices]}]
    truth    the page's notes, rests and bars in train/scoring.py's terms
             (all systems' ground truth merged, so ties across systems join)
    images   {kind: {"file", "info", "systems": how many systems it shows}}
Scored by train/eval_pages.py. Seeds 9_500_000 + i (the line bench uses
9_000_000 + i, training 0..)."""
import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data")
OUT = os.path.join(DATA, "pagebench")
SEED_BASE = 9_500_000
PAGE_FONTS = ["Leipzig", "Bravura", "Leland", "Gootville"]
NOTE_KEYS = ("id", "measure", "staff", "layer", "layer_staff", "onset", "dur", "grace", "midi",
             "tie_start", "tie_stop", "head")
MEASURE_KEYS = ("index", "len", "rep_start", "rep_end", "ending", "bars", "key", "meter")


def spec(i):
    seed = SEED_BASE + i
    short = i % 3 == 0
    return {"i": i, "seed": seed, "font": PAGE_FONTS[i % len(PAGE_FONTS)],
            "knobs": {"p_staves": {1: 0.3, 2: 0.6, 3: 0.1}, "measures": (4, 10) if short else (20, 44)}}


def render_page(sp):
    """Page 1 of the piece: (page raster, [system samples in order], page systems)."""
    import render
    import scoregen
    knobs = dict(scoregen.DEFAULT_KNOBS, **sp["knobs"])
    mei, meta = scoregen.generate(sp["seed"], knobs)
    rng = random.Random(sp["seed"])
    got = []
    orig = render.render_page_images

    def keep(page, svg, fonts, serif):
        out = orig(page, svg, fonts, serif)
        got.append((page, out[0]))
        return out
    render.render_page_images = keep
    try:
        samples = render.render_score(mei, rng, font=sp["font"], source={"kind": "gen", "seed": sp["seed"]},
                                      max_pages=1, check=False)
    finally:
        render.render_page_images = orig
    if not got:
        raise RuntimeError("no page rendered")
    page, gray = got[0]
    samples = sorted((s for s in samples if s.gt["source"]["page"] == 1), key=lambda s: s.gt["source"]["system"])
    if len(samples) != len(page.systems) or [s.gt["source"]["system"] for s in samples] != list(range(len(samples))):
        raise RuntimeError(f"{len(samples)} of {len(page.systems)} systems have ground truth")
    return gray, samples, [render._system_dicts(page, sy) for sy in page.systems], meta


def merge_truth(samples):
    """The systems' ground truth as one page (bars in order)."""
    n = samples[0].gt["layout"]["n_staves"]
    out = {"layout": {"n_staves": n}, "measures": [], "notes": [], "rests": []}
    for s in samples:
        g = s.gt
        out["measures"] += [{k: m.get(k) for k in MEASURE_KEYS} for m in g["measures"]]
        out["notes"] += [{k: x.get(k) for k in NOTE_KEYS} for x in g["notes"]]
        out["rests"] += [{"measure": r["measure"], "staff": r["staff"]} for r in g["rests"]]
    return out


def work(sp):
    import cv2
    import numpy as np
    import pagedegrade
    t0 = time.time()
    stem = os.path.join(OUT, f"{sp['i']:04d}")
    try:
        gray, samples, sysd, meta = render_page(sp)
        systems = []
        for s, sd in zip(samples, sysd):
            systems.append({"n_staves": len(sd), "rows": [round(sd[0]["top"], 1), round(sd[-1]["bot"], 1)],
                            "measures": [m["index"] for m in s.gt["measures"]]})
        rows = [(int(s["rows"][0]), int(s["rows"][1])) for s in systems]
        rec = {"id": f"{sp['i']:04d}", "seed": sp["seed"], "font": sp["font"],
               "n_staves": samples[0].gt["layout"]["n_staves"], "style": meta["style"],
               "page_size": list(gray.shape), "systems": systems, "truth": merge_truth(samples), "images": {}}
        cv2.imwrite(stem + ".page.png", gray, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        for k, kind in enumerate(pagedegrade.KINDS):
            drng = np.random.default_rng([sp["seed"], k])
            img, info = pagedegrade.degrade_page(gray, drng, kind, rows)
            ext = ".jpg" if kind in ("photo", "curl", "video") else ".png"
            path = f"{stem}.{kind}{ext}"
            if ext == ".jpg":   # already JPEG-compressed by the degradation: store losslessly enough
                cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 97])
            else:
                cv2.imwrite(path, img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            rec["images"][kind] = {"file": os.path.basename(path), "info": info,
                                   "systems": int(info.get("systems", len(systems)))}
        with open(stem + ".json", "w", encoding="utf-8") as f:
            json.dump(rec, f, separators=(",", ":"))
        return {"i": sp["i"], "systems": len(systems), "staves": rec["n_staves"], "dt": round(time.time() - t0, 1)}
    except Exception as e:  # noqa: BLE001
        return {"i": sp["i"], "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-600:]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    todo = [spec(i) for i in range(a.start, a.start + a.count)
            if not os.path.exists(os.path.join(OUT, f"{i:04d}.json"))]
    with mp.Pool(a.workers, maxtasksperchild=10) as pool:
        for r in pool.imap_unordered(work, todo):
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
