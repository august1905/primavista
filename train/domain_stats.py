"""Image statistics of what the network sees, on real benchmark images and on
training lines, to find which properties of real images the training data
never covers (staff spacing before rescaling, line thickness, blur, contrast,
noise, binarization, JPEG blocks, and the geometry left after the page
pipeline straightened the page).

    python domain_stats.py real --sets olimpic_dev,camera_grandstaff,polish --n 120
    python domain_stats.py train --kinds clean,video,scan --n 150 [--root DIR]
    python domain_stats.py report            # percentile table of every run

Statistics only: no pixel of a benchmark image is written anywhere. Results
go to <data>/train_v3/stats/<name>.jsonl (one record per system crop).

Per crop (the ~20 px/space system image the reader hands to the network):
  S_native   staff spacing of the input before rescaling (real: the page
             step's measurement; training: the degradation's draw)
  S_found    spacing geometry.find_staves measures on the crop (20 = exact)
  bow        peak-to-peak bend of the staff lines left after straightening (spaces)
  tilt       height difference of a staff line across the staff (spaces)
  persp      spacing at the right end / at the left end - 1 (perspective left over)
  line_depth darkness of staff lines: (paper - line) / (paper - ink), median
  line_ew    equivalent width of a staff line (px at 20 px/space): its ink
             mass / its depth; grows with blur and thickness
  line_mass  ink mass of a staff line across its width (px, 1 = one black px)
  paper, ink grey levels (90th / 1st percentile)
  noise      robust sd of (crop - its 5x5 median) on paper pixels
  uneven     sd of the paper background (heavy blur) / paper level
  sharp      99th percentile gradient magnitude / (paper - ink)
  midtone    share of mid-grey pixels among non-paper ones at native resolution
             (0 for a bilevel scan)
  blocky     JPEG 8x8 grid strength at native resolution (1 = none)
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
DATA = Path(os.environ.get("PRIMAVISTA_DATA") or HERE.parent / "data")
OUT = DATA / "train_v3" / "stats"

REAL_SETS = {   # name: (index folder, split, kind)
    "olimpic_dev": ("olimpic_scanned", "dev", "system"),
    "camera_grandstaff": ("camera_grandstaff", "test", "system"),
    "polish": ("polish", "test", "page"),
    "lieder_camera": ("lieder", "test", "page"),
}


# ---------------------------------------------------------------- native-resolution stats
def native_stats(gray):
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g[::2, ::2], (1, 90))
    rng = max(1.0, hi - lo)
    non_paper = g < hi - 0.15 * rng
    mid = (g > lo + 0.25 * rng) & (g < hi - 0.25 * rng)
    midtone = float(mid.sum() / max(1, non_paper.sum()))
    # noise on paper pixels (before any whitening)
    u8 = np.clip(g, 0, 255).astype(np.uint8)
    med = cv2.medianBlur(u8, 5).astype(np.float32)
    pp = cv2.erode(u8, np.ones((5, 5), np.uint8)).astype(np.float32) > hi - 0.3 * rng
    noise = None
    if pp.sum() > 300:
        r = (g - med)[pp]
        noise = round(float(1.4826 * np.median(np.abs(r - np.median(r)))), 3)
    # JPEG grid: mean |horizontal + vertical difference| across 8 px block
    # boundaries over the mean elsewhere (only where the image is not flat)
    dx = np.abs(np.diff(g, axis=1))
    dy = np.abs(np.diff(g, axis=0))
    bx = dx[:, 7::8].mean() / max(1e-6, np.delete(dx, np.s_[7::8], axis=1).mean())
    by = dy[7::8, :].mean() / max(1e-6, np.delete(dy, np.s_[7::8], axis=0).mean())
    return {"midtone": round(midtone, 4), "blocky": round(float((bx + by) / 2), 4), "noise_nat": noise,
            "paper_nat": round(float(hi), 1), "ink_nat": round(float(lo), 1)}


# ---------------------------------------------------------------- crop stats
def _line_profiles(crop, st, paper, ink):
    """Vertical profiles across each staff line at clean columns."""
    S = st["S"]
    lo, hi = st["span"]
    h, w = crop.shape
    R = int(round(0.5 * S))
    depths, ews, masses = [], [], []
    g = crop.astype(np.float32)
    for p in st["polys"]:
        for x in range(int(st["x0"]) + 2, int(st["x1"]) - 2, 3):
            y = float(np.polyval(p, np.clip(x, lo, hi)))
            yc = int(round(y))
            if yc - R < 0 or yc + R >= h:
                continue
            prof = g[yc - R:yc + R + 1, x]
            # clean column: paper on both sides of the line (no notehead, stem, beam)
            edge = np.concatenate([prof[:max(1, R // 3)], prof[-max(1, R // 3):]])
            if edge.min() < paper - 0.25 * (paper - ink):
                continue
            core = prof[R - max(2, R // 3):R + max(2, R // 3) + 1]
            d = paper - core.min()
            if d <= 0:
                continue
            m = float(np.clip(paper - prof, 0, None).sum() / max(1.0, paper - ink))
            depths.append(d / max(1.0, paper - ink))
            masses.append(m)
            ews.append(m / max(1e-3, d / max(1.0, paper - ink)))
    return depths, ews, masses


def crop_stats(crop):
    from primavista import geometry
    g = crop.astype(np.float32)
    paper = float(np.percentile(g[::2, ::2], 90))
    ink = float(np.percentile(g[::2, ::2], 1))
    rngp = max(1.0, paper - ink)
    rec = {"h": crop.shape[0], "w": crop.shape[1], "paper": round(paper, 1), "ink": round(ink, 1)}
    # noise on paper pixels
    med = cv2.medianBlur(crop, 5).astype(np.float32)
    nbr_min = cv2.erode(crop, np.ones((7, 7), np.uint8)).astype(np.float32)
    pp = nbr_min > paper - 0.3 * rngp
    if pp.sum() > 500:
        r = (g - med)[pp]
        rec["noise"] = round(float(1.4826 * np.median(np.abs(r - np.median(r)))), 3)
        bgf = np.where(pp, g, paper)
        bg = cv2.GaussianBlur(bgf, (0, 0), 25)
        rec["uneven"] = round(float(bg[pp].std() / max(1.0, paper)), 4)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
    mag = np.sqrt(gx * gx + gy * gy)
    rec["sharp"] = round(float(np.percentile(mag, 99) / rngp), 4)
    try:
        staves = geometry.find_staves(crop)
    except Exception as e:  # noqa: BLE001
        staves = []
        rec["staff_error"] = type(e).__name__
    rec["n_staves"] = len(staves)
    bows, tilts, persps, Ss, dep, ew, mass = [], [], [], [], [], [], []
    for st in staves:
        S = st["S"]
        Ss.append(S)
        bows.append(geometry.bow(st))
        lo, hi = st["span"]
        mid = st["polys"][2]
        tilts.append(abs(float(np.polyval(mid, hi) - np.polyval(mid, lo))) / S)
        xs, _ = st["lines"][0]
        if len(xs) >= 4:
            sp = [(st["lines"][4][1][i] - st["lines"][0][1][i]) / 4.0 for i in range(len(xs))]
            k = max(1, len(sp) // 5)
            a, b = float(np.median(sp[:k])), float(np.median(sp[-k:]))
            if a > 0:
                persps.append(abs(b / a - 1))
        d, e, m = _line_profiles(crop, st, paper, ink)
        dep += d
        ew += e
        mass += m
    if Ss:
        rec.update({"S_found": round(float(np.median(Ss)), 2), "bow": round(float(np.max(bows)), 3),
                    "tilt": round(float(np.max(tilts)), 3)})
        if persps:
            rec["persp"] = round(float(np.max(persps)), 4)
    if dep:
        rec.update({"line_depth": round(float(np.median(dep)), 3), "line_ew": round(float(np.median(ew)), 3),
                    "line_mass": round(float(np.median(mass)), 3), "line_cols": len(dep)})
    return rec


# ---------------------------------------------------------------- real images
def _real_job(job):
    from primavista import pages
    import real_bench as RB
    name, item, kind = job
    gray = cv2.imdecode(np.fromfile(item["image"], np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return []
    nat = native_stats(gray)
    try:
        if kind == "system":
            page = pages.prepare_page(pages.PageSource("x", RB.pad_white(gray)), 2)
            crops = page.crops()
            if not crops:
                return [{"set": name, "id": item["id"], "found": 0, **nat}]
            cy = page.img.shape[0] / 2
            ks = [min(range(len(crops)), key=lambda i: abs((page.boxes[i][0] + page.boxes[i][1]) / 2 - cy))]
        else:
            page = pages.prepare_page(pages.PageSource("x", gray), 2)
            crops = page.crops()
            ks = list(range(len(crops)))
    except Exception as e:  # noqa: BLE001
        return [{"set": name, "id": item["id"], "found": 0, "error": type(e).__name__, **nat}]
    out = []
    for k in ks:
        r = crop_stats(crops[k])
        r.update({"set": name, "id": f"{item['id']}#{k}", "found": len(crops), **nat,
                  "S_native": None if page.interline is None else round(page.interline, 2),
                  "angle": page.angle})
        out.append(r)
    return out


def run_real(sets, n, workers, seed=0):
    root = DATA / "real_bench" / "data"
    jobs = []
    for name in sets:
        folder, split, kind = REAL_SETS[name]
        with open(root / folder / "index.jsonl", encoding="utf-8") as f:
            items = [json.loads(x) for x in f if x.strip()]
        items = [x for x in items if x.get("split") == split]
        random.Random(seed).shuffle(items)
        jobs += [(name, x, kind) for x in items[:n]]
    return _pool(jobs, _real_job, workers)


# ---------------------------------------------------------------- training lines
def _train_job(job):
    if os.environ.get("DOMAIN_STATS_CODE"):
        sys.path.insert(0, os.environ["DOMAIN_STATS_CODE"])
    import degrade as D
    stem, kind, seed = job
    img = cv2.imdecode(np.fromfile(str(stem) + ".png", np.uint8), cv2.IMREAD_GRAYSCALE)
    m16 = cv2.imdecode(np.fromfile(str(stem) + ".mask.png", np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return []
    rng = np.random.default_rng(seed)
    S_nat = None
    lowres = 1.0 if kind == "scan_lowres" else 0.0
    if kind == "scan_lowres":
        kind = "scan"
    if kind in ("clean", "video", "scan"):
        orig = D.native_spacing
        drawn = []

        def spy(r, k):
            v = orig(r, k)
            drawn.append(v)
            return v
        D.native_spacing = spy
        try:
            out, _ = D.degrade(img, rng, kind, m16, lowres=lowres) if lowres else D.degrade(img, rng, kind, m16)
        finally:
            D.native_spacing = orig
        S_nat = drawn[0] if drawn else 20.0
    elif kind == "oldprint":                # train/oldprint.py (historical print look)
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        import oldprint
        out, info = oldprint.oldprint(img, rng, m16)
        S_nat = info.get("S_native", 20.0)
    elif kind == "as_is":                   # already degraded lines (train_v3 camera / oldprint)
        out = img
        js = json.load(open(str(stem) + ".json", encoding="utf-8"))
        deg = js.get("degraded") or {}
        S_nat = (deg.get("photo") or {}).get("S") or (deg.get("recipe") or {}).get("S_native") or 20.0
    else:
        raise ValueError(f"unknown kind {kind}")
    r = crop_stats(out)
    # native-resolution stats: the degraded line shrunk back to its native spacing
    f = (S_nat or 20.0) / 20.0
    small = cv2.resize(out, (max(8, int(out.shape[1] * f)), max(8, int(out.shape[0] * f))),
                       interpolation=cv2.INTER_AREA)
    r.update(native_stats(small))
    r.update({"set": f"train_{job[1]}", "id": Path(stem).name, "S_native": round(float(S_nat), 2)})
    return [r]


def run_train(kinds, n, workers, root=None, seed=0):
    root = Path(root) if root else DATA / "train"
    names = sorted(p.name[:-5] for p in root.glob("*.json") if not p.name.endswith(".mask.json"))
    random.Random(seed).shuffle(names)
    jobs = [(root / nm, kind, seed * 1000 + i) for kind in kinds for i, nm in enumerate(names[:n])]
    return _pool(jobs, _train_job, workers)


def _pool(jobs, fn, workers):
    out = []
    if workers <= 1:
        for j in jobs:
            out += fn(j)
        return out
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=40) as pool:
        for rs in pool.imap_unordered(fn, jobs, chunksize=2):
            out += rs
    return out


# ---------------------------------------------------------------- report
KEYS = ("S_native", "S_found", "bow", "tilt", "persp", "line_depth", "line_ew", "line_mass", "paper", "ink",
        "noise", "uneven", "sharp", "midtone", "blocky", "noise_nat", "paper_nat", "ink_nat")


def report(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(x) for x in f if x.strip()]
    sets = sorted({r["set"] for r in rows}, key=lambda s: (s.startswith("train"), s))
    lines = ["| stat | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    for k in KEYS:
        cells = []
        for s in sets:
            v = np.array([r[k] for r in rows if r["set"] == s and r.get(k) is not None], float)
            cells.append("—" if not len(v) else "{:.3g} / {:.3g} / {:.3g}".format(*np.percentile(v, (10, 50, 90))))
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    found = []
    for s in sets:
        rs = [r for r in rows if r["set"] == s]
        found.append(f"{sum(1 for r in rs if r.get('n_staves'))}/{len(rs)}")
    lines.append("| crops with staves found | " + " | ".join(found) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["real", "train", "report"])
    ap.add_argument("--sets", default="olimpic_dev,camera_grandstaff,polish")
    ap.add_argument("--kinds", default="clean,video,scan")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--root", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--code", default=None, help="train/ folder whose degrade.py the training lines use")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.code:
        os.environ["DOMAIN_STATS_CODE"] = a.code
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "report":
        print(report(sorted(OUT.glob("*.jsonl"))))
        return
    if a.what == "real":
        rows = run_real(a.sets.split(","), a.n, a.workers)
    else:
        rows = run_train(a.kinds.split(","), a.n, a.workers, a.root)
    name = a.name or f"{a.what}_{a.sets if a.what == 'real' else a.kinds}".replace(",", "+")
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(report([OUT / f"{name}.jsonl"]))


if __name__ == "__main__":
    main()
