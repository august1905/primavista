"""MuseScore-engraved training lines from born-digital PDFs, labelled from the
PDF's own vectors.

PDMX ships, for part of its scores, the PDF MuseScore exported. The vector
reader (primavista/vector_pdf.py) takes such a page apart: every music-font
character names its glyph (class and exact box), the paths are the staff
lines, stems, beams, barlines, ledgers, slurs and ties at their exact place.
That is the detector's whole target (boxes in the 89 classes of
train/taxonomy.py, the 16 masks) in a second engraving style beside
Verovio's: MuseScore's spacing, beams, slurs and its Leland / Emmentaler /
Bravura-like glyphs (OLiMPiC's scans are MuseScore engraving too).

What is kept:
  * scores of train_v3/pdmx_pool.jsonl only (no licence conflict, public
    domain or CC0, deduplicated, no OpenScore Lieder / OLiMPiC score, no
    GrandStaff composer: the same rules as the rest of train_v3);
  * pages the vector reader takes whole ("vector": >= 98 % of the music
    font's characters named; "hybrid" pages would leave glyphs unlabelled);
  * system crops (the reader's own crop boxes, 20 px per staff space) whose
    ink the labels explain: ink pixels outside every mask and every box stay
    under UNEXPLAINED_MAX of the ink, and no unexplained blob is larger than
    BLOB_MAX staff spaces squared (checks.unexplained records both).

The lines are clean renders: the trainer's own video / scan / clean mix
applies to them as to train/. Notes carry no attributes (the vector path
gives glyphs, not pitches), so those heads get boxes and masks only.

    python train/mscore.py build --split train --minutes 28 --workers 1
    python train/mscore.py look --split train --n 6 --out DIR

Output: train_v3/mscore (train) and train_v3/val/mscore (5 % of the scores,
by a hash of their id), NNNNNN.png / .mask.png / .json, manifest.jsonl,
jobs_done.txt (one job = one PDF; a resume skips jobs done).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import taxonomy as T  # noqa: E402

DATA = Path(os.environ.get("PRIMAVISTA_DATA") or Path(__file__).resolve().parent.parent / "data")
ROOT = Path(os.environ.get("V3_ROOT") or (DATA / "train_v3"))
PDF_DIR = DATA / "vecpdf" / "data" / "pdmx_pdf"
POOL = DATA / "train_v3" / "pdmx_pool.jsonl"
STRATUM = "mscore"
UNEXPLAINED_MAX = 0.012
BLOB_MAX = 0.35
VAL_MOD = 20                # 1 score in 20 is held out for val


# ---------------------------------------------------------------- the scores
def pdf_list(split):
    """PDFs of the split, in a fixed shuffled order: [(pdf path, pool record)]."""
    import contam
    excl = contam.excluded_ids()            # scores that share music with a real benchmark piece
    pool = {}
    with open(POOL, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] not in excl:
                pool[os.path.basename(r["mxl"]).split(".")[0]] = r
    out = []
    with open(PDF_DIR / "index.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            h = os.path.basename(r["mxl"]).split(".")[0]
            if h not in pool or not (PDF_DIR / r["file"]).exists():
                continue
            val = int(hashlib.sha1(h.encode()).hexdigest(), 16) % VAL_MOD == 0
            if val == (split == "val"):
                out.append((str(PDF_DIR / r["file"]), pool[h]))
    out.sort()
    random.Random(20261229).shuffle(out)
    return out


# ---------------------------------------------------------------- one crop
def _staff_index(c, sid):
    try:
        return c.staff_ids.index(sid)
    except ValueError:
        return None


DYN_RANGE = (0xE520, 0xE54F)          # SMuFL dynamics
TEXTUAL = {"measure_number", "fingering", "chord_symbol", "lyric", "tempo_text", "text_other", "ending_number"}


class _Box:
    __slots__ = ("cls", "x0", "y0", "x1", "y1", "staff", "text", "added")

    def __init__(self, cls, x0, y0, x1, y1, staff=None, text=None, added=False):
        self.cls, self.x0, self.y0, self.x1, self.y1 = cls, x0, y0, x1, y1
        self.staff, self.text, self.added = staff, text, added


def join_barlines(lay):
    """MuseScore draws a barline that spans staves in pieces, from one staff's
    top to the next staff's top; the vector reader keeps the last piece (it
    ends on a staff's bottom) and files the others under "other". Pieces
    that start on a staff's top and continue a barline piece at the same x
    become barline pieces too (Verovio's lines label the whole drawn barline,
    the part between the staves included). Returns how many moved."""
    lines = getattr(lay, "lines", None)
    if not lines or not lay.staves:
        return 0
    S = lay.S
    tops = [st.top for st in lay.staves]
    moved, changed = 0, True
    while changed:
        changed = False
        bars = lines.get("barline_thin", []) + lines.get("barline_thick", [])
        keep = []
        for it in lines.get("other", []):
            ok = None
            if isinstance(it, vector_pdf().Seg) and it.vertical and it.length >= 0.6 * S \
                    and any(abs(it.y0 - t) <= 0.3 * S for t in tops):
                for b in bars:
                    if abs(b.xa - it.xa) <= 0.15 * S and abs(b.y0 - it.y1) <= 0.3 * S:
                        ok = b
                        break
            if ok is None:
                keep.append(it)
                continue
            it.kind = ok.kind
            lines.setdefault(ok.kind, []).append(it)
            moved += 1
            changed = True
        lines["other"] = keep
    return moved


def vector_pdf():
    from primavista import vector_pdf as V
    return V


def page_objects(lay):
    """The page's labelled objects (pt), with what the vector reader leaves
    out of them: SMuFL dynamics drawn in a text font (MuseScore 3's
    MScoreText) become "dynamic" objects; a character next to a text object
    on its line (a tempo mark's note, a chord symbol's flat or extension in
    MuseJazzText) widens that object's box. Cached on lay."""
    got = getattr(lay, "_ms_objects", None)
    if got is not None:
        return got
    S = lay.S
    out = [_Box(o.cls, o.x0, o.y0, o.x1, o.y1, o.staff, o.text) for o in lay.objects
           if o.cls and o.cls in T.CLASSES]

    def covered(ch):
        cx, cy = (ch.x0 + ch.x1) / 2, (ch.y0 + ch.y1) / 2
        g = 0.1 * S
        return any(b.x0 - g <= cx <= b.x1 + g and b.y0 - g <= cy <= b.y1 + g for b in out)
    orphans = [ch for ch in lay.vp.chars if (ch.x1 - ch.x0) > 0.05 * S and not covered(ch)]
    dyn = [ch for ch in orphans if DYN_RANGE[0] <= int(ch.code or 0) <= DYN_RANGE[1]]
    dyn.sort(key=lambda ch: (round(ch.y1 / (0.5 * S)), ch.x0))
    for ch in dyn:                       # adjacent dynamics letters: one object
        last = out[-1] if out and out[-1].added and out[-1].cls == "dynamic" else None
        if last is not None and abs(ch.y1 - last.y1) < 0.4 * S and 0 <= ch.x0 - last.x1 < 0.4 * S:
            last.x1, last.y0, last.y1 = max(last.x1, ch.x1), min(last.y0, ch.y0), max(last.y1, ch.y1)
        else:
            out.append(_Box("dynamic", ch.x0, ch.y0, ch.x1, ch.y1, added=True))
    texts = [b for b in out if b.cls in TEXTUAL]
    left = [ch for ch in orphans if not DYN_RANGE[0] <= int(ch.code or 0) <= DYN_RANGE[1]]
    for _ in range(4):                   # a widened box may reach the next character
        rest = []
        for ch in left:
            best, gap = None, 0.9 * S
            for b in texts:
                ov = min(b.y1, ch.y1) - max(b.y0, ch.y0)
                if ov < 0.4 * min(b.y1 - b.y0, ch.y1 - ch.y0) and not (b.y0 <= (ch.y0 + ch.y1) / 2 <= b.y1):
                    continue
                d = max(b.x0 - ch.x1, ch.x0 - b.x1, 0.0)
                if d < gap:
                    best, gap = b, d
            if best is None:
                rest.append(ch)
                continue
            best.x0, best.y0 = min(best.x0, ch.x0), min(best.y0, ch.y0)
            best.x1, best.y1 = max(best.x1, ch.x1), max(best.y1, ch.y1)
            best.added = True
        if len(rest) == len(left):
            break
        left = rest
    lay._ms_objects = out
    return out


def crop_sample(c, lay):
    """(img uint8, mask uint16, gt dict, stats) of a SystemCrop."""
    img = np.ascontiguousarray(c.image)
    H, W = img.shape[:2]
    k = c.page.k
    il = float(k * lay.S)
    objs, added = [], []
    for o in page_objects(lay):
        x0, y0 = c.to_px(o.x0, o.y0)
        x1, y1 = c.to_px(o.x1, o.y1)
        if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
            continue
        a0, b0, a1, b1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
        full = max(1e-6, (x1 - x0)) * max(1e-6, (y1 - y0))
        vis = max(0.0, a1 - a0) * max(0.0, b1 - b0)
        rec = {"cls": T.CLASSES[o.cls], "name": o.cls, "bbox": [round(v, 2) for v in (a0, b0, a1, b1)],
               "c": [round((x0 + x1) / 2, 2), round((y0 + y1) / 2, 2)]}
        f = vis / full
        if f < 0.999:
            rec["clipped"] = round(f, 3)
        st = _staff_index(c, o.staff) if o.staff is not None else None
        if st is not None:
            rec["staff"] = st
        if o.text:
            rec["text"] = str(o.text)[:40]
        objs.append(rec)
        if o.added:
            added.append(rec)
    masks = c.masks()
    m16 = np.zeros((H, W), np.uint16)
    for name, m in masks.items():
        if name in T.MASK_BITS:
            m16[m > 0.5] |= np.uint16(1 << T.MASK_BITS[name])
    ink160 = img < 160
    for r in added:                      # their ink in the glyph masks, as c.masks() does for the rest
        a0, b0, a1, b1 = r["bbox"]
        ys, xs = slice(max(0, int(b0) - 1), min(H, int(np.ceil(b1)) + 1)), slice(max(0, int(a0) - 1), min(W, int(np.ceil(a1)) + 1))
        bit = T.MASK_BITS["text" if r["name"] in TEXTUAL else "other_symbol"]
        m16[ys, xs][ink160[ys, xs]] |= np.uint16(1 << bit)
    staves = []
    for i, sid in enumerate(c.staff_ids):
        st = lay.staves[sid]
        lines = [round(c.to_px(0, y)[1], 2) for y in st.ys]
        sx0 = max(0.0, c.to_px(st.x0, 0)[0])
        sx1 = min(float(W), c.to_px(st.x1, 0)[0])
        staves.append({"index": i, "n": i + 1, "lines": lines, "x0": round(sx0, 2), "x1": round(sx1, 2),
                       "line_width": round(float(st.lw * k), 2)})
    # how much ink the labels leave unexplained
    ink = img < 128
    cov = m16 > 0
    for r in objs:
        a0, b0, a1, b1 = r["bbox"]
        cov[max(0, int(b0) - 1):min(H, int(np.ceil(b1)) + 1), max(0, int(a0) - 1):min(W, int(np.ceil(a1)) + 1)] = True
    cov = cv2.dilate(cov.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    un = ink & ~cov
    n_ink = int(ink.sum())
    frac = float(un.sum()) / max(1, n_ink)
    blob = 0.0
    if un.any():
        n, _, st_, _ = cv2.connectedComponentsWithStats(un.astype(np.uint8), connectivity=8)
        if n > 1:
            blob = float(st_[1:, cv2.CC_STAT_AREA].max()) / (il * il)
    stats = {"unexplained": round(frac, 5), "blob": round(blob, 3), "ink": n_ink}
    gt = {"version": 2, "size": [H, W],
          "render": {"font": "MuseScore", "engraver": "MuseScore", "from": "pdf_vectors"},
          "layout": {"n_staves": len(staves), "S": round(il, 3)},
          "staves": staves, "objects": objs, "stems": [], "beams": [], "barlines": [], "ledgers": [],
          "ties": [], "slurs": [], "notes": [], "interline": round(il, 3),
          "checks": {"unexplained": stats}}
    return img, m16, gt, stats


# ---------------------------------------------------------------- one PDF
def work(spec):
    """One PDF -> its kept crops written to out/_tmp; records + fail counts."""
    from primavista import pages, vector_pdf
    t0 = time.time()
    res = {"spec": spec, "samples": [], "fails": {}, "error": None}
    fails = res["fails"]

    def fail(k, n=1):
        fails[k] = fails.get(k, 0) + n
    tmp = Path(spec["out"]) / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        for pi, src in enumerate(pages.iter_pages([spec["pdf"]])):
            if pi >= 12:
                break
            pv = vector_pdf.read_page(src, mode="auto")
            if pv is None:
                fail("page_raster")
                continue
            if pv.mode != "vector":
                fail("page_hybrid")
                continue
            join_barlines(pv.lay)
            for ci, c in enumerate(pv.systems):
                img, m16, gt, stats = crop_sample(c, pv.lay)
                if not gt["staves"] or min(img.shape) < 40:
                    fail("crop_empty")
                    continue
                if stats["unexplained"] > UNEXPLAINED_MAX or stats["blob"] > BLOB_MAX:
                    fail("crop_unexplained_ink")
                    continue
                if not any(o["name"].startswith("notehead_") for o in gt["objects"]):
                    fail("crop_no_heads")
                    continue
                pool = spec["pool"]
                gt["source"] = {"kind": "pdmx_pdf", "id": pool.get("id"), "licence": pool.get("licence"),
                                "licence_url": pool.get("licence_url"), "page": pi, "system": ci,
                                "pdf": os.path.basename(spec["pdf"])}
                gt["degraded"] = {"kind": "clean", "stratum": STRATUM}
                stem = tmp / f"{spec['i']}_{pi}_{ci}"
                cv2.imwrite(str(stem) + ".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                cv2.imwrite(str(stem) + ".mask.png", m16, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                with open(str(stem) + ".json", "w", encoding="utf-8") as f:
                    json.dump(gt, f, separators=(",", ":"), ensure_ascii=False)
                res["samples"].append({"stem": str(stem), "stratum": STRATUM, "job": spec["i"],
                                       "font": "MuseScore", "source": "pdmx_pdf",
                                       "licence": pool.get("licence"), "pdmx_id": pool.get("id"),
                                       "n_staves": gt["layout"]["n_staves"], "size": gt["size"],
                                       "objects": len(gt["objects"]), "page": pi, "system": ci,
                                       "unexplained": stats["unexplained"], "blob": stats["blob"],
                                       "S": gt["interline"]})
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["tb"] = traceback.format_exc()[-1500:]
    res["dt"] = time.time() - t0
    return res


# ---------------------------------------------------------------- the build
def out_dir(split):
    return ROOT / ("val" if split == "val" else "") / STRATUM


def build(split, minutes, workers, log=print, max_jobs=None):
    import multiprocessing as mp
    out = out_dir(split)
    out.mkdir(parents=True, exist_ok=True)
    man_path, tried_path = out / "manifest.jsonl", out / "jobs_done.txt"
    done, nid = set(), 0
    if man_path.exists():
        with open(man_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done.add(r["job"])
                nid = max(nid, int(r["id"]) + 1)
    if tried_path.exists():
        done |= {int(x) for x in tried_path.read_text().split()}
    pdfs = pdf_list(split)
    specs = [{"i": i, "pdf": p, "pool": rec, "out": str(out)} for i, (p, rec) in enumerate(pdfs) if i not in done]
    if max_jobs:
        specs = specs[:max_jobs]
    log(f"{STRATUM} ({split}): {len(pdfs)} PDFs, {len(specs)} to do, next id {nid}")
    deadline = time.time() + minutes * 60
    t0, lines, n_err, fails = time.time(), 0, 0, {}
    man, tried = open(man_path, "a", encoding="utf-8"), open(tried_path, "a")
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=40) as pool:
        for k, res in enumerate(pool.imap_unordered(work, specs, chunksize=1)):
            if res.get("error"):
                n_err += 1
                if n_err <= 10:
                    log(f"error job {res['spec']['i']}: {res['error']}\n{res.get('tb', '')}")
            for kk, v in res["fails"].items():
                fails[kk] = fails.get(kk, 0) + v
            for rec in res["samples"]:
                name = f"{nid:06d}"
                for ext in (".png", ".mask.png", ".json"):
                    os.replace(rec["stem"] + ext, out / (name + ext))
                rec = dict(rec, id=name)
                rec.pop("stem")
                man.write(json.dumps(rec, ensure_ascii=False) + "\n")
                nid += 1
                lines += 1
            tried.write(f"{res['spec']['i']}\n")
            man.flush()
            tried.flush()
            if (k + 1) % 50 == 0:
                el = time.time() - t0
                log(f"{STRATUM}: {k + 1}/{len(specs)} PDFs, {lines} lines, {n_err} errors, "
                    f"{lines / max(1e-6, el):.2f} lines/s, fails {fails}")
            if time.time() > deadline:
                break
    man.close()
    tried.close()
    shutil.rmtree(out / "_tmp", ignore_errors=True)
    info = {"stratum": STRATUM, "split": split, "jobs": len(specs), "lines": lines, "errors": n_err,
            "fails": fails, "seconds": round(time.time() - t0, 1), "workers": workers,
            "end": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(out / "chunks.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(info) + "\n")
    log(json.dumps(info))
    return info


def look(split, n, out_path, seed=0):
    """Overlays of n random samples: boxes by class, mask colours (staff cyan,
    stems orange, beams green, ledgers blue, barlines magenta, slurs/ties
    yellow, other red), unexplained ink in bright red."""
    d = out_dir(split)
    ids = sorted(p.name[:-5] for p in d.glob("*.json"))
    random.Random(seed).shuffle(ids)
    os.makedirs(out_path, exist_ok=True)
    col = {"staff_line": (255, 255, 0), "stem": (0, 160, 255), "beam": (0, 200, 0), "ledger_line": (255, 0, 0),
           "barline_thin": (255, 0, 255), "barline_thick": (255, 0, 255), "tie": (0, 220, 220),
           "slur": (0, 220, 220), "other_symbol": (60, 60, 200), "text": (150, 100, 0),
           "notehead_any": (0, 0, 160)}
    for name in ids[:n]:
        img = cv2.imread(str(d / (name + ".png")), cv2.IMREAD_GRAYSCALE)
        m16 = cv2.imread(str(d / (name + ".mask.png")), cv2.IMREAD_UNCHANGED)
        gt = json.load(open(d / (name + ".json"), encoding="utf-8"))
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.55 + 110
        for mn, c in col.items():
            sel = (m16 & np.uint16(1 << T.MASK_BITS[mn])) > 0
            vis[sel] = vis[sel] * 0.5 + np.array(c, np.float32) * 0.5
        vis = vis.astype(np.uint8)
        for o in gt["objects"]:
            a0, b0, a1, b1 = (int(round(v)) for v in o["bbox"])
            c = (0, 0, 255) if o["name"].startswith("notehead_") else (200, 0, 120)
            cv2.rectangle(vis, (a0, b0), (a1, b1), c, 1)
        cv2.imwrite(os.path.join(out_path, f"{split}_{name}.png"), vis)
        print(name, gt["size"], len(gt["objects"]), gt["checks"]["unexplained"], gt["source"].get("pdf"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--split", choices=("train", "val"), default="train")
    b.add_argument("--minutes", type=float, default=28)
    b.add_argument("--workers", type=int, default=1)
    b.add_argument("--max-jobs", type=int, default=None)
    lk = sub.add_parser("look")
    lk.add_argument("--split", choices=("train", "val"), default="train")
    lk.add_argument("--n", type=int, default=6)
    lk.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.split, a.minutes, a.workers, max_jobs=a.max_jobs)
    else:
        look(a.split, a.n, a.out)


if __name__ == "__main__":
    main()
