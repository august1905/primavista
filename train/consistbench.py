"""A dev bench of whole pages of real music for the consistency rules (meter,
clefs and keys kept across a page's systems): pages 2 and 3 of a piece start
mid-piece and show no time signature, as real pages do.

    python train/consistbench.py build [--lieder 30] [--quartets 20] [--out DIR]
        (run with the rendering venv: Verovio, resvg, music21)
    python train/consistbench.py read [--bench DIR] [--kinds clean,scan,small]
                                      [--workers 2] [--out rows.json] [--keep DIR]

Music (licence-clean, never the real benchmarks' pieces):
  * OpenScore Lieder (CC0), outside the evaluation pool (sources/openscore_lieder
    manifest, "eval": false), the piano's two staves, braced; works the Legato
    Lieder set draws from are left out.
  * String quartets from PDMX's no_license_conflict subset (tracks violin,
    violin, viola, cello), four one-staff parts; composers the Legato
    String Quartets set draws from are left out.
Each piece is rendered from its first bar (up to 3 pages, train/render.py,
random engraving options) and each page saved as NNNN_pK: the clean page
(.page.png, kind "clean"), a flatbed scan (.scan.png), a small scan about 8-10 px per staff
space, like the real page sets (.small.png), and a phone photo of it at 6-9 px per
staff space (.photo.png, like the camera page sets), with the truth of its systems
(train/pagebench.py's format) and "printed_time" (does the page show a time
signature at its start: page 1 only, unless the meter changes on the page).

read: each image through the CLI path with the staff-count hint (as the real
page benches read Legato's pages), one page at a time with a fresh state;
scored with train/scoring.py: note F1 (pitch + onset), bars whose length is
right (the meter), exact bars, and pitch-only F1 per staff (clefs)."""
import argparse
import csv
import json
import os
import random
import re
import sys
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data")
SRC = os.path.join(DATA, "sources")
OUT = os.path.join(DATA, "consist", "bench")
SEED_BASE = 9_700_000
KINDS = ("clean", "scan", "small", "photo")
MAX_BARS = 70
# works of the real page benchmarks (Legato's Lieder and String Quartets sets):
# never used to develop rules on
LIEDER_SKIP = (("Satie", ""), ("Webern", ""), ("Abbott", ""), ("Barnby", ""), ("Brahms", "Op.49"),
               ("Beach", "Op.44"), ("Schumann,_Robert", "Op.96"))
QUARTET_SKIP = re.compile(r"beethoven|dvo[rř][aá]k|elgar|haydn|strauss|schubert", re.I)


def lieder_pieces():
    out = []
    with open(os.path.join(SRC, "openscore_lieder", "manifest.jsonl"), encoding="utf-8") as f:
        for x in f:
            r = json.loads(x)
            if r.get("eval") or not r.get("mxl_present"):
                continue
            if any(c in r["mscx"] and o in r["mscx"] for c, o in LIEDER_SKIP):
                continue
            out.append({"kind": "lieder", "src": r["id"], "path": os.path.join(SRC, r["mxl"])})
    return sorted(out, key=lambda r: r["src"])


def quartet_pieces():
    csv.field_size_limit(1 << 30)
    out = []
    with open(os.path.join(SRC, "pdmx", "PDMX.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["subset:no_license_conflict"] != "True" or r["subset:deduplicated"] != "True":
                continue
            if r["tracks"] != "40-40-41-42":
                continue
            if QUARTET_SKIP.search(" ".join((r["composer_name"], r["artist_name"], r["title"], r["song_name"]))):
                continue
            mxl = r["mxl"].lstrip("./").replace("\\", "/")
            out.append({"kind": "quartet", "src": os.path.basename(mxl)[:-4],
                        "path": os.path.join(SRC, "pdmx", mxl)})
    return sorted(out, key=lambda r: r["src"])


def piece_score(piece):
    """The piece as a music21 score laid out as the real benches' pages are:
    a song's piano staves (braced), or a quartet's four parts (bracketed);
    its first MAX_BARS bars. The file is data: music21 parses it."""
    import copy
    from music21 import converter, layout as m21layout, metadata, stream
    import corpus
    sc = converter.parse(piece["path"])
    parts = list(sc.parts)
    if piece["kind"] == "lieder":
        keep = [p for p in parts[-2:] if isinstance(p, stream.PartStaff)]
        if len(keep) != 2:
            raise ValueError("no two-staff piano part")
        n_bars = len(keep[0].getElementsByClass("Measure"))
        if sum(len(p.recurse().notes) for p in keep) < 3 * n_bars:
            raise ValueError("the piano part is not filled in")
    else:
        keep = parts
        if len(keep) != 4:
            raise ValueError(f"{len(keep)} parts")
    nums = [m.number for m in keep[0].getElementsByClass("Measure")]
    if len(nums) < 16:
        raise ValueError("too short")
    ex = sc.measures(nums[0], nums[min(len(nums), MAX_BARS) - 1])
    eparts = list(ex.parts)
    eparts = eparts[-2:] if piece["kind"] == "lieder" else eparts
    for p in eparts:
        corpus.carry_part_attributes(p)
    new = stream.Score()
    new.metadata = metadata.Metadata()
    new.metadata.title = ""
    ps = [copy.deepcopy(p) for p in eparts]
    for p in ps:
        new.insert(0, p)
    new.insert(0, m21layout.StaffGroup(ps, symbol="brace" if piece["kind"] == "lieder" else "bracket",
                                       barTogether=True))
    return new


def render_pages(piece, seed):
    """[(page number, page raster, [system samples])] of the piece."""
    import corpus
    import render
    rng = random.Random(seed)
    sc = piece_score(piece)
    mei = corpus._to_mei(sc, random.Random(seed + 1))
    got = []
    orig = render.render_page_images

    def keep(page, svg, fonts, serif):
        out = orig(page, svg, fonts, serif)
        got.append(out[0])
        return out
    render.render_page_images = keep
    try:
        samples = render.render_score(mei, rng, font=rng.choice(["Leipzig", "Bravura", "Leland", "Gootville"]),
                                      source={"kind": piece["kind"], "src": piece["src"]}, max_pages=3,
                                      check=False)
    finally:
        render.render_page_images = orig
    pages = []
    for p, gray in enumerate(got, start=1):
        ss = sorted((s for s in samples if s.gt["source"]["page"] == p), key=lambda s: s.gt["source"]["system"])
        if ss and len(ss) == ss[0].gt["source"]["n_systems_page"]:
            pages.append((p, gray, ss))
    return pages


def small(img, rng, S, lo=7.5, hi=10.0):
    """A scan (staff space S px) reduced to about lo-hi px per staff space."""
    import cv2
    f = min(1.0, rng.uniform(lo, hi) / S)
    return cv2.resize(img, (int(img.shape[1] * f), int(img.shape[0] * f)), interpolation=cv2.INTER_AREA)


def build_piece(job):
    import cv2
    import numpy as np
    import pagebench
    import pagedegrade
    k, piece, out = job
    t0 = time.time()
    try:
        pages = render_pages(piece, SEED_BASE + k)
        done = []
        for p, gray, ss in pages:
            stem = os.path.join(out, f"{k:04d}_p{p}")
            meters = [m.get("meter") for s in ss for m in s.gt["measures"]]
            printed = p == 1 or any(a != b for a, b in zip(meters, meters[1:]))
            systems = [{"n_staves": s.gt["layout"]["n_staves"],
                        "measures": [m["index"] for m in s.gt["measures"]]} for s in ss]
            rec = {"id": f"{k:04d}_p{p}", "piece": piece["src"], "kind": piece["kind"], "page": p,
                   "n_staves": ss[0].gt["layout"]["n_staves"], "printed_time": printed,
                   "systems": systems, "truth": pagebench.merge_truth(ss),
                   "clefs": [[c["name"] for c in s.gt["clefs"] if not c["change"]] for s in ss], "images": {}}
            cv2.imwrite(stem + ".page.png", gray, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            rows = None
            drng = np.random.default_rng([SEED_BASE + k, p])
            scan, info = pagedegrade.degrade_page(gray, drng, "scan", rows)
            rec["images"]["clean"] = {"file": os.path.basename(stem) + ".page.png", "info": {}}
            ph, pinfo = pagedegrade.degrade_page(gray, drng, "photo", rows)
            for kind, img, inf in (("scan", scan, info), ("small", small(scan, drng, info.get("S", 20.0)), info),
                                   ("photo", small(ph, drng, pinfo.get("S", 14.0), 6.0, 9.0), pinfo)):
                path = f"{stem}.{kind}.png"
                cv2.imwrite(path, img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
                rec["images"][kind] = {"file": os.path.basename(path), "info": inf}
            with open(stem + ".json", "w", encoding="utf-8") as f:
                json.dump(rec, f, separators=(",", ":"))
            done.append(rec["id"])
        return {"k": k, "src": piece["src"], "pages": done, "dt": round(time.time() - t0, 1)}
    except Exception as e:  # noqa: BLE001
        return {"k": k, "src": piece["src"], "error": f"{type(e).__name__}: {e}",
                "tb": traceback.format_exc()[-400:]}


def build(a):
    import multiprocessing as mp
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(7)
    li, qu = lieder_pieces(), quartet_pieces()
    rng.shuffle(li)
    rng.shuffle(qu)
    jobs = [(k, p, a.out) for k, p in enumerate(li[:a.lieder])]       # (some pieces fail: an unfilled part)
    jobs += [(1000 + k, p, a.out) for k, p in enumerate(qu[:a.quartets])]
    jobs = [j for j in jobs if not any(f.startswith(f"{j[0]:04d}_p") for f in os.listdir(a.out))]
    with mp.Pool(a.workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(build_piece, jobs):
            print(json.dumps(r), flush=True)


# ---------------------------------------------------------------- reading
def _pitch_staff_f1(pred, truth, n_staves):
    """Pitch-only F1 per staff (onsets ignored): wrong clefs show here."""
    out = []
    for s in range(n_staves):
        a, b = Counter(), Counter()
        for m in truth["measures"]:
            for ev in m["staves"][s]["events"]:
                if not ev[3]:
                    a.update(ev[2])
        for m in (pred or {}).get("measures", []):
            row = m["staves"][s] if s < len(m["staves"]) else None
            for ev in (row or {}).get("events", []):
                if not ev[3]:
                    b.update(int(q) for q in ev[2])
        tp = sum((a & b).values())
        out.append([tp, sum(b.values()), sum(a.values())])
    return out


def read_job(job):
    stem, kind, keep, threads = job
    import musicxml_events
    import scoring
    from primavista import cli, reader
    with open(stem + ".json", encoding="utf-8") as f:
        rec = json.load(f)
    path = os.path.join(os.path.dirname(stem), rec["images"][kind]["file"])
    truth = scoring.truth_measures(rec["truth"], include_hidden=True)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    reader.load_model(log=lambda *_: None)
    t0 = time.perf_counter()
    pred, err, rep = None, "", {}
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "page.musicxml")
        try:
            cli.read_files([path], out, rec["n_staves"], log=lambda *_: None, report=rep, pdf_mode="raster")
            pred = musicxml_events.read_chunk([out], rec["n_staves"])
            if keep:
                import shutil
                shutil.copyfile(out, os.path.join(keep, f"{rec['id']}.{kind}.musicxml"))
        except Exception as e:  # noqa: BLE001 - a failed page scores zero
            err = f"{type(e).__name__}: {e}"
    return {"id": rec["id"], "kind": kind, "piece_kind": rec["kind"], "page": rec["page"],
            "printed_time": rec["printed_time"], "counts": scoring.compare(pred, truth),
            "staff_pitch": _pitch_staff_f1(pred, truth, rec["n_staves"]),
            "seconds": round(time.perf_counter() - t0, 2), "error": err}


def report(rows):
    import scoring
    lines = [f"{'group':28} {'pages':>5} {'note F1':>8} {'bar len ok':>10} {'exact bars':>10} {'staff pitch F1'}"]
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[f"{r['piece_kind']}"].append(r)
        groups[f"{r['piece_kind']} {'printed' if r['printed_time'] else 'no time sig'}"].append(r)
        groups[f"{r['piece_kind']} {r['kind']}"].append(r)
    for g in sorted(groups):
        rs = groups[g]
        s = scoring.summarize([r["counts"] for r in rs])
        n = max(len(r["staff_pitch"]) for r in rs)
        f1s = []
        for st in range(n):
            tp = sum(r["staff_pitch"][st][0] for r in rs if st < len(r["staff_pitch"]))
            npr = sum(r["staff_pitch"][st][1] for r in rs if st < len(r["staff_pitch"]))
            nt = sum(r["staff_pitch"][st][2] for r in rs if st < len(r["staff_pitch"]))
            f1s.append(2 * tp / max(1, npr + nt))
        lines.append(f"{g:28} {len(rs):5d} {s['pitch_onset']['F1']:8.4f} {s['bar_len_ok_rate']:10.4f} "
                     f"{s['exact_bar_rate']:10.4f} " + " ".join(f"{x:.3f}" for x in f1s))
    return "\n".join(lines)


def read(a):
    stems = sorted(os.path.join(a.bench, f[:-5]) for f in os.listdir(a.bench) if re.fullmatch(r"\d{4}_p\d+\.json", f))
    if a.ids:
        want = set(a.ids.split(","))
        stems = [s for s in stems if os.path.basename(s) in want]
    if a.keep:
        os.makedirs(a.keep, exist_ok=True)
    jobs = [(s, k, a.keep, a.threads) for s in stems for k in a.kinds.split(",")]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(read_job, jobs, chunksize=1))
    for r in rows:
        if r["error"]:
            print(f"{r['id']} {r['kind']}: {r['error']}", file=sys.stderr)
    print(report(rows))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rows, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--lieder", type=int, default=30)
    b.add_argument("--quartets", type=int, default=20)
    b.add_argument("--out", default=OUT)
    b.add_argument("--workers", type=int, default=2)
    r = sub.add_parser("read")
    r.add_argument("--bench", default=OUT)
    r.add_argument("--kinds", default=",".join(KINDS))
    r.add_argument("--ids")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--threads", type=int, default=2)
    r.add_argument("--out")
    r.add_argument("--keep")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else read(a)


if __name__ == "__main__":
    main()
