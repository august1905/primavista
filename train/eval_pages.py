"""Score whole pages: the page bench (train/pagebench.py) read through the
CLI path (pages -> systems -> reader -> join), per page and per kind of
image; and the page step alone on real pages.

    python train/eval_pages.py [--kinds clean,scan,photo,curl,video] [--workers 2]
                               [--geometry] [--out results.json] [--keep DIR]
    python train/eval_pages.py --real polish|camera_grandstaff|olimpic|lieder|
                               string_quartets|imslp_piano [--limit N] [--rendered]

Page bench, full read (default): each image goes through cli.read_files (no
--staves hint, as a user runs it); the joined MusicXML is scored against the
page's truth with train/scoring.py (note F1 = pitch + onset, as
train/eval_notes.py; bars aligned over the whole page). Also counted: systems
found, systems whose staff count is right, staves found.
--geometry: only the page step (pages.prepare_page): systems and staves
found against the truth, how straight the staff lines of each system crop
are (worst line's bow, in staff spaces), and systems cut short: narrower, in
staff spaces, than 0.9 of the same system on the clean image of the page
(its staves' ends misread, so the crop leaves out bars). Seconds per page,
not minutes.

--real: the page step on real images (evaluation only; never trained on):
  polish             112 piano pages: every system should have the score's
                     staff count (2, or 3 for voice and piano)
  camera_grandstaff  camera-distorted piano systems (train/real_bench.py's
                     seeded sample of the test set), white margins added as
                     for any system image: is one 2-staff system found
  olimpic            scanned piano systems (OLiMPiC test), the same check
  lieder             64 song pages scanned from IMSLP, 1024 px wide (about 8
                     px between staff lines), the voice staff masked: every
                     system should have the 2 piano staves
  string_quartets    252 quartet pages from IMSLP, as small: 4 staves each
  imslp_piano        32 piano pages from IMSLP, as small: 2 staves each
--rendered: lieder and string_quartets as MuseScore renders them instead.
--dev: items to develop rules on instead of the scored ones (camera: others
from the test split; OLiMPiC: its dev split).
Real data lives in $PRIMAVISTA_DATA/real_bench/data (see its MANIFEST.md)."""
import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from primavista.threads import cap_blas  # noqa: E402

cap_blas()                   # before NumPy loads: one BLAS thread, not a buffer per core

DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data")
BENCH = os.path.join(DATA, "pagebench")
REAL = os.path.join(DATA, "real_bench", "data")
KINDS = ("clean", "scan", "photo", "curl", "video")
LEGATO = {"lieder": 2, "string_quartets": 4, "imslp_piano": 2}     # staves per system
THREADS = 2


def page_truth(rec, kind):
    """The truth of what the image shows (a video frame: its first systems)."""
    import scoring
    n = rec["images"][kind]["systems"]
    shown = rec["systems"][:n]
    keep = {m for s in shown for m in s["measures"]}
    t = rec["truth"]
    sub = {"layout": t["layout"], "measures": [m for m in t["measures"] if m["index"] in keep],
           "notes": [x for x in t["notes"] if x["measure"] in keep],
           "rests": [r for r in t["rests"] if r["measure"] in keep]}
    return scoring.truth_measures(sub, include_hidden=True), [s["n_staves"] for s in shown]


def bow(crop):
    """How far the staff lines of a system crop are from straight and level,
    in staff spaces: the worst staff's peak-to-peak line height over its
    extent, from the smooth curves primavista.geometry fits to its lines
    (None: no staff). A deskewed, dewarped crop gives ~0. A track whose
    lines run past the crop's top or bottom (ledger lines and chords below
    the last staff taken for one) is no staff of the system."""
    from primavista import geometry
    h = crop.shape[0]
    tr = [t for t in geometry.find_staves(crop) if t["top"] >= 0 and t["bot"] <= h - 1]
    return max(geometry.bow(st) for st in tr) if tr else None


def geometry_job(job):
    stem, kind = job
    import numpy as np
    from primavista import pages
    with open(stem + ".json", encoding="utf-8") as f:
        rec = json.load(f)
    path = os.path.join(BENCH, rec["images"][kind]["file"])
    _, sizes_truth = page_truth(rec, kind)
    t0 = time.perf_counter()
    try:
        src = next(pages.iter_pages([path]))
        page = pages.prepare_page(src, None)
        sizes = [len(s) for s in page.systems]
        widths = [(max(s["x1"] for s in sy) - min(s["x0"] for s in sy)) / float(np.mean([s["S"] for s in sy]))
                  for sy in page.systems]
        crops = page.crops()
        bows = [bow(c) for c in crops]
        err = ""
    except Exception as e:  # noqa: BLE001
        sizes, widths, bows, err = [], [], [], f"{type(e).__name__}: {e}"
    return {"id": rec["id"], "kind": kind, "truth": sizes_truth, "found": sizes, "bows": bows,
            "widths": [round(x, 2) for x in widths],
            "seconds": round(time.perf_counter() - t0, 2), "error": err}


def read_job(job):
    stem, kind, keep = job
    import musicxml_events
    import scoring
    import torch
    from primavista import cli, reader
    with open(stem + ".json", encoding="utf-8") as f:
        rec = json.load(f)
    path = os.path.join(BENCH, rec["images"][kind]["file"])
    truth, sizes_truth = page_truth(rec, kind)
    reader.load_model(log=lambda *_: None)
    torch.set_num_threads(THREADS)
    t0 = time.perf_counter()
    pred, err, rep = None, "", {}
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "page.musicxml")
        try:
            cli.read_files([path], out, None, log=lambda *_: None, report=rep)
            pred = musicxml_events.read_chunk([out], rec["n_staves"])
            if keep:
                import shutil
                shutil.copyfile(out, os.path.join(keep, f"{rec['id']}.{kind}.musicxml"))
        except Exception as e:  # noqa: BLE001 - a failed page scores zero
            err = f"{type(e).__name__}: {e}"
    sizes = [s["staves"] for s in rep.get("systems", [])]
    return {"id": rec["id"], "kind": kind, "truth": sizes_truth, "found": sizes,
            "counts": scoring.compare(pred, truth), "failed_systems": len(rep.get("failures", [])),
            "seconds": round(time.perf_counter() - t0, 2), "error": err}


def system_counts(rows):
    """Systems found / with the right staff count / staves found, over pages."""
    c = Counter()
    for r in rows:
        t, f = r["truth"], r["found"]
        c["pages"] += 1
        c["systems_truth"] += len(t)
        c["systems_found"] += len(f)
        c["staves_truth"] += sum(t)
        c["staves_found"] += sum(f)
        c["pages_exact"] += int(t == f)
        n = t[0] if t else 0
        c["systems_wrong"] += sum(1 for s in f if s != n)
        c["lone"] += sum(1 for s in f if s == 1 and n > 1)
    return c


def bench_report(rows, full):
    import numpy as np
    import scoring
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    clean = {r["id"]: r.get("widths") for r in by.get("clean", [])}

    def cut(r):
        # systems narrower (in spaces) than 0.9 of the clean image's same system
        ref, got = clean.get(r["id"]), r.get("widths")
        if not ref or not got or len(ref) != len(got):
            return 0
        return sum(1 for a, b in zip(ref, got) if b < 0.9 * a)
    lines = []
    head = f"{'kind':6} {'pages':>5} {'systems ok':>11} {'staves':>11} {'pages exact':>11}"
    head += (f" {'note F1':>8} {'exact bars':>10} {'failed':>6}" if full
             else f" {'bow>0.3':>8} {'bow p90':>8} {'cut':>5}")
    head += f" {'s/page':>6}"
    lines.append(head)
    for kind in list(KINDS) + ["all"]:
        rs = rows if kind == "all" else by.get(kind, [])
        if not rs:
            continue
        c = system_counts(rs)
        ok = c["systems_found"] - c["systems_wrong"]
        line = (f"{kind:6} {c['pages']:5d} {ok:5d}/{c['systems_truth']:<5d} "
                f"{c['staves_found']:5d}/{c['staves_truth']:<5d} {c['pages_exact']:5d}/{c['pages']:<5d}")
        if full:
            s = scoring.summarize([r["counts"] for r in rs])
            line += (f" {s['pitch_onset']['F1']:8.4f} {s['exact_bar_rate']:10.4f} "
                     f"{sum(1 for r in rs if r['error'] or r['counts'].get('read_failed')):6d}")
        else:
            b = [x for r in rs for x in r["bows"] if x is not None]
            line += (f" {sum(1 for x in b if x > 0.3):8d} {float(np.percentile(b, 90)) if b else 0:8.3f}"
                     f" {sum(cut(r) for r in rs):5d}")
        line += f" {sum(r['seconds'] for r in rs) / len(rs):6.1f}"
        lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------- real sets
def real_items(name, limit, dev):
    """The real set's items, as train/real_bench.py samples them (camera:
    its seeded sample of `limit`, 300 by default; OLiMPiC: the test split).
    dev: items to develop on instead, never the scored ones (camera: a
    seeded sample of the rest of the test split; OLiMPiC: the dev split)."""
    import random
    import real_bench
    root = os.path.join(DATA, "real_bench")
    if name in LEGATO:
        with open(os.path.join(root, "data", name, "index.jsonl"), encoding="utf-8") as f:
            items = [json.loads(x) for x in f if x.strip()]
        return items[:limit] if limit else items
    if name == "polish":
        return real_bench.load_items(root, "polish", 0, 0)
    if name == "olimpic":
        return real_bench.load_items(root, "olimpic_dev" if dev else "olimpic_test", limit, 0)
    test = real_bench.load_items(root, "camera_grandstaff", limit or 300, 0)
    if not dev:
        return test
    ids = {x["id"] for x in test}
    rest = [x for x in real_bench.load_items(root, "camera_grandstaff", 0, 0) if x["id"] not in ids]
    random.Random(1).shuffle(rest)
    return rest[:limit or 300]


def pad_white(gray, fy=0.6, fx=0.05):
    """A system image with white margins (as train/real_bench.py reads one)."""
    import numpy as np
    H, W = gray.shape
    py, px = int(fy * H), int(fx * W)
    out = np.full((H + 2 * py, W + 2 * px), 255, np.uint8)
    out[py:py + H, px:px + W] = gray
    return out


def real_job(job):
    name, item, hint = job[:3]
    rendered = len(job) > 3 and job[3]
    from primavista import detections, pages
    t0 = time.perf_counter()
    try:
        if name in LEGATO:
            path = item["image_rendered"] if rendered else item["image"]
            page = pages.prepare_page(next(pages.iter_pages([path])), hint)
            truth = [LEGATO[name]]
        elif name == "polish":
            with open(item["kern"], encoding="utf-8") as f:
                n = f.readline().count("**kern")
            page = pages.prepare_page(next(pages.iter_pages([item["image"]])), hint)
            truth = [n]
        else:
            g = detections.read_gray(item["image"])
            page = pages.prepare_page(pages.PageSource("system", pad_white(g)), hint)
            truth = [2]
        found = [len(s) for s in page.systems]
        err = ""
    except Exception as e:  # noqa: BLE001
        found, truth, err = [], [2], f"{type(e).__name__}: {e}"
    return {"id": item["id"], "truth": truth, "found": found, "error": err,
            "seconds": round(time.perf_counter() - t0, 2)}


def real_report(name, rows):
    if name == "polish" or name in LEGATO:
        c = Counter()
        for r in rows:
            n = r["truth"][0]
            c["pages"] += 1
            c["systems"] += len(r["found"])
            c["wrong"] += sum(1 for s in r["found"] if s != n)
            c["lone"] += sum(1 for s in r["found"] if s == 1)
            c["pages_ok"] += int(bool(r["found"]) and all(s == n for s in r["found"]))
            c["no_system"] += int(not r["found"])
        return (f"{name}: {c['pages']} pages, {c['systems']} systems found, {c['wrong']} with the wrong staff "
                f"count ({c['lone']} lone staves), {c['pages_ok']} pages all right, {c['no_system']} with none")
    c = Counter()
    for r in rows:
        c["items"] += 1
        c["none"] += int(not r["found"])
        c["one_2"] += int(r["found"].count(2) >= 1)
        c["exact"] += int(r["found"] == [2])
    return (f"{name}: {c['items']} systems; a 2-staff system found in {c['one_2']}, exactly one in "
            f"{c['exact']}, nothing found in {c['none']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--geometry", action="store_true")
    ap.add_argument("--real", choices=["polish", "camera_grandstaff", "olimpic", *LEGATO])
    ap.add_argument("--rendered", action="store_true", help="--real lieder/string_quartets: the rendered images")
    ap.add_argument("--hint", type=int, default=None, help="--staves hint for --real (default: none)")
    ap.add_argument("--limit", type=int, default=None, help="--real: items (camera: 300, OLiMPiC: all)")
    ap.add_argument("--dev", action="store_true", help="--real: the development items, not the scored ones")
    ap.add_argument("--ids", help="only these page ids (comma separated)")
    ap.add_argument("--out")
    ap.add_argument("--keep", metavar="DIR", help="keep each page's MusicXML here")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
    if a.real:
        items = real_items(a.real, a.limit, a.dev)
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(real_job, [(a.real, x, a.hint, a.rendered) for x in items], chunksize=4))
        print(real_report(a.real, rows))
    else:
        stems = sorted(os.path.join(BENCH, f[:-5]) for f in os.listdir(BENCH)
                       if f.endswith(".json") and f[:-5].isdigit())
        if a.ids:
            want = set(a.ids.split(","))
            stems = [s for s in stems if os.path.basename(s) in want]
        kinds = [k for k in a.kinds.split(",") if k]
        if a.keep:
            os.makedirs(a.keep, exist_ok=True)
        jobs = [(s, k) for s in stems for k in kinds]
        with ProcessPoolExecutor(a.workers) as ex:
            if a.geometry:
                rows = list(ex.map(geometry_job, jobs))
            else:
                rows = list(ex.map(read_job, [(s, k, a.keep) for s, k in jobs]))
        for r in rows:
            if r["error"]:
                print(f"{r['id']} {r['kind']}: {r['error']}", file=sys.stderr)
        print(bench_report(rows, not a.geometry))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rows, f)


if __name__ == "__main__":
    main()
