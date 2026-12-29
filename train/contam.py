"""Benchmark contamination check for PDMX-derived training data.

The real benchmarks' pieces (OLiMPiC dev/test, GrandStaff / Camera-GrandStaff
test, Legato's Lieder and string-quartet pages, the Polish pages) may also be
in PDMX: OLiMPiC and the OpenScore sets come from MuseScore's community
scores, the pool PDMX scraped, and GrandStaff's classics are uploaded there
many times. Three checks, any one excludes a PDMX score:

  * id: the score's MuseScore id is an OLiMPiC dev/test score id (and the
    Lieder ids / files / titles build_pool already drops);
  * name: a GrandStaff composer in its title, subtitle, song name, artist or
    composer field (build_pool already checks the last two);
  * content: it shares melodic fingerprints with a benchmark piece. A
    fingerprint is 8 successive pitch intervals (9 notes) of the highest or
    lowest line of one staff, so it survives another engraving, layout,
    transposition and voice split. Fingerprints found in many pool scores
    (scales, repeated notes, Alberti basses) say nothing and are ignored.

    python train/contam.py scan [--workers 2]   # pool scores -> train_v3/contam/scan.jsonl
    python train/contam.py report               # -> train_v3/pdmx_exclude.jsonl + summary
    python train/contam.py quarantine [--dry]   # lines already made from them -> train_v3/_excluded/

make_v3.pick_music and mscore.pdf_list skip excluded scores; quarantine
moves lines already made from them out of the training folders.
"""
import argparse
import csv
import io
import json
import os
import re
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

DATA = Path(os.environ.get("PRIMAVISTA_DATA", "."))
RB = DATA / "real_bench" / "data"
SOURCES = DATA / "sources"
V3 = Path(os.environ.get("V3_ROOT") or (DATA / "train_v3"))
OUT = V3 / "contam"
POOL = DATA / "train_v3" / "pdmx_pool.jsonl"
EXCLUDE = DATA / "train_v3" / "pdmx_exclude.jsonl"
N = 8                      # intervals per fingerprint
DF_MAX = 25                # a fingerprint in more pool scores than this is generic
MIN_SHARED = 4             # distinct rare fingerprints a score must share with one benchmark unit ...
MIN_FRAC = 0.05            # ... and this fraction of that unit's rare fingerprints
GS_COMPOSERS = re.compile(r"beethoven|mozart|chopin|haydn|scarlatti|joplin|hummel", re.I)
STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


# ---------------------------------------------------------------- fingerprints
def _local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def lines_of(root):
    """Highest and lowest pitch line of every staff of every part:
    {(part, staff, 'hi'|'lo'): [midi, ...]} in time order."""
    out = {}
    for pi, part in enumerate(root.iter("part")):
        ev = defaultdict(dict)                         # staff -> time -> [min, max]
        t0 = 0
        for meas in part.iter("measure"):
            pos = mx = last = 0
            for el in meas:
                tag = _local(el.tag)
                if tag == "note":
                    if el.find("grace") is not None or el.find("cue") is not None:
                        continue
                    d = el.findtext("duration")
                    d = int(float(d)) if d and d.strip().replace(".", "", 1).isdigit() else 0
                    if el.find("chord") is not None:
                        start = last
                    else:
                        start, last = pos, pos
                        pos += d
                    mx = max(mx, pos)
                    p = el.find("pitch")
                    if p is None:
                        continue
                    try:
                        m = 12 * (int(p.findtext("octave")) + 1) + STEP[p.findtext("step").strip()] + \
                            int(round(float(p.findtext("alter") or 0)))
                    except (TypeError, ValueError, KeyError):
                        continue
                    st = (el.findtext("staff") or "1").strip()
                    k = t0 + start
                    cur = ev[st].get(k)
                    ev[st][k] = [m, m] if cur is None else [min(cur[0], m), max(cur[1], m)]
                elif tag == "backup":
                    pos -= int(float(el.findtext("duration") or 0))
                elif tag == "forward":
                    pos += int(float(el.findtext("duration") or 0))
                    mx = max(mx, pos)
            t0 += mx
        for st, d in ev.items():
            ts = sorted(d)
            out[(pi, st, "lo")] = [d[t][0] for t in ts]
            out[(pi, st, "hi")] = [d[t][1] for t in ts]
    return out


def prints_of(root):
    """The set of fingerprints (bytes of N clipped intervals) of a score."""
    fp = set()
    for seq in lines_of(root).values():
        if len(seq) <= N:
            continue
        iv = bytes(max(-60, min(60, b - a)) + 60 for a, b in zip(seq, seq[1:]))
        for i in range(len(iv) - N + 1):
            fp.add(iv[i:i + N])
    return fp


def parse_xml(data):
    from lxml import etree
    root = etree.fromstring(data, parser=etree.XMLParser(recover=True, huge_tree=True, resolve_entities=False,
                                                         no_network=True))
    for el in root.iter():                     # strip namespaces (rare in MusicXML)
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = _local(el.tag)
    return root


def read_mxl(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.startswith("META-INF") and n.lower().endswith((".xml", ".musicxml"))]
        try:
            c = z.read("META-INF/container.xml").decode("utf-8", "replace")
            m = re.search(r'full-path="([^"]+)"', c)
            if m and m.group(1) in z.namelist():
                names = [m.group(1)]
        except KeyError:
            pass
        return z.read(names[0])


# ---------------------------------------------------------------- benchmark units
def bench_units():
    """{unit: [musicxml paths]}: a unit is a piece where the set says which
    (OLiMPiC score id, GrandStaff piece), else a page."""
    units = defaultdict(list)
    od = RB / "olimpic_scanned" / "olimpic-1.0-scanned"
    for split in ("dev", "test"):
        p = od / f"samples.{split}.txt"
        if p.exists():
            for line in p.read_text(encoding="utf-8").split():
                f = od / (line + ".musicxml")
                if f.exists():
                    units[f"olimpic:{line.split('/')[1]}"].append(f)
    for name, key in (("grandstaff", "sample"), ("lieder", "id"), ("string_quartets", "id"), ("polish", "id")):
        idx = RB / name / "index.jsonl"
        if not idx.exists():
            continue
        for line in open(idx, encoding="utf-8"):
            r = json.loads(line)
            if not r.get("musicxml") or (name == "grandstaff" and r.get("split") != "test"):
                continue
            u = "/".join(r[key].split("/")[:3]) if name == "grandstaff" else r[key]
            units[f"{name}:{u}"].append(Path(r["musicxml"]))
    return units


def bench_prints(log=print):
    """({fingerprint: set(units)}, {unit: n fingerprints})"""
    owner, size = defaultdict(set), {}
    units = bench_units()
    for u, files in units.items():
        fp = set()
        for f in files:
            try:
                fp |= prints_of(parse_xml(Path(f).read_bytes()))
            except Exception as e:  # noqa: BLE001 - an unreadable truth file: report it, go on
                log(f"unreadable {f}: {e}")
        size[u] = len(fp)
        for x in fp:
            owner[x].add(u)
    sets = defaultdict(int)
    for u in units:
        sets[u.split(":")[0]] += 1
    log(f"benchmark units {dict(sets)}, fingerprints {len(owner)}")
    return owner, size


# ---------------------------------------------------------------- scan the pool
_OWNER = None


def _init():
    global _OWNER
    _OWNER = set(json.load(open(OUT / "bench_keys.json"))) if _OWNER is None else _OWNER


def _scan_one(rec):
    _init()
    try:
        fp = prints_of(parse_xml(read_mxl(SOURCES / rec["mxl"])))
    except Exception as e:  # noqa: BLE001 - an unreadable score is reported, not fatal
        return {"id": rec["id"], "error": str(e)[:200]}
    hit = sorted(x.hex() for x in fp if x.hex() in _OWNER)
    return {"id": rec["id"], "n": len(fp), "hits": hit}


def scan(workers=2, log=print):
    import multiprocessing as mp
    OUT.mkdir(parents=True, exist_ok=True)
    owner, size = bench_prints(log)
    with open(OUT / "bench_prints.json", "w") as f:
        json.dump({"size": size, "owner": {x.hex(): sorted(u) for x, u in owner.items()}}, f)
    with open(OUT / "bench_keys.json", "w") as f:
        json.dump(sorted(x.hex() for x in owner), f)
    pool = [json.loads(x) for x in open(POOL, encoding="utf-8")]
    done = set()
    sp = OUT / "scan.jsonl"
    if sp.exists():
        done = {json.loads(x)["id"] for x in open(sp, encoding="utf-8")}
    todo = [r for r in pool if r["id"] not in done]
    log(f"pool {len(pool)}, to scan {len(todo)}")
    t0 = time.time()
    with open(sp, "a", encoding="utf-8") as f, mp.get_context("spawn").Pool(workers, maxtasksperchild=500) as p:
        for k, res in enumerate(p.imap_unordered(_scan_one, todo, chunksize=20)):
            f.write(json.dumps(res) + "\n")
            if (k + 1) % 2000 == 0:
                f.flush()
                log(f"{k + 1}/{len(todo)} scores, {time.time() - t0:.0f} s")
    log(f"scan done, {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- decide
def report(log=print):
    bp = json.load(open(OUT / "bench_prints.json"))
    size, owner = bp["size"], bp["owner"]
    rows = [json.loads(x) for x in open(OUT / "scan.jsonl", encoding="utf-8")]
    df = defaultdict(int)
    for r in rows:
        for h in r.get("hits", ()):
            df[h] += 1
    rare_size = defaultdict(int)
    for h, us in owner.items():
        if df.get(h, 0) <= DF_MAX:
            for u in us:
                rare_size[u] += 1
    excl = {}

    def add(i, reason, **kw):
        if i not in excl:
            excl[i] = dict(id=i, reason=reason, **kw)
    # content
    best = []
    for r in rows:
        per = defaultdict(int)
        for h in r.get("hits", ()):
            if df[h] <= DF_MAX:
                for u in owner[h]:
                    per[u] += 1
        for u, n in per.items():
            frac = n / max(1, rare_size[u])
            best.append((n, frac, r["id"], u))
            if n >= MIN_SHARED and frac >= MIN_FRAC:
                add(r["id"], "content", unit=u, shared=n, frac=round(frac, 3))
    # ids and names
    od = RB / "olimpic_scanned" / "olimpic-1.0-scanned"
    olimpic = set()
    for split in ("dev", "test"):
        p = od / f"samples.{split}.txt"
        if p.exists():
            olimpic |= {x.split("/")[1] for x in p.read_text(encoding="utf-8").split()}
    pool_ids = {r["id"] for r in rows}
    csv.field_size_limit(1 << 30)
    with open(SOURCES / "pdmx" / "PDMX.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            mid = os.path.basename(r["metadata"]).split(".")[0]
            if mid not in pool_ids:
                continue
            if mid in olimpic:
                add(mid, "olimpic_id")
            text = " ".join(r.get(k) or "" for k in ("title", "subtitle", "song_name", "artist_name",
                                                     "composer_name", "tags"))
            if GS_COMPOSERS.search(text):
                add(mid, "grandstaff_composer_name")
    with open(EXCLUDE, "w", encoding="utf-8") as f:
        for v in excl.values():
            f.write(json.dumps(v) + "\n")
    best.sort(reverse=True)
    by = defaultdict(int)
    for v in excl.values():
        by[v["reason"]] += 1
    units_hit = defaultdict(set)
    for v in excl.values():
        if v["reason"] == "content":
            units_hit[v["unit"].split(":")[0]].add(v["unit"])
    summ = {"pool_scanned": len(rows), "errors": sum(1 for r in rows if r.get("error")),
            "excluded": len(excl), "by_reason": dict(by),
            "benchmark_units_matched": {k: len(v) for k, v in units_hit.items()},
            "thresholds": {"N": N, "DF_MAX": DF_MAX, "MIN_SHARED": MIN_SHARED, "MIN_FRAC": MIN_FRAC}}
    with open(OUT / "summary.json", "w") as f:
        json.dump(summ, f, indent=1)
    with open(OUT / "top_pairs.txt", "w") as f:
        for n, frac, i, u in best[:400]:
            f.write(f"{n:5d} {frac:.3f} {i} {u}\n")
    log(json.dumps(summ))
    return excl


def excluded_ids():
    """PDMX ids training must not use (empty set before the first report)."""
    if not EXCLUDE.exists():
        return set()
    return {json.loads(x)["id"] for x in open(EXCLUDE, encoding="utf-8")}


def _file_prints(path):
    path = Path(path)
    if path.suffix.lower() == ".mxl":
        return prints_of(parse_xml(read_mxl(path)))
    if path.suffix.lower() in (".xml", ".musicxml"):
        return prints_of(parse_xml(path.read_bytes()))
    import music21                                  # kern, abc ...: through music21's MusicXML writer
    from music21.musicxml.m21ToXml import GeneralObjectExporter
    return prints_of(parse_xml(GeneralObjectExporter(music21.converter.parse(str(path))).parse()))


def check_folder(folder, root, log=print, min_frac=MIN_FRAC):
    """Lines of an older training folder whose music (source.path, a file
    under `root`) shares fingerprints with a real benchmark piece ->
    <OUT>/<folder name>_bench_lines.txt; returns {path: unit}."""
    bp = json.load(open(OUT / "bench_prints.json"))
    owner, size = bp["owner"], bp["size"]
    df = defaultdict(int)                       # generic fingerprints (common in the pool) say nothing
    for line in open(OUT / "scan.jsonl", encoding="utf-8"):
        for h in json.loads(line).get("hits", ()):
            df[h] += 1
    owner = {h: us for h, us in owner.items() if df.get(h, 0) <= DF_MAX}
    size = defaultdict(int)
    for us in owner.values():
        for u in us:
            size[u] += 1
    folder = Path(folder)
    recs = [json.loads(x) for x in open(folder / "manifest.jsonl", encoding="utf-8")]
    paths = sorted({r["source"]["path"] for r in recs if isinstance(r.get("source"), dict) and r["source"].get("path")})
    log(f"{folder.name}: {len(recs)} lines, {len(paths)} source files")
    bad, cand = {}, []
    for p in paths:
        try:
            fp = _file_prints(Path(root) / p.replace("\\", "/").removeprefix("corpus/"))
        except Exception as e:  # noqa: BLE001
            log(f"unreadable {p}: {e}")
            continue
        per = defaultdict(int)
        for x in fp:
            for u in owner.get(x.hex(), ()):
                per[u] += 1
        for u, n in sorted(per.items(), key=lambda t: -t[1] / max(1, size[t[0]])):
            frac = n / max(1, size[u])
            cand.append((round(frac, 3), n, u, p))
            if n >= MIN_SHARED and frac >= min_frac:
                bad.setdefault(p, []).append({"unit": u, "shared": n, "frac": round(frac, 3)})
    ids = [r["id"] for r in recs if isinstance(r.get("source"), dict) and r["source"].get("path") in bad]
    with open(OUT / f"{folder.name}_bench_lines.txt", "w") as f:
        f.write("\n".join(ids) + "\n")
    with open(OUT / f"{folder.name}_bench_files.json", "w") as f:
        json.dump(bad, f, indent=1)
    with open(OUT / f"{folder.name}_top_pairs.txt", "w") as f:
        for c in sorted(cand, reverse=True)[:200]:
            f.write(" ".join(map(str, c)) + "\n")
    log(f"{folder.name}: {len(bad)} source files match a benchmark piece, {len(ids)} lines")
    return bad


def link_clean(folder, dest, log=print):
    """A copy of an older training folder without the lines check_folder
    listed, made of hard links (no extra disk, the originals untouched):
    <dest>/<name>.png|.mask.png|.json and a filtered manifest.jsonl."""
    folder, dest = Path(folder), Path(dest)
    bad = set((OUT / f"{folder.name}_bench_lines.txt").read_text().split())
    dest.mkdir(parents=True, exist_ok=True)
    gone = 0
    for i in bad:                                       # a later, longer list: drop those links again
        for ext in (".json", ".png", ".mask.png"):
            if (dest / (i + ext)).exists():
                os.remove(dest / (i + ext))             # only the link; the original stays
                gone += ext == ".json"
    n = 0
    with open(folder / "manifest.jsonl", encoding="utf-8") as f, \
            open(dest / "manifest.jsonl", "w", encoding="utf-8") as g:
        for line in f:
            r = json.loads(line)
            if r["id"] in bad:
                continue
            for ext in (".png", ".mask.png", ".json"):      # the json last: the loader lists complete triples
                src, dst = folder / (r["id"] + ext), dest / (r["id"] + ext)
                if src.exists() and not dst.exists():
                    os.link(src, dst)
            g.write(line)
            n += 1
    log(f"{dest}: {n} lines linked, {len(bad)} left out ({gone} removed again)")
    return n


def bench_items(folder, log=print, min_shared=MIN_SHARED):
    """The benchmark side of check_folder's matches: one line per benchmark
    item (set, item id as real_bench's index names it) whose piece or page
    shares music with lines of `folder` -> real_bench/data/contaminated_items.txt
    (tab-separated: set, item, work, fraction of the unit's rare fingerprints
    shared, shared count, n lines, line ids)."""
    folder = Path(folder)
    bad = json.load(open(OUT / f"{folder.name}_bench_files.json"))
    # small units (a short prelude) reach a fraction on a few chance fingerprints:
    # the benchmark side lists only matches with min_shared or more
    bad = {p: [m for m in ms if m["shared"] >= min_shared] for p, ms in bad.items()}
    bad = {p: ms for p, ms in bad.items() if ms}
    lines_of_work = defaultdict(list)
    for line in open(folder / "manifest.jsonl", encoding="utf-8"):
        r = json.loads(line)
        p = (r.get("source") or {}).get("path") if isinstance(r.get("source"), dict) else None
        if p in bad:
            lines_of_work[p].append(r["id"])
    idx = {}
    for name in ("olimpic_scanned", "grandstaff", "camera_grandstaff", "lieder", "string_quartets", "polish"):
        f = RB / name / "index.jsonl"
        idx[name] = [json.loads(x) for x in open(f, encoding="utf-8")] if f.exists() else []

    def items_of(unit):
        kind, key = unit.split(":", 1)
        if kind == "olimpic":
            return [("olimpic_scanned", r["id"]) for r in idx["olimpic_scanned"] if r["id"].split("_")[0] == key]
        if kind == "grandstaff":
            return [(s, r["id"]) for s in ("grandstaff", "camera_grandstaff") for r in idx[s]
                    if "/".join(r.get("sample", "").split("/")[:3]) == key]
        return [(kind, key)]
    rows = []
    for p, ms in sorted(bad.items()):
        work = p.replace("\\", "/")
        ids = lines_of_work.get(p, [])
        for m in ms:
            for s_, it in items_of(m["unit"]):
                rows.append((s_, it, work, m["frac"], m["shared"], len(ids), ",".join(ids)))
    rows.sort()
    out = RB / "contaminated_items.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write("# benchmark items whose music is in r1/r2 training lines (train/, music21 corpus); "
                "written by train/contam.py bench-items\n")
        f.write("# set\titem\twork\tfrac_of_unit_rare_prints\tshared_prints\tn_train_lines\ttrain_line_ids\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    per = defaultdict(set)
    for r in rows:
        per[r[0]].add(r[1])
    log(f"{out}: {len(rows)} rows; items per set {{{', '.join(f'{k}: {len(v)}' for k, v in sorted(per.items()))}}}")
    return rows


def quarantine(log=print, dry=False):
    """Move lines made from excluded PDMX scores out of train_v3's folders
    (to train_v3/_excluded/<folder>/; manifests stay as they are, the loader
    lists the image files). Lines re-degraded from such a line go too."""
    excl = excluded_ids()
    moved = defaultdict(int)
    folders = [p for p in V3.iterdir() if p.is_dir() and (p / "manifest.jsonl").exists()]
    if (V3 / "val").exists():
        folders += [p for p in (V3 / "val").iterdir() if p.is_dir() and (p / "manifest.jsonl").exists()]
    bad_src = set()
    for d in sorted(folders, key=lambda p: p.name != "mscore"):      # mscore first: its lines feed oldprint
        rel = d.relative_to(V3).as_posix()
        dest = V3 / "_excluded" / rel
        for line in open(d / "manifest.jsonl", encoding="utf-8"):
            r = json.loads(line)
            src = ((r.get("recipe") or {}).get("from") or "")
            if r.get("pdmx_id") not in excl and src not in bad_src:
                continue
            bad_src.add(f"train_v3/{rel}/{r['id']}")
            if not (d / (r["id"] + ".json")).exists():
                continue
            moved[rel] += 1
            if dry:
                continue
            dest.mkdir(parents=True, exist_ok=True)
            for ext in (".json", ".png", ".mask.png"):     # the json first: the loader needs all three
                if (d / (r["id"] + ext)).exists():
                    os.replace(d / (r["id"] + ext), dest / (r["id"] + ext))
    log(f"quarantine{' (dry run)' if dry else ''}: {dict(moved)} lines from {len(excl)} excluded scores")
    return dict(moved)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--workers", type=int, default=2)
    sub.add_parser("report")
    c = sub.add_parser("check-folder", help="an older training folder's corpus lines against the benchmarks")
    c.add_argument("folder")
    c.add_argument("--root", required=True, help="the folder its source paths are relative to")
    c.add_argument("--min-frac", type=float, default=MIN_FRAC)
    lc = sub.add_parser("link-clean", help="hard-linked copy of a folder without its benchmark lines")
    lc.add_argument("folder")
    lc.add_argument("dest")
    bi = sub.add_parser("bench-items", help="benchmark items check-folder matched -> contaminated_items.txt")
    bi.add_argument("folder")
    bi.add_argument("--min-shared", type=int, default=MIN_SHARED)
    q = sub.add_parser("quarantine")
    q.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    def log(m):
        print(time.strftime("%H:%M:%S"), m, flush=True)
    if a.cmd == "scan":
        scan(a.workers, log)
    elif a.cmd == "report":
        report(log)
    elif a.cmd == "check-folder":
        check_folder(a.folder, a.root, log, a.min_frac)
    elif a.cmd == "link-clean":
        link_clean(a.folder, a.dest, log)
    elif a.cmd == "bench-items":
        bench_items(a.folder, log, a.min_shared)
    else:
        quarantine(log, a.dry)


if __name__ == "__main__":
    sys.exit(main())
