"""Benchmark hygiene for the sequence reader's training scores -> seq/exclude.jsonl.

The real benchmarks' pieces must never be trained on (OLiMPiC dev/test,
GrandStaff / Camera-GrandStaff test, Legato's Lieder and string-quartet
pages, the Polish pages). The data pipeline's check (train/contam.py,
train/make_v3.py) covers its de-duplicated PDMX pool; this applies the same
rules and the same content check to every score the sequence reader's
indexes hold:

  * PDMX scores in that pool: excluded when train_v3/pdmx_exclude.jsonl
    excludes them;
  * every other score (duplicate uploads, which the MuseScore index keeps for
    their engraving; OpenScore Lieder files): the pool's rules (OLiMPiC ids,
    GrandStaff composers by name, titles of OpenScore Lieder songs the
    benchmarks use, excluded genres), then the content check: melodic
    fingerprints shared with a benchmark unit, with contam.py's code,
    benchmark prints and thresholds.

    python train/seq_exclude.py [--workers 2]

contam.py comes from the data pipeline (train/contam.py, or the folder in
$CONTAM_DIR). seq_data.py skips excluded scores when it renders, and
seq_train.py skips their samples in older shards.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [p for p in (os.environ.get("CONTAM_DIR"), HERE) if p]

import contam as C  # noqa: E402
import seq_data as D  # noqa: E402

GENRES_OUT = re.compile(r"pop|rock|film|soundtrack|movie|anime|game|rap|hip|electronic|r&b|soul|disco|"
                        r"metal|k-pop|musical|tv", re.I)


def _norm(t):
    return re.sub(r"[^a-z0-9]+", "", (t or "").lower().replace("_", " "))[:40]


def _prints(rec):
    try:
        fp = C.prints_of(C.parse_xml(C.read_mxl(os.path.join(D.SOURCES, rec["path"]))))
        return rec["source"], rec["id"], sorted(x.hex() for x in fp), None
    except Exception as e:  # noqa: BLE001 - unreadable: reported and excluded
        return rec["source"], rec["id"], [], str(e)[:200]


def build(workers=2, log=print):
    data = str(C.DATA)
    pool = {json.loads(x)["id"] for x in open(os.path.join(data, "train_v3", "pdmx_pool.jsonl"), encoding="utf-8")}
    pexcl = {json.loads(x)["id"]: json.loads(x) for x in open(C.EXCLUDE, encoding="utf-8")}
    rows = []
    for name in ("index.jsonl", "index_mscore.jsonl"):
        p = os.path.join(D.SEQ, name)
        if os.path.exists(p):
            rows += [json.loads(x) for x in open(p, encoding="utf-8")]
    out = {}

    def drop(r, reason, **kw):
        out.setdefault((r["source"], r["id"]), {"source": r["source"], "id": r["id"], "reason": reason, **kw})

    # the pool's rules for everything it did not see
    lieder = [json.loads(x) for x in open(os.path.join(D.SOURCES, "openscore_lieder", "manifest.jsonl"),
                                          encoding="utf-8")]
    olimpic = set()
    od = os.path.join(data, "real_bench", "data", "olimpic_scanned", "olimpic-1.0-scanned")
    for split in ("dev", "test"):
        p = os.path.join(od, f"samples.{split}.txt")
        if os.path.exists(p):
            olimpic |= {x.split("/")[1] for x in open(p, encoding="utf-8").read().split()}
    eval_titles = {_norm(x["mscx"].split("/")[-2].split("_", 1)[-1]) for x in lieder
                   if x.get("eval") and len(x["mscx"].split("/")) >= 3}
    csv.field_size_limit(1 << 30)
    meta = {}
    with open(os.path.join(D.SOURCES, "pdmx", "PDMX.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            meta[os.path.basename(r["metadata"]).split(".")[0]] = r
    lieder_meta = {x["id"]: x for x in lieder}
    todo = []
    for r in rows:
        pdmx = r["source"] != "openscore_lieder"
        if pdmx and r["id"] in pexcl:
            drop(r, "pdmx_exclude", unit=pexcl[r["id"]].get("unit"))
            continue
        if pdmx and r["id"] in pool:
            continue                                  # scanned and cleared by the pool's check
        if r["id"] in olimpic:
            drop(r, "olimpic_id")
            continue
        if r["source"] == "openscore_lieder":
            lm = lieder_meta.get(r["id"], {})
            if lm.get("eval"):
                drop(r, "lieder_eval")
                continue
            if C.GS_COMPOSERS.search(lm.get("composer") or ""):
                drop(r, "grandstaff_composer_name")
                continue
        else:
            m = meta.get(r["id"], {})
            text = " ".join(m.get(k) or "" for k in ("title", "subtitle", "song_name", "artist_name",
                                                       "composer_name", "tags"))
            if C.GS_COMPOSERS.search(text):
                drop(r, "grandstaff_composer_name")
                continue
            if _norm(m.get("title")) in eval_titles or _norm(m.get("song_name")) in eval_titles:
                drop(r, "lieder_title")
                continue
            if GENRES_OUT.search(m.get("genres") or ""):
                drop(r, "genre")
                continue
        todo.append(r)
    seen, uniq = set(), []
    for r in todo:
        if (r["source"], r["id"]) not in seen:
            seen.add((r["source"], r["id"]))
            uniq.append(r)
    log(f"{len(rows)} index rows; {len(out)} excluded by id, name or the pool's check; "
        f"{len(uniq)} scores to fingerprint")

    # content: the same prints, generic-print filter and thresholds as contam.report
    bp = json.load(open(C.OUT / "bench_prints.json"))
    df = defaultdict(int)
    for line in open(C.OUT / "scan.jsonl", encoding="utf-8"):
        for h in json.loads(line).get("hits", ()):
            df[h] += 1
    owner = {h: us for h, us in bp["owner"].items() if df.get(h, 0) <= C.DF_MAX}
    size = defaultdict(int)
    for us in owner.values():
        for u in us:
            size[u] += 1
    t0 = time.time()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        for k, (src, i, hx, err) in enumerate(ex.map(_prints, uniq, chunksize=8)):
            r = {"source": src, "id": i}
            if err:
                drop(r, "unreadable", error=err)
                continue
            per = defaultdict(int)
            for h in hx:
                for u in owner.get(h, ()):
                    per[u] += 1
            for u, n in sorted(per.items(), key=lambda t: -t[1]):
                frac = n / max(1, size[u])
                if n >= C.MIN_SHARED and frac >= C.MIN_FRAC:
                    drop(r, "content", unit=u, shared=n, frac=round(frac, 3))
                    break
            if (k + 1) % 500 == 0:
                log(f"  {k + 1}/{len(uniq)} fingerprinted, {time.time() - t0:.0f} s")
    path = os.path.join(D.SEQ, "exclude.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for v in out.values():
            f.write(json.dumps(v) + "\n")
    by = defaultdict(int)
    for v in out.values():
        by[f"{v['source']}:{v['reason']}"] += 1
    log(json.dumps({"excluded": len(out), "by": dict(sorted(by.items()))}))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    build(a.workers, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
