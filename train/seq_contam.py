"""System-level contamination check: does any score the sequence reader trains on
contain the music of a benchmark system or page?

seq_exclude.py already dropped scores sharing >= 5 % of a benchmark *piece*'s rare
fingerprints. This asks the finer question per benchmark *system* (what the
benchmark scores): for each one, the training score that holds the largest share
of its rare melodic fingerprints (contam.py: 8 successive intervals of the highest
or lowest line of a staff; a fingerprint held by more than DF_MAX training scores is
generic and ignored). Whole source scores are compared, not only the systems
rendered from them, so the check errs on the side of flagging.

The benchmark units: OLiMPiC dev/test systems, GrandStaff test systems (the same
music as Camera-GrandStaff), and the Lieder, string-quartet and Polish pages. A
training score that holds >= EXCLUDE_FRAC of a unit's rare fingerprints (and at
least MIN_SHARED of them) is excluded from every run that starts after the list is
written (exclude_systems.jsonl, read by seq_data.excluded_all and seq_train.py
--exclude-extra); the list is also recorded next to the benchmark data.

    python train/seq_contam.py --out <seq>/contam [--workers 2]
      -> systems.jsonl (one line per OLiMPiC system), summary.json,
         clean_<split>_<pct>.txt (OLiMPiC systems below <pct> % shared),
         exclude_systems.jsonl (training scores to leave out, with their matches),
         real_bench/data/seq_training_excluded.txt
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [p for p in (os.environ.get("CONTAM_DIR"), HERE) if p]

import contam as C  # noqa: E402

SEQ = os.path.join(str(C.DATA), "seq")
SPLITS = ("dev", "test")
MIN_SHARED = C.MIN_SHARED       # a match needs at least this many shared rare fingerprints ...
FRACS = (0.25, 0.5)             # ... and this share of the system's rare fingerprints
EXCLUDE_FRAC = 0.25             # a training score holding this share of any unit's rare fingerprints is left out


def bench_systems():
    """{system id: fingerprints} and {system id: split} of OLiMPiC's scanned dev/test."""
    od = C.RB / "olimpic_scanned" / "olimpic-1.0-scanned"
    prints, split = {}, {}
    for s in SPLITS:
        for line in (od / f"samples.{s}.txt").read_text(encoding="utf-8").split():
            parts = line.split("/")
            sid = f"{parts[1]}_{parts[2]}"
            prints[sid] = C.prints_of(C.parse_xml((od / (line + ".musicxml")).read_bytes()))
            split[sid] = s
    return prints, split


def other_units():
    """{unit: fingerprints} of the other benchmarks: GrandStaff test systems (GrandStaff-LMX
    MusicXML; Camera-GrandStaff has the same rows), Lieder, string-quartet and Polish pages."""
    out = {}
    gl = C.RB / "grandstaff_lmx" / "grandstaff-lmx"
    p = gl / "samples.test.txt"
    if p.exists():
        for line in p.read_text(encoding="utf-8").split():
            f = gl / (line + ".musicxml")
            if f.exists():
                try:
                    out[f"grandstaff:{line}"] = C.prints_of(C.parse_xml(f.read_bytes()))
                except Exception as e:  # noqa: BLE001 - an unreadable truth file is reported
                    print(f"unreadable {f}: {e}", flush=True)
    for name in ("lieder", "string_quartets", "polish"):
        idx = C.RB / name / "index.jsonl"
        if not idx.exists():
            continue
        for x in open(idx, encoding="utf-8"):
            r = json.loads(x)
            if r.get("musicxml") and os.path.exists(r["musicxml"]):
                try:
                    out[f"{name}:{r['id']}"] = C.prints_of(C.parse_xml(open(r["musicxml"], "rb").read()))
                except Exception as e:  # noqa: BLE001
                    print(f"unreadable {r['musicxml']}: {e}", flush=True)
    return out


def training_scores():
    """(source, id, path) of every score with a sample in a training shard."""
    used = set()
    sh = os.path.join(SEQ, "shards")
    for d in sorted(os.listdir(sh)):
        p = os.path.join(sh, d, "samples.jsonl")
        if d.startswith("train") and os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                for x in f:
                    r = json.loads(x)
                    used.add((r["source"], r["id"]))
    path = {}
    for name in ("index.jsonl", "index_mscore.jsonl", "index_mscore_v1.jsonl"):
        if not os.path.isfile(os.path.join(SEQ, name)):
            continue
        with open(os.path.join(SEQ, name), encoding="utf-8") as f:
            for x in f:
                r = json.loads(x)
                path.setdefault((r["source"], r["id"]), r["path"])
    missing = sorted(k for k in used if k not in path)
    return [(s, i, path[(s, i)]) for s, i in sorted(used) if (s, i) in path], missing


_KEYS = None


def _samples():
    """{(source, id): training systems in the shards}."""
    n = defaultdict(int)
    sh = os.path.join(SEQ, "shards")
    for d in sorted(os.listdir(sh)):
        p = os.path.join(sh, d, "samples.jsonl")
        if d.startswith("train") and os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                for x in f:
                    r = json.loads(x)
                    n[(r["source"], r["id"])] += 1
    return n


def _init(keys):
    global _KEYS
    _KEYS = keys


def _hits(rec):
    s, i, p = rec
    try:
        fp = C.prints_of(C.parse_xml(C.read_mxl(os.path.join(str(C.SOURCES), p))))
        return s, i, [x for x in fp if x in _KEYS], None
    except Exception as e:  # noqa: BLE001 - an unreadable score is reported
        return s, i, [], str(e)[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(SEQ, "contam"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    bp, split = bench_systems()
    units = {f"olimpic_{split[k]}:{k}": v for k, v in bp.items()}
    units.update(other_units())
    keys = set().union(*units.values())
    scores, missing = training_scores()
    print(f"{len(units)} benchmark units ({len(bp)} OLiMPiC systems), {len(keys)} fingerprints; "
          f"{len(scores)} training scores"
          f" ({len(missing)} without a path)", flush=True)
    holders, errors = defaultdict(set), []
    with Pool(a.workers, initializer=_init, initargs=(keys,)) as pool:
        for k, (s, i, hits, err) in enumerate(pool.imap_unordered(_hits, scores, chunksize=16)):
            if err:
                errors.append((s, i, err))
            for x in hits:
                holders[x].add(f"{s}:{i}")
            if k % 2000 == 0:
                print(f"  {k}/{len(scores)} scores, {time.time() - t0:.0f} s", flush=True)
    excl = defaultdict(list)                # training score -> the units it matches
    for u, fp in units.items():
        rare = [x for x in fp if len(holders.get(x, ())) <= C.DF_MAX]
        cnt = defaultdict(int)
        for x in rare:
            for h in holders.get(x, ()):
                cnt[h] += 1
        for h, n in cnt.items():
            if n >= MIN_SHARED and n / len(rare) >= EXCLUDE_FRAC:
                excl[h].append({"unit": u, "shared": n, "frac": round(n / len(rare), 3)})
    with open(os.path.join(a.out, "exclude_systems.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for h in sorted(excl):
            s_, i = h.split(":", 1)
            f.write(json.dumps({"source": s_, "id": i, "reason": "content_system",
                                "matches": sorted(excl[h], key=lambda m: -m["frac"])}) + "\n")
    rec = C.RB / "seq_training_excluded.txt"
    with open(rec, "w", encoding="utf-8", newline="\n") as f:
        f.write("# training scores the sequence reader must not use: they hold >= "
                f"{int(EXCLUDE_FRAC * 100)} % (and >= {MIN_SHARED}) of the rare melodic fingerprints of a benchmark "
                "system or page; written by train/seq_contam.py\n")
        f.write("# source\tid\tbenchmark_unit\tshared_prints\tfrac_of_unit_rare_prints\n")
        for h in sorted(excl):
            s_, i = h.split(":", 1)
            for m in sorted(excl[h], key=lambda m: -m["frac"]):
                f.write(f"{s_}\t{i}\t{m['unit']}\t{m['shared']}\t{m['frac']}\n")
    by_set = defaultdict(set)
    for h, ms in excl.items():
        for m in ms:
            by_set[m["unit"].split(":")[0]].add(h)
    rows = []
    for sid, fp in bp.items():
        rare = [x for x in fp if len(holders.get(x, ())) <= C.DF_MAX]
        cnt = defaultdict(int)
        for x in rare:
            for h in holders.get(x, ()):
                cnt[h] += 1
        best, n = max(cnt.items(), key=lambda kv: kv[1]) if cnt else (None, 0)
        rows.append({"id": sid, "split": split[sid], "prints": len(fp), "rare": len(rare), "best": best,
                     "shared": n, "frac": round(n / len(rare), 3) if rare else 0.0})
    with open(os.path.join(a.out, "systems.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summ = {"training_scores": len(scores), "without_path": len(missing), "unreadable": len(errors),
            "units": len(units), "excluded_scores": len(excl),
            "excluded_scores_by_benchmark": {k: len(v) for k, v in sorted(by_set.items())},
            "excluded_systems": sum(n for (s_, i), n in _samples().items() if f"{s_}:{i}" in excl),
            "min_shared": MIN_SHARED, "df_max": C.DF_MAX, "by_split": {}}
    for s in SPLITS:
        rs = [r for r in rows if r["split"] == s]
        d = {"systems": len(rs), "too_few_rare_prints": sum(r["rare"] < MIN_SHARED for r in rs)}
        for fr in FRACS:
            hit = [r for r in rs if r["shared"] >= MIN_SHARED and r["frac"] >= fr]
            d[f"near_duplicate_{int(fr * 100)}"] = len(hit)
            d[f"near_duplicate_{int(fr * 100)}_pieces"] = len({r["id"].split("_")[0] for r in hit})
            with open(os.path.join(a.out, f"clean_{s}_{int(fr * 100)}.txt"), "w", encoding="utf-8",
                      newline="\n") as f:
                f.write("\n".join(sorted(r["id"] for r in rs if r not in hit)) + "\n")
        summ["by_split"][s] = d
    summ["seconds"] = round(time.time() - t0)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
