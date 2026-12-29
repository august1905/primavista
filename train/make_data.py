"""Write the reader's training data and the held-out benchmark.

    python make_data.py train --count 40000          # -> DATA/train/NNNNNN.{png,mask.png,json}
    python make_data.py val --count 1000             # -> DATA/val/...
    python make_data.py bench                        # -> DATA/bench/NNNN.{png,clean.png,mask.png,json}

Training/val images are clean (degrade.py runs on the fly in training).
Seeds: train scores use seeds 0.., val 5_000_000.., bench 9_000_000..;
corpus pieces with index % 10 == 0 are held out of train (val/bench only).
About 85 % procedural scores, 15 % corpus excerpts; fonts in rotation.
Lines whose truth pitches don't follow from what is drawn are dropped
(checks.spelling_problems); bench crops keep their own notes and bench lines
that still cut a note are dropped (checks.cut_problems). make_eval.py makes
the newer evaluation sets.
manifest.jsonl: one line per sample (id, source, font, staves, size, counts,
problems from checks.py).
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data")
SEED_BASE = {"train": 0, "val": 5_000_000, "bench": 9_000_000, "extra": 7_000_000, "val_rare": 8_000_000}
P_CORPUS = 0.15
# failure-driven data: scores made up with the symbols the reader gets wrong
# made common (octave clefs, 8vb / 15ma / 15mb marks, arpeggios, tuplet and
# volta brackets). "extra" is training data, "val_rare" a validation set
# that has enough of every rare class to measure it.
RARE_KNOBS = {"p_staves": {1: 0.35, 2: 0.6, 3: 0.05}, "p_rare_clef": 0.6, "p_rare_clef_lh": 0.3,
              "p_ottava": 0.7, "p_ottava15": 0.4, "p_ottava_low": 0.5, "p_arpeggio": 0.6,
              "p_arpeggio_bar": 0.5, "p_tuplets": 0.6, "p_repeat": 0.5, "p_volta": 0.7}
SPLIT_DIR = {"extra": "train_v2extra", "val_rare": os.path.join("train_v2extra", "val_rare")}
EVAL_SPLITS = ("bench",)   # crops keep their own notes; lines that cut any are dropped


def split_dir(split):
    return os.path.join(DATA, SPLIT_DIR.get(split, split))


def job_spec(split, i):
    seed = SEED_BASE[split] + i
    r = random.Random(seed * 7919 + 13)
    if split in ("extra", "val_rare"):
        return {"split": split, "i": i, "seed": seed, "kind": "gen", "knobs": RARE_KNOBS}
    kind = "corpus" if r.random() < P_CORPUS else "gen"
    return {"split": split, "i": i, "seed": seed, "kind": kind}


def _corpus_pick(split, r):
    import corpus
    idx = corpus.index()
    # .rntxt files are Roman-numeral analyses, not scores (positions stay
    # stable, so the held-out pieces stay the same)
    ok = [k for k in range(len(idx)) if (k % 10 == 0) == (split != "train")
          and not idx[k]["path"].endswith(".rntxt")]
    # balance groups a bit: chorales dominate the corpus
    groups = {}
    for k in ok:
        groups.setdefault(idx[k]["group"], []).append(k)
    g = r.choice(sorted(groups))
    return r.choice(groups[g])


def work(spec):
    import cv2
    import numpy as np
    import checks
    import render
    import scoregen
    t0 = time.time()
    seed = spec["seed"]
    font = render.FONTS[spec["i"] % len(render.FONTS)]
    rng = random.Random(seed)
    try:
        if spec["kind"] == "corpus":
            import corpus
            k = _corpus_pick(spec["split"], rng)
            mei, meta = corpus.excerpt(k, rng)
            source = dict(meta, seed=seed, index=k)
        else:
            mei, meta = scoregen.generate(seed, knobs=spec.get("knobs"))
            source = {"kind": "gen", "seed": seed, "style": meta["style"]}
        evaluation = spec["split"] in EVAL_SPLITS
        samples = render.render_score(mei, rng, font=font, source=source, check=spec.get("check", False),
                                      keep_own=evaluation)
    except Exception as e:
        return {"spec": spec, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-800:],
                "samples": [], "dt": time.time() - t0}
    if spec.get("one_per_score") and samples:
        samples = [samples[rng.randrange(len(samples))]]
    tmp = os.path.join(split_dir(spec["split"]), "_tmp")
    os.makedirs(tmp, exist_ok=True)
    out = []
    for k, s in enumerate(samples):
        stats, probs = checks.check(s.img, s.mask, s.gt)
        if spec["kind"] == "corpus" and any("voice sums" in p for p in probs):
            continue     # corpus import gaps (hidden rests, unmetered bars): keep the truth exact
        if any(p.startswith("spelling") for p in probs):
            continue     # truth pitches the picture does not give (a lost key signature, ...)
        if evaluation and checks.cut_problems(s.gt):
            continue     # an evaluation line must show every note it is scored on
        s.gt["checks"]["problems"] = probs[:50]
        stem = os.path.join(tmp, f"{seed}_{k}")
        rec = {"stem": stem, "font": s.gt["render"]["font"], "n_staves": s.gt["layout"]["n_staves"],
               "size": s.gt["size"], "notes": len(s.gt["notes"]), "measures": len(s.gt["measures"]),
               "problems": len(probs), "source": s.gt["source"],
               "cut_notes": sum(1 for n in s.gt["notes"] if not n.get("head")),
               "band_shifted": sum(1 for n in s.gt["notes"] if n.get("band_shift"))}
        if spec["split"] == "bench":
            import degrade
            dk = spec["degrade"]
            drng = np.random.default_rng(seed)
            img, noise = degrade.degrade(s.img, drng, dk, s.mask)
            mask = degrade.apply_noise_bit(s.mask, noise)
            s.gt["degradation"] = {"kind": dk, "seed": seed}
            cv2.imwrite(stem + ".png", img)
            cv2.imwrite(stem + ".clean.png", s.img)
            cv2.imwrite(stem + ".mask.png", mask)
            rec["degradation"] = dk
        else:
            cv2.imwrite(stem + ".png", s.img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            cv2.imwrite(stem + ".mask.png", s.mask, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        with open(stem + ".json", "w", encoding="utf-8") as f:
            json.dump(s.gt, f, separators=(",", ":"), ensure_ascii=False)
        out.append(rec)
    return {"spec": spec, "samples": out, "dt": time.time() - t0}


def run(split, count, workers, start=0, bench_kinds=None, only=None, log=print):
    d = split_dir(split)
    os.makedirs(d, exist_ok=True)
    man_path = os.path.join(d, "manifest.jsonl")
    done = 0
    if os.path.exists(man_path):
        with open(man_path, encoding="utf-8") as f:
            done = sum(1 for _ in f)
    width = 4 if split == "bench" else 6
    t0 = time.time()
    n_err = 0

    def specs():
        # bounded: Pool.imap_unordered drains its input eagerly
        i, n = start, 0
        while n < (3 * count if split == "bench" else count):
            s = job_spec(split, i)
            if only and s["kind"] != only:    # a gen-only / corpus-only pass
                i += 1
                continue
            if split == "bench":
                s["one_per_score"] = True
                s["degrade"] = bench_kinds[i % len(bench_kinds)]
            yield s
            i += 1
            n += 1

    quota = None
    if split == "bench":
        quota = {"video": count // 2, "scan": count // 4, "clean": count - count // 2 - count // 4}
        if os.path.exists(man_path):
            with open(man_path, encoding="utf-8") as f:
                for line in f:
                    quota[json.loads(line)["degradation"]] -= 1
    man = open(man_path, "a", encoding="utf-8")
    nid = done
    scores = 0
    with mp.Pool(workers, maxtasksperchild=50) as pool:
        for res in pool.imap_unordered(work, specs(), chunksize=1):
            scores += 1
            if res.get("error"):
                n_err += 1
                if n_err <= 20:
                    log(f"error seed {res['spec']['seed']}: {res['error']}\n{res.get('tb', '')}")
            for rec in res["samples"]:
                if nid >= count:
                    break
                if quota is not None:
                    k = rec["degradation"]
                    if quota[k] <= 0:
                        for ext in (".png", ".mask.png", ".json", ".clean.png"):
                            if os.path.exists(rec["stem"] + ext):
                                os.remove(rec["stem"] + ext)
                        continue
                    quota[k] -= 1
                name = f"{nid:0{width}d}"
                for ext in (".png", ".mask.png", ".json", ".clean.png"):
                    src = rec["stem"] + ext
                    if os.path.exists(src):
                        os.replace(src, os.path.join(d, name + ext))
                rec = dict(rec, id=name)
                rec.pop("stem")
                man.write(json.dumps(rec, ensure_ascii=False) + "\n")
                nid += 1
            if scores % 50 == 0:
                man.flush()
                el = time.time() - t0
                rate = (nid - done) / max(1e-6, el)
                log(f"{split}: {nid}/{count} samples, {scores} scores, {n_err} errors, "
                    f"{rate:.2f} samples/s, eta {(count - nid) / max(1e-6, rate) / 60:.1f} min")
            if nid >= count:
                pool.terminate()
                break
    man.close()
    shutil.rmtree(os.path.join(d, "_tmp"), ignore_errors=True)
    el = time.time() - t0
    info = {"split": split, "samples": nid, "new": nid - done, "scores": scores, "errors": n_err,
            "seconds": round(el, 1), "samples_per_s": round((nid - done) / max(1e-6, el), 3), "workers": workers}
    with open(os.path.join(d, "throughput.json"), "w") as f:
        json.dump(info, f, indent=1)
    log(json.dumps(info))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["train", "val", "bench", "extra", "val_rare"])
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--start", type=int, default=0, help="first score index (resume with a new range)")
    ap.add_argument("--only", choices=["gen", "corpus"], default=None,
                    help="only the procedural or only the corpus jobs of the index range (two passes "
                         "over the same range cover every job exactly once)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.split == "bench":
        # 150 video, 75 scan, 75 clean
        kinds = ["video", "video", "scan", "clean"]
        run("bench", a.count or 300, a.workers, a.start, bench_kinds=kinds, only=a.only)
    else:
        default = {"train": 40000, "extra": 6000, "val_rare": 600}.get(a.split, 1000)
        run(a.split, a.count or default, a.workers, a.start, only=a.only)


if __name__ == "__main__":
    main()
