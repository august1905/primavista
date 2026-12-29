"""Fresh degraded lines for learning the structure steps (solver costs, bar
confidence, detection calibration): degraded like the bench (video / video /
scan / clean in turn) but from their own seeds, so they never overlap the
training, validation or bench scores; up to PER_SCORE systems of each score,
each degraded its own way. Corpus excerpts come from the training pieces (the
bench's held-out ones stay unseen).

    python train/struct_lines.py --count 2000 [--workers 2] [--start 0]
        -> $PRIMAVISTA_DATA/struct/lines/NNNNNN_K.{png,mask.png,json}, manifest.jsonl
           (NNNNNN: the score, K: its system)

Needs the rendering environment (verovio, resvg_py), not the model. Resumes:
scores already in the manifest are skipped."""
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
OUT = os.path.join(DATA, "struct", "lines")
SEED_BASE = 20_000_000
KINDS = ["video", "video", "scan", "clean"]
P_CORPUS = 0.15
PER_SCORE = 3


def spec_of(i):
    seed = SEED_BASE + i
    r = random.Random(seed * 7919 + 13)
    return {"i": i, "seed": seed, "kind": "corpus" if r.random() < P_CORPUS else "gen"}


def work(spec):
    import cv2
    import numpy as np
    import checks
    import degrade
    import render
    import scoregen
    t0 = time.time()
    seed = spec["seed"]
    rng = random.Random(seed)
    font = render.FONTS[spec["i"] % len(render.FONTS)]
    try:
        if spec["kind"] == "corpus":
            import corpus
            import make_data
            k = make_data._corpus_pick("train", rng)
            mei, meta = corpus.excerpt(k, rng)
            source = dict(meta, seed=seed, index=k)
        else:
            mei, meta = scoregen.generate(seed)
            source = {"kind": "gen", "seed": seed, "style": meta["style"]}
        samples = render.render_score(mei, rng, font=font, source=source)
    except Exception as e:  # noqa: BLE001 - a score that fails to render is skipped
        return {"spec": spec, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-600:]}
    rng.shuffle(samples)
    out = []
    for s in samples:
        if len(out) >= PER_SCORE:
            break
        _, probs = checks.check(s.img, s.mask, s.gt)
        if spec["kind"] == "corpus" and any("voice sums" in p for p in probs):
            continue
        s.gt["checks"]["problems"] = probs[:50]
        k = len(out)
        dk = KINDS[(spec["i"] + k) % len(KINDS)]
        img, noise = degrade.degrade(s.img, np.random.default_rng(seed * 10 + k), dk, s.mask)
        mask = degrade.apply_noise_bit(s.mask, noise)
        s.gt["degradation"] = {"kind": dk, "seed": seed * 10 + k}
        name = f"{spec['i']:06d}_{k}"
        stem = os.path.join(OUT, name)
        cv2.imwrite(stem + ".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        cv2.imwrite(stem + ".mask.png", mask, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        with open(stem + ".json", "w", encoding="utf-8") as f:
            json.dump(s.gt, f, separators=(",", ":"), ensure_ascii=False)
        out.append({"id": name, "degradation": dk, "notes": len(s.gt["notes"]),
                    "n_staves": s.gt["layout"]["n_staves"], "source": s.gt["source"]})
    if out:
        return {"spec": spec, "lines": out, "dt": round(time.time() - t0, 2)}
    return {"spec": spec, "error": "no usable system"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=2000, help="scores (each gives up to PER_SCORE lines)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    man = os.path.join(OUT, "manifest.jsonl")
    done = set()
    if os.path.exists(man):
        with open(man, encoding="utf-8") as f:
            done = {json.loads(line)["spec"]["i"] for line in f if line.strip()}
    todo = [spec_of(i) for i in range(a.start, a.start + a.count) if i not in done]
    t0, n = time.time(), 0
    with open(man, "a", encoding="utf-8") as f, mp.Pool(a.workers, maxtasksperchild=40) as pool:
        for res in pool.imap_unordered(work, todo, chunksize=1):
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                f.flush()
                el = time.time() - t0
                print(f"{n}/{len(todo)} in {el / 60:.1f} min, eta {(len(todo) - n) * el / n / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
