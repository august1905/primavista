"""Evaluation sets beside bench v1 (which is kept as it was made).

    python train/make_eval.py bench_v2 [--workers 2]   # <data>/bench_v2: 300 lines
    python train/make_eval.py ablation [--workers 2]   # <data>/ablation: 1,000 lines
    python train/make_eval.py rareval  [--workers 2]   # <data>/rareval: >= 50 of every class

Files per line as in bench v1: NNNN.png (degraded), NNNN.clean.png,
NNNN.mask.png, NNNN.json (truth, "degradation", and "eval": set, stratum,
features); manifest.jsonl has one record per line (source and its licence,
degradation, stratum, features, object-class counts).

Every evaluation line obeys (checks.py):
  * its crop keeps all of its own notes (render_score keep_own), except in
    the ablation stratum "cut_edge", which keeps the reader's own cut;
  * every truth pitch can be read from the picture (spelling_problems);
  * no note or needed symbol is cut away (cut_problems), except "cut_edge".

bench_v2: bench v1's design and ids. Its 265 generated lines are made again
from the same seeds, fonts and degradations with the crop rule (a line the
rule doesn't touch comes out pixel-identical to v1). Its 35 lines from
music21's corpus (licences unclear; 7 had lost their key signature, 8 more
had other notes the picture didn't give) become excerpts of OpenScore Lieder
songs (CC0) with the same number of staves (1: the voice, 2: the piano,
3: both) and the same degradation.
ablation: 1,000 lines (seeds 20,000,000+), a third each clean / scan /
video, in strata: octave clefs, ottava marks, tuplets, grace notes,
multi-voice, arpeggios, cut edges (80 each), OpenScore songs (60), and
ordinary generated lines (380). Every line lists all its features, so any
stratum can be scored whichever set it came in by.
rareval: seeds 30,000,000+, generator knobs turned up in rotation, every
line of a score a candidate; then lines are chosen until every object class
the generator drew has >= 50 objects (and every line-mask kind >= 50 lines),
degraded like the bench (half video, a quarter each scan and clean).
"""
import argparse
import json
import os
import random
import shutil
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data")
SOURCES = os.path.join(DATA, "sources")
SEED_BASE = {"bench_v2_gen": 9_600_000, "bench_v2_song": 9_500_000, "ablation": 20_000_000,
             "rareval": 30_000_000}
FILES = (".png", ".clean.png", ".mask.png", ".json")
MIN_SONG_NOTES = 8      # a song line needs this many visible notes to be worth scoring
SONG_LAYOUT_FOR_STAVES = {1: "voice", 2: "piano", 3: "voice_piano"}

# ---------------------------------------------------------------- strata
OCTAVE_CLEFS = ("clef_G8vb", "clef_G8va", "clef_F8vb")
ABLATION_STRATA = {   # stratum: (lines, generator knobs, keep the line's own notes)
    "octave_clef": (80, {"p_rare_clef": 1.0, "p_staves": {1: 0.5, 2: 0.5, 3: 0.0}}, True),
    "ottava": (80, {"p_ottava": 1.0, "p_ottava15": 0.25}, True),
    "tuplet": (80, {"p_tuplets": 1.0}, True),
    "grace": (80, {"p_graces": 1.0}, True),
    "multi_voice": (80, {"p_two_voices": 1.0}, True),
    "arpeggio": (80, {"p_arpeggio": 1.0}, True),
    "cut_edge": (80, {"p_staves": {1: 0.1, 2: 0.7, 3: 0.2}}, False),
    "song": (60, None, True),
    "ordinary": (380, {}, True),
}
RARE_PROFILES = [   # rareval: knob sets in rotation
    {"p_rare_clef": 1.0, "p_staves": {1: 0.6, 2: 0.4, 3: 0.0}, "p_ottava": 0.6, "p_ottava15": 0.5},
    {"p_ottava": 1.0, "p_ottava15": 0.6, "p_tuplets": 1.0, "p_graces": 0.8},
    {"p_tuplets": 1.0, "p_two_voices": 0.8, "p_tremolo": 0.6, "p_multirest": 0.5, "p_courtesy": 0.6},
    {"p_arpeggio": 1.0, "p_ornaments": 1.0, "p_graces": 1.0, "p_double_acc": 0.8, "p_repeat": 0.8,
     "p_volta": 0.8, "p_key_change": 0.5, "p_meter_change": 0.5},
    {"p_rare_clef": 0.6, "p_multirest": 0.6, "p_tremolo": 0.6, "p_lyrics": 0.5, "p_fingering": 0.6,
     "p_pedal": 0.6, "p_tempo": 0.6, "p_dir_text": 0.6, "p_cross_staff": 0.6,
     "p_staves": {1: 0.3, 2: 0.5, 3: 0.2}},
    {"meters": [(2, 2, "cut", 4), (7, 8, None, 3), (5, 4, None, 2), (5, 8, None, 2), (12, 8, None, 3),
                (9, 8, None, 3), (4, 4, "common", 2), (6, 4, None, 2), (3, 2, None, 1), (6, 8, None, 1)],
     "p_meter_change": 0.6, "p_tuplets": 1.0, "p_staves": {1: 0.2, 2: 0.4, 3: 0.4}, "p_ottava": 0.8,
     "p_ottava15": 0.5, "p_repeat": 0.8, "p_volta": 0.8},
]
LINE_KINDS = ("ties", "slurs", "tuplet_brackets", "ottava_lines", "ending_brackets")


def features(gt):
    """What a line contains, for strata and for slicing scores."""
    import checks
    notes = gt.get("notes", [])
    own = [o for o in gt.get("objects", []) if not o.get("foreign")]
    names = Counter(o["name"] for o in own)
    layers = defaultdict(set)
    for n in notes:
        if not n.get("grace"):
            layers[(n["measure"], n["layer_staff"])].add(n["layer"])
    f = {
        "octave_clef": any(names[c] for c in OCTAVE_CLEFS),
        "c_clef": bool(names["clef_C"]),
        "ottava": bool(gt.get("ottavas")) or any(n.startswith("ottava_") and names[n] for n in names),
        "tuplet": any(n.get("tuplet") for n in notes),
        "grace": any(n.get("grace") for n in notes),
        "multi_voice": any(len(v) >= 2 for v in layers.values()),
        "arpeggio": bool(names["arpeggio"]),
        "cross_staff": any(n.get("staff") != n.get("stem_staff") for n in notes),
        "cut_edge": any(not n.get("head") for n in notes) or any(
            o["cls"] in checks.NEEDED and (o.get("clipped", 1.0) < 0.98 or o.get("split")) for o in own),
        "key_change": len({m.get("key") for m in gt.get("measures", [])}) > 1,
        "n_staves": gt["layout"]["n_staves"],
    }
    return f


def class_counts(gt):
    c = Counter(o["name"] for o in gt.get("objects", []) if not o.get("foreign"))
    for k in LINE_KINDS:
        if any(not x.get("foreign") for x in gt.get(k, [])):
            c["lines:" + k] += 1
    return c


# ---------------------------------------------------------------- songs
def song_pool(exclude=()):
    """OpenScore Lieder scores of the evaluation pool that have MusicXML."""
    path = os.path.join(SOURCES, "openscore_lieder", "manifest.jsonl")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    ex = set(exclude)
    return [r for r in rows if r["eval"] and r.get("mxl") and r.get("mxl_present", True) and r["id"] not in ex]


# ---------------------------------------------------------------- worker
def line_record(stem, k, gt, n_cut, feats=None):
    """What the parent keeps of a candidate line written to stem.*"""
    return {"stem": stem, "system": k, "features": feats or features(gt), "counts": class_counts(gt),
            "source": gt["source"], "font": gt["render"]["font"], "n_staves": gt["layout"]["n_staves"],
            "size": gt["size"], "notes": len(gt["notes"]), "measures": len(gt["measures"]),
            "cut_problems": n_cut, "kept_own": gt["layout"]["cut"].get("kept_own")}


def saved_candidates(tmp):
    """Candidates an interrupted run left in tmp ({seed}_{system}.*, all
    three files, readable truth): {seed: [line records]}."""
    import checks
    out = defaultdict(list)
    for f in sorted(os.listdir(tmp)) if os.path.isdir(tmp) else []:
        if not f.endswith(".json") or f.count("_") != 1:
            continue
        stem = os.path.join(tmp, f[:-5])
        if not all(os.path.exists(stem + e) for e in (".clean.png", ".mask.png")):
            continue
        try:
            seed, k = (int(x) for x in f[:-5].split("_"))
            with open(stem + ".json", encoding="utf-8") as fh:
                gt = json.load(fh)
        except (ValueError, OSError):
            continue
        out[seed].append(line_record(stem, k, gt, len(checks.cut_problems(gt))))
    return out


def render_candidates(spec):
    """Render one score; write the lines that pass every rule (up to
    spec["max_lines"]) as clean image + mask + truth into spec["tmp"].
    Returns {"spec", "lines": [{stem, system, features, counts, source}], "rejected", "error"}."""
    import cv2
    import checks
    import corpus
    import render
    import scoregen
    t0 = time.time()
    seed = spec["seed"]
    out = {"spec": spec, "lines": [], "rejected": Counter(), "error": None}
    try:
        songs = spec.get("songs") or [None]
        for song in songs:
            rng = random.Random(seed)
            font = render.FONTS[spec["font_i"] % len(render.FONTS)]
            if song is None:
                mei, meta = scoregen.generate(seed, knobs=spec.get("knobs") or None)
                source = {"kind": "gen", "seed": seed, "style": meta["style"], "licence": "generated"}
                if spec.get("profile") is not None:
                    source["profile"] = spec["profile"]
            else:
                try:
                    mei, meta = corpus.excerpt_file(os.path.join(SOURCES, song["mxl"]), rng,
                                                    layout=spec.get("layout"))
                except Exception as e:   # noqa: BLE001 - an unusable song: try the next
                    out["rejected"]["song_" + type(e).__name__] += 1
                    continue
                source = {"kind": "openscore_lieder", "id": song["id"], "licence": song["licence"],
                          "mxl": song["mxl"], "layout": meta["layout"], "bars": meta["bars"], "seed": seed}
            samples = render.render_score(mei, rng, font=font, source=source, check=False,
                                          keep_own=spec["keep_own"])
            if not samples:
                out["rejected"]["no_system"] += 1
                continue
            order = list(range(len(samples)))
            if spec["pick"] == "v1":         # bench v1's pick first, then the other lines
                k = rng.randrange(len(samples))
                order = [k] + [i for i in order if i != k]
            elif spec["pick"] == "random":
                random.Random(seed + 1).shuffle(order)
            for k in order:
                if len(out["lines"]) >= spec["max_lines"]:
                    break
                s = samples[k]
                _, probs = checks.check(s.img, s.mask, s.gt)
                if any(p.startswith("spelling") for p in probs):
                    out["rejected"]["spelling"] += 1
                    continue
                if song is not None and any("voice sums" in p for p in probs):
                    out["rejected"]["voice_sums"] += 1
                    continue
                if song is not None and sum(1 for n in s.gt["notes"] if n.get("head")) < MIN_SONG_NOTES:
                    out["rejected"]["few_notes"] += 1     # e.g. a voice resting through the line
                    continue
                cut = checks.cut_problems(s.gt)
                if cut and not spec.get("allow_cut"):
                    out["rejected"]["cut"] += 1
                    continue
                f = features(s.gt)
                if spec.get("require") and not f.get(spec["require"]):
                    out["rejected"]["no_" + spec["require"]] += 1
                    continue
                s.gt["checks"]["problems"] = probs[:50]
                stem = os.path.join(spec["tmp"], f"{seed}_{k}")
                cv2.imwrite(stem + ".clean.png", s.img)
                cv2.imwrite(stem + ".mask.png", s.mask)
                with open(stem + ".json", "w", encoding="utf-8") as fh:
                    json.dump(s.gt, fh, separators=(",", ":"), ensure_ascii=False)
                out["lines"].append(line_record(stem, k, s.gt, len(cut), f))
            if out["lines"]:
                break
    except Exception as e:   # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        out["tb"] = traceback.format_exc()[-800:]
    out["dt"] = round(time.time() - t0, 1)
    out["rejected"] = dict(out["rejected"])
    return out


# ---------------------------------------------------------------- writing
def finalize(line, out_dir, name, kind, deg_seed, eval_info):
    """Degrade a candidate (bench v1's recipe: np default_rng(seed)) and
    write it as out_dir/name.*; returns its manifest record."""
    import cv2
    import numpy as np
    import degrade
    stem = line["stem"]
    clean = cv2.imread(stem + ".clean.png", cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(stem + ".mask.png", cv2.IMREAD_UNCHANGED)
    with open(stem + ".json", encoding="utf-8") as f:
        gt = json.load(f)
    drng = np.random.default_rng(deg_seed)
    img, noise = degrade.degrade(clean, drng, kind, mask)
    mask2 = degrade.apply_noise_bit(mask, noise)
    gt["degradation"] = {"kind": kind, "seed": deg_seed}
    gt["eval"] = dict(eval_info, features=line["features"])
    dst = os.path.join(out_dir, name)
    cv2.imwrite(dst + ".png", img)
    cv2.imwrite(dst + ".clean.png", clean)
    cv2.imwrite(dst + ".mask.png", mask2)
    with open(dst + ".json", "w", encoding="utf-8") as f:
        json.dump(gt, f, separators=(",", ":"), ensure_ascii=False)
    for ext in FILES:
        if os.path.exists(stem + ext):
            os.remove(stem + ext)
    rec = {"id": name, "degradation": kind, "deg_seed": deg_seed, "source": line["source"],
           "licence": line["source"].get("licence"), "font": line["font"], "n_staves": line["n_staves"],
           "size": line["size"], "notes": line["notes"], "measures": line["measures"],
           "system": line["system"], "kept_own": line["kept_own"], "features": line["features"],
           "counts": dict(line["counts"])}
    rec.update(eval_info)
    return rec


def drop(line):
    for ext in FILES:
        p = line["stem"] + ext
        if os.path.exists(p):
            os.remove(p)


def _wait(sem, state):
    """Take a slot for one more task; False once the run is done (the pool's
    feeder thread must not block while the pool terminates)."""
    while not sem.acquire(timeout=0.5):
        if state["done"]:
            return False
    return not state["done"]


def _pool(workers):
    import winpool
    return winpool.hidden_pool(workers, maxtasksperchild=20)


def _fresh(out_dir):
    if os.path.exists(os.path.join(out_dir, "manifest.jsonl")):
        raise SystemExit(f"{out_dir} already has a manifest: remove the folder to make it again")
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "_tmp")
    os.makedirs(tmp, exist_ok=True)
    return tmp


def _write_manifest(out_dir, recs, info):
    with open(os.path.join(out_dir, "manifest.jsonl"), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    shutil.rmtree(os.path.join(out_dir, "_tmp"), ignore_errors=True)


# ---------------------------------------------------------------- bench_v2
def bench_v2(workers, log=print, v1=None, out_dir=None):
    import cv2
    import numpy as np
    v1 = v1 or os.path.join(DATA, "bench")
    out_dir = out_dir or os.path.join(DATA, "bench_v2")
    tmp = _fresh(out_dir)
    with open(os.path.join(v1, "manifest.jsonl"), encoding="utf-8") as f:
        rows = sorted((json.loads(line) for line in f), key=lambda r: r["id"])
    pool_songs = song_pool()
    specs = []
    for r in rows:
        seed = r["source"]["seed"]
        i = seed - 9_000_000
        spec = {"seed": seed, "font_i": i, "keep_own": True, "pick": "v1", "max_lines": 1, "tmp": tmp,
                "v1_id": r["id"], "kind": r["degradation"], "v1_source": r["source"]["kind"],
                "v1_system": [r["source"].get("page"), r["source"].get("system")]}
        if r["source"]["kind"] != "gen":
            j = random.Random(SEED_BASE["bench_v2_song"] + i).randrange(len(pool_songs))
            spec["seed"] = SEED_BASE["bench_v2_song"] + i
            spec["pick"] = "random"
            spec["songs"] = [pool_songs[(j + t) % len(pool_songs)] for t in range(10)]
            spec["layout"] = SONG_LAYOUT_FOR_STAVES[r["n_staves"]]   # keep v1's staff mix
        specs.append(spec)
    recs, info, used_songs = {}, {"made": time.strftime("%Y-%m-%d %H:%M"), "v1": "bench", "replaced": [],
                                  "same_as_v1": 0, "errors": []}, set()
    t0 = time.time()

    def accept(res, spec):
        line = res["lines"][0]
        name = spec["v1_id"]
        deg_seed = spec["seed"]      # a v1 generated line: v1's own degradation seed
        ev = {"set": "bench_v2", "v1_id": spec["v1_id"], "stratum": line["source"]["kind"]}
        rec = finalize(line, out_dir, name, spec["kind"], deg_seed, ev)
        a = cv2.imread(os.path.join(out_dir, name + ".png"), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(os.path.join(v1, name + ".png"), cv2.IMREAD_GRAYSCALE)
        rec["same_as_v1"] = bool(a is not None and b is not None and a.shape == b.shape and np.array_equal(a, b))
        rec["same_system_as_v1"] = (line["source"]["kind"] == "gen" and spec["seed"] < 9_500_000 and
                                    [line["source"].get("page"), line["source"].get("system")] == spec["v1_system"])
        info["same_as_v1"] += rec["same_as_v1"]
        if line["source"]["kind"] == "openscore_lieder":
            used_songs.add(line["source"]["id"])
        recs[name] = rec

    retry = []
    with _pool(workers) as pool:
        for n, res in enumerate(pool.imap(render_candidates, specs, chunksize=1)):
            spec = res["spec"]
            if res.get("error"):
                info["errors"].append({"id": spec["v1_id"], "error": res["error"]})
            if res["lines"]:
                accept(res, spec)
            else:
                retry.append(spec)
            if (n + 1) % 20 == 0:
                log(f"bench_v2: {n + 1}/{len(specs)} scores, {len(recs)} lines, {len(retry)} to redo, "
                    f"{time.time() - t0:.0f}s")
        # lines whose score gave no valid line: a fresh generated score, same degradation
        k = 0
        while retry:
            spec = retry.pop(0)
            for _ in range(20):
                k += 1
                s2 = dict(spec, seed=SEED_BASE["bench_v2_gen"] + k, pick="random", songs=None)
                res = pool.apply(render_candidates, (s2,))
                if res["lines"]:
                    accept(res, s2)
                    info["replaced"].append({"id": spec["v1_id"], "seed": s2["seed"],
                                             "why": res.get("error") or "no line passed the checks"})
                    break
    order = sorted(recs)
    info.update({"lines": len(order), "seconds": round(time.time() - t0), "songs": sorted(used_songs),
                 "degradations": dict(Counter(recs[i]["degradation"] for i in order)),
                 "sources": dict(Counter(recs[i]["source"]["kind"] for i in order))})
    _write_manifest(out_dir, [recs[i] for i in order], info)
    log(json.dumps({k: v for k, v in info.items() if k not in ("songs",)}, indent=1))
    return info


# ---------------------------------------------------------------- ablation
def ablation(workers, count=1000, log=print, out_dir=None, strata=None, max_tries=10):
    out_dir = out_dir or os.path.join(DATA, "ablation")
    tmp = _fresh(out_dir)
    strata = strata or ABLATION_STRATA
    scale = count / sum(q for q, _, _ in strata.values())
    quota = {k: int(round(q * scale)) for k, (q, _, _) in strata.items()}
    quota["ordinary"] += count - sum(quota.values())
    bench_songs = set()
    v2 = os.path.join(DATA, "bench_v2", "info.json")
    if os.path.exists(v2):
        with open(v2, encoding="utf-8") as f:
            bench_songs = set(json.load(f).get("songs", []))
    songs = song_pool(exclude=bench_songs)
    got = defaultdict(list)
    state = {"j": 0, "done": False}
    tries = Counter()
    t0 = time.time()
    ahead = threading.BoundedSemaphore(2 * workers)   # the pool drains its input eagerly

    def specs():
        while any(len(got[s]) < quota[s] for s in quota):
            if not _wait(ahead, state):
                return
            open_ = [s for s in quota if len(got[s]) < quota[s] and tries[s] < max_tries * quota[s]]
            if not open_:
                return
            s = open_[state["j"] % len(open_)]
            tries[s] += 1
            j = state["j"]
            state["j"] += 1
            seed = SEED_BASE["ablation"] + j
            _, knobs, keep = strata[s]
            spec = {"seed": seed, "font_i": j, "keep_own": keep, "pick": "random", "max_lines": 2, "tmp": tmp,
                    "stratum": s, "knobs": knobs or None, "profile": s if knobs else None,
                    "require": s if s not in ("song", "ordinary") else None, "allow_cut": not keep}
            if s == "song":
                spec["songs"] = [songs[(j * 7 + t) % len(songs)] for t in range(4)]
            yield spec

    recs = []
    with _pool(workers) as pool:
        for n, res in enumerate(pool.imap_unordered(render_candidates, specs(), chunksize=1)):
            ahead.release()
            s = res["spec"]["stratum"]
            for line in res["lines"]:
                if len(got[s]) >= quota[s]:
                    drop(line)
                    continue
                got[s].append((res["spec"], line))
            if (n + 1) % 25 == 0:
                log(f"ablation: {n + 1} scores, " + ", ".join(f"{k} {len(got[k])}/{quota[k]}" for k in quota)
                    + f", {time.time() - t0:.0f}s")
            if all(len(got[k]) >= quota[k] for k in quota):
                state["done"] = True
                pool.terminate()
                break
    kinds = ("clean", "scan", "video")
    nid = 0
    for s in quota:
        for m, (spec, line) in enumerate(got[s]):
            name = f"{nid:04d}"
            deg_seed = spec["seed"] * 16 + line["system"]
            recs.append(finalize(line, out_dir, name, kinds[m % 3], deg_seed,
                                 {"set": "ablation", "stratum": s}))
            nid += 1
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    info = {"made": time.strftime("%Y-%m-%d %H:%M"), "lines": len(recs), "quota": quota,
            "got": {k: len(v) for k, v in got.items()}, "tries": dict(tries),
            "seconds": round(time.time() - t0), "scores": state["j"],
            "degradations": dict(Counter(r["degradation"] for r in recs)),
            "features": {k: sum(bool(r["features"].get(k)) for r in recs)
                         for k in list(strata) + ["c_clef", "cross_staff", "key_change"] if k not in ("song", "ordinary")},
            "songs": sorted({r["source"]["id"] for r in recs if r["source"]["kind"] == "openscore_lieder"})}
    _write_manifest(out_dir, recs, info)
    log(json.dumps({k: v for k, v in info.items() if k != "songs"}, indent=1))
    return info


# ---------------------------------------------------------------- rareval
def rareval(workers, min_per_class=50, max_scores=900, log=print, out_dir=None):
    import taxonomy as T
    out_dir = out_dir or os.path.join(DATA, "rareval")
    tmp = _fresh(out_dir)
    cands, total = [], Counter()
    t0 = time.time()
    state = {"j": 0, "done": False}
    # resume: candidates an interrupted run left behind
    saved = saved_candidates(tmp)
    for seed in sorted(saved):
        for line in saved[seed]:
            spec = {"seed": seed, "profile": line["source"].get("profile")}
            cands.append((spec, line))
            total.update(line["counts"])
    if saved:
        state["j"] = max(saved) - SEED_BASE["rareval"] + 1
        log(f"rareval: resumed {len(saved)} scores, {len(cands)} candidate lines")
    ahead = threading.BoundedSemaphore(2 * workers)

    def open_classes(n):
        """Classes still short whose rate so far would reach the quota
        within max_scores (the others are reported short)."""
        return [c for c in total if total[c] < min_per_class * 1.3
                and total[c] >= 3 and total[c] * max_scores / max(1, n) >= min_per_class]

    def specs():
        while state["j"] < max_scores and not state["done"]:
            if not _wait(ahead, state):
                return
            j = state["j"]
            state["j"] += 1
            p = j % len(RARE_PROFILES)
            yield {"seed": SEED_BASE["rareval"] + j, "font_i": j, "keep_own": True, "pick": "all",
                   "max_lines": 12, "tmp": tmp, "knobs": RARE_PROFILES[p], "profile": f"rare{p}"}

    with _pool(workers) as pool:
        for n, res in enumerate(pool.imap_unordered(render_candidates, specs(), chunksize=1), state["j"]):
            ahead.release()
            for line in res["lines"]:
                cands.append((res["spec"], line))
                total.update(line["counts"])
            if (n + 1) % 50 == 0:
                lo = sorted(total.items(), key=lambda kv: kv[1])[:6]
                log(f"rareval: {n + 1} scores, {len(cands)} candidate lines, rarest {lo}, "
                    f"open {open_classes(n + 1)}, {time.time() - t0:.0f}s")
            if n >= 300 and not open_classes(n + 1):
                state["done"] = True
                pool.terminate()
                break
    # greedy choice: rarest class first, lines richest in it first
    chosen, have = [], Counter()
    taken = set()
    for c, _ in sorted(total.items(), key=lambda kv: kv[1]):
        pool_c = sorted((i for i, (_, ln) in enumerate(cands) if ln["counts"].get(c) and i not in taken),
                        key=lambda i: -cands[i][1]["counts"][c])
        for i in pool_c:
            if have[c] >= min_per_class:
                break
            chosen.append(i)
            taken.add(i)
            have.update(cands[i][1]["counts"])
    chosen.sort(key=lambda i: (cands[i][0]["seed"], cands[i][1]["system"]))
    pattern = ("video", "video", "scan", "clean")
    recs = []
    for n, i in enumerate(chosen):
        spec, line = cands[i]
        recs.append(finalize(line, out_dir, f"{n:04d}", pattern[n % 4], spec["seed"] * 16 + line["system"],
                             {"set": "rareval", "stratum": spec["profile"]}))
    for i, (_, line) in enumerate(cands):
        if i not in taken:
            drop(line)
    never = [n for n in T.NAMES if not total.get(n)]
    info = {"made": time.strftime("%Y-%m-%d %H:%M"), "lines": len(recs), "scores": state["j"],
            "candidates": len(cands), "seconds": round(time.time() - t0), "min_per_class": min_per_class,
            "objects": {c: have[c] for c in sorted(have, key=lambda c: have[c])},
            "short": {c: have[c] for c in have if have[c] < min_per_class},
            "never_drawn": never,
            "degradations": dict(Counter(r["degradation"] for r in recs))}
    _write_manifest(out_dir, recs, info)
    log(json.dumps(info, indent=1))
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=["bench_v2", "ablation", "rareval"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--count", type=int, default=1000, help="ablation lines")
    ap.add_argument("--min-per-class", type=int, default=50)
    ap.add_argument("--max-scores", type=int, default=900, help="rareval score budget")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    def log(m):
        print(m, flush=True)
    if a.set == "bench_v2":
        bench_v2(a.workers, log=log)
    elif a.set == "ablation":
        ablation(a.workers, a.count, log=log)
    else:
        rareval(a.workers, a.min_per_class, a.max_scores, log=log)


if __name__ == "__main__":
    main()
