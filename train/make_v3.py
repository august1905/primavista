"""Training data v3: lines that look like what real users feed the reader.

    python make_v3.py pool                                  # licence-clean PDMX pool (once)
    python make_v3.py build camera   --start 0 --count 2000  # one resumable chunk
    python make_v3.py build oldprint --start 0 --count 2000
    python make_v3.py build engrave  --start 0 --count 2000
    python make_v3.py build camera --val --count 300        # held-out val_v3
    python make_v3.py look camera 12                        # boxes drawn on 12 samples
    python make_v3.py audit [--val] [--move]                 # camera lines past the blur cap / washed out

Strata (folders <data>/train_v3/<stratum>/, val in <data>/train_v3/val/<stratum>/):

  camera    a rendered page photographed (camera.py: perspective, curl, lens,
            defocus, motion blur, light, shadows, noise, phone ISP, JPEG), then
            read by the reader's own page step (pages.prepare_page: light,
            skew, curl, scale to 20 px, system crops). The crop is the image;
            the truth is moved through the same geometry (warpgt.py), so the
            lines carry exactly the residual distortion the detector meets.
            Already degraded: the loader should add no further degradation.
  oldprint  a historical print: old plate engraving (thin staff lines and
            stems, Verovio options), then oldprint.py (ink spread, fading,
            broken lines, bleed-through and show-through, stained and textured
            paper, uneven binarization, a 6-13 px scan upscaled). Same pixel
            grid as the clean line. Already degraded.
  engrave   clean lines from real music (PDMX's licence-clean subset) and the
            generator, with wider engraving variation (all five Verovio fonts,
            spacing, justification, page width, line widths). The loader
            degrades these as usual.

Every sample: NNNNNN.png / .mask.png / .json as train/README.md describes;
json extras: source.licence, "degraded" (kind, recipe, seed) and, for
already degraded strata, "loader_mix": [video, scan, clean] = [0, 0, 1].
manifest.jsonl per folder: id, stratum, job index, seed, source kind,
licence, font, recipe summary. Chunks are resumable: a job index already in
the manifest is skipped.

Seeds: train jobs of stratum s use seed 40_000_000 + 1_000_000 * s_index + i,
val jobs 47_000_000 + 100_000 * s_index + i (disjoint from every other set).
Music: generated (MIT, ours) or PDMX no_license_conflict + deduplicated,
1-2 tracks, OpenScore Lieder (all of it: OLiMPiC's and Legato's real test
pieces are Lieder songs) and pop/film genres excluded. music21's corpus is
not used.
"""
import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
DATA = Path(os.environ.get("PRIMAVISTA_DATA") or HERE.parent / "data")
POOL_DIR = DATA / "train_v3"
ROOT = Path(os.environ.get("V3_ROOT") or POOL_DIR)     # V3_ROOT: write somewhere else (tests)
SOURCES = DATA / "sources"
STRATA = ("camera", "oldprint", "engrave")
SEED_TRAIN, SEED_VAL = 40_000_000, 47_000_000
P_PDMX = {"camera": 0.4, "oldprint": 0.45, "engrave": 0.6}
LOADER_MIX_DONE = [0.0, 0.0, 1.0]
# oldprint also re-degrades lines already rendered for train/ (generated music
# only; music21's corpus lines are skipped): ~10x cheaper than rendering, so
# the stratum fills fast. Those jobs have indices >= REDEG_BASE, each takes
# REDEG_PER_JOB lines of a fixed shuffle of train/; at most REDEG_MAX lines.
TRAIN_V1 = DATA / "train"
REDEG_BASE, REDEG_PER_JOB, REDEG_MAX = 500_000, 10, 4000
# ... and MuseScore-engraved lines of train_v3/mscore (mscore.py) the same
# way, in that stratum's manifest order (append-only, so job -> lines is
# fixed): jobs from REDEG_MS_BASE on, at most REDEG_MS_MAX lines, a job only
# once its ten lines exist
MSCORE = ROOT / "mscore"
REDEG_MS_BASE, REDEG_MS_MAX = 700_000, 2000
EXCLUDE_GENRES = re.compile(r"pop|rock|film|soundtrack|movie|anime|game|rap|hip|electronic|r&b|soul|disco|"
                            r"metal|k-pop|musical|tv", re.I)
# the composers of GrandStaff / Camera-GrandStaff's test pieces: their music
# stays out of training (same notes in another engraving), to keep that
# benchmark honest
EXCLUDE_COMPOSERS = re.compile(r"beethoven|mozart|chopin|haydn|scarlatti|joplin|hummel", re.I)
KEYS = re.compile(r"piano|keyboard|harpsichord|organ|clavi|voice|vocal|soprano|alto|tenor|bass|flute|violin|"
                  r"guitar|clarinet|oboe|cello", re.I)


# ---------------------------------------------------------------- the music pool
def build_pool(log=print):
    """Licence-clean PDMX scores for rendering -> train_v3/pdmx_pool.jsonl."""
    lieder = [json.loads(x) for x in open(SOURCES / "openscore_lieder" / "manifest.jsonl", encoding="utf-8")]
    lieder_ids = {x["id"] for x in lieder}
    lieder_mxl = {x["mxl"].split("pdmx/", 1)[-1] for x in lieder if x.get("mxl")}
    lieder_titles = set()
    for x in lieder:
        parts = x["mscx"].split("/")
        if len(parts) >= 3:
            lieder_titles.add(_norm(parts[-2].split("_", 1)[-1]))
    olimpic = set()
    od = DATA / "real_bench" / "data" / "olimpic_scanned" / "olimpic-1.0-scanned" / "samples"
    if od.exists():
        olimpic = {p.name for p in od.iterdir()}
    csv.field_size_limit(1 << 30)
    keep, why = [], {}
    with open(SOURCES / "pdmx" / "PDMX.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            mid = os.path.basename(r["metadata"]).split(".")[0]

            def drop(k):
                why[k] = why.get(k, 0) + 1
            if r["subset:no_license_conflict"] != "True":
                drop("licence_conflict")
                continue
            if r["subset:deduplicated"] != "True":
                drop("duplicate")
                continue
            if mid in lieder_ids or mid in olimpic or r["mxl"].lstrip("./") in lieder_mxl:
                drop("lieder_or_olimpic_id")
                continue
            if EXCLUDE_COMPOSERS.search(r.get("composer_name") or "") or \
                    EXCLUDE_COMPOSERS.search(r.get("artist_name") or ""):
                drop("benchmark_composer")
                continue
            if _norm(r.get("title") or "") in lieder_titles or _norm(r.get("song_name") or "") in lieder_titles:
                drop("lieder_title")
                continue
            if EXCLUDE_GENRES.search(r.get("genres") or ""):
                drop("genre")
                continue
            nt = int(r["n_tracks"]) if r["n_tracks"].isdigit() else 0
            if nt not in (1, 2):
                drop("tracks")
                continue
            mxl = SOURCES / "pdmx" / r["mxl"].lstrip("./")
            if not mxl.exists():
                drop("missing_mxl")
                continue
            keep.append({"id": mid, "mxl": str(mxl.relative_to(SOURCES)).replace("\\", "/"),
                         "licence": r["license"], "licence_url": r["license_url"], "n_tracks": nt,
                         "tracks": r.get("tracks"), "n_notes": r.get("n_notes")})
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    with open(POOL_DIR / "pdmx_pool.jsonl", "w", encoding="utf-8") as f:
        for k in keep:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    info = {"kept": len(keep), "dropped": why}
    with open(POOL_DIR / "pdmx_pool_info.json", "w") as f:
        json.dump(info, f, indent=1)
    log(json.dumps(info))
    return keep


def _norm(t):
    return re.sub(r"[^a-z0-9]+", "", t.lower().replace("_", " "))[:40]


_POOL = None


def pool():
    global _POOL
    if _POOL is None:
        with open(POOL_DIR / "pdmx_pool.jsonl", encoding="utf-8") as f:
            _POOL = [json.loads(x) for x in f]
    return _POOL


_EXCL = None


def excluded():
    """PDMX ids contam.py found in (or too close to) a real benchmark piece."""
    global _EXCL
    if _EXCL is None:
        import contam
        _EXCL = contam.excluded_ids()
    return _EXCL


def pick_music(stratum, seed, val):
    """(mei, source) for a job: PDMX excerpt or generated score."""
    import corpus
    import scoregen
    rng = random.Random(seed)
    if rng.random() < P_PDMX[stratum]:
        pl = pool()
        # val draws from the last 5 % of the pool, train from the rest
        cut = int(len(pl) * 0.95)
        excl = excluded()
        for _ in range(6):
            k = rng.randrange(cut, len(pl)) if val else rng.randrange(cut)
            it = pl[k]
            if it["id"] in excl:
                continue        # shares music with a real benchmark piece (contam.py)
            if str(it.get("n_notes") or "0").isdigit() and int(it["n_notes"]) > 12000:
                continue        # huge scores: slow to parse, one excerpt of them is enough elsewhere
            try:
                mei, meta = corpus.excerpt_file(str(SOURCES / it["mxl"]), rng)
            except Exception:  # noqa: BLE001 - an unusable score: another one
                continue
            return mei, {"kind": "pdmx", "id": it["id"], "licence": it["licence"], "dataset": "PDMX (CC-BY-4.0)",
                         "layout": meta.get("layout"), "bars": meta.get("bars"), "seed": seed}
    mei, meta = scoregen.generate(seed)
    return mei, {"kind": "gen", "seed": seed, "style": meta["style"], "licence": "generated"}


# ---------------------------------------------------------------- engraving options
def wide_options(rng, n_staves, font, oldstyle=False):
    """render.random_options with wider variation; oldstyle: the proportions
    of 19th-century plates (thin staff lines and stems, heavier beams look)."""
    import render
    o, extra = render.random_options(rng, n_staves, font)
    if rng.random() < 0.5:
        o["spacingLinear"] = rng.uniform(0.1, 0.5)
        o["spacingNonLinear"] = rng.uniform(0.4, 0.8)
    if rng.random() < 0.3:
        o["staffLineWidth"] = rng.choice([rng.uniform(0.06, 0.12), rng.uniform(0.25, 0.35)])
    if rng.random() < 0.3:
        o["stemWidth"] = rng.choice([rng.uniform(0.08, 0.14), rng.uniform(0.3, 0.45)])
    if rng.random() < 0.2:
        o["justifyVertically"] = True
    if oldstyle:
        o["staffLineWidth"] = rng.uniform(0.06, 0.16)
        o["stemWidth"] = rng.uniform(0.08, 0.2)
        o["ledgerLineThickness"] = rng.uniform(0.1, 0.25)
        o["barLineWidth"] = rng.uniform(0.15, 0.35)
        o["beamMaxSlope"] = rng.randint(10, 30)
    return o, extra


# ---------------------------------------------------------------- pages (camera)
def render_pages(mei, rng, font, max_pages=2, oldstyle=False):
    """Like render.render_score, but yields whole pages: (ctx) with the page
    raster, its mask, the parsed page and what build_gt needs."""
    import numpy as np
    import verovio
    from lxml import etree
    import meisem
    import render
    sem = meisem.parse(mei)
    n_staves = max([n["staff"] for n in sem["notes"]] + [n["staff"] for n in sem["rests"]] + [1])
    opts, extra = wide_options(rng, n_staves, font, oldstyle)
    tk = verovio.toolkit()
    tk.setOptions(opts)
    if not tk.loadData(mei):
        raise RuntimeError("verovio could not load the MEI")
    problems = meisem.verify(tk, sem)
    grace_ids = {n["id"] for n in sem["notes"] if n["grace"]} | \
                {n["chord"] for n in sem["notes"] if n["grace"] and n["chord"]}
    sem["ottava_shift"] = meisem.ottava_shift(sem)
    base = {"sem": sem, "n_staves": n_staves, "opts": opts, "extra": extra, "problems": problems,
            "notes_by_id": {n["id"]: n for n in sem["notes"]}, "rests_by_id": {r["id"]: r for r in sem["rests"]},
            "meas_by_id": {m["id"]: m for m in sem["measures"]}}
    fonts = extra["text_files"] + render.SMUFL_TEXT
    serif = extra["text_font"]
    n_pages = tk.getPageCount()
    for p in range(1, min(n_pages, max_pages) + 1):
        page = render.Page(tk.renderToSVG(p), opts["font"], opts)
        page.parse(grace_ids)
        gray, mask, tboxes = render.render_page_images(page, etree.tostring(page.root), fonts, serif)
        for i, t in enumerate(page.texts):
            t["box"] = tboxes.get(i)
        sysd = [render._system_dicts(page, sy) for sy in page.systems]
        ok = [i for i, s in enumerate(sysd) if len(s) == n_staves and all(len(st["ys"]) == 5 for st in s)]
        yield dict(base, page=page, gray=gray, mask=mask, sysd=sysd, ok=ok, p=p, n_pages=n_pages,
                   rng_np=np.random.default_rng(rng.randrange(1 << 30)))


def page_gt(ctx, j, rng):
    """Truth of system j in page coordinates (an identity cut)."""
    import render
    H, W = ctx["gray"].shape
    sd = ctx["sysd"][j]
    cut = render.Cut(0, W, H, [(0, H, 0)] * len(sd), sd)
    layout = render.layout_for([sd], len(sd), rng, jitter=False)
    return render.build_gt(ctx["page"], j, cut, layout, sd, ctx["sem"], ctx["notes_by_id"], ctx["rests_by_id"],
                           ctx["meas_by_id"], ctx["opts"], ctx["extra"])


def _photo_plan(mei, rng, font):
    """(page context, region) of each photo to take of a score: the whole
    page on the table (20 %) or close-ups of 1-3 consecutive systems (up to
    three per page, each with its own camera)."""
    for ctx in render_pages(mei, rng, font, max_pages=1):
        ok = ctx["ok"]
        if not ok:
            continue
        H0 = ctx["gray"].shape[0]
        if rng.random() < 0.2:
            yield ctx, None
            continue
        free = list(ok)
        for _ in range(3):
            if not free:
                break
            k = min(len(free), rng.choice([1, 1, 1, 2, 2, 3]))
            a = rng.randrange(0, len(free) - k + 1)
            run = free[a:a + k]
            if run[-1] - run[0] != k - 1:      # not consecutive on the page
                run = run[:1]
            free = [j for j in free if j not in run and abs(j - run[0]) > 0 and abs(j - run[-1]) > 0]
            sd0, sd1 = ctx["sysd"][run[0]], ctx["sysd"][run[-1]]
            y0 = max(0.0, sd0[0]["top"] - rng.uniform(5, 13) * 20)
            y1 = min(float(H0), sd1[-1]["bot"] + rng.uniform(5, 12) * 20)
            yield ctx, (y0, y1)


WASH_MAX = 0.3      # most of a line's staff-line pixels may be whitened away (see washed_staff)


def washed_staff(img, mask):
    """The fraction of the pixels that are staff line and nothing else whose
    grey is >= 250: staff lines the page step whitened away (faint, blurred
    lines under grainy paper). None if the line has under 200 such pixels.
    Camera-GrandStaff's staff lines always survive the same page step
    (domain_stats: line depth >= 0.18 on 149 of 150 crops)."""
    import numpy as np
    import taxonomy
    only = mask == (1 << taxonomy.MASK_BITS["staff_line"])
    if only.sum() < 200:
        return None
    return float(np.mean(img[only] >= 250))


def _visible_rows(mapx, mapy, W0, H0):
    """The page rows the photo shows across the page's middle (True per row)."""
    import cv2
    import numpy as np
    sel = (mapx > 0.3 * W0) & (mapx < 0.7 * W0) & (mapy >= 0) & (mapy <= H0 - 1)
    rows = np.zeros(H0, np.uint8)
    rows[np.clip(mapy[sel].astype(np.int64), 0, H0 - 1)] = 1
    rows = cv2.dilate(rows.reshape(-1, 1), np.ones((9, 1), np.uint8)).ravel()   # photo pixels > page pixels apart
    return rows.astype(bool)


def camera_samples(mei, rng, font, source, log=None):
    """Samples (img, mask, gt) of one score photographed page by page."""
    import numpy as np
    import camera
    import warpgt
    out, fails = [], {}

    def fail(k):
        fails[k] = fails.get(k, 0) + 1
    for ctx, region in _photo_plan(mei, rng, font):
        nrng = ctx["rng_np"]
        try:
            ph, mapx, mapy, info = camera.photo(ctx["gray"], nrng, region=region)
        except ValueError:
            fail("photo_canvas")
            continue
        cap = warpgt.run_pipeline(ph, ctx["n_staves"])
        pg = cap.page
        if not pg.boxes:
            fail("pipeline_no_system")
            continue
        MX, MY = warpgt.page_maps(cap)
        H0, W0 = ctx["gray"].shape
        seen = _visible_rows(mapx, mapy, W0, H0)

        def partial(jj):        # a true system only partly in the frame
            sd = ctx["sysd"][jj]
            a, b = int(max(0, sd[0]["top"])), int(min(H0 - 1, sd[-1]["bot"]))
            return not seen[a:b + 1].all()
        used = set()
        for k, box in enumerate(pg.boxes):
            staff_count_ok = k < len(pg.systems) and len(pg.systems[k]) == ctx["n_staves"]
            if k >= len(pg.systems) or not pg.systems[k]:
                fail("pipeline_staff_count")
                continue
            PX, PY = warpgt.crop_to_page(MX, MY, box, mapx, mapy)
            h, w = PX.shape
            # which true system: the page point under the crop's staves
            ys = [(s["top"] + s["bot"]) / 2 for s in pg.systems[k]]
            yc = int(np.clip(np.mean(ys) - box[0], 0, h - 1))
            row = PY[yc, w // 4: 3 * w // 4]
            row = row[np.isfinite(row)]
            if not staff_count_ok:
                # a system the frame cuts (its other staves outside the photo)
                # is the camera's doing; a whole system read with the wrong
                # number of staves is the page step's
                py = float(np.median(row)) + 0.5 if len(row) else None
                cut = py is not None and any(
                    ctx["sysd"][jj][0]["top"] - 2 * 20 <= py <= ctx["sysd"][jj][-1]["bot"] + 2 * 20 and partial(jj)
                    for jj in range(len(ctx["sysd"])))
                fail("partial_system_at_frame_edge" if cut else "pipeline_staff_count")
                continue
            if not len(row):
                fail("crop_off_page")
                continue
            py = float(np.median(row)) + 0.5
            j = None
            for jj in ctx["ok"]:
                sd = ctx["sysd"][jj]
                if sd[0]["top"] - 2 * 20 <= py <= sd[-1]["bot"] + 2 * 20:
                    j = jj
            if j is None or j in used:
                fail("crop_not_a_system")
                continue
            try:
                fwd = warpgt.Forward(PX, PY)
            except ValueError:
                fail("crop_maps_nothing")
                continue
            gtp = page_gt(ctx, j, rng)
            gt, st = warpgt.warp_gt(gtp, fwd, w, h)
            # every staff of the system wholly in the crop, at a sane scale
            lines = [y for s in gt["staves"] for y in s["lines"] if y is not None]
            if len(lines) != 5 * ctx["n_staves"] or min(lines) < 2 or max(lines) > h - 2:
                fail("staff_outside_crop")
                continue
            if not (16.0 <= st["S"] <= 24.5):
                fail("scale")
                continue
            if st["unconverged"]:
                fail("map_unconverged")
                continue
            used.add(j)
            img = pg.img[box[0]:box[1], box[2]:box[3]]
            mask = warpgt.warp_mask(ctx["mask"], PX, PY)
            wash = washed_staff(img, mask)
            if wash is not None and wash > WASH_MAX:
                fail("staff_lines_washed_out")
                continue
            gt["layout"] = {"n_staves": ctx["n_staves"], "S": st["S"],
                            "gaps": [round((gt["staves"][i + 1]["lines"][0] - gt["staves"][i]["lines"][4]) / st["S"], 3)
                                     for i in range(ctx["n_staves"] - 1)],
                            "tops": [s["lines"][0] for s in gt["staves"]],
                            "cut": {"kind": "page_pipeline", "box": [int(v) for v in box]}}
            gt["interline"] = st["S"]
            gt["source"] = dict(source, page=ctx["p"], system=j, n_systems_page=len(ctx["sysd"]),
                                n_pages=ctx["n_pages"])
            gt["degraded"] = {"kind": "camera", "photo": info,
                              "pipeline": {"angle": pg.angle, "scale": round(float(pg.scale), 4),
                                           "curl_warp": cap.warp is not None,
                                           "interline": None if pg.interline is None else round(pg.interline, 2)},
                              "residual": {"bow": st["bow"], "tilt": st["tilt"]}}
            gt["loader_mix"] = LOADER_MIX_DONE
            gt["checks"] = {"verovio_mismatch": ctx["problems"][:20], "unknown_svg": dict(ctx["page"].unknown)}
            out.append((img, mask, gt))
    return out, fails


# ---------------------------------------------------------------- line strata
def line_samples(mei, rng, font, source, stratum):
    import numpy as np
    import render
    import oldprint
    oldstyle = stratum == "oldprint"
    n_staves = None
    import meisem
    sem = meisem.parse(mei)
    n_staves = max([n["staff"] for n in sem["notes"]] + [n["staff"] for n in sem["rests"]] + [1])
    opts = wide_options(rng, n_staves, font, oldstyle)
    samples = render.render_score(mei, rng, font=font, source=source, check=False, opts=opts, max_pages=1)
    out = []
    for s in samples:
        img, mask, gt = s.img, s.mask, s.gt
        if stratum == "oldprint":
            drng = np.random.default_rng(rng.randrange(1 << 30))
            img, recipe = oldprint.oldprint(img, drng, mask)
            gt["degraded"] = {"kind": "oldprint", "recipe": recipe}
            gt["loader_mix"] = LOADER_MIX_DONE
        out.append((img, mask, gt))
    return out, {}


_REDEG = None


def redeg_order():
    """train/'s sample names in a fixed shuffled order."""
    global _REDEG
    if _REDEG is None:
        lo, hi = 0, 1 << 22          # samples are 000000 .. N-1: N by bisection
        while lo < hi:
            mid = (lo + hi) // 2
            if (TRAIN_V1 / f"{mid:06d}.json").exists():
                lo = mid + 1
            else:
                hi = mid
        order = list(range(lo))
        random.Random(20261228).shuffle(order)
        _REDEG = [f"{k:06d}" for k in order]
    return _REDEG


def redeg_samples(i, seed):
    """oldprint job i >= REDEG_BASE: REDEG_PER_JOB lines of train/ (generated
    music only) through oldprint.py; truth and mask unchanged (same grid)."""
    import cv2
    import numpy as np
    import oldprint
    names = redeg_order()
    k0 = (i - REDEG_BASE) * REDEG_PER_JOB
    out, fails = [], {}
    for k, name in enumerate(names[k0:k0 + REDEG_PER_JOB]):
        stem = TRAIN_V1 / name
        try:
            with open(str(stem) + ".json", encoding="utf-8") as f:
                gt = json.load(f)
        except (OSError, ValueError):
            fails["redeg_missing"] = fails.get("redeg_missing", 0) + 1
            continue
        if source_kind(gt) != "gen":
            fails["redeg_not_generated"] = fails.get("redeg_not_generated", 0) + 1
            continue
        img = cv2.imread(str(stem) + ".png", cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(stem) + ".mask.png", cv2.IMREAD_UNCHANGED)
        if img is None or mask is None or mask.dtype != np.uint16:
            fails["redeg_missing"] = fails.get("redeg_missing", 0) + 1
            continue
        drng = np.random.default_rng(seed * 64 + k)
        img, recipe = oldprint.oldprint(img, drng, mask)
        gt["source"] = dict(gt["source"], licence="generated", rendered_for="train", train_id=name)
        gt["degraded"] = {"kind": "oldprint", "recipe": recipe, "from": "train/" + name}
        gt["loader_mix"] = LOADER_MIX_DONE
        gt.setdefault("checks", {})
        out.append((img, mask, gt))
    return out, fails


def mscore_ids():
    """train_v3/mscore's sample names in manifest order."""
    p = MSCORE / "manifest.jsonl"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(x)["id"] for x in f if x.strip()]


def redeg_ms_samples(i, seed):
    """oldprint job i >= REDEG_MS_BASE: REDEG_PER_JOB MuseScore lines through
    oldprint.py; truth, mask and licence unchanged."""
    import cv2
    import numpy as np
    import oldprint
    k0 = (i - REDEG_MS_BASE) * REDEG_PER_JOB
    out, fails = [], {}
    for k, name in enumerate(mscore_ids()[k0:k0 + REDEG_PER_JOB]):
        stem = MSCORE / name
        img = cv2.imread(str(stem) + ".png", cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(stem) + ".mask.png", cv2.IMREAD_UNCHANGED)
        try:
            with open(str(stem) + ".json", encoding="utf-8") as f:
                gt = json.load(f)
        except (OSError, ValueError):
            gt = None
        if gt is None or img is None or mask is None or mask.dtype != np.uint16:
            fails["redeg_missing"] = fails.get("redeg_missing", 0) + 1
            continue
        drng = np.random.default_rng(seed * 64 + k)
        img, recipe = oldprint.oldprint(img, drng, mask)
        gt["degraded"] = {"kind": "oldprint", "recipe": recipe, "from": "train_v3/mscore/" + name}
        gt["loader_mix"] = LOADER_MIX_DONE
        out.append((img, mask, gt))
    return out, fails


# ---------------------------------------------------------------- jobs
def job_seed(stratum, i, val):
    k = STRATA.index(stratum)
    return (SEED_VAL + 100_000 * k + i) if val else (SEED_TRAIN + 1_000_000 * k + i)


def work(spec):
    import cv2
    import checks
    import render
    t0 = time.time()
    stratum, i, val = spec["stratum"], spec["i"], spec["val"]
    seed = job_seed(stratum, i, val)
    rng = random.Random(seed)
    font = render.FONTS[(i * 7 + STRATA.index(stratum)) % len(render.FONTS)]
    res = {"spec": spec, "samples": [], "fails": {}, "error": None}
    try:
        if stratum == "oldprint" and i >= REDEG_MS_BASE:
            samples, fails = redeg_ms_samples(i, seed)
            res["fails"] = fails
            mei = None
        elif stratum == "oldprint" and i >= REDEG_BASE:
            samples, fails = redeg_samples(i, seed)
            res["fails"] = fails
            mei = None
        else:
            mei, source = pick_music(stratum, seed, val)
        if mei is None:
            pass
        elif stratum == "camera":
            samples, fails = camera_samples(mei, rng, font, source)
        else:
            samples, fails = line_samples(mei, rng, font, source, stratum)
        if mei is not None:
            res["fails"] = fails
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["tb"] = traceback.format_exc()[-1500:]
        res["dt"] = time.time() - t0
        return res
    tmp = Path(spec["out"]) / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    # at most max_lines lines per score (variety), chosen at random
    order = list(range(len(samples)))
    rng.shuffle(order)
    for k in order[:spec.get("max_lines", 3)]:
        img, mask, gt = samples[k]
        if source_kind(gt) == "pdmx_pdf":       # MuseScore lines: checked by mscore.py
            stats, probs = {}, []
        else:
            stats, probs = checks.check(img, mask, gt)
        if any(p.startswith("spelling") for p in probs):
            res["fails"]["spelling"] = res["fails"].get("spelling", 0) + 1
            continue
        if source_kind(gt) == "pdmx" and any("voice sums" in p for p in probs):
            res["fails"]["voice_sums"] = res["fails"].get("voice_sums", 0) + 1
            continue
        gt.setdefault("checks", {})["problems"] = probs[:50]
        gt["checks"]["stats"] = {k_: v for k_, v in stats.items() if k_ in ("staff_line_err", "stem_err",
                                                                              "head_fill", "head_in", "pos_ok")}
        gt["degraded"] = dict(gt.get("degraded") or {"kind": "clean"}, seed=seed, stratum=stratum)
        stem = tmp / f"{seed}_{k}"
        cv2.imwrite(str(stem) + ".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        cv2.imwrite(str(stem) + ".mask.png", mask, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        with open(str(stem) + ".json", "w", encoding="utf-8") as f:
            json.dump(gt, f, separators=(",", ":"), ensure_ascii=False)
        rec = {"stem": str(stem), "stratum": stratum, "job": i, "seed": seed, "font": gt["render"]["font"],
               "source": gt["source"].get("kind"), "licence": gt["source"].get("licence"),
               "pdmx_id": gt["source"].get("id"), "n_staves": gt["layout"]["n_staves"], "size": gt["size"],
               "notes": len(gt["notes"]), "problems": len(probs),
               "staff_line_err": (stats.get("staff_line_err") or {}).get("max"),
               "recipe": _recipe_summary(gt["degraded"])}
        res["samples"].append(rec)
    res["dt"] = time.time() - t0
    return res


def source_kind(gt):
    return (gt.get("source") or {}).get("kind")


def _recipe_summary(d):
    if d.get("kind") == "camera":
        ph = d.get("photo", {})
        return {"kind": "camera", "profile": ph.get("profile"), "S_photo": ph.get("S"), "tilt": ph.get("tilt"),
                "blur": ph.get("blur"), "jpeg": ph.get("jpeg"), "residual": d.get("residual")}
    if d.get("kind") == "oldprint":
        r = d.get("recipe", {})
        return {"kind": "oldprint", "from": d.get("from"),
                **{k: r.get(k) for k in ("S_native", "binarized", "plate", "through", "paper", "ink")}}
    return {"kind": d.get("kind")}


def build(stratum, start, count, workers, val=False, max_lines=3, log=print, deadline=None, stop_lines=None):
    """Jobs start .. start+count-1 of a stratum (those not done yet). Stops
    early at `deadline` (time.time()) or after `stop_lines` lines; jobs cut
    short are not recorded and run again next time."""
    import multiprocessing as mp
    out = ROOT / ("val" if val else "") / stratum
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "manifest.jsonl"
    done_jobs, nid = set(), 0
    if man_path.exists():
        with open(man_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done_jobs.add(r["job"])
                nid = max(nid, int(r["id"]) + 1)
    # jobs that produced nothing are listed too, so a resume skips them
    tried_path = out / "jobs_done.txt"
    if tried_path.exists():
        done_jobs |= {int(x) for x in tried_path.read_text().split()}
    specs = [{"stratum": stratum, "i": i, "val": val, "out": str(out), "max_lines": max_lines}
             for i in range(start, start + count) if i not in done_jobs]
    log(f"{stratum}{' (val)' if val else ''}: {len(specs)} jobs to run ({count - len(specs)} done), next id {nid}")
    fails, n_err, t0, lines = {}, 0, time.time(), 0
    man = open(man_path, "a", encoding="utf-8")
    tried = open(tried_path, "a")
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=25) as pool:
        for k, res in enumerate(pool.imap_unordered(work, specs, chunksize=1)):
            if res.get("error"):
                n_err += 1
                if n_err <= 10:
                    log(f"error job {res['spec']['i']}: {res['error']}\n{res.get('tb', '')}")
            for kk, v in (res.get("fails") or {}).items():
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
            if (k + 1) % 20 == 0:
                el = time.time() - t0
                log(f"{stratum}: {k + 1}/{len(specs)} jobs, {lines} lines, {n_err} errors, "
                    f"{lines / max(1e-6, el):.2f} lines/s, fails {fails}")
            if (deadline is not None and time.time() > deadline) or (stop_lines is not None and lines >= stop_lines):
                break           # leaving the pool's block terminates the workers
    man.close()
    tried.close()
    shutil.rmtree(out / "_tmp", ignore_errors=True)
    info = {"stratum": stratum, "val": val, "start": start, "count": count, "jobs": len(specs), "lines": lines,
            "errors": n_err, "fails": fails, "seconds": round(time.time() - t0, 1), "workers": workers,
            "end": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(out / "chunks.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(info) + "\n")
    log(json.dumps(info))
    return info


# ---------------------------------------------------------------- cycles
# lines wanted per (stratum, val); a cycle fills the val sets first, then
# gives its time to the train stratum furthest from its target
TARGETS = {("camera", True): 300, ("oldprint", True): 200, ("engrave", True): 200,
           ("camera", False): 20000, ("oldprint", False): 8000, ("engrave", False): 8000}
FLOOR = 5000        # every train stratum gets this many first (the r3 trainer's full share)


def _state(stratum, val):
    """(lines, next rendered job, re-degraded train/ lines, next re-degrade
    job); MuseScore re-degrades count in lines only (see _state_ms)."""
    jobs = _jobs(stratum, val)
    n = sum(1 for j in jobs["kept"])
    ren = [j for j in jobs["all"] if j < REDEG_BASE]
    re = [j for j in jobs["all"] if REDEG_BASE <= j < REDEG_MS_BASE]
    n_re = sum(1 for j in jobs["kept"] if REDEG_BASE <= j < REDEG_MS_BASE)
    return n, max(ren, default=-1) + 1, n_re, max(re, default=REDEG_BASE - 1) + 1


def _state_ms(stratum="oldprint"):
    """(MuseScore re-degraded lines, next such job) of a train stratum."""
    jobs = _jobs(stratum, False)
    ms = [j for j in jobs["all"] if j >= REDEG_MS_BASE]
    return sum(1 for j in jobs["kept"] if j >= REDEG_MS_BASE), max(ms, default=REDEG_MS_BASE - 1) + 1


def _jobs(stratum, val):
    """{"kept": job of every line in the manifest, "all": every job run}."""
    out = ROOT / ("val" if val else "") / stratum
    kept, done = [], []
    if (out / "manifest.jsonl").exists():
        with open(out / "manifest.jsonl", encoding="utf-8") as f:
            kept = [json.loads(line)["job"] for line in f if line.strip()]
    if (out / "jobs_done.txt").exists():
        done = [int(x) for x in (out / "jobs_done.txt").read_text().split()]
    return {"kept": kept, "all": kept + done}


def cycle(minutes, workers, log=print, until=None, strata=STRATA):
    """Work for `minutes` (one gated chunk; never past `until`, a unix
    time) on `strata`, where it is needed most."""
    deadline = time.time() + minutes * 60
    if until:
        deadline = min(deadline, until)
    while time.time() < deadline - 90:
        todo = [(s, True) for s in strata if _state(s, True)[0] < TARGETS[(s, True)]]
        if not todo:        # train: the floor for every stratum first, then the targets
            low = [(s, False) for s in strata if _state(s, False)[0] < FLOOR]
            todo = sorted(low or [(s, False) for s in strata if _state(s, False)[0] < TARGETS[(s, False)]],
                          key=lambda k: _state(*k)[0] / (FLOOR if low else TARGETS[k]))
        if not todo:
            log("every target reached")
            return
        s, val = todo[0]
        n, nxt, n_re, nxt_re = _state(s, val)
        if s == "oldprint" and not val and n_re < REDEG_MAX and \
                (nxt_re - REDEG_BASE + 1) * REDEG_PER_JOB <= len(redeg_order()):
            build(s, nxt_re, 600, workers, val=False, max_lines=REDEG_PER_JOB, log=log, deadline=deadline,
                  stop_lines=REDEG_MAX - n_re)
            continue
        if s == "oldprint" and not val:
            n_ms, nxt_ms = _state_ms(s)
            ready = len(mscore_ids()) // REDEG_PER_JOB - (nxt_ms - REDEG_MS_BASE)
            if n_ms < REDEG_MS_MAX and ready > 0:
                build(s, nxt_ms, min(600, ready), workers, val=False, max_lines=REDEG_PER_JOB, log=log,
                      deadline=deadline, stop_lines=REDEG_MS_MAX - n_ms)
                continue
        build(s, nxt, 600, workers, val=val, max_lines=5, log=log, deadline=deadline,
              stop_lines=TARGETS[(s, val)] - n if val else None)


# ---------------------------------------------------------------- look
def look(stratum, n, val=False, out_dir=None):
    """Truth drawn over n samples (render.overlay) + the mask in colour, side
    by side, for checking labels by eye."""
    import cv2
    import numpy as np
    import render
    d = ROOT / ("val" if val else "") / stratum
    out_dir = Path(out_dir or (ROOT / "look" / stratum))
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.name[:-5] for p in d.glob("*.json"))
    random.Random(1).shuffle(ids)
    for name in ids[:n]:
        img = cv2.imread(str(d / (name + ".png")), cv2.IMREAD_GRAYSCALE)
        m16 = cv2.imread(str(d / (name + ".mask.png")), cv2.IMREAD_UNCHANGED)
        gt = json.load(open(d / (name + ".json"), encoding="utf-8"))
        vis = render.overlay(img, gt)
        col = np.full(img.shape + (3,), 255, np.uint8)
        palette = {0: (200, 160, 0), 2: (0, 160, 255), 3: (0, 200, 0), 12: (0, 0, 255), 13: (160, 0, 160),
                   1: (255, 0, 0), 4: (200, 0, 200), 6: (0, 120, 120), 7: (120, 120, 0), 11: (128, 128, 128)}
        for b, c in palette.items():
            col[(m16 >> b) & 1 > 0] = c
        cv2.imwrite(str(out_dir / f"{name}.png"), np.vstack([vis, col]))
    return out_dir


def blur_space(photo_info):
    """A camera line's blur at its photo's most defocused spot, motion
    included, as a Gaussian sigma in staff spaces (camera.BLUR_CAP's unit).
    Lines from before info["disk"] was kept count blurry's disk only."""
    import math
    import camera
    ph = photo_info
    disk = ph.get("disk", ph.get("profile") == "blurry")
    s = camera.sigma_eq(ph["blur"][1], disk)
    ln = (ph.get("motion") or [0.0])[0]
    return math.sqrt(s * s + ln * ln / 12.0) / ph["S"]


def audit(val=False, move=False, log=print):
    """Camera lines past the blur cap (camera.BLUR_CAP, 1 % rounding slack) or
    with their staff lines whitened away (washed_staff > WASH_MAX): listed in
    <root>/_excluded/[val/]camera_blur/list.tsv and, with move, moved there
    (json first, so the loader never sees half a sample)."""
    import cv2
    import numpy as np
    import camera
    src = ROOT / ("val/camera" if val else "camera")
    dst = ROOT / "_excluded" / ("val/camera_blur" if val else "camera_blur")
    names = sorted(q.name[:-5] for q in src.glob("*.json"))
    bad, sig = [], []
    for n in names:
        gt = json.load(open(src / f"{n}.json", encoding="utf-8"))
        b = blur_space(gt["degraded"]["photo"])
        sig.append(b)
        img = cv2.imdecode(np.fromfile(str(src / f"{n}.png"), np.uint8), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imdecode(np.fromfile(str(src / f"{n}.mask.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        w = washed_staff(img, mask)
        why = [r for r, c in (("blur", b > camera.BLUR_CAP * 1.01), ("washed", w is not None and w > WASH_MAX)) if c]
        if why:
            bad.append((n, "+".join(why), round(b, 3), None if w is None else round(w, 3),
                        gt["degraded"]["photo"].get("profile")))
    q = np.percentile(sig, [10, 50, 90, 99, 100]).round(3) if sig else []
    log(f"{src}: {len(names)} lines, blur (spaces) p10/50/90/99/max {list(q)}; past the cap or washed out: {len(bad)}")
    if move and bad:
        dst.mkdir(parents=True, exist_ok=True)
        new = not (dst / "list.tsv").exists()
        with open(dst / "list.tsv", "a", encoding="utf-8") as f:
            if new:
                f.write("id\treason\tblur_space\twashed\tprofile\n")
            for n, why, b, w, prof in bad:
                for ext in (".json", ".png", ".mask.png"):
                    shutil.move(str(src / f"{n}{ext}"), str(dst / f"{n}{ext}"))
                f.write(f"{n}\t{why}\t{b}\t{w}\t{prof}\n")
        log(f"moved {len(bad)} to {dst}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pool", "build", "look", "cycle", "audit"])
    ap.add_argument("--move", action="store_true", help="audit: move the lines it lists")
    ap.add_argument("--minutes", type=float, default=28)
    ap.add_argument("--until", type=float, default=None, help="unix time no cycle runs past")
    ap.add_argument("stratum", nargs="?", choices=STRATA)
    ap.add_argument("n", nargs="?", type=int, default=12)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--val", action="store_true")
    ap.add_argument("--max-lines", type=int, default=None, help="lines kept per score (default 5)")
    ap.add_argument("--strata", default=",".join(STRATA), help="cycle: the strata this lane works on")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    def log(m):
        print(time.strftime("%H:%M:%S"), m, flush=True)
    if a.what == "pool":
        build_pool(log)
    elif a.what == "build":
        ml = a.max_lines or 5
        build(a.stratum, a.start, a.count, a.workers, val=a.val, max_lines=ml, log=log)
    elif a.what == "cycle":
        strata = tuple(x for x in a.strata.split(",") if x)
        assert all(x in STRATA for x in strata), strata
        cycle(a.minutes, a.workers, log, until=a.until, strata=strata)
    elif a.what == "audit":
        audit(val=a.val, move=a.move, log=log)
    else:
        print(look(a.stratum, a.n, val=a.val))


if __name__ == "__main__":
    main()
