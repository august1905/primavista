"""Score a reader on public benchmarks of real and camera-distorted sheet music.

    python train/real_bench.py --model primavista/models/reader.safetensors --data <real_bench>

One command reads every set with the given model, scores it with each
benchmark's own metric and writes <real_bench>/results/<run>/summary.json
(plus every prediction and per-item score, so runs can be compared item by
item). `--engine audiveris|homr|oemer` reads the same images with a baseline
instead; `--engine seq --model <seq.safetensors> [--beam N]` with the sequence
reader (primavista/seq); `--report` merges all runs into results/scorecard.md.

<real_bench> (or $PRIMAVISTA_DATA/real_bench) holds:
  downloads/   the archives as downloaded (data/MANIFEST.md lists sources)
  data/        unpacked sets with an index.jsonl each (train/realbench_prep.py)
  tools/       scorer code and venvs: olimpic-icdar24 + venv-olimpic (LMX, TEDn),
               efficient-musicdiff + venv-musicdiff (OMR-NED), venv-homr, venv-oemer
  results/     one folder per run

Sets and protocols (each set read the way its benchmark is defined):
  olimpic_test   OLiMPiC 1.0 scanned test: 1,493 real IMSLP piano systems.
                 Each system read alone (no key or meter carried from the system
                 before: the benchmark scores systems independently).
                 Metrics: SER on LMX (OLiMPiC's linearizer; the reading is first
                 normalised to one part / two staves / MuseScore voice numbers,
                 train/realbench_convert.py); TEDn (flavor lmx) on a sample
                 (--tedn N, slow); note F1.
  olimpic_dev    the same for the 1,438 dev systems (for error analysis)
  grandstaff, camera_grandstaff
                 GrandStaff test (Verovio renders) and its camera-distorted copy,
                 a seeded sample (--limit, default 500 of 7,661). Systems read
                 alone. SER on GrandStaff-LMX truth (as Zeus is scored), note F1.
  polish         112 historical Polish piano pages (Transcoda's cleaned copy):
                 whole pages through the page pipeline (the CLI path), systems of
                 a page read in order with key and meter carried (as the CLI
                 reads any page). OMR-NED (Legato's pinned musicdiff fork) against
                 the **kern truth (Transcoda's protocol) and against the MusicXML
                 truth; note F1.
  lieder_camera, lieder_rendered, quartets_camera, quartets_rendered, imslp_piano
                 Legato's page-level sets (Hugging Face guang-yang/..., gated,
                 evaluation only; `--sets legato` runs the camera ones): OpenScore
                 Lieder (64 pages, piano staves only) and String Quartets (252 pages,
                 four one-staff parts), camera scans and MuseScore renders; IMSLP
                 Piano Scores (32 pages, truth held back by its leaderboard: a
                 submission file is written instead of a score). Whole pages through
                 the page pipeline with the ensemble's staves per system as the hint
                 (--staves on the CLI). OMR-NED as Legato's scripts/compute_OMR-NED.py
                 (musicdiff --ml_training_evaluation on each prediction/truth pair),
                 note F1.

Every system image goes through the page pipeline first (pages.prepare_page on
the image with white margins added), which rescales it to ~20 px staff
spacing, straightens it and crops the system as the reader expects.
Failures (no staff, no system, exception) are kept and score as empty readings.
"""
import argparse
import datetime
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from primavista.threads import cap_blas  # noqa: E402

cap_blas()                   # before NumPy loads: one BLAS thread, not a buffer per core

SETS = {
    "olimpic_test": {"index": "olimpic_scanned", "split": "test", "kind": "system", "limit": 0,
                     "scorers": ("lmx", "notes")},
    "olimpic_dev": {"index": "olimpic_scanned", "split": "dev", "kind": "system", "limit": 0,
                    "scorers": ("lmx", "notes")},
    "grandstaff": {"index": "grandstaff", "split": "test", "kind": "system", "limit": 500,
                   "scorers": ("lmx", "notes")},
    "camera_grandstaff": {"index": "camera_grandstaff", "split": "test", "kind": "system", "limit": 500,
                          "scorers": ("lmx", "notes")},
    "polish": {"index": "polish", "split": "test", "kind": "page", "limit": 0,
               "scorers": ("omrned", "notes")},
    # Legato's page-level sets (OMR-NED against the MusicXML truth, its musicdiff protocol)
    "lieder_camera": {"index": "lieder", "split": "test", "kind": "page", "limit": 0, "staves": 2,
                      "scorers": ("omrned", "notes")},
    "lieder_rendered": {"index": "lieder", "split": "test", "kind": "page", "limit": 0, "staves": 2,
                        "image_key": "image_rendered", "scorers": ("omrned", "notes")},
    "quartets_camera": {"index": "string_quartets", "split": "test", "kind": "page", "limit": 0, "staves": 4,
                        "scorers": ("omrned", "notes")},
    "quartets_rendered": {"index": "string_quartets", "split": "test", "kind": "page", "limit": 0, "staves": 4,
                          "image_key": "image_rendered", "scorers": ("omrned", "notes")},
    # truth held back: scored only by its public leaderboard; we write the submission file
    "imslp_piano": {"index": "imslp_piano", "split": "test", "kind": "page", "limit": 0, "staves": 2,
                    "scorers": ("submission",)},
}
LEGATO_SETS = "lieder_camera,quartets_camera,imslp_piano"
DEFAULT_SETS = "olimpic_test,grandstaff,camera_grandstaff,polish"

# published numbers on the same sets, lower is better (sources in data/MANIFEST.md)
PUBLISHED = {
    "olimpic_test": [
        ("U-MusT multitask (arXiv 2505.12863)", "SER", 13.67),
        ("Zeus, reproduced by U-MusT", "SER", 14.45),
        ("Zeus, augmented (OLiMPiC paper, ICDAR 2024, Table 3)", "SER", 17.72),
        ("Zeus, augmented (OLiMPiC paper, Table 3)", "TEDn lmx", 14.85),
        ("Zeus, augmented (OLiMPiC paper, Table 3)", "TEDn full", 18.40),
    ],
    "grandstaff": [("Zeus on GrandStaff-LMX (OLiMPiC paper, Table 3)", "SER", 1.78),
                   ("Zeus on GrandStaff-LMX (OLiMPiC paper, Table 3)", "TEDn lmx", 1.56)],
    "camera_grandstaff": [("Zeus on Camera-GrandStaff-LMX (OLiMPiC paper, Table 3)", "SER", 1.99),
                          ("Zeus on Camera-GrandStaff-LMX (OLiMPiC paper, Table 3)", "TEDn lmx", 1.73)],
    # Legato 2 README (github guang-yng/legato @052c3b9), same musicdiff fork and versions
    "lieder_camera": [("Legato 2", "OMR-NED", 38.3), ("LEGATO", "OMR-NED", 49.0),
                      ("Audiveris 5.11 at 300 dpi", "OMR-NED", 52.0), ("Gemini 3.1 Pro", "OMR-NED", 87.2)],
    "lieder_rendered": [("Legato 2", "OMR-NED", 27.7), ("LEGATO", "OMR-NED", 34.4),
                        ("Audiveris 5.11 at 300 dpi", "OMR-NED", 29.5), ("Gemini 3.1 Pro", "OMR-NED", 86.7)],
    "quartets_camera": [("Legato 2", "OMR-NED", 31.6), ("LEGATO", "OMR-NED", 58.3),
                        ("Audiveris 5.11 at 300 dpi", "OMR-NED", 70.6), ("Gemini 3.1 Pro", "OMR-NED", 94.8)],
    "quartets_rendered": [("Legato 2", "OMR-NED", 17.1), ("LEGATO", "OMR-NED", 32.6),
                          ("Audiveris 5.11 at 300 dpi", "OMR-NED", 37.8), ("Gemini 3.1 Pro", "OMR-NED", 93.5)],
    "imslp_piano": [("Legato 2", "OMR-NED", 36.6), ("LEGATO", "OMR-NED", 43.8),
                    ("Audiveris 5.11 at 300 dpi", "OMR-NED", 66.1), ("Gemini 3.1 Pro", "OMR-NED", 89.1),
                    # its public leaderboard (results.csv @9c745e7): unpublished, unverified submissions
                    ("leaderboard best: copista-2-preview2", "OMR-NED", 6.01),
                    ("leaderboard: Tanin 1.6", "OMR-NED", 11.17),
                    ("leaderboard: cs2omr with test-time scaling", "OMR-NED", 12.40),
                    ("leaderboard: homr (third-party submission)", "OMR-NED", 90.50)],
    "polish": [("Transcoda-Base + FCMAE (arXiv 2605.10835)", "OMR-NED", 60.7),
               ("Transcoda 59M, beam 3", "OMR-NED", 63.97),
               ("SMT++", "OMR-NED", 80.16),
               ("Legato (v1)", "OMR-NED", 86.73)],
}

# how far the published rows compare with ours
NOTES = {
    "olimpic_test": "Published rows: end-to-end models trained on OLiMPiC's own (synthetic) training split. "
                    "Primavista was not trained on it; check each baseline's training data before comparing.",
    "grandstaff": "Published rows: models trained on GrandStaff's own training split (in-domain renders). "
                  "Primavista was not trained on it; some open baselines may have been.",
    "camera_grandstaff": "Published rows: models trained on GrandStaff with the same camera-style distortions.",
    "lieder_camera": "Pages of songs with the voice staff masked: piano only, two staves. Published rows: "
                     "Legato 2's README, scored the same way (pinned musicdiff fork, whole pages). Dataset "
                     "v1.2, as in that README. Cross-check: musicdiff's own folder mode "
                     "(--ml_training_evaluation, what Legato's compute_OMR-NED.py runs) gives the same "
                     "pooled score as this harness for the same predictions (0.28570 vs 28.569).",
    "lieder_rendered": "The same pages rendered by MuseScore.",
    "quartets_camera": "Four one-staff parts per system (violins, viola in alto clef, cello). Primavista "
                       "writes one part with four staves; part names, instruments and staff groups count "
                       "as errors.",
    "quartets_rendered": "The same pages rendered by MuseScore.",
    "imslp_piano": "No truth is public: the set is scored only by submitting to its leaderboard "
                   "(Hugging Face guang-yang/IMSLP-Piano-Scores-leaderboard-results). Each run writes the "
                   "submission file; reading times below.",
    "polish": "Published rows: end-to-end page models, as their papers report them. Any MusicXML reader pays "
              "~10 points for the MusicXML-to-kern conversion (scorer checks below); compare those rows with care.",
}


def default_root():
    env = os.environ.get("PRIMAVISTA_REAL_BENCH")
    if env:
        return env
    d = os.environ.get("PRIMAVISTA_DATA")
    return os.path.join(d, "real_bench") if d else None


def venv_python(tools, name):
    for sub in ("Scripts/python.exe", "bin/python"):
        p = os.path.join(tools, name, sub)
        if os.path.isfile(p):
            return p
    return None


def load_items(root, set_name, limit, seed):
    spec = SETS[set_name]
    idx = os.path.join(root, "data", spec["index"], "index.jsonl")
    if not os.path.isfile(idx):
        raise SystemExit(f"{idx} missing: run train/realbench_prep.py --root {root} first")
    with open(idx, encoding="utf-8") as f:
        items = [json.loads(x) for x in f if x.strip()]
    items = [x for x in items if x.get("split", "test") == spec["split"]]
    if spec.get("image_key"):
        items = [dict(x, image=x[spec["image_key"]]) for x in items if x.get(spec["image_key"])]
    lim = spec["limit"] if limit is None else limit
    if lim and lim < len(items):
        rng = random.Random(seed)
        keep = set(rng.sample(range(len(items)), lim))
        items = [x for i, x in enumerate(items) if i in keep]
    return items


# ============================================================ engines (one item -> one MusicXML)
_MODEL = None


def _primavista_model(model_path, threads):
    global _MODEL
    if _MODEL is None:
        import torch
        from primavista import net
        _MODEL = net.load(model_path, threads=threads)
        torch.set_num_threads(threads)
    return _MODEL


def pad_white(gray, fy=0.6, fx=0.05):
    """The system image with white margins, so the page pipeline finds the
    staves and can crop the margins the reader expects around them."""
    import numpy as np
    H, W = gray.shape
    py, px = int(fy * H), int(fx * W)
    out = np.full((H + 2 * py, W + 2 * px), 255, np.uint8)
    out[py:py + H, px:px + W] = gray
    return out


def read_system_image(gray, model, log=None):
    """One system image (any scale) -> (SystemResult, info). The page pipeline
    finds, scales and crops the system; if it finds several (e.g. part of the
    voice staff above a piano system), the one nearest the image centre is
    read, and of a system of more than two staves (the voice joined to the
    piano by the start barline) the piano's two (pages.central_system).
    Systems are read alone (state = {})."""
    from primavista import pages, reader
    padded = pad_white(gray)
    page = pages.prepare_page(pages.PageSource("system", padded), 2)
    crops = page.crops()
    info = {"crops": len(crops), "interline": None if page.interline is None else round(page.interline, 2)}
    if not crops:
        raise ValueError("no system found")
    res, _, tm = reader.read_array(pages.central_system(page, 2)[0], model, state={}, log=log)
    info["timing"] = {a: round(b, 3) for a, b in tm.items()}
    return res, info


def run_primavista_item(job):
    """Worker: read one item with Primavista, write its MusicXML."""
    item, kind, out_xml, model_path, threads, staves = job
    if os.environ.get("PRIMAVISTA_NETCACHE"):        # rule-change runs: the network's output from disk
        import netcache
        netcache.install(os.environ["PRIMAVISTA_NETCACHE"])
    t0, c0 = time.perf_counter(), time.process_time()
    rec = {"id": item["id"], "ok": False}
    try:
        model = _primavista_model(model_path, threads)
        if kind == "system":
            from primavista import detections, musicxml
            gray = detections.read_gray(item["image"])
            if gray is None:
                raise ValueError("cannot read the image")
            res, info = read_system_image(gray, model)
            musicxml.write(res, out_xml)
            rec.update(info)
            rec["bars"] = len(res.measures)
        else:
            from primavista import cli, reader
            os.environ["PRIMAVISTA_MODEL"] = model_path              # read_files loads through reader:
            reader._model, reader._model_path = model, model_path   # hand it the loaded model
            logs = []
            n, total = cli.read_files([item["image"]], out_xml, staves=staves, log=logs.append,
                                      pdf_mode="raster")        # benchmark pages are images: the image reader
            rec.update({"systems_read": n, "systems_found": total})
        rec["ok"] = True
    except Exception as e:  # noqa: BLE001 - a failed item is recorded and scores as empty
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.perf_counter() - t0, 3)
    rec["cpu_seconds"] = round(time.process_time() - c0, 3)
    return rec


_SEQ = None


def run_seq_item(job):
    """Worker: read one item with the sequence model (primavista/seq), write
    its MusicXML and its N best token readings (<id>.tokens.json, for fusion)."""
    item, kind, out_xml, model_path, threads, beam, bar_penalty = job
    t0, c0 = time.perf_counter(), time.process_time()
    rec = {"id": item["id"], "ok": False}
    try:
        global _SEQ
        import torch
        from primavista.seq import model as seq_model, read as seq_read, tokens as T
        if _SEQ is None:
            torch.set_num_threads(threads)
            _SEQ = seq_model.load(model_path, "cuda" if torch.cuda.is_available() else "cpu")
        from primavista import detections, pages
        gray = detections.read_gray(item["image"])
        if gray is None:
            raise ValueError("cannot read the image")
        if kind == "system":
            readings, info = seq_read.read_system_image(gray, _SEQ, beam, bar_penalty)
            systems = [readings]
            rec["crops"] = info["crops"]
        else:
            page = pages.prepare_page(pages.PageSource("page", gray), 2)
            systems = seq_read.read_crops(page.crops(), _SEQ, beam, bar_penalty=bar_penalty)
            rec["systems_read"] = len(systems)
        toks = seq_read.join_systems([r[0][0] for r in systems])
        errs = []
        with open(out_xml, "w", encoding="utf-8") as f:
            f.write(T.tokens_to_musicxml(toks, errs))
        with open(out_xml[:-len(".musicxml")] + ".tokens.json", "w", encoding="utf-8") as f:
            json.dump([[{"tokens": " ".join(t), "logp": lp} for t, lp in r] for r in systems], f)
        rec["delinearizer_errors"] = len(errs)
        rec["bars"] = toks.count("measure")
        # systems whose best reading filled the decoder's length limit (runaway decoding)
        rec["runaway_systems"] = sum(1 for r in systems if r and len(r[0][0]) >= _SEQ.cfg.max_len - 2)
        rec["ok"] = True
    except Exception as e:  # noqa: BLE001 - a failed item is recorded and scores as empty
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.perf_counter() - t0, 3)
    rec["cpu_seconds"] = round(time.process_time() - c0, 3)
    return rec


def _stage_images(items, folder, upscale_below=0):
    """Copy images to a plain folder under ASCII names (Audiveris/homr CLIs).
    upscale_below: images whose longer side is shorter than this many pixels
    are enlarged 2x (bicubic), for readers that refuse small staff spacing
    (Audiveris wants ~300 dpi and drops sheets under ~11 px between lines)."""
    os.makedirs(folder, exist_ok=True)
    out = {}
    for it in items:
        dst = os.path.join(folder, it["id"] + (".png" if upscale_below else os.path.splitext(it["image"])[1].lower()))
        if not os.path.exists(dst):
            if upscale_below:
                import cv2
                import numpy as np
                img = cv2.imdecode(np.fromfile(it["image"], np.uint8), cv2.IMREAD_GRAYSCALE)
                if max(img.shape) < upscale_below:
                    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                ok, buf = cv2.imencode(".png", img)
                buf.tofile(dst)
            else:
                shutil.copyfile(it["image"], dst)
        out[it["id"]] = dst
    return out


def _unzip_mxl(mxl, dst):
    import zipfile
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(mxl) as z:
        name = None
        if "META-INF/container.xml" in z.namelist():
            c = ET.fromstring(z.read("META-INF/container.xml"))
            rf = c.find(".//{*}rootfile")
            name = rf.get("full-path") if rf is not None else None
        name = name or next(n for n in z.namelist() if n.endswith((".xml", ".musicxml")) and "META-INF" not in n)
        with open(dst, "wb") as f:
            f.write(z.read(name))


def run_external(engine, items, kind, pred_dir, tools, log, timeout=600, upscale_below=0):
    """Read items with a baseline CLI, one process per image (so a crash or a
    hang costs one item), sequentially. Yields item records as they finish."""
    work = os.path.join(pred_dir, "_work")
    staged = _stage_images(items, os.path.join(work, "in"), upscale_below)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")     # baselines run on the CPU
    for it in items:
        out_xml = os.path.join(pred_dir, it["id"] + ".musicxml")
        if os.path.exists(out_xml):      # read by an interrupted earlier run (its time is lost)
            yield {"id": it["id"], "ok": True, "resumed": True}
            continue
        img = staged[it["id"]]
        od = os.path.join(work, "out", it["id"])
        shutil.rmtree(od, ignore_errors=True)      # no stale output of an interrupted run
        os.makedirs(od, exist_ok=True)
        if engine == "audiveris":
            exe = os.environ.get("AUDIVERIS") or r"C:\Program Files\Audiveris\Audiveris.exe"
            cmd = [exe, "-batch", "-export", "-output", od, "--", img]
        elif engine == "homr":
            exe = os.path.join(tools, "venv-homr", "Scripts", "homr.exe")
            cmd = [exe, img]
        elif engine == "oemer":
            exe = os.path.join(tools, "venv-oemer", "Scripts", "oemer.exe")
            cmd = [exe, "-o", od, img]
        else:
            raise SystemExit(f"unknown engine {engine}")
        t0 = time.perf_counter()
        rec = {"id": it["id"], "ok": False}
        try:
            with open(os.path.join(od, "log.txt"), "wb") as lf:
                p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout, cwd=od, env=env,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            rec["exit"] = p.returncode
        except subprocess.TimeoutExpired:
            rec["error"] = "timeout"
        stem = os.path.splitext(os.path.basename(img))[0]
        cands = []
        for d in (od, os.path.join(od, stem), os.path.dirname(img)):
            if os.path.isdir(d):
                cands += [os.path.join(d, f) for f in os.listdir(d)
                          if f.endswith((".mxl", ".musicxml", ".xml"))
                          and (os.path.splitext(f)[0] == stem or f.startswith(stem + ".mvt"))]
        cands.sort()
        if cands:
            src = cands[0]
            try:
                if src.endswith(".mxl"):
                    _unzip_mxl(src, out_xml)
                else:
                    shutil.copyfile(src, out_xml)
                    if os.path.dirname(src) == os.path.dirname(img):
                        os.remove(src)
                rec["ok"] = True
                rec["outputs"] = len(cands)
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {e}"
        elif "error" not in rec:
            rec["error"] = "no output"
        rec["seconds"] = round(time.perf_counter() - t0, 3)
        log(f"{engine} {it['id']}: {'ok' if rec['ok'] else rec.get('error')} {rec['seconds']:.1f}s")
        yield rec


# ============================================================ scorers
def note_counts(job):
    """Worker: note F1 counts of one prediction against a MusicXML truth."""
    pred, gold, n_staves = job
    import musicxml_events
    import scoring
    truth = musicxml_events.read_chunk([gold], n_staves)
    if truth is None:
        return None
    p = musicxml_events.read_chunk([pred], n_staves) if pred and os.path.isfile(pred) else None
    return scoring.compare(p, truth)


def _bootstrap(units, stat, n=1000, seed=0):
    """95% interval of stat(list of units) by resampling units."""
    if len(units) < 2:
        return None
    rng = random.Random(seed)
    vals = sorted(stat([units[rng.randrange(len(units))] for _ in units]) for _ in range(n))
    return [round(vals[int(0.025 * n)], 3), round(vals[int(0.975 * n) - 1], 3)]


def _group(item_id, set_name):
    """Unit of the bootstrap: the score (piece) for OLiMPiC, else the item."""
    return item_id.split("_")[0] if set_name.startswith("olimpic") else item_id


def score_lmx(set_name, items, pred_dir, out_dir, tools, tedn, log, tedn_timeout=90):
    py = venv_python(tools, "venv-olimpic")
    repo = os.path.join(tools, "olimpic-icdar24")
    jobs = [{"id": it["id"], "pred": os.path.join(pred_dir, it["id"] + ".musicxml"), "gold_lmx": it["lmx"],
             "gold_xml": it["musicxml"]} for it in items if it.get("lmx") and it.get("match", 1.0) >= 0.9]
    skipped = len(items) - len(jobs)
    res = []
    with tempfile.TemporaryDirectory() as tmp:
        jf, of = os.path.join(tmp, "jobs.json"), os.path.join(tmp, "out.json")
        with open(jf, "w", encoding="utf-8") as f:
            json.dump(jobs, f)
        subprocess.run([py, "-I", os.path.join(HERE, "realbench_lmx.py"), "--olimpic", repo, "--jobs", jf,
                        "--out", of], check=True)
        with open(of, encoding="utf-8") as f:
            res = json.load(f)
        if tedn:
            # one process per system with a time limit: TEDn's tree edit distance
            # grows fast with the system's size (minutes and gigabytes on long ones)
            sample = random.Random(1).sample(jobs, min(tedn, len(jobs)))
            log(f"{set_name}: TEDn on {len(sample)} systems ({tedn_timeout} s limit each)")
            td = {}
            for j in sample:
                with open(jf, "w", encoding="utf-8") as f:
                    json.dump([j], f)
                try:
                    subprocess.run([py, "-I", os.path.join(HERE, "realbench_lmx.py"), "--olimpic", repo, "--jobs", jf,
                                    "--out", of, "--tedn"], check=True, timeout=tedn_timeout)
                    with open(of, encoding="utf-8") as f:
                        td[j["id"]] = json.load(f)[0]
                except subprocess.TimeoutExpired:
                    td[j["id"]] = {"tedn_error": "timeout"}
            for r in res:
                if r["id"] in td:
                    for k in ("tedn_edit", "tedn_gold", "tedn_error", "tedn_seconds"):
                        if k in td[r["id"]]:
                            r[k] = td[r["id"]][k]
    with open(os.path.join(out_dir, "scores_lmx.json"), "w", encoding="utf-8") as f:
        json.dump(res, f)
    groups = {}
    for r in res:
        groups.setdefault(_group(r["id"], set_name), []).append(r)
    units = list(groups.values())

    def ser_of(us):
        e = sum(r["errors"] for u in us for r in u)
        g = sum(r["gold_tokens"] for u in us for r in u)
        return 100.0 * e / max(1, g)
    import realbench_convert as conv
    cats = {}
    for r, j in zip(res, jobs):
        with open(j["gold_lmx"], encoding="utf-8") as f:
            for k, v in conv.error_categories(f.read(), r["pred_lmx"]).items():
                cats[k] = cats.get(k, 0) + v
    out = {"SER": round(ser_of(units), 3), "SER_ci95": _bootstrap(units, ser_of), "systems": len(res),
           "skipped_unmatched_truth": skipped, "empty_predictions": sum(1 for r in res if not r["pred_lmx"]),
           "gold_tokens": sum(r["gold_tokens"] for r in res),
           "errors_by_category": dict(sorted(cats.items(), key=lambda x: -x[1]))}
    tr = [r for r in res if "tedn_gold" in r]
    if tr:
        out["TEDn"] = round(100.0 * sum(r["tedn_edit"] for r in tr) / max(1, sum(r["tedn_gold"] for r in tr)), 3)
        out["TEDn_systems"] = len(tr)
        out["TEDn_timeouts"] = sum(1 for r in res if r.get("tedn_error") == "timeout")
        out["TEDn_ci95"] = _bootstrap(tr, lambda us: 100.0 * sum(r["tedn_edit"] for r in us)
                                      / max(1, sum(r["tedn_gold"] for r in us)))
    return out


def score_omrned(set_name, items, pred_dir, out_dir, tools, log):
    py = venv_python(tools, "venv-musicdiff")
    out = {}
    for truth in ("kern", "musicxml"):
        jobs = [{"id": it["id"], "pred": os.path.join(pred_dir, it["id"] + ".musicxml"), "gold": it[truth]}
                for it in items if it.get(truth)]
        if not jobs:            # the set has no truth in this format
            continue
        with tempfile.TemporaryDirectory() as tmp:
            jf, of = os.path.join(tmp, "jobs.json"), os.path.join(tmp, "out.json")
            with open(jf, "w", encoding="utf-8") as f:
                json.dump(jobs, f)
            with open(os.path.join(out_dir, f"omrned_{truth}.log"), "w", encoding="utf-8") as lf:
                subprocess.run([py, "-I", os.path.join(HERE, "realbench_omrned.py"), "--jobs", jf, "--out", of],
                               check=True, stderr=lf)
            with open(of, encoding="utf-8") as f:
                res = json.load(f)
        with open(os.path.join(out_dir, f"scores_omrned_{truth}.json"), "w", encoding="utf-8") as f:
            json.dump(res, f)
        ok = [r for r in res if "edit" in r]

        def ned(us):
            return 100.0 * sum(r["edit"] for r in us) / max(1, sum(r["gold_syms"] + r["pred_syms"] for r in us))
        out[f"OMR-NED_vs_{truth}"] = round(ned(ok), 3)
        out[f"OMR-NED_vs_{truth}_ci95"] = _bootstrap(ok, ned)
        out[f"OMR-NED_vs_{truth}_mean_per_page"] = round(100.0 * sum(r["omr_ned"] for r in ok) / max(1, len(ok)), 3)
        out[f"unscored_{truth}"] = len(res) - len(ok)
        kinds = {}
        for r in ok:
            for k, v in (r.get("by_kind") or {}).items():
                kinds[k] = kinds.get(k, 0) + v
        out[f"edits_by_kind_vs_{truth}"] = dict(sorted(kinds.items(), key=lambda x: -x[1]))
    out["pages"] = len(items)
    return out


def write_submission(set_name, items, pred_dir, out_dir, run, log):
    """A leaderboard submission: one MusicXML string per dataset row, in row
    order, "" for a page with no reading (as Legato's own prediction files)."""
    out = []
    for it in sorted(items, key=lambda x: x.get("row", 0)):
        p = os.path.join(pred_dir, it["id"] + ".musicxml")
        txt = ""
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                txt = f.read()
        out.append(txt)
    name = re.sub(r"[^A-Za-z0-9-]", "-", f"{set_name}-{run}") + "_xml.json"   # Legato reads the type
    path = os.path.join(out_dir, name)                                          # from the last _ token
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    log(f"{set_name}: submission file {path} ({sum(1 for x in out if x)} of {len(out)} pages read)")
    return {"file": name, "pages": len(out), "pages_read": sum(1 for x in out if x)}


def score_notes(set_name, items, pred_dir, out_dir, workers, log):
    import scoring
    n_staves = SETS[set_name].get("staves", 2)
    jobs = [(os.path.join(pred_dir, it["id"] + ".musicxml"), it["musicxml"], n_staves)
            for it in items if it.get("musicxml")]
    with ProcessPoolExecutor(max(1, workers)) as ex:
        counts = list(ex.map(note_counts, jobs, chunksize=4))
    per = [{"id": it["id"], **(c or {})} for it, c in zip([i for i in items if i.get("musicxml")], counts)]
    with open(os.path.join(out_dir, "scores_notes.json"), "w", encoding="utf-8") as f:
        json.dump(per, f)
    cs = [c for c in counts if c]
    s = scoring.summarize(cs)
    groups = {}
    for p, c in zip(per, counts):
        if c:
            groups.setdefault(_group(p["id"], set_name), []).append(c)
    units = list(groups.values())
    f1 = lambda us: 100.0 * scoring.summarize([c for u in us for c in u])["pitch_onset_dur"]["F1"]  # noqa: E731
    return {"note_F1_pitch_onset": s["pitch_onset"]["F1"], "note_F1_pitch_onset_dur": s["pitch_onset_dur"]["F1"],
            "note_F1_pitch_onset_dur_ci95": [round(x / 100, 4) for x in (_bootstrap(units, f1, n=300) or [])],
            "exact_bar_rate": s["exact_bar_rate"], "bar_count_ok_rate": s["bar_count_ok_rate"],
            "notes_truth": s["notes"], "truth_unreadable": len(counts) - len(cs)}


# ============================================================ run
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def read_set(engine, set_name, items, pred_dir, a, tools, log):
    """Read every item without a prediction yet; returns all item records."""
    os.makedirs(pred_dir, exist_ok=True)
    rec_path = os.path.join(os.path.dirname(pred_dir), "items.jsonl")
    done = {}
    if os.path.exists(rec_path):
        with open(rec_path, encoding="utf-8") as f:
            for x in f:
                if x.strip():
                    r = json.loads(x)
                    done[r["id"]] = r
    todo = [it for it in items if it["id"] not in done]
    if a.max_new:                    # a slice of a long set (each gated job short); later calls resume
        todo = todo[:a.max_new]
    log(f"{set_name}: {len(items)} items, {len(todo)} to read with {engine}")
    kind = SETS[set_name]["kind"]
    with open(rec_path, "a", encoding="utf-8") as rf:
        if engine in ("primavista", "seq"):
            fn = run_primavista_item if engine == "primavista" else run_seq_item
            base = lambda it: (it, kind, os.path.join(pred_dir, it["id"] + ".musicxml"), a.model, a.threads)
            jobs = [base(it) + ((a.beam, a.bar_penalty) if engine == "seq"
                                else (SETS[set_name].get("staves", 2),)) for it in todo]
            with ProcessPoolExecutor(max(1, a.workers)) as ex:
                for k, rec in enumerate(ex.map(fn, jobs, chunksize=1)):
                    done[rec["id"]] = rec
                    rf.write(json.dumps(rec) + "\n")
                    rf.flush()
                    if (k + 1) % 25 == 0 or k + 1 == len(jobs):
                        log(f"  {set_name}: {k + 1}/{len(jobs)} read")
        elif engine in ("truth", "corrupt"):
            import xml.etree.ElementTree as ET
            import realbench_convert as conv
            for it in todo:
                root = ET.parse(it["musicxml"]).getroot()
                if engine == "corrupt":
                    conv.corrupt(root)
                ET.ElementTree(root).write(os.path.join(pred_dir, it["id"] + ".musicxml"), encoding="utf-8",
                                           xml_declaration=True)
                rec = {"id": it["id"], "ok": True, "seconds": 0.0}
                done[rec["id"]] = rec
                rf.write(json.dumps(rec) + "\n")
        else:
            for rec in run_external(engine, todo, kind, pred_dir, tools, log, timeout=a.timeout,
                                    upscale_below=a.upscale_below):
                done[rec["id"]] = rec
                rf.write(json.dumps(rec) + "\n")
                rf.flush()
    return [done[it["id"]] for it in items if it["id"] in done]


def summarize_reads(recs):
    import statistics
    secs = [r["seconds"] for r in recs if "seconds" in r]
    cpu = [r["cpu_seconds"] for r in recs if "cpu_seconds" in r]
    errs = {}
    for r in recs:
        if not r.get("ok"):
            e = (r.get("error") or "failed").split(":")[0]
            errs[e] = errs.get(e, 0) + 1
    return {"items": len(recs), "failed": sum(1 for r in recs if not r.get("ok")), "failures_by_type": errs,
            "seconds_median": round(statistics.median(secs), 3) if secs else None,
            "seconds_total": round(sum(secs), 1),
            "cpu_seconds_median": round(statistics.median(cpu), 3) if cpu else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="ReaderNet safetensors (default: the shipped model)")
    ap.add_argument("--data", default=default_root(), help="the real_bench folder (default $PRIMAVISTA_DATA/real_bench)")
    ap.add_argument("--engine", default="primavista",
                    choices=("primavista", "seq", "audiveris", "homr", "oemer", "truth", "corrupt"),
                    help="truth / corrupt: the truth MusicXML itself / a damaged copy, to check the scorers")
    ap.add_argument("--sets", default=DEFAULT_SETS, help=f"comma list of {', '.join(SETS)}")
    ap.add_argument("--limit", type=int, default=None, help="items per set (seeded sample; 0 = all; "
                    "default: all, 500 for the GrandStaff sets)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=600, metavar="S", help="baselines only: seconds per item")
    ap.add_argument("--max-new", type=int, default=0, metavar="N",
                    help="read at most N not yet read items per set this call (run again to continue; "
                         "use with --no-score until the last slice)")
    ap.add_argument("--only-read", action="store_true",
                    help="score only the items this run has already read (a run stopped early); reads nothing")
    ap.add_argument("--upscale-below", type=int, default=0, metavar="PX",
                    help="baselines only: enlarge 2x the images whose longer side is under PX pixels")
    ap.add_argument("--run", help="results folder name (default: engine + model hash)")
    ap.add_argument("--results", help="where runs and the scorecard go (default <data>/results)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--beam", type=int, default=1, help="seq engine: beam width (N-best kept for fusion)")
    ap.add_argument("--bar-penalty", type=float, default=0.0,
                    help="seq engine, beam > 1: nats to close a bar shorter than the meter / the bar before")
    ap.add_argument("--threads", type=int, default=3, help="torch threads per Primavista worker")
    ap.add_argument("--tedn", type=int, default=0, help="also TEDn on this many systems per LMX set (slow)")
    ap.add_argument("--no-read", action="store_true", help="only score existing predictions")
    ap.add_argument("--pred-from", metavar="RUN", help="score the predictions of another run (on this run's "
                    "items, e.g. a smaller --limit sample, to compare with a baseline read on that sample)")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--report", action="store_true", help="only write results/scorecard.md from all runs")
    a = ap.parse_args()
    if not a.data:
        ap.error("--data (or $PRIMAVISTA_DATA) is needed")
    root = os.path.abspath(a.data)
    tools = os.path.join(root, "tools")
    results = os.path.abspath(a.results) if a.results else os.path.join(root, "results")
    if a.report:
        print(write_scorecard(results))
        return
    if a.engine == "primavista":
        from primavista import reader
        a.model = os.path.abspath(a.model or reader.model_path() or "")
        if not os.path.isfile(a.model):
            ap.error("no model file")
    if a.engine == "seq":
        a.model = os.path.abspath(a.model or "")
        if not os.path.isfile(a.model):
            ap.error("the seq engine needs --model (a primavista.seq safetensors file)")
    model_tag = _sha(a.model) if a.engine in ("primavista", "seq") else None
    run = a.run or (f"{a.engine}-{model_tag[:8]}" if model_tag else a.engine)
    run_dir = os.path.join(results, run)
    os.makedirs(run_dir, exist_ok=True)

    def log(msg):
        line = f"{datetime.datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        with open(os.path.join(run_dir, "log.txt"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    summary_path = os.path.join(run_dir, "summary.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
    summary.update({"engine": a.engine, "run": run, "model": os.path.basename(a.model) if model_tag else None,
                    "model_sha256_16": model_tag, "scored_with_commit": _git("rev-parse", "--short", "HEAD"),
                    "scorers": {"olimpic-icdar24": _git_at(os.path.join(tools, "olimpic-icdar24")),
                                "efficient-musicdiff": _git_at(os.path.join(tools, "efficient-musicdiff"))},
                    "scored": f"{datetime.datetime.now():%Y-%m-%d %H:%M}"})
    if not a.no_read:      # how the predictions were made (kept when only re-scoring)
        summary.update({"code_commit": _git("rev-parse", "--short", "HEAD"),
                        "threads_per_worker": a.threads if a.engine in ("primavista", "seq") else None,
                        "beam": a.beam if a.engine == "seq" else None,
                        "bar_penalty": a.bar_penalty if a.engine == "seq" else None,
                        "upscale_below": a.upscale_below or None,
                        "workers": a.workers if a.engine in ("primavista", "seq") else 1})
    summary.setdefault("sets", {})
    for set_name in a.sets.replace("legato", LEGATO_SETS).split(","):
        if set_name not in SETS:
            ap.error(f"unknown set {set_name}")
        items = load_items(root, set_name, a.limit, a.seed)
        set_dir = os.path.join(run_dir, set_name)
        pred_dir = os.path.join(set_dir, "pred")
        if a.only_read:        # a run stopped early: score the items it has read, no others
            rec_path = os.path.join(set_dir, "items.jsonl")
            have = {}
            if os.path.isfile(rec_path):
                with open(rec_path, encoding="utf-8") as f:
                    have = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
            items = [it for it in items if it["id"] in have]
            a.no_read = True
        if a.pred_from:
            pred_dir = os.path.join(results, a.pred_from, set_name, "pred")
            a.no_read = True
            src_items = os.path.join(results, a.pred_from, set_name, "items.jsonl")
            if os.path.isfile(src_items):
                with open(src_items, encoding="utf-8") as f:
                    recs = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
                s_read = [recs[it["id"]] for it in items if it["id"] in recs]
            else:
                s_read = []
        os.makedirs(set_dir, exist_ok=True)
        os.makedirs(pred_dir, exist_ok=True)
        s = summary["sets"].get(set_name, {})
        s.update({"items": len(items), "seed": a.seed, "limit": a.limit if a.limit is not None else SETS[set_name]["limit"],
                  "kind": SETS[set_name]["kind"],
                  "protocol": "systems read alone" if SETS[set_name]["kind"] == "system"
                  else "pages through the page pipeline, systems in order with key/meter carried"})
        if a.only_read:
            s["reading"] = summarize_reads([have[it["id"]] for it in items])
            s["stopped_early"] = True
        if a.pred_from:
            s["predictions_from"] = a.pred_from
            s["reading"] = summarize_reads(s_read)
        elif not a.no_read:
            recs = read_set(a.engine, set_name, items, pred_dir, a, tools, log)
            s["reading"] = summarize_reads(recs)
        if not a.no_score:
            for sc in SETS[set_name]["scorers"]:
                log(f"{set_name}: scoring {sc}")
                if sc == "lmx":
                    s["lmx"] = score_lmx(set_name, items, pred_dir, set_dir, tools, a.tedn, log)
                elif sc == "omrned":
                    s["omrned"] = score_omrned(set_name, items, pred_dir, set_dir, tools, log)
                elif sc == "notes":
                    s["notes"] = score_notes(set_name, items, pred_dir, set_dir, a.workers, log)
                elif sc == "submission":
                    s["submission"] = write_submission(set_name, items, pred_dir, set_dir, run, log)
        s["published"] = PUBLISHED.get(set_name, [])
        summary["sets"][set_name] = s
        summary["updated"] = f"{datetime.datetime.now():%Y-%m-%d %H:%M}"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
        log(f"{set_name}: {json.dumps({k: v for k, v in s.items() if k in ('reading', 'lmx', 'omrned', 'notes')})}")
    print(write_scorecard(results))


def _git_at(path):
    if not os.path.isdir(path):
        return None
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=path, capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return None


def _fmt(v, ci=None):
    if v is None:
        return "–"
    s = f"{v:.2f}"
    if ci:
        s += f" [{ci[0]:.1f}–{ci[1]:.1f}]"
    return s


def _subset_scores(results, run, set_name, ids):
    """Pooled scores of one run on a subset of its items, from its per-item
    score files; None if the run lacks any of the items."""
    d = os.path.join(results, run, set_name)

    def load(name):
        p = os.path.join(d, name)
        if not os.path.isfile(p):
            return None
        with open(p, encoding="utf-8") as f:
            return {r["id"]: r for r in json.load(f)}
    notes = load("scores_notes.json")
    if notes is None or not ids <= set(notes):
        return None
    out = {}
    tp = sum(notes[i].get("tp_pod", 0) for i in ids)
    n = sum(notes[i].get("n_truth", 0) + notes[i].get("n_pred", 0) for i in ids)
    out["note_F1"] = 2 * tp / n if n else None
    lmx = load("scores_lmx.json")
    if lmx is not None:
        sub = [lmx[i] for i in ids if i in lmx]
        g = sum(r["gold_tokens"] for r in sub)
        out["SER"] = 100.0 * sum(r["errors"] for r in sub) / g if g else None
    for kind in ("kern", "musicxml"):
        om = load(f"scores_omrned_{kind}.json")
        if om is not None and ids <= set(om):
            den = sum((om[i].get("gold_syms") or 0) + (om[i].get("pred_syms") or 0) for i in ids)
            out[f"OMR-NED_{kind}"] = 100.0 * sum(om[i].get("edit") or 0 for i in ids) / den if den else None
    return out


def _head_to_head(results, runs, set_name):
    """For each baseline run of a set: its scores and Primavista's on exactly
    the same items."""
    lines = []
    refs = [r for r in runs if r.get("engine") == "primavista" and set_name in r.get("sets", {})]
    for r in runs:
        if r.get("engine") in ("primavista", None) or set_name not in r.get("sets", {}):
            continue
        d = os.path.join(results, r["run"], set_name)
        if not (os.path.isfile(os.path.join(d, "items.jsonl")) and os.path.isfile(os.path.join(d, "scores_notes.json"))):
            continue
        with open(os.path.join(d, "scores_notes.json"), encoding="utf-8") as f:
            ids = {x["id"] for x in json.load(f)}          # the items of its last scoring
        with open(os.path.join(d, "items.jsonl"), encoding="utf-8") as f:
            recs = [x for x in map(json.loads, filter(str.strip, f)) if x["id"] in ids]
        base = _subset_scores(results, r["run"], set_name, ids)
        for ref in refs:
            mine = _subset_scores(results, ref["run"], set_name, ids)
            if mine is None or base is None:
                continue
            failed = sum(1 for x in recs if not x.get("ok"))
            names = {"SER": "SER", "OMR-NED_kern": "OMR-NED vs kern", "OMR-NED_musicxml": "OMR-NED vs MusicXML",
                     "note_F1": "note F1"}
            for k in names:
                if base.get(k) is not None:
                    lines.append(f"| {r['run']} | {ref['run']} | {len(ids)} | {failed} | {names[k]} | "
                                 f"{_fmt(base[k])} | {_fmt(mine.get(k))} |")
    return lines


def write_scorecard(results):
    """results/scorecard.md: one table per set, every run plus published numbers."""
    runs = []
    for d in sorted(os.listdir(results)) if os.path.isdir(results) else []:
        p = os.path.join(results, d, "summary.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                runs.append(json.load(f))
    checks = [r for r in runs if r.get("engine") in ("truth", "corrupt")]
    runs = [r for r in runs if r.get("engine") not in ("truth", "corrupt") and not r["run"].startswith("smoke")]
    lines = ["# Real-image scorecard", "",
             "Lower is better for SER, TEDn and OMR-NED (percent); higher for note F1 (pitch + onset + "
             "duration). [a–b] = 95% bootstrap interval (OLiMPiC: over pieces; others: over items). "
             "Generated by train/real_bench.py --report.", ""]
    for set_name in SETS:
        rows = [(r, r["sets"][set_name]) for r in runs if set_name in r.get("sets", {})]
        if not rows and set_name not in PUBLISHED:
            continue
        lines += [f"## {set_name}", ""] + ([NOTES[set_name], ""] if set_name in NOTES else [])
        if SETS[set_name]["scorers"][0] == "lmx":
            lines += ["| reader | items | failed | SER (LMX) | TEDn | note F1 | exact bars | s/item |",
                      "|---|---|---|---|---|---|---|---|"]
            for r, s in rows:
                lm, nt, rd = s.get("lmx", {}), s.get("notes", {}), s.get("reading", {})
                ted = f"{lm['TEDn']:.2f} (n={lm['TEDn_systems']})" if "TEDn" in lm else "–"
                lines.append(f"| {r['run']} | {s['items']} | {rd.get('failed', '–')} | "
                             f"{_fmt(lm.get('SER'), lm.get('SER_ci95'))} | {ted} | "
                             f"{_fmt(nt.get('note_F1_pitch_onset_dur'))} | {_fmt(nt.get('exact_bar_rate'))} | "
                             f"{_fmt(rd.get('seconds_median'))} |")
        else:
            lines += ["| reader | pages | failed | OMR-NED vs kern | OMR-NED vs MusicXML | note F1 | s/page |",
                      "|---|---|---|---|---|---|---|"]
            for r, s in rows:
                om, nt, rd = s.get("omrned", {}), s.get("notes", {}), s.get("reading", {})
                lines.append(f"| {r['run']} | {s['items']} | {rd.get('failed', '–')} | "
                             f"{_fmt(om.get('OMR-NED_vs_kern'), om.get('OMR-NED_vs_kern_ci95'))} | "
                             f"{_fmt(om.get('OMR-NED_vs_musicxml'), om.get('OMR-NED_vs_musicxml_ci95'))} | "
                             f"{_fmt(nt.get('note_F1_pitch_onset_dur'))} | {_fmt(rd.get('seconds_median'))} |")
        for name, metric, v in PUBLISHED.get(set_name, []):
            if SETS[set_name]["scorers"][0] == "lmx":
                lines.append(f"| *{name}* (published) | | | {metric} {v:.2f} | | | | |")
            elif set_name == "polish":           # the only page set with a **kern truth
                lines.append(f"| *{name}* (published) | | | {metric} {v:.2f} | | | |")
            else:
                lines.append(f"| *{name}* (published) | | | | {metric} {v:.2f} | | |")
        h2h = _head_to_head(results, runs, set_name)
        if h2h:
            lines += ["", "Same items, baseline vs Primavista:", "",
                      "| baseline | Primavista run | items | baseline failed | metric | baseline | Primavista |",
                      "|---|---|---|---|---|---|---|"] + h2h + [""]
        lines.append("")
    if checks:
        lines += ["## Scorer checks (the truth itself, and a damaged copy of it)", "",
                  "| run | set | items | SER (LMX) | OMR-NED vs kern | OMR-NED vs MusicXML | note F1 |",
                  "|---|---|---|---|---|---|---|"]
        for r in checks:
            for set_name, s in r["sets"].items():
                lm, om, nt = s.get("lmx", {}), s.get("omrned", {}), s.get("notes", {})
                lines.append(f"| {r['run']} | {set_name} | {s['items']} | {_fmt(lm.get('SER'))} | "
                             f"{_fmt(om.get('OMR-NED_vs_kern'))} | {_fmt(om.get('OMR-NED_vs_musicxml'))} | "
                             f"{_fmt(nt.get('note_F1_pitch_onset_dur'))} |")
        lines.append("")
    text = "\n".join(lines)
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "scorecard.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


if __name__ == "__main__":
    main()
