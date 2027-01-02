"""primavista page.png [more pages, PDFs ...] -o score.musicxml"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile


def read_files(files, out, staves=None, title=None, log=print, keep=None, report=None, model=None,
               pdf_mode="auto", split_partial_ties=False):
    """Read the pages in `files` (images, PDFs), in order, as one score.
    staves: staves per system, a hint (None: found from what joins them on
    the page). keep: a folder that gets every system's image and reading. report: a
    dict that gets the run's report ("pages": systems found per page and
    how the page was read, "systems": each system's page and whether it
    was read, "failures"). pdf_mode: auto (a born-digital PDF page is read
    from its vectors when they name its symbols, see vector_pdf.decide),
    vector (from its vectors whenever it has vector staves) or raster
    (always from pixels).
    A system that cannot be read stands in the score as a placeholder bar
    saying so; it is never dropped. model: a loaded model (default: the
    shipped one, reader.load_model). split_partial_ties: write ties that are
    not a whole chord tied to the same chord note by note, in voices of their
    own (musicxml.build; for readers that join ties chord by chord). Returns
    (systems read, systems found)."""
    import cv2

    from . import join, pages, reader, vector_pdf
    for p in files:
        if not p.lower().endswith(pages.PDF_EXTS + pages.IMAGE_EXTS):
            raise ValueError(f"{p}: not an image or a PDF")
        if not os.path.isfile(p):
            raise ValueError(f"{p}: no such file")
    rep = report if report is not None else {}
    rep.update({"pages": [], "systems": [], "failures": []})
    with tempfile.TemporaryDirectory(prefix="primavista-") as tmp:
        work = keep or tmp
        os.makedirs(work, exist_ok=True)
        images, expect, readers = [], [], []
        found_title = None
        for src in pages.iter_pages(files):
            vec = vector_pdf.read_page(src, staves, pdf_mode, log) if pdf_mode != "raster" else None
            if vec is not None:
                found_title = found_title or vector_pdf.title_of(vec.lay)
                page = vec.as_page()
            else:
                page = pages.prepare_page(src, staves)
            crops = page.crops()
            log(f"{src.label}: {len(crops)} systems")
            rep["pages"].append({"page": src.label, "systems": len(crops),
                                 "read": f"vectors ({vec.mode})" if vec is not None else "pixels"})
            if not crops:
                log("  no systems found on this page; skipped")
            for j, (sy, box, crop) in enumerate(zip(page.systems, page.boxes, crops)):
                readers.append(vec.systems[j] if vec is not None else None)
                path = os.path.join(work, f"system_{len(images) + 1:04d}.png")
                ok, buf = cv2.imencode(".png", crop)
                if not ok:
                    raise RuntimeError("could not encode a system image")
                with open(path, "wb") as f:      # cv2.imwrite fails on non-ASCII Windows paths
                    f.write(buf.tobytes())
                images.append(path)
                y0, _, x0, _ = box
                expect.append({"n_staves": len(sy),
                               "rows": [(s["top"] - y0, s["S"], s["x0"] - x0, s["x1"] - x0) for s in sy]})
                rep["systems"].append({"index": len(images), "page": src.label, "image": os.path.basename(path),
                                       "staves": len(sy), "read": True, "box": [int(v) for v in box]})
        if not images:
            raise ValueError("no music found")
        fails = []
        got = reader.read_images(images, work, log=log, state={}, failures=fails, placeholders=True,
                                 expect=expect, readers=readers, model=model,
                                 split_partial_ties=split_partial_ties)
        for f in fails:
            s = rep["systems"][f["index"]]
            s["read"], s["error"] = False, f["error"]
            rep["failures"].append({"system": s["index"], "page": s["page"], "error": f["error"]})
        if len(fails) == len(images):
            raise ValueError(f"no system could be read (system 1: {fails[0]['error']})")
        good = [x for im in images for x in got[im]]
        join.join(good, out, title or found_title)
    return len(images) - len(fails), len(images)


def _warnings(rep, staves):
    out = []
    for p in rep.get("pages", []):
        if not p["systems"]:
            out.append(f"{p['page']}: no systems found; nothing read from it")
    if staves:
        for s in rep.get("systems", []):
            if s.get("staves") not in (None, staves):
                out.append(f"system {s['index']} ({s['page']}) has {s['staves']} staves, not {staves} "
                           f"(--staves); read as found")
    for f in rep.get("failures", []):
        out.append(f"system {f['system']} ({f['page']}) not read: {f['error']}; "
                   f"a placeholder bar stands in its place")
    return out


def main(argv=None):
    from .threads import cap_blas
    cap_blas()                   # before NumPy loads (this module does not import it)
    ap = argparse.ArgumentParser(prog="primavista", description="Read printed sheet music into MusicXML.")
    ap.add_argument("files", nargs="+", help="page images (png, jpg, tif, webp, bmp) and PDFs, in order")
    ap.add_argument("-o", "--out", help="the score to write: .musicxml (default, next to the first page), "
                                        ".mxl (compressed), .mid (MIDI) or .json (the report)")
    ap.add_argument("--staves", type=int, choices=range(1, 9), metavar="N",
                    help="staves per system, a hint (default: found from the brace, bracket and barline "
                         "joining a system's staves)")
    ap.add_argument("--title")
    ap.add_argument("--keep", metavar="DIR", help="also keep each system's image, MusicXML and confidences here")
    ap.add_argument("--report", metavar="FILE", help="write the run report (systems found and read per page, "
                                                     "every bar's confidence, the doubtful bars) as JSON")
    ap.add_argument("--doubt", choices=("off", "color", "words"), default="off",
                    help="mark doubtful bars in the MusicXML: color their notes red, or put a red ? "
                         "above them (default: off; they are always listed in --report)")
    ap.add_argument("--doubt-below", type=float, default=0.5, metavar="P",
                    help="a bar whose confidence is under P is doubtful (default 0.5)")
    ap.add_argument("--backend", choices=("auto", "onnx", "torch"),
                    help="the engine that runs the network (default: $PRIMAVISTA_BACKEND, else auto)")
    ap.add_argument("--strict", action="store_true",
                    help="exit with status 3 if any system could not be read or a page had none")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    ap.add_argument("--pdf-mode", choices=("auto", "vector", "raster"), default="auto",
                    help="born-digital PDFs: read from their vectors when they name their symbols (auto), "
                         "whenever they have vector staves (vector), or always from pixels (raster)")
    ap.add_argument("--split-partial-ties", action="store_true",
                    help="write a tie that is not a whole chord tied to the same chord (one note of a chord "
                         "tied on) as separate notes in voices of their own, for readers that join ties chord "
                         "by chord such as music21's stripTies (default: a tie on the tied notes of the chord)")
    a = ap.parse_args(argv)
    out = a.out or os.path.splitext(a.files[0])[0] + ".musicxml"
    from . import api, export
    try:
        export.format_of(out)
    except ValueError as e:
        ap.error(str(e))
    if os.path.exists(out) and not a.force:
        ap.error(f"{out} exists (use --force to overwrite it)")
    rep = {}
    try:
        score = api.read(a.files, staves=a.staves, title=a.title, backend=a.backend, keep=a.keep,
                         doubt_below=a.doubt_below, pdf_mode=a.pdf_mode, log=print, report=rep,
                         split_partial_ties=a.split_partial_ties)
        score.save(out, doubt=a.doubt)
    except (ValueError, RuntimeError, OSError, MemoryError) as e:
        print(f"primavista: {e}", file=sys.stderr)
        _write_report(a.report, rep, error=str(e))
        return 1
    for w in score.warnings:
        print(f"primavista: warning: {w}", file=sys.stderr)
    _write_report(a.report, score.report())
    read = sum(s.read for s in score.systems)
    unsure = len(score.doubtful_bars())
    print(f"{out}: {read} of {len(score.systems)} systems read"
          + (f", {unsure} of {len(score.bars)} bars doubtful" if unsure else ""))
    return 3 if a.strict and score.warnings else 0


def _write_report(path, rep, error=None):
    if not path:
        return
    import json
    body = dict(rep, error=error) if error else dict(rep)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(body, f, indent=1)
