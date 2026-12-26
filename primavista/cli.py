"""primavista page.png [more pages, PDFs ...] -o score.musicxml"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

import cv2


def read_files(files, out, staves=2, title=None, log=print, keep=None):
    """Read the pages in `files` (images, PDFs), in order, as one score.
    keep: a folder that gets every system's image and reading. Returns
    (systems read, systems found)."""
    from . import join, pages, reader
    for p in files:
        if not p.lower().endswith(pages.PDF_EXTS + pages.IMAGE_EXTS):
            raise ValueError(f"{p}: not an image or a PDF")
        if not os.path.isfile(p):
            raise ValueError(f"{p}: no such file")
    with tempfile.TemporaryDirectory(prefix="primavista-") as tmp:
        work = keep or tmp
        os.makedirs(work, exist_ok=True)
        images = []
        for src in pages.iter_pages(files):
            page = pages.prepare_page(src, staves)
            crops = page.crops()
            log(f"{src.label}: {len(crops)} systems")
            if not crops:
                log(f"  no {staves}-staff systems on this page (see --staves); skipped")
            for crop in crops:
                path = os.path.join(work, f"system_{len(images) + 1:04d}.png")
                ok, buf = cv2.imencode(".png", crop)
                if not ok:
                    raise RuntimeError("could not encode a system image")
                with open(path, "wb") as f:      # cv2.imwrite fails on non-ASCII Windows paths
                    f.write(buf.tobytes())
                images.append(path)
        if not images:
            raise ValueError("no music found")
        got = reader.read_images(images, work, log=log, state={})
        good = [x for im in images for x in got[im]]
        if not good:
            raise ValueError("no system could be read")
        join.join(good, out, title)
    return len(good), len(images)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="primavista", description="Read printed sheet music into MusicXML.")
    ap.add_argument("files", nargs="+", help="page images (png, jpg, tif, webp, bmp) and PDFs, in order")
    ap.add_argument("-o", "--out", help="the MusicXML to write (default: next to the first page)")
    ap.add_argument("--staves", type=int, default=2, choices=(1, 2, 3),
                    help="staves per system (default 2: piano)")
    ap.add_argument("--title")
    ap.add_argument("--keep", metavar="DIR", help="also keep each system's image, MusicXML and confidences here")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    a = ap.parse_args(argv)
    out = a.out or os.path.splitext(a.files[0])[0] + ".musicxml"
    if os.path.exists(out) and not a.force:
        ap.error(f"{out} exists (use --force to overwrite it)")
    try:
        n, total = read_files(a.files, out, a.staves, a.title, keep=a.keep)
    except (ValueError, RuntimeError) as e:
        print(f"primavista: {e}", file=sys.stderr)
        return 1
    print(f"{out}: {n} of {total} systems read")
    return 0
