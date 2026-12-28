"""Licence manifests of the downloaded music sources (nothing here is in git).

    python -I train/sources.py <data>/sources     # writes the manifests below

Expects, each in its own folder under <data>/sources/ (downloads are data:
this only reads text, nothing in them is run):

  openscore_lieder/Lieder-main/   github.com/OpenScore/Lieder (scores/*.mscx), CC0-1.0
  mutopia/MutopiaProject-master/  github.com/MutopiaProject/MutopiaProject (ftp/**/*.ly)
  pdmx/PDMX.csv (+ mxl/ extracted from mxl.tar.gz), zenodo.org/records/15571083

Writes <source>/manifest.jsonl (one record per score with its licence) and
sources/summary.json (counts per licence). OpenScore Lieder scores are
MuseScore files; the 701 of them that PDMX also holds get the path of PDMX's
MusicXML export ("mxl"), which is what the renderer can read. A fixed fifth
of the Lieder scores (id hash) is the evaluation pool ("eval": true): the
evaluation sets draw only from it, and training must leave it out.
"""
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter

LIEDER_LICENCE = "CC0-1.0"
MUTOPIA_LICENCES = {"public domain": "PD", "cc0-1.0": "CC0-1.0"}
KEYBOARD = re.compile(r"piano|harpsichord|clavichord|keyboard|organ|clavier|fortepiano", re.I)


def eval_pool(score_id):
    """A fixed fifth of the Lieder scores, by a hash of the MuseScore id."""
    return int(hashlib.sha1(str(score_id).encode()).hexdigest(), 16) % 5 == 0


def _pdmx_rows(pdmx_dir):
    csv.field_size_limit(1 << 30)
    with open(os.path.join(pdmx_dir, "PDMX.csv"), encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def pdmx_manifest(pdmx_dir):
    """One record per PDMX score: the MusicXML path, its licence fields and
    subset flags (the dataset itself is CC-BY-4.0)."""
    out = []
    for r in _pdmx_rows(pdmx_dir):
        mid = os.path.basename(r["metadata"]).split(".")[0]
        out.append({
            "source": "pdmx", "musescore_id": mid, "mxl": r["mxl"].lstrip("./").replace("\\", "/"),
            "licence": r["license"], "licence_url": r["license_url"],
            "license_conflict": r["license_conflict"] == "True",
            "no_license_conflict": r["subset:no_license_conflict"] == "True",
            "deduplicated": r["subset:deduplicated"] == "True", "all_valid": r["subset:all_valid"] == "True",
            "composer": r["composer_name"] if r["composer_name"] != "NA" else None,
            "n_tracks": int(r["n_tracks"]) if r["n_tracks"].isdigit() else None,
        })
    return out


def lieder_manifest(lieder_dir, pdmx=None):
    by_id = {}
    if pdmx:
        by_id = {p["musescore_id"]: p for p in pdmx}
    root = os.path.join(lieder_dir, "scores")
    out = []
    for dp, _, fs in os.walk(root):
        for fn in sorted(fs):
            m = re.match(r"lc(\d+)\.mscx$", fn)
            if not m:
                continue
            rel = os.path.relpath(os.path.join(dp, fn), lieder_dir).replace("\\", "/")
            parts = rel.split("/")
            sid = m.group(1)
            p = by_id.get(sid)
            out.append({"source": "openscore_lieder", "id": sid, "mscx": rel,
                        "composer": parts[1].replace("_", " ") if len(parts) > 4 else None,
                        "licence": LIEDER_LICENCE,
                        "licence_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                        "mxl": ("pdmx/" + p["mxl"]) if p else None, "eval": eval_pool(sid)})
    out.sort(key=lambda r: int(r["id"]))
    return out


HEADER_FIELDS = ("title", "composer", "opus", "mutopiatitle", "mutopiacomposer", "mutopiainstrument",
                 "license", "source", "date", "style", "footer")


def _ly_header(text):
    m = re.search(r"\\header\s*\{", text)
    if not m:
        return {}
    out = {}
    for k in HEADER_FIELDS:
        mm = re.search(r"(?m)^\s*" + k + r"\s*=\s*\"([^\"]*)\"", text[m.end():m.end() + 6000])
        if mm:
            out[k] = mm.group(1).strip()
    return out


def mutopia_licence(s):
    s = (s or "").strip()
    return MUTOPIA_LICENCES.get(s.lower(), s or None)


def mutopia_manifest(mutopia_dir):
    """One record per Mutopia piece (a folder under ftp/ whose .ly files carry
    the Mutopia header). Maintainer names and e-mails are left out."""
    root = os.path.join(mutopia_dir, "ftp")
    out = []
    for dp, ds, fs in os.walk(root):
        lys = sorted(f for f in fs if f.endswith(".ly"))
        if not lys:
            continue
        head = {}
        for f in lys:
            with open(os.path.join(dp, f), encoding="utf-8", errors="replace") as fh:
                h = _ly_header(fh.read())
            if h.get("license") or h.get("mutopiatitle"):
                head = h
                break
        if not head:
            continue
        rel = os.path.relpath(dp, mutopia_dir).replace("\\", "/")
        fid = re.search(r"Mutopia-[\d/]+-(\d+)", head.get("footer", ""))
        inst = head.get("mutopiainstrument", "")
        out.append({"source": "mutopia", "id": fid.group(1) if fid else None, "dir": rel,
                    "files": lys, "title": head.get("mutopiatitle") or head.get("title"),
                    "composer": head.get("mutopiacomposer"), "opus": head.get("mutopiaopus") or head.get("opus"),
                    "instrument": inst, "keyboard": bool(KEYBOARD.search(inst)),
                    "piano": bool(re.search(r"piano", inst, re.I)),
                    "licence": mutopia_licence(head.get("license")), "edition": head.get("source"),
                    "date": head.get("date"), "style": head.get("style")})
        ds[:] = []     # a piece folder's subfolders belong to it
    return out


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(src):
    summary = {}
    pdmx = None
    if os.path.exists(os.path.join(src, "pdmx", "PDMX.csv")):
        pdmx = pdmx_manifest(os.path.join(src, "pdmx"))
        write_jsonl(os.path.join(src, "pdmx", "manifest.jsonl"), pdmx)
        summary["pdmx"] = {"scores": len(pdmx), "licences": dict(Counter(p["licence"] for p in pdmx)),
                           "no_license_conflict": sum(p["no_license_conflict"] for p in pdmx),
                           "no_license_conflict_licences": dict(Counter(p["licence"] for p in pdmx
                                                                        if p["no_license_conflict"]))}
    ld = os.path.join(src, "openscore_lieder", "Lieder-main")
    if os.path.isdir(ld):
        rows = lieder_manifest(ld, pdmx)
        for r in rows:
            if r["mxl"]:
                r["mxl_present"] = os.path.exists(os.path.join(src, r["mxl"]))
        write_jsonl(os.path.join(src, "openscore_lieder", "manifest.jsonl"), rows)
        summary["openscore_lieder"] = {"scores": len(rows), "licences": dict(Counter(r["licence"] for r in rows)),
                                       "with_musicxml_via_pdmx": sum(bool(r["mxl"]) for r in rows),
                                       "eval_pool": sum(r["eval"] for r in rows),
                                       "eval_pool_with_musicxml": sum(r["eval"] and bool(r["mxl"]) for r in rows)}
    md = os.path.join(src, "mutopia", "MutopiaProject-master")
    if os.path.isdir(md):
        rows = mutopia_manifest(md)
        write_jsonl(os.path.join(src, "mutopia", "manifest.jsonl"), rows)
        summary["mutopia"] = {"pieces": len(rows), "licences": dict(Counter(r["licence"] for r in rows)),
                              "piano": sum(r["piano"] for r in rows), "keyboard": sum(r["keyboard"] for r in rows),
                              "piano_licences": dict(Counter(r["licence"] for r in rows if r["piano"]))}
    with open(os.path.join(src, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
