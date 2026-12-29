"""Unpack the downloaded real-image benchmarks into plain files + an index.

Standalone (standard library + pyarrow), so it can run isolated in a tools
venv on untrusted downloads:

    <tools python> -I train/realbench_prep.py --root <real_bench folder>

Reads <root>/downloads/... and writes <root>/data/<set>/index.jsonl (one item
per line: id, image path, truth paths, split) plus the extracted images and
truth files. Existing index files are left alone (use --force to redo).

Sets:
  olimpic_scanned     already extracted under data/olimpic_scanned/olimpic-1.0-scanned
                      (dev + test systems: png, lmx, musicxml)
  grandstaff          GrandStaff test (HF PRAIG/grandstaff parquet): jpg + ekern;
                      each row is matched to its GrandStaff-LMX truth (lmx + musicxml)
                      by file name and pitch content, since the parquet keeps only
                      the base name of the image
  camera_grandstaff   Camera-GrandStaff test, same rows and truth as grandstaff
  polish              Polish historical scans (HF btrkeks/polish-scores): page png +
                      kern + MusicXML truth
  lieder              Legato's OpenScore Lieder pages (HF guang-yang/OpenScore-Lieder,
                      piano staves only): camera + rendered page images, MusicXML truth
  string_quartets     Legato's OpenScore String Quartets pages (HF
                      guang-yang/OpenScore-StringQuartets): camera + rendered, MusicXML truth
  imslp_piano         Legato's IMSLP Piano Scores pages (HF guang-yang/IMSLP-Piano-Scores):
                      images only; the truth is held back by its public leaderboard

The Legato sets are read from <root>/data/<set>/data/*.parquet, where the
Hugging Face snapshot was downloaded.
"""
import argparse
import collections
import json
import os
import re
import sys


def _write(path, data, mode="w"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode, **({} if "b" in mode else {"encoding": "utf-8", "newline": "\n"})) as f:
        f.write(data)


def _parquet_rows(path, columns=None):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=columns)
    return t.to_pylist()


# --------------------------------------------------------------- pitch content (for matching)
EKERN_SEP = "\u00b7"
_KPITCH = re.compile(r"^(?:([a-g])\1*|([A-G])\2*)$")


def kern_pitches(text):
    """Counter of 'C4'-style pitch names in a **kern / **ekern transcription
    (accidentals ignored: LMX pitch tokens carry none either)."""
    out = collections.Counter()
    for line in text.splitlines():
        if not line or line[0] in "*!=":
            continue
        for field in line.split("\t"):
            for tok in field.split(" "):
                if tok == "." or "r" in tok.replace(EKERN_SEP, ""):
                    continue
                parts = tok.split(EKERN_SEP) if EKERN_SEP in tok else re.findall(r"[a-gA-G]+", tok)
                for p in parts:
                    m = _KPITCH.match(p)
                    if not m:
                        continue
                    step = p[0].upper()
                    octave = 3 + len(p) if p[0].islower() else 4 - len(p)
                    out[f"{step}{octave}"] += 1
    return out


_LPITCH = re.compile(r"^[A-G]\d$")


def lmx_pitches(text):
    return collections.Counter(t for t in text.split() if _LPITCH.match(t))


def spines_after(line):
    """Number of **kern spines after one record (split *^, merge runs of *v,
    terminate *-)."""
    fields = line.split("\t")
    if not all(f.startswith("*") for f in fields):
        return len(fields)
    n, k = 0, 0
    while k < len(fields):
        f = fields[k]
        if f == "*v":
            while k < len(fields) and fields[k] == "*v":
                k += 1
            n += 1
            continue
        n += {"*^": 2, "*-": 0}.get(f, 1)
        k += 1
    return n


def overlap(a, b):
    inter = sum((a & b).values())
    return 2 * inter / max(1, sum(a.values()) + sum(b.values()))


# --------------------------------------------------------------- sets
def prep_olimpic(root, force):
    base = os.path.join(root, "data", "olimpic_scanned")
    src = os.path.join(base, "olimpic-1.0-scanned")
    idx = os.path.join(base, "index.jsonl")
    if os.path.exists(idx) and not force:
        return idx
    lines = []
    for split in ("dev", "test"):
        with open(os.path.join(src, f"samples.{split}.txt"), encoding="utf-8") as f:
            for s in f:
                s = s.strip()
                if not s:
                    continue
                stem = os.path.join(src, *s.split("/"))
                lines.append({"id": s.replace("samples/", "").replace("/", "_"), "split": split,
                              "image": stem + ".png", "lmx": stem + ".lmx", "musicxml": stem + ".musicxml"})
    _write(idx, "".join(json.dumps(x) + "\n" for x in lines))
    return idx


def _grandstaff_truth(root):
    """basename -> [(sample stem, lmx pitch counter)] over the GrandStaff-LMX test split."""
    gl = os.path.join(root, "data", "grandstaff_lmx", "grandstaff-lmx")
    by = collections.defaultdict(list)
    with open(os.path.join(gl, "samples.test.txt"), encoding="utf-8") as f:
        for s in f:
            s = s.strip()
            if not s:
                continue
            stem = os.path.join(gl, *s.split("/"))
            with open(stem + ".lmx", encoding="utf-8") as g:
                lmx = g.read()
            by[os.path.basename(s)].append((s, stem, lmx_pitches(lmx)))
    return by


def prep_grandstaff(root, force, name, parquet):
    base = os.path.join(root, "data", name)
    idx = os.path.join(base, "index.jsonl")
    if os.path.exists(idx) and not force:
        return idx
    truth = _grandstaff_truth(root)
    rows = _parquet_rows(parquet)
    lines, low = [], 0
    used = collections.Counter()
    for i, r in enumerate(rows):
        img = r["image"]
        bn = os.path.splitext(img["path"])[0].replace("_distorted", "")
        kp = kern_pitches(r["transcription"])
        cands = truth.get(bn, [])
        best = max(cands, key=lambda c: overlap(kp, c[2]), default=None)
        score = overlap(kp, best[2]) if best else 0.0
        if score < 0.9:
            low += 1
        iid = f"{i:05d}"
        ip = os.path.join(base, "images", iid + os.path.splitext(img["path"])[1].lower())
        _write(ip, img["bytes"], "wb")
        kp_path = os.path.join(base, "truth", iid + ".ekern")
        _write(kp_path, r["transcription"])
        item = {"id": iid, "split": "test", "image": ip, "ekern": kp_path, "source_name": img["path"],
                "match": round(score, 4)}
        if best is not None:
            item.update({"sample": best[0], "lmx": best[1] + ".lmx", "musicxml": best[1] + ".musicxml"})
            used[best[0]] += 1
        lines.append(item)
    _write(idx, "".join(json.dumps(x) + "\n" for x in lines))
    print(f"{name}: {len(lines)} rows, {low} matched below 0.9, {sum(1 for v in used.values() if v > 1)} truth "
          f"samples used twice", file=sys.stderr)
    return idx


def prep_polish(root, force, parquet):
    base = os.path.join(root, "data", "polish")
    idx = os.path.join(base, "index.jsonl")
    if os.path.exists(idx) and not force:
        return idx
    lines = []
    for i, r in enumerate(_parquet_rows(parquet)):
        iid = f"{i:03d}"
        ip = os.path.join(base, "images", iid + ".png")
        _write(ip, r["image"]["bytes"], "wb")
        kp = os.path.join(base, "truth", iid + ".krn")
        xp = os.path.join(base, "truth", iid + ".musicxml")
        kern = r["transcription_kern"]
        if not kern.startswith("**"):
            # the dataset strips the exclusive interpretation line: put it back
            n = len(kern.splitlines()[0].split("\t"))
            kern = "\t".join(["**kern"] * n) + "\n" + kern
        if not kern.rstrip().endswith("*-"):
            last = kern.rstrip("\n").splitlines()[-1]
            kern = kern.rstrip("\n") + "\n" + "\t".join(["*-"] * spines_after(last)) + "\n"
        _write(kp, kern)
        _write(xp, r["transcription_xml"])
        lines.append({"id": iid, "split": "test", "image": ip, "kern": kp, "musicxml": xp})
    _write(idx, "".join(json.dumps(x) + "\n" for x in lines))
    return idx


def _image_ext(b):
    return ".jpg" if b[:3] == b"\xff\xd8\xff" else ".png"


def prep_legato(root, force, name):
    """Legato's page-level evaluation sets: one item per dataset row, in row
    order (the order its prediction JSON files and leaderboard use)."""
    base = os.path.join(root, "data", name)
    idx = os.path.join(base, "index.jsonl")
    if os.path.exists(idx) and not force:
        return idx
    parquets = sorted(os.path.join(base, "data", f) for f in os.listdir(os.path.join(base, "data"))
                      if f.endswith(".parquet"))
    lines, i = [], 0
    for pq_path in parquets:
        for r in _parquet_rows(pq_path):
            iid = f"{i:03d}"
            item = {"id": iid, "split": "test", "row": i}
            for col, key in (("image", "image"), ("image_imslp", "image"), ("image_mscore", "image_rendered")):
                if r.get(col):
                    b = r[col]["bytes"]
                    ip = os.path.join(base, "images" if key == "image" else "images_rendered", iid + _image_ext(b))
                    _write(ip, b, "wb")
                    item[key] = ip
            if r.get("musicxml"):
                xp = os.path.join(base, "truth", iid + ".musicxml")
                _write(xp, r["musicxml"])
                item["musicxml"] = xp
            if r.get("index") is not None:
                item["index"] = r["index"]
            lines.append(item)
            i += 1
    _write(idx, "".join(json.dumps(x) + "\n" for x in lines))
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the real_bench folder (downloads/, data/)")
    ap.add_argument("--sets", default="olimpic_scanned,grandstaff,camera_grandstaff,polish")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    dl = os.path.join(a.root, "downloads")
    for s in a.sets.split(","):
        if s == "olimpic_scanned":
            p = prep_olimpic(a.root, a.force)
        elif s == "grandstaff":
            p = prep_grandstaff(a.root, a.force, s, os.path.join(dl, "grandstaff", "test-00000-of-00001.parquet"))
        elif s == "camera_grandstaff":
            p = prep_grandstaff(a.root, a.force, s,
                                os.path.join(dl, "camera_grandstaff", "test-00000-of-00001.parquet"))
        elif s == "polish":
            p = prep_polish(a.root, a.force, os.path.join(dl, "polish", "train-00000-of-00001.parquet"))
        elif s in ("lieder", "string_quartets", "imslp_piano"):
            p = prep_legato(a.root, a.force, s)
        else:
            raise SystemExit(f"unknown set {s}")
        print(p)


if __name__ == "__main__":
    main()
