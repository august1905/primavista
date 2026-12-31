"""The text reader's mined glossary: words of directions printed in many
scores of the benchmark-checked PDMX pool (train_v3/pdmx_pool.jsonl), for
primavista.text.MINED_TERMS (the reader's spelling) and the training text.

    python train/text_glossary.py mine  --out counts.json [--n 49684]
    python train/text_glossary.py terms --counts counts.json [--min-scores 10]

mine counts, per <direction><words> text, the scores it is printed in;
terms keeps the texts of at least --min-scores scores that are words (letters,
spaces, periods; three letters or more), not roman numerals, chord or key
names, nor names of people (several capitalised words none of which is a
word of the reader's own terms), and prints them for MINED_TERMS."""
import argparse
import json
import os
import random
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
DATA = os.environ.get("PRIMAVISTA_DATA", "")


def mine(n, out):
    pool = [json.loads(x) for x in open(os.path.join(DATA, "train_v3", "pdmx_pool.jsonl"), encoding="utf-8")]
    random.Random(0).shuffle(pool)
    cnt, seen = Counter(), 0
    for rec in pool[:n]:
        try:
            z = zipfile.ZipFile(os.path.join(DATA, "sources", rec["mxl"]))
            names = [x for x in z.namelist() if x.endswith(".xml") and not x.startswith("META")]
            root = ET.fromstring(z.read(names[0]))
        except Exception:  # noqa: BLE001 - an unreadable score is skipped
            continue
        seen += 1
        texts = set()
        for d in root.iter("direction"):
            for w in d.iter("words"):
                t = re.sub(r"\s+", " ", unicodedata.normalize("NFC", w.text or "").strip())
                if 2 <= len(t) <= 40:
                    texts.add(t)
        cnt.update(texts)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"scores": seen, "counts": cnt.most_common()}, f, ensure_ascii=False)
    print(f"{seen} scores, {len(cnt)} texts")


WORDS = re.compile(r"[^\W\d_]+(?:[ .'\-][^\W\d_]*)*\.?")
ROMAN = re.compile(r"[IVXLivxl]+\.?")
CHORD = re.compile(r"[A-G][b#]?(m|M|maj|min)?\.?|.*\b(major|minor|dur|moll)\b.*", re.I)


def terms(counts, min_scores):
    from primavista import text
    base = {w.lower().strip(".") for t in text.BASE_TERMS for w in t.split(" ")}
    out = []
    for t, n in counts:
        if n < min_scores or not WORDS.fullmatch(t) or sum(c.isalpha() for c in t) < 3:
            continue
        if ROMAN.fullmatch(t) or CHORD.fullmatch(t):
            continue
        toks = [w for w in t.replace(".", " ").split() if w]
        if len(toks) >= 2 and all(w[:1].isupper() for w in toks) and not any(w.lower() in base for w in toks):
            continue                       # a person's name
        if not all(c in text.CHAR_INDEX for c in t):
            continue
        out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--out", required=True)
    m.add_argument("--n", type=int, default=49684)
    t = sub.add_parser("terms")
    t.add_argument("--counts", required=True)
    t.add_argument("--min-scores", type=int, default=10)
    a = ap.parse_args()
    if a.cmd == "mine":
        mine(a.n, a.out)
    else:
        with open(a.counts, encoding="utf-8") as f:
            d = json.load(f)
        ts = terms(d["counts"], a.min_scores)
        print(f"# {len(ts)} texts printed in at least {a.min_scores} of {d['scores']} scores", file=sys.stderr)
        print("|".join(ts))


if __name__ == "__main__":
    main()
