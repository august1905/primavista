"""Bar arithmetic after the sequence reader: unmarked tuplets.

    python train/seq_post.py --run <results>/<seq run> --out <results>/<new run> --sets olimpic_dev

Takes a reading made by train/real_bench.py --engine seq (<run>/<set>/pred/
<id>.tokens.json, the N best per system), applies
primavista.seq.tuplets.infer_tuplets to the best reading of every system and
writes <out>/<set>/pred/<id>.musicxml (and .tokens.json) with items.jsonl, so
that real_bench.py --run <new run> --no-read scores it with the official tools.
An item without tokens (a failed reading) keeps its MusicXML, if any.
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE)]

from primavista.seq import tokens as T  # noqa: E402
from primavista.seq.tuplets import infer_tuplets  # noqa: E402


def post_set(src, dst):
    """One set folder -> the same with tuplets inferred. -> counts."""
    sp, dp = os.path.join(src, "pred"), os.path.join(dst, "pred")
    os.makedirs(dp, exist_ok=True)
    n = {"items": 0, "systems": 0, "systems_changed": 0, "groups": 0}
    for name in sorted(os.listdir(sp)):
        if not name.endswith(".musicxml"):
            continue
        n["items"] += 1
        stem = name[:-len(".musicxml")]
        tj = os.path.join(sp, stem + ".tokens.json")
        if not os.path.isfile(tj):
            shutil.copyfile(os.path.join(sp, name), os.path.join(dp, name))
            continue
        with open(tj, encoding="utf-8") as f:
            systems = json.load(f)
        best = []
        for nb in systems:
            toks = nb[0]["tokens"].split() if nb else []
            new, k = infer_tuplets(toks, report=True)
            n["systems"] += 1
            n["systems_changed"] += bool(k)
            n["groups"] += k
            if nb:
                nb[0] = dict(nb[0], tokens=" ".join(new), tuplets_inferred=k)
            best.append(new)
        with open(os.path.join(dp, name), "w", encoding="utf-8") as f:
            f.write(T.tokens_to_musicxml([t for s in best for t in s]))
        with open(os.path.join(dp, stem + ".tokens.json"), "w", encoding="utf-8") as f:
            json.dump(systems, f)
    if os.path.isfile(os.path.join(src, "items.jsonl")):
        shutil.copyfile(os.path.join(src, "items.jsonl"), os.path.join(dst, "items.jsonl"))
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="results folder of the seq reading")
    ap.add_argument("--out", required=True, help="results folder to write")
    ap.add_argument("--sets", default="olimpic_dev")
    a = ap.parse_args()
    for s in a.sets.split(","):
        n = post_set(os.path.join(a.run, s), os.path.join(a.out, s))
        print(json.dumps({"set": s, **n}))


if __name__ == "__main__":
    main()
