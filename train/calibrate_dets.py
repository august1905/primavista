"""Calibrate the network's detection scores (detections.calibration).

    python train/calibrate_dets.py --train lists.dets.jsonl [--test bench.dets.jsonl]
                                   [--out primavista/models/calibration.json]

Input: attribution.py --lists writes, next to the lists, NAME.dets.jsonl:
per line the detections of the confusable classes (net.alt_families) with
their score, the true class at their place and whether they are right.

* per class: an isotonic map score -> P(the detection is a right object of
  its class) (classes with fewer than --min samples keep their score);
* per family: an isotonic map from an alternative class's score at a peak
  -> P(the object there is of that class).

Reports the expected calibration error before (the raw score) and after."""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE)]
from primavista import net  # noqa: E402
from primavista.detections import NAMES  # noqa: E402

FAM_OF = {NAMES[k]: i for i, f in enumerate(net.alt_families(NAMES)) for k in f}


def load(paths):
    dets = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    dets += json.loads(line)["dets"]
    return dets


def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    e = 0.0
    for b in range(bins):
        m = (p >= b / bins) & ((p < (b + 1) / bins) if b < bins - 1 else (p <= 1))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def samples(dets):
    cls, alt = defaultdict(list), defaultdict(list)
    for c, s, here, ok, alts in dets:
        cls[c].append((s, ok))
        for a, sa in alts:
            alt[FAM_OF.get(a, -1)].append((sa, int(here == a)))
    return cls, alt


def fit_iso(pairs):
    from sklearn.isotonic import IsotonicRegression
    x = np.array([p for p, _ in pairs], float)
    y = np.array([t for _, t in pairs], float)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(x, y)
    return {"x": [round(float(v), 5) for v in iso.X_thresholds_], "y": [round(float(v), 5) for v in iso.y_thresholds_]}


def apply(m, s):
    return float(np.interp(s, m["x"], m["y"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--min", type=int, default=30)
    ap.add_argument("--out")
    a = ap.parse_args()
    cls, alt = samples(load(a.train))
    out = {"classes": {}, "alts": {}, "alt_family": {}}
    for c, pairs in sorted(cls.items()):
        if len(pairs) >= a.min and 0 < sum(t for _, t in pairs) < len(pairs):
            out["classes"][c] = fit_iso(pairs)
    for f, pairs in sorted(alt.items()):
        if f >= 0 and len(pairs) >= a.min and 0 < sum(t for _, t in pairs):
            out["alts"][str(f)] = fit_iso(pairs)
    out["alt_family"] = {n: str(f) for n, f in FAM_OF.items() if str(f) in out["alts"]}
    print(f"train: {sum(len(v) for v in cls.values())} detections, {len(out['classes'])} classes calibrated, "
          f"{sum(len(v) for v in alt.values())} alternatives, {len(out['alts'])} families")
    for name, paths in (("train", a.train), ("test", a.test)):
        if not paths:
            continue
        c2, a2 = samples(load(paths))
        raw, cal, ys = [], [], []
        for c, pairs in c2.items():
            for s, t in pairs:
                raw.append(s)
                cal.append(apply(out["classes"][c], s) if c in out["classes"] else s)
                ys.append(t)
        araw, acal, ay = [], [], []
        for f, pairs in a2.items():
            for s, t in pairs:
                araw.append(s)
                acal.append(apply(out["alts"][str(f)], s) if str(f) in out["alts"] else s)
                ay.append(t)
        print(f"  {name}: detections {len(ys)} (right {np.mean(ys):.3f})  ECE raw {ece(raw, ys):.4f} -> "
              f"calibrated {ece(cal, ys):.4f};  alternatives {len(ay)} (right {np.mean(ay) if ay else 0:.4f})  "
              f"ECE raw {ece(araw, ay) if ay else 0:.4f} -> {ece(acal, ay) if ay else 0:.4f}")
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, separators=(",", ":"))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
