"""LMX scorer for system-level benchmarks (OLiMPiC, GrandStaff-LMX).

Runs in the OLiMPiC tools venv (zss, Levenshtein), with OLiMPiC's own
linearizer and TEDn code (github.com/ufal/olimpic-icdar24, pinned commit):

    <venv-olimpic python> -I train/realbench_lmx.py --olimpic <repo> --jobs jobs.json --out scores.json [--tedn]

jobs.json: [{"id", "pred": MusicXML path or null, "gold_lmx": path, "gold_xml": path}].
Every prediction is normalised (realbench_convert.normalize: one part, two
staves, MuseScore voice numbers) and linearised with OLiMPiC's Linearizer.
Writes per item: pred_lmx, gold token count, Levenshtein errors and, with
--tedn, TEDn (flavor "lmx": the gold pruned to what LMX encodes) edit and gold
costs. SER over a set = sum(errors) / sum(gold tokens), as zeus/ser_metric.py.
"""
import argparse
import io
import json
import os
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realbench_convert as conv  # noqa: E402


def linearize(xml_text, Linearizer, normalize=True):
    root = ET.fromstring(xml_text)
    if normalize:
        root = conv.normalize(root)
    else:
        conv._strip_ns(root)
    part = root.find("part")
    if part is None:
        return ""
    err = io.StringIO()
    lin = Linearizer(errout=err, fail_on_unknown_tokens=False)
    lin.process_part(part)
    return " ".join(lin.output_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--olimpic", required=True, help="the olimpic-icdar24 repository")
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tedn", action="store_true", help="also TEDn (slow: seconds to minutes per system)")
    ap.add_argument("--no-normalize", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.olimpic)
    from app.linearization.Linearizer import Linearizer
    TEDn_lmx_xml = None
    if a.tedn:
        from app.evaluation.TEDn_lmx_xml import TEDn_lmx_xml
    with open(a.jobs, encoding="utf-8") as f:
        jobs = json.load(f)
    out = []
    for j in jobs:
        with open(j["gold_lmx"], encoding="utf-8") as f:
            gold = f.read().strip()
        r = {"id": j["id"], "gold_tokens": len(gold.split())}
        pred = ""
        if j.get("pred") and os.path.isfile(j["pred"]):
            try:
                with open(j["pred"], encoding="utf-8") as f:
                    pred = linearize(f.read(), Linearizer, not a.no_normalize)
            except Exception as e:  # noqa: BLE001 - an unreadable reading scores as empty
                r["lin_error"] = f"{type(e).__name__}: {e}"
        r["pred_lmx"] = pred
        r["errors"] = conv.levenshtein(gold.split(), pred.split())
        if TEDn_lmx_xml is not None:
            t = time.perf_counter()
            with open(j["gold_xml"], encoding="utf-8") as f:
                gx = f.read()
            try:
                res = TEDn_lmx_xml(pred, gx, flavor="lmx")
                r["tedn_edit"], r["tedn_gold"] = res.edit_cost, res.gold_cost
            except Exception as e:  # noqa: BLE001
                r["tedn_error"] = f"{type(e).__name__}: {e}"
            r["tedn_seconds"] = round(time.perf_counter() - t, 2)
        out.append(r)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
