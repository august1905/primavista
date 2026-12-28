"""OMR-NED scorer (page-level benchmarks), with Legato's pinned musicdiff fork.

Runs in the musicdiff tools venv (efficient-musicdiff @3d21fe8, music21 9.9.1,
converter21 4.0.1, the versions Legato 2 pins for its published numbers):

    <venv-musicdiff python> -I train/realbench_omrned.py --jobs jobs.json --out scores.json

jobs.json: [{"id", "pred": path or null, "gold": path}]; any format music21 +
converter21 read (.musicxml, .krn, .mei). Each pair is scored with musicdiff's
own per-file OMR-NED routine (the one `python -m musicdiff
--ml_training_evaluation` runs over folders; called directly here because the
folder mode needs the prediction and the truth to have the same file name and
so the same format). A missing or unreadable prediction counts as an empty
score (every truth symbol deleted), as in musicdiff's folder mode.
Set OMR-NED = sum(edit distances) / sum(pred + gold symbols), as musicdiff's
own overall score.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--detail", default=None, help="musicdiff -i detail level name (default: musicdiff's default)")
    a = ap.parse_args()
    import converter21
    import musicdiff
    from musicdiff import DetailLevel
    converter21.register()
    detail = DetailLevel.Default
    if a.detail:
        detail = getattr(DetailLevel, a.detail)
    with open(a.jobs, encoding="utf-8") as f:
        jobs = json.load(f)
    out = []
    tmp = tempfile.mkdtemp(prefix="omrned-")
    try:
        empty = os.path.join(tmp, "empty.musicxml")
        with open(empty, "w", encoding="utf-8") as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n<score-partwise version="4.0"><part-list>'
                    '<score-part id="P1"><part-name/></score-part></part-list><part id="P1">'
                    '<measure number="1"/></part></score-partwise>\n')
        for j in jobs:
            t = time.perf_counter()
            pred = j.get("pred") if j.get("pred") and os.path.isfile(j["pred"]) else empty
            r = {"id": j["id"], "pred_missing": pred == empty}
            try:
                m = musicdiff._diff_omr_ned_metrics(predpath=pred, gtpath=j["gold"], detail=detail)
            except Exception as e:  # noqa: BLE001
                m = None
                r["error"] = f"{type(e).__name__}: {e}"
            if m is not None:
                r.update({"gold_syms": m.gt_numsyms, "pred_syms": m.pred_numsyms, "edit": m.omr_edit_distance,
                          "omr_ned": m.omr_ned, "by_kind": m.edit_distances_dict})
            r["seconds"] = round(time.perf_counter() - t, 2)
            out.append(r)
            print(j["id"], r.get("omr_ned"), r["seconds"], file=sys.stderr, flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
