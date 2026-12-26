"""Score the whole reader (network + rhythm solver) on the bench: notes, bars.

    python train/eval_notes.py [--workers 3]

Every bench image is read on its own, with nothing carried in from a previous
system. Prints a table per degradation (see scoring.py for the measures)."""
import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
BENCH = os.path.join(os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data"), "bench")


def one(stem):
    import torch
    import musicxml_events
    import scoring
    from primavista import detections, musicxml, reader
    with open(stem + ".json", encoding="utf-8") as f:
        gt = json.load(f)
    pred = None
    try:
        model = reader.load_model(log=lambda *_: None)
        torch.set_num_threads(3)
        res, _, _ = reader.read_array(detections.read_gray(stem + ".png"), model)
        with tempfile.TemporaryDirectory() as d:
            xml = musicxml.write(res, os.path.join(d, "s.musicxml"))
            pred = musicxml_events.read_chunk([xml], gt["layout"]["n_staves"])
    except Exception as e:  # noqa: BLE001 - a failed read scores zero
        print(f"{os.path.basename(stem)}: {type(e).__name__}: {e}", file=sys.stderr)
    return (gt.get("degradation") or {}).get("kind", "clean"), scoring.compare(pred, scoring.truth_measures(gt))


def main():
    import scoring
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    stems = sorted(os.path.join(BENCH, f[:-5]) for f in os.listdir(BENCH) if f.endswith(".json") and f[:-5].isdigit())
    with ProcessPoolExecutor(a.workers) as ex:
        got = list(ex.map(one, stems))
    for kind in ("clean", "scan", "video", "all"):
        cs = [c for k, c in got if kind in (k, "all")]
        if cs:
            print(kind, len(cs), json.dumps(scoring.summarize(cs)))


if __name__ == "__main__":
    main()
