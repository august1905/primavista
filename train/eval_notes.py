"""Score the whole reader (network + rhythm solver) on the bench: notes, bars.

    python train/eval_notes.py [--workers 3] [--context] [--out results.json] [--keep DIR]

By default every bench image is read on its own, with nothing carried in from
a previous system. --context gives each line the key and meter in force at its
start (from its truth), as when a whole piece is read in order. Prints a table
per degradation (see scoring.py for the measures); --out keeps every line's
counts, to compare two runs line by line; --keep DIR keeps every line's
MusicXML as DIR/NNNN.musicxml (for train/eval_marks.py --xml DIR)."""
import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
BENCH = os.path.join(os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data"), "bench")


def truth_state(gt):
    """The key and meter in force at the start of a line read in order (what
    the reader would carry in had the previous line been read right)."""
    if not gt["measures"] or (gt["source"].get("page", 1) == 1 and gt["source"].get("system", 0) == 0):
        return {}
    m0 = gt["measures"][0]
    st = {"fifths": m0.get("key"), "seen": True}
    meter = m0.get("meter") or []
    if len(meter) >= 2 and meter[0] is not None:
        try:
            num = sum(int(p) for p in str(meter[0]).split("+"))
        except ValueError:
            num = None
        if num:
            st["time"] = [num, int(meter[1])]
            if len(meter) > 2 and meter[2] in ("common", "cut"):
                st["time_symbol"] = meter[2]
    # a meter no bar agrees with (a score with no time signature gets 4/4 in
    # the truth): none is in force
    lens = [m.get("len") for m in gt["measures"] if m.get("len") is not None]
    if "time" in st and len(lens) >= 2:
        nom = Fraction(st["time"][0] * 4, st["time"][1])
        if all(Fraction(str(L)) != nom for L in lens):
            st.pop("time", None)
            st.pop("time_symbol", None)
    return st


def one(job):
    stem, context, keep = job
    import torch
    import musicxml_events
    import scoring
    from primavista import detections, musicxml, reader
    with open(stem + ".json", encoding="utf-8") as f:
        gt = json.load(f)
    pred, err = None, ""
    try:
        model = reader.load_model(log=lambda *_: None)
        torch.set_num_threads(3)
        state = truth_state(gt) if context else {}
        res, _, _ = reader.read_array(detections.read_gray(stem + ".png"), model, state=state)
        with tempfile.TemporaryDirectory() as d:
            xml = musicxml.write(res, os.path.join(d, "s.musicxml"))
            pred = musicxml_events.read_chunk([xml], gt["layout"]["n_staves"])
            if keep:
                import shutil
                shutil.copyfile(xml, os.path.join(keep, os.path.basename(stem) + ".musicxml"))
    except Exception as e:  # noqa: BLE001 - a failed read scores zero
        err = f"{type(e).__name__}: {e}"
    kind = (gt.get("degradation") or {}).get("kind", "clean")
    return os.path.basename(stem), kind, scoring.compare(pred, scoring.truth_measures(gt)), err


def main():
    import scoring
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--context", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--keep", metavar="DIR", help="keep each line's MusicXML here")
    a = ap.parse_args()
    if a.keep:
        os.makedirs(a.keep, exist_ok=True)
    stems = sorted(os.path.join(BENCH, f[:-5]) for f in os.listdir(BENCH) if f.endswith(".json") and f[:-5].isdigit())
    with ProcessPoolExecutor(a.workers) as ex:
        got = list(ex.map(one, [(s, a.context, a.keep) for s in stems]))
    for i, _, _, err in got:
        if err:
            print(f"{i}: {err}", file=sys.stderr)
    for kind in ("clean", "scan", "video", "all"):
        cs = [c for _, k, c, _ in got if kind in (k, "all")]
        if cs:
            s = scoring.summarize(cs)
            print(f"{kind:6} {len(cs):4} systems  note F1 {s['pitch_onset']['F1']:.4f}  exact bars "
                  f"{s['exact_bar_rate']:.4f}  failed {s['read_failed']}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(got, f)


if __name__ == "__main__":
    main()
