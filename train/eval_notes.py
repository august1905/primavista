"""Score the whole reader (network + rhythm solver) on a bench: notes, bars.

    python train/eval_notes.py [--workers 3] [--context] [--bench DIR] [--model FILE] [--out results.json] [--keep DIR]

By default every bench image is read on its own, with nothing carried in from
a previous system. --context gives each line the key and meter in force at its
start (from its truth), as when a whole piece is read in order. Prints a table
per degradation (see scoring.py for the measures); --out keeps every line's
counts, to compare two runs line by line.

The bench folder is --bench, else $PRIMAVISTA_BENCH, else <data>/bench (bench
v1). Other benches made by make_eval.py (bench_v2, ablation, rareval) have the
same layout: NNNN.png (degraded), NNNN.json (truth, with "degradation").
--model reads with another network file (default: the shipped one). --keep DIR keeps
every line's MusicXML as DIR/NNNN.musicxml (for train/eval_marks.py --xml DIR) and
the texts it read as DIR/NNNN.texts.json (train/eval_text.py bench DIR).
--threads defaults to $PRIMAVISTA_THREADS, else 3."""
import argparse
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from primavista.threads import cap_blas  # noqa: E402

cap_blas()                   # before NumPy loads: one BLAS thread, not a buffer per core

DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data")
BENCH = os.environ.get("PRIMAVISTA_BENCH") or os.path.join(DATA, "bench")
KINDS = ("clean", "scan", "video")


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
    stem, context = job[:2]
    model_path = job[2] if len(job) > 2 else None
    threads = job[3] if len(job) > 3 else 3
    keep = job[4] if len(job) > 4 else None
    import torch
    import musicxml_events
    import scoring
    from primavista import detections, musicxml, reader
    with open(stem + ".json", encoding="utf-8") as f:
        gt = json.load(f)
    pred, err = None, ""
    cpu0, wall0 = time.process_time(), time.perf_counter()
    try:
        model = reader.load_model(model_path, log=lambda *_: None)
        torch.set_num_threads(threads)
        cpu0, wall0 = time.process_time(), time.perf_counter()
        state = truth_state(gt) if context else {}
        res, _, _ = reader.read_array(detections.read_gray(stem + ".png"), model, state=state)
        with tempfile.TemporaryDirectory() as d:
            xml = musicxml.write(res, os.path.join(d, "s.musicxml"))
            pred = musicxml_events.read_chunk([xml], gt["layout"]["n_staves"])
            if keep:
                import shutil
                shutil.copyfile(xml, os.path.join(keep, os.path.basename(stem) + ".musicxml"))
                with open(os.path.join(keep, os.path.basename(stem) + ".texts.json"), "w", encoding="utf-8") as f:
                    json.dump(reader.report(res)["texts"], f, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001 - a failed read scores zero
        err = f"{type(e).__name__}: {e}"
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    kind = (gt.get("degradation") or {}).get("kind", "clean")
    counts = scoring.compare(pred, scoring.truth_measures(gt))
    counts["cpu_s"], counts["wall_s"] = round(cpu, 3), round(wall, 3)
    return os.path.basename(stem), kind, counts, err


def bench_stems(bench, ids=None):
    stems = sorted(os.path.join(bench, f[:-5]) for f in os.listdir(bench)
                   if f.endswith(".json") and f[:-5].isdigit())
    if ids is not None:
        ids = set(ids)
        stems = [s for s in stems if os.path.basename(s) in ids]
    return stems


def run(bench=BENCH, context=False, workers=3, model=None, threads=3, ids=None, keep=None):
    """Read every line of a bench -> [(id, kind, counts, error)] in id order."""
    stems = bench_stems(bench, ids)
    if keep:
        os.makedirs(keep, exist_ok=True)
    jobs = [(s, context, model, threads, keep) for s in stems]
    if workers <= 1:
        return [one(j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(one, jobs))


def missed(counts):
    return int(round(counts.get("n_truth", 0) - counts.get("tp_po", 0)))


def table(got):
    """{kind: summary + missed} for clean / scan / video / all."""
    import scoring
    out = {}
    for kind in KINDS + ("all",):
        cs = [c for _, k, c, _ in got if kind in (k, "all")]
        if cs:
            s = scoring.summarize(cs)
            s["missed"] = sum(missed(c) for c in cs)
            out[kind] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("PRIMAVISTA_THREADS") or 3),
                    help="torch threads per worker")
    ap.add_argument("--context", action="store_true")
    ap.add_argument("--bench", default=BENCH, help="bench folder (default $PRIMAVISTA_BENCH or <data>/bench)")
    ap.add_argument("--model", default=None, help="network file (default: the shipped model)")
    ap.add_argument("--out")
    ap.add_argument("--keep", metavar="DIR", help="keep each line's MusicXML here")
    a = ap.parse_args()
    got = run(a.bench, a.context, a.workers, a.model, a.threads, keep=a.keep)
    for i, _, _, err in got:
        if err:
            print(f"{i}: {err}", file=sys.stderr)
    for kind, s in table(got).items():
        print(f"{kind:6} {s['systems']:4} systems  note F1 {s['pitch_onset']['F1']:.4f}  exact bars "
              f"{s['exact_bar_rate']:.4f}  missed {s['missed']}  failed {s['read_failed']}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(got, f)


if __name__ == "__main__":
    main()
