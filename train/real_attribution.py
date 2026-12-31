"""Where the rhythm goes wrong on real scans: train/attribution.py's error
attribution on a real-image set whose truth is a score (OLiMPiC dev).

    python train/real_attribution.py --set olimpic_dev --out NAME [--data <real_bench>]
        [--limit N] [--workers 2] [--cache DIR] [--lists]

Each system is read the way train/real_bench.py reads it (page pipeline,
system read alone). The truth has no glyph positions, so the reader's notes
are matched to the truth's by pitch: in a bar, the k-th note of a pitch
(left to right) takes the k-th truth note of that pitch (by onset) when both
have as many; other notes stay free. With that partial truth the solver is
forced (rhythm.solve force=) as in attribution.py, and each bar whose pitches
are right but whose timing is wrong is classified:

  candidate  the true timing cannot be built from the solver's input (why:
             a duration not offered (beams/flags, head, dots, tuplet), a
             chord split in two, voice chains, columns / bar)
  model      it can, at a higher cost than the reading taken (the costs)
  search     it can, at a lower cost (the search missed it)

Bars whose read notes miss some of the truth's (none extra) while the
solver's input held them all ("notes: dropped by the solver") are
classified the same way: why the solver could not keep them.

with flags: read longer (overfull) or shorter than the truth's bar, read
without a time signature, tuplets in the truth's bar, and for a reading
longer than its time signature whether one that fits was there and right.
Bars compare each bar's own notes (ties not joined; graces left out).

Writes NAME.jsonl (one record per system), NAME.txt (the tables) and, with
--lists, NAME.lists.jsonl (each bar's N best readings with their features,
as train/learn_costs.py reads them: --test NAME.lists.jsonl). The data is
for evaluation only: never train on it. The test split is refused.
"""
import argparse
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import attribution  # noqa: E402

REFUSED = {"olimpic_test"}
WTYPE = {"breve": "breve", "whole": "1", "half": "2", "quarter": "4", "eighth": "8", "16th": "16",
         "32nd": "32", "64th": "64", "128th": "128"}


def _q(x):
    return F(x).limit_denominator(10000)


def bar_notes(meas, with_info=False):
    """A read_chunk measure's own notes: [(staff, midi, onset, dur[, info])]
    in quarters, ties not joined, graces left out."""
    from music21 import harmony
    import musicxml_events as mx
    out = []
    for s, row in enumerate(meas["staves"]):
        if not row:
            continue
        m21 = row["m21"]
        for k, n in enumerate(m21.recurse().notes):
            if isinstance(n, harmony.ChordSymbol) or n.duration.isGrace:
                continue
            off, ql = _q(n.getOffsetInHierarchy(m21)), _q(n.quarterLength)
            d = n.duration
            info = {"tuplet": bool(d.tuplets), "wdur": WTYPE.get(d.type, "?"), "dots": d.dots, "chord": f"{s}:{k}"}
            # the spelled step of each member (diatonic note number): a head on
            # the wrong line and a wrong accidental differ by it, not by semitones
            dia = {int(x.pitch.midi): x.pitch.diatonicNoteNum for x in (n.notes if hasattr(n, "notes") else [n])
                   if getattr(x, "pitch", None) is not None}
            for midi, _ in mx._member_ties(n):
                out.append((s, int(midi), off, ql, dict(info, dia=dia.get(int(midi)))) if with_info
                           else (s, int(midi), off, ql))
    return out


class RealMatch:
    """attribution.Match for a truth that is only a score: the reader's notes
    -> truth notes by pitch order within aligned bars; rests stay free."""
    partial = True

    def __init__(self):
        self.mpos, self.rest2truth, self.by_head = {}, {}, {}

    def note_of(self, h):
        return self.by_head.get(id(h))

    def add_bar(self, ti, m, tnotes):
        self.mpos[ti] = ti
        evs = [e for e in ((getattr(m, "solve_ctx", None) or {}).get("solvable") or []) if e.kind == "chord"]
        pred, truth = defaultdict(list), defaultdict(list)
        for e in evs:
            for n in e.notes:
                pred[n.midi].append((e.x, id(n.gid)))
        for s, midi, on, du, info in tnotes:
            truth[midi].append((on, s, du, info))
        for midi, ps in pred.items():
            ts = truth.get(midi, [])
            if len(ts) != len(ps):
                continue
            for (_, hid), (on, s, du, info) in zip(sorted(ps), sorted(ts, key=lambda t: (t[0], t[1]))):
                self.by_head[hid] = {"measure": ti, "onset": str(on), "dur": str(du), "id": f"{ti}:{info['chord']}:{midi}",
                                     "chord": f"{ti}:{info['chord']}", "tuplet": info["tuplet"],
                                     "wdur": info["wdur"], "dots": info["dots"]}


def pitch_diffs(tn, pn):
    """Wrong pitches of a bar by kind: truth and read notes (midi, onset,
    duration[, diatonic step]) at the same onset that are not in both, paired
    nearest pitch first. With the spelled steps of both: {"accidental": n
    (same line, another alteration: a note's accidental or the key),
    "octave": n (7 or 14 steps: clef or ottava), "step": n (a head or clef
    on another line)}. Without them, by semitones: 1-2 apart "semitone",
    12 or 24 "octave", else "step"."""
    t_on, p_on = {}, {}
    dia = {}
    for side, notes, by in ((0, tn, t_on), (1, pn, p_on)):
        for x in notes:
            by.setdefault(x[1], Counter())[x[0]] += 1
            if len(x) > 3 and x[3] is not None:
                dia[(side, x[1], x[0])] = x[3]
    out = Counter()
    for on in set(t_on) & set(p_on):
        miss = sorted((t_on[on] - p_on[on]).elements())
        ext = sorted((p_on[on] - t_on[on]).elements())
        pairs = sorted(((abs(a - b), i, j) for i, a in enumerate(miss) for j, b in enumerate(ext)))
        used_i, used_j = set(), set()
        for d, i, j in pairs:
            if i in used_i or j in used_j:
                continue
            used_i.add(i)
            used_j.add(j)
            da, db = dia.get((0, on, miss[i])), dia.get((1, on, ext[j]))
            if da is not None and db is not None:
                ds = abs(da - db)
                out["accidental" if ds == 0 else "octave" if ds in (7, 14) and d in (12, 24) else "step"] += 1
            else:
                out["semitone" if d in (1, 2) else "octave" if d in (12, 24) else "step"] += 1
    return dict(out)


def read_system(gray, model):
    """real_bench.read_system_image, keeping the assembler."""
    import real_bench
    from primavista import pages, reader
    padded = real_bench.pad_white(gray)
    page = pages.prepare_page(pages.PageSource("system", padded), 2)
    crops = page.crops()
    if not crops:
        raise ValueError("no system found")
    keep = []
    res, _, _ = reader.read_array(pages.central_system(page, 2)[0], model, state={}, assembler=keep)
    return res, keep[0]


def _xml_bars(path):
    """Number of <measure> elements of the first part of a MusicXML file."""
    import xml.etree.ElementTree as ET
    part = ET.parse(path).getroot().find("part")
    return 0 if part is None else len(part.findall("measure"))


def one(job):
    item, set_name, want_lists, cache = job
    import torch
    import musicxml_events
    import scoring
    from primavista import detections, musicxml, reader
    torch.set_num_threads(2)
    if cache:
        import netcache
        netcache.install(cache)
    model = reader.load_model(log=lambda *_: None)
    rec = {"id": item["id"], "bars": []}
    truth = musicxml_events.read_chunk([item["musicxml"]], 2)
    if truth is None:
        rec["error"] = "truth unreadable"
        return rec, []
    try:
        gray = detections.read_gray(item["image"])
        res, a = read_system(gray, model)
        with tempfile.TemporaryDirectory() as td:
            px = os.path.join(td, "pred.musicxml")
            musicxml.write(res, px)
            pred = musicxml_events.read_chunk([px], 2)
            n_xml = _xml_bars(px)
    except Exception as e:  # noqa: BLE001 - a failed system is recorded
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["score"] = scoring.compare(None, truth)
        return rec, []
    rec["score"] = scoring.compare(pred, truth)
    rec["staves"] = len(getattr(a, "staves", []) or []) or None
    rec["meter"] = "inferred" if getattr(res, "time_inferred", False) else ("read" if res.time else "none")
    rec["time"], rec["truth_time"] = res.time and list(res.time), truth.get("time") and list(truth["time"])
    T = truth["measures"]
    P = pred["measures"] if pred else []
    same = n_xml == len(res.measures)
    rec["same_count"] = same
    pairs = scoring.align(truth, pred) if P else [(i, None) for i in range(len(T))]
    mt = RealMatch()
    tnotes = {ti: bar_notes(T[ti], True) for ti in range(len(T))}
    for ti, pj in pairs:
        if ti is not None and pj is not None and same:
            mt.add_bar(ti, res.measures[P[pj]["index"]], tnotes[ti])
    lists = []
    for ti, pj in pairs:
        if ti is None:
            rec["bars"].append({"ti": None, "extra": True})
            continue
        tn = [(mi, on, du) for _, mi, on, du, _ in tnotes[ti]]
        b = {"ti": ti, "pi": pj, "tlen": float(T[ti]["len"]),
             "tuplet": any(t[4]["tuplet"] for t in tnotes[ti]), "n": len(tn)}
        if pj is None:
            b.update(exact=False, primary="barlines: bar missing")
            rec["bars"].append(b)
            continue
        pn = [(mi, on, du) for _, mi, on, du in bar_notes(P[pj])]
        b["plen"] = float(P[pj]["len"])
        exact = Counter(tn) == Counter(pn)
        b["exact"] = exact
        tp, pp = Counter(mi for mi, _, _ in tn), Counter(mi for mi, _, _ in pn)
        b["missing"], b["extra_notes"] = sum((tp - pp).values()), sum((pp - tp).values())
        if b["missing"] and b["extra_notes"]:
            b["pitch_diff"] = pitch_diffs([(mi, on, du, inf.get("dia")) for _, mi, on, du, inf in tnotes[ti]],
                                          [(mi, on, du, inf.get("dia")) for _, mi, on, du, inf in
                                           bar_notes(P[pj], with_info=True)])
        m = res.measures[P[pj]["index"]] if same else None
        r, li = {}, None
        if m is not None and b["missing"] and not b["extra_notes"]:
            # notes the solver dropped: all of the truth's pitches were in its input
            sin = Counter(n.midi for e in ((getattr(m, "solve_ctx", None) or {}).get("solvable") or [])
                          if e.kind == "chord" for n in e.notes)
            b["dropped"] = not (tp - sin)
        if m is not None and not b["extra_notes"] and (not b["missing"] or b.get("dropped")):
            # the timing of bars whose pitches are right (fewer readings than
            # on generated lines: dense piano bars are slow to search)
            try:
                r, li = attribution.analyse_bar(a, mt, m, want_lists, n_alt=15, max_variants=4)
            except Exception as e:  # noqa: BLE001
                r = {"timing": "error", "err": f"{type(e).__name__}: {e}"}
        if m is not None:
            b["meter"] = "none" if m.nominal is None else "known"
            b.update({k: r[k] for k in ("timing", "why", "rank", "cost", "forced_cost", "top_bad", "n_best",
                                        "overfull") if k in r})
            if want_lists:
                lists.append({"line": item["id"], "kind": set_name, "bar": P[pj]["index"], "exact": int(exact),
                              "timing": r.get("timing"), "conf": getattr(m, "conf_feat", None),
                              "heur": float(getattr(m, "heur_conf", m.conf)), "readings": li})
        if not exact:
            if not same:
                prim = "output"
            elif b["missing"] and b["extra_notes"]:
                prim = "notes: wrong pitch"
            elif b["missing"] and b.get("dropped"):
                prim = "notes: dropped by the solver"
            elif b["missing"]:
                prim = "notes: missing"
            elif b["extra_notes"]:
                prim = "notes: extra"
            elif r.get("timing") in ("candidate", "model", "search", "unsolved", "no solver input", "error"):
                prim = "timing: " + r["timing"]
            else:
                prim = "timing: other"
            b["primary"] = prim
        rec["bars"].append(b)
    return rec, lists


def _timing_table(out, title, tim):
    out(f"\n== {title}: {len(tim)}")
    out("  class / why                                  all  overfull  short  no-meter  truth tuplet")
    rows = Counter()
    for b in tim:
        key = b.get("timing", "?") + ((" (" + b["why"] + ")") if b.get("why") else "")
        rows[key] += 1
    for key, v in rows.most_common():
        sel = [b for b in tim if b.get("timing", "?") + ((" (" + b["why"] + ")") if b.get("why") else "") == key]
        ov = sum(1 for b in sel if b.get("plen", 0) > b["tlen"] + 1e-3)
        sh = sum(1 for b in sel if b.get("plen", 0) < b["tlen"] - 1e-3)
        nm = sum(1 for b in sel if b.get("meter") == "none")
        tu = sum(1 for b in sel if b.get("tuplet"))
        out(f"  {key:44} {v:5} {ov:9} {sh:6} {nm:9} {tu:13}")


def report(recs, out=print):
    sys_ok = [r for r in recs if "error" not in r]
    out(f"{len(recs)} systems: {len(sys_ok)} read, {len(recs) - len(sys_ok)} failed "
        f"({Counter(r['error'].split(':')[0] for r in recs if 'error' in r).most_common(4)})")
    out(f"meter: {dict(Counter(r.get('meter') for r in sys_ok))}; bar count off from the XML: "
        f"{sum(1 for r in sys_ok if not r.get('same_count'))}")
    for how in ("read", "inferred"):
        rs = [r for r in sys_ok if r.get("meter") == how and r.get("truth_time")]
        ok = sum(1 for r in rs if r.get("time") and F(r["time"][0], r["time"][1]) == F(*r["truth_time"]))
        out(f"meter {how}: {len(rs)} systems, as long as the truth's {ok}; wrong ones "
            f"{Counter('/'.join(map(str, r['time'] or ['-'])) for r in rs if not r.get('time') or F(r['time'][0], r['time'][1]) != F(*r['truth_time'])).most_common(6)}")
    tp = sum(r["score"].get("tp_pod", 0) for r in recs)
    nt = sum(r["score"].get("n_truth", 0) for r in recs)
    npr = sum(r["score"].get("n_pred", 0) for r in recs)
    tpo = sum(r["score"].get("tp_po", 0) for r in recs)
    out(f"note F1 (pitch+onset+duration) {2 * tp / max(1, nt + npr):.4f}; pitch+onset {2 * tpo / max(1, nt + npr):.4f}")
    bars = [b for r in sys_ok for b in r["bars"] if b.get("ti") is not None]
    ex = sum(1 for b in bars if b.get("exact"))
    out(f"truth bars {len(bars)}: exact {ex} ({ex / max(1, len(bars)):.3f})")
    wrong = [b for b in bars if not b.get("exact")]
    out("\n== first wrong step of each wrong bar (barlines > notes > timing)")
    for k, v in Counter(b.get("primary") for b in wrong).most_common():
        out(f"  {k:28} {v:6}  {v / max(1, len(wrong)):.3f}")
    for title, sel in (("timing-wrong bars (pitches right)", "timing"),
                       ("bars whose notes the solver dropped (their timing, forced to the truth's)", "notes: dropped")):
        _timing_table(out, title, [b for b in wrong if str(b.get("primary", "")).startswith(sel)])
    tim = [b for b in wrong if str(b.get("primary", "")).startswith("timing")]
    first = [b for b in tim if b.get("pi") == 0]
    out(f"  first bar of the system: {len(first)} (read shorter than the truth's, as a pickup: "
        f"{sum(1 for b in first if b.get('plen', 0) < b['tlen'] - 1e-3)}); all bars read shorter / longer than "
        f"the truth's: {sum(1 for b in bars if 'plen' in b and b['plen'] < b['tlen'] - 1e-3)} / "
        f"{sum(1 for b in bars if 'plen' in b and b['plen'] > b['tlen'] + 1e-3)}")
    # oracle@K over bars with the pitches right
    pr = [b for b in bars if not b.get("missing") and not b.get("extra_notes") and "n_best" in b]
    out(f"\n== oracle@K (bars with pitches right and a solver reading: {len(pr)}; truth matched by pitch)")
    for K in (1, 3, 8, 32):
        k = sum(1 for b in pr if b.get("rank") is not None and b["rank"] < K)
        out(f"  @{K:<3} {k / max(1, len(pr)):.4f}")
    # readings longer than the time signature
    ov = [b for b in bars if b.get("overfull")]
    out(f"\n== top reading longer than its time signature: {len(ov)} bars, exact {sum(1 for b in ov if b.get('exact'))}")
    fit = [b for b in ov if b["overfull"]["fit_rank"] is not None]
    out(f"  a fitting reading among the readings: {len(fit)}; that reading right (forced notes): "
        f"{sum(1 for b in fit if b['overfull']['fit_right'])}; top right: {sum(1 for b in fit if b.get('top_bad') == 0)}")
    pw = [b for b in wrong if b.get("primary") == "notes: wrong pitch"]
    kinds = Counter()
    for b in pw:
        kinds.update(b.get("pitch_diff") or {})
    out(f"\n== wrong pitches (paired with a read note at the same onset) in {len(pw)} bars: "
        + ", ".join(f"{k} {v}" for k, v in kinds.most_common()))
    whole = [r for r in sys_ok if r["bars"] and sum(1 for b in r["bars"] if b.get("primary") == "notes: wrong pitch")
             > len(r["bars"]) / 2]
    out(f"  systems with most bars wrong in pitch: {len(whole)} of {len(sys_ok)} ("
        f"{sum(1 for r in whole for b in r['bars'] if b.get('primary') == 'notes: wrong pitch')} bars)")
    out(f"\n== truth bars with tuplets: {sum(1 for b in bars if b.get('tuplet'))}, exact "
        f"{sum(1 for b in bars if b.get('tuplet') and b.get('exact'))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None, help="the real_bench folder (default $PRIMAVISTA_DATA/real_bench)")
    ap.add_argument("--set", default="olimpic_dev")
    ap.add_argument("--limit", type=int, default=0, help="systems (seeded sample; 0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", help="only these systems: a file of system ids, one per line (to compare two "
                                  "versions on the same systems)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", help="network output cache folder (train/netcache.py)")
    ap.add_argument("--lists", action="store_true", help="also write each bar's N-best readings")
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--report", action="store_true", help="only print the tables of an existing NAME.jsonl")
    a = ap.parse_args()
    if a.report:
        with open(a.out + ".jsonl", encoding="utf-8") as f:
            report([json.loads(x) for x in f if x.strip()])
        return
    if a.set in REFUSED:
        raise SystemExit(f"{a.set} is the test split: score it with train/real_bench.py only, never analyse or tune on it")
    import real_bench
    root = a.data or real_bench.default_root()
    items = real_bench.load_items(root, a.set, a.limit, a.seed)
    if a.ids:
        with open(a.ids, encoding="utf-8") as f:
            want = [x.strip() for x in f if x.strip()]
        pos = {k: i for i, k in enumerate(want)}
        items = sorted((it for it in items if it["id"] in pos), key=lambda it: pos[it["id"]])
    jobs = [(it, a.set, a.lists, a.cache) for it in items]
    recs = []
    fl = open(a.out + ".lists.jsonl", "w", encoding="utf-8", newline="\n") if a.lists else None
    with open(a.out + ".jsonl", "w", encoding="utf-8", newline="\n") as fo, \
            ProcessPoolExecutor(max(1, a.workers)) as ex:
        for k, (rec, lists) in enumerate(ex.map(one, jobs, chunksize=2)):
            recs.append(rec)
            fo.write(json.dumps(rec, default=str) + "\n")
            for li in lists:
                fl.write(json.dumps(li) + "\n")
            if (k + 1) % 50 == 0:
                print(f"{k + 1}/{len(jobs)}", flush=True)
    if fl:
        fl.close()
    lines = []
    report(recs, out=lambda s: (print(s), lines.append(s)))
    with open(a.out + ".txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
