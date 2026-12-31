"""Where is each wrong bar born? Error attribution of the whole reader
(network + assembler + rhythm solver) against the generator's truth.

    python train/attribution.py [--lines DIR] [--oracle GROUPS] [--workers 2] [--limit N]
                                [--out run.json] [--lists lists.jsonl]
    python train/attribution.py --report run.json [--exclude 0008,0020]

Every line is read in context (the key and meter in force at its start, as
eval_notes.py --context) and then:

* each truth bar is scored like scoring.compare (exact or not);
* the reader's heads, rests and stems are matched to the truth's (by
  position), which gives every event its true onset and duration;
* a link audit compares head-stem, the beam/flag count of each stem, dots,
  accidentals, chords and voices with the generator's links;
* every wrong bar gets the first step that went wrong: no bar or a barline,
  a note not read, a pitch, or its timing. A timing error is a *candidate*
  error (the true reading cannot be built from the solver's input), a
  *model* error (it can, but costs more than the chosen reading) or a
  *search* error (it costs less, but the search lost it), found by forced
  decoding (rhythm.solve(force=...)) over the voice readings the solver tries;
* oracle@K: is the true timing among the solver's K best readings?

--oracle replaces groups of network outputs by the truth (the oracle
experiment of plan section 2): "all", or a comma list of GROUPS keys.
--lists writes, per bar whose true timing is reachable (or forced), the
solver's readings with their cost features and their number of wrong
events, and the bar's confidence features (the training lists of
learn_costs.py), and next to it NAME.dets.jsonl, the network's detections
with their truth (calibrate_dets.py). --cache keeps the network's output on
disk (netcache.py), to rerun the assembler without it. --report prints the tables of a saved
run; --exclude leaves lines out of them (bench defects)."""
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
DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data")
TOL = 0.02
KS = (1, 3, 8, 32)
# bench lines with known defects (truth in a key the image never draws; a crop
# slicing noteheads): reported with and without them
BENCH_DEFECTS = ("0008", "0020", "0061", "0070", "0157", "0233", "0283", "0015")

# network outputs by group: (glyph class ids, mask names) taken from the truth
GROUPS = {
    "heads": (tuple(range(0, 8)), ("notehead_any", "grace")),
    "rests": (tuple(range(8, 16)), ()),
    "accidentals": (tuple(range(16, 21)), ()),
    "clef_time": (tuple(range(21, 40)), ()),
    "dots": ((40, 41), ()),
    "flags": (tuple(range(42, 50)), ()),
    "beams": ((), ("beam",)),
    "stems": ((), ("stem",)),
    "staff_ledger": ((), ("staff_line", "ledger_line")),
    "barlines": ((71,), ("barline_thin", "barline_thick")),
    "ties_slurs": ((), ("tie", "slur")),
    "tuplets": (tuple(range(50, 59)), ("tuplet_bracket",)),
    "ottava": (tuple(range(59, 63)), ("ottava_line",)),
    "all": (tuple(range(0, 89)), ("staff_line", "ledger_line", "stem", "beam", "barline_thin", "barline_thick",
                                  "tie", "slur", "tuplet_bracket", "ending_bracket", "ottava_line", "text",
                                  "notehead_any", "other_symbol", "grace", "cursor_or_noise")),
}


# ----------------------------------------------------------------------------- reading
def read_line(stem, model, oracle=(), state=None):
    """Read one line image; returns (gt json, SystemResult, Assembler, musicxml
    events of the reading or None)."""
    import numpy as np
    import cv2
    import musicxml_events
    import taxonomy
    from primavista import assemble, backends, detections, musicxml, reader
    with open(stem + ".json", encoding="utf-8") as f:
        js = json.load(f)
    gray = detections.read_gray(stem + ".png")
    # the reader runs the network through backends.infer (ONNX Runtime or PyTorch): the oracle wraps that
    orig = backends.infer
    if oracle:
        import reader_data as rd
        names = list(taxonomy.NAMES)
        tr = rd.parse_objects(js)
        m16 = cv2.imdecode(np.fromfile(stem + ".mask.png", np.uint8), cv2.IMREAD_UNCHANGED).astype(np.uint16)
        cls, masks = set(), set()
        for g in oracle:
            cls |= set(GROUPS[g][0])
            masks |= set(GROUPS[g][1])

        def patched(m, g_, **kw):
            r = orig(m, g_, **kw)
            objs = [o for o in r["objects"] if o[0] not in cls]
            for c, cx, cy, w, h in tr:
                if int(c) in cls:
                    objs.append((int(c), names[int(c)], float(cx), float(cy), float(w), float(h), 0.99))
            mk = dict(r["masks"])
            for n in masks:
                mk[n] = (((m16 >> taxonomy.MASK_BITS[n]) & 1) * 255).astype(np.uint8)
            return {**r, "objects": objs, "masks": mk}
        backends.infer = patched
    try:
        dets, system, _ = reader.detect(gray, model)
    finally:
        backends.infer = orig
    res, _, a = assemble.assemble(dets, state=dict(state or {}), system=system)
    pred = None
    try:
        with tempfile.TemporaryDirectory() as d:
            xml = musicxml.write(res, os.path.join(d, "s.musicxml"))
            pred = musicxml_events.read_chunk([xml], js["layout"]["n_staves"])
    except Exception:  # noqa: BLE001 - an unwritable reading scores zero
        pred = None
    return js, res, a, pred


# ----------------------------------------------------------------------------- matching
def _hungarian(cost, gate):
    """Pairs (i, j) of a min-cost matching with cost <= gate."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if not len(cost) or not len(cost[0]):
        return []
    c = np.asarray(cost, float)
    big = gate * 10 + 1e6
    r, k = linear_sum_assignment(np.where(c <= gate, c, big))
    return [(i, j) for i, j in zip(r, k) if c[i, j] <= gate]


class Match:
    """The reader's objects matched to the truth's: heads -> notes, rest
    events -> rests, stems -> stems."""

    def __init__(self, js, res, a):
        il = a.il
        self.il = il
        self.js = js
        self.mpos = {m["index"]: k for k, m in enumerate(js["measures"])}
        notes = [n for n in js["notes"] if n.get("head")]
        self.notes = notes
        heads = list(a.heads)
        cost = [[abs(h.x - (n["head"][0] + n["head"][2]) / 2) + abs(h.y - (n["head"][1] + n["head"][3]) / 2)
                 for n in notes] for h in heads]
        self.head2note = {id(heads[i]): notes[j] for i, j in _hungarian(cost, 0.6 * il)}
        self.note_matched = {n["id"] for n in self.head2note.values()}
        # rests: the reader's rest events (all bars, before the solver dropped any)
        revs = [e for m in res.measures for e in (m.all_events or m.events) if e.kind == "rest"]
        trs = [r for r in js["rests"] if r.get("bbox")]
        cost = [[abs(e.x - (r["bbox"][0] + r["bbox"][2]) / 2) + abs(e.y - (r["bbox"][1] + r["bbox"][3]) / 2)
                 for r in trs] for e in revs]
        self.rest2truth = {id(revs[i]): trs[j] for i, j in _hungarian(cost, 1.0 * il)}
        # stems
        tst = [s for s in js["stems"] if not s.get("foreign")]

        def scost(s, t):
            ov = min(s.y1, t["y1"]) - max(s.y0, t["y0"])
            short = max(1.0, min(s.y1 - s.y0, t["y1"] - t["y0"]))
            if ov <= 0.3 * short:
                return 1e9
            return abs(s.x - t["x"]) / il + (1 - ov / short)
        stems = list(a.stems)
        cost = [[scost(s, t) for t in tst] for s in stems]
        self.stem2truth = {id(stems[i]): tst[j] for i, j in _hungarian(cost, 0.6)}
        self.stems = stems

    def note_of(self, h):
        return self.head2note.get(id(h))

    def tbar(self, n):
        return self.mpos.get(n["measure"])


def _ticks(q):
    from primavista import rhythm
    return rhythm.ticks(F(q))


def truth_force(mt, m):
    """The true timing of bar m's solver events: ({event index: (onset ticks,
    sounding ticks; 0 = drop)}, truth bars its events come from, problems)."""
    ctx = getattr(m, "solve_ctx", None)
    force, tb, probs = {}, Counter(), []
    if not ctx:
        return force, tb, probs
    for i, e in enumerate(ctx["solvable"]):
        if e.kind == "chord":
            ns = [mt.note_of(n.gid) for n in e.notes]
            ns = [n for n in ns if n is not None]
            if not ns:
                if getattr(mt, "partial", False):
                    continue                  # truth by pitch only: a misread pitch, not a false chord
                force[i] = (None, 0)          # a false chord: dropped
                continue
            keys = Counter((n["measure"], n["onset"], n["dur"]) for n in ns)
            if len(keys) > 1:
                probs.append("merged")        # heads of different truth events in one chord
            (meas, on, du), _ = keys.most_common(1)[0]
            force[i] = (_ticks(on), _ticks(du))
            tb[mt.mpos.get(meas)] += 1
        else:
            r = mt.rest2truth.get(id(e))
            if r is None:
                continue                      # unmatched rests: free (the score ignores rests)
            force[i] = (_ticks(r["onset"]), _ticks(r["dur"]))
            tb[mt.mpos.get(r["measure"])] += 1
    return force, tb, probs


def agrees(sol, force):
    """Number of forced events a solution reads differently."""
    bad = 0
    for i, (t, d) in force.items():
        if d == 0:
            if sol.choice.get(i, 0) is not None and sol.choice.get(i, 0) >= 0:
                bad += 1
        elif sol.choice.get(i, -1) is None or sol.choice.get(i, -1) < 0 or sol.durs.get(i) != d or \
                (t is not None and sol.onsets.get(i) != t):
            bad += 1
    return bad


def variants(a, m):
    """The voice readings of bar m the solver tries (split staves, guessed
    events flipped), the chosen one first."""
    ctx = m.solve_ctx
    chosen = tuple(ctx.get("chosen", ((), frozenset(), ())))
    chosen = chosen + ((),) * (3 - len(chosen))
    out = [chosen]
    a._voice_chains(m, ())
    splits = [()] + [(s,) for s in a._splittable(m)]
    for sp in splits:
        if (sp, frozenset(), ()) not in out:
            out.append((sp, frozenset(), ()))
        a._voice_chains(m, sp)
        for g in [id(e) for e in list(a._vc_guess)[:4]]:
            v = (sp, frozenset({g}), ())
            if v not in out:
                out.append(v)
    for cr in ctx.get("crosses", []):
        v = (chosen[0], chosen[1], cr)
        if v not in out:
            out.append(v)
    return out[:12]


WDUR_BEAMS = {"8": 1, "16": 2, "32": 3, "64": 4, "128": 5}
WDUR_HEAD = {"1": "whole", "2": "half", "breve": "breve"}


def misread(mt, e):
    """How event e's written value differs from its truth's: "head kind",
    "beams/flags", "dots", "tuplet", "rest type" or "other"."""
    if e.kind == "rest":
        r = mt.rest2truth.get(id(e))
        if r is None:
            return "other"
        if r.get("tuplet"):
            return "tuplet"
        want = {"1": "whole", "2": "half", "4": "quarter", "8": "eighth", "16": "16th", "32": "32nd",
                "64": "64th"}.get(str(r.get("wdur")))
        if want and e.rest_type != want:
            return "rest type"
        return "dots" if e.dots != r.get("dots", 0) else "other"
    ns = [mt.note_of(n.gid) for n in e.notes]
    ns = [n for n in ns if n is not None]
    if not ns:
        return "other"
    t = ns[0]
    if t.get("tuplet"):
        return "tuplet"
    if WDUR_HEAD.get(str(t["wdur"]), "black") != e.head:
        return "head kind"
    if WDUR_BEAMS.get(str(t["wdur"]), 0) != max(e.beams, e.flags):
        return "beams/flags"
    if e.dots != t["dots"]:
        return "dots"
    return "other"


def candidate_reason(a, mt, m, force, probs, variant):
    """Why the true timing cannot be built from bar m's solver input."""
    from primavista import rhythm
    if "merged" in probs:
        return "voices merged in a chord"
    sols, sev, groups = a.solve_attempt(m, *variant, n_alt=0)
    evs = m.solve_ctx["solvable"]
    # one truth chord read as two events
    seen = {}
    for se in sev:
        e = evs[se.idx]
        if e.kind != "chord":
            continue
        for n in e.notes:
            t = mt.note_of(n.gid)
            if t is None:
                continue
            key = t["chord"] or t["id"]
            if seen.setdefault(key, se.idx) != se.idx:
                return "chord split in two"
    for se in sev:
        f = force.get(se.idx)
        if f is None:
            continue
        t, d = f
        if d == 0:
            if se.drop_cost is None:
                return "false event cannot drop"
            continue
        ds = set()
        opts = groups.get(se.group, [rhythm.GroupOpt(1, None, 0.0)]) if se.group is not None else \
            [rhythm.GroupOpt(1, None, 0.0)]
        for w, _ in se.cands:
            for go in opts:
                if (w * go.num) % go.den == 0:
                    ds.add(w * go.num // go.den)
        if d not in ds:
            return "duration not offered: " + misread(mt, evs[se.idx])
    # two truth voices in one chain: events of a chain overlap in truth time
    by = defaultdict(list)
    for se in sev:
        f = force.get(se.idx)
        if f and f[1] and f[0] is not None:
            by[se.chain].append((se.x, f[0], f[0] + f[1]))
    for lst in by.values():
        lst.sort()
        for (x0, a0, b0), (x1, a1, b1) in zip(lst, lst[1:]):
            if a1 < b0:
                return "voice chains"
    return "columns / bar"


def analyse_bar(a, mt, m, want_lists=False, n_alt=31, max_variants=10):
    """Timing analysis of read bar m: dict with the truth bars it reads, the
    top-1 status, forced-decoding class and the rank of the truth (among the
    n_alt + 1 best readings of each of the first max_variants voice readings)."""
    out = {"status": getattr(m, "status", "")}
    ctx = getattr(m, "solve_ctx", None)
    if not ctx or not ctx["solvable"]:
        out["timing"] = "no solver input"
        return out, None
    force, tb, probs = truth_force(mt, m)
    out["tbars"] = sorted(k for k in tb if k is not None)
    out["probs"] = probs
    chosen = ctx.get("chosen", ((), frozenset()))
    sols, sev, groups = a.solve_attempt(m, *chosen, n_alt=n_alt, widen=True)
    if not sols:
        out["timing"] = "unsolved"
        a._voice_chains(m, *chosen)
        return out, None
    top = sols[0]
    out["cost"] = round(top.cost, 3)
    out["top_bad"] = agrees(top, force)
    # N-best: the chosen reading, then the others of every voice reading the
    # solver tries, cheapest first
    pool = [(s_.cost, k, s_) for k, s_ in enumerate(sols[1:])]
    vs = variants(a, m)[:max_variants]
    for vi, v in enumerate(vs[1:]):
        s2, _, _ = a.solve_attempt(m, *v, n_alt=n_alt)
        pool += [(s_.cost, 1000 * (vi + 1) + k, s_) for k, s_ in enumerate(s2)]
    pool.sort(key=lambda t: (t[0], t[1]))
    pool = [(top.cost, -1, top)] + pool
    seen, nbest = set(), []
    for _, _, s_ in pool:
        sig = s_.signature()
        if sig in seen:
            continue
        seen.add(sig)
        nbest.append(s_)
    rank = next((k for k, s_ in enumerate(nbest) if agrees(s_, force) == 0), None)
    out["rank"] = rank
    out["n_best"] = len(nbest)
    if top.features.get("overfull"):
        # read longer than the time signature: was a reading that fits there, and right?
        fit = next((k for k, s_ in enumerate(nbest) if not s_.features.get("overfull")), None)
        out["overfull"] = {"fit_rank": fit, "fit_right": fit is not None and agrees(nbest[fit], force) == 0,
                           "fit_cost": None if fit is None else round(nbest[fit].cost, 3)}
    lists = None
    best = None
    if out["top_bad"]:
        # forced decoding over the voice readings
        for v in vs:
            fs, _, _ = a.solve_attempt(m, *v, force=force, n_alt=0)
            fs = [s_ for s_ in fs if agrees(s_, force) == 0]
            if fs and (best is None or fs[0].cost < best[0]):
                best = (fs[0].cost, v, fs[0])
        if best is None:
            out["timing"] = "candidate"
            out["why"] = candidate_reason(a, mt, m, force, probs, chosen)
        else:
            out["forced_cost"] = round(best[0], 3)
            out["timing"] = "search" if best[0] < top.cost - 1e-6 else "model"
            if best[1] != chosen:
                out["why"] = "other voice reading"
    else:
        out["timing"] = "right"
    # the training list: the N best readings, and the true reading forced
    # (when the search did not list it: what the costs must learn to prefer)
    forced = best[2] if out["top_bad"] and best is not None and rank is None else None
    if want_lists and (rank is not None or forced is not None) and len(nbest) + (forced is not None) > 1:
        lists = [{"f": {k: round(v, 4) for k, v in s_.features.items()}, "c": round(s_.cost, 4),
                  "bad": agrees(s_, force)} for s_ in nbest[:32] + ([forced] if forced is not None else [])]
    a._voice_chains(m, *chosen)
    return out, lists


# ----------------------------------------------------------------------------- link audit
def link_audit(js, res, a, mt):
    """Counts per link type: n (links in the truth or the reading) and errors."""
    c = Counter()
    owner_stem = {s["owner"]: s for s in js["stems"]}
    # beams + flags of a stem: from its notes' written value (the beam
    # segments of one level are listed piecewise)
    nbeams = {}
    for n in js["notes"]:
        nbeams.setdefault(n["chord"] or n["id"], {"8": 1, "16": 2, "32": 3, "64": 4, "128": 5}.get(str(n["wdur"]), 0))
    accs = {}
    for o in js["objects"]:
        nm = o["name"]
        if nm.startswith("acc_") and not o.get("keysig") and o.get("owner"):
            accs[o["owner"]] = nm
    # head -> stem
    for h in a.heads:
        n = mt.note_of(h)
        if n is None:
            continue
        ts = owner_stem.get(n["chord"] or n["id"])
        got = {mt.stem2truth.get(id(s), {}).get("owner", "?") for s, _ in h.stems}
        want = {ts["owner"]} if ts else set()
        c["head_stem n"] += 1
        if got != want:
            c["head_stem err"] += 1
            c["head_stem err: " + ("missing" if not got else "extra" if not want else
                                   "two stems" if len(got) > 1 else "wrong stem")] += 1
    # beam / flag count per stem (a stem running into the band edge may have
    # its beams outside the image: counted apart, the solver offers those)
    edges = list(a.cut_rows or []) + [0, a.H]
    for s in a.stems:
        t = mt.stem2truth.get(id(s))
        if t is None or not s.heads:
            continue
        want = nbeams.get(t["owner"], 0)
        got = max(s.beams if s.beam is not None else 0, s.flags)
        if got < want and any(min(s.y0, s.y1) - 3 <= y <= max(s.y0, s.y1) + 3 for y in edges):
            c["stem cut n"] += 1
            c["stem cut: beams outside the image"] += 1
            continue
        c["stem_beams n"] += 1
        if got != want:
            c["stem_beams err"] += 1
            c["stem_beams err: " + ("fewer" if got < want else "more")] += 1
    # dots, chords, accidentals (per event / head of the kept reading)
    for m in res.measures:
        for e in (m.all_events or m.events):
            if e.kind != "chord" or e.grace:
                continue
            ns = [(n, mt.note_of(n.gid)) for n in e.notes]
            tn = [t for _, t in ns if t is not None]
            if not tn:
                continue
            voices = {(t["layer_staff"], t["layer"], t["onset"]) for t in tn}
            c["chord n"] += 1
            if len(voices) > 1:
                c["chord err: voices merged"] += 1
                c["chord err"] += 1
            c["dots n"] += 1
            if e.dots != tn[0]["dots"]:
                c["dots err"] += 1
                c["dots err: " + ("missing" if e.dots < tn[0]["dots"] else "extra")] += 1
            for n, t in ns:
                if t is None:
                    continue
                want = accs.get(t["id"])
                got = n.gid.acc[0] if n.gid.acc else None
                if want or got:
                    c["acc n"] += 1
                    if want != got:
                        c["acc err"] += 1
                        c["acc err: " + ("missing" if not got else "extra" if not want else "wrong kind")] += 1
            # an accidental on one head of the chord that belongs to another
            miss = [t for n, t in ns if t is not None and accs.get(t["id"]) and not n.gid.acc]
            extra = [n for n, t in ns if t is not None and n.gid.acc and not accs.get(t["id"])]
            if miss and extra:
                c["acc err: on another head of the chord"] += min(len(miss), len(extra))
    # truth chords split over several events
    ev_of_head = {}
    for m in res.measures:
        for k, e in enumerate(m.all_events or m.events):
            for n in e.notes if e.kind == "chord" else []:
                ev_of_head[id(n.gid)] = id(e)
    by_chord = defaultdict(set)
    for h in a.heads:
        n = mt.note_of(h)
        if n is not None and n["chord"] and id(h) in ev_of_head:
            by_chord[n["chord"]].add(ev_of_head[id(h)])
    for ch, evs in by_chord.items():
        c["truth chord n"] += 1
        if len(evs) > 1:
            c["truth chord err: split"] += 1
    # voices: pairs of events of a bar and staff, same chain vs same truth voice
    for m in res.measures:
        evs = []
        for e in m.events:
            if e.kind != "chord" or e.grace or e.chain is None:
                continue
            tn = [mt.note_of(n.gid) for n in e.notes]
            tn = [t for t in tn if t is not None]
            if not tn:
                continue
            evs.append((e.staff, e.chain, (tn[0]["layer_staff"], tn[0]["layer"])))
        for i in range(len(evs)):
            for j in range(i + 1, len(evs)):
                if evs[i][0] != evs[j][0]:
                    continue
                same_r, same_t = evs[i][1] == evs[j][1], evs[i][2] == evs[j][2]
                c["voice pairs"] += 1
                if same_r != same_t:
                    c["voice err"] += 1
                    c["voice err: " + ("joined" if same_r else "split")] += 1
    return dict(c)


# ----------------------------------------------------------------------------- one line
def bar_exact(truth, pred):
    """Per truth bar: (exact, index of the aligned predicted bar or None)."""
    import scoring
    T = truth["measures"]
    if not pred or not pred["measures"]:
        return [(False, None)] * len(T)
    out = [(False, None)] * len(T)
    for ti, pi in scoring.align(truth, pred):
        if ti is None:
            continue
        if pi is None:
            out[ti] = (False, None)
            continue
        a_, b_ = scoring._notes(T[ti], False), scoring._notes(pred["measures"][pi], False)
        ok = len(a_) == len(b_) and scoring._match(a_, b_, True, True) == len(a_)
        out[ti] = (ok, pi)
    return out


def pitch_class(mt, m):
    """Kept notes of read bar m with a wrong pitch: Counter of kinds."""
    c = Counter()
    for e in m.events:
        if e.kind != "chord":
            continue
        for n in e.notes:
            t = mt.note_of(n.gid)
            if t is None:
                continue
            d = n.midi - t["midi"]
            if d:
                c["octave" if d % 12 == 0 else "semitone" if abs(d) <= 2 else "other"] += 1
    return c


def one(job):
    stem, oracle, want_lists, cache = job
    import torch
    import eval_notes
    import scoring
    from primavista import reader
    torch.set_num_threads(2)
    if cache:
        import netcache
        netcache.install(cache)
    model = reader.load_model(log=lambda *_: None)
    name = os.path.basename(stem)
    try:
        with open(stem + ".json", encoding="utf-8") as f:
            js0 = json.load(f)
        js, res, a, pred = read_line(stem, model, oracle, eval_notes.truth_state(js0))
    except Exception as e:  # noqa: BLE001
        return {"id": name, "error": f"{type(e).__name__}: {e}"}, []
    kind = (js.get("degradation") or {}).get("kind", "clean")
    truth = scoring.truth_measures(js)
    ex = bar_exact(truth, pred)
    mt = Match(js, res, a)
    rec = {"id": name, "kind": kind, "bars": [], "n_read": len(res.measures),
           "n_pred": len(pred["measures"]) if pred else 0, "score": scoring.compare(pred, truth)}
    same_count = pred is not None and len(pred["measures"]) == len(res.measures)
    lists = []
    analysed = {}
    exact_read = {pi for ok, pi in ex if ok and pi is not None}
    for pi, m in enumerate(res.measures):
        try:
            r, li = analyse_bar(a, mt, m, want_lists)
        except Exception as e:  # noqa: BLE001
            r, li = {"timing": "error", "err": f"{type(e).__name__}: {e}"}, None
        analysed[pi] = r
        if want_lists:
            lists.append({"line": name, "kind": kind, "bar": pi, "exact": int(pi in exact_read and same_count),
                          "timing": r.get("timing"), "conf": getattr(m, "conf_feat", None),
                          "heur": float(getattr(m, "heur_conf", m.conf)), "readings": li})
    # truth notes per bar, matched or not
    bar_notes = defaultdict(list)
    for n in mt.notes:
        if not n["grace"]:
            bar_notes[mt.tbar(n)].append(n)
    # which read bar holds each matched head (kept events)
    head_bar = {}
    for pi, m in enumerate(res.measures):
        for e in (m.all_events or m.events):
            for n in e.notes if e.kind == "chord" else []:
                head_bar[id(n.gid)] = pi
    note_bar = {}
    for h in a.heads:
        n = mt.note_of(h)
        if n is not None and id(h) in head_bar:
            note_bar[n["id"]] = head_bar[id(h)]
    for ti, (ok, pi) in enumerate(ex):
        b = {"ti": ti, "exact": ok, "pi": pi}
        if pi is not None and same_count:
            r = analysed.get(pi, {})
            b.update({k: r[k] for k in ("timing", "why", "rank", "cost", "forced_cost", "top_bad", "n_best")
                      if k in r})
        if not ok:
            prim = None
            if pi is None:
                prim = "no bar"
            elif not same_count:
                prim = "output"
            else:
                r = analysed.get(pi, {})
                tbs = r.get("tbars", [])
                missed = [n for n in bar_notes.get(ti, []) if n["id"] not in mt.note_matched]
                lost = [n for n in bar_notes.get(ti, []) if n["id"] in mt.note_matched and n["id"] not in note_bar]
                other = [n for n in bar_notes.get(ti, []) if note_bar.get(n["id"], pi) != pi]
                pc = pitch_class(mt, res.measures[pi])
                b["missed"], b["lost"] = len(missed), len(lost)
                b["pitch"] = dict(pc)
                if tbs and tbs != [ti] or other:
                    prim = "barline"
                elif missed:
                    prim = "note not detected"
                elif lost:
                    prim = "note lost in assembly"
                elif pc:
                    prim = "pitch: " + pc.most_common(1)[0][0]
                elif r.get("timing") in ("candidate", "model", "search", "unsolved", "no solver input"):
                    prim = "timing: " + r["timing"]
                else:
                    prim = "other"
            b["primary"] = prim
        rec["bars"].append(b)
    rec["links"] = link_audit(js, res, a, mt)
    if want_lists:
        lists.append({"line": name, "kind": kind, "dets": det_records(js, a)})
    return rec, lists


def det_records(js, a):
    """The network's detections of the confusable classes with their truth
    (calibrate_dets.py): [(class, score, true class at its place or None,
    right (one-to-one, same class), [(alt class, alt score)])]."""
    import numpy as np
    import reader_data as rd
    from primavista import net
    from primavista.detections import NAMES
    fam_of = {NAMES[k]: i for i, f in enumerate(net.alt_families(NAMES)) for k in f}
    tr = rd.parse_objects(js)
    tcls = [NAMES[int(c)] for c in tr[:, 0]] if len(tr) else []
    gs = [g for g in a.d.glyphs if g.cls in fam_of]
    gs.sort(key=lambda g: -g.score)
    used = set()
    out = []
    gate = 0.5 * a.il
    for g in gs:
        fam = fam_of[g.cls]
        here, same = None, None
        if len(tr):
            d = np.hypot(tr[:, 1] - g.cx, tr[:, 2] - g.cy)
            for j in np.argsort(d):
                if d[j] > gate:
                    break
                if fam_of.get(tcls[j]) != fam:
                    continue
                if here is None:
                    here = tcls[j]
                if same is None and tcls[j] == g.cls and j not in used:
                    same = j
        if same is not None:
            used.add(same)
        alts = [(x[0], round(float(x[1]), 4)) for x in ((g.flags or {}).get("alts") or [])]
        out.append((g.cls, round(g.score, 4), here, int(same is not None), alts))
    return out


# ----------------------------------------------------------------------------- report
def report(recs, exclude=()):
    recs = [r for r in recs if "error" not in r and r["id"] not in exclude]
    kinds = ("clean", "scan", "video")
    import scoring
    print(f"{len(recs)} lines" + (f" (without {', '.join(exclude)})" if exclude else ""))
    for kind in ("clean", "scan", "video", "all"):
        cs = [r["score"] for r in recs if kind in (r["kind"], "all") and "score" in r]
        if cs:
            sm = scoring.summarize(cs)
            print(f"{kind:6} {len(cs):4} lines  note F1 {sm['pitch_onset']['F1']:.4f}  exact bars "
                  f"{sm['exact_bar_rate']:.4f}  missed notes {int(sum(c.get('n_truth', 0) - c.get('tp_po', 0) for c in cs))}")
    # bars
    print("\n== bars: exact, and the first wrong step of each wrong bar")
    hdr = ["", "all"] + list(kinds)
    rows = defaultdict(lambda: Counter())
    for r in recs:
        for b in r["bars"]:
            for k in ("all", r["kind"]):
                rows["bars"][k] += 1
                rows["exact"][k] += b["exact"]
                if not b["exact"]:
                    rows["wrong"][k] += 1
                    rows["  " + b.get("primary", "?")][k] += 1
    print(" | ".join(f"{h:>34}" if i == 0 else f"{h:>7}" for i, h in enumerate(hdr)))
    for name in ["bars", "exact", "wrong"] + sorted(k for k in rows if k.startswith("  ")):
        print(" | ".join([f"{name:>34}"] + [f"{rows[name][k]:7d}" for k in hdr[1:]]))
    # timing classes (every wrong bar whose timing is wrong, whatever else is)
    print("\n== wrong bars whose timing is wrong: candidate / model / search (forced decoding)")
    tc = defaultdict(Counter)
    for r in recs:
        for b in r["bars"]:
            if b["exact"] or b.get("timing") in (None, "right"):
                continue
            key = b["timing"] + (f" ({b['why']})" if b.get("why") else "")
            for k in ("all", r["kind"]):
                tc[key][k] += 1
                tc["total"][k] += 1
    for name in ["total"] + sorted(k for k in tc if k != "total"):
        print(" | ".join([f"{name:>40}"] + [f"{tc[name][k]:7d}" for k in hdr[1:]]))
    # oracle@K
    print("\n== oracle@K: the true timing among the solver's K best readings (all read bars)")
    ok = defaultdict(Counter)
    for r in recs:
        for b in r["bars"]:
            if b.get("pi") is None or "timing" not in b or b["timing"] in ("no solver input", "error"):
                continue
            for k in ("all", r["kind"]):
                ok["bars"][k] += 1
                rk = b.get("rank")
                if rk is not None:
                    ok["reachable"][k] += 1
                for K in KS:
                    ok[f"@{K}"][k] += int(rk is not None and rk < K)
    for name in ["bars", "reachable"] + [f"@{K}" for K in KS]:
        print(" | ".join([f"{name:>12}"] + [f"{ok[name][k] / max(1, ok['bars'][k]):7.4f}" if name != "bars"
                                             else f"{ok[name][k]:7d}" for k in hdr[1:]]))
    # links
    print("\n== link audit: error rate (errors / links)")
    lk = defaultdict(Counter)
    for r in recs:
        for name, v in r.get("links", {}).items():
            for k in ("all", r["kind"]):
                lk[name][k] += v
    for base, n in (("head_stem", "head_stem n"), ("stem_beams", "stem_beams n"), ("dots", "dots n"),
                    ("acc", "acc n"), ("chord", "chord n"), ("truth chord", "truth chord n"),
                    ("voice", "voice pairs")):
        names = sorted(k for k in lk if k.startswith(base + " err"))
        for name in names:
            print(" | ".join([f"{name:>40}"] + [f"{lk[name][k] / max(1, lk[n][k]):7.4f}" for k in hdr[1:]])
                  + f"   ({lk[name]['all']} / {lk[n]['all']})")
    name = "stem cut: beams outside the image"
    tot = {k: lk["stem_beams n"][k] + lk["stem cut n"][k] for k in hdr[1:]}
    print(" | ".join([f"{'(not an error) ' + name:>40}"] + [f"{lk[name][k] / max(1, tot[k]):7.4f}" for k in hdr[1:]])
          + f"   ({lk[name]['all']} / {tot['all']} stems)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lines", default=os.path.join(DATA, "bench"))
    ap.add_argument("--oracle", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="comma list of line ids")
    ap.add_argument("--out")
    ap.add_argument("--lists")
    ap.add_argument("--report")
    ap.add_argument("--cache", default="", help="network output cache directory (netcache.py)")
    ap.add_argument("--exclude", default=None, help="line ids left out of the tables (default: the bench defects)")
    a = ap.parse_args()
    exclude = tuple(x for x in (a.exclude if a.exclude is not None else ",".join(BENCH_DEFECTS)).split(",") if x)
    if a.report:
        with open(a.report, encoding="utf-8") as f:
            recs = json.load(f)
        report(recs)
        print()
        report(recs, exclude)
        return
    oracle = tuple(g for g in a.oracle.split(",") if g)
    stems = sorted(os.path.join(a.lines, f[:-5]) for f in os.listdir(a.lines)
                   if f.endswith(".json") and f[:-5].replace("_", "").isdigit())
    if a.only:
        keep = set(a.only.split(","))
        stems = [s for s in stems if os.path.basename(s) in keep]
    if a.limit:
        stems = stems[:a.limit]
    recs = []
    lf = open(a.lists, "w", encoding="utf-8") if a.lists else None
    df = open(a.lists.replace(".jsonl", "") + ".dets.jsonl", "w", encoding="utf-8") if a.lists else None
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (rec, lists) in enumerate(ex.map(one, [(s, oracle, bool(lf), a.cache) for s in stems], chunksize=2)):
            recs.append(rec)
            if "error" in rec:
                print(f"{rec['id']}: {rec['error']}", file=sys.stderr)
            if lf:
                for li in lists:
                    (df if "dets" in li else lf).write(json.dumps(li) + "\n")
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(stems)}", file=sys.stderr, flush=True)
    if lf:
        lf.close()
        df.close()
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(recs, f)
    report(recs)
    print()
    report(recs, exclude)


if __name__ == "__main__":
    main()
