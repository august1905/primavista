"""Score the marks the reader writes besides notes (articulations, fermatas,
ornaments, arpeggios, tremolos, breath marks, slurs, hairpins, pedal marks,
octave shifts) against the bench truth.

    python train/eval_marks.py --perfect [--workers 2]     # perfect detections
    python train/eval_marks.py --xml DIR                   # MusicXML kept by
                                                           # eval_notes.py --keep DIR

A mark counts as found when the MusicXML has it, of the same kind, on a note
of the same staff and onset in the bar aligned with its bar (the bars are
aligned as scoring.py does). Hairpins, pedal marks and octave shifts are
counted per bar and staff. Prints precision / recall / F1 per kind."""
import argparse
import json
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
BENCH = os.path.join(os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data"), "bench")

ON_NOTE = {"dot_staccato": "staccato", "accent": "accent", "tenuto": "tenuto", "marcato": "strong-accent",
           "artic_other": "other-articulation"}
NEAR = {"fermata": "fermata", "trill": "trill-mark", "ornament_other": "other-ornament", "tremolo": "tremolo",
        "arpeggio": "arpeggiate", "breath_caesura": "breath"}
PER_BAR = {"hairpin": "wedge", "pedal_mark": "pedal"}
KINDS = list(ON_NOTE.values()) + list(NEAR.values()) + ["slur-start", "slur-stop", "wedge", "pedal", "octave-shift"]


# --------------------------------------------------------------------------- truth
def truth_marks(gt):
    """[(kind, bar position in gt["measures"], staff 0-based or None, onset or None)]"""
    pos = {m["index"]: k for k, m in enumerate(gt["measures"])}
    notes = [n for n in gt["notes"] if n.get("head") is not None and not n.get("grace")]
    by_id = {n["id"]: n for n in notes}
    for n in notes:
        if n.get("chord"):
            by_id.setdefault(n["chord"], n)
    rests = [r for r in gt["rests"] if r.get("bbox")]
    for r in rests:
        by_id.setdefault(r["id"], r)

    def at(o):
        return (pos.get(o["measure"]), o["staff"], float(F(o["onset"])))

    def xy(o):
        if o.get("head"):
            h = o["head"]
            return (h[0] + h[2]) / 2, (h[1] + h[3]) / 2
        b = o["bbox"]
        return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2

    out = []
    for o in gt["objects"]:
        nm = o["name"]
        cx, cy = o["c"]
        if nm in ON_NOTE and o.get("owner") in by_id:
            out.append((ON_NOTE[nm],) + at(by_id[o["owner"]]))
        elif nm in NEAR:
            cands = notes + (rests if nm == "fermata" else [])
            if nm == "breath_caesura":
                cands = [n for n in notes if xy(n)[0] < cx]
                key = lambda n: (cx - xy(n)[0]) + 0.3 * abs(cy - xy(n)[1])  # noqa: E731
            elif nm == "arpeggio":
                # (the truth box of an arpeggio lies on its side: it starts at
                # the line and runs right)
                x0 = o["bbox"][0]
                cands = [n for n in notes if xy(n)[0] > x0]
                key = lambda n: (xy(n)[0] - x0) + 0.3 * abs(o["bbox"][3] - xy(n)[1])  # noqa: E731
            else:
                # on the staff it is printed by (nearest staff band)
                st = min(range(len(gt["staves"])), key=lambda s: _band_dist(gt, s, cy))
                cands = [n for n in cands if n["staff"] == st] or cands
                key = lambda n: abs(cx - xy(n)[0]) + 0.3 * abs(cy - xy(n)[1])  # noqa: E731
            if cands:
                out.append((NEAR[nm],) + at(min(cands, key=key)))
        elif nm in PER_BAR:
            for m in gt["measures"]:
                if m["x0"] - 5 <= cx < m["x1"] + 5:
                    st = min(range(len(gt["staves"])), key=lambda s: abs(_staff_mid(gt, s) - cy))
                    if nm == "pedal_mark" or nm == "hairpin":
                        # under or between staves: the staff above it
                        st = max([s for s in range(len(gt["staves"])) if _staff_mid(gt, s) < cy] or [0])
                    out.append((PER_BAR[nm], pos[m["index"]], st, None))
                    break
    for s in gt.get("slurs") or []:
        for end, kind in ((s["start"], "slur-start"), (s["end"], "slur-stop")):
            if end in by_id and "measure" in by_id[end]:
                out.append((kind,) + at(by_id[end]))
    # octave lines: where each staff's run of moved notes starts and stops in
    # this line (a line carried in from the previous one starts here too)
    runs = defaultdict(list)
    for n in sorted(notes, key=lambda n: (pos.get(n["measure"], 0), F(n["onset"]))):
        runs[n["staff"]].append(n)
    for st, lst in runs.items():
        cur = 0
        for k, n in enumerate(lst):
            sh = n.get("ottava") or 0
            if sh != cur:
                if cur:
                    out.append(("octave-shift", pos.get(lst[k - 1]["measure"]), st, None))
                if sh:
                    out.append(("octave-shift", pos.get(n["measure"]), st, None))
                cur = sh
        if cur:
            out.append(("octave-shift", pos.get(lst[-1]["measure"]), st, None))
    return [t for t in out if t[1] is not None]


def _band_dist(gt, s, y):
    ys = gt["staves"][s]["lines"]
    return max(0.0, ys[0] - y, y - ys[-1])


def _staff_mid(gt, s):
    st = gt["staves"][s]
    ys = st.get("lines") or st.get("ys")
    if ys:
        return (ys[0] + ys[-1]) / 2
    return (st["top"] + st["bot"]) / 2 if "top" in st else st["y"]


# --------------------------------------------------------------------------- prediction
def xml_marks(path):
    """{xml bar index: [(kind, staff 0-based, onset or None)]} of a MusicXML file."""
    root = ET.parse(path).getroot()
    part = root.find("part")
    out = defaultdict(list)
    div = 1
    for i, m in enumerate(part.findall("measure")):
        pos, last_on = 0, 0
        for el in m:
            if el.tag == "attributes" and el.findtext("divisions"):
                div = int(el.findtext("divisions"))
            elif el.tag == "backup":
                pos -= int(el.findtext("duration"))
            elif el.tag == "forward":
                pos += int(el.findtext("duration"))
            elif el.tag == "direction":
                st = int(el.findtext("staff") or 1) - 1
                dt = el.find("direction-type")
                for d in dt if dt is not None else []:
                    if d.tag == "wedge" and d.get("type") != "stop":
                        out[i].append(("wedge", st, None))
                    elif d.tag == "pedal" and d.get("type") in ("start", "stop"):
                        out[i].append(("pedal", st, None))
                    elif d.tag == "octave-shift":
                        out[i].append(("octave-shift", st, None))
            elif el.tag == "note":
                grace = el.find("grace") is not None
                if el.find("chord") is not None:
                    on = last_on
                else:
                    on = pos
                    if not grace:
                        pos += int(el.findtext("duration") or 0)
                last_on = on
                if grace:
                    continue
                st = int(el.findtext("staff") or 1) - 1
                q = float(F(on, div))
                for nt in el.findall("notations"):
                    for x in nt.iter():
                        k = None
                        if x.tag in ("staccato", "accent", "tenuto", "strong-accent", "other-articulation",
                                     "fermata", "trill-mark", "other-ornament", "arpeggiate"):
                            k = x.tag
                        elif x.tag in ("breath-mark", "caesura"):
                            k = "breath"
                        elif x.tag == "tremolo" and x.get("type") in ("single", "start"):
                            k = "tremolo"
                        elif x.tag == "slur" and x.get("type") in ("start", "stop"):
                            k = "slur-" + x.get("type")
                        if k:
                            out[i].append((k, st, q))
    # an arpeggio is written on every note of its chord: count it once
    for i in out:
        seen, keep = set(), []
        for t in out[i]:
            if t[0] in ("arpeggiate",):
                if t in seen:
                    continue
                seen.add(t)
            keep.append(t)
        out[i] = keep
    return out


# --------------------------------------------------------------------------- scoring
def score(gt, xml_path):
    import musicxml_events
    import scoring
    n_st = gt["layout"]["n_staves"]
    truth = scoring.truth_measures(gt)
    pred = musicxml_events.read_chunk([xml_path], n_st) if xml_path else None
    tmarks = truth_marks(gt)
    pmarks = xml_marks(xml_path) if xml_path else {}
    c = Counter()
    for t in tmarks:
        c[("truth", t[0])] += 1
    for lst in pmarks.values():
        for t in lst:
            c[("pred", t[0])] += 1
    if not pred:
        return c
    pairs = scoring.align(truth, pred)
    tb = defaultdict(list)
    for t in tmarks:
        tb[t[1]].append(t)
    for ti, pi in pairs:
        if ti is None or pi is None:
            continue
        a = list(tb.get(ti, []))
        b = list(pmarks.get(pred["measures"][pi]["index"], []))
        for t in a:
            for j, p in enumerate(b):
                if p[0] == t[0] and p[1] == t[2] and (t[3] is None or p[2] is None or abs(p[2] - t[3]) < 1e-6):
                    c[("tp", t[0])] += 1
                    b.pop(j)
                    break
    return c


def one(job):
    stem, mode, xml_dir = job
    with open(stem + ".json", encoding="utf-8") as f:
        gt = json.load(f)
    kind = (gt.get("degradation") or {}).get("kind", "clean")
    if mode == "xml":
        p = os.path.join(xml_dir, os.path.basename(stem) + ".musicxml")
        return kind, score(gt, p if os.path.exists(p) else None)
    from primavista import assemble, detections, musicxml
    d = detections.load_sample(stem)
    try:
        res, _, _ = assemble.assemble(d)
    except Exception:  # noqa: BLE001
        return kind, score(gt, None)
    with tempfile.TemporaryDirectory() as td:
        p = musicxml.write(res, os.path.join(td, "s.musicxml"))
        return kind, score(gt, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--perfect", action="store_true", help="perfect detections (the truth's own boxes and masks)")
    ap.add_argument("--xml", help="folder of NNNN.musicxml written by eval_notes.py --keep")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if not a.perfect and not a.xml:
        ap.error("--perfect or --xml DIR")
    stems = sorted(os.path.join(BENCH, f[:-5]) for f in os.listdir(BENCH) if f.endswith(".json") and f[:-5].isdigit())
    stems = stems[:a.limit] if a.limit else stems
    mode = "xml" if a.xml else "perfect"
    with ProcessPoolExecutor(a.workers) as ex:
        got = list(ex.map(one, [(s, mode, a.xml) for s in stems]))
    tot = Counter()
    for _, c in got:
        tot.update(c)
    print(f"{'mark':20} {'truth':>6} {'pred':>6} {'P':>6} {'R':>6} {'F1':>6}")
    for k in KINDS:
        nt, npred, tp = tot[("truth", k)], tot[("pred", k)], tot[("tp", k)]
        if not nt and not npred:
            continue
        p = tp / npred if npred else 0.0
        r = tp / nt if nt else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        print(f"{k:20} {nt:6d} {npred:6d} {p:6.3f} {r:6.3f} {f1:6.3f}")


if __name__ == "__main__":
    main()
