"""Score the marks the reader writes besides notes (articulations, fermatas,
ornaments, arpeggios, tremolos, breath marks, slurs, hairpins, pedal marks,
octave shifts) and the text (dynamics, words, metronome marks, chord
symbols, lyrics, fingerings, volta numbers, multi-bar rests) against the
bench truth.

    python train/eval_marks.py --perfect [--workers 2]     # perfect detections
    python train/eval_marks.py --xml DIR                   # MusicXML kept by
                                                           # eval_notes.py --keep DIR

A mark counts as found when the MusicXML has it, of the same kind, on a note
of the same staff and onset in the bar aligned with its bar (the bars are
aligned as scoring.py does). Hairpins, pedal marks and octave shifts are
counted per bar and staff. A text counts when its content is the truth's
too (chord symbols: the same root, kind and bass); "located" counts it in
the right place whatever it reads. The text of the bench's dynamics comes
from DATA/text/bench_texts.json (train/text_data.py regen) when it is
there. Prints precision / recall / F1 per kind."""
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
TEXT_KINDS = ["dynamics", "words", "metronome", "harmony", "lyric", "fingering", "ending", "multiple-rest"]
KINDS += TEXT_KINDS
ON_ONSET = ("harmony", "lyric", "fingering")      # text compared at its onset too
_BENCH_TEXTS = None


def _bench_texts():
    global _BENCH_TEXTS
    if _BENCH_TEXTS is None:
        p = os.path.join(os.path.dirname(BENCH), "text", "bench_texts.json")
        _BENCH_TEXTS = {}
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                _BENCH_TEXTS = json.load(f)
    return _BENCH_TEXTS


def chord_key(a):
    """A parsed chord symbol as compared: root, kind, bass."""
    if not a:
        return None
    r, b = a.get("root"), a.get("bass")
    return f"{r[0]}{r[1]:+d}" if r else "-", a.get("kind"), f"{b[0]}{b[1]:+d}" if b else "-"


def metronome_key(unit, dots, bpm):
    return f"{unit}{'.' * int(dots or 0)}={bpm:g}" if unit and bpm else None


def truth_texts(gt, stem=None):
    """[(kind, bar position, staff 0-based or None, onset or None, content)]
    of the truth's text objects, placed by where they are printed: the bar
    under them; the staff above them (above the first staff: the first);
    lyrics, fingerings, chord symbols on the nearest note's onset."""
    from primavista import text as T
    pos = {m["index"]: k for k, m in enumerate(gt["measures"])}
    notes = [n for n in gt["notes"] if n.get("head") is not None and not n.get("grace")]
    rests = [r for r in gt["rests"] if r.get("bbox")]
    staves = gt["staves"]
    dyn_text, wordpos = {}, {}
    if stem is not None:
        bt = _bench_texts().get(stem) or {}
        for bbox, t in bt.get("dynamics", []):
            dyn_text[tuple(round(v) for v in bbox)] = t
        for bbox, t, wp in bt.get("lyrics", []):
            wordpos[tuple(round(v) for v in bbox)] = wp

    def bar_of(x):
        for m in gt["measures"]:
            if m["x0"] - 5 <= x < m["x1"] + 5:
                return pos.get(m["index"])
        return None

    def staff_of(y):
        above = [s for s in range(len(staves)) if staves[s]["lines"][-1] < y]
        return max(above) if above else 0

    def hx(o):
        b = o.get("head") or o["bbox"]
        return (b[0] + b[2]) / 2

    def onset_at(x, st, bar, left=False):
        cands = [o for o in notes + rests if pos.get(o["measure"]) == bar and o["staff"] == st]
        if not cands:
            cands = [o for o in notes + rests if pos.get(o["measure"]) == bar]
        if not cands:
            return None
        key = (lambda o: abs((o.get("head") or o["bbox"])[0] - x)) if left else (lambda o: abs(hx(o) - x))
        return float(F(min(cands, key=key)["onset"]))

    def time_at(x, bar, grid=F(1, 2)):
        """The time printed at column x (a chord symbol's left edge): the
        onset of the notes or rests starting there, else that far between
        the columns around it (Verovio places a time stamp so)."""
        cols = sorted({((o.get("head") or o["bbox"])[0], F(o["onset"])) for o in notes + rests
                       if pos.get(o["measure"]) == bar})
        if not cols:
            return None
        near = min(cols, key=lambda c: abs(c[0] - x))
        if abs(near[0] - x) <= 12:
            return float(near[1])
        left = [c for c in cols if c[0] <= x]
        right = [c for c in cols if c[0] > x]
        if not left or not right:
            return float(near[1])
        (xa, ta), (xb, tb) = max(left), min(right)
        if tb <= ta:
            return float(near[1])
        t = ta + (tb - ta) * F(x - xa) / F(xb - xa)
        return float(min(max(round(t / grid) * grid, ta), tb))

    out = []
    bars_of_rest = {r["id"]: r.get("bars") for r in gt.get("rests", [])}
    for o in gt["objects"]:
        nm = o["name"]
        if o.get("split"):
            continue
        # mostly cut off by the image's edge: no one need read it (a reading
        # of it is neither right nor wrong)
        cut = o.get("clipped", 1.0) < 0.5
        n0 = len(out)
        x0, y0, x1, y1 = o["bbox"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        bar = bar_of(x0 if nm in ("chord_symbol", "tempo_text", "text_other", "ending_number") else cx)
        if bar is None:
            continue
        st = staff_of(cy)
        t = T.truth_text(o.get("text") or "")
        if nm == "dynamic":
            t = t or T.truth_text(dyn_text.get(tuple(round(v) for v in o["bbox"])) or "")
            if not t:
                continue
            if t in T.DYNAMICS:
                out.append(("dynamics", bar, st, None, t))
            else:
                out.append(("words", bar, st, None, t))
        elif nm == "text_other" and t:
            out.append(("words", bar, st, None, t))
        elif nm == "tempo_text" and t:
            v = T.parse_tempo(t) or {}
            if v.get("words"):
                out.append(("words", bar, st, None, v["words"]))
            mk = metronome_key(v.get("beat_unit"), v.get("dots"), v.get("per_minute") or 0)
            if mk:
                out.append(("metronome", bar, st, None, mk))
        elif nm == "chord_symbol" and t:
            out.append(("harmony", bar, None, time_at(x0, bar), chord_key(T.parse_chord(t))))
        elif nm == "lyric" and t:
            # a syllable that a word goes on from (its hyphen may be drawn
            # apart from it): written with a trailing "-", as the reader's is
            wp = o.get("wordpos") or wordpos.get(tuple(round(v) for v in o["bbox"]))
            if wp in ("i", "m") and not t.endswith("-"):
                t += "-"
            out.append(("lyric", bar, st, onset_at(cx, st, bar), t))
        elif nm == "fingering" and t:
            cands = [n for n in notes if pos.get(n["measure"]) == bar]
            if cands:
                n = min(cands, key=lambda n: abs(hx(n) - cx) + 0.3 * abs((n["head"][1] + n["head"][3]) / 2 - cy))
                out.append(("fingering", bar, n["staff"], float(F(n["onset"])), t))
        elif nm == "ending_number" and t:
            nums = T.parse_numbers(t)
            if nums:
                out.append(("ending", bar, None, None, ", ".join(map(str, nums))))
        elif nm == "rest_multi" and o.get("staff", 0) == 0 and bars_of_rest.get(o.get("owner")):
            out.append(("multiple-rest", bar, None, None, str(bars_of_rest[o["owner"]])))
        if cut:
            out[n0:] = [("~" + t[0],) + t[1:] for t in out[n0:]]
    return out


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
            if el.tag == "attributes":
                if el.findtext("divisions"):
                    div = int(el.findtext("divisions"))
                if el.findtext("measure-style/multiple-rest"):
                    out[i].append(("multiple-rest", None, None, el.findtext("measure-style/multiple-rest").strip()))
            elif el.tag == "backup":
                pos -= int(el.findtext("duration"))
            elif el.tag == "forward":
                pos += int(el.findtext("duration"))
            elif el.tag == "direction":
                st = int(el.findtext("staff") or 1) - 1
                for dt in el.findall("direction-type"):
                    for d in dt:
                        if d.tag == "wedge" and d.get("type") != "stop":
                            out[i].append(("wedge", st, None))
                        elif d.tag == "pedal" and d.get("type") in ("start", "stop"):
                            out[i].append(("pedal", st, None))
                        elif d.tag == "octave-shift":
                            out[i].append(("octave-shift", st, None))
                        elif d.tag == "dynamics":
                            for c in d:
                                out[i].append(("dynamics", st, None, c.text if c.tag == "other-dynamics" else c.tag))
                        elif d.tag == "words" and (d.text or "").strip():
                            out[i].append(("words", st, None, d.text.strip()))
                        elif d.tag == "metronome":
                            pm = d.findtext("per-minute")
                            try:
                                bpm = float(pm)
                            except (TypeError, ValueError):
                                bpm = 0
                            mk = metronome_key(d.findtext("beat-unit"), len(d.findall("beat-unit-dot")), bpm)
                            if mk:
                                out[i].append(("metronome", st, None, mk))
            elif el.tag == "harmony":
                r, b = el.find("root"), el.find("bass")
                root = (r.findtext("root-step"), int(float(r.findtext("root-alter") or 0))) \
                    if r is not None and (r.find("root-step").get("text") != "") else None
                bass = (b.findtext("bass-step"), int(float(b.findtext("bass-alter") or 0))) if b is not None else None
                off = int(el.findtext("offset") or 0)
                out[i].append(("harmony", None, float(F(pos + off, div)),
                               chord_key({"root": root, "kind": el.findtext("kind"), "bass": bass})))
            elif el.tag == "barline":
                e = el.find("ending")
                if e is not None and e.get("type") == "start":
                    out[i].append(("ending", None, None, e.get("number")))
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
                for ly in el.findall("lyric"):
                    t = (ly.findtext("text") or "").strip()
                    if t:
                        hy = "-" if ly.findtext("syllabic") in ("begin", "middle") else ""
                        out[i].append(("lyric", st, q, t + hy))
                for fg in el.findall("notations/technical/fingering"):
                    out[i].append(("fingering", st, q, (fg.text or "").strip()))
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
def score(gt, xml_path, stem=None):
    import musicxml_events
    import scoring
    n_st = gt["layout"]["n_staves"]
    truth = scoring.truth_measures(gt)
    pred = musicxml_events.read_chunk([xml_path], n_st) if xml_path else None
    tmarks = [t + (None,) for t in truth_marks(gt)] + truth_texts(gt, stem)
    pmarks = xml_marks(xml_path) if xml_path else {}
    c = Counter()
    for t in tmarks:
        if not t[0].startswith("~"):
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
        b_loc = list(b)
        for t in a:
            if t[0].startswith("~"):          # a cut-off text: its reading is not counted
                tk = (t[0][1:], t[1], None, None, t[4])
                for lst in (b, b_loc):
                    for j, p in enumerate(lst):
                        if _text_match(tk, p, content=False):
                            lst.pop(j)
                            if lst is b:
                                c[("pred", tk[0])] -= 1
                            break
                continue
            if t[0] in TEXT_KINDS:
                for lst, key in ((b, "tp"), (b_loc, "loc")):
                    for j, p in enumerate(lst):
                        if _text_match(t, p, content=key == "tp"):
                            c[(key, t[0])] += 1
                            lst.pop(j)
                            break
                continue
            for j, p in enumerate(b):
                if p[0] == t[0] and p[1] == t[2] and (t[3] is None or p[2] is None or abs(p[2] - t[3]) < 1e-6):
                    c[("tp", t[0])] += 1
                    b.pop(j)
                    break
    return c


def _text_match(t, p, content=True):
    """Truth text t (kind, bar, staff, onset, content) and predicted p (kind,
    staff, onset, content) in aligned bars."""
    if p[0] != t[0]:
        return False
    if t[2] is not None and p[1] is not None and p[1] != t[2] and t[0] not in ("words", "metronome"):
        return False
    if t[0] in ON_ONSET and t[3] is not None and p[2] is not None and abs(p[2] - t[3]) > 1e-6:
        return False
    return not content or p[3] == t[4]


def one(job):
    stem, mode, xml_dir = job
    with open(stem + ".json", encoding="utf-8") as f:
        gt = json.load(f)
    kind = (gt.get("degradation") or {}).get("kind", "clean")
    if mode == "xml":
        p = os.path.join(xml_dir, os.path.basename(stem) + ".musicxml")
        return kind, score(gt, p if os.path.exists(p) else None, os.path.basename(stem))
    from primavista import assemble, detections, musicxml
    d = detections.load_sample(stem)
    try:
        res, _, _ = assemble.assemble(d)
    except Exception:  # noqa: BLE001
        return kind, score(gt, None)
    with tempfile.TemporaryDirectory() as td:
        p = musicxml.write(res, os.path.join(td, "s.musicxml"))
        return kind, score(gt, p, os.path.basename(stem))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--perfect", action="store_true", help="perfect detections (the truth's own boxes and masks)")
    ap.add_argument("--xml", help="folder of NNNN.musicxml written by eval_notes.py --keep")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--by-kind", action="store_true", help="a table per degradation too")
    a = ap.parse_args()
    if not a.perfect and not a.xml:
        ap.error("--perfect or --xml DIR")
    stems = sorted(os.path.join(BENCH, f[:-5]) for f in os.listdir(BENCH) if f.endswith(".json") and f[:-5].isdigit())
    stems = stems[:a.limit] if a.limit else stems
    mode = "xml" if a.xml else "perfect"
    with ProcessPoolExecutor(a.workers) as ex:
        got = list(ex.map(one, [(s, mode, a.xml) for s in stems]))
    for dk in (("clean", "scan", "video", "all") if a.by_kind else ("all",)):
        tot = Counter()
        for kd, c in got:
            if dk in (kd, "all"):
                tot.update(c)
        print(f"{dk}:\n{'mark':20} {'truth':>6} {'pred':>6} {'P':>6} {'R':>6} {'F1':>6} {'located':>8}")
        for k in KINDS:
            nt, npred, tp = tot[("truth", k)], tot[("pred", k)], tot[("tp", k)]
            if not nt and not npred:
                continue
            p = tp / npred if npred else 0.0
            r = tp / nt if nt else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            loc = f"{tot[('loc', k)] / nt:8.3f}" if k in TEXT_KINDS and nt else ""
            print(f"{k:20} {nt:6d} {npred:6d} {p:6.3f} {r:6.3f} {f1:6.3f} {loc}")


if __name__ == "__main__":
    main()
