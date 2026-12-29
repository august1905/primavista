"""Where Primavista fails on real images: per-system failure categories and
side-by-side pictures of the worst systems, from a real_bench.py run.

    python train/realbench_analyze.py --data <real_bench> --run <run> --set olimpic_test [--examples 16]

Writes <real_bench>/results/<run>/<set>/analysis.json (category counts, LMX
error tokens by kind over the set, the worst systems) and
<real_bench>/results/examples/<set>_<rank>_<id>.png: the input image on top,
the crop the reader saw with its staves and detections drawn on it below,
and a strip with the scores and the category.

First failing step of each system, decided in this order (systems with note F1
>= 0.9 and SER <= 15 count as "ok"):
  system finding   no system crop at all (page pipeline found no grand staff)
  staff detection  a crop, but the reader found no staff, or not two
  barlines         the bar count differs from the truth's
  symbols          pitches wrong: pitch-only F1 (onset ignored) < 0.85
  rhythm           pitches mostly right, onsets or durations wrong
  notation only    notes right; the LMX errors are slurs, ties, articulations,
                   key/time/clef tokens, beams, stems, voices (what the metric
                   counts besides the notes)
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import realbench_convert as conv  # noqa: E402

COLORS = {"notehead": (0, 160, 0), "rest": (30, 90, 160), "acc": (0, 0, 220), "clef": (180, 0, 180),     # BGR
          "ts": (180, 0, 180), "flag": (160, 160, 0), "dot": (0, 0, 120)}


def _color(name):
    for k, c in COLORS.items():
        if name.startswith(k):
            return c
    return (120, 120, 120)


def pitch_only_f1(pred_xml, gold_xml, n_staves=2):
    """F1 of the multiset of MIDI pitches (onsets and durations ignored)."""
    import musicxml_events
    t = musicxml_events.read_chunk([gold_xml], n_staves)
    p = musicxml_events.read_chunk([pred_xml], n_staves) if pred_xml and os.path.isfile(pred_xml) else None

    def bag(x):
        c = collections.Counter()
        for m in (x or {}).get("measures", []):
            for row in m["staves"]:
                for on, du, ps, g in (row or {}).get("events", []):
                    if not g:
                        c.update(int(q) for q in ps)
        return c
    a, b = bag(t), bag(p)
    tp = sum((a & b).values())
    return 2 * tp / max(1, sum(a.values()) + sum(b.values())), len(t["measures"]) if t else 0, \
        len(p["measures"]) if p else 0


def bar_length(chunk):
    """The most common bar length of a read score (onset + duration of its
    last-ending note, in quarters), or None: the meter the bars actually fill."""
    from fractions import Fraction
    c = collections.Counter()
    for m in (chunk or {}).get("measures", []):
        ends = [Fraction(on).limit_denominator(96) + Fraction(du).limit_denominator(96)
                for row in m["staves"] if row for on, du, ps, g in row.get("events", []) if not g]
        if ends:
            c[max(ends)] += 1
    return c.most_common(1)[0][0] if c else None


def meter_ok(pred_xml, gold_xml, n_staves=2):
    """Do the predicted bars fill the same length as the truth's? None: unknown."""
    import musicxml_events
    if not pred_xml or not os.path.isfile(pred_xml):
        return None
    t, p = bar_length(musicxml_events.read_chunk([gold_xml], n_staves)), \
        bar_length(musicxml_events.read_chunk([pred_xml], n_staves))
    return None if t is None or p is None else t == p


def classify(rec, f1, err_rate, pof, bars_t, bars_p, page, meter=None):
    """First failing step; err_rate is SER (systems) or OMR-NED (pages), in %.
    meter: whether the predicted bars fill the truth's bar length (None: unknown);
    a wrong one (time signature missed or not printed on the page, bar
    arithmetic not enforced) shifts every onset after it."""
    e = rec.get("error") or ""
    if not rec.get("ok"):
        return "system finding" if "no system" in e else "staff detection" if "staff" in e else "crash"
    if page and bars_t and bars_p < 0.8 * bars_t:
        return "system finding"          # whole systems of the page not found
    if f1 >= 0.9 and err_rate <= (30 if page else 15):
        return "ok"
    if bars_p != bars_t:
        return "barlines"
    if pof < 0.85:
        return "symbols"
    if page and meter is False:
        return "meter (bar length)"
    if f1 < 0.9:
        return "rhythm"
    return "notation only"


def overlay(item, out_png, text_lines, page_mode=False, staves=2):
    """System: the input image above the crop the reader saw, with its staves
    and detections drawn. Page: the page the reader saw with the systems it
    found boxed."""
    import cv2
    import numpy as np
    from primavista import detections, net, pages, reader, staff
    import real_bench
    gray = detections.read_gray(item["image"])
    panels = []
    W = 1600

    def fit(img):
        f = W / img.shape[1]
        return cv2.resize(img, (W, max(1, int(img.shape[0] * f))), interpolation=cv2.INTER_AREA)
    if page_mode:
        page = pages.prepare_page(pages.PageSource("x", gray), staves)
        vis = cv2.cvtColor(page.img, cv2.COLOR_GRAY2BGR)
        for i, (y0, y1, x0, x1) in enumerate(page.boxes):
            cv2.rectangle(vis, (x0 + 2, y0 + 2), (x1 - 3, y1 - 3), (0, 160, 0), 3)
            cv2.putText(vis, f"system {i + 1}", (x0 + 8, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 160, 0), 2)
        panels.append(fit(vis))
        crops = []
    else:
        model = reader.load_model(log=lambda *_: None)
        page = pages.prepare_page(pages.PageSource("x", real_bench.pad_white(gray)), 2)
        crops = page.crops()
        panels.append(fit(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)))
    if crops:
        cy = page.img.shape[0] / 2
        k = min(range(len(crops)), key=lambda i: abs((page.boxes[i][0] + page.boxes[i][1]) / 2 - cy))
        c = crops[k]
        system = staff.find_staves(c)                        # as reader.read_array does
        il = system.interline if system.staves else staff.CANON_S
        out = net.infer(model, c, interline=il)
        found = staff.rescue(c, system, out["objects"], out["masks"].get("staff_line"))
        if found is not system:
            if found.staves and abs(found.interline - il) > 0.05 * il:
                out = net.infer(model, c, interline=found.interline)
            system = found
        vis = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
        for st in system.staves:
            for i in range(5):
                xs = np.arange(st.x0, st.x1 + 1, 4)
                pts = np.stack([xs, [st.line_y(i, x) for x in xs]], 1).astype(np.int32)
                cv2.polylines(vis, [pts], False, (255, 140, 0), 1)
        for _, name, cx, cyy, w, h, sc in out["objects"]:
            col = _color(name)
            cv2.rectangle(vis, (int(cx - w / 2), int(cyy - h / 2)), (int(cx + w / 2), int(cyy + h / 2)), col, 1)
        panels.append(fit(vis))
    strip = np.full((22 * len(text_lines) + 10, W, 3), 255, np.uint8)
    for i, t in enumerate(text_lines):
        cv2.putText(strip, t[:150], (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    panels.append(strip)
    img = np.concatenate([np.pad(p, ((0, 6), (0, 0), (0, 0)), constant_values=200) for p in panels], 0)
    ok, buf = cv2.imencode(".png", img)
    with open(out_png, "wb") as f:
        f.write(buf.tobytes())


def main():
    import real_bench
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=real_bench.default_root())
    ap.add_argument("--run", required=True)
    ap.add_argument("--set", default="olimpic_test")
    ap.add_argument("--examples", type=int, default=16)
    a = ap.parse_args()
    root = os.path.abspath(a.data)
    set_dir = os.path.join(root, "results", a.run, a.set)
    pred_dir = os.path.join(set_dir, "pred")
    with open(os.path.join(set_dir, "items.jsonl"), encoding="utf-8") as f:
        recs = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
    items = {it["id"]: it for it in real_bench.load_items(root, a.set, 0, 0) if it["id"] in recs}
    page = real_bench.SETS[a.set]["kind"] == "page"
    truth_kind = "kern" if os.path.isfile(os.path.join(set_dir, "scores_omrned_kern.json")) else "musicxml"
    if page:       # OMR-NED against the **kern truth if the set has one, else the MusicXML; edit kinds from musicdiff
        with open(os.path.join(set_dir, f"scores_omrned_{truth_kind}.json"), encoding="utf-8") as f:
            sc = {r["id"]: {"errors": r.get("edit") or 0, "gold": r.get("gold_syms") or 0,
                            "rate": 100.0 * (r.get("omr_ned") if r.get("omr_ned") is not None else 1.0),
                            "kinds": {k.replace(" OMR-ED", ""): v for k, v in (r.get("by_kind") or {}).items() if v}}
                  for r in json.load(f)}
    else:
        with open(os.path.join(set_dir, "scores_lmx.json"), encoding="utf-8") as f:
            sc = {}
            for r in json.load(f):
                with open(items[r["id"]]["lmx"], encoding="utf-8") as g:
                    ec = conv.error_categories(g.read(), r["pred_lmx"])
                sc[r["id"]] = {"errors": r["errors"], "gold": r["gold_tokens"],
                               "rate": 100.0 * r["errors"] / max(1, r["gold_tokens"]), "kinds": ec}
    with open(os.path.join(set_dir, "scores_notes.json"), encoding="utf-8") as f:
        notes = {}
        for r in json.load(f):
            tp, n_p, n_t = r.get("tp_pod", 0), r.get("n_pred", 0), r.get("n_truth", 0)
            notes[r["id"]] = 2 * tp / max(1, n_p + n_t)
    rows, cats, toks = [], collections.Counter(), collections.Counter()
    for iid, it in items.items():
        if iid not in sc:
            continue
        pred_xml = os.path.join(pred_dir, iid + ".musicxml")
        pof, bt, bp = pitch_only_f1(pred_xml if recs[iid].get("ok") else None, it["musicxml"],
                                    real_bench.SETS[a.set].get("staves", 2))
        f1 = notes.get(iid, 0.0)
        mo = meter_ok(pred_xml if recs[iid].get("ok") else None, it["musicxml"],
                      real_bench.SETS[a.set].get("staves", 2)) if page else None
        cat = classify(recs[iid], f1, sc[iid]["rate"], pof, bt, bp, page, mo)
        cats[cat] += 1
        for k, v in sc[iid]["kinds"].items():
            toks[(cat, k.split(":")[0])] += v
        rows.append({"id": iid, "category": cat, "error_rate": round(sc[iid]["rate"], 2),
                     "note_f1": round(f1, 3), "pitch_only_f1": round(pof, 3), "bars_truth": bt, "bars_pred": bp, "meter_ok": mo,
                     "errors": sc[iid]["errors"], "error": recs[iid].get("error"),
                     "interline": recs[iid].get("interline"), "systems_found": recs[iid].get("systems_found"),
                     "top_errors": dict(collections.Counter(sc[iid]["kinds"]).most_common(4))})
    # error tokens by category, and by token kind over the whole set
    by_cat = collections.Counter()
    for r in rows:
        by_cat[r["category"]] += r["errors"]
    kinds = collections.Counter()
    for (c, k), v in toks.items():
        kinds[k] += v
    total_err = sum(r["errors"] for r in rows)
    # how much note F1 is lost to wrong or missing pitches, and how much more to
    # onsets and durations (mean over systems that were read)
    read = [r for r in rows if r["category"] not in ("system finding", "staff detection", "crash")]
    loss = {"systems_read": len(read)}
    if read:
        loss["pitch_only_F1"] = round(sum(r["pitch_only_f1"] for r in read) / len(read), 4)
        loss["note_F1"] = round(sum(r["note_f1"] for r in read) / len(read), 4)
    worst = sorted(rows, key=lambda r: (-r["errors"], r["id"]))
    out = {"items": len(rows), "metric": f"OMR-NED vs {truth_kind}" if page else "SER (LMX)", "categories": dict(cats.most_common()), "note_F1_loss": loss,
           "errors_by_first_failure": {k: [v, round(100.0 * v / max(1, total_err), 1)] for k, v in by_cat.most_common()},
           "error_tokens_by_kind": {k: [v, round(100.0 * v / max(1, total_err), 1)] for k, v in kinds.most_common()},
           "worst": worst[:50]}
    with open(os.path.join(set_dir, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("items", "categories", "note_F1_loss", "errors_by_first_failure",
                                           "error_tokens_by_kind")}, indent=1))
    if a.examples:
        ex_dir = os.path.join(root, "results", "examples")
        os.makedirs(ex_dir, exist_ok=True)
        for old in os.listdir(ex_dir):            # this set's pictures from an earlier analysis
            if old.startswith(a.set + "_") and old[len(a.set) + 1:len(a.set) + 3].isdigit():
                os.remove(os.path.join(ex_dir, old))
        # the worst systems, at most two per category so every kind of failure is shown
        picked, per = [], collections.Counter()
        for r in worst:
            if r["category"] == "ok" or per[r["category"]] >= max(2, a.examples // 4):
                continue
            picked.append(r)
            per[r["category"]] += 1
            if len(picked) >= a.examples:
                break
        for rank, r in enumerate(picked, 1):
            metric = "OMR-NED" if page else "SER"
            lines = [f"{a.set} {r['id']}: {r['category']}   {metric} {r['error_rate']}%   note F1 {r['note_f1']}   "
                     f"pitch-only F1 {r['pitch_only_f1']}   bars truth {r['bars_truth']} / read {r['bars_pred']}   "
                     f"interline {r['interline']}",
                     f"top {'OMR-NED' if page else 'LMX'} errors: " + ", ".join(f"{k} {v}" for k, v in r["top_errors"].items())
                     + (f"   error: {r['error']}" if r["error"] else ""),
                     "top: input; below: crop read, staves blue, heads green, accidentals red, "
                     "clefs/time purple, rests brown, flags teal, other grey"]
            png = os.path.join(ex_dir, f"{a.set}_{rank:02d}_{r['id']}.png")
            try:
                if page:
                    lines[2] = "the page as the reader saw it (scaled, deskewed), with the systems it found boxed in green"
                overlay(items[r["id"]], png, lines, page_mode=page, staves=real_bench.SETS[a.set].get("staves", 2))
            except Exception as e:  # noqa: BLE001
                print(f"{r['id']}: no picture ({type(e).__name__}: {e})", file=sys.stderr)


if __name__ == "__main__":
    main()
