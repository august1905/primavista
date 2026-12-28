"""Born-digital PDFs read from their vectors vs from their pixels, scored
against the score they were engraved from.

    python train/eval_vecpdf.py --pdmx INDEX.jsonl --pdf-root DIR --mxl-root DIR \
        [--n 100] [--modes vector,raster] [--workers 2] [--out results.jsonl]
    python train/eval_vecpdf.py --mutopia INDEX.jsonl --root DIR ...

PDMX: MuseScore's PDF of each piece and its MusicXML (the .mxl the PDF was
engraved from). Mutopia: LilyPond's PDF and the MIDI it wrote (notes and
onsets only: pitch_onset is meaningful, durations and staves less so).
Whole pieces are scored (bars aligned with scoring.align, so a bar read
twice or missed costs that bar only). Per piece: note F1 (pitch + onset in
bar), exact bars, systems read, how each page was read; the summary is by
mode and engraver.
"""
import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))


# ----------------------------------------------------------------------------- truth
def mxl_to_xml(path, out_path):
    """The score inside a compressed .mxl, written as plain MusicXML."""
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        root = None
        if "META-INF/container.xml" in names:
            c = ET.fromstring(z.read("META-INF/container.xml"))
            for el in c.iter():
                if el.tag.endswith("rootfile") and el.get("full-path"):
                    root = el.get("full-path")
                    break
        if root is None:
            root = next(n for n in names if n.endswith((".xml", ".musicxml")) and not n.startswith("META-INF"))
        data = z.read(root)
    with open(out_path, "wb") as f:
        f.write(data)
    return out_path


def n_staves_of(xml_path):
    """Staves of the score: the sum over its parts of their <staves>."""
    import xml.etree.ElementTree as ET
    root = ET.parse(xml_path).getroot()
    total = 0
    for part in root.findall("part"):
        st = part.find(".//attributes/staves")
        total += int(st.text) if st is not None and st.text and st.text.strip().isdigit() else 1
    return total


def midi_truth(mid_path, pickup=0.0):
    """Bars of (onset in bar, duration, [midi]) events from a MIDI file, cut
    at its time signatures, the first bar `pickup` quarters long if > 0.
    All notes on one staff (pitch_onset ignores staves)."""
    from fractions import Fraction as F
    from music21 import converter, meter, note, chord
    # LilyPond's MIDI is exact (384 ticks a quarter): a fine grid keeps
    # 32nds and 16th triplets, which the default (4, 3) moves
    sc = converter.parse(mid_path, quantizePost=True, quarterLengthDivisors=(8, 6))
    notes = []
    for n in sc.recurse().notes:
        on = F(n.getOffsetInHierarchy(sc)).limit_denominator(48)
        ps = [p.midi for p in (n.pitches if isinstance(n, chord.Chord) else [n.pitch])]
        notes.append((on, F(n.quarterLength).limit_denominator(48), ps))
    tss = sorted({(F(t.getOffsetInHierarchy(sc)).limit_denominator(48), t.barDuration.quarterLength)
                  for t in sc.recurse().getElementsByClass(meter.TimeSignature)})
    if not tss:
        tss = [(F(0), 4.0)]
    end = max((o + d for o, d, _ in notes), default=F(0))
    bars, t = [], F(0)
    if pickup > 0:
        bars.append((F(0), F(pickup).limit_denominator(48)))
        t = bars[0][1]
    while t < end:
        L = F(next(l for o, l in reversed(tss) if o <= t) if any(o <= t for o, _ in tss) else tss[0][1]) \
            .limit_denominator(48)
        bars.append((t, L))
        t += L
    out = []
    for b0, L in bars:
        ev = {}
        for o, d, ps in notes:
            if b0 <= o < b0 + L:
                ev.setdefault((float(o - b0), float(d)), []).extend(ps)
        events = [(k[0], k[1], sorted(v), False) for k, v in sorted(ev.items())]
        row = {"events": events, "chords": [], "len": float(L), "has_content": True, "rep_start": False,
               "rep_end": False, "ending": 0}
        out.append({"staves": [row], "len": float(L), "rep_start": False, "rep_end": False, "ending": 0,
                    "chords": []})
    return {"measures": out}


def _unfold(xml_path, out_path):
    """The reading with its repeats written out (music21), as a MIDI file
    plays them; None if music21 can't."""
    from music21 import converter
    try:
        sc = converter.parse(xml_path)
        sc.expandRepeats().write("musicxml", fp=out_path)
        return out_path
    except Exception:  # noqa: BLE001 - repeats music21 can't follow
        return None


def _one_staff(pred):
    """All staves of a reading merged into one (for MIDI truth)."""
    if not pred:
        return pred
    ms = []
    for m in pred["measures"]:
        ev = [e for r in m["staves"] if r for e in r["events"]]
        row = {"events": ev, "chords": [], "len": m["len"], "has_content": True, "rep_start": False,
               "rep_end": False, "ending": 0}
        ms.append(dict(m, staves=[row]))
    return dict(pred, measures=ms)


# ----------------------------------------------------------------------------- one piece
def one(job):
    import scoring
    import musicxml_events
    from primavista import cli
    out = {"id": job["id"], "engraver": job["engraver"], "mode": job["mode"]}
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="vecpdf-") as tmp:
        xml = os.path.join(tmp, "out.musicxml")
        rep = {}
        try:
            n_read, n_sys = cli.read_files([job["pdf"]], xml, log=lambda *a: None, report=rep,
                                           pdf_mode=job["mode"])
            out.update(systems=n_sys, systems_read=n_read)
        except Exception as e:  # noqa: BLE001
            out.update(error=f"{type(e).__name__}: {e}", systems=0, systems_read=0)
        out["pages"] = [p.get("read") for p in rep.get("pages", [])]
        out["seconds"] = round(time.perf_counter() - t0, 2)
        if job.get("truth_mxl"):
            txml = mxl_to_xml(job["truth_mxl"], os.path.join(tmp, "truth.musicxml"))
            ns = n_staves_of(txml)
            truth = musicxml_events.read_chunk([txml], ns)
            pred = musicxml_events.read_chunk([xml], ns) if os.path.isfile(xml) else None
        else:
            # MIDI plays the repeats: the reading is compared as printed and
            # with its repeats written out, its first bar a pickup or not;
            # the best of these counts (the same for every mode)
            xmls = [xml] if os.path.isfile(xml) else []
            if xmls:
                u = _unfold(xml, os.path.join(tmp, "unfolded.musicxml"))
                xmls += [u] if u else []
            best = None
            for x in xmls:
                p = _one_staff(musicxml_events.read_chunk([x], 8))
                pick = p["measures"][0]["len"] if p and p["measures"] else 0.0
                for pk in sorted({0.0, pick}):
                    tr = midi_truth(job["truth_mid"], pk)
                    c = scoring.compare(p, tr)
                    if best is None or c.get("tp_po", 0) > best[2].get("tp_po", 0):
                        best = (p, tr, c)
            pred, truth = (best[0], best[1]) if best else (None, midi_truth(job["truth_mid"]))
        if truth is None:
            out["error"] = out.get("error") or "truth unreadable"
            return out
        out["counts"] = scoring.compare(pred, truth)
    return out


# ----------------------------------------------------------------------------- selection
def _key(s):
    return hashlib.sha1(s.encode()).hexdigest()


def pdmx_jobs(index, pdf_root, mxl_root, n, max_bars, max_tracks):
    items = []
    with open(index, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            try:
                bars, tracks = int(r.get("bars") or 0), int(r.get("n_tracks") or 0)
            except ValueError:
                continue
            if not (4 <= bars <= max_bars and 1 <= tracks <= max_tracks):
                continue
            pdf = os.path.join(pdf_root, r["file"])
            mxl = os.path.join(mxl_root, *r["mxl"].split("/")[1:])
            if os.path.isfile(pdf) and os.path.isfile(mxl):
                items.append({"id": r["file"], "pdf": pdf, "truth_mxl": mxl, "engraver": "MuseScore"})
    items.sort(key=lambda j: _key(j["id"]))
    return items[:n]


def _engraver(pdf, ly_version):
    """'LilyPond 2.18', 'MusiXTeX' ... from the PDF's Creator/Producer."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(pdf)
    try:
        md = doc.get_metadata_dict()
        n = len(doc)
    finally:
        doc.close()
    who = f"{md.get('Creator', '')} {md.get('Producer', '')}"
    if "lilypond" in who.lower():
        return f"LilyPond {str(ly_version or '?')[:4]}", n
    if "dvips" in who.lower() or "tex" in who.lower():
        return "MusiXTeX", n
    return (who.split() or ["?"])[0], n


def mutopia_jobs(index, root, n, max_pages=4):
    items = []
    with open(index, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("pdf") or not r.get("mid"):
                continue
            pdf, mid = os.path.join(root, r["pdf"]), os.path.join(root, r["mid"])
            if os.path.isfile(pdf) and os.path.isfile(mid):
                items.append({"id": str(r.get("id") or r["pdf"]), "pdf": pdf, "truth_mid": mid,
                              "ly": r.get("ly_version")})
    items.sort(key=lambda j: _key(j["id"]))
    out = []
    for j in items:
        eng, pages = _engraver(j["pdf"], j.pop("ly"))
        if pages <= max_pages:
            out.append(dict(j, engraver=eng))
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdmx", help="index.jsonl of the PDMX PDFs")
    ap.add_argument("--pdf-root")
    ap.add_argument("--mxl-root")
    ap.add_argument("--mutopia", help="index.jsonl of the Mutopia pieces")
    ap.add_argument("--root", help="the Mutopia folder")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-bars", type=int, default=120)
    ap.add_argument("--max-tracks", type=int, default=1)
    ap.add_argument("--max-pages", type=int, default=4, help="Mutopia: pieces of at most this many pages")
    ap.add_argument("--modes", default="vector,raster")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", help="per-piece results (jsonl)")
    ap.add_argument("--resume", action="store_true", help="keep the pieces already in --out, read the rest")
    a = ap.parse_args()
    import scoring
    jobs = []
    if a.pdmx:
        jobs += pdmx_jobs(a.pdmx, a.pdf_root, a.mxl_root, a.n, a.max_bars, a.max_tracks)
    if a.mutopia:
        jobs += mutopia_jobs(a.mutopia, a.root, a.n, a.max_pages)
    modes = a.modes.split(",")
    work = [dict(j, mode=m) for j in jobs for m in modes]
    results = []
    if a.resume and a.out and os.path.isfile(a.out):
        with open(a.out, encoding="utf-8") as f:
            results = [json.loads(line) for line in f if line.strip()]
        done = {(r["id"], r["mode"]) for r in results}
        work = [w for w in work if (w["id"], w["mode"]) not in done]
    fo = open(a.out, "a" if a.resume else "w", encoding="utf-8") if a.out else None
    pool = ProcessPoolExecutor(a.workers) if a.workers > 1 else None
    it = pool.map(one, work) if pool else map(one, work)
    for k, r in enumerate(it):
        results.append(r)
        c = r.get("counts") or {}
        print(f"[{k + 1}/{len(work)}] {r['mode']:6s} {r['id'][:40]:40s} {r.get('error', '')} "
              f"notes {int(c.get('n_truth', 0))} tp {int(c.get('tp_po', 0))} pred {int(c.get('n_pred', 0))} "
              f"exact {int(c.get('bar_exact', 0))}/{int(c.get('bars_truth', 0))} {r.get('pages')} {r['seconds']}s",
              flush=True)
        if fo:
            fo.write(json.dumps(r) + "\n")
            fo.flush()
    if pool:
        pool.shutdown()
    groups = {}
    for r in results:
        if "counts" in r:
            groups.setdefault((r["engraver"].split()[0], r["mode"]), []).append(r["counts"])
            if r["engraver"].startswith("LilyPond"):
                groups.setdefault((r["engraver"], r["mode"]), []).append(r["counts"])
    for (eng, mode), cs in sorted(groups.items()):
        s = scoring.summarize(cs)
        print(f"{eng:13s} {mode:7s} pieces {len(cs):4d} notes {s['notes']:6d} pitch_onset F1 "
              f"{s['pitch_onset']['F1']:.4f} (P {s['pitch_onset']['P']:.3f} R {s['pitch_onset']['R']:.3f}) "
              f"+dur {s['pitch_onset_dur']['F1']:.4f} exact bars {s['exact_bar_rate']:.4f}")


if __name__ == "__main__":
    main()
