"""Training data for the sequence reader: licence-clean MusicXML drawn with
Verovio and cut into system images exactly as the reader crops a page, each
with its LMX token target.

    python train/seq_data.py index                         # candidate scores -> seq/index.jsonl
    python train/seq_data.py shards --split train --systems 100000 --workers 2
    python train/seq_data.py shards --split val --systems 2000
    python train/seq_data.py bench --n 40                  # throughput per core
    python train/seq_data.py show <shard.tar> [k]          # one sample: image + tokens

Everything goes to $PRIMAVISTA_DATA/seq/ (shards/<split>/NNNNN.tar + index).
Heavy jobs go through the PC's job gate (gate/gate.py).

Sources (all read-only, licence id kept per sample):
  PDMX (CC BY 4.0 dataset of uploads marked public domain / CC0):
      `no_license_conflict` subset, genre classical / folk / religious music,
      one piano part. Scores without a genre (74 % of PDMX) are left out until
      the owner decides (they may hold arrangements of copyrighted songs).
  OpenScore Lieder (CC0): the piano part of each song, through its MusicXML copy
      in PDMX.
  Held out, never rendered: every OLiMPiC dev/test score (they are OpenScore
  Lieder songs) and the Lieder evaluation pool, by MuseScore id and by
  composer + title in PDMX copies.

A sample: the system image at 20 px per staff space, uint8 (0 ink, 255 paper),
the crop the reader makes of a page (staves.canonicalize geometry: staff bands
at the layout's fixed positions, neighbours intruding as on a page), and the
system's tokens (OLiMPiC's convention: each system after the first re-states
clefs and key; time signatures only where written). Degradation is not baked in:
seq_train.py degrades on the fly.

Shard = an uncompressed tar of <key>.png + <key>.json (WebDataset layout), so
the same files stream from object storage on a rented GPU.
"""
import argparse
import copy
import csv
import glob
import io
import json
import os
import random
import re
import sys
import tarfile
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]

DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(REPO, "data")
SEQ = os.environ.get("PRIMAVISTA_SEQ") or os.path.join(DATA, "seq")
SOURCES = os.path.join(DATA, "sources")
REAL = os.path.join(DATA, "real_bench")
VECPDF = os.path.join(DATA, "vecpdf", "data", "pdmx_pdf")     # MuseScore's PDFs of PDMX pieces

GENRES_OK = ("classical", "folk", "religiousmusic")
# MuseScore PDFs are scarce: their index takes the data pipeline's genre rule
# (train/make_v3.py: everything but these genres, untagged pieces included)
GENRES_OUT = re.compile(r"pop|rock|film|soundtrack|movie|anime|game|rap|hip|electronic|r&b|soul|disco|"
                        r"metal|k-pop|musical|tv", re.I)


EXCLUDE_SYSTEMS = os.path.join(SEQ, "contam", "exclude_systems.jsonl")


def excluded(extra=()):
    """(source, id) of scores that must not be trained on: seq/exclude.jsonl,
    written by train/seq_exclude.py (benchmark pieces and their near copies),
    and the files in `extra` (the same format)."""
    out = set()
    for p in (os.path.join(SEQ, "exclude.jsonl"), *extra):
        if p and os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                out |= {(r["source"], str(r["id"])) for r in map(json.loads, filter(str.strip, f))}
    return out


def excluded_all():
    """excluded() and the system-level matches (train/seq_contam.py: scores holding
    >= 25 % of a benchmark system's or page's rare fingerprints): what every run and
    every rendering from 31 Dec 2026 on leaves out."""
    return excluded((EXCLUDE_SYSTEMS,))
# engraved SMuFL fonts (Petaluma, a handwritten jazz face, is left out: no benchmark
# or target print looks like it)
FONTS = ["Leipzig", "Bravura", "Leland", "Gootville"]


# ======================================================================== sources
def _norm_text(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def held_out():
    """MuseScore ids and (composer surname, title) keys that must never be
    trained on: OLiMPiC dev/test scores and the Lieder evaluation pool."""
    ids = set()
    idx = os.path.join(REAL, "data", "olimpic_scanned", "index.jsonl")
    if os.path.isfile(idx):
        with open(idx, encoding="utf-8") as f:
            for line in f:
                ids.add(json.loads(line)["id"].split("_")[0])
    lieder = []
    with open(os.path.join(SOURCES, "openscore_lieder", "manifest.jsonl"), encoding="utf-8") as f:
        for line in f:
            lieder.append(json.loads(line))
    keys = set()
    for r in lieder:
        if r["id"] in ids or r.get("eval"):
            ids.add(r["id"])
            parts = r["mscx"].split("/")
            surname = _norm_text(parts[1].split(",")[0]) if len(parts) > 1 else ""
            title = _norm_text(re.sub(r"^\d+_", "", parts[-2])) if len(parts) > 2 else ""
            if surname and len(title) >= 4:
                keys.add((surname, title))
    return ids, keys, lieder


def build_index(log=print):
    """Candidate scores -> seq/index.jsonl (one json per score: source, id,
    path, licence). Reads only the catalogues: whether a score really is one
    piano part (1 or 2 staves) is checked when it is rendered."""
    os.makedirs(SEQ, exist_ok=True)
    ids, keys, lieder = held_out()
    out, skipped = [], {"held_out": 0}
    pd_dir = os.path.join(SOURCES, "pdmx")
    with open(os.path.join(pd_dir, "PDMX.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["subset:no_license_conflict"] != "True" or row["subset:deduplicated"] != "True":
                continue
            if not any(g in GENRES_OK for g in (row["genres"] or "").split("-")):
                continue
            if len(row["mxl"] or "") <= 2:      # no MusicXML file for this item
                continue
            if row["n_tracks"] == "1" and row["tracks"] == "0":
                source = "pdmx"
            elif row["n_tracks"] == "2" and "0" in row["tracks"].split("-"):
                source = "pdmx_song"          # maybe voice + piano: checked when rendered
            else:
                continue
            mid = os.path.splitext(os.path.basename(row["metadata"]))[0]
            title = _norm_text(row["title"] + " " + row["song_name"])
            comp = _norm_text(row["composer_name"] + " " + row["artist_name"])
            if mid in ids or any(sn in comp and t in title for sn, t in keys):
                skipped["held_out"] += 1
                continue
            out.append({"source": source, "id": mid, "path": "pdmx/" + row["mxl"][2:], "licence": row["license"],
                        "licence_url": row["license_url"], "genre": row["genres"],
                        "bars": int(float(row["song_length.bars"] or 0))})
    seen = {r["path"] for r in out}
    for r in lieder:
        if not (r.get("mxl") and r.get("mxl_present")):
            continue
        if r["id"] in ids:
            skipped["held_out"] += 1
            continue
        path = "pdmx/" + r["mxl"].split("pdmx/", 1)[-1]
        out = [x for x in out if x["path"] != path] if path in seen else out
        out.append({"source": "openscore_lieder", "id": r["id"], "path": path, "licence": r["licence"],
                    "licence_url": r["licence_url"], "genre": "lied", "bars": 0})
    with open(os.path.join(SEQ, "index.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    summary = {"scores": len(out), "skipped": skipped,
               "by_source": dict(__import__("collections").Counter(r["source"] for r in out)),
               "licences": dict(__import__("collections").Counter(r["licence"] for r in out))}
    with open(os.path.join(SEQ, "index_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    log(json.dumps(summary))
    return out


def read_mxl(path):
    """MusicXML root of an .mxl / .musicxml file (namespaces stripped)."""
    if path.endswith(".mxl"):
        with zipfile.ZipFile(path) as z:
            name = None
            if "META-INF/container.xml" in z.namelist():
                c = ET.fromstring(z.read("META-INF/container.xml"))
                rf = c.find(".//{*}rootfile")
                name = rf.get("full-path") if rf is not None else None
            name = name or next(n for n in z.namelist() if n.endswith((".xml", ".musicxml")) and "META" not in n)
            data = z.read(name)
    else:
        with open(path, "rb") as f:
            data = f.read()
    root = ET.fromstring(data)
    for e in root.iter():
        if isinstance(e.tag, str) and "}" in e.tag:
            e.tag = e.tag.split("}", 1)[1]
    return root


def _staves_of(part):
    n = 1
    for s in part.iter("staves"):
        try:
            n = max(n, int(s.text))
        except (TypeError, ValueError):
            pass
    return n


def pick_parts(root):
    """(piano part, voice part or None): the only part of a one-part score
    (1 or 2 staves); otherwise the one part with two staves, with the
    one-staff part right above it as the voice (a song). (None, None) if
    the score has no such shape."""
    parts = root.findall("part")
    if len(parts) == 1:
        return (parts[0], None) if _staves_of(parts[0]) in (1, 2) else (None, None)
    two = [p for p in parts if _staves_of(p) == 2]
    if len(two) != 1:
        return None, None
    i = parts.index(two[0])
    voice = parts[i - 1] if i > 0 and _staves_of(parts[i - 1]) == 1 else None
    return two[0], voice


# ======================================================================== preparing a score
def prepare_score(root, piano, voice=None):
    """The score (changed in place) holding only the piano part (and the voice
    part above it when given), without page/system breaks, multi-bar rest
    groupings, credits and layout hints: Verovio lays it out itself, one
    measure per measure. Voices are numbered and chords ordered as MuseScore
    writes them, the key is explicit (the benchmark's normalisation)."""
    import realbench_convert as conv
    keep = [x for x in (voice, piano) if x is not None]
    ids = [x.get("id") for x in keep]
    for x in list(root.findall("part")):
        root.remove(x)
    for x in keep:                       # voice above piano
        root.append(x)
    pl = root.find("part-list")
    if pl is not None:
        sps = {sp.get("id"): sp for sp in pl if sp.tag == "score-part"}
        for sp in list(pl):
            pl.remove(sp)
        for i in ids:
            if i in sps:
                pl.append(sps[i])
    for tag in ("credit", "defaults", "identification", "work", "movement-title", "movement-number"):
        for e in list(root.findall(tag)):
            root.remove(e)
    for x in keep:
        for m in x.iter("measure"):
            for pr in list(m.findall("print")):
                m.remove(pr)
            for att in m.findall("attributes"):
                for ms in list(att.findall("measure-style")):
                    att.remove(ms)
            for d in list(m.findall("direction")):
                # page text that is not music (rehearsal boxes are kept)
                if d.find("direction-type/words") is not None and len(d.findall("direction-type")) == 1:
                    txt = "".join(d.find("direction-type/words").itertext()).strip()
                    if len(txt) > 40:
                        m.remove(d)
    conv.relabel_voices(root)
    conv.sort_chords(root)
    conv.explicit_key(root)
    return root


def single_part_score(root, part):
    return prepare_score(root, part)


def window(root, a, b):
    """The score cut to measures [a, b): the first kept measure of every part
    re-states the clefs, key and divisions in force (what a system start
    prints)."""
    from primavista.seq.lmx import split_part_to_systems
    for part in root.findall("part"):     # changes `root` in place
        ms = [m for m in part if m.tag == "measure"]
        for k in (a, b):
            if 0 < k < len(ms):
                pr = ET.Element("print")
                pr.set("new-system", "yes")
                ms[k].insert(0, pr)
        systems = [x for pg in split_part_to_systems(part) for x in pg.systems]
        keep = systems[0 if a == 0 else 1]
        for e in list(part):
            part.remove(e)
        for m in keep.part:
            for pr in list(m.findall("print")):
                m.remove(pr)
            part.append(m)
    return root


# ======================================================================== notation the sources lack
_NOTE_ORDER_AFTER_NOTATIONS = ("lyric", "play", "listen")


def _notations(note):
    """The note's <notations>, created in its MusicXML place if missing."""
    nt = note.find("notations")
    if nt is None:
        nt = ET.Element("notations")
        later = [k for k, e in enumerate(note) if e.tag in _NOTE_ORDER_AFTER_NOTATIONS]
        note.insert(later[0] if later else len(note), nt)
    return nt


def enrich(root, rng, p=0.5):
    """With probability p, adds to the piano part (the last part) what PDMX pieces
    rarely carry but nineteenth-century piano writing is full of (OLiMPiC has ~4x
    our slurs, ~7x our staccatos, ~10x our arpeggios per token): a slur over some
    beamed groups, staccato on some, arpeggio signs on some chords. Pitches and
    rhythm are untouched; the picture and the tokens come from the same score,
    so they agree. Changes `root` in place; returns the number of marks added."""
    if rng.random() >= p:
        return 0
    part = root.findall("part")[-1]
    p_slur, p_stacc, p_arp = rng.choice([0, .25, .5]), rng.choice([0, .1, .3]), rng.choice([0, .05, .15])
    added = 0
    for m in part.findall("measure"):
        notes = m.findall("note")
        busy = any(n.find("notations/slur") is not None for n in notes)
        # chords: a note and the <chord/> notes after it
        i = 0
        while i < len(notes):
            j = i + 1
            while j < len(notes) and notes[j].find("chord") is not None:
                j += 1
            grp = notes[i:j]
            if (len(grp) >= 2 and rng.random() < p_arp
                    and all(n.find("rest") is None and n.find("grace") is None for n in grp)
                    and all(n.find("notations/arpeggiate") is None for n in grp)):
                for n in grp:
                    _notations(n).append(ET.Element("arpeggiate"))
                added += 1
            i = j
        # beamed groups of one voice (chord heads only)
        open_ = {}
        for n in notes:
            if n.find("chord") is not None or n.find("grace") is not None:
                continue
            b = n.find("beam[@number='1']")
            if b is None:
                continue
            v = n.findtext("voice", "1")
            if b.text == "begin":
                open_[v] = [n]
            elif v in open_:
                open_[v].append(n)
            if b.text != "end" or v not in open_:
                continue
            grp = open_.pop(v)
            if len(grp) < 2:
                continue
            if not busy and rng.random() < p_slur:
                for n_, kind in ((grp[0], "start"), (grp[-1], "stop")):
                    sl = ET.Element("slur")
                    sl.set("type", kind)
                    sl.set("number", "6")
                    _notations(n_).insert(0, sl)
                added += 1
            elif (rng.random() < p_stacc and all(n_.find("notations/articulations") is None
                                                 and n_.find("notations/tied") is None for n_ in grp)):
                for n_ in grp:
                    art = ET.SubElement(_notations(n_), "articulations")
                    ET.SubElement(art, "staccato")
                added += 1
    return added


def hide_tuplet_numbers(root, rng, p=0.5, keep=2, all_share=0.2):
    """With probability p (for a score with tuplets), hides the number and the
    bracket of tuplet groups the way printed music does once a passage has shown
    a few: in `all_share` of those scores all of them, otherwise every group after
    the first `keep` of a passage (tuplet groups in consecutive measures). The
    time-modification stays, so the tokens still say 3in2: the reader must infer
    unmarked triplets from beaming, the other voices and the meter, as olimpic's
    scans demand. Changes `root` in place; returns the number of groups hidden."""
    starts = [(k, t) for k, m in enumerate(root.findall("part")[-1].findall("measure"))
              for t in m.iter("tuplet") if t.get("type") == "start"]
    if not starts or rng.random() >= p:
        return 0
    hide_all = rng.random() < all_share
    hidden, run, last = 0, 0, None
    for k, t in starts:
        run = run + 1 if last is not None and k - last <= 1 else 1
        last = k
        if hide_all or run > keep:
            t.set("bracket", "no")
            t.set("show-number", "none")
            hidden += 1
    return hidden


# ======================================================================== rendering
_R = None


# free text fonts for machines without the Windows ones (a rented Linux box):
# (family, file name patterns, weight), searched in $PRIMAVISTA_FONTS and the
# usual font folders
FREE_TEXT_FONTS = [
    ("Liberation Serif", ["LiberationSerif-*.ttf"], 4),
    ("TeX Gyre Termes", ["texgyretermes-*.otf"], 2),
    ("TeX Gyre Pagella", ["texgyrepagella-*.otf"], 1.5),
    ("TeX Gyre Bonum", ["texgyrebonum-*.otf"], 0.7),
    ("TeX Gyre Schola", ["texgyreschola-*.otf"], 0.7),
    ("DejaVu Serif", ["DejaVuSerif*.ttf"], 0.5),
    ("Liberation Sans", ["LiberationSans-*.ttf"], 0.8),
]


def _free_text_fonts():
    import glob
    roots = [os.environ.get("PRIMAVISTA_FONTS") or "", "/usr/share/fonts", "/usr/local/share/fonts",
             os.path.expanduser("~/.fonts")]
    out = []
    for fam, pats, w in FREE_TEXT_FONTS:
        files = sorted({f for r in roots if r for p in pats for f in glob.glob(os.path.join(r, "**", p), recursive=True)})
        if files:
            out.append((fam, files, w))
    return out


def _render_mod():
    global _R
    if _R is None:
        import render
        if not render.TEXT_FONTS:
            render.TEXT_FONTS = _free_text_fonts()
            if not render.TEXT_FONTS:
                raise RuntimeError("no text fonts: install fonts-liberation / tex-gyre or set PRIMAVISTA_FONTS")
        _R = render
    return _R


def _parse_systems(page):
    """render.Page's first pass only: systems, staff lines, measure ids."""
    R = _render_mod()
    from lxml import etree
    S = R.SVG_NS
    for sy_el in page.pm.iter(f"{{{S}}}g"):
        if (sy_el.get("class") or "").split()[:1] != ["system"]:
            continue
        staves, measures, notes = {}, [], {}
        for m_el in sy_el.iter(f"{{{S}}}g"):
            if (m_el.get("class") or "").split()[:1] != ["measure"]:
                continue
            k = 0
            for st_el in m_el:
                if etree.QName(st_el).localname != "g" or (st_el.get("class") or "").split()[:1] != ["staff"]:
                    continue
                for p in st_el:
                    if etree.QName(p).localname == "path":
                        for (x0, y0), (x1, y1) in R._segments(p.get("d")):
                            if abs(y0 - y1) < 1e-6:
                                rec = staves.setdefault(k, {"ys": {}, "x0": 1e18, "x1": -1e18, "w": []})
                                rec["ys"].setdefault(round(y0), 0)
                                rec["x0"] = min(rec["x0"], x0, x1)
                                rec["x1"] = max(rec["x1"], x0, x1)
                                rec["w"].append(float(p.get("stroke-width") or 0))
                notes[k] = notes.get(k, 0) + sum(1 for n_el in st_el.iter(f"{{{S}}}g")
                                                 if (n_el.get("class") or "").split()[:1] == ["note"])
                k += 1
            measures.append(m_el.get("id"))
        sts = []
        for k in sorted(staves):
            rec = staves[k]
            import numpy as np
            sts.append({"ys_int": sorted(rec["ys"]), "x0_int": rec["x0"], "x1_int": rec["x1"],
                        "w_int": float(np.median(rec["w"])) if rec["w"] else 0.0})
        page.systems.append({"staves": sts, "measures": measures, "el": sy_el,
                             "notes": [notes.get(k, 0) for k in sorted(staves)]})
    page.setup_scale()
    for sy in page.systems:
        for st in sy["staves"]:
            st["ys"] = [page.Y(y) for y in st["ys_int"]]
            st["x0"], st["x1"] = page.X(st["x0_int"]), page.X(st["x1_int"])
            st["lw"] = st["w_int"] * page.K


def count_notes(tokens):
    """Visible noteheads in a token list (what Verovio draws as g.note)."""
    from primavista.seq.tokens import PITCH_SET
    n, hidden = 0, False
    for t in tokens:
        if t == "print-object:no":
            hidden = True
        elif t in PITCH_SET:
            n += 0 if hidden else 1
            hidden = False
        elif t in ("rest", "forward", "backup"):
            hidden = False
    return n


def render_systems(root, rng, font=None, max_pages=2, piece_end=True):
    """A prepared score -> [{"img", "tokens", "measures": [a, b), "page",
    "system", ...}] for the piano part (the last part). When a voice part is
    drawn above it, the crop is the piano system as the page pipeline cuts it
    on a song page: the voice staff (with its lyrics) above is a neighbour
    that intrudes into the top margin. Systems whose drawn notehead count on
    the piano staves differs from their tokens' are dropped (a measure
    mapping or import problem). Unless the window ends where the piece ends
    (`piece_end`), a short last system is dropped: Verovio does not justify
    it, and on a real page only a piece's final system is short."""
    import numpy as np
    from primavista.seq import tokens as T
    R = _render_mod()
    V = R.VIDEO
    parts = root.findall("part")
    piano_part = parts[-1]
    n_piano = _staves_of(piano_part)
    n_total = sum(_staves_of(x) for x in parts)
    p0 = n_total - n_piano                     # index of the first piano staff
    xml = ET.tostring(root, encoding="unicode")
    opts, extra = R.random_options(rng, n_total, font)
    opts = dict(opts)
    opts["svgAdditionalAttribute"] = []
    tk = R.verovio.toolkit()
    tk.setOptions(opts)
    if not tk.loadData(xml):
        raise RuntimeError("verovio could not load the MusicXML")
    fonts = extra["text_files"] + R.SMUFL_TEXT
    serif = extra["text_font"]
    pages = []
    n_pages = tk.getPageCount()
    for p in range(1, min(n_pages, max_pages) + 1):
        svg = tk.renderToSVG(p)
        page = R.Page(svg, opts["font"], opts)
        _parse_systems(page)
        pages.append((p, page))
    # measure index of each system: Verovio keeps one <measure> per MusicXML measure, in order
    starts, k = [], 0
    for p, page in pages:
        for sy in page.systems:
            sy["first"] = k
            starts.append(k)
            k += len(sy["measures"])
    sys_tokens = T.part_to_system_tokens(piano_part, starts)
    widths = [max(st["x1"] for st in sy["staves"]) - min(st["x0"] for st in sy["staves"])
              for _, page in pages for sy in page.systems if sy["staves"]]
    drop_last = (not piece_end and len(widths) > 1 and n_pages <= max_pages
                 and widths[-1] < 0.85 * float(np.median(widths)))
    n_systems = sum(len(page.systems) for _, page in pages)
    out = []
    j_all = 0
    for p, page in pages:
        sv = R.etree.tostring(page.root)
        gray = R.rasterize(sv, page.zoom, fonts, serif, mode="gray")
        lv = V.levels(gray)
        dark = V.binarize(gray, lv)
        norm = V.normalize(gray, lv)
        sysd = [R._system_dicts(page, sy) for sy in page.systems]
        ok = [i for i, x in enumerate(sysd) if len(x) == n_total and all(len(st["ys"]) == 5 for st in x)]
        layout = R.layout_for([sysd[i][p0:] for i in ok], n_piano, rng) if ok else None
        for j, sy in enumerate(page.systems):
            toks = sys_tokens[j_all] if j_all < len(sys_tokens) else None
            j_all += 1
            if j not in ok or toks is None or (drop_last and j_all == n_systems):
                continue
            if count_notes(toks) != sum(sy["notes"][p0:]):
                continue
            sd = sysd[j][p0:]
            if p0:      # song: the voice staff of this system above, the next system's below
                prev_ = sysd[j][:p0]
                next_ = sysd[j + 1][:p0] if j + 1 < len(sysd) and len(sysd[j + 1]) == n_total else None
            else:
                prev_ = sysd[j - 1] if j > 0 and len(sysd[j - 1]) == n_total else None
                next_ = sysd[j + 1] if j + 1 < len(sysd) and len(sysd[j + 1]) == n_total else None
            bb = R.bands(dark, norm, sd, prev_, next_, layout)
            if bb is None:
                continue
            x0, x1, W, bnds = bb
            img = R.paste(norm, x0, W, bnds, layout.h, 255, np.minimum)
            out.append({"img": img, "tokens": toks, "measures": [sy["first"], sy["first"] + len(sy["measures"])],
                        "page": p, "system": j, "font": opts["font"], "text_font": extra["text_font"],
                        "gaps": layout.gaps, "staves": n_piano, "voice_above": bool(p0)})
    return out


# ======================================================================== MuseScore's engraving
def build_mscore_index(log=print):
    """PDMX pieces whose MuseScore PDF is on disk (vecpdf/data/pdmx_pdf) ->
    seq/index_mscore.jsonl: licence-clean, held-out pieces dropped, the data
    pipeline's genre rule (GENRES_OUT); duplicate uploads kept (another
    engraving of known music; seq_exclude.py checks them against the
    benchmarks)."""
    import collections
    ids, keys, _ = held_out()
    with open(os.path.join(SOURCES, "pdmx", "PDMX.csv"), encoding="utf-8") as f:
        rows = {row["mxl"][2:]: row for row in csv.DictReader(f)}
    out, skipped = [], collections.Counter()
    with open(os.path.join(VECPDF, "index.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            row = rows.get(r["mxl"])
            if row is None:
                skipped["not in PDMX.csv"] += 1
                continue
            if row["subset:no_license_conflict"] != "True":
                skipped["licence"] += 1
                continue
            if GENRES_OUT.search(row["genres"] or ""):
                skipped["genre"] += 1
                continue
            # duplicates of other uploads are kept (another engraving of known music);
            # one piano part of 1-2 staves is checked on the MusicXML itself
            mid = os.path.splitext(os.path.basename(row["metadata"]))[0]
            title = _norm_text(row["title"] + " " + row["song_name"])
            comp = _norm_text(row["composer_name"] + " " + row["artist_name"])
            if mid in ids or any(sn in comp and t in title for sn, t in keys):
                skipped["held_out"] += 1
                continue
            out.append({"source": "pdmx_mscore", "id": mid, "path": "pdmx/" + r["mxl"], "pdf": r["file"],
                        "licence": row["license"], "licence_url": row["license_url"], "genre": row["genres"],
                        "bars": int(float(row["song_length.bars"] or 0))})
    with open(os.path.join(SEQ, "index_mscore.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    log(json.dumps({"scores": len(out), "skipped": dict(skipped)}))
    return out


def _heads_per_system(lay):
    """Noteheads (any kind) of each vector system, split half way between systems."""
    tops = [lay.staves[sy[0]].top for sy in lay.systems]
    bots = [lay.staves[sy[-1]].bottom for sy in lay.systems]
    cuts = [(bots[j] + tops[j + 1]) / 2 for j in range(len(tops) - 1)] + [1e18]
    n = [0] * len(lay.systems)
    for o in lay.objects:
        if o.cls.startswith("notehead"):
            n[next(j for j, c in enumerate(cuts) if o.cy < c)] += 1
    return n


def mscore_job(args):
    """Worker: one PDMX piece's MuseScore PDF -> samples. The MusicXML keeps
    MuseScore's system and page breaks, so the systems the page pipeline
    cuts from the PDF have exact targets; a system is kept when the PDF's
    vectors draw as many noteheads in it as its tokens have."""
    rec, seed = args[:2]
    t0 = time.time()

    def fail(msg):
        return {"rec": rec, "error": msg, "samples": [], "dt": time.time() - t0}
    try:
        import cv2
        from primavista import pages, vecextract, vector_pdf
        from primavista.seq import tokens as T
        root = read_mxl(os.path.join(SOURCES, rec["path"]))
        parts = root.findall("part")
        if len(parts) != 1 or _staves_of(parts[0]) not in (1, 2):
            return fail("not one part of 1-2 staves")
        piano = parts[0]
        n_st = _staves_of(piano)
        if piano.find(".//multiple-rest") is not None:
            return fail("multi-bar rests")
        ms = [m for m in piano if m.tag == "measure"]
        starts = [0] + [i for i, m in enumerate(ms) if i and any(
            pr.get("new-system") == "yes" or pr.get("new-page") == "yes" for pr in m.findall("print"))]
        root = prepare_score(root, piano)
        sys_tokens = T.part_to_system_tokens(root.find("part"), starts)
        drawn, n_pages = [], 0
        for src in pages.iter_pages([os.path.join(VECPDF, rec["pdf"])]):
            n_pages += 1
            if n_pages > 8:
                return fail("more than 8 pages")
            lay = vector_pdf.analyse(vecextract.extract(src.pdf_page))
            if not lay.systems:
                continue
            pg = pages.prepare_page(src, n_st)
            ok = (len(lay.systems) == len(pg.systems) and all(len(x) == n_st for x in lay.systems)
                  and all(len(x) == n_st for x in pg.systems))
            heads = _heads_per_system(lay)
            crops = pg.crops() if ok else [None] * len(lay.systems)
            drawn += [(crops[j], heads[j], n_pages) for j in range(len(lay.systems))]
        if len(drawn) != len(sys_tokens):
            return fail(f"{len(drawn)} systems drawn, {len(sys_tokens)} in the MusicXML")
    except Exception as e:  # noqa: BLE001 - a piece that fails is skipped and logged
        return fail(f"{type(e).__name__}: {e}"[:300])
    out = []
    for j, ((img, nh, pno), toks) in enumerate(zip(drawn, sys_tokens)):
        if img is None or count_notes(toks) != nh:
            continue
        ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        meta = {"tokens": " ".join(toks), "source": rec["source"], "id": rec["id"], "licence": rec["licence"],
                "measures": [starts[j], starts[j + 1] if j + 1 < len(starts) else len(ms)], "page": pno,
                "system": j, "font": "MuseScore", "text_font": "", "staves": n_st, "voice_above": False,
                "size": list(img.shape), "seed": seed}
        out.append((meta, buf.tobytes()))
    return {"rec": rec, "samples": out, "dt": time.time() - t0}


# ======================================================================== shards
TUPLETS_PER_BAR = 2.1      # notes under a tuplet per bar in OLiMPiC dev's truth (ours: ~0.15)


def weight_job(rec):
    """Tuplet notes per bar of one score's piano part (None if it has none)."""
    try:
        root = read_mxl(os.path.join(SOURCES, rec["path"]))
        piano, _ = pick_parts(root)
    except Exception:  # noqa: BLE001 - unreadable: no weight, the render skips it too
        return rec, None
    if piano is None:
        return rec, None
    bars = sum(1 for m in piano if m.tag == "measure")
    tup = sum(1 for n in piano.iter("note") if n.find("time-modification") is not None)
    return rec, tup / max(1, bars)


def build_weights(workers=4, log=print):
    """seq/weights.json: how often each score is drawn, 1 + 4 x its tuplet
    density relative to OLiMPiC's (at most 5). Tuplets are ~14x rarer in our
    sources than in the benchmark and enrich() cannot add them; this lifts
    them ~3.5x for ~60 % of the pieces' diversity (measured on 400 scores)."""
    from concurrent.futures import ProcessPoolExecutor
    with open(os.path.join(SEQ, "index.jsonl"), encoding="utf-8") as f:
        index = [json.loads(x) for x in f]
    out = {}
    with ProcessPoolExecutor(workers) as ex:
        for rec, d in ex.map(weight_job, index, chunksize=32):
            if d is not None:
                out[rec["source"] + ":" + rec["id"]] = round(1 + 4 * min(1.0, d / TUPLETS_PER_BAR), 3)
    with open(os.path.join(SEQ, "weights.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)
    w = list(out.values())
    log(f"weights for {len(w)} scores: mean {sum(w) / max(1, len(w)):.2f}, >1.5: {sum(x > 1.5 for x in w)}")


def _repeats(index, seed):
    """How many times each score enters the plan: the source boost times the
    tuplet weight (seq/weights.json, if built), rounded at random."""
    wp = os.path.join(SEQ, "weights.json")
    weights = {}
    if os.path.exists(wp):
        with open(wp, encoding="utf-8") as f:
            weights = json.load(f)
    rng = random.Random(seed + 2)
    out = []
    for r in index:
        x = BOOST.get(r["source"], 1) * weights.get(r["source"] + ":" + r["id"], 1.0)
        out.append(int(x) + (rng.random() < x - int(x)))
    return out


def _plan(index, split, seed):
    """Deterministic train/val split by score (val = 2 % of scores, never in train)."""
    out = []
    for r in index:
        key = ("pdmx" if r["source"] == "pdmx_mscore" else r["source"]) + r["id"]
        h = int.from_bytes(__import__("hashlib").sha1(key.encode()).digest()[:4], "little")
        is_val = h % 50 == 0
        if split.startswith("val") == is_val:
            out.append(r)
    rng = random.Random(seed)
    rng.shuffle(out)
    return out


def score_job(args):
    """Worker: one score (one random window, one font) -> samples (json-able
    dict + PNG bytes)."""
    rec, seed = args[:2]
    import cv2
    rng = random.Random(seed)
    t0 = time.time()
    try:
        root = read_mxl(os.path.join(SOURCES, rec["path"]))
        piano, voice = pick_parts(root)
        if piano is None:
            return {"rec": rec, "error": "no piano part", "samples": [], "dt": time.time() - t0}
        if rec["source"] == "pdmx_song" and voice is None:
            return {"rec": rec, "error": "not voice + piano", "samples": [], "dt": time.time() - t0}
        if rec["source"] == "openscore_lieder" and rng.random() < 0.15:
            voice = None                  # sometimes the piano part alone
        root = prepare_score(root, piano, voice)
        n = sum(1 for m in root.findall("part")[-1] if m.tag == "measure")
        span = rng.randint(14, 48)
        a = rng.randrange(0, max(1, n - span + 1)) if n > span and rng.random() < 0.85 else 0
        if a and rng.random() < 0.3:
            a = 0
        root = window(root, a, min(n, a + span))
        enrich(root, rng, ENRICH_P)
        hide_tuplet_numbers(root, rng, HIDE_TUPLETS_P)
        font = FONTS[seed % len(FONTS)]
        sysl = render_systems(root, rng, font=font, piece_end=a + span >= n)
    except Exception as e:  # noqa: BLE001 - a score that fails is skipped and logged
        return {"rec": rec, "error": f"{type(e).__name__}: {e}"[:300], "samples": [], "dt": time.time() - t0}
    out = []
    for s in sysl:
        ok, buf = cv2.imencode(".png", s["img"], [cv2.IMWRITE_PNG_COMPRESSION, 3])
        meta = {"tokens": " ".join(s["tokens"]), "source": rec["source"], "id": rec["id"],
                "licence": rec["licence"], "measures": [s["measures"][0] + a, s["measures"][1] + a],
                "page": s["page"], "system": s["system"], "font": s["font"], "text_font": s["text_font"],
                "staves": s["staves"], "voice_above": s["voice_above"], "size": list(s["img"].shape),
                "seed": seed}
        out.append((meta, buf.tobytes()))
    return {"rec": rec, "samples": out, "dt": time.time() - t0}


class ShardWriter:
    def __init__(self, folder, per_shard=1000, start=0):
        self.folder, self.per, self.k = folder, per_shard, start
        os.makedirs(folder, exist_ok=True)
        self.tar, self.n, self.total = None, 0, 0

    def _open(self):
        self.path = os.path.join(self.folder, f"{self.k:05d}.tar")
        self.tar = tarfile.open(self.path + ".part", "w")
        self.n = 0

    def add(self, key, meta, png):
        if self.tar is None:
            self._open()
        for name, data in ((key + ".png", png), (key + ".json", json.dumps(meta).encode("utf-8"))):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mtime = 0
            self.tar.addfile(ti, io.BytesIO(data))
        self.n += 1
        self.total += 1
        if self.n >= self.per:
            self.close()

    def close(self):
        if self.tar is not None:
            self.tar.close()
            os.replace(self.path + ".part", self.path)
            self.tar = None
            self.k += 1
            self.n = 0


BOOST = {"openscore_lieder": 4, "pdmx_song": 2}    # songs are OLiMPiC's domain: drawn more often
ENRICH_P = 0.5      # share of windows given the slurs, staccatos and arpeggios PDMX lacks (enrich())
HIDE_TUPLETS_P = 0.6   # share of scores with tuplets whose later groups lose their printed 3 (from 31 Dec;
                       # the ladder's pinned data was rendered before, without it)


SOURCE_KINDS = {    # --source: (index, shard folder suffix, worker, passes over the scores)
    "verovio": ("index.jsonl", "", "score_job", 3),
    "mscore": ("index_mscore.jsonl", "_ms", "mscore_job", 1),
}


def make_shards(split, systems, workers, seed=0, per_shard=1000, log=print, source="verovio", max_minutes=0):
    """Render until `systems` samples are written to seq/shards/<split>/
    (<split>_ms/ for MuseScore's PDFs; a split named val* holds the
    validation scores). Resumable: finished shards are kept, the score list
    continues after the last score used (progress.json). Scores in
    seq/exclude.jsonl are skipped. max_minutes: stop cleanly after this long
    (a slot of a shared job queue); rerun to continue."""
    from concurrent.futures import ProcessPoolExecutor
    index_name, suffix, job_name, passes = SOURCE_KINDS[source]
    job = globals()[job_name]
    with open(os.path.join(SEQ, index_name), encoding="utf-8") as f:
        index = [json.loads(x) for x in f]
    bad = excluded_all()
    folder = os.path.join(SEQ, "shards", split + suffix)
    if source == "mscore":    # a MuseScore PDF gives the same systems every time: one folder renders it
        for other in glob.glob(os.path.join(SEQ, "shards", "*", "samples.jsonl")):
            if os.path.dirname(other) != folder:
                with open(other, encoding="utf-8") as f:
                    bad |= {(r["source"], r["id"]) for r in map(json.loads, f) if r["source"] == "pdmx_mscore"}
    index = [r for r in index if (r["source"], r["id"]) not in bad]
    plan = _plan(index, split, seed)
    plan = [r for r, k in zip(plan, _repeats(plan, seed)) for _ in range(k)]
    random.Random(seed + 1).shuffle(plan)
    os.makedirs(folder, exist_ok=True)
    prog_path = os.path.join(folder, "progress.json")
    prog = {"next_score": 0, "written": 0, "shards": 0, "errors": 0, "seconds": 0.0, "cpu_render_s": 0.0}
    if os.path.exists(prog_path):
        with open(prog_path, encoding="utf-8") as f:
            prog = json.load(f)
    w = ShardWriter(folder, per_shard, start=prog["shards"])
    si_path = os.path.join(folder, "samples.jsonl")
    if os.path.exists(si_path):          # forget samples of a shard that was never finished
        with open(si_path, encoding="utf-8") as f:
            keep = [x for x in f if json.loads(x)["shard"] < prog["shards"]]
        with open(si_path, "w", encoding="utf-8") as f:
            f.writelines(keep)
    t0 = time.time()
    i = prog["next_score"]
    errs = open(os.path.join(folder, "errors.jsonl"), "a", encoding="utf-8")
    samples_index = open(os.path.join(folder, "samples.jsonl"), "a", encoding="utf-8")
    pending = []

    def flush_progress():
        prog.update({"next_score": i, "written": prog["written"], "shards": w.k,
                     "seconds": prog["seconds"] + time.time() - t0})
        with open(prog_path, "w", encoding="utf-8") as f:
            json.dump(prog, f)

    with ProcessPoolExecutor(workers) as ex:
        while prog["written"] + w.n < systems and i < len(plan) * passes:
            if max_minutes and time.time() - t0 > 60 * max_minutes:
                log(f"{split}: stopping after {max_minutes} min; rerun to continue")
                break
            batch = []
            while len(batch) < workers * 4 and i < len(plan) * passes:
                rec = plan[i % len(plan)]
                batch.append((rec, seed * 1_000_003 + i))
                i += 1
            for res in ex.map(job, batch):
                prog["cpu_render_s"] += res["dt"]
                if res.get("error"):
                    prog["errors"] += 1
                    errs.write(json.dumps({"id": res["rec"]["id"], "error": res["error"]}) + "\n")
                for meta, png in res["samples"]:
                    key = f"{split}{w.k:05d}_{w.n:04d}"
                    meta["key"] = key
                    w.add(key, meta, png)
                    samples_index.write(json.dumps({"key": key, "shard": w.k if w.tar else w.k - 1,
                                                    "id": meta["id"], "source": meta["source"],
                                                    "licence": meta["licence"],
                                                    "n_tokens": len(meta["tokens"].split()),
                                                    "w": meta["size"][1], "h": meta["size"][0]}) + "\n")
                    if w.tar is None:     # a shard was just closed
                        prog["written"] += per_shard
                        flush_progress()
            el = time.time() - t0
            log(f"{split}: {prog['written'] + w.n} systems, scores {i}, errors {prog['errors']}, "
                f"{(prog['written'] + w.n) / max(1e-9, prog['seconds'] + el):.2f} systems/s wall")
    prog["written"] += w.n
    w.close()
    flush_progress()
    errs.close()
    samples_index.close()
    return prog


def pack(out=None, log=print):
    """Everything a rented machine needs to render the shards itself, as one
    tar relative to $PRIMAVISTA_DATA: the two indexes, the exclusion lists, the
    MusicXML and MuseScore PDFs they name, the SMuFL fonts. (The benchmarks stay
    here; only the lists of training scores to leave out travel.)"""
    out = out or os.path.join(SEQ, "upload", "seq_sources.tar")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    files = [os.path.join(SEQ, "index.jsonl"), os.path.join(SEQ, "index_mscore.jsonl"),
             os.path.join(SEQ, "exclude.jsonl"), EXCLUDE_SYSTEMS]
    for name in ("index.jsonl", "index_mscore.jsonl"):
        with open(os.path.join(SEQ, name), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                files.append(os.path.join(SOURCES, r["path"]))
                if r.get("pdf"):
                    files.append(os.path.join(VECPDF, r["pdf"]))
    files += sorted(os.path.join(DATA, "fonts", x) for x in os.listdir(os.path.join(DATA, "fonts")))
    files = sorted(set(f for f in files if os.path.isfile(f)))
    with tarfile.open(out + ".part", "w") as t:
        for f in files:
            t.add(f, arcname=os.path.relpath(f, DATA).replace(os.sep, "/"))
    os.replace(out + ".part", out)
    log(f"{out}: {len(files)} files, {os.path.getsize(out) / 1e9:.2f} GB")
    return out


def bench(n, log=print):
    """Rendering throughput on one core: n scores."""
    with open(os.path.join(SEQ, "index.jsonl"), encoding="utf-8") as f:
        index = [json.loads(x) for x in f]
    plan = _plan(index, "train", 0)[:n]
    t0, c0 = time.time(), time.process_time()
    systems = errors = tokens = 0
    for i, rec in enumerate(plan):
        r = score_job((rec, i))
        systems += len(r["samples"])
        errors += bool(r.get("error"))
        tokens += sum(len(m["tokens"].split()) for m, _ in r["samples"])
    dt, dc = time.time() - t0, time.process_time() - c0
    out = {"scores": n, "systems": systems, "errors": errors, "wall_s": round(dt, 1), "cpu_s": round(dc, 1),
           "systems_per_core_s": round(systems / max(dc, 1e-9), 3), "tokens_per_system": round(tokens / max(1, systems), 1)}
    log(json.dumps(out))
    return out


def iter_shard(path):
    """(key, png bytes, meta) of every sample in a shard."""
    with tarfile.open(path) as t:
        cur = {}
        for m in t:
            key, ext = m.name.rsplit(".", 1)
            cur.setdefault(key, {})[ext] = t.extractfile(m).read()
            if "png" in cur[key] and "json" in cur[key]:
                d = cur.pop(key)
                yield key, d["png"], json.loads(d["json"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["index", "weights", "shards", "bench", "show", "pack"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--split", default="train")
    ap.add_argument("--systems", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-shard", type=int, default=1000)
    ap.add_argument("--max-minutes", type=float, default=0, help="shards: stop cleanly after this long")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--source", choices=list(SOURCE_KINDS), default="verovio",
                    help="verovio: rendered here; mscore: MuseScore's PDFs of PDMX pieces")
    a = ap.parse_args()

    def log(msg):
        print(time.strftime("%H:%M:%S"), msg, flush=True)
    if a.cmd == "index":
        (build_mscore_index if a.source == "mscore" else build_index)(log)
    elif a.cmd == "shards":
        make_shards(a.split, a.systems, a.workers, a.seed, a.per_shard, log, a.source, a.max_minutes)
    elif a.cmd == "bench":
        bench(a.n, log)
    elif a.cmd == "weights":
        build_weights(a.workers, log)
    elif a.cmd == "pack":
        pack(a.args[0] if a.args else None, log)
    elif a.cmd == "show":
        import cv2
        import numpy as np
        k = int(a.args[1]) if len(a.args) > 1 else 0
        for i, (key, png, meta) in enumerate(iter_shard(a.args[0])):
            if i == k:
                img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
                out = os.path.join(SEQ, f"show_{key}.png")
                cv2.imwrite(out, img)
                print(out, meta["tokens"][:400])
                break


if __name__ == "__main__":
    main()
