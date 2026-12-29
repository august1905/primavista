"""MusicXML normalisation shared by the real-image scorers (standard library only).

The public benchmarks score a reading in a fixed shape: OLiMPiC's LMX expects
one piano part with two staves and MuseScore's voice numbers (1-4 on the upper
staff, 5-8 on the lower). Different readers write the same music differently
(two one-staff parts, voices numbered 1, 2, 3 ...), and those labels carry no
music. `normalize` maps any reading to that shape before it is linearised, the
same way for every reader, so the score measures music, not labels:

    root = ET.parse(path).getroot()
    root = normalize(root)           # merge one-staff parts, renumber voices

Also: token Levenshtein distance and SER as OLiMPiC's zeus/ser_metric.py
computes it (sum of edit distances / sum of gold lengths).
"""
import copy
import xml.etree.ElementTree as ET
from fractions import Fraction as F


# ----------------------------------------------------------------- edit distance
def levenshtein(a, b):
    """Edit distance between two token lists (insert, delete, substitute = 1)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def ser(golds, preds):
    """Symbol error rate (percent) over paired token strings, as OLiMPiC's
    ser_metric: sum of distances / sum of gold token counts."""
    err = tot = 0
    for g, p in zip(golds, preds):
        g, p = g.split(), (p or "").split()
        err += levenshtein(g, p)
        tot += len(g)
    return 100.0 * err / max(1, tot)


# ----------------------------------------------------------------- MusicXML shape
def _strip_ns(root):
    for e in root.iter():
        if isinstance(e.tag, str) and "}" in e.tag:
            e.tag = e.tag.split("}", 1)[1]
    return root


def _part_staves(part):
    n = 1
    for st in part.iter("staves"):
        try:
            n = max(n, int(st.text))
        except (TypeError, ValueError):
            pass
    return n


def _measure_divs(measures):
    """Divisions in force at each measure of a part."""
    out, d = [], 1
    for m in measures:
        for a in m.findall("attributes"):
            x = a.find("divisions")
            if x is not None and x.text:
                d = int(float(x.text))
        out.append(d)
    return out


def _measure_length(m, div):
    """Furthest point reached in the measure (in quarters)."""
    pos = best = F(0)
    for e in m:
        if e.tag == "note":
            if e.find("chord") is not None or e.find("grace") is not None:
                continue
            d = e.find("duration")
            pos += F(int(float(d.text)), div) if d is not None and d.text else 0
        elif e.tag == "backup":
            pos -= F(int(float(e.find("duration").text)), div)
        elif e.tag == "forward":
            pos += F(int(float(e.find("duration").text)), div)
        best = max(best, pos)
    return best


def _scale_durations(el, num, den):
    for d in el.iter("duration"):
        if d.text:
            d.text = str(int(F(int(float(d.text))) * num / den))


def merge_parts(root, max_parts=2):
    """Merge one-staff parts (as some readers write a piano system) into one
    part with several staves. Parts that already have several staves, or a
    score with one part, are left alone. Only the first `max_parts` parts are
    merged (a piano system has two staves); the rest are dropped."""
    parts = root.findall("part")
    if len(parts) < 2 or any(_part_staves(p) > 1 for p in parts[:max_parts]):
        return root
    parts = parts[:max_parts]
    ms = [p.findall("measure") for p in parts]
    divs = [_measure_divs(x) for x in ms]
    common = 1                          # one divisions value for all: the lcm
    for dl in divs:
        for d in dl:
            a, b = common, d
            while b:
                a, b = b, a % b
            common = common * d // a
    order = {"divisions": 0, "key": 1, "time": 2, "staves": 3, "clef": 4}
    new_part = ET.Element("part", id=parts[0].get("id", "P1"))
    for i in range(max(len(x) for x in ms)):
        nm, head, length = None, None, F(0)
        for k, plist in enumerate(ms):
            if i >= len(plist):
                continue
            src = copy.deepcopy(plist[i])
            _scale_durations(src, common, divs[k][i])
            for e in src.iter("note"):
                st = e.find("staff")
                if st is None:
                    st = ET.SubElement(e, "staff")
                st.text = str(k + 1)
            for e in list(src.iter("note")) + list(src.iter("forward")):
                v = e.find("voice")
                if k > 0 and v is not None and v.text and v.text.isdigit():
                    v.text = str(int(v.text) + 4 * k)
            kids = list(src)
            lead = []                       # attributes before the first note
            for e in kids:
                if e.tag in ("note", "backup", "forward"):
                    break
                if e.tag == "attributes":
                    lead.append(e)
            for a in src.findall("attributes"):
                for x in a.findall("divisions"):
                    a.remove(x)
                for c in a.findall("clef"):
                    c.set("number", str(k + 1))
                if k > 0:
                    for tag in ("key", "time"):
                        for x in a.findall(tag):
                            a.remove(x)
            if nm is None:
                nm = ET.SubElement(new_part, "measure", dict(src.attrib))
                head = ET.SubElement(nm, "attributes")
                if i == 0:
                    ET.SubElement(head, "divisions").text = str(common)
                    ET.SubElement(head, "staves").text = str(len(ms))
            elif length:
                b = ET.SubElement(nm, "backup")
                ET.SubElement(b, "duration").text = str(int(length * common))
            for a in lead:
                for c in list(a):
                    head.append(c)
            for e in kids:
                if e not in lead:
                    nm.append(e)
            length = _measure_length(src, common)
        kids = sorted(list(head), key=lambda c: order.get(c.tag, 5))
        for c in list(head):
            head.remove(c)
        for c in kids:
            head.append(c)
        if not len(head):
            nm.remove(head)
    for p in root.findall("part"):
        root.remove(p)
    root.append(new_part)
    pl = root.find("part-list")
    if pl is not None:
        for sp in pl.findall("score-part")[1:]:
            pl.remove(sp)
    return root


def relabel_voices(root):
    """MuseScore's voice numbers: in each measure the voices whose first note
    sits on staff s get 4(s-1)+1, 4(s-1)+2, ... in order of first appearance."""
    for part in root.findall("part"):
        for m in part.findall("measure"):
            first_staff, order = {}, []
            for e in m:
                if e.tag not in ("note", "forward"):
                    continue
                v = e.find("voice")
                if v is None or not v.text:
                    continue
                st = e.find("staff")
                s = int(st.text) if st is not None and st.text and st.text.isdigit() else 1
                if v.text not in first_staff:
                    first_staff[v.text] = s
                    order.append(v.text)
            mapping, used = {}, {}
            for v in order:
                s = first_staff[v]
                k = used.get(s, 0)
                used[s] = k + 1
                mapping[v] = str(4 * (s - 1) + 1 + k) if k < 4 else str(4 * (s - 1) + 4)
            for e in m:
                if e.tag in ("note", "forward"):
                    v = e.find("voice")
                    if v is not None and v.text in mapping:
                        v.text = mapping[v.text]
    return root


_STEPS = "CDEFGAB"


def _pitch_key(note):
    p = note.find("pitch")
    try:
        alter = float(p.findtext("alter") or 0)
        return int(p.findtext("octave")) * 7 + _STEPS.index(p.findtext("step")), alter
    except (TypeError, ValueError):
        return None


def sort_chords(root):
    """Chords as MuseScore (and so every OLiMPiC truth) writes them: notes
    from the lowest up, beams on the first note only. LMX lists chord notes in
    file order and emits every note's beams, so a reader that writes chords
    top-down, or repeats the beams on each chord note, would otherwise lose
    tokens for nothing. The first note keeps the chord's stem and beams."""
    for m in root.iter("measure"):
        kids = list(m)
        i = 0
        while i < len(kids):
            j = i + 1
            if kids[i].tag == "note" and kids[i].find("chord") is None:
                while j < len(kids) and kids[j].tag == "note" and kids[j].find("chord") is not None:
                    j += 1
            group = kids[i:j]
            i = j
            if len(group) < 2:
                continue
            order = group
            if all(_pitch_key(n) is not None for n in group):
                order = sorted(group, key=_pitch_key)
            first = group[0]
            beams = first.findall("beam")
            stem = first.find("stem")
            for n in group:
                for c in n.findall("chord") + n.findall("beam"):
                    n.remove(c)
            for n in order[1:]:
                n.insert(0, ET.Element("chord"))
            new_first = order[0]
            if stem is not None and new_first is not first:
                old = new_first.find("stem")
                if old is not None:
                    old.text = stem.text
                else:
                    new_first.append(copy.deepcopy(stem))
            for bm in beams:
                new_first.append(bm)
            if order != group:
                pos = list(m).index(group[0])
                for n in group:
                    m.remove(n)
                for k, n in enumerate(order):
                    m.insert(pos + k, n)
    return root


def explicit_key(root):
    """No key signature written at the start = C major: write it as fifths 0,
    as MuseScore (and so the OLiMPiC truth) always does."""
    for part in root.findall("part"):
        m = part.find("measure")
        if m is None or m.find("attributes/key") is not None:
            continue
        a = m.find("attributes")
        if a is None:
            a = ET.Element("attributes")
            m.insert(0, a)
        k = ET.Element("key")
        ET.SubElement(k, "fifths").text = "0"
        kids = [c for c in a if c.tag == "divisions"]
        a.insert(len(kids), k)
    return root


def drop_hidden_times(root):
    """A time signature written print-object="no" is the meter in force where
    none is printed (Primavista writes one where the page shows none): LMX
    encodes only printed ones, as OLiMPiC's truth does."""
    for a in root.iter("attributes"):
        for t in a.findall("time"):
            if t.get("print-object") == "no":
                a.remove(t)
    return root


def normalize(root):
    """Any reader's MusicXML of one piano system -> one part, two staves,
    MuseScore voice numbers, an explicit key, no hidden time signature.
    `root` is changed in place and returned."""
    _strip_ns(root)
    if root.tag == "score-timewise":
        raise ValueError("score-timewise MusicXML is not supported")
    for part in root.iter("part"):          # e.g. oemer's <sound> outside any measure, which
        for c in list(part):                # stops the LMX linearizer cold
            if c.tag != "measure":
                part.remove(c)
    merge_parts(root)
    relabel_voices(root)
    sort_chords(root)
    explicit_key(root)
    drop_hidden_times(root)
    return root


# ----------------------------------------------------------------- where LMX errors are
LMX_CATEGORIES = (
    ("pitch", lambda t: len(t) == 2 and t[0] in "ABCDEFG" and t[1].isdigit()),
    ("rest", lambda t: t.startswith("rest")),
    ("duration", lambda t: t in ("1024th", "512th", "256th", "128th", "64th", "32nd", "16th", "eighth",
                                 "quarter", "half", "whole", "breve", "long", "maxima", "dot", "grace")),
    ("accidental", lambda t: t in ("sharp", "flat", "natural", "double-sharp", "flat-flat", "natural-sharp",
                                   "natural-flat")),
    ("chord", lambda t: t == "chord"),
    ("tuplet", lambda t: t.startswith("tuplet") or ("in" in t and t.replace("in", "").isdigit())),
    ("beam", lambda t: t.startswith("beam:")),
    ("stem", lambda t: t.startswith("stem:")),
    ("voice", lambda t: t.startswith("voice:")),
    ("staff", lambda t: t.startswith("staff:")),
    ("backup/forward", lambda t: t in ("backup", "forward")),
    ("measure", lambda t: t == "measure"),
    ("key/time/clef", lambda t: t.startswith(("key:", "clef:", "beats:", "beat-type:")) or t == "time"),
    ("tie", lambda t: t.startswith("tied")),
    ("slur", lambda t: t.startswith("slur")),
    ("articulation/ornament", lambda t: t in ("fermata", "arpeggiate", "staccato", "accent", "strong-accent",
                                             "tenuto", "trill-mark") or t.startswith("tremolo")),
)


def lmx_category(tok):
    for name, test in LMX_CATEGORIES:
        if test(tok):
            return name
    return "other"


def edit_ops(gold, pred):
    """Levenshtein alignment of two token lists -> [(op, gold token, pred token)]
    with op in 'del' (gold token missing), 'ins' (extra token), 'sub'."""
    n, m = len(gold), len(pred)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        gi = gold[i - 1]
        Di, Dp = D[i], D[i - 1]
        for j in range(1, m + 1):
            Di[j] = min(Dp[j] + 1, Di[j - 1] + 1, Dp[j - 1] + (gi != pred[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        # among equal-cost steps prefer: match or same-kind substitution,
        # then deletion, insertion, and a substitution across kinds last
        diag = i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (gold[i - 1] != pred[j - 1])
        same = diag and (gold[i - 1] == pred[j - 1] or lmx_category(gold[i - 1]) == lmx_category(pred[j - 1]))
        if same:
            if gold[i - 1] != pred[j - 1]:
                ops.append(("sub", gold[i - 1], pred[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops.append(("del", gold[i - 1], None))
            i -= 1
        elif j > 0 and D[i][j] == D[i][j - 1] + 1:
            ops.append(("ins", None, pred[j - 1]))
            j -= 1
        else:
            ops.append(("sub", gold[i - 1], pred[j - 1]))
            i, j = i - 1, j - 1
    return ops[::-1]


def error_categories(gold, pred):
    """Count edit operations by the category of the token involved (a
    substitution counts under the gold token's category)."""
    out = {}
    for op, g, p in edit_ops(gold.split(), (pred or "").split()):
        c = lmx_category(g if g is not None else p)
        k = f"{c}:{op}"
        out[k] = out.get(k, 0) + 1
    return out


def corrupt(root, every=5):
    """A damaged copy of a score, to check that a scorer sees damage: every
    `every`-th pitched note moves one step up, the note after it loses its
    accidental mark and the one after that is turned into a rest."""
    k = 0
    notes = list(root.iter("note"))
    for idx, n in enumerate(notes):
        p = n.find("pitch")
        if p is None:
            continue
        k += 1
        if k % every == 0:
            st = p.find("step")
            i = "CDEFGAB".index(st.text)
            st.text = "CDEFGAB"[(i + 1) % 7]
            if i == 6:
                o = p.find("octave")
                o.text = str(int(o.text) + 1)
        elif k % every == 1 and k > 1:
            for a in n.findall("accidental"):
                n.remove(a)
        elif k % every == 2 and k > 2 and n.find("chord") is None and n.find("grace") is None \
                and not (idx + 1 < len(notes) and notes[idx + 1].find("chord") is not None):
            pos = list(n).index(p)
            n.remove(p)
            n.insert(pos, ET.Element("rest"))
    return root


def normalize_file(src, dst):
    root = normalize(ET.parse(src).getroot())
    ET.ElementTree(root).write(dst, encoding="utf-8", xml_declaration=True)
    return dst
