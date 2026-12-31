"""Score tokens of the sequence reader, and their way to and from MusicXML.

The token format is LMX, the linearised MusicXML of the OLiMPiC benchmark
(primavista/seq/lmx, vendored from its authors): one system = one token string,
measures separated by `measure`, notes as pitch + type + suffixes, voices
joined with `backup`/`forward`, staff/voice/stem written only when they
change. Why LMX and not **kern or a new format: docs/seq-reader.md.

    toks = musicxml_to_tokens(xml_text)          # first part, as OLiMPiC does
    xml = tokens_to_musicxml(toks)               # a complete MusicXML document
    ids = encode(toks); toks = decode(ids)       # model ids (specials first)
    systems = part_to_system_tokens(part, starts)   # one token list per system
    bars = split_measures(toks)                  # per-bar token lists (fusion)
    timing = measure_timing(bar)                 # does the bar add up?

Standard library only (no torch).
"""
import copy
import io
import xml.etree.ElementTree as ET
from fractions import Fraction as F

from .lmx import ALL_TOKENS, NOTE_TYPE_TO_QUARTER_MULTIPLE, Delinearizer, Linearizer, part_to_score
from .lmx.split_part_to_systems import split_part_to_systems
from .lmx.vocabulary import (ACCIDENTAL_TOKENS, NOTE_TYPE_TOKENS, PITCH_TOKENS, TIME_MODIFICATION_TOKENS,
                             VOICE_TOKENS)

# ------------------------------------------------------------------ vocabulary
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD, BOS, EOS, UNK = 0, 1, 2, 3
VOCAB = SPECIALS + list(dict.fromkeys(ALL_TOKENS))
TOK2ID = {t: i for i, t in enumerate(VOCAB)}

PREFIX = {"print-object:no", "grace", "grace:slash", "chord"}
KIND = set(PITCH_TOKENS) | {"rest", "forward", "backup"}
ROOT = set(NOTE_TYPE_TOKENS) | {"rest:measure"}
VOICES = set(VOICE_TOKENS)
TMOD = {t: F(int(t.split("in")[1]), int(t.split("in")[0])) for t in TIME_MODIFICATION_TOKENS}
ACCIDENTALS = set(ACCIDENTAL_TOKENS)


def encode(tokens, bos=True, eos=True):
    ids = [TOK2ID.get(t, UNK) for t in tokens]
    return ([BOS] if bos else []) + ids + ([EOS] if eos else [])


def decode(ids):
    """Model ids -> tokens (stops at <eos>, drops other specials)."""
    out = []
    for i in ids:
        i = int(i)
        if i == EOS:
            break
        if i >= len(SPECIALS) and i < len(VOCAB):
            out.append(VOCAB[i])
    return out


# ------------------------------------------------------------------ MusicXML -> tokens
def _strip_ns(root):
    for e in root.iter():
        if isinstance(e.tag, str) and "}" in e.tag:
            e.tag = e.tag.split("}", 1)[1]
    return root


def _root_of(xml):
    if isinstance(xml, ET.Element):
        return xml
    if isinstance(xml, bytes):
        xml = xml.decode("utf-8")
    return _strip_ns(ET.fromstring(xml))


def linearize_part(part, errors=None):
    """One <part> element -> LMX tokens (OLiMPiC's Linearizer, unknown tokens
    dropped and reported to `errors`, a list)."""
    err = io.StringIO()
    lin = Linearizer(errout=err, fail_on_unknown_tokens=False)
    lin.process_part(part)
    if errors is not None and err.getvalue():
        errors.extend(x for x in err.getvalue().splitlines() if x.strip())
    return list(lin.output_tokens)


def musicxml_to_tokens(xml, errors=None):
    """MusicXML text (or a parsed root) -> tokens of its first part."""
    root = _root_of(xml)
    part = root.find("part") if root.tag != "part" else root
    if part is None:
        return []
    return linearize_part(part, errors)


def part_to_system_tokens(part, starts, errors=None):
    """Cut a whole <part> into systems that begin at the measure indices
    `starts` (0-based, ascending; the first system always starts at 0) and
    linearise each the way OLiMPiC made its truth: every system after the
    first re-states the clefs and key in force (what is printed at a system
    start); a time signature appears only where the score has one.
    Returns one token list per system."""
    part = copy.deepcopy(part)
    measures = [m for m in part if m.tag == "measure"]
    for k in starts:
        if 0 < k < len(measures):
            m = measures[k]
            pr = m.find("print")
            if pr is None:
                pr = ET.Element("print")
                m.insert(0, pr)
            pr.set("new-system", "yes")
    # breaks the score had itself are not ours: drop them first
    for k, m in enumerate(measures):
        pr = m.find("print")
        if pr is not None and k not in starts:
            pr.attrib.pop("new-system", None)
            pr.attrib.pop("new-page", None)
    out = []
    for page in split_part_to_systems(part):
        for sy in page.systems:
            if len(sy.part):
                out.append(linearize_part(sy.part, errors))
    return out


# ------------------------------------------------------------------ tokens -> MusicXML
def _delinearize(tokens, errors):
    err = io.StringIO()
    d = Delinearizer(errout=err)
    d.process_text(" ".join(tokens))
    if errors is not None and err.getvalue():
        errors.extend(x for x in err.getvalue().splitlines() if x.strip())
    for i, m in enumerate(d.part_element.findall("measure")):
        if not m.get("number"):          # required by MusicXML; Verovio aligns parts by it
            m.set("number", str(i + 1))
    return d.part_element


def tokens_to_part(tokens, errors=None):
    """Tokens -> a <part> element (OLiMPiC's Delinearizer: tolerant, a broken
    sequence gives the music it can, problems go to `errors`). A model's
    output that still crashes it loses the measures that do, one by one; no
    measure at all gives an empty measure."""
    tokens = [t for t in tokens if t in TOK2ID and t not in SPECIALS]
    if "measure" in tokens:
        tokens = tokens[tokens.index("measure"):]
    try:
        if split_measures(tokens):
            return _delinearize(tokens, errors)
    except Exception as e:  # noqa: BLE001 - the delinearizer asserts on some broken input
        if errors is not None:
            errors.append(f"[ERROR] delinearizer: {type(e).__name__}: {e}")
    keep = []
    for bar in split_measures(tokens):
        try:
            _delinearize(join_measures(keep + [bar]), None)
            keep.append(bar)
        except Exception:  # noqa: BLE001
            if errors is not None:
                errors.append("[ERROR] dropped a measure the delinearizer cannot read")
    if keep:
        return _delinearize(join_measures(keep), errors)
    part = ET.Element("part")
    m = ET.SubElement(part, "measure", number="1")
    ET.SubElement(ET.SubElement(m, "attributes"), "divisions").text = "1"
    return part


def tokens_to_musicxml(tokens, errors=None):
    """Tokens -> a complete MusicXML document (text) with one piano part."""
    part = tokens_to_part(tokens, errors)
    tree = part_to_score(part)
    return ET.tostring(tree.getroot(), encoding="unicode", xml_declaration=False)


# ------------------------------------------------------------------ bars and timing
def split_measures(tokens):
    """Tokens -> list of measures, each a token list starting with `measure`
    (tokens before the first `measure` are dropped)."""
    bars, cur = [], None
    for t in tokens:
        if t == "measure":
            cur = ["measure"]
            bars.append(cur)
        elif cur is not None:
            cur.append(t)
    return bars


def join_measures(bars):
    return [t for b in bars for t in b]


def note_groups(bar):
    """One measure's tokens -> note-like groups, in order:
    {kind, prefixes, voice, root, suffixes} (kind: a pitch, rest, forward or
    backup) and attribute tokens as {kind: "attr", tokens}."""
    groups, cur = [], None
    for t in bar:
        if t == "measure":
            continue
        if t in PREFIX or t in KIND:
            if cur is None or cur["root"] is not None or (t in KIND and cur["kind"] is not None):
                cur = {"kind": None, "prefixes": [], "voice": None, "root": None, "suffixes": []}
                groups.append(cur)
            if t in PREFIX:
                cur["prefixes"].append(t)
            else:
                cur["kind"] = t
        elif t in VOICES and cur is not None and cur["root"] is None:
            cur["voice"] = t
        elif t in ROOT and cur is not None and cur["root"] is None:
            cur["root"] = t
        elif cur is not None and cur["root"] is not None and not _is_attr(t):
            cur["suffixes"].append(t)
        else:
            if groups and groups[-1]["kind"] == "attr" and cur is None:
                groups[-1]["tokens"].append(t)
            else:
                groups.append({"kind": "attr", "tokens": [t]})
            cur = None
    return groups


def _is_attr(t):
    return t.startswith(("key:", "clef:", "beats:", "beat-type:")) or t == "time"


def group_duration(g):
    """Duration in quarters of a note group (None for rest:measure)."""
    if g["root"] == "rest:measure":
        return None
    if g["root"] not in NOTE_TYPE_TO_QUARTER_MULTIPLE:
        return F(0)
    d = F(NOTE_TYPE_TO_QUARTER_MULTIPLE[g["root"]])
    dot = d / 2
    for s in g["suffixes"]:
        if s == "dot":
            d += dot
            dot /= 2
    for s in g["suffixes"]:
        if s in TMOD:
            d *= TMOD[s]
    return d


def measure_timing(bar, meter=None):
    """Follow the time cursor through one measure's tokens.
    Returns {"events": [(onset, dur, kind, voice, staff)], "end": furthest
    time reached, "neg": True if a backup went before 0, "meter": the time
    signature written in the bar (or the one given), "full": length in
    quarters if known, "adds_up": every voice ends at the bar length}."""
    t, last_onset = F(0), F(0)
    voice, staff = None, None
    events, neg = [], False
    ends = {}
    for g in note_groups(bar):
        if g["kind"] == "attr":
            toks = g["tokens"]
            if "time" in toks:
                try:
                    b = int(next(x for x in toks if x.startswith("beats:")).split(":")[1])
                    bt = int(next(x for x in toks if x.startswith("beat-type:")).split(":")[1])
                    meter = (b, bt)
                except StopIteration:
                    pass
            continue
        if g["voice"]:
            voice = g["voice"]
        for s in g["suffixes"]:
            if s.startswith("staff:"):
                staff = s
        d = group_duration(g)
        if g["kind"] == "backup":
            t -= d or 0
            if t < 0:
                neg, t = True, F(0)
            voice, staff = None, None
            continue
        if g["kind"] == "forward":
            t += d or 0
            if voice is not None:      # trailing space of a voice; a forward right after
                ends[voice] = max(ends.get(voice, F(0)), t)   # a backup belongs to the next voice
            continue
        if "grace" in g["prefixes"]:
            events.append((t, F(0), g["kind"], voice, staff))
            continue
        if "chord" in g["prefixes"]:
            events.append((last_onset, d, g["kind"], voice, staff))
            continue
        if d is None:          # whole-bar rest: as long as the bar
            d = F(meter[0] * 4, meter[1]) if meter else F(0)
        events.append((t, d, g["kind"], voice, staff))
        last_onset = t
        t += d
        ends[voice] = max(ends.get(voice, F(0)), t)
    full = F(meter[0] * 4, meter[1]) if meter else None
    end = max(ends.values(), default=F(0))
    adds = full is not None and not neg and all(e == full for e in ends.values()) and bool(ends)
    return {"events": events, "end": end, "neg": neg, "meter": meter, "full": full, "adds_up": adds,
            "voice_ends": ends}


def notes_of(bar, meter=None):
    """Sounding notes of one measure as a multiset key list:
    (onset, pitch token, accidental or '', duration) for every pitched note."""
    tm = measure_timing(bar, meter)
    out = []
    groups = [g for g in note_groups(bar) if g["kind"] != "attr"]
    evs = iter(tm["events"])
    for g in groups:
        if g["kind"] in ("backup", "forward"):
            continue
        ev = next(evs, None)
        if ev is None:
            break
        if g["kind"] in PITCH_SET:
            acc = next((s for s in g["suffixes"] if s in ACCIDENTALS), "")
            out.append((ev[0], g["kind"], acc, ev[1]))
    return out


PITCH_SET = set(PITCH_TOKENS)


def is_valid(tokens):
    """Cheap syntax check used to drop broken model outputs."""
    return bool(tokens) and tokens[0] == "measure" and all(t in TOK2ID for t in tokens)


def edit_distance(a, b):
    """Levenshtein distance between two token lists (substitution, insertion,
    deletion all cost 1): the numerator of the symbol error rate. Bit-parallel
    (Myers 1999, Hyyrö 2003): one pass over `a` with `len(b)`-bit integers."""
    if not a or not b:
        return len(a) + len(b)
    m = len(b)
    full, top = (1 << m) - 1, 1 << (m - 1)
    peq = {}
    for i, y in enumerate(b):
        peq[y] = peq.get(y, 0) | (1 << i)
    pv, mv, score = full, 0, m
    for x in a:
        eq = peq.get(x, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = (mv | ~(xh | pv)) & full
        mh = pv & xh
        if ph & top:
            score += 1
        elif mh & top:
            score -= 1
        ph = ((ph << 1) | 1) & full
        mh = (mh << 1) & full
        pv = (mh | ~(xv | ph)) & full
        mv = ph & xv
    return score


def _edit_distance_dp(a, b):
    """The plain dynamic programme (reference for tests)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def ser(pred, gold):
    """Symbol error rate of one prediction, in percent of the gold length."""
    return 100.0 * edit_distance(pred, gold) / max(1, len(gold))
