"""Read the text and numbers the network boxes, and say what they mean.

ReaderNet puts a box around every dynamic, fingering, chord symbol, lyric
syllable, tempo marking, other words, measure number, volta label and the
count of a multi-bar rest. This module reads what is written in each box:

    items = text.read(gray, glyphs, interline)     # [TextItem]
    text.attach(assembler, res)                    # read + put them on the solved system

One small recogniser reads every crop (TextNet: a convolutional line reader
with a CTC output, models/text.safetensors). What may be written in a box
depends on its kind, so the decoding is constrained per kind: a dynamic is
scored against the closed set of dynamic markings (words such as "cresc."
are kept when they read better than every marking), numbers (fingering,
measure, volta, multi-rest, tuplet) may only hold digits and their
punctuation, the rest (chord symbols, tempo, lyrics, words) is read freely.
Parsers give the meaning: a chord symbol's root, kind and bass (MusicXML
<harmony>), a tempo marking's words and metronome mark, a volta label's
numbers.

TextItem is what every source of text hands to the writers (textxml.py):
the network path here, or a born-digital PDF's own text later.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "models", "text.safetensors")
FORMAT = "textnet-v1"

# ----------------------------------------------------------------------------- what is read
KINDS = ("dynamic", "fingering", "chord_symbol", "lyric", "tempo_text", "text_other", "measure_number",
         "ending_number", "multirest", "tuplet")
KIND_INDEX = {k: i for i, k in enumerate(KINDS)}
# network class -> kind of text in its box
KIND_OF_CLASS = {"dynamic": "dynamic", "fingering": "fingering", "chord_symbol": "chord_symbol",
                 "lyric": "lyric", "tempo_text": "tempo_text", "text_other": "text_other",
                 "measure_number": "measure_number", "ending_number": "ending_number",
                 "rest_multi": "multirest", "tuplet_other": "tuplet"}

# note values of a metronome mark (whole .. 16th, breve) and its dot
NOTE_CHARS = {"\U0001D15C": "breve", "\U0001D15D": "whole", "\U0001D15E": "half", "\u2669": "quarter",
              "\u266A": "eighth", "\U0001D161": "16th"}
MET_DOT = "\u00B7"
SHARP, FLAT, NATURAL, DSHARP, DFLAT = "\u266F", "\u266D", "\u266E", "\U0001D12A", "\U0001D12B"


def _uniq(s):
    out = []
    for c in s:
        if c not in out:
            out.append(c)
    return "".join(out)


CHARS = _uniq("0123456789"
              "abcdefghijklmnopqrstuvwxyz"
              "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
              "àáâäãåæçèéêëìíîïñòóôöõøœùúûüýÿßÀÁÂÄÅÆÇÈÉÊËÌÍÎÏÑÒÓÔÖØŒÙÚÛÜ"
              " .,;:!?'\"-\u2013()[]/+=&*~_"
              "#" + SHARP + FLAT + NATURAL + DSHARP + DFLAT + "\u25B3\u00B0\u00F8"
              + "".join(NOTE_CHARS) + MET_DOT)
CHAR_INDEX = {c: i + 1 for i, c in enumerate(CHARS)}     # 0 = CTC blank
N_OUT = len(CHARS) + 1

_DIGITS = "0123456789"
ALLOWED = {
    "fingering": _DIGITS + "-\u2013(),. ",
    "measure_number": _DIGITS,
    "ending_number": _DIGITS + ".,-\u2013 ",
    "multirest": _DIGITS,
    "tuplet": _DIGITS + ":",
}

# MusicXML <dynamics> markings (each has its own element) and their sound
# level (percent of forte, MusicXML's <sound dynamics>)
DYNAMICS = ("pppppp", "ppppp", "pppp", "ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "ffff", "fffff",
            "ffffff", "fp", "fz", "sf", "sfp", "sfpp", "sfz", "sfzp", "sffz", "rf", "rfz", "pf", "n")
DYNAMIC_LEVEL = {"pppppp": 5, "ppppp": 8, "pppp": 12, "ppp": 23, "pp": 36, "p": 49, "mp": 62, "mf": 76, "f": 89,
                 "ff": 102, "fff": 115, "ffff": 127, "fffff": 140, "ffffff": 150}
# a line of lyrics is written only when it is one: at least this many
# syllables at one height under a staff, each read with at least LYRIC_MIN_CONF
# (a lone word boxed as a lyric is a misdetection far more often than a verse)
LYRIC_MIN_LINE = 3
LYRIC_MIN_CONF = 0.5
H_OUT = 32           # crop height fed to the network (px)
MAX_W = 640          # widest crop (px)
MIN_W = 16


# ----------------------------------------------------------------------------- the record
@dataclass
class TextItem:
    """One piece of text on the page and what it means.

    kind   one of KINDS
    text   what is written (characters of CHARS: SMuFL accidentals and
           note values as their Unicode music symbols)
    box    (x0, y0, x1, y1) in image px
    conf   how sure the reading is (0..1)
    value  its meaning (parse(kind, text)): a dynamic's marking, a chord's
           {root, kind, bass, degrees}, a tempo's {words, beat_unit, dots,
           per_minute}, a number, a volta's [numbers] ...
    staff  1-based staff it belongs to (set when it is placed)
    alts   other readings [(text, confidence)] (a dynamic's next best)
    attrs  how it is printed, when known (MusicXML font attributes:
           font-style italic, font-weight bold), kept on words

    Any source of text makes these: the image reader (read), a born-digital
    PDF's text (vectext.text_items); attach places them on a system."""
    kind: str
    text: str
    box: tuple
    conf: float = 1.0
    value: object = None
    staff: int | None = None
    alts: list = field(default_factory=list)
    attrs: dict = field(default_factory=dict)

    @property
    def content(self):
        return self.text

    @property
    def confidence(self):
        return self.conf

    @property
    def x(self):
        return self.box[0]

    @property
    def cx(self):
        return (self.box[0] + self.box[2]) / 2

    @property
    def cy(self):
        return (self.box[1] + self.box[3]) / 2


# ----------------------------------------------------------------------------- crops
def crop(gray, box, il, h_out=H_OUT, max_w=MAX_W):
    """The network's view of a text box: a strip around it, at least 2.0
    interlines tall (the box 15 % taller if bigger) and 0.25 interline wider
    on each side, scaled to h_out rows. Returns uint8 (h_out, w), 0 = ink."""
    x0, y0, x1, y1 = (float(v) for v in box)
    bh = max(1.0, y1 - y0)
    hc = max(1.15 * bh, 2.0 * il)
    cy = (y0 + y1) / 2
    top, bot = cy - hc / 2, cy + hc / 2
    left, right = x0 - 0.25 * il, x1 + 0.25 * il
    s = h_out / hc
    w_out = int(min(max_w, max(MIN_W, round((right - left) * s))))
    H, W = gray.shape[:2]
    r0, r1 = int(math.floor(top)), int(math.ceil(bot))
    c0, c1 = int(math.floor(left)), int(math.ceil(right))
    sub = gray[max(0, r0):max(0, min(H, r1)), max(0, c0):max(0, min(W, c1))]
    if sub.size == 0:
        return np.full((h_out, w_out), 255, np.uint8)
    paper = int(np.percentile(sub, 90))
    pad = cv2.copyMakeBorder(sub, max(0, -r0), max(0, r1 - H), max(0, -c0), max(0, c1 - W),
                             cv2.BORDER_CONSTANT, value=paper)
    return cv2.resize(pad, (w_out, h_out), interpolation=cv2.INTER_AREA)


def normalize(c):
    """uint8 crop (0 = ink) -> float32 ink in [0, 1] (paper 0), stretched
    between the paper level and the darkest ink."""
    g = c.astype(np.float32)
    paper = float(np.percentile(g, 85))
    ink = min(float(g.min()), paper - 60.0)
    return np.clip((paper - g) / max(1.0, paper - ink), 0.0, 1.0)


# ----------------------------------------------------------------------------- network
_torch = None


def _nn():
    global _torch
    if _torch is None:
        import torch
        _torch = torch
    return _torch


def build(config=None):
    """TextNet: 4 conv stages (32 rows -> 2, width / 4), the kind as a learned
    vector, a bidirectional GRU, a linear CTC output over CHARS + blank."""
    torch = _nn()
    nn = torch.nn
    cfg = dict(DEFAULT_CONFIG, **(config or {}))

    def cbr(i, o, stride=1):
        return [nn.Conv2d(i, o, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

    w = cfg["widths"]

    class TextNet(nn.Module):
        def __init__(self):
            super().__init__()
            # strided convolutions at full size (cheap on a CPU), then
            # rows pooled away: 32 rows -> 2, columns /4
            self.cnn = nn.Sequential(*cbr(1, w[0], 2), *cbr(w[0], w[1], 2),
                                     *cbr(w[1], w[2]), nn.MaxPool2d((2, 1)),
                                     *cbr(w[2], w[3]), *cbr(w[3], w[3]), nn.MaxPool2d((2, 1)))
            self.kind = nn.Embedding(len(KINDS), cfg["kind_dim"])
            self.rnn = nn.GRU(2 * w[3] + cfg["kind_dim"], cfg["hidden"], batch_first=True, bidirectional=True)
            self.out = nn.Linear(2 * cfg["hidden"], cfg["n_out"])

        def forward(self, x, kind):
            f = self.cnn(x)
            B, C, Hh, T = f.shape
            f = f.reshape(B, C * Hh, T).transpose(1, 2)
            k = self.kind(kind)[:, None, :].expand(B, T, -1)
            f, _ = self.rnn(torch.cat([f, k], 2))
            return self.out(f)                     # (B, T, n_out) logits

    m = TextNet()
    m.config = cfg
    return m


DEFAULT_CONFIG = {"widths": [24, 48, 64, 96], "kind_dim": 16, "hidden": 96, "n_out": N_OUT}

_model = None
_model_path = None
_lock = threading.Lock()


def model_path():
    p = os.environ.get("PRIMAVISTA_TEXT_MODEL") or DEFAULT_MODEL
    return p if os.path.isfile(p) else None


def save(model, path, extra=None, half=False):
    """The model as safetensors (half: float weights stored as float16, half
    the size; they are read back as float32)."""
    from safetensors.torch import save_file
    meta = {"format": FORMAT, "config": json.dumps(model.config), "chars": json.dumps(CHARS),
            "kinds": json.dumps(KINDS)}
    for k, v in (extra or {}).items():
        meta[k] = json.dumps(v)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if half:
        sd = {k: v.half() if v.is_floating_point() else v for k, v in sd.items()}
    save_file(sd, path, metadata=meta)


def load(path=None):
    """The text recogniser (cached), or None when no model file exists."""
    global _model, _model_path
    path = path or model_path()
    if path is None:
        return None
    with _lock:
        if _model is None or _model_path != path:
            from safetensors import safe_open
            torch = _nn()
            with safe_open(path, framework="pt") as f:
                meta = f.metadata() or {}
                sd = {k: f.get_tensor(k) for k in f.keys()}
            sd = {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}
            if meta.get("format") != FORMAT:
                raise ValueError(f"{path}: not a {FORMAT} file")
            if json.loads(meta["chars"]) != CHARS or tuple(json.loads(meta["kinds"])) != KINDS:
                raise ValueError(f"{path}: made for another character set")
            m = build(json.loads(meta["config"]))
            m.load_state_dict(sd)
            m.eval()
            _model, _model_path = m, path
    return _model


def run(model, crops, kinds):
    """Log-probabilities (list of (T_i, N_OUT) float32 arrays) of uint8
    crops (h_out rows, any width) of the given kinds, batched by width."""
    torch = _nn()
    out = [None] * len(crops)
    order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1])
    k = 0
    with torch.inference_mode():
        while k < len(order):
            idx = order[k:k + 32]
            W = max(crops[i].shape[1] for i in idx)
            W = (W + 3) // 4 * 4
            x = np.zeros((len(idx), 1, H_OUT, W), np.float32)
            for j, i in enumerate(idx):
                c = normalize(crops[i])
                x[j, 0, :, :c.shape[1]] = c
            kk = torch.tensor([KIND_INDEX[kinds[i]] for i in idx])
            lp = torch.log_softmax(model(torch.from_numpy(x), kk), -1).numpy()
            for j, i in enumerate(idx):
                T = max(1, (crops[i].shape[1] + 3) // 4)
                out[i] = lp[j, :T]
            k += 32
    return out


# ----------------------------------------------------------------------------- decoding
def greedy(lp, allowed=None):
    """Best path: (text, confidence). allowed: the characters it may hold."""
    if allowed is not None:
        keep = np.full(lp.shape[1], -1e9, np.float32)
        keep[0] = 0.0
        for c in allowed:
            keep[CHAR_INDEX[c]] = 0.0
        lp = lp + keep
    best = lp.argmax(1)
    peak = lp.max(1)
    chars, prev = [], 0
    for t, b in enumerate(best):
        if b != prev and b != 0:
            chars.append(CHARS[b - 1])
        prev = b
    conf = float(np.exp(peak.mean())) if len(peak) else 0.0
    return "".join(chars), conf


def nll(lp, texts):
    """CTC negative log-likelihood of each text under one crop's lp."""
    torch = _nn()
    T = lp.shape[0]
    ok = [t for t in texts if t and len(t) <= T]
    if not ok:
        return {t: math.inf for t in texts}
    x = torch.from_numpy(lp)[:, None, :].expand(T, len(ok), lp.shape[1])
    tg = torch.tensor([CHAR_INDEX[c] for t in ok for c in t])
    L = torch.nn.functional.ctc_loss(x, tg, torch.full((len(ok),), T, dtype=torch.long),
                                     torch.tensor([len(t) for t in ok]), reduction="none", zero_infinity=True)
    got = dict(zip(ok, L.tolist()))
    return {t: (got.get(t, math.inf) or math.inf) for t in texts}


def decode(kind, lp):
    """(text, confidence, alternatives) of one crop of a kind."""
    if kind in ALLOWED:
        t, c = greedy(lp, ALLOWED[kind])
        return t.strip(), c, []
    t, c = greedy(lp)
    t = re.sub(r"\s+", " ", t).strip()
    if kind == "dynamic":
        scores = nll(lp, list(DYNAMICS) + ([t] if t and t not in DYNAMICS else []))
        best = min(DYNAMICS, key=lambda d: scores[d])
        alts = sorted(DYNAMICS, key=lambda d: scores[d])[1:3]
        alts = [(d, float(math.exp(-scores[d]))) for d in alts]
        if t in DYNAMICS:
            return t, c, alts
        # a word (cresc., dim., sempre ...): kept when it reads clearly better
        # than every marking
        if t and scores[t] + 2.0 < scores[best]:
            w = lexical(lp, t)
            # a term of music read clearly (m.d., L.H., dim) is kept however short
            if re.search(r"[a-z]{3}", t) or w in _TERM_FORMS:
                return w, c, [(best, float(math.exp(-scores[best])))]
        return best, float(math.exp(-scores[best])), alts
    if kind in ("tempo_text", "text_other") and t:
        t = lexical(lp, t)
    return t, c, []


# words of music (tempo, character, playing, jumps): a reading close to one
# of them that the network finds about as likely is taken as that word
BASE_TERMS = """a tempo|accel.|accelerando|ad lib.|adagio|affettuoso|agitato|al fine|alla marcia|allargando|allegretto|
allegro|amabile|andante|andantino|animato|appassionato|assai|attacca|ben marcato|brillante|calando|cantabile|
con anima|con brio|con fuoco|con moto|con pedale|con sord.|D.C. al Fine|D.C. al Coda|D.S. al Fine|D.S. al Coda|
D.C.|D.S.|dolce|dolcissimo|dolente|energico|espress.|espressivo|Fine|giocoso|grave|grazioso|largo|larghetto|
legato|leggiero|lento|loco|lusingando|maestoso|marcato|meno mosso|mesto|mezza voce|misterioso|moderato|molto|
morendo|mosso|non legato|non troppo|parlando|pesante|più mosso|pizz.|arco|poco|poco a poco|poco rit.|
portato|presto|prestissimo|quasi|rall.|rallentando|rinf.|risoluto|rit.|ritard.|ritardando|riten.|rubato|
scherzando|semplice|sempre|senza pedale|sforzando|simile|smorz.|sostenuto|sotto voce|spiritoso|staccato|
stringendo|subito|tenuto|tranquillo|tre corde|una corda|tutti|vivace|vivo|Tempo I|Tempo primo|a piacere|
cantando|Coda|To Coda|Trio|Swing|Slowly|Moderately|Moderately slow|Freely|Brightly|Gently|With feeling|
Ballad|Medium swing|Rock|Waltz|Bossa nova|Latin|Fast|Slow|Lively|With motion|Lebhaft|Langsam|Mässig|Ruhig|
Bewegt|Sehr langsam|Etwas bewegt|ausdrucksvoll|Lent|Vif|Modéré|Très lent|Animé|Cédez|Retenu|cresc.|dim.|
decresc.|crescendo|diminuendo|sempre legato|più lento|meno f|sempre p|sempre f|l'istesso tempo|
Allegro moderato|Allegro vivace|Allegro con brio|Allegro ma non troppo|Andante con moto|Andante cantabile|
Adagio cantabile|Andante sostenuto|Lento assai|Moderato assai|Tempo di Valse|Tempo di Minuetto"""
BASE_TERMS = sorted({t.strip() for t in BASE_TERMS.replace("\n", "").split("|") if t.strip()})
# ... and the words of directions printed in at least 10 of 49,683 PDMX
# scores checked against every benchmark (train/text_glossary.py)
MINED_TERMS = """cresc.|dim.|rit.|Fine|Andante|Allegro|a tempo|Moderato|Adagio|Allegretto|D.C. al Fine|Swing|To Coda|dolce|
rall.|Chorus|D.S. al Coda|Presto|poco rit.|Lento|Slow|Vivace|Largo|pizz.|accel.|D.S. al Fine|arco|Refrain|
Andantino|Tempo I|Intro|Maestoso|simile|Verse|Rit.|marcato|legato|ten.|D.C. al Coda|Solo|poco cresc.|
Allegro moderato|poco|rit|Grave|ritard.|Segno|sempre|Trio|molto rit.|Fuga|leggiero|Prestissimo|ritardando|
molto|espress.|Larghetto|sic|Gigue|Coda|shake|Sarabande|dolcissimo|Fine.|poco rall.|a Tempo|A tempo|
Praeludium|espressivo|Courante|Allemande|cres.|una corda|subito|dimin.|riten.|Slowly|Più mosso|morendo|Bridge|
rubato|Lent|Quick|espr.|sim.|ritard|accelerando|Tutti|cresc. molto|Moderate|Lively|molto cresc.|cantabile|
crescendo|Andante.|Moderate.|Allegretto.|pizz|pesante|Tempo I.|A Tempo|CHORUS|Rubato|Slower|moderato|
poco a poco cresc.|stringendo|Bass|slow|rallentando|loco|tranquillo|ritenuto|Strathspey.|Meno mosso|ad lib.|
Tempo|decresc.|Instrument change|andante|poco a poco|allargando|Brisk|Dolce|lento|Allegro vivace|TRIO|Rall.|
smorz.|poco accel.|cresc|Slow.|Cantabile|smorzando|Tenor|Moderato.|dolciss.|stacc.|let ring|Alto|
Andante con moto|Reel.|Andante sostenuto|tre corde|appassionato|sub.|Piano|and|marc.|poco rit|Allegro.|Outro|
Tranquillo|variations|CODA|sempre cresc.|meno mosso|sempre legato|cresc. poco a poco|Ritardando|adagio|
Allegro Moderato|molto rall.|rallent.|rest added|Prelude|Cédez|chorus|glissando|staccato|Menuet|solo|in tempo|
Animato|Vivo|a tempo.|tempo|Straight|rit...|calando|Editorial suggestion|Ped.|expressif|dol.|lunga|più cresc.|
Adagio.|cres|Fast|Cadence|più|Cadenza|colla voce|sostenuto|bar line added|rit. molto|Break|scherzando|rall|
Interlude|Con moto|SEGUE|molto dim.|Grandioso|qu's|Sym|risoluto|Introduction|con fuoco|Freely|marcatissimo|
un peu en dehors|energico|Langsam|Theme|segno|Ballad|Pizz.|Tempo primo|meno|sotto voce|Cantus|Medius|
Allegro molto|All|Poco meno mosso|Strophe|grazioso|ad libitum|FIN|sempre staccato|più mosso|dim. e rall.|
non legato|div.|poco rallent.|piano|Mouv|Un peu retenu|segue|allarg.|Coro|Intro.|L'istesso tempo|agitato|
Accel.|Sostenuto|Allegro assai|très doux|etc.|Retenu"""
# ... the hands (m.d. / m.g. / m.s., L.H. / R.H., as printed) and the words of
# directions printed in at least 2 of the 542 OpenScore Lieder scores outside
# the evaluation pool and the benchmarks' works (editorial notes left out)
LIEDER_TERMS = """m.d.|m.g.|m.s.|M.D.|M.G.|M.S.|m. d.|m. g.|m. s.|M. D.|M. G.|L.H.|R.H.|l.H.|r.H.|l. H.|r. H.|
L. H.|R. H.|Ziemlich langsam|Sans lenteur|Nicht zu langsam|poco string.|Plus lent|sans presser|
etwas zurückhaltend|zart|col Ped.|poco riten.|Munter|Etwas geschwind|Im Tempo|Innig|trem.|molto riten.|
Gemächlich|etwas bewegter|un peu plus lent|Leidenschaftlich|Allegretto con grazia|accel. e cresc.|à volonté|
à l'aise|zurückhaltend|leise|rit. dim.|Nicht schnell|Mässig geschwind|Geschwind|stark|Ziemlich rasch|vibrato|
legatissimo|string.|Etwas lebhafter|Lieblich|Nicht zu geschwind|Etwas langsamer|sehr breit|Schnell|sehr zart|
veloce|Sehr schnell|Langsamer|sehr zurückhaltend|kräftig|getragen|animez un peu|Un poco più mosso|en retenant|
Pas vite|Très dim.|Assez lent|Sehr langsam und ausdrucksvoll|Ziemlich schnell|dolce espress.|sans rigueur|
Vite|Plus vite|Un peu plus animé|animando|sans hâte|avec tendresse|suivez|Assez lentement|Très vite"""
TERMS = sorted(set(BASE_TERMS) | {t.strip() for src in (MINED_TERMS, LIEDER_TERMS)
                                  for t in src.replace("\n", "").split("|") if t.strip()})
_TERM_FORMS = sorted({f for t in TERMS for f in (t, t[:1].upper() + t[1:], t.lower())
                      if all(c in CHAR_INDEX for c in f)})
LEXICON_MARGIN = 4.0      # nats a word of music may be less likely than the reading
# the single words of those terms, for a reading that mixes them ("Sehr
# lebhaft", "poco a poco cresc.") or adds words around them
_WORD_FORMS = sorted({w for f in _TERM_FORMS for w in f.split(" ") if len(w) >= 3})
_WORD_SET = set(_WORD_FORMS)


def _edits(a, b):
    """Levenshtein distance."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


_NEAR = {}


_LOWERED = {}


def _lowered(forms):
    """{lower-case form: (its letters, the forms)} of a list of forms."""
    key = (id(forms), len(forms))
    got = _LOWERED.get(key)
    if got is None:
        got = {}
        for f in forms:
            low = f.lower()
            if low not in got:
                got[low] = (Counter(low), [])
            got[low][1].append(f)
        _LOWERED[key] = got
    return got


def _near(word, forms):
    """The forms within a third of `word`'s length in edits (at least one)."""
    key = (word, len(forms), forms[0] if forms else "")
    got = _NEAR.get(key)
    if got is None:
        n, lw = len(word), word.lower()
        k = max(1, int(0.34 * n))
        bag = Counter(lw)
        got = []
        for low, (cnt, fs) in _lowered(forms).items():
            if abs(len(low) - n) > 0.34 * n + 1:
                continue
            # letters one has and the other lacks: a bound below the edits
            if max(sum((cnt - bag).values()), sum((bag - cnt).values())) > k:
                continue
            if _edits(low, lw) <= k:
                got.extend(fs)
        if len(_NEAR) < 20000:
            _NEAR[key] = got
    return got


def lexical(lp, t, margin=LEXICON_MARGIN, by_word=True):
    """A reading of words (and a metronome mark after them) whose words are
    close to a term of music (TERMS) that the network finds nearly as likely
    (CTC, at most `margin` nats less): that term, spelled right. Else, word
    by word, each word close to a word of those terms, on the same test.
    Otherwise the reading as it is."""
    m = _MET.search(t)
    words, tail = (t[:m.start()].strip(), " " + t[m.start():].strip()) if m else (t.strip(), "")
    if len(words) < 3 or words in _TERM_FORMS:
        return t
    near = _near(words, _TERM_FORMS)
    if near:
        cands = [(w + tail).strip() for w in near]
        sc = nll(lp, [t] + cands)
        best = min(cands, key=lambda c: sc[c])
        if sc[best] <= sc[t] + margin:
            return best
    toks = words.split(" ")
    if not by_word or len(toks) < 2:
        return t
    cur = t
    for i, w in enumerate(toks):
        if len(w) < 3 or w in _WORD_SET:
            continue
        near = _near(w, _WORD_FORMS)
        if not near:
            continue
        cands = {" ".join(toks[:i] + [v] + toks[i + 1:]) + tail: v for v in near}
        sc = nll(lp, [cur] + list(cands))
        best = min(cands, key=lambda c: sc[c])
        if sc[best] <= sc[cur] + margin:
            toks[i], cur = cands[best], best
    return cur


# ----------------------------------------------------------------------------- meaning
_ROOT = re.compile(r"^([A-G])(bb|" + DFLAT + "|##|x|" + DSHARP + "|#|" + SHARP + "|b|" + FLAT + "|"
                   + NATURAL + ")?")
_ALTER = {"": 0, "b": -1, FLAT: -1, "bb": -2, DFLAT: -2, "#": 1, SHARP: 1, "##": 2, "x": 2, DSHARP: 2, NATURAL: 0}

# chord kind text (after normalisation: flats "b", sharps "#", triangle
# "maj", minus "m", circle "dim", slashed circle "m7b5") -> MusicXML kind
_KINDS = [
    ("", "major"), ("maj", "major"), ("M", "major"), ("ma", "major"),
    ("m", "minor"), ("mi", "minor"), ("min", "minor"),
    ("dim", "diminished"), ("aug", "augmented"), ("+", "augmented"), ("+5", "augmented"), ("#5", "augmented"),
    ("7", "dominant"), ("dom7", "dominant"),
    ("maj7", "major-seventh"), ("M7", "major-seventh"), ("ma7", "major-seventh"), ("j7", "major-seventh"),
    ("m7", "minor-seventh"), ("mi7", "minor-seventh"), ("min7", "minor-seventh"),
    ("dim7", "diminished-seventh"), ("m7b5", "half-diminished"), ("mi7b5", "half-diminished"),
    ("min7b5", "half-diminished"), ("7b5m", "half-diminished"),
    ("aug7", "augmented-seventh"), ("+7", "augmented-seventh"), ("7+", "augmented-seventh"),
    ("7#5", "augmented-seventh"), ("7+5", "augmented-seventh"),
    ("mmaj7", "major-minor"), ("mM7", "major-minor"), ("m(maj7)", "major-minor"), ("mi(maj7)", "major-minor"),
    ("6", "major-sixth"), ("maj6", "major-sixth"), ("M6", "major-sixth"), ("m6", "minor-sixth"),
    ("mi6", "minor-sixth"), ("min6", "minor-sixth"),
    ("9", "dominant-ninth"), ("maj9", "major-ninth"), ("M9", "major-ninth"), ("m9", "minor-ninth"),
    ("mi9", "minor-ninth"), ("min9", "minor-ninth"),
    ("11", "dominant-11th"), ("maj11", "major-11th"), ("m11", "minor-11th"), ("mi11", "minor-11th"),
    ("13", "dominant-13th"), ("maj13", "major-13th"), ("m13", "minor-13th"), ("mi13", "minor-13th"),
    ("sus2", "suspended-second"), ("sus4", "suspended-fourth"), ("sus", "suspended-fourth"),
    ("5", "power"), ("6/9", "major-sixth"), ("69", "major-sixth"), ("m6/9", "minor-sixth"),
    ("7alt", "dominant"), ("alt", "dominant"),
    ("add9", "major"), ("add2", "major"), ("madd9", "minor"), ("7sus4", "suspended-fourth"),
    ("7sus", "suspended-fourth"), ("9sus4", "suspended-fourth"), ("dim7", "diminished-seventh"),
]
_KIND_OF = dict(_KINDS)
# degrees a kind implies beyond its name (MusicXML puts the rest in <degree>)
_ADDS = {"6/9": [(9, 0, "add")], "69": [(9, 0, "add")], "m6/9": [(9, 0, "add")], "add9": [(9, 0, "add")],
         "add2": [(2, 0, "add")], "madd9": [(9, 0, "add")], "7sus4": [(7, -1, "add")], "7sus": [(7, -1, "add")],
         "9sus4": [(7, -1, "add"), (9, 0, "add")]}
_ALT = re.compile(r"\(?(add|no|omit)?\s*([#b]|)(2|4|5|6|9|11|13)\)?")


def _norm_chord(s):
    s = s.replace(SHARP, "#").replace(FLAT, "b").replace(DSHARP, "x").replace(DFLAT, "bb").replace(NATURAL, "")
    s = s.replace("\u25B3", "maj").replace("\u00F8", "m7b5").replace("\u00B0", "dim").replace("\u2013", "-")
    s = s.replace("m7b57", "m7b5").replace("dim77", "dim7")
    s = re.sub(r"Maj|MAJ", "maj", s)
    return s.replace(" ", "")


def parse_chord(text):
    """A chord symbol -> {"root": (step, alter), "kind": MusicXML kind,
    "text": the printed kind, "bass": (step, alter) or None, "degrees":
    [(value, alter, add|alter|subtract)]}, or None if it is not one.
    "N.C." -> {"kind": "none"}."""
    t = (text or "").strip()
    if len(t) > 2 and t[0] == "(" and t[-1] == ")":       # an optional chord, in brackets
        t = t[1:-1].strip()
    if re.fullmatch(r"N\.?\s*C\.?", t):
        return {"root": None, "kind": "none", "text": "N.C.", "bass": None, "degrees": []}
    m = _ROOT.match(t)
    if not m:
        return None
    root = (m.group(1), _ALTER.get(m.group(2) or "", 0))
    rest = t[m.end():]
    bass = None
    bm = re.search(r"/([A-G])(bb|" + DFLAT + "|##|x|" + DSHARP + "|#|" + SHARP + "|b|" + FLAT + ")?$", rest)
    if bm:
        bass = (bm.group(1), _ALTER.get(bm.group(2) or "", 0))
        rest = rest[:bm.start()]
    raw = rest
    q = _norm_chord(rest)
    if q.startswith("-"):
        q = "m" + q[1:]
    degrees = []
    # longest known kind at the front, the rest as alterations / additions
    best = ""
    for k in sorted(_KIND_OF, key=len, reverse=True):
        if q.startswith(k):
            best = k
            break
    kind = _KIND_OF.get(best, "major")
    degrees += _ADDS.get(best, [])
    tail = q[len(best):]
    while tail:
        am = _ALT.match(tail)
        if not am or not am.group(0):
            return {"root": root, "kind": "other" if not best else kind, "text": raw, "bass": bass,
                    "degrees": degrees, "unparsed": tail}
        typ = {"add": "add", "no": "subtract", "omit": "subtract"}.get(am.group(1) or "", None)
        alter = {"#": 1, "b": -1}.get(am.group(2), 0)
        val = int(am.group(3))
        if typ is None:
            typ = "alter" if val in (5, 9, 11, 13) and alter and kind not in ("major", "minor") else "add"
            if val == 5 and alter:
                typ = "alter"
        degrees.append((val, alter, typ))
        tail = tail[am.end():]
    return {"root": root, "kind": kind, "text": raw, "bass": bass, "degrees": degrees}


_MET = re.compile(r"\(?\s*([" + "".join(NOTE_CHARS) + r"])\s*(" + MET_DOT + r"|\.)?(" + MET_DOT + r"|\.)?\s*="
                  r"\s*(?:c\.|ca\.|circa)?\s*(\d{2,3})(?:\s*[-\u2013]\s*(\d{2,3}))?\s*\)?")


def parse_tempo(text):
    """'Allegro ♩ = 120' -> {"words": "Allegro", "beat_unit": "quarter",
    "dots": 0, "per_minute": 120}; words or metronome may be missing."""
    t = (text or "").strip()
    out = {"words": None, "beat_unit": None, "dots": 0, "per_minute": None}
    m = _MET.search(t)
    if m:
        out["beat_unit"] = NOTE_CHARS[m.group(1)]
        out["dots"] = int(bool(m.group(2))) + int(bool(m.group(3)))
        out["per_minute"] = int(m.group(4))
        t = (t[:m.start()] + " " + t[m.end():]).strip()
    t = re.sub(r"\s+", " ", t).strip(" ,;:-")
    out["words"] = t or None
    return out


def parse_numbers(text):
    """'1.' -> [1]; '1, 2.' -> [1, 2]; '1.-3.' -> [1, 2, 3]."""
    t = (text or "")
    m = re.fullmatch(r"\s*(\d+)\.?\s*[-\u2013]\s*(\d+)\.?\s*", t)
    if m and int(m.group(1)) < int(m.group(2)) <= int(m.group(1)) + 8:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    return [int(d) for d in re.findall(r"\d+", t) if 0 < int(d) < 100]


# words that say where the music goes next -> MusicXML <sound> attributes
# (the segno and coda signs they lead to are named "segno" and "coda")
_JUMPS = [
    (re.compile(r"^(D\.\s*C\.?|Da\s+Capo)\b", re.I), {"dacapo": "yes"}),
    (re.compile(r"^(D\.\s*S\.?|Dal\s+Segno)\b", re.I), {"dalsegno": "segno"}),
    (re.compile(r"^(To|al)\s+Coda\b", re.I), {"tocoda": "coda"}),
    (re.compile(r"^Fine\b\.?$", re.I), {"fine": "yes"}),
]


def jump_sound(words):
    """The <sound> attributes of words that say where to go: "D.C. al
    Fine" -> {dacapo: yes}, "D.S. al Coda" -> {dalsegno: segno}, "To Coda"
    -> {tocoda: coda}, "Fine" -> {fine: yes}; None for other words."""
    t = re.sub(r"\s+", " ", (words or "").strip())
    for rx, snd in _JUMPS:
        if rx.search(t):
            return dict(snd)
    return None


_PEDAL_SIGN = re.compile(r"[(\[]?\s*(ped|p[ce]d|pd|l[ce]d)\s*\.?\s*[)\]]?|[*\u2731\u273d]", re.I)


# page furniture: a title, composer, opus, page number, running header, plate
# number or imprint falls into a system's crop margins, above its first staff
# or under its last. Printed music text stands close to the music: on
# generated lines 90% of words over the first staff stand within 2.8 spaces
# of the ink under them (99%: 5.9), under the last staff within 2.5 (3.6).
# Farther out only a word of music (TERMS), a dynamic or a metronome mark is
# taken as the score's
FAR_GAP = 2.5
# two readings of one printed text (boxes overlapping this much): the surer
DUP_OVERLAP = 0.5


def music_word(text):
    """Is the reading a word of music: a dynamic, a metronome mark, a jump, a
    pedal sign, a term of TERMS, or words that are all words of those terms?"""
    t = (text or "").strip()
    if not t:
        return False
    if t in DYNAMICS or t in _TERM_FORMS or jump_sound(t) or pedal_sign(t):
        return True
    v = parse_tempo(t)
    if v and v.get("per_minute"):
        return True
    ws = [w.strip(".,;:()") for w in t.split()]
    ws = [w for w in ws if w]
    return bool(ws) and all(w in _WORD_SET or w.lower() in _WORD_SET or (len(w) < 3 and w.islower())
                            for w in ws) and any(len(w) >= 3 for w in ws)


def _overlap(a, b):
    """Intersection of two boxes over the smaller one's area."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / max(1e-6, small)


def dedup(items, kinds=("dynamic", "text_other", "tempo_text")):
    """The items without second readings of one printed text: of boxes of
    these kinds overlapping by DUP_OVERLAP or more, the surest stays."""
    keep, drop = [], set()
    cand = sorted((it for it in items if it.kind in kinds), key=lambda it: -it.conf)
    for i, it in enumerate(cand):
        if id(it) in drop:
            continue
        for o in cand[i + 1:]:
            if id(o) not in drop and _overlap(it.box, o.box) >= DUP_OVERLAP:
                drop.add(id(o))
    for it in items:
        if id(it) not in drop:
            keep.append(it)
    return keep


def pedal_sign(words):
    """Words that are a piano pedal's sign ("Ped.", its star): the pedal
    belongs to the marks (marks.py), not to the words."""
    return bool(_PEDAL_SIGN.fullmatch((words or "").strip()))


def parse(kind, text):
    """The meaning of a reading (see TextItem.value)."""
    if kind == "dynamic":
        return text if text in DYNAMICS else None
    if kind == "chord_symbol":
        return parse_chord(text)
    if kind == "tempo_text":
        return parse_tempo(text)
    if kind in ("measure_number", "multirest", "tuplet"):
        d = re.findall(r"\d+", text or "")
        return int(d[0]) if d else None
    if kind == "ending_number":
        return parse_numbers(text) or None
    if kind == "fingering":
        return text if re.fullmatch(r"[0-5]([-\u2013 ,]*[0-5])*", text or "") else None
    return text or None


# ----------------------------------------------------------------------------- reading
def text_glyphs(glyphs, min_score=0.3):
    """The detections whose content is read, with their kind."""
    out = []
    for g in glyphs:
        k = KIND_OF_CLASS.get(g.cls)
        if k is not None and g.score >= min_score:
            out.append((k, g))
    return out


# a digit read this surely is taken as what it says before the rhythm is
# solved (a tuplet's number); no finger is numbered 6 or more
NUMBER_CONF = 0.8
FINGER_NUMBERS = range(1, 6)


def read_numbers(gray, glyphs, il, model=None, min_score=0.3, extra=()):
    """The printed number of every tuplet-number box and every fingering box,
    read before the rhythm is solved: {id(glyph): (number, confidence)}, for
    readings that are one whole number (a "3:2" counts as its 3). A tuplet
    number confirmed by its reading is strong evidence for its group's
    ratio; a box the network could only call "some tuplet number" gets its
    number; a "fingering" reading 6 or more is a tuplet number. extra:
    more boxes to read whatever their score (numbers the network was
    unsure of)."""
    model = model if model is not None else load()
    if model is None or gray is None:
        return {}
    sel = [g for g in glyphs if g.score >= min_score and (g.cls == "fingering" or
                                                          (g.cls.startswith("tuplet_") and g.cls != "tuplet_bracket"))]
    sel += list(extra)
    if not sel:
        return {}
    lps = run(model, [crop(gray, (g.x0, g.y0, g.x1, g.y1), il) for g in sel], ["tuplet"] * len(sel))
    out = {}
    for g, lp in zip(sel, lps):
        t, c, _ = decode("tuplet", lp)
        if t and re.fullmatch(r"\d{1,2}(:\d{1,2})?", t):
            out[id(g)] = (int(t.split(":")[0]), float(c))
    return out


def multirest_box(g, il):
    """The number above a multi-bar rest: the top of its box (the network's
    box covers the bar and its number)."""
    top = g.y0
    return (g.x0, top - 0.2 * il, g.x1, min(g.y1, top + 2.6 * il))


def read(gray, glyphs, il, model=None, min_score=0.3, oracle=False, truth_bars=None):
    """TextItems of every text box among `glyphs` (detections.Glyph) in the
    uint8 gray image. oracle: use the text the glyphs carry (perfect
    detections from a truth json; truth_bars: {rest id: bars} of its
    multi-bar rests) instead of reading it."""
    pairs = text_glyphs(glyphs, min_score)
    items = []
    if oracle:
        for k, g in pairs:
            fl = g.flags or {}
            if k == "multirest":
                t = str(truth_bars.get(g.gid) or "") if truth_bars else ""
            elif k == "tuplet":
                t = str(fl.get("num") or "")
            else:
                t = truth_text(fl.get("text"))
            if not t:
                continue
            box = (g.x0, g.y0, g.x1, g.y1)
            items.append(TextItem(k, t, box, 1.0, parse(k, t)))
        lyric_hyphens(gray, items, il)
        return items
    model = model if model is not None else load()
    if model is None or not pairs:
        return items
    crops, kinds, boxes = [], [], []
    for k, g in pairs:
        box = multirest_box(g, il) if k == "multirest" else (g.x0, g.y0, g.x1, g.y1)
        crops.append(crop(gray, box, il))
        kinds.append(k)
        boxes.append((g, box))
    lps = run(model, crops, kinds)
    for (g, box), k, lp in zip(boxes, kinds, lps):
        t, c, alts = decode(k, lp)
        if not t:
            continue
        items.append(TextItem(k, t, (g.x0, g.y0, g.x1, g.y1), float(c) * min(1.0, g.score / 0.5),
                              parse(k, t), alts=alts))
    lyric_hyphens(gray, items, il)
    return items


def lyric_hyphens(gray, items, il):
    """A hyphen drawn apart from its syllable (between it and the next one
    on the same line of lyrics, or after the last one of a line): the
    syllable's text gains the trailing "-" that says the word goes on. A
    hyphen is a short thin dash, at most about an interline long, standing
    above the baseline; an extender line (a held syllable) is long and on
    the baseline. Changes the items in place."""
    lyr = [it for it in items if it.kind == "lyric"]
    if not lyr or gray is None:
        return
    H, W = gray.shape[:2]
    for a in lyr:
        if a.text.endswith("-"):
            continue
        ax0, ay0, ax1, ay1 = a.box
        h = ay1 - ay0
        same = [b for b in lyr if b is not a and b.box[0] > ax1 - 0.2 * il
                and min(ay1, b.box[3]) - max(ay0, b.box[1]) > 0.5 * min(h, b.box[3] - b.box[1])]
        b = min(same, key=lambda o: o.box[0]) if same else None
        x0 = int(math.ceil(ax1 + 1))
        x1 = int(min(W, b.box[0] - 1 if b is not None else ax1 + 3.0 * il))
        if x1 - x0 < 0.4 * il:
            continue
        top = max(ay0, b.box[1]) if b is not None else ay0
        base = min(ay1, b.box[3]) if b is not None else ay1
        y0, y1 = int(max(0, top + 0.2 * h)), int(min(H, math.ceil(base - 0.1 * il)))
        if y1 - y0 < 2:
            continue
        strip = gray[int(max(0, ay0)):int(min(H, ay1)) + 1, int(max(0, ax0)):x1]
        if strip.size == 0:
            continue
        paper, ink = float(np.percentile(strip, 90)), float(np.percentile(strip, 3))
        if paper - ink < 40:
            continue
        sub = (gray[y0:y1, x0:x1] < (paper + ink) / 2).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        # hyphens stand alone in their gap (several are at least ~2
        # interlines apart); a gap full of ink is other text
        if sum(stats[k][4] >= 0.03 * il * il for k in range(1, n)) > 1 + (x1 - x0) / (2.0 * il):
            continue
        for k in range(1, n):
            cx, cy, w, hh, area = stats[k]
            if not (0.25 * il <= w <= 1.2 * il and hh <= max(2.0, 0.35 * il) and w >= 2.5 * hh):
                continue
            if cy == 0 or cy + hh >= y1 - y0:          # cut by the band: part of something taller
                continue
            if area < 0.6 * w * hh:                    # a dash is solid
                continue
            mid = x0 + cx + w / 2
            if b is not None and abs(mid - (x0 + x1) / 2) > 0.3 * (x1 - x0) + 0.3 * il:
                continue                               # a hyphen stands mid-way
            if b is None and cx > 1.5 * il:
                continue
            a.text += "-"
            break


# SMuFL code points in engraved text (Verovio's truth) -> the characters read
_PUA = {0xEA63: "𝄫", 0xEA64: "♭", 0xEA65: "♮", 0xEA66: "♯", 0xEA67: "𝄪",
        0xE260: "♭", 0xE261: "♮", 0xE262: "♯", 0xE263: "𝄪", 0xE264: "𝄫",
        0xECA0: "𝅜", 0xECA2: "𝅝", 0xECA3: "𝅗𝅥", 0xECA4: "𝅗𝅥", 0xECA5: "♩", 0xECA6: "♩", 0xECA7: "♪",
        0xECA8: "♪", 0xECA9: "𝅘𝅥𝅯", 0xECAA: "𝅘𝅥𝅯", 0xECB7: "·",
        0xE1D0: "𝅜", 0xE1D2: "𝅝", 0xE1D3: "𝅗𝅥", 0xE1D4: "𝅗𝅥", 0xE1D5: "♩", 0xE1D6: "♩", 0xE1D7: "♪",
        0xE1D8: "♪", 0xE1D9: "𝅘𝅥𝅯", 0xE1DA: "𝅘𝅥𝅯", 0xE1E7: "·"}


def truth_text(text):
    """Engraved text as the reader writes it (tspans joined with their
    indentation, SMuFL code points, no-break spaces, a dynamic's extender
    line removed), or None if it holds a character the reader does not know."""
    t = re.sub(r"[ \t]*\n[ \t\n]*", "", text or "")
    t = t.replace("\xa0", " ")
    t = "".join(_PUA.get(ord(c), c) for c in t)
    t = re.sub(r"(\s*_)+\s*$", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if not t or any(c not in CHAR_INDEX for c in t):
        return None
    return t


# ----------------------------------------------------------------------------- placing
def attach(a, res, items=None, model=None):
    """Read the text boxes of assembler `a`'s detections (or take `items`)
    and put them on its solved system `res`: dynamics, words and tempo as
    directions, chord symbols as harmonies, lyrics and fingerings on the
    notes they belong to, volta numbers on the endings, multi-bar rest
    counts on their bars; measure numbers are checked against the count.
    Returns the TextItems (res.texts keeps them too)."""
    if not res.measures or not a.sys.staves:
        return []
    if items is None:
        oracle = getattr(a.d, "source", "") == "truth" and not (a.opts or {}).get("text_ocr")
        bars = None
        if oracle:
            js = getattr(a.d, "truth", None) or {}
            bars = {r["id"]: r.get("bars") for r in js.get("rests", []) if r.get("bars")}
        taken = getattr(a, "tuplet_digit_ids", None) or ()    # "fingerings" that are tuplet numbers
        glyphs = [g for g in a.d.glyphs if id(g) not in taken]
        items = read(a.img, glyphs, a.il, model, oracle=oracle, truth_bars=bars)
    _Place(a, res).run(items)
    res.texts = items
    return items


class _Box:
    """A TextItem as the glyph-like object marks._Marks' geometry expects."""

    def __init__(self, it):
        self.x0, self.y0, self.x1, self.y1 = it.box
        self.cx, self.cy = it.cx, it.cy
        self.w, self.h = self.x1 - self.x0, self.y1 - self.y0


def _place_cls():
    from .marks import _Marks
    from .model import Direction, Mark

    class Place(_Marks):
        _ink = None             # the music's ink boxes (for _gap), made once

        def run(self, items):
            by = {}
            for it in dedup(items):
                by.setdefault(it.kind, []).append(it)
            for it in by.get("dynamic", []):
                self._dynamic(it, Direction)
            for it in by.get("text_other", []):
                self._words(it, Direction)
            for it in by.get("tempo_text", []):        # a jump boxed as tempo is still a jump
                (self._words if jump_sound(it.text) else self._tempo)(it, Direction)
            for it in by.get("chord_symbol", []):
                self._harmony(it, Direction)
            self._lyrics(by.get("lyric", []))
            self._fingerings(by.get("fingering", []), Mark)
            self._endings(by.get("ending_number", []))
            self._multirests(by.get("multirest", []))
            self._measure_numbers(by.get("measure_number", []))
            return self.n_placed

        # -------------------------------------------------------------- where
        def _side(self, it):
            """(staff, placement) of a text: above the first staff belongs
            to it; anything lower to the staff above it."""
            s0 = self.staves[0]
            if it.cy < s0.top_at(it.cx):
                return 1, "above"
            return self._staff_index_above(it.cy, it.cx), "below"

        def _gap(self, it):
            """How far (staff spaces) the text stands out from the music:
            above the first staff, from the highest ink under it (the staff's
            top line, a symbol, a stem's end) within a space of its sides;
            under the last staff likewise; 0 between the staves."""
            il = self.il
            x0, y0, x1, y1 = it.box
            s0, s1 = self.staves[0], self.staves[-1]
            above = y1 <= s0.top_at(it.cx)
            below = y0 >= s1.bottom_at(it.cx)
            if not (above or below):
                return 0.0
            if self._ink is None:
                ink = [(g.x0, g.y0, g.x1, g.y1) for g in self.a.d.glyphs
                       if g.score >= 0.3 and g.cls not in KIND_OF_CLASS and not g.cls.startswith("tuplet")
                       and g.cls not in ("pedal_mark", "brace", "bracket")]
                for e in self.events:
                    if e.kind == "chord" and e.stem_y:
                        ink.append((e.x - 0.5 * il, e.stem_y[0], e.x + 0.5 * il, e.stem_y[1]))
                self._ink = ink
            near = [b for b in self._ink if b[2] >= x0 - il and b[0] <= x1 + il]
            if above:
                env = min([s0.top_at(x) for x in (x0, it.cx, x1)] +
                          [b[1] for b in near if y1 - 0.5 * il < b[1]])
                return max(0.0, (env - y1) / il)
            env = max([s1.bottom_at(x) for x in (x0, it.cx, x1)] +
                      [b[3] for b in near if b[3] < y0 + 0.5 * il])
            return max(0.0, (y0 - env) / il)

        def _furniture(self, it):
            """A text far out from the music that is no word of music."""
            return not music_word(it.text) and self._gap(it) > FAR_GAP

        def _on_staff(self, staff):
            return [e for e in self.events if e.staff == staff
                    or (e.kind == "chord" and any(n.staff == staff for n in e.notes))]

        def _nearest_x(self, x, events, max_d, key=lambda e: e.x):
            best = min(events, key=lambda e: abs(key(e) - x), default=None)
            if best is None or abs(key(best) - x) > max_d * self.il:
                return None
            return best

        # -------------------------------------------------------------- directions
        def _dynamic(self, it, Direction):
            if it.value is None and self._furniture(it):
                return
            staff, place = self._side(it)
            evs = self._on_staff(staff) or self.events
            A = self._nearest_x(it.cx, evs, 3.0) or self._first_after(it.box[0])
            it.staff = staff
            if it.value is not None:
                d = Direction("dynamics", {"value": it.value}, staff, A, "before", place, text=it.text, x=it.cx)
            else:
                d = Direction("words", {}, staff, A, "before", place, text=it.text, x=it.cx)
            self._direction(d)

        def _words(self, it, Direction):
            if pedal_sign(it.text) or self._furniture(it):
                return
            staff, place = self._side(it)
            evs = self._on_staff(staff) or self.events
            it.staff = staff
            attrs = dict(it.attrs or {})
            snd = jump_sound(it.text)
            if snd:
                # D.C., D.S., Fine, To Coda: at the end of the bar they end in
                # (set flush with its barline)
                attrs["sound"] = snd
                m = self._measure_at(it.box[2] - 0.5 * self.il)
                last = [e for e in (m.events if m is not None else []) if e.staff == staff] or \
                    (m.events if m is not None else [])
                if last:
                    A = max(last, key=lambda e: (e.x, e.onset))
                    self._direction(Direction("words", attrs, staff, A, "after", place, text=it.text,
                                              x=it.box[0]))
                    return
            A = self._nearest_x(it.box[0], evs, 2.5, key=lambda e: e.x_left) or \
                self._first_after(it.box[0] - 1.0 * self.il)
            self._direction(Direction("words", attrs, staff, A, "before", place, text=it.text, x=it.box[0]))

        def _tempo(self, it, Direction):
            staff, place = self._side(it)
            v = it.value or {}
            if not v.get("per_minute") and self._furniture(it):
                return
            evs = self._on_staff(staff) or self.events
            A = self._nearest_x(it.box[0], evs, 3.0, key=lambda e: e.x_left) or \
                self._first_after(it.box[0] - 1.0 * self.il)
            it.staff = staff
            if not v.get("per_minute") and not v.get("words"):
                return
            v = dict(v)
            if it.attrs:
                v["style"] = dict(it.attrs)
            self._direction(Direction("tempo", v, staff, A, "before", place, text=it.text, x=it.box[0]))

        def _harmony(self, it, Direction):
            """A chord symbol starts where its left edge stands: at the event
            starting there (any staff), or, between two event columns, at
            the time that far between them (a chord that changes while a
            note is held), written with an offset after the earlier one."""
            if not it.value:
                return
            staff, place = self._side(it)
            it.staff = staff
            A, off = self._time_at(it.box[0])
            if A is None:
                return
            v = dict(it.value)
            if off:
                v["offset"] = off
            self._direction(Direction("harmony", v, staff, A, "before", place, text=it.text, x=it.box[0]))

        def _time_at(self, x, grid=Fraction(1, 2)):
            """(event, offset in quarters) of the time printed at column x:
            an event starting there, else a time of the bar x stands in
            (a symbol after a barline is never a time of the bar before)."""
            il = self.il
            evs = [e for e in self.events if e.onset is not None]
            if not evs:
                return None, 0
            near = min(evs, key=lambda e: (abs(e.x_left - x), e.staff))
            if abs(near.x_left - x) <= 0.6 * il:
                return near, 0
            m = self._measure_at(x)
            inbar = [e for e in evs if self.meas_of.get(id(e)) is m]
            if not inbar:
                return near, 0
            near = min(inbar, key=lambda e: (abs(e.x_left - x), e.staff))
            left = [e for e in inbar if e.x_left <= x]
            right = [e for e in inbar if e.x_left > x]
            if not left or not right:
                return near, 0
            a = max(left, key=lambda e: (e.x_left, -e.staff))
            b = min(right, key=lambda e: (e.x_left, e.staff))
            ta, tb = Fraction(a.onset), Fraction(b.onset)
            if tb <= ta:
                return near, 0
            t = ta + (tb - ta) * Fraction(x - a.x_left) / Fraction(max(1e-6, b.x_left - a.x_left))
            t = round(t / grid) * grid
            if t <= ta:
                return a, 0
            if t >= tb:
                return b, 0
            return a, t - ta

        # -------------------------------------------------------------- on notes
        def _lyrics(self, items):
            """Each syllable on the chord it is centred under; lines of
            lyrics (verses) numbered from the top under each staff; a
            syllable ending in a hyphen continues on the next one."""
            il = self.il
            rows = {}
            for it in items:
                staff = self._staff_index_above(it.cy, it.cx)
                it.staff = None
                # lyrics hang below their staff: a "syllable" above the first
                # staff, or read too unsure, is not one
                if it.conf < LYRIC_MIN_CONF or it.box[1] < self.staves[staff - 1].bottom_at(it.cx) - 0.5 * il:
                    continue
                rows.setdefault(staff, []).append(it)
            for staff, its in rows.items():
                its.sort(key=lambda it: it.cy)
                lines = []
                for it in its:
                    for ln in lines:
                        if abs(np.median([o.cy for o in ln]) - it.cy) < 0.9 * il:
                            ln.append(it)
                            break
                    else:
                        lines.append([it])
                # a verse has several syllables in a row; one to a few words
                # at one height are a misread direction or a stray box
                lines = [ln for ln in lines if sum(1 for o in ln if o.text.strip("-\u2010\u2011\u2013 "))
                         >= LYRIC_MIN_LINE]
                chords = [e for e in self._on_staff(staff) if e.kind == "chord"] or self.chords
                for num, ln in enumerate(lines, 1):
                    for it in ln:
                        it.staff = staff
                    prev_hyph = False
                    last = None
                    for it in sorted(ln, key=lambda o: o.cx):
                        t = it.text.strip()
                        if t and not t.strip("-\u2010\u2011\u2013"):
                            # a hyphen that is a text of its own (a PDF's):
                            # the word of the syllable before goes on
                            if last is not None and not prev_hyph:
                                e0, k0 = last
                                v0, syl0, w0, x0_ = e0.lyrics[k0]
                                e0.lyrics[k0] = (v0, "begin" if syl0 == "single" else "middle", w0, x0_)
                                prev_hyph = True
                            continue
                        hyph = t.endswith("-") and len(t) > 1
                        word = t[:-1].rstrip() if hyph else t
                        if not word:
                            continue
                        e = self._nearest_x(it.cx, chords, 3.0)
                        if e is None:
                            continue
                        # of the voices' chords at that place, the top voice's
                        # (the melody's: where a score puts its words)
                        e = min((c for c in chords if abs(c.x - e.x) < 0.3 * il),
                                key=lambda c: (getattr(c, "voice", 1) or 1, abs(c.x - it.cx)), default=e)
                        syl = ("middle" if hyph else "end") if prev_hyph else ("begin" if hyph else "single")
                        prev_hyph = hyph
                        lst = getattr(e, "lyrics", None)
                        if lst is None:
                            lst = e.lyrics = []
                        if any(x[0] == num for x in lst):
                            continue
                        lst.append((num, syl, word, False))
                        last = (e, len(lst) - 1)
                        self.n_placed += 1

        def _fingerings(self, items, Mark):
            """Each fingering on the chord it is printed by, on the note it
            is for: fingerings stacked by a chord, one per note, go to the
            notes in the same order; a single one to the note nearest it (the
            top note when above the chord, the bottom one below)."""
            per = {}
            for it in items:
                if not it.value:
                    continue
                e = self._nearest_event(_Box(it), self.chords, 1.5, 4.0)
                if e is None:
                    continue
                place = self._placement(e, _Box(it))
                it.staff = e.staff
                per.setdefault((id(e), place), (e, place, []))[2].append(it)
            for e, place, its in per.values():
                its.sort(key=lambda o: o.cy)
                notes = sorted(e.notes, key=lambda n: n.y)
                if len(its) == len(notes):
                    pairs = list(zip(its, notes))
                else:
                    pairs = [(o, min(notes, key=lambda n: abs(n.y - o.cy))) for o in its]
                for o, n in pairs:
                    if any(m.kind == "technical" and m.value == o.text and getattr(m, "note", None) is n
                           for m in e.marks):
                        continue
                    mk = Mark("technical", "fingering", place, o.text)
                    mk.note = n if len(notes) > 1 else None
                    e.marks.append(mk)
                    self.n_placed += 1

        # -------------------------------------------------------------- bars
        def _endings(self, items):
            """The printed number of each volta that starts in this system
            replaces the one inferred from the repeats (on every bar of its
            bracket, and carried on if it runs into the next system), when
            it fits: the first volta of a run counts 1, each later one goes
            on from the one before (else the reading is taken as a misread
            and the inferred number stays)."""
            il = self.il
            ms = self.res.measures
            items = [it for it in items if it.value and it.cy < self.staves[0].top_at(it.cx) + 0.5 * il]
            used = set()
            last = None                     # highest number of the run's volta before
            for i, m in enumerate(ms):
                if not m.ending or not m.ending[1]:
                    continue
                inferred = [int(n) for n in re.findall(r"\d+", str(m.ending[0]))]
                if inferred[:1] == [1]:
                    last = None             # a new run of voltas
                cands = [it for it in items if m.x0 - 1.0 * il <= it.box[0] <= m.x1]
                if not cands:
                    last = max(inferred, default=last)
                    continue
                it = min(cands, key=lambda o: abs(o.box[0] - m.x0))
                used.add(id(it))
                num = ", ".join(str(n) for n in it.value)
                self.n_placed += 1
                vals = [int(n) for n in it.value]
                if (1 not in vals) if last is None else min(vals) <= last:
                    self.res.log.append(f"volta {m.ending[0]} reads {num!r}: out of order, not taken")
                    last = max(inferred, default=last)
                    continue
                last = max(vals)
                if num == m.ending[0]:
                    continue
                self.res.log.append(f"volta {m.ending[0]} reads {num!r}: the printed number kept")
                old = m.ending[0]
                runs_on = False
                for j in range(i, len(ms)):
                    e = ms[j].ending
                    if e is None:
                        continue
                    if e[0] != old or (j > i and e[1]):
                        break
                    ms[j].ending = (num,) + tuple(e[1:])
                    if e[2] is not None:
                        break
                    runs_on = j == len(ms) - 1
                st = getattr(self.a, "state_out", None)
                if isinstance(st, dict) and runs_on and str(st.get("ending")) == old:
                    st["ending"] = it.value[0]
            self._endings_unbracketed([it for it in items if id(it) not in used and it.conf >= 0.5])

        def _endings_unbracketed(self, items):
            """A volta number whose bracket was not seen (cut off by the
            image's edge, too faint): the volta starts at the bar under the
            number and runs to the backward repeat that closes it, else that
            bar alone."""
            ms = self.res.measures
            starts = sorted((ms.index(self._measure_at(it.box[0] + 0.5 * self.il)), it) for it in items)
            starts = [(i, it) for i, it in starts if not any(m.ending for m in ms[max(0, i - 1):i + 1])]
            for k, (i, it) in enumerate(starts):
                nxt = starts[k + 1][0] if k + 1 < len(starts) else len(ms)
                j = i
                while j + 1 < nxt and not ms[j].rep_end and not ms[j + 1].ending:
                    j += 1
                if not ms[j].rep_end:
                    j = i
                num = ", ".join(str(n) for n in it.value)
                stop = "stop" if ms[j].rep_end else "discontinue"
                if i == j:
                    ms[i].ending = (num, True, stop)
                else:
                    ms[i].ending = (num, True, None)
                    ms[j].ending = (num, False, stop)
                self.res.log.append(f"volta {num} read over bar {i + 1}, its bracket not seen")
                self.n_placed += 1

        def _multirests(self, items):
            for it in items:
                n = it.value
                if not n or n < 2 or n > 999:
                    continue
                m = self._measure_at(it.cx)
                if m is None or m.multi_rest:
                    continue
                if any(e.kind == "chord" for e in m.events):
                    continue
                m.multi_rest = n
                for e in m.events:
                    if e.kind == "rest":
                        e.measure_rest = True
                self.n_placed += 1

        def _measure_numbers(self, items):
            """A printed bar number at the start of a bar: compared with the
            bars counted so far (reader state "bars"); a mismatch is logged.
            The count (multi-bar rests as their bars) goes on in the state."""
            il = self.il
            ms = self.res.measures
            a = self.a
            st_in = getattr(a, "state", None) or {}
            seen = bool(st_in.get("seen"))
            counted = int(st_in.get("bars") or 0) if seen else 0
            pickup0 = bool(st_in.get("pickup0")) if seen else bool(ms[0].pickup)
            first = counted + (0 if pickup0 else 1)
            out = []
            for it in items:
                if not it.value:
                    continue
                m = self._measure_at(it.cx)
                k = ms.index(m)
                if it.cx > m.x0 + 3.0 * il:
                    continue           # not at a bar's start: not a bar number
                want = first + sum(max(1, mm.multi_rest or 1) for mm in ms[:k])
                o = {"bar": k, "printed": int(it.value), "counted": want}
                out.append(o)
                if want != o["printed"] and seen:
                    self.res.log.append(f"bar number {o['printed']} printed over bar {k + 1} of this system; "
                                        f"{want} counted")
            self.res.bar_numbers = out
            st = getattr(a, "state_out", None)
            if isinstance(st, dict):
                st["bars"] = counted + sum(max(1, mm.multi_rest or 1) for mm in ms)
                st["pickup0"] = pickup0
    return Place


_PLACE = None


def _Place(a, res):
    global _PLACE
    if _PLACE is None:
        _PLACE = _place_cls()
    return _PLACE(a, res)
