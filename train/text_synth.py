"""Synthetic text crops for the text reader: strings drawn with many text
fonts (and the SMuFL music fonts for dynamics, accidentals, note values and
digits) on pieces of real training systems, at 20 px per staff space like the
rendered data. They widen what the rendered scores teach (a few dozen lyric
syllables, fourteen expression words, eleven dynamics) to open vocabulary.

    s = Synth(rng)            # loads the fonts and a pool of backgrounds
    region, box, label, kind = s.sample()

The region is clean (uint8, 0 = ink); train_text.py degrades it and crops the
(jittered) box like primavista.text.crop does at reading time.
"""
import json
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data")
WF = os.environ.get("PRIMAVISTA_FONTS") or os.path.join(os.environ.get("SystemRoot", "C:/Windows"), "Fonts")
S = 20.0     # px per staff space
# training material comes only from folders checked against every real
# benchmark (train/contam.py): the old train/ folder holds lines of benchmark
# works, its checked copy train_v3/train_clean does not
CLEAN_TRAIN = "train_v3/train_clean"
NOT_CLEAN = {"train"}


def check_clean(split):
    """Refuse a training folder that was not checked against the benchmarks."""
    if split.strip("/\\").replace("\\", "/") in NOT_CLEAN:
        raise ValueError(f"{split}/ holds benchmark lines; train from {CLEAN_TRAIN}")
    return split

# text fonts by style; the last few families of each list are held out
# (HELD_OUT) to measure how the reader does on fonts it never saw
SERIF = ["times.ttf", "georgia.ttf", "pala.ttf", "GARA.TTF", "BOOKOS.TTF", "CENTURY.TTF", "cambria.ttc",
         "constan.ttf", "BASKVILL.TTF", "BELL.TTF", "BKANT.TTF", "BOD_R.TTF", "CALIFR.TTF", "CALIST.TTF",
         "GOUDOS.TTF", "sylfaen.ttf", "HTOWERT.TTF", "CENSCBK.TTF", "PER_____.TTF", "LBRITE.TTF"]
SERIF_I = ["timesi.ttf", "georgiai.ttf", "palai.ttf", "GARAIT.TTF", "BOOKOSI.TTF", "cambriai.ttf",
           "constani.ttf", "BELLI.TTF", "BOD_I.TTF", "CALIFI.TTF", "CALISTI.TTF", "GOUDOSI.TTF", "HTOWERTI.TTF",
           "SCHLBKI.TTF", "PERI____.TTF", "LBRITEI.TTF"]
SERIF_B = ["timesbd.ttf", "georgiab.ttf", "palab.ttf", "GARABD.TTF", "BOOKOSB.TTF", "cambriab.ttf",
           "constanb.ttf", "BELLB.TTF", "BOD_B.TTF", "CALIFB.TTF", "CALISTB.TTF", "GOUDOSB.TTF", "SCHLBKB.TTF",
           "PERB____.TTF"]
SERIF_BI = ["timesbi.ttf", "georgiaz.ttf", "palabi.ttf", "BOOKOSBI.TTF", "cambriaz.ttf", "constanz.ttf",
            "CALISTBI.TTF", "SCHLBKBI.TTF", "PERBI___.TTF"]
SANS = ["arial.ttf", "calibri.ttf", "ARIALN.TTF", "Candara.ttf", "corbel.ttf", "GIL_____.TTF", "segoeui.ttf",
        "tahoma.ttf", "trebuc.ttf", "verdana.ttf", "FRABK.TTF", "GOTHIC.TTF", "micross.ttf", "LSANS.TTF"]
SANS_I = ["ariali.ttf", "calibrii.ttf", "ARIALNI.TTF", "Candarai.ttf", "corbeli.ttf", "GILI____.TTF",
          "segoeuii.ttf", "trebucit.ttf", "verdanai.ttf", "FRABKIT.TTF", "GOTHICI.TTF", "LSANSI.TTF"]
SANS_B = ["arialbd.ttf", "calibrib.ttf", "ARIALNB.TTF", "Candarab.ttf", "corbelb.ttf", "GILB____.TTF",
          "segoeuib.ttf", "tahomabd.ttf", "trebucbd.ttf", "verdanab.ttf", "GOTHICB.TTF", "FRADM.TTF"]
HELD_OUT = {"CENSCBK.TTF", "PER_____.TTF", "LBRITE.TTF", "SCHLBKI.TTF", "PERI____.TTF", "LBRITEI.TTF",
            "SCHLBKB.TTF", "PERB____.TTF", "SCHLBKBI.TTF", "PERBI___.TTF", "LSANS.TTF", "LSANSI.TTF", "FRADM.TTF",
            "micross.ttf"}
MUSIC_FONTS = ["Bravura", "Leipzig", "Leland", "Petaluma", "Gootville"]

DYN_CHAR = {"p": 0xE520, "m": 0xE521, "f": 0xE522, "r": 0xE523, "s": 0xE524, "z": 0xE525, "n": 0xE526}
DYN_LIG = {"pppppp": 0xE527, "ppppp": 0xE528, "pppp": 0xE529, "ppp": 0xE52A, "pp": 0xE52B, "mp": 0xE52C,
           "mf": 0xE52D, "pf": 0xE52E, "ff": 0xE52F, "fff": 0xE530, "ffff": 0xE531, "fffff": 0xE532,
           "ffffff": 0xE533, "fp": 0xE534, "fz": 0xE535, "sf": 0xE536, "sfp": 0xE537, "sfpp": 0xE538,
           "sfz": 0xE539, "sfzp": 0xE53A, "sffz": 0xE53B, "rf": 0xE53C, "rfz": 0xE53D}
DYN_WEIGHTS = {"p": 10, "pp": 7, "ppp": 3, "pppp": 0.7, "f": 10, "ff": 7, "fff": 3, "ffff": 0.7, "mp": 8, "mf": 9,
               "fp": 3, "sf": 3, "sfz": 4, "sffz": 1.5, "sfp": 1.5, "fz": 2, "rf": 1, "rfz": 1.5, "sfpp": 0.5,
               "sfzp": 0.5, "pf": 0.3, "n": 0.4, "ppppp": 0.2, "fffff": 0.2, "pppppp": 0.1, "ffffff": 0.1}
TEXT_DYNAMICS = ["cresc.", "dim.", "decresc.", "crescendo", "diminuendo", "cresc. poco a poco", "dim. e rit.",
                 "sempre", "subito", "sub.", "poco", "molto", "più", "meno", "smorz.", "morendo", "calando"]
# SMuFL: accidentals, note values (metronome), time-signature and tuplet digits
ACC_GLYPH = {"♯": 0xE262, "♭": 0xE260, "♮": 0xE261, "\U0001D12A": 0xE263, "\U0001D12B": 0xE264}
NOTE_GLYPH = {"\U0001D15D": 0xE1D2, "\U0001D15E": 0xE1D3, "♩": 0xE1D5, "♪": 0xE1D7, "\U0001D161": 0xE1D9,
              "\U0001D15C": 0xE1D0}
MET_DOT = 0xE1E7
TS_DIGIT = 0xE080
TUP_DIGIT = 0xE880

TERMS = """a tempo|accel.|accelerando|ad lib.|adagio|affettuoso|agitato|al fine|alla marcia|allargando|allegretto|
allegro|amabile|andante|andantino|animato|appassionato|assai|attacca|ben marcato|brillante|calando|cantabile|
con anima|con brio|con fuoco|con moto|con pedale|con sord.|D.C. al Fine|D.S. al Coda|dolce|dolcissimo|
dolente|energico|espress.|espressivo|Fine|giocoso|grave|grazioso|largo|larghetto|legato|leggiero|lento|
l.h.|r.h.|m.d.|m.s.|loco|lusingando|maestoso|marcato|meno mosso|mesto|mezza voce|misterioso|moderato|molto|
morendo|mosso|moto perpetuo|non legato|non troppo|parlando|pesante|piangendo|più mosso|pizz.|arco|poco|
poco a poco|poco rit.|portato|presto|prestissimo|quasi|rall.|rallentando|rinf.|risoluto|rit.|ritard.|
ritardando|riten.|rubato|scherzando|semplice|sempre|senza pedale|sforzando|simile|smorz.|sostenuto|
sotto voce|spiritoso|staccato|stringendo|subito|tenuto|tranquillo|tre corde|una corda|tutti|vivace|vivo|
Tempo I|Tempo primo|a piacere|ten.|Ped.|cantando|Coda|To Coda|Trio|Swing|Slowly|Moderately|Freely|Brightly|
Gently|With feeling|Ballad|Medium swing|Rubato|Straight 8ths|Rock|Waltz|Bossa nova|Latin|Fast|Slow|
Lebhaft|Langsam|Mässig|Ruhig|Zart|Innig|Bewegt|Nicht schnell|Sehr langsam|Etwas bewegt|ausdrucksvoll|
mit Ausdruck|zurückhalten|Lent|Vif|Modéré|Très lent|Animé|Cédez|En dehors|Doux|Retenu|Sans rigueur|
rubato|a tempo|più lento|meno f|sempre legato|poco meno mosso|l'istesso tempo|Allegro moderato|
Allegro ma non troppo|Andante con moto|Adagio cantabile|Allegro vivace|Andante sostenuto|Grave|Lento assai"""
TERMS = [t.strip() for t in TERMS.replace("\n", "").split("|") if t.strip()]
try:                                   # and the reader's own glossary (primavista.text.TERMS)
    from primavista import text as _pt
    TERMS += [t for t in _pt.TERMS if t not in set(TERMS)]
except ImportError:                    # noqa: S110 - the list above alone
    pass
TEMPO_WORDS = ["Allegro", "Andante", "Moderato", "Adagio", "Lento", "Largo", "Presto", "Vivace", "Allegretto",
               "Andantino", "Grave", "Larghetto", "Maestoso", "Allegro moderato", "Andante cantabile",
               "Allegro con brio", "Tempo di Valse", "Tempo di Minuetto", "Moderato assai", "Presto agitato",
               "Swing", "Slowly", "Moderately", "Moderately slow", "Brightly", "Freely", "Medium Swing",
               "Ballad", "Rock", "Fast", "Slow", "Gently", "With motion", "Lively", "Walking tempo", "Langsam",
               "Lebhaft", "Mässig", "Sehr lebhaft", "Lent", "Modéré", "Vif", "Andante con moto", "Allegro vivace",
               "Adagio sostenuto", "Tempo I", "Rubato", "Bossa Nova", "Waltz tempo", "Medium Rock"]
LETTERS = {
    "en": ("etaoinshrdlucmfwypvbgkjqxz", "aeiouy"),
    "it": ("eaionlrtscdupmvgfbzhq", "aeiou"),
    "de": ("enisratdhulcgmobwfkzvüäöpjyßx", "aeiouäöü"),
    "fr": ("esaitnrulodcpmévqfbghjàxèyêzçôûîœ", "aeiouéèêàûô"),
    "es": ("eaosrnidlctumpbgvyqhfzjñxáéíóú", "aeiouáéíóú"),
    "la": ("eiaustnrmocldpbqgvfhx", "aeiou"),
}
DIGITS = "0123456789"


def _font_path(name):
    p = os.path.join(WF, name)
    return p if os.path.exists(p) else None


class Fonts:
    def __init__(self, held_out=False):
        """held_out: only the held-out families (to measure), else only the others."""
        def pick(lst):
            out = [_font_path(f) for f in lst if (f in HELD_OUT) == held_out]
            return [p for p in out if p]
        self.by = {"r": pick(SERIF) + pick(SANS)[:6], "i": pick(SERIF_I) + pick(SANS_I)[:4],
                   "b": pick(SERIF_B) + pick(SANS_B)[:5], "bi": pick(SERIF_BI),
                   "sans": pick(SANS), "sans_b": pick(SANS_B)}
        for k, v in list(self.by.items()):
            if not v:
                self.by[k] = self.by.get("r") or pick(SERIF + SANS)
        self.music = [os.path.join(DATA, "fonts", f + ".ttf") for f in MUSIC_FONTS
                      if os.path.exists(os.path.join(DATA, "fonts", f + ".ttf"))]
        self._cache = {}
        self._has = {}
        self.symbol = _font_path("seguisym.ttf")

    def has(self, path, cps):
        """Does the font draw every code point (a missing glyph draws like a
        surely-missing one)?"""
        f = self.get(path, 60)
        out = True
        for cp in cps:
            k = (path, cp)
            if k not in self._has:
                ref = f.getmask(chr(0x10FFFD))
                m = f.getmask(chr(cp))
                self._has[k] = not (m.size == ref.size and bytes(m) == bytes(ref))
            out = out and self._has[k]
        return out

    def music_with(self, rng, cps):
        ok = [p for p in self.music if self.has(p, cps)]
        return rng.choice(ok) if ok else None

    def get(self, path, size):
        k = (path, int(size))
        f = self._cache.get(k)
        if f is None:
            if len(self._cache) > 400:
                self._cache.clear()
            f = ImageFont.truetype(path, int(size))
            self._cache[k] = f
        return f


# --------------------------------------------------------------------------- strings
def pseudo_word(rng, lang=None, n=None):
    lang = lang or rng.choice(list(LETTERS))
    cons, vow = LETTERS[lang]
    consw = [c for c in cons if c not in vow]
    n = n or rng.choice([1, 1, 2, 2, 2, 3, 3, 4])
    out = ""
    for _ in range(n):
        pat = rng.choice(["cv", "cv", "cvc", "v", "vc", "ccv", "cvv"])
        for p in pat:
            out += rng.choice(consw) if p == "c" else rng.choice(vow)
    return out


def lyric(rng):
    r = rng.random()
    if r < 0.15:
        w = pseudo_word(rng, n=rng.choice([1, 1, 2]))
    elif r < 0.35:
        w = pseudo_word(rng, n=1)
    else:
        w = pseudo_word(rng)
    if rng.random() < 0.12:
        w = w.capitalize()
    if rng.random() < 0.03:
        w = w.upper()
    r = rng.random()
    if r < 0.2:
        w += "-"
    elif r < 0.3:
        w += rng.choice([",", ".", "!", "?", ";", ":"])
    elif r < 0.33:
        w = rng.choice(["'", "\""]) + w
    elif r < 0.36:
        w = w + "'" + pseudo_word(rng, n=1)[:2]
    if rng.random() < 0.04:
        w = rng.choice(["1. ", "2. ", "3. "]) + w
    if rng.random() < 0.05:
        w = rng.choice(["(", ""]) + w + ")"
    return w


def words(rng):
    r = rng.random()
    if r < 0.6:
        t = rng.choice(TERMS)
    elif r < 0.85:
        t = " ".join(pseudo_word(rng) for _ in range(rng.choice([1, 1, 2, 3])))
    else:
        t = rng.choice(TERMS) + " " + rng.choice(TERMS)
    if rng.random() < 0.1:
        t = t[:1].upper() + t[1:]
    if rng.random() < 0.05:
        t = "(" + t + ")"
    return t


def metronome(rng):
    unit = rng.choices(list(NOTE_GLYPH), weights=[1, 4, 12, 4, 0.5, 0.2])[0]
    dots = "·" if rng.random() < 0.18 else ""
    bpm = rng.choice([rng.randint(40, 208), rng.choice([60, 72, 80, 96, 100, 108, 120, 132, 144, 160])])
    s = unit + dots + " = "
    r = rng.random()
    if r < 0.1:
        s += "c. " + str(bpm)
    elif r < 0.15:
        s += f"{bpm}-{bpm + rng.choice([4, 8, 12])}"
    else:
        s += str(bpm)
    if rng.random() < 0.2:
        s = "(" + s + ")"
    if rng.random() < 0.15:
        s = s.replace(" = ", "=")
    return s


def tempo(rng):
    r = rng.random()
    if r < 0.45:
        return rng.choice(TEMPO_WORDS) + " " + metronome(rng)
    if r < 0.7:
        return metronome(rng)
    return rng.choice(TEMPO_WORDS)


def chord(rng):
    root = rng.choice("ABCDEFG")
    acc = rng.choices(["", "#", "b", "♯", "♭"], weights=[6, 1, 1.4, 1, 1.4])[0]
    qual = rng.choices(
        ["", "m", "7", "maj7", "m7", "dim", "dim7", "aug", "+", "sus4", "sus2", "sus", "6", "m6", "9", "m9",
         "maj9", "11", "m11", "13", "m7♭5", "m7b5", "ø", "ø7", "°", "°7", "△", "△7", "-", "-7", "M7", "mi",
         "mi7", "min", "add9", "6/9", "7sus4", "5", "m(maj7)", "mMaj7", "maj", "Maj7", "7♭9", "7♯9", "7b9",
         "7#9", "7♯11", "7♭13", "9♯11", "13♭9", "7♯5", "7♭5", "7alt", "m9♭5", "7(♭9)", "7(♯11)", "(add9)"],
        weights=[14, 9, 8, 4, 5, 2, 1.5, 1, 1, 1.5, 0.6, 0.6, 1.5, 1, 1.5, 1, 0.6, 0.4, 0.4, 0.6, 1, 1, 0.5, 0.5,
                 0.4, 0.5, 0.3, 0.4, 0.5, 0.6, 0.4, 0.3, 0.3, 0.2, 0.6, 0.5, 0.8, 0.3, 0.3, 0.2, 0.2, 0.3,
                 0.5, 0.4, 0.4, 0.4, 0.4, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.1, 0.2, 0.2, 0.2])[0]
    if acc in ("#", "b"):
        qual = qual.replace("♯", "#").replace("♭", "b")
    elif acc in ("♯", "♭"):
        qual = qual.replace("#", "♯").replace("b5", "♭5").replace("b9", "♭9").replace("b13", "♭13")
    s = root + acc + qual
    if rng.random() < 0.13:
        ba = rng.choices(["", "#", "b", "♯", "♭"], weights=[6, 1, 1.4, 1, 1.4])[0]
        s += "/" + rng.choice("ABCDEFG") + ba
    if rng.random() < 0.02:
        s = "N.C."
    if rng.random() < 0.03:
        s = "(" + s + ")"
    return s


def ending(rng):
    r = rng.random()
    if r < 0.75:
        return str(rng.choice([1, 1, 2, 2, 3, 4])) + rng.choice([".", ".", ".", ""])
    if r < 0.92:
        a = rng.choice([1, 2])
        return f"{a}.,{rng.choice([' ', ''])}{a + 1}." if rng.random() < 0.5 else f"{a}, {a + 1}."
    return f"1.-{rng.choice([3, 4])}."


def dynamic(rng):
    if rng.random() < 0.1:
        return rng.choice(TEXT_DYNAMICS), True
    ks = list(DYN_WEIGHTS)
    return rng.choices(ks, weights=[DYN_WEIGHTS[k] for k in ks])[0], False


# --------------------------------------------------------------------------- drawing
class Synth:
    def __init__(self, rng=None, n_backgrounds=1200, held_out_fonts=False, split=CLEAN_TRAIN, log=print):
        self.rng = rng or random.Random(0)
        self.fonts = Fonts(held_out_fonts)
        self.bgs = self._backgrounds(n_backgrounds, split, log)

    # ---- backgrounds: strips of real systems, their text blanked out
    def _backgrounds(self, n, split, log):
        src = os.path.join(DATA, check_clean(split))
        names = sorted(f for f in os.listdir(src) if f.endswith(".json") and f[:-5].isdigit())
        rnd = random.Random(12345)
        names = rnd.sample(names, min(len(names), n))
        out = []
        for nm in names:
            try:
                with open(os.path.join(src, nm), encoding="utf-8") as f:
                    gt = json.load(f)
                img = cv2.imread(os.path.join(src, nm[:-5] + ".png"), cv2.IMREAD_GRAYSCALE)
            except Exception:  # noqa: BLE001
                continue
            if img is None:
                continue
            H, W = img.shape
            img = img.copy()
            for o in gt["objects"]:
                if "text" in o or o["name"] in ("dynamic", "tuplet_3", "rest_multi"):
                    x0, y0, x1, y1 = (int(round(v)) for v in o["bbox"])
                    img[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = 255
            # a strip of 6 spaces: above the first staff, below the last, or
            # between two (where text goes), sometimes anywhere
            lines = [[y for y in s["lines"] if y is not None] for s in gt["staves"]]
            lines = [ln for ln in lines if ln]
            if not lines:
                continue
            tops = [ln[0] for ln in lines]
            bots = [ln[-1] for ln in lines]
            zones = [(0, tops[0])] + [(bots[i], tops[i + 1]) for i in range(len(lines) - 1)] + [(bots[-1], H)]
            for _ in range(2):
                hh = int(6 * S)
                if rnd.random() < 0.8:
                    z0, z1 = rnd.choice(zones)
                    cy = rnd.uniform(z0, z1)
                else:
                    cy = rnd.uniform(0, H)
                y0 = int(min(max(0, cy - hh / 2), max(0, H - hh)))
                ww = min(W, int(30 * S))
                x0 = rnd.randint(0, max(0, W - ww))
                out.append(img[y0:y0 + hh, x0:x0 + ww].copy())
        log(f"synth: {len(out)} backgrounds")
        return out

    # ---- one piece of text
    def _canvas_text(self, segments):
        """segments: [(text, font, dy)] drawn left to right on one baseline
        (dy: px up). Returns uint8 ink image (255 = paper)."""
        W = 40 + sum(int(f.getlength(t)) + 4 for t, f, dy in segments)
        Hc = 3 * max(f.size for _, f, _ in segments) + 40
        im = Image.new("L", (W, Hc), 255)
        d = ImageDraw.Draw(im)
        x, base = 20, int(Hc * 0.62)
        for t, f, dy in segments:
            d.text((x, base - dy), t, font=f, fill=0, anchor="ls")
            x += f.getlength(t)
        return np.asarray(im)

    def _ink_box(self, a):
        ys, xs = np.nonzero(a < 160)
        if len(xs) == 0:
            return None
        return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1

    def _render(self, kind):
        rng, F = self.rng, self.fonts
        style = None
        if kind == "dynamic":
            lab, is_text = dynamic(rng)
            if is_text:
                f = F.get(rng.choice(F.by["i"] if rng.random() < 0.8 else F.by["r"]), rng.uniform(28, 52))
                return self._canvas_text([(lab, f, 0)]), lab
            letters = [DYN_CHAR[c] for c in lab]
            mf = F.music_with(rng, letters)
            f = F.get(mf, rng.uniform(55, 105))
            if lab in DYN_LIG and rng.random() < 0.6 and F.has(mf, [DYN_LIG[lab]]):
                segs = [(chr(DYN_LIG[lab]), f, 0)]
            else:
                segs = [("".join(chr(c) for c in letters), f, 0)]
            return self._canvas_text(segs), lab
        if kind in ("multirest", "tuplet"):
            mf = F.music_with(rng, [TS_DIGIT + d for d in range(10)] if kind == "multirest"
                              else [TUP_DIGIT + d for d in range(10)] + [0xE88A])
            if kind == "multirest":
                n = rng.choice([rng.randint(2, 9), rng.randint(2, 40), rng.randint(10, 120)])
                lab = str(n)
                f = F.get(mf, rng.uniform(60, 95))
                segs = [("".join(chr(TS_DIGIT + int(c)) for c in lab), f, 0)]
            else:
                n = rng.choice([3, 3, 5, 6, 7, 9, 10, 11, 12, 13, 15, 2, 4])
                lab = str(n)
                if rng.random() < 0.15:
                    lab += ":" + str(rng.choice([2, 4, 8]) if n > 2 else 3)
                f = F.get(mf, rng.uniform(45, 85))
                segs = [("".join(chr(0xE88A) if c == ":" else chr(TUP_DIGIT + int(c)) for c in lab), f, 0)]
            return self._canvas_text(segs), lab
        if kind == "chord_symbol":
            lab = chord(rng)
            size = rng.uniform(26, 58)
            fam = rng.choice(["r", "r", "sans", "b", "sans_b", "i"])
            f = F.get(rng.choice(F.by[fam]), size)
            mf = F.get(F.music_with(rng, list(ACC_GLYPH.values())), size * rng.uniform(1.4, 1.9))
            sup = rng.random() < 0.3
            fs = F.get(f.path, size * 0.72) if sup else f
            segs = []
            for i, c in enumerate(lab):
                ff, dy = (f, 0) if i == 0 or not sup or c == "/" else (fs, size * 0.3)
                if c in ACC_GLYPH:
                    segs.append((chr(ACC_GLYPH[c]), mf if not sup or i < 2 else
                                 F.get(mf.path, mf.size * 0.75), dy + size * 0.05))
                elif c == "△":
                    segs.append((c, F.get(F.symbol, ff.size * 0.8), dy))
                else:
                    segs.append((c, ff, dy))
            # a glyph from a font that lacks it would be blank: use text chars
            return self._canvas_text(self._fix(segs, f)), lab
        if kind == "tempo_text":
            lab = tempo(rng)
            size = rng.uniform(28, 60)
            f = F.get(rng.choice(F.by[rng.choice(["b", "b", "r", "bi", "i"])]), size)
            mf = F.get(F.music_with(rng, list(NOTE_GLYPH.values()) + [MET_DOT]), size * rng.uniform(1.3, 1.9))
            segs = []
            for c in lab:
                if c in NOTE_GLYPH:
                    segs.append((chr(NOTE_GLYPH[c]), mf, 0))
                elif c == "·":
                    segs.append((chr(MET_DOT), mf, 0))
                else:
                    segs.append((c, f, 0))
            return self._canvas_text(self._merge(segs)), lab
        if kind == "lyric":
            lab = lyric(rng)
            f = F.get(rng.choice(F.by[rng.choice(["r", "r", "r", "i", "sans"])]), rng.uniform(24, 58))
        elif kind == "text_other":
            lab = words(rng)
            f = F.get(rng.choice(F.by[rng.choice(["i", "i", "i", "r", "bi", "b"])]), rng.uniform(24, 56))
        elif kind == "fingering":
            r = rng.random()
            lab = rng.choice("12345") if r < 0.85 else (rng.choice("12345") + "-" + rng.choice("12345")
                                                        if r < 0.95 else rng.choice(["(1)", "(2)", "(3)", "0"]))
            f = F.get(rng.choice(F.by[rng.choice(["r", "r", "i", "b", "sans"])]), rng.uniform(18, 40))
        elif kind == "measure_number":
            lab = str(rng.choice([rng.randint(2, 30), rng.randint(2, 200), rng.randint(100, 999)]))
            f = F.get(rng.choice(F.by[rng.choice(["r", "i", "sans"])]), rng.uniform(18, 42))
        elif kind == "ending_number":
            lab = ending(rng)
            f = F.get(rng.choice(F.by[rng.choice(["r", "r", "b", "sans"])]), rng.uniform(22, 46))
        else:
            raise ValueError(kind)
        return self._canvas_text([(lab, f, 0)]), lab

    def _fix(self, segs, f):
        return self._merge(segs)

    @staticmethod
    def _merge(segs):
        out = []
        for t, f, dy in segs:
            if out and out[-1][1] is f and out[-1][2] == dy:
                out[-1] = (out[-1][0] + t, f, dy)
            else:
                out.append((t, f, dy))
        return out

    def sample(self, kind):
        """(region uint8, box (x0, y0, x1, y1) in it, label, kind)."""
        for _ in range(5):
            ink, lab = self._render(kind)
            b = self._ink_box(ink)
            if b is not None:
                break
        else:
            return None
        x0, y0, x1, y1 = b
        txt = ink[y0:y1, x0:x1]
        th, tw = txt.shape
        bh = y1 - y0
        half = int(max(0.8 * bh, 1.6 * S) + 0.5 * S)
        mx = int(1.5 * S)
        Hh, Ww = 2 * half, tw + 2 * mx
        bg = self.rng.choice(self.bgs)
        if bg.shape[0] < Hh or bg.shape[1] < Ww or self.rng.random() < 0.1:
            reg = np.full((Hh, Ww), 255, np.uint8)
            if bg.shape[0] >= Hh and bg.shape[1] >= Ww:
                pass
        else:
            mid = (bg.shape[0] - Hh) // 2
            oy = (min(max(0, mid + self.rng.randint(-4, 4)), bg.shape[0] - Hh) if self.rng.random() < 0.8
                  else self.rng.randint(0, bg.shape[0] - Hh))
            ox = self.rng.randint(0, bg.shape[1] - Ww)
            reg = bg[oy:oy + Hh, ox:ox + Ww].copy()
        ty = half - th // 2 + self.rng.randint(-2, 2)
        ty = min(max(0, ty), Hh - th)
        reg[ty:ty + th, mx:mx + tw] = np.minimum(reg[ty:ty + th, mx:mx + tw], txt)
        return reg, (mx, ty, mx + tw, ty + th), lab, kind
