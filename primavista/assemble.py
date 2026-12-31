"""From detections to music: staves, barlines, clefs/keys/times, chords
(heads + stems + beams/flags + dots + accidentals), rests, ties, tuplets,
graces, ottavas, voices -- then each measure is timed by rhythm.solve.

    assemble(dets, state=None) -> (model.SystemResult, info)

Everything is measured in the image's pixels; `il` is the staff interline.
Pitches are SOUNDING pitches (ottava applied).
"""
from __future__ import annotations

import copy
import math
from fractions import Fraction as F

import numpy as np
import cv2

from . import costs as _costs, rhythm, staff as staffmod
from .model import (Cand, Event, Measure, Note, SystemResult, TupletHint, TYPE_DUR, STEPS, TYPES,
                    type_of_beams)

# ----------------------------------------------------------------------------- constants
CLEF_OF = {"clef_G": ("G", 2, 0), "clef_F": ("F", 4, 0), "clef_C": ("C", 3, 0), "clef_G8vb": ("G", 2, -1),
           "clef_G8va": ("G", 2, 1), "clef_F8vb": ("F", 4, -1), "clef_perc": ("G", 2, 0)}
# the clefs a staff's key signature may show it has instead of the one read
# (treble, bass, alto, tenor: their key signatures stand a step apart)
KEY_CLEFS = (("G", 2, 0), ("F", 4, 0), ("C", 3, 0), ("C", 4, 0))
# diatonic index (C0 = 0) of the bottom staff line for a clef
_BOTTOM = {("G", 2): 4 * 7 + 2, ("F", 4): 2 * 7 + 4, ("C", 3): 3 * 7 + 3, ("C", 4): 3 * 7 + 1,
           ("C", 1): 4 * 7 + 0, ("C", 2): 3 * 7 + 5, ("F", 3): 2 * 7 + 6, ("G", 1): 4 * 7 + 4}
ACC_ALTER = {"acc_sharp": 1, "acc_flat": -1, "acc_natural": 0, "acc_double_sharp": 2, "acc_double_flat": -2}
ACC_XML = {"acc_sharp": "sharp", "acc_flat": "flat", "acc_natural": "natural",
           "acc_double_sharp": "double-sharp", "acc_double_flat": "flat-flat"}
# y of the accidental's reference point (its staff step) relative to the box centre, in box heights
ACC_YREF = {"acc_sharp": 0.0, "acc_natural": 0.0, "acc_double_sharp": 0.0, "acc_flat": 0.22, "acc_double_flat": 0.22}
ACC_H = {"acc_sharp": 2.7, "acc_natural": 2.7, "acc_flat": 2.4, "acc_double_flat": 2.4, "acc_double_sharp": 1.0}
SHARP_STEPS_T = [8, 5, 9, 6, 3, 7, 4]       # treble staff steps of the key-signature sharps (F C G D A E B)
FLAT_STEPS_T = [4, 7, 3, 6, 2, 5, 1]        # B E A D G C F
REST_TYPE = {"rest_whole": "whole", "rest_half": "half", "rest_quarter": "quarter", "rest_8th": "eighth",
             "rest_16th": "16th", "rest_32nd": "32nd", "rest_64th": "64th", "rest_multi": "whole"}
FLAG_N = {"flag_8th": 1, "flag_16th": 2, "flag_32nd": 3, "flag_64th": 4}
READ_OVER_CLASS = 0.95
TUPLET_N = {"tuplet_2": 2, "tuplet_3": 3, "tuplet_4": 4, "tuplet_5": 5, "tuplet_6": 6, "tuplet_7": 7,
            "tuplet_9": 9}
# A tuplet number the network was unsure of (Detections.weak, see
# reader.WEAK_TUPLET) counts where the text reader reads the same number in
# its box with at least WEAK_CONF, the number is one of WEAK_NUMBERS (not a 2
# or 4: fingers and letters read as those), and the box is clear: little ink
# (not inside a beam), no other symbol, text or notehead over it. It must
# then sit over a beam group whose length it divides.
WEAK_NUMBERS = (3, 5, 6, 7, 9)
WEAK_CONF = 0.9
OTTAVA = {"ottava_8va": 1, "ottava_8vb": -1, "ottava_15ma": 2, "ottava_15mb": -2}


def triplet_ratio(es):
    """(actual, normal) a beam group read as one triplet-family tuplet is
    written with: six equal values (a rest among them) under one unmarked
    tuplet are a sextuplet, 6:4, as engravers write them; any other group
    3:2. The timing is the same, only the notation differs. PDMX (10,000
    random scores, deduplicated, no licence conflict, OpenScore Lieder
    left out): of the beam groups of six equal values all in tuplets with
    no number shown, 410 are one 6:4 tuplet, 20 two 3:2 triplets and none
    one 3:2; of the unmarked tuplets over six equal values (rests
    counted), 514 are 6:4 and 1 is 3:2."""
    ws = [e.cands[0].written for e in es if e.cands]
    if len(ws) == 6 and len(set(ws)) == 1:
        return (6, 4)
    return (3, 2)


# A tuplet printed once and then left unmarked (simile) is one decision for
# the passage, not one per group: beam groups of one shape share the cost of
# an unmarked tuplet over the system, and a shape printed with its number in
# this system or the ones before (state "tuplet_shapes", until a time
# signature changes the meter) counts as SIMILE_PRINTED groups more; one the
# systems before read as a tuplet unprinted, as many as they read so
# (Assembler._simile_prep). TUPLET_CARRY: shapes carried at most.
SIMILE_PRINTED = 8
TUPLET_CARRY = 12


def group_shape(es):
    """A beam group's shape: its events' kinds and written values, left to right."""
    return tuple((e.kind, e.cands[0].written if e.cands else None) for e in sorted(es, key=lambda e: e.x))


def _shape_key(sh):
    return [[k, str(w)] for k, w in sh]


def _shape_of_key(key):
    return tuple((k, F(w) if w not in (None, "None") else None) for k, w in key)


# (hand values; the weights in force are costs.weights()["overfull"], ["split"])
C_OVERFULL = 15.0     # a bar that only reads longer than its time signature
C_SPLIT = 1.0         # reading a one-voice-looking staff as two voices
N_SOLS = 8            # readings the solver returns per bar (the best first)
# search work (rhythm.solve's count, ~0.25 s of one core per 150k) after which
# a bar tries no more voice readings (splits, flipped guesses): one time budget
# shared by its attempts. Bench: 1 bar in 366 goes past it
BAR_WORK = 600_000
N_READINGS = 3        # alternative readings kept per bar that SOUND different from the best
# a chord's stem run on to a stemless head RUNON_LONG interlines or more beyond
# its head end needs ink along the gap on RUNON_INK of the rows
# (Assembler._stems_to_free_heads)
RUNON_LONG = 2.5
RUNON_INK = 0.2
# two stem pieces of one direction in one column, a gap of at most JOIN_GAP
# interlines between one's head end and the other's free end, are one
# chord's stem where the column's heads cover the gap or ink runs along
# JOIN_INK of its rows (Assembler._join_split_stems)
JOIN_GAP = 1.6
JOIN_INK = 0.5
# time signatures: a digit the net is less sure of than TS_SURE leaves the
# meter to the notes; one seen at TS_SEEN marks that a time signature is
# printed there at all (fonts the net knows read 0.9+; a jazz font's 6 read
# as a 9 at 0.67, its 7 at 0.2)
TS_SURE = 0.75
TS_SEEN = 0.3
TS_WEAK = 0.15
# changing meter at a bar (_settle_meters, once time signatures go unread):
# to one the piece used before or a new one, where a time signature is seen
# and where none is
P_SEEN_KNOWN, P_SEEN_NEW = 0.5, 2.0
P_HIDDEN_KNOWN, P_HIDDEN_NEW = 3.0, 10.0
P_PRINTED_SAME = 1.0   # keeping the meter where a time signature is printed (it marks a change)
# a key signature on a staff whose clef went unread starts after the clef's
# room: up to this many spaces after the staff's start
KEY_REACH_NO_CLEF = 7.5
# a meter no time signature shows (a page from the middle of a piece): the
# cost of each bar length before the bars' evidence, about 2 ln(p_max / p)
# with p how often pieces are in it (OpenScore Lieder and PDMX: 4/4 and 2/2
# 47%, 3/4 and 6/8 29%, 2/4 13%, 6/4, 3/2 and 12/8 4%, 3/8 3%, 9/8 2%, 4/2 1%,
# 5/4 0.3%, 5/8 and 7/8 0.1%). Lengths in quarters; 3 and 6 are simple or
# compound by the beaming (_meter_for)
METER_PRIOR = {F(4): 0.0, F(3): 1.0, F(2): 2.5, F(6): 5.2, F(3, 2): 5.8, F(9, 2): 6.6, F(8): 7.4,
               F(5): 10.0, F(5, 2): 12.0, F(7, 2): 12.0}
# the same by the system's beaming (Assembler._beam_counts): more beam groups
# a compound beat long (3/2 quarters: three eighths, six 16ths) than a simple
# one (1 or 2 quarters), or fewer. From 4-bar stretches of the same sources,
# their beam groups' note values as printed (groups with a tuplet number or
# bracket left out): compound-beamed, 3/4|6/8 68%, 9/8 8%, 4/4 9%, 12/8|6/4 7%,
# 3/8 8%; simple-beamed, 4/4 54%, 3/4 22%, 2/4 21%, 6/4 2%. With no beam
# groups or as many of each, METER_PRIOR
METER_PRIOR_BEAMED = {
    "compound": {F(3): 0.0, F(4): 4.1, F(9, 2): 4.2, F(3, 2): 4.3, F(6): 4.7, F(2): 8.4, F(5): 11.6,
                 F(8): 13.0, F(5, 2): 14.0, F(7, 2): 14.0},
    "simple": {F(4): 0.0, F(3): 1.8, F(2): 1.9, F(6): 7.0, F(3, 2): 8.3, F(8): 9.2, F(9, 2): 9.8,
               F(5): 11.2, F(5, 2): 14.0, F(7, 2): 14.0}}


def _bar_state(m):
    """What solving a bar changes: the bar's fields, its events' (all it had
    and any the solver made) and their notes'; _bar_restore puts it back."""
    def own(o):
        return {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v)
                for k, v in o.__dict__.items()}
    evs = list({id(e): e for e in list(m.all_events) + list(m.events)}.values())
    return own(m), [(e, own(e), [(nt, own(nt)) for nt in e.notes]) for e in evs]


def _bar_restore(m, state):
    md, evs = state
    m.__dict__.clear()
    m.__dict__.update(md)
    for e, ed, notes in evs:
        e.__dict__.clear()
        e.__dict__.update(ed)
        for nt, nd in notes:
            nt.__dict__.clear()
            nt.__dict__.update(nd)


def meter_prior(b3, b2):
    """The cost of each bar length before the bars' evidence, given b3 beam
    groups a compound beat long and b2 a simple one's."""
    return METER_PRIOR_BEAMED["compound"] if b3 > b2 else METER_PRIOR_BEAMED["simple"] if b2 > b3 else METER_PRIOR


METER_EXACT = 2         # likeliest candidates solved bar by bar per system (the rest estimated from free lengths)
METER_BAR_CAP = C_OVERFULL  # what a bar misread whatever the meter costs: none costs more in any meter
METER_SETTLE = 30.0     # a lead this large over the next meter settles it: later systems take it as known
TS_CAND_MISS = 6.0      # a meter no reading of a seen time signature's unread digits gives (a short bar's cost)


def meter_for(L, compound=False):
    """The time signature of bars L quarters long (compound: beamed in threes)."""
    L = F(L)
    if L in (3, 6):
        return (int(2 * L), 8) if compound else (int(L), 4)
    if L == 8:
        return (4, 2)
    if L.denominator == 2:
        return (int(2 * L), 8)
    return (int(L), 4)


def pooled_meter(state):
    """The meter the evidence pooled in `state` ("meter_pool": [[num, den, cost]]
    per bar length, "meter_beam": beam groups in threes and in twos/fours)
    favours with the prior: ((num, den), lead over the next one), or (None, 0)."""
    pool = {F(a, b): c for a, b, c in (state.get("meter_pool") or [])}
    if not pool:
        return None, 0.0
    b3, b2 = (state.get("meter_beam") or (0, 0))[:2]
    prior = meter_prior(b3, b2)
    tot = sorted((pool.get(L, 0.0) + prior[L], L) for L in METER_PRIOR)
    lead = tot[1][0] - tot[0][0] if len(tot) > 1 else 1e9
    return meter_for(tot[0][1], b3 > b2), lead

# the first accidental of a key signature after the system's opening clef:
# up to this many spaces after the clef's box (scanned engravings leave up to
# ~2 spaces; 1.6 lost the key of whole OLiMPiC pieces)
KEY_REACH_CLEF = 2.4

HEAD_KIND = {"notehead_black": "black", "notehead_small_black": "black", "notehead_half": "half",
             "notehead_small_half": "half", "notehead_whole": "whole", "notehead_small_whole": "whole",
             "notehead_breve": "breve"}

# Grace and cue heads are drawn at 60-75 % of their engraving's own
# noteheads (engravers' convention; our renders go to 85 %). The network
# tells them apart by size for the staff spacing, so in an engraving whose
# every notehead is small for its spacing it calls many ordinary heads small,
# often below the score floor (HEAD_SCORE) too. A "small" head that is not
# clearly smaller than the system's ordinary heads of its shape is an
# ordinary head: SMALL_AS_NORMAL is the size ratio (box side, geometric mean)
# from which it counts as one, measured against the median of at least
# SMALL_REF_HEADS ordinary heads. Set on generated pages only (graces, cue
# passages, every head drawn at 0.7-1.0 of the font's size): of 1,153 grace
# and cue heads one comes above 0.88 of its system's ordinary heads; of 1,444
# ordinary heads called small on pages drawn at 0.8, two come below 0.9.
HEAD_SCORE = 0.3
SMALL_AS_NORMAL = 0.9
SMALL_REF_HEADS = 4


# A faint head whose box overlaps a kept head's (centres closer than
# FAINT_OVERLAP of their half-sizes added, both ways) is a second, shifted
# reading of that head (seen beside graces), not a head of its own: no two
# noteheads overlap that much. Set on generated pages: it takes 2 of 4 faint
# heads on the page bench (both beside a grace), none of 1,476 ordinary heads
# called small on generated photos and curled pages.
FAINT_OVERLAP = 0.7


def _same_place(a, b, il):
    return abs(a.x - b.x) < 0.35 * il and abs(a.y - b.y) < 0.3 * il


def _overlap(a, b):
    return (abs(a.x - b.x) < FAINT_OVERLAP * (a.g.w + b.g.w) / 2
            and abs(a.y - b.y) < FAINT_OVERLAP * (a.g.h + b.g.h) / 2)


def small_heads_as_normal(heads, faint=(), il=1.0):
    """(the heads of `heads` (Head) the network called small that are as big
    as the system's ordinary heads, the heads of `faint` (small heads below
    HEAD_SCORE) as big as them that stand where no head of `heads` stands
    and overlap none): both are ordinary heads (see SMALL_AS_NORMAL). Black
    and half heads are compared with each other, whole heads with whole
    heads."""
    out, admit = [], []
    for group in (("black", "half"), ("whole",)):
        normal = [math.sqrt(h.g.w * h.g.h) for h in heads if not h.small and h.kind in group]
        if len(normal) < SMALL_REF_HEADS:
            continue
        ref = float(np.median(normal))

        def big(h):
            return h.small and h.kind in group and math.sqrt(h.g.w * h.g.h) >= SMALL_AS_NORMAL * ref

        out += [h for h in heads if big(h)]
        for h in sorted(faint, key=lambda h: -h.g.score):
            if big(h) and not any(_same_place(h, o, il) or _overlap(h, o) for o in heads + admit):
                admit.append(h)
    return out, admit


def _alt_probs(glyphs, kinds):
    """{kind: the likeliest calibrated probability, over the glyphs, that the
    glyph is of that kind instead} from the network's class alternatives
    (detections.from_net); {} for other sources."""
    out = {}
    for g in glyphs:
        for a in ((g.flags or {}).get("alts") or []):
            k = kinds.get(a[0])
            if k is not None:
                p = float(a[2] if len(a) > 2 else a[1])
                out[k] = max(out.get(k, 0.0), p)
    return out


def _nll(p, floor=0.01):
    """-log p, p floored (an alternative the network did not list: floor)."""
    return float(-math.log(max(floor, p if p is not None else 0.0)))



def bottom_diatonic(clef):
    sign, line, octv = clef
    return _BOTTOM.get((sign, line), _BOTTOM[("G", 2)]) + 7 * (octv or 0)


def key_alter(step_letter, fifths):
    if fifths > 0 and step_letter in "FCGDAEB"[:fifths]:
        return 1
    if fifths < 0 and step_letter in "BEADGCF"[:-fifths]:
        return -1
    return 0


def standard_ratio(n, compound=False):
    """(actual, normal) of a tuplet printed with number n."""
    if n == 2:
        return (2, 3)
    if n == 3:
        return (3, 2)
    if n == 4:
        return (4, 3) if compound else (4, 4)
    if n in (5, 6, 7):
        return (n, 4)
    if n == 9:
        return (9, 8)
    if n in (10, 11, 12, 13, 14, 15):
        return (n, 8)
    p = 1
    while p * 2 < n:
        p *= 2
    return (n, p)


def tuplet_options(n, compound=False):
    """[(actual, normal, cost)] a tuplet printed with number n may mean, the
    usual one first. A 4 is four in the time of three (of six in a slow
    compound beat); it is 4:4 only as a bare grouping mark."""
    a, b = standard_ratio(n, compound)
    if n == 4:
        return [(4, 3, 0.0), (4, 6, 1.5), (4, 4, 2.0)]
    out = [(a, b, 0.0)]
    if n in (5, 7):
        out += [(n, 8 if n == 7 else 6, 1.0), (n, 6 if n == 7 else 3, 1.5)]
    elif n == 6:
        out += [(6, 8, 1.5)]
    elif n == 2:
        out += [(2, 1, 2.0)]
    return out


# ----------------------------------------------------------------------------- small geometry
class Stem:
    __slots__ = ("x", "y0", "y1", "heads", "dir", "beam", "beams", "flags", "small", "id", "w", "flag_score", "stack")

    def __init__(self, x, y0, y1, w=1.0, sid=0):
        self.x, self.y0, self.y1, self.w = float(x), float(y0), float(y1), float(w)
        self.heads = []
        self.dir = None
        self.beam = None
        self.beams = 0
        self.flags = 0
        self.small = False
        self.id = sid
        self.flag_score = 0.0
        self.stack = None      # (y_min, y_max) of the beams stacked on its end

    @property
    def length(self):
        return self.y1 - self.y0

    def end_y(self):
        return self.y0 if self.dir == "up" else self.y1

    def __repr__(self):
        return f"<stem x={self.x:.1f} {self.y0:.0f}-{self.y1:.0f} {self.dir} b={self.beams} f={self.flags}>"


class Head:
    __slots__ = ("g", "kind", "small", "staff", "step", "stems", "acc", "dots", "note", "x", "y", "x0", "x1",
                 "tie_to", "tie_from", "chord", "id", "stepf", "dot_score")

    def __init__(self, g, kind, small, hid):
        self.g = g
        self.kind = kind          # black | half | whole | breve
        self.small = small
        self.staff = None
        self.step = None
        self.stepf = None
        self.stems = []
        self.acc = None
        self.dots = 0
        self.note = None
        self.x, self.y = g.cx, g.cy
        self.x0, self.x1 = g.x0, g.x1
        self.tie_to = None
        self.tie_from = None
        self.chord = None
        self.id = hid
        self.dot_score = 0.0

    def __repr__(self):
        return f"<head {self.kind} s{self.staff} step={self.step} x={self.x:.0f} y={self.y:.0f}>"


def pitch_conf(psrc, f):
    """A note's pitch confidence from its features (see Assembler._pitch_conf):
    a logistic fitted on the network's readings of the degraded bench systems
    (video + scan, 13k notes; train/eval_assembly.py prints its calibration).
    The bar's confidence weighs most: where the bar reads badly, heads are
    misplaced or misread; then a doubtful clef, then a printed accidental.
    (The head's own score says nothing more once those are known.)"""
    z = (5.487 - 0.481 * (psrc == "acc") - 0.812 * (1.0 - f["clef"])
         - 0.931 * (f["bar"] < 0.5) - 3.375 * (1.0 - f["bar"]))
    return float(1.0 / (1.0 + math.exp(-z)))


def _outside_system(y0, y1, top, bottom, il):
    """A barline piece wholly outside the system, more than a space of paper between: the
    barline of another staff the image caught (the foot of a voice staff above a piano
    system), not a piece of this system's. Merged with the barline below it at the same x
    it would run past the staves and be rejected, and the system would lose its bars."""
    return y1 < top - il or y0 > bottom + il


def _components(mask, min_area=2):
    """Connected components of a binary mask: list of (x0, y0, w, h, area, label) and the label image."""
    m = mask.astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= min_area:
            out.append((int(x), int(y), int(w), int(h), int(a), i))
    return out, lab


def _stem_majority(dirs):
    """The stem direction most of dirs have; None if none or a tie."""
    up, down = dirs.count("up"), dirs.count("down")
    return "up" if up > down else "down" if down > up else None


# ----------------------------------------------------------------------------- the assembler

class Assembler:
    def __init__(self, dets, system=None, state=None, opts=None):
        self.d = dets
        self.img = dets.image
        self.H, self.W = self.img.shape[:2]
        self.opts = dict(opts or {})
        if system is None:
            system = staffmod.find_staves(self.img, dets.mask("staff_line"))
        self.sys = system
        self.il = system.interline if system.staves else 20.0
        self.state = dict(state or {})
        self.log = []
        self._ts_tuplet_ids = set()     # tuplet glyphs read as time digits
        self._num_reads = {}            # id(glyph) -> (number, confidence): text.read_numbers
        self.tuplet_read = set()        # tuplet-number glyphs whose number the text reader read
        self.tuplet_digit_ids = set()   # "fingering" boxes taken as tuplet numbers
        self.notes_info = []

    # ------------------------------------------------------------------ helpers
    def staff_of(self, x, y):
        return self.sys.staff_of_y(x, y)

    def bin(self, name, thr=0.5):
        return self.d.binary(name, thr)

    def glyphs(self, *prefixes, min_score=0.0):
        return [g for g in self.d.glyphs if g.cls.startswith(prefixes) and g.score >= min_score]

    # ------------------------------------------------------------------ run
    def run(self):
        st = self.sys.staves
        res = SystemResult(n_staves=len(st), interline=self.il)
        if not st:
            res.log.append("no staves found")
            return res
        self.n = len(st)
        self._braced = None              # (_one_instrument)
        self.cut_rows = self._band_cuts()
        self._barlines()
        self._stems()
        self._heads()
        self._clefs_keys_times()
        self._attach_heads_to_stems()
        self._weak_heads_on_bare_stems()
        self._stems_to_free_heads()
        self._stems_under_beams()
        self.cut_rows = sorted(set(self.cut_rows) | set(self._stem_cliffs()))
        self._beams()
        self._flags()
        self._dots()
        self._accidentals()
        self._rests()
        self._ties()
        self._ottavas()
        self._chords()
        self._tuplets()
        self._measures(res)
        return res

    # ------------------------------------------------------------------ barlines
    def _barlines(self):
        il = self.il
        thin, thick = self.bin("barline_thin"), self.bin("barline_thick")
        st = self.sys.staves
        top_all = min(s.top for s in st)
        bot_all = max(s.bottom for s in st)
        lines = []
        for m, kind in ((thin, "thin"), (thick, "thick")):
            if m is None:
                continue
            comps, lab = _components(m, 4)
            for x, y, w, h, a, i in comps:
                if h < 2.5 * il:
                    continue
                cols = np.nonzero((lab[y:y + h, x:x + w] == i).any(0))[0]
                xc = x + float(cols.mean()) + 0.5 if len(cols) else x + w / 2
                if _outside_system(y, y + h, top_all, bot_all, il):
                    continue
                lines.append({"x": xc, "y0": y, "y1": y + h, "w": float(len(cols)), "kind": kind})
        # merge pieces of one line (a broken mask): same x, stacked
        lines.sort(key=lambda b: (round(b["x"] / (0.3 * il)), b["y0"]))
        merged = []
        for b in sorted(lines, key=lambda b: b["x"]):
            for m in merged:
                if abs(m["x"] - b["x"]) <= 0.3 * il and m["kind"] == b["kind"]:
                    m["y0"], m["y1"] = min(m["y0"], b["y0"]), max(m["y1"], b["y1"])
                    m["w"] = max(m["w"], b["w"])
                    break
            else:
                merged.append(dict(b))
        good = []
        for b in merged:
            # covers every staff it crosses from its top line to its bottom line
            covered = []
            for s in st:
                t, bo = s.top_at(b["x"]), s.bottom_at(b["x"])
                if b["y0"] <= t + 0.5 * il and b["y1"] >= bo - 0.5 * il:
                    covered.append(s.index)
            if not covered:
                continue
            # cursor ghosts run far past the system
            if b["y0"] < top_all - 1.5 * il or b["y1"] > bot_all + 1.5 * il:
                self.log.append(f"barline at x={b['x']:.0f} rejected (runs past the staves)")
                continue
            if len(covered) < self.n and self.n > 1:
                # a barline drawn on one staff only (cut-off system / vocal style): accept if
                # the other staves have one too at this x (handled by grouping) else keep
                pass
            b["staves"] = covered
            good.append(b)
        # group lines close together (double, final, repeat)
        good.sort(key=lambda b: b["x"])
        groups = []
        for b in good:
            if groups and b["x"] - groups[-1][-1]["x"] <= 1.3 * il:
                groups[-1].append(b)
            else:
                groups.append([b])
        bars = []
        for gr in groups:
            kinds = [b["kind"] for b in gr]
            x0, x1 = gr[0]["x"] - gr[0]["w"] / 2, gr[-1]["x"] + gr[-1]["w"] / 2
            if kinds == ["thin"]:
                style = "regular"
            elif kinds == ["thick"]:
                style = "heavy"
            elif kinds == ["thin", "thin"]:
                style = "light-light"
            elif kinds == ["thin", "thick"]:
                style = "light-heavy"
            elif kinds == ["thick", "thin"]:
                style = "heavy-light"
            elif kinds == ["thick", "thick"]:
                style = "heavy-heavy"
            else:
                style = "light-heavy" if kinds[-1] == "thick" else "heavy-light" if kinds[0] == "thick" else "regular"
            bars.append({"x": (x0 + x1) / 2, "x0": x0, "x1": x1, "style": style, "lines": gr,
                         "staves": sorted({s for b in gr for s in b["staves"]}),
                         "rep_left": False, "rep_right": False})
        # repeat dots
        for g in self.glyphs("repeat_dots", min_score=0.3):
            for b in bars:
                if b["x0"] - 1.6 * il <= g.cx < b["x0"]:
                    b["rep_left"] = True       # dots before the barline: end of a repeat
                elif b["x1"] < g.cx <= b["x1"] + 1.6 * il:
                    b["rep_right"] = True      # dots after: start of a repeat
        self.bars = bars

    # ------------------------------------------------------------------ stems
    def _stems(self):
        il = self.il
        m = self.bin("stem")
        stems = []
        if m is not None:
            comps, lab = _components(m, 3)
            raw = []
            for x, y, w, h, a, i in comps:
                if h < 0.7 * il:
                    continue
                sub = lab[y:y + h, x:x + w] == i
                if w <= 0.5 * il:
                    cols = np.nonzero(sub.any(0))[0]
                    xs = (np.nonzero(sub)[1]).astype(np.float32)
                    raw.append([x + float(xs.mean()) + 0.5, y, y + h, float(len(cols))])
                else:   # several stems merged: split by column runs
                    prof = sub.sum(0)
                    on = prof >= 0.5 * h
                    c = 0
                    while c < w:
                        if on[c]:
                            a0 = c
                            while c < w and on[c]:
                                c += 1
                            rows = np.nonzero(sub[:, a0:c].any(1))[0]
                            raw.append([x + (a0 + c) / 2.0, y + rows.min(), y + rows.max() + 1, float(c - a0)])
                        else:
                            c += 1
            # join pieces of one stem (holes in the mask), never across a beam:
            # two stems meeting at a beam from both sides (cross-staff, or a
            # stem of the other staff right below) are two stems
            beam = self.bin("beam")
            H, W = m.shape

            def beam_between(xc, ya, yb):
                if beam is None or yb - ya < 2:
                    return False
                x0, x1 = int(max(0, xc - 0.3 * il)), int(min(W, xc + 0.3 * il + 1))
                y0, y1 = int(max(0, ya - 0.25 * il)), int(min(H, yb + 0.25 * il + 1))
                return bool(beam[y0:y1, x0:x1].any())

            raw.sort(key=lambda r: (r[0], r[1]))
            for r in raw:
                for s in stems:
                    if abs(s[0] - r[0]) <= 0.2 * il and (r[1] - s[2] <= 0.6 * il and s[1] - r[2] <= 0.6 * il)                             and not beam_between(r[0], min(s[2], r[2]), max(s[1], r[1])):
                        s[1], s[2] = min(s[1], r[1]), max(s[2], r[2])
                        break
                else:
                    stems.append(list(r))
        self.stems = [Stem(x, y0, y1, w, k) for k, (x, y0, y1, w) in enumerate(stems) if y1 - y0 >= 1.0 * il]

    # ------------------------------------------------------------------ heads
    def _heads(self):
        heads, faint = [], []
        k = 0
        for g in self.d.glyphs:
            if not g.cls.startswith("notehead_"):
                continue
            small = g.cls.startswith("notehead_small")
            if g.score < HEAD_SCORE:
                if small:
                    faint.append(g)
                continue
            kind = g.cls.split("_")[-1]
            if kind == "x":
                kind = "black"
            heads.append(Head(g, kind, small, k))
            k += 1
        # suppress duplicates (same place, same size)
        heads.sort(key=lambda h: -h.g.score)
        keep = []
        for h in heads:
            if any(_same_place(h, o, self.il) for o in keep):
                continue
            keep.append(h)
        faint = [Head(g, g.cls.split("_")[-1], True, k + i) for i, g in enumerate(faint)]
        big, admit = small_heads_as_normal(keep, faint, self.il)
        for h in big + admit:
            h.small = False
        self.heads = sorted(keep + admit, key=lambda h: (h.x, h.y))
        ledger = self.bin("ledger_line")
        for h in self.heads:
            self._head_staff(h, ledger)
        # a head sliced by the chunk's band edge (beyond the staves) whose
        # ledger lines do not run on from the staff is a note of the
        # neighbouring system cut off there (a high note of this system,
        # sliced by a tight crop, has its ledger lines: one may be missed)
        if self.sys.staves and self.cut_rows:
            top, bot = self.sys.staves[0].top, self.sys.staves[-1].bottom
            keep = []
            for h in self.heads:
                g = h.g
                if any((c < top and g.y0 <= c + 2) or (c > bot and g.y1 >= c - 2) for c in self.cut_rows):
                    found, need = self._ledger_count(ledger, h, self.sys.staves[h.staff], h.step)
                    if found < need - 1:
                        continue
                keep.append(h)
            self.heads = keep
        if ledger is not None:
            # a head two or more ledger lines off its staff with none drawn is
            # no note of it (the little notes of a tempo or swing marking)
            keep = []
            il = self.il
            for h in self.heads:
                s = self.sys.staves[h.staff]
                found, need = self._ledger_count(ledger, h, s, h.step)
                if need >= 2 and found == 0:
                    # (no ledger line anywhere between the staff and the head)
                    ya, yb = (s.bottom_at(h.x), h.y) if h.step < 0 else (h.y, s.top_at(h.x))
                    x0, x1 = int(max(0, h.x - 0.8 * il)), int(min(self.W, h.x + 0.8 * il))
                    y0, y1 = int(max(0, ya + 0.4 * il)), int(min(self.H, yb - 0.2 * il))
                    if not (y1 > y0 and x1 > x0 and (ledger[y0:y1, x0:x1].sum(1) >= 0.3 * (x1 - x0)).any()):
                        continue
                keep.append(h)
            self.heads = keep

    def _ledger_count(self, ledger, h, s, steps):
        """How many of the ledger lines expected for a head at `steps` of staff s are drawn."""
        if ledger is None:
            return 0, 0
        il = self.il
        need = []
        if steps <= -2:
            need = list(range(-2, steps - 1, -2))
        elif steps >= 10:
            need = list(range(10, steps + 1, 2))
        found = 0
        x0, x1 = int(max(0, h.x - 0.8 * il)), int(min(self.W, h.x + 0.8 * il))
        for st in need:
            y = s.y_of_step(h.x, st)
            y0, y1 = int(max(0, y - 0.2 * il)), int(min(self.H, y + 0.2 * il + 1))
            if y1 > y0 and x1 > x0 and ledger[y0:y1, x0:x1].any(0).mean() > 0.3:
                found += 1
        return found, len(need)

    def _head_staff(self, h, ledger):
        st = self.sys.staves
        il = self.il
        cands = []
        for s in st:
            sf = s.step_f(h.x, h.y)
            cands.append((s, sf))
        # inside a staff (or just outside, no ledger line needed): that staff
        for s, sf in cands:
            if -1.6 <= sf <= 9.6:
                h.staff, h.stepf, h.step = s.index, sf, self._ledger_step(h, s, sf, ledger)
                return
        # between / outside staves: ledger lines decide
        best = None
        for s, sf in cands:
            stp = int(round(sf))
            found, need = self._ledger_count(ledger, h, s, stp)
            dist = abs(sf - 4) / 2 * il
            score = (found - need) * 3 - (need - found == need and need > 0) * 2 - dist / (10 * il)
            if abs(sf) > 30:
                continue
            if best is None or score > best[0]:
                best = (score, s, sf)
        if best is None:
            s, sf = min(cands, key=lambda c: abs(c[1] - 4))
        else:
            _, s, sf = best
        h.staff, h.stepf, h.step = s.index, sf, self._ledger_step(h, s, sf, ledger)

    def _ledger_step(self, h, s, sf, ledger):
        """The step of a head beyond its staff counted on its ledger lines:
        on the k-th line from the staff (or hanging past it), not by the
        staff's spacing carried on (a scan's ledger lines run a little wider
        or narrower than its staff lines, and a head two lines out lands
        half a step off). The lines are first found in the ink beside the
        head (_ledger_ink): when they are evenly spaced, as ledger lines
        are, the count decides whatever the staff's spacing guessed (an
        edition's ledger lines may run 1.4 spaces apart). Else the
        ledger_line mask's lines, kept only within a step of the spacing's
        guess. Regression: OLiMPiC dev, C4 on its ledger line read as B3,
        G1 as F1; B3 and G3 hanging under ledger lines 1.4 spaces apart
        read as A3 and E3."""
        st = int(round(sf))
        if -1.4 <= sf <= 9.4:
            return st
        ink = self._ledger_ink_step(h, s, sf)
        if ink is not None:
            return ink
        if ledger is None:
            return st
        il = self.il
        H, W = ledger.shape[:2]
        x0, x1 = int(max(0, h.x0 - 0.3 * il)), int(min(W, h.x1 + 0.3 * il))
        below = sf < 4
        edge = s.bottom_at(h.x) if below else s.top_at(h.x)
        ya, yb = (edge + 0.5 * il, h.y + 0.9 * il) if below else (h.y - 0.9 * il, edge - 0.5 * il)
        ya, yb = int(max(0, ya)), int(min(H, yb))
        if x1 - x0 < 3 or yb - ya < 2:
            return st
        rows = ledger[ya:yb, x0:x1].mean(1) > 0.5
        lines, run = [], []
        for i, r in enumerate(rows):
            if r:
                run.append(ya + i)
            elif run:
                lines.append(sum(run) / len(run))
                run = []
        if run:
            lines.append(sum(run) / len(run))
        if not lines:
            return st
        # from the staff outward
        lines.sort(key=lambda y: (y if below else -y))
        sign = -1 if below else 1
        base = 0 if below else 8
        on = [k for k, y in enumerate(lines) if abs(y - h.y) <= 0.3 * il]
        if on:
            new = base + sign * 2 * (on[0] + 1)
        else:
            n = sum(1 for y in lines if (y < h.y if below else y > h.y))
            gap = abs(h.y - lines[n - 1]) if n else abs(h.y - edge)
            if gap > 0.85 * il:
                return st
            new = base + sign * (2 * n + 1)
        return new if abs(new - sf) <= 1.0 else st

    def _ledger_ink(self, h, s, below):
        """The ledger lines of head h beyond staff s (below or above it),
        from the ink: rows dark on both sides of the head, in the quarter
        space just past its box (a ledger line runs on past its head, often
        by only a fifth of a space; a stem darkens one side only), from the
        staff outward, as distances from the staff's edge. None where that
        cannot be read: no image, the column at the image's edge, or a dark
        run thicker than a line (a beam, another head). Regression: OLiMPiC
        dev, a C6 on its second line above the staff (the line through the
        head missed, the head taken to hang past the first) read as B5."""
        img = self.img
        if img is None or img.ndim != 2:
            return None
        il = self.il
        H, W = img.shape
        edge = s.bottom_at(h.x) if below else s.top_at(h.x)
        ya, yb = (edge + 0.4 * il, h.y + 0.9 * il) if below else (h.y - 0.9 * il, edge - 0.4 * il)
        ya, yb = int(round(max(0, ya))), int(round(min(H, yb)))
        w = max(3, int(round(0.25 * il)))
        xl1, xr0 = int(round(h.x0)), int(round(h.x1))
        xl0, xr1 = xl1 - w, xr0 + w
        if yb - ya < 3 or xl0 < 0 or xr1 > W:
            return None
        dark = img[ya:yb] < 160
        rows = (dark[:, xl0:xl1].mean(1) >= 0.5) & (dark[:, xr0:xr1].mean(1) >= 0.5)
        runs, run = [], []
        for i, r in enumerate(rows):
            if r:
                run.append(ya + i)
            elif run:
                runs.append(run)
                run = []
        if run:
            runs.append(run)
        if any(len(r) > max(3, 0.4 * il) for r in runs):
            return None
        return sorted(abs(sum(r) / len(r) - edge) for r in runs)

    def _ledger_ink_step(self, h, s, sf):
        """_ledger_step from the ink: the head's step counted on its ledger
        lines when they are lines of one ledger grid (the first 0.8-1.6
        spaces from the staff, the others as far apart, within a fifth) and
        the head sits on the grid (on a line, or hanging past one by about
        half its spacing); None otherwise."""
        below = sf < 4
        d = self._ledger_ink(h, s, below)
        if not d:
            return None
        il = self.il
        g = d[0]
        if not 0.8 * il <= g <= 1.6 * il:
            return None
        if any(abs((b - a) - g) > 0.2 * g for a, b in zip(d, d[1:])):
            return None
        edge = s.bottom_at(h.x) if below else s.top_at(h.x)
        dist = abs(h.y - edge)
        sign, base = (-1, 0) if below else (1, 8)
        # (lines past the head: a lower chord note's, on the same grid)
        on = [k for k, dk in enumerate(d) if abs(dk - dist) <= 0.3 * g]
        if on:
            new = base + sign * 2 * (on[0] + 1)
        else:
            n = sum(1 for dk in d if dk < dist)
            if not n or not 0.25 * g <= dist - d[n - 1] <= 0.8 * g:
                return None
            new = base + sign * (2 * n + 1)
        grid = base + sign * 2 * dist / (d[-1] / len(d))   # its place on the lines' grid
        return new if abs(new - grid) <= 0.6 else None

    # ------------------------------------------------------------------ clefs, keys, times
    def _clefs_keys_times(self):
        self._clefs_keys_times_once()
        if self._drop_header_heads():
            self._clefs_keys_times_once()

    def _drop_header_heads(self):
        """Nothing before a system's opening key or time signature is a note:
        heads there are parts of a clef the net does not know (a jazz F
        clef's two dots read as a chord of small heads). True if any went."""
        il = self.il
        drop = set()
        for s in range(self.n):
            x_start = self.sys.staves[s].x0
            x_bar = min((b["x0"] for b in self.bars if b["x0"] > x_start + 2 * il), default=1e9)
            xs = [g.x0 for g in self.glyphs("acc_", min_score=0.35)
                  if id(g) in self.keysig_ids and self.staff_of(g.cx, g.cy) == s and g.cx < x_bar]
            xs += [x - 0.6 * il for (x, t, sym, x1, sure, c) in self.time_changes
                   if x < x_bar and (t is not None or sure is False)]
            # (the opening key or time signature starts right after the clef:
            # a time-digit look-alike further on is no header)
            if not xs or min(xs) > x_start + (KEY_REACH_NO_CLEF + 2) * il:
                continue
            x_hdr = min(xs)
            for h in self.heads:
                if h.staff == s and h.x < x_hdr:
                    drop.add(id(h))
        if not drop:
            return False
        self.heads = [h for h in self.heads if id(h) not in drop]
        return True

    def _find_first_x(self, clefs):
        """first_x: the first "musical" x of each staff, its first head or
        rest. Nothing left of the clef a staff opens with is music, and a
        rest boxed over an accidental is that accidental read twice (the
        system's key then stood "after the music" and was taken for a key
        change on one staff and dropped. Regression: OLiMPiC dev, a stray
        head in the margin; a key's sharp also read as an 8th rest)."""
        il = self.il
        st = self.sys.staves
        open_x = {}
        for s, lst in clefs.items():
            if lst and lst[0][3].x0 < st[s].x0 + 3 * il:
                open_x[s] = lst[0][3].x0
        accs = self.glyphs("acc_", min_score=0.35)

        def on_acc(g):
            area = max(1e-6, g.w * g.h)
            return any(max(0.0, min(g.x1, a.x1) - max(g.x0, a.x0)) * max(0.0, min(g.y1, a.y1) - max(g.y0, a.y0))
                       >= 0.5 * min(area, a.w * a.h) for a in accs)
        self.first_x = {}
        for h in self.heads:
            if h.x1 > open_x.get(h.staff, -1e9):
                self.first_x[h.staff] = min(self.first_x.get(h.staff, 1e9), h.x0)
        for g in self.glyphs("rest_", min_score=0.3):
            s = self.staff_of(g.cx, g.cy)
            if g.x1 > open_x.get(s, -1e9) and not on_acc(g):
                self.first_x[s] = min(self.first_x.get(s, 1e9), g.x0)

    def _clefs_keys_times_once(self):
        il = self.il
        st = self.sys.staves
        # clefs
        clefs = {s.index: [] for s in st}
        for g in self.glyphs("clef_", min_score=0.4):
            s = self.staff_of(g.cx, g.cy)
            c = CLEF_OF.get(g.cls, ("G", 2, 0))
            if c[0] == "C":
                sf = st[s].step_f(g.cx, g.cy)
                line = int(round(sf / 2)) + 1
                c = ("C", min(5, max(1, line)), 0)
            elif c[0] == "F":
                # the F clef's dots straddle line 4 (or line 3: baritone) -- the glyph centre
                # sits about half a space above it
                c = c
            clefs[s].append((g.cx, g.x0, c, g))
        for s in clefs:
            # one clef per spot: the net may see one clef as two (a C clef
            # also as an F, or twice a line apart); the one it is surest of
            keep = []
            for t in sorted(clefs[s], key=lambda t: t[0]):
                if keep and t[0] - keep[-1][0] < 1.0 * il:
                    if t[3].score > keep[-1][3].score:
                        keep[-1] = t
                else:
                    keep.append(t)
            clefs[s] = keep
        self.clef_list = clefs
        self._find_first_x(clefs)
        prev = self.state.get("clefs") or []
        prev_src = self.state.get("clef_src") or []
        self.init_clef = {}
        self.printed_clef = {}
        # where each staff's opening clef comes from: read here ("printed"),
        # kept from a clef read in an earlier system ("carried"), or guessed
        # ("default", also when carried from a guess): a later system that
        # reads the staff's clef settles a guess (reader.read_images)
        self.clef_src = {}
        for s in range(self.n):
            lst = clefs.get(s, [])
            fx = self.first_x.get(s, 1e9)
            initial = [c for c in lst if c[0] < fx]
            if initial:
                self.init_clef[s] = initial[0][2]
                self.printed_clef[s] = True
                self.clef_src[s] = "printed"
            else:
                default = ("G", 2, 0) if s == 0 and self.n > 1 else ("F", 4, 0) if s == self.n - 1 and self.n > 1 \
                    else ("G", 2, 0)
                carried = s < len(prev) and prev[s]
                self.init_clef[s] = tuple(prev[s]) if carried else default
                self.printed_clef[s] = False
                self.clef_src[s] = "default" if not carried or (s < len(prev_src) and prev_src[s] == "default") \
                    else "carried"
        # key signatures: runs of accidentals right after a clef or a barline, before notes
        self.key_changes = []      # (x, fifths)
        # one accidental read twice (two boxes on one glyph, a weaker one a
        # step off): the surer one stands for both in a key signature.
        # Regression: OLiMPiC dev, a 3-flat key cut to 2 by a second box
        accs, dup_of = [], {}
        for g in sorted(self.glyphs("acc_", min_score=0.35), key=lambda g: -g.score):
            k = next((a for a in accs if abs(a.cx - g.cx) < 0.5 * il and abs(a.cy - g.cy) < 0.75 * il), None)
            if k is None:
                accs.append(g)
            else:
                dup_of[id(g)] = k
        self._clefs_from_keys(accs)
        self.keysig_ids = set()
        self.init_key = None
        anchors = []               # (x_after, staff, kind)
        for s in range(self.n):
            for (cx, x0, c, g) in clefs.get(s, []):
                anchors.append((g.x1, s, "clef"))
        for b in self.bars:
            for s in range(self.n):
                anchors.append((b["x1"], s, "bar"))
        for s in range(self.n):
            anchors.append((st[s].x0, s, "start"))
        found = {}
        for (xa, s, kind) in sorted(anchors):
            # a clef the net did not read still takes its room before the key
            reach = KEY_REACH_NO_CLEF if kind == "start" and not self.printed_clef[s] else \
                KEY_REACH_CLEF if kind == "clef" and xa < min(self.first_x.values(), default=1e9) else 1.6
            run = self._key_run(accs, s, xa, reach)
            if run is None:
                continue
            fifths, ids, xend, nat, glyphs = run
            if not ids:
                continue
            found.setdefault(round(xa / (2 * il)), []).append((xa, s, fifths, ids, xend, nat, glyphs))
        # the system's key signature sits before its first note; a key change
        # further on is printed on every staff at a barline (and naturals
        # cancel exactly the accidentals of the key before). Accidentals of
        # the first notes after a barline or a clef change are not one.
        x_music_all = min(self.first_x.values()) if self.first_x else 1e9
        key_nat = {}
        # (a key right after the clef a staff opens with, before that staff's
        # first note, is the opening key whatever another staff's first
        # "note" is. Regression: OLiMPiC dev, the treble's key sharp read as
        # an 8th rest made the bass's key sharp a key change and dropped it)
        x_open = {s: max([c[3].x1 for c in clefs.get(s, [])[:1] if c[3].x0 < st[s].x0 + 3 * il] + [st[s].x0])
                  for s in range(self.n)}
        for k, lst in sorted(found.items()):
            xa, s, fifths, ids, xend, nat, glyphs = max(lst, key=lambda t: (len(t[3]), -t[1]))
            x_music = x_music_all
            if all(t[0] <= x_open[t[1]] + 0.5 * il for t in lst):
                x_music = max(x_music, min(self.first_x.get(t[1], 1e9) for t in lst))
            if xa < x_music - 0.5 * il and self.n > 1 and len({t[2] for t in lst}) > 1:
                # staves disagree on the system's key: the key is the same on
                # every staff, so an extra accidental on one is a note's
                from collections import Counter
                cnt = Counter(t[2] for t in lst)
                # (as many staves each way: the key the music was in, when one
                # staff lost a key accidental, else the shorter one)
                cur = self.key_changes[-1][1] if self.key_changes else self.state.get("fifths")
                fifths = max(cnt, key=lambda f: (cnt[f], f == cur, -abs(f)))
                fifths = self._longer_key(lst, fifths)
                keep = []
                for t in lst:
                    if t[2] == fifths:
                        keep.append(t)
                    elif t[2] * fifths > 0 and abs(t[2]) > abs(fifths):
                        gl = sorted(t[6], key=lambda g: g.cx)
                        gl = [g for g in gl if g.cls == "acc_natural"][:t[5]] +                             [g for g in gl if g.cls != "acc_natural"][:abs(fifths)]
                        keep.append((t[0], t[1], fifths, {id(g) for g in gl}, max([g.x1 for g in gl], default=t[0]),
                                     t[5], gl))
                    elif t[2] * fifths > 0:
                        keep.append(t)      # the key read short there: its accidentals are the key's
                self.log.append(f"key {fifths}: staves read {sorted(cnt.items())}")
                lst = keep
                xa, s, _, ids, xend, nat, glyphs = max(lst, key=lambda t: (abs(t[2]), len(t[3]), -t[1]))
            if xa >= x_music - 0.5 * il:
                prev = self.key_changes[-1][1] if self.key_changes else (self.state.get("fifths") or 0)
                why = None
                if self.n > 1 and (len({t[1] for t in lst}) < self.n or len({t[2] for t in lst}) > 1):
                    why = "not on every staff"
                elif fifths == prev and not nat:
                    why = "same key"
                elif nat and fifths == 0 and nat != abs(prev):
                    why = f"{nat} naturals do not cancel {prev}"
                elif self.n == 1 and self._note_accidentals(glyphs, s):
                    why = "accidentals of notes"
                if why:
                    self.log.append(f"key change to {fifths} at x={xa:.0f} rejected ({why})")
                    continue
            for t in lst:
                self.keysig_ids |= t[3]
            self.key_changes.append((xa, fifths, xend))
            key_nat[xa] = max(t[5] for t in lst)
        self.key_changes.sort()
        self._page_key(key_nat)
        # the second boxes of key accidentals are no notes' accidentals
        self.keysig_ids |= {d for d, k in dup_of.items() if id(k) in self.keysig_ids}
        # time signatures: digits stacked on each staff at one x. One the
        # net reads for sure sets the meter; one it reads weakly, or only
        # sees, is printed there but leaves the meter to the bars' notes
        # (_settle_meters)
        weak = sorted(self.glyphs("ts_", min_score=TS_WEAK) + self._ts_from_tuplets(),
                      key=lambda g: -g.score)
        best = []                  # one glyph per spot: the class the net is surest of
        for g in weak:
            if not any(abs(g.cx - k.cx) < 0.5 * il and abs(g.cy - k.cy) < 0.5 * il for k in best):
                best.append(g)
        clusters = []
        for g in sorted(best, key=lambda g: g.cx):
            s = self.staff_of(g.cx, g.cy)
            for c in clusters:
                if c["staff"] == s and abs(c["x"] - g.cx) <= 1.6 * il:
                    c["g"].append(g)
                    c["x"] = np.mean([q.cx for q in c["g"]])
                    break
            else:
                clusters.append({"staff": s, "x": g.cx, "g": [g]})
        times = []                 # (x, staff, (num, den) or None, symbol, x end, score, readings)
        for c in clusters:
            s = st[c["staff"]]
            x_lo, x_hi = min(g.x0 for g in c["g"]), max(g.x1 for g in c["g"])
            # every digit the net considers anywhere in it: the readings to try
            alls = [g for g in weak if self.staff_of(g.cx, g.cy) == c["staff"] and x_lo <= g.cx <= x_hi
                    and g.cls[3:].isdigit()]
            ups = {int(g.cls[3:]) for g in alls if g.cy < s.mid_at(g.cx)}
            los = {int(g.cls[3:]) for g in alls if g.cy >= s.mid_at(g.cx)}
            cands = {(a, b) for a in ups for b in los if a > 0 and b in (2, 4, 8, 16)}
            seen = max(g.score for g in c["g"])
            strong = [g for g in c["g"] if g.score >= 0.4]
            t, sym, score = None, None, seen
            symg = [g for g in strong if g.cls in ("ts_common", "ts_cut")]
            if symg:
                g = max(symg, key=lambda g: g.score)
                t, sym = ((4, 4), "common") if g.cls == "ts_common" else ((2, 2), "cut")
                score = g.score
            else:
                up = [g for g in strong if g.cy < s.mid_at(g.cx) and g.cls[3:].isdigit()]
                lo = [g for g in strong if g.cy >= s.mid_at(g.cx) and g.cls[3:].isdigit()]
                if up and lo:
                    num = int("".join(g.cls[3:] for g in sorted(up, key=lambda g: g.cx)))
                    den = int("".join(g.cls[3:] for g in sorted(lo, key=lambda g: g.cx)))
                    if num > 0 and den in (1, 2, 4, 8, 16, 32):
                        t, score = (num, den), min(g.score for g in up + lo)
            if t is None and seen < TS_SEEN:
                continue
            times.append((float(c["x"]), c["staff"], t, sym, x_hi, score, cands))
        # one per x position (agree across staves)
        tchanges = {}
        for v in times:
            tchanges.setdefault(round(v[0] / (2 * il)), []).append(v)
        self.time_changes = []     # (x, (num, den) or None, symbol, x end, sure, readings to try)
        from collections import Counter
        for k, lst in sorted(tchanges.items()):
            x = float(np.mean([v[0] for v in lst]))
            x1 = max(v[4] for v in lst)
            cands = set().union(*(v[6] for v in lst))
            read = [v for v in lst if v[2] is not None]
            if read:
                cnt = Counter((v[2], v[3]) for v in read)
                (t, sym), _ = cnt.most_common(1)[0]
                # every staff that reads one reads the same, clearly
                sure = len(cnt) == 1 and min(v[5] for v in read) >= TS_SURE
                cands.add(t)
            else:
                t, sym, sure = None, None, False
            self.time_changes.append((x, t, sym, x1, sure, sorted(cands)))

    def _ts_from_tuplets(self):
        """Time-signature digits the network took for tuplet numbers: a digit
        inside a staff stacked right over (or under) a time digit at its x,
        on the other half of the staff. Tuplet numbers stand by their notes'
        beams, never on a time signature. Regression: OLiMPiC dev, a 3/4 read
        as a tuplet 3 over a 4: the meter went unread and the pickup bar's
        8th became a triplet 8th. Returns new ts_ glyphs; the tuplet glyphs
        taken are left out of the tuplet hints (self._ts_tuplet_ids)."""
        from . import detections as _d
        il = self.il
        st = self.sys.staves
        self._ts_tuplet_ids = set()
        digits = [g for g in self.glyphs("ts_", min_score=TS_WEAK) if g.cls[3:].isdigit()]
        out = []
        for g in self.glyphs("tuplet_", min_score=0.3):
            if not g.cls[7:].isdigit():
                continue
            s = self.staff_of(g.cx, g.cy)
            sf = st[s].step_f(g.cx, g.cy)
            if not 0.5 <= sf <= 7.5:
                continue
            for k in digits:
                if self.staff_of(k.cx, k.cy) != s or abs(k.cx - g.cx) > 0.6 * il:
                    continue
                kf = st[s].step_f(k.cx, k.cy)
                if (kf - 4) * (sf - 4) < 0 and 2.5 <= abs(kf - sf) <= 5.5:
                    out.append(_d.Glyph("ts_" + g.cls[7:], g.cx, g.cy, g.w, g.h, g.score))
                    self._ts_tuplet_ids.add(id(g))
                    break
        return out

    def _clefs_from_keys(self, accs):
        """A key signature's accidentals stand where the staff's clef puts
        them (a flat key's first flat on the middle line under a treble clef,
        a space lower under an alto clef, a line lower under a bass clef). A
        staff whose opening key signature reads in another of the common
        clefs (KEY_CLEFS), and less of it or none in the clef it has, has
        that clef when the key is the one the other staves read (a staff
        alone: when it has two or more accidentals and reads in no other
        clef; never when the other staves read none): the net read its clef
        as another (an alto clef as a bass or a treble clef) or not at all."""
        from collections import Counter
        self.clef_notes = []
        reads, where = [], []
        for s in range(self.n):
            fx = self.first_x.get(s, 1e9)
            lst = [t for t in self.clef_list.get(s, []) if t[0] < fx]
            xa, reach = ((lst[0][3].x1, KEY_REACH_CLEF) if lst
                         else (self.sys.staves[s].x0, KEY_REACH_NO_CLEF))
            got = {}
            for c in KEY_CLEFS + (tuple(self.init_clef[s]),):
                r = self._key_run(accs, s, xa, reach, clef=c)
                got[c] = r[0] if r and not r[3] else 0
            reads.append(got)
            where.append(lst[0] if lst else None)
        for s in range(self.n):
            got, cur = reads[s], tuple(self.init_clef[s])
            alts = [c for c in KEY_CLEFS if got[c] and abs(got[c]) > abs(got[cur])]
            if not alts:
                continue
            others = Counter(reads[t][tuple(self.init_clef[t])] for t in range(self.n) if t != s)
            others.pop(0, None)
            if others:
                key = max(others, key=lambda f: (others[f], abs(f)))
                alts = [c for c in alts if got[c] == key]
            elif self.n > 1:
                # the other staves show no key signature: the piece is in C,
                # and what stands after this staff's clef is no key's.
                # Regression: quartet camera pages, a violin's two sharps a
                # step off read as an alto clef's key, the page in that key
                continue
            else:
                alts = [c for c in alts if abs(got[c]) >= 2 and got[cur] == 0]
            if len(alts) != 1:
                continue
            c = alts[0]
            self.init_clef[s] = c
            if where[s] is not None:
                self.clef_list[s] = [(t[0], t[1], c, t[3]) if t is where[s] else t for t in self.clef_list[s]]
            else:
                self.clef_src[s] = "keyed"
            self.clef_notes.append(f"staff {s + 1}: the key signature ({got[c]}) stands where a {c[0]}{c[1]} "
                                   f"clef puts it, not a {cur[0]}{cur[1]} clef "
                                   f"({'read' if where[s] else 'none read'})")

    def _key_run(self, accs, s, xa, reach=1.6, clef=None):
        """Key signature starting right after x = xa on staff s (its first
        accidental within `reach` spaces), read in `clef` (default: the clef
        in force there): (fifths, glyph ids, x end, naturals, glyphs) or None."""
        il = self.il
        st = self.sys.staves[s]
        # (a key's accidentals stand on the staff or a step off it: one far
        # above or below is another staff's, the system crop running into a
        # neighbour. Regression: OLiMPiC dev, such a sharp in the column of
        # the key's first ended the run there)
        cand = sorted((g for g in accs if self.staff_of(g.cx, g.cy) == s
                       and xa - 0.3 * il < g.x0 < xa + (reach + 10.4) * il
                       and -2.5 <= st.step_f(g.cx, g.cy + ACC_YREF.get(g.cls, 0) * g.h) <= 10.5),
                      key=lambda g: g.cx)
        if not cand or cand[0].x0 > xa + reach * il:
            return None
        clef = clef or self.clef_at(s, xa + 1)
        shift = bottom_diatonic(clef) - bottom_diatonic(("G", 2, 0))   # bass: -12 -> steps +... (mod 7)
        # expected steps for this clef: treble steps shifted by the clef's offset (mod 7, kept in staff range)
        def expected(seq):
            out = []
            for v in seq:
                w = v - shift
                # keep it the octave that sits in the staff like the treble pattern does
                while w > v + 3:
                    w -= 7
                while w < v - 3:
                    w += 7
                out.append(w)
            return out
        sh, fl = expected(SHARP_STEPS_T), expected(FLAT_STEPS_T)
        ids, nat = set(), 0
        n_sh = n_fl = 0
        last_x = xa
        i = 0
        # naturals first (cancellation), then sharps or flats
        while (i < len(cand) and cand[i].cls == "acc_natural"
               and cand[i].x0 - last_x < (reach if last_x == xa else 1.6) * il):
            ids.add(id(cand[i]))
            last_x = cand[i].x1
            nat += 1
            i += 1
        kind = None

        def sf_as(g, cls):
            return st.step_f(g.cx, g.cy + ACC_YREF.get(cls, 0) * g.h)
        # "naturals" standing where the key's first flats (sharps) go, the
        # run going on with flats (sharps) where the next ones go: misread
        # accidentals of the key (cancelling naturals stand where the old
        # key's do, and the new key starts over)
        if nat and i < len(cand) and nat < 7:
            nxt = cand[i]
            for kk, seq, cls in (("f", fl, "acc_flat"), ("s", sh, "acc_sharp")):
                if nxt.cls == cls and nxt.x0 - last_x <= 0.8 * il                         and all(abs(sf_as(cand[j], cls) - seq[j]) <= 0.7 for j in range(nat))                         and abs(sf_as(nxt, cls) - seq[nat]) <= 0.7:
                    kind = kk
                    if kk == "f":
                        n_fl = nat
                    else:
                        n_sh = nat
                    nat = 0
                    break
        while i < len(cand):
            g = cand[i]
            # the first accidental may stand off from the clef, barline or
            # cancelling naturals; the key's own accidentals are packed (edge
            # gaps up to ~0.3 space): one further off is a note's accidental
            gap = g.x0 - last_x
            # one further off by an accidental's width, standing where the
            # key's accidental after next goes: the one between went unread
            far = gap > (reach if kind is None and last_x == xa else 1.6 if kind is None else 0.8) * il
            if far and (kind is None or gap > 2.2 * il):
                break
            sf = st.step_f(g.cx, g.cy + ACC_YREF.get(g.cls, 0) * g.h)
            if far:
                seq, n_k = (sh, n_sh) if kind == "s" else (fl, n_fl)
                if (g.cls == ("acc_sharp" if kind == "s" else "acc_flat") and n_k + 1 < 7
                        and abs(sf - seq[n_k + 1]) <= 0.7):
                    if kind == "s":
                        n_sh += 2
                    else:
                        n_fl += 2
                else:
                    break
            elif g.cls == "acc_sharp" and kind in (None, "s"):
                if n_sh < 7 and abs(sf - sh[n_sh]) <= 0.7:
                    n_sh += 1
                    kind = "s"
                else:
                    break
            elif g.cls == "acc_flat" and kind in (None, "f"):
                if n_fl < 7 and abs(sf - fl[n_fl]) <= 0.7:
                    n_fl += 1
                    kind = "f"
                else:
                    break
            elif kind == "f" and g.cls.startswith("acc_") and n_fl < 7 and abs(sf_as(g, "acc_flat") - fl[n_fl]) <= 0.7:
                n_fl += 1           # packed in the run where its next flat goes: a misread flat
            elif kind == "s" and g.cls.startswith("acc_") and n_sh < 7 and abs(sf_as(g, "acc_sharp") - sh[n_sh]) <= 0.7:
                n_sh += 1
            else:
                break
            ids.add(id(g))
            last_x = g.x1
            i += 1
        # the key signature is followed by a head only after some room; an accidental of the
        # first note sits right before it at its step
        if kind is None and not nat:
            return None
        # a lone accidental directly before a head of its step is the note's accidental
        if n_sh + n_fl + nat == 1:
            g = cand[0]
            sf = st.step_f(g.cx, g.cy + ACC_YREF.get(g.cls, 0) * g.h)
            for h in self.heads:
                if h.staff == s and 0 <= h.x0 - g.x1 <= 1.0 * il and abs(h.stepf - sf) <= 0.6:
                    return None
        fifths = n_sh if kind == "s" else -n_fl if kind == "f" else 0
        return fifths, ids, last_x, nat, [g for g in cand if id(g) in ids]

    def _page_key(self, key_nat):
        """A page is one piece: its key, printed in full on the systems
        before (state "key_full" of them in a row), fills a system whose
        opening key reads it short by one accidental (two, after two such
        systems): a faint or unread accidental, where a key change would come
        with naturals or a courtesy key the system before ends with. The key
        then stays what it was."""
        self.key_filled = False
        k = self.state.get("fifths")
        full = self.state.get("key_full") or 0
        if not k or not full or not self.key_changes:
            return
        x_first = min(self.first_x.values()) if self.first_x else 1e9
        opening = [i for i, kc in enumerate(self.key_changes) if kc[0] < x_first]
        if not opening:
            return
        i = opening[-1]
        xa, f, xe = self.key_changes[i]
        if not f or f * k < 0 or abs(f) >= abs(k) or key_nat.get(xa, 0) \
                or abs(k) - abs(f) > (2 if full >= 2 else 1):
            return
        self.key_changes[i] = (xa, k, xe)
        self.key_filled = True
        self.log.append(f"key {f} read short of the page's key {k} (printed in full on {full} systems before): {k}")

    def _longer_key(self, lst, f0):
        """The system's opening key when its staves read it differently
        (lst: _key_run readings, (x, staff, fifths, ids, x end, naturals,
        glyphs)) and f0 is the one most staves read: a longer key of the same
        sign read on as many staves as read it shorter, its further
        accidentals no note's (no head at their step right after them). One
        staff losing a key accidental (a faint one, or one read a step off)
        is a far likelier slip than a note's accidental falling at the key's
        next place in the order of fifths. Regression: OLiMPiC dev, the bass
        staff's run stopping at a faint sharp cut 4 sharps to 1 (the shorter
        of two readings was taken)."""
        if not f0:
            return f0
        same = [t for t in lst if t[2] * f0 > 0]
        for f in sorted({t[2] for t in same if abs(t[2]) > abs(f0)}, key=abs, reverse=True):
            sup = [t for t in same if abs(t[2]) >= abs(f) and self._key_tail_clean(t, abs(f0), abs(f))]
            ref = [t for t in lst if not (t[2] * f0 > 0 and abs(t[2]) >= abs(f))]
            if sup and len(sup) >= len(ref):
                return f
        return f0

    def _key_tail_clean(self, t, a, b):
        """The key accidentals a+1..b (in the order of fifths) of the reading
        t stand where no note's would: no head at their step within 1.5
        spaces to their right."""
        il = self.il
        s = t[1]
        st = self.sys.staves[s]
        gl = sorted((g for g in t[6] if g.cls != "acc_natural"), key=lambda g: g.cx)
        # (the last ones of a run that skipped an unread accidental)
        gl = gl[a:b] if abs(t[2]) > b else gl[max(0, len(gl) - (b - a)):]
        for g in gl:
            sf = st.step_f(g.cx, g.cy + ACC_YREF.get(g.cls, 0) * g.h)
            if any(h.staff == s and -0.2 * il <= h.x0 - g.x1 <= 1.5 * il and abs(h.stepf - sf) <= 0.6
                   for h in self.heads):
                return False
        return bool(gl)

    def _note_accidentals(self, glyphs, s):
        """Every accidental has a head at its step just to its right (a chord's
        accidentals stand in columns up to ~3 spaces before it)."""
        il = self.il
        st = self.sys.staves[s]
        for g in glyphs:
            sf = st.step_f(g.cx, g.cy + ACC_YREF.get(g.cls, 0) * g.h)
            if not any(h.staff == s and -0.2 * il <= h.x0 - g.x1 <= 3.0 * il and abs(h.stepf - sf) <= 0.6
                       for h in self.heads):
                return False
        return True

    def clef_at(self, s, x):
        c = self.init_clef.get(s, ("G", 2, 0))
        for (cx, x0, cl, g) in self.clef_list.get(s, []):
            if cx < x:
                c = cl
        return c

    def key_at(self, x):
        k = self.state.get("fifths")
        k = 0 if k is None else k
        for xa, f, xe in self.key_changes:
            if xa < x:
                k = f
        return k

    # ------------------------------------------------------------------ heads <-> stems
    def _attach_heads_to_stems(self):
        il = self.il
        for s in self.stems:
            s.heads = []
        for h in self.heads:
            h.stems = []
        tol = 0.35 * il
        pairs = []
        for h in self.heads:
            if h.kind in ("whole", "breve"):
                continue
            for s in self.stems:
                if not (s.y0 - 0.6 * il <= h.y <= s.y1 + 0.6 * il):
                    continue
                dl = abs(h.x1 - s.x)    # head left of the stem
                dr = abs(h.x0 - s.x)    # head right of the stem
                d = min(dl, dr)
                if d <= tol:
                    # (ranked by the distance to the stem's line, beyond its
                    # end counted: of two stems in one column -- a treble down
                    # stem above a bass up/down stem -- a head takes the one it
                    # lies on. Regression: bench 0033, perfect detections: a
                    # bass head joined the treble stem ending above it)
                    dv = max(0.0, s.y0 - h.y, h.y - s.y1)
                    pairs.append((d + dv, h, s, "L" if dl <= dr else "R"))
        pairs.sort(key=lambda p: p[0])
        for d, h, s, side in pairs:
            if len(h.stems) >= 2:
                continue
            if h.stems:
                o = h.stems[0]
                # a second stem only on the other side (a head shared by two voices)
                if o[1] == side or abs(o[0].x - s.x) < 0.5 * il:
                    continue
            h.stems.append((s, side))
            s.heads.append((h, side))
        for s in self.stems:
            if not s.heads:
                continue
            ys = [h.y for h, _ in s.heads]
            lo, hi = min(ys), max(ys)
            up_ext = lo - s.y0          # stem above the highest head
            dn_ext = s.y1 - hi          # stem below the lowest head
            if abs(up_ext - dn_ext) < 0.5 * il:
                # a stem cut short to both sides alike (squeezed by a beam
                # past it): an up stem is at the heads' right, a down one at
                # their left
                nl = sum(side == "L" for _, side in s.heads)
                s.dir = "up" if 2 * nl > len(s.heads) else "down" if 2 * nl < len(s.heads) else (
                    "up" if up_ext >= dn_ext else "down")
            elif up_ext >= dn_ext:
                s.dir = "up"
            else:
                s.dir = "down"
            s.small = sum(h.small for h, _ in s.heads) * 2 > len(s.heads)
        self._join_split_stems()
        self._stems_through_stacked_heads(tol)
        self._split_shared_stem_lines()
        # a head on two stems (opposite sides) is shared by two voices only if it
        # sits at the head end of both; a head that some stem merely passes (a
        # cross-staff stem running past it, beyond that stem's own chord) leaves it
        for h in self.heads:
            if len(h.stems) != 2:
                continue
            keep = []
            for s, side in h.stems:
                others = [o for o, _ in s.heads if o is not h]
                if not others or s.dir is None:
                    keep.append(True)
                    continue
                if s.dir == "down":     # head end is the top
                    beyond = [o for o in others if o.y < h.y]
                else:
                    beyond = [o for o in others if o.y > h.y]
                if not beyond:
                    keep.append(True)
                    continue
                gap = min(abs(o.y - h.y) for o in beyond)
                # h is the stem's last head towards the free end and far from its chord
                at_free_end = all((o.y < h.y) if s.dir == "down" else (o.y > h.y) for o in others)
                keep.append(not (at_free_end and gap >= 1.6 * il))
            if keep.count(True) == 1:
                drop = h.stems[keep.index(False)]
                h.stems.remove(drop)
                drop[0].heads = [p for p in drop[0].heads if p[0] is not h]
        self._part_crossed_voices()
        # a head on two stems going the same way keeps the nearer one
        for h in self.heads:
            if len(h.stems) == 2 and h.stems[0][0].dir == h.stems[1][0].dir:
                far = max(h.stems, key=lambda t: abs((h.x1 if t[1] == "L" else h.x0) - t[0].x))
                h.stems.remove(far)
                far[0].heads = [p for p in far[0].heads if p[0] is not h]
        self.stems = [s for s in self.stems if s.heads or s.length >= 2.5 * il]

    def _join_split_stems(self):
        """Two stem pieces of one direction in one column of one staff, the
        head end of one (its heads there) meeting the free end of the other
        across a gap of at most JOIN_GAP interlines with no beam in it, are
        one chord's stem the net lost beside or between the chord's heads:
        joined where heads of the column cover the gap or ink runs along
        JOIN_INK of its rows. Regression: OLiMPiC dev, chords read as two
        notes in one voice (a quarter and an 8th, the bar overfull), the
        stem's piece through the lower heads ending 0.65 to 1.5 interlines
        short of the upper head."""
        il = self.il
        beam = self.bin("beam")
        H, W = beam.shape if beam is not None else (0, 0)

        def covered(x, ya, yb):
            ivs = sorted((h.y - 0.6 * il, h.y + 0.6 * il) for h in self.heads
                         if min(abs(h.x1 - x), abs(h.x0 - x)) <= 0.4 * il and h.y + 0.6 * il >= ya and h.y - 0.6 * il <= yb)
            y = ya
            for lo, hi in ivs:
                if lo > y + 0.2 * il:
                    return False
                y = max(y, hi)
            return y >= yb - 0.2 * il

        joined = True
        while joined:
            joined = False
            ss = sorted((s for s in self.stems if s.heads and s.dir in ("up", "down")), key=lambda s: s.x)
            for i, s in enumerate(ss):
                for t in ss[i + 1:]:
                    if t.x - s.x > 0.3 * il:
                        break
                    if t.dir != s.dir or t.small != s.small:
                        continue
                    a, b = (s, t) if s.y0 < t.y0 else (t, s)
                    gap = b.y0 - a.y1
                    if not -0.2 * il < gap <= JOIN_GAP * il:
                        continue
                    if len({h.staff for h, _ in a.heads + b.heads}) != 1:
                        continue
                    # the head end of the one meets the free end of the other
                    head_end = a if s.dir == "up" else b
                    ye = head_end.y1 if s.dir == "up" else head_end.y0
                    if min(abs(h.y - ye) for h, _ in head_end.heads) > 0.6 * il:
                        continue
                    x = (s.x + t.x) / 2
                    if beam is not None and gap > 0:
                        x0, x1 = int(max(0, x - 0.3 * il)), int(min(W, x + 0.3 * il + 1))
                        if beam[int(max(0, a.y1)):int(min(H, b.y0 + 1)), x0:x1].any():
                            continue
                    if gap > 0 and not covered(x, a.y1, b.y0):
                        ink = self._ink_along(x, a.y1, b.y0)
                        if ink is None or ink < JOIN_INK:
                            continue
                    a.y0, a.y1, a.w = min(a.y0, b.y0), max(a.y1, b.y1), max(a.w, b.w)
                    for h, side in b.heads:
                        # (a head on both pieces keeps one link)
                        links = []
                        for o, sd in h.stems:
                            o = a if o is b else o
                            if o is not a or all(q is not a for q, _ in links):
                                links.append((o, sd))
                        h.stems = links
                        if all(o is not h for o, _ in a.heads):
                            a.heads.append((h, side))
                    a.small = sum(h.small for h, _ in a.heads) * 2 > len(a.heads)
                    self.stems = [o for o in self.stems if o is not b]
                    joined = True
                    break
                if joined:
                    break

    def _weak_heads_on_bare_stems(self):
        """A stem with no head takes the head the net was unsure of (a black
        or half head scored under its threshold, from reader.WEAK_HEAD: kept
        in Detections.weak) at one of its ends, on the stem's side: the
        strongest there, with the unsure heads of its column along the stem
        beyond it (a chord). On real scans the net scores heads lower than on
        the rendered pages its thresholds were set on; a head missed beside
        its stem leaves the stem bare. Regression: OLiMPiC dev, bars whose
        notes never reached the solver (heads short of the truth); on 48
        spent systems 64 such heads sat on bare stems."""
        il = self.il
        weak = [g for g in getattr(self.d, "weak", None) or () if g.cls in ("notehead_black", "notehead_half")]
        if not weak:
            return
        tol = 0.35 * il
        ledger = self.bin("ledger_line")
        k = max([h.id for h in self.heads] + [-1]) + 1
        taken = set()
        added = []
        for s in sorted(self.stems, key=lambda s: s.x):
            if s.heads:
                continue

            def at(g, y):
                return (id(g) not in taken and min(abs(g.x1 - s.x), abs(g.x0 - s.x)) <= tol
                        and abs(g.cy - y) <= 0.6 * il
                        and not any(abs(g.cx - h.x) < 0.4 * il and abs(g.cy - h.y) < 0.4 * il for h in self.heads))
            best = None
            for end, d in ((s.y1, "up"), (s.y0, "down")):
                for g in weak:
                    if at(g, end) and (best is None or g.score > best[0].score):
                        best = (g, d)
            if best is None:
                continue
            g, d = best
            # (the unsure heads of its column along the stem: a chord)
            col = [o for o in weak if o is not g and id(o) not in taken and abs(o.cx - g.cx) <= 0.3 * il
                   and s.y0 - 0.6 * il <= o.cy <= s.y1 + 0.6 * il and o.cls == g.cls
                   and not any(abs(o.cx - h.x) < 0.4 * il and abs(o.cy - h.y) < 0.4 * il for h in self.heads)]
            new = []
            for o in [g] + col:
                h = Head(o, o.cls.split("_")[-1], False, k)
                k += 1
                self._head_staff(h, ledger)
                if h.staff is None:
                    continue
                st = self.sys.staves[h.staff]
                found, need = self._ledger_count(ledger, h, st, h.step)
                if need >= 1 and found < need:
                    continue
                new.append(h)
            if not new or new[0].g is not g:
                continue
            side = "L" if abs(g.x1 - s.x) <= abs(g.x0 - s.x) else "R"
            for h in new:
                taken.add(id(h.g))
                h.stems.append((s, side))
                s.heads.append((h, side))
            s.dir = d
            s.small = False
            added.extend(new)
        if added:
            self.heads = sorted(self.heads + added, key=lambda h: (h.x, h.y))
            self._weak_hids = {id(h) for h in added}

    def _stems_through_stacked_heads(self, tol):
        """A cluster (seconds set either side of the stem) hides its stem: where
        heads stack at the head end of a stem, the stem runs on inside them
        unseen, and the line found stops at the first head. A head with no stem
        touching the stem's line a second or a third beyond the stem's
        head-end head is that chord's (repeatedly, up the stack)."""
        il = self.il
        free = [h for h in self.heads if not h.stems and h.kind not in ("whole", "breve")]
        if not free:
            return
        for s in self.stems:
            if not s.heads or s.dir is None:
                continue
            while True:
                ys = [h.y for h, _ in s.heads]
                end = min(ys) if s.dir == "down" else max(ys)
                best = None
                for h in free:
                    if h.stems:
                        continue
                    dy = (end - h.y) if s.dir == "down" else (h.y - end)
                    if not (0.3 * il <= dy <= 1.15 * il):
                        continue
                    dl, dr = abs(h.x1 - s.x), abs(h.x0 - s.x)
                    if min(dl, dr) > tol:
                        continue
                    if best is None or dy < best[0]:
                        best = (dy, h, "L" if dl <= dr else "R")
                if best is None:
                    break
                _, h, side = best
                h.stems.append((s, side))
                s.heads.append((h, side))
                if s.dir == "down":
                    s.y0 = min(s.y0, h.y)
                else:
                    s.y1 = max(s.y1, h.y)

    def _part_crossed_voices(self):
        """An up stem and a down stem both holding the same two or more heads:
        two voices close together (crossed, a third apart), each stem touching
        the other voice's head too. Voices sharing a whole chord are drawn with
        the heads in line; here they sit apart, each against its own stem:
        give every head to the stem it touches."""
        il = self.il
        seen = set()
        for s in self.stems:
            if s.dir is None or len(s.heads) < 2:
                continue
            hs = {id(h) for h, _ in s.heads}
            for o in self.stems:
                if o is s or o.dir is None or o.dir == s.dir or id(o) in seen:
                    continue
                if {id(h) for h, _ in o.heads} != hs:
                    continue
                up, dn = (s, o) if s.dir == "up" else (o, s)

                def dist(h, st):
                    side = [sd for t, sd in h.stems if t is st]
                    return abs((h.x1 if side and side[0] == "L" else h.x0) - st.x)
                to_up = [h for h, _ in up.heads if dist(h, dn) - dist(h, up) >= 0.12 * il]
                to_dn = [h for h, _ in up.heads if dist(h, up) - dist(h, dn) >= 0.12 * il]
                if not to_up or not to_dn or len(to_up) + len(to_dn) != len(up.heads):
                    continue
                for h in to_up:
                    h.stems = [t for t in h.stems if t[0] is up]
                for h in to_dn:
                    h.stems = [t for t in h.stems if t[0] is dn]
                up.heads = [p for p in up.heads if p[0] in to_up]
                dn.heads = [p for p in dn.heads if p[0] in to_dn]
                seen.add(id(s))
                seen.add(id(o))
                break

    def _stems_to_free_heads(self):
        """Stems the net saw only in part reach the heads they stopped short of.
        A chord's stem runs on through its column to a black head with no
        stem up to 4 interlines beyond its head-end head, on the side heads
        take on a stem of its direction (on a light scan the stem between a
        chord's far-apart notes, through the staff lines, goes unseen); and a
        stem with no head whose end stops just short of one (within 1.1
        interlines of its centre; heads touching a stem's line are joined
        within 0.6) is that head's. On 120 OLiMPiC dev systems (not held
        out, r1's detections) the stem run on reached 66 heads: 55 of the 56
        the truth places are in that chord; the 30 headless stem pieces
        given a head all have a stem there in the truth. Regression: OLiMPiC
        dev, a triplet's chord read as an 8th and a quarter, its group then
        no triplet. A run-on across RUNON_LONG interlines or more needs
        some ink along its column (RUNON_INK of the rows between the heads,
        staff lines left out), and a chord of half notes takes no black head:
        a black head an octave beyond the chord with no ink between is the
        other voice's, its own stem a stub into a beam (bench, perfect
        detections: 0011 0257 0268; on 120 OLiMPiC dev systems the 15
        run-ons the truth can check are all right, those across 2.5
        interlines or more with ink 0.34 to 0.88)."""
        il = self.il
        tol = 0.35 * il
        free = [h for h in self.heads if not h.stems and h.kind == "black" and not h.small]
        if not free:
            return
        for s in self.stems:
            if s.heads:
                continue
            best = None
            for h in free:
                if h.stems:
                    continue
                if h.y > s.y1 and abs(h.x1 - s.x) <= tol:        # an up stem above its head
                    gap, d, side = h.y - s.y1, "up", "L"
                elif h.y < s.y0 and abs(h.x0 - s.x) <= tol:      # a down stem below it
                    gap, d, side = s.y0 - h.y, "down", "R"
                else:
                    continue
                if gap <= 1.1 * il and (best is None or gap < best[0]):
                    best = (gap, h, d, side)
            if best is None:
                continue
            _, h, d, side = best
            s.dir = d
            s.heads.append((h, side))
            h.stems.append((s, side))
            if d == "up":
                s.y1 = max(s.y1, h.y)
            else:
                s.y0 = min(s.y0, h.y)
        for s in self.stems:
            # a chord of half notes never takes a black head
            if not s.heads or s.dir not in ("up", "down") or any(o.kind != "black" for o, _ in s.heads):
                continue
            staves = {o.staff for o, _ in s.heads}
            while True:
                ys = [o.y for o, _ in s.heads]
                end = max(ys) if s.dir == "up" else min(ys)
                best = None
                for h in free:
                    if h.stems or h.staff not in staves:
                        continue
                    dy = (h.y - end) if s.dir == "up" else (end - h.y)
                    edge = h.x1 if s.dir == "up" else h.x0
                    if 0.3 * il <= dy <= 4.0 * il and abs(edge - s.x) <= tol and (best is None or dy < best[0]):
                        if dy >= RUNON_LONG * il:
                            a, b = (end, h.y) if s.dir == "up" else (h.y, end)
                            ink = self._ink_along(s.x, a + 0.55 * il, b - 0.55 * il)
                            if ink is not None and ink < RUNON_INK:
                                continue
                        best = (dy, h)
                if best is None:
                    break
                h = best[1]
                side = "L" if s.dir == "up" else "R"
                s.heads.append((h, side))
                h.stems.append((s, side))
                if s.dir == "up":
                    s.y1 = max(s.y1, h.y)
                else:
                    s.y0 = min(s.y0, h.y)

    def _ink_along(self, x, ya, yb):
        """Share of the image rows between ya and yb where the column at x
        is darker than the paper either side of it (0.5 interline off; rows
        dark there too, staff and ledger lines, left out). None where it
        cannot be told (too short, at the image's edge, all lines)."""
        img = self.img
        if img is None or img.ndim != 2:
            return None
        H, W = img.shape
        y0, y1, xi = int(round(ya)), int(round(yb)), int(round(x))
        c = max(3, int(round(0.5 * self.il)))
        if y1 - y0 < 3 or y0 < 0 or y1 > H or xi - c - 1 < 0 or xi + c + 2 > W:
            return None
        col = img[y0:y1, xi - 1:xi + 2].min(1).astype(int)
        side = np.minimum(img[y0:y1, xi - c - 1:xi - c + 2].min(1),
                          img[y0:y1, xi + c - 1:xi + c + 2].min(1)).astype(int)
        light = side >= np.median(side) - 30
        if light.sum() < 3:
            return None
        return float((col[light] < side[light] - 30).mean())

    def _stems_under_beams(self):
        """A black head with no stem in a beamed group, its stem's column
        under the group's beam: two stems of one direction near it (either
        side of it, or the two nearest on one side, at the group's end) have
        their ends on one beam, which runs on, unbroken, to the head's stem
        column where those ends put it. Its stem went unseen (a thin stem on
        a light scan): it gets that stem, from the beam to the head (with the
        stemless heads of its column: a chord); the beams are then counted on
        it as on any stem. Regression: OLiMPiC dev, beamed triplet 8ths whose
        stems the net missed: those notes read as quarters, the groups as two
        8ths (no triplet offered), the bars overfull."""
        il = self.il
        m = self.bin("beam")
        if m is None:
            return
        H, W = m.shape
        free = [h for h in self.heads if not h.stems and h.kind == "black" and not h.small]
        if not free:
            return
        ws = [s.w for s in self.stems if s.heads]
        sw = float(np.median(ws)) if ws else 1.0

        def beam_at(x, y):
            # (a stem's line may fall just beside its beam's end)
            x0, x1 = int(max(0, x - 0.25 * il)), int(min(W, x + 0.25 * il + 1))
            y0, y1 = int(max(0, y - 0.6 * il)), int(min(H, y + 0.6 * il))
            return x1 > x0 and y1 > y0 and bool((m[y0:y1, x0:x1] > 0).any())

        def joined(xa, ya, xb, yb):
            return all(beam_at(xa + (xb - xa) * t, ya + (yb - ya) * t) for t in (0.0, 0.25, 0.5, 0.75, 1.0))
        done = set()
        for h in sorted(free, key=lambda h: (h.x, h.y)):
            if id(h) in done:
                continue
            for d in ("up", "down"):
                sx = h.x1 - 0.5 * sw if d == "up" else h.x0 + 0.5 * sw
                near = [s for s in self.stems if s.dir == d and s.heads and 0.3 * il < abs(s.x - h.x) < 20.0 * il
                        and any(o.staff == h.staff for o, _ in s.heads)]
                L = sorted((s for s in near if s.x < h.x), key=lambda s: -s.x)
                R = sorted((s for s in near if s.x > h.x), key=lambda s: s.x)
                # (the nearest within 12 interlines: the beam, unbroken, decides)
                L = L if L and h.x - L[0].x < 12.0 * il else []
                R = R if R and R[0].x - h.x < 12.0 * il else []
                pairs = ([(L[0], R[0])] if L and R else []) + ([(R[0], R[1])] if len(R) > 1 else []) + \
                    ([(L[1], L[0])] if len(L) > 1 else [])
                hit = None
                for a, b in pairs:
                    ya, yb = a.end_y(), b.end_y()
                    ye = ya + (yb - ya) * (sx - a.x) / max(1e-6, b.x - a.x)
                    length = (h.y - ye) if d == "up" else (ye - h.y)
                    if not (2.0 * il <= length <= 5.5 * il):
                        continue
                    nx = a if abs(a.x - sx) <= abs(b.x - sx) else b
                    if joined(a.x, ya, b.x, yb) and joined(nx.x, nx.end_y(), sx, ye):
                        hit = ye
                        break
                if hit is None:
                    continue
                ye = hit
                # (the stemless heads of its column: a chord)
                col = [o for o in free if id(o) not in done and abs(o.x - h.x) <= 0.3 * il and o.staff == h.staff]
                ys = [o.y for o in col]
                st = Stem(sx, ye if d == "up" else min(ys), max(ys) if d == "up" else ye, sw,
                          max([s.id for s in self.stems] + [-1]) + 1)
                st.dir = d
                side = "L" if d == "up" else "R"
                for o in col:
                    st.heads.append((o, side))
                    o.stems.append((st, side))
                    done.add(id(o))
                self.stems.append(st)
                break

    def _split_shared_stem_lines(self):
        """Two voices a unison (or the upper voice above) apart, heads offset so
        the up stem of the left head and the down stem of the right head fall on
        one vertical line: one long line, heads on both sides, running well past
        the heads at both ends. Split it into the two stems it is."""
        il = self.il
        new = []
        for s in self.stems:
            L = [h for h, sd in s.heads if sd == "L"]
            R = [h for h, sd in s.heads if sd == "R"]
            if not L or not R:
                continue
            ys = [h.y for h, _ in s.heads]
            if min(ys) - s.y0 < 2.0 * il or s.y1 - max(ys) < 2.0 * il:
                continue
            if max(h.y for h in L) > min(h.y for h in R) + 0.25 * il:
                continue        # a second inside one chord, not two voices
            if any(len(h.stems) > 1 for h in L + R):
                continue
            yl, yr = max(h.y for h in L), min(h.y for h in R)
            dn = Stem(s.x, yr, s.y1, s.w, len(self.stems) + len(new))
            dn.heads = [(h, "R") for h in R]
            dn.dir, dn.small = "down", sum(h.small for h in R) * 2 > len(R)
            s.y1 = yl
            s.heads = [(h, "L") for h in L]
            s.dir, s.small = "up", sum(h.small for h in L) * 2 > len(L)
            for h in R:
                h.stems = [(dn, "R")]
            new.append(dn)
        self.stems.extend(new)

    # ------------------------------------------------------------------ beams
    def _beams(self):
        il = self.il
        m = self.bin("beam")
        self.beam_groups = []
        if m is None:
            return
        comps, lab = _components(m, 6)
        self.beam_lab = lab
        H, W = m.shape
        by_label = {}
        th, clipped = [], []
        pairs = []          # two runs stacked on a stem: (thicknesses, gap, pitch)
        # rows where a run is sliced (the band cut, the image's edges): it is
        # thinner than its beam
        edges = list(self.cut_rows or []) + [0, H]
        # which stem directions end on each beam component (a beam of the
        # other voice or staff lying just beyond a stem's end is not stacked on it)
        self._touch_dirs = {}
        self._beam_span = {int(i): (x, x + w) for x, y, w, h, a, i in comps}
        cand = [s for s in self.stems if s.heads and s.dir is not None and any(h.kind == "black" for h, _ in s.heads)]
        for s in cand:
            t = self._stem_touch(lab, s)
            if t is not None:
                self._touch_dirs.setdefault(t, set()).add(s.dir)
        stacked = []
        for s in cand:
            st = self._stem_stack(lab, s)
            if st is None:
                continue
            runs, outer, ya, yb = st
            s.stack = (outer, ya, yb)
            # the label of the outermost beam: the one every stem of the group reaches
            x0, x1 = int(max(0, s.x - 0.3 * il)), int(min(W, s.x + 0.3 * il + 1))

            def label(r):
                v = lab[r[0]:r[1], x0:x1]
                v = v[v > 0]
                return int(np.bincount(v).argmax()) if v.size else None
            lbl = label(outer)
            if lbl is None:
                continue
            s.beam = lbl
            stacked.append((s, lbl, {k for k in map(label, runs) if k is not None}))
            for a, b in runs:
                (clipped if any(a - 2 <= c <= b + 2 for c in edges) else th).append(b - a)
            rs = sorted(runs)
            for (a1, b1), (a2, b2) in zip(rs, rs[1:]):
                if not any(a1 - 2 <= c <= b2 + 2 for c in edges):
                    pairs.append((b1 - a1, b2 - a2, a2 - b1, a2 - a1))
        # A kneed beam (stems from both sides: a voice crossing the staves)
        # has, for each side's stems, the outermost beam on the far side:
        # when its beams don't touch, the two sides name different beams.
        # Beams stacked on one stem, each the outermost of stems from the
        # other side, along the same stretch, are one group. Regression:
        # OLiMPiC dev, 16ths from the treble down to a note on the bass
        # staff, that note read in a group of its own and the treble's
        # last 16th as an 8th
        outer_dirs = {}
        for s, lbl, _ in stacked:
            outer_dirs.setdefault(lbl, set()).add(s.dir)
        root = {}

        def find(k):
            while root.get(k, k) != k:
                k = root[k]
            return k
        for s, lbl, labs in stacked:
            for k in labs:
                if k == lbl or not (outer_dirs.get(k, set()) - {s.dir}):
                    continue
                (a0, a1), (b0, b1) = self._beam_span.get(k, (0, 0)), self._beam_span.get(lbl, (0, 0))
                if min(a1, b1) - max(a0, b0) >= 0.5 * min(a1 - a0, b1 - b0):
                    ra, rb = find(k), find(lbl)
                    if ra != rb:
                        root[max(ra, rb)] = min(ra, rb)
        for s, lbl, _ in stacked:
            s.beam = find(lbl)
            by_label.setdefault(s.beam, []).append(s)
        # beam thickness: the typical run (two beams merged into one run are
        # rarer), runs the band cut slices aside. Regression: bench 0128 (a
        # bass staff of 16ths cut through its inner beam: the half-beam runs
        # set the thickness, and the treble's two beams counted four)
        th = th or clipped
        beam_th = float(np.median(th)) if th else 0.5 * il
        if beam_th > 1.2 * il:
            # no beam is 1.2 spaces thick: the typical run is two beams merged
            # (a system of 16ths, its beams printed close: two half-space
            # beams and their quarter-space gap make 1.25): one beam is half
            # of it less the gap between them. Regression: OLiMPiC dev,
            # sextuplet 16ths under merged double beams read as 8ths
            # (runs 1.3 spaces thick), the bars overfull and notes dropped.
            # Runs of 1.0-1.15 spaces are thick single beams (scans whose
            # beams read so lost notes when halved)
            beam_th = max(0.4 * il, (beam_th - 0.25 * il) / 2)
        self.beam_th = beam_th
        # the beams' pitch (one beam and the gap to the next) where beams
        # stand apart on a stem: a run of k beams merged is one beam and
        # k - 1 pitches. Engraved, the gap is half a beam (pitch 1.5 beams);
        # the network's beams are often fatter and their gaps thinner, and
        # three merged then counted two. Never more than 1.5 beams: wider
        # gaps don't merge. Regression: OLiMPiC dev, a nonuplet of 32nds
        # (pitch 1.08 beams) read as 16ths where its three beams merged
        ps = [p for t1, t2, g, p in pairs
              if 0.7 * beam_th <= t1 <= 1.3 * beam_th and 0.7 * beam_th <= t2 <= 1.3 * beam_th and 0 < g <= beam_th]
        self.beam_pitch = (min(1.5 * beam_th, max(beam_th + 1.0, float(np.median(ps)))) if len(ps) >= 3
                           else 1.5 * beam_th)
        # one beam group is one voice: two of its stems never share a column. Two
        # beams that touch (crowded staves) are split by stem direction.
        split = {}
        for lbl, ss in by_label.items():
            xs = sorted(float(np.median([h.x for h, _ in s.heads])) for s in ss)
            if any(b - a < 0.6 * il for a, b in zip(xs, xs[1:])) and len({s.dir for s in ss}) > 1:
                for s in ss:
                    key = (lbl, s.dir)
                    s.beam = key
                    split.setdefault(key, []).append(s)
            else:
                split[lbl] = ss
        # a lone stem split off another voice's beam only touches it
        for key in [k for k, ss in split.items() if isinstance(k, tuple) and len(ss) == 1]:
            split[key][0].beam = None
            del split[key]
        by_label = split
        for lbl, ss in by_label.items():
            ss.sort(key=lambda s: s.x)
            # a beam touching one stem: a beamlet of a stem whose partner was
            # missed, or a flag read as a beam -- counted anyway
            for k, s in enumerate(ss):
                w = max(2.0, 0.2 * il)
                # columns just past an end stem of the group, outward (no beam
                # of the group reaches there)
                out = ([(s.x - 0.9 * il, s.x - 0.5 * il)] if k == 0 else []) +                       ([(s.x + 0.5 * il, s.x + 0.9 * il)] if k == len(ss) - 1 else [])
                # (an end stem's beams past it, outward: a beam run on over
                # grace notes inside the group)
                left = self._count_runs(lab, s, s.x - w, s.x, beam_th, out)
                right = self._count_runs(lab, s, s.x, s.x + w, beam_th, out)
                if k == 0 and len(ss) > 1:
                    right = self._count_runs(lab, s, s.x, s.x + w + 0.15 * il, beam_th, out)
                if k == len(ss) - 1 and len(ss) > 1:
                    left = self._count_runs(lab, s, s.x - w - 0.15 * il, s.x, beam_th, out)
                s.beams = max(left, right, 1)
            self.beam_groups.append(ss)

    def _dark_despeckled(self):
        """The image's ink without specks (scan noise, dust): connected
        components smaller than a third of a space both ways are dropped,
        so a band edge's blank margin stays blank. Regression: bench 0220
        (specks above a band cut that sliced every beam off: the cut went
        unseen and the eighths read as quarters)."""
        if getattr(self, "_dark_clean", None) is None:
            dark = (self.img < 160).astype(np.uint8)
            t = max(3, int(round(0.35 * self.il)))
            n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
            small = (stats[:, cv2.CC_STAT_WIDTH] < t) & (stats[:, cv2.CC_STAT_HEIGHT] < t)
            small[0] = False
            if small.any():
                dark[small[lab]] = 0
            self._dark_clean = dark > 0
        return self._dark_clean

    def _band_cuts(self):
        """Rows where the chunk's band edge slices the music: the image turns
        blank there for good (to its top or bottom) right after rows full of
        ink. Beams, stems and numbers beyond such a row are lost."""
        dark = self._dark_despeckled()
        ink = dark.mean(1)
        rows = np.nonzero(ink > 0)[0]
        out = []
        if len(rows) == 0:
            return out
        il = self.il

        def sliced(y, inner):
            """Ink at the edge row y does not taper off (rows further in are
            no darker) and lies in several separate objects."""
            if ink[y] < 0.01 or ink[y] < 0.5 * ink[inner]:
                return False
            xs = np.nonzero(dark[y])[0]
            if len(xs) == 0:
                return False
            n = 1 + int((np.diff(xs) > il).sum())
            return n >= 4
        a, b = int(rows[0]), int(rows[-1])
        if sliced(b, max(0, b - 3)):
            out.append(b + 1)
        if sliced(a, min(self.H - 1, a + 3)):
            out.append(a)
        return out

    def _stem_cliffs(self):
        """Band edges the ink profile can't see: an edge a pixel or two past a
        staff line, whose own ink runs right up to it. The stems it slices
        end on one row at the chunk's last (first) ink, three or more of them,
        with no beam where they end: nothing is drawn past it. Regression:
        bench 0197, 0015, 0033 (a tight page: the bass staff's down-stems and
        their beams cut 1.5 px below its bottom line; every 16th read as a
        quarter)."""
        il = self.il
        dark = self._dark_despeckled()
        rows = np.nonzero(dark.mean(1) > 0.002)[0]
        if len(rows) == 0:
            return []
        beam = self.bin("beam", 0.5)
        out = []
        for d, edge in (("down", int(rows[-1])), ("up", int(rows[0]))):
            if any(abs(c - edge) <= 3 for c in self.cut_rows):
                continue
            ends = []
            for s in self.stems:
                if s.dir != d or not s.heads or s.small:
                    continue
                y = s.y1 if d == "down" else s.y0
                if abs(y - edge) > 0.5 * il:
                    continue
                if beam is not None:
                    ya, yb = (y - 1.2 * il, y + 1) if d == "down" else (y - 1, y + 1.2 * il)
                    xa, xb = int(max(0, s.x - 0.3 * il)), int(min(self.W, s.x + 0.3 * il + 1))
                    win = beam[int(max(0, ya)):int(min(self.H, yb)), xa:xb]
                    if win.size and win.mean() > 0.15:
                        continue               # it ends on a beam: a real end
                ends.append(y)
            if len(ends) >= 3 and max(ends) - min(ends) <= 4:
                out.append(int(round(max(ends))) if d == "down" else int(round(min(ends))))
        return out

    def _head_at_cut(self, heads):
        """A stemless black head touching a band cut or the image's top or
        bottom: its stem (and any beams or flags) is beyond the edge.
        Regression: bench 0251 (a low bass note sliced by the band edge,
        no stem left, read as a quarter in a run of 16ths)."""
        il = self.il
        cuts = list(self.cut_rows or []) + [0, self.H]
        return any(abs(h.y - c) <= 0.9 * il for h in heads for c in cuts)

    def _at_cut(self, s):
        """The stem's beams touch a band cut."""
        if not self.cut_rows or s.stack is None:
            return False
        (oa, ob), _, _ = s.stack
        return any(oa - 2 <= y <= ob + 2 for y in self.cut_rows)

    def _stem_cut(self, s):
        """The stem's free end runs into a band cut or the image edge: its
        beams or flags, if any, are beyond it."""
        if s is None or s.dir is None:
            return False
        y = s.y0 if s.dir == "up" else s.y1
        if y <= 2 or y >= self.H - 3:
            return True
        return any(abs(y - c) <= 3 for c in (self.cut_rows or []))

    def _runs(self, lab, xa, xb, ya, yb, frac=0.5):
        """Vertical runs of beam pixels in columns [xa, xb), rows [ya, yb)
        (a row counts when at least `frac` of its columns are beam)."""
        H, W = lab.shape
        a, b = int(max(0, math.floor(xa))), int(min(W, math.ceil(xb)))
        if b <= a:
            a = int(min(W - 1, max(0, xa)))
            b = a + 1
        y0, y1 = int(max(0, ya)), int(min(H, yb))
        if y1 <= y0:
            return []
        prof = (lab[y0:y1, a:b] > 0).mean(1) >= frac - 1e-9
        runs = []
        y, n = 0, len(prof)
        while y < n:
            if prof[y]:
                st = y
                while y < n and prof[y]:
                    y += 1
                runs.append((y0 + st, y0 + y))
            else:
                y += 1
        return runs

    def _stem_stack(self, lab, s, reach=False):
        """The beams stacked on a stem's free end, measured on its column:
        the run that touches the end (it may end on the outer or on an inner
        beam of the stack: engravers stop inner stems anywhere in it) and the
        runs stacked on it a beam gap apart. Returns (runs, outermost run) or
        None."""
        il = self.il
        ye = s.end_y()
        hy = [h.y for h, _ in s.heads]
        # (down to the heads: a short stem's inner beams may sit on its top head)
        if s.dir == "up":
            ya = ye - 3.5 * il
            yb = min(min(hy) - 0.3 * il, ye + 4.5 * il) if hy else ye + 4.5 * il
        else:
            ya = max(max(hy) + 0.3 * il, ye - 4.5 * il) if hy else ye - 4.5 * il
            yb = ye + 3.5 * il
        # the stem's column, either side: a beam ends at the centre of its last stem
        hw = max(2.0, 0.15 * il)
        runs = self._runs(lab, s.x - hw, s.x + hw + 1, ya, yb, frac=0.25)
        runs = [r for r in runs if r[1] - r[0] >= 2]
        if not runs:
            return None
        # touching the end, on its inner side (a beam just beyond the end belongs to something else)
        if s.dir == "up":
            lo, hi = ye - 0.25 * il, ye + 0.45 * il
        else:
            lo, hi = ye - 0.45 * il, ye + 0.25 * il
        # ... and reaching past the end into the stem's side by a little (a
        # beam whose edge only meets the stem's tip lies beyond it)
        dip = 0.1 * il
        if s.dir == "up":
            touch = [k for k, (a, b) in enumerate(runs) if a <= hi and b >= lo and b >= ye + dip]
        else:
            touch = [k for k, (a, b) in enumerate(runs) if a <= hi and b >= lo and a <= ye - dip]
        if not touch:
            k = None if reach else self._beam_beyond(lab, s, runs, hw)
            if k is None:
                return None
            # the stem the net drew short of its beam reaches it
            if s.dir == "up":
                s.y0 = min(s.y0, (runs[k][0] + runs[k][1]) / 2)
            else:
                s.y1 = max(s.y1, (runs[k][0] + runs[k][1]) / 2)
            return self._stem_stack(lab, s, reach=True)
        k0 = min(touch, key=lambda k: abs((runs[k][0] + runs[k][1]) / 2 - ye))
        gap = 0.45 * il
        H, W = lab.shape
        cx0, cx1 = int(max(0, s.x - hw)), int(min(W, s.x + hw + 1))
        other = "down" if s.dir == "up" else "up"

        def label(k):
            v = lab[runs[k][0]:runs[k][1], cx0:cx1]
            v = v[v > 0]
            return int(np.bincount(v).argmax()) if v.size else None

        def foreign(k, k_in):
            """Run k lies beyond run k_in: not of this stack when only stems
            of the other direction end on it, or when it does not span the
            beam it would cover (an outer beam spans every beam inside it)."""
            d, c = label(k), label(k_in)
            if d is None:
                return False
            if self._touch_dirs.get(d, set()) == {other}:
                return True
            if c is not None and d != c:
                (a0, a1), (b0, b1) = self._beam_span.get(d, (0, 0)), self._beam_span.get(c, (0, 0))
                if a0 > b0 + 0.3 * il or a1 < b1 - 0.3 * il:
                    return True
            return False
        a = b = k0
        if s.dir == "up":      # outward = upwards (lower indices)
            while a > 0 and runs[a][0] - runs[a - 1][1] <= gap and not foreign(a - 1, a):
                a -= 1
            while b < len(runs) - 1 and runs[b + 1][0] - runs[b][1] <= gap:
                b += 1
        else:
            while a > 0 and runs[a][0] - runs[a - 1][1] <= gap:
                a -= 1
            while b < len(runs) - 1 and runs[b + 1][0] - runs[b][1] <= gap and not foreign(b + 1, b):
                b += 1
        stack = runs[a:b + 1]
        outer = stack[0] if s.dir == "up" else stack[-1]
        return stack, outer, ya, yb

    def _beam_beyond(self, lab, s, runs, hw):
        """Index of a beam run lying just beyond the stem's free end (at most
        0.6 spaces past it) that stems of its direction end on, the stem
        inside the beam's length: the net drew the stem short of its beam (a
        thin stem fading by the beam). None if there is none. Regression:
        OLiMPiC dev, sextuplet 16ths whose stems stopped 0.15-0.55 spaces
        short of their beams: read as quarters, the groups split, no
        sextuplet offered, the bars overfull and notes dropped."""
        il = self.il
        ye = s.end_y()
        H, W = lab.shape
        cx0, cx1 = int(max(0, s.x - hw)), int(min(W, s.x + hw + 1))

        def label(k):
            v = lab[runs[k][0]:runs[k][1], cx0:cx1]
            v = v[v > 0]
            return int(np.bincount(v).argmax()) if v.size else None

        def ours(k):
            # the run, or one stacked beyond it (the outer beam the other
            # stems end on), a beam of this direction's stems over this column
            step = -1 if s.dir == "up" else 1
            while True:
                lbl = label(k)
                x0, x1 = self._beam_span.get(lbl, (0, 0))
                if s.dir in self._touch_dirs.get(lbl, set()) and x0 - 0.3 * il <= s.x <= x1 + 0.3 * il:
                    return True
                n = k + step
                if not (0 <= n < len(runs)) or (runs[n][0] - runs[k][1] if step > 0 else runs[k][0] - runs[n][1]) > 0.45 * il:
                    return False
                k = n
        best = None
        for k, (a, b) in enumerate(runs):
            g = (ye - b) if s.dir == "up" else (a - ye)
            if not (-0.1 * il < g <= 0.6 * il) or b - a < 0.3 * il or not ours(k):
                continue
            if best is None or g < best[0]:
                best = (g, k)
        return best[1] if best else None

    def _stem_touch(self, lab, s):
        """Label of the beam run the stem's free end touches (or None)."""
        il = self.il
        ye = s.end_y()
        hw = max(2.0, 0.15 * il)
        if s.dir == "up":
            lo, hi = ye - 0.25 * il, ye + 0.45 * il
        else:
            lo, hi = ye - 0.45 * il, ye + 0.25 * il
        H, W = lab.shape
        if s.dir == "up":
            lo = max(lo, ye + 0.1 * il)
        else:
            hi = min(hi, ye - 0.1 * il)
        y0, y1 = int(max(0, lo)), int(min(H, hi + 1))
        x0, x1 = int(max(0, s.x - hw)), int(min(W, s.x + hw + 1))
        v = lab[y0:y1, x0:x1]
        v = v[v > 0]
        return int(np.bincount(v).argmax()) if v.size else None

    def _chain(self, runs, seed, inward=None):
        """The runs stacked on run `seed` (index) a beam gap apart; with
        inward="up"/"down" (the stem direction) only those on the heads' side
        of the seed (the seed being the stem's outermost beam)."""
        gap = 0.45 * self.il
        a = b = seed
        if inward != "up":
            while a > 0 and runs[a][0] - runs[a - 1][1] <= gap:
                a -= 1
        if inward != "down":
            while b < len(runs) - 1 and runs[b + 1][0] - runs[b][1] <= gap:
                b += 1
        return runs[a:b + 1]

    def _stack_runs(self, lab, s, xa, xb):
        """The runs of the stem's stack in columns [xa, xb): those chained to
        the outermost beam of the stem."""
        il = self.il
        if s.stack is None:
            return []
        (oa, ob), ya, yb = s.stack
        runs = [r for r in self._runs(lab, xa, xb, ya, yb) if r[1] - r[0] >= 2]
        ov = [(min(b, ob) - max(a, oa), k) for k, (a, b) in enumerate(runs)]
        ov = [(o, k) for o, k in ov if o > -0.2 * il]
        if not ov:
            return []
        return self._chain(runs, max(ov)[1], inward=s.dir)

    def _count_runs(self, lab, s, xa, xb, beam_th, outside=()):
        """Beams of the stem's stack in columns [xa, xb) (a beamlet or the
        end of a beam may reach only one side of the stem)."""
        runs = self._stack_runs(lab, s, xa, xb)
        if not runs:
            return 0
        gap = getattr(self, "beam_pitch", 1.5 * beam_th) - beam_th
        # a thin run stacked on a full beam that runs on past the group's end
        # stem is a slur or tie arriving on the beam, read as beam where it
        # touches it (a beam ends at its end stems; a beam thinned by the
        # crop or a small notes' group is thin along the whole group)
        w = max(2.0, 0.2 * self.il)
        full = bool(outside) and any(
            b - a >= 0.85 * beam_th
            for rr in (runs, self._stack_runs(lab, s, s.x - w, s.x), self._stack_runs(lab, s, s.x, s.x + w))
            for a, b in rr)
        n = 0
        for a, b in runs:
            h = b - a
            if h < 0.4 * beam_th:
                continue
            if full and h < 0.6 * beam_th and any(self._run_goes_on(lab, s, a, b, o) for o in outside):
                continue
            n += max(1, int(round((h + gap) / (beam_th + gap))))
        return n

    def _run_goes_on(self, lab, s, a, b, cols):
        """Whether the beam component of run [a, b) at the stem also covers
        rows a..b (a little slack: a slur curves) in columns `cols`."""
        H, W = lab.shape
        w = max(2.0, 0.2 * self.il)
        x0, x1 = int(max(0, s.x - w)), int(min(W, s.x + w + 1))
        v = lab[a:b, x0:x1]
        v = v[v > 0]
        if v.size == 0:
            return False
        lbl = int(np.bincount(v).argmax())
        c0, c1 = int(max(0, math.floor(cols[0]))), int(min(W, math.ceil(cols[1])))
        if c1 <= c0:
            return False
        r0, r1 = int(max(0, a - 2)), int(min(H, b + 2))
        hit = (lab[r0:r1, c0:c1] == lbl).any(0)
        return hit.mean() >= 0.6

    # ------------------------------------------------------------------ flags
    def _flags(self):
        il = self.il
        for g in self.glyphs("flag_", min_score=0.35):
            n = FLAG_N.get("_".join(g.cls.split("_")[:2]), 1)
            up = g.cls.endswith("_up")
            best = None
            for s in self.stems:
                if not s.heads:
                    continue
                if abs(g.x0 - s.x) > 0.6 * il:
                    continue
                ye = s.y0 if up else s.y1
                if not (g.y0 - 0.8 * il <= ye <= g.y1 + 0.8 * il):
                    continue
                d = abs(g.x0 - s.x) + abs((g.y0 if up else g.y1) - ye) * 0.5
                if best is None or d < best[0]:
                    best = (d, s)
            if best is not None:
                s = best[1]
                s.flags = max(s.flags, n)
                s.flag_score = max(getattr(s, "flag_score", 0.0), g.score)

    # ------------------------------------------------------------------ dots
    def _dots(self):
        il = self.il
        dots = sorted(self.glyphs("dot_augmentation", min_score=0.35), key=lambda g: g.cx)
        self.dot_owner = {}
        self._rest_dots = {}
        self._rest_dot_score = {}
        rests = self.glyphs("rest_", min_score=0.3)
        for g in dots:
            # a dot just right of another dot on its row: a double dot
            prev = [(id(o), o) for o in dots if o is not g and 0.25 * il < g.cx - o.cx <= 1.0 * il
                    and abs(o.cy - g.cy) < 0.3 * il and id(o) in self.dot_owner]
            if prev:
                owner = self.dot_owner[prev[0][0]]
                self.dot_owner[id(g)] = owner
                kind, obj, row = owner
                if kind == "head":
                    obj.dots = max(obj.dots, 2)
                else:
                    self._rest_dots[id(obj)] = 2
                continue
            best = None
            for h in self.heads:
                dx = g.cx - h.x1
                if not (0.0 <= dx <= 3.0 * il):
                    continue
                dy = h.y - g.cy
                if not (-0.75 * il <= dy <= 0.85 * il):
                    continue
                # a head in a space has its dot on its row; a head on a line
                # in the space above (below for a lower voice)
                on_line = h.staff is not None and h.step % 2 == 0
                err = min(abs(dy - 0.5 * il), abs(dy + 0.5 * il)) if on_line else abs(dy)
                d = dx / il + 4 * err / il
                if best is None or d < best[0]:
                    best = (d, "head", h)
            for r in rests:
                dx = g.cx - r.x1
                if not (0.0 <= dx <= 1.5 * il) or not (r.y0 - 0.5 * il <= g.cy <= r.y1 + 0.3 * il):
                    continue
                # a rest's dot sits within its height
                out = max(0.0, min(r.y0 + 0.2 * il, r.cy) - g.cy, g.cy - max(r.y1 - 0.2 * il, r.cy))
                d = dx / il + 0.5 + 4 * out / il
                if best is None or d < best[0]:
                    best = (d, "rest", r)
            if best is None:
                continue
            _, kind, obj = best
            self.dot_owner[id(g)] = (kind, obj, g.cy)
            if kind == "head":
                obj.dots = max(obj.dots, 1)
                obj.dot_score = max(getattr(obj, "dot_score", 0.0), g.score)
            else:
                self._rest_dots[id(obj)] = max(1, self._rest_dots.get(id(obj), 0))
                self._rest_dot_score[id(obj)] = max(self._rest_dot_score.get(id(obj), 0.0), g.score)
        # a head of a chord whose dot sits by another head in the chord (dots of a
        # chord are drawn by each head; the chord is dotted if any head is)

    # ------------------------------------------------------------------ accidentals
    def _accidentals(self):
        il = self.il
        for g in self.glyphs("acc_", min_score=0.35):
            if id(g) in self.keysig_ids:
                continue
            s = self.staff_of(g.cx, g.cy)
            cy, gh = g.cy, g.h
            # an accidental sliced by the band edge: its box is only the part
            # left in the image; restore its usual height on the cut side
            full = ACC_H.get(g.cls, 2.6) * il
            if gh < 0.9 * full:
                if any(abs(g.y1 - y) <= 2 for y in self.cut_rows) or g.y1 >= self.H - 2:
                    cy, gh = g.y0 + full / 2, full
                elif any(abs(g.y0 - y) <= 2 for y in self.cut_rows) or g.y0 <= 1:
                    cy, gh = g.y1 - full / 2, full
            yref = cy + ACC_YREF.get(g.cls, 0) * gh
            best = None
            for h in self.heads:
                if h.staff is None:
                    continue
                dx = h.x0 - g.x1
                if not (-0.35 * il <= dx <= 4.0 * il):
                    continue
                sf = self.sys.staves[h.staff].step_f(g.cx, yref)
                if abs(sf - h.stepf) > 0.6:
                    continue
                if h.small != (g.h < 1.6 * il and g.cls != "acc_sharp" and False):
                    pass
                d = dx + 4 * abs(sf - h.stepf)
                if best is None or d < best[0]:
                    best = (d, h)
            if best is None:
                continue
            h = best[1]
            if h.acc is None or best[0] < h.acc[1]:
                h.acc = (g.cls, best[0], g.score, g.x0)

    # ------------------------------------------------------------------ rests
    def _rests(self):
        il = self.il
        self.rest_objs = []
        for g in self.glyphs("rest_", min_score=0.35):
            s = self.staff_of(g.cx, g.cy)
            if s is None:
                continue
            typ = REST_TYPE.get(g.cls, "quarter")
            if g.cls == "rest_whole" and g.h >= 0.8 * il and g.w <= 0.75 * il:
                # a block filling a space, taller than wide: a breve rest
                typ = "breve"
            stf = self.sys.staves[s]
            if g.cls in ("rest_whole", "rest_half"):
                # whole rest hangs from a line, half rest sits on one
                sf = stf.step_f(g.cx, g.cy)
                frac = sf - math.floor(sf)
                # centre of a whole rest is ~0.25 il below a line: step frac ~0.5 below an even step
                # (rely on the class unless the position is unambiguous)
                pass
            self.rest_objs.append({"g": g, "staff": s, "type": typ, "dots": self._rest_dots.get(id(g), 0), "dot_score": self._rest_dot_score.get(id(g), 0.0),
                                   "x": g.cx, "y": g.cy, "x0": g.x0, "multi": g.cls == "rest_multi"})
        # duplicates
        self.rest_objs.sort(key=lambda r: -r["g"].score)
        keep = []
        for r in self.rest_objs:
            if any(abs(r["x"] - o["x"]) < 0.5 * il and abs(r["y"] - o["y"]) < 0.5 * il for o in keep):
                continue
            keep.append(r)
        self.rest_objs = sorted(keep, key=lambda r: r["x"])

    # ------------------------------------------------------------------ ties
    def _ties(self):
        il = self.il
        mt = self.bin("tie")
        ms_ = self.bin("slur")
        self.pending_ties_out = []
        if mt is None and ms_ is None:
            return
        # The barline (or a stem) that cuts a tie is bridged. A tie across a
        # barline often comes out part slur, part tie: an arc made of both
        # joins two notes when they are neighbours of one pitch, end to end
        # (an arc read all slur stays a slur: slurs over two repeated notes
        # are common).
        shape = self.img.shape[:2]
        tie_m = mt if mt is not None and mt.shape == shape else np.zeros(shape, bool)
        slur_m = ms_ if ms_ is not None and ms_.shape == shape else np.zeros(shape, bool)
        k = max(3, int(round(0.45 * il)))
        ker = np.ones((3, k), np.uint8)
        arcs = []
        comps, lab = _components(cv2.morphologyEx(tie_m.astype(np.uint8), cv2.MORPH_CLOSE, ker) > 0, 8)
        for (x, y, w, h, a, i) in comps:
            arcs.append((x, y, w, h, (lab[y:y + h, x:x + w] == i) & tie_m[y:y + h, x:x + w], False))
        if slur_m.any() and tie_m.any():
            both = tie_m | slur_m
            comps, lab = _components(cv2.morphologyEx(both.astype(np.uint8), cv2.MORPH_CLOSE, ker) > 0, 8)
            for (x, y, w, h, a, i) in comps:
                sub = (lab[y:y + h, x:x + w] == i) & both[y:y + h, x:x + w]
                nt = int((sub & tie_m[y:y + h, x:x + w]).sum())
                ns = int((sub & slur_m[y:y + h, x:x + w]).sum())
                if nt >= 0.15 * (nt + ns) and ns >= 0.15 * (nt + ns):
                    arcs.append((x, y, w, h, sub, True))
        if slur_m.any():
            # an arc read all slur from a note over the barline to the next
            # note of its pitch: a tie (a slur would not join two repeated notes
            # across a barline end to end)
            comps, lab = _components(cv2.morphologyEx(slur_m.astype(np.uint8), cv2.MORPH_CLOSE, ker) > 0, 8)
            for (x, y, w, h, a, i) in comps:
                if w <= 12 * il:
                    arcs.append((x, y, w, h, (lab[y:y + h, x:x + w] == i) & slur_m[y:y + h, x:x + w], "bar"))
        bar_xs = [b["x"] for b in self.bars]
        cands, loose = [], []
        for ci, (x, y, w, h, sub, slurish) in enumerate(arcs):
            if w < 0.6 * il or not sub.any():
                continue
            cols = np.nonzero(sub.any(0))[0]
            c0, c1 = cols.min(), cols.max()
            ys0 = np.nonzero(sub[:, c0])[0]
            ys1 = np.nonzero(sub[:, c1])[0]
            lx, ly = x + c0, y + float(ys0.mean())
            rx, ry = x + c1 + 1, y + float(ys1.mean())
            left = self._tie_end(lx, ly, "left")
            right = self._tie_end(rx, ry, "right")
            n = 0
            for hl in left:
                for hr in right:
                    if hl is hr or hl.staff != hr.staff or hl.step != hr.step or hr.x <= hl.x:
                        continue
                    # a tie's ends sit from the head's centre (placed over or
                    # under it) to just past its edge (placed beside it); a
                    # tie spanning less than the gap between two heads joins
                    # nearer ones
                    ml = [q for st, _ in hl.stems for q, _ in st.heads] or [hl]
                    mr = [q for st, _ in hr.stems for q, _ in st.heads] or [hr]
                    dl = max(0.0, hl.x - 0.2 * il - lx, lx - max(q.x1 for q in ml) - 0.4 * il)
                    dr = max(0.0, min(q.x0 for q in mr) - 0.4 * il - rx, rx - hr.x - 0.2 * il)
                    d = (dl + dr + abs(hl.y - ly) + abs(hr.y - ry)
                         + 0.1 * (abs(hl.x1 - lx) + abs(hr.x0 - rx)))
                    if slurish:
                        # taken for a slur: a tie only from a note to the
                        # next one of its pitch, end to end
                        if dl > 0.5 * il or dr > 0.5 * il:
                            continue
                        if any(h.staff == hl.staff and hl.x1 < h.x < hr.x0 and h not in ml and h not in mr
                               and abs(h.y - hl.y) <= 2.0 * il for h in self.heads):
                            continue
                        if slurish == "bar":
                            if not any(hl.x1 < bx < hr.x0 for bx in bar_xs):
                                continue
                            d += 0.5 * il
                    cands.append((d, ci, hl, hr, (x, y, w, sub)))
                    n += 1
            if not n and not slurish:
                loose.append((left, right, lx, ly, rx, ry))
        # one tie per head end: the ties of a chord lie close together, so a
        # tie takes its nearest same-pitch pair among the heads still free
        used = set()
        for d, ci, hl, hr, (x, y, w, sub) in sorted(cands, key=lambda t: t[0]):
            if ci in used or hl.tie_to is not None or hr.tie_from is not None:
                continue
            used.add(ci)
            # consecutive ties touching at the heads between them form
            # one component: the same-pitch heads it passes split it
            mid = []
            dirs = {st.dir for st, _ in hl.stems + hr.stems if st.dir}
            # the arc's sag from the chord joining its ends, per column: two
            # ties meeting at a head dip back to it there; one tie passing
            # another voice's head keeps sagging
            colsum = sub.sum(0)
            rowm = np.where(colsum > 0, (sub * np.arange(sub.shape[0])[:, None]).sum(0) / np.maximum(colsum, 1), np.nan)
            cc = np.nonzero(colsum)[0]
            sag = None
            if cc.size >= 3:
                c0_, c1_ = cc[0], cc[-1]
                base = rowm[c0_] + (rowm[c1_] - rowm[c0_]) * (np.arange(sub.shape[1]) - c0_) / max(1, c1_ - c0_)
                sag = np.abs(rowm - base)

            def _mx(a):
                a = a[~np.isnan(a)]
                return float(a.max()) if a.size else 0.0

            def cusp(c):
                if sag is None:
                    return True
                lm, rm_ = _mx(sag[:max(0, c - 2)]), _mx(sag[c + 3:])
                if not (lm >= 0.3 * il and rm_ >= 0.3 * il):
                    return True         # flat: cannot tell, split
                near = sag[max(0, c - 2):c + 3]
                near = near[~np.isnan(near)]
                return near.size == 0 or float(near.min()) <= 0.5 * min(lm, rm_)
            for h in self.heads:
                if h is hl or h is hr or h.staff != hl.staff or h.step != hl.step:
                    continue
                if not (hl.x < h.x < hr.x):
                    continue
                if len(dirs) == 1 and any(st.dir and st.dir not in dirs for st, _ in h.stems):
                    continue        # another voice's note of that pitch: the tie passes it
                c = int(round(h.x)) - x
                if not (0 <= c < w):
                    continue
                rows = np.nonzero(sub[:, c])[0]
                if not rows.size:
                    # two ties meeting at a head often leave a gap right over
                    # it, which the closing bridged: the arc on either side of
                    # the gap is where they meet. Regression (a real score,
                    # an eighth tied to a quarter tied to a half, a
                    # 4-pixel gap over the quarter; the eighth was tied to the
                    # half and the quarter played again)
                    lc = next((j for j in range(c - 1, max(-1, c - k - 1), -1) if colsum[j]), None)
                    rc = next((j for j in range(c + 1, min(w, c + k + 1)) if colsum[j]), None)
                    if lc is not None and rc is not None:
                        rows = np.concatenate([np.nonzero(sub[:, lc])[0], np.nonzero(sub[:, rc])[0]])
                if rows.size and abs(y + float(rows.mean()) - h.y) <= 1.2 * il and cusp(c):
                    mid.append(h)
            chain = [hl] + sorted(mid, key=lambda h: h.x) + [hr]
            for ha, hb in zip(chain, chain[1:]):
                ha.tie_to, hb.tie_from = hb, ha
        # the two ends of one tie whose middle was lost (over a barline): a
        # piece leaving a note, another reaching the next note of its pitch
        outs = [t for t in loose if t[0] and not t[1]]
        ins = [t for t in loose if t[1] and not t[0]]
        paired = set()
        for a in outs:
            best = None
            for b in ins:
                if id(b) in paired or not (0 < b[2] - a[4] <= 6.0 * il) or abs(a[5] - b[3]) > 1.0 * il:
                    continue
                for hl in a[0]:
                    for hr in b[1]:
                        if (hl.staff != hr.staff or hl.step != hr.step or hr.x <= hl.x
                                or isinstance(hl.tie_to, Head) or isinstance(hr.tie_from, Head)):
                            continue
                        if any(h.staff == hl.staff and h.step == hl.step and hl.x < h.x < hr.x for h in self.heads):
                            continue
                        d = abs(hl.x1 - a[2]) + abs(hr.x0 - b[4]) + abs(hl.y - a[3]) + abs(hr.y - b[5])
                        if best is None or d < best[0]:
                            best = (d, b, hl, hr)
            if best is not None:
                _, b, hl, hr = best
                hl.tie_to, hr.tie_from = hr, hl
                paired |= {id(a), id(b)}
        loose = [t for t in loose if id(t) not in paired]
        self._complete_chord_ties()
        for left, right, lx, ly, rx, ry in loose:
            if left and not right and rx >= self._sys_right() - 1.5 * il:
                hl = min(left, key=lambda q: abs(q.x1 - lx) + abs(q.y - ly))
                if hl.tie_to is None:
                    hl.tie_to = "out"
            elif right and not left and lx <= self._first_music_x(right[0].staff) + 0.5 * il:
                hr = min(right, key=lambda q: abs(q.x0 - rx) + abs(q.y - ry))
                if hr.tie_from is None:
                    hr.tie_from = "in"

    def _complete_chord_ties(self):
        """A chord tied to the same chord ties every note: when two or more of
        its notes (at least half) are tied to the next chord with the same
        notes, the note whose tie was missed (a short tie squeezed between
        close chords, merged with its neighbour's) is tied too."""
        def mates(h):
            return [q for st, _ in h.stems for q, _ in st.heads]
        done = set()
        for h in self.heads:
            if not isinstance(h.tie_to, Head):
                continue
            A, B = mates(h), mates(h.tie_to)
            if not A or not B or id(A[0]) in done:
                continue
            done.add(id(A[0]))
            if len(A) != len(B) or sorted(q.step for q in A) != sorted(q.step for q in B):
                continue
            pairs = [q for q in A if isinstance(q.tie_to, Head) and q.tie_to in B]
            if len(pairs) < 2 or 2 * len(pairs) < len(A):
                continue
            for q in A:
                if q.tie_to is None:
                    r = [b for b in B if b.step == q.step and b.tie_from is None and b.staff == q.staff]
                    if len(r) == 1:
                        q.tie_to, r[0].tie_from = r[0], q

    def _sys_right(self):
        return max(s.x1 for s in self.sys.staves)

    def _first_music_x(self, s):
        return self.first_x.get(s, 0)

    def _tie_end(self, tx, ty, side):
        il = self.il
        out = []
        for h in self.heads:
            # a head set aside in a chord (a second) has its tie start past
            # the chord's other heads
            mates = [q for st, _ in h.stems for q, _ in st.heads] or [h]
            if side == "left":
                if not (h.x - 0.2 * il <= tx <= max(q.x1 for q in mates) + 1.2 * il):
                    continue
            else:
                if not (min(q.x0 for q in mates) - 1.2 * il <= tx <= h.x + 0.2 * il):
                    continue
            # a flat tie over (or under) a head ends up to ~2.5 spaces from (past
            # a stem or ledger lines); the pairing takes the nearest same-step pair
            if abs(h.y - ty) > 2.5 * il:
                continue
            out.append(h)
        return out

    # ------------------------------------------------------------------ ottava
    def _ottavas(self):
        il = self.il
        self.ottava_spans = []     # (staff, x0, x1, shift)
        m = self.bin("ottava_line")
        segs = []
        if m is not None:
            comps, lab = _components(m, 3)
            for x, y, w, h, a, i in comps:
                # the line's row; a hook at its end points to the staff (down: the
                # staff is below, an 8va/15ma; up: above, a bassa)
                sub = lab[y:y + h, x:x + w] == i
                row = y + int(np.argmax(sub.sum(1)))
                hook = 0
                if h >= 0.6 * il:
                    below, above = y + h - 1 - row, row - y
                    hook = 1 if below >= 0.5 * il and below > above else -1 if above >= 0.5 * il and above > below else 0
                segs.append([x, float(row), x + w, h, hook])
        segs.sort()
        lines = []
        for sg in segs:
            for ln in lines:
                if abs(ln[1] - sg[1]) <= 0.6 * il and 0 <= sg[0] - ln[2] <= 2.5 * il:
                    ln[2] = max(ln[2], sg[2])
                    ln[4] = sg[4] or ln[4]
                    break
            else:
                lines.append(list(sg))
        used = set()

        def placed(sign, gx, gy):
            """The staff a mark at (gx, gy) belongs to when it is above (sign > 0)
            or below (sign < 0) it: (staff index, distance) or (None, inf)."""
            best, bd = None, 1e9
            for s in self.sys.staves:
                d = (s.top_at(gx) - gy) if sign > 0 else (gy - s.bottom_at(gx))
                if -1.0 * il <= d < bd:
                    best, bd = s.index, d
            return best, bd

        for g in self.glyphs("ottava_", min_score=0.4):
            shift = OTTAVA[g.cls]
            x_end, hook = g.x1, 0
            for k, ln in enumerate(lines):
                if k in used:
                    continue
                if abs(ln[1] - g.cy) <= 1.2 * il and -0.5 * il <= ln[0] - g.x1 <= 2.0 * il:
                    x_end = max(x_end, ln[2])
                    hook = ln[4] or hook
                    used.add(k)
            if x_end <= g.x1:
                # no line found in the mask: follow its dashes in the image
                dl = self._ottava_dashes(g)
                if dl is not None:
                    x_end, hook = dl
            # the mark's text ("8", "(8)", "8va") does not always say which way:
            # the end hook does, else where the mark sits (nothing goes 8va
            # below the bottom staff or 8vb above the top one)
            if hook and hook * shift < 0:
                shift = -shift
            best, bd = placed(shift, g.cx, g.cy)
            if best is not None and not hook:
                # a bare "8" reads either way. An ottava line runs just past
                # the notes it moves (8va above its staff's highest, 8vb below
                # its lowest): when the other reading's staff has its notes
                # clearly nearer the line, it is that staff's. Regression:
                # bench 0144 (an "8" 2 spaces under the upper bass staff, read
                # 8va, raised the lower staff an octave).
                alt, _ = placed(-shift, g.cx, g.cy)
                if alt is not None and alt != best and \
                        self._ottava_gap(alt, -shift, g.cy, g.x0, x_end) < \
                        0.5 * self._ottava_gap(best, shift, g.cy, g.x0, x_end):
                    best, shift = alt, -shift
                    self.log.append(f"ottava mark at x={g.cx:.0f} read as {'8va' if shift > 0 else '8vb'} "
                                    f"from its place")
            if best is None:
                alt, ad = placed(-shift, g.cx, g.cy)
                if alt is not None and not hook:
                    best, shift = alt, -shift
                    self.log.append(f"ottava mark at x={g.cx:.0f} read as {'8va' if shift > 0 else '8vb'} from its place")
                else:
                    best = self.staff_of(g.cx, g.cy)
            self.ottava_spans.append((best, g.x0, x_end + 0.5 * il, shift))
        # a line continuing from the previous system (no number at its start)
        for s, shift in (self.state.get("ottava") or {}).items():
            s = int(s)
            if s >= self.n or not shift:
                continue
            x_end = None
            for k, ln in enumerate(lines):
                if k in used:
                    continue
                stf = self.sys.staves[s]
                near = (stf.top_at(ln[0]) - ln[1]) if shift > 0 else (ln[1] - stf.bottom_at(ln[0]))
                if -1.0 * il <= near <= 8 * il and ln[0] <= self._first_music_x(s) + 2 * il:
                    x_end = ln[2] if x_end is None else max(x_end, ln[2])
                    used.add(k)
            if x_end is not None:
                self.ottava_spans.append((s, 0.0, x_end + 0.5 * il, shift))
        self.ottava_out = {}
        for s, x0, x1, shift in self.ottava_spans:
            if x1 >= self._sys_right() - 1.0 * il:
                self.ottava_out[s] = shift

    def _ottava_gap(self, s, sign, y, xa, xb):
        """How far an ottava line at row y lies past the notes of staff s it
        would move (sign > 0: an 8va above them, < 0: an 8vb below): from the
        highest (lowest) head under it, or the staff's edge."""
        st = self.sys.staves[s]
        xm = 0.5 * (xa + xb)
        ys = [h.y for h in self.heads if h.staff == s and xa <= h.x <= xb]
        if sign > 0:
            return max(0.0, min(ys + [st.top_at(xm)]) - y)
        return max(0.0, y - max(ys + [st.bottom_at(xm)]))

    def _ottava_dashes(self, g):
        """The dashed line running right from an ottava mark, read from the
        image (the line mask may miss it): (x_end, hook) or None. The line
        runs along a row level with the mark: short dark runs a dash apart,
        until a gap of more than an interline; a hook at its end points to
        the staff (+1 down, -1 up)."""
        il = self.il
        H, W = self.img.shape[:2]
        dark = self.img < 160
        xa = int(g.x1 + 0.15 * il)
        xb = int(min(W, xa + 4 * il))
        if xb - xa < 2 * il:
            return None

        def runs(v):
            d = np.diff(np.concatenate(([0], v.astype(np.int8), [0])))
            return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))

        best = None
        for r in range(int(max(1, g.y0 - 0.4 * il)), int(min(H - 1, g.y1 + 0.4 * il))):
            band = dark[r - 1:r + 2, xa:xb].any(0)
            cov = float(band.mean())
            rr = runs(band)
            if not (0.25 <= cov <= 0.85) or len(rr) < 3:
                continue
            ln = sorted(b - a for a, b in rr)
            if ln[len(ln) // 2] > 1.0 * il:
                continue
            # a thin line: the rows a little above and below it are light
            off = max(3, int(0.3 * il))
            if any(0 <= y < H and dark[y, xa:xb].mean() > 0.5 * cov for y in (r - off, r + off)):
                continue
            if best is None or len(rr) > best[0]:
                best = (len(rr), r)
        if best is None:
            return None
        r = best[1]
        x, last = xa, xa
        while x < W:
            if dark[r - 1:r + 2, x].any():
                last = x
            elif x - last > 1.0 * il:
                break
            x += 1
        if last - g.x1 < 3 * il:
            return None
        x0 = int(max(0, last - 2))
        col = dark[:, x0:last + 1].any(1)
        down = up = 0
        while r + 2 + down < H and col[r + 2 + down]:
            down += 1
        while r - 2 - up >= 0 and col[r - 2 - up]:
            up += 1
        hook = 1 if down >= 0.5 * il and down > up else -1 if up >= 0.5 * il and up > down else 0
        return float(last), hook

    def ottava_at(self, s, x):
        for st, x0, x1, shift in self.ottava_spans:
            if st == s and x0 <= x <= x1:
                return shift
        return 0

    # ------------------------------------------------------------------ chords
    def _chords(self):
        """Chords (heads on a stem; stemless heads grouped by x), graces apart."""
        il = self.il
        chords = []
        for s in self.stems:
            if not s.heads:
                continue
            hs = [h for h, _ in s.heads]
            chords.append({"heads": hs, "stem": s, "small": s.small})
        loose = [h for h in self.heads if not h.stems]
        loose.sort(key=lambda h: (h.staff, h.x))
        groups = []
        for h in loose:
            for gr in groups:
                if gr[0].staff != h.staff or gr[0].small != h.small:
                    continue
                # a second sets one head beside the other, a head's width away
                # (a whole or breve head is wider than a black one)
                if any(abs(o.x - h.x) < 0.6 * il or (abs(o.step - h.step) == 1 and
                                                     abs(o.x - h.x) < max(1.5 * il, 1.2 * max(o.x1 - o.x0, h.x1 - h.x0)))
                       for o in gr):
                    gr.append(h)
                    break
            else:
                groups.append([h])
        # stemless heads drawn together but of different values belong to
        # different voices: a breve beside a whole, or a dotted whole beside
        # one with no dot anywhere it could sit (a dotted chord dots every head)
        dots = self.glyphs("dot_augmentation", min_score=0.35)

        def dot_near(h):
            return h.dots > 0 or any(0.0 <= g.cx - h.x1 <= 3.0 * il and -0.75 * il <= h.y - g.cy <= 0.85 * il
                                     for g in dots)
        split = []
        for gr in groups:
            keys = {}
            for h in gr:
                keys.setdefault((h.kind, dot_near(h)), []).append(h)
            split.extend(keys.values() if len(keys) > 1 else [gr])
        for gr in split:
            chords.append({"heads": gr, "stem": None, "small": gr[0].small})
        for c in chords:
            for h in c["heads"]:
                h.chord = c
        self.chords = chords

    # ------------------------------------------------------------------ tuplets
    def _number_reads(self):
        """{id(glyph): (number, confidence)} of the tuplet-number and
        fingering boxes, read by the text reader before the rhythm is solved
        (text.read_numbers); opts "number_reads" gives them. None for truth
        or toy detections (their classes are the numbers) or with the text
        step off."""
        o = self.opts
        if "number_reads" in o:
            return dict(o["number_reads"] or {})
        if not o.get("text", True) or self.d.source in ("truth", "toy"):
            return {}
        try:
            from . import text
            return text.read_numbers(self.img, self.d.glyphs, self.il, extra=[sp[0] for sp in self._weak_spots()])
        except Exception as e:  # noqa: BLE001
            self.log.append(f"tuplet numbers not read: {type(e).__name__}: {e}")
            return {}

    def _weak_spots(self):
        """The weak tuplet-number candidates (Detections.weak) grouped by
        place, surest first in each; places a sure number holds are left out."""
        il = self.il
        weak = [g for g in getattr(self.d, "weak", None) or () if g.cls in TUPLET_N or g.cls == "tuplet_other"]
        if not weak:
            return []
        sure = [g for g in self.d.glyphs if g.cls.startswith("tuplet_") and g.cls != "tuplet_bracket"]
        spots = []
        for g in sorted(weak, key=lambda q: -q.score):
            if any(abs(g.cx - k.cx) <= 0.5 * il and abs(g.cy - k.cy) <= 0.5 * il for k in sure):
                continue
            for sp in spots:
                if abs(g.cx - sp[0].cx) <= 0.5 * il and abs(g.cy - sp[0].cy) <= 0.5 * il:
                    sp.append(g)
                    break
            else:
                spots.append([g])
        return spots

    def _weak_numbers(self):
        """[(glyph, number)] of the weak candidates that count (WEAK_NUMBERS):
        one new tuplet-number glyph per place."""
        from . import detections as _d
        il = self.il
        out = []
        H, W = self.img.shape[:2]
        others = [g for g in self.d.glyphs if g.score >= 0.3 and g.cls != "tuplet_bracket"]
        masks = [m for m in (self.d.masks.get(n) for n in ("beam", "text", "notehead_any")) if m is not None]
        for sp in self._weak_spots():
            g = sp[0]
            r = self._num_reads.get(id(g))
            if r is None or r[1] < WEAK_CONF or r[0] not in WEAK_NUMBERS:
                continue
            if r[0] not in {TUPLET_N.get(q.cls) for q in sp} and not any(q.cls == "tuplet_other" for q in sp):
                continue            # the network did not see this number here
            x0, y0, x1, y1 = int(max(0, g.x0)), int(max(0, g.y0)), int(min(W, g.x1 + 1)), int(min(H, g.y1 + 1))
            if x1 - x0 < 2 or y1 - y0 < 2 or g.y0 < 0.3 * il or g.y1 > H - 0.3 * il:
                continue
            if float((self.img[y0:y1, x0:x1] < 128).mean()) > 0.5:
                continue            # beam or notehead ink, not a digit's strokes
            if any(float(m[y0:y1, x0:x1].mean()) >= 0.25 for m in masks):
                continue
            area = max(1e-6, g.w * g.h)
            if any(max(0.0, min(g.x1, o.x1) - max(g.x0, o.x0)) * max(0.0, min(g.y1, o.y1) - max(g.y0, o.y0))
                   > 0.3 * area for o in others):
                continue            # a rest, letter, accidental... read as a digit
            n = r[0]
            ng = _d.Glyph(f"tuplet_{n}" if f"tuplet_{n}" in TUPLET_N else "tuplet_other", g.cx, g.cy, g.w, g.h,
                          max(q.score for q in sp), None, {"weak": True})
            out.append((ng, n))
            self._weak_used.add(id(g))
        return out

    def _weak_digit_list(self):
        """The weak candidates _weak_numbers did not take whose box the text
        reader still read as a number: weak evidence for an unmarked-tuplet
        reading of the beam group they sit over (utup_weak, _digit_over),
        left to the bar's arithmetic rather than dropped."""
        from .text import NUMBER_CONF
        out = []
        for sp in self._weak_spots():
            g = sp[0]
            r = self._num_reads.get(id(g))
            if id(g) in self._weak_used or r is None or r[1] < NUMBER_CONF or not 2 <= r[0] <= 15:
                continue
            out.append(g)
        return out

    # the text reader's confidence and the network's class score are not on
    # one scale: its reading is taken over the class (as the free one of the
    # two readings) only where it is surer and very sure (OLiMPiC dev: of 16
    # disagreements read at 0.92 or more, 13 readings right, 1 class; bench:
    # a worn 3 read as a 7 at 0.89)
    def _tuplet_number(self, g):
        """The tuplet number glyph g stands for, or None: its class's number,
        or, where the text reader read another number in its box, the surer
        of the two (a 9 the network calls a 3), the other kept in
        tuplet_alt for the bar's arithmetic to choose between them; for a
        box the network could only call some tuplet number, the number the
        text reader read surely. (A "fingering" box reading a number is only
        evidence for an unmarked tuplet of the group under it: _digit_over.)"""
        from .text import NUMBER_CONF
        rc = self._num_reads.get(id(g))
        r = rc[0] if rc is not None and rc[1] >= NUMBER_CONF else None
        n = TUPLET_N.get(g.cls)
        if n is not None:
            if r == n:
                self.tuplet_read.add(id(g))
            elif r is not None and 2 <= r <= 15:
                # the two disagree: neither is sure enough to make ignoring
                # the number dearer
                sure, other = (r, n) if rc[1] > g.score and rc[1] >= READ_OVER_CLASS else (n, r)
                self.tuplet_alt[id(g)] = other
                return sure
            return n
        if g.cls == "tuplet_other" and r is not None and 2 <= r <= 15:
            self.tuplet_read.add(id(g))
            return r
        return None

    def _tuplets(self):
        il = self.il
        self.tuplet_glyphs = []
        self._num_reads = self._number_reads()
        self.tuplet_read, self.tuplet_digit_ids, self.tuplet_alt = set(), set(), {}
        numbered = [g for g in self.glyphs("tuplet_", min_score=0.4) if g.cls != "tuplet_bracket"]
        num = {id(g): self._tuplet_number(g) for g in numbered}
        self._weak_used = set()
        for g, n in self._weak_numbers():
            numbered.append(g)
            num[id(g)] = n
            self.tuplet_read.add(id(g))
        self._weak_digits = self._weak_digit_list()
        self._utup_digit = {}           # id(fingering box) -> (box, events): taken as an unmarked tuplet's number?
        brm = self.bin("tuplet_bracket")
        brackets = []
        if brm is not None:
            comps, lab = _components(brm, 4)
            boxes = [[x, y, x + w, y + h] for x, y, w, h, a, i in comps]
            # a bracket is drawn in pieces (two halves around the number, end hooks): merge
            # pieces lying on one line
            boxes.sort()
            merged = True
            while merged:
                merged = False
                out = []
                for b in boxes:
                    for o in out:
                        if b[0] - o[2] <= 3.0 * il and o[0] - b[2] <= 3.0 * il and                                 b[1] - o[3] <= 0.5 * il and o[1] - b[3] <= 0.5 * il:
                            o[0], o[1], o[2], o[3] = min(o[0], b[0]), min(o[1], b[1]), max(o[2], b[2]), max(o[3], b[3])
                            merged = True
                            break
                    else:
                        out.append(list(b))
                boxes = out
            brackets = [tuple(b) for b in boxes if b[2] - b[0] >= 1.5 * il]
        # one number per place: a digit also scored as another (a 6 read as
        # a 6 and a 5) yields to its surer reading. Regression: OLiMPiC dev,
        # the weaker 5 took five of six sextuplet 16ths, its 6 the sixth
        nums, dup = [], set()
        for g in sorted(numbered, key=lambda q: -q.score):
            if num[id(g)] is None or id(g) in self._ts_tuplet_ids:
                continue
            if any(abs(g.cx - k.cx) <= 0.5 * il and abs(g.cy - k.cy) <= 0.5 * il for k in nums):
                dup.add(id(g))
            else:
                nums.append(g)
        for g in numbered:
            n = num[id(g)]
            if n is None or id(g) in self._ts_tuplet_ids or id(g) in dup:
                continue
            br = None
            for b in brackets:
                if b[0] - 0.5 * il <= g.cx <= b[2] + 0.5 * il and b[1] - 1.0 * il <= g.cy <= b[3] + 1.0 * il:
                    br = b
                    break
            self.tuplet_glyphs.append((g, n, br))
        # a bracket whose number is gone (cut by the band edge, missed):
        # still a tuplet of the notes under it
        used = {id(br) for _, _, br in self.tuplet_glyphs if br is not None}
        self.free_brackets = [b for b in brackets if id(b) not in used]

    # ------------------------------------------------------------------ measures
    def _measure_bounds(self):
        """[(x0, x1, left bar dict or None, right bar dict or None)]"""
        il = self.il
        sx0 = min(s.x0 for s in self.sys.staves)
        sx1 = max(s.x1 for s in self.sys.staves)
        bars = [b for b in self.bars if b["x"] > sx0 + 0.8 * il or b["rep_right"]]
        # a barline before any music (system start line, start repeat after the clef/key)
        fx = min(self.first_x.values()) if self.first_x else sx1
        bounds = []
        left = None
        x = sx0
        lead = [b for b in bars if b["x1"] < fx]
        for b in lead:
            left = b
            x = b["x"]
        rest = [b for b in bars if b["x1"] >= fx]
        for b in rest:
            bounds.append((x, b["x"], left, b))
            left, x = b, b["x"]
        if sx1 - x > 2 * il:
            bounds.append((x, sx1, left, None))
        return bounds

    def _measures(self, res):
        il = self.il
        st = self.sys.staves
        state = self.state
        res.clefs = [self.init_clef[s] for s in range(self.n)]
        res.printed_clefs = [self.printed_clef[s] for s in range(self.n)]
        res.log.extend(getattr(self, "clef_notes", []))
        x_first = min(self.first_x.values()) if self.first_x else 1e9
        k0 = [kc for kc in self.key_changes if kc[0] < x_first]
        res.key = k0[-1][1] if k0 else state.get("fifths")
        res.printed_key = bool(k0)
        t0 = [tc for tc in self.time_changes if tc[0] < x_first and tc[1] is not None]
        if t0:
            res.time, res.time_symbol, res.printed_time = t0[-1][1], t0[-1][2], True
        else:
            res.time = tuple(state["time"]) if state.get("time") else None
            res.time_symbol = state.get("time_symbol")
        cur_time = res.time
        cur_key = res.key if res.key is not None else 0
        bounds = self._measure_bounds()
        pend_ties = {(int(s), int(d)): a for s, d, a in (state.get("ties") or [])}
        ottava_in = {int(k): v for k, v in (state.get("ottava") or {}).items()}
        endings_open = state.get("ending")
        measures = []
        ts_taken = []           # the time signatures read that a bar starts with
        for mi, (x0, x1, lb, rb) in enumerate(bounds):
            m = Measure(x0=x0, x1=x1)
            # time / key changes at the start of this measure
            for (xt, t, sym, xe, sure, cands) in self.time_changes:
                if (mi == 0 and xt < x1 and xt < x_first) or (mi > 0 and x0 - 0.5 * il <= xt < x1
                                                                and xt < self._first_x_in(x0, x1)):
                    if t is not None:
                        m.time, m.time_symbol = t, sym
                        cur_time = t
                        ts_taken.append(t)
                    m.ts_unsure = None if sure else (t, cands)
            for (xa, f, xe) in self.key_changes:
                if mi > 0 and x0 - 0.5 * il <= xa < x1 and xa < self._first_x_in(x0, x1):
                    m.key = f
                    cur_key = f
            if mi == 0:
                m.time = m.time if res.printed_time else None
            m.nominal = F(4 * cur_time[0], cur_time[1]) if cur_time else None
            m.cur_time = tuple(cur_time) if cur_time else None
            if lb is not None:
                if lb["rep_right"]:
                    m.rep_start = True
                    m.left_bar = "heavy-light" if lb["style"] in ("heavy-light", "heavy") else None
            if rb is not None:
                m.right_bar = rb["style"]
                if rb["rep_left"]:
                    m.rep_end = True
            # clef changes inside (and courtesy clefs at the end)
            for s in range(self.n):
                for (cx, cx0, cl, g) in self.clef_list.get(s, []):
                    if x0 < cx <= x1 + 0.5 * il and not (mi == 0 and cx < self.first_x.get(s, 1e9)):
                        if mi == 0 and cx < x_first:
                            continue
                        m.clefs.append((s + 1, cx, cl))
            measures.append(m)
        # ---- events per measure
        chord_events = []
        for c in self.chords:
            e = self._chord_event(c)
            if e is not None:
                chord_events.append(e)
        rest_events = [self._rest_event(r) for r in self.rest_objs]
        self._rest_staff_by_column(chord_events, rest_events)
        all_events = chord_events + rest_events
        for e in all_events:
            mi = self._measure_index(bounds, e.x)
            if mi is None:
                continue
            m = measures[mi]
            if e.grace:
                m.graces.append(e)
            else:
                m.events.append(e)
        # ---- pitches, measure by measure (accidentals carry through the bar)
        ties_out = []
        for mi, m in enumerate(measures):
            carry = {}
            evs = sorted(m.events + m.graces, key=lambda e: e.x)
            # one accidental before a unison of two voices (heads side by side)
            # serves both heads
            uni = {}
            hs = [n.gid for e in evs if e.kind == "chord" for n in e.notes]
            for h in hs:
                if h.acc is None:
                    continue
                for o in hs:
                    if o is not h and o.acc is None and o.staff == h.staff and o.step == h.step                             and 0 < o.x - h.x <= 1.6 * self.il and bool(o.small) == bool(h.small):
                        uni[id(o)] = h.acc
            for e in evs:
                if e.kind != "chord":
                    continue
                for n in e.notes:
                    h = n.gid
                    s = h.staff
                    clef = self.clef_at(s, h.x)
                    dia = bottom_diatonic(clef) + h.step
                    step, octave = STEPS[dia % 7], dia // 7
                    key = self.key_at(h.x)
                    if h.acc is not None:
                        alter = ACC_ALTER[h.acc[0]]
                        n.acc = ACC_XML[h.acc[0]]
                        carry[(s, dia)] = alter
                        n.psrc = "acc"
                    elif id(h) in uni:
                        alter = ACC_ALTER[uni[id(h)][0]]
                        carry[(s, dia)] = alter
                        n.psrc = "unison"
                    elif (s, dia) in carry:
                        alter = carry[(s, dia)]
                        n.psrc = "carry"
                    elif isinstance(h.tie_from, Head) and h.tie_from.note is not None:
                        alter = h.tie_from.note.alter
                        n.psrc = "tie"
                    elif h.tie_from == "in" and (s, dia) in pend_ties:
                        alter = pend_ties[(s, dia)]
                        n.psrc = "tie"
                    elif mi == 0 and (s, dia) in pend_ties and h.tie_from is None and self._is_first_on_staff(e, m):
                        alter = pend_ties[(s, dia)]
                        h.tie_from = "in"
                        n.psrc = "tie"
                    else:
                        alter = key_alter(step, key)
                        n.psrc = "key"
                    sh = self.ottava_at(s, h.x)
                    n.step, n.octave, n.alter = step, octave + sh, alter
                    n.ottava = sh
                    n.sstep = h.step
                    h.note = n
                    n.tie_start = h.tie_to is not None
                    n.tie_stop = h.tie_from is not None
                    if h.tie_to == "out":
                        ties_out.append((s, dia, alter))
        # ---- voices, candidates, solve
        for m in measures:
            m.all_events = list(m.events)
        self._simile_prep(measures, ts_taken)
        # (bars a meter is chosen by get the full search: _solve_measure)
        read_ts = bool(ts_taken)
        meter_open = bool(measures) and not read_ts and (
            not state.get("time") or bool(state.get("meter_inferred") and not state.get("meter_settled")))
        unsure = bool(state.get("meter_unsure")) or any(m.ts_unsure is not None for m in measures)
        self._meter_search = meter_open or unsure
        # unmarked triplets the bars' arithmetic asks for (_arith_triplets)
        # wait for the meter: while one is sought they make a shorter meter
        # cheap (a 4/4 bar of quarters read as 3/4 with three of them
        # triplets); a printed meter has them from the start
        self._arith_ok = not self._meter_search
        for mi, m in enumerate(measures):
            self._solve_measure(m, mi, len(measures), res)
        # no time signature read in this system and none known (or only one
        # inferred from earlier systems and not yet settled): the bars of
        # the page choose one meter together (_decide_meter). A time
        # signature read here always wins; without one the meter does not change.
        # One no bar starts with (a head read where its digits stand, before
        # it) sets no meter: the bars choose. Regression: OLiMPiC dev, a 9/8
        # beside a head misread on its digits left the system with no meter
        self.meter_open = meter_open
        if self.meter_open:
            self._decide_meter(measures, res)
        elif not read_ts and state.get("meter_inferred"):
            res.time_inferred = True
        res.meter_open = self.meter_open
        self._settle_meters(measures, res)
        if not self._arith_ok:
            self._arith_ok = True
            self._solve_again_with_arith(measures, res)
        self._drop_dear_weak_heads(measures, res)
        self._meter_search = False
        # graces: attach to principals; MusicXML beam tags per beam group
        for m in measures:
            self._attach_graces(m)
            self._beam_tags(m)
        # drop empty measures (between a prefix and the system's own start)
        measures = [m for m in measures if m.events or m.graces]
        # endings (volta brackets)
        self._endings(measures, endings_open)
        res.measures = measures
        self._pitch_conf(measures)
        self._bar_conf(measures, res)
        # ---- the state for the next system
        last_clefs = []
        for s in range(self.n):
            last_clefs.append(self.clef_at(s, 1e9))
        fx = res.key
        for (xa, f, xe) in self.key_changes:
            fx = f
        # how many systems in a row printed the key in force in full (_page_key)
        if fx != res.key:
            key_full = 1                    # changed in the system
        elif res.printed_key and not getattr(self, "key_filled", False):
            key_full = (state.get("key_full") or 0) + 1 if res.key == state.get("fifths") else 1
        else:
            key_full = (state.get("key_full") or 0) if res.key == state.get("fifths") else 0
        # the meter in force at the system's end (or a courtesy time
        # signature after its last bar)
        tm, tsym = res.time, res.time_symbol
        for m in measures:
            if m.time:
                tsym = m.time_symbol
            if m.cur_time:
                tm = tuple(m.cur_time)
        x_end = measures[-1].x1 if measures else -1e9
        courtesy = False
        for (xt, t, sym, xe, sure, cands) in self.time_changes:
            if t is not None and xt >= x_end - 0.5 * self.il:
                tm, tsym, courtesy = t, sym, True
        # how the meter at the end is known: read (no pooled evidence), or
        # inferred (with the evidence so far, settled or not)
        if read_ts or courtesy:
            meter = {"meter_inferred": False, "meter_pool": None, "meter_beam": None, "meter_settled": False}
        elif self.meter_open:
            meter = {"meter_inferred": True, "meter_pool": self.meter_pool_out, "meter_beam": self.meter_beam_out,
                     "meter_settled": self.meter_settled_out}
        else:
            meter = {k: state.get(k) for k in ("meter_inferred", "meter_pool", "meter_beam", "meter_settled")}
        # where each staff's clef at the end comes from (a clef read anywhere
        # on it settles it)
        res.clef_src = [self.clef_src[s] for s in range(self.n)]
        res.clef_seen = [bool(self.clef_list.get(s)) for s in range(self.n)]
        clef_src = ["printed" if res.clef_seen[s] else res.clef_src[s] for s in range(self.n)]
        self.state_out = {"clefs": last_clefs, "clef_src": clef_src, "fifths": fx, "key_full": key_full,
                          "time": tm, "time_symbol": tsym,
                          "ties": ties_out, "ottava": self.ottava_out,
                          "tuplet_shapes": self._tuplet_shapes_out(measures),
                          "ending": getattr(self, "ending_out", None),
                          "meters": getattr(self, "meters_out", []),
                          "meter_unsure": getattr(self, "meter_unsure_out", False), **meter}
        return res

    def clef_score_at(self, s, x):
        """How sure the clef in force at x on staff s is: its glyph's score
        (a clef carried from the previous system: 0.9; none known: 0.5)."""
        g = None
        lst = self.clef_list.get(s, [])
        fx = self.first_x.get(s, 1e9)
        for (cx, x0, cl, gg) in lst:
            if cx < x or (cx < fx and g is None):
                g = gg
        if g is not None:
            return float(g.score)
        return 0.9 if (self.state.get("clefs") or []) else 0.5

    def _pitch_conf(self, measures):
        """Each note's pitch confidence (Note.pconf, see pitch_conf): how
        likely its sounding pitch is right. Its features stay in Note.pfeat."""
        for m in measures:
            notes = [n for e in m.events if e.kind == "chord" for n in e.notes]
            notes += [n for e in m.events for g in e.graces for n in g.notes]
            notes += [n for g in m.graces for n in getattr(g, "notes", [])]
            for n in notes:
                h = n.gid
                if not isinstance(h, Head):
                    continue
                f = {"head": float(h.g.score),
                     "frac": abs(h.stepf - h.step) if h.stepf is not None else 0.0,
                     "acc": float(h.acc[2]) if n.psrc == "acc" and h.acc is not None and len(h.acc) > 2 else None,
                     "clef": self.clef_score_at(h.staff, h.x),
                     "out": h.stepf is not None and not (-1.6 <= h.stepf <= 9.6),
                     "bar": float(getattr(m, "heur_conf", m.conf))}
                n.pfeat = f
                n.pconf = pitch_conf(n.psrc, f)

    def _settle_meters(self, measures, res):
        """A time signature the net did not read for sure (a font it does not
        know: a piece that changes 7/8, 6/8, 3/8, 4/8, 3/4, 4/4 bar by
        bar in a jazz hand, its 6 read as a 9, its 7 not seen at all) leaves
        the meter to the notes. From the first such system on, a bar that does
        not fit the meter carried in takes the one its notes read best in: the
        digits' readings, a meter the piece used before, or the length its
        notes add up to. Changing costs little where a time signature is seen
        and more where none is (a bar short of the meter stays short)."""
        unsure = bool(self.state.get("meter_unsure")) or any(m.ts_unsure is not None for m in measures)
        vocab = [tuple(t) for t in (self.state.get("meters") or [])]

        def learn(t):
            if t and tuple(t) not in vocab:
                vocab.append(tuple(t))
        self.meters_out, self.meter_unsure_out = vocab, unsure
        if not unsure:
            for m in measures:
                learn(m.cur_time)
            return
        carry = tuple(self.state["time"]) if self.state.get("time") else None
        if carry is None and measures and measures[0].cur_time:
            carry = tuple(measures[0].cur_time)       # read at the piece's start, or inferred
        for i, m in enumerate(measures):
            if m.time and m.ts_unsure is None:          # read for sure
                carry = tuple(m.time)
                learn(carry)
                continue
            seen = m.ts_unsure is not None
            t_read, cands = m.ts_unsure if seen else (None, [])
            if carry and tuple(m.cur_time or ()) != carry:
                self._solve_span(measures, [i], res, carry)
            # a bar that reads in the meter only by bending its rhythm more
            # than a short bar would cost may take another meter: unless a
            # time signature inside the system marks a change, only one it
            # reads in flawlessly (a 7/8 bar whose 7 went
            # unseen read in 6/8 with a dot dropped and two eighths halved)
            bent = carry and self._fits(m, seen) and m.cost > _costs.weights()["short"]
            # a time signature printed inside a system marks a change of meter
            # (a 6/8, its 6 read as a 9, where the bar
            # also read in the 7/8 before it); one at a system's start may
            # restate the courtesy one at the end of the system before
            change = seen and i > 0
            if carry and self._fits(m, seen) and not bent and not change:
                if m.time and tuple(m.time) != carry:
                    m.time, m.time_symbol = None, None     # a reading the bar does not bear out
                learn(carry)
                continue
            pk, pn = (P_SEEN_KNOWN, P_SEEN_NEW) if seen else (P_HIDDEN_KNOWN, P_HIDDEN_NEW)
            opts = []

            def add(t, pen):
                if t and F(1, 2) <= F(4 * t[0], t[1]) <= 8 and all(o[0] != tuple(t) for o in opts):
                    opts.append((tuple(t), pen))
            stay = m.cost if carry and m.status != "unsolved" else None
            stay_status = m.status
            add(carry, P_PRINTED_SAME if change else 0.0)
            add(t_read, pk)
            for t in vocab:
                add(t, pk)
            for t in cands:
                add(t, pk if tuple(t) in vocab else pn)
            # the length the bar's notes add up to
            self._solve_span(measures, [i], res, None)
            L = F(m.length) if m.status != "unsolved" and m.length else None
            if L is not None and F(1, 2) <= L <= 8 and all(F(4 * o[0][0], o[0][1]) != L for o in opts):
                t = self._meter_of(L, cands, vocab)
                add(t, pk if t in vocab else pn)
            best, last = None, None
            for t, pen in opts:
                if t == carry and stay is not None:
                    cost, status = stay, stay_status
                else:
                    cost = self._solve_span(measures, [i], res, t)
                    last, status = t, m.status
                    if bent and not change and status:
                        continue
                if seen and "gap" in status:
                    # where a time signature stands, a voice skipping time
                    # says the meter is wrong (a 6/8 read
                    # as 8/8 with a gap)
                    cost += _costs.weights()["gap"]
                if best is None or cost + pen < best[0] - 1e-9:
                    best = (cost + pen, t)
            if best is None:
                if carry:
                    self._solve_span(measures, [i], res, carry)
                continue
            t = best[1]
            if t != last:
                self._solve_span(measures, [i], res, t)
            if t != carry:
                m.time, m.time_symbol = t, (m.time_symbol if t == t_read else None)
                res.log.append(f"bar {i + 1}: " + (f"time signature read {t_read[0]}/{t_read[1]}" if t_read
                               else "time signature unread" if seen else "no time signature seen")
                               + f"; it reads best in {t[0]}/{t[1]}")
            elif m.time and tuple(m.time) != t:
                m.time, m.time_symbol = None, None
            carry = t
            learn(t)
        if measures and measures[0].cur_time:
            res.time = tuple(measures[0].cur_time)

    def _drop_dear_weak_heads(self, measures, res):
        """A bar with notes from heads the net was unsure of
        (_weak_heads_on_bare_stems) is solved again without them, and keeps
        that reading where it is no dearer: an unsure head that is a note of
        the bar makes it cheaper (without it a voice runs short), one that
        is not makes it dearer. Regression: OLiMPiC dev, an unsure head at a
        stem beside a grace note took a beat of its own and the bar was read
        with its voices swapped (cost 1.5 -> 9.7)."""
        weak = getattr(self, "_weak_hids", None)
        if not weak:
            return
        for mi, m in enumerate(measures):
            if m.cost is None or getattr(m, "solve_ctx", None) is None:
                continue
            out = {id(e) for e in m.all_events
                   if e.kind == "chord" and e.notes and all(id(n.gid) in weak for n in e.notes)}
            if not out:
                continue
            kept = _bar_state(m)
            m.events = [e for e in m.all_events if id(e) not in out]
            self._solve_measure(m, mi, len(measures), res)
            if m.cost is not None and m.cost <= kept[0]["cost"]:
                m.all_events = [e for e in m.all_events if id(e) not in out]
            else:
                _bar_restore(m, kept)

    def _solve_again_with_arith(self, measures, res):
        """Once the meter is settled, the bars that could read cheaper with
        the unmarked triplets their arithmetic asks for (each costs utup_3:
        a bar costing no more cannot) are solved again with them offered;
        a bar keeps its reading unless the new one is cheaper."""
        floor = _costs.weights().get("utup_3", 0.0)
        for mi, m in enumerate(measures):
            if m.cost is None or m.cost <= floor or not m.nominal or getattr(m, "solve_ctx", None) is None:
                continue
            kept = _bar_state(m)
            m.events = list(m.all_events)
            self._solve_measure(m, mi, len(measures), res)
            if not m.cost < kept[0]["cost"]:
                _bar_restore(m, kept)

    def _solve_span(self, measures, span, res, t):
        """Solve bars `span` in meter t (None: free); their total cost."""
        cost = 0.0
        for k in span:
            m = measures[k]
            m.nominal = F(4 * t[0], t[1]) if t else None
            m.cur_time = tuple(t) if t else None
            m.events = list(m.all_events)
            m.pickup = False
            self._solve_measure(m, k, len(measures), res)
            cost += m.cost
        return cost

    @staticmethod
    def _fits(m, seen=False):
        """The bar reads in its meter. A voice skipping time is a misread
        rest, not another meter, unless a time signature stands there."""
        bad = ("short bar", "overfull", "gap") if seen else ("short bar", "overfull")
        return m.status != "unsolved" and not any(w in m.status for w in bad)

    @staticmethod
    def _meter_of(L, cands, vocab=()):
        """A plausible time signature for a bar of L quarters: one of the
        digits' readings if it fits, else in eighths (odd, or the digits or
        the piece's meters say eighths), else in quarters; None for a length
        no common meter has."""
        for a, b in cands:
            if F(4 * a, b) == L:
                return (a, b)
        e = 2 * L
        if e.denominator != 1 or e < 1:
            return None
        e = int(e)
        if e > 12:
            return None              # longer bars are read from their digits only
        if e % 2 or any(b == 8 for _, b in list(cands) + list(vocab)):
            return (e, 8)
        return (e // 2, 4)

    def _decide_meter(self, measures, res):
        """No time signature here and no meter known (a page from the middle
        of a piece): one meter for the page, from all its bars. Each bar is
        read freely, then in the likeliest meters (ranked by the lengths the
        bars read freely; METER_EXACT of them, the page's leader so far, 4/4
        and the lengths bars read freely solved bar by bar, the rest
        estimated: a bar shorter than the meter costs what the solver charges
        a short bar there -- some for a last bar --, a longer one what an
        overfull bar costs; with unmarked tuplets possible, also the meters
        two thirds as long of the likeliest). What a meter's bars cost beyond
        their free readings adds up over the systems of the page (state
        "meter_pool"); a bar costs at most METER_BAR_CAP in any meter (a bar
        misread whatever the meter: one whose free reading already costs much
        says little against a meter). Systems no time signature separates
        share one meter: the one that costs least with its prior, which
        depends on the beaming (meter_prior: beam groups a dotted quarter
        long make compound meters likelier). A time signature seen whose
        digits went unread leaves the meters its digits could read as
        (TS_CAND_MISS for any other). Simple or compound (3/4 or 6/8, 6/4 or
        12/8) by the beaming. A meter leading by METER_SETTLE is settled: later systems
        take it as known. Systems read before the evidence settled may have
        taken another: reader.read_images reads them again in the page's meter."""
        n = len(measures)
        # each bar's readings so far, by meter (the first pass read them in
        # the meter carried in, None: freely): a bar is never solved twice
        # in one meter -- its reading there is put back
        last = {mi: (tuple(m.cur_time) if m.cur_time else None) for mi, m in enumerate(measures)}
        kept = {(mi, last[mi]): _bar_state(m) for mi, m in enumerate(measures)}

        def solve(mi, t):
            t = tuple(t) if t else None
            if last[mi] != t:
                if (mi, t) in kept:
                    _bar_restore(measures[mi], kept[mi, t])
                else:
                    self._solve_span(measures, [mi], res, t)
                    kept[mi, t] = _bar_state(measures[mi])
                last[mi] = t
            return measures[mi].cost
        free = []
        for mi, m in enumerate(measures):
            solve(mi, None)
            useful = m.status != "unsolved" and bool(m.length) and any(not e.measure_rest for e in m.events)
            free.append((F(m.length) if useful else None, m.cost))
        b3, b2 = self._beam_counts(measures)
        pb = self.state.get("meter_beam") or (0, 0)
        b3, b2 = b3 + pb[0], b2 + pb[1]
        compound = b3 > b2
        prior = meter_prior(b3, b2)
        pool = {F(a, b): c for a, b, c in (self.state.get("meter_pool") or [])}
        # a time signature seen on this system whose digits went unread: the
        # meters its digits could read as (the net's weaker digit readings)
        x_end = measures[-1].x1 if measures else 1e9
        cands = {tuple(c) for (xt, t, sym, xe, sure, cs) in self.time_changes
                 if t is None and xt < x_end - 0.5 * self.il for c in cs}
        cand_L = {F(4 * a, b) for a, b in cands} & set(METER_PRIOR)
        pen = {L: TS_CAND_MISS if cand_L and L not in cand_L else 0.0 for L in METER_PRIOR}
        w = _costs.weights()
        approx, est = {}, {}
        for L in METER_PRIOR:
            for mi, (Lf, cf) in enumerate(free):
                if Lf is None or Lf == L:
                    continue
                c = w[self._short_kind(measures[mi], mi, n, res)] if Lf < L else w["overfull"]
                est[L, mi] = min(cf + c, METER_BAR_CAP) - min(cf, METER_BAR_CAP)
            approx[L] = sum(est.get((L, mi), 0.0) for mi in range(n)) + pen[L]
        # solved bar by bar: the likeliest by the estimate, the page's leader
        # so far, the commonest meter and the lengths the bars read freely
        # (a bar longer than a meter may still read in it at a small cost: the
        # estimate cannot tell), and where beam groups could be unmarked
        # tuplets, the meters two thirds as long (triplets read as straight
        # eighths make a 3/4 bar 9/8, a 4/4 bar 6/4)
        from collections import Counter
        rank = sorted(METER_PRIOR, key=lambda L: (pool.get(L, 0.0) + approx[L] + prior[L], L != 4))
        lead0 = min(METER_PRIOR, key=lambda L: (pool[L] + prior[L], L != 4)) if pool else rank[0]
        read = Counter(Lf for Lf, _ in free if Lf in METER_PRIOR)
        todo = rank[:METER_EXACT] + [lead0, F(4)] + [L for L, _ in read.most_common(METER_EXACT + 1)]
        todo += sorted(cand_L)
        if getattr(self, "_utup_seen", False):
            todo += [L * F(2, 3) for L in rank[:METER_EXACT] if L * F(2, 3) in METER_PRIOR]
        todo = list(dict.fromkeys(todo))
        # A bar read freely at a meter's length costs nothing more in it. A
        # bar's cost beyond its free reading is never negative, so a meter
        # whose bars so far already cost more than the best one's in all
        # (with its prior and the page's pool) cannot win: the rest of its
        # bars keep their estimates.
        this = dict(approx)
        top = None
        for L in todo:
            t = self._meter_from(L, compound, cands)
            base = pool.get(L, 0.0) + prior[L]
            tot, cut = pen[L], False
            bars = [mi for mi, (Lf, _) in enumerate(free) if Lf is not None and Lf != L]
            for k, mi in enumerate(bars):
                if top is not None and base + tot > top:
                    tot += sum(est.get((L, j), 0.0) for j in bars[k:])
                    cut = True
                    break
                tot += max(0.0, min(solve(mi, t), METER_BAR_CAP) - min(free[mi][1], METER_BAR_CAP))
            this[L] = tot
            if not cut and (top is None or base + tot < top):
                top = base + tot
        for L in METER_PRIOR:
            pool[L] = pool.get(L, 0.0) + this[L]
        tot = sorted((pool[L] + prior[L], L != 4, L) for L in METER_PRIOR)
        best, lead = tot[0][2], tot[1][0] - tot[0][0]
        t = self._meter_from(best, compound, cands)
        for mi in range(n):
            solve(mi, t)
        # simple or compound by the beam groups as the bars now read (a
        # group read as a tuplet is no compound beat: 3/4 in unmarked
        # triplets is no 6/8), with the systems' before
        f3, f2 = self._beam_counts(measures)
        f3, f2 = f3 + pb[0], f2 + pb[1]
        if best in (3, 6) and (f3 > f2) != compound:
            t1 = self._meter_from(best, f3 > f2, cands)
            if t1 != t:
                t = t1
                for mi in range(n):
                    solve(mi, t)
        res.time, res.time_symbol, res.time_inferred = t, None, True
        t2 = self._meter_from(tot[1][2], compound, cands)
        res.log.append(f"no time signature{' read' if cands else ''}: the bars read best in {t[0]}/{t[1]} "
                       f"(lead {lead:.1f} over {t2[0]}/{t2[1]}; beam groups {b3} compound, {b2} simple)")
        self.meter_pool_out = [[L.numerator, L.denominator, round(c, 3)] for L, c in sorted(pool.items())]
        self.meter_beam_out = [f3, f2]
        self.meter_settled_out = lead >= METER_SETTLE

    @staticmethod
    def _meter_from(L, compound, cands):
        """The time signature of bars L quarters long: one the unread digits
        could read as, if any has that length (by the beaming if two do),
        else simple or compound by the beaming."""
        mine = sorted(c for c in cands if F(4 * c[0], c[1]) == L)
        if len(mine) == 1:
            return mine[0]
        t = meter_for(L, compound)
        return t if not mine or t in mine else mine[0]

    @staticmethod
    def _beam_counts(measures):
        """Beam groups as long as a compound meter's beat or two (3/2 or 3
        quarters: three eighths, six 16ths, a dotted eighth, a 16th and an
        eighth), and as a simple meter's one or two (1 or 2 quarters), by
        their notes' beams and dots; groups with a tuplet are left out."""
        b3 = b2 = 0
        for m in measures:
            groups = {}
            for e in m.events:
                if e.kind == "chord" and e.beam_group is not None and not e.grace:
                    groups.setdefault(e.beam_group, []).append(e)
            for g in groups.values():
                if len(g) < 2 or any(e.tuplet or e.tuplet_hint is not None or e.beams < 1 for e in g):
                    continue
                tot = sum(F(1, 2 ** e.beams) * (2 - F(1, 2 ** e.dots)) for e in g)
                b3 += tot in (F(3, 2), F(3))
                b2 += tot in (F(1), F(2))
        return b3, b2

    def _first_x_in(self, x0, x1):
        xs = [h.x0 for h in self.heads if x0 < h.x < x1] + [r["x0"] for r in self.rest_objs if x0 < r["x"] < x1]
        return min(xs) if xs else x1

    def _is_first_on_staff(self, e, m):
        s = e.staff
        xs = [o.x for o in m.events if o.staff == s]
        return xs and e.x <= min(xs) + 0.5 * self.il

    def _measure_index(self, bounds, x):
        for i, (x0, x1, _, _) in enumerate(bounds):
            if x0 <= x < x1:
                return i
        return None

    # ------------------------------------------------------------------ events
    def _chord_event(self, c):
        il = self.il
        heads = c["heads"]
        s = c["stem"]
        e = Event(kind="chord")
        e.grace = bool(c["small"])
        kinds = [h.kind for h in heads]
        # the commonest head kind; as many of two: the one read more surely
        # (never a set's order, which changes from run to run)
        head = max(sorted(set(kinds)), key=lambda k: (kinds.count(k), sum(h.g.score for h in heads if h.kind == k)))
        if s is not None:
            e.stem = s.dir
            e.stem_x = s.x
            e.stem_y = (s.y0, s.y1)
            e.beams = s.beams if s.beam is not None else 0
            e.flags = s.flags
            e.beam_group = s.beam if s.beam is not None and s.beams > 0 else None
            # the normally placed heads: left of an up stem, right of a down stem
            normal = [h for h in heads if (h.x < s.x) == (s.dir == "up")] or heads
        else:
            normal = heads
        e.x = float(np.median([h.x for h in normal]))
        e.x_left = float(min(h.x0 for h in normal))
        e.y = float(np.mean([h.y for h in heads]))
        staves = [h.staff for h in heads]
        top = max(staves.count(k) for k in set(staves))
        best = sorted(k for k in set(staves) if staves.count(k) == top)
        # a chord with as many heads on two staves: the staff its stem runs to
        e.staff = (best[-1] if s is not None and s.dir == "down" else best[0]) + 1
        e.dots = max(h.dots for h in heads)
        for h in heads:
            n = Note(staff=h.staff + 1, x=h.x, y=h.y, head=h.kind, gid=h, conf=h.g.score)
            e.notes.append(n)
        e.conf = float(min(h.g.score for h in heads))
        e.gid = [h.g.gid for h in heads]
        # written duration candidates
        nb = max(e.beams, e.flags)
        if head in ("black",):
            base_t = type_of_beams(nb)
        elif head == "half":
            base_t = "half"
        elif head == "whole":
            base_t = "whole"
        else:
            base_t = "breve"
        e.head = head
        ev = {"beamed": e.beams > 0, "flags": e.flags, "flag_score": s.flag_score if s is not None else 0.0,
              "beam_cut": bool(s is not None and e.beams > 0 and self._at_cut(s)),
              "stem_cut": bool(self._stem_cut(s) if s is not None else
                               head == "black" and self._head_at_cut(heads)),
              "head_score": float(np.mean([h.g.score for h in heads])),
              "dot_score": max([h.dot_score for h in heads] + [0.0]),
              "alt": _alt_probs([h.g for h in heads], HEAD_KIND)}
        if e.dots == 0:
            ev["dot_room_blank"] = all(self._dot_room_blank(h.x1, h.y) for h in heads)
        e.cands = self._cands(base_t, e.dots, head, ev)
        if e.grace:
            e.grace_slash = self._grace_slash(e)
        return e

    def _cands(self, base_t, dots, head, ev):
        """[Cand]: the reading as detected (cost 0) and its plausible misreads,
        each costed by what it would take the detector to have missed (hand
        weights, see costs.py): a secondary beam miscounted (3), a flag
        missed on a plain stem (5) or a flag read where there is none (2 + 3
        x its score), a hollow/filled head confusion (4-4.5, x the head's
        score), a dot missed (2.5) or a dot read where there is none (1 + 2.5
        x its score). Each Cand carries its cost's features (Cand.feat)."""
        out = [Cand(TYPE_DUR[base_t], dots, 0.0, "read", {})]
        i = TYPES.index(base_t)
        hs = min(1.0, max(0.3, ev.get("head_score", 1.0)))
        alt = []

        palt = ev.get("alt") or {}

        def scored(name, sc, to=None):
            f = {name: 1, name + "_s": sc}
            if to is not None:
                # how unlikely the network finds the other class at the
                # glyph's peak (-log p, calibrated; 0 weight by hand)
                f[name + "_nll"] = _nll(palt.get(to))
            return f
        if head == "black":
            nb = TYPES.index(base_t) - 3
            if ev.get("stem_cut") and not ev.get("beam_cut"):
                # the stem runs off the chunk (band cut / image edge): its beams
                # or flags may all be beyond the edge
                for k in (1, 2, 3):
                    if i + k < len(TYPES):
                        alt.append((TYPES[i + k], dots, {f"beam+{k} (stem cut)": 1}, f"beam+{k} (stem cut)"))
                if nb >= 1:
                    alt.append((TYPES[i - 1], dots, {"beam-1": 1}, "beam-1"))
                if nb == 0:
                    alt.append(("half", dots, scored("head half", hs, "half"), "head half"))
            elif ev.get("beamed") and ev.get("beam_cut"):
                # the beams run into the chunk's band edge: more may be cut away
                for k in (1, 2):
                    if i + k < len(TYPES):
                        alt.append((TYPES[i + k], dots, {f"beam+{k} (cut)": 1}, f"beam+{k} (cut)"))
                if nb >= 2:
                    alt.append((TYPES[i - 1], dots, {"beam-1": 1}, "beam-1"))
            elif ev.get("beamed"):
                if i + 1 < len(TYPES):
                    alt.append((TYPES[i + 1], dots, {"beam+1": 1}, "beam+1"))
                if nb >= 2:
                    alt.append((TYPES[i - 1], dots, {"beam-1": 1}, "beam-1"))
            elif nb >= 1:          # flagged
                if i + 1 < len(TYPES):
                    alt.append((TYPES[i + 1], dots, {"flag+1": 1}, "flag+1"))
                fs = min(1.0, max(0.3, ev.get("flag_score", 1.0)))
                alt.append((TYPES[i - 1], dots, {"flag-1 multi": 1} if nb >= 2 else scored("flag-1", fs), "flag-1"))
            else:                  # a plain stem (or no stem): quarter
                alt.append(("eighth", dots, {"flag missed": 1}, "flag missed"))
                alt.append(("half", dots, scored("head half", hs, "half"), "head half"))
        elif head == "rest":
            # whole and half rests differ only by the side of their line;
            # the other rest shapes are distinct glyphs
            def rc(t1, t2):
                return scored("rest wh", hs, t2) if {t1, t2} == {"whole", "half"} else scored("rest", hs, t2)
            if i + 1 < len(TYPES):
                alt.append((TYPES[i + 1], dots, rc(base_t, TYPES[i + 1]), "rest+1"))
            if i - 1 >= 1:
                alt.append((TYPES[i - 1], dots, rc(base_t, TYPES[i - 1]), "rest-1"))
        elif head == "half":
            alt.append(("quarter", dots, scored("head black", hs, "black"), "head black"))
            alt.append(("whole", dots, scored("head whole", hs, "whole"), "head whole"))
        elif head == "whole":
            alt.append(("half", dots, scored("whole head half", hs, "half"), "head half"))
        if dots < 2:
            # a dot the detector missed leaves its ink; none where it would sit
            alt.append((base_t, dots + 1, {"dot+1 blank" if ev.get("dot_room_blank") else "dot+1": 1}, "dot+1"))
        if dots > 0:
            ds = min(1.0, max(0.3, ev.get("dot_score", 1.0)))
            alt.append((base_t, dots - 1, scored("dot-1", ds), "dot-1"))
        w = _costs.weights()
        for t, d, feat, why in alt:
            out.append(Cand(TYPE_DUR[t], d, _costs.cost(feat, w), why, feat))
        return out

    def _dot_room_blank(self, x1, y):
        """No ink where an augmentation dot right of a head (or rest) ending at
        x1, centred on row y, would sit (its own space or the one above or
        below), staff and ledger lines aside."""
        il = self.il
        img = self.d.image
        if img is None:
            return False
        H, W = img.shape[:2]
        xa, xb = int(round(x1 + 0.15 * il)), int(round(x1 + 1.6 * il))
        ya, yb = int(round(y - 0.8 * il)), int(round(y + 0.8 * il))
        xa, xb, ya, yb = max(0, xa), min(W, xb), max(0, ya), min(H, yb)
        if xb - xa < 3 or yb - ya < 3:
            return False
        dark = img[ya:yb, xa:xb] < 128
        for name in ("staff_line", "ledger_line", "slur", "tie"):
            m = self.bin(name, 0.3)
            if m is not None and m.shape == img.shape[:2]:
                lm = m[ya:yb, xa:xb]
                lm = cv2.dilate(lm.astype(np.uint8), np.ones((3, 1), np.uint8)) > 0
                dark &= ~lm
        # ink another symbol explains (the next note's accidental or head)
        for g in self.d.glyphs:
            if g.score < 0.35 or g.cls.startswith("dot") or g.x1 < xa or g.x0 > xb or g.y1 < ya or g.y0 > yb:
                continue
            ga, gb = int(max(xa, math.floor(g.x0))), int(min(xb, math.ceil(g.x1)))
            gc, gd = int(max(ya, math.floor(g.y0))), int(min(yb, math.ceil(g.y1)))
            if gb > ga and gd > gc:
                dark[gc - ya:gd - ya, ga - xa:gb - xa] = False
        if self.bin("staff_line", 0.3) is None:
            return False
        return int(dark.sum()) < 0.06 * il * il

    def _grace_slash(self, e):
        il = self.il
        for g in self.glyphs("grace_slash", min_score=0.3):
            if e.stem_x is not None and abs(g.cx - e.stem_x) < 1.0 * il and \
                    e.stem_y[0] - 0.5 * il <= g.cy <= e.stem_y[1] + 0.5 * il:
                return True
        return False

    def _rest_staff_by_column(self, chords, rests):
        """A rest between two staves belongs to the one whose voice on that
        side is free in its column: above a staff it would be the upper voice,
        below one the lower. When the nearer staff's chord in the column takes
        that voice (stem up for a rest above, down for one below) and the
        other staff's voice on the rest's side is free, the rest is the other
        staff's (a lower voice's rest pushed far below its staff)."""
        il = self.il
        st = self.sys.staves
        for r in rests:
            s = r.staff - 1
            if st[s].top_at(r.x) - 0.5 * il < r.y < st[s].bottom_at(r.x) + 0.5 * il:
                continue
            # (a rest drawn over its staff's lines is that staff's)
            hh = getattr(r, "h", 0.0) / 2
            if r.y - hh < st[s].bottom_at(r.x) - 0.2 * il and r.y + hh > st[s].top_at(r.x) + 0.2 * il:
                continue
            above = r.y < st[s].top_at(r.x)
            n = s - 1 if above else s + 1
            if not (0 <= n < len(st)):
                continue

            def col(k, d):
                return any(c.staff == k + 1 and c.stem == d and not c.grace and abs(c.x - r.x) <= 0.8 * il
                           for c in chords)
            if col(s, "up" if above else "down") and not col(n, "down" if above else "up"):
                r.staff = n + 1

    def _rest_event(self, r):
        e = Event(kind="rest")
        g = r["g"]
        e.staff = r["staff"] + 1
        e.x = g.cx
        e.x_left = g.x0
        e.y = g.cy
        e.h = g.h
        e.dots = r["dots"]
        e.conf = g.score
        e.gid = [g.gid]
        e.rest_type = r["type"]
        e.multi = r["multi"]
        # how far it sits outside the system (above the top staff, below the
        # bottom one), in spaces: past ~3 it may be a neighbour system's rest
        st = self.sys.staves
        e.outside = max(0.0, st[0].top_at(g.cx) - g.cy, g.cy - st[-1].bottom_at(g.cx)) / self.il
        ev = {"head_score": g.score, "dot_score": r.get("dot_score", 1.0), "alt": _alt_probs([g], REST_TYPE)}
        if e.dots == 0:
            ev["dot_room_blank"] = self._dot_room_blank(g.x1, g.cy)
        e.cands = self._cands(r["type"], e.dots, "rest", ev)
        return e

    # ------------------------------------------------------------------ graces
    def _attach_graces(self, m):
        il = self.il
        for g in sorted(m.graces, key=lambda e: e.x):
            best = None
            for e in m.events:
                if e.kind != "chord" or e.staff != g.staff:
                    continue
                dx = e.x - g.x
                if 0 < dx <= 6 * il and (best is None or dx < best[0]):
                    best = (dx, e)
            if best is None:
                for e in m.events:
                    if e.staff != g.staff:
                        continue
                    dx = e.x - g.x
                    if 0 < dx and (best is None or dx < best[0]):
                        best = (dx, e)
            if best is None:
                continue
            p = best[1]
            g.principal = p
            g.voice = p.voice
            g.onset = p.onset
            g.dur = F(0)
            g.cand = g.cands[0]
            p.graces.append(g)
        for e in m.events:
            e.graces.sort(key=lambda g: g.x)

    def _beam_tags(self, m):
        from .musicxml import beam_tags
        groups = {}
        for e in m.events:
            e.beam_tags = []
            if e.kind == "chord" and e.beam_group is not None and e.beams > 0:
                groups.setdefault(e.beam_group, []).append(e)
            for g in e.graces:
                g.beam_tags = []
        for b, es in groups.items():
            es.sort(key=lambda e: e.x)
            if len(es) > 1:
                beam_tags(es)
        gg = {}
        for e in m.events:
            for g in e.graces:
                if g.beam_group is not None and g.beams > 0:
                    gg.setdefault(g.beam_group, []).append(g)
        for b, es in gg.items():
            es.sort(key=lambda e: e.x)
            if len(es) > 1:
                beam_tags(es)

    # ------------------------------------------------------------------ endings
    def _endings(self, measures, open_in):
        """Volta brackets: a bracket over bars, its left hook where the ending
        starts (none: it continues from the previous system), its right hook
        where it stops (none: discontinue, or it runs on into the next system).
        Its number: the ending closed by a backward repeat is the first, the
        one after it the second (the printed digit is not read)."""
        il = self.il
        brm = self.bin("ending_bracket")
        spans = []
        if brm is not None:
            comps, lab = _components(brm, 6)
            for x, y, w, h, a, i in comps:
                if w < 2 * il:
                    continue
                sub = lab[y:y + h, x:x + w] == i
                k = max(1, int(0.35 * il))
                lh = np.nonzero(sub[:, :k].any(1))[0]
                rh = np.nonzero(sub[:, -k:].any(1))[0]
                left = len(lh) > 0 and lh.max() - lh.min() >= 0.8 * il
                right = len(rh) > 0 and rh.max() - rh.min() >= 0.8 * il
                spans.append((x, x + w, y, left, right))
        spans.sort()
        self.ending_out = None
        prev_num = int(open_in) if open_in else None
        sys_r = self._sys_right()
        for k, (bx0, bx1, by, lhook, rhook) in enumerate(spans):
            ms = [m for m in measures if m.x1 > bx0 + 0.5 * il and m.x0 < bx1 - 0.5 * il]
            if not ms:
                continue
            cont = not lhook and k == 0 and open_in and ms[0] is measures[0]
            if cont:
                num = int(open_in)
            elif any(m.rep_end for m in ms):
                num = 1
            elif prev_num == 1:
                num = 2
            elif prev_num is not None:
                num = prev_num + 1
            else:
                num = 1 if any(m.rep_end for m in ms) else 2
            prev_num = num
            last = ms[-1]
            if rhook or last.rep_end:
                stop = "stop"
            elif bx1 >= sys_r - 1.0 * il and last is measures[-1]:
                stop = None
                self.ending_out = num
            else:
                stop = "discontinue"
            if ms[0] is last:
                last.ending = (str(num), not cont, stop)
            else:
                ms[0].ending = (str(num), not cont, None)
                last.ending = (str(num), False, stop)

    # ------------------------------------------------------------------ voices + solving
    def _short_kind(self, m, mi, n_meas, res):
        """The solver's charge for a bar shorter than its meter: a pickup
        only opens a piece, and a piece's first system prints its time
        signature (a system read alone that prints none is from inside a
        piece: its first bar is a whole bar); a bar at a system's end, a
        repeat or a double bar may be short (a final bar, a bar split by a
        repeat)."""
        if mi == 0 and not self.state.get("seen") and res.printed_time:
            return "short_pickup"
        if mi == n_meas - 1 or m.rep_start or m.rep_end or m.right_bar in ("light-light", "light-heavy"):
            return "short_edge"
        return "short"

    def _solve_measure(self, m, mi, n_meas, res):
        il = self.il
        evs = m.events
        # measure rests: a whole rest alone in its staff, or a multi-rest
        for e in evs:
            e.measure_rest = False
        by_staff = {}
        for e in evs:
            by_staff.setdefault(e.staff, []).append(e)
        for s, es in by_staff.items():
            for e in es:
                if e.kind == "rest" and (getattr(e, "multi", False) or e.rest_type in ("whole", "breve")):
                    others = [o for o in es if o is not e and abs(o.x - e.x) > 0.5 * il]
                    # alone, or other events belong to another voice (overlap in x with it)
                    if not others:
                        e.measure_rest = True
                    elif getattr(e, "multi", False):
                        e.measure_rest = True
                    elif e.rest_type == "breve" and m.nominal is not None and m.nominal <= 8:
                        # a breve rest is a whole bar's rest of its voice (4/2, 2/1, ...)
                        e.measure_rest = True
        solvable = [e for e in evs if not e.measure_rest]
        L_nom = m.nominal
        # short-bar allowance (a pickup, a final bar)
        short_kind = self._short_kind(m, mi, n_meas, res)
        Lt = rhythm.ticks(L_nom) if L_nom else None
        # what re-solving the bar needs (another reading of its voices, forced
        # decoding, longer N-best lists: see solve_attempt)
        ctx = m.solve_ctx = {"solvable": solvable, "Lt": Lt, "short_kind": short_kind, "beat": self._beat_ticks(m)}
        # a reading a meter is chosen by (the bar read freely or in each
        # candidate meter, _decide_meter / _settle_meters) gets the full
        # search: no bar budget, widened above WIDEN_AT_METER (a reading a
        # few points too costly there picks the wrong meter for every bar)
        meter = getattr(self, "_meter_search", False)
        budget = float("inf") if meter else BAR_WORK
        ctx["widen_at"] = rhythm.WIDEN_AT_METER if meter else rhythm.WIDEN_AT
        w = _costs.weights()

        def attempt(split, flip=frozenset(), cross=()):
            return self.solve_attempt(m, split, flip, cross)

        sols, sev, groups = attempt(())
        best_split = ()
        # a second voice that never shares a column with the first (it enters
        # late, after a hidden rest) reads as one voice; when that reading
        # needs changes, try the staff as an up-stem and a down-stem voice.
        cost0 = sols[0].cost if sols else 1e9
        spent = ctx.setdefault("spent", {})
        if cost0 > w["split"] + w["late"]:
            for st in self._splittable(m):
                if spent.get("work", 0) > budget:
                    break
                sols2, sev2, groups2 = attempt((st,))
                if sols2:
                    if sols2[0].cost < cost0 - 1e-9:
                        sols, sev, groups, cost0, best_split = sols2, sev2, groups2, sols2[0].cost, (st,)
            if best_split:
                sols = sorted(sols, key=lambda s_: s_.cost)
        # a stemless note (or rest) with nothing in its column was put in the
        # upper voice by guess: when the reading needs changes, try it in the
        # lower voice (one at a time, keeping what helps)
        best_flip = frozenset()
        if cost0 > 1.0:
            # best improvement first: a guess flipped on its own may fix the
            # bar where flipping another one first only helps a little
            self._voice_chains(m, best_split)
            todo = [id(e) for e in list(self._vc_guess)[:4]]
            ctx["guesses"] = list(todo)
            while todo and cost0 > 1e-9:
                found = None
                for k in todo:
                    if spent.get("work", 0) > budget:
                        break
                    fl = best_flip | {k}
                    sols2, sev2, groups2 = attempt(best_split, fl)
                    if sols2 and sols2[0].cost < cost0 - 0.5 and (found is None or sols2[0].cost < found[0]):
                        found = (sols2[0].cost, k, sols2, sev2, groups2)
                if found is None:
                    break
                cost0, k, sols, sev, groups = found
                best_flip = best_flip | {k}
                todo.remove(k)
        # a voice crossing the staves: a voice ending early while the other
        # staff's notes go on right of it may continue there (moving the
        # first one, two, three groups of them into it)
        best_cross = ()
        ctx["crosses"] = []
        if cost0 > 1.0:
            for anchor, units, kind in self._cross_candidates(m, sols[0] if sols else None, sev, best_split,
                                                              best_flip):
                for k in range(1, len(units) + 1):
                    if spent.get("work", 0) > budget:
                        break
                    cr = ((anchor, frozenset(id(e) for u in units[:k] for e in u)),)
                    ctx["crosses"].append(cr)
                    sols2, sev2, groups2 = attempt(best_split, best_flip, cr)
                    # (moving notes between voices leaves the bar as long:
                    # a longer one has them played one after another.
                    # Regression: OLiMPiC dev, a bar of unread meter whose
                    # treble went after the bass's half note, 4/4 read as 5)
                    # (and one that times every note as before only names
                    # the voices differently: the plain reading stays)
                    # (and a voice going on after it ended keeps its own
                    # notes' times: one re-timed to make room took notes it
                    # cannot hold. Regression: OLiMPiC dev, a stemless treble
                    # head moved after three bass 16ths made them triplets)
                    if sols2 and (not sols or sols2[0].cost < cost0 - 0.5 and sols2[0].length <= sols[0].length
                                  and self._timing(sols2[0], sev2) != self._timing(sols[0], sev)
                                  and (kind != "on" or self._keeps_own(sols[0], sev, sols2[0], sev2, anchor,
                                                                       cr[0][1]))):
                        sols, sev, groups, cost0, best_cross = sols2, sev2, groups2, sols2[0].cost, cr
        ctx["chosen"] = (best_split, best_flip, best_cross)
        if sev and (not sols or sols[0].cost > ctx["widen_at"]) and spent.get("work", 0) <= budget:
            # an expensive reading: search the chosen voice reading again with
            # a wider beam (only this one: widening every attempt made dense
            # piano systems five times slower to read)
            wide = self.solve_attempt(m, best_split, best_flip, best_cross, widen=True)
            if wide[0] and (not sols or wide[0][0].cost < sols[0].cost - 1e-9):
                sols, sev, groups = wide
        self._voice_chains(m, best_split, best_flip, best_cross)
        if sols:
            best = sols[0]
            self._apply(m, sev, best, groups)
            m.cost = best.cost
            gap = (sols[1].cost - best.cost) if len(sols) > 1 else 20.0
            m.conf = float(1 - math.exp(-max(0.0, gap) / 3.0)) * (1.0 if best.cost < 3 else math.exp(-(best.cost - 3) / 6))
            m.heur_conf = m.conf
            m.conf_feat = self._bar_features(m, sols, sev)
            m.status = ";".join(sorted(set(best.details)))
            m.alternatives = [self._alt_summary(m, sev, s_, groups) for s_ in sols[1:4]]
            m.readings, m.solver_input = distinct_readings(sev, sols), (sev, groups)
            m.length = F(best.length, rhythm.TPQ)
        else:
            m.readings, m.solver_input = [], None
            m.length = L_nom if L_nom else F(4)
            m.cost = 0.0 if not sev else 30.0
            m.conf = 1.0 if not sev else 0.0
            m.heur_conf = m.conf
            m.conf_feat = self._bar_features(m, [], sev)
            if sev:
                self._fallback_timing(m, sev)
                m.status = "unsolved"
        if L_nom and not sev:
            m.length = L_nom
        if m.length is None or m.length == 0:
            m.length = L_nom or F(4)
        if L_nom and m.length < L_nom and short_kind == "short_pickup":
            m.pickup = True
        for e in evs:
            if e.measure_rest:
                e.onset = F(0)
                e.dur = m.length
                e.cand = Cand(TYPE_DUR["whole"], 0, 0.0, "measure rest")
        self._number_voices(m)

    def solve_attempt(self, m, split=(), flip=frozenset(), cross=(), force=None, n_alt=N_SOLS, widen=False):
        """Solve bar m (after _solve_measure has set m.solve_ctx) with its
        staves in `split` read as two voices, the guessed events in `flip`
        put in the lower voice and the events in `cross` moved into a voice
        of the other staff (_voice_chains). force: {event index in the solver
        input: (onset, sounding ticks)} (rhythm.solve). widen: search an
        expensive bar again with a wider beam (rhythm.solve widen_at).
        Returns (solutions, solver events, groups); a split reading is charged
        "split", a voice across the staves "cross_staff", one longer than the
        time signature "overfull". Leaves the events' voice chains as this
        reading has them."""
        ctx = m.solve_ctx
        solvable, Lt = ctx["solvable"], ctx["Lt"]
        il = self.il
        w = _costs.weights()
        chains = self._voice_chains(m, split, flip, cross)
        sev, groups = self._solver_input(m, solvable, chains)
        if not sev:
            return [], sev, groups
        # the staves each voice runs on (a voice crossing them: both)
        on = {}
        for e in solvable:
            on.setdefault(e.chain, set()).add(e.staff)
        chain_staff = {c: (next(iter(s)) if len(s) == 1 else frozenset(s)) for c, s in on.items()}
        kw = dict(chain_staff=chain_staff, anchored=self._anchored(solvable),
                  beat=ctx["beat"], n_alt=n_alt, force=force, widen_at=ctx.get("widen_at", rhythm.WIDEN_AT) if widen else None,
                  spent=ctx.setdefault("spent", {}))

        def charge(sols, name):
            for s_ in sols:
                s_.cost += w[name]
                s_.details.append({"overfull": "overfull", "split": "split voices",
                                   "cross_staff": "voice across staves"}[name])
                s_.features[name] = s_.features.get(name, 0) + 1
        sols = rhythm.solve(sev, len(chains), groups, Lt, il, short_kind=ctx["short_kind"], **kw)
        if sols and Lt is not None and sols[0].cost > w["overfull"]:
            # fitting the time signature takes more changes than a bar
            # longer than it costs (a meter not in force, a missed change)
            free = rhythm.solve(sev, len(chains), groups, None, il, max_len=rhythm.ticks(32), **kw)
            free = [s_ for s_ in free if s_.length > Lt]
            charge(free, "overfull")
            if free and free[0].cost < sols[0].cost:
                sols = sorted(sols + free, key=lambda s_: s_.cost)
        if not sols:
            # nothing consistent within the time signature: let the bar be as long as it reads
            sols = rhythm.solve(sev, len(chains), groups, None, il, max_len=rhythm.ticks(32), **kw)
            charge(sols, "overfull")
        if split:
            charge(sols, "split")
        if cross:
            charge(sols, "cross_staff")
        return sols, sev, groups

    def _one_instrument(self, s, t):
        """Staves s and t (numbered from 1, as events' are) are one
        instrument's (a voice may cross between them): the two staves of a
        two-staff system, or two staves next to
        each other that one brace joins. Staves of a score for several
        instruments (a bracket, or nothing found) are each its own: a voice
        never crosses to another instrument. Regression: string quartet
        pages, a violin's voice continued on the next violin's staff."""
        if s == t:
            return True
        if abs(s - t) != 1:
            return False
        if self.n == 2:
            return True
        pairs = getattr(self, "_braced", None)
        if pairs is None:
            pairs = set()
            st = self.sys.staves
            for g in self.glyphs("brace", min_score=0.3):
                cov = [k for k, x in enumerate(st)
                       if g.y0 <= x.top + 0.5 * self.il and g.y1 >= x.bottom - 0.5 * self.il]
                # (events' staves count from 1)
                pairs.update(frozenset((a + 1, a + 2)) for a in cov if a + 1 in cov)
            self._braced = pairs
        return frozenset((s, t)) in pairs

    @staticmethod
    def _near(e1, e2, semis=12):
        """Two events' nearest notes at most `semis` apart (events without
        notes: True)."""
        p1 = [n.midi for n in e1.notes] if e1.kind == "chord" else []
        p2 = [n.midi for n in e2.notes] if e2.kind == "chord" else []
        return not p1 or not p2 or min(abs(a - b) for a in p1 for b in p2) <= semis

    @classmethod
    def _keeps_own(cls, sol, sev, sol2, sev2, anchor, moved):
        """Whether the voice of event `anchor` times its own events (not the
        moved ones) in reading sol2 as in sol."""
        ch = next((se.chain for se in sev if id(se.ev) == anchor), None)
        own = [id(se.ev) for se in sev if se.chain == ch and id(se.ev) not in moved]
        t1, t2 = cls._timing(sol, sev), cls._timing(sol2, sev2)
        return all(t1.get(i) == t2.get(i) for i in own)

    @staticmethod
    def _timing(sol, sev):
        """Each event's (onset, duration) in reading sol (dropped: None)."""
        return {id(se.ev): (sol.onsets.get(se.idx), sol.durs.get(se.idx)) for se in sev}

    def _cross_candidates(self, m, sol, sev, split, flip):
        """Voices of bar m that may cross the staves, by its reading sol: a
        voice ending before the bar does, while notes of another staff go on
        right of its last one. Returns [(id of the voice's last event, [the
        other staff's chords right of it in x order, a beam group as one],
        "on")],
        at most two voices, three groups each: moving the first k groups
        into the voice is one reading to try. Then beam groups with notes on
        both staves, each with the voice of its other staff (at most four
        in all; "group"), and pairs of voices of different staves taking
        turns (all of one moved into the other; "turns"). sol None (the bar has no reading):
        only the candidates that need none. Regression: OLiMPiC dev,
        triplets climbing from the bass staff into the treble read as two
        voices, the treble's entering late in an overfull bar."""
        il = self.il
        chains = self._voice_chains(m, split, flip)
        meta = self._chain_meta
        when = {id(se.ev): se.idx for se in sev}
        out = []
        for k, (name, s, ch) in enumerate(meta if sol is not None else ()):
            ends = []
            for e in ch:
                i = when.get(id(e))
                if i is None or sol.choice.get(i, 0) is None or sol.choice.get(i, 0) < 0 or i not in sol.durs:
                    continue
                ends.append(sol.onsets.get(i, 0) + sol.durs[i])
            if not ends or max(ends) >= sol.length or not any(e.kind == "chord" for e in ch):
                continue
            lastx = max(e.x for e in ch)
            # (a beam group with notes on both staves, its home taken to be
            # this voice's staff, counts as the other's)
            other = {e.beam_group for c in chains for e in c if e.beam_group is not None and e.staff != s}
            # (what sounds before the voice stops is no continuation of it.
            # Regression: OLiMPiC dev, a treble dotted half set right of its
            # chord moved after the bass's quarter)
            end = max(ends)
            right = [e for c in chains if c is not ch for e in c
                     if (e.staff != s or e.beam_group in other) and e.kind == "chord" and not e.grace
                     and self._one_instrument(s, e.staff)
                     and e.x > lastx + 0.5 * il and sol.onsets.get(when.get(id(e)), end) >= end]
            units, seen = [], set()
            for e in sorted(right, key=lambda e: e.x):
                if id(e) in seen:
                    continue
                if e.beam_group is not None:
                    u = [o for o in right if o.beam_group == e.beam_group]
                    if len(u) < sum(1 for c in chains for o in c if o.beam_group == e.beam_group):
                        continue        # a group reaching left of the voice's end
                else:
                    u = [e]
                seen.update(id(o) for o in u)
                # one voice has one chord at an x: a group in the column of
                # one taken before stays out (it is another voice's)
                if any(abs(o.x - q.x) < 0.5 * il for v in units for q in v for o in u):
                    continue
                units.append(u)
            # (a voice going on across the staves moves on by a small step: a
            # leap of more than an octave to the other staff's notes is
            # another voice. Regression: a treble melody note moved after a
            # bass dotted half to fill a bar read in another meter, which
            # then won the page's meter)
            last = max(ch, key=lambda e: e.x)
            if units and not self._near(last, min(units[0], key=lambda e: e.x)):
                units = []
            if units:
                out.append((id(last), units[:3], "on"))
        out = out[:2]
        # a beam group with about as many notes on each staff, read in one
        # staff's voice, may be the other's: it joins the voice of the other
        # staff just left of it
        for (name, s, ch), c in zip(meta, chains):
            # (group ids are numbers or tuples: in a fixed order)
            for g in sorted({e.beam_group for e in ch if e.beam_group is not None}, key=repr):
                u = [e for e in ch if e.beam_group == g]
                hs = [n.staff for e in u for n in e.notes]
                cnt = {k: hs.count(k) for k in set(hs)}
                if len(cnt) < 2 or 2 * min(cnt.values()) < max(cnt.values()):
                    continue
                x0 = min(e.x for e in u)
                for s2 in sorted(set(cnt) - {s}):
                    if not self._one_instrument(s, s2):
                        continue
                    left = [e for c2 in chains if c2 is not c for e in c2
                            if e.staff == s2 and e.kind == "chord" and not e.grace and e.x < x0 - 0.3 * il]
                    if left and len(out) < 4:
                        out.append((id(max(left, key=lambda e: e.x)), [u], "group"))
        # two voices of different staves taking turns, never in one column,
        # may be one (a run going up and down between the staves, each part
        # beamed on its own staff). Regression: OLiMPiC dev, 16ths rising
        # from the bass under a kneed beam, going on in the treble, back in
        # the bass a beat later: two voices, each with a gap, no reading
        for i, (_, s1, c1) in enumerate(meta):
            for _, s2, c2 in meta[i + 1:]:
                if s1 == s2 or len(out) >= 5 or not self._one_instrument(s1, s2) \
                        or any(abs(a.x - b.x) < 0.5 * il for a in c1 for b in c2):
                    continue
                side = [k for _, k in sorted([(e.x, 0) for e in c1] + [(e.x, 1) for e in c2])]
                if sum(a != b for a, b in zip(side, side[1:])) >= 2:
                    out.append((id(c1[0]), [list(c2)], "turns"))
        self._voice_chains(m, split, flip)
        return out

    def _bar_features(self, m, sols, sev=()):
        """What a bar's calibrated confidence is computed from (the solver's
        part; _bar_conf adds the notes'): its reading's cost, the gap to the
        next reading, the reading's share of the softmax over the solver's
        readings (exp(-cost)), what it had to assume."""
        ctx = getattr(m, "solve_ctx", None) or {}
        f = {"events": float(len(ctx.get("solvable") or [])), "no_meter": float(m.nominal is None)}
        if not sols:
            f.update({"cost": 30.0 if f["events"] else 0.0, "gap": 0.0, "p_top": 0.0 if f["events"] else 1.0,
                      "unsolved": float(bool(f["events"]))})
            return f
        best = sols[0]
        f["cost"] = min(30.0, best.cost)
        f["gap"] = min(20.0, sols[1].cost - best.cost) if len(sols) > 1 else 20.0
        f["p_top"] = 1.0 / sum(math.exp(-min(50.0, s_.cost - best.cost)) for s_ in sols)
        feat = best.features
        f["misread"] = float(sum(v for k, v in feat.items() if k not in _costs.STRUCTURAL and not k.endswith("_s")))
        f["dropped"] = float(sum(1 for q in best.choice.values() if q is not None and q < 0))
        for k in ("short", "short_edge", "short_pickup", "early_end", "staff_incomplete", "gap", "late", "column",
                  "overfull", "split"):
            f["f_" + k] = float(feat.get(k, 0))
        f["chains"] = float(len({se.chain for se in sev or ()}))
        return f

    def _bar_conf(self, measures, res):
        """Each bar's confidence (Measure.conf): the probability that the bar
        is read right, from its features (_bar_features + its notes' head and
        pitch scores) by the calibrated model in costs.json; without one, the
        solver's heuristic (gap to the next reading, cost)."""
        model = _costs.conf_model()
        for m in measures:
            f = dict(getattr(m, "conf_feat", None) or {})
            notes = [n for e in m.events if e.kind == "chord" for n in e.notes]
            hs = [float(n.conf) for n in notes] or [1.0]
            ps = [float(n.pconf) for n in notes] or [1.0]
            f.update({"head_min": min(hs), "head_mean": sum(hs) / len(hs), "pconf_min": min(ps),
                      "pconf_mean": sum(ps) / len(ps), "notes": float(len(notes)),
                      "staves": float(self.n), "heur": float(getattr(m, "heur_conf", m.conf)),
                      "meter_inferred": float(bool(res.time_inferred))})
            m.conf_feat = f
            if model is not None:
                m.conf = model(f)

    def _splittable(self, m):
        """Staves read as one voice whose chords have stems both ways, or
        that hold a stemless note as long as the bar with stemmed chords
        after it (a held note under a voice that enters later)."""
        meta = getattr(self, "_chain_meta", None) or []
        il = self.il
        full = m.nominal if m.nominal else F(4)
        out = []
        for name, s, ch in meta:
            if name != "single":
                continue
            dirs = {e.stem for e in ch if e.kind == "chord" and e.stem}
            if len(dirs) == 2:
                out.append(s)
            elif dirs and any(e.kind == "chord" and not e.stem and not e.grace and e.cands
                              and e.cands[0].written >= full
                              and any(o.kind == "chord" and o.stem and o.x > e.x + 0.55 * il for o in ch)
                              for e in ch):
                out.append(s)
        return out

    def _fallback_timing(self, m, sev):
        """No consistent reading at all: each chain plays its events one after
        the other as read (never leaves an event without a time)."""
        cur = {}
        for se in sorted(sev, key=lambda se: se.x):
            e = se.ev
            t = cur.get(se.chain, F(0))
            e.cand = e.cands[0]
            e.onset, e.dur = t, e.cands[0].written
            e.tuplet, e.ratio, e.tuplet_pos = None, F(1), None
            cur[se.chain] = t + e.dur
        m.length = max([m.length or F(0)] + list(cur.values()))

    def _anchored(self, evs):
        il = self.il
        if not evs:
            return {}
        x_first = min(e.x for e in evs)
        lim = x_first + 0.6 * il
        # a head pushed aside by the first one (or pushing it) is in the first
        # column too, and so is whatever lines up with it on the other staves
        for e in evs:
            if e.x <= x_first + 3.0 * il and e.x + 0.6 * il > lim:
                xa = self._pushed_x(e, evs)
                if xa is not None and xa <= x_first + 0.6 * il:
                    lim = e.x + 0.6 * il
        # a staff's first head pushed right by its accidental, the accidental
        # reaching back to the first column: it sounds with that column.
        # Regression: a treble dotted half with a sharp, 1.3 spaces right of
        # the bass's first quarter rest, read as entering late
        for e in evs:
            if e.kind != "chord" or e.grace or not (lim < e.x <= x_first + 4.0 * il):
                continue
            ax = [n.gid.acc[3] for n in e.notes if getattr(n.gid, "acc", None) and len(n.gid.acc) > 3]
            if not ax or min(ax) > x_first + 0.3 * il:
                continue
            if any(o is not e and o.staff == e.staff and o.x < e.x - 0.6 * il for o in evs):
                continue
            lim = max(lim, e.x + 0.6 * il)
        out = {}
        for e in sorted(evs, key=lambda e: e.x):
            if e.chain not in out:
                out[e.chain] = e.x <= lim
        return out

    def _simile_prep(self, measures, ts_taken):
        """{shape: groups}: how many beam groups of each shape that could be
        an unmarked tuplet the system has (groups under a printed number
        left out), plus SIMILE_PRINTED where the shape was printed with its
        number in this system or before, else as many as the systems before
        read as tuplets (up to SIMILE_PRINTED; state "tuplet_shapes",
        _tuplet_shapes_out): an inferred tuplet carries as far as it was
        borne out. A time signature read here starts the carried shapes
        afresh. Regression:
        OLiMPiC dev, 3/4 in unmarked triplets read as 9/8 (each bar paid
        for its triplets again); text agent's audit, most unprinted tuplets
        missed sit in systems whose number was printed before."""
        from collections import Counter
        cnt, printed = Counter(), Counter()
        for m in measures:
            hints = [h for h in self._tuplet_hints(m, list(m.all_events)) if h.num is not None and h.events]
            under = {id(e) for h in hints for e in h.events}
            for h in hints:
                printed[group_shape(h.events)] += 1
            bg = {}
            for e in m.all_events:
                if e.kind == "chord" and not e.grace and e.beam_group is not None and e.cands \
                        and id(e) not in under:
                    bg.setdefault(e.beam_group, []).append(e)
            for es in bg.values():
                if len(es) < 2:
                    continue
                ws = [e.cands[0].written for e in es]
                units = sum(ws) / min(ws)
                if units.denominator == 1 and (int(units) % 3 == 0 or int(units) in (5, 7, 10)):
                    cnt[group_shape(es)] += 1
        carried = {} if ts_taken else {_shape_of_key(k): v for k, v in self.state.get("tuplet_shapes") or []}
        self._simile = {sh: k + (SIMILE_PRINTED if printed.get(sh) else min(SIMILE_PRINTED, carried.get(sh, 0)))
                        for sh, k in cnt.items()}
        self._simile_carried, self._simile_printed = carried, printed

    def _tuplet_shapes_out(self, measures):
        """The shapes of the beam groups read as tuplets, with how many groups
        bore each out (SIMILE_PRINTED for a printed number, one per group read
        as a tuplet without one, at most SIMILE_PRINTED), after those carried
        from the systems before, most recent last: what the next system's
        _simile_prep carries."""
        out = dict(getattr(self, "_simile_carried", None) or {})
        for sh in getattr(self, "_simile_printed", None) or {}:
            out.pop(sh, None)
            out[sh] = SIMILE_PRINTED
        for m in measures:
            bg = {}
            for e in m.events:
                if e.kind == "chord" and not e.grace and e.beam_group is not None and e.cands:
                    bg.setdefault(e.beam_group, []).append(e)
            for es in bg.values():
                if len(es) >= 2 and all(e.tuplet for e in es) and len({tuple(e.tuplet) for e in es}) == 1:
                    sh = group_shape(es)
                    k = out.pop(sh, 0)
                    out[sh] = min(SIMILE_PRINTED, k + 1)
        return [[_shape_key(sh), k] for sh, k in list(out.items())[-TUPLET_CARRY:]]

    def _solver_input(self, m, evs, chains):
        sev = []
        groups = {}
        gid_of = {}
        ts = m.nominal
        compound = False
        ct = self._cur_time(m)
        if ct and ct[1] >= 8 and ct[0] % 3 == 0 and ct[0] > 3:
            compound = True
        # detected tuplet numbers -> groups of events
        hints = self._tuplet_hints(m, evs)
        for k, hint in enumerate(hints):
            gkey = ("t", k)
            if hint.num is None:
                # a bracket without its number: the units under it tell the ratio
                ws = [c.written for e in hint.events for c in e.cands[:1]]
                units = sum(ws) / min(ws)
                opts = [rhythm.GroupOpt(1, None, feat={"brk_plain": 1})]
                if units.denominator == 1:
                    nu = int(units)
                    if nu % 3 == 0:
                        opts.append(rhythm.GroupOpt(F(2, 3), triplet_ratio(hint.events), feat={"brk_3": 1}))
                    if nu in (5, 10):
                        opts.append(rhythm.GroupOpt(F(4, 5), (5, 4), feat={"brk_5": 1}))
                    if nu == 7:
                        opts.append(rhythm.GroupOpt(F(4, 7), (7, 4), feat={"brk_7": 1}))
                    if nu in (2, 4) and compound:
                        opts.append(rhythm.GroupOpt(F(3, 2), (2, 3), feat={"brk_2": 1}))
                if len(opts) == 1:
                    continue
            else:
                opts = [rhythm.GroupOpt(F(b, a), (a, b) if a != b else None, feat={"tup_alt": c} if c else {})
                        for a, b, c in tuplet_options(hint.num, compound)]
                if hint.alt:
                    # the other of two readings of the number (the network's
                    # class, the text reader's), at a cost
                    have = {o.tuplet for o in opts}
                    for a, b, c in tuplet_options(hint.alt, compound):
                        t = (a, b) if a != b else None
                        if t not in have:
                            have.add(t)
                            f = {"tup_other": 1, "tup_alt": c} if c else {"tup_other": 1}
                            opts.append(rhythm.GroupOpt(F(b, a), t, feat=f))
                if not any(o.tuplet is None for o in opts):
                    opts.append(rhythm.GroupOpt(1, None, feat={"tup_ignore": 1}))
            groups[gkey] = opts
            for e in hint.events:
                gid_of[id(e)] = gkey
        # beam groups that might be unmarked tuplets
        bg = {}
        for e in evs:
            if e.beam_group is not None and id(e) not in gid_of:
                bg.setdefault(e.beam_group, []).append(e)
        digits = [g for g in self.glyphs("fingering", "tuplet_", min_score=0.3)
                  if id(g) not in self._ts_tuplet_ids and id(g) not in self.tuplet_digit_ids]
        weak_digits = getattr(self, "_weak_digits", [])
        digits += weak_digits
        cand = []
        pre = []
        for b, es in bg.items():
            if len(es) < 2 or len({e.chain for e in es}) > 1:
                continue
            es = sorted(es, key=lambda e: e.x)
            ws = [c.written for e in es for c in e.cands[:1]]
            pre.append((b, es, min(ws), sum(ws)))
        # a rest of the voice just before or after a group can be part of an
        # unmarked triplet (8th rest + two beamed 8ths): the rests go to the
        # groups all at once (_group_rests)
        rest_of = self._group_rests(pre, evs, gid_of)
        for b, es, u, tot in pre:
            units = tot / u
            extra = 0.0
            r = rest_of.get(b)
            if r is not None:
                es = sorted(es + [r], key=lambda e: e.x)
                tot += r.cands[0].written
                units = tot / u
                extra = 0.5
            if units.denominator == 1 and int(units) % 3 and not extra:
                # a triplet inside the group: three equal values ending (or
                # starting) a group of longer ones, as an 8th and three
                # triplet 16ths under one beam. Regression: OLiMPiC dev, the
                # second such group of a bar unmarked after a marked first
                sub = self._sub_triplet(es)
                if sub is not None:
                    cand.append((("sub", b), sub, F(3), 0.0))
                    continue
            cand.append((b, es, units, extra))
        # a tuplet printed once and then left unmarked (simile): groups of
        # one shape that recurs in the bar, marked or not, share the cost of
        # reading them as tuplets (k groups of a shape pay 1/k each).
        # Regression: OLiMPiC dev, 8th rest + two beamed 8ths four times a
        # bar, one marked "3": read straight with the bass skipping time, the
        # bars came to 5.5 beats and the system to 11/8
        shape = group_shape
        from collections import Counter
        same = Counter(shape(es) for _, es, units, _ in cand if units.denominator == 1)
        for hint in hints:
            if hint.num is not None and shape(hint.events) in same:
                same[shape(hint.events)] += 1
        # ... and so do the system's groups of the shape, more so where its
        # number was printed (here or in a system before): _simile_prep
        for sh, k in (getattr(self, "_simile", None) or {}).items():
            if sh in same:
                same[sh] = max(same[sh], k)
        for b, es, units, extra in cand:
            # a digit over the middle of the group, past its beam (a tuplet
            # number the network took for a fingering, or scored low)
            hint = self._digit_over(es, digits, units)
            share = 1.0 / max(1, same.get(shape(es), 1))
            if hint is not None and hint.cls == "fingering":
                self._utup_digit.setdefault(id(hint), (hint, es))

            def uopt(ratio, tup, name, digit=True):
                f = {name: share}
                if extra:
                    f["utup_rest"] = 1
                if hint is not None and digit:
                    f["utup_weak" if any(hint is q for q in weak_digits) else "utup_digit"] = 1
                return rhythm.GroupOpt(ratio, tup, feat=f)
            opts = [rhythm.GroupOpt(1, None, 0.0)]
            if units.denominator == 1:
                nu = int(units)
                from .text import NUMBER_CONF
                rd = self._num_reads.get(id(hint)) if hint is not None else None
                dn = rd[0] if rd is not None and rd[1] >= NUMBER_CONF else None
                if nu % 3 == 0 and dn in (6, 9, 12) and nu % dn == 0:
                    # the digit's own grouping (six in the time of four), as
                    # dear as triplets, which lose the digit's evidence
                    a_, b_ = standard_ratio(dn, compound)
                    opts.append(uopt(F(b_, a_), (a_, b_), "utup_3"))
                    opts.append(uopt(F(2, 3), triplet_ratio(es), "utup_3", digit=False))
                elif nu % 3 == 0:
                    opts.append(uopt(F(2, 3), triplet_ratio(es), "utup_3"))
                if nu in (5, 10):
                    opts.append(uopt(F(4, 5), (5, 4), "utup_5"))
                if nu == 7:
                    opts.append(uopt(F(4, 7), (7, 4), "utup_7"))
                if nu in (2, 4) and compound:
                    opts.append(uopt(F(3, 2), (2, 3), "utup_2", digit=False))
            if len(opts) > 1:
                gkey = ("b", b)
                groups[gkey] = opts
                self._utup_seen = True
                for e in es:
                    gid_of[id(e)] = gkey
        self._tuplet_column_mates(evs, gid_of, groups)
        if ts and not compound and getattr(self, "_arith_ok", True):
            self._arith_triplets(evs, gid_of, groups, F(ts))
        w = _costs.weights()
        for i, e in enumerate(evs):
            cands = [(rhythm.ticks(c.written), c.cost) for c in e.cands]
            cfeat = [tuple((c.feat or {}).items()) for c in e.cands]
            dfeat = (("drop_sure", 1),) if e.conf >= 0.9 else (("drop", 1), ("drop_s", e.conf))
            drop = _costs.cost(dfeat, w)
            if self.d.source in ("truth", "toy"):
                drop, dfeat = None, None
            if e.kind == "rest" and getattr(e, "outside", 0.0) > 3.0:
                # far outside the system: a neighbour system's rest let in by
                # the chunk layout, unless the rhythm needs it
                if drop is None or w["drop_outside"] < drop:
                    drop, dfeat = w["drop_outside"], (("drop_outside", 1),)
            sev.append(rhythm.SEvent(i, e.chain, e.x, cands, gid_of.get(id(e)), e.staff, e, e.kind == "rest", drop,
                                     x_alt=self._pushed_x(e, evs), cfeat=cfeat, drop_feat=dfeat))
        return sev, groups

    def _tuplet_column_mates(self, evs, gid_of, groups):
        """Another voice's notes in the columns of a tuplet group's notes, of
        the same written values one for one, consecutive in their voice (a
        beam group of theirs wholly among them), join the group: the same
        rhythm, the number written once (both hands in octaves, two voices
        on a staff). Regression: OLiMPiC dev, quarter and quarter-8th
        triplets numbered on one staff or voice, the other's read straight,
        its notes dropped."""
        il = self.il
        free = {}
        for e in evs:
            if e.kind == "chord" and e.cands and id(e) not in gid_of and not getattr(e, "grace", False):
                free.setdefault(e.chain, []).append(e)
        for es in free.values():
            es.sort(key=lambda e: e.x)
        for g, opts in list(groups.items()):
            if not any(o.tuplet is not None for o in opts):
                continue
            mem = sorted((e for e in evs if gid_of.get(id(e)) == g and e.kind == "chord" and e.cands),
                         key=lambda e: e.x)
            if len(mem) < 2:
                continue
            chs = {e.chain for e in evs if gid_of.get(id(e)) == g}
            for ch, es in free.items():
                if ch in chs or len(es) < len(mem):
                    continue
                mates = []
                for e in mem:
                    o = min(es, key=lambda o: abs(o.x - e.x))
                    if abs(o.x - e.x) > 0.5 * il or o.cands[0].written != e.cands[0].written:
                        break
                    mates.append(o)
                if len(mates) < len(mem) or len({id(o) for o in mates}) < len(mates):
                    continue
                k0 = es.index(mates[0])
                if es[k0:k0 + len(mates)] != mates:
                    continue
                ids = {id(o) for o in mates}
                if any(o.beam_group is not None and id(o2) not in ids
                       for o in mates for o2 in evs if o2.beam_group == o.beam_group and o2.beam_group is not None):
                    continue
                for o in mates:
                    gid_of[id(o)] = g
                es[k0:k0 + len(mates)] = []

    def _arith_triplets(self, evs, gid_of, groups, ts):
        """Unmarked triplets outside beam groups where the bar's arithmetic
        needs them: in a voice chain longer than the bar (after its tuplet
        groups' shortest readings), runs of two or three ungrouped events
        whose written values make three units (three flagged 8ths, three
        quarters, a quarter and an 8th; a rest may be one), each starting on
        a beat, become groups that may read 2:3 (utup_3): as many as take up
        the excess (or most of it), the most tightly spaced runs first (a
        triplet's notes stand closer than straight ones of their value). At
        most half a bar of excess: a longer one is no misread triplet (two
        voices in one chain), and no black head without its stem (its own
        value is the doubt). Regression: OLiMPiC dev, triplet 8ths with
        flags and quarter triplets whose bracket went unread, the bars
        overfull and notes dropped."""
        import statistics
        by = {}
        for e in evs:
            if e.cands and not getattr(e, "grace", False):
                by.setdefault(e.chain, []).append(e)
        # 16ths to quarters: half-note triplets are rare, and three halves
        # are what a bar of quarters seen hollow reads (the meter search
        # would take them for triplets in a shorter meter)
        units = (F(1, 4), F(1, 2), F(1))
        rmin = {g: min(o.ratio for o in opts) for g, opts in groups.items()}
        for ch, es in by.items():
            es.sort(key=lambda e: e.x)
            ws = [e.cands[0].written for e in es]
            rat = [rmin.get(gid_of.get(id(e)), F(1)) for e in es]
            need = sum(w * r for w, r in zip(ws, rat)) - ts
            if need <= 0 or need > ts / 2:
                continue
            # the straight spacing of each written value in the chain
            gaps = {}
            for k in range(len(es) - 1):
                gaps.setdefault(ws[k], []).append(es[k + 1].x - es[k].x)
            ref = {w: statistics.median(g) for w, g in gaps.items()}

            def window(i, n):
                win = es[i:i + n]
                if len(win) < n or any(id(x) in gid_of for x in win) or all(x.kind == "rest" for x in win):
                    return None
                if any(x.kind == "chord" and x.head == "black" and not (x.stem in ("up", "down") and x.stem_y)
                       for x in win):
                    return None                    # a black head whose stem went unseen: its value is the doubt
                u = min(ws[i:i + n])
                if u not in units or sum(ws[i:i + n]) != 3 * u or u > need:
                    return None
                # the space after each of its events, against their values' usual one
                comp = statistics.mean((es[k + 1].x - es[k].x) / max(1e-6, ref.get(ws[k], 1.0))
                                       for k in range(i, min(i + n, len(es) - 1)))
                return u, comp
            # over the chain left to right: (onset, excess taken) -> (spacing score, windows)
            dp = {(F(0), F(0)): (0.0, ())}
            for i in range(len(es)):
                nd = {}

                def put(key, val):
                    if key[1] <= need and (key not in nd or val[0] < nd[key][0]):
                        nd[key] = val
                for (t, red), (sc, wins) in dp.items():
                    if wins and wins[-1][0] + wins[-1][1] > i:
                        put((t, red), (sc, wins))          # inside a window taken
                        continue
                    put((t + ws[i] * rat[i], red), (sc, wins))
                    for n in (3, 2):
                        wv = window(i, n)
                        if wv is not None and t % min(2 * wv[0], F(1)) == 0:
                            u, comp = wv
                            # onset after the window: the step at i adds it whole
                            put((t + 2 * u, red + u), (sc + comp, wins + ((i, n),)))
                dp = nd
            if not dp:
                continue
            (_, red), (_, wins) = max(dp.items(), key=lambda kv: (kv[0][1], -kv[1][0]))
            for i, n in wins:
                gkey = ("a", ch, i)
                win = es[i:i + n]
                groups[gkey] = [rhythm.GroupOpt(1, None, 0.0),
                                rhythm.GroupOpt(F(2, 3), triplet_ratio(win), feat={"utup_3": 1})]
                for x in win:
                    gid_of[id(x)] = gkey
                self._utup_seen = True

    @staticmethod
    def _sub_triplet(es):
        """The three events of equal written value that end (or start) beam
        group es (sorted by x) when the others' values differ from theirs,
        else None."""
        if len(es) < 4 or any(not e.cands for e in es):
            return None
        ws = [e.cands[0].written for e in es]
        if ws[-1] == ws[-2] == ws[-3] != ws[-4]:
            return es[-3:]
        if ws[0] == ws[1] == ws[2] != ws[3]:
            return es[:3]
        return None

    def _group_rests(self, groups, evs, gid_of):
        """{group key: rest} for beam groups [(key, events by x, unit, total
        written)] whose units are no multiple of 3: the rest of the group's
        voice right before or after it that makes them one. Each rest joins
        one group, the rests of a voice given out together: as many groups
        as can get one, then fewest rests from past the usual reach, then
        the rest before a group rather than after it (a tuplet's rest is
        mostly its first: a beam group that needs none leaves its rest to
        the group before, which then took it from the next; OLiMPiC dev),
        then the nearest. A rest further than the usual reach (an accidental or a
        wide beat before the group) joins only a group that gets no other
        and is no triplet inside itself (_sub_triplet). Regression: OLiMPiC
        dev, sextuplets of a 16th rest and five beamed 16ths, one group's
        rest set apart: that group took the next group's rest, which then
        read as a quintuplet, the bar overfull and notes dropped."""
        il = self.il
        opts, first = {}, {}
        voices = {}
        for b, es, u, tot in groups:
            units = tot / u
            if units.denominator != 1 or int(units) % 3 == 0:
                continue
            ch = es[0].chain
            if ch not in voices:
                voices[ch] = sorted((e for e in evs if e.chain == ch and not e.grace), key=lambda e: e.x)
            voice = voices[ch]
            sp = max(0.5 * il, (es[-1].x - es[0].x) / (len(es) - 1))
            reach = max(2.5 * il, 1.5 * sp)
            far = 0.0 if self._sub_triplet(es) is not None else max(4.0 * il, 2.5 * sp)
            i0, i1 = voice.index(es[0]), voice.index(es[-1])
            o = []
            for k, dist, after in ((i0 - 1, lambda r: es[0].x - r.x, 0), (i1 + 1, lambda r: r.x - es[-1].x, 1)):
                if not (0 <= k < len(voice)):
                    continue
                r = voice[k]
                if r.kind != "rest" or id(r) in gid_of or getattr(r, "measure_rest", False) or not r.cands:
                    continue
                d = dist(r)
                if not 0 < d <= max(reach, far):
                    continue
                w = r.cands[0].written
                t = (tot + w) / u
                if w >= u and t.denominator == 1 and int(t) % 3 == 0:
                    o.append((r, d > reach, after, d / sp))
            if o:
                opts[b] = (ch, o)
                first[b] = es[0].x
        out = {}
        # a rest can be wanted by the group before it and the one after it
        # only: the groups of a voice in order, each state the rest the last
        # one took
        for ch in {c for c, _ in opts.values()}:
            bs = sorted((b for b in opts if opts[b][0] == ch), key=lambda b: first[b])
            dp = {None: ((0, 0, 0, 0.0), ())}
            for b in bs:
                nd = {}
                for prev, (sc, asg) in dp.items():
                    for r, is_far, after, d in [(None, False, 0, 0.0)] + opts[b][1]:
                        if r is not None and id(r) == prev:
                            continue
                        s2 = (sc[0] + (r is not None), sc[1] - is_far, sc[2] - after, sc[3] - d)
                        key = None if r is None else id(r)
                        if key not in nd or s2 > nd[key][0]:
                            nd[key] = (s2, asg + ((b, r),))
                dp = nd
            _, asg = max(dp.values(), key=lambda t: t[0])
            out.update({b: r for b, r in asg if r is not None})
        return out

    def _digit_over(self, es, digits, units=None):
        """The first digit-sized glyph centred over the group, past the beam
        on the stem side (where a tuplet number is printed), or None. A digit
        the text reader read surely counts only when it counts the group's
        `units` (a 3 or 6 over six 16ths; a 2 or 4 there is a fingering)."""
        from .text import NUMBER_CONF
        il = self.il
        ch = [e for e in es if e.kind == "chord" and e.stem_y and e.stem in ("up", "down")]
        if len(ch) < 2:
            return None
        x0, x1 = min(e.x for e in es), max(e.x for e in es)
        up = sum(e.stem == "up" for e in ch) >= len(ch) / 2
        ys = [e.stem_y[0] if e.stem == "up" else e.stem_y[1] for e in ch]
        for g in digits:
            if g.h > 2.2 * il or g.w > 2.0 * il:
                continue
            r = self._num_reads.get(id(g))
            if r is not None and r[1] >= NUMBER_CONF and units is not None and \
                    (r[0] < 3 or units.denominator != 1 or int(units) % r[0]):
                continue
            if abs(g.cx - (x0 + x1) / 2) > 0.5 * il + 0.2 * (x1 - x0):
                continue
            # the beam's end y under the digit
            yb = float(np.interp(g.cx, [e.x for e in ch], ys))
            if (up and 0.2 * il <= yb - g.cy <= 3.0 * il) or (not up and 0.2 * il <= g.cy - yb <= 3.0 * il):
                return g
        return None

    def _pushed_x(self, e, evs):
        """x of the head that pushed e's head aside, if any: a chord of another
        voice on the same staff just left of it (a head width, maybe a dot)
        with a head a second or a unison away. The two sound together."""
        if e.kind != "chord" or e.grace or not e.notes:
            return None
        il = self.il
        steps = [getattr(n.gid, "step", None) for n in e.notes]
        steps = [v for v in steps if v is not None]
        if not steps:
            return None
        best = None
        for o in evs:
            if o is e or o.kind != "chord" or o.grace or o.staff != e.staff or o.chain == e.chain:
                continue
            dx = e.x - o.x
            if not (0.6 * il <= dx <= 3.0 * il):
                continue
            if e.stem is not None and o.stem is not None and e.stem == o.stem:
                continue
            os_ = [getattr(n.gid, "step", None) for n in o.notes]
            if any(a is not None and abs(a - b) <= 1 for a in os_ for b in steps):
                if best is None or o.x > best:
                    best = o.x
        if best is not None:
            return best
        # the other way round: e's head set left of the head of another
        # voice's chord (a unison or second, stems opposite, the heads
        # touching), e.g. a half note beside an eighth of the same pitch
        for o in evs:
            if o is e or o.kind != "chord" or o.grace or o.staff != e.staff or o.chain == e.chain:
                continue
            if not (0.6 * il <= o.x - e.x <= 2.2 * il) or e.stem is None or o.stem is None or e.stem == o.stem:
                continue
            if any(a.gid is not None and b.gid is not None and a.gid.step is not None and b.gid.step is not None
                   and abs(a.gid.step - b.gid.step) <= 1 and -0.2 * il <= b.gid.x0 - a.gid.x1 <= 0.35 * il
                   for a in e.notes for b in o.notes):
                if best is None or o.x < best:
                    best = o.x
        return best

    def _cur_time(self, m):
        return getattr(m, "cur_time", None)

    def _beat_ticks(self, m):
        """The beat in solver ticks: a dotted quarter (etc.) in compound
        meters, a half in 2/2 and 3/2, else the denominator's note."""
        t = self._cur_time(m)
        if not t:
            return rhythm.TPQ
        num, den = t
        if den >= 8 and num % 3 == 0 and num > 3:
            return rhythm.ticks(F(4 * 3, den))
        return rhythm.ticks(F(4, den))

    def _tuplet_hints(self, m, evs):
        il = self.il
        hints = []
        used = set()
        for g, n, br in self.tuplet_glyphs:
            if not (m.x0 <= g.cx < m.x1 + 0.5 * il):
                continue
            alt = self.tuplet_alt.get(id(g), 0)
            # candidate events: near the number horizontally, on its side
            if br is not None:
                xa, xb = br[0] - 0.3 * il, br[2] + 0.3 * il
                pool = [e for e in evs if xa <= e.x <= xb]
            else:
                pool = None
                # beam group under/over the number: the nearest, unless a
                # group nearly as near holds the number's count of units and
                # it does not (a 3 between the staves, over the bass's three
                # 8ths and just under the treble's 16th-8th-16th)
                found = {}
                for e in evs:
                    if e.beam_group is None or e.kind != "chord" or e.beam_group in found:
                        continue
                    grp = [o for o in evs if o.beam_group == e.beam_group]
                    gx0, gx1 = min(o.x for o in grp), max(o.x for o in grp)
                    if not (gx0 - 1.0 * il <= g.cx <= gx1 + 1.0 * il):
                        continue
                    ys = [o.stem_y[0] if o.stem == "up" else o.stem_y[1] for o in grp if o.stem_y]
                    found[e.beam_group] = (min(abs(g.cy - y) for y in ys) if ys else 1e9, grp)
                near = sorted(found.values(), key=lambda t: t[0])
                best = near[0] if near else None

                def fits(grp, k=None):
                    ws = [c.written for o in grp for c in o.cands[:1]]
                    u = sum(ws) / min(ws) if ws and min(ws) > 0 else F(0)
                    return u.denominator == 1 and u > 0 and int(u) % (k or n) == 0
                if alt and best is not None and not fits(best[1]) and fits(best[1], alt):
                    # of two readings of the number, the one the group's
                    # units count chooses its events
                    n, alt = alt, n
                if best is not None and not fits(best[1]):
                    best = next((t for t in near[1:] if t[0] <= best[0] + 1.5 * il and fits(t[1])), best)
                if (g.flags or {}).get("weak"):
                    # an unsure number: only over (or under the noteheads of)
                    # a beam group its number divides
                    near = sorted(((min([t[0]] + [abs(g.cy - o.y) for o in t[1]]), t[1]) for t in found.values()),
                                  key=lambda t: t[0])
                    best = next((t for t in near if fits(t[1])), None)
                    if best is None or best[0] > 4 * il:
                        continue
                if best is not None and best[0] <= 4 * il:
                    pool = self._with_rests(best[1], evs, n)
                else:
                    # unbeamed notes under a bare number: the run of n units
                    # centred on it is chosen below
                    pool = [e for e in evs if abs(e.x - g.cx) <= 3 * il * max(2, n)]
            if not pool:
                continue
            # choose the staff/voice: nearest events vertically
            pool.sort(key=lambda e: e.x)
            chains = {}
            for e in pool:
                chains.setdefault(e.chain, []).append(e)
            def vdist(es):
                return min(abs(g.cy - (e.stem_y[0] if e.stem == "up" else e.stem_y[1]) if e.stem_y else
                               abs(g.cy - e.y)) for e in es)
            ch = min(chains.values(), key=vdist)
            ch = [e for e in ch if id(e) not in used]
            if not ch:
                continue
            # without a bracket and with more events than the number spans, keep the run
            # centred on the number whose written length is n units
            if br is None and len(ch) > n:
                ch = self._tuplet_run(ch, n, g.cx) or ch
            for e in ch:
                used.add(id(e))
            hints.append(TupletHint(num=n, x=g.cx, y=g.cy, staff=ch[0].staff, events=ch, bracket=br is not None,
                                    score=g.score, read=id(g) in self.tuplet_read,
                                    alt=alt))
        for b in getattr(self, "free_brackets", []):
            bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if not (m.x0 <= bx < m.x1):
                continue
            pool = [e for e in evs if b[0] - 0.3 * il <= e.x <= b[2] + 0.3 * il and id(e) not in used]
            if len(pool) < 2:
                continue
            chains = {}
            for e in pool:
                chains.setdefault(e.chain, []).append(e)

            def vd(es):
                return min(abs(by - (e.stem_y[0] if e.stem == "up" else e.stem_y[1])) if e.stem_y else abs(by - e.y)
                           for e in es)
            ch = sorted(min(chains.values(), key=vd), key=lambda e: e.x)
            if len(ch) < 2:
                continue
            for e in ch:
                used.add(id(e))
            hints.append(TupletHint(num=None, x=bx, y=by, staff=ch[0].staff, events=ch, bracket=True, score=0.8))
        return hints

    def _with_rests(self, grp, evs, n):
        """A beam group under a tuplet number plus the rests of its staff
        inside it (and one just before or after it when that makes the n
        units the number counts)."""
        il = self.il
        st = grp[0].staff
        gx0, gx1 = min(e.x for e in grp), max(e.x for e in grp)
        rests = [e for e in evs if e.kind == "rest" and e.staff == st and not getattr(e, "measure_rest", False)]
        out = list(grp) + [r for r in rests if gx0 < r.x < gx1]

        def units_ok(es):
            ws = [e.cands[0].written for e in es]
            return sum(ws) == n * min(ws)
        if not units_ok(out):
            # (as far off as the group's notes are spaced)
            xs = sorted(e.x for e in grp)
            reach = max(2.5 * il, 1.5 * (xs[-1] - xs[0]) / (len(xs) - 1)) if len(xs) > 1 else 2.5 * il
            for r in sorted(rests, key=lambda r: min(abs(r.x - gx0), abs(r.x - gx1))):
                between = [e for e in evs if e.kind == "chord" and e.chain == grp[0].chain and e not in grp
                           and min(r.x, gx0) < e.x < max(r.x, gx1) and not (gx0 <= e.x <= gx1)]
                if (0 < gx0 - r.x <= reach or 0 < r.x - gx1 <= reach) and not between and units_ok(out + [r]):
                    out.append(r)
                    break
        return sorted(out, key=lambda e: e.x)

    def _tuplet_run(self, es, n, x):
        best = None
        for i in range(len(es)):
            for j in range(i + 1, len(es) + 1):
                run = es[i:j]
                ws = [e.cands[0].written for e in run]
                u = min(ws)
                if sum(ws) != n * u:
                    continue
                cx = (run[0].x + run[-1].x) / 2
                d = abs(cx - x)
                if best is None or d < best[0]:
                    best = (d, run)
        return best[1] if best else None

    def _voice_chains(self, m, force_split=(), flip=frozenset(), cross=()):
        """Assign every event of the measure to a voice chain; returns the list
        of chains (each a list of events in x order). Staves in force_split
        are split into an up-stem and a down-stem voice even when no column
        shows two voices at once (a voice that enters late). A stemless note
        or a mid-staff rest alone in its column goes to the upper voice by
        guess (listed in self._vc_guess); those in flip go to the lower.
        cross: [(id of an event, ids of events of another staff)]: those
        events join the event's voice (a voice crossing the staves, see
        _cross_candidates)."""
        il = self.il
        self._vc_guess = []
        evs = [e for e in m.events if not e.measure_rest]
        # units: beam groups move together
        unit_of = {}
        units = []
        for e in evs:
            if e.kind == "chord" and e.beam_group is not None:
                key = ("b", e.beam_group)
                if key not in unit_of:
                    unit_of[key] = len(units)
                    units.append([])
                units[unit_of[key]].append(e)
            else:
                units.append([e])
        chains = []
        for s in sorted({e.staff for e in evs} | set()):
            pass
        # home staff of a unit: the staff of most of its heads (rests: their own)
        def home(u):
            st = [n.staff for e in u for n in e.notes] or [e.staff for e in u]
            top = max(st.count(k) for k in set(st))
            best = sorted(k for k in set(st) if st.count(k) == top)
            if len(best) > 1:
                # as many heads on two staves: the staff of the chords' stems
                es = [e.staff for e in u if e.staff in best]
                if es:
                    return max(sorted(set(es)), key=es.count)
            return best[0]
        staff_units = {}
        for u in units:
            staff_units.setdefault(home(u), []).append(u)
        out = []
        for s, us in sorted(staff_units.items()):
            # layered if two units share a column
            layered = False
            xs = [(e.x, k) for k, u in enumerate(us) for e in u]
            xs.sort()
            for (xa, ka), (xb, kb) in zip(xs, xs[1:]):
                if ka != kb and xb - xa <= 0.55 * il:
                    layered = True
                    break
            if not layered:
                # heads of two units overlapping across: notes of one voice
                # follow each other, so these sound together (a second pushed aside)
                # (or touching, a unison or second apart, stems differing: a
                # head set beside another voice's)
                hb = [(n.gid.x0, n.gid.x1, k, n.gid.step, e.stem) for k, u in enumerate(us) for e in u
                      if e.kind == "chord" and not e.grace for n in e.notes if n.gid is not None]
                hb.sort(key=lambda t: t[0])
                for i, (a0, a1, ka, sa, da) in enumerate(hb):
                    for b0, b1, kb, sb, db in hb[i + 1:]:
                        if b0 >= a1 + 0.35 * il:
                            break
                        if kb == ka:
                            continue
                        if min(a1, b1) - b0 > 0.2 * il or (da != db and sa is not None and sb is not None
                                                           and abs(sa - sb) <= 1 and b0 - a1 <= 0.15 * il):
                            layered = True
                            break
                    if layered:
                        break
            if not layered and s not in force_split:
                ch = sorted([e for u in us for e in u], key=lambda e: e.x)
                out.append(("single", s, ch))
                continue
            upper, lower, third = [], [], []
            full = m.nominal
            stf = self.sys.staves[s - 1]
            stem_x = {"up": [], "down": []}
            for u in us:
                for e in u:
                    if e.kind == "chord" and e.stem in stem_x and not e.grace:
                        stem_x[e.stem].append(e.x)
            def col_side(u, d):
                """Chords of u sharing a column with another unit's chord
                stemmed the same way d: +1 if u's heads lie below it, -1
                above (0: none). One voice sounds one chord at a time, so
                of two such chords the lower is the lower voice's, both
                voices stemmed one way (a bass far below the staff)."""
                side = 0
                for e in u:
                    if e.kind != "chord" or e.grace or e.stem != d:
                        continue
                    for v in us:
                        if v is u:
                            continue
                        for o in v:
                            if o.kind == "chord" and not o.grace and o.stem == d and abs(o.x - e.x) <= 0.55 * il:
                                if min(n.y for n in e.notes) > max(n.y for n in o.notes):
                                    side += 1
                                elif max(n.y for n in e.notes) < min(n.y for n in o.notes):
                                    side -= 1
                return side
            for u in us:
                dirs = [e.stem for e in u if e.kind == "chord" and e.stem]
                if dirs:
                    d = _stem_majority(dirs)
                    if d is None:
                        # as many stems up as down (a beam across the
                        # staves): the stems on the unit's own staff tell its
                        # voice there, else its first chord's
                        d = _stem_majority([e.stem for e in u if e.kind == "chord" and e.stem and e.staff == s])
                    if d is None:
                        d = min((e for e in u if e.kind == "chord" and e.stem), key=lambda e: e.x).stem
                    # Regression: OLiMPiC dev, a bass voice stemmed up under
                    # beamed 8ths stemmed up, read as one voice: notes dropped
                    if d == "up" and col_side(u, d) > 0:
                        d = "down"
                    elif d == "down" and col_side(u, d) < 0:
                        d = "up"
                    e = u[0]
                    if (full and len(u) == 1 and e.kind == "chord" and not e.grace and e.cands
                            and e.cands[0].written >= full
                            and any(o.kind == "chord" and not o.grace and o.stem == d and o.x > e.x + 0.55 * il
                                    for v in us if v is not u for o in v)):
                        # a chord held through the bar, a chord stemmed its
                        # way entering later: one voice cannot sound both, the
                        # held one is a voice of its own (a guess the flip
                        # search may undo). Regression: OLiMPiC dev, a dotted
                        # half under a melody cut to a half
                        self._vc_guess.append(e)
                        if id(e) not in flip:
                            third.append(e)
                            continue
                    (upper if d == "up" else lower).extend(u)
                    continue
                e = u[0]
                if (e.kind == "chord" and not e.grace and e.cands and e.cands[0].written >= 4
                        and all(any(x > e.x + 0.55 * il for x in xs) for xs in stem_x.values())):
                    # a whole note with both stemmed voices moving after it
                    # in the bar belongs to neither: a third voice (a held
                    # chord under a melody and a bass). Regression: OLiMPiC
                    # dev, read as a half note of the upper voice
                    third.append(e)
                    continue
                if e.kind == "rest":
                    mid = stf.mid_at(e.x)
                    if e.y < mid - 0.6 * il:
                        upper.append(e)
                    elif e.y > mid + 0.6 * il:
                        lower.append(e)
                    else:
                        # the voice that has nothing in this column
                        col = [o for o in evs if o is not e and abs(o.x - e.x) <= 0.55 * il and o.staff == e.staff]
                        if any(o.stem == "up" for o in col):
                            lower.append(e)
                        elif any(o.stem == "down" for o in col):
                            upper.append(e)
                        else:
                            self._vc_guess.append(e)
                            (lower if id(e) in flip else upper).append(e)
                else:   # stemless chord: by height against what shares its column (chords or rests)
                    def touching(o):
                        # a head of o set right beside one of e's, a unison or second away
                        return o.kind == "chord" and any(
                            a.gid is not None and b.gid is not None and a.gid.step is not None and b.gid.step is not None
                            and abs(a.gid.step - b.gid.step) <= 1
                            and max(a.gid.x0, b.gid.x0) - min(a.gid.x1, b.gid.x1) <= 0.35 * il
                            for a in e.notes for b in o.notes)
                    col = [o for o in evs if o is not e and o.staff == e.staff and o.kind in ("chord", "rest")
                           and (abs(o.x - e.x) <= 1.2 * il or touching(o))]
                    ys = [n.y for o in col for n in o.notes] + [o.y for o in col if o.kind == "rest"]
                    cd = {o.stem for o in col if o.kind == "chord" and o.stem}
                    if cd == {"up"}:
                        # beside an up-stem voice: the other one, whatever its height
                        lower.append(e)
                    elif cd == {"down"}:
                        upper.append(e)
                    elif ys and np.mean([n.y for n in e.notes]) > np.mean(ys):
                        lower.append(e)
                    elif ys:
                        upper.append(e)
                    else:
                        # alone in its column: a note as long as the bar
                        # goes to the voice the stemmed chords after it are
                        # not in (it holds while they move), anything else
                        # (a black head whose stem was missed) by default to
                        # the upper. Regression: OLiMPiC dev, a whole note
                        # before up-stemmed 8ths shortened to a half; bench
                        # 0039, stemless black heads sent below their voice
                        later = {o.stem for v in us for o in v if o.kind == "chord" and o.stem and not o.grace
                                 and o.x > e.x + 0.55 * il}
                        low = later == {"up"} and bool(e.cands) and e.cands[0].written >= (m.nominal or F(4))
                        self._vc_guess.append(e)
                        (upper if (id(e) in flip) == low else lower).append(e)
            # a rest placed by its height in the column of a chord of that same
            # voice sounds with it: it is the other voice's (both voices
            # written with their stems the other way, cross-staff chords)
            guess = {id(o) for o in self._vc_guess}
            for a, b in ((upper, lower), (lower, upper)):
                for e in [e for e in a if e.kind == "rest" and id(e) not in guess]:
                    def shares(lst):
                        return any(o is not e and o.kind == "chord" and not o.grace and abs(o.x - e.x) <= 0.55 * il
                                   for o in lst)
                    if shares(a) and not shares(b):
                        a[:] = [o for o in a if o is not e]
                        b.append(e)
            for name, ch in (("upper", upper), ("lower", lower), ("third", third)):
                if ch:
                    out.append((name, s, sorted(ch, key=lambda e: e.x)))
        for anchor, moved in cross:
            ka = next((k for k, (_, _, ch) in enumerate(out) if any(id(e) == anchor for e in ch)), None)
            mv = [e for _, _, ch in out for e in ch if id(e) in moved]
            if ka is None or not mv:
                continue
            out = [(name, s, [e for e in ch if id(e) not in moved]) for name, s, ch in out]
            name, s, ch = out[ka]
            out[ka] = (name, s, sorted(ch + mv, key=lambda e: e.x))
            out = [t for t in out if t[2]]
        chains = []
        for k, (name, s, ch) in enumerate(out):
            for e in ch:
                e.chain = k
            chains.append(ch)
        self._chain_meta = out
        return chains

    def _apply(self, m, sev, sol, groups):
        for se in sev:
            e = se.ev
            e.dropped, e.onset, e.dur, e.cand, tup, ratio = _timing(se, sol, groups)
            if not e.dropped:
                e.tuplet, e.ratio, e.tuplet_pos = tup, ratio, None
        m.events = [e for e in m.events if not getattr(e, "dropped", False)]
        _tuplet_ends([(se, se.ev) for se in sev if not se.ev.dropped])
        # confidence per event: its candidate cost
        for se in sev:
            e = se.ev
            qi = sol.choice.get(se.idx, 0)
            if qi is not None and qi >= 0:
                e.conf = min(e.conf, math.exp(-e.cands[qi].cost / 3.0))

    def _alt_summary(self, m, sev, sol, groups):
        T = rhythm.TPQ
        evs = []
        for se in sev:
            e = se.ev
            qi = sol.choice.get(se.idx, 0)
            d = sol.durs.get(se.idx, 0)
            evs.append({"staff": e.staff, "chain": e.chain, "x": round(e.x, 1),
                        "onset": str(F(sol.onsets.get(se.idx, 0), T)), "dur": str(F(d, T)),
                        "pitches": [n.midi for n in e.notes] if e.kind == "chord" else [],
                        "dropped": qi is not None and qi < 0,
                        "why": e.cands[qi].why if qi is not None and qi >= 0 else "dropped"})
        return {"cost": round(sol.cost, 3), "length": str(F(sol.length, T)), "events": evs,
                "details": sorted(set(sol.details))}

    def _number_voices(self, m):
        """Voice numbers: staff 1 -> 1..4, staff 2 -> 5..8 (upper chain first)."""
        meta = getattr(self, "_chain_meta", [])
        per_staff = {}
        num = {}
        order = {"upper": 0, "single": 0, "lower": 1}
        for k, (name, s, ch) in sorted(enumerate(meta), key=lambda t: (t[1][1], order.get(t[1][0], 2))):
            j = per_staff.get(s, 0)
            per_staff[s] = j + 1
            num[k] = 4 * (s - 1) + 1 + j
        for e in m.events:
            if e.measure_rest:
                # its own voice unless its staff has none
                s = e.staff
                used = {num[c] for c, (nm, ss, ch) in enumerate(meta) if ss == s}
                v = 4 * (s - 1) + 1
                while v in used:
                    v += 1
                e.voice = v
            else:
                e.voice = num.get(e.chain, 4 * (e.staff - 1) + 1)


def seam_stripes(gray, system):
    """Blank stripes the chunk layout inserted between two staves' bands.
    Each staff's band is cut from the frame half-way between it and its
    neighbour and pasted at its normalized place; when the source staves sit
    closer than the layout's, a stripe of blank rows opens there, centred on
    the layout's midpoint between the two staves, while the music (stems,
    beams, barlines, ledger notes between the staves) runs on unbroken in the
    source. Returns [(first_row, last_row)]."""
    st = system.staves if system is not None else []
    if len(st) < 2:
        return []
    H, W = gray.shape[:2]
    il = system.interline or 20.0
    ink = (gray < 160).sum(1)
    blank = ink <= max(2, int(0.002 * W))
    out = []
    for k in range(len(st) - 1):
        ym = (st[k].bottom + st[k + 1].top) / 2.0
        y = int(round(ym))
        cand = [r for r in (y, y - 1, y + 1) if 0 <= r < H and blank[r]]
        if not cand:
            continue
        ya = yb = cand[0]
        while ya - 1 >= 0 and blank[ya - 1]:
            ya -= 1
        while yb + 1 < H and blank[yb + 1]:
            yb += 1
        if abs((ya + yb) / 2.0 - ym) <= 1.5 and yb - ya + 1 <= 2.5 * il and ya > st[k].bottom and yb < st[k + 1].top:
            out.append((ya, yb))
    return out


def close_seams(dets, system):
    """Remove the layout's seam stripes (see seam_stripes) so the music runs
    on as in the source: a stem, beam or ledger note crossing between the
    staves is whole again and keeps its place against its own staff. Columns
    are untouched (every x the reader reports stays the chunk's x).
    Returns (dets, system, stripes)."""
    from . import detections as _d
    g = dets.image if dets.image.ndim == 2 else cv2.cvtColor(dets.image, cv2.COLOR_BGR2GRAY)
    stripes = seam_stripes(g, system)
    if not stripes:
        return dets, system, []
    H = g.shape[0]
    drop = np.zeros(H, bool)
    for ya, yb in stripes:
        drop[ya:yb + 1] = True
    keep = ~drop
    before = np.concatenate([[0], np.cumsum(drop)])          # rows removed above row y

    def map_y(y):
        yi = int(min(max(math.floor(y), 0), H))
        return y - before[yi]

    img = dets.image[keep]
    masks = {k: (m[keep] if m is not None and m.shape[0] == H else m) for k, m in dets.masks.items()}
    glyphs = []
    for gl in dets.glyphs:
        y0, y1 = map_y(gl.y0), map_y(gl.y1)
        glyphs.append(_d.Glyph(gl.cls, gl.cx, (y0 + y1) / 2.0, gl.w, max(1.0, y1 - y0), gl.score, gl.gid, gl.flags))
    nd = _d.Detections(img, glyphs, masks, source=dets.source, truth=dets.truth, interline=dets.interline)
    staves = []
    for s in system.staves:
        ys = s.ys - before[np.clip(np.floor(s.ys).astype(int), 0, H)]
        t = staffmod.Staff(ys, s.x0, s.x1, s.thickness, s.index)
        t.support, t.cut = s.support, s.cut
        staves.append(t)
    ns = staffmod.System(staves, system.width, int(keep.sum()), system.interline)
    return nd, ns, stripes


def _timing(se, sol, groups):
    """(dropped, onset, duration, candidate, tuplet, ratio) of solver event se
    in solution sol (quarters)."""
    T = rhythm.TPQ
    e = se.ev
    qi = sol.choice.get(se.idx, 0)
    if qi is None or qi < 0:
        return True, F(sol.onsets.get(se.idx, 0), T), F(0), e.cands[0], None, F(1)
    tup, ratio = None, F(1)
    if se.group is not None:
        go = groups[se.group][sol.ratios[se.group]]
        if go.tuplet:
            tup, ratio = go.tuplet, go.ratio
    return False, F(sol.onsets[se.idx], T), F(sol.durs[se.idx], T), e.cands[qi], tup, ratio


def _tuplet_ends(pairs):
    """Tuplet start/stop per tuplet group: pairs of (solver event, the event
    written for it), the dropped ones left out."""
    by = {}
    for se, e in pairs:
        if e.tuplet and se.group is not None:
            by.setdefault(se.group, []).append(e)
    for es in by.values():
        es.sort(key=lambda e: e.onset)
        es[0].tuplet_pos = "start"
        if len(es) > 1:
            es[-1].tuplet_pos = "stop"


def _sound(sev, sol):
    """What a reading of a bar sounds like: (onset, duration, pitches) of each
    chord it keeps (rests and dropped chords sound nothing)."""
    out = []
    for se in sev:
        if se.ev.kind != "chord":
            continue
        qi = sol.choice.get(se.idx, 0)
        if qi is not None and qi < 0:
            continue
        out.append((sol.onsets.get(se.idx, 0), sol.durs.get(se.idx, 0),
                    tuple(sorted(n.midi for n in se.ev.notes))))
    return tuple(sorted(out))


def distinct_readings(sev, sols, n=N_READINGS):
    """The next solutions after the best (sols[0]) that sound different from
    it and from each other, at most n, cheapest first. Readings that differ
    only in their rests sound the same: the recording cannot tell them apart."""
    seen = {_sound(sev, sols[0])} if sols else set()
    out = []
    for s_ in sols[1:]:
        k = _sound(sev, s_)
        if k in seen:
            continue
        seen.add(k)
        out.append(s_)
        if len(out) >= n:
            break
    return out


def reading_measure(m, k):
    """Measure m read its k-th alternative way (1-based, m.readings), as a
    copy: its events carry that reading's onsets, durations and tuplets (the
    events' notes and grace notes are shared with m). None if m has no k-th
    reading."""
    if not 1 <= k <= len(m.readings) or m.solver_input is None:
        return None
    sev, groups = m.solver_input
    sol = m.readings[k - 1]
    L = F(sol.length, rhythm.TPQ)
    in_sev = {id(se.ev) for se in sev}
    kept = {id(e) for e in m.events}
    voice_of = {}
    for e in m.events:
        voice_of.setdefault(e.chain, e.voice)
    pairs = []
    for se in sev:
        e = copy.copy(se.ev)
        dropped, e.onset, e.dur, e.cand, tup, ratio = _timing(se, sol, groups)
        if dropped:
            continue
        e.dropped = False
        e.tuplet, e.ratio, e.tuplet_pos = tup, ratio, None
        if id(se.ev) not in kept:
            # dropped by the chosen reading: its voice was not numbered, its
            # chain's was; and it has no beams or graces of its own written
            e.voice = voice_of.get(e.chain, 4 * (e.staff - 1) + 1)
            e.beam_tags, e.graces = [], []
        pairs.append((se, e))
    _tuplet_ends(pairs)
    evs = [e for _, e in pairs]
    for e in m.events:
        if id(e) not in in_sev:          # a whole-bar rest: as long as the bar
            r = copy.copy(e)
            if r.measure_rest:
                r.onset, r.dur = F(0), L
            evs.append(r)
    out = copy.copy(m)
    out.events = evs
    out.length = L
    out.cost = float(sol.cost)
    out.status = ";".join(sorted(set(sol.details)))
    out.alternatives, out.readings, out.solver_input = [], [], None
    return out


def reading_result(res, k):
    """The system read with every bar that has a k-th alternative reading
    (Measure.readings) read that way, the others as chosen: (SystemResult,
    indices of the bars read the other way), or None if no bar has one."""
    ms, alt = [], []
    for i, m in enumerate(res.measures):
        r = reading_measure(m, k)
        if r is not None:
            alt.append(i)
        ms.append(r or m)
    if not alt:
        return None
    out = copy.copy(res)
    out.measures = ms
    return out, alt


def _attach_marks(a, res):
    """Articulations, slurs, hairpins, octave shifts ... (marks.py) on the
    solved system. They never change what the notes are: if placing them
    fails, the system is kept without them and the failure logged."""
    from . import marks
    if not (a.opts or {}).get("marks", True):
        return
    try:
        marks.attach(a, res)
    except Exception as e:  # noqa: BLE001
        res.log.append(f"marks not written: {type(e).__name__}: {e}")
        if (a.opts or {}).get("strict_marks"):
            raise


def _attach_text(a, res):
    """Text and numbers (text.py): dynamics, words, tempo, chord symbols,
    lyrics, fingerings, volta numbers, multi-bar rest counts, bar numbers;
    read from the image, or given (opts "text_items": TextItems, e.g. a
    born-digital PDF's own text). Like the marks, a failure keeps the
    system without them."""
    from . import text
    opts = a.opts or {}
    if not opts.get("text", True):
        return
    for g, es in getattr(a, "_utup_digit", {}).values():
        if any(getattr(e, "tuplet", None) for e in es):
            a.tuplet_digit_ids.add(id(g))       # the bar's arithmetic took it as the group's number
    try:
        text.attach(a, res, items=opts.get("text_items"))
    except Exception as e:  # noqa: BLE001
        res.log.append(f"text not written: {type(e).__name__}: {e}")
        if (a.opts or {}).get("strict_marks"):
            raise


def assemble(dets, state=None, system=None, opts=None):
    """Read one system. Returns (SystemResult, state_out, info)."""
    if system is None:
        system = staffmod.find_staves(dets.image, dets.mask("staff_line"))
    dets, system, stripes = close_seams(dets, system)
    a = Assembler(dets, system, state, opts)
    a.stripes = stripes
    res = a.run()
    _attach_marks(a, res)
    _attach_text(a, res)
    st = getattr(a, "state_out", dict(state or {}))
    st = dict(st)
    st["seen"] = True
    return res, st, a
