"""The weights of the rhythm solver's costs, by name.

Every charge the solver (rhythm.solve) and the duration candidates
(assemble._cands, tuplet options, dropping an event) make is a named feature
times a weight: a reading's cost is w . phi(reading). HAND holds the
hand-set weights; models/costs.json (written by train/learn_costs.py), when
present, holds learned ones and overrides them name by name. Set
PRIMAVISTA_COSTS=hand to use the hand weights only (or to a path, to use
another file).

Candidate features that come with a score ("head half" from a black head
costs 1.0 + 3.0 x its score) are two features: the name (value 1) and the
name + "_s" (value: the score).
"""
from __future__ import annotations

import bisect
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, "models", "costs.json")

HAND = {
    # ---- rhythm.solve: where an event sits against the other voices
    "column": 10.0,          # same column, different onsets
    "column_edge": 2.0,      # at a column's edge (0.3-0.55 il apart), different onsets
    "column_tuplet": 1.5,    # nearly one column, a tuplet's onset a fraction of a beat off a plain one's
    "far_same": 6.0,         # far apart, same onset
    "near_same": 0.8,        # near (a pushed-aside head), same onset
    "pushed": 0.3,           # a pushed-aside head read in its partner's column
    "late": 1.5,             # a voice entering after the downbeat (hidden rests)
    "gap": 3.0,              # a voice skipping time (a missed rest)
    "late_dist": 2.0,        # a late entry's onset away from where its x puts it (share of the span)
    "late_level": 1.0,       # ... on a weak metrical position (0 / 0.3 / 0.6 / 0.9)
    # ... two neighbours of a voice: engraving gives a longer note more room
    # after it. Value: |log2| of their duration ratio. 0 by hand, learned
    "space_equal": 0.0,      # equal room after each, different values
    "space_order": 0.0,      # the one with less room after it read longer
    # ---- rhythm.solve: the whole bar
    "early_end": 2.5,        # a voice ending before the barline
    "staff_incomplete": 3.0,  # a staff with no voice running the whole bar
    "short": 6.0,            # a bar shorter than the time signature (not a pickup)
    "short_pickup": 1.0,     # a short first bar of the piece (anacrusis)
    "short_edge": 2.5,       # a short bar at a repeat / end of the system
    # ---- assemble: voices and bar length
    "split": 1.0,            # a one-voice-looking staff read as two voices
    "cross_staff": 1.0,      # a voice read across the staves (a staff's notes moved into the other's voice)
    "overfull": 15.0,        # a bar that only reads longer than its time signature
    # ---- assemble: dropping an event (a false detection)
    "drop": 4.0, "drop_s": 4.0,   # score < 0.9: 4 + 4 x score
    "drop_sure": 8.0,        # score >= 0.9
    "drop_outside": 3.0,     # a rest far outside the system
    # ---- assemble._cands: misreads of the duration, black heads
    "beam+1 (stem cut)": 0.2, "beam+2 (stem cut)": 0.3, "beam+3 (stem cut)": 0.5,
    "beam+1 (cut)": 0.5, "beam+2 (cut)": 1.0,
    "beam+1": 3.0, "beam-1": 3.0,
    "flag+1": 3.0, "flag-1 multi": 3.0, "flag-1": 2.0, "flag-1_s": 3.0,
    "flag missed": 5.0,
    "head half": 1.0, "head half_s": 3.0,
    # ---- hollow heads, rests, dots
    "head black": 1.0, "head black_s": 3.0,
    "head whole": 1.5, "head whole_s": 3.0,
    "whole head half": 1.0, "whole head half_s": 3.0,
    "rest wh": 1.0, "rest wh_s": 2.0,      # whole <-> half rest
    "rest": 1.5, "rest_s": 2.5,            # other rest shapes
    # ... -log p of the other class at the glyph's peak (the network's
    # alternatives, calibrated): 0 by hand, learned
    "head half_nll": 0.0, "head black_nll": 0.0, "head whole_nll": 0.0, "whole head half_nll": 0.0,
    "rest wh_nll": 0.0, "rest_nll": 0.0,
    "dot+1": 2.5, "dot+1 blank": 6.0,
    "dot-1": 1.0, "dot-1_s": 2.5,
    # ---- tuplet groups
    "tup_alt": 1.0,          # a printed number read another way (x its option cost 1-2)
    "tup_ignore": 5.0,       # a printed number read as no tuplet
    "tup_other": 1.5,        # a number the network and the text reader read differently, read as the less sure
    "brk_plain": 2.5, "brk_3": 0.5, "brk_5": 1.0, "brk_7": 1.0, "brk_2": 1.0,   # a bracket without number
    "utup_3": 3.5, "utup_5": 4.5, "utup_7": 5.0, "utup_2": 5.0,   # a beam group as an unmarked tuplet
    "utup_rest": 0.5,        # ... taking in the voice's rest beside it
    "utup_digit": -2.0,      # ... under a digit read as a fingering
    "utup_weak": -1.0,       # ... under a number the network was unsure of but the text reader read
}
NAMES = list(HAND)
# charges about where events sit and how long the bar is, not misreads of an event
STRUCTURAL = {"column", "column_edge", "column_tuplet", "far_same", "near_same", "pushed", "late", "gap", "late_dist", "late_level", "early_end",
              "staff_incomplete", "short", "short_pickup", "short_edge", "split", "cross_staff", "overfull", "space_equal",
              "space_order"}

_active = None
_source = "hand"
_conf = None


def load(path=None):
    """The weights in force: HAND overridden by the learned file (if any)."""
    global _active, _source
    w = dict(HAND)
    p = path if path is not None else os.environ.get("PRIMAVISTA_COSTS") or DEFAULT_PATH
    src = "hand"
    if p != "hand" and os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            js = json.load(f)
        for k, v in (js.get("weights") or {}).items():
            if k in w:
                w[k] = float(v)
        src = os.path.basename(p)
        _set_conf(js.get("conf"))
    else:
        _set_conf(None)
    _active, _source = w, src
    return w


def _set_conf(spec):
    """The bar-confidence model: logistic regression on standardized bar
    features, then an isotonic map (calibration)."""
    global _conf
    if not spec:
        _conf = None
        return
    import math
    names, mu, sd, coef, b = spec["features"], spec["mean"], spec["scale"], spec["coef"], spec["intercept"]
    xs, ys = spec["iso_x"], spec["iso_y"]

    def model(f):
        z = b + sum(c * (float(f.get(k, 0.0)) - m) / s for k, m, s, c in zip(names, mu, sd, coef))
        p = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))
        if p <= xs[0]:
            return float(ys[0])
        if p >= xs[-1]:
            return float(ys[-1])
        i = bisect.bisect_right(xs, p)
        x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
        return float(y0 + (y1 - y0) * (p - x0) / (x1 - x0)) if x1 > x0 else float(y1)
    _conf = model


def conf_model():
    """f(bar features) -> calibrated probability the bar is right, or None."""
    weights()
    return _conf


def weights():
    if _active is None:
        load()
    return _active


def source():
    weights()
    return _source


def use(w):
    """Use these weights (a dict; missing names keep their hand value), or
    the hand ones (None). Returns the previous weights."""
    global _active, _source
    prev = weights()
    if w is None:
        _active, _source = dict(HAND), "hand"
    else:
        _active, _source = {**HAND, **w}, "custom"
    return prev


def use_conf(spec):
    """Use this bar-confidence model (the "conf" entry of costs.json), or
    none (None: the solver's heuristic)."""
    weights()
    _set_conf(spec)


def cost(feat, w=None):
    """w . feat for a feature dict (or tuple of (name, value) pairs)."""
    w = w or weights()
    items = feat.items() if isinstance(feat, dict) else feat
    return sum(w[k] * v for k, v in items)
