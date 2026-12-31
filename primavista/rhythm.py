"""The column solver: the durations and onsets of one measure.

In engraved music, events that sound together share an x-column across all
voices and staves, and onsets increase with x. Each event (chord / rest) of
the measure carries candidate written durations with costs (head type, beam
or flag count, dots), its voice chain, and maybe a tuplet group (a detected
number or bracket, or a beam group that could be an unmarked tuplet).

Formulation. Events are visited left to right (x). A state holds, per chain,
the time its next event starts (`cur`) and the onset of its last event. An
event of chain c starts at cur[c] (or, for a chain that enters late, at a
time snapped to another chain's column or interpolated from x); every choice
of its duration (and of its tuplet group's ratio, at the group's first
event) is a branch. Placing it is checked against the last event of every
other chain:

    |dx| <= core           same column     -> same onset (else heavy cost)
    core < |dx| <= tight   column's edge   -> same onset (else a lighter cost:
                                              tight spacing sets onsets this close)
    tight < dx <= loose    near column     -> later onset, or the same one
                                              (a head pushed aside) at a small cost
    dx > loose             later column    -> strictly later onset (else pruned)

Every chain must end at the bar length L (the time signature's, or a short
bar where allowed); a chain that ends early, enters late, or skips time
costs. States with the same future (cur, last onsets, open tuplet choices)
are merged (dynamic programming), keeping a few per key for alternatives,
and the beam keeps the cheapest. The best final state is the reading; the
next distinct ones are alternatives and the gap is the bar's confidence.

Durations are exact integers (TPQ ticks per quarter) so sums never drift.

Costs are weights x named features (primavista/costs.py): each Solution
carries the features it was charged (Solution.features), so the weights can
be learned. `force` restricts events to given onsets / durations (forced
decoding: is the true reading reachable, and what does it cost?).
"""
from __future__ import annotations

import bisect
import math
import threading
import time
from collections import OrderedDict
from fractions import Fraction as F

from . import costs as _costs

TPQ = 80640            # ticks per quarter: 128th notes, double dots, tuplets 3/5/7/9 exact
_ODD = TPQ // (TPQ & -TPQ)   # a duration of plain (not tuplet) values is a multiple of TPQ's odd part


def _written(d, wt=None):
    """The written value spacing goes by: d itself when plain, else wt if
    known, else the plain power-of-two value at or above d (a triplet 16th's
    sounding 1/6 quarter is written as a 16th)."""
    if d % _ODD == 0:
        return d
    if wt:
        return wt
    return TPQ * 2.0 ** math.ceil(math.log2(d / TPQ) - 1e-9)

# the hand-set costs (negative log-likelihood-ish units); the solver reads
# the weights in force from costs.py (these are their hand values)
C_COLUMN = 10.0        # same column, different onsets
C_FAR_SAME = 6.0       # far apart, same onset
C_NEAR_SAME = 0.8      # near (pushed-aside head), same onset
C_LATE = 1.5           # a chain that enters after the downbeat (hidden rests)
C_GAP = 3.0            # a chain skipping time (a missed rest)
C_EARLY_END = 2.5      # a chain ending before the barline
C_STAFF_INCOMPLETE = 3.0   # a staff with no chain running the whole bar
C_SHORT = 6.0          # a bar shorter than the time signature (not a pickup)
C_SHORT_PICKUP = 1.0   # a short first bar of the piece (anacrusis)
C_SHORT_EDGE = 2.5     # a short bar at a repeat / end of the system
C_UNKNOWN_L = 0.0
C_PUSHED = 0.3         # reading a pushed-aside head in its partner's column
# search work (states expanded + 4 per lookahead) after which a bar's beam is
# narrowed: ~0.25 s of one core; the largest val bar needs ~90k
WORK_BUDGET = 150_000
# a bar whose best reading costs more than WIDEN_AT (or has none) is searched
# again with a WIDEN times wider beam (and work budget); the cheaper readings
# of both are kept. Regression: bench 0075 (30 events: the beam of 96 lost
# the true reading, cost 7.9, and returned one costing 17.9). Only a very
# poor reading gains from it: on every third bench line, of 76 wide
# searches above 4 the 3 that found a cheaper reading all started above 25,
# and the other 68 took four fifths of the time spent widening. Dense bars
# of a score for several instruments gain from 12 up (quartets_camera with
# r1's detections: two pages read worse with 25, as before with 4, at 8 or
# 12); with r3 held-out OLiMPiC dev and those pages read alike at 12 and
# 25 (one system an edit better), at 1% more search work
WIDEN_AT = 12.0
# ... but a reading a meter is chosen by (assemble: a bar read freely or in
# each candidate meter, its length and cost compared) is searched again
# above WIDEN_AT_METER: a cost a few points too high there picks the wrong
# meter for every bar. Regression: OLiMPiC dev, a 3/4 system whose first
# bar's free reading, not widened, came out 5 quarters long: read in 5/4
WIDEN_AT_METER = 4.0
WIDEN = 4
# room after two neighbours of a voice (log2 of the ratio): below SPACE_EQUAL
# it counts as equal, above SPACE_ORDER as clearly more
SPACE_EQUAL = 0.15
SPACE_ORDER = 0.35
# the core of a column (il): heads sounding together sit within a quarter
# space of each other across staves (99% of engraved pairs); between it and
# the column's edge (0.55 il), tightly spaced music (16ths or a dotted rhythm
# against the other staff) also sets different onsets, so a different onset
# there costs "column_edge", not "column"
COLUMN_CORE = 0.3


def ticks(q):
    """Quarters (Fraction) -> ticks."""
    v = F(q) * TPQ
    return int(v) if v.denominator == 1 else int(round(float(v)))


class GroupOpt:
    """One option for a tuplet group: ratio (sounding/written), tuplet
    (actual, normal) or None, cost; feat: its cost's features ({name:
    value}, see costs.py), cost = w . feat when given."""
    __slots__ = ("ratio", "tuplet", "cost", "num", "den", "feat")

    def __init__(self, ratio, tuplet, cost=None, feat=None):
        self.ratio = F(ratio)
        self.tuplet = tuplet
        self.feat = tuple((feat or {}).items()) if isinstance(feat, dict) else tuple(feat or ())
        self.cost = _costs.cost(self.feat) if cost is None else cost
        self.num, self.den = self.ratio.numerator, self.ratio.denominator


class SEvent:
    """Solver view of an event. cfeat: per candidate, the features of its
    cost (a tuple of (name, value)); drop_feat: those of dropping it."""
    __slots__ = ("idx", "chain", "x", "cands", "group", "staff", "ev", "next_x", "is_rest", "drop_cost", "x_alt",
                 "cfeat", "drop_feat")

    def __init__(self, idx, chain, x, cands, group, staff, ev=None, is_rest=False, drop_cost=None, x_alt=None,
                 cfeat=None, drop_feat=None):
        self.idx, self.chain, self.x, self.cands = idx, chain, x, cands   # cands: [(written ticks, cost)]
        self.group, self.staff, self.ev = group, staff, ev
        self.next_x = None
        self.is_rest = is_rest
        self.drop_cost = drop_cost
        # a head pushed aside (a second / unison against another voice's head,
        # maybe past its dot): it may sound in that head's column instead
        self.x_alt = x_alt
        self.cfeat = cfeat
        self.drop_feat = drop_feat


class Solution:
    def __init__(self, cost, onsets, durs, choice, ratios, length, details, features=None):
        self.cost = cost
        self.onsets = onsets        # per event idx: ticks
        self.durs = durs            # per event idx: sounding ticks (0: dropped)
        self.choice = choice        # per event idx: cand index (-1: dropped)
        self.ratios = ratios        # per group: option index
        self.length = length        # ticks
        self.details = details      # list of str (what was charged)
        self.features = features if features is not None else {}   # {name: value}: cost = w . features

    def signature(self):
        return (tuple(sorted(self.onsets.items())), tuple(sorted(self.durs.items())))


def solve(events, n_chains, groups, L_nom=None, il=20.0, short_cost=None, beam=96, per_key=3,
          n_alt=3, chain_staff=None, anchored=None, max_len=None, time_budget=6.0, beat=None,
          work_budget=WORK_BUDGET, short_kind="short", force=None, weights=None, widen_at=WIDEN_AT, spent=None):
    """See _solve; a bar read at a cost above widen_at (None: never) is
    searched again with a wider beam, unless the first search kept every
    state (the wider one would find the same readings). A search already
    made with the same input is not made again (a bar's voice readings
    often repeat one: _memo_solve). spent: a dict whose "work" counts the
    search work done (states expanded, as _solve counts it)."""
    kw = dict(L_nom=L_nom, il=il, short_cost=short_cost, per_key=per_key, n_alt=n_alt, chain_staff=chain_staff,
              anchored=anchored, max_len=max_len, time_budget=time_budget, beat=beat, short_kind=short_kind,
              force=force, weights=weights)
    out, pruned, work = _memo_solve(events, n_chains, groups, beam=beam, work_budget=work_budget, **kw)
    if spent is not None:
        spent["work"] = spent.get("work", 0) + work
    if widen_at is None or (out and out[0].cost <= widen_at) or not pruned:
        return out
    wide, _, work = _memo_solve(events, n_chains, groups, beam=beam * WIDEN, work_budget=work_budget * WIDEN, **kw)
    if spent is not None:
        spent["work"] = spent.get("work", 0) + work
    merged, seen = [], set()
    for sol in sorted(wide + out, key=lambda s_: s_.cost):
        sig = sol.signature()
        if sig not in seen:
            seen.add(sig)
            merged.append(sol)
    return merged[:n_alt + 1]


_MEMO = OrderedDict()
_MEMO_N = 32
_MEMO_LOCK = threading.Lock()


def _items(d):
    return None if d is None else tuple(sorted(d.items(), key=repr))


def _memo_key(events, n_chains, groups, kw):
    """Everything a search depends on, hashable."""
    evs = tuple(sorted((e.idx, e.chain, e.x, tuple(e.cands), e.group, e.staff, e.is_rest, e.drop_cost, e.x_alt,
                        tuple(tuple(f) for f in e.cfeat) if e.cfeat else None,
                        tuple(e.drop_feat) if e.drop_feat else None) for e in events))
    gs = tuple(sorted(((g, tuple((o.ratio, o.tuplet, o.cost, o.feat) for o in opts)) for g, opts in groups.items()),
                      key=repr))
    k2 = tuple((k, _items(v) if isinstance(v, dict) else v) for k, v in sorted(kw.items()) if k != "weights")
    return evs, n_chains, gs, k2, _items(kw.get("weights") or _costs.weights())


def _copy(sols):
    return [Solution(s_.cost, dict(s_.onsets), dict(s_.durs), dict(s_.choice), dict(s_.ratios), s_.length,
                     list(s_.details), dict(s_.features)) for s_ in sols]


def _memo_solve(events, n_chains, groups, **kw):
    """_solve, remembering the last _MEMO_N searches by their whole input:
    (solutions (copies: callers charge them), whether the beam cut any
    state, the work done (0 when remembered))."""
    try:
        key = _memo_key(events, n_chains, groups, kw)
    except TypeError:            # something unhashable: just search
        stats = {}
        out = _solve(events, n_chains, groups, stats=stats, **kw)
        return out, stats.get("pruned", True), stats.get("work", 0)
    with _MEMO_LOCK:
        hit = _MEMO.get(key)
        if hit is not None:
            _MEMO.move_to_end(key)
    if hit is not None:
        return _copy(hit[0]), hit[1], 0
    stats = {}
    out = _solve(events, n_chains, groups, stats=stats, **kw)
    pruned = stats.get("pruned", False)
    with _MEMO_LOCK:
        _MEMO[key] = (_copy(out), pruned)
        while len(_MEMO) > _MEMO_N:
            _MEMO.popitem(last=False)
    return out, pruned, stats.get("work", 0)


def _solve(events, n_chains, groups, L_nom=None, il=20.0, short_cost=None, beam=96, per_key=3,
           n_alt=3, chain_staff=None, anchored=None, max_len=None, time_budget=6.0, beat=None,
           work_budget=WORK_BUDGET, short_kind="short", force=None, weights=None, stats=None):
    """events: [SEvent] (any order); groups: {gid: [GroupOpt]}; L_nom: bar
    length in ticks or None (unknown). anchored[c]: chain c starts on the
    downbeat (else it may enter late). short_kind: the charge for a bar
    shorter than L_nom ("short", "short_pickup" or "short_edge"; short_cost
    overrides its weight). force: {event idx: (onset or None, sounding
    ticks or None, 0 = dropped)}: only readings that agree. weights: the
    costs' weights (default: costs.weights()). stats: a dict, given
    "pruned": True if the beam (or the work budget) cut a state within
    reach of the best, "work" the work done. Returns [Solution] best first (empty if there are
    no events, or nothing satisfies force)."""
    if not events:
        return []
    w = weights or _costs.weights()
    W_COL, W_FAR, W_NEAR, W_PUSH = w["column"], w["far_same"], w["near_same"], w["pushed"]
    W_COLE = w.get("column_edge", W_COL)
    W_CTUP = w["column_tuplet"]
    W_GAP, W_LATE = w["gap"], w["late"]
    W_SEQ, W_SORD = w.get("space_equal", 0.0), w.get("space_order", 0.0)
    if short_cost is None:
        short_cost = w[short_kind]
    force = force or {}
    order = sorted(events, key=lambda e: (e.x, e.chain))
    by_chain = {}
    for e in order:
        by_chain.setdefault(e.chain, []).append(e)
    for es in by_chain.values():
        for a, b in zip(es, es[1:]):
            a.next_x = b.x
    tight, loose = 0.55 * il, 2.2 * il
    core = COLUMN_CORE * il
    Lmax = L_nom if L_nom else (max_len or 16 * TPQ)
    chain_ids = sorted(by_chain)
    cpos = {c: i for i, c in enumerate(chain_ids)}
    nC = len(chain_ids)
    if anchored is None:
        x_first = order[0].x
        anchored = {c: min(by_chain[c][0].x, by_chain[c][0].x_alt if by_chain[c][0].x_alt is not None else 1e18)
                    <= x_first + tight for c in chain_ids}
    group_last = {}
    for k, e in enumerate(order):
        if e.group is not None:
            group_last[e.group] = k
    grid = _grid(order)
    heur = _Lookahead(order, by_chain, chain_ids, groups, Lmax)
    F_GAP, F_LATE, F_PUSH = (("gap", 1),), (("late", 1),), (("pushed", 1),)

    # state: (cost, cur tuple, lastx tuple, lastt tuple, ratios frozenset-ish tuple, back)
    # back: (parent_back, event idx, onset, dur, cand idx, group option idx or None, charge str,
    #        features charged at this step (cand features apart))
    states = [(0.0, (None,) * nC, (None,) * nC, (None,) * nC, (), None)]
    t_start = time.perf_counter()
    work = 0
    for k, e in enumerate(order):
        ci = cpos[e.chain]
        new = {}
        hcache = {}
        fz = force.get(e.idx)
        ft, fd = fz if fz is not None else (None, None)
        cands_k = list(enumerate(e.cands))
        if e.drop_cost is not None:
            cands_k.append((-1, (0, e.drop_cost)))
        if fd is not None:
            cands_k = [(qi, wc) for qi, wc in cands_k if (qi < 0) == (fd == 0)]
        xs = [(e.x, 0.0)] if e.x_alt is None else [(e.x, 0.0), (e.x_alt, W_PUSH)]
        for st, (ex, xcost) in ((st, xx) for st in states for xx in xs):
            cost0, cur, lastx, lastt, rat, back = st
            # ---- onset options: (onset, cost, why, features)
            opts = []
            partner = None
            for j in range(nC):
                if j == ci or lastx[j] is None:
                    continue
                if abs(ex - lastx[j]) <= tight:
                    if partner is None or lastt[j] > partner:
                        partner = lastt[j]
            if cur[ci] is not None:
                opts.append((cur[ci], 0.0, "", ()))
                if partner is not None and partner > cur[ci]:
                    opts.append((partner, W_GAP, "gap", F_GAP))
                elif partner is None and any(
                        j != ci and lastx[j] is not None and lastt[j] == cur[ci] and ex - lastx[j] > loose
                        for j in range(nC)):
                    # where the chain's time has got to, another voice sits far
                    # left: the voice paused (an unprinted rest); its time from x
                    for t_, c_, _, f_ in _late_options(e, ci, cur, lastx, lastt, by_chain, cpos, grid, Lmax, beat,
                                                       x=ex, tight=tight, w=w):
                        if t_ > cur[ci]:
                            opts.append((t_, c_ - W_LATE + W_GAP, "gap", F_GAP + f_[1:]))
                if L_nom and e.group is None and by_chain[e.chain][-1] is e and partner is None:
                    # the voice's last note ending on the barline after an
                    # unprinted rest (rather than the voice ending early)
                    seen_t = {o[0] for o in opts}
                    for w_, _cc in e.cands:
                        t_ = L_nom - w_
                        if w_ > 0 and t_ > cur[ci] and t_ not in seen_t and t_ % grid == 0:
                            seen_t.add(t_)
                            opts.append((t_, W_GAP, "gap", F_GAP))
            elif anchored.get(e.chain, True):
                opts.append((0, 0.0, "", ()))
                if partner is not None and partner > 0:
                    opts.append((partner, W_LATE, "late", F_LATE))
            else:
                if partner is not None:
                    opts.append((partner, W_LATE, "late", F_LATE) if partner > 0 else (partner, 0.0, "", ()))
                else:
                    opts.extend(_late_options(e, ci, cur, lastx, lastt, by_chain, cpos, grid, Lmax, beat,
                                              x=ex, tight=tight, w=w))
            for t, oc, why, ofeat in opts:
                if ft is not None and t != ft:
                    continue
                # ---- consistency with the last event of every other chain
                pc = 0.0
                n_col = n_cole = n_near = n_far = n_ctup = 0
                ok = True
                for j in range(nC):
                    if j == ci or lastx[j] is None:
                        continue
                    dx = ex - lastx[j]
                    tf = lastt[j]
                    if abs(dx) <= tight:
                        if (t != tf and (t % _ODD or tf % _ODD) and abs(t - tf) <= TPQ // 4
                                and (t - tf) * dx > 0 and abs(dx) >= 0.2 * il):
                            # a tuplet against plain values: onsets a fraction
                            # of a beat apart, in order and visibly apart (not
                            # stacked in one column), sit nearly in one
                            # column (a triplet 8th a 12th of a beat after a
                            # 16th, a head's width to its right)
                            pc += W_CTUP
                            n_ctup += 1
                        elif t != tf and abs(dx) <= core:
                            pc += W_COL
                            n_col += 1
                        elif t != tf:
                            pc += W_COLE
                            n_cole += 1
                    elif dx < 0:
                        # (a pushed head read in its partner's column, left of
                        # an event already placed) the event to the right is later
                        if t > tf or (t == tf and dx < -loose):
                            ok = False
                            break
                        if t == tf:
                            pc += W_NEAR
                            n_near += 1
                    elif dx <= loose:
                        if t < tf:
                            ok = False
                            break
                        if t == tf:
                            pc += W_NEAR
                            n_near += 1
                    else:
                        if t < tf:
                            ok = False
                            break
                        if t == tf:
                            pc += W_FAR
                            n_far += 1
                    # a chain whose next event lies right of e must not reach it before t
                if not ok:
                    continue
                fstep = ofeat
                if n_col:
                    fstep = fstep + (("column", n_col),)
                if n_cole:
                    fstep = fstep + (("column_edge", n_cole),)
                if n_ctup:
                    fstep = fstep + (("column_tuplet", n_ctup),)
                if n_near:
                    fstep = fstep + (("near_same", n_near),)
                if n_far:
                    fstep = fstep + (("far_same", n_far),)
                if xcost:
                    fstep = fstep + F_PUSH
                # ---- tuplet group ratio
                g = e.group
                gopts = [(None, None, 0.0, rat)]
                if g is not None:
                    have = None
                    for gg, oo in rat:
                        if gg == g:
                            have = oo
                            break
                    if have is None:
                        gopts = [(gi, go, go.cost, tuple(sorted(rat + ((g, gi),), key=lambda t: repr(t[0]))))
                                 for gi, go in enumerate(groups[g])]
                    else:
                        gopts = [(have, groups[g][have], 0.0, rat)]
                # ---- spacing against the voice's previous event: (its
                # sounding ticks, log2 of the room after e over the room after it)
                sp_prev = None
                if cur[ci] is not None and lastx[ci] is not None and t == cur[ci] and e.next_x is not None:
                    room_p, room_e = ex - lastx[ci], e.next_x - ex
                    if room_p > 0 and room_e > 0 and cur[ci] > lastt[ci]:
                        sp_prev = (cur[ci] - lastt[ci], math.log2(room_e / room_p))
                for gi, go, gcost, rat2 in gopts:
                    # drop closed groups from the key
                    rkey = tuple((gg, oo) for gg, oo in rat2 if group_last.get(gg, -1) > k)
                    f2 = fstep + go.feat if gcost and go is not None else fstep
                    for qi, (wt, cc) in cands_k:
                        if qi >= 0 and go is not None:
                            d = wt * go.num
                            if d % go.den:
                                continue
                            d //= go.den
                        else:
                            d = wt
                        if fd is not None and qi >= 0 and d != fd:
                            continue
                        end = t + d
                        if end > Lmax:
                            continue
                        c = cost0 + oc + pc + gcost + cc + xcost
                        f3 = f2
                        if sp_prev is not None and qi >= 0 and d > 0:
                            # tuplets are spaced by their written values (an
                            # 8th and three triplet 16ths often all a space
                            # apart): a tuplet reading is charged as the plain
                            # one it is written as, neither more nor less
                            rd = math.log2(_written(d, wt) / _written(sp_prev[0]))
                            rs = sp_prev[1]
                            if rd and abs(rs) < SPACE_EQUAL:
                                c += W_SEQ * abs(rd)
                                f3 = f2 + (("space_equal", abs(rd)),)
                            elif (rs > SPACE_ORDER and rd < 0) or (rs < -SPACE_ORDER and rd > 0):
                                c += W_SORD * abs(rd)
                                f3 = f2 + (("space_order", abs(rd)),)
                        if qi < 0:   # dropped (a false detection): the chain does not advance
                            if xcost:
                                continue
                            cur2, lx2, lt2 = cur, lastx, lastt
                        else:
                            cur2 = cur[:ci] + (end,) + cur[ci + 1:]
                            lx2 = lastx[:ci] + (ex,) + lastx[ci + 1:]
                            lt2 = lastt[:ci] + (t,) + lastt[ci + 1:]
                        key = (cur2, lx2, lt2, rkey)
                        b2 = (back, e.idx, t, d if qi >= 0 else 0, qi, (g, gi) if g is not None else None,
                              why, f3)
                        lst = new.get(key)
                        hv = hcache.get(key)
                        if hv is None:
                            hv = hcache[key] = heur.h(k, cur2, rkey)
                            work += 4
                        item = (c, cur2, lx2, lt2, rat2, b2, c + hv)
                        work += 1
                        if lst is None:
                            new[key] = [item]
                        else:
                            lst.append(item)
                            if len(lst) > per_key:
                                lst.sort(key=lambda s: s[0])
                                del lst[per_key:]
        allst = [s for lst in new.values() for s in lst]
        if stats is not None:
            stats["work"] = work
        if not allst:
            return []
        allst.sort(key=lambda s: s[6])          # cost + lookahead
        best = allst[0][6]
        if stats is not None and len(allst) > beam and allst[beam][6] <= best + 25.0:
            stats["pruned"] = True
        states = [s[:6] for s in allst[:beam] if s[6] <= best + 25.0]
        # a very large bar: narrow the beam once its work passes the budget
        # (counted, not timed: the reading must not depend on the machine's
        # load); the clock only guards against a pathological case
        if (work > work_budget or time.perf_counter() - t_start > time_budget) and len(states) > 8:
            states = states[:8]
            if stats is not None:
                stats["pruned"] = True
    # ---- final: bar length and completeness
    finals = []
    W_EARLY, W_INCOMPLETE = w["early_end"], w["staff_incomplete"]
    for cost0, cur, lastx, lastt, rat, back in states:
        ends = [c for c in cur if c is not None]
        L = max(ends) if ends else 0
        c = cost0
        det = []
        fin = []
        if L_nom:
            if L < L_nom:
                c += short_cost
                det.append("short bar")
                fin.append((short_kind, 1))
            Lb = L
        else:
            Lb = L
        for ci, cend in enumerate(cur):
            if cend is not None and cend < Lb:
                c += W_EARLY
                det.append("voice ends early")
                fin.append(("early_end", 1))
        if chain_staff:
            staves = {}
            for ci, cend in enumerate(cur):
                s = chain_staff.get(chain_ids[ci])
                if s is None or cend is None:
                    continue
                # (a voice crossing the staves runs on each of them)
                for s1 in (s if isinstance(s, frozenset) else (s,)):
                    staves[s1] = staves.get(s1, False) or cend == Lb
            for s, okk in staves.items():
                if not okk:
                    c += W_INCOMPLETE
                    det.append(f"staff {s} incomplete")
                    fin.append(("staff_incomplete", 1))
        finals.append((c, Lb, back, rat, det, fin))
    finals.sort(key=lambda f: f[0])
    out, seen = [], set()
    ev_of = {e.idx: e for e in events}
    for c, Lb, back, rat, det, fin in finals:
        onsets, durs, choice = {}, {}, {}
        feats = {}
        for k_, v_ in fin:
            feats[k_] = feats.get(k_, 0) + v_
        b = back
        whys = []
        while b is not None:
            parent, idx, t, d, qi, gsel, why, fst = b
            onsets[idx], durs[idx], choice[idx] = t, d, qi
            if why:
                whys.append(why)
            for k_, v_ in fst:
                feats[k_] = feats.get(k_, 0) + v_
            se = ev_of[idx]
            cf = (se.drop_feat if qi < 0 else (se.cfeat[qi] if se.cfeat else None)) or ()
            for k_, v_ in cf:
                feats[k_] = feats.get(k_, 0) + v_
            b = parent
        sol = Solution(c, onsets, durs, choice, dict(rat), Lb, det + whys, feats)
        sig = sol.signature()
        if sig in seen:
            continue
        seen.add(sig)
        out.append(sol)
        if len(out) > n_alt:
            break
    return out


class _Lookahead:
    """A lower-bound-style estimate of the cost still to pay: a chain whose
    remaining events, read as detected, overrun the bar must be shortened,
    and the cheapest shortening left gains at most `rate` ticks per cost
    unit (a fractional-knapsack relaxation). Keeps the beam from discarding
    a reading that pays early (a tuplet, a dot) for one that pays later."""

    def __init__(self, order, by_chain, chain_ids, groups, Lmax):
        self.Lmax = Lmax
        self.groups = groups
        pos = {id(e): k for k, e in enumerate(order)}
        gtot = {}
        for e in order:
            if e.group is not None:
                gtot[e.group] = gtot.get(e.group, 0) + e.cands[0][0]

        def r0(g):
            return groups[g][0].ratio if g is not None else 1

        self.chains = []
        for c in chain_ids:
            es = by_chain[c]
            ks = [pos[id(e)] for e in es]
            dur, rate = [], []
            for e in es:
                rr = float(r0(e.group))
                w0 = e.cands[0][0] * rr
                best = 0.0
                for w, cc in e.cands[1:]:
                    if cc > 0 and w * rr < w0:
                        best = max(best, (w0 - w * rr) / cc)
                if e.drop_cost:
                    best = max(best, w0 / e.drop_cost)
                if e.group is not None:
                    o0 = groups[e.group][0]
                    for o in groups[e.group][1:]:
                        dc = o.cost - o0.cost
                        if o.ratio < o0.ratio and dc > 0:
                            best = max(best, gtot[e.group] * float(o0.ratio - o.ratio) / dc)
                dur.append(w0)
                rate.append(best)
            n = len(es)
            rem = [0.0] * (n + 1)
            rmax = [0.0] * (n + 1)
            for i in range(n - 1, -1, -1):
                rem[i] = rem[i + 1] + dur[i]
                rmax[i] = max(rmax[i + 1], rate[i])
            self.chains.append((ks, rem, rmax))
        # per group: global indices and suffix sums of written ticks, the
        # ratio change of each option (floats), for open-group corrections
        self.cpos = {c: i for i, c in enumerate(chain_ids)}
        gev = {}
        for k, e in enumerate(order):
            if e.group is not None:
                gev.setdefault(e.group, []).append((k, e.cands[0][0], e.chain))
        self.gks, self.gsuf, self.gci, self.gdr = {}, {}, {}, {}
        for g, evs in gev.items():
            ks = [kk for kk, _, _ in evs]
            suf = [0.0] * (len(evs) + 1)
            for i in range(len(evs) - 1, -1, -1):
                suf[i] = suf[i + 1] + evs[i][1]
            self.gks[g], self.gsuf[g], self.gci[g] = ks, suf, self.cpos[evs[0][2]]
            o0 = float(groups[g][0].ratio)
            self.gdr[g] = [float(o.ratio) - o0 for o in groups[g]]

    def h(self, k, cur, rat):
        if not self.Lmax:
            return 0.0
        extra = {}
        for g, gi in rat:
            ks = self.gks.get(g)
            if not ks or ks[-1] <= k:
                continue
            dr = self.gdr[g][gi]
            if dr:
                w = self.gsuf[g][bisect.bisect_right(ks, k)]
                ci = self.gci[g]
                extra[ci] = extra.get(ci, 0.0) + w * dr
        tot = 0.0
        for ci, (ks, rem, rmax) in enumerate(self.chains):
            i = bisect.bisect_right(ks, k)
            if i >= len(ks):
                continue
            start = cur[ci] if cur[ci] is not None else 0
            over = start + rem[i] + extra.get(ci, 0.0) - self.Lmax
            if over > 0:
                tot += over / rmax[i] if rmax[i] > 0 else 30.0
        return tot


def _grid(order):
    """Smallest written unit in the bar (ticks), for late-entry onsets."""
    u = TPQ
    for e in order:
        for w, c in e.cands:
            if w > 0:
                u = math.gcd(u, w)
    return max(u, TPQ // 32)


def _late_options(e, ci, cur, lastx, lastt, by_chain, cpos, grid, Lmax, beat=None, x=None, tight=None, w=None):
    """Onsets for the first event of a chain that enters late, with no event
    of another chain in its column: every metrical position between the
    times of the neighbouring columns (left, right), costed by its distance
    to the time interpolated from x and by its metrical level (a beat is
    likelier than an off-beat sixteenth). x: where the event is read (its
    own x, or the column of the head that pushed it aside); the next event
    of another chain in that column (not placed yet) gives its time.
    Returns [(onset, cost, why, features)]."""
    w = w or _costs.weights()
    W_LATE, W_NEAR, W_DIST, W_LVL = w["late"], w["near_same"], w["late_dist"], w["late_level"]
    ex = e.x if x is None else x
    pts = []
    same = []
    for c, es in by_chain.items():
        j = cpos[c]
        if j == ci or lastx[j] is None:
            continue
        pts.append((lastx[j], lastt[j]))
        # the next event of chain c starts at cur[j], at its known x
        nxt = None
        for f in es:
            if f.x > lastx[j] + 1e-6:
                nxt = f
                break
        if nxt is not None and cur[j] is not None:
            pts.append((nxt.x, cur[j]))
            if tight is not None and abs(nxt.x - ex) <= tight and cur[j] > 0:
                same.append(cur[j])
    left = [p for p in pts if p[0] < ex]
    right = [p for p in pts if p[0] > ex]
    tl = max((t for x_, t in left), default=0)
    xl = max((x_ for x_, t in left if t == tl), default=ex)
    if right:
        tr, xr = min(((t, x_) for x_, t in right if t > tl), default=(Lmax, ex + 1))
    else:
        tr, xr = Lmax, None
    if xr is not None and xr > xl:
        est = tl + (tr - tl) * (ex - xl) / (xr - xl)
    else:
        est = tl + grid
    step = grid
    while (tr - tl) // step > 24:
        step *= 2
    cands = []
    v = (tl // step + 1) * step
    while v < tr:
        cands.append(v)
        v += step
    head = [(t, W_LATE, "late", (("late", 1),)) for t in sorted(set(same))]
    if tight is not None and xr is not None and 0 < xr - ex <= 2 * tight and tr < Lmax and tr not in same:
        # set up to a head width left of the next column (beside a chord's
        # accidental or its second): it may sound with that column.
        # Regression: OLiMPiC dev, a half note of a second voice 1 space
        # left of the chord it sounds with, only offered the beat before
        head.append((tr, W_LATE + W_NEAR, "late", (("late", 1), ("near_same", 1))))
    if tight is not None and 0 < ex - xl <= 2 * tight and tl not in same and tl not in [h[0] for h in head]:
        # set up to a head width right of the column before it (a rest of
        # another staff in that column sits a little left of the heads): it
        # may sound with that column. Regression: OLiMPiC dev, a bass half
        # note starting the bar a space right of the treble's eighth rest,
        # read a sixteenth late
        head.append((tl, W_LATE + W_NEAR, "late", (("late", 1), ("near_same", 1))))
    if not cands:
        return head + ([] if tl in [h[0] for h in head] else
                       [(tl, W_LATE + W_NEAR, "late", (("late", 1), ("near_same", 1)))])
    span = max(1, tr - tl)
    b = beat or TPQ
    out = []
    for v in cands:
        if v % b == 0:
            lvl = 0.0
        elif v % (b // 2 if b % 2 == 0 else b) == 0:
            lvl = 0.3
        elif v % max(1, b // 4) == 0:
            lvl = 0.6
        else:
            lvl = 0.9
        dist = abs(v - est) / span
        out.append((v, W_LATE + W_DIST * dist + W_LVL * lvl, "late", (("late", 1), ("late_dist", dist),
                                                                         ("late_level", lvl))))
    out.sort(key=lambda t: t[1])
    return head + [o for o in out if o[0] not in same and o[0] != tr][:8]
