"""The rhythm solver's named costs (primavista.costs): every reading's cost
is its features times the weights, forced decoding keeps to the forced
timing, learned weights and the bar-confidence model load from JSON."""
import json
from fractions import Fraction as F

import pytest

from primavista import assemble, costs, rhythm, toy

G, Fc = ("G", 2, 0), ("F", 4, 0)
SPEC = {"fifths": 0, "time": (4, 4), "staves": 2, "clefs": [G, Fc], "measures": [
    {"voices": [(1, "C5/8 D5/8 E5/4 3( F5/8 G5/8 A5/8 ) B5/4"), (2, "C3/2 r/4 G2/4")]},
    {"voices": [(1, "E5/4. D5/8 C5/2"), (1, "s/2 G4/4 G4/4"), (2, "C3/1")]}]}


def _assembled():
    d = toy.engrave(SPEC)
    res, _, a = assemble.assemble(d)
    return res, a


def test_cost_is_features_times_weights():
    res, a = _assembled()
    w = costs.weights()
    n = 0
    for m in res.measures:
        ctx = m.solve_ctx
        sols, sev, groups = a.solve_attempt(m, *ctx.get("chosen", ((), frozenset())), n_alt=7)
        for s in sols:
            assert s.cost == pytest.approx(costs.cost(s.features, w), abs=1e-6)
            n += 1
    assert n > 4


def test_forced_decoding_keeps_to_the_forced_timing():
    res, a = _assembled()
    m = res.measures[0]
    sols, sev, groups = a.solve_attempt(m, *m.solve_ctx.get("chosen", ((), frozenset())), n_alt=7)
    alt = sols[-1]                      # force a reading the solver ranks last
    force = {i: (alt.onsets.get(i), alt.durs.get(i)) for i in alt.durs}
    fs, _, _ = a.solve_attempt(m, *m.solve_ctx.get("chosen", ((), frozenset())), force=force, n_alt=0)
    assert fs and fs[0].durs == alt.durs and fs[0].onsets == alt.onsets
    assert fs[0].cost == pytest.approx(alt.cost)


def test_learned_weights_and_confidence_load(tmp_path):
    p = tmp_path / "costs.json"
    spec = {"features": ["cost", "gap"], "mean": [0.0, 0.0], "scale": [1.0, 1.0], "coef": [-1.0, 0.5],
            "intercept": 2.0, "iso_x": [0.0, 0.5, 1.0], "iso_y": [0.1, 0.4, 0.95]}
    p.write_text(json.dumps({"weights": {"column": 7.5, "nonsense": 1.0}, "conf": spec}))
    try:
        w = costs.load(str(p))
        assert w["column"] == 7.5 and w["gap"] == costs.HAND["gap"] and "nonsense" not in w
        f = costs.conf_model()
        lo, hi = f({"cost": 10.0, "gap": 0.0}), f({"cost": 0.0, "gap": 5.0})
        assert 0.1 <= lo < hi <= 0.95
        # the assembler's bar confidence comes from the model
        res, _ = _assembled()
        assert all(0.1 <= m.conf <= 0.95 for m in res.measures)
        assert all(m.heur_conf >= 0 for m in res.measures)
    finally:
        costs.load("hand")
    assert costs.conf_model() is None and costs.weights()["column"] == costs.HAND["column"]
    costs.load()                        # back to the shipped weights (or the env's)


def test_wider_search_never_costs_more():
    """A bar searched again with a wider beam keeps the cheaper readings of
    both searches."""
    res, a = _assembled()
    for m in res.measures:
        _, sev, groups = a.solve_attempt(m, *m.solve_ctx.get("chosen", ((), frozenset())), n_alt=3)
        args = dict(L_nom=rhythm.ticks(m.nominal), il=a.il, beam=2, per_key=1)
        n_ch = len({e.chain for e in sev})
        narrow = rhythm.solve(sev, n_ch, groups, widen_at=None, **args)
        wide = rhythm.solve(sev, n_ch, groups, widen_at=-1.0, **args)
        assert wide
        if narrow:
            assert wide[0].cost <= narrow[0].cost + 1e-9


def test_equal_room_prefers_equal_values():
    """Four notes of one voice, equally spaced, filling a quarter: with the
    spacing weights, four 16ths beat a mix of 8ths and 32nds that costs the
    same otherwise."""
    T = rhythm.TPQ
    cands = [(T // 4, 0.0), (T // 2, 0.0), (T // 8, 0.0)]
    evs = [rhythm.SEvent(i, 0, 100.0 + 30.0 * i, list(cands), None, 0, cfeat=[(), (), ()]) for i in range(4)]
    w = dict(costs.HAND, space_equal=1.0, space_order=1.0)
    sols = rhythm.solve(evs, 1, {}, L_nom=T, il=10.0, n_alt=5, weights=w, widen_at=None)
    assert [sols[0].durs[i] for i in range(4)] == [T // 4] * 4
    assert sols[0].features.get("space_equal", 0) == 0
    # (the last note's room runs to the barline, not known here: only the
    # values of the first three are compared)
    mixed = [s for s in sols if len({s.durs[i] for i in range(3)}) > 1]
    assert mixed and all(s.features.get("space_equal", 0) > 0 for s in mixed)
    assert all(s.cost == pytest.approx(costs.cost(s.features, w)) for s in sols)



def test_late_voice_just_left_of_a_column_sounds_with_it():
    """A second voice entering mid-bar with its head set a space left of the
    column it sounds with (beside the chord's accidental): the solver offers
    that column's onset, not only the beats before it. Regression: OLiMPiC
    dev, a half note of a second voice read a beat early."""
    T = rhythm.TPQ
    evs = [rhythm.SEvent(0, 0, 100.0, [(2 * T, 0.0)], None, 0, cfeat=[()]),
           rhythm.SEvent(1, 1, 290.0, [(2 * T, 0.0)], None, 0, cfeat=[()]),
           rhythm.SEvent(2, 0, 300.0, [(2 * T, 0.0)], None, 0, cfeat=[()])]
    sols = rhythm.solve(evs, 2, {}, L_nom=4 * T, il=10.0, n_alt=3, weights=dict(costs.HAND), widen_at=None)
    assert sols[0].onsets[1] == 2 * T and sols[0].onsets[2] == 2 * T


def test_late_voice_just_right_of_a_column_sounds_with_it():
    """A bass half note starting the bar a little right of the treble's
    eighth rest (a rest sits left of the heads in its column): the solver
    offers the rest's onset, not only the sixteenths after it. Regression:
    OLiMPiC dev, the bass read a sixteenth late and a beat short."""
    T = rhythm.TPQ
    # (each value may also be read twice as short, at a cost: the onsets
    # a late voice may take are then sixteenths)
    ev = lambda i, c, x, d: rhythm.SEvent(i, c, x, [(d, 0.0), (d // 2, 3.0)], None, 0, cfeat=[(), ()])
    evs = [ev(0, 0, 100.0, T // 2), ev(1, 1, 108.0, 2 * T), ev(2, 0, 135.0, T // 2), ev(3, 0, 170.0, T),
           ev(4, 0, 230.0, 2 * T), ev(5, 1, 238.0, 2 * T)]
    sols = rhythm.solve(evs, 2, {}, L_nom=4 * T, il=10.0, n_alt=3, weights=dict(costs.HAND), widen_at=None)
    assert sols[0].onsets[1] == 0 and sols[0].onsets[5] == 2 * T


def test_tightly_spaced_onsets_may_sit_at_a_columns_edge():
    """Tightly spaced music sets a 16th's step against the other staff less
    than half a space apart: a dotted 8th in the treble 0.4 spaces left of a
    bass 8th a 16th later. Only the column's core (0.3 spaces) binds onsets
    with the full charge; at its edge a different onset costs "column_edge".
    Regression: generated pages spaced like real editions (0.38 heads a
    space), whose true readings paid a full column charge."""
    T = rhythm.TPQ
    il = 10.0

    def ev(i, c, x, d):
        return rhythm.SEvent(i, c, x, [(d, 0.0), (d // 2, 3.0), (d * 3 // 2, 3.0)], None, 0, cfeat=[(), (), ()])

    def read(bass_x):
        evs = [ev(0, 0, 100.0, T // 4), ev(1, 0, 110.0, 3 * T // 4), ev(2, 0, 140.0, T),
               ev(3, 1, 100.0, T // 2), ev(4, 1, bass_x, T // 2), ev(5, 1, 140.0, T)]
        return rhythm.solve(evs, 2, {}, L_nom=2 * T, il=il, n_alt=3, weights=dict(costs.HAND), widen_at=None)[0]

    edge = read(110.0 + 0.4 * il)
    assert edge.onsets[4] == T // 2 and edge.onsets[1] == T // 4
    # within the core the pair still sounds together
    core = read(110.0 + 0.2 * il)
    assert core.onsets[4] == core.onsets[1]


def test_tuplets_are_spaced_by_their_written_values():
    """An 8th and three triplet 16ths, all a space apart (as engravers set
    them): the triplet reading is charged for the spacing as the plain 8th
    and 16ths it is written as, not for its shorter sounding values and
    not left free (which made unmarked tuplets win against plain values
    that are charged). Regression: OLiMPiC dev and bench lines."""
    T = rhythm.TPQ
    groups = {0: [rhythm.GroupOpt(1, None, 0.0), rhythm.GroupOpt(F(2, 3), (3, 2), 0.0)]}
    evs = [rhythm.SEvent(0, 0, 100.0, [(T // 2, 0.0)], None, 0, cfeat=[()])]
    evs += [rhythm.SEvent(i, 0, 100.0 + 30.0 * i, [(T // 4, 0.0)], 0, 0, cfeat=[()]) for i in (1, 2, 3)]
    w = dict(costs.HAND, space_equal=1.0, space_order=1.0)
    sols = rhythm.solve(evs, 1, groups, L_nom=T, il=10.0, n_alt=5, weights=w, widen_at=None)
    assert sols[0].ratios.get(0) == 1
    trip = sols[0].features.get("space_equal", 0)
    # the same notes written plain (a bar of a quarter and a 16th): the same charge
    plain = rhythm.solve([rhythm.SEvent(e.idx, 0, e.x, e.cands, None, 0, cfeat=[()]) for e in evs], 1, {},
                         L_nom=T + T // 4, il=10.0, n_alt=5, weights=w, widen_at=None)
    assert trip == pytest.approx(plain[0].features.get("space_equal", 0)) == pytest.approx(1.0)


def test_a_tuplet_may_sit_nearly_in_a_plain_voices_column():
    """A bass triplet of 8ths under a treble 16th-8th-16th: the triplet's
    second and third notes (a 12th of a beat after and before the treble's)
    are set a head's width off the treble's, within one column's reach.
    They are read at their own onsets at a small charge, not forced into
    the treble's (which made both voices triplets, or neither). Regression:
    bench 0211."""
    T = rhythm.TPQ
    groups = {0: [rhythm.GroupOpt(1, None, 0.0), rhythm.GroupOpt(F(2, 3), (3, 2), 0.0)]}
    top = [(0, 100.0, T // 4), (1, 135.0, T // 2), (2, 190.0, T // 4)]
    bass = [(3, 100.0), (4, 144.0), (5, 181.0)]
    evs = [rhythm.SEvent(i, 0, x, [(d, 0.0)], None, 0, cfeat=[()]) for i, x, d in top]
    evs += [rhythm.SEvent(i, 1, x, [(T // 2, 0.0)], 0, 1, cfeat=[()]) for i, x in bass]
    evs.sort(key=lambda e: e.x)
    sols = rhythm.solve(evs, 2, groups, L_nom=T, il=20.0, n_alt=3, weights=dict(costs.HAND), widen_at=None)
    s = sols[0]
    assert s.ratios.get(0) == 1
    assert [s.onsets[i] for i in (0, 1, 2)] == [0, T // 4, 3 * T // 4]
    assert [s.onsets[i] for i in (3, 4, 5)] == [0, T // 3, 2 * T // 3]
    assert s.features.get("column", 0) == 0 and s.features.get("column_tuplet", 0) == 2


def test_a_tuplet_stacked_in_a_plain_voices_column_pays_the_column_charge():
    """Bass 16ths under treble 8ths, the third 16th stacked under the second
    8th: reading the 16ths as a triplet puts two onsets a sixth of a beat
    apart in one column, which pays the full column charge (the cheap
    near-column charge is for notes set visibly apart). Regression: bench
    0076, four 16ths read as a triplet and a dropped note."""
    T = rhythm.TPQ
    groups = {0: [rhythm.GroupOpt(1, None, 0.0), rhythm.GroupOpt(F(2, 3), (3, 2), 0.0)]}
    evs = [rhythm.SEvent(0, 0, 100.0, [(T // 2, 0.0)], None, 0, cfeat=[()]),
           rhythm.SEvent(1, 0, 146.0, [(T // 2, 0.0)], None, 0, cfeat=[()])]
    evs += [rhythm.SEvent(2 + i, 1, x, [(T // 4, 0.0)], 0, 1, cfeat=[()]) for i, x in enumerate((100.0, 123.0, 146.0))]
    evs.sort(key=lambda e: e.x)
    kw = dict(L_nom=None, il=20.0, n_alt=3, weights=dict(costs.HAND), widen_at=None)
    best = rhythm.solve(evs, 2, groups, **kw)[0]
    assert best.ratios.get(0) == 0 and best.onsets[4] == T // 2      # option 0: plain
    trip = rhythm.solve(evs, 2, groups, force={2: (0, T // 6), 3: (T // 6, T // 6), 4: (T // 3, T // 6)}, **kw)
    assert trip and trip[0].features.get("column", 0) >= 1 and not trip[0].features.get("column_tuplet")


def test_a_repeated_search_is_remembered_and_copied():
    """The same bar searched twice (a voice reading tried again, the forced
    and N-best passes) is searched once: the second answer is the same,
    costs no work, and is a copy the caller may change freely."""
    res, a = _assembled()
    m = res.measures[0]
    _, sev, groups = a.solve_attempt(m, *m.solve_ctx.get("chosen", ((), frozenset())), n_alt=3)
    args = dict(L_nom=rhythm.ticks(m.nominal), il=a.il, n_alt=3)
    n_ch = len({e.chain for e in sev})
    rhythm._MEMO.clear()
    sp1 = {}
    s1 = rhythm.solve(sev, n_ch, groups, spent=sp1, **args)
    first = [(s.cost, dict(s.onsets), dict(s.durs)) for s in s1]
    s1[0].onsets.clear()
    s1[0].cost += 100.0
    sp2 = {}
    s2 = rhythm.solve(sev, n_ch, groups, spent=sp2, **args)
    assert [(s.cost, s.onsets, s.durs) for s in s2] == first
    assert sp1["work"] > 0 and sp2["work"] == 0
    # in another meter (or none): searched again
    for L in (rhythm.ticks(m.nominal) * 3 // 4, None):
        sp4 = {}
        rhythm.solve(sev, n_ch, groups, spent=sp4, **dict(args, L_nom=L))
        assert sp4["work"] > 0
    # other weights: searched again
    sp3 = {}
    rhythm.solve(sev, n_ch, groups, spent=sp3, weights=dict(costs.weights(), column=costs.weights()["column"] + 1), **args)
    assert sp3["work"] > 0


def test_a_search_the_beam_never_cut_is_not_widened():
    """A poor reading the beam did not cause (no state within reach of the
    best was cut) is not searched again wider: the answer would be the
    same. One the beam did cut is."""
    T = rhythm.TPQ
    cands = [(T // 4, 0.0), (T // 2, 0.0), (T // 8, 0.0)]
    evs = [rhythm.SEvent(i, 0, 100.0 + 30.0 * i, list(cands), None, 0, cfeat=[(), (), ()]) for i in range(4)]
    for beam, cut in ((96, False), (2, True)):
        spent = {}
        for widen_at in (None, -1.0):
            rhythm._MEMO.clear()
            sp = spent.setdefault(widen_at, {})
            rhythm.solve(evs, 1, {}, L_nom=T, il=10.0, n_alt=3, beam=beam, per_key=1, widen_at=widen_at, spent=sp)
        assert (spent[-1.0]["work"] > spent[None]["work"]) == cut


def test_a_bar_stops_trying_voice_readings_past_its_work_budget(monkeypatch):
    """The voice readings a bar tries (splits, flipped guesses, a wider
    search) share one work budget: past it the bar keeps the best reading
    found so far."""
    spec = {"fifths": 0, "time": (4, 4), "staves": 2, "clefs": [G, Fc], "measures": [
        {"voices": [(1, "E5/1"), (1, "s/2 G4/4 F4/4"), (2, "C3/1")]}]}
    rhythm._MEMO.clear()
    res, _, _ = assemble.assemble(toy.engrave(spec))
    full = res.measures[0].solve_ctx["spent"]["work"]
    monkeypatch.setattr(assemble, "BAR_WORK", 0)
    rhythm._MEMO.clear()
    res2, _, _ = assemble.assemble(toy.engrave(spec))
    m = res2.measures[0]
    assert 0 < m.solve_ctx["spent"]["work"] < full
    assert m.events and m.length == F(4)


def test_readings_a_meter_is_chosen_by_get_the_full_search(monkeypatch):
    """A bar read while the page's meter is being chosen (freely and in each
    candidate meter) is not cut by the bar's work budget, and is searched
    again wider above WIDEN_AT_METER: its length and cost decide the meter of
    every bar. Once the meter is known, the budget holds."""
    spec = {"fifths": 0, "time": (4, 4), "print_time": False, "staves": 2, "clefs": [G, Fc], "measures": [
        {"voices": [(1, "E5/1"), (1, "s/2 G4/4 F4/4"), (2, "C3/1")]}]}
    monkeypatch.setattr(assemble, "BAR_WORK", 0)
    for state, cut in (({}, False), ({"time": (4, 4)}, True)):
        rhythm._MEMO.clear()
        res, _, a = assemble.assemble(toy.engrave(spec), state=dict(state))
        m = res.measures[0]
        assert m.solve_ctx["widen_at"] == (rhythm.WIDEN_AT if cut else rhythm.WIDEN_AT_METER)
        assert not a._meter_search
