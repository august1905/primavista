"""Ties broken the same way every run.

A tie broken by the order of a set of strings changes from run to run
(Python seeds string hashing per process): the same image read two ways.
Regression: OLiMPiC dev, a system whose first bar read two ways by run."""
import types
from fractions import Fraction as F

from primavista import assemble, toy
from primavista.model import Cand, Event, Note

G, Fc = ("G", 2, 0), ("F", 4, 0)


def _two_staff(measures, time=(3, 4), print_time=False):
    return {"staves": 2, "clefs": [G, Fc], "fifths": 0, "time": time, "print_time": print_time,
            "measures": measures}


def _chord_relabelled(bar, relabel, score_new, score_other):
    """The first chord of `bar` (two heads) with its lower head read as
    `relabel` at score_new, the other at score_other: its first candidate."""
    spec = _two_staff([{"voices": [(1, bar), (2, "C3/1")]}], time=(4, 4), print_time=True)
    d = toy.engrave(spec)
    first = sorted((g for g in d.glyphs if g.cls.startswith("notehead") and g.cy < 230), key=lambda g: g.cx)[:2]
    lo, hi = sorted(first, key=lambda g: -g.cy)
    lo.cls, lo.score, hi.score = relabel, score_new, score_other
    res, _, _ = assemble.assemble(d, state={})
    ev = sorted((e for e in res.measures[0].events if e.kind == "chord"), key=lambda e: e.x)
    return ev[0].cands[0].written


def test_a_chord_of_two_head_kinds_takes_the_surer_one():
    assert _chord_relabelled("[C5,E5]/4 D5/4 E5/4 F5/4", "notehead_half", 0.6, 0.95) == F(1)
    assert _chord_relabelled("[C5,E5]/2 D5/4 E5/4", "notehead_black", 0.6, 0.95) == F(2)


def test_a_beam_across_the_staves_takes_the_voice_of_its_own_staff_stems():
    # one chord stemmed one way on the group's own staff, one the other way
    # on the other staff: as many stems each way, so the stems on its own
    # staff tell which voice of that staff the group is
    spec = _two_staff([{"voices": [(1, "C5/4 D5/4 E5/4"), (2, "C3/2.")]}])
    _, _, a = assemble.assemble(toy.engrave(spec), state={})
    il = a.il
    for own, voice in (("up", "upper"), ("down", "lower")):
        other = "down" if own == "up" else "up"
        cross = [Event(kind="chord", staff=1, x=10 * il, stem=own, beam_group=7,
                       notes=[Note(staff=1, x=10 * il)], cands=[Cand(F(1, 2))]),
                 Event(kind="chord", staff=2, x=14 * il, stem=other, beam_group=7,
                       notes=[Note(staff=2, x=14 * il)], cands=[Cand(F(1, 2))])]
        a._voice_chains(types.SimpleNamespace(events=cross, nominal=None), force_split=(1,))
        names = {name for name, _, ch in a._chain_meta if any(o is e for o in ch for e in cross)}
        assert names == {voice}
