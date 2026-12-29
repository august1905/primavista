"""Soft constraints for the sequence reader's beam search.

bar_closing_bias: closing a bar (`measure` or the end of the system) costs
`penalty` nats while the bar is shorter than it should be: the meter's
length when a time signature is in force, else the length of the bar before
(from the third bar on; the first bar may be a pickup). It is soft because
real scores break the rule (1.4 % of OLiMPiC dev truth bars), and only pushes
against short bars: a bar that is too long cannot be repaired by writing on.
"""
from __future__ import annotations

from functools import lru_cache

import torch

from . import tokens as T

MEASURE_ID = T.TOK2ID["measure"]


@lru_cache(maxsize=20000)
def _bar_info(bar, meter):
    tm = T.measure_timing(list(bar), meter)
    return tm["end"], tm["meter"] or meter, tm["full"]


def bar_closing_bias(penalty=3.0):
    vec = torch.zeros(len(T.VOCAB))
    vec[MEASURE_ID] = -penalty
    vec[T.EOS] = -penalty

    def bias(prefix_ids):
        toks = T.decode(list(prefix_ids) + [T.EOS])
        bars = T.split_measures(toks)
        if len(bars) < 2:                  # nothing written yet, or the first bar (a pickup?)
            return None
        meter, lens = None, []
        for b in bars[:-1]:
            end, meter, _ = _bar_info(tuple(b), meter)
            lens.append(end)
        end, _, full = _bar_info(tuple(bars[-1]), meter)
        ref = full if full else (lens[-1] if len(lens) >= 2 else None)
        if ref is None or end >= ref:
            return None
        return vec
    return bias
