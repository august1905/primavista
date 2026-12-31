"""The sequence reader's tokens (primavista/seq/tokens.py, LMX): MusicXML
round trips, bar arithmetic, system splitting, and the model's decoding paths.
Made-up music only; no data files needed."""
import os
import sys
import xml.etree.ElementTree as ET
from fractions import Fraction as F

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from primavista.seq import tokens as T  # noqa: E402

# two bars of piano: triplet with a beam, tied chord, slashed grace note,
# accidental, two staves, a second voice that starts with a forward, a
# whole-bar rest, backups of a dotted length (written as two backups)
TWO_BARS = """measure key:fifths:1 time beats:3 beat-type:4 clef:G2 staff:1 clef:F4 staff:2
C5 voice:1 eighth 3in2 stem:up staff:1 beam:begin tuplet:start D5 eighth 3in2 E5 eighth 3in2 beam:end tuplet:stop
E4 quarter tied:start chord G4 quarter tied:start grace grace:slash A5 eighth G5 quarter sharp
backup half backup quarter G2 voice:5 half dot stem:up staff:2 chord D3 half dot
measure E4 voice:1 quarter stem:up staff:1 tied:stop chord G4 quarter tied:stop C5 half
backup half backup quarter forward quarter B3 voice:2 quarter stem:down staff:1 rest quarter
backup half backup quarter rest voice:5 rest:measure staff:2""".split()


def test_round_trip_identity():
    errs = []
    xml = T.tokens_to_musicxml(TWO_BARS, errs)
    assert errs == []
    assert T.musicxml_to_tokens(xml, errs) == TWO_BARS
    assert errs == []


def test_musicxml_keeps_the_music():
    root = ET.fromstring(T.tokens_to_musicxml(TWO_BARS))
    notes = root.findall(".//note")
    assert sum(n.find("grace") is not None for n in notes) == 1
    assert sum(n.find("chord") is not None for n in notes) == 3
    assert sum(n.find("time-modification") is not None for n in notes) == 3
    assert {n.findtext("staff") for n in notes} == {"1", "2"}
    g5 = [n for n in notes if n.findtext("pitch/step") == "G" and n.findtext("pitch/octave") == "5"]
    assert g5 and g5[0].findtext("pitch/alter") == "1"          # written sharp
    f = [n for n in notes if n.findtext("pitch/step") == "F"]
    assert not f                                                 # key of G: no F in this music


def test_encode_decode():
    ids = T.encode(TWO_BARS)
    assert ids[0] == T.BOS and ids[-1] == T.EOS
    assert T.decode(ids) == TWO_BARS
    assert T.decode(ids + [T.TOK2ID["C4"]]) == TWO_BARS         # stops at EOS
    assert len(T.VOCAB) == len(set(T.VOCAB))


def test_bar_arithmetic():
    bars = T.split_measures(TWO_BARS)
    assert len(bars) == 2 and T.join_measures(bars) == TWO_BARS
    tm = T.measure_timing(bars[0])
    assert tm["meter"] == (3, 4) and tm["full"] == 3 and tm["adds_up"]
    assert tm["voice_ends"] == {"voice:1": 3, "voice:5": 3}
    tm2 = T.measure_timing(bars[1], tm["meter"])
    assert tm2["adds_up"], tm2["voice_ends"]
    # a missing beat is caught
    short = [t for t in bars[1]]
    i = short.index("C5")
    short[i + 1] = "quarter"
    assert not T.measure_timing(short, (3, 4))["adds_up"]
    notes = T.notes_of(bars[0], (3, 4))
    assert notes[0] == (F(0), "C5", "", F(1, 3))
    assert (F(2), "G5", "sharp", F(1)) in notes
    assert (F(2), "A5", "", F(0)) in notes                       # grace: no duration


def test_system_split_restates_clefs_and_key():
    part = T.tokens_to_part(TWO_BARS)
    systems = T.part_to_system_tokens(part, [0, 1])
    assert len(systems) == 2
    assert systems[0] == T.split_measures(TWO_BARS)[0]
    second = systems[1]
    assert second[:6] == ["measure", "key:fifths:1", "clef:G2", "staff:1", "clef:F4", "staff:2"]
    assert "time" not in second


def test_ser():
    assert T.edit_distance([], []) == 0
    assert T.edit_distance("a b c".split(), "a c".split()) == 1
    assert T.edit_distance("a b c".split(), "x b c y".split()) == 2
    assert T.ser("a b".split(), "a b c d".split()) == 50.0
    assert T.is_valid(TWO_BARS) and not T.is_valid(["C4"])


def test_model_paths():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from primavista.seq.model import CONFIGS, SeqReader, load, save
    torch.manual_seed(0)
    m = SeqReader(CONFIGS["tiny"]).eval()
    x = torch.rand(2, 1, 64, 160)
    mask = torch.zeros(2, 4, 10, dtype=torch.bool)
    mask[1, :, 6:] = True
    ids = torch.tensor([T.encode(TWO_BARS[:10]), T.encode(TWO_BARS[:10])])
    assert m(x, ids[:, :-1], mask).shape == (2, 11, len(T.VOCAB))
    g = m.greedy(x, mask, max_len=6)
    b = m.generate(x, mask, beam=1, max_len=6)
    assert [s for s, _ in g] == [o[0][0] for o in b]
    beams = m.generate(x[:1], mask[:1], beam=3, max_len=6)[0]
    assert 1 <= len(beams) <= 3
    # rescoring a given sequence gives one log-prob per token (+ EOS)
    lp, per = m.score(x[:1], [T.encode(TWO_BARS[:5], bos=False, eos=False)], mask[:1])[0]
    assert len(per) == 6 and abs(lp - sum(per)) < 1e-3
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.safetensors")
        save(m, p)
        m2 = load(p)
        assert torch.allclose(m2(x, ids[:, :-1], mask), m(x, ids[:, :-1], mask), atol=1e-5)


def test_broken_model_output_still_gives_musicxml():
    import random
    rng = random.Random(1)
    for k in range(150):
        s = ([] if k % 3 else ["measure"]) + [rng.choice(T.VOCAB) for _ in range(rng.randint(0, 80))]
        ET.fromstring(T.tokens_to_musicxml(s, []))
    # a good bar survives next to a broken one
    bad = ["measure", "chord", "backup", "rest:measure", "tied:stop"]
    root = ET.fromstring(T.tokens_to_musicxml(TWO_BARS + bad, []))
    assert len(root.findall(".//measure")) >= 2


def test_fusion_swaps_the_better_bar():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
    import seq_fuse as fuse
    G = T.split_measures(TWO_BARS)
    seq_bar1 = [("D5" if t == "C5" else t) for t in G[0]]          # wrong pitch in bar 1
    det_bar2 = [("quarter" if t == "half" else t) for t in G[1]]    # wrong rhythm in bar 2
    seq, det = T.join_measures([seq_bar1, G[1]]), T.join_measures([G[0], det_bar2])
    c = fuse.item_candidates(TWO_BARS, det, seq)
    rows = {r["i"]: r for r in c["rows"]}
    assert rows[1]["f"]["seq_adds"] == 1.0 and rows[1]["f"]["det_adds"] == 0.0
    assert fuse.fuse(c, lambda r: r["label"]["eD"] < r["label"]["eS"]) == TWO_BARS     # the oracle
    assert fuse.fuse(c, lambda r: False) == seq
    # the same choice made from the detector's reading
    assert fuse.fuse(c, lambda r: r["label"]["eD"] < r["label"]["eS"], base="det") == TWO_BARS
    assert fuse.fuse(c, lambda r: True, base="det") == det
    # bars are aligned even when one reading has an extra bar
    c2 = fuse.item_candidates(TWO_BARS, det, T.join_measures([seq_bar1, G[1], G[1]]))
    assert [(r["i"], r["j"]) for r in c2["rows"]][0] == (0, 0)


def test_bar_closing_bias():
    """Closing a bar costs nats only while it is shorter than the meter (or
    than the bar before, when no meter is written)."""
    from primavista.seq.constrain import bar_closing_bias
    bias = bar_closing_bias(3.0)
    head = "measure time beats:2 beat-type:4 clef:G2 C4 voice:1 quarter D4 quarter".split()
    ids = lambda toks: T.encode(toks, bos=False, eos=False)  # noqa: E731
    assert bias(ids(head)) is None                                   # first bar: may be a pickup
    short = head + "measure E4 quarter".split()
    b = bias(ids(short))
    assert b is not None and b[T.TOK2ID["measure"]] == -3.0 and b[T.EOS] == -3.0
    assert float(b.abs().sum()) == 6.0                               # nothing else touched
    assert bias(ids(short + ["F4", "quarter"])) is None             # 2/4 reached
    # no time signature: the bar before sets the length (from the third bar on)
    free = "measure clef:G2 C4 voice:1 half measure D4 half measure E4 quarter".split()
    assert bias(ids(free)) is not None
    assert bias(ids(free + ["F4", "quarter"])) is None


def test_fusion_oracle_never_worse_than_its_base():
    """A runaway sequence reading (the decoder repeating `measure` up to its
    length limit) gets the detector's bars aligned to arbitrary empty bars:
    swapping them in by per-bar labels makes the system worse. The oracle keeps
    a swap only if the system improves, "never swap" reproduces the base
    exactly, and the reading counts as failed."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
    import seq_fuse as F
    gold = "measure clef:G2 C4 voice:1 half D4 half measure E4 voice:1 whole".split()
    det = "measure clef:G2 C4 voice:1 half D4 quarter measure E4 voice:1 whole".split()
    seq = ["measure"] * 60
    c = F.item_candidates(gold, det, seq)
    assert F.fuse(c, lambda r: False) == seq
    assert F.fuse(c, lambda r: True, base="det") == det
    base = T.edit_distance(seq, gold)
    assert F.greedy_oracle(c, gold) <= base
    assert F.greedy_oracle(c, gold, "det") <= T.edit_distance(det, gold)
    assert F.runaway(["measure"] * 1022, 1024) and not F.runaway(gold, 1024)
    # tokens before the first bar survive a fusion
    c2 = F.item_candidates(gold, det, ["clef:G2"] + det)
    assert F.fuse(c2, lambda r: False)[:1] == ["clef:G2"]


def test_edit_distance_bit_parallel_equals_the_dynamic_programme():
    import random
    rng = random.Random(0)
    for _ in range(500):
        a = [rng.choice("abcde") for _ in range(rng.randint(0, 70))]
        b = [rng.choice("abcde") for _ in range(rng.randint(0, 70))]
        assert T.edit_distance(a, b) == T._edit_distance_dp(a, b)
    assert T.edit_distance([], ["a"]) == 1 and T.edit_distance(["a", "b"], ["b"]) == 1
