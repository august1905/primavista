"""Unmarked tuplets from bar arithmetic (primavista/seq/tuplets.py)."""
from primavista.seq import tokens as T
from primavista.seq.tuplets import infer_tuplets

HEAD = "measure key:fifths:0 clef:G2 staff:1 clef:F4 staff:2 "
RH_PLAIN = ("C4 voice:1 eighth stem:up staff:1 beam:begin D4 eighth E4 eighth beam:end "
            "F4 eighth beam:begin G4 eighth A4 eighth beam:end ")
RH_TRIPLETS = ("C4 voice:1 eighth 3in2 stem:up staff:1 beam:begin tuplet:start D4 eighth 3in2 "
               "E4 eighth 3in2 beam:end tuplet:stop F4 eighth 3in2 beam:begin tuplet:start "
               "G4 eighth 3in2 A4 eighth 3in2 beam:end tuplet:stop ")
LH_QUARTERS = "C3 voice:5 quarter stem:down staff:2 G2 quarter"


def canonical(toks):
    return T.musicxml_to_tokens(T.tokens_to_musicxml(toks))


def test_a_voice_longer_than_the_others_gets_its_triplets_back():
    plain = (HEAD + RH_PLAIN + "backup half backup quarter " + LH_QUARTERS).split()
    out, n = infer_tuplets(plain, report=True)
    assert n == 2
    assert out == (HEAD + RH_TRIPLETS + "backup half " + LH_QUARTERS).split()
    assert canonical(out) == out                      # the linearizer's own token order
    assert T.measure_timing(T.split_measures(out)[0], (2, 4))["adds_up"]


def test_a_written_time_signature_sets_the_length():
    two_four = "measure key:fifths:0 time beats:2 beat-type:4 clef:G2 staff:1 "
    out = infer_tuplets((two_four + RH_PLAIN.replace(" staff:1", "")).split())
    assert out.count("3in2") == 6 and out.count("tuplet:start") == 2
    six_eight = "measure key:fifths:0 time beats:6 beat-type:8 clef:G2 staff:1 "
    same = (six_eight + RH_PLAIN.replace(" staff:1", "")).split()
    assert infer_tuplets(same) == same                # plain eighths that fill a 6/8 bar


def test_no_evidence_no_change():
    # both hands in plain eighths, nothing written: 6/8 or 2/4 in triplets look alike
    lh = "C3 voice:5 eighth stem:down staff:2 beam:begin D3 eighth E3 eighth beam:end " \
         "F3 eighth beam:begin G3 eighth A3 eighth beam:end"
    toks = (HEAD + RH_PLAIN + "backup half backup quarter " + lh).split()
    assert infer_tuplets(toks) == toks
    assert infer_tuplets(["measure"]) == ["measure"]


def test_the_system_lends_its_bar_length_to_bars_that_cannot_show_it():
    lh = "C3 voice:5 eighth stem:down staff:2 beam:begin D3 eighth E3 eighth beam:end " \
         "F3 eighth beam:begin G3 eighth A3 eighth beam:end"
    bar1 = HEAD + RH_PLAIN + "backup half backup quarter " + LH_QUARTERS
    bar2 = "measure " + RH_PLAIN + "backup half backup quarter " + lh
    out, n = infer_tuplets((bar1 + " " + bar2).split(), report=True)
    assert n == 2 + 4                                 # bar 2 (both hands) follows bar 1's length, 2/4
    b2 = T.split_measures(out)[1]
    assert b2.count("3in2") == 12 and T.measure_timing(b2, (2, 4))["adds_up"]


def test_groups_must_start_on_their_own_beat_and_be_equal():
    # dotted rhythm + quarter: overfull, but no three equal notes to make a triplet
    rh = "C4 voice:1 eighth dot stem:up staff:1 beam:begin D4 16th beam:end E4 half"
    toks = (HEAD + rh + " backup half backup quarter " + LH_QUARTERS).split()
    assert infer_tuplets(toks) == toks


def test_six_beamed_16ths_become_one_sextuplet():
    rh = ("C5 voice:1 16th stem:down staff:1 beam:begin beam:begin D5 16th E5 16th F5 16th G5 16th "
          "A5 16th beam:end beam:end B4 quarter")
    toks = (HEAD + rh + " backup half backup eighth " + LH_QUARTERS).split()
    out, n = infer_tuplets(toks, report=True)
    assert n == 1 and out.count("6in4") == 6
    assert out[out.index("C5"):out.index("D5")].count("tuplet:start") == 1
    assert canonical(out) == out
