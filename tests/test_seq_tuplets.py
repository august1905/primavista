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


# A reader that misses the triplets still writes the bar's own backup (as
# long as the bar) before the next staff: the right hand runs past the bar
# line and the backup lands inside the bar. The backup goes back to the bar
# line; read so, the left hand fits the bar and the right hand gets its
# triplets back. Regression: OLiMPiC dev, a 4/4 bar of unmarked triplet
# chords over a left hand in quarters, in a system that prints no time
# signature (and the same bar with the meter known).

def test_a_backup_as_long_as_the_bar_goes_back_to_the_bar_line():
    toks = (HEAD + RH_PLAIN + "backup half " + LH_QUARTERS).split()
    out, n = infer_tuplets(toks, report=True)
    assert n == 2
    assert out == (HEAD + RH_TRIPLETS + "backup half " + LH_QUARTERS).split()
    assert canonical(out) == out
    assert T.measure_timing(T.split_measures(out)[0], (2, 4))["adds_up"]
    two_four = HEAD.replace("key:fifths:0 ", "key:fifths:0 time beats:2 beat-type:4 ")
    out2, n2 = infer_tuplets((two_four + RH_PLAIN + "backup half " + LH_QUARTERS).split(), report=True)
    assert n2 == 2 and out2.count("3in2") == 6


def test_a_backup_landing_inside_the_bar_is_no_length_when_backups_disagree():
    # two backups that land inside the bar at different lengths: no length is shown
    lh2 = "E3 voice:6 quarter stem:up staff:2 F3 quarter"
    toks = (HEAD + RH_PLAIN + "backup half " + LH_QUARTERS + " backup quarter " + lh2).split()
    assert infer_tuplets(toks) == toks


def test_three_notes_of_a_beam_of_four_are_no_triplet():
    # a 16th rest, then four beamed 16ths, a dotted eighth and a 16th: a misread bar
    # that runs a 16th past the bar; three of the four beamed 16ths would "fit" as a
    # triplet, but a beam of four does not split into threes. Regression: OLiMPiC
    # dev, a right hand whose first beat was misread.
    rh = ("rest voice:1 16th staff:1 C4 16th stem:up beam:begin beam:begin D4 16th E4 16th F4 16th "
          "beam:end beam:end G4 eighth dot beam:begin A4 16th beam:end beam:backward-hook")
    toks = (HEAD + rh + " backup half " + LH_QUARTERS).split()
    assert infer_tuplets(toks) == toks


def test_a_rest_before_five_beamed_16ths_is_the_sextuplets_first():
    # in 2/4: rest + five beamed 16ths, twice, written without their "6": two sextuplets
    # (6in4), not pairs of triplets. Regression: OLiMPiC dev, a 4/4 bar of these.
    grp = ("rest voice:1 16th staff:1 C5 16th stem:down beam:begin beam:begin D5 16th E5 16th F5 16th "
           "G5 16th beam:end beam:end ")
    grp2 = grp.replace("voice:1 ", "").replace(" staff:1", "").replace("stem:down ", "")
    toks = (HEAD + grp + grp2 + "backup half " + LH_QUARTERS).split()
    out, n = infer_tuplets(toks, report=True)
    assert n == 2 and out.count("6in4") == 12 and "3in2" not in out
    assert T.measure_timing(T.split_measures(out)[0], (2, 4))["adds_up"]
    assert canonical(out) == out
