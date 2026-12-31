"""The marks the training data adds to its scores (train/seq_data.py enrich):
slurs over beamed groups, staccato, arpeggio signs on chords; pitches and
rhythm untouched; every added mark reaches the tokens. And the shard plan's
repeat counts (source boost x tuplet weight)."""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "train"), os.path.dirname(HERE)]

import seq_data as D  # noqa: E402
from primavista.seq import tokens as T  # noqa: E402

# one bar: two beamed pairs of eighths, a three-note chord, a quarter; a bass half note
BAR = """measure key:fifths:0 time beats:4 beat-type:4 clef:G2 staff:1 clef:F4 staff:2
C5 voice:1 eighth stem:up staff:1 beam:begin D5 eighth beam:end E5 eighth beam:begin F5 eighth beam:end
C4 quarter chord E4 quarter chord G4 quarter A4 quarter
backup whole C3 voice:5 whole stem:up staff:2""".split()


def _rhythm_and_pitch(tokens):
    keep = ("slur:", "staccato", "arpeggiate")
    return [t for t in tokens if not t.startswith(keep)]


def test_enrich_adds_marks_and_keeps_the_music():
    seen = set()
    for seed in range(60):
        root = T._root_of(T.tokens_to_musicxml(BAR * 1))
        before = T.linearize_part(root.find("part"))
        added = D.enrich(root, random.Random(seed), p=1.0)
        after = T.linearize_part(root.find("part"))
        assert _rhythm_and_pitch(after) == _rhythm_and_pitch(before)
        new = [t for t in after if t.startswith(("slur:", "staccato", "arpeggiate"))]
        assert bool(new) == bool(added)
        assert after.count("slur:start") == after.count("slur:stop")
        n_arp = after.count("arpeggiate")
        assert n_arp in (0, 3)                     # all three chord notes or none
        if "slur:start" in after:                  # over one beamed pair: C5-D5 or E5-F5
            i, j = after.index("slur:start"), after.index("slur:stop")
            pitched = [t for t in after[i:j] if t[:1] in "CDEFGAB" and t[1:2].isdigit()]
            assert len(pitched) == 1
        seen.update(t.split(":")[0] for t in new)
        # the score still turns into MusicXML and back
        assert T.musicxml_to_tokens(T.tokens_to_musicxml(after)) == after
    assert seen == {"slur", "staccato", "arpeggiate"}


def test_enrich_off():
    root = T._root_of(T.tokens_to_musicxml(BAR))
    before = T.linearize_part(root.find("part"))
    assert D.enrich(root, random.Random(0), p=0.0) == 0
    assert T.linearize_part(root.find("part")) == before


def test_repeats_follow_boost_and_weights(tmp_path, monkeypatch):
    index = [{"source": "pdmx", "id": "1"}, {"source": "openscore_lieder", "id": "2"},
             {"source": "pdmx", "id": "3"}]
    monkeypatch.setattr(D, "SEQ", str(tmp_path))
    assert D._repeats(index, 0) == [1, 4, 1]          # no weights: the source boost
    (tmp_path / "weights.json").write_text('{"pdmx:3": 2.5}')
    reps = [D._repeats(index, s)[2] for s in range(200)]
    assert set(reps) == {2, 3} and abs(sum(reps) / len(reps) - 2.5) < 0.15


def test_tuplet_numbers_hidden_after_the_first_groups_tokens_unchanged():
    bar = ("measure C4 voice:1 eighth 3in2 stem:up staff:1 beam:begin tuplet:start D4 eighth 3in2 "
           "E4 eighth 3in2 beam:end tuplet:stop F4 eighth 3in2 beam:begin tuplet:start G4 eighth 3in2 "
           "A4 eighth 3in2 beam:end tuplet:stop ")
    toks = (BAR[:BAR.index("C5")] + (bar * 3).split()[1:])
    root = T._root_of(T.tokens_to_musicxml(toks))
    before = T.linearize_part(root.find("part"))
    assert D.hide_tuplet_numbers(root, random.Random(0), p=1.0, keep=2, all_share=0.0) == 4
    shown = [t.get("show-number") for t in root.iter("tuplet") if t.get("type") == "start"]
    assert shown == [None, None, "none", "none", "none", "none"]
    assert T.linearize_part(root.find("part")) == before          # the truth still has 3in2
    assert D.hide_tuplet_numbers(root, random.Random(0), p=0.0) == 0
