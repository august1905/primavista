"""The learned bar selector (train/bar_select.py): bar features, the fused
reading, and the paired comparison. Made-up music only; no data files."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "train"), ROOT]

import bar_select as BS  # noqa: E402

TRIP = ("measure C5 voice:1 eighth 3in2 stem:up staff:1 beam:begin tuplet:start D5 eighth 3in2 "
        "E5 eighth 3in2 beam:end tuplet:stop F5 quarter G5 half").split()
PLAIN = "measure C5 voice:1 eighth stem:up staff:1 beam:begin D5 eighth E5 eighth beam:end F5 quarter G5 half".split()
FULL = "measure A4 voice:1 whole stem:up staff:1".split()


def test_bar_shape_counts_tuplets_notes_and_voices():
    s = BS.shape(TRIP)
    assert (s["note"], s["tup"], s["voices"], s["rest"]) == (5, 3, 1, 0)
    assert BS.shape(PLAIN)["tup"] == 0


def test_timing_features_see_the_bar_that_runs_over():
    """Three plain eighths for a triplet make the bar half a quarter long;
    against a system of 4/4 bars only that reading is off."""
    f = BS.timing_feats(PLAIN, TRIP, BS.bar_mode([FULL, FULL, TRIP]))
    assert f["det_end"] == 4.0 and f["seq_end"] == 4.5
    assert f["det_off"] == 0.0 and f["seq_off"] == 0.5
    assert f["pitch_agree"] == 1.0 and f["onset_agree"] < 1.0


def test_other_beams_that_read_the_bar_as_the_detector_does():
    hyps = [{"tokens": " ".join(FULL + PLAIN), "logp": -10.0},
            {"tokens": " ".join(FULL + TRIP), "logp": -11.0},
            {"tokens": " ".join(FULL + PLAIN), "logp": -12.0}]
    S, others, lps = BS.beam_info(hyps)
    row = {"i": 1, "j": 1, "f": {}, "seq_bar": " ".join(PLAIN), "det_bar": " ".join(TRIP)}
    x = BS.row_feats(row, S, others, lps, None, 4.0)
    assert x["beam_det"] == 0.5 and x["beam_keep"] == 0.5 and x["lp_margin"] == 1.0
    assert x["has_solver"] == 0.0


def test_the_solver_features_of_the_detector_bar():
    bars = [{"cost": 1.5, "conf": 0.4, "heur": 0.3, "status": "drop", "n_read": 3, "alts": [2.0, 4.0],
             "pickup": False, "feat": {"dropped": 1.0, "cost": 1.5}}]
    f = BS.det_bar_feats(bars, 0)
    assert f["has_solver"] == 1.0 and f["s_altgap"] == 0.5 and f["sf_dropped"] == 1.0
    assert "sf_cost" not in f
    assert BS.det_bar_feats(bars, 3) == {"has_solver": 0.0}


def test_the_fused_reading_swaps_in_the_chosen_bars_only():
    sysinfo = {"S": [FULL, PLAIN], "S_pre": [], "rows": [
        {"i": 1, "det_bar": " ".join(TRIP), "take": True}, {"i": 0, "det_bar": " ".join(PLAIN), "take": False}]}
    assert BS.fused_tokens(sysinfo, lambda r: r["take"]) == FULL + TRIP


def test_paired_difference_by_piece():
    d, lo, hi = BS.paired([10, 10, 10], [5, 5, 5], [100, 100, 100], ["a", "b", "c"], n=200)
    assert d == -5.0 and lo == hi == -5.0


def test_a_saved_selector_gives_the_fitted_ones_probabilities():
    """Trees and the logistic model saved as plain lists (--save) and read
    back without scikit-learn (Saved) give the same probabilities, missing
    values included."""
    import json
    import numpy as np
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(float)
    w = rng.uniform(1, 3, size=400)
    T = rng.normal(size=(50, 3))
    T[::7, 1] = np.nan
    for m in (BS.Trees(["a", "b", "c"]), BS.Logistic(["a", "b", "c"])):
        m.fit(X, y, w)
        s = BS.Saved(json.loads(json.dumps(m.params())))
        Tm = T if isinstance(m, BS.Trees) else np.nan_to_num(T)
        assert np.allclose(s.prob(Tm), m.prob(Tm), atol=1e-9)
