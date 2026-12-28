"""The scorecard's statistics and its results table (train/scorecard.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))

import scorecard  # noqa: E402
import scoring  # noqa: E402


def _line(i, kind, n_truth, tp, n_pred=None, bars=4, exact=2):
    return {"id": f"{i:04d}", "kind": kind, "n_truth": n_truth, "n_pred": n_truth if n_pred is None else n_pred,
            "tp": tp, "bars": bars, "exact": exact, "failed": 0, "cpu_s": 1.0, "wall_s": 0.5}


def _run(tps, kinds=("clean", "scan", "video")):
    return [_line(i, kinds[i % len(kinds)], 20, tp) for i, tp in enumerate(tps)]


def test_metrics_match_scoring_summarize():
    counts = [{"systems": 1, "n_truth": 20, "n_pred": 18, "tp_po": 17, "bars_truth": 4, "bar_exact": 3},
              {"systems": 1, "n_truth": 10, "n_pred": 12, "tp_po": 9, "bars_truth": 2, "bar_exact": 1}]
    got = [(f"{i}", "clean", c, "") for i, c in enumerate(counts)]
    m = scorecard.metrics(scorecard.per_line(got))
    s = scoring.summarize(counts)
    assert round(m["note_f1"], 4) == s["pitch_onset"]["F1"]
    assert round(m["exact_bars"], 4) == s["exact_bar_rate"]
    assert m["missed"] == (20 - 17) + (10 - 9)


def test_bootstrap_interval_contains_the_estimate():
    run = _run([15 + (i % 6) for i in range(90)])
    m = scorecard.metrics(run)
    ci = scorecard.bootstrap(run, B=500, seed=1)
    for k in scorecard.METRICS:
        assert ci[k][0] <= m[k] <= ci[k][1]
    assert ci["note_f1"][1] - ci["note_f1"][0] > 0
    assert scorecard.bootstrap(run, B=500, seed=1) == ci          # deterministic


def test_paired_bootstrap_identical_runs():
    run = _run([12 + (i % 9) for i in range(60)])
    d = scorecard.paired_bootstrap(run, list(reversed(run)), B=300)   # matched by id, not order
    for k in scorecard.METRICS:
        assert d[k]["delta"] == 0 and d[k]["lo"] == 0 and d[k]["hi"] == 0 and d[k]["n"] == 60


def test_paired_bootstrap_sees_a_small_consistent_gain():
    """One more note right on most lines is a clear gain once paired, even
    though line difficulty varies far more than that."""
    old = _run([5 + (i * 7) % 15 for i in range(80)])
    new = [dict(x, tp=min(x["n_truth"], x["tp"] + (1 if i % 5 else 0))) for i, x in enumerate(old)]
    d = scorecard.paired_bootstrap(new, old, B=1000)
    assert d["note_f1"]["delta"] > 0 and d["note_f1"]["lo"] > 0
    assert d["missed"]["delta"] < 0 and d["missed"]["hi"] < 0
    # the same gain is inside the unpaired spread of either run
    ci = scorecard.bootstrap(old, B=1000)
    assert ci["note_f1"][1] - ci["note_f1"][0] > d["note_f1"]["delta"]


def test_paired_bootstrap_only_shared_lines():
    old = _run([10] * 10)
    new = _run([12] * 12)
    d = scorecard.paired_bootstrap(new, old, B=100)
    assert d["note_f1"]["n"] == 10
    assert scorecard.paired_bootstrap(new, [], B=10)["note_f1"]["n"] == 0


def test_record_round_trip(tmp_path):
    model = tmp_path / "m.safetensors"
    model.write_bytes(b"weights")
    lines = {"bench_v2/alone": _run([18] * 6)}
    scores = {"bench_v2/alone": scorecard.summarize_run(lines["bench_v2/alone"], B=50)}
    benches = {"bench_v2": {"name": "bench_v2", "manifest_sha256": "abc", "lines": 6}}
    git = {"commit": "deadbeef", "dirty": False, "branch": "b"}
    import datetime
    r1 = scorecard.make_record(str(model), scores, benches, label="first", git=git,
                               now=datetime.datetime(2026, 12, 28, 10, 0, 0))
    assert r1["model"]["sha256"] == scorecard.sha256(str(model)) and r1["model"]["file"] == "m.safetensors"
    assert r1["id"].startswith("20261228-100000-") and r1["git"]["commit"] == "deadbeef"
    r1 = scorecard.append_record(r1, lines, results=str(tmp_path))
    r2 = scorecard.make_record(str(model), scores, benches, label="second", git=git,
                               now=datetime.datetime(2026, 12, 28, 11, 0, 0))
    r2 = scorecard.append_record(r2, lines, results=str(tmp_path))
    recs = scorecard.load_records(str(tmp_path))
    assert [r["label"] for r in recs] == ["first", "second"]
    assert scorecard.find_record("last", str(tmp_path))["id"] == r2["id"]
    assert scorecard.find_record("first", str(tmp_path))["id"] == r1["id"]
    assert scorecard.find_record(r1["id"], str(tmp_path))["label"] == "first"
    assert scorecard.find_record("model:" + r1["model"]["sha256"][:10], str(tmp_path))["id"] == r2["id"]
    assert scorecard.find_record("20261228-1", str(tmp_path)) is None        # ambiguous prefix
    assert scorecard.find_record("nothing", str(tmp_path)) is None
    back = scorecard.record_lines(recs[0], str(tmp_path))
    assert back["bench_v2/alone"][0]["tp"] == 18


def test_bench_version(tmp_path):
    (tmp_path / "manifest.jsonl").write_text('{"id": "0000"}\n{"id": "0001"}\n', encoding="utf-8")
    (tmp_path / "info.json").write_text('{"made": "2026-12-28 12:00"}', encoding="utf-8")
    v = scorecard.bench_version(str(tmp_path))
    assert v["lines"] == 2 and v["made"] == "2026-12-28 12:00" and len(v["manifest_sha256"]) == 16


@pytest.mark.parametrize("kind", ["clean", "all"])
def test_summary_and_table(kind):
    run = _run([16, 18, 20, 19, 17, 20])
    s = scorecard.summarize_run(run, B=50)
    assert set(s) == {"clean", "scan", "video", "all"} and s["all"]["lines"] == 6
    d = scorecard.compare_runs(run, run, B=50)
    txt = scorecard.format_table("bench_v2/alone", s, d)
    assert "note F1" in txt and "vs base" in txt and kind in txt


def test_groups_by_stratum_and_feature(tmp_path):
    rows = [{"id": "0000", "stratum": "tuplet", "features": {"tuplet": True, "grace": False, "n_staves": 2}},
            {"id": "0001", "stratum": "ordinary", "features": {"tuplet": True}},
            {"id": "0002"}]
    (tmp_path / "manifest.jsonl").write_text("\n".join(__import__("json").dumps(r) for r in rows) + "\n",
                                             encoding="utf-8")
    g = scorecard.bench_groups(str(tmp_path))
    assert g == {"0000": ["stratum:tuplet", "has:tuplet"], "0001": ["stratum:ordinary", "has:tuplet"]}
    run = [_line(0, "clean", 20, 10), _line(1, "scan", 20, 20), _line(2, "video", 20, 20)]
    s = scorecard.summarize_groups(run, g, B=50)
    assert s["has:tuplet"]["lines"] == 2 and s["has:tuplet"]["missed"] == 10
    assert s["stratum:ordinary"]["note_f1"] == 1.0 and "stratum:tuplet" in scorecard.format_groups(s)
