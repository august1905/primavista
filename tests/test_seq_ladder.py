"""The laptop ladder's bookkeeping: the pinned training set and its size; a run
training beside the previous run's evaluation."""
import json
import os
import sys
import threading
import time
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
import seq_ladder as L  # noqa: E402


def _folder(root, name, shards, per, finished, src="pdmx", start_id=0):
    d = os.path.join(root, "seq", "shards", name)
    os.makedirs(d)
    with open(os.path.join(d, "samples.jsonl"), "w", encoding="utf-8") as f:
        for k in range(shards):
            open(os.path.join(d, f"{k:05d}.tar"), "wb").close()
            for j in range(per):
                f.write(json.dumps({"key": f"{name}{k:05d}_{j:04d}", "shard": k, "id": str(start_id + k),
                                    "source": src}) + "\n")
    with open(os.path.join(d, "progress.json"), "w", encoding="utf-8") as f:
        json.dump({"shards": finished, "written": finished * per}, f)


def test_pinned_set_counts_finished_shards_without_excluded_scores(tmp_path, monkeypatch):
    data = str(tmp_path)
    monkeypatch.setenv("PRIMAVISTA_DATA", data)
    _folder(data, "train", shards=5, per=10, finished=4)                 # shard 4 still being written
    _folder(data, "train2_ms", shards=4, per=3, finished=4, src="pdmx_mscore", start_id=100)
    _folder(data, "val", shards=1, per=10, finished=1)                   # never training data
    with open(os.path.join(data, "seq", "exclude.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"source": "pdmx", "id": "1", "reason": "genre"}) + "\n")
    a = types.SimpleNamespace(root=os.path.join(data, "seq", "ladder"), smoke=False, code=".")
    os.makedirs(a.root)
    lad = L.Ladder(a)
    spec = lad.pinned()
    with open(spec[1:], encoding="utf-8") as f:
        tars = [x.strip() for x in f if x.strip()]
    assert len(tars) == 4 + 4 and not any("val" in os.path.basename(os.path.dirname(t)) for t in tars)
    # train: 4 finished shards x 10, less shard 1's 10 (score "1" excluded); train2_ms: 4 x 3
    assert lad.state["data"]["systems"] == 30 + 12
    # a quarter: the first shard of each folder
    assert lad.state["data"]["systems_quarter"] == 10 + 3
    # scores: train's ids 0, 2, 3 (1 excluded) and train2_ms's 100..103
    assert lad.state["data"]["scores"] == 3 + 4 and lad.count(0.25) == (13, 2)
    # pinned once: a later call keeps the same list even after more shards finish
    _folder(data, "train3", shards=2, per=5, finished=2)
    assert lad.pinned() == spec and lad.systems(1.0) == 42


def _ladder(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIMAVISTA_DATA", str(tmp_path))
    a = types.SimpleNamespace(root=str(tmp_path / "ladder"), smoke=True, code=".", gpu_python="python",
                              pretrained="x")
    lad = L.Ladder(a)
    monkeypatch.setattr(lad, "gpu_total_mb", lambda: 8188)
    monkeypatch.setattr(lad, "pinned", lambda: "@pinned.txt")
    monkeypatch.setattr(lad, "val_dirs", lambda: "val")
    return a, lad


def test_a_run_training_beside_a_decision_job_gets_the_whole_gpu_after_it(tmp_path, monkeypatch):
    """While a side job a decision waits on (the fusion, a gate reading) uses the
    GPU, a run trains with READ_GPU_GB less; when it ends the ladder writes REPLAN,
    the trainer saves and exits 5, and it is rerun at once with its own budget."""
    a, lad = _ladder(tmp_path, monkeypatch)
    budgets = []

    def gpu_job(name, cmd, cwd=None, allow_mb=0, ram_gb=0.0, on_start=None):
        run = cmd[cmd.index("--run") + 1]
        budget = float(cmd[cmd.index("--gpu-budget-gb") + 1]) if "--gpu-budget-gb" in cmd else 0.0
        budgets.append((budget, allow_mb))
        if budget:
            threading.Thread(target=lad.side_end, args=(False,)).start()   # the side job ends
            for _ in range(500):
                if os.path.exists(os.path.join(run, "REPLAN")):
                    return 5
                time.sleep(0.01)
            return 1
        with open(os.path.join(run, "log.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"eval": {"step": 20}}) + "\n")
        return 0
    monkeypatch.setattr(lad, "gpu_job", gpu_job)
    lad.side_live = 1
    assert lad.train_run("small_q", "tiny", False, 0.5, 20, {"tiny": {"pieces": 1}})
    total = 8188 / 1024
    reduced = round(min(0.75 * total, total - 2.0) - L.READ_GPU_GB, 2)
    assert budgets == [(reduced, int(L.READ_GPU_GB * 1024)), (0.0, 0)]
    assert lad.done("train:small_q") and lad.side_live == 0
    assert not os.path.exists(os.path.join(a.root, "runs", "small_q", "REPLAN"))


def test_held_readings_leave_the_run_the_whole_gpu(tmp_path, monkeypatch):
    """An evaluation whose readings are held (they wait for a gap) does not shrink
    the run's GPU budget."""
    a, lad = _ladder(tmp_path, monkeypatch)
    budgets, release = [], threading.Event()

    def gpu_job(name, cmd, cwd=None, allow_mb=0, ram_gb=0.0, on_start=None):
        budgets.append(float(cmd[cmd.index("--gpu-budget-gb") + 1]) if "--gpu-budget-gb" in cmd else 0.0)
        with open(os.path.join(cmd[cmd.index("--run") + 1], "log.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"eval": {"step": 20}}) + "\n")
        return 0
    monkeypatch.setattr(lad, "gpu_job", gpu_job)
    lad.submit("pilot", lambda: release.wait(5))
    assert lad.train_run("small_q", "tiny", False, 0.5, 20, {"tiny": {"pieces": 1}})
    assert budgets == [0.0]
    release.set()
    lad.evq.join()
    assert lad.gpu_evals == 0


def test_a_deferrable_reading_waits_for_training_until_a_gap(tmp_path, monkeypatch):
    a, lad = _ladder(tmp_path, monkeypatch)
    monkeypatch.setattr(L, "POLL_S", 0.01)
    monkeypatch.setattr(L, "START_GRACE_S", 0)
    lad.training_run = "somewhere"
    got = []
    t = threading.Thread(target=lambda: got.append(
        lad.started([sys.executable, "-c", "pass"], {"need_free_mb": 1, "ram_gb": 0, "defer": True})))
    t.start()
    time.sleep(0.3)
    assert not got                              # held while the run trains
    lad.gap = True
    t.join(5)
    assert got and got[0].wait() == 0


def test_an_evaluation_that_fails_does_not_stop_the_ladder(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIMAVISTA_DATA", str(tmp_path))
    lad = L.Ladder(types.SimpleNamespace(root=str(tmp_path / "ladder"), smoke=True, code="."))
    seen = []
    lad.submit("a", lambda: 1 / 0)
    lad.submit("b", lambda: seen.append("b"))
    lad.evq.join()
    assert seen == ["b"] and not lad.evaluating()
    with open(os.path.join(tmp_path, "ladder", "ladder.log"), encoding="utf-8") as f:
        assert "evaluation of a failed: ZeroDivisionError" in f.read()


def test_readings_wait_while_the_training_beside_them_slows_down(tmp_path, monkeypatch):
    """Readings beside a training run wait while its last 50 steps took more than
    SLOW_X times its best in this launch (records of an earlier launch don't count)."""
    monkeypatch.setenv("PRIMAVISTA_DATA", str(tmp_path))
    lad = L.Ladder(types.SimpleNamespace(root=str(tmp_path / "ladder"), smoke=True, code="."))
    run = tmp_path / "run"
    run.mkdir()

    def log(*sps):
        with open(run / "log.jsonl", "w", encoding="utf-8") as f:
            f.write(json.dumps({"step": 1, "s_per_step": 0.5}) + "\n")      # an earlier launch
            f.write(json.dumps({"memory_plan": {}}) + "\n")
            for k, x in enumerate(sps):
                f.write(json.dumps({"step": 50 * (k + 1), "s_per_step": x}) + "\n")
    assert not lad.training_slowed()               # nothing training
    lad.training_run = str(run)
    log(9.0, 1.9, 1.8, 2.0)
    assert not lad.training_slowed()
    log(9.0, 1.9, 1.8, 28.9)
    assert lad.training_slowed()
    log(9.0, 28.9)                                 # too few records to judge
    assert not lad.training_slowed()
    log(9.0, 1.9, 1.8, 28.9)                       # all written before the run now training started
    lad.training_from = 6
    assert not lad.training_slowed()


def test_a_test_set_is_read_but_not_scored(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIMAVISTA_DATA", str(tmp_path))
    lad = L.Ladder(types.SimpleNamespace(root=str(tmp_path / "ladder"), smoke=True, code=".", gpu_python="py"))
    calls = []

    def side_job(name, cmd, ram_gb=0, defer=False):
        calls.append(("read", cmd[cmd.index("--sets") + 1]))
        n = 0 if len(calls) > 1 else 100
        return 0, f"olimpic_test: 1493 items, {n} to read with seq\n"

    monkeypatch.setattr(lad, "side_job", side_job)
    monkeypatch.setattr(lad, "gated", lambda *a, **k: calls.append(("score",)) or (0, ""))
    assert lad.read("seq-pilot-test", "m.safetensors", "olimpic_test", 0, score=False) is None
    assert calls == [("read", "olimpic_test")] * 2 and lad.done("read:seq-pilot-test")
    assert lad.read("seq-pilot-test", "m.safetensors", "olimpic_test", 0, score=False) is None
    assert len(calls) == 2                      # done: not read again


def test_extra_exclusions_are_pinned_when_a_run_first_starts(tmp_path, monkeypatch):
    """A run started before the system-level exclusion list existed keeps its data;
    a run that starts after it trains without those scores."""
    a, lad = _ladder(tmp_path, monkeypatch)
    lst = os.path.join(lad.seq, "contam", "exclude_systems.jsonl")
    os.makedirs(os.path.dirname(lst), exist_ok=True)
    with open(lst, "w", encoding="utf-8") as f:
        f.write(json.dumps({"source": "pdmx", "id": "1"}) + "\n")
    old, new = os.path.join(a.root, "runs", "old"), os.path.join(a.root, "runs", "new")
    os.makedirs(old)
    os.makedirs(new)
    open(os.path.join(old, "last.pt"), "w").close()          # it had started already
    assert lad.exclude_extra(old) == [] and lad.exclude_extra(new) == [lst]
    os.remove(lst)
    assert lad.exclude_extra(new) == [lst]                   # pinned: the same on every launch
    cmd = lad.train_cmd(new, "tiny", 10, False, 1.0, "@pinned.txt")
    assert cmd[cmd.index("--exclude-extra") + 1] == lst
