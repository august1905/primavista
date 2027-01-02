"""Guards against a training run that hangs without failing (train/run_guard.py):
the trainer's own stall thread and the caller's log watch that kills the tree."""
import os
import subprocess
import sys
import time

TRAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train")
sys.path.insert(0, TRAIN)
import run_guard  # noqa: E402


def _py(code, **kw):
    return subprocess.Popen([sys.executable, "-c", f"import sys; sys.path.insert(0, {TRAIN!r}); " + code], **kw)


def test_a_stale_heartbeat_stops_the_process_with_exit_6():
    t0 = time.time()
    p = _py("import run_guard, time; run_guard.stall_watchdog([time.time() - 10], 1.0, every_s=0.1); "
            "time.sleep(30)", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = p.communicate(timeout=25)
    assert p.returncode == run_guard.STALL_EXIT and time.time() - t0 < 20
    assert "stall guard" in out and "rerun to continue".lower() in err.lower()


def test_a_fresh_heartbeat_keeps_the_process_and_stop_ends_the_guard():
    p = _py("import run_guard, time\n"
            "beat = [time.time()]\n"
            "stop = run_guard.stall_watchdog(beat, 0.5, every_s=0.05)\n"
            "for _ in range(20):\n"
            "    time.sleep(0.1); beat[0] = time.time()\n"
            "stop.set(); time.sleep(1.0)\n"          # stale now, but the guard is off
            "print('done')\n", stdout=subprocess.PIPE, text=True)
    out, _ = p.communicate(timeout=25)
    assert p.returncode == 0 and "done" in out


def _alive(pid):
    if sys.platform == "win32":
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
        return str(pid) in r.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_the_log_watch_kills_a_silent_process_tree(tmp_path):
    """A child that never writes its log (and has a child of its own, like a data
    worker) is killed with its whole tree after limit_s."""
    pidfile = tmp_path / "grandchild.pid"
    p = _py(f"import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pidfile)!r}, 'w').write(str(c.pid)); time.sleep(60)")
    for _ in range(200):
        if pidfile.exists() and pidfile.read_text().strip():
            break
        time.sleep(0.05)
    grandchild = int(pidfile.read_text())
    seen = []
    t0 = time.time()
    rc, stalled = run_guard.wait_watching(p, str(tmp_path / "log.jsonl"), 1.0, poll_s=0.1, on_stall=seen.append)
    assert (rc, stalled) == (run_guard.STALL_EXIT, True) and seen and time.time() - t0 < 30
    for _ in range(50):
        if not _alive(grandchild):
            break
        time.sleep(0.1)
    assert not _alive(grandchild)


def test_the_log_watch_leaves_a_process_that_writes_its_log(tmp_path):
    log = tmp_path / "log.jsonl"
    p = _py(f"import time\nfor k in range(15):\n    open({str(log)!r}, 'a').write('x\\n'); time.sleep(0.1)\n")
    assert run_guard.wait_watching(p, str(log), 1.0, poll_s=0.1) == (0, False)
