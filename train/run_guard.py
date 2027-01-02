"""Guards against a training run that stops making progress without failing.

On 1 Jan 2027 a sequence-reader run hung for an hour after the laptop switched
to battery: the GPU showed 99 % use at low clocks, one CPU core spun, and no
training step finished. Nothing failed, so nothing stopped it. Two guards:

  * stall_watchdog (inside the trainer): a thread that ends the process with
    exit code STALL_EXIT when no step has finished for limit_s seconds. The
    weights live in the stuck CUDA context, so it cannot save: the rerun
    resumes from the run's last.pt (at most --save-every steps lost). A thread
    only runs if the stuck call released the GIL (PyTorch releases it around its
    kernels and syncs), hence the second guard:
  * wait_watching (in the caller, train/seq_ladder.py): waits for the trainer's
    process and kills its whole tree when the run's log has not changed for
    limit_s seconds, which needs nothing from the stuck process.

No torch here: the ladder imports this module too.
"""
import os
import subprocess
import sys
import threading
import time

STALL_EXIT = 6


def _terminate_self(code):
    """End this process at once. On Windows, os._exit runs ExitProcess, whose DLL
    detach code can block on a hung CUDA context; TerminateProcess does not."""
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.TerminateProcess(k.GetCurrentProcess(), code)
    os._exit(code)


def stall_watchdog(beat, limit_s, every_s=30.0, exit_code=STALL_EXIT, what="training step"):
    """A thread that stops the job at once (exit_code) when beat[0], the
    time.time() of the last progress the loop recorded, is more than limit_s
    seconds old. -> an Event that ends the thread."""
    stop = threading.Event()

    def run():
        while not stop.wait(every_s):
            idle = time.time() - beat[0]
            if idle > limit_s:
                msg = (f"stall guard: no {what} for {idle / 60:.1f} min (> {limit_s / 60:.1f}): the GPU is hung "
                       f"or starved; stopping now (exit {exit_code}). Rerun to continue from last.pt.")
                print(msg, flush=True)
                print(msg, file=sys.stderr, flush=True)
                _terminate_self(exit_code)
    threading.Thread(target=run, daemon=True, name="stall-guard").start()
    return stop


def kill_tree(pid):
    """Kill a process and everything it started (a venv launcher, the trainer,
    its data-loader workers)."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        return
    try:
        import psutil
        p = psutil.Process(pid)
        for c in p.children(recursive=True):
            c.kill()
        p.kill()
    except ImportError:
        os.kill(pid, 9)
    except Exception:       # gone already
        pass


def wait_watching(p, log_path, limit_s, poll_s=30.0, on_stall=None):
    """Wait for the Popen p; kill its process tree when log_path has not been
    written for limit_s seconds (counted from the later of the start of this
    wait and the file's last change). -> (exit code, stalled): exit code
    STALL_EXIT when this wait killed it."""
    t0 = time.time()
    while True:
        try:
            return p.wait(timeout=poll_s), False
        except subprocess.TimeoutExpired:
            pass
        try:
            last = max(t0, os.path.getmtime(log_path))
        except OSError:
            last = t0
        idle = time.time() - last
        if idle > limit_s:
            if on_stall:
                on_stall(idle)
            kill_tree(p.pid)
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
            return STALL_EXIT, True
