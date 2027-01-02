"""The sequence reader's laptop experiments, one after another, resumable:

  1. timing: 150 steps of each ladder size (systems per second, GPU memory);
  2. the plan: one number of training systems for every run, so that the runs
     below fit the GPU-hour budget (--hours, evaluations included);
  3. the training data pinned (the finished shards when the pilot starts: every
     run below trains on the same set, its size recorded with each result);
     the pilot (pilot_ct, ImageNet ConvNeXt-tiny encoder: homr's recipe), read on
     olimpic_dev (all), GrandStaff and Camera-GrandStaff, then fused with the
     detector's reading of olimpic_dev (train/seq_fuse.py: bar-oracle ceiling and
     the actual fused result);
  4. the same model from scratch (the pretrained-vs-scratch pair);
  5. the scaling ladder: small_ct / pilot_ct / base_ct x a quarter / all of the
     training shards, each read on the same 500 olimpic_dev systems.

    python train/seq_ladder.py run --root $PRIMAVISTA_DATA/seq/ladder --code <frozen repo copy> \\
        --gpu-python <python with CUDA torch> --cpu-python <python> --gate <gate.py> \\
        --pretrained <convnext_tiny-983f1562.pth> [--hours 30] [--notes <plan.md with a prediction log>]
    python train/seq_ladder.py status --root ...

Training runs one at a time, started only while the GPU is free (< 2.5 GB in use:
no game, no other training). A run's evaluation (its readings on the GPU, the
fusion) goes on in a second thread while the next run trains, so the GPU never
waits on the CPU-bound readings: a run that starts beside an evaluation plans its
GPU memory with READ_GPU_GB left free, and when the evaluation is done it is
told (a REPLAN file: it saves and exits with code 5) and rerun with the whole GPU.
Readings run outside the CPU job queue (they wait for that GPU memory and
MIN_AVAIL_GB of host memory); scoring and other CPU jobs go through the shared
queue (--gate). A file named PAUSE in the root holds it before its next job; the
ladder writes one itself when a run stalls (a hung GPU: no progress in its log for
STALL_S) three times in a row at the same place (run_guard.py). Stopping it
at any time loses at most 500 training steps: rerun the same command and every
job continues where it stopped (state.json; each training run resumes from its
last.pt; readings skip the systems already read). Log: <root>/ladder.log;
results: <root>/results.md and <root>/results/.
"""
import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import types

import run_guard

GPU_FREE_MB = 2500
READ_GPU_GB = 2.2       # a reading (2 workers) or the fusion on the GPU beside a training run (measured 1.4-2 GB)
MIN_AVAIL_GB = 3.0      # host memory a GPU job waits for before it starts (the job queue's rule)
TRAIN_AVAIL_GB = 3.5    # ... a training run (it holds ~3.3 GB with its loader)
START_GRACE_S = 90      # after starting a GPU job, the next waits this long (memory is taken at start)
POLL_S = 20             # how often a waiting GPU job looks again
STALL_S = 20 * 60       # a training run whose log.jsonl has not changed this long is killed (exit 6): a hung GPU
STALL_RERUNS = 2        # ... and rerun at once at most this many times in a row; then the ladder holds (PAUSE)
SLOW_X = 2.0            # readings wait while the run training beside them is this much slower than its best
BELOW_NORMAL = 0x00004000 if os.name == "nt" else 0     # readings' CPU priority: training's loader goes first
EFF_BATCH = 32          # systems per optimizer step (micro-batch 16 x 2)
RUNS = [  # name, config, ImageNet start, share of the training shards, what it tests
    ("pilot", "pilot_ct", True, 1.0, "pilot 24M, ImageNet encoder, all data"),
    ("pilot_scratch", "pilot_ct", False, 1.0, "pilot 24M from scratch, all data"),
    ("small_q", "small_ct", True, 0.25, "ladder 11M, quarter data"),
    ("small", "small_ct", True, 1.0, "ladder 11M, all data"),
    ("pilot_q", "pilot_ct", True, 0.25, "ladder 24M, quarter data"),
    ("base_q", "base_ct", True, 0.25, "ladder 59M, quarter data"),
    ("base", "base_ct", True, 1.0, "ladder 59M, all data"),
]
LR = {"small_ct": 6e-4, "pilot_ct": 5e-4, "base_ct": 3e-4, "tiny": 1e-3}
SMOKE_RUNS = [("pilot", "tiny", False, 1.0, "smoke"), ("small_q", "tiny", False, 0.5, "smoke")]
EVAL_HOURS = 0.35       # reserved per reading of 500 systems (the pilot's: x4)
DEV_N = 500


def logged_step(log_path):
    """The highest training step a run's log.jsonl records (-1: none)."""
    best = -1
    try:
        with open(log_path, encoding="utf-8") as f:
            for x in f:
                if '"step"' in x and '"eval"' not in x:
                    try:
                        best = max(best, int(json.loads(x).get("step", -1)))
                    except (ValueError, AttributeError):
                        pass
    except OSError:
        pass
    return best


def _windows_battery():
    """psutil.sensors_battery's answer from GetSystemPowerStatus (no psutil): None
    when there is no battery; power_plugged None when Windows can't tell."""
    import ctypes

    class SPS(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
    st = SPS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)) or st.BatteryFlag & 128:
        return None
    return types.SimpleNamespace(power_plugged={0: False, 1: True}.get(st.ACLineStatus))


def on_battery(sensor=None):
    """Is the machine running on its battery? GPU work then drains it, and on 1 Jan
    2027 a run hung when the laptop switched to battery. sensor: psutil's
    sensors_battery (or the same from Windows without psutil). No battery, or no
    way to tell: False (treated as plugged in)."""
    if sensor is None:
        try:
            import psutil
            sensor = psutil.sensors_battery
        except ImportError:
            sensor = _windows_battery if os.name == "nt" else (lambda: None)
    try:
        b = sensor()
    except Exception:
        return False
    return b is not None and getattr(b, "power_plugged", None) is False


def stall_rule(stalls, stall_step, reached):
    """After a run stopped as stalled: (stalls in a row, the step it stalled near,
    hold?). A run that got past the step of its last stall starts a new count;
    after STALL_RERUNS reruns in a row the ladder holds for a person."""
    if reached > stall_step:
        stalls = 0
    stalls += 1
    return stalls, max(stall_step, reached), stalls > STALL_RERUNS


class Ladder:
    def __init__(self, a):
        self.a = a
        self.root = a.root
        self.data = os.environ["PRIMAVISTA_DATA"]
        self.seq = os.path.join(self.data, "seq")
        self.res = os.path.join(self.root, "results")
        os.makedirs(self.res, exist_ok=True)
        self.state_path = os.path.join(self.root, "state.json")
        self.state = {"done": [], "gpu_hours": 0.0}
        if os.path.exists(self.state_path):
            with open(self.state_path, encoding="utf-8") as f:
                self.state = json.load(f)
        self.noted = set()
        self.lock = threading.RLock()          # state, log: the main thread trains, a second one evaluates
        self.start_lock = threading.Lock()     # one GPU job starts at a time
        self.evq = queue.Queue()
        self.pending = 0                       # evaluations submitted and not finished
        self.reduced_run = None                # a run training beside an evaluation (with less GPU memory)
        self.side_waiting = 0                  # readings waiting to start (training lets them go first)
        self.side_wide = 0                     # readings running with 2 workers (training waits for them)
        self.train_waiting = 0                 # training runs waiting to start (deferrable readings wait for them)
        self.side_live = 0                     # side jobs that may run beside training (decisions wait on them)
        self.gpu_evals = 0                     # evaluations whose GPU readings are not done yet
        self.gap = False                       # between two runs: the GPU is the readings' (nothing trains)
        self.gpu_part = threading.local()
        self.training_run = None               # the run folder of the training job running now
        self.training_from = 0                 # ... and the length of its log.jsonl when it started
        self.eval_thread = None
        self.runs = SMOKE_RUNS if a.smoke else RUNS
        self.dev_n = 2 if a.smoke else DEV_N
        self.all_n = 4 if a.smoke else 0          # "all of olimpic_dev"

    # ------------------------------------------------------------ plumbing
    def log(self, msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
        with self.lock:
            print(line, flush=True)
            with open(os.path.join(self.root, "ladder.log"), "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def save(self):
        with self.lock:
            with open(self.state_path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=1)
            os.replace(self.state_path + ".tmp", self.state_path)

    def done(self, job):
        return job in self.state["done"]

    def mark(self, job):
        with self.lock:
            self.state["done"].append(job)
            self.save()
        self.log(f"done: {job}")

    # ------------------------------------------------------------ evaluations beside training
    def evaluating(self):
        return self.pending > 0

    def submit(self, what, fn):
        """Run fn (a run's readings, recording, fusion) in the evaluation thread, in order."""
        with self.lock:
            self.pending += 1
            self.gpu_evals += 1
            self.evq.put((what, fn))
            if self.eval_thread is None or not self.eval_thread.is_alive():
                self.eval_thread = threading.Thread(target=self._eval_worker, daemon=True)
                self.eval_thread.start()

    def _eval_worker(self):
        while True:
            what, fn = self.evq.get()
            self.gpu_part.done = False
            try:
                fn()
            except Exception as e:  # noqa: BLE001 (an evaluation failing must not stop the ladder)
                self.log(f"evaluation of {what} failed: {e!r}")
            finally:
                self.gpu_done()
                with self.lock:
                    self.pending -= 1
                    if self.pending == 0 and self.reduced_run:
                        with open(os.path.join(self.reduced_run, "REPLAN"), "w", encoding="utf-8"):
                            pass
                        self.log(f"evaluation done: {os.path.basename(self.reduced_run)} reruns with the "
                                 "whole GPU")
                        self.reduced_run = None
                self.evq.task_done()

    @staticmethod
    def available_gb():
        """Host memory available (free + standby), GB."""
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                           [(n, ctypes.c_ulonglong) for n in ("total", "avail", "tpage", "apage", "tvirt",
                                                              "avirt", "aext")]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.avail / 2 ** 30
        try:
            import psutil
            return psutil.virtual_memory().available / 2 ** 30
        except ImportError:
            return 99.0

    @staticmethod
    def gpu_total_mb():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=60).stdout
            return int(out.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return 0

    def train_budget_gb(self, beside_eval):
        """--gpu-budget-gb for a training run: 0 (the trainer's own: 75% of the GPU, at
        most all but 2 GB) alone; that less READ_GPU_GB beside an evaluation."""
        total = self.gpu_total_mb() / 1024
        if not beside_eval or total <= 0:
            return 0
        return round(min(0.75 * total, total - 2.0) - READ_GPU_GB, 2)

    @staticmethod
    def gpu_used_mb():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=60).stdout
            return int(out.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return 99999

    def wait_gpu(self, allow_mb=0, need_free_mb=0, ram_gb=0.0):
        """Until there is no PAUSE file, the machine is on mains power (on_battery),
        ram_gb of host memory is available and the GPU is free: at most
        GPU_FREE_MB + allow_mb in use (no game, no other run; allow_mb: our own
        evaluation beside it), or with need_free_mb > 0, that much of the GPU's
        memory unused (a reading beside our own training run). Each new reason to
        wait is logged once."""
        if self.a.smoke:
            return
        waited, said = False, None
        while True:
            pause = os.path.exists(os.path.join(self.root, "PAUSE"))
            battery = not pause and on_battery()
            good, why = self.gpu_ok(allow_mb, need_free_mb, ram_gb)
            if not pause and not battery and good:
                time.sleep(30)
                if self.gpu_ok(allow_mb, need_free_mb, ram_gb)[0] and not on_battery():
                    if waited:
                        self.log("GPU free again")
                    return
                continue
            reason = ("PAUSE file present: waiting" if pause else "on battery: waiting" if battery
                      else f"waiting ({why})")
            if reason.split(" (")[0] != (said or "").split(" (")[0]:
                self.log(reason)
                said = reason
            waited = True
            time.sleep(20)

    def gpu_ok(self, allow_mb=0, need_free_mb=0, ram_gb=0.0):
        used = self.gpu_used_mb()
        gpu = (self.gpu_total_mb() - used >= need_free_mb) if need_free_mb else used <= GPU_FREE_MB + allow_mb
        ram = self.available_gb()
        return gpu and ram >= ram_gb, f"GPU {used} MB in use, {ram:.1f} GB RAM available"

    def started(self, cmd, wait, **popen):
        """Wait (wait: wait_gpu's arguments), start cmd, and keep the next GPU job from
        starting for START_GRACE_S while this one takes its memory. -> Popen."""
        defer = wait.pop("defer", False)       # a reading that can wait: it lets a waiting training run go first
        side = bool(wait.get("need_free_mb"))
        with self.lock:
            self.side_waiting += side and not defer
            self.train_waiting += not side
        try:
            while True:
                if defer and not self.gap and (self.training_run or self.train_waiting):
                    time.sleep(POLL_S)      # no reading beside a training run unless a decision waits on it
                    continue                # (31 Dec: side by side both ran 3x slower and the PC paged)
                self.wait_gpu(**wait)
                if defer and not self.gap and (self.training_run or self.train_waiting):
                    continue
                if not side and (self.side_waiting or self.side_wide):
                    time.sleep(20)          # a reading or the fusion goes first: it never waits on training;
                    continue                # and a 2-worker reading has the GPU to itself (31 Dec: a run started
                                            # beside one filled the 8 GB and both stalled)
                if side and self.training_slowed():
                    if "slowed" not in self.noted:
                        self.log(f"readings wait: the training beside them is > {SLOW_X:g}x slower than its best")
                        self.noted.add("slowed")
                    time.sleep(60)
                    continue
                self.noted.discard("slowed")
                with self.start_lock:       # checked again once the job started before has taken its memory
                    if self.a.smoke or self.gpu_ok(**wait)[0]:
                        p = subprocess.Popen(cmd, **{"cwd": self.a.code, **popen})
                        if not self.a.smoke:
                            time.sleep(START_GRACE_S)
                        return p
        finally:
            with self.lock:
                self.side_waiting -= side and not defer
                self.train_waiting -= not side

    def training_slowed(self):
        """Is the run training now > SLOW_X times slower per step (its last 50 steps)
        than its best in this launch? Readings beside it then wait: training
        GPU-hours are what the ladder is short of."""
        run = self.training_run
        if not run:
            return False
        sps = []
        try:
            with open(os.path.join(run, "log.jsonl"), encoding="utf-8") as f:
                for k, x in enumerate(f):
                    if k < self.training_from or '"memory_plan"' in x:
                        sps = []                    # an earlier launch
                    elif '"s_per_step"' in x:
                        sps.append(json.loads(x)["s_per_step"])
        except (OSError, ValueError, KeyError):
            return False
        sps = sps[1:]                               # the first includes the start
        return len(sps) >= 2 and sps[-1] > SLOW_X * min(sps)

    def side_job(self, name, cmd, ram_gb=MIN_AVAIL_GB, defer=False):
        """A reading or the fusion: on the GPU beside a training run, outside the CPU
        job queue (the queue is for CPU work; the GPU must not wait on it), at
        below-normal CPU priority. defer: it lets a training run that waits to start
        go first. -> (exit code, stdout)."""
        with self.lock:
            self.side_live += not defer
        try:
            p = self.started(cmd, {"need_free_mb": int(READ_GPU_GB * 1024), "ram_gb": ram_gb, "defer": defer},
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=BELOW_NORMAL)
            so, se = p.communicate()
        finally:
            self.side_end(defer)
        if p.returncode != 0:
            self.log(f"{name}: exit {p.returncode}; {(so + se)[-1200:]}")
        return p.returncode, so

    def side_end(self, defer):
        """A side job ended: a run training beside the last one a decision waited on
        (with less GPU memory) is told to rerun with the whole GPU (REPLAN)."""
        with self.lock:
            self.side_live -= not defer
            if self.side_live == 0 and self.reduced_run:
                with open(os.path.join(self.reduced_run, "REPLAN"), "w", encoding="utf-8"):
                    pass
                self.log(f"side job done: {os.path.basename(self.reduced_run)} reruns with the whole GPU")
                self.reduced_run = None

    def gpu_job(self, name, cmd, cwd=None, allow_mb=0, ram_gb=0.0, on_start=None, stall_log=None):
        """Run a training job in the foreground; its time counts toward the budget.
        stall_log: the run's log.jsonl; when it has not changed for STALL_S seconds the
        job's whole process tree is killed (run_guard.wait_watching: a hung GPU, which
        the trainer's own stall guard may not catch). -> exit code (run_guard.STALL_EXIT then)."""
        out = os.path.join(self.root, "logs")
        os.makedirs(out, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        t0 = time.time()
        with open(os.path.join(out, f"{name}_{ts}.out"), "w", encoding="utf-8") as fo, \
                open(os.path.join(out, f"{name}_{ts}.err"), "w", encoding="utf-8") as fe:
            p = self.started(cmd, {"allow_mb": allow_mb, "ram_gb": ram_gb}, stdout=fo, stderr=fe,
                             cwd=cwd or self.a.code)
            with open(os.path.join(self.root, "current_pid.txt"), "w") as f:
                f.write(str(p.pid))
            if on_start:
                on_start()
            if stall_log:
                rc, _ = run_guard.wait_watching(
                    p, stall_log, STALL_S, on_stall=lambda idle: self.log(
                        f"{name}: no progress in its log for {idle / 60:.0f} min: killing it (a hung GPU)"))
            else:
                rc = p.wait()
        hours = (time.time() - t0) / 3600
        with self.lock:
            self.state["gpu_hours"] = self.state.get("gpu_hours", 0.0) + hours
            self.save()
        if rc != 0:
            with open(os.path.join(out, f"{name}_{ts}.err"), encoding="utf-8", errors="replace") as f:
                tail = f.read()[-1500:]
            self.log(f"{name}: exit {rc} after {hours:.2f} h; stderr tail:\n{tail}")
        return rc

    def gated(self, name, cmd, priority=5, max_gb=6):
        """A CPU job (or a short reading) through the shared job queue. -> (exit code, stdout)."""
        full = cmd if self.a.smoke else [self.a.cpu_python, self.a.gate, "--name", f"seq:{name}",
                                          "--priority", str(priority), "--max-gb", str(max_gb), "--"] + cmd
        p = subprocess.run(full, capture_output=True, text=True, cwd=self.a.code)
        if p.returncode != 0:
            self.log(f"{name}: exit {p.returncode}; {(p.stdout + p.stderr)[-1200:]}")
        return p.returncode, p.stdout

    def py(self, script):
        return os.path.join(self.a.code, "train", script)

    def train_dirs(self):
        sh = os.path.join(self.seq, "shards")
        return [os.path.join(sh, d) for d in sorted(os.listdir(sh))
                if d.startswith("train") and os.path.isdir(os.path.join(sh, d))]

    def val_dirs(self):
        sh = os.path.join(self.seq, "shards")
        return ",".join(os.path.join(sh, d) for d in ("val", "val_ms") if os.path.isdir(os.path.join(sh, d)))

    # ------------------------------------------------------------ jobs
    def exclude_extra(self, run_dir):
        """The extra exclusion lists of a run, pinned when it first starts (a run's data
        never changes mid-run): seq/contam/exclude_systems.jsonl from 31 Dec 2026 on; runs
        started before it (pilot, pilot_scratch) keep their data."""
        pin = os.path.join(run_dir, "exclude_extra.txt")
        if not os.path.exists(pin):
            started = os.path.exists(os.path.join(run_dir, "last.pt"))
            path = os.path.join(self.seq, "contam", "exclude_systems.jsonl")
            noted = False
            while not started and not self.a.smoke and not os.path.exists(path):
                if not noted:            # matches are excluded before use: a new run waits for the list
                    self.log(f"{os.path.basename(run_dir)} waits for {path} (train/seq_contam.py)")
                    noted = True
                time.sleep(60)
            with open(pin, "w", encoding="utf-8") as f:
                f.write("" if started or not os.path.exists(path) else path + "\n")
        with open(pin, encoding="utf-8") as f:
            return [x.strip() for x in f if x.strip()]

    def train_cmd(self, run_dir, cfg, steps, pretrained, frac, train, pieces=1, workers=1, budget_gb=0.0):
        cmd = [self.a.gpu_python, self.py("seq_train.py"), "--run", run_dir, "--config", cfg, "--train", train,
               "--val", self.val_dirs(), "--steps", str(steps), "--batch", "16", "--accum", str(EFF_BATCH // 16),
               "--lr", str(LR[cfg]), "--warmup", str(min(1500, steps // 10)), "--eval-every", "2500",
               "--save-every", "500", "--val-n", "400", "--keep-every", "5000", "--workers", str(workers),
               "--max-gb", "7", "--keep-awake", "--train-frac", str(frac), "--pieces", str(pieces),
               "--buffer", "3000"]
        if pretrained:
            cmd += ["--pretrained", self.a.pretrained]
        extra = self.exclude_extra(run_dir)
        if extra:
            cmd += ["--exclude-extra", ",".join(extra)]
        if budget_gb:
            cmd += ["--gpu-budget-gb", str(budget_gb)]
        if self.a.smoke:
            cmd += ["--device", "cpu", "--aug", "gpu", "--threads", "2"]
            cmd[cmd.index("--workers") + 1] = "0"
            cmd[cmd.index("--batch") + 1] = "4"
            cmd[cmd.index("--accum") + 1] = "1"
            cmd[cmd.index("--max-gb") + 1] = "3"
            cmd[cmd.index("--val-n") + 1] = "6"
        return cmd

    def timing(self):
        path = os.path.join(self.root, "timing.json")
        tim = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                tim = json.load(f)
        for cfg in sorted({r[1] for r in self.runs}):
            if cfg in tim:
                continue
            run = os.path.join(self.root, "timing", cfg)
            cmd = self.train_cmd(run, cfg, 30 if self.a.smoke else 150, not self.a.smoke, 1.0,
                                 ",".join(self.train_dirs()))
            i = cmd.index("--eval-every")
            cmd[i + 1] = "1000000"
            cmd[cmd.index("--save-every") + 1] = "1000000"
            cmd[cmd.index("--val-n") + 1] = "8"
            cmd[cmd.index("--keep-every") + 1] = "0"
            self.log(f"timing {cfg}")
            # the trainer sets checkpointing and the batch split from measured peaks (memory_plan);
            # exit 4 (out of GPU memory all the same) is the backstop: the rerun takes more pieces
            for _ in range(6):
                rc = self.gpu_job(f"timing_{cfg}", cmd)
                if rc != 4:
                    break
                self.log(f"timing {cfg}: out of GPU memory; again with more pieces per batch")
            recs = []
            lp = os.path.join(run, "log.jsonl")
            if os.path.exists(lp):
                with open(lp, encoding="utf-8") as f:
                    recs = [json.loads(x) for x in f if x.strip() and '"systems_s"' in x]
            recs = [r for r in recs if r["step"] > 50] or recs
            if self.a.smoke and not recs:
                recs = [{"step": 30, "systems_s": 2.0}]
            if not recs:
                raise SystemExit(f"timing {cfg} failed (exit {rc}); see {self.root}/logs")
            pm = max(r.get("pieces", 1) for r in recs)       # only the speed at the final batch split
            recs = [r for r in recs if r.get("pieces", 1) == pm]
            tim[cfg] = {"systems_s": sum(r["systems_s"] for r in recs) / len(recs),
                        "gpu_gb": max(r.get("gpu_gb", 0) for r in recs), "pieces": max(r.get("pieces", 1) for r in recs),
                        "ram_gb": max(r.get("peak_gb", 0) or 0 for r in recs)}
            self.log(f"timing {cfg}: {json.dumps(tim[cfg])}")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(tim, f, indent=1)
        return tim

    def plan(self, tim):
        if "plan" in self.state:
            return self.state["plan"]
        left = self.a.hours - self.state.get("gpu_hours", 0.0) - EVAL_HOURS * (len(self.runs) + 3)
        inv = sum(1.0 / tim[cfg]["systems_s"] for _, cfg, *_ in self.runs)
        n = left * 3600 * 0.93 / inv           # 7 % for the validation passes
        n = int(min(1_600_000, max(256_000, n)))
        steps = int(round(n / EFF_BATCH / 500.0)) * 500
        if self.a.smoke:
            steps = 20
        plan = {"systems_per_run": steps * EFF_BATCH, "steps": steps,
                "hours": {name: round(steps * EFF_BATCH / tim[cfg]["systems_s"] / 3600, 2)
                          for name, cfg, *_ in self.runs}}
        self.state["plan"] = plan
        self.save()
        self.log(f"plan: {json.dumps(plan)}")
        return plan

    def pinned(self):
        """The training shards of every run (pilot, scratch pair, ladder), fixed
        when the first run starts: finished shards only (progress.json)."""
        path = os.path.join(self.root, "data_all.txt")
        if not os.path.exists(path):
            tars = []
            for d in self.train_dirs():
                try:
                    with open(os.path.join(d, "progress.json"), encoding="utf-8") as f:
                        done = json.load(f)["shards"]
                except (OSError, ValueError, KeyError):
                    continue
                tars += [os.path.join(d, f"{k:05d}.tar") for k in range(done)
                         if os.path.exists(os.path.join(d, f"{k:05d}.tar"))]
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(sorted(tars)) + "\n")
            (n, sc), (nq, scq) = self.count(1.0), self.count(0.25)
            self.state["data"] = {"shards": len(tars), "systems": n, "scores": sc,
                                  "systems_quarter": nq, "scores_quarter": scq,
                                  "pinned": time.strftime("%Y-%m-%d %H:%M")}
            self.save()
            self.log(f"training data pinned: {len(tars)} shards, {n} systems from {sc} scores "
                     f"(a quarter: {nq} systems, {scq} scores)")
        return "@" + path

    def systems(self, frac):
        return self.count(frac)[0]

    def count(self, frac, extra=()):
        """Distinct training systems in the pinned shards (the first ceil(frac n)
        of each folder, as seq_train.py --train-frac takes them), excluded scores
        left out, and the number of distinct scores they come from (a score
        rendered again in a later pass gives new windows, fonts and options)."""
        with open(os.path.join(self.root, "data_all.txt"), encoding="utf-8") as f:
            tars = [x.strip() for x in f if x.strip()]
        by = {}
        for t in sorted(tars):
            by.setdefault(os.path.dirname(t), []).append(t)
        ex = set()
        for p in (os.path.join(self.seq, "exclude.jsonl"), *extra):
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    ex |= {(r["source"], str(r["id"])) for r in map(json.loads, filter(str.strip, f))}
        n, scores = 0, set()
        for d, ts in by.items():
            keep = {int(os.path.basename(t)[:-4]) for t in ts[:max(1, math.ceil(frac * len(ts)))]}
            with open(os.path.join(d, "samples.jsonl"), encoding="utf-8") as f:
                for x in f:
                    if x.strip():
                        r = json.loads(x)
                        key = ("pdmx" if r["source"] == "pdmx_mscore" else r["source"], str(r["id"]))
                        if r["shard"] in keep and (r["source"], str(r["id"])) not in ex:
                            n += 1
                            scores.add(key)
        return n, len(scores)

    def train_run(self, name, cfg, pre, frac, steps, tim):
        job = f"train:{name}"
        if self.done(job):
            return True
        run = os.path.join(self.root, "runs", name)
        os.makedirs(run, exist_ok=True)
        # every run trains on the shard list pinned when the first one (the pilot) starts
        train = self.pinned()
        workers, tries, ooms = 1, 0, 0
        stalls, stall_step = 0, -1
        while True:
            with self.lock:     # beside an evaluation: less GPU memory, until the evaluation says REPLAN
                beside = self.side_live > 0   # only a side job a decision waits on shares the GPU
                if os.path.exists(os.path.join(run, "REPLAN")):
                    os.remove(os.path.join(run, "REPLAN"))
                self.reduced_run = run if beside else None
            budget = self.train_budget_gb(beside)
            cmd = self.train_cmd(run, cfg, steps, pre, frac, train, tim[cfg].get("pieces", 1), workers, budget)
            with open(os.path.join(run, "launch.ps1"), "w", encoding="utf-8") as f:
                f.write("# this run alone, started or resumed from its last.pt (the ladder runs it for you)\n"
                        f"$env:PRIMAVISTA_DATA = '{self.data}'\n$env:PYTHONPATH = '{self.a.code}'\n"
                        "& " + " ".join(f"'{c}'" for c in cmd) + "\n")
            self.log(f"training {name} ({cfg}, {'ImageNet' if pre else 'scratch'}, data x{frac}, {steps} steps"
                     + (f"; beside an evaluation: {budget} GB of GPU memory)" if budget else ")"))
            def on_start(run=run):          # (only once it runs: a reading never waits on a run that waits)
                lp = os.path.join(run, "log.jsonl")
                self.training_from = sum(1 for _ in open(lp, encoding="utf-8")) if os.path.exists(lp) else 0
                self.training_run = run
            rc = self.gpu_job(f"train_{name}", cmd, allow_mb=int(READ_GPU_GB * 1024) if beside else 0,
                              ram_gb=TRAIN_AVAIL_GB, on_start=on_start, stall_log=os.path.join(run, "log.jsonl"))
            self.training_run = None
            with self.lock:
                self.reduced_run = None
            last = 0
            lp = os.path.join(run, "log.jsonl")
            if os.path.exists(lp):
                with open(lp, encoding="utf-8") as f:
                    for x in f:
                        if '"eval"' in x:
                            last = max(last, json.loads(x)["eval"]["step"])
            if rc == 0 and last >= steps:
                self.mark(job)
                return True
            if rc == 5:                # REPLAN: saved; rerun at once with the GPU memory it may now have
                continue
            if rc == run_guard.STALL_EXIT:
                stalls, stall_step, hold = stall_rule(stalls, stall_step, logged_step(lp))
                if not hold:
                    self.log(f"{name}: stalled (a hung GPU); rerun {stalls} of {STALL_RERUNS} from its last.pt")
                    continue
                msg = (f"{name}: stalled {stalls} times in a row near step {stall_step}; the ladder holds "
                       f"(PAUSE) until a person looks at the GPU and deletes the PAUSE file")
                self.log(msg)
                with open(os.path.join(self.root, "PAUSE"), "w", encoding="utf-8") as f:
                    f.write(msg + "\n")
                stalls = 0
                continue                # (started() waits while the PAUSE file is there)
            if rc == 4 and ooms < 6:   # out of GPU memory: rerun at once, the batch in more pieces
                ooms += 1
                self.log(f"{name}: out of GPU memory; resuming with more pieces per batch")
                continue
            tries += 1
            if rc == 3 and workers > 1:
                workers -= 1           # over its memory limit: fewer data-loader workers
                continue
            if tries > 3:
                self.log(f"{name}: stopped {tries} times; giving up on it")
                return False
            self.log(f"{name}: resuming in 5 min (try {tries} of 3)")
            time.sleep(300)

    def gpu_done(self):
        """The running evaluation's GPU readings are over (its scoring may still be queued)."""
        if not getattr(self.gpu_part, "done", True):
            self.gpu_part.done = True
            with self.lock:
                self.gpu_evals -= 1

    def read(self, run_name, model, sets, limit, beam=4, score=True, wide=False, last=False):
        """Read `sets` with the sequence model on the GPU, in slices beside training;
        then score them (gated) -> summary dict. score=False: read only (a test
        set, scored once by hand for the variant chosen on dev) -> None. wide=True
        (the pilot's gate and test readings): with no run training, 2 workers, and
        training waits until the reading is done; otherwise 1 worker, which a run
        starting beside it has room for."""
        job = f"read:{run_name}"
        out = os.path.join(self.res, run_name, "summary.json")
        if self.done(job) and (os.path.exists(out) or not score):
            if not os.path.exists(out):
                return None
            with open(out, encoding="utf-8") as f:
                return json.load(f)
        base = [self.a.gpu_python, self.py("real_bench.py"), "--engine", "seq", "--model", model,
                "--beam", str(beam), "--sets", sets, "--limit", str(limit), "--run", run_name,
                "--results", self.res, "--threads", "2"]
        for k in range(200):    # (reading time is in the plan's EVAL_HOURS, not counted: it runs beside training)
            beside = self.training_run is not None or bool(self.train_waiting and not self.gap)
            with self.lock:
                self.side_wide += not beside
            try:
                rc, so = self.side_job(f"read-{run_name}", base + ["--workers", "1" if beside else "2", "--max-new",
                                                                "100" if beside else "300", "--no-score"],
                                       ram_gb=2.0 if beside else MIN_AVAIL_GB, defer=not wide)
            finally:
                with self.lock:
                    self.side_wide -= not beside
            lines = [ln for ln in so.splitlines() if " to read with " in ln]
            if rc == 0 and lines and all(" 0 to read" in ln for ln in lines):
                break
        if last:
            self.gpu_done()        # the GPU may train again while this is scored
        if not score:
            self.mark(job)
            return None
        rc, so = self.gated(f"score-{run_name}", base + ["--workers", "1", "--max-new", "1"], priority=2)
        if rc != 0 or not os.path.exists(out):
            self.log(f"reading {run_name} could not be scored")
            return None
        self.mark(job)
        with open(out, encoding="utf-8") as f:
            return json.load(f)

    def subset_score(self, run_name, from_run, model, sets, limit):
        """Score a larger reading on the seeded sample of `limit` items (no reading)."""
        out = os.path.join(self.res, run_name, "summary.json")
        if not os.path.exists(out):
            self.gated(f"score-{run_name}", [self.a.cpu_python, self.py("real_bench.py"), "--engine", "seq",
                                             "--model", model, "--sets", sets, "--limit", str(limit),
                                             "--run", run_name, "--results", self.res, "--pred-from", from_run,
                                             "--no-read"], priority=3, max_gb=4)
        if os.path.exists(out):
            with open(out, encoding="utf-8") as f:
                return json.load(f)
        return None

    @staticmethod
    def ser(summary, s):
        try:
            return summary["sets"][s]["lmx"]["SER"]
        except (KeyError, TypeError):
            return None

    def fuse(self, seq_run, model, wait_h=0.0):
        """Fuse with the detector's reading of olimpic_dev; if that reading is not
        there yet, wait up to wait_h hours (0: try again after the next run)."""
        job = f"fuse:{seq_run}"
        out = os.path.join(self.res, f"fused-{seq_run}", "fusion_olimpic_dev.json")
        if self.done(job) and os.path.exists(out):
            with open(out, encoding="utf-8") as f:
                return json.load(f)
        det = os.path.join(self.a.det, "summary.json")
        t0 = time.time()
        while not os.path.exists(det):
            if "det" not in self.noted:
                self.log(f"the detector's reading of olimpic_dev is not there yet ({det}); fusion later")
                self.noted.add("det")
            if time.time() - t0 >= wait_h * 3600:
                return None
            time.sleep(600)
        rc, so = self.side_job(f"fuse-{seq_run}", [self.a.gpu_python, self.py("seq_fuse.py"), "--set", "olimpic_dev",
                                                   "--det", self.a.det, "--seq", os.path.join(self.res, seq_run),
                                                   "--model", model, "--out",
                                                   os.path.join(self.res, f"fused-{seq_run}"), "--threads", "2"])
        if not os.path.exists(out):
            return None
        self.mark(job)
        with open(out, encoding="utf-8") as f:
            return json.load(f)

    def record(self, name, what, values):
        """One line in results.md; the measured value into the notes' prediction log."""
        with self.lock:
            self._record(name, what, values)

    def _record(self, name, what, values):
        if name in self.state.setdefault("recorded", []):
            return
        self.state["recorded"].append(name)
        self.save()
        line = f"| {name} | {what} | " + " | ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}"
                                                     for k, v in values.items()) + " |"
        with open(os.path.join(self.root, "results.md"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
        self.log("result: " + line)
        dev = values.get(f"olimpic_dev SER ({self.dev_n})")
        if self.a.notes and dev is not None and os.path.exists(self.a.notes):
            with open(self.a.notes, encoding="utf-8") as f:
                text = f.read()
            key = f"| seq {name} "
            lines = text.split("\n")
            for i, ln in enumerate(lines):
                if ln.startswith(key) and ln.rstrip().endswith("| pending |"):
                    lines[i] = ln.rstrip()[:-len("pending |")] + \
                        f"{dev:.1f} ({time.strftime('%d %b')}; {values.get('systems', '?')} systems from {values.get('scores', '?')} scores) |"
            new = "\n".join(lines)
            if new != text:
                with open(self.a.notes, "w", encoding="utf-8") as f:
                    f.write(new)

    # ------------------------------------------------------------ the sequence
    def reading_gap(self):
        """Between two runs: wait until the evaluations' GPU readings are done (they
        never run beside a training run; one after the other costs less in total)."""
        if self.gpu_evals <= 0 or self.a.smoke:
            return
        self.log("between runs: the readings first")
        self.gap = True
        try:
            while self.gpu_evals > 0:
                time.sleep(POLL_S)
        finally:
            self.gap = False
        self.log("readings done; training")

    def run(self):
        self.log(f"ladder starts; GPU hours used so far {self.state.get('gpu_hours', 0.0):.2f} of {self.a.hours}")
        tim = self.timing()
        plan = self.plan(tim)
        steps = plan["steps"]
        for name, cfg, pre, frac, what in self.runs:
            need = plan["hours"][name] + EVAL_HOURS
            if not self.done(f"train:{name}") and self.state.get("gpu_hours", 0.0) + need > self.a.hours + 1:
                self.log(f"{name}: skipped, the GPU-hour budget is spent "
                         f"({self.state['gpu_hours']:.1f} + {need:.1f} > {self.a.hours})")
                continue
            if not self.done(f"train:{name}") and not os.path.exists(os.path.join(self.root, "runs", name, "last.pt")):
                self.reading_gap()      # a new run: the earlier runs' readings first, with the whole GPU
            if not self.train_run(name, cfg, pre, frac, steps, tim):
                continue
            model = os.path.join(self.root, "runs", name, "last_ema.safetensors")
            self.submit(name, lambda n=name, f=frac, w=what, m=model: self.evaluate(n, f, w, m))
        self.evq.join()
        pilot = os.path.join(self.root, "runs", "pilot", "last_ema.safetensors")
        if self.done("train:pilot") and not self.done("fuse:seq-pilot"):
            self.fuse_pilot(pilot, wait_h=8.0)
        self.log(f"ladder finished; GPU hours {self.state.get('gpu_hours', 0.0):.2f}")

    def evaluate(self, name, frac, what, model):
        """A trained run's readings and its line in results.md (in the evaluation thread).
        The pilot: all of olimpic_dev (its gate), then at once the fusion with the
        detector's reading if that is there, a reading of all of olimpic_test (not
        scored), then GrandStaff and Camera-GrandStaff."""
        run_dir = os.path.join(self.root, "runs", name)
        n, sc = self.count(frac, self.exclude_extra(run_dir) if os.path.isdir(run_dir) else ())
        vals = {"systems": n, "scores": sc}
        pilot = os.path.join(self.root, "runs", "pilot", "last_ema.safetensors")
        if name == "pilot":
            s = self.read("seq-pilot", model, "olimpic_dev", self.all_n, wide=True)
            if self.ser(s, "olimpic_dev") is not None:
                vals["olimpic_dev SER (all)"] = self.ser(s, "olimpic_dev")
                self.log(f"pilot gate: olimpic_dev SER (all) {vals['olimpic_dev SER (all)']:.2f} (gate <= 20)")
            self.fuse_pilot(pilot)
            # all of olimpic_test, not scored here: one measurement, of the variant
            # (pilot, + tuplet rule, fused) that does best on olimpic_dev
            self.read("seq-pilot-test", model, "olimpic_test", self.all_n, score=False, wide=True)
            sub = self.subset_score(f"seq-pilot-dev{self.dev_n}", "seq-pilot", model, "olimpic_dev", self.dev_n)
            if self.ser(sub, "olimpic_dev") is not None:
                vals[f"olimpic_dev SER ({self.dev_n})"] = self.ser(sub, "olimpic_dev")
            g = self.read("seq-pilot-gs", model, "grandstaff,camera_grandstaff", self.dev_n, last=True)
            for k in ("grandstaff", "camera_grandstaff"):
                if self.ser(g, k) is not None:
                    vals[f"{k} SER ({self.dev_n})"] = self.ser(g, k)
        else:
            s = self.read(f"seq-{name}", model, "olimpic_dev", self.dev_n, last=True)
            if self.ser(s, "olimpic_dev") is not None:
                vals[f"olimpic_dev SER ({self.dev_n})"] = self.ser(s, "olimpic_dev")
        self.record(name, what, vals)
        if self.done("train:pilot"):
            self.fuse_pilot(pilot)          # (done already, or the detector's reading came later)

    def fuse_pilot(self, model, wait_h=0.0):
        fu = self.fuse("seq-pilot", model, wait_h)
        if fu:
            self.record("fusion", "pilot + detector on olimpic_dev",
                        {k: fu[k] for k in ("detector", "seq", "bar_oracle", "bar_oracle_det_base",
                                            "fused_logistic_cv", "fused_logistic_cv_det_base")
                         if isinstance(fu.get(k), float)})
        return fu


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--code", help="frozen copy of the repository the jobs run from")
    ap.add_argument("--gpu-python")
    ap.add_argument("--cpu-python")
    ap.add_argument("--gate")
    ap.add_argument("--pretrained")
    ap.add_argument("--det", help="results folder of the detector's reading of olimpic_dev (all items)")
    ap.add_argument("--hours", type=float, default=30.0, help="GPU-hour budget, evaluations included")
    ap.add_argument("--smoke", action="store_true", help="tiny models on the CPU, 2-4 systems, no job queue")
    ap.add_argument("--notes", help="a notes file whose prediction-log rows '| seq <run> ... | pending |' "
                                    "get the measured olimpic_dev SER")
    a = ap.parse_args()
    os.makedirs(a.root, exist_ok=True)
    lad = Ladder(a)
    if a.cmd == "status":
        print(json.dumps(lad.state, indent=1))
        p = os.path.join(a.root, "results.md")
        if os.path.exists(p):
            print(open(p, encoding="utf-8").read())
        return
    with open(os.path.join(a.root, "ladder_pid.txt"), "w") as f:
        f.write(str(os.getpid()))
    if sys.platform == "win32":     # no sleep while the ladder runs (released when it exits)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    lad.run()


if __name__ == "__main__":
    main()
