"""Reader processes for the service. Every request is read in a separate
process that the server can kill: a file that hangs or crashes a decoder,
or a reading that runs past the time limit, takes down only that process,
which is replaced. Each process loads the model once, reads up to
`worker_jobs` requests, then is replaced (memory does not creep). A reader's
memory is capped (worker_memory_mb): its committed memory on Windows (a job
object), its address space on Linux; past the cap it fails with MemoryError
and the request with it, not the machine.

A job's files and every temporary file of its reading live in the job's own
folder, which the server deletes when the request ends, whatever happened."""
from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import sys
import tempfile
import threading
import time
import traceback

from .limits import Limits, Refused, check_files


# ----------------------------------------------------------------------------- in the reader process
_JOB = None                         # the Windows job object holding this reader (kept open)


def _cap_memory(mb):
    """Cap this process's memory at mb megabytes, where the system allows it."""
    global _JOB
    if not mb:
        return
    b = int(mb) * 1024 * 1024
    if sys.platform == "linux":
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (b, b))
        except (ImportError, ValueError, OSError):
            pass
    elif sys.platform == "win32":
        _JOB = _windows_memory_job(b) or _JOB


def _windows_memory_job(limit):
    """Put this process in a new job object whose ProcessMemoryLimit is `limit`
    bytes of committed memory (jobs nest since Windows 8). None if refused."""
    import ctypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", ctypes.c_uint32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32)]

    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = ctypes.c_void_p
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x100      # JOB_OBJECT_LIMIT_PROCESS_MEMORY
        info.ProcessMemoryLimit = limit
        if not (k32.SetInformationJobObject(ctypes.c_void_p(job), 9, ctypes.byref(info), ctypes.sizeof(info))
                and k32.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(k32.GetCurrentProcess()))):
            k32.CloseHandle(ctypes.c_void_p(job))
            return None
        return job
    except (OSError, AttributeError):
        return None


def _serve(conn, limits: Limits):
    """The reader process: load the model, then answer jobs until told to stop."""
    os.environ["PRIMAVISTA_THREADS"] = str(limits.threads)
    os.environ.setdefault("OMP_NUM_THREADS", str(limits.threads))
    _cap_memory(limits.worker_memory_mb)
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = limits.max_pixels
    try:
        from .. import backends, reader
        model = reader.load_model(log=lambda *_: None)
        conn.send(("ready", backends.describe(model)))
    except Exception as e:  # noqa: BLE001
        conn.send(("failed", f"{type(e).__name__}: {e}"))
        return
    while True:
        try:
            job = conn.recv()
        except (EOFError, OSError):
            return
        if job is None:
            return
        conn.send(_handle(job, limits))


def _handle(job, limits):
    """job: {"files", "folder", "format", "doubt", "doubt_below", "staves",
    "title", "pdf_mode"} -> ("ok", body bytes, report) | ("refused", status, message) |
    ("error", status, message)."""
    tempfile.tempdir = job["folder"]           # every temporary file of the reading goes there
    try:
        check_files(job["files"], limits)
        from .. import api
        score = api.read(job["files"], staves=job.get("staves"), title=job.get("title"),
                         doubt_below=job["doubt_below"], pdf_mode=job.get("pdf_mode", "auto"))
        fmt, doubt = job["format"], job["doubt"]
        if fmt == "musicxml":
            body = score.to_musicxml(doubt).encode("utf-8")
        elif fmt == "mxl":
            body = score.to_mxl(doubt)
        elif fmt == "midi":
            body = score.to_midi()
        else:
            import json
            body = json.dumps({"report": score.report(), "musicxml": score.to_musicxml(doubt)}).encode("utf-8")
        return ("ok", body, score.report())
    except Refused as e:
        return ("refused", e.status, str(e))
    except Exception as e:  # noqa: BLE001
        from ..api import ReadError
        if isinstance(e, ReadError):
            return ("refused", 422, str(e))
        if isinstance(e, ValueError):
            return ("refused", 422, str(e))
        tb = traceback.format_exc(limit=3)
        return ("error", 500, f"{type(e).__name__}: {e}" + ("" if os.environ.get("PRIMAVISTA_QUIET") else
                                                            "\n" + tb[-800:]))
    finally:
        tempfile.tempdir = None


# ----------------------------------------------------------------------------- in the server
class Busy(RuntimeError):
    """Every reader is busy and the queue is full."""


class TimedOut(RuntimeError):
    """A reading ran past the time limit (its reader was replaced)."""


class _Worker:
    def __init__(self, ctx, limits):
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child, limits), daemon=True, name="primavista-reader")
        self.proc.start()
        child.close()
        self.jobs = 0
        self.info = None

    def wait_ready(self, timeout):
        if not self.conn.poll(timeout):
            raise RuntimeError("a reader process did not start in time")
        msg = self.conn.recv()
        if msg[0] != "ready":
            raise RuntimeError(f"a reader process failed to start: {msg[1]}")
        self.info = msg[1]

    def call(self, job):
        self.conn.send(job)
        return self.conn.recv()

    def alive(self):
        return self.proc.is_alive()

    def stop(self, kill=False):
        try:
            if not kill and self.proc.is_alive():
                self.conn.send(None)
                self.proc.join(2)
        except (OSError, EOFError, BrokenPipeError):
            pass
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join(5)
        self.conn.close()


class Pool:
    """`limits.workers` reader processes; run() hands a job to a free one."""

    def __init__(self, limits: Limits, start_timeout=120.0):
        self.limits = limits
        self.ctx = mp.get_context("spawn")
        self.start_timeout = start_timeout
        self.idle: asyncio.Queue | None = None
        self.waiting = 0
        self.info = {}
        self.served = 0
        self.replaced = 0
        self._all = set()
        self._tasks = set()
        self._lock = threading.Lock()

    def _new(self):
        w = _Worker(self.ctx, self.limits)
        with self._lock:
            self._all.add(w)
        try:
            w.wait_ready(self.start_timeout)
        except Exception:
            self._drop(w, kill=True)
            raise
        self.info = w.info or self.info
        return w

    def _drop(self, w, kill=False):
        with self._lock:
            self._all.discard(w)
        w.stop(kill=kill)

    async def start(self):
        self.idle = asyncio.Queue()
        loop = asyncio.get_running_loop()
        ws = await asyncio.gather(*[loop.run_in_executor(None, self._new) for _ in range(self.limits.workers)])
        for w in ws:
            self.idle.put_nowait(w)

    async def stop(self):
        with self._lock:
            ws = list(self._all)
        loop = asyncio.get_running_loop()
        await asyncio.gather(*[loop.run_in_executor(None, self._drop, w) for w in ws])

    def alive(self):
        with self._lock:
            return sum(w.alive() for w in self._all)

    async def _replace(self, old):
        """Kill a reader (unless already gone) and put a fresh one in the
        pool, in the background: the request that lost it is answered at once."""
        loop = asyncio.get_running_loop()
        self.replaced += 1
        if old is not None:
            await loop.run_in_executor(None, self._drop, old, True)
        while True:
            try:
                w = await loop.run_in_executor(None, self._new)
                break
            except Exception:  # noqa: BLE001  (out of memory for a moment, ...): retry
                await asyncio.sleep(5)
        self.idle.put_nowait(w)

    def _replace_later(self, old):
        t = asyncio.get_running_loop().create_task(self._replace(old))
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def run(self, job, timeout=None):
        """The job's answer (see _handle) plus the seconds it took. Raises
        Busy when the queue is full, TimedOut past the time limit."""
        if self.waiting >= self.limits.queue + self.limits.workers:
            raise Busy("all readers are busy; try again later")
        self.waiting += 1
        loop = asyncio.get_running_loop()
        try:
            w = await self.idle.get()
        finally:
            self.waiting -= 1
        if not w.alive():
            self.replaced += 1
            self._drop(w, kill=True)
            try:
                w = await loop.run_in_executor(None, self._new)
            except Exception:
                self._replace_later(None)
                raise
        limit = timeout or self.limits.timeout_s
        t0 = time.perf_counter()
        fut = loop.run_in_executor(None, w.call, job)
        fut.add_done_callback(lambda f: f.cancelled() or f.exception())
        try:
            out = await asyncio.wait_for(asyncio.shield(fut), limit)
        except asyncio.TimeoutError:
            # killed now, before the request's folder is deleted: nothing writes there afterwards
            await loop.run_in_executor(None, self._drop, w, True)
            self._replace_later(None)
            raise TimedOut(f"reading took longer than {limit:g} s") from None
        except (EOFError, OSError):
            self._replace_later(w)
            return ("error", 500, "the reader process stopped while reading (input too large or malformed?)",
                    round(time.perf_counter() - t0, 3))
        except BaseException:                   # cancelled (client gone): the reader may still be busy
            self._drop(w, kill=True)
            self._replace_later(None)
            raise
        w.jobs += 1
        self.served += 1
        if w.jobs >= self.limits.worker_jobs:
            self._replace_later(w)
        else:
            self.idle.put_nowait(w)
        return tuple(out) + (round(time.perf_counter() - t0, 3),)
